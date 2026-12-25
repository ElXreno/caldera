use crate::backend::{
    EncodedMediaSpan, ForwardStepOutput, ModelBackend, ModelTopology, PosEncodingKind,
    VramShrinkable, compute_argmax_and_pmax,
};
use crate::common::readback::PinnedReadbackBuf;
use crate::common::{COARSE_VRAM_SLAB_BYTES, SUPERBLOCK_BYTES, TENSOR_ALIGN, align_up};
use crate::{CapturedLayerOutput, ForwardOutput, Model, ModelConfig, ModelError};
use caldera_cpu::{bf16_to_f32, f16_to_f32, f32_to_bf16};
use caldera_cuda::{
    AddBiasParams, BrokeredVmmArena, CoarseVmmPool, CuDevicePtr, CudaError, CudaRuntime,
    CudaRuntimeRef, DecodeGemvParams, EagerDebugTap, EmbedLookupParams, GemmOp, GpuBuffer,
    KernelLibrary, KvAppendParams, NvrtcGemmBackend, PagedAttentionParams, PinnedHostMmap,
    RmsNormParams, RopeParams, SwigluParams, TapRequest, TwoSidedSuperblockArena, VramBroker,
};
use caldera_formats::{Abl4File, SafetensorsModel};
use caldera_hal::DType;
use caldera_kv::{
    KvPageHandle, KvSlotKind, KvSlotSchema, MAX_KV_PAGE_BYTES, MIN_KV_PAGE_BYTES, PagedKvAllocator,
    RunningStateSchema,
};
use std::sync::Arc;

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

#[derive(Clone, Copy)]
struct DenseGqaLayerPtrs {
    input_norm: CuDevicePtr,
    post_attn_norm: CuDevicePtr,
    q_proj: CuDevicePtr,
    k_proj: CuDevicePtr,
    v_proj: CuDevicePtr,
    o_proj: CuDevicePtr,
    q_bias: Option<CuDevicePtr>,
    k_bias: Option<CuDevicePtr>,
    v_bias: Option<CuDevicePtr>,
    q_norm: Option<CuDevicePtr>,
    k_norm: Option<CuDevicePtr>,
    gate_proj: CuDevicePtr,
    up_proj: CuDevicePtr,
    down_proj: CuDevicePtr,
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
        let off_block_tables = reserve(config.num_layers * pages_cap * 4);
        let off_logits = reserve(config.vocab_size * 4);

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

    fn unmap_slab(&mut self, idx: usize) -> Result<(), CudaError> {
        match self {
            Self::Brokered(a) => a.unmap_slab(idx),
            Self::Coarse(p) => p.unmap_and_release_slab(idx),
        }
    }
}

struct DenseGqaSeqSlot {
    seq_len: usize,
    layer_pages: Vec<Vec<KvPageHandle>>,
}

impl DenseGqaSeqSlot {
    fn new(num_layers: usize) -> Self {
        Self {
            seq_len: 0,
            layer_pages: (0..num_layers).map(|_| Vec::new()).collect(),
        }
    }
}

struct DenseGqaBackendState {
    vmm: DenseKvVmm,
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
        let slab_bytes = broker
            .map(VramBroker::slab_bytes)
            .unwrap_or(COARSE_VRAM_SLAB_BYTES)
            .max(COARSE_VRAM_SLAB_BYTES);
        let desired_pages = config
            .max_context_len
            .max(kv_page_tokens)
            .div_ceil(kv_page_tokens)
            .saturating_mul(config.num_layers.max(1));
        let desired_half_bytes = desired_pages.saturating_mul(kv_page_bytes);
        let desired_half_slabs = desired_half_bytes.div_ceil(slab_bytes).max(1);

        let max_half_slabs = if let Some(budget) = kv_vram_budget_bytes {
            (budget / (2 * slab_bytes)).max(1)
        } else if let Some(b) = broker {
            let snap = b.snapshot();
            let avail_slabs = b
                .max_slabs()
                .saturating_sub(snap.total_leased_slabs() + snap.transient_slabs);
            (avail_slabs / 2).max(1)
        } else {
            let (free_vram, _) = rt.free_vram()?;
            let headroom = if free_vram > (4 << 30) {
                1536 << 20
            } else {
                256 << 20
            };
            (free_vram.saturating_sub(headroom) / (2 * slab_bytes)).max(1)
        };
        let half_slabs = desired_half_slabs.min(max_half_slabs).clamp(1, 8);
        let total_vmm_bytes = half_slabs * 2 * slab_bytes;

        let mut vmm = if let Some(b) = broker {
            let owner = b.register_owner(&config.model_id);
            DenseKvVmm::Brokered(b.create_arena(owner, total_vmm_bytes)?)
        } else {
            DenseKvVmm::Coarse(CoarseVmmPool::new_vram(rt, total_vmm_bytes, slab_bytes)?)
        };
        for idx in 0..(half_slabs * 2) {
            vmm.map_slab(idx)?;
        }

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
        let seq_slots = (0..slots_n)
            .map(|_| DenseGqaSeqSlot::new(config.num_layers))
            .collect();

        Ok(Self {
            vmm,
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

    fn ensure_slab_pair_for_next_kv_alloc(&mut self) -> Result<(), ModelError> {
        let sbs_per_slab = (self.vmm.slab_bytes() / SUPERBLOCK_BYTES).max(1);
        let target_sb = self.kv_arena.kv_lo.saturating_sub(1);
        let k_slab = (target_sb / sbs_per_slab).min(self.half_slabs.saturating_sub(1));
        if !self.vmm.is_slab_mapped(k_slab) {
            self.vmm.map_slab(k_slab)?;
        }
        let v_slab = self.half_slabs + k_slab;
        if !self.vmm.is_slab_mapped(v_slab) {
            self.vmm.map_slab(v_slab)?;
        }
        Ok(())
    }

    fn alloc_kv_page(&mut self) -> Result<KvPageHandle, ModelError> {
        self.ensure_slab_pair_for_next_kv_alloc()?;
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
}

pub struct DenseGqaModel {
    rt: Arc<CudaRuntime>,
    kernels: Option<Arc<KernelLibrary>>,
    gemm: Option<Arc<NvrtcGemmBackend>>,
    config: ModelConfig,
    topology: ModelTopology,
    compute_dtype: DType,
    weights_buf: GpuBuffer,
    weights_bytes: u64,
    embed_tokens: CuDevicePtr,
    final_norm: CuDevicePtr,
    lm_head: CuDevicePtr,
    layers: Vec<DenseGqaLayerPtrs>,
    abl4_buf: GpuBuffer,
    abl4_layers: Vec<Abl4LayerPtrs>,
    backend: Option<DenseGqaBackendState>,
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
        let compute_dtype = match config.weight_dtype {
            DType::F32 => DType::F32,
            DType::Bf16 | DType::F16 => DType::Bf16,
            other => {
                return Err(ModelError::InvalidConfig(format!(
                    "DenseGqaModel requires F32/F16/BF16 weights, got {other:?}"
                )));
            }
        };
        let eb = elem_bytes(compute_dtype)?;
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
        let weights_buf = GpuBuffer::alloc(&rt, total_bytes)?;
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
        let layers = layer_offs
            .into_iter()
            .map(|lo| DenseGqaLayerPtrs {
                input_norm: ptr_of(lo.input_norm),
                post_attn_norm: ptr_of(lo.post_attn_norm),
                q_proj: ptr_of(lo.q_proj),
                k_proj: ptr_of(lo.k_proj),
                v_proj: ptr_of(lo.v_proj),
                o_proj: ptr_of(lo.o_proj),
                q_bias: lo.q_bias.map(ptr_of),
                k_bias: lo.k_bias.map(ptr_of),
                v_bias: lo.v_bias.map(ptr_of),
                q_norm: lo.q_norm.map(ptr_of),
                k_norm: lo.k_norm.map(ptr_of),
                gate_proj: ptr_of(lo.gate_proj),
                up_proj: ptr_of(lo.up_proj),
                down_proj: ptr_of(lo.down_proj),
            })
            .collect();

        let (_, page_tokens) = choose_dense_kv_page_geometry(&config, config.kv_dtype)?;
        let topology = build_dense_topology(&config, 2, page_tokens);
        let num_layers = config.num_layers;
        let abl4_buf = GpuBuffer::empty(&rt);
        Ok(Self {
            rt,
            kernels: None,
            gemm: None,
            config,
            topology,
            compute_dtype,
            weights_buf,
            weights_bytes: total_bytes as u64,
            embed_tokens: ptr_of(off_embed),
            final_norm: ptr_of(off_final_norm),
            lm_head: ptr_of(off_lm_head),
            layers,
            abl4_buf,
            abl4_layers: vec![Abl4LayerPtrs::default(); num_layers],
            backend: None,
        })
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
        self.gemm = Some(gemm);
        self.backend = Some(state);
        Ok(())
    }

    fn ensure_backend_ready(&mut self) -> Result<(), ModelError> {
        if self.kernels.is_none() {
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

    pub fn gemm(&self) -> Option<&Arc<NvrtcGemmBackend>> {
        self.gemm.as_ref()
    }

    pub fn compute_dtype(&self) -> DType {
        self.compute_dtype
    }

    pub fn weights_bytes(&self) -> u64 {
        self.weights_bytes
    }

    pub fn clear_abl4_self(&mut self) {
        self.abl4_buf = GpuBuffer::empty(&self.rt);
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
        if abl.header.hidden_size != self.config.hidden_size {
            return Err(ModelError::ShapeMismatch(format!(
                "abl4 hidden_size {} != model hidden_size {}",
                abl.header.hidden_size, self.config.hidden_size
            )));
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
        let slab_buf = GpuBuffer::alloc(&self.rt, total)?;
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
        self.clear_abl4_self();
        self.weights_buf = GpuBuffer::empty(&self.rt);
        self.backend = None;
    }

    #[allow(clippy::too_many_arguments)]
    fn linear_proj(
        &self,
        rt: &CudaRuntime,
        kernels: &KernelLibrary,
        gemm: &NvrtcGemmBackend,
        x: CuDevicePtr,
        w: CuDevicePtr,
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
                    w,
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
                    b: w,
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
        let enable_pdl = rt.info.is_sm120();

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
                    table: self.embed_tokens,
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
                        rotary_dim: self.config.head_dim as u32,
                        pos_offset: cur_past as i32,
                        rope_theta,
                        interleaved: false,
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
                            w: self.lm_head,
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
                            b: self.lm_head,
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

    fn step_tokens_internal(
        &mut self,
        seq_slot: usize,
        tokens: &[u32],
        want_logits: bool,
    ) -> Result<ForwardStepOutput, ModelError> {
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
        let kernels = Arc::clone(self.kernels.as_ref().expect("ensured above"));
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
                        let fresh = state.alloc_kv_page()?;
                        state.copy_kv_page_dtod(&rt, cur_h, fresh)?;
                        state.kv_allocator.free_page(cur_h)?;
                        state.seq_slots[seq_slot].layer_pages[l][tail_page_idx] = fresh;
                    }
                }
            }

            for l in 0..num_layers {
                while state.seq_slots[seq_slot].layer_pages[l].len() < needed_pages {
                    let h = state.alloc_kv_page()?;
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

        let mut tap = EagerDebugTap::disabled();
        {
            let state = self.backend.as_ref().expect("ensured above");
            self.enqueue_forward_chunks(
                &rt,
                &kernels,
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
        if target_bytes == 0 {
            return Ok(0);
        }
        let Some(ref mut state) = self.backend else {
            return Ok(0);
        };
        self.rt.bind_current_thread()?;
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
        if target_bytes == 0 {
            return Ok(0);
        }
        let Some(ref mut state) = self.backend else {
            return Ok(0);
        };
        self.rt.bind_current_thread()?;
        let slab_bytes = state.vmm.slab_bytes();
        let mut added = 0usize;
        for k_slab in (0..state.half_slabs).rev() {
            if added >= target_bytes {
                break;
            }
            let v_slab = state.half_slabs + k_slab;
            if !state.vmm.is_slab_mapped(k_slab) {
                state.vmm.map_slab(k_slab)?;
                added += slab_bytes;
            }
            if !state.vmm.is_slab_mapped(v_slab) {
                state.vmm.map_slab(v_slab)?;
                added += slab_bytes;
            }
        }
        Ok(added)
    }

    fn vram_min_resident_bytes(&self) -> usize {
        let base = self.weights_buf.len() + self.abl4_buf.len();
        if let Some(ref state) = self.backend {
            base + state.scratch.byte_len() + 2 * state.vmm.slab_bytes()
        } else {
            base
        }
    }

    fn vram_elastic_bytes(&self) -> usize {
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
        let slot = state.seq_slots.get_mut(seq_slot).ok_or_else(|| {
            ModelError::InvalidConfig(format!("seq_slot {seq_slot} out of bounds {num_slots}"))
        })?;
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

        for pages in &mut state.seq_slots[dst_slot].layer_pages {
            for h in pages.drain(..) {
                state.kv_allocator.free_page(h)?;
            }
        }
        state.seq_slots[dst_slot].seq_len = 0;

        if prefix_len == 0 {
            let _ = state
                .kv_allocator
                .reclaim_empty_superblocks(&mut state.kv_arena);
            return Ok(true);
        }

        let page_tokens = state.kv_page_tokens;
        let full_pages = prefix_len / page_tokens;
        let has_partial = !prefix_len.is_multiple_of(page_tokens);
        let num_layers = self.config.num_layers;

        for l in 0..num_layers {
            for p_idx in 0..full_pages {
                let h = state.seq_slots[src_slot].layer_pages[l][p_idx];
                state.kv_allocator.retain_page(h)?;
                state.seq_slots[dst_slot].layer_pages[l].push(h);
            }
            if has_partial {
                let src_h = state.seq_slots[src_slot].layer_pages[l][full_pages];
                let dst_h = state.alloc_kv_page()?;
                state.copy_kv_page_dtod(&rt, src_h, dst_h)?;
                state.seq_slots[dst_slot].layer_pages[l].push(dst_h);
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
        let base = self.weights_buf.len() + self.abl4_buf.len();
        if let Some(ref state) = self.backend {
            base + state.scratch.byte_len() + state.vmm.mapped_bytes()
        } else {
            base
        }
    }

    fn host_ram_used_bytes(&self) -> usize {
        self.backend
            .as_ref()
            .map_or(0, |state| state.readback.host_bytes())
    }

    fn as_vram_shrinkable(&mut self) -> Option<&mut dyn VramShrinkable> {
        Some(self)
    }
}
