use crate::{CapturedLayerOutput, ForwardOutput, Model, ModelConfig, ModelError};
use caldera_cpu::{bf16_to_f32, f16_to_f32, f32_to_bf16};
use caldera_cuda::{
    AddBiasParams, CuDevicePtr, CudaRuntime, DecodeGemvParams, EagerDebugTap, EmbedLookupParams,
    GemmOp, KernelLibrary, KvAppendParams, NvrtcGemmBackend, PagedAttentionParams, RmsNormParams,
    RopeParams, SwigluParams, TapRequest,
};
use caldera_formats::{Abl4File, SafetensorsModel};
use caldera_hal::DType;

const TENSOR_ALIGN: usize = 256;

fn align_up(v: usize, align: usize) -> usize {
    let rem = v % align;
    if rem == 0 { v } else { v + (align - rem) }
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
    slab_ptr: CuDevicePtr,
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
        rt: &CudaRuntime,
        config: &ModelConfig,
        compute_dtype: DType,
        max_tokens: usize,
        max_pages_per_layer: usize,
    ) -> Result<Self, ModelError> {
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

        let slab_ptr = rt.alloc_bytes(offset)?;
        Ok(Self {
            slab_ptr,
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

    pub fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    pub fn max_pages_per_layer(&self) -> usize {
        self.max_pages_per_layer
    }

    pub fn free(&mut self, rt: &CudaRuntime) {
        if self.slab_ptr != 0 {
            let _ = rt.free_bytes(self.slab_ptr);
            self.slab_ptr = 0;
        }
    }
}

pub struct DenseGqaModel {
    config: ModelConfig,
    compute_dtype: DType,
    weights_slab: CuDevicePtr,
    weights_bytes: u64,
    embed_tokens: CuDevicePtr,
    final_norm: CuDevicePtr,
    lm_head: CuDevicePtr,
    layers: Vec<DenseGqaLayerPtrs>,
    abl4_slab: CuDevicePtr,
    abl4_layers: Vec<Abl4LayerPtrs>,
}

unsafe impl Send for DenseGqaModel {}
unsafe impl Sync for DenseGqaModel {}

struct PlannedTensor {
    name: String,
    expected_shape: Vec<usize>,
    offset: usize,
    dst_bytes: usize,
}

impl DenseGqaModel {
    pub fn load_safetensors(
        rt: &CudaRuntime,
        st: &SafetensorsModel,
        config: ModelConfig,
    ) -> Result<Self, ModelError> {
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
        let weights_slab = rt.alloc_bytes(total_bytes)?;
        let upload_res = (|| -> Result<(), ModelError> {
            for pt in &planned {
                let _ = &pt.expected_shape;
                let tref = st.get(&pt.name).unwrap();
                let raw = st.read_tensor_bytes(&pt.name)?;
                let ready = convert_bytes_for_compute(&raw, tref.desc.dtype, compute_dtype)?;
                if ready.len() != pt.dst_bytes {
                    return Err(ModelError::ShapeMismatch(format!(
                        "converted byte len mismatch for {}",
                        pt.name
                    )));
                }
                rt.copy_htod_sync(weights_slab + pt.offset as u64, &ready)?;
            }
            Ok(())
        })();
        if let Err(e) = upload_res {
            let _ = rt.free_bytes(weights_slab);
            return Err(e);
        }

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

        let num_layers = config.num_layers;
        Ok(Self {
            config,
            compute_dtype,
            weights_slab,
            weights_bytes: total_bytes as u64,
            embed_tokens: ptr_of(off_embed),
            final_norm: ptr_of(off_final_norm),
            lm_head: ptr_of(off_lm_head),
            layers,
            abl4_slab: 0,
            abl4_layers: vec![Abl4LayerPtrs::default(); num_layers],
        })
    }

    pub fn compute_dtype(&self) -> DType {
        self.compute_dtype
    }

    pub fn weights_bytes(&self) -> u64 {
        self.weights_bytes
    }

    pub fn clear_abl4(&mut self, rt: &CudaRuntime) {
        if self.abl4_slab != 0 {
            let _ = rt.free_bytes(self.abl4_slab);
            self.abl4_slab = 0;
        }
        for l in &mut self.abl4_layers {
            *l = Abl4LayerPtrs::default();
        }
    }

    pub fn load_abl4(
        &mut self,
        rt: &CudaRuntime,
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
            self.clear_abl4(rt);
            return Ok(());
        }
        let total = align_up(cursor, TENSOR_ALIGN);
        let slab = rt.alloc_bytes(total)?;
        let res = (|| -> Result<(), ModelError> {
            for e in &entries {
                rt.copy_htod_sync(slab + e.u_off as u64, &e.u_cols)?;
                if let Some(off) = e.attn_s_off {
                    rt.copy_htod_sync(slab + off as u64, &e.attn_scales)?;
                }
                if let Some(off) = e.mlp_s_off {
                    rt.copy_htod_sync(slab + off as u64, &e.mlp_scales)?;
                }
            }
            Ok(())
        })();
        if let Err(e) = res {
            let _ = rt.free_bytes(slab);
            return Err(e);
        }
        self.clear_abl4(rt);
        self.abl4_slab = slab;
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

    pub fn free_weights(&mut self, rt: &CudaRuntime) {
        self.clear_abl4(rt);
        if self.weights_slab != 0 {
            let _ = rt.free_bytes(self.weights_slab);
            self.weights_slab = 0;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn linear_proj(
        &self,
        rt: &CudaRuntime,
        kernels: &KernelLibrary<'_>,
        gemm: &NvrtcGemmBackend<'_>,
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
    pub fn forward_tokens(
        &self,
        rt: &CudaRuntime,
        kernels: &KernelLibrary<'_>,
        gemm: &NvrtcGemmBackend<'_>,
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
        rt.copy_htod_async(scratch.block_tables, &flat_bt, rt.compute_stream)?;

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
            rt.copy_htod_async(scratch.token_ids, chunk, rt.compute_stream)?;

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
}

impl Model for DenseGqaModel {
    fn config(&self) -> &ModelConfig {
        &self.config
    }

    fn estimated_cold_weights_bytes(&self) -> u64 {
        0
    }

    fn estimated_kv_bytes_per_token(&self) -> usize {
        let kv_elem = match self.config.kv_dtype {
            DType::Fp8E4m3 => 1,
            DType::F32 => 4,
            _ => 2,
        };
        self.config.num_layers * 2 * self.config.kv_dim() * kv_elem
    }
}
