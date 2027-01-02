use crate::ModelError;
use crate::common::arena_host::{
    DEFAULT_DEMAND_EMBD_CACHE_ROWS, DirectExpertSpan, HostTokenEmbd, load_host_vmm_direct_spans,
    usable_live_vmm_slabs,
};
use crate::common::moe::{
    HostBrokerRegistration, HostExpertStoreEvictor, InFlightPromotionBatch, SharedBellRegistration,
    WarmShadowEvictor, register_store_on_shared_bell_with_kind, resolve_or_spawn_shared_bell,
    seed_expert_cache_to_vram,
};
use crate::common::{TENSOR_ALIGN, align_up};
use crate::deepseek_v4::{DeepSeekV4LoadOptions, DeepSeekV4PhaseProfile};
use caldera_cpu::{
    BellControlBlock, BellExpertKind, BellTimingStats, Exl3RateClassBell, bf16_to_f32, f16_to_f32,
};
use caldera_cuda::{
    ArenaOwnerId, BrokeredVmmArena, CuDevicePtr, CuStream, CudaError, CudaRuntime,
    DeepSeekV4Kernels, Ds41DenseLoraAddParams, Ds41DenseWeightFormat, Ds41Exl3RateDesc,
    Ds41GemvFloatSplitKParams, Ds41GemvQ81Params, Ds41GroupedWoAParams, Ds41QuantizeXQ81Params,
    GemmExOp, GpuBuffer, HostExpertDiskFallback, HostMmapBuffer, HostVmmExpertStore,
    MappedBellBuffer, NvrtcGemmBackend, OwnedCuEvent, PinnedHostMmap, Sm89DequantParams,
    Sm89GemvParams, Sm89Kernels, TwoSidedSuperblockArena, VRAM_BROKER_SLAB_BYTES, VramBroker,
    VramBrokerConfig, WarmRamBundle, ds41_cpu_dequantize_q6_k_row, ds41_cpu_dequantize_q8_0_row,
    ds41_cpu_quantize_q6_k_row, ds41_q8_1_scratch_offsets,
};
use caldera_formats::{
    DeepSeek41EngramReader, DeepSeek41GgufMeta, DenseLoraFile, DenseLoraTarget, Exl3ExpertLayout,
    Exl3ExpertMirrorFile, Exl3PackFile, FormatError, GgufFile, GgufTensorMeta,
    read_expert_rank_bin_checked,
};
use caldera_hal::{DType, EvictionTier, RamBudgetController, log_info, read_mem_snapshot};
use caldera_io::{DIRECT_IO_ALIGN, DirectReadPool, SharedUringDiskFallback};
use caldera_kv::{ExpertCacheBank, K_VICTIM_HALF_LIFE, SeededSlot};
use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

pub const DS41_BELL_MAX_TASKS: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ds41MatrixDType {
    F32,
    Bf16,
    F16,
    Q8_0,
    Q6K,
    Q5K,
}

impl Ds41MatrixDType {
    pub fn from_gguf_type(ggml_type: u32) -> Result<Self, ModelError> {
        match ggml_type {
            0 => Ok(Self::F32),
            30 => Ok(Self::Bf16),
            1 => Ok(Self::F16),
            8 => Ok(Self::Q8_0),
            14 => Ok(Self::Q6K),
            13 => Ok(Self::Q5K),
            other => Err(ModelError::InvalidConfig(format!(
                "unsupported DeepSeek-V4 dense GGUF ggml_type {other}"
            ))),
        }
    }

    pub fn row_bytes(self, cols: usize) -> Result<usize, ModelError> {
        match self {
            Self::F32 => cols
                .checked_mul(4)
                .ok_or_else(|| ModelError::InvalidConfig("F32 row_bytes overflow".into())),
            Self::Bf16 | Self::F16 => cols
                .checked_mul(2)
                .ok_or_else(|| ModelError::InvalidConfig("F16/BF16 row_bytes overflow".into())),
            Self::Q8_0 => {
                if !cols.is_multiple_of(32) {
                    return Err(ModelError::ShapeMismatch(format!(
                        "Q8_0 cols {cols} must be divisible by 32"
                    )));
                }
                Ok((cols / 32) * 34)
            }
            Self::Q6K => {
                if !cols.is_multiple_of(256) {
                    return Err(ModelError::ShapeMismatch(format!(
                        "Q6_K cols {cols} must be divisible by 256"
                    )));
                }
                Ok((cols / 256) * 210)
            }
            Self::Q5K => {
                if !cols.is_multiple_of(256) {
                    return Err(ModelError::ShapeMismatch(format!(
                        "Q5_K cols {cols} must be divisible by 256"
                    )));
                }
                Ok((cols / 256) * 176)
            }
        }
    }

    pub fn as_ds41_dense_format(self) -> Option<Ds41DenseWeightFormat> {
        match self {
            Self::F32 => Some(Ds41DenseWeightFormat::F32),
            Self::Bf16 => Some(Ds41DenseWeightFormat::Bf16),
            Self::F16 => Some(Ds41DenseWeightFormat::F16),
            Self::Q8_0 => Some(Ds41DenseWeightFormat::Q8_0),
            Self::Q6K => Some(Ds41DenseWeightFormat::Q6K),
            Self::Q5K => None,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Ds41GpuMatrix {
    pub ptr: CuDevicePtr,
    pub offset: usize,
    pub byte_len: usize,
    pub dtype: Ds41MatrixDType,
    pub in_dim: usize,
    pub out_dim: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct Ds41GpuVecF32 {
    pub ptr: CuDevicePtr,
    pub offset: usize,
    pub len: usize,
}

#[derive(Debug, Clone)]
pub struct Ds41LayerDenseGpu {
    pub hc_attn_fn: Ds41GpuMatrix,
    pub hc_attn_base: Ds41GpuVecF32,
    pub hc_attn_scale: Ds41GpuVecF32,
    pub hc_ffn_fn: Ds41GpuMatrix,
    pub hc_ffn_base: Ds41GpuVecF32,
    pub hc_ffn_scale: Ds41GpuVecF32,
    pub attn_norm: Ds41GpuVecF32,
    pub ffn_norm: Ds41GpuVecF32,
    pub attn_q_a: Ds41GpuMatrix,
    pub attn_q_a_norm: Ds41GpuVecF32,
    pub attn_q_b: Ds41GpuMatrix,
    pub attn_kv: Ds41GpuMatrix,
    pub attn_kv_a_norm: Ds41GpuVecF32,
    pub attn_sinks: Option<Ds41GpuVecF32>,
    pub attn_wo_a: Ds41GpuMatrix,
    pub attn_wo_a_format: Ds41DenseWeightFormat,
    pub attn_output_b: Ds41GpuMatrix,
    pub comp_kv: Option<Ds41GpuMatrix>,
    pub comp_gate: Option<Ds41GpuMatrix>,
    pub comp_norm: Option<Ds41GpuVecF32>,
    pub idx_k: Option<Ds41GpuMatrix>,
    pub idx_k_norm: Option<Ds41GpuVecF32>,
    pub idx_q_b: Option<Ds41GpuMatrix>,
    pub idx_proj: Option<Ds41GpuMatrix>,
    pub ffn_gate_inp: Ds41GpuMatrix,
    pub exp_probs_b: Option<Ds41GpuVecF32>,
    pub exp_probs_b_vl: Option<Ds41GpuVecF32>,
    pub ffn_gate_shexp: Ds41GpuMatrix,
    pub ffn_up_shexp: Ds41GpuMatrix,
    pub ffn_down_shexp: Ds41GpuMatrix,
    pub engram_kv: Option<Ds41GpuMatrix>,
    pub engram_wqk: Option<Ds41GpuVecF32>,
}

pub struct Ds41TrunkDenseGpu {
    pub slab: GpuBuffer,
    pub slab_bytes: usize,
    pub output_norm: Ds41GpuVecF32,
    pub output_weight: Ds41GpuMatrix,
    pub layers: Vec<Ds41LayerDenseGpu>,
}

impl Ds41TrunkDenseGpu {
    pub fn rebase(&mut self, new_slab: GpuBuffer) {
        let base = new_slab.dev_ptr();
        self.output_norm.ptr = base + self.output_norm.offset as u64;
        self.output_weight.ptr = base + self.output_weight.offset as u64;
        for ly in &mut self.layers {
            ly.hc_attn_fn.ptr = base + ly.hc_attn_fn.offset as u64;
            ly.hc_attn_base.ptr = base + ly.hc_attn_base.offset as u64;
            ly.hc_attn_scale.ptr = base + ly.hc_attn_scale.offset as u64;
            ly.hc_ffn_fn.ptr = base + ly.hc_ffn_fn.offset as u64;
            ly.hc_ffn_base.ptr = base + ly.hc_ffn_base.offset as u64;
            ly.hc_ffn_scale.ptr = base + ly.hc_ffn_scale.offset as u64;
            ly.attn_norm.ptr = base + ly.attn_norm.offset as u64;
            ly.ffn_norm.ptr = base + ly.ffn_norm.offset as u64;
            ly.attn_q_a.ptr = base + ly.attn_q_a.offset as u64;
            ly.attn_q_a_norm.ptr = base + ly.attn_q_a_norm.offset as u64;
            ly.attn_q_b.ptr = base + ly.attn_q_b.offset as u64;
            ly.attn_kv.ptr = base + ly.attn_kv.offset as u64;
            ly.attn_kv_a_norm.ptr = base + ly.attn_kv_a_norm.offset as u64;
            if let Some(ref mut v) = ly.attn_sinks {
                v.ptr = base + v.offset as u64;
            }
            ly.attn_wo_a.ptr = base + ly.attn_wo_a.offset as u64;
            ly.attn_output_b.ptr = base + ly.attn_output_b.offset as u64;
            if let Some(ref mut m) = ly.comp_kv {
                m.ptr = base + m.offset as u64;
            }
            if let Some(ref mut m) = ly.comp_gate {
                m.ptr = base + m.offset as u64;
            }
            if let Some(ref mut v) = ly.comp_norm {
                v.ptr = base + v.offset as u64;
            }
            if let Some(ref mut m) = ly.idx_k {
                m.ptr = base + m.offset as u64;
            }
            if let Some(ref mut v) = ly.idx_k_norm {
                v.ptr = base + v.offset as u64;
            }
            if let Some(ref mut m) = ly.idx_q_b {
                m.ptr = base + m.offset as u64;
            }
            if let Some(ref mut m) = ly.idx_proj {
                m.ptr = base + m.offset as u64;
            }
            ly.ffn_gate_inp.ptr = base + ly.ffn_gate_inp.offset as u64;
            if let Some(ref mut v) = ly.exp_probs_b {
                v.ptr = base + v.offset as u64;
            }
            if let Some(ref mut v) = ly.exp_probs_b_vl {
                v.ptr = base + v.offset as u64;
            }
            ly.ffn_gate_shexp.ptr = base + ly.ffn_gate_shexp.offset as u64;
            ly.ffn_up_shexp.ptr = base + ly.ffn_up_shexp.offset as u64;
            ly.ffn_down_shexp.ptr = base + ly.ffn_down_shexp.offset as u64;
            if let Some(ref mut m) = ly.engram_kv {
                m.ptr = base + m.offset as u64;
            }
            if let Some(ref mut v) = ly.engram_wqk {
                v.ptr = base + v.offset as u64;
            }
        }
        self.slab = new_slab;
    }

    pub fn decode_read_bytes(&self, has_engram: bool) -> u64 {
        let mut sum = (self.output_norm.len * 4 + self.output_weight.byte_len) as u64;
        for ly in &self.layers {
            sum = sum.saturating_add(
                (ly.hc_attn_fn.byte_len
                    + ly.hc_attn_base.len * 4
                    + ly.hc_attn_scale.len * 4
                    + ly.hc_ffn_fn.byte_len
                    + ly.hc_ffn_base.len * 4
                    + ly.hc_ffn_scale.len * 4
                    + ly.attn_norm.len * 4
                    + ly.ffn_norm.len * 4
                    + ly.attn_q_a.byte_len
                    + ly.attn_q_a_norm.len * 4
                    + ly.attn_q_b.byte_len
                    + ly.attn_kv.byte_len
                    + ly.attn_kv_a_norm.len * 4
                    + ly.attn_sinks.map_or(0, |v| v.len * 4)
                    + ly.attn_wo_a.byte_len
                    + ly.attn_output_b.byte_len
                    + ly.comp_kv.map_or(0, |m| m.byte_len)
                    + ly.comp_gate.map_or(0, |m| m.byte_len)
                    + ly.comp_norm.map_or(0, |v| v.len * 4)
                    + ly.idx_k.map_or(0, |m| m.byte_len)
                    + ly.idx_k_norm.map_or(0, |v| v.len * 4)
                    + ly.idx_q_b.map_or(0, |m| m.byte_len)
                    + ly.idx_proj.map_or(0, |m| m.byte_len)
                    + ly.ffn_gate_inp.byte_len
                    + ly.exp_probs_b.map_or(0, |v| v.len * 4)
                    + ly.ffn_gate_shexp.byte_len
                    + ly.ffn_up_shexp.byte_len
                    + ly.ffn_down_shexp.byte_len) as u64,
            );
            if has_engram {
                sum = sum.saturating_add(
                    (ly.engram_kv.map_or(0, |m| m.byte_len)
                        + ly.engram_wqk.map_or(0, |v| v.len * 4)) as u64,
                );
            }
        }
        sum
    }
}

pub struct Ds41TokenEmbdSpec {
    pub shard_path: PathBuf,
    pub file_offset: u64,
    pub dtype: Ds41MatrixDType,
    pub row_bytes: usize,
    pub total_bytes: usize,
}

pub fn inspect_ds41_token_embd(
    gguf: &GgufFile,
    hidden_size: usize,
    vocab_size: usize,
) -> Result<Ds41TokenEmbdSpec, ModelError> {
    let info = find_tensor(gguf, &["token_embd.weight", "model.embed_tokens.weight"])?;
    let dtype = Ds41MatrixDType::from_gguf_type(info.ggml_type)?;
    if info.shape.len() != 2 || info.shape[0] != hidden_size || info.shape[1] != vocab_size {
        return Err(ModelError::ShapeMismatch(format!(
            "token_embd.weight expected [{hidden_size}, {vocab_size}], got {:?}",
            info.shape
        )));
    }
    let row_bytes = dtype.row_bytes(hidden_size)?;
    let total_bytes = row_bytes
        .checked_mul(vocab_size)
        .ok_or_else(|| ModelError::InvalidConfig("token_embd byte size overflow".into()))?;
    let (shard_path, file_offset, _) = gguf.tensor_file_location(&info.name)?;
    Ok(Ds41TokenEmbdSpec {
        shard_path: shard_path.to_path_buf(),
        file_offset,
        dtype,
        row_bytes,
        total_bytes,
    })
}

pub fn load_ds41_token_embd(
    rt: &Arc<CudaRuntime>,
    spec: &Ds41TokenEmbdSpec,
    vocab_size: usize,
    remaining_needed_bytes: usize,
    direct_pool: &Arc<DirectReadPool>,
    use_demand_lru: bool,
) -> Result<HostTokenEmbd, ModelError> {
    if use_demand_lru {
        let embd = HostTokenEmbd::open_demand_lru_from_file_span_with_pool(
            &spec.shard_path,
            spec.file_offset,
            vocab_size,
            spec.row_bytes,
            DEFAULT_DEMAND_EMBD_CACHE_ROWS,
            Arc::clone(direct_pool),
        )?;
        let cache_mib = embd.host_bytes() >> 20;
        let saved_mib = spec.total_bytes.saturating_sub(embd.host_bytes()) >> 20;
        log_info(
            "ram",
            &format!("using demand-LRU token_embd cache_mib={cache_mib} saved_mib={saved_mib}"),
        );
        Ok(embd)
    } else {
        HostTokenEmbd::load_from_file_span_with_pool(
            rt,
            &spec.shard_path,
            spec.file_offset,
            vocab_size,
            spec.row_bytes,
            remaining_needed_bytes,
            direct_pool,
        )
    }
}

pub fn decode_ds41_token_embd_row(
    embd: &HostTokenEmbd,
    dtype: Ds41MatrixDType,
    hidden_size: usize,
    token_id: u32,
    dst: &mut [f32],
) -> Result<(), ModelError> {
    let tid = token_id as usize;
    if tid >= embd.vocab_size() {
        return Err(ModelError::InvalidConfig(format!(
            "token_id {token_id} >= vocab_size {}",
            embd.vocab_size()
        )));
    }
    if dst.len() != hidden_size {
        return Err(ModelError::ShapeMismatch(format!(
            "token_embd dst len {} != hidden_size {}",
            dst.len(),
            hidden_size
        )));
    }
    let row_bytes = embd.row_bytes();
    if let Some(bytes) = embd.as_bytes() {
        let raw = &bytes[tid * row_bytes..(tid + 1) * row_bytes];
        return dequant_dense_row_to_f32(raw, dtype, hidden_size, dst);
    }
    let mut raw = vec![0u8; row_bytes];
    embd.gather_rows_into(&[token_id], &mut raw)?;
    dequant_dense_row_to_f32(&raw, dtype, hidden_size, dst)
}

pub fn decode_ds41_token_embd_rows(
    embd: &HostTokenEmbd,
    dtype: Ds41MatrixDType,
    hidden_size: usize,
    tokens: &[u32],
    dst: &mut [f32],
) -> Result<(), ModelError> {
    let expected = tokens
        .len()
        .checked_mul(hidden_size)
        .ok_or_else(|| ModelError::InvalidConfig("token_embd batch size overflow".into()))?;
    if dst.len() != expected {
        return Err(ModelError::ShapeMismatch(format!(
            "token_embd dst len {} != expected {}",
            dst.len(),
            expected
        )));
    }
    for &tok in tokens {
        if (tok as usize) >= embd.vocab_size() {
            return Err(ModelError::InvalidConfig(format!(
                "token_id {tok} >= vocab_size {}",
                embd.vocab_size()
            )));
        }
    }
    if tokens.is_empty() {
        return Ok(());
    }
    let row_bytes = embd.row_bytes();
    if let Some(bytes) = embd.as_bytes() {
        for (i, &tok) in tokens.iter().enumerate() {
            let tid = tok as usize;
            let raw = &bytes[tid * row_bytes..(tid + 1) * row_bytes];
            dequant_dense_row_to_f32(
                raw,
                dtype,
                hidden_size,
                &mut dst[i * hidden_size..(i + 1) * hidden_size],
            )?;
        }
        return Ok(());
    }
    let raw_bytes = tokens
        .len()
        .checked_mul(row_bytes)
        .ok_or_else(|| ModelError::InvalidConfig("token_embd raw batch size overflow".into()))?;
    let mut raw = vec![0u8; raw_bytes];
    embd.gather_rows_into(tokens, &mut raw)?;
    for i in 0..tokens.len() {
        dequant_dense_row_to_f32(
            &raw[i * row_bytes..(i + 1) * row_bytes],
            dtype,
            hidden_size,
            &mut dst[i * hidden_size..(i + 1) * hidden_size],
        )?;
    }
    Ok(())
}

static NEXT_DS41_LORA_GEN: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Copy)]
pub struct Ds41GpuLoraEntry {
    pub a_ptr: CuDevicePtr,
    pub b_ptr: CuDevicePtr,
    pub in_features: usize,
    pub out_features: usize,
    pub rank: usize,
}

pub struct Ds41GpuLoraSet {
    pub gen_id: u64,
    pub slab: GpuBuffer,
    pub scale: f32,
    pub entries: HashMap<(usize, DenseLoraTarget), Ds41GpuLoraEntry>,
    pub mtp_eh_proj: Option<Ds41GpuLoraEntry>,
}

impl Ds41GpuLoraSet {
    pub fn empty(rt: &Arc<CudaRuntime>) -> Self {
        Self {
            gen_id: 0,
            slab: GpuBuffer::empty(rt),
            scale: 1.0,
            entries: HashMap::new(),
            mtp_eh_proj: None,
        }
    }

    pub fn upload(
        rt: &Arc<CudaRuntime>,
        lora: &DenseLoraFile,
        user_scale: f32,
        num_layers: usize,
    ) -> Result<Self, ModelError> {
        if lora.layers.is_empty() || user_scale == 0.0 {
            return Ok(Self::empty(rt));
        }
        let mut total_bytes = 0usize;
        struct Staged {
            layer_idx: usize,
            target: DenseLoraTarget,
            a_off: usize,
            b_off: usize,
            in_features: usize,
            out_features: usize,
            rank: usize,
            a_f32: Vec<f32>,
            b_scaled_f32: Vec<f32>,
        }
        let mut staged = Vec::with_capacity(lora.layers.len());
        for ly in &lora.layers {
            if ly.target != DenseLoraTarget::MtpEhProj && ly.layer_index >= num_layers {
                return Err(ModelError::InvalidConfig(format!(
                    "LoRA layer_index {} >= model num_layers {num_layers}",
                    ly.layer_index
                )));
            }
            let eff_scale = ly.scale * user_scale;
            if eff_scale == 0.0 || ly.rank == 0 {
                continue;
            }
            let a_off = align_up(total_bytes, TENSOR_ALIGN);
            let a_bytes = ly.lora_a.len() * 4;
            let b_off = align_up(a_off + a_bytes, TENSOR_ALIGN);
            let b_bytes = ly.lora_b.len() * 4;
            total_bytes = align_up(b_off + b_bytes, TENSOR_ALIGN);
            let b_scaled_f32: Vec<f32> = ly.lora_b.iter().map(|&v| v * eff_scale).collect();
            staged.push(Staged {
                layer_idx: ly.layer_index,
                target: ly.target,
                a_off,
                b_off,
                in_features: ly.in_features,
                out_features: ly.out_features,
                rank: ly.rank,
                a_f32: ly.lora_a.clone(),
                b_scaled_f32,
            });
        }
        if staged.is_empty() || total_bytes == 0 {
            return Ok(Self::empty(rt));
        }
        let mut host_blob = vec![0u8; total_bytes];
        for s in &staged {
            write_f32_le(
                &s.a_f32,
                &mut host_blob[s.a_off..s.a_off + s.a_f32.len() * 4],
            );
            write_f32_le(
                &s.b_scaled_f32,
                &mut host_blob[s.b_off..s.b_off + s.b_scaled_f32.len() * 4],
            );
        }
        let slab = GpuBuffer::alloc(rt, total_bytes)?;
        slab.copy_from_slice_sync(0, &host_blob)?;
        let base = slab.dev_ptr();
        let mut entries = HashMap::with_capacity(staged.len());
        let mut mtp_eh_proj = None;
        for s in staged {
            let entry = Ds41GpuLoraEntry {
                a_ptr: base + s.a_off as u64,
                b_ptr: base + s.b_off as u64,
                in_features: s.in_features,
                out_features: s.out_features,
                rank: s.rank,
            };
            if s.target == DenseLoraTarget::MtpEhProj {
                mtp_eh_proj = Some(entry);
            } else {
                entries.insert((s.layer_idx, s.target), entry);
            }
        }
        Ok(Self {
            gen_id: NEXT_DS41_LORA_GEN.fetch_add(1, Ordering::Relaxed),
            slab,
            scale: user_scale,
            entries,
            mtp_eh_proj,
        })
    }

    pub fn get(&self, layer: usize, target: DenseLoraTarget) -> Option<Ds41GpuLoraEntry> {
        if target == DenseLoraTarget::MtpEhProj {
            self.mtp_eh_proj
        } else {
            self.entries.get(&(layer, target)).copied()
        }
    }
}

pub struct Exl3DiskFallback {
    primary_path: PathBuf,
    mirror_path: Option<PathBuf>,
    pack: Arc<Exl3PackFile>,
    mirror: Option<Arc<Exl3ExpertMirrorFile>>,
    direct_pool: Arc<DirectReadPool>,
    max_blob_bytes: usize,
    disk_reads: AtomicU64,
    disk_read_ns: AtomicU64,
}

impl Exl3DiskFallback {
    pub fn open(
        pack: Arc<Exl3PackFile>,
        mirror: Option<Arc<Exl3ExpertMirrorFile>>,
        direct_pool: Arc<DirectReadPool>,
        max_blob_bytes: usize,
    ) -> Result<Self, ModelError> {
        let primary_path = pack
            .path
            .clone()
            .ok_or_else(|| ModelError::InvalidConfig("Exl3PackFile has no file path".into()))?;
        let mirror_path = mirror
            .as_ref()
            .and_then(|m| m.path().map(Path::to_path_buf));
        Ok(Self {
            primary_path,
            mirror_path,
            pack,
            mirror,
            direct_pool,
            max_blob_bytes,
            disk_reads: AtomicU64::new(0),
            disk_read_ns: AtomicU64::new(0),
        })
    }

    pub fn max_blob_bytes(&self) -> usize {
        self.max_blob_bytes
    }

    pub fn direct_pool(&self) -> &Arc<DirectReadPool> {
        &self.direct_pool
    }

    pub fn record_disk_reads(&self, count: u64, elapsed_ns: u64) {
        if count > 0 {
            self.disk_reads.fetch_add(count, Ordering::Relaxed);
            self.disk_read_ns.fetch_add(elapsed_ns, Ordering::Relaxed);
        }
    }

    pub fn stats(&self) -> (u64, u64) {
        (
            self.disk_reads.load(Ordering::Relaxed),
            self.disk_read_ns.load(Ordering::Relaxed),
        )
    }

    pub fn reset_stats(&self) {
        self.disk_reads.store(0, Ordering::Relaxed);
        self.disk_read_ns.store(0, Ordering::Relaxed);
    }

    pub fn resolve_path_span(
        &self,
        layer: usize,
        expert_id: usize,
    ) -> Result<(PathBuf, u64, usize), CudaError> {
        let (path, off, len) = self.resolve_path_ref_span(layer, expert_id)?;
        Ok((path.to_path_buf(), off, len))
    }

    fn resolve_path_ref_span(
        &self,
        layer: usize,
        expert_id: usize,
    ) -> Result<(&Path, u64, usize), CudaError> {
        if let (Some(m), Some(mp)) = (self.mirror.as_ref(), self.mirror_path.as_deref())
            && let Some((off, bytes)) = m.mirror_span(layer, expert_id)
        {
            return Ok((mp, off, bytes as usize));
        }
        let entry = self.pack.expert_entry(layer, expert_id).ok_or_else(|| {
            CudaError::InvalidArg(format!("EXL3 expert ({layer}, {expert_id}) out of bounds"))
        })?;
        Ok((&self.primary_path, entry.off, entry.bytes as usize))
    }
}

impl HostExpertDiskFallback for Exl3DiskFallback {
    fn read_expert(
        &self,
        layer: usize,
        expert_id: usize,
        dst: &mut [u8],
    ) -> Result<usize, CudaError> {
        let (path, off, len) = self.resolve_path_ref_span(layer, expert_id)?;
        if dst.len() < len {
            return Err(CudaError::InvalidArg(format!(
                "EXL3 read_expert dst len {} < entry len {len}",
                dst.len()
            )));
        }
        let (head, tail) = dst.split_at_mut(len);
        let t0 = Instant::now();
        let got = self
            .direct_pool
            .read_spans_parallel(&mut [(path, off, head)], 16)?;
        if got != len {
            return Err(CudaError::InvalidArg(format!(
                "short EXL3 direct read ({layer}, {expert_id}): {got} != {len}"
            )));
        }
        self.record_disk_reads(1, t0.elapsed().as_nanos() as u64);
        if !tail.is_empty() {
            tail.fill(0);
        }
        Ok(len)
    }

    fn read_experts_batch(
        &self,
        layer: usize,
        reqs: &mut [(usize, &mut [u8])],
    ) -> Result<usize, CudaError> {
        if reqs.is_empty() {
            return Ok(0);
        }
        let n_reqs = reqs.len() as u64;
        let mut span_reqs: Vec<(&Path, u64, &mut [u8])> = Vec::with_capacity(reqs.len());
        let mut expected_total = 0usize;
        for (eid, dst) in reqs.iter_mut() {
            let (path, off, len) = self.resolve_path_ref_span(layer, *eid)?;
            if dst.len() < len {
                return Err(CudaError::InvalidArg(format!(
                    "EXL3 read_experts_batch dst len {} < entry len {len}",
                    dst.len()
                )));
            }
            let (head, tail) = dst.split_at_mut(len);
            if !tail.is_empty() {
                tail.fill(0);
            }
            span_reqs.push((path, off, head));
            expected_total = expected_total.saturating_add(len);
        }
        span_reqs.sort_unstable_by(|a, b| a.0.cmp(b.0).then_with(|| a.1.cmp(&b.1)));
        let t0 = Instant::now();
        let got = self.direct_pool.read_spans_parallel(&mut span_reqs, 24)?;
        if got != expected_total {
            return Err(CudaError::InvalidArg(format!(
                "short EXL3 batch direct read on layer {layer}: {got} != {expected_total}"
            )));
        }
        self.record_disk_reads(n_reqs, t0.elapsed().as_nanos() as u64);
        Ok(got)
    }

    fn read_experts_multi_layer(
        &self,
        reqs: &mut [(usize, usize, &mut [u8])],
    ) -> Result<usize, CudaError> {
        if reqs.is_empty() {
            return Ok(0);
        }
        let n_reqs = reqs.len() as u64;
        let mut span_reqs: Vec<(&Path, u64, &mut [u8])> = Vec::with_capacity(reqs.len());
        let mut expected_total = 0usize;
        for (layer, eid, dst) in reqs.iter_mut() {
            let (path, off, len) = self.resolve_path_ref_span(*layer, *eid)?;
            if dst.len() < len {
                return Err(CudaError::InvalidArg(format!(
                    "EXL3 read_experts_multi_layer dst len {} < entry len {len}",
                    dst.len()
                )));
            }
            let (head, tail) = dst.split_at_mut(len);
            if !tail.is_empty() {
                tail.fill(0);
            }
            span_reqs.push((path, off, head));
            expected_total = expected_total.saturating_add(len);
        }
        span_reqs.sort_unstable_by(|a, b| a.0.cmp(b.0).then_with(|| a.1.cmp(&b.1)));
        let t0 = Instant::now();
        let got = self.direct_pool.read_spans_parallel(&mut span_reqs, 24)?;
        if got != expected_total {
            return Err(CudaError::InvalidArg(format!(
                "short EXL3 multi-layer direct read: {got} != {expected_total}"
            )));
        }
        self.record_disk_reads(n_reqs, t0.elapsed().as_nanos() as u64);
        Ok(got)
    }
}

pub struct Ds41BellDispatcher {
    reg: SharedBellRegistration,
    _ctrl: MappedBellBuffer,
    _payload: MappedBellBuffer,
    payload_elems: usize,
    seq: u32,
}

impl Ds41BellDispatcher {
    pub fn payload_elems(&self) -> usize {
        self.payload_elems
    }

    pub fn timing_stats(&self) -> BellTimingStats {
        self.reg.timing_stats()
    }

    pub fn reset_timing_stats(&self) {
        self.reg.reset_timing_stats();
        self.reg.reset_layer_stats();
    }

    pub fn write_payload_f32(&self, elem_offset: usize, src: &[f32]) -> Result<(), ModelError> {
        self.reg
            .write_payload_f32(elem_offset, src)
            .map_err(|e| ModelError::InvalidConfig(e.to_string()))
    }

    pub fn read_payload_f32(&self, elem_offset: usize, dst: &mut [f32]) -> Result<(), ModelError> {
        self.reg
            .read_payload_f32(elem_offset, dst)
            .map_err(|e| ModelError::InvalidConfig(e.to_string()))
    }

    pub fn dispatch_and_wait_host(
        &mut self,
        layer: u32,
        latent_dim: u32,
        hidden_dim: u32,
        clamp: f32,
        tasks: Vec<caldera_cpu::BellExpertTask>,
    ) -> Result<(), ModelError> {
        self.seq = self.seq.wrapping_add(1);
        if self.seq == 0 {
            self.seq = 1;
        }
        let s = self.seq;
        self.reg
            .dispatch_host_async(layer, latent_dim, hidden_dim, clamp, tasks, s)
            .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
        self.reg
            .wait_done(s)
            .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
        if self
            .reg
            .control_snapshot()
            .is_some_and(|snap| snap.status == caldera_cpu::BELL_STATUS_ERROR)
        {
            return Err(ModelError::InvalidConfig(
                "SharedMoeBell reported BELL_STATUS_ERROR on EXL3 dispatch".into(),
            ));
        }
        Ok(())
    }
}

pub struct Ds41HybridExperts {
    pub in_flight_promotions: Vec<InFlightPromotionBatch>,
    pub bell: Ds41BellDispatcher,
    pub promo_comp_ev: OwnedCuEvent,
    pub pack: Arc<Exl3PackFile>,
    pub max_blob_bytes: usize,
    pub host_chunk_bytes: usize,
    pub rate_descs_host: Vec<Ds41Exl3RateDesc>,
    pub rate_descs_bytes: Vec<u8>,
    pub rate_descs_gpu: GpuBuffer,
    pub rate_buckets_host: Arc<[u8]>,
    pub rate_buckets_gpu: GpuBuffer,
    pub expert_ptrs_gpu: GpuBuffer,
    pub expert_ptrs_host: PinnedHostMmap,
    pub expert_ptrs_ev: OwnedCuEvent,
    pub expert_ptrs_in_flight: bool,
    pub expert_ptrs_shadow: Vec<u64>,
    pub route_bias_vram: f32,
    pub route_bias_file: f32,
    pub route_bias_gpu: Option<GpuBuffer>,
    pub route_bias_host: Option<PinnedHostMmap>,
    pub route_bias_ev: Option<OwnedCuEvent>,
    pub route_bias_in_flight: bool,
    pub route_bias_last_mapped_bytes: usize,
    pub layer_calls: Vec<u64>,
    pub last_miss_step: Vec<u64>,
    pub rank_order: Vec<(usize, usize)>,
    pub slot_weights: Vec<u32>,
    pub expert_cache: ExpertCacheBank,
    pub expert_store: Arc<HostVmmExpertStore>,
    pub disk_fallback: Arc<Exl3DiskFallback>,
    pub total_hits: u64,
    pub total_misses: u64,
    pub decode_hits: u64,
    pub decode_misses: u64,
    pub decode_hit_experts: u64,
    pub decode_pcie_experts: u64,
    pub decode_cpu_experts: u64,
    pub decode_fileg_experts: u64,
    pub decode_readback_ns: u64,
    pub decode_pcie_ns: u64,
    pub decode_cpu_ns: u64,
    pub decode_fileg_ns: u64,
    pub layer_decode_vram_hits: Vec<u64>,
    pub layer_decode_ram_hits: Vec<u64>,
    pub layer_decode_disk_misses: Vec<u64>,
    pub layer_total_vram_hits: Vec<u64>,
    pub layer_total_ram_hits: Vec<u64>,
    pub layer_total_disk_misses: Vec<u64>,
    pub layer_disk_fallback_ns: Vec<u64>,
    pub layer_evictions: Vec<u64>,
}

impl Drop for Ds41HybridExperts {
    fn drop(&mut self) {
        self.drain_expert_ptrs_sync();
    }
}

impl Ds41HybridExperts {
    pub fn has_route_bias(&self) -> bool {
        self.route_bias_vram != 0.0 || self.route_bias_file != 0.0
    }

    pub fn route_bias_needs_refresh(&self) -> bool {
        self.has_route_bias()
            && (self.route_bias_gpu.is_none()
                || self.route_bias_last_mapped_bytes != self.expert_store.mapped_bytes())
    }

    pub fn pinned_host_bytes(&self) -> usize {
        self.expert_ptrs_host.len() + self.route_bias_host.as_ref().map_or(0, PinnedHostMmap::len)
    }

    pub fn vram_bytes(&self) -> usize {
        self.rate_descs_gpu.len()
            + self.rate_buckets_gpu.len()
            + self.expert_ptrs_gpu.len()
            + self.route_bias_gpu.as_ref().map_or(0, GpuBuffer::len)
    }

    pub fn drain_expert_ptrs_sync(&mut self) {
        if self.expert_ptrs_in_flight {
            let _ = self.expert_ptrs_ev.synchronize();
            self.expert_ptrs_in_flight = false;
        }
        if self.route_bias_in_flight {
            if let Some(ref ev) = self.route_bias_ev {
                let _ = ev.synchronize();
            }
            self.route_bias_in_flight = false;
        }
    }

    fn refresh_expert_ptrs_shadow(&mut self) {
        let nl = self.pack.header.n_layers;
        let ne = self.pack.header.n_experts;
        if self.expert_ptrs_shadow.len() != nl * ne {
            self.expert_ptrs_shadow.resize(nl * ne, 0);
        }
        for l in 0..nl {
            let dst = &mut self.expert_ptrs_shadow[l * ne..(l + 1) * ne];
            if let Some(src) = self.expert_cache.layer_vram_table(l) {
                dst.copy_from_slice(src);
            } else {
                dst.fill(0);
            }
        }
    }

    fn populate_route_bias_host(&mut self, rt: &Arc<CudaRuntime>) -> Result<usize, ModelError> {
        let nl = self.pack.header.n_layers;
        let ne = self.pack.header.n_experts;
        let byte_len = nl * ne * 4;
        if self
            .route_bias_host
            .as_ref()
            .is_none_or(|b| b.len() < byte_len)
        {
            self.route_bias_host = Some(PinnedHostMmap::alloc_and_register(
                rt,
                byte_len.max(4096),
                0,
            )?);
        }
        if self
            .route_bias_gpu
            .as_ref()
            .is_none_or(|b| b.len() < byte_len)
        {
            self.route_bias_gpu = Some(GpuBuffer::alloc(rt, byte_len.max(256))?);
        }
        if self.route_bias_ev.is_none() {
            self.route_bias_ev = Some(OwnedCuEvent::new_blocking(rt)?);
        }
        let mapped_now = self.expert_store.mapped_bytes();
        let rb_vram = self.route_bias_vram;
        let rb_file = -self.route_bias_file;
        let host = self.route_bias_host.as_mut().expect("route_bias_host");
        let dst = &mut host.as_bytes_mut()[..byte_len];
        for l in 0..nl {
            for e in 0..ne {
                let flat = l * ne + e;
                let val = if self.expert_ptrs_shadow[flat] != 0 {
                    rb_vram
                } else if let Ok(coord) = self.expert_store.locate(l, e)
                    && self.expert_store.is_chunk_mapped(coord.chunk_idx)
                {
                    0.0f32
                } else {
                    rb_file
                };
                dst[flat * 4..(flat + 1) * 4].copy_from_slice(&val.to_le_bytes());
            }
        }
        self.route_bias_last_mapped_bytes = mapped_now;
        Ok(byte_len)
    }

    pub fn sync_route_bias_to_gpu_async(
        &mut self,
        rt: &Arc<CudaRuntime>,
        stream: CuStream,
    ) -> Result<(), ModelError> {
        if !self.has_route_bias() {
            return Ok(());
        }
        if self.route_bias_in_flight {
            if let Some(ref ev) = self.route_bias_ev
                && !ev.query_ready()?
            {
                ev.synchronize()?;
            }
            self.route_bias_in_flight = false;
        }
        let rb_bytes = self.populate_route_bias_host(rt)?;
        let rb_host = self.route_bias_host.as_ref().expect("route_bias_host");
        let rb_gpu = self.route_bias_gpu.as_ref().expect("route_bias_gpu");
        rt.copy_htod_pinned_async(rb_gpu.dev_ptr(), rb_host, 0, rb_bytes, stream)?;
        if let Some(ref ev) = self.route_bias_ev {
            ev.record(stream)?;
            self.route_bias_in_flight = true;
        }
        Ok(())
    }

    pub fn sync_expert_ptrs_to_gpu(&mut self, rt: &Arc<CudaRuntime>) -> Result<(), ModelError> {
        self.drain_expert_ptrs_sync();
        self.refresh_expert_ptrs_shadow();
        let byte_len = self.expert_ptrs_shadow.len() * 8;
        if self.expert_ptrs_gpu.len() < byte_len {
            self.expert_ptrs_gpu = GpuBuffer::alloc(rt, byte_len.max(256))?;
        }
        if self.expert_ptrs_host.len() < byte_len {
            self.expert_ptrs_host = PinnedHostMmap::alloc_and_register(rt, byte_len.max(4096), 0)?;
        }
        let host_bytes = &mut self.expert_ptrs_host.as_bytes_mut()[..byte_len];
        for (i, &p) in self.expert_ptrs_shadow.iter().enumerate() {
            host_bytes[i * 8..(i + 1) * 8].copy_from_slice(&p.to_le_bytes());
        }
        self.expert_ptrs_gpu
            .copy_from_slice_sync(0, &self.expert_ptrs_host.as_bytes()[..byte_len])?;
        if self.has_route_bias() {
            let rb_bytes = self.populate_route_bias_host(rt)?;
            let rb_host = self.route_bias_host.as_ref().expect("route_bias_host");
            let rb_gpu = self.route_bias_gpu.as_ref().expect("route_bias_gpu");
            rb_gpu.copy_from_slice_sync(0, &rb_host.as_bytes()[..rb_bytes])?;
        }
        Ok(())
    }

    pub fn sync_expert_ptrs_to_gpu_async(
        &mut self,
        rt: &Arc<CudaRuntime>,
        stream: CuStream,
    ) -> Result<(), ModelError> {
        self.refresh_expert_ptrs_shadow();
        let byte_len = self.expert_ptrs_shadow.len() * 8;
        if self.expert_ptrs_in_flight {
            if !self.expert_ptrs_ev.query_ready()? {
                self.expert_ptrs_ev.synchronize()?;
            }
            self.expert_ptrs_in_flight = false;
        }
        if self.expert_ptrs_gpu.len() < byte_len {
            self.expert_ptrs_gpu = GpuBuffer::alloc(rt, byte_len.max(256))?;
        }
        if self.expert_ptrs_host.len() < byte_len {
            self.expert_ptrs_host = PinnedHostMmap::alloc_and_register(rt, byte_len.max(4096), 0)?;
        }
        let host_bytes = &mut self.expert_ptrs_host.as_bytes_mut()[..byte_len];
        for (i, &p) in self.expert_ptrs_shadow.iter().enumerate() {
            host_bytes[i * 8..(i + 1) * 8].copy_from_slice(&p.to_le_bytes());
        }
        rt.copy_htod_pinned_async(
            self.expert_ptrs_gpu.dev_ptr(),
            &self.expert_ptrs_host,
            0,
            byte_len,
            stream,
        )?;
        self.expert_ptrs_ev.record(stream)?;
        self.expert_ptrs_in_flight = true;
        if self.has_route_bias() {
            self.sync_route_bias_to_gpu_async(rt, stream)?;
        }
        Ok(())
    }

    pub fn reload_tables_to_gpu(&mut self, rt: &Arc<CudaRuntime>) -> Result<(), ModelError> {
        self.rate_descs_gpu = GpuBuffer::alloc(rt, self.rate_descs_bytes.len().max(256))?;
        self.rate_descs_gpu
            .copy_from_slice_sync(0, &self.rate_descs_bytes)?;
        self.rate_buckets_gpu = GpuBuffer::alloc(rt, self.rate_buckets_host.len().max(256))?;
        self.rate_buckets_gpu
            .copy_from_slice_sync(0, &self.rate_buckets_host)?;
        self.sync_expert_ptrs_to_gpu(rt)?;
        Ok(())
    }
}

pub fn serialize_rate_descs_le(descs: &[Ds41Exl3RateDesc]) -> Vec<u8> {
    let mut out = Vec::with_capacity(descs.len() * 48);
    for d in descs {
        out.extend_from_slice(&d.gate_trellis_off.to_le_bytes());
        out.extend_from_slice(&d.gate_suh_off.to_le_bytes());
        out.extend_from_slice(&d.gate_svh_off.to_le_bytes());
        out.extend_from_slice(&d.up_trellis_off.to_le_bytes());
        out.extend_from_slice(&d.up_suh_off.to_le_bytes());
        out.extend_from_slice(&d.up_svh_off.to_le_bytes());
        out.extend_from_slice(&d.down_trellis_off.to_le_bytes());
        out.extend_from_slice(&d.down_suh_off.to_le_bytes());
        out.extend_from_slice(&d.down_svh_off.to_le_bytes());
        out.extend_from_slice(&d.k2_gate.to_le_bytes());
        out.extend_from_slice(&d.k2_up.to_le_bytes());
        out.extend_from_slice(&d.k2_down.to_le_bytes());
        out.extend_from_slice(&d.pad.to_le_bytes());
        out.extend_from_slice(&d.total_bytes.to_le_bytes());
    }
    out
}

pub fn rate_desc_from_layout(layout: &Exl3ExpertLayout, k2: [u16; 3]) -> Ds41Exl3RateDesc {
    Ds41Exl3RateDesc {
        gate_trellis_off: layout.trellis[0] as u32,
        gate_suh_off: layout.suh[0] as u32,
        gate_svh_off: layout.svh[0] as u32,
        up_trellis_off: layout.trellis[1] as u32,
        up_suh_off: layout.suh[1] as u32,
        up_svh_off: layout.svh[1] as u32,
        down_trellis_off: layout.trellis[2] as u32,
        down_suh_off: layout.suh[2] as u32,
        down_svh_off: layout.svh[2] as u32,
        k2_gate: k2[0],
        k2_up: k2[1],
        k2_down: k2[2],
        pad: 0,
        total_bytes: layout.bytes as u32,
    }
}

pub fn write_f32_le(src: &[f32], dst: &mut [u8]) {
    for (i, &v) in src.iter().enumerate() {
        dst[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
    }
}

pub fn read_file_span_into(
    path: &Path,
    offset: u64,
    dst: &mut [u8],
    shared_uring: Option<&Arc<SharedUringDiskFallback>>,
) -> Result<(), ModelError> {
    if dst.is_empty() {
        return Ok(());
    }
    if let Some(uring) = shared_uring {
        let got = uring
            .read_exact_into(path, offset, dst)
            .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
        if got != dst.len() {
            return Err(ModelError::InvalidConfig(format!(
                "short shared_uring read from {}: got {got} expected {}",
                path.display(),
                dst.len()
            )));
        }
        return Ok(());
    }
    let f = File::open(path)?;
    f.read_exact_at(dst, offset)?;
    Ok(())
}

pub fn find_tensor<'a>(
    gguf: &'a GgufFile,
    candidates: &[&str],
) -> Result<&'a GgufTensorMeta, ModelError> {
    for &name in candidates {
        if let Some(t) = gguf.tensor_meta(name) {
            return Ok(t);
        }
    }
    Err(ModelError::MissingTensor(candidates.join(" | ")))
}

pub fn find_tensor_opt<'a>(gguf: &'a GgufFile, candidates: &[&str]) -> Option<&'a GgufTensorMeta> {
    for &name in candidates {
        if let Some(t) = gguf.tensor_meta(name) {
            return Some(t);
        }
    }
    None
}

pub fn dequant_q5_k_row_to_f32(packed: &[u8], k: usize, out: &mut [f32]) {
    assert!(k.is_multiple_of(256));
    assert_eq!(packed.len(), (k / 256) * 176);
    assert_eq!(out.len(), k);
    for sb in 0..(k / 256) {
        let blk = &packed[sb * 176..(sb + 1) * 176];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let qs = &blk[48..176];
        let mut is = 0usize;
        let mut u1 = 1u8;
        let mut u2 = 2u8;
        for j in (0..256).step_by(64) {
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d1 = d * (sc1 as f32);
            let min1 = dmin * (m1 as f32);
            let d2 = d * (sc2 as f32);
            let min2 = dmin * (m2 as f32);
            let ql = &qs[j / 2..j / 2 + 32];
            for l in 0..32 {
                let h1 = if (qh[l] & u1) != 0 { 16u8 } else { 0u8 };
                let h2 = if (qh[l] & u2) != 0 { 16u8 } else { 0u8 };
                let q1 = (ql[l] & 0x0f) | h1;
                let q2 = (ql[l] >> 4) | h2;
                out[sb * 256 + j + l] = d1 * (q1 as f32) - min1;
                out[sb * 256 + j + 32 + l] = d2 * (q2 as f32) - min2;
            }
            is += 2;
            u1 = u1.wrapping_shl(2);
            u2 = u2.wrapping_shl(2);
        }
    }
}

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

pub fn dequant_dense_row_to_f32(
    raw: &[u8],
    dtype: Ds41MatrixDType,
    cols: usize,
    dst: &mut [f32],
) -> Result<(), ModelError> {
    if dst.len() != cols {
        return Err(ModelError::ShapeMismatch(format!(
            "dequant_dense_row_to_f32 dst len {} != cols {cols}",
            dst.len()
        )));
    }
    match dtype {
        Ds41MatrixDType::F32 => {
            if raw.len() != cols * 4 {
                return Err(ModelError::ShapeMismatch(
                    "F32 row byte len mismatch".into(),
                ));
            }
            for (o, &c) in dst.iter_mut().zip(raw.as_chunks::<4>().0.iter()) {
                *o = f32::from_le_bytes(c);
            }
        }
        Ds41MatrixDType::Bf16 => {
            if raw.len() != cols * 2 {
                return Err(ModelError::ShapeMismatch(
                    "BF16 row byte len mismatch".into(),
                ));
            }
            for (o, &c) in dst.iter_mut().zip(raw.as_chunks::<2>().0.iter()) {
                *o = bf16_to_f32(u16::from_le_bytes(c));
            }
        }
        Ds41MatrixDType::F16 => {
            if raw.len() != cols * 2 {
                return Err(ModelError::ShapeMismatch(
                    "F16 row byte len mismatch".into(),
                ));
            }
            for (o, &c) in dst.iter_mut().zip(raw.as_chunks::<2>().0.iter()) {
                *o = f16_to_f32(u16::from_le_bytes(c));
            }
        }
        Ds41MatrixDType::Q8_0 => {
            let v = ds41_cpu_dequantize_q8_0_row(raw, cols);
            dst.copy_from_slice(&v);
        }
        Ds41MatrixDType::Q6K => {
            let v = ds41_cpu_dequantize_q6_k_row(raw, cols);
            dst.copy_from_slice(&v);
        }
        Ds41MatrixDType::Q5K => {
            dequant_q5_k_row_to_f32(raw, cols, dst);
        }
    }
    Ok(())
}

pub fn read_gguf_vec_f32(
    gguf: &GgufFile,
    path: &Path,
    info: &GgufTensorMeta,
    expected_elems: usize,
    shared_uring: Option<&Arc<SharedUringDiskFallback>>,
) -> Result<Vec<f32>, ModelError> {
    let elems: usize = info
        .shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| ModelError::InvalidConfig(format!("{} shape overflow", info.name)))?;
    if elems != expected_elems {
        return Err(ModelError::ShapeMismatch(format!(
            "{} expected {expected_elems} elements, got {elems} ({:?})",
            info.name, info.shape
        )));
    }
    let dtype = Ds41MatrixDType::from_gguf_type(info.ggml_type)?;
    let byte_len = dtype.row_bytes(elems)?;
    let (shard_path, file_off, _) = gguf.tensor_file_location(&info.name)?;
    let _ = path;
    let mut raw = vec![0u8; byte_len];
    read_file_span_into(shard_path, file_off, &mut raw, shared_uring)?;
    let mut out = vec![0.0f32; elems];
    dequant_dense_row_to_f32(&raw, dtype, elems, &mut out)?;
    Ok(out)
}

pub fn requant_q8_0_matrix_to_q6_k_parallel(
    raw_q8: &[u8],
    in_dim: usize,
    out_dim: usize,
) -> Vec<u8> {
    let q8_row = (in_dim / 32) * 34;
    let q6_row = (in_dim / 256) * 210;
    assert_eq!(raw_q8.len(), out_dim * q8_row);
    let mut out = vec![0u8; out_dim * q6_row];
    let n_threads = thread::available_parallelism()
        .map(|n| n.get().clamp(1, 16))
        .unwrap_or(4)
        .min(out_dim.max(1));
    if n_threads <= 1 || out_dim < 16 {
        for r in 0..out_dim {
            let f32_row =
                ds41_cpu_dequantize_q8_0_row(&raw_q8[r * q8_row..(r + 1) * q8_row], in_dim);
            let q6 = ds41_cpu_quantize_q6_k_row(&f32_row);
            out[r * q6_row..(r + 1) * q6_row].copy_from_slice(&q6);
        }
        return out;
    }
    let rows_per_chunk = out_dim.div_ceil(n_threads);
    thread::scope(|scope| {
        for (chunk_idx, dst_chunk) in out.chunks_mut(rows_per_chunk * q6_row).enumerate() {
            let r0 = chunk_idx * rows_per_chunk;
            let count = dst_chunk.len() / q6_row;
            let src_chunk = &raw_q8[r0 * q8_row..(r0 + count) * q8_row];
            scope.spawn(move || {
                for i in 0..count {
                    let f32_row = ds41_cpu_dequantize_q8_0_row(
                        &src_chunk[i * q8_row..(i + 1) * q8_row],
                        in_dim,
                    );
                    let q6 = ds41_cpu_quantize_q6_k_row(&f32_row);
                    dst_chunk[i * q6_row..(i + 1) * q6_row].copy_from_slice(&q6);
                }
            });
        }
    });
    out
}

const DENSE_READ_WAVE_BYTES: usize = 256 << 20;

struct DirectSlabJob {
    path: PathBuf,
    file_off: u64,
    byte_len: usize,
    dst_off: usize,
}

enum DenseTransformKind {
    RequantQ8ToQ6 {
        in_dim: usize,
        out_dim: usize,
        dst_bytes: usize,
    },
    DequantMatrixToF32 {
        dtype: Ds41MatrixDType,
        in_dim: usize,
        out_dim: usize,
    },
    VecToF32 {
        dtype: Ds41MatrixDType,
        elems: usize,
    },
    VecMulToF32 {
        q_dtype: Ds41MatrixDType,
        k_path: PathBuf,
        k_off: u64,
        k_bytes: usize,
        k_dtype: Ds41MatrixDType,
        elems: usize,
    },
}

struct DenseTransformJob {
    path: PathBuf,
    file_off: u64,
    src_bytes: usize,
    dst_off: usize,
    kind: DenseTransformKind,
}

struct DenseSlabPlanner {
    cursor: usize,
    direct_jobs: Vec<DirectSlabJob>,
    transform_jobs: Vec<DenseTransformJob>,
}

impl DenseSlabPlanner {
    fn new() -> Self {
        Self {
            cursor: 0,
            direct_jobs: Vec::new(),
            transform_jobs: Vec::new(),
        }
    }

    fn reserve(&mut self, byte_len: usize, min_bytes: usize) -> usize {
        let off = align_up(self.cursor, TENSOR_ALIGN);
        self.cursor = align_up(off + byte_len.max(min_bytes), TENSOR_ALIGN);
        off
    }

    fn plan_vec_f32(
        &mut self,
        gguf: &GgufFile,
        info: &GgufTensorMeta,
        expected_elems: usize,
    ) -> Result<Ds41GpuVecF32, ModelError> {
        let elems: usize = info
            .shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| ModelError::InvalidConfig(format!("{} shape overflow", info.name)))?;
        if elems != expected_elems {
            return Err(ModelError::ShapeMismatch(format!(
                "{} expected {expected_elems} elements, got {elems} ({:?})",
                info.name, info.shape
            )));
        }
        let dtype = Ds41MatrixDType::from_gguf_type(info.ggml_type)?;
        let src_bytes = dtype.row_bytes(elems)?;
        let (shard_path, file_off, _) = gguf.tensor_file_location(&info.name)?;
        let dst_bytes = expected_elems * 4;
        let off = self.reserve(dst_bytes, 4);
        if dtype == Ds41MatrixDType::F32 {
            self.direct_jobs.push(DirectSlabJob {
                path: shard_path.to_path_buf(),
                file_off,
                byte_len: src_bytes,
                dst_off: off,
            });
        } else {
            self.transform_jobs.push(DenseTransformJob {
                path: shard_path.to_path_buf(),
                file_off,
                src_bytes,
                dst_off: off,
                kind: DenseTransformKind::VecToF32 { dtype, elems },
            });
        }
        Ok(Ds41GpuVecF32 {
            ptr: off as u64,
            offset: off,
            len: expected_elems,
        })
    }

    fn plan_vec_mul_f32(
        &mut self,
        gguf: &GgufFile,
        q_info: &GgufTensorMeta,
        k_info: &GgufTensorMeta,
        expected_elems: usize,
    ) -> Result<Ds41GpuVecF32, ModelError> {
        let q_elems: usize = q_info
            .shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| ModelError::InvalidConfig(format!("{} shape overflow", q_info.name)))?;
        if q_elems != expected_elems {
            return Err(ModelError::ShapeMismatch(format!(
                "{} expected {expected_elems} elements, got {q_elems} ({:?})",
                q_info.name, q_info.shape
            )));
        }
        let k_elems: usize = k_info
            .shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| ModelError::InvalidConfig(format!("{} shape overflow", k_info.name)))?;
        if k_elems != expected_elems {
            return Err(ModelError::ShapeMismatch(format!(
                "{} expected {expected_elems} elements, got {k_elems} ({:?})",
                k_info.name, k_info.shape
            )));
        }
        let q_dtype = Ds41MatrixDType::from_gguf_type(q_info.ggml_type)?;
        let k_dtype = Ds41MatrixDType::from_gguf_type(k_info.ggml_type)?;
        let q_bytes = q_dtype.row_bytes(expected_elems)?;
        let k_bytes = k_dtype.row_bytes(expected_elems)?;
        let (q_path, q_off, _) = gguf.tensor_file_location(&q_info.name)?;
        let (k_path, k_off, _) = gguf.tensor_file_location(&k_info.name)?;
        let dst_bytes = expected_elems * 4;
        let off = self.reserve(dst_bytes, 4);
        self.transform_jobs.push(DenseTransformJob {
            path: q_path.to_path_buf(),
            file_off: q_off,
            src_bytes: q_bytes,
            dst_off: off,
            kind: DenseTransformKind::VecMulToF32 {
                q_dtype,
                k_path: k_path.to_path_buf(),
                k_off,
                k_bytes,
                k_dtype,
                elems: expected_elems,
            },
        });
        Ok(Ds41GpuVecF32 {
            ptr: off as u64,
            offset: off,
            len: expected_elems,
        })
    }

    fn plan_matrix(
        &mut self,
        gguf: &GgufFile,
        info: &GgufTensorMeta,
        expected_in: usize,
        expected_out: usize,
        allow_requant_q6k: bool,
        force_ds41_fmt: bool,
    ) -> Result<(Ds41GpuMatrix, Ds41DenseWeightFormat), ModelError> {
        let (in_dim, out_dim) = match info.shape.as_slice() {
            [ne0, ne1] => (*ne0, *ne1),
            [ne0, ne1, ne2] => (*ne0, (*ne1) * (*ne2)),
            other => {
                return Err(ModelError::ShapeMismatch(format!(
                    "{} expected 2D or 3D matrix, got {:?}",
                    info.name, other
                )));
            }
        };
        if in_dim != expected_in || out_dim != expected_out {
            return Err(ModelError::ShapeMismatch(format!(
                "{} expected [{expected_in}, {expected_out}], got [{in_dim}, {out_dim}] ({:?})",
                info.name, info.shape
            )));
        }
        let dtype = Ds41MatrixDType::from_gguf_type(info.ggml_type)?;
        let src_row_bytes = dtype.row_bytes(in_dim)?;
        let src_bytes = src_row_bytes.checked_mul(out_dim).ok_or_else(|| {
            ModelError::InvalidConfig(format!("{} byte size overflow", info.name))
        })?;
        let (shard_path, file_off, _) = gguf.tensor_file_location(&info.name)?;

        let do_requant =
            allow_requant_q6k && dtype == Ds41MatrixDType::Q8_0 && in_dim.is_multiple_of(256);

        if do_requant {
            let q6_row = (in_dim / 256) * 210;
            let dst_bytes = out_dim.checked_mul(q6_row).ok_or_else(|| {
                ModelError::InvalidConfig(format!("{} Q6_K size overflow", info.name))
            })?;
            let off = self.reserve(dst_bytes, TENSOR_ALIGN);
            self.transform_jobs.push(DenseTransformJob {
                path: shard_path.to_path_buf(),
                file_off,
                src_bytes,
                dst_off: off,
                kind: DenseTransformKind::RequantQ8ToQ6 {
                    in_dim,
                    out_dim,
                    dst_bytes,
                },
            });
            Ok((
                Ds41GpuMatrix {
                    ptr: off as u64,
                    offset: off,
                    byte_len: dst_bytes,
                    dtype: Ds41MatrixDType::Q6K,
                    in_dim,
                    out_dim,
                },
                Ds41DenseWeightFormat::Q6K,
            ))
        } else if force_ds41_fmt && dtype.as_ds41_dense_format().is_none() {
            let dst_bytes = in_dim
                .checked_mul(out_dim)
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| {
                    ModelError::InvalidConfig(format!("{} F32 size overflow", info.name))
                })?;
            let off = self.reserve(dst_bytes, TENSOR_ALIGN);
            self.transform_jobs.push(DenseTransformJob {
                path: shard_path.to_path_buf(),
                file_off,
                src_bytes,
                dst_off: off,
                kind: DenseTransformKind::DequantMatrixToF32 {
                    dtype,
                    in_dim,
                    out_dim,
                },
            });
            Ok((
                Ds41GpuMatrix {
                    ptr: off as u64,
                    offset: off,
                    byte_len: dst_bytes,
                    dtype: Ds41MatrixDType::F32,
                    in_dim,
                    out_dim,
                },
                Ds41DenseWeightFormat::F32,
            ))
        } else {
            let off = self.reserve(src_bytes, TENSOR_ALIGN);
            self.direct_jobs.push(DirectSlabJob {
                path: shard_path.to_path_buf(),
                file_off,
                byte_len: src_bytes,
                dst_off: off,
            });
            let fmt = dtype
                .as_ds41_dense_format()
                .unwrap_or(Ds41DenseWeightFormat::F32);
            Ok((
                Ds41GpuMatrix {
                    ptr: off as u64,
                    offset: off,
                    byte_len: src_bytes,
                    dtype,
                    in_dim,
                    out_dim,
                },
                fmt,
            ))
        }
    }
}

struct TransformJobRange {
    start: usize,
    len: usize,
    extra: Option<(usize, usize)>,
}

struct ReadTransformWave {
    raw_buf: Vec<u8>,
    job_ranges: Vec<TransformJobRange>,
}

fn read_transform_wave_direct(
    direct_pool: &DirectReadPool,
    wave: &[DenseTransformJob],
) -> Result<ReadTransformWave, ModelError> {
    let mut total_bytes = 0usize;
    let mut job_ranges = Vec::with_capacity(wave.len());
    for job in wave {
        let start = total_bytes;
        total_bytes += job.src_bytes;
        let extra = match job.kind {
            DenseTransformKind::VecMulToF32 { k_bytes, .. } => {
                let k_start = total_bytes;
                total_bytes += k_bytes;
                Some((k_start, k_bytes))
            }
            _ => None,
        };
        job_ranges.push(TransformJobRange {
            start,
            len: job.src_bytes,
            extra,
        });
    }
    let mut raw_buf = vec![0u8; total_bytes];
    {
        let mut reqs: Vec<(&Path, u64, &mut [u8])> = Vec::with_capacity(wave.len() + 4);
        let mut rest = raw_buf.as_mut_slice();
        for (job, range) in wave.iter().zip(job_ranges.iter()) {
            let (s1, tail1) = rest.split_at_mut(range.len);
            if range.len > 0 {
                reqs.push((job.path.as_path(), job.file_off, s1));
            }
            rest = tail1;
            if let (Some((_, k_len)), DenseTransformKind::VecMulToF32 { k_path, k_off, .. }) =
                (range.extra, &job.kind)
            {
                let (s2, tail2) = rest.split_at_mut(k_len);
                if k_len > 0 {
                    reqs.push((k_path.as_path(), *k_off, s2));
                }
                rest = tail2;
            }
        }
        reqs.sort_unstable_by(|a, b| a.0.cmp(b.0).then_with(|| a.1.cmp(&b.1)));
        let got = direct_pool
            .read_spans_parallel(&mut reqs, 24)
            .map_err(CudaError::from)?;
        if got != total_bytes {
            return Err(ModelError::InvalidConfig(format!(
                "short dense transform wave read: got {got} expected {total_bytes}"
            )));
        }
    }
    Ok(ReadTransformWave {
        raw_buf,
        job_ranges,
    })
}

fn transform_wave_parallel(
    wave: &[DenseTransformJob],
    data: &ReadTransformWave,
) -> Result<Vec<(usize, Vec<u8>)>, ModelError> {
    let mut outputs: Vec<(usize, Vec<u8>)> = Vec::with_capacity(wave.len());
    for job in wave {
        let out_len = match job.kind {
            DenseTransformKind::RequantQ8ToQ6 { dst_bytes, .. } => dst_bytes,
            DenseTransformKind::DequantMatrixToF32 {
                in_dim, out_dim, ..
            } => in_dim * out_dim * 4,
            DenseTransformKind::VecToF32 { elems, .. }
            | DenseTransformKind::VecMulToF32 { elems, .. } => elems * 4,
        };
        outputs.push((job.dst_off, vec![0u8; out_len]));
    }

    struct RequantChunk<'a> {
        src: &'a [u8],
        dst: &'a mut [u8],
        in_dim: usize,
        q8_row: usize,
        q6_row: usize,
    }

    let mut requant_chunks: Vec<RequantChunk<'_>> = Vec::new();
    for ((job, range), (_, out_vec)) in wave
        .iter()
        .zip(data.job_ranges.iter())
        .zip(outputs.iter_mut())
    {
        let raw = &data.raw_buf[range.start..range.start + range.len];
        let extra = range.extra;
        match job.kind {
            DenseTransformKind::RequantQ8ToQ6 {
                in_dim, out_dim, ..
            } => {
                let q8_row = (in_dim / 32) * 34;
                let q6_row = (in_dim / 256) * 210;
                let chunk_rows = 64usize.min(out_dim.max(1));
                let mut r0 = 0usize;
                for dst_chunk in out_vec.chunks_mut(chunk_rows * q6_row) {
                    let count = dst_chunk.len() / q6_row;
                    let src_chunk = &raw[r0 * q8_row..(r0 + count) * q8_row];
                    requant_chunks.push(RequantChunk {
                        src: src_chunk,
                        dst: dst_chunk,
                        in_dim,
                        q8_row,
                        q6_row,
                    });
                    r0 += count;
                }
            }
            DenseTransformKind::DequantMatrixToF32 {
                dtype,
                in_dim,
                out_dim,
            } => {
                let src_row_bytes = dtype.row_bytes(in_dim)?;
                let mut row_f32 = vec![0.0f32; in_dim];
                for r in 0..out_dim {
                    dequant_dense_row_to_f32(
                        &raw[r * src_row_bytes..(r + 1) * src_row_bytes],
                        dtype,
                        in_dim,
                        &mut row_f32,
                    )?;
                    write_f32_le(&row_f32, &mut out_vec[r * in_dim * 4..(r + 1) * in_dim * 4]);
                }
            }
            DenseTransformKind::VecToF32 { dtype, elems } => {
                let mut vals = vec![0.0f32; elems];
                dequant_dense_row_to_f32(raw, dtype, elems, &mut vals)?;
                write_f32_le(&vals, out_vec);
            }
            DenseTransformKind::VecMulToF32 {
                q_dtype,
                k_dtype,
                elems,
                ..
            } => {
                let (k_start, k_len) = extra.expect("VecMulToF32 k range present");
                let k_raw = &data.raw_buf[k_start..k_start + k_len];
                let mut qv = vec![0.0f32; elems];
                let mut kv = vec![0.0f32; elems];
                dequant_dense_row_to_f32(raw, q_dtype, elems, &mut qv)?;
                dequant_dense_row_to_f32(k_raw, k_dtype, elems, &mut kv)?;
                for i in 0..elems {
                    qv[i] *= kv[i];
                }
                write_f32_le(&qv, out_vec);
            }
        }
    }

    if !requant_chunks.is_empty() {
        let n_threads = thread::available_parallelism()
            .map(|n| n.get().clamp(1, 16))
            .unwrap_or(4)
            .min(requant_chunks.len());
        if n_threads <= 1 {
            for ch in requant_chunks {
                let count = ch.dst.len() / ch.q6_row;
                for i in 0..count {
                    let f32_row = ds41_cpu_dequantize_q8_0_row(
                        &ch.src[i * ch.q8_row..(i + 1) * ch.q8_row],
                        ch.in_dim,
                    );
                    let q6 = ds41_cpu_quantize_q6_k_row(&f32_row);
                    ch.dst[i * ch.q6_row..(i + 1) * ch.q6_row].copy_from_slice(&q6);
                }
            }
        } else {
            let per_worker = requant_chunks.len().div_ceil(n_threads);
            let mut rest = requant_chunks.as_mut_slice();
            thread::scope(|scope| {
                while !rest.is_empty() {
                    let take = rest.len().min(per_worker);
                    let (bucket, tail) = rest.split_at_mut(take);
                    rest = tail;
                    scope.spawn(move || {
                        for ch in bucket {
                            let count = ch.dst.len() / ch.q6_row;
                            for i in 0..count {
                                let f32_row = ds41_cpu_dequantize_q8_0_row(
                                    &ch.src[i * ch.q8_row..(i + 1) * ch.q8_row],
                                    ch.in_dim,
                                );
                                let q6 = ds41_cpu_quantize_q6_k_row(&f32_row);
                                ch.dst[i * ch.q6_row..(i + 1) * ch.q6_row].copy_from_slice(&q6);
                            }
                        }
                    });
                }
            });
        }
    }

    Ok(outputs)
}

pub fn load_trunk_dense_gpu(
    rt: &Arc<CudaRuntime>,
    gguf: &GgufFile,
    gguf_path: &Path,
    meta: &DeepSeek41GgufMeta,
    dense_requant_q6k: bool,
    direct_pool: &DirectReadPool,
) -> Result<Ds41TrunkDenseGpu, ModelError> {
    let _ = gguf_path;
    let mut b = DenseSlabPlanner::new();
    let d = meta.hidden_size;
    let hc = meta.hc_count;
    let nh = meta.num_attention_heads;
    let dh = meta.head_dim;
    let rq = meta.q_lora_rank;
    let og = meta.o_groups;
    let ol = meta.o_lora_rank;
    let ogd = (nh * dh) / og;
    let ih = meta.indexer_heads;
    let id = meta.indexer_head_dim;
    let ne = meta.num_experts;
    let nff_sh = meta.num_shared_experts.max(1) * meta.moe_intermediate_size;
    let hc_mix_cols = meta.hc_mix_dim();

    let out_norm_info = find_tensor(gguf, &["output_norm.weight", "model.norm.weight"])?;
    let output_norm = b.plan_vec_f32(gguf, out_norm_info, d)?;

    let out_w_info = find_tensor(gguf, &["output.weight", "lm_head.weight"])?;
    let (output_weight, _) = b.plan_matrix(gguf, out_w_info, d, meta.vocab_size, false, false)?;

    let mut layers = Vec::with_capacity(meta.num_layers);
    for l in 0..meta.num_layers {
        let pfx = format!("blk.{l}");
        let hc_attn_info = find_tensor(gguf, &[&format!("{pfx}.hc_attn_fn.weight")])?;
        let (hc_attn_fn, _) =
            b.plan_matrix(gguf, hc_attn_info, hc * d, hc_mix_cols, false, false)?;
        let hc_attn_base_info = find_tensor(gguf, &[&format!("{pfx}.hc_attn_base.weight")])?;
        let hc_attn_base = b.plan_vec_f32(gguf, hc_attn_base_info, hc_mix_cols)?;
        let hc_attn_scale_info = find_tensor(gguf, &[&format!("{pfx}.hc_attn_scale.weight")])?;
        let hc_attn_scale = b.plan_vec_f32(gguf, hc_attn_scale_info, 3)?;

        let hc_ffn_info = find_tensor(gguf, &[&format!("{pfx}.hc_ffn_fn.weight")])?;
        let (hc_ffn_fn, _) = b.plan_matrix(gguf, hc_ffn_info, hc * d, hc_mix_cols, false, false)?;
        let hc_ffn_base_info = find_tensor(gguf, &[&format!("{pfx}.hc_ffn_base.weight")])?;
        let hc_ffn_base = b.plan_vec_f32(gguf, hc_ffn_base_info, hc_mix_cols)?;
        let hc_ffn_scale_info = find_tensor(gguf, &[&format!("{pfx}.hc_ffn_scale.weight")])?;
        let hc_ffn_scale = b.plan_vec_f32(gguf, hc_ffn_scale_info, 3)?;

        let attn_norm_info = find_tensor(gguf, &[&format!("{pfx}.attn_norm.weight")])?;
        let attn_norm = b.plan_vec_f32(gguf, attn_norm_info, d)?;
        let ffn_norm_info = find_tensor(gguf, &[&format!("{pfx}.ffn_norm.weight")])?;
        let ffn_norm = b.plan_vec_f32(gguf, ffn_norm_info, d)?;

        let q_a_info = find_tensor(gguf, &[&format!("{pfx}.attn_q_a.weight")])?;
        let (attn_q_a, _) = b.plan_matrix(gguf, q_a_info, d, rq, dense_requant_q6k, false)?;
        let q_a_norm_info = find_tensor(gguf, &[&format!("{pfx}.attn_q_a_norm.weight")])?;
        let attn_q_a_norm = b.plan_vec_f32(gguf, q_a_norm_info, rq)?;

        let q_b_info = find_tensor(gguf, &[&format!("{pfx}.attn_q_b.weight")])?;
        let (attn_q_b, _) = b.plan_matrix(gguf, q_b_info, rq, nh * dh, dense_requant_q6k, false)?;

        let kv_info = find_tensor(
            gguf,
            &[
                &format!("{pfx}.attn_kv.weight"),
                &format!("{pfx}.attn_kv_a_mqa.weight"),
            ],
        )?;
        let (attn_kv, _) = b.plan_matrix(gguf, kv_info, d, dh, dense_requant_q6k, false)?;
        let kv_norm_info = find_tensor(gguf, &[&format!("{pfx}.attn_kv_a_norm.weight")])?;
        let attn_kv_a_norm = b.plan_vec_f32(gguf, kv_norm_info, dh)?;

        let attn_sinks = if let Some(sinks_info) =
            find_tensor_opt(gguf, &[&format!("{pfx}.attn_sinks.weight")])
        {
            Some(b.plan_vec_f32(gguf, sinks_info, nh)?)
        } else {
            None
        };

        let wo_a_info = find_tensor(gguf, &[&format!("{pfx}.attn_output_a.weight")])?;
        let (attn_wo_a, attn_wo_a_format) =
            b.plan_matrix(gguf, wo_a_info, ogd, og * ol, dense_requant_q6k, true)?;

        let wo_b_info = find_tensor(gguf, &[&format!("{pfx}.attn_output_b.weight")])?;
        let (attn_output_b, _) =
            b.plan_matrix(gguf, wo_b_info, og * ol, d, dense_requant_q6k, false)?;

        let ratio = meta.compress_ratios[l];
        let is_kv_src = meta.kv_sources.contains(&l);
        let is_idx_src = meta.index_sources.contains(&l);

        let (comp_kv, comp_gate, comp_norm, idx_k, idx_k_norm) = if is_kv_src {
            let ckv_info = find_tensor(gguf, &[&format!("{pfx}.attn_compressor_kv.weight")])?;
            let (ckv, _) = b.plan_matrix(gguf, ckv_info, d, dh, dense_requant_q6k, false)?;
            let cgate = if ratio == 2 {
                let cg_info = find_tensor(gguf, &[&format!("{pfx}.attn_compressor_gate.weight")])?;
                Some(
                    b.plan_matrix(gguf, cg_info, d, dh, dense_requant_q6k, false)?
                        .0,
                )
            } else {
                None
            };
            let cn_info = find_tensor(gguf, &[&format!("{pfx}.attn_compressor_norm.weight")])?;
            let cnorm = b.plan_vec_f32(gguf, cn_info, dh)?;
            let ik_info = find_tensor(gguf, &[&format!("{pfx}.indexer.attn_k.weight")])?;
            let (ik, _) = b.plan_matrix(gguf, ik_info, dh, id, dense_requant_q6k, false)?;
            let ikn_info = find_tensor(gguf, &[&format!("{pfx}.indexer.k_norm.weight")])?;
            let ikn = b.plan_vec_f32(gguf, ikn_info, id)?;
            (Some(ckv), cgate, Some(cnorm), Some(ik), Some(ikn))
        } else {
            (None, None, None, None, None)
        };

        let (idx_q_b, idx_proj) = if is_idx_src && ratio > 0 {
            let iqb_info = find_tensor(gguf, &[&format!("{pfx}.indexer.attn_q_b.weight")])?;
            let (iqb, _) = b.plan_matrix(gguf, iqb_info, rq, ih * id, dense_requant_q6k, false)?;
            let ip_info = find_tensor(gguf, &[&format!("{pfx}.indexer.proj.weight")])?;
            let (ip, _) = b.plan_matrix(gguf, ip_info, d, ih, false, false)?;
            (Some(iqb), Some(ip))
        } else {
            (None, None)
        };

        let gate_inp_info = find_tensor(gguf, &[&format!("{pfx}.ffn_gate_inp.weight")])?;
        let (ffn_gate_inp, _) = b.plan_matrix(gguf, gate_inp_info, d, ne, false, false)?;
        let exp_probs_b =
            if let Some(ep_info) = find_tensor_opt(gguf, &[&format!("{pfx}.exp_probs_b.bias")]) {
                Some(b.plan_vec_f32(gguf, ep_info, ne)?)
            } else {
                None
            };
        let exp_probs_b_vl = if let Some(epvl_info) =
            find_tensor_opt(gguf, &[&format!("{pfx}.exp_probs_b_vl.bias")])
        {
            Some(b.plan_vec_f32(gguf, epvl_info, ne)?)
        } else {
            None
        };

        let sh_gate_info = find_tensor(gguf, &[&format!("{pfx}.ffn_gate_shexp.weight")])?;
        let (ffn_gate_shexp, _) =
            b.plan_matrix(gguf, sh_gate_info, d, nff_sh, dense_requant_q6k, false)?;
        let sh_up_info = find_tensor(gguf, &[&format!("{pfx}.ffn_up_shexp.weight")])?;
        let (ffn_up_shexp, _) =
            b.plan_matrix(gguf, sh_up_info, d, nff_sh, dense_requant_q6k, false)?;
        let sh_down_info = find_tensor(gguf, &[&format!("{pfx}.ffn_down_shexp.weight")])?;
        let (ffn_down_shexp, _) =
            b.plan_matrix(gguf, sh_down_info, nff_sh, d, dense_requant_q6k, false)?;

        let (engram_kv, engram_wqk) = if meta.engram_layers.contains(&l) {
            let ekv_info = find_tensor(
                gguf,
                &[
                    &format!("{pfx}.engram_kv.weight"),
                    &format!("{pfx}.engram_wkv.weight"),
                ],
            )?;
            let (ekv, _) = b.plan_matrix(
                gguf,
                ekv_info,
                meta.engram_cols() * meta.engram_head_dim,
                (hc + 1) * d,
                dense_requant_q6k,
                false,
            )?;
            let ewqk = if let Some(gate_info) =
                find_tensor_opt(gguf, &[&format!("{pfx}.engram_gate.weight")])
            {
                b.plan_vec_f32(gguf, gate_info, hc * d)?
            } else {
                let qn_info = find_tensor(
                    gguf,
                    &[
                        &format!("{pfx}.engram_q_norm.weight"),
                        &format!("{pfx}.engram_q.weight"),
                    ],
                )?;
                let kn_info = find_tensor(
                    gguf,
                    &[
                        &format!("{pfx}.engram_k_norm.weight"),
                        &format!("{pfx}.engram_k.weight"),
                    ],
                )?;
                b.plan_vec_mul_f32(gguf, qn_info, kn_info, hc * d)?
            };
            (Some(ekv), Some(ewqk))
        } else {
            (None, None)
        };

        layers.push(Ds41LayerDenseGpu {
            hc_attn_fn,
            hc_attn_base,
            hc_attn_scale,
            hc_ffn_fn,
            hc_ffn_base,
            hc_ffn_scale,
            attn_norm,
            ffn_norm,
            attn_q_a,
            attn_q_a_norm,
            attn_q_b,
            attn_kv,
            attn_kv_a_norm,
            attn_sinks,
            attn_wo_a,
            attn_wo_a_format,
            attn_output_b,
            comp_kv,
            comp_gate,
            comp_norm,
            idx_k,
            idx_k_norm,
            idx_q_b,
            idx_proj,
            ffn_gate_inp,
            exp_probs_b,
            exp_probs_b_vl,
            ffn_gate_shexp,
            ffn_up_shexp,
            ffn_down_shexp,
            engram_kv,
            engram_wqk,
        });
    }

    let slab_bytes = b.cursor.max(TENSOR_ALIGN);
    let mut slab_host =
        HostMmapBuffer::alloc(slab_bytes.max(DIRECT_IO_ALIGN), 0).map_err(CudaError::from)?;
    if slab_bytes >= (8 << 20) {
        slab_host.prefault_write_parallel(4);
    }

    if !b.direct_jobs.is_empty() {
        b.direct_jobs.sort_unstable_by_key(|j| j.dst_off);
        let mut reqs: Vec<(&Path, u64, &mut [u8])> = Vec::with_capacity(b.direct_jobs.len());
        let mut rest = &mut slab_host.as_mut_slice()[..slab_bytes];
        let mut base = 0usize;
        for job in &b.direct_jobs {
            if job.byte_len == 0 {
                continue;
            }
            let skip = job.dst_off - base;
            let (_, after_skip) = rest.split_at_mut(skip);
            let (dst_slice, tail) = after_skip.split_at_mut(job.byte_len);
            rest = tail;
            base = job.dst_off + job.byte_len;
            reqs.push((job.path.as_path(), job.file_off, dst_slice));
        }
        reqs.sort_unstable_by(|a, b_item| a.0.cmp(b_item.0).then_with(|| a.1.cmp(&b_item.1)));
        let mut idx = 0usize;
        while idx < reqs.len() {
            let mut end = idx;
            let mut wave_bytes = 0usize;
            while end < reqs.len() {
                let sz = reqs[end].2.len();
                if end > idx && wave_bytes + sz > DENSE_READ_WAVE_BYTES {
                    break;
                }
                wave_bytes += sz;
                end += 1;
            }
            let got = direct_pool
                .read_spans_parallel(&mut reqs[idx..end], 24)
                .map_err(CudaError::from)?;
            if got != wave_bytes {
                return Err(ModelError::InvalidConfig(format!(
                    "short direct dense read wave: got {got} expected {wave_bytes}"
                )));
            }
            idx = end;
        }
    }

    if !b.transform_jobs.is_empty() {
        b.transform_jobs.sort_unstable_by(|x, y| {
            x.path
                .cmp(&y.path)
                .then_with(|| x.file_off.cmp(&y.file_off))
        });
        let mut wave_ranges: Vec<(usize, usize)> = Vec::new();
        let mut idx = 0usize;
        while idx < b.transform_jobs.len() {
            let mut end = idx;
            let mut wave_bytes = 0usize;
            while end < b.transform_jobs.len() {
                let extra = match b.transform_jobs[end].kind {
                    DenseTransformKind::VecMulToF32 { k_bytes, .. } => k_bytes,
                    _ => 0,
                };
                let sz = b.transform_jobs[end].src_bytes + extra;
                if end > idx && wave_bytes + sz > DENSE_READ_WAVE_BYTES {
                    break;
                }
                wave_bytes += sz;
                end += 1;
            }
            wave_ranges.push((idx, end));
            idx = end;
        }

        let mut cur_data = read_transform_wave_direct(
            direct_pool,
            &b.transform_jobs[wave_ranges[0].0..wave_ranges[0].1],
        )?;
        for w in 0..wave_ranges.len() {
            let (s0, e0) = wave_ranges[w];
            let cur_wave = &b.transform_jobs[s0..e0];
            let (outputs_res, next_res) = if w + 1 < wave_ranges.len() {
                let (s1, e1) = wave_ranges[w + 1];
                let next_wave = &b.transform_jobs[s1..e1];
                thread::scope(|scope| {
                    let read_handle =
                        scope.spawn(|| read_transform_wave_direct(direct_pool, next_wave));
                    let out_r = transform_wave_parallel(cur_wave, &cur_data);
                    let nxt_r = match read_handle.join() {
                        Ok(r) => r,
                        Err(_) => Err(ModelError::InvalidConfig(
                            "dense wave prefetch thread panicked".into(),
                        )),
                    };
                    (out_r, Some(nxt_r))
                })
            } else {
                (transform_wave_parallel(cur_wave, &cur_data), None)
            };
            let outputs = outputs_res?;
            let slab_mut = &mut slab_host.as_mut_slice()[..slab_bytes];
            for (dst_off, bytes) in outputs {
                slab_mut[dst_off..dst_off + bytes.len()].copy_from_slice(&bytes);
            }
            if let Some(nxt_r) = next_res {
                cur_data = nxt_r?;
            }
        }
    }

    let slab = GpuBuffer::alloc(rt, slab_bytes)?;
    slab.copy_from_slice_sync(0, &slab_host.as_slice()[..slab_bytes])?;
    drop(slab_host);

    let mut out = Ds41TrunkDenseGpu {
        slab: GpuBuffer::empty(rt),
        slab_bytes,
        output_norm,
        output_weight,
        layers,
    };
    out.rebase(slab);
    Ok(out)
}

#[derive(Debug, Clone, Copy)]
pub struct Ds41DecodeScratchSlice {
    pub q8_ptr: CuDevicePtr,
    pub q8_bytes: usize,
    pub splitk_ptr: CuDevicePtr,
    pub splitk_bytes: usize,
}

pub fn quantize_decode_x_q8_1(
    stream: CuStream,
    ds41: &DeepSeekV4Kernels,
    x_f32: CuDevicePtr,
    total_rows: usize,
    k: usize,
    apply_fp8_fake_quant: bool,
    scr: Ds41DecodeScratchSlice,
) -> Result<(), ModelError> {
    if total_rows == 0 || k == 0 {
        return Ok(());
    }
    ds41.launch_quantize_x_q8_1(
        stream,
        Ds41QuantizeXQ81Params {
            x: x_f32,
            q8_scratch: scr.q8_ptr,
            q8_scratch_bytes: scr.q8_bytes,
            total_rows: total_rows as u32,
            k: k as u32,
            apply_fp8_fake_quant,
        },
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn launch_grouped_wo_a_decode(
    stream: CuStream,
    ds41: &DeepSeekV4Kernels,
    o_in: CuDevicePtr,
    wo_a_ptr: CuDevicePtr,
    w_format: Ds41DenseWeightFormat,
    oa_out: CuDevicePtr,
    num_tokens: usize,
    o_groups: usize,
    ogd: usize,
    o_lora: usize,
    attn_o_fp8: bool,
    decode_scr: Option<Ds41DecodeScratchSlice>,
) -> Result<(), ModelError> {
    if num_tokens == 0 || o_groups == 0 || ogd == 0 || o_lora == 0 {
        return Ok(());
    }
    if num_tokens <= 8
        && let Some(dscr) = decode_scr
    {
        let total_rows = num_tokens.saturating_mul(o_groups);
        let q8_needed = ds41_q8_1_scratch_offsets(total_rows, ogd).1;
        match w_format {
            Ds41DenseWeightFormat::Q6K if ogd.is_multiple_of(256) && q8_needed <= dscr.q8_bytes => {
                quantize_decode_x_q8_1(stream, ds41, o_in, total_rows, ogd, attn_o_fp8, dscr)?;
                ds41.launch_gemv_q6_k_q8_1(
                    stream,
                    Ds41GemvQ81Params {
                        q8_scratch: dscr.q8_ptr,
                        q8_scratch_bytes: dscr.q8_bytes,
                        w: wo_a_ptr,
                        y: oa_out,
                        splitk_scratch: Some(dscr.splitk_ptr),
                        splitk_scratch_bytes: dscr.splitk_bytes,
                        m: num_tokens as u32,
                        o_groups: o_groups as u32,
                        o_lora: o_lora as u32,
                        k: ogd as u32,
                    },
                )?;
                return Ok(());
            }
            Ds41DenseWeightFormat::Q8_0 if ogd.is_multiple_of(32) && q8_needed <= dscr.q8_bytes => {
                quantize_decode_x_q8_1(stream, ds41, o_in, total_rows, ogd, attn_o_fp8, dscr)?;
                ds41.launch_gemv_q8_0_q8_1(
                    stream,
                    Ds41GemvQ81Params {
                        q8_scratch: dscr.q8_ptr,
                        q8_scratch_bytes: dscr.q8_bytes,
                        w: wo_a_ptr,
                        y: oa_out,
                        splitk_scratch: Some(dscr.splitk_ptr),
                        splitk_scratch_bytes: dscr.splitk_bytes,
                        m: num_tokens as u32,
                        o_groups: o_groups as u32,
                        o_lora: o_lora as u32,
                        k: ogd as u32,
                    },
                )?;
                return Ok(());
            }
            Ds41DenseWeightFormat::F32
            | Ds41DenseWeightFormat::Bf16
            | Ds41DenseWeightFormat::F16
                if !attn_o_fp8 =>
            {
                let dt = match w_format {
                    Ds41DenseWeightFormat::F32 => DType::F32,
                    Ds41DenseWeightFormat::Bf16 => DType::Bf16,
                    Ds41DenseWeightFormat::F16 => DType::F16,
                    _ => unreachable!(),
                };
                ds41.launch_gemv_bf16_f16_splitk(
                    stream,
                    Ds41GemvFloatSplitKParams {
                        x: o_in,
                        w: wo_a_ptr,
                        y: oa_out,
                        splitk_scratch: Some(dscr.splitk_ptr),
                        splitk_scratch_bytes: dscr.splitk_bytes,
                        m: num_tokens as u32,
                        o_groups: o_groups as u32,
                        o_lora: o_lora as u32,
                        k: ogd as u32,
                        w_dtype: dt,
                    },
                )?;
                return Ok(());
            }
            _ => {}
        }
    }
    ds41.launch_grouped_wo_a(
        stream,
        Ds41GroupedWoAParams {
            o_in,
            wo_a: wo_a_ptr,
            oa_out,
            num_tokens: num_tokens as u32,
            o_groups: o_groups as u32,
            ogd: ogd as u32,
            o_lora: o_lora as u32,
            attn_o_fp8,
            w_format,
        },
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn launch_dense_linear_with_q8_1(
    stream: CuStream,
    ds41: &DeepSeekV4Kernels,
    sm89: &Sm89Kernels,
    gemm: &NvrtcGemmBackend,
    x_already_quantized: bool,
    x_f32: CuDevicePtr,
    w: Ds41GpuMatrix,
    y_f32: CuDevicePtr,
    num_tokens: usize,
    decode_scr: Option<Ds41DecodeScratchSlice>,
    dequant_bf16_scratch: Option<(CuDevicePtr, usize)>,
) -> Result<(), ModelError> {
    if num_tokens == 0 || w.in_dim == 0 || w.out_dim == 0 {
        return Ok(());
    }
    if num_tokens <= 8 {
        match w.dtype {
            Ds41MatrixDType::F32 | Ds41MatrixDType::Bf16 | Ds41MatrixDType::F16 => {
                let dt = match w.dtype {
                    Ds41MatrixDType::F32 => DType::F32,
                    Ds41MatrixDType::Bf16 => DType::Bf16,
                    Ds41MatrixDType::F16 => DType::F16,
                    _ => unreachable!(),
                };
                ds41.launch_gemv_bf16_f16_splitk(
                    stream,
                    Ds41GemvFloatSplitKParams {
                        x: x_f32,
                        w: w.ptr,
                        y: y_f32,
                        splitk_scratch: decode_scr.map(|s| s.splitk_ptr),
                        splitk_scratch_bytes: decode_scr.map_or(0, |s| s.splitk_bytes),
                        m: num_tokens as u32,
                        o_groups: 1,
                        o_lora: w.out_dim as u32,
                        k: w.in_dim as u32,
                        w_dtype: dt,
                    },
                )?;
                return Ok(());
            }
            Ds41MatrixDType::Q6K if w.in_dim.is_multiple_of(256) => {
                if let Some(dscr) = decode_scr
                    && ds41_q8_1_scratch_offsets(num_tokens, w.in_dim).1 <= dscr.q8_bytes
                {
                    if !x_already_quantized {
                        quantize_decode_x_q8_1(
                            stream, ds41, x_f32, num_tokens, w.in_dim, false, dscr,
                        )?;
                    }
                    ds41.launch_gemv_q6_k_q8_1(
                        stream,
                        Ds41GemvQ81Params {
                            q8_scratch: dscr.q8_ptr,
                            q8_scratch_bytes: dscr.q8_bytes,
                            w: w.ptr,
                            y: y_f32,
                            splitk_scratch: Some(dscr.splitk_ptr),
                            splitk_scratch_bytes: dscr.splitk_bytes,
                            m: num_tokens as u32,
                            o_groups: 1,
                            o_lora: w.out_dim as u32,
                            k: w.in_dim as u32,
                        },
                    )?;
                    return Ok(());
                }
            }
            Ds41MatrixDType::Q8_0 if w.in_dim.is_multiple_of(32) => {
                if let Some(dscr) = decode_scr
                    && ds41_q8_1_scratch_offsets(num_tokens, w.in_dim).1 <= dscr.q8_bytes
                {
                    if !x_already_quantized {
                        quantize_decode_x_q8_1(
                            stream, ds41, x_f32, num_tokens, w.in_dim, false, dscr,
                        )?;
                    }
                    ds41.launch_gemv_q8_0_q8_1(
                        stream,
                        Ds41GemvQ81Params {
                            q8_scratch: dscr.q8_ptr,
                            q8_scratch_bytes: dscr.q8_bytes,
                            w: w.ptr,
                            y: y_f32,
                            splitk_scratch: Some(dscr.splitk_ptr),
                            splitk_scratch_bytes: dscr.splitk_bytes,
                            m: num_tokens as u32,
                            o_groups: 1,
                            o_lora: w.out_dim as u32,
                            k: w.in_dim as u32,
                        },
                    )?;
                    return Ok(());
                }
            }
            _ => {}
        }
    }
    launch_dense_linear_f32(
        stream,
        ds41,
        sm89,
        gemm,
        x_f32,
        w,
        y_f32,
        num_tokens,
        dequant_bf16_scratch,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn launch_dense_linear_f32(
    stream: CuStream,
    ds41: &DeepSeekV4Kernels,
    sm89: &Sm89Kernels,
    gemm: &NvrtcGemmBackend,
    x_f32: CuDevicePtr,
    w: Ds41GpuMatrix,
    y_f32: CuDevicePtr,
    num_tokens: usize,
    dequant_bf16_scratch: Option<(CuDevicePtr, usize)>,
) -> Result<(), ModelError> {
    if num_tokens == 0 || w.in_dim == 0 || w.out_dim == 0 {
        return Ok(());
    }
    if num_tokens <= 8 {
        match w.dtype {
            Ds41MatrixDType::F32 | Ds41MatrixDType::Bf16 | Ds41MatrixDType::F16 => {
                let dt = match w.dtype {
                    Ds41MatrixDType::F32 => DType::F32,
                    Ds41MatrixDType::Bf16 => DType::Bf16,
                    Ds41MatrixDType::F16 => DType::F16,
                    _ => unreachable!(),
                };
                ds41.launch_gemv_bf16_f16_splitk(
                    stream,
                    Ds41GemvFloatSplitKParams {
                        x: x_f32,
                        w: w.ptr,
                        y: y_f32,
                        splitk_scratch: None,
                        splitk_scratch_bytes: 0,
                        m: num_tokens as u32,
                        o_groups: 1,
                        o_lora: w.out_dim as u32,
                        k: w.in_dim as u32,
                        w_dtype: dt,
                    },
                )?;
                return Ok(());
            }
            Ds41MatrixDType::Q8_0 if w.in_dim.is_multiple_of(32) => {
                sm89.launch_gemv_q8_0(
                    stream,
                    Sm89GemvParams {
                        x: x_f32,
                        w: w.ptr,
                        y: y_f32,
                        m: num_tokens as u32,
                        n: w.out_dim as u32,
                        k: w.in_dim as u32,
                        x_dtype: DType::F32,
                        y_dtype: DType::F32,
                    },
                )?;
                return Ok(());
            }
            Ds41MatrixDType::Q6K if w.in_dim.is_multiple_of(256) => {
                sm89.launch_gemv_q6_k(
                    stream,
                    Sm89GemvParams {
                        x: x_f32,
                        w: w.ptr,
                        y: y_f32,
                        m: num_tokens as u32,
                        n: w.out_dim as u32,
                        k: w.in_dim as u32,
                        x_dtype: DType::F32,
                        y_dtype: DType::F32,
                    },
                )?;
                return Ok(());
            }
            Ds41MatrixDType::Q5K if w.in_dim.is_multiple_of(256) => {
                sm89.launch_gemv_q5_k(
                    stream,
                    Sm89GemvParams {
                        x: x_f32,
                        w: w.ptr,
                        y: y_f32,
                        m: num_tokens as u32,
                        n: w.out_dim as u32,
                        k: w.in_dim as u32,
                        x_dtype: DType::F32,
                        y_dtype: DType::F32,
                    },
                )?;
                return Ok(());
            }
            _ => {}
        }
    }

    if w.dtype == Ds41MatrixDType::F32 && !w.in_dim.is_multiple_of(32) {
        gemm.matmul_ex(
            stream,
            GemmExOp {
                m: num_tokens,
                n: w.out_dim,
                k: w.in_dim,
                a: x_f32,
                b: w.ptr,
                c: y_f32,
                d: y_f32,
                a_dtype: DType::F32,
                b_dtype: DType::F32,
                c_dtype: DType::F32,
                d_dtype: DType::F32,
                trans_a: false,
                trans_b: true,
                alpha: 1.0,
                beta: 0.0,
                a_scale: None,
                b_scale: None,
                d_scale: None,
            },
        )?;
        return Ok(());
    }

    if let Some(fmt) = w.dtype.as_ds41_dense_format() {
        let req_align = if fmt == Ds41DenseWeightFormat::Q6K {
            256
        } else {
            32
        };
        if w.in_dim.is_multiple_of(req_align) {
            ds41.launch_grouped_wo_a(
                stream,
                Ds41GroupedWoAParams {
                    o_in: x_f32,
                    wo_a: w.ptr,
                    oa_out: y_f32,
                    num_tokens: num_tokens as u32,
                    o_groups: 1,
                    ogd: w.in_dim as u32,
                    o_lora: w.out_dim as u32,
                    attn_o_fp8: false,
                    w_format: fmt,
                },
            )?;
            return Ok(());
        }
    }

    if w.dtype == Ds41MatrixDType::Q5K {
        let mut t0 = 0usize;
        while t0 < num_tokens {
            let take = (num_tokens - t0).min(8);
            sm89.launch_gemv_q5_k(
                stream,
                Sm89GemvParams {
                    x: x_f32 + (t0 * w.in_dim * 4) as u64,
                    w: w.ptr,
                    y: y_f32 + (t0 * w.out_dim * 4) as u64,
                    m: take as u32,
                    n: w.out_dim as u32,
                    k: w.in_dim as u32,
                    x_dtype: DType::F32,
                    y_dtype: DType::F32,
                },
            )?;
            t0 += take;
        }
        return Ok(());
    }

    if let Some((scr_ptr, scr_bytes)) = dequant_bf16_scratch
        && (w.dtype == Ds41MatrixDType::Bf16 || w.dtype == Ds41MatrixDType::F16)
    {
        let _ = (
            scr_ptr,
            scr_bytes,
            Sm89DequantParams {
                w: w.ptr,
                dst: scr_ptr,
                row_start: 0,
                num_rows: 0,
                k: 0,
                dst_f16: false,
            },
        );
    }

    let mut t0 = 0usize;
    while t0 < num_tokens {
        let take = (num_tokens - t0).min(8);
        let p = Sm89GemvParams {
            x: x_f32 + (t0 * w.in_dim * 4) as u64,
            w: w.ptr,
            y: y_f32 + (t0 * w.out_dim * 4) as u64,
            m: take as u32,
            n: w.out_dim as u32,
            k: w.in_dim as u32,
            x_dtype: DType::F32,
            y_dtype: DType::F32,
        };
        match w.dtype {
            Ds41MatrixDType::Bf16 => sm89.launch_gemv_bf16(stream, p)?,
            Ds41MatrixDType::F16 => sm89.launch_gemv_f16(stream, p)?,
            other => {
                return Err(ModelError::UnsupportedArch(format!(
                    "unsupported dense matrix layout {other:?} [{}, {}]",
                    w.in_dim, w.out_dim
                )));
            }
        }
        t0 += take;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn apply_lora_if_present(
    stream: CuStream,
    ds41: &DeepSeekV4Kernels,
    lora_set: &Ds41GpuLoraSet,
    layer: usize,
    target: DenseLoraTarget,
    x_f32: CuDevicePtr,
    y_f32: CuDevicePtr,
    num_tokens: usize,
) -> Result<(), ModelError> {
    if num_tokens == 0 {
        return Ok(());
    }
    let Some(entry) = lora_set.get(layer, target) else {
        return Ok(());
    };
    ds41.launch_dense_lora_add_f32(
        stream,
        Ds41DenseLoraAddParams {
            x: x_f32,
            lora_a: entry.a_ptr,
            lora_b: entry.b_ptr,
            y: y_f32,
            num_tokens: num_tokens as u32,
            in_features: entry.in_features as u32,
            out_features: entry.out_features as u32,
            rank: entry.rank as u32,
            scale: 1.0,
        },
    )?;
    Ok(())
}

pub struct ArenaAndExpertsInit {
    pub vram_broker: Arc<VramBroker>,
    pub is_shared_vram_broker: bool,
    pub vram_owner_id: ArenaOwnerId,
    pub vram_vmm: BrokeredVmmArena,
    pub arena: TwoSidedSuperblockArena,
    pub arena_superblock_bytes: usize,
    pub experts: Ds41HybridExperts,
    pub host_broker_reg: Option<HostBrokerRegistration>,
    pub warm_dense_bundle: Arc<WarmRamBundle>,
    pub is_demoted: Arc<AtomicBool>,
}

#[allow(clippy::too_many_arguments)]
pub fn init_arena_and_hybrid_experts(
    rt: &Arc<CudaRuntime>,
    opts: &DeepSeekV4LoadOptions,
    meta: &DeepSeek41GgufMeta,
    pack: Arc<Exl3PackFile>,
    direct_pool: Arc<DirectReadPool>,
    token_embd_host_bytes: usize,
    vision_host_bytes: usize,
    scratch_pinned_host_bytes: usize,
    phase_profile: &mut DeepSeekV4PhaseProfile,
) -> Result<ArenaAndExpertsInit, ModelError> {
    if pack.header.n_layers != meta.num_layers
        || pack.header.n_experts != meta.num_experts
        || pack.header.n_embd != meta.hidden_size
        || pack.header.n_ff != meta.moe_intermediate_size
    {
        return Err(ModelError::ShapeMismatch(format!(
            "EXL3 pack header ({}L, {}E, {}D, {}FF) does not match GGUF ({}L, {}E, {}D, {}FF)",
            pack.header.n_layers,
            pack.header.n_experts,
            pack.header.n_embd,
            pack.header.n_ff,
            meta.num_layers,
            meta.num_experts,
            meta.hidden_size,
            meta.moe_intermediate_size
        )));
    }

    let mirror = match opts.exl3_mirror {
        Some(ref mp) => Some(Arc::new(Exl3ExpertMirrorFile::open(mp, &pack)?)),
        None => None,
    };

    let max_blob_bytes = pack
        .rate_classes
        .iter()
        .map(|rc| rc.layout.bytes)
        .max()
        .ok_or_else(|| ModelError::InvalidConfig("EXL3 pack has no rate classes".into()))?;
    if max_blob_bytes == 0 || !max_blob_bytes.is_multiple_of(TENSOR_ALIGN) {
        return Err(ModelError::InvalidConfig(format!(
            "EXL3 max_blob_bytes {max_blob_bytes} must be non-zero and 256B-aligned"
        )));
    }

    let mut rate_descs_host = Vec::with_capacity(pack.rate_classes.len());
    let mut bell_rate_classes = Vec::with_capacity(pack.rate_classes.len());
    let mut bucket_map: HashMap<u32, u8> = HashMap::with_capacity(pack.rate_classes.len());
    for (idx, rc) in pack.rate_classes.iter().enumerate() {
        let idx_u8 = u8::try_from(idx)
            .map_err(|_| ModelError::InvalidConfig("EXL3 rate_classes count exceeds u8".into()))?;
        bucket_map.insert(rc.rate_bucket, idx_u8);
        rate_descs_host.push(rate_desc_from_layout(&rc.layout, rc.k2));
        let brc =
            Exl3RateClassBell::from_dims_k2(meta.hidden_size, meta.moe_intermediate_size, rc.k2)
                .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
        bell_rate_classes.push(brc);
    }
    let rate_descs_bytes = serialize_rate_descs_le(&rate_descs_host);

    let total_experts = meta.num_layers * meta.num_experts;
    let mut buckets_vec = Vec::with_capacity(total_experts);
    for l in 0..meta.num_layers {
        for e in 0..meta.num_experts {
            let spec = pack.layout_table.expert_spec(l, e).ok_or_else(|| {
                ModelError::InvalidConfig(format!("missing EXL3 expert_spec ({l}, {e})"))
            })?;
            let b_idx = *bucket_map.get(&spec.rate_bucket).ok_or_else(|| {
                ModelError::InvalidConfig(format!("unknown EXL3 rate_bucket {}", spec.rate_bucket))
            })?;
            buckets_vec.push(b_idx);
        }
    }
    let rate_buckets_host: Arc<[u8]> = Arc::from(buckets_vec);

    let rank_order: Vec<(usize, usize)> = if let Some(ref rp) = opts.rank_path {
        read_expert_rank_bin_checked(rp, Some(meta.num_layers), Some(meta.num_experts))?
    } else {
        let mut order = Vec::with_capacity(total_experts);
        for eid in 0..meta.num_experts {
            for l in 0..meta.num_layers {
                order.push((l, eid));
            }
        }
        order
    };

    let mut slot_weights = vec![1u32; meta.num_layers];
    let top_quarter = (rank_order.len() / 4).max(meta.num_layers);
    for &(l, _) in rank_order.iter().take(top_quarter) {
        if l < slot_weights.len() {
            slot_weights[l] = slot_weights[l].saturating_add(1);
        }
    }

    let (vram_broker, is_shared_vram_broker) = match opts.vram_broker {
        Some(ref b) => (Arc::clone(b), true),
        None => (
            VramBroker::new(
                rt,
                VramBrokerConfig {
                    budget_bytes: None,
                    headroom_bytes: opts.vram_headroom_bytes as usize,
                    slab_bytes: VRAM_BROKER_SLAB_BYTES,
                    enforce_live_headroom: false,
                },
            )?,
            false,
        ),
    };
    let slab_bytes = vram_broker.slab_bytes();
    let arena_superblock_bytes = slab_bytes;
    if max_blob_bytes > arena_superblock_bytes {
        return Err(ModelError::InvalidConfig(format!(
            "EXL3 max_blob_bytes {max_blob_bytes} exceeds VMM slab_bytes {arena_superblock_bytes}"
        )));
    }

    let slots_per_sb = (arena_superblock_bytes / max_blob_bytes).max(1);
    let max_expert_sbs = total_experts.div_ceil(slots_per_sb);
    let kv_max_bytes: usize = meta
        .kv_sources
        .iter()
        .map(|&src_l| {
            let r = meta.compress_ratios.get(src_l).copied().unwrap_or(1).max(1);
            let rows = opts.max_context_len.div_ceil(r);
            let comp_row = (meta.head_dim / 16) * 9;
            let idxk_row = (meta.indexer_head_dim / 32) * 17;
            rows.saturating_mul(comp_row.saturating_add(idxk_row))
        })
        .fold(0usize, usize::saturating_add)
        .saturating_mul(opts.max_slots.max(1));
    let kv_max_sbs = kv_max_bytes.div_ceil(slab_bytes).max(2);
    let desired_cap_slabs = if let Some(max_b) = opts.max_vram_arena_bytes {
        (max_b / slab_bytes).max(1)
    } else {
        (max_expert_sbs + kv_max_sbs).max(2)
    };
    let broker_max = vram_broker.max_slabs().max(1);
    let reserve_slabs = desired_cap_slabs.min(broker_max).max(1);
    let live_slabs = usable_live_vmm_slabs(rt, &vram_broker, reserve_slabs)?;

    struct VramOwnerGuard {
        broker: Arc<VramBroker>,
        owner_id: ArenaOwnerId,
        armed: bool,
    }
    impl Drop for VramOwnerGuard {
        fn drop(&mut self) {
            if self.armed {
                self.broker.unregister_owner(self.owner_id);
            }
        }
    }

    let vram_owner_id = vram_broker.register_owner("deepseek-v4");
    let mut owner_guard = VramOwnerGuard {
        broker: Arc::clone(&vram_broker),
        owner_id: vram_owner_id,
        armed: true,
    };
    let mut vram_vmm = vram_broker.create_arena(vram_owner_id, reserve_slabs * slab_bytes)?;

    let kv_top_idx = reserve_slabs - 1;
    vram_vmm.map_slab(kv_top_idx)?;
    let expert_target_slabs = live_slabs.saturating_sub(1).min(kv_top_idx);
    let mut mapped_expert_slabs = 0usize;
    for idx in 0..expert_target_slabs {
        match vram_vmm.map_slab(idx) {
            Ok(_) => mapped_expert_slabs += 1,
            Err(CudaError::OutOfArena) => break,
            Err(e) => {
                let _ = vram_vmm.unmap_all();
                return Err(ModelError::Cuda(e));
            }
        }
    }

    let mut arena = TwoSidedSuperblockArena::new(
        vram_vmm.base_ptr(),
        vram_vmm.reserved_bytes(),
        arena_superblock_bytes,
    );

    let max_cache_slots = opts
        .expert_cache_slots
        .unwrap_or(mapped_expert_slabs * slots_per_sb)
        .min(mapped_expert_slabs * slots_per_sb)
        .min(total_experts);
    let sbs_to_use = if max_cache_slots == 0 {
        0
    } else {
        max_cache_slots
            .div_ceil(slots_per_sb)
            .min(mapped_expert_slabs)
    };
    let per_layer_slots = caldera_kv::allocate_weighted_slots(
        max_cache_slots.min(sbs_to_use * slots_per_sb),
        meta.num_experts,
        &slot_weights,
    );
    let mut expert_cache =
        ExpertCacheBank::with_layer_slots(meta.num_experts, &per_layer_slots, K_VICTIM_HALF_LIFE);
    if sbs_to_use > 0 {
        for (layer, &cnt) in per_layer_slots.iter().enumerate() {
            let _ = cnt;
            let _ = layer;
        }
        expert_cache.allocate_striped_slots_from_arena(
            &mut arena,
            max_blob_bytes,
            &slot_weights,
        )?;
        while arena.expert_hi > sbs_to_use {
            let drop_n = arena.expert_hi - sbs_to_use;
            let _ = expert_cache.shrink_top_superblocks(&mut arena, drop_n);
        }
    }

    let mut seeded_slots: Vec<SeededSlot> = Vec::new();
    let mut vram_resident_mask = vec![false; total_experts];
    if expert_cache.total_slots() > 0 {
        let mut per_layer_ranked: Vec<Vec<usize>> = vec![Vec::new(); meta.num_layers];
        let mut seen_in_rank = vec![false; total_experts];
        for &(l, e) in &rank_order {
            if l < meta.num_layers
                && e < meta.num_experts
                && !seen_in_rank[l * meta.num_experts + e]
            {
                seen_in_rank[l * meta.num_experts + e] = true;
                per_layer_ranked[l].push(e);
            }
        }
        for (l, ranked) in per_layer_ranked.iter_mut().enumerate() {
            for e in 0..meta.num_experts {
                if !seen_in_rank[l * meta.num_experts + e] {
                    ranked.push(e);
                }
            }
        }
        let seeded = expert_cache.seed_from_layer_profiles(&per_layer_ranked);
        for s in seeded {
            vram_resident_mask[s.layer * meta.num_experts + s.expert_id] = true;
            seeded_slots.push(s);
        }
    }

    let host_chunk_bytes = align_up(max_blob_bytes, 4096);
    let disk_fallback = Arc::new(Exl3DiskFallback::open(
        Arc::clone(&pack),
        mirror,
        direct_pool,
        max_blob_bytes,
    )?);
    let expert_store = Arc::new(HostVmmExpertStore::new(
        rt,
        meta.num_layers,
        meta.num_experts,
        max_blob_bytes,
        host_chunk_bytes,
    )?);

    let expert_ptrs_host =
        PinnedHostMmap::alloc_and_register(rt, (total_experts * 8).max(4096), 0)?;
    let expert_ptrs_ev = OwnedCuEvent::new_blocking(rt)?;

    let has_route_bias = opts.route_bias != 0.0 || opts.route_bias_file != 0.0;
    let (route_bias_gpu, route_bias_host, route_bias_ev) = if has_route_bias {
        (
            Some(GpuBuffer::alloc(rt, (total_experts * 4).max(256))?),
            Some(PinnedHostMmap::alloc_and_register(
                rt,
                (total_experts * 4).max(4096),
                0,
            )?),
            Some(OwnedCuEvent::new_blocking(rt)?),
        )
    } else {
        (None, None, None)
    };

    let accounted_pinned = token_embd_host_bytes
        .saturating_add(vision_host_bytes)
        .saturating_add(scratch_pinned_host_bytes)
        .saturating_add(expert_ptrs_host.len())
        .saturating_add(route_bias_host.as_ref().map_or(0, PinnedHostMmap::len));
    let (existing_broker_bytes, broker_max_ram) = if let Some(ref hb) = opts.host_broker {
        hb.notify_model_load_burst(Duration::from_secs(5));
        (hb.snapshot().total_tracked_bytes(), hb.max_ram_override())
    } else {
        (0usize, None)
    };
    let eff_max_ram = match (opts.max_ram_bytes, broker_max_ram) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
    let snap = read_mem_snapshot();
    let mut budget = RamBudgetController::new(eff_max_ram);
    budget.chunk_bytes = host_chunk_bytes.max(4096) as u64;
    let load_reserve = budget.load_reserve_bytes(&snap);
    let raw_avail_cap =
        usize::try_from(budget.initial_budget_bytes(&snap, u64::MAX / 2)).unwrap_or(usize::MAX);
    let hysteresis_bytes = if opts.host_broker.is_some() {
        (128usize << 20).min(raw_avail_cap / 8)
    } else {
        0usize
    };
    let host_budget_bytes: usize = raw_avail_cap
        .saturating_sub(
            accounted_pinned
                .saturating_add(existing_broker_bytes)
                .saturating_add(hysteresis_bytes),
        )
        .min(expert_store.reserved_bytes());
    let max_host_chunks = host_budget_bytes / host_chunk_bytes;
    let mut chunks_to_seed: Vec<(usize, usize, usize)> = Vec::new();
    let mut chunk_queued = vec![false; total_experts];
    for &(l, e) in &rank_order {
        if chunks_to_seed.len() >= max_host_chunks {
            break;
        }
        let flat = l * meta.num_experts + e;
        if flat >= total_experts || chunk_queued[flat] {
            continue;
        }
        if opts.arena_skip_resident && vram_resident_mask[flat] {
            continue;
        }
        let coord = expert_store.locate(l, e)?;
        chunk_queued[flat] = true;
        chunks_to_seed.push((coord.chunk_idx, l, e));
    }
    if chunks_to_seed.len() < max_host_chunks {
        for l in 0..meta.num_layers {
            for e in 0..meta.num_experts {
                if chunks_to_seed.len() >= max_host_chunks {
                    break;
                }
                let flat = l * meta.num_experts + e;
                if chunk_queued[flat] || (opts.arena_skip_resident && vram_resident_mask[flat]) {
                    continue;
                }
                let coord = expert_store.locate(l, e)?;
                chunk_queued[flat] = true;
                chunks_to_seed.push((coord.chunk_idx, l, e));
            }
        }
    }

    if !chunks_to_seed.is_empty() {
        let mut spans = Vec::with_capacity(chunks_to_seed.len());
        for &(chunk_idx, l, e) in &chunks_to_seed {
            let entry = pack.expert_entry(l, e).ok_or_else(|| {
                ModelError::InvalidConfig(format!("EXL3 expert ({l}, {e}) out of bounds"))
            })?;
            spans.push(DirectExpertSpan {
                chunk_idx,
                file_offset: entry.off,
                payload_bytes: entry.bytes as usize,
            });
        }
        let primary_path = pack
            .path
            .as_deref()
            .ok_or_else(|| ModelError::InvalidConfig("Exl3PackFile has no file path".into()))?;
        let _ = load_host_vmm_direct_spans(
            rt,
            primary_path,
            &expert_store,
            &spans,
            &budget,
            load_reserve,
        )?;
    }

    if !seeded_slots.is_empty() {
        seed_expert_cache_to_vram(
            rt,
            &expert_store,
            disk_fallback.as_ref(),
            seeded_slots,
            max_blob_bytes,
        )?;
    }
    disk_fallback.reset_stats();

    let payload_elems = (DS41_BELL_MAX_TASKS * 2 * meta.hidden_size).max(8192);
    let bell_ctrl =
        MappedBellBuffer::allocate(rt, std::mem::size_of::<BellControlBlock>().max(4096))?;
    let bell_payload = MappedBellBuffer::allocate(rt, payload_elems * 4)?;
    let bell_kind = BellExpertKind::Exl3Swiglu {
        swiglu_limit: pack.header.swiglu_limit,
        rate_classes: bell_rate_classes,
        expert_buckets: Arc::clone(&rate_buckets_host),
        experts_per_layer: meta.num_experts,
    };
    let shared_bell = resolve_or_spawn_shared_bell(opts.shared_bell.as_ref(), None, None)?;
    let reg = register_store_on_shared_bell_with_kind(
        &shared_bell,
        &bell_ctrl,
        &bell_payload,
        Arc::clone(&expert_store),
        Arc::clone(&disk_fallback) as Arc<dyn HostExpertDiskFallback>,
        false,
        bell_kind,
    )?;
    let bell = Ds41BellDispatcher {
        reg,
        _ctrl: bell_ctrl,
        _payload: bell_payload,
        payload_elems,
        seq: 0,
    };

    let rate_descs_gpu = GpuBuffer::alloc(rt, rate_descs_bytes.len().max(256))?;
    rate_descs_gpu.copy_from_slice_sync(0, &rate_descs_bytes)?;
    let rate_buckets_gpu = GpuBuffer::alloc(rt, rate_buckets_host.len().max(256))?;
    rate_buckets_gpu.copy_from_slice_sync(0, &rate_buckets_host)?;
    let expert_ptrs_gpu = GpuBuffer::alloc(rt, (total_experts * 8).max(256))?;

    let promo_comp_ev = OwnedCuEvent::new_blocking(rt)?;

    let mut experts = Ds41HybridExperts {
        pack,
        max_blob_bytes,
        host_chunk_bytes,
        rate_descs_host,
        rate_descs_bytes,
        rate_descs_gpu,
        rate_buckets_host,
        rate_buckets_gpu,
        expert_ptrs_gpu,
        expert_ptrs_host,
        expert_ptrs_ev,
        expert_ptrs_in_flight: false,
        expert_ptrs_shadow: vec![0u64; total_experts],
        route_bias_vram: opts.route_bias,
        route_bias_file: opts.route_bias_file,
        route_bias_gpu,
        route_bias_host,
        route_bias_ev,
        route_bias_in_flight: false,
        route_bias_last_mapped_bytes: usize::MAX,
        layer_calls: vec![0u64; meta.num_layers],
        last_miss_step: vec![0u64; total_experts],
        rank_order,
        slot_weights,
        expert_cache,
        expert_store: Arc::clone(&expert_store),
        disk_fallback: Arc::clone(&disk_fallback),
        bell,
        promo_comp_ev,
        in_flight_promotions: Vec::new(),
        total_hits: 0,
        total_misses: 0,
        decode_hits: 0,
        decode_misses: 0,
        decode_hit_experts: 0,
        decode_pcie_experts: 0,
        decode_cpu_experts: 0,
        decode_fileg_experts: 0,
        decode_readback_ns: 0,
        decode_pcie_ns: 0,
        decode_cpu_ns: 0,
        decode_fileg_ns: 0,
        layer_decode_vram_hits: vec![0u64; meta.num_layers],
        layer_decode_ram_hits: vec![0u64; meta.num_layers],
        layer_decode_disk_misses: vec![0u64; meta.num_layers],
        layer_total_vram_hits: vec![0u64; meta.num_layers],
        layer_total_ram_hits: vec![0u64; meta.num_layers],
        layer_total_disk_misses: vec![0u64; meta.num_layers],
        layer_disk_fallback_ns: vec![0u64; meta.num_layers],
        layer_evictions: vec![0u64; meta.num_layers],
    };
    experts.sync_expert_ptrs_to_gpu(rt)?;

    let warm_dense_bundle = WarmRamBundle::new_immutable(rt);
    let is_demoted = Arc::new(AtomicBool::new(false));
    let host_broker_reg = if let Some(ref hb) = opts.host_broker {
        let alive = Arc::new(AtomicBool::new(true));
        if accounted_pinned > 0
            && let Ok(pos) = isize::try_from(accounted_pinned)
        {
            hb.record_accounted_bytes(EvictionTier::AccountedPinned, pos);
        }
        let warm_id = hb.register_client(
            EvictionTier::WarmRamStandby,
            "deepseek-v4-warm-shadow",
            Arc::new(WarmShadowEvictor::new(Arc::clone(&warm_dense_bundle))),
        );
        let store_id = hb.register_client(
            EvictionTier::HostExpertVmm,
            "deepseek-v4-cold-experts",
            Arc::new(HostExpertStoreEvictor::new(
                Arc::clone(&expert_store),
                Arc::clone(&disk_fallback) as Arc<dyn HostExpertDiskFallback>,
                expert_store.mapped_bytes(),
                Arc::clone(&is_demoted),
                Arc::clone(&alive),
                None,
            )),
        );
        Some(HostBrokerRegistration::new(
            Arc::clone(hb),
            vec![warm_id, store_id],
            accounted_pinned,
            alive,
        ))
    } else {
        None
    };

    phase_profile.arena_reserved_bytes = vram_vmm.reserved_bytes();
    phase_profile.arena_mapped_bytes = vram_vmm.mapped_bytes();
    phase_profile.arena_superblock_bytes = arena_superblock_bytes;
    phase_profile.vram_expert_slots = experts.expert_cache.total_slots();
    phase_profile.host_expert_bytes = expert_store.mapped_bytes();
    phase_profile.token_embd_host_bytes = token_embd_host_bytes;
    phase_profile.vision_host_bytes = vision_host_bytes;

    owner_guard.armed = false;
    Ok(ArenaAndExpertsInit {
        vram_broker,
        is_shared_vram_broker,
        vram_owner_id,
        vram_vmm,
        arena,
        arena_superblock_bytes,
        experts,
        host_broker_reg,
        warm_dense_bundle,
        is_demoted,
    })
}

pub fn open_engram_if_configured(
    meta: &DeepSeek41GgufMeta,
    opts: &DeepSeekV4LoadOptions,
) -> Result<Option<DeepSeek41EngramReader>, ModelError> {
    if opts.engram_paths.is_empty() || meta.engram_layers.is_empty() {
        return Ok(None);
    }
    let reader = DeepSeek41EngramReader::open_with_options(
        meta.clone(),
        &opts.engram_paths,
        4,
        16_384,
        opts.shared_uring.clone(),
        opts.engram_hot_path.as_deref(),
    )
    .map_err(|e: FormatError| ModelError::Format(e))?;
    Ok(Some(reader))
}

#[cfg(test)]
mod tests {
    use super::*;
    use caldera_cpu::{f32_to_bf16, f32_to_f16};
    use std::fs;

    fn pack_q8_0_row(vals: &[f32]) -> Vec<u8> {
        assert!(vals.len().is_multiple_of(32));
        let mut out = Vec::with_capacity((vals.len() / 32) * 34);
        for blk in vals.as_chunks::<32>().0 {
            let max_abs = blk.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let d = if max_abs > 0.0 { max_abs / 127.0 } else { 0.0 };
            let d16 = f32_to_f16(d);
            let d_real = f16_to_f32(d16);
            out.extend_from_slice(&d16.to_le_bytes());
            for &v in blk {
                let q = if d_real > 0.0 {
                    (v / d_real).round().clamp(-127.0, 127.0) as i8
                } else {
                    0i8
                };
                out.push(q as u8);
            }
        }
        out
    }

    #[test]
    fn host_token_embd_demand_lru_matches_pinned_across_f16_q8_0_and_q6k() {
        let Ok(rt) = CudaRuntime::new(0) else {
            return;
        };
        let direct_pool = DirectReadPool::with_workers_arc(4).expect("direct pool");
        let vocab_size = 24usize;
        let hidden_size = 256usize;
        let header_pad = 137u64;

        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next_f = || -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((seed >> 40) as f32) / 16777216.0) * 2.0 - 1.0
        };

        let mut rows_f32 = vec![0.0f32; vocab_size * hidden_size];
        for v in &mut rows_f32 {
            *v = next_f() * 1.5;
        }

        let cases: [(Ds41MatrixDType, Vec<u8>); 4] = [
            (Ds41MatrixDType::F16, {
                let mut b = Vec::with_capacity(vocab_size * hidden_size * 2);
                for &v in &rows_f32 {
                    b.extend_from_slice(&f32_to_f16(v).to_le_bytes());
                }
                b
            }),
            (Ds41MatrixDType::Bf16, {
                let mut b = Vec::with_capacity(vocab_size * hidden_size * 2);
                for &v in &rows_f32 {
                    b.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
                }
                b
            }),
            (Ds41MatrixDType::Q8_0, {
                let mut b = Vec::new();
                for r in 0..vocab_size {
                    b.extend_from_slice(&pack_q8_0_row(
                        &rows_f32[r * hidden_size..(r + 1) * hidden_size],
                    ));
                }
                b
            }),
            (Ds41MatrixDType::Q6K, {
                let mut b = Vec::new();
                for r in 0..vocab_size {
                    b.extend_from_slice(&ds41_cpu_quantize_q6_k_row(
                        &rows_f32[r * hidden_size..(r + 1) * hidden_size],
                    ));
                }
                b
            }),
        ];

        let query_batches: [&[u32]; 3] = [
            &[0, 5, 19, 5, 23, 1],
            &[2, 3, 4, 6, 7, 8, 9, 10, 11, 12],
            &[23, 19, 0, 12, 5, 15, 20, 2],
        ];

        for (ci, (dtype, payload)) in cases.into_iter().enumerate() {
            let row_bytes = dtype.row_bytes(hidden_size).expect("row_bytes");
            assert_eq!(payload.len(), vocab_size * row_bytes);
            let mut file_bytes = vec![0x5au8; header_pad as usize + payload.len() + 19];
            file_bytes[header_pad as usize..header_pad as usize + payload.len()]
                .copy_from_slice(&payload);
            let path = std::env::temp_dir().join(format!(
                "caldera_ds41_embd_parity_{}_{}.bin",
                std::process::id(),
                ci
            ));
            fs::write(&path, &file_bytes).expect("write test embd");

            let pinned_uring = HostTokenEmbd::load_from_file_span(
                &rt, &path, header_pad, vocab_size, row_bytes, 0,
            )
            .expect("load pinned via uring");
            let pinned_pool = HostTokenEmbd::load_from_file_span_with_pool(
                &rt,
                &path,
                header_pad,
                vocab_size,
                row_bytes,
                0,
                &direct_pool,
            )
            .expect("load pinned via pool");
            let demand = HostTokenEmbd::open_demand_lru_from_file_span_with_pool(
                &path,
                header_pad,
                vocab_size,
                row_bytes,
                4,
                Arc::clone(&direct_pool),
            )
            .expect("open demand lru");
            assert!(!pinned_uring.is_demand_paged());
            assert!(!pinned_pool.is_demand_paged());
            assert!(demand.is_demand_paged());
            assert_eq!(demand.host_bytes(), 4 * row_bytes);

            for batch in query_batches {
                let mut ref_batch = vec![0.0f32; batch.len() * hidden_size];
                let mut pool_batch = vec![0.0f32; batch.len() * hidden_size];
                let mut demand_batch = vec![0.0f32; batch.len() * hidden_size];
                decode_ds41_token_embd_rows(
                    &pinned_uring,
                    dtype,
                    hidden_size,
                    batch,
                    &mut ref_batch,
                )
                .expect("decode pinned uring batch");
                decode_ds41_token_embd_rows(
                    &pinned_pool,
                    dtype,
                    hidden_size,
                    batch,
                    &mut pool_batch,
                )
                .expect("decode pinned pool batch");
                decode_ds41_token_embd_rows(&demand, dtype, hidden_size, batch, &mut demand_batch)
                    .expect("decode demand batch");
                assert_eq!(pool_batch, ref_batch, "dtype={dtype:?} pool vs uring");
                assert_eq!(demand_batch, ref_batch, "dtype={dtype:?} demand vs pinned");

                for (i, &tok) in batch.iter().enumerate() {
                    let mut single_pinned = vec![0.0f32; hidden_size];
                    let mut single_demand = vec![0.0f32; hidden_size];
                    decode_ds41_token_embd_row(
                        &pinned_pool,
                        dtype,
                        hidden_size,
                        tok,
                        &mut single_pinned,
                    )
                    .expect("single pinned");
                    decode_ds41_token_embd_row(
                        &demand,
                        dtype,
                        hidden_size,
                        tok,
                        &mut single_demand,
                    )
                    .expect("single demand");
                    assert_eq!(single_demand, single_pinned);
                    assert_eq!(
                        single_demand.as_slice(),
                        &ref_batch[i * hidden_size..(i + 1) * hidden_size]
                    );
                }
            }

            let mut oob = vec![0.0f32; hidden_size];
            assert!(
                decode_ds41_token_embd_row(
                    &demand,
                    dtype,
                    hidden_size,
                    vocab_size as u32,
                    &mut oob
                )
                .is_err()
            );
            assert!(
                HostTokenEmbd::load_from_file_span(&rt, &path, header_pad, vocab_size, 0, 0)
                    .is_err()
            );
            assert!(
                HostTokenEmbd::load_from_file_span_with_pool(
                    &rt,
                    &path,
                    header_pad,
                    vocab_size,
                    0,
                    0,
                    &direct_pool,
                )
                .is_err()
            );

            let _ = fs::remove_file(&path);
        }
    }
}
