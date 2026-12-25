use crate::backend::{
    EncodedMediaSpan, ForwardStepOutput, ModelBackend, ModelTopology, PosEncodingKind,
    SideTableSchema, VramShrinkable, WarmRamStandby, compute_argmax_and_pmax,
};
use crate::common::moe::{
    InFlightPromotionBatch, SharedBellRegistration, poll_and_sync_promotions_common,
    register_store_on_shared_bell_with_kind, schedule_async_promotions_common,
    seed_expert_cache_to_vram,
};
use crate::common::{SUPERBLOCK_BYTES, TENSOR_ALIGN, align_up};
use crate::cpu_backend::{dequantize_row_to_f32, detect_gguf_rope_interleaved};
use crate::{Model, ModelArch, ModelConfig, ModelError};
use caldera_cpu::{
    BELL_FLAG_ALLOW_MULTI_BATCH, BellControlBlock, BellExpertKind, BellExpertTask, CpuExpertFormat,
    SharedMoeBell, bf16_to_f32, f16_to_f32, f32_to_bf16,
};
use caldera_cuda::sm89::{
    SM89_MAX_ATTN_SPLITS, Sm89FlashAttnSplitKParams, Sm89GateUpSwigluParams,
    Sm89NvFp4EmbedLookupParams, Sm89NvFp4GateUpSwigluParams, Sm89QkNormRopeKvAppendParams,
    choose_sm89_decode_splits,
};
use caldera_cuda::{
    ArenaOwnerId, BrokeredVmmArena, CuDevicePtr, CuStream, CudaError, CudaRuntime, CudaRuntimeRef,
    GemmExOp, GemmOp, GpuBuffer, HostExpertDiskFallback, HostMmapBuffer, HostVmmExpertStore,
    MappedBellBuffer, NvrtcGemmBackend, OwnedCuEvent, OwnedCuStream, PinnedHostMmap,
    Sm89DequantParams, Sm89EmbedLookupParams, Sm89FlashAttnParams, Sm89GdnAlphaBetaParams,
    Sm89GdnConv1dSiluParams, Sm89GdnRecurrentStepParams, Sm89GemvParams, Sm89HcReadParams,
    Sm89HcWriteParams, Sm89Kernels, Sm89MoeCombineParams, Sm89MoeDownAccumParams,
    Sm89MoeGateUpSwigluParams, Sm89MoeKernels, Sm89MoeNvFp4ScaleParams, Sm89MoeRouterTopkParams,
    Sm89MoeWeightFormat, Sm89NvFp4DequantParams, Sm89NvFp4GemvParams, Sm89PleGateConvParams,
    Sm89PleNgramGatherParams, Sm89QsaIndexedAttnParams, Sm89QsaIndexerSelectParams,
    Sm89QsaKvFormat, Sm89QsaPrepKvAppendParams, Sm89RmsNormParams, Sm89ShexpGateSigmoidParams,
    TwoSidedSuperblockArena, VramBroker, VramBrokerConfig, WarmGpuSlice, WarmRamBundle,
    default_vram_headroom_mib_for_total, recommended_sm89_vram_budget_bytes,
};
use caldera_formats::{
    BASALT_TYPE_NVFP4_GGML, GgufFile, GgufQwen4ExpPleMeta, GgufValueType, HfModelFamily,
    WeightFormat, fp8_e4m3_to_f32,
};
use caldera_hal::{
    BrokerClientId, DType, EvictionTier, HardwareCaps, HostEvictionCallback, HostMemoryBroker,
    read_mem_snapshot, system_page_size,
};
use caldera_io::SharedUringDiskFallback;
use caldera_kv::{
    CachePhase, ExpertCacheBank, ExpertCacheTelemetry, K_ADMIT_USES, K_VICTIM_HALF_LIFE,
    KvSlotKind, KvSlotSchema, RunningStateSchema, allocate_weighted_slots,
};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

const MAX_BATCH_SLOTS: usize = 2;
const DEFAULT_BELL_MAX_TASKS: usize = 128;

#[derive(Clone)]
pub struct HybridMoeLoadOptions {
    pub max_ram_bytes: Option<usize>,
    pub max_vram_arena_bytes: Option<usize>,
    pub expert_cache_slots: Option<usize>,
    pub kv_dtype: DType,
    pub max_context_len: usize,
    pub vram_broker: Option<Arc<VramBroker>>,
    pub shared_bell: Option<Arc<SharedMoeBell>>,
    pub shared_uring: Option<Arc<SharedUringDiskFallback>>,
    pub host_memory_broker: Option<Arc<HostMemoryBroker>>,
}

impl fmt::Debug for HybridMoeLoadOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HybridMoeLoadOptions")
            .field("max_ram_bytes", &self.max_ram_bytes)
            .field("max_vram_arena_bytes", &self.max_vram_arena_bytes)
            .field("expert_cache_slots", &self.expert_cache_slots)
            .field("kv_dtype", &self.kv_dtype)
            .field("max_context_len", &self.max_context_len)
            .field("has_vram_broker", &self.vram_broker.is_some())
            .field("has_shared_bell", &self.shared_bell.is_some())
            .field("has_shared_uring", &self.shared_uring.is_some())
            .field("has_host_memory_broker", &self.host_memory_broker.is_some())
            .finish()
    }
}

impl Default for HybridMoeLoadOptions {
    fn default() -> Self {
        Self {
            max_ram_bytes: None,
            max_vram_arena_bytes: None,
            expert_cache_slots: None,
            kv_dtype: DType::Bf16,
            max_context_len: 4096,
            vram_broker: None,
            shared_bell: None,
            shared_uring: None,
            host_memory_broker: None,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct HybridMoePhaseProfile {
    pub load_ms: f64,
    pub load_bytes: u64,
    pub load_gb_s: f64,
    pub dense_vram_bytes: usize,
    pub expert_cache_vram_bytes: usize,
    pub kv_vram_bytes: usize,
    pub scratch_vram_bytes: usize,
    pub host_ram_bytes: usize,
    pub ple_host_bytes: usize,
    pub expert_slots_total: usize,
    pub expert_hits: u64,
    pub expert_total: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HybridArchKind {
    Qwen4Exp,
    StandardMoe,
}

#[derive(Debug, Clone)]
struct HybridMetaConfig {
    arch_kind: HybridArchKind,
    model_config: ModelConfig,
    rotary_dim: usize,
    rope_interleaved: bool,
    mrope_sections: [u32; 3],
    mrope_interleaved: bool,
    hc_count: usize,
    hc_lr: usize,
    num_experts: usize,
    top_k: usize,
    expert_ff_size: usize,
    shared_ff_size: usize,
    use_sigmoid_router: bool,
    norm_router_weights: bool,
    expert_weights_scale: f32,
    layer_is_gdn: Vec<bool>,
    gdn_v_heads: usize,
    gdn_qk_heads: usize,
    gdn_head_dim: usize,
    gdn_conv_kernel: usize,
    gdn_gate_sigmoid: bool,
    gdn_gqa_modulo: bool,
    qsa_compress_ratios: Vec<usize>,
    qsa_idx_heads: usize,
    qsa_idx_dim: usize,
    qsa_idx_top_k: usize,
    qsa_block_size: usize,
    ple: Option<GgufQwen4ExpPleMeta>,
}

impl HybridMetaConfig {
    fn hc_dim(&self) -> usize {
        self.hc_count * self.model_config.hidden_size
    }

    fn gdn_conv_channels(&self) -> usize {
        (2 * self.gdn_qk_heads + self.gdn_v_heads) * self.gdn_head_dim
    }

    fn gdn_inner_size(&self) -> usize {
        self.gdn_v_heads * self.gdn_head_dim
    }

    fn num_attn_layers(&self) -> usize {
        self.layer_is_gdn.iter().filter(|&&r| !r).count()
    }

    fn num_gdn_layers(&self) -> usize {
        self.layer_is_gdn.iter().filter(|&&r| r).count()
    }
}

#[derive(Debug, Clone, Copy)]
struct DenseMatrix {
    ptr: CuDevicePtr,
    format: WeightFormat,
    rows: usize,
    cols: usize,
    nvfp4_ggml_interleaved: bool,
}

impl DenseMatrix {
    fn rebase(mut self, old_base: CuDevicePtr, new_base: CuDevicePtr) -> Self {
        self.ptr = (self.ptr - old_base) + new_base;
        self
    }
}

#[derive(Debug, Clone, Copy)]
struct TypedPtr {
    ptr: CuDevicePtr,
    dtype: DType,
}

impl TypedPtr {
    fn rebase(mut self, old_base: CuDevicePtr, new_base: CuDevicePtr) -> Self {
        self.ptr = (self.ptr - old_base) + new_base;
        self
    }
}

#[derive(Debug, Clone, Copy)]
struct HcModuleWeights {
    norm: TypedPtr,
    down: TypedPtr,
    up: TypedPtr,
    inject: Option<TypedPtr>,
}

impl HcModuleWeights {
    fn rebase(self, old_base: CuDevicePtr, new_base: CuDevicePtr) -> Self {
        Self {
            norm: self.norm.rebase(old_base, new_base),
            down: self.down.rebase(old_base, new_base),
            up: self.up.rebase(old_base, new_base),
            inject: self.inject.map(|t| t.rebase(old_base, new_base)),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct PleLayerWeights {
    ple_layer_slot: usize,
    key: DenseMatrix,
    value: DenseMatrix,
    norm_key: TypedPtr,
    norm_query: TypedPtr,
    norm_conv: TypedPtr,
    conv1d: TypedPtr,
}

impl PleLayerWeights {
    fn rebase(self, old_base: CuDevicePtr, new_base: CuDevicePtr) -> Self {
        Self {
            ple_layer_slot: self.ple_layer_slot,
            key: self.key.rebase(old_base, new_base),
            value: self.value.rebase(old_base, new_base),
            norm_key: self.norm_key.rebase(old_base, new_base),
            norm_query: self.norm_query.rebase(old_base, new_base),
            norm_conv: self.norm_conv.rebase(old_base, new_base),
            conv1d: self.conv1d.rebase(old_base, new_base),
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum GdnQkvProj {
    Merged(DenseMatrix),
    Separate { qkv: DenseMatrix, gate: DenseMatrix },
}

impl GdnQkvProj {
    fn rebase(self, old_base: CuDevicePtr, new_base: CuDevicePtr) -> Self {
        match self {
            Self::Merged(m) => Self::Merged(m.rebase(old_base, new_base)),
            Self::Separate { qkv, gate } => Self::Separate {
                qkv: qkv.rebase(old_base, new_base),
                gate: gate.rebase(old_base, new_base),
            },
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum GdnBaProj {
    Merged(DenseMatrix),
    Separate {
        beta: DenseMatrix,
        alpha: DenseMatrix,
    },
}

impl GdnBaProj {
    fn rebase(self, old_base: CuDevicePtr, new_base: CuDevicePtr) -> Self {
        match self {
            Self::Merged(m) => Self::Merged(m.rebase(old_base, new_base)),
            Self::Separate { beta, alpha } => Self::Separate {
                beta: beta.rebase(old_base, new_base),
                alpha: alpha.rebase(old_base, new_base),
            },
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct GdnLayerWeights {
    gdn_slot: usize,
    qkv_proj: GdnQkvProj,
    ba_proj: GdnBaProj,
    conv1d: TypedPtr,
    dt_bias: TypedPtr,
    ssm_a_f32: CuDevicePtr,
    ssm_norm: TypedPtr,
    ssm_out: DenseMatrix,
}

impl GdnLayerWeights {
    fn rebase(self, old_base: CuDevicePtr, new_base: CuDevicePtr) -> Self {
        Self {
            gdn_slot: self.gdn_slot,
            qkv_proj: self.qkv_proj.rebase(old_base, new_base),
            ba_proj: self.ba_proj.rebase(old_base, new_base),
            conv1d: self.conv1d.rebase(old_base, new_base),
            dt_bias: self.dt_bias.rebase(old_base, new_base),
            ssm_a_f32: (self.ssm_a_f32 - old_base) + new_base,
            ssm_norm: self.ssm_norm.rebase(old_base, new_base),
            ssm_out: self.ssm_out.rebase(old_base, new_base),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct QsaIndexerWeights {
    q_proj: DenseMatrix,
    k_proj: DenseMatrix,
    q_norm: TypedPtr,
    k_norm: TypedPtr,
    compress_ratio: usize,
}

impl QsaIndexerWeights {
    fn rebase(self, old_base: CuDevicePtr, new_base: CuDevicePtr) -> Self {
        Self {
            q_proj: self.q_proj.rebase(old_base, new_base),
            k_proj: self.k_proj.rebase(old_base, new_base),
            q_norm: self.q_norm.rebase(old_base, new_base),
            k_norm: self.k_norm.rebase(old_base, new_base),
            compress_ratio: self.compress_ratio,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct QsaLayerWeights {
    attn_slot: usize,
    q_gate_proj: DenseMatrix,
    k_proj: DenseMatrix,
    v_proj: DenseMatrix,
    o_proj: DenseMatrix,
    q_norm: Option<TypedPtr>,
    k_norm: Option<TypedPtr>,
    indexer: Option<QsaIndexerWeights>,
}

impl QsaLayerWeights {
    fn rebase(self, old_base: CuDevicePtr, new_base: CuDevicePtr) -> Self {
        Self {
            attn_slot: self.attn_slot,
            q_gate_proj: self.q_gate_proj.rebase(old_base, new_base),
            k_proj: self.k_proj.rebase(old_base, new_base),
            v_proj: self.v_proj.rebase(old_base, new_base),
            o_proj: self.o_proj.rebase(old_base, new_base),
            q_norm: self.q_norm.map(|t| t.rebase(old_base, new_base)),
            k_norm: self.k_norm.map(|t| t.rebase(old_base, new_base)),
            indexer: self.indexer.map(|ix| ix.rebase(old_base, new_base)),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct GqaLayerWeights {
    attn_slot: usize,
    q_proj: DenseMatrix,
    k_proj: DenseMatrix,
    v_proj: DenseMatrix,
    o_proj: DenseMatrix,
    q_bias: Option<CuDevicePtr>,
    k_bias: Option<CuDevicePtr>,
    v_bias: Option<CuDevicePtr>,
    q_norm: Option<CuDevicePtr>,
    k_norm: Option<CuDevicePtr>,
}

impl GqaLayerWeights {
    fn rebase(self, old_base: CuDevicePtr, new_base: CuDevicePtr) -> Self {
        let rb = |p: Option<CuDevicePtr>| p.map(|v| (v - old_base) + new_base);
        Self {
            attn_slot: self.attn_slot,
            q_proj: self.q_proj.rebase(old_base, new_base),
            k_proj: self.k_proj.rebase(old_base, new_base),
            v_proj: self.v_proj.rebase(old_base, new_base),
            o_proj: self.o_proj.rebase(old_base, new_base),
            q_bias: rb(self.q_bias),
            k_bias: rb(self.k_bias),
            v_bias: rb(self.v_bias),
            q_norm: rb(self.q_norm),
            k_norm: rb(self.k_norm),
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum LayerTokenMixer {
    Gdn(GdnLayerWeights),
    Qsa(QsaLayerWeights),
    Gqa(GqaLayerWeights),
}

impl LayerTokenMixer {
    fn rebase(self, old_base: CuDevicePtr, new_base: CuDevicePtr) -> Self {
        match self {
            Self::Gdn(g) => Self::Gdn(g.rebase(old_base, new_base)),
            Self::Qsa(q) => Self::Qsa(q.rebase(old_base, new_base)),
            Self::Gqa(g) => Self::Gqa(g.rebase(old_base, new_base)),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct SharedExpertWeights {
    gate_proj: DenseMatrix,
    up_proj: DenseMatrix,
    down_proj: DenseMatrix,
    gate_inp: Option<TypedPtr>,
}

impl SharedExpertWeights {
    fn rebase(self, old_base: CuDevicePtr, new_base: CuDevicePtr) -> Self {
        Self {
            gate_proj: self.gate_proj.rebase(old_base, new_base),
            up_proj: self.up_proj.rebase(old_base, new_base),
            down_proj: self.down_proj.rebase(old_base, new_base),
            gate_inp: self.gate_inp.map(|t| t.rebase(old_base, new_base)),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct MoeFfnWeights {
    moe_idx: usize,
    router: DenseMatrix,
    gate_up_fmt: Sm89MoeWeightFormat,
    down_fmt: Sm89MoeWeightFormat,
    up_offset: usize,
    down_offset: usize,
    bell_group: usize,
    nvfp4_ggml_interleaved: bool,
    shexp: Option<SharedExpertWeights>,
}

impl MoeFfnWeights {
    fn rebase(self, old_base: CuDevicePtr, new_base: CuDevicePtr) -> Self {
        Self {
            moe_idx: self.moe_idx,
            router: self.router.rebase(old_base, new_base),
            gate_up_fmt: self.gate_up_fmt,
            down_fmt: self.down_fmt,
            up_offset: self.up_offset,
            down_offset: self.down_offset,
            bell_group: self.bell_group,
            nvfp4_ggml_interleaved: self.nvfp4_ggml_interleaved,
            shexp: self.shexp.map(|s| s.rebase(old_base, new_base)),
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum LayerFfnWeights {
    Dense {
        gate: DenseMatrix,
        up: DenseMatrix,
        down: DenseMatrix,
    },
    Moe(MoeFfnWeights),
}

impl LayerFfnWeights {
    fn rebase(self, old_base: CuDevicePtr, new_base: CuDevicePtr) -> Self {
        match self {
            Self::Dense { gate, up, down } => Self::Dense {
                gate: gate.rebase(old_base, new_base),
                up: up.rebase(old_base, new_base),
                down: down.rebase(old_base, new_base),
            },
            Self::Moe(m) => Self::Moe(m.rebase(old_base, new_base)),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct HybridLayerWeights {
    ple: Option<PleLayerWeights>,
    hc_attn: Option<HcModuleWeights>,
    hc_ffn: Option<HcModuleWeights>,
    attn_norm_bf16: Option<CuDevicePtr>,
    ffn_norm_bf16: Option<CuDevicePtr>,
    mixer: LayerTokenMixer,
    ffn: LayerFfnWeights,
}

impl HybridLayerWeights {
    fn rebase(self, old_base: CuDevicePtr, new_base: CuDevicePtr) -> Self {
        let rb = |p: Option<CuDevicePtr>| p.map(|v| (v - old_base) + new_base);
        Self {
            ple: self.ple.map(|p| p.rebase(old_base, new_base)),
            hc_attn: self.hc_attn.map(|h| h.rebase(old_base, new_base)),
            hc_ffn: self.hc_ffn.map(|h| h.rebase(old_base, new_base)),
            attn_norm_bf16: rb(self.attn_norm_bf16),
            ffn_norm_bf16: rb(self.ffn_norm_bf16),
            mixer: self.mixer.rebase(old_base, new_base),
            ffn: self.ffn.rebase(old_base, new_base),
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum FinalNormWeights {
    HcHead(HcModuleWeights),
    RmsNormBf16(CuDevicePtr),
}

impl FinalNormWeights {
    fn rebase(self, old_base: CuDevicePtr, new_base: CuDevicePtr) -> Self {
        match self {
            Self::HcHead(h) => Self::HcHead(h.rebase(old_base, new_base)),
            Self::RmsNormBf16(p) => Self::RmsNormBf16((p - old_base) + new_base),
        }
    }
}

#[derive(Clone)]
enum GateUpDiskSpec {
    Fused {
        path: PathBuf,
        base_offset: u64,
        expert_bytes: usize,
        wf: WeightFormat,
    },
    Separate {
        gate_path: PathBuf,
        gate_base_offset: u64,
        gate_expert_bytes: usize,
        gate_wf: WeightFormat,
        up_path: PathBuf,
        up_base_offset: u64,
        up_expert_bytes: usize,
        up_wf: WeightFormat,
    },
}

#[derive(Clone)]
struct LayerExpertDiskSpec {
    gate_up: GateUpDiskSpec,
    down_path: PathBuf,
    down_base_offset: u64,
    down_expert_bytes: usize,
    down_wf: WeightFormat,
    stored_gate_up_fmt: Sm89MoeWeightFormat,
    stored_down_fmt: Sm89MoeWeightFormat,
    gate_bytes_stored: usize,
    down_bytes_stored: usize,
    up_offset: usize,
    down_offset: usize,
    blob_bytes: usize,
    hidden_size: usize,
    ff_size: usize,
}

struct GgufExpertDiskFallback {
    layers: Vec<LayerExpertDiskSpec>,
    num_experts: usize,
    shared_uring: Option<Arc<SharedUringDiskFallback>>,
    open_files: Mutex<HashMap<PathBuf, Arc<File>>>,
}

impl GgufExpertDiskFallback {
    fn new(
        layers: Vec<LayerExpertDiskSpec>,
        num_experts: usize,
        shared_uring: Option<Arc<SharedUringDiskFallback>>,
    ) -> Self {
        Self {
            layers,
            num_experts,
            shared_uring,
            open_files: Mutex::new(HashMap::new()),
        }
    }

    fn read_file_exact(&self, path: &Path, offset: u64, dst: &mut [u8]) -> Result<(), CudaError> {
        if dst.is_empty() {
            return Ok(());
        }
        if let Some(ref uring) = self.shared_uring {
            let got = uring
                .read_exact_into(path, offset, dst)
                .map_err(|e| CudaError::InvalidArg(e.to_string()))?;
            if got != dst.len() {
                return Err(CudaError::InvalidArg(format!(
                    "short uring read from {}: got {got} expected {}",
                    path.display(),
                    dst.len()
                )));
            }
            return Ok(());
        }
        let file = {
            let mut guard = self.open_files.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(f) = guard.get(path) {
                Arc::clone(f)
            } else {
                let opened =
                    Arc::new(File::open(path).map_err(|e| CudaError::InvalidArg(e.to_string()))?);
                guard.insert(path.to_path_buf(), Arc::clone(&opened));
                opened
            }
        };
        file.read_exact_at(dst, offset)
            .map_err(|e| CudaError::InvalidArg(e.to_string()))
    }

    #[allow(clippy::too_many_arguments)]
    fn read_matrix_into_stored(
        &self,
        path: &Path,
        offset: u64,
        src_bytes: usize,
        src_wf: WeightFormat,
        rows: usize,
        cols: usize,
        dst_fmt: Sm89MoeWeightFormat,
        dst: &mut [u8],
    ) -> Result<(), CudaError> {
        if sm89_moe_fmt_matches_wf(dst_fmt, src_wf) {
            if dst.len() < src_bytes {
                return Err(CudaError::InvalidArg("expert dst slice too small".into()));
            }
            self.read_file_exact(path, offset, &mut dst[..src_bytes])
        } else {
            let mut raw = vec![0u8; src_bytes];
            self.read_file_exact(path, offset, &mut raw)?;
            let conv = convert_matrix_to_bf16(&raw, src_wf, rows, cols)
                .map_err(|e| CudaError::InvalidArg(e.to_string()))?;
            if dst.len() < conv.len() {
                return Err(CudaError::InvalidArg(
                    "expert converted dst slice too small".into(),
                ));
            }
            dst[..conv.len()].copy_from_slice(&conv);
            Ok(())
        }
    }
}

impl HostExpertDiskFallback for GgufExpertDiskFallback {
    fn read_expert(
        &self,
        layer: usize,
        expert_id: usize,
        dst: &mut [u8],
    ) -> Result<usize, CudaError> {
        let spec = self
            .layers
            .get(layer)
            .ok_or_else(|| CudaError::InvalidArg(format!("invalid moe layer {layer}")))?;
        if expert_id >= self.num_experts {
            return Err(CudaError::InvalidArg(format!(
                "invalid expert_id {expert_id} >= {}",
                self.num_experts
            )));
        }
        if dst.len() < spec.blob_bytes {
            return Err(CudaError::InvalidArg(format!(
                "expert dst len {} < blob_bytes {}",
                dst.len(),
                spec.blob_bytes
            )));
        }
        dst[..spec.blob_bytes].fill(0);
        match &spec.gate_up {
            GateUpDiskSpec::Fused {
                path,
                base_offset,
                expert_bytes,
                wf,
            } => {
                let half_src = *expert_bytes / 2;
                let off_g = base_offset + (expert_id as u64) * (*expert_bytes as u64);
                let off_u = off_g + half_src as u64;
                self.read_matrix_into_stored(
                    path,
                    off_g,
                    half_src,
                    *wf,
                    spec.ff_size,
                    spec.hidden_size,
                    spec.stored_gate_up_fmt,
                    &mut dst[..spec.gate_bytes_stored],
                )?;
                self.read_matrix_into_stored(
                    path,
                    off_u,
                    half_src,
                    *wf,
                    spec.ff_size,
                    spec.hidden_size,
                    spec.stored_gate_up_fmt,
                    &mut dst[spec.up_offset..spec.up_offset + spec.gate_bytes_stored],
                )?;
            }
            GateUpDiskSpec::Separate {
                gate_path,
                gate_base_offset,
                gate_expert_bytes,
                gate_wf,
                up_path,
                up_base_offset,
                up_expert_bytes,
                up_wf,
            } => {
                let off_g = gate_base_offset + (expert_id as u64) * (*gate_expert_bytes as u64);
                let off_u = up_base_offset + (expert_id as u64) * (*up_expert_bytes as u64);
                self.read_matrix_into_stored(
                    gate_path,
                    off_g,
                    *gate_expert_bytes,
                    *gate_wf,
                    spec.ff_size,
                    spec.hidden_size,
                    spec.stored_gate_up_fmt,
                    &mut dst[..spec.gate_bytes_stored],
                )?;
                self.read_matrix_into_stored(
                    up_path,
                    off_u,
                    *up_expert_bytes,
                    *up_wf,
                    spec.ff_size,
                    spec.hidden_size,
                    spec.stored_gate_up_fmt,
                    &mut dst[spec.up_offset..spec.up_offset + spec.gate_bytes_stored],
                )?;
            }
        }
        let off_d = spec.down_base_offset + (expert_id as u64) * (spec.down_expert_bytes as u64);
        self.read_matrix_into_stored(
            &spec.down_path,
            off_d,
            spec.down_expert_bytes,
            spec.down_wf,
            spec.hidden_size,
            spec.ff_size,
            spec.stored_down_fmt,
            &mut dst[spec.down_offset..spec.down_offset + spec.down_bytes_stored],
        )?;
        Ok(spec.blob_bytes)
    }
}

enum PleTableBacking {
    PinnedZeroCopy {
        mmap: PinnedHostMmap,
        dev_ptr: CuDevicePtr,
        table_dtype: DType,
        table_scale: f32,
        row_bytes: usize,
        num_rows: usize,
    },
    LazyDisk {
        file_offset: u64,
        file: File,
        table_dtype: DType,
        table_scale: f32,
        row_bytes: usize,
        num_rows: usize,
    },
}

impl PleTableBacking {
    fn host_bytes(&self) -> usize {
        match self {
            Self::PinnedZeroCopy { mmap, .. } => mmap.len(),
            Self::LazyDisk { .. } => 0,
        }
    }

    fn row_bytes(&self) -> usize {
        match self {
            Self::PinnedZeroCopy { row_bytes, .. } | Self::LazyDisk { row_bytes, .. } => *row_bytes,
        }
    }

    fn num_rows(&self) -> usize {
        match self {
            Self::PinnedZeroCopy { num_rows, .. } | Self::LazyDisk { num_rows, .. } => *num_rows,
        }
    }

    fn read_row_f32(&self, row: usize, head_dim: usize, dst: &mut [f32]) -> Result<(), ModelError> {
        let (table_dtype, table_scale, row_bytes, num_rows) = match self {
            Self::PinnedZeroCopy {
                table_dtype,
                table_scale,
                row_bytes,
                num_rows,
                ..
            }
            | Self::LazyDisk {
                table_dtype,
                table_scale,
                row_bytes,
                num_rows,
                ..
            } => (*table_dtype, *table_scale, *row_bytes, *num_rows),
        };
        if row >= num_rows {
            dst[..head_dim].fill(0.0);
            return Ok(());
        }
        let raw_buf;
        let slice: &[u8] = match self {
            Self::PinnedZeroCopy { mmap, .. } => {
                let start = row * row_bytes;
                &mmap.as_bytes()[start..start + row_bytes]
            }
            Self::LazyDisk {
                file, file_offset, ..
            } => {
                let mut tmp = vec![0u8; row_bytes];
                file.read_exact_at(&mut tmp, file_offset + (row as u64) * (row_bytes as u64))?;
                raw_buf = tmp;
                &raw_buf
            }
        };
        match table_dtype {
            DType::Fp8E4m3 => {
                for (d, &b) in slice.iter().take(head_dim).enumerate() {
                    dst[d] = fp8_e4m3_to_f32(b) * table_scale;
                }
            }
            DType::Bf16 => {
                for (d, &c) in slice.as_chunks::<2>().0.iter().take(head_dim).enumerate() {
                    dst[d] = bf16_to_f32(u16::from_le_bytes(c)) * table_scale;
                }
            }
            DType::F16 => {
                for (d, &c) in slice.as_chunks::<2>().0.iter().take(head_dim).enumerate() {
                    dst[d] = f16_to_f32(u16::from_le_bytes(c)) * table_scale;
                }
            }
            DType::F32 => {
                for (d, &c) in slice.as_chunks::<4>().0.iter().take(head_dim).enumerate() {
                    dst[d] = f32::from_le_bytes(c) * table_scale;
                }
            }
            other => {
                return Err(ModelError::InvalidConfig(format!(
                    "unsupported PLE table dtype {other:?}"
                )));
            }
        }
        Ok(())
    }
}

struct PleRuntimeState {
    meta: GgufQwen4ExpPleMeta,
    backing: PleTableBacking,
    mults_buf: GpuBuffer,
    vocab_sizes_buf: GpuBuffer,
    offsets_buf: GpuBuffer,
}

impl PleRuntimeState {
    fn upload_meta_buffers(&mut self, rt: &Arc<CudaRuntime>) -> Result<(), ModelError> {
        let mut mults = self.meta.layer_multipliers.clone();
        if mults.len() < 3 {
            mults.resize(3, 0);
        }
        let mults_buf = GpuBuffer::alloc(rt, mults.len() * 8)?;
        mults_buf.copy_from_slice_sync(0, &mults)?;
        let vocab_sizes_buf = GpuBuffer::alloc(rt, self.meta.head_vocab_sizes.len().max(1) * 8)?;
        vocab_sizes_buf.copy_from_slice_sync(0, &self.meta.head_vocab_sizes)?;
        let offsets_buf = GpuBuffer::alloc(rt, self.meta.head_offsets.len().max(1) * 8)?;
        offsets_buf.copy_from_slice_sync(0, &self.meta.head_offsets)?;
        self.mults_buf = mults_buf;
        self.vocab_sizes_buf = vocab_sizes_buf;
        self.offsets_buf = offsets_buf;
        Ok(())
    }

    fn release_gpu_buffers(&mut self, rt: &Arc<CudaRuntime>) {
        self.mults_buf = GpuBuffer::empty(rt);
        self.vocab_sizes_buf = GpuBuffer::empty(rt);
        self.offsets_buf = GpuBuffer::empty(rt);
    }

    fn gpu_bytes(&self) -> usize {
        self.mults_buf.len() + self.vocab_sizes_buf.len() + self.offsets_buf.len()
    }
}

struct HybridScratch {
    slab: GpuBuffer,
    max_tokens: usize,
    max_pages_per_layer: usize,
    max_sel: usize,
    max_idx_blocks_stride: usize,
    embed_bf16: CuDevicePtr,
    zeros_hc: CuDevicePtr,
    r_streams: CuDevicePtr,
    x_in_f32: CuDevicePtr,
    norm_x_bf16: CuDevicePtr,
    inject_scale: CuDevicePtr,
    q_or_qg: CuDevicePtr,
    q_out: CuDevicePtr,
    gate_out: CuDevicePtr,
    k_buf: CuDevicePtr,
    v_buf: CuDevicePtr,
    attn_out: CuDevicePtr,
    block_out: CuDevicePtr,
    idx_q: CuDevicePtr,
    idx_k: CuDevicePtr,
    idx_scores: Option<CuDevicePtr>,
    idx_sel_blocks: CuDevicePtr,
    idx_sel_counts: CuDevicePtr,
    gdn_qkvz: CuDevicePtr,
    gdn_ba: CuDevicePtr,
    gdn_g: CuDevicePtr,
    gdn_beta: CuDevicePtr,
    gdn_conv_out: CuDevicePtr,
    gdn_out: CuDevicePtr,
    ple_emb: CuDevicePtr,
    ple_key_proj: CuDevicePtr,
    ple_val_proj: CuDevicePtr,
    router_logits: CuDevicePtr,
    top_ids: CuDevicePtr,
    top_weights: CuDevicePtr,
    moe_inter: CuDevicePtr,
    routed_out: CuDevicePtr,
    cold_out: CuDevicePtr,
    shexp_gate_buf: CuDevicePtr,
    shexp_up_buf: CuDevicePtr,
    shexp_out: CuDevicePtr,
    shexp_sig: CuDevicePtr,
    moe_out: CuDevicePtr,
    token_ids: CuDevicePtr,
    block_tables: CuDevicePtr,
    logits_f32: CuDevicePtr,
    dequant_w: CuDevicePtr,
    act_f16: CuDevicePtr,
    splitk_ml: CuDevicePtr,
    splitk_o: CuDevicePtr,
}

impl HybridScratch {
    fn alloc(
        rt: &Arc<CudaRuntime>,
        meta: &HybridMetaConfig,
        max_tokens: usize,
        max_pages_per_layer: usize,
    ) -> Result<Self, ModelError> {
        let cfg = &meta.model_config;
        let m = max_tokens.max(1);
        let h = cfg.hidden_size;
        let hc = meta.hc_count.max(1);
        let hc_dim = hc * h;
        let qd = cfg.q_dim();
        let kvd = cfg.kv_dim();
        let hd = cfg.head_dim.max(1);
        let n_qh = cfg.num_q_heads.max(1);
        let n_attn = meta.num_attn_layers().max(1);
        let pages_cap = max_pages_per_layer.max(1);

        let gdn_conv_ch = meta.gdn_conv_channels();
        let gdn_inner = meta.gdn_inner_size();
        let gdn_vh = meta.gdn_v_heads;

        let idx_h = meta.qsa_idx_heads;
        let idx_d = meta.qsa_idx_dim;
        let blk_sz = meta.qsa_block_size.max(1);
        let max_sel = if meta.arch_kind == HybridArchKind::Qwen4Exp && meta.qsa_idx_top_k > 0 {
            (meta.qsa_idx_top_k / blk_sz) + 1
        } else {
            1
        };
        let max_idx_blocks = cfg.max_context_len.div_ceil(blk_sz).max(1);
        let need_idx_scores = meta.arch_kind == HybridArchKind::Qwen4Exp && max_idx_blocks > 4096;

        let ple_total_dim = meta
            .ple
            .as_ref()
            .map_or(0, |p| p.total_heads() * p.embedding_length_per_layer_input);

        let n_exp = meta.num_experts.max(1);
        let top_k = meta.top_k.max(1);
        let exp_ff = meta.expert_ff_size.max(1);
        let sh_ff = meta.shared_ff_size.max(cfg.intermediate_size).max(1);

        let mut offset = 0usize;
        let mut reserve = |bytes: usize| -> usize {
            let off = align_up(offset, TENSOR_ALIGN);
            offset = off + bytes.max(TENSOR_ALIGN);
            off
        };

        let max_dense_rows = (2 * qd)
            .max(kvd)
            .max(sh_ff)
            .max(gdn_conv_ch + gdn_inner)
            .max(hc_dim)
            .max(idx_h * idx_d)
            .max(idx_d)
            .max(n_exp)
            .max(h);
        let max_dense_cols = h.max(qd).max(sh_ff).max(gdn_inner).max(ple_total_dim);
        let off_embed_bf16 = reserve(m * h * 2);
        let off_zeros_hc = reserve(m * hc_dim * 4);
        let off_r_streams = reserve(m * hc_dim * 4);
        let off_x_in_f32 = reserve(m * max_dense_cols * 4);
        let off_norm_x_bf16 = reserve(m * h * 2);
        let off_inject_scale = reserve(m * hc * 4);

        let off_q_or_qg = reserve(m * qd * 2 * 4);
        let off_q_out = reserve(m * qd * 4);
        let off_gate_out = reserve(m * qd * 4);
        let off_k_buf = reserve(m * kvd * 4);
        let off_v_buf = reserve(m * kvd * 4);
        let off_attn_out = reserve(m * qd * 4);
        let off_block_out = reserve(m * h * 4);

        let off_idx_q = reserve(m * idx_h.max(1) * idx_d.max(1) * 4);
        let off_idx_k = reserve(m * idx_d.max(1) * 4);
        let off_idx_scores = if need_idx_scores {
            Some(reserve(m * max_idx_blocks * 4))
        } else {
            None
        };
        let off_idx_sel_blocks = reserve(m * max_sel * 4);
        let off_idx_sel_counts = reserve(m * 4);

        let off_gdn_qkvz = reserve(m * (gdn_conv_ch + gdn_inner).max(1) * 4);
        let off_gdn_ba = reserve(m * (2 * gdn_vh).max(1) * 4);
        let off_gdn_g = reserve(m * gdn_vh.max(1) * 4);
        let off_gdn_beta = reserve(m * gdn_vh.max(1) * 4);
        let off_gdn_conv_out = reserve(m * gdn_conv_ch.max(1) * 4);
        let off_gdn_out = reserve(m * gdn_inner.max(1) * 4);

        let off_ple_emb = reserve(m * ple_total_dim.max(1) * 4);
        let off_ple_key_proj = reserve(m * hc_dim * 4);
        let off_ple_val_proj = reserve(m * h * 4);

        let off_router_logits = reserve(m * n_exp * 4);
        let off_top_ids = reserve(m * top_k * 4);
        let off_top_weights = reserve(m * top_k * 4);
        let off_moe_inter = reserve(m * top_k * exp_ff * 4);
        let off_routed_out = reserve(m * h * 4);
        let off_cold_out = reserve(m * h * 4);
        let off_shexp_gate = reserve(m * sh_ff * 2);
        let off_shexp_up = reserve(m * sh_ff * 2);
        let off_shexp_out = reserve(m * h * 4);
        let off_shexp_sig = reserve(m * 4);
        let off_moe_out = reserve(m * h * 4);

        let off_token_ids = reserve(m * 4);
        let off_block_tables = reserve(n_attn * pages_cap * 4);
        let off_logits_f32 = reserve(cfg.vocab_size.max(1) * 4);

        let off_dequant_w = reserve(
            max_dense_rows
                .saturating_mul(max_dense_cols)
                .saturating_mul(2),
        );
        let off_act_f16 = reserve(m.saturating_mul(max_dense_cols).saturating_mul(2));

        let splits = SM89_MAX_ATTN_SPLITS as usize;
        let max_dec_q = m.clamp(1, 8);
        let off_splitk_ml = reserve(max_dec_q * n_qh * splits * 2 * 4);
        let off_splitk_o = reserve(max_dec_q * n_qh * splits * hd * 4);

        let slab = GpuBuffer::alloc_zeroed(rt, offset, rt.compute_stream)?;
        rt.blocking_sync_compute()?;
        let base = slab.dev_ptr();

        Ok(Self {
            slab,
            max_tokens: m,
            max_pages_per_layer: pages_cap,
            max_sel,
            max_idx_blocks_stride: if need_idx_scores { max_idx_blocks } else { 0 },
            embed_bf16: base + off_embed_bf16 as u64,
            zeros_hc: base + off_zeros_hc as u64,
            r_streams: base + off_r_streams as u64,
            x_in_f32: base + off_x_in_f32 as u64,
            norm_x_bf16: base + off_norm_x_bf16 as u64,
            inject_scale: base + off_inject_scale as u64,
            q_or_qg: base + off_q_or_qg as u64,
            q_out: base + off_q_out as u64,
            gate_out: base + off_gate_out as u64,
            k_buf: base + off_k_buf as u64,
            v_buf: base + off_v_buf as u64,
            attn_out: base + off_attn_out as u64,
            block_out: base + off_block_out as u64,
            idx_q: base + off_idx_q as u64,
            idx_k: base + off_idx_k as u64,
            idx_scores: off_idx_scores.map(|o| base + o as u64),
            idx_sel_blocks: base + off_idx_sel_blocks as u64,
            idx_sel_counts: base + off_idx_sel_counts as u64,
            gdn_qkvz: base + off_gdn_qkvz as u64,
            gdn_ba: base + off_gdn_ba as u64,
            gdn_g: base + off_gdn_g as u64,
            gdn_beta: base + off_gdn_beta as u64,
            gdn_conv_out: base + off_gdn_conv_out as u64,
            gdn_out: base + off_gdn_out as u64,
            ple_emb: base + off_ple_emb as u64,
            ple_key_proj: base + off_ple_key_proj as u64,
            ple_val_proj: base + off_ple_val_proj as u64,
            router_logits: base + off_router_logits as u64,
            top_ids: base + off_top_ids as u64,
            top_weights: base + off_top_weights as u64,
            moe_inter: base + off_moe_inter as u64,
            routed_out: base + off_routed_out as u64,
            cold_out: base + off_cold_out as u64,
            shexp_gate_buf: base + off_shexp_gate as u64,
            shexp_up_buf: base + off_shexp_up as u64,
            shexp_out: base + off_shexp_out as u64,
            shexp_sig: base + off_shexp_sig as u64,
            moe_out: base + off_moe_out as u64,
            token_ids: base + off_token_ids as u64,
            block_tables: base + off_block_tables as u64,
            logits_f32: base + off_logits_f32 as u64,
            dequant_w: base + off_dequant_w as u64,
            act_f16: base + off_act_f16 as u64,
            splitk_ml: base + off_splitk_ml as u64,
            splitk_o: base + off_splitk_o as u64,
        })
    }

    fn byte_len(&self) -> usize {
        self.slab.len()
    }

    fn release(&mut self, rt: &Arc<CudaRuntime>) {
        self.slab = GpuBuffer::empty(rt);
    }
}

struct HybridSeqSlot {
    seq_len: usize,
    attn_pages: Vec<Vec<u32>>,
    gdn_conv_states: Vec<GpuBuffer>,
    gdn_s_states: Vec<GpuBuffer>,
    qsa_idx_tails: Vec<GpuBuffer>,
    qsa_idx_pooled: Vec<GpuBuffer>,
    ple_hists: Vec<GpuBuffer>,
    ple_prev_tokens_dev: GpuBuffer,
    ple_prev_tokens_host: Vec<i32>,
}

impl HybridSeqSlot {
    fn alloc(rt: &Arc<CudaRuntime>, meta: &HybridMetaConfig) -> Result<Self, ModelError> {
        let n_attn = meta.num_attn_layers();
        let n_gdn = meta.num_gdn_layers();
        let conv_ch = meta.gdn_conv_channels();
        let conv_hist = meta.gdn_conv_kernel.saturating_sub(1);
        let s_elems = meta.gdn_v_heads * meta.gdn_head_dim * meta.gdn_head_dim;

        let mut gdn_conv_states = Vec::with_capacity(n_gdn);
        let mut gdn_s_states = Vec::with_capacity(n_gdn);
        for _ in 0..n_gdn {
            gdn_conv_states.push(GpuBuffer::alloc_zeroed(
                rt,
                (conv_ch * conv_hist).max(1) * 4,
                rt.compute_stream,
            )?);
            gdn_s_states.push(GpuBuffer::alloc_zeroed(
                rt,
                s_elems.max(1) * 4,
                rt.compute_stream,
            )?);
        }

        let mut qsa_idx_tails = Vec::with_capacity(n_attn);
        let mut qsa_idx_pooled = Vec::with_capacity(n_attn);
        if meta.arch_kind == HybridArchKind::Qwen4Exp && meta.qsa_idx_dim > 0 {
            let blk_sz = meta.qsa_block_size.max(1);
            let tail_elems = (blk_sz.saturating_sub(1)) * meta.qsa_idx_dim;
            let max_blks = meta.model_config.max_context_len.div_ceil(blk_sz).max(1);
            for _ in 0..n_attn {
                qsa_idx_tails.push(GpuBuffer::alloc_zeroed(
                    rt,
                    tail_elems.max(1) * 4,
                    rt.compute_stream,
                )?);
                qsa_idx_pooled.push(GpuBuffer::alloc_zeroed(
                    rt,
                    max_blks * meta.qsa_idx_dim * 4,
                    rt.compute_stream,
                )?);
            }
        }

        let mut ple_hists = Vec::new();
        let (ple_prev_tokens_dev, ple_prev_tokens_host) = if let Some(ref ple) = meta.ple {
            let hist_len = ple.conv_kernel.saturating_sub(1) * ple.ngram_size;
            let hist_elems = meta.hc_dim() * hist_len;
            for _ in 0..ple.layers.len() {
                ple_hists.push(GpuBuffer::alloc_zeroed(
                    rt,
                    hist_elems.max(1) * 4,
                    rt.compute_stream,
                )?);
            }
            let n_prev = ple.ngram_size.saturating_sub(1).max(2);
            let prev_host = vec![-1i32; n_prev];
            let prev_dev = GpuBuffer::alloc(rt, n_prev * 4)?;
            prev_dev.copy_from_slice_sync(0, &prev_host)?;
            (prev_dev, prev_host)
        } else {
            (GpuBuffer::empty(rt), Vec::new())
        };

        rt.blocking_sync_compute()?;
        Ok(Self {
            seq_len: 0,
            attn_pages: (0..n_attn).map(|_| Vec::new()).collect(),
            gdn_conv_states,
            gdn_s_states,
            qsa_idx_tails,
            qsa_idx_pooled,
            ple_hists,
            ple_prev_tokens_dev,
            ple_prev_tokens_host,
        })
    }

    fn vram_bytes(&self) -> usize {
        let mut sum = self.ple_prev_tokens_dev.len();
        for b in &self.gdn_conv_states {
            sum += b.len();
        }
        for b in &self.gdn_s_states {
            sum += b.len();
        }
        for b in &self.qsa_idx_tails {
            sum += b.len();
        }
        for b in &self.qsa_idx_pooled {
            sum += b.len();
        }
        for b in &self.ple_hists {
            sum += b.len();
        }
        sum
    }

    fn clear_device_states(&mut self, rt: &CudaRuntime) -> Result<(), ModelError> {
        for b in &self.gdn_conv_states {
            if !b.is_empty() {
                rt.memset_async(b.dev_ptr(), 0, b.len(), rt.compute_stream)?;
            }
        }
        for b in &self.gdn_s_states {
            if !b.is_empty() {
                rt.memset_async(b.dev_ptr(), 0, b.len(), rt.compute_stream)?;
            }
        }
        for b in &self.qsa_idx_tails {
            if !b.is_empty() {
                rt.memset_async(b.dev_ptr(), 0, b.len(), rt.compute_stream)?;
            }
        }
        for b in &self.qsa_idx_pooled {
            if !b.is_empty() {
                rt.memset_async(b.dev_ptr(), 0, b.len(), rt.compute_stream)?;
            }
        }
        for b in &self.ple_hists {
            if !b.is_empty() {
                rt.memset_async(b.dev_ptr(), 0, b.len(), rt.compute_stream)?;
            }
        }
        if !self.ple_prev_tokens_host.is_empty() {
            self.ple_prev_tokens_host.fill(-1);
            if !self.ple_prev_tokens_dev.is_empty() {
                self.ple_prev_tokens_dev.copy_from_slice_async(
                    0,
                    &self.ple_prev_tokens_host,
                    rt.compute_stream,
                )?;
            }
        }
        rt.blocking_sync_compute()?;
        Ok(())
    }

    fn release_gpu(&mut self, rt: &Arc<CudaRuntime>) {
        self.seq_len = 0;
        for pages in &mut self.attn_pages {
            pages.clear();
        }
        self.gdn_conv_states.clear();
        self.gdn_s_states.clear();
        self.qsa_idx_tails.clear();
        self.qsa_idx_pooled.clear();
        self.ple_hists.clear();
        self.ple_prev_tokens_dev = GpuBuffer::empty(rt);
        self.ple_prev_tokens_host.fill(-1);
    }
}

struct KvPagePool {
    vmm: BrokeredVmmArena,
    half_slabs: usize,
    k_cache_base: CuDevicePtr,
    v_cache_base: CuDevicePtr,
    page_bytes: usize,
    page_tokens: usize,
    max_pages_total: usize,
    next_fresh_page: u32,
    free_pages: Vec<u32>,
}

impl KvPagePool {
    fn new(
        rt: &Arc<CudaRuntime>,
        broker: &VramBroker,
        owner_id: ArenaOwnerId,
        meta: &HybridMetaConfig,
        kv_dtype: DType,
    ) -> Result<Self, ModelError> {
        let cfg = &meta.model_config;
        let slot_bytes = if kv_dtype == DType::Q8_0 {
            Sm89QsaKvFormat::Q8_0.slot_bytes(cfg.head_dim)
        } else {
            Sm89QsaKvFormat::Bf16.slot_bytes(cfg.head_dim)
        };
        let row_bytes = cfg.num_kv_heads.max(1).saturating_mul(slot_bytes).max(1);
        let mut page_tokens = 64usize;
        while page_tokens > 16 && page_tokens.saturating_mul(row_bytes) > 256 * 1024 {
            page_tokens /= 2;
        }
        let page_bytes = page_tokens.saturating_mul(row_bytes);

        let n_attn = meta.num_attn_layers().max(1);
        let desired_pages = cfg
            .max_context_len
            .max(page_tokens)
            .div_ceil(page_tokens)
            .saturating_mul(n_attn)
            .saturating_mul(MAX_BATCH_SLOTS);
        let slab_bytes = broker.slab_bytes();
        let desired_half_bytes = desired_pages.saturating_mul(page_bytes);
        let desired_half_slabs = desired_half_bytes.div_ceil(slab_bytes).max(1);

        let snap = broker.snapshot();
        let avail_slabs = broker
            .max_slabs()
            .saturating_sub(snap.total_leased_slabs() + snap.transient_slabs)
            .max(2);
        let half_slabs = desired_half_slabs.min(avail_slabs / 2).clamp(1, 8);
        let total_vmm_bytes = half_slabs * 2 * slab_bytes;

        let mut vmm = broker.create_arena(owner_id, total_vmm_bytes)?;
        let k0 = vmm.map_slab(0)?;
        let v0 = vmm.map_slab(half_slabs)?;
        rt.memset_async(k0, 0, slab_bytes, rt.compute_stream)?;
        rt.memset_async(v0, 0, slab_bytes, rt.compute_stream)?;
        rt.blocking_sync_compute()?;

        let kv_half_bytes = half_slabs * slab_bytes;
        let k_cache_base = vmm.base_ptr();
        let v_cache_base = k_cache_base + kv_half_bytes as u64;
        let max_pages_total = (kv_half_bytes / page_bytes).max(1);

        Ok(Self {
            vmm,
            half_slabs,
            k_cache_base,
            v_cache_base,
            page_bytes,
            page_tokens,
            max_pages_total,
            next_fresh_page: 0,
            free_pages: Vec::new(),
        })
    }

    fn ensure_page_mapped(&mut self, rt: &CudaRuntime, page_id: u32) -> Result<(), ModelError> {
        let start = (page_id as usize) * self.page_bytes;
        let end = start + self.page_bytes;
        let slab_bytes = self.vmm.slab_bytes();
        let first_slab = start / slab_bytes;
        let last_slab = (end - 1) / slab_bytes;
        let mut any_mapped = false;
        for s in first_slab..=last_slab {
            if s >= self.half_slabs {
                return Err(ModelError::Cuda(CudaError::OutOfArena));
            }
            if !self.vmm.is_slab_mapped(s) {
                let k_addr = self.vmm.map_slab(s)?;
                rt.memset_async(k_addr, 0, slab_bytes, rt.compute_stream)?;
                any_mapped = true;
            }
            let vs = self.half_slabs + s;
            if !self.vmm.is_slab_mapped(vs) {
                let v_addr = self.vmm.map_slab(vs)?;
                rt.memset_async(v_addr, 0, slab_bytes, rt.compute_stream)?;
                any_mapped = true;
            }
        }
        if any_mapped {
            rt.blocking_sync_compute()?;
        }
        Ok(())
    }

    fn alloc_page(&mut self, rt: &CudaRuntime) -> Result<u32, ModelError> {
        let page_id = if let Some(p) = self.free_pages.pop() {
            p
        } else {
            let p = self.next_fresh_page;
            if (p as usize) >= self.max_pages_total {
                return Err(ModelError::Cuda(CudaError::OutOfArena));
            }
            self.next_fresh_page += 1;
            p
        };
        self.ensure_page_mapped(rt, page_id)?;
        Ok(page_id)
    }

    fn free_page(&mut self, page_id: u32) {
        self.free_pages.push(page_id);
    }

    fn copy_page_dtod(
        &self,
        rt: &CudaRuntime,
        src_page: u32,
        dst_page: u32,
    ) -> Result<(), ModelError> {
        let src_off = (src_page as u64) * (self.page_bytes as u64);
        let dst_off = (dst_page as u64) * (self.page_bytes as u64);
        rt.copy_dtod_async(
            self.k_cache_base + dst_off,
            self.k_cache_base + src_off,
            self.page_bytes,
            rt.compute_stream,
        )?;
        rt.copy_dtod_async(
            self.v_cache_base + dst_off,
            self.v_cache_base + src_off,
            self.page_bytes,
            rt.compute_stream,
        )?;
        Ok(())
    }

    fn reset_all(&mut self) {
        self.next_fresh_page = 0;
        self.free_pages.clear();
    }

    fn unmap_all(&mut self) -> Result<(), ModelError> {
        self.reset_all();
        self.vmm.unmap_all()?;
        Ok(())
    }

    fn remap_initial(&mut self, rt: &CudaRuntime) -> Result<(), ModelError> {
        self.reset_all();
        let slab_bytes = self.vmm.slab_bytes();
        let k0 = self.vmm.map_slab(0)?;
        let v0 = self.vmm.map_slab(self.half_slabs)?;
        rt.memset_async(k0, 0, slab_bytes, rt.compute_stream)?;
        rt.memset_async(v0, 0, slab_bytes, rt.compute_stream)?;
        rt.blocking_sync_compute()?;
        Ok(())
    }
}

struct BellGroupRuntime {
    reg: SharedBellRegistration,
    _ctrl: MappedBellBuffer,
    _payload: MappedBellBuffer,
    payload_elems: usize,
    seq: u32,
}

struct HybridWarmShadowEvictor {
    bundle: Arc<WarmRamBundle>,
}

impl HostEvictionCallback for HybridWarmShadowEvictor {
    fn current_bytes(&self) -> usize {
        self.bundle.shadow_bytes()
    }

    fn evict_bytes(&self, target_bytes: usize) -> usize {
        if target_bytes == 0 {
            return 0;
        }
        self.bundle.clear_shadow()
    }
}

struct HybridHostBrokerReg {
    broker: Arc<HostMemoryBroker>,
    client_ids: Vec<BrokerClientId>,
    accounted_pinned: usize,
}

impl Drop for HybridHostBrokerReg {
    fn drop(&mut self) {
        for id in self.client_ids.drain(..) {
            self.broker.unregister_client(id);
        }
        if self.accounted_pinned > 0
            && let Ok(pos) = isize::try_from(self.accounted_pinned)
        {
            self.broker
                .record_accounted_bytes(EvictionTier::AccountedPinned, -pos);
        }
    }
}

struct VramOwnerGuard {
    broker: Arc<VramBroker>,
    owner_id: ArenaOwnerId,
    armed: bool,
}

impl VramOwnerGuard {
    fn new(broker: Arc<VramBroker>, owner_id: ArenaOwnerId) -> Self {
        Self {
            broker,
            owner_id,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for VramOwnerGuard {
    fn drop(&mut self) {
        if self.armed {
            self.broker.unregister_owner(self.owner_id);
        }
    }
}

pub struct HybridMoeGgufModel {
    rt: Arc<CudaRuntime>,
    sm89: Arc<Sm89Kernels>,
    sm89_moe: Arc<Sm89MoeKernels>,
    gemm: Arc<NvrtcGemmBackend>,
    gguf_path: Option<PathBuf>,
    meta: HybridMetaConfig,
    topology: ModelTopology,
    kv_dtype: DType,
    dense_buf: GpuBuffer,
    dense_slab: CuDevicePtr,
    dense_bytes: usize,
    warm_dense_bundle: Arc<WarmRamBundle>,
    embed_tokens: DenseMatrix,
    final_norm: FinalNormWeights,
    lm_head: DenseMatrix,
    layers: Vec<HybridLayerWeights>,
    ple_state: Option<PleRuntimeState>,
    num_moe_layers: usize,
    expert_blob_bytes: usize,
    expert_store: Option<Arc<HostVmmExpertStore>>,
    disk_fallback: Option<Arc<GgufExpertDiskFallback>>,
    _shared_bell: Option<Arc<SharedMoeBell>>,
    bell_groups: Vec<BellGroupRuntime>,
    vram_broker: Arc<VramBroker>,
    vram_owner_id: ArenaOwnerId,
    is_shared_vram_broker: bool,
    kv_pool: KvPagePool,
    expert_vmm: BrokeredVmmArena,
    expert_sb_bytes: usize,
    expert_arena: TwoSidedSuperblockArena,
    expert_cache: ExpertCacheBank,
    expert_cache_slots_cap: Option<usize>,
    initial_expert_slabs: usize,
    expert_ptrs_buf: GpuBuffer,
    expert_ptrs_dirty: bool,
    promo_stream: OwnedCuStream,
    promo_comp_ev: OwnedCuEvent,
    route_ready_ev: OwnedCuEvent,
    in_flight_promotions: Vec<InFlightPromotionBatch>,
    scratch: HybridScratch,
    seq_slots: Vec<HybridSeqSlot>,
    host_top_ids: Vec<u32>,
    host_top_weights: Vec<f32>,
    host_x_f32: Vec<f32>,
    host_x_bf16: Vec<u16>,
    host_cold_out: Vec<f32>,
    host_logits: Vec<f32>,
    is_demoted: AtomicBool,
    all_res_expert_hits: u64,
    phase_profile: HybridMoePhaseProfile,
    _host_broker_reg: Option<HybridHostBrokerReg>,
}

fn can_keep_sm89_dense_matrix(
    wf: WeightFormat,
    cols: usize,
    nvfp4_ggml: bool,
    allow_f32: bool,
) -> bool {
    match wf {
        WeightFormat::Bf16 | WeightFormat::F16 => true,
        WeightFormat::F32 => allow_f32,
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

fn sm89_moe_fmt_matches_wf(fmt: Sm89MoeWeightFormat, wf: WeightFormat) -> bool {
    matches!(
        (fmt, wf),
        (Sm89MoeWeightFormat::Bf16, WeightFormat::Bf16)
            | (Sm89MoeWeightFormat::F16, WeightFormat::F16)
            | (Sm89MoeWeightFormat::Q8_0, WeightFormat::Q8_0)
            | (Sm89MoeWeightFormat::Q4K, WeightFormat::Q4K)
            | (Sm89MoeWeightFormat::Q5K, WeightFormat::Q5K)
            | (Sm89MoeWeightFormat::Q6K, WeightFormat::Q6K)
            | (Sm89MoeWeightFormat::MxFp4, WeightFormat::MxFp4)
            | (Sm89MoeWeightFormat::NvFp4, WeightFormat::NvFp4)
    )
}

fn pick_expert_formats(
    wf: WeightFormat,
    cols: usize,
    nvfp4_ggml: bool,
) -> (Sm89MoeWeightFormat, CpuExpertFormat) {
    match wf {
        WeightFormat::Q4K if cols.is_multiple_of(256) => {
            (Sm89MoeWeightFormat::Q4K, CpuExpertFormat::Q4K)
        }
        WeightFormat::Q5K if cols.is_multiple_of(256) => {
            (Sm89MoeWeightFormat::Q5K, CpuExpertFormat::Q5K)
        }
        WeightFormat::Q6K if cols.is_multiple_of(256) => {
            (Sm89MoeWeightFormat::Q6K, CpuExpertFormat::Q6K)
        }
        WeightFormat::Q8_0 if cols.is_multiple_of(32) => {
            (Sm89MoeWeightFormat::Q8_0, CpuExpertFormat::Q8_0)
        }
        WeightFormat::MxFp4 if cols.is_multiple_of(32) => {
            (Sm89MoeWeightFormat::MxFp4, CpuExpertFormat::MxFp4)
        }
        WeightFormat::F16 if cols.is_multiple_of(2) => {
            (Sm89MoeWeightFormat::F16, CpuExpertFormat::F16)
        }
        WeightFormat::Bf16 if cols.is_multiple_of(2) => {
            (Sm89MoeWeightFormat::Bf16, CpuExpertFormat::Bf16)
        }
        _ => {
            let _ = nvfp4_ggml;
            (Sm89MoeWeightFormat::Bf16, CpuExpertFormat::Bf16)
        }
    }
}

fn convert_matrix_to_bf16(
    raw: &[u8],
    wf: WeightFormat,
    rows: usize,
    cols: usize,
) -> Result<Vec<u8>, ModelError> {
    if wf == WeightFormat::Bf16 {
        return Ok(raw.to_vec());
    }
    let row_bytes = wf.checked_row_bytes(cols)?;
    let expected = rows
        .checked_mul(row_bytes)
        .ok_or_else(|| ModelError::ShapeMismatch("matrix byte overflow".into()))?;
    if raw.len() != expected {
        return Err(ModelError::ShapeMismatch(format!(
            "matrix raw len {} != expected {expected} ({wf:?}, {rows}x{cols})",
            raw.len()
        )));
    }
    let mut out = Vec::with_capacity(rows * cols * 2);
    let mut row_f32 = vec![0.0f32; cols];
    for r in 0..rows {
        dequantize_row_to_f32(
            wf,
            &raw[r * row_bytes..(r + 1) * row_bytes],
            cols,
            &mut row_f32,
        )?;
        for &v in &row_f32 {
            out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
    }
    Ok(out)
}

fn convert_vec_to_f32_bytes(
    raw: &[u8],
    wf: WeightFormat,
    elems: usize,
) -> Result<Vec<u8>, ModelError> {
    if wf == WeightFormat::F32 {
        if raw.len() != elems * 4 {
            return Err(ModelError::ShapeMismatch(format!(
                "F32 vector bytes {} != {}",
                raw.len(),
                elems * 4
            )));
        }
        return Ok(raw.to_vec());
    }
    let mut f32_vals = vec![0.0f32; elems];
    dequantize_row_to_f32(wf, raw, elems, &mut f32_vals)?;
    let mut out = Vec::with_capacity(elems * 4);
    for v in f32_vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    Ok(out)
}

fn convert_vec_to_bf16_bytes(
    raw: &[u8],
    wf: WeightFormat,
    elems: usize,
) -> Result<Vec<u8>, ModelError> {
    if wf == WeightFormat::Bf16 {
        if raw.len() != elems * 2 {
            return Err(ModelError::ShapeMismatch(format!(
                "BF16 vector bytes {} != {}",
                raw.len(),
                elems * 2
            )));
        }
        return Ok(raw.to_vec());
    }
    let mut f32_vals = vec![0.0f32; elems];
    dequantize_row_to_f32(wf, raw, elems, &mut f32_vals)?;
    let mut out = Vec::with_capacity(elems * 2);
    for v in f32_vals {
        out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
    }
    Ok(out)
}

fn parse_hybrid_meta_config(
    gguf: &GgufFile,
    opts: &HybridMoeLoadOptions,
) -> Result<(HybridMetaConfig, DType), ModelError> {
    let arch = gguf
        .architecture()
        .ok_or_else(|| ModelError::InvalidConfig("GGUF missing general.architecture".into()))?;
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

    let scan_max_dense_ff = |num_layers: usize| -> Result<usize, ModelError> {
        let mut max_ff = 0usize;
        for l in 0..num_layers {
            for suffix in ["ffn_gate_shexp.weight", "ffn_gate.weight"] {
                let name = format!("blk.{l}.{suffix}");
                if let Some(m) = gguf.tensor_meta(&name) {
                    if m.shape.len() < 2 || m.shape[1] == 0 {
                        return Err(ModelError::ShapeMismatch(format!(
                            "GGUF tensor {name} invalid shape {:?}",
                            m.shape
                        )));
                    }
                    max_ff = max_ff.max(m.shape[1]);
                }
            }
        }
        Ok(max_ff)
    };

    if arch.eq_ignore_ascii_case("qwen4exp") {
        let q4 = gguf.parse_qwen4exp_meta()?;
        if q4.embedding_length == 0
            || q4.vocab_size == 0
            || q4.block_count == 0
            || q4.attention_head_count == 0
            || q4.attention_head_count_kv == 0
            || !q4
                .attention_head_count
                .is_multiple_of(q4.attention_head_count_kv)
            || q4.attention_key_length == 0
            || q4.attention_key_length > 256
            || !q4.rope_dimension_count.is_multiple_of(2)
            || q4.rope_dimension_count > q4.attention_key_length
        {
            return Err(ModelError::InvalidConfig(format!(
                "invalid qwen4exp attention/embedding dimensions: h={} v={} layers={} nq={} nkv={} hd={} rot={}",
                q4.embedding_length,
                q4.vocab_size,
                q4.block_count,
                q4.attention_head_count,
                q4.attention_head_count_kv,
                q4.attention_key_length,
                q4.rope_dimension_count
            )));
        }
        if q4.hyper_connection_count == 0
            || q4.hyper_connection_count > 8
            || q4.hyper_connection_low_rank == 0
            || q4.hyper_connection_low_rank > 256
        {
            return Err(ModelError::InvalidConfig(format!(
                "unsupported qwen4exp HC config: count={} low_rank={}",
                q4.hyper_connection_count, q4.hyper_connection_low_rank
            )));
        }
        if q4.ssm_conv_kernel == 0
            || q4.ssm_conv_kernel > 8
            || q4.ssm_state_size == 0
            || q4.ssm_state_size > 128
            || q4.ssm_group_count == 0
            || q4.ssm_time_step_rank == 0
            || !q4.ssm_time_step_rank.is_multiple_of(q4.ssm_group_count)
        {
            return Err(ModelError::InvalidConfig(format!(
                "unsupported qwen4exp GDN config: conv={} d={} qk={} v={}",
                q4.ssm_conv_kernel, q4.ssm_state_size, q4.ssm_group_count, q4.ssm_time_step_rank
            )));
        }
        if q4.indexer_key_length == 0
            || q4.indexer_key_length > 256
            || q4.indexer_head_count == 0
            || q4
                .indexer_head_count
                .checked_mul(q4.indexer_key_length)
                .is_none_or(|v| v > 1024)
        {
            return Err(ModelError::InvalidConfig(format!(
                "unsupported qwen4exp indexer dims: heads={} dim={}",
                q4.indexer_head_count, q4.indexer_key_length
            )));
        }
        if let Some(ref ple) = q4.ple
            && (ple.total_heads() == 0
                || ple.total_heads() > 32
                || ple.conv_kernel == 0
                || ple.ngram_size < 2)
        {
            return Err(ModelError::InvalidConfig(format!(
                "unsupported qwen4exp PLE config: heads={} conv={} ngram={}",
                ple.total_heads(),
                ple.conv_kernel,
                ple.ngram_size
            )));
        }
        if q4.expert_count > 512
            || (q4.expert_count > 0
                && (q4.expert_used_count == 0
                    || q4.expert_used_count > q4.expert_count
                    || q4.expert_used_count > 16
                    || q4.expert_feed_forward_length == 0))
        {
            return Err(ModelError::InvalidConfig(format!(
                "unsupported qwen4exp MoE config: experts={} top_k={} ff={}",
                q4.expert_count, q4.expert_used_count, q4.expert_feed_forward_length
            )));
        }
        let max_context_len = if opts.max_context_len > 0 {
            opts.max_context_len
        } else {
            q4.context_length.max(1)
        };
        let kv_dtype = match opts.kv_dtype {
            DType::Q8_0 if q4.attention_key_length.is_multiple_of(32) => DType::Q8_0,
            _ => DType::Bf16,
        };
        let layer_is_gdn = q4.recurrent_layers[..q4.block_count].to_vec();
        let qsa_compress_ratios = q4.attention_compress_ratios[..q4.block_count].to_vec();
        let mut uniform_qsa_ratio: Option<usize> = None;
        for (l, &ratio) in qsa_compress_ratios.iter().enumerate() {
            if layer_is_gdn[l] || ratio == 0 {
                continue;
            }
            if ratio == 1 {
                return Err(ModelError::InvalidConfig(format!(
                    "qwen4exp layer {l} compress_ratio=1 is unsupported; expected 0 or >= 2"
                )));
            }
            match uniform_qsa_ratio {
                None => uniform_qsa_ratio = Some(ratio),
                Some(prev) if prev != ratio => {
                    return Err(ModelError::InvalidConfig(format!(
                        "qwen4exp heterogeneous QSA compress_ratios ({prev} vs {ratio} at layer {l}) are not supported"
                    )));
                }
                _ => {}
            }
        }
        let qsa_block_size = uniform_qsa_ratio.unwrap_or(1);
        let max_dense_ff = scan_max_dense_ff(q4.block_count)?;
        let shared_ff_size = q4.expert_shared_feed_forward_length.max(max_dense_ff);
        let num_gdn = layer_is_gdn.iter().filter(|&&r| r).count();
        let num_qsa = q4.block_count.saturating_sub(num_gdn);
        let tie_word_embeddings = gguf.tensor("output.weight").is_none();
        let primary_wf = gguf
            .tensor_weight_format("blk.0.ffn_down_exps.weight")
            .or_else(|| gguf.tensor_weight_format("token_embd.weight"))
            .unwrap_or(WeightFormat::Bf16);
        let mrope_interleaved = gguf
            .meta_bool(&format!("{arch}.rope.mrope_interleaved"))
            .unwrap_or(true);
        let use_sigmoid_router = gguf.meta_u32(&format!("{arch}.expert_gating_func")) == Some(2);
        let norm_router_weights = gguf
            .meta_bool(&format!("{arch}.expert_weights_norm"))
            .unwrap_or(true);
        let expert_weights_scale = gguf
            .meta_f32(&format!("{arch}.expert_weights_scale"))
            .unwrap_or(1.0);
        let mrope_sections = [
            q4.rope_dimension_sections[0] as u32,
            q4.rope_dimension_sections[1] as u32,
            q4.rope_dimension_sections[2] as u32,
        ];
        let model_config = ModelConfig {
            model_id,
            arch: ModelArch::Qwen4Hybrid,
            model_family: HfModelFamily::Qwen3,
            vocab_size: q4.vocab_size,
            hidden_size: q4.embedding_length,
            intermediate_size: q4
                .feed_forward_length
                .unwrap_or(shared_ff_size.max(q4.expert_feed_forward_length))
                .max(max_dense_ff),
            moe_intermediate_size: Some(q4.expert_feed_forward_length),
            num_layers: q4.block_count,
            num_q_heads: q4.attention_head_count,
            num_kv_heads: q4.attention_head_count_kv,
            head_dim: q4.attention_key_length,
            rms_norm_eps: q4.rms_norm_eps,
            rope_theta: q4.rope_freq_base,
            tie_word_embeddings,
            attention_bias: false,
            qk_norm: true,
            sliding_window: None,
            tensor_prefix: "blk.".to_string(),
            num_experts: q4.expert_count,
            top_k: q4.expert_used_count,
            num_gdp_layers: num_gdn,
            num_sparse_mqa_layers: num_qsa,
            sparse_top_k: q4.indexer_top_k,
            max_context_len,
            weight_dtype: primary_wf.to_dtype().unwrap_or(DType::Q8_0),
            kv_dtype,
        };
        let meta = HybridMetaConfig {
            arch_kind: HybridArchKind::Qwen4Exp,
            model_config,
            rotary_dim: q4.rope_dimension_count,
            rope_interleaved: false,
            mrope_sections,
            mrope_interleaved,
            hc_count: q4.hyper_connection_count,
            hc_lr: q4.hyper_connection_low_rank,
            num_experts: q4.expert_count,
            top_k: q4.expert_used_count,
            expert_ff_size: q4.expert_feed_forward_length,
            shared_ff_size,
            use_sigmoid_router,
            norm_router_weights,
            expert_weights_scale,
            layer_is_gdn,
            gdn_v_heads: q4.ssm_time_step_rank,
            gdn_qk_heads: q4.ssm_group_count,
            gdn_head_dim: q4.ssm_state_size,
            gdn_conv_kernel: q4.ssm_conv_kernel,
            gdn_gate_sigmoid: true,
            gdn_gqa_modulo: true,
            qsa_compress_ratios,
            qsa_idx_heads: q4.indexer_head_count,
            qsa_idx_dim: q4.indexer_key_length,
            qsa_idx_top_k: q4.indexer_top_k,
            qsa_block_size,
            ple: q4.ple,
        };
        return Ok((meta, kv_dtype));
    }

    let hf = gguf.to_hf_config()?;
    if hf.num_local_experts == 0 {
        return Err(ModelError::UnsupportedArch(format!(
            "HybridMoeGgufModel requires MoE or qwen4exp GGUF, got dense {arch}"
        )));
    }
    if hf.hidden_size == 0
        || hf.vocab_size == 0
        || hf.num_hidden_layers == 0
        || hf.num_attention_heads == 0
        || hf.num_key_value_heads == 0
        || !hf
            .num_attention_heads
            .is_multiple_of(hf.num_key_value_heads)
        || hf.head_dim == 0
        || hf.head_dim > 256
    {
        return Err(ModelError::InvalidConfig(format!(
            "invalid MoE GGUF dimensions: h={} v={} layers={} nq={} nkv={} hd={}",
            hf.hidden_size,
            hf.vocab_size,
            hf.num_hidden_layers,
            hf.num_attention_heads,
            hf.num_key_value_heads,
            hf.head_dim
        )));
    }
    let expert_ff_size = hf.moe_intermediate_size.unwrap_or(hf.intermediate_size);
    if hf.num_local_experts > 512
        || hf.num_experts_per_tok == 0
        || hf.num_experts_per_tok > hf.num_local_experts
        || hf.num_experts_per_tok > 16
        || expert_ff_size == 0
    {
        return Err(ModelError::InvalidConfig(format!(
            "unsupported MoE GGUF routing/FF config: experts={} top_k={} ff={}",
            hf.num_local_experts, hf.num_experts_per_tok, expert_ff_size
        )));
    }
    let max_context_len = if opts.max_context_len > 0 {
        opts.max_context_len
    } else {
        hf.max_position_embeddings.max(1)
    };
    let num_layers = hf.num_hidden_layers;
    let layer_is_gdn: Vec<bool> = (0..num_layers)
        .map(|l| gguf.tensor(&format!("blk.{l}.ssm_conv1d.weight")).is_some())
        .collect();
    let any_gdn = layer_is_gdn.iter().any(|&r| r);
    let any_attn = layer_is_gdn.iter().any(|&r| !r);
    let all_attn_gated_q = any_attn
        && (0..num_layers).filter(|&l| !layer_is_gdn[l]).all(|l| {
            gguf.tensor_meta(&format!("blk.{l}.attn_q.weight"))
                .is_some_and(|m| {
                    m.shape.get(1).copied() == Some(2 * hf.num_attention_heads * hf.head_dim)
                })
        });
    let kv_dtype =
        if all_attn_gated_q && hf.head_dim.is_multiple_of(32) && opts.kv_dtype == DType::Q8_0 {
            DType::Q8_0
        } else {
            DType::Bf16
        };
    let (gdn_v_heads, gdn_qk_heads, gdn_head_dim, gdn_conv_kernel) = if any_gdn {
        let opt_u = |s: &str| {
            gguf.meta(&format!("{arch}.{s}"))
                .and_then(|v| v.as_usize())
                .unwrap_or(0)
        };
        let vh = opt_u("ssm.time_step_rank");
        let qkh = opt_u("ssm.group_count");
        let ghd = opt_u("ssm.state_size");
        let gck = opt_u("ssm.conv_kernel").max(4);
        if vh == 0
            || qkh == 0
            || !vh.is_multiple_of(qkh)
            || ghd == 0
            || ghd > 128
            || gck == 0
            || gck > 8
        {
            return Err(ModelError::InvalidConfig(format!(
                "unsupported GDN dims in {arch}: v={vh} qk={qkh} d={ghd} conv={gck}"
            )));
        }
        (vh, qkh, ghd, gck)
    } else {
        (0, 0, 0, 0)
    };
    let rotary_dim = gguf
        .meta(&format!("{arch}.rope.dimension_count"))
        .and_then(|v| v.as_usize())
        .filter(|&d| d > 0 && d <= hf.head_dim && d.is_multiple_of(2))
        .unwrap_or(hf.head_dim);
    let rope_interleaved = detect_gguf_rope_interleaved(gguf, arch);
    let primary_wf = gguf
        .tensor_weight_format("blk.0.ffn_down_exps.weight")
        .or_else(|| gguf.tensor_weight_format("blk.0.attn_q.weight"))
        .or_else(|| gguf.tensor_weight_format("token_embd.weight"))
        .unwrap_or(WeightFormat::Bf16);
    let max_dense_ff = scan_max_dense_ff(num_layers)?;
    let shared_ff_size = gguf
        .meta(&format!("{arch}.expert_shared_feed_forward_length"))
        .and_then(|v| v.as_usize())
        .unwrap_or(0)
        .max(max_dense_ff);
    let use_sigmoid_router = gguf.meta_u32(&format!("{arch}.expert_gating_func")) == Some(2);
    let norm_router_weights = gguf
        .meta_bool(&format!("{arch}.expert_weights_norm"))
        .unwrap_or(!arch.eq_ignore_ascii_case("qwen2moe"));
    let expert_weights_scale = gguf
        .meta_f32(&format!("{arch}.expert_weights_scale"))
        .unwrap_or(1.0);
    let num_gdn = layer_is_gdn.iter().filter(|&&r| r).count();

    let model_config = ModelConfig {
        model_id,
        arch: ModelArch::QwenMoE,
        model_family: hf.model_family,
        vocab_size: hf.vocab_size,
        hidden_size: hf.hidden_size,
        intermediate_size: hf.intermediate_size.max(max_dense_ff),
        moe_intermediate_size: Some(expert_ff_size),
        num_layers,
        num_q_heads: hf.num_attention_heads,
        num_kv_heads: hf.num_key_value_heads,
        head_dim: hf.head_dim,
        rms_norm_eps: hf.rms_norm_eps,
        rope_theta: hf.rope_theta,
        tie_word_embeddings: hf.tie_word_embeddings,
        attention_bias: hf.attention_bias,
        qk_norm: hf.qk_norm,
        sliding_window: hf.sliding_window,
        tensor_prefix: "blk.".to_string(),
        num_experts: hf.num_local_experts,
        top_k: hf.num_experts_per_tok,
        num_gdp_layers: num_gdn,
        num_sparse_mqa_layers: 0,
        sparse_top_k: 0,
        max_context_len,
        weight_dtype: primary_wf.to_dtype().unwrap_or(DType::Q8_0),
        kv_dtype,
    };

    let meta = HybridMetaConfig {
        arch_kind: HybridArchKind::StandardMoe,
        model_config,
        rotary_dim,
        rope_interleaved,
        mrope_sections: [0, 0, 0],
        mrope_interleaved: false,
        hc_count: 1,
        hc_lr: 0,
        num_experts: hf.num_local_experts,
        top_k: hf.num_experts_per_tok,
        expert_ff_size,
        shared_ff_size,
        use_sigmoid_router,
        norm_router_weights,
        expert_weights_scale,
        layer_is_gdn,
        gdn_v_heads,
        gdn_qk_heads,
        gdn_head_dim,
        gdn_conv_kernel,
        gdn_gate_sigmoid: false,
        gdn_gqa_modulo: true,
        qsa_compress_ratios: vec![0; num_layers],
        qsa_idx_heads: 0,
        qsa_idx_dim: 0,
        qsa_idx_top_k: 0,
        qsa_block_size: 1,
        ple: None,
    };
    Ok((meta, kv_dtype))
}

#[derive(Clone)]
enum PlannedDenseKind {
    MatrixNative,
    MatrixToBf16,
    VecNative,
    VecToF32,
    VecToBf16,
}

struct PlannedDenseEntry {
    name: String,
    rows: usize,
    cols: usize,
    offset: usize,
    dst_bytes: usize,
    kind: PlannedDenseKind,
}

struct DenseGgufPlanner<'a> {
    gguf: &'a GgufFile,
    cursor: usize,
    entries: Vec<PlannedDenseEntry>,
}

impl<'a> DenseGgufPlanner<'a> {
    fn new(gguf: &'a GgufFile) -> Self {
        Self {
            gguf,
            cursor: 0,
            entries: Vec::new(),
        }
    }

    fn plan_matrix(
        &mut self,
        name: String,
        rows: usize,
        cols: usize,
    ) -> Result<DenseMatrix, ModelError> {
        self.plan_matrix_inner(name, rows, cols, false)
    }

    fn plan_matrix_f32_ok(
        &mut self,
        name: String,
        rows: usize,
        cols: usize,
    ) -> Result<DenseMatrix, ModelError> {
        self.plan_matrix_inner(name, rows, cols, true)
    }

    fn plan_matrix_inner(
        &mut self,
        name: String,
        rows: usize,
        cols: usize,
        allow_f32: bool,
    ) -> Result<DenseMatrix, ModelError> {
        let meta = self
            .gguf
            .tensor_meta(&name)
            .ok_or_else(|| ModelError::MissingTensor(name.clone()))?;
        if meta.shape != [cols, rows] {
            return Err(ModelError::ShapeMismatch(format!(
                "GGUF matrix {name} expected [{cols}, {rows}], got {:?}",
                meta.shape
            )));
        }
        let nvfp4_ggml = meta.ggml_type == BASALT_TYPE_NVFP4_GGML;
        let keep_native =
            can_keep_sm89_dense_matrix(meta.weight_format, cols, nvfp4_ggml, allow_f32);
        let (dst_bytes, stored_wf, kind) = if keep_native {
            (
                meta.weight_format.checked_matrix_bytes(rows, cols)?,
                meta.weight_format,
                PlannedDenseKind::MatrixNative,
            )
        } else {
            (
                rows * cols * 2,
                WeightFormat::Bf16,
                PlannedDenseKind::MatrixToBf16,
            )
        };
        let off = align_up(self.cursor, TENSOR_ALIGN);
        self.cursor = off + dst_bytes;
        self.entries.push(PlannedDenseEntry {
            name,
            rows,
            cols,
            offset: off,
            dst_bytes,
            kind,
        });
        Ok(DenseMatrix {
            ptr: off as u64,
            format: stored_wf,
            rows,
            cols,
            nvfp4_ggml_interleaved: keep_native && nvfp4_ggml,
        })
    }

    fn plan_hc_matrix(
        &mut self,
        name: String,
        rows: usize,
        cols: usize,
    ) -> Result<(TypedPtr, usize), ModelError> {
        let meta = self
            .gguf
            .tensor_meta(&name)
            .ok_or_else(|| ModelError::MissingTensor(name.clone()))?;
        if meta.shape != [cols, rows] {
            return Err(ModelError::ShapeMismatch(format!(
                "GGUF HC matrix {name} expected [{cols}, {rows}], got {:?}",
                meta.shape
            )));
        }
        let native_dt = match meta.weight_format {
            WeightFormat::F32 => Some((DType::F32, 4usize)),
            WeightFormat::Bf16 => Some((DType::Bf16, 2usize)),
            WeightFormat::F16 => Some((DType::F16, 2usize)),
            WeightFormat::Fp8E4m3 => Some((DType::Fp8E4m3, 1usize)),
            _ => None,
        };
        let (dtype, elem_sz, dst_bytes, kind) = if let Some((dt, eb)) = native_dt {
            (dt, eb, rows * cols * eb, PlannedDenseKind::MatrixNative)
        } else {
            (
                DType::Bf16,
                2,
                rows * cols * 2,
                PlannedDenseKind::MatrixToBf16,
            )
        };
        let off = align_up(self.cursor, TENSOR_ALIGN);
        self.cursor = off + dst_bytes;
        self.entries.push(PlannedDenseEntry {
            name,
            rows,
            cols,
            offset: off,
            dst_bytes,
            kind,
        });
        Ok((
            TypedPtr {
                ptr: off as u64,
                dtype,
            },
            elem_sz,
        ))
    }

    fn plan_typed_vec(&mut self, name: String, elems: usize) -> Result<TypedPtr, ModelError> {
        let meta = self
            .gguf
            .tensor_meta(&name)
            .ok_or_else(|| ModelError::MissingTensor(name.clone()))?;
        let actual: usize = meta.shape.iter().product();
        if actual != elems {
            return Err(ModelError::ShapeMismatch(format!(
                "GGUF vector {name} expected {elems} elems, got {:?}",
                meta.shape
            )));
        }
        let native = match meta.weight_format {
            WeightFormat::F32 => Some((DType::F32, 4usize)),
            WeightFormat::Bf16 => Some((DType::Bf16, 2usize)),
            WeightFormat::F16 => Some((DType::F16, 2usize)),
            WeightFormat::Fp8E4m3 => Some((DType::Fp8E4m3, 1usize)),
            _ => None,
        };
        let (dtype, dst_bytes, kind) = if let Some((dt, eb)) = native {
            (dt, elems * eb, PlannedDenseKind::VecNative)
        } else {
            (DType::F32, elems * 4, PlannedDenseKind::VecToF32)
        };
        let off = align_up(self.cursor, TENSOR_ALIGN);
        self.cursor = off + dst_bytes;
        self.entries.push(PlannedDenseEntry {
            name,
            rows: 1,
            cols: elems,
            offset: off,
            dst_bytes,
            kind,
        });
        Ok(TypedPtr {
            ptr: off as u64,
            dtype,
        })
    }

    fn plan_vec_f32(&mut self, name: String, elems: usize) -> Result<CuDevicePtr, ModelError> {
        let meta = self
            .gguf
            .tensor_meta(&name)
            .ok_or_else(|| ModelError::MissingTensor(name.clone()))?;
        let actual: usize = meta.shape.iter().product();
        if actual != elems {
            return Err(ModelError::ShapeMismatch(format!(
                "GGUF F32 vector {name} expected {elems} elems, got {:?}",
                meta.shape
            )));
        }
        let dst_bytes = elems * 4;
        let off = align_up(self.cursor, TENSOR_ALIGN);
        self.cursor = off + dst_bytes;
        self.entries.push(PlannedDenseEntry {
            name,
            rows: 1,
            cols: elems,
            offset: off,
            dst_bytes,
            kind: PlannedDenseKind::VecToF32,
        });
        Ok(off as u64)
    }

    fn plan_vec_bf16(&mut self, name: String, elems: usize) -> Result<CuDevicePtr, ModelError> {
        let meta = self
            .gguf
            .tensor_meta(&name)
            .ok_or_else(|| ModelError::MissingTensor(name.clone()))?;
        let actual: usize = meta.shape.iter().product();
        if actual != elems {
            return Err(ModelError::ShapeMismatch(format!(
                "GGUF BF16 vector {name} expected {elems} elems, got {:?}",
                meta.shape
            )));
        }
        let dst_bytes = elems * 2;
        let off = align_up(self.cursor, TENSOR_ALIGN);
        self.cursor = off + dst_bytes;
        self.entries.push(PlannedDenseEntry {
            name,
            rows: 1,
            cols: elems,
            offset: off,
            dst_bytes,
            kind: PlannedDenseKind::VecToBf16,
        });
        Ok(off as u64)
    }

    #[allow(clippy::too_many_arguments)]
    fn plan_hc_module(
        &mut self,
        norm_name: String,
        down_inject_name: Option<String>,
        down_name: String,
        up_name: String,
        inject_name: Option<String>,
        hc_dim: usize,
        hc_lr: usize,
        hc_count: usize,
    ) -> Result<HcModuleWeights, ModelError> {
        let norm = self.plan_typed_vec(norm_name, hc_dim)?;
        let (up, _) = self.plan_hc_matrix(up_name, hc_dim, hc_lr)?;
        if let Some(di_name) = down_inject_name
            && self.gguf.tensor(&di_name).is_some()
        {
            let (di_ptr, eb) = self.plan_hc_matrix(di_name, hc_lr + hc_count, hc_dim)?;
            let inj_ptr = TypedPtr {
                ptr: di_ptr.ptr + (hc_lr * hc_dim * eb) as u64,
                dtype: di_ptr.dtype,
            };
            return Ok(HcModuleWeights {
                norm,
                down: di_ptr,
                up,
                inject: Some(inj_ptr),
            });
        }
        let (down, _) = self.plan_hc_matrix(down_name, hc_lr, hc_dim)?;
        let inject = match inject_name {
            Some(iname) => Some(self.plan_hc_matrix(iname, hc_count, hc_dim)?.0),
            None => None,
        };
        Ok(HcModuleWeights {
            norm,
            down,
            up,
            inject,
        })
    }

    fn upload_to_vram(
        &self,
        rt: &Arc<CudaRuntime>,
        dst_base: CuDevicePtr,
    ) -> Result<u64, ModelError> {
        let max_bytes = self
            .entries
            .iter()
            .map(|e| e.dst_bytes)
            .max()
            .unwrap_or(4096)
            .clamp(4096, 64 << 20);
        let mut stage = PinnedHostMmap::alloc_and_register(rt, max_bytes, max_bytes)?;
        let mut total_read = 0u64;
        for entry in &self.entries {
            let meta = self
                .gguf
                .tensor_meta(&entry.name)
                .ok_or_else(|| ModelError::MissingTensor(entry.name.clone()))?;
            let raw = self.gguf.read_tensor_bytes(&entry.name)?;
            total_read = total_read.saturating_add(raw.len() as u64);
            let converted;
            let ready: &[u8] = match entry.kind {
                PlannedDenseKind::MatrixNative | PlannedDenseKind::VecNative => &raw,
                PlannedDenseKind::MatrixToBf16 => {
                    converted =
                        convert_matrix_to_bf16(&raw, meta.weight_format, entry.rows, entry.cols)?;
                    &converted
                }
                PlannedDenseKind::VecToF32 => {
                    converted = convert_vec_to_f32_bytes(&raw, meta.weight_format, entry.cols)?;
                    &converted
                }
                PlannedDenseKind::VecToBf16 => {
                    converted = convert_vec_to_bf16_bytes(&raw, meta.weight_format, entry.cols)?;
                    &converted
                }
            };
            if ready.len() != entry.dst_bytes {
                return Err(ModelError::ShapeMismatch(format!(
                    "dense tensor {} byte len {} != expected {}",
                    entry.name,
                    ready.len(),
                    entry.dst_bytes
                )));
            }
            let mut copied = 0usize;
            while copied < ready.len() {
                let take = (ready.len() - copied).min(stage.len());
                stage.copy_from_slice_at(0, &ready[copied..copied + take])?;
                rt.copy_htod_pinned_async(
                    dst_base + (entry.offset + copied) as u64,
                    &stage,
                    0,
                    take,
                    rt.copy_stream,
                )?;
                rt.blocking_sync_copy()?;
                copied += take;
            }
        }
        Ok(total_read)
    }
}

#[allow(clippy::type_complexity)]
fn plan_dense_and_experts<'a>(
    gguf: &'a GgufFile,
    meta: &'a HybridMetaConfig,
) -> Result<
    (
        DenseGgufPlanner<'a>,
        DenseMatrix,
        FinalNormWeights,
        DenseMatrix,
        Vec<HybridLayerWeights>,
        Vec<LayerExpertDiskSpec>,
        Vec<(CpuExpertFormat, CpuExpertFormat, usize, usize)>,
    ),
    ModelError,
> {
    let cfg = &meta.model_config;
    let h = cfg.hidden_size;
    let qd = cfg.q_dim();
    let kvd = cfg.kv_dim();
    let hd = cfg.head_dim;
    let hc = meta.hc_count;
    let hc_dim = meta.hc_dim();
    let hc_lr = meta.hc_lr;

    let mut planner = DenseGgufPlanner::new(gguf);
    let embed_tokens = planner.plan_matrix("token_embd.weight".to_string(), cfg.vocab_size, h)?;
    let final_norm = match meta.arch_kind {
        HybridArchKind::Qwen4Exp => FinalNormWeights::HcHead(planner.plan_hc_module(
            "output_hc_norm.weight".to_string(),
            None,
            "output_hc_down.weight".to_string(),
            "output_hc_up.weight".to_string(),
            None,
            hc_dim,
            hc_lr,
            hc,
        )?),
        HybridArchKind::StandardMoe => FinalNormWeights::RmsNormBf16(
            planner.plan_vec_bf16("output_norm.weight".to_string(), h)?,
        ),
    };
    let lm_head = if cfg.tie_word_embeddings {
        embed_tokens
    } else {
        planner.plan_matrix("output.weight".to_string(), cfg.vocab_size, h)?
    };

    let mut layers = Vec::with_capacity(cfg.num_layers);
    let mut expert_specs: Vec<LayerExpertDiskSpec> = Vec::new();
    let mut bell_group_keys: Vec<(CpuExpertFormat, CpuExpertFormat, usize, usize)> = Vec::new();
    let mut attn_slot_cursor = 0usize;
    let mut gdn_slot_cursor = 0usize;
    let mut ple_slot_cursor = 0usize;

    for l in 0..cfg.num_layers {
        let lp = format!("blk.{l}");

        let ple_w = if let Some(ref ple_meta) = meta.ple
            && ple_meta.layers.contains(&l)
        {
            let ple_key_name = format!("{lp}.ple_key.weight");
            let ple_key_meta = gguf
                .tensor_meta(&ple_key_name)
                .ok_or_else(|| ModelError::MissingTensor(ple_key_name.clone()))?;
            let expected_ple_in = ple_meta
                .total_heads()
                .checked_mul(ple_meta.embedding_length_per_layer_input)
                .ok_or_else(|| ModelError::InvalidConfig("PLE input dim overflow".into()))?;
            if ple_key_meta.shape.len() < 2 || ple_key_meta.shape[0] != expected_ple_in {
                return Err(ModelError::ShapeMismatch(format!(
                    "{ple_key_name} expected [{expected_ple_in}, {hc_dim}], got {:?}",
                    ple_key_meta.shape
                )));
            }
            let ple_in_dim = ple_key_meta.shape[0];
            let key = planner.plan_matrix_f32_ok(ple_key_name, hc_dim, ple_in_dim)?;
            let value =
                planner.plan_matrix_f32_ok(format!("{lp}.ple_value.weight"), h, ple_in_dim)?;
            let norm_key = TypedPtr {
                ptr: planner.plan_vec_f32(format!("{lp}.ple_norm_key.weight"), hc_dim)?,
                dtype: DType::F32,
            };
            let norm_query = TypedPtr {
                ptr: planner.plan_vec_f32(format!("{lp}.ple_norm_query.weight"), hc_dim)?,
                dtype: DType::F32,
            };
            let norm_conv = TypedPtr {
                ptr: planner.plan_vec_f32(format!("{lp}.ple_norm_conv.weight"), hc_dim)?,
                dtype: DType::F32,
            };
            let conv1d = planner.plan_typed_vec(
                format!("{lp}.ple_conv1d.weight"),
                hc_dim * ple_meta.conv_kernel,
            )?;
            let slot = ple_slot_cursor;
            ple_slot_cursor += 1;
            Some(PleLayerWeights {
                ple_layer_slot: slot,
                key,
                value,
                norm_key,
                norm_query,
                norm_conv,
                conv1d,
            })
        } else {
            None
        };

        let (hc_attn, hc_ffn, attn_norm_bf16, ffn_norm_bf16) = match meta.arch_kind {
            HybridArchKind::Qwen4Exp => {
                let ha = planner.plan_hc_module(
                    format!("{lp}.hc_attn_norm.weight"),
                    Some(format!("{lp}.hc_attn_down_inject.weight")),
                    format!("{lp}.hc_attn_down.weight"),
                    format!("{lp}.hc_attn_up.weight"),
                    Some(format!("{lp}.hc_attn_inject.weight")),
                    hc_dim,
                    hc_lr,
                    hc,
                )?;
                let hf = planner.plan_hc_module(
                    format!("{lp}.hc_ffn_norm.weight"),
                    Some(format!("{lp}.hc_ffn_down_inject.weight")),
                    format!("{lp}.hc_ffn_down.weight"),
                    format!("{lp}.hc_ffn_up.weight"),
                    Some(format!("{lp}.hc_ffn_inject.weight")),
                    hc_dim,
                    hc_lr,
                    hc,
                )?;
                (Some(ha), Some(hf), None, None)
            }
            HybridArchKind::StandardMoe => {
                let an = planner.plan_vec_bf16(format!("{lp}.attn_norm.weight"), h)?;
                let fn_w = planner.plan_vec_bf16(format!("{lp}.ffn_norm.weight"), h)?;
                (None, None, Some(an), Some(fn_w))
            }
        };

        let mixer = if meta.layer_is_gdn[l] {
            let conv_ch = meta.gdn_conv_channels();
            let val_dim = meta.gdn_inner_size();
            let qkv_gate_name = format!("{lp}.attn_qkv_gate.weight");
            let qkv_proj = if gguf.tensor(&qkv_gate_name).is_some() {
                GdnQkvProj::Merged(planner.plan_matrix(qkv_gate_name, conv_ch + val_dim, h)?)
            } else {
                GdnQkvProj::Separate {
                    qkv: planner.plan_matrix(format!("{lp}.attn_qkv.weight"), conv_ch, h)?,
                    gate: planner.plan_matrix(format!("{lp}.attn_gate.weight"), val_dim, h)?,
                }
            };
            let ba_cat_name = format!("{lp}.ssm_beta_alpha.weight");
            let ba_proj = if gguf.tensor(&ba_cat_name).is_some() {
                GdnBaProj::Merged(planner.plan_matrix_f32_ok(
                    ba_cat_name,
                    2 * meta.gdn_v_heads,
                    h,
                )?)
            } else {
                GdnBaProj::Separate {
                    beta: planner.plan_matrix_f32_ok(
                        format!("{lp}.ssm_beta.weight"),
                        meta.gdn_v_heads,
                        h,
                    )?,
                    alpha: planner.plan_matrix_f32_ok(
                        format!("{lp}.ssm_alpha.weight"),
                        meta.gdn_v_heads,
                        h,
                    )?,
                }
            };
            let conv1d = planner.plan_typed_vec(
                format!("{lp}.ssm_conv1d.weight"),
                conv_ch * meta.gdn_conv_kernel,
            )?;
            let dt_bias = planner.plan_typed_vec(format!("{lp}.ssm_dt.bias"), meta.gdn_v_heads)?;
            let ssm_a_name = if gguf.tensor(&format!("{lp}.ssm_a")).is_some() {
                format!("{lp}.ssm_a")
            } else {
                format!("{lp}.ssm_a.weight")
            };
            let ssm_a_f32 = planner.plan_vec_f32(ssm_a_name, meta.gdn_v_heads)?;
            let ssm_norm =
                planner.plan_typed_vec(format!("{lp}.ssm_norm.weight"), meta.gdn_head_dim)?;
            let ssm_out = planner.plan_matrix(format!("{lp}.ssm_out.weight"), h, val_dim)?;
            let gdn_slot = gdn_slot_cursor;
            gdn_slot_cursor += 1;
            LayerTokenMixer::Gdn(GdnLayerWeights {
                gdn_slot,
                qkv_proj,
                ba_proj,
                conv1d,
                dt_bias,
                ssm_a_f32,
                ssm_norm,
                ssm_out,
            })
        } else {
            let attn_slot = attn_slot_cursor;
            attn_slot_cursor += 1;
            let q_name = format!("{lp}.attn_q.weight");
            let is_gated_q = gguf
                .tensor_meta(&q_name)
                .is_some_and(|m| m.shape.get(1).copied() == Some(2 * qd));
            if meta.arch_kind == HybridArchKind::Qwen4Exp || is_gated_q {
                let q_gate_proj = planner.plan_matrix(q_name, 2 * qd, h)?;
                let k_proj = planner.plan_matrix(format!("{lp}.attn_k.weight"), kvd, h)?;
                let v_proj = planner.plan_matrix(format!("{lp}.attn_v.weight"), kvd, h)?;
                let o_proj = planner.plan_matrix(format!("{lp}.attn_output.weight"), h, qd)?;
                let q_norm = if gguf.tensor(&format!("{lp}.attn_q_norm.weight")).is_some() {
                    Some(TypedPtr {
                        ptr: planner.plan_vec_f32(format!("{lp}.attn_q_norm.weight"), hd)?,
                        dtype: DType::F32,
                    })
                } else {
                    None
                };
                let k_norm = if gguf.tensor(&format!("{lp}.attn_k_norm.weight")).is_some() {
                    Some(TypedPtr {
                        ptr: planner.plan_vec_f32(format!("{lp}.attn_k_norm.weight"), hd)?,
                        dtype: DType::F32,
                    })
                } else {
                    None
                };
                let idx_q_name = format!("{lp}.indexer.q_proj.weight");
                let ratio = meta.qsa_compress_ratios.get(l).copied().unwrap_or(0);
                let indexer = if ratio > 0 && gguf.tensor(&idx_q_name).is_some() {
                    let iq = planner.plan_matrix(
                        idx_q_name,
                        meta.qsa_idx_heads * meta.qsa_idx_dim,
                        h,
                    )?;
                    let ik = planner.plan_matrix(
                        format!("{lp}.indexer.k_proj.weight"),
                        meta.qsa_idx_dim,
                        h,
                    )?;
                    let iqn = TypedPtr {
                        ptr: planner.plan_vec_f32(
                            format!("{lp}.indexer.q_norm.weight"),
                            meta.qsa_idx_dim,
                        )?,
                        dtype: DType::F32,
                    };
                    let ikn = TypedPtr {
                        ptr: planner.plan_vec_f32(
                            format!("{lp}.indexer.k_norm.weight"),
                            meta.qsa_idx_dim,
                        )?,
                        dtype: DType::F32,
                    };
                    Some(QsaIndexerWeights {
                        q_proj: iq,
                        k_proj: ik,
                        q_norm: iqn,
                        k_norm: ikn,
                        compress_ratio: ratio,
                    })
                } else {
                    None
                };
                LayerTokenMixer::Qsa(QsaLayerWeights {
                    attn_slot,
                    q_gate_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                    q_norm,
                    k_norm,
                    indexer,
                })
            } else {
                let q_proj = planner.plan_matrix(q_name, qd, h)?;
                let k_proj = planner.plan_matrix(format!("{lp}.attn_k.weight"), kvd, h)?;
                let v_proj = planner.plan_matrix(format!("{lp}.attn_v.weight"), kvd, h)?;
                let o_proj = planner.plan_matrix(format!("{lp}.attn_output.weight"), h, qd)?;
                let q_bias = if gguf.tensor(&format!("{lp}.attn_q.bias")).is_some() {
                    Some(planner.plan_vec_bf16(format!("{lp}.attn_q.bias"), qd)?)
                } else {
                    None
                };
                let k_bias = if gguf.tensor(&format!("{lp}.attn_k.bias")).is_some() {
                    Some(planner.plan_vec_bf16(format!("{lp}.attn_k.bias"), kvd)?)
                } else {
                    None
                };
                let v_bias = if gguf.tensor(&format!("{lp}.attn_v.bias")).is_some() {
                    Some(planner.plan_vec_bf16(format!("{lp}.attn_v.bias"), kvd)?)
                } else {
                    None
                };
                let q_norm = if gguf.tensor(&format!("{lp}.attn_q_norm.weight")).is_some() {
                    Some(planner.plan_vec_bf16(format!("{lp}.attn_q_norm.weight"), hd)?)
                } else {
                    None
                };
                let k_norm = if gguf.tensor(&format!("{lp}.attn_k_norm.weight")).is_some() {
                    Some(planner.plan_vec_bf16(format!("{lp}.attn_k_norm.weight"), hd)?)
                } else {
                    None
                };
                LayerTokenMixer::Gqa(GqaLayerWeights {
                    attn_slot,
                    q_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                    q_bias,
                    k_bias,
                    v_bias,
                    q_norm,
                    k_norm,
                })
            }
        };

        let router_name = format!("{lp}.ffn_gate_inp.weight");
        let ffn = if meta.num_experts > 0 && gguf.tensor(&router_name).is_some() {
            let router = planner.plan_matrix_f32_ok(router_name, meta.num_experts, h)?;
            let eff = meta.expert_ff_size;
            let gu_fused_name = format!("{lp}.ffn_gate_up_exps.weight");
            let (gate_up_disk, gate_up_fmt, cpu_gu_fmt, nvfp4_ggml_gu) = if let Some(m) =
                gguf.tensor_meta(&gu_fused_name)
            {
                if m.shape != [h, 2 * eff, meta.num_experts] {
                    return Err(ModelError::ShapeMismatch(format!(
                        "{gu_fused_name} expected [{h}, {}, {}], got {:?}",
                        2 * eff,
                        meta.num_experts,
                        m.shape
                    )));
                }
                let (path, base_off, slice_bytes) =
                    gguf.tensor_expert_slice_location(&gu_fused_name, 0)?;
                let nv_ggml = m.ggml_type == BASALT_TYPE_NVFP4_GGML;
                let (gpu_fmt, cpu_fmt) = pick_expert_formats(m.weight_format, h, nv_ggml);
                (
                    GateUpDiskSpec::Fused {
                        path: path.to_path_buf(),
                        base_offset: base_off,
                        expert_bytes: slice_bytes as usize,
                        wf: m.weight_format,
                    },
                    gpu_fmt,
                    cpu_fmt,
                    nv_ggml,
                )
            } else {
                let g_name = format!("{lp}.ffn_gate_exps.weight");
                let u_name = format!("{lp}.ffn_up_exps.weight");
                let gm = gguf
                    .tensor_meta(&g_name)
                    .ok_or_else(|| ModelError::MissingTensor(g_name.clone()))?;
                let um = gguf
                    .tensor_meta(&u_name)
                    .ok_or_else(|| ModelError::MissingTensor(u_name.clone()))?;
                if gm.shape != [h, eff, meta.num_experts] || um.shape != [h, eff, meta.num_experts]
                {
                    return Err(ModelError::ShapeMismatch(format!(
                        "expert gate/up shape mismatch at layer {l}: {:?} vs {:?}",
                        gm.shape, um.shape
                    )));
                }
                let (g_path, g_off, g_slice) = gguf.tensor_expert_slice_location(&g_name, 0)?;
                let (u_path, u_off, u_slice) = gguf.tensor_expert_slice_location(&u_name, 0)?;
                let nv_ggml = gm.ggml_type == BASALT_TYPE_NVFP4_GGML
                    && um.ggml_type == BASALT_TYPE_NVFP4_GGML;
                let (gpu_fmt, cpu_fmt) = if gm.weight_format == um.weight_format {
                    pick_expert_formats(gm.weight_format, h, nv_ggml)
                } else {
                    (Sm89MoeWeightFormat::Bf16, CpuExpertFormat::Bf16)
                };
                (
                    GateUpDiskSpec::Separate {
                        gate_path: g_path.to_path_buf(),
                        gate_base_offset: g_off,
                        gate_expert_bytes: g_slice as usize,
                        gate_wf: gm.weight_format,
                        up_path: u_path.to_path_buf(),
                        up_base_offset: u_off,
                        up_expert_bytes: u_slice as usize,
                        up_wf: um.weight_format,
                    },
                    gpu_fmt,
                    cpu_fmt,
                    nv_ggml,
                )
            };

            let d_name = format!("{lp}.ffn_down_exps.weight");
            let dm = gguf
                .tensor_meta(&d_name)
                .ok_or_else(|| ModelError::MissingTensor(d_name.clone()))?;
            if dm.shape != [eff, h, meta.num_experts] {
                return Err(ModelError::ShapeMismatch(format!(
                    "{d_name} expected [{eff}, {h}, {}], got {:?}",
                    meta.num_experts, dm.shape
                )));
            }
            let (d_path, d_off, d_slice) = gguf.tensor_expert_slice_location(&d_name, 0)?;
            let nv_ggml_d = dm.ggml_type == BASALT_TYPE_NVFP4_GGML;
            let (down_fmt, cpu_dn_fmt) = pick_expert_formats(dm.weight_format, eff, nv_ggml_d);

            let gate_bytes_stored = eff * gate_up_fmt.row_bytes(h);
            let down_bytes_stored = h * down_fmt.row_bytes(eff);
            let up_offset = align_up(gate_bytes_stored, TENSOR_ALIGN);
            let down_offset = align_up(up_offset + gate_bytes_stored, TENSOR_ALIGN);
            let blob_bytes = align_up(down_offset + down_bytes_stored, TENSOR_ALIGN);

            let group_key = (cpu_gu_fmt, cpu_dn_fmt, up_offset, down_offset);
            let bell_group = if let Some(pos) = bell_group_keys.iter().position(|k| *k == group_key)
            {
                pos
            } else {
                bell_group_keys.push(group_key);
                bell_group_keys.len() - 1
            };

            let moe_idx = expert_specs.len();
            expert_specs.push(LayerExpertDiskSpec {
                gate_up: gate_up_disk,
                down_path: d_path.to_path_buf(),
                down_base_offset: d_off,
                down_expert_bytes: d_slice as usize,
                down_wf: dm.weight_format,
                stored_gate_up_fmt: gate_up_fmt,
                stored_down_fmt: down_fmt,
                gate_bytes_stored,
                down_bytes_stored,
                up_offset,
                down_offset,
                blob_bytes,
                hidden_size: h,
                ff_size: eff,
            });

            let shexp_g_name = format!("{lp}.ffn_gate_shexp.weight");
            let shexp = if let Some(sm) = gguf.tensor_meta(&shexp_g_name) {
                if sm.shape.len() < 2 || sm.shape[1] == 0 {
                    return Err(ModelError::ShapeMismatch(format!(
                        "{shexp_g_name} invalid shape {:?}",
                        sm.shape
                    )));
                }
                let sh_ff = sm.shape[1];
                let gate_proj = planner.plan_matrix(shexp_g_name, sh_ff, h)?;
                let up_proj = planner.plan_matrix(format!("{lp}.ffn_up_shexp.weight"), sh_ff, h)?;
                let down_proj =
                    planner.plan_matrix(format!("{lp}.ffn_down_shexp.weight"), h, sh_ff)?;
                let gi_name = format!("{lp}.ffn_gate_inp_shexp.weight");
                let gate_inp = if gguf.tensor(&gi_name).is_some() {
                    Some(planner.plan_typed_vec(gi_name, h)?)
                } else {
                    None
                };
                Some(SharedExpertWeights {
                    gate_proj,
                    up_proj,
                    down_proj,
                    gate_inp,
                })
            } else {
                None
            };

            LayerFfnWeights::Moe(MoeFfnWeights {
                moe_idx,
                router,
                gate_up_fmt,
                down_fmt,
                up_offset,
                down_offset,
                bell_group,
                nvfp4_ggml_interleaved: nvfp4_ggml_gu || nv_ggml_d,
                shexp,
            })
        } else {
            let dense_g_name = format!("{lp}.ffn_gate.weight");
            let dense_meta = gguf
                .tensor_meta(&dense_g_name)
                .ok_or_else(|| ModelError::MissingTensor(dense_g_name.clone()))?;
            if dense_meta.shape.len() < 2 || dense_meta.shape[1] == 0 {
                return Err(ModelError::ShapeMismatch(format!(
                    "{dense_g_name} invalid shape {:?}",
                    dense_meta.shape
                )));
            }
            let dense_ff = dense_meta.shape[1];
            LayerFfnWeights::Dense {
                gate: planner.plan_matrix(dense_g_name, dense_ff, h)?,
                up: planner.plan_matrix(format!("{lp}.ffn_up.weight"), dense_ff, h)?,
                down: planner.plan_matrix(format!("{lp}.ffn_down.weight"), h, dense_ff)?,
            }
        };

        layers.push(HybridLayerWeights {
            ple: ple_w,
            hc_attn,
            hc_ffn,
            attn_norm_bf16,
            ffn_norm_bf16,
            mixer,
            ffn,
        });
    }

    Ok((
        planner,
        embed_tokens,
        final_norm,
        lm_head,
        layers,
        expert_specs,
        bell_group_keys,
    ))
}

fn load_ple_state(
    rt: &Arc<CudaRuntime>,
    gguf: &GgufFile,
    ple_meta: &GgufQwen4ExpPleMeta,
    max_ram_bytes: Option<usize>,
) -> Result<(PleRuntimeState, u64), ModelError> {
    let t_name = "per_layer_token_embd.weight";
    let t_meta = gguf
        .tensor_meta(t_name)
        .ok_or_else(|| ModelError::MissingTensor(t_name.to_string()))?;
    let (shard_path, file_offset, byte_len) = gguf.tensor_file_location(t_name)?;
    let head_dim = ple_meta.embedding_length_per_layer_input;
    if t_meta.shape.len() < 2
        || t_meta.shape[0] != head_dim
        || (t_meta.shape[1] as u64) < ple_meta.min_table_rows()
    {
        return Err(ModelError::ShapeMismatch(format!(
            "PLE table {t_name} expected [{head_dim}, >= {}], got {:?}",
            ple_meta.min_table_rows(),
            t_meta.shape
        )));
    }
    let num_rows = t_meta.shape[1];
    let table_dtype = t_meta.dtype;
    let elem_sz = match table_dtype {
        DType::Fp8E4m3 => 1usize,
        DType::Bf16 | DType::F16 => 2usize,
        DType::F32 => 4usize,
        other => {
            return Err(ModelError::InvalidConfig(format!(
                "unsupported PLE table dtype {other:?}"
            )));
        }
    };
    let row_bytes = head_dim
        .checked_mul(elem_sz)
        .ok_or_else(|| ModelError::InvalidConfig("PLE row_bytes overflow".into()))?;
    let expected_bytes = (num_rows as u64)
        .checked_mul(row_bytes as u64)
        .ok_or_else(|| ModelError::InvalidConfig("PLE expected_bytes overflow".into()))?;
    if byte_len != expected_bytes {
        return Err(ModelError::ShapeMismatch(format!(
            "PLE table byte_len {byte_len} != expected {expected_bytes}"
        )));
    }
    let table_scale = if let Some(smeta) = gguf.tensor_meta("per_layer_token_embd.scale") {
        let sraw = gguf.read_tensor_bytes("per_layer_token_embd.scale")?;
        match smeta.weight_format {
            WeightFormat::F32 if sraw.len() >= 4 => {
                f32::from_le_bytes([sraw[0], sraw[1], sraw[2], sraw[3]])
            }
            WeightFormat::F16 if sraw.len() >= 2 => {
                f16_to_f32(u16::from_le_bytes([sraw[0], sraw[1]]))
            }
            WeightFormat::Bf16 if sraw.len() >= 2 => {
                bf16_to_f32(u16::from_le_bytes([sraw[0], sraw[1]]))
            }
            other => {
                return Err(ModelError::InvalidConfig(format!(
                    "unsupported per_layer_token_embd.scale format {other:?} (len={})",
                    sraw.len()
                )));
            }
        }
    } else {
        1.0f32
    };

    let mem = read_mem_snapshot();
    let ram_budget = match max_ram_bytes {
        Some(b) => b,
        None => (mem.effective_available_bytes() as usize).saturating_sub(2usize << 30),
    };
    let total_usize = usize::try_from(byte_len).unwrap_or(usize::MAX);
    let can_pin = total_usize <= ram_budget && total_usize <= (16usize << 30);

    let (backing, loaded_bytes) = if can_pin {
        let alloc_len = align_up(total_usize.max(4096), system_page_size().max(4096) as usize);
        let mut hbuf = HostMmapBuffer::alloc(alloc_len, 0)
            .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
        let f = File::open(shard_path)?;
        f.read_exact_at(&mut hbuf.as_mut_slice()[..total_usize], file_offset)?;
        let pinned = PinnedHostMmap::register_existing_mapped(rt, hbuf)?;
        let dev_ptr = pinned.dev_ptr().ok_or_else(|| {
            ModelError::Cuda(CudaError::Unsupported(
                "zero-copy device pointer unavailable for PLE PinnedHostMmap".into(),
            ))
        })?;
        (
            PleTableBacking::PinnedZeroCopy {
                mmap: pinned,
                dev_ptr,
                table_dtype,
                table_scale,
                row_bytes,
                num_rows,
            },
            byte_len,
        )
    } else {
        let file = File::open(shard_path)?;
        (
            PleTableBacking::LazyDisk {
                file_offset,
                file,
                table_dtype,
                table_scale,
                row_bytes,
                num_rows,
            },
            0u64,
        )
    };

    let mut state = PleRuntimeState {
        meta: ple_meta.clone(),
        backing,
        mults_buf: GpuBuffer::empty(rt),
        vocab_sizes_buf: GpuBuffer::empty(rt),
        offsets_buf: GpuBuffer::empty(rt),
    };
    state.upload_meta_buffers(rt)?;
    Ok((state, loaded_bytes))
}

fn build_hybrid_topology(
    meta: &HybridMetaConfig,
    kv_dtype: DType,
    kv_page_tokens: usize,
) -> ModelTopology {
    let cfg = &meta.model_config;
    let attn_layers: Vec<usize> = (0..cfg.num_layers)
        .filter(|&l| !meta.layer_is_gdn[l])
        .collect();
    let bits: u8 = if kv_dtype == DType::Q8_0 { 8 } else { 16 };
    let kv_slots = if attn_layers.is_empty() {
        Vec::new()
    } else {
        vec![KvSlotSchema {
            name: if meta.arch_kind == HybridArchKind::Qwen4Exp {
                "qsa_kv".to_string()
            } else {
                "gqa_kv".to_string()
            },
            layer_indices: attn_layers,
            kind: KvSlotKind::SeparateKv {
                k_dtype: kv_dtype,
                v_dtype: kv_dtype,
                kv_heads: cfg.num_kv_heads.max(1),
                head_dim: cfg.head_dim.max(1),
                k_bits: bits,
                v_bits: bits,
            },
            page_tokens: kv_page_tokens.max(1),
            sliding_window: cfg.sliding_window,
        }]
    };
    let mut side_tables = Vec::new();
    if let Some(ref ple) = meta.ple {
        side_tables.push(SideTableSchema {
            name: "ple_ngram".to_string(),
            entry_bytes: ple.embedding_length_per_layer_input,
            num_entries: ple.min_table_rows() as usize,
            o_direct_async: true,
        });
    }
    ModelTopology {
        model_id: cfg.model_id.clone(),
        num_weight_layers: cfg.num_layers,
        num_exec_slots: cfg.num_layers,
        residual_streams: meta.hc_count,
        max_batch_slots: MAX_BATCH_SLOTS,
        max_context_len: cfg.max_context_len,
        vocab_size: cfg.vocab_size,
        pos_encoding: if meta.arch_kind == HybridArchKind::Qwen4Exp {
            PosEncodingKind::MRoPE3D
        } else {
            PosEncodingKind::Linear1D
        },
        kv_slots,
        running_state: RunningStateSchema::default(),
        side_tables,
        expert_layout: None,
    }
}

fn create_local_vram_broker(
    rt: &Arc<CudaRuntime>,
    max_vram_arena_bytes: Option<usize>,
) -> Result<Arc<VramBroker>, ModelError> {
    let (free_vram, total_vram) = rt.free_vram()?;
    let default_headroom = default_vram_headroom_mib_for_total(total_vram) << 20;
    let (slab_bytes, budget_bytes, headroom_bytes, enforce_live) =
        if let Some(req) = max_vram_arena_bytes {
            let slab = if req < (64 << 20) {
                2usize << 20
            } else if req < (512 << 20) {
                16usize << 20
            } else {
                256usize << 20
            };
            let slabs_needed = (req.div_ceil(slab).max(2) + 4).min((free_vram / slab).max(4));
            let hr = default_headroom.min(free_vram / 8);
            (slab, Some(slabs_needed * slab), hr, false)
        } else {
            let slab = if total_vram <= (9usize << 30) {
                16usize << 20
            } else {
                256usize << 20
            };
            let usable = free_vram.saturating_sub(default_headroom);
            let cap = if total_vram <= (9usize << 30) {
                usable.min(recommended_sm89_vram_budget_bytes(total_vram))
            } else {
                usable
            };
            let slabs = (cap / slab).max(2);
            (slab, Some(slabs * slab), default_headroom, true)
        };
    Ok(VramBroker::new(
        rt,
        VramBrokerConfig {
            budget_bytes,
            headroom_bytes,
            slab_bytes,
            enforce_live_headroom: enforce_live,
        },
    )?)
}

impl HybridMoeGgufModel {
    pub fn is_hybrid_moe_gguf(gguf: &GgufFile) -> bool {
        if gguf
            .architecture()
            .is_some_and(|a| a.eq_ignore_ascii_case("qwen4exp"))
        {
            return true;
        }
        gguf.to_hf_config().is_ok_and(|hf| hf.num_local_experts > 0)
    }

    pub fn open_gguf(
        rt: impl CudaRuntimeRef,
        sm89: Arc<Sm89Kernels>,
        sm89_moe: Arc<Sm89MoeKernels>,
        gemm: Arc<NvrtcGemmBackend>,
        path: impl AsRef<Path>,
        opts: HybridMoeLoadOptions,
    ) -> Result<Self, ModelError> {
        let gguf = GgufFile::open(path)?;
        Self::open_gguf_file(rt, sm89, sm89_moe, gemm, &gguf, opts)
    }

    pub fn open_gguf_file(
        rt: impl CudaRuntimeRef,
        sm89: Arc<Sm89Kernels>,
        sm89_moe: Arc<Sm89MoeKernels>,
        gemm: Arc<NvrtcGemmBackend>,
        gguf: &GgufFile,
        opts: HybridMoeLoadOptions,
    ) -> Result<Self, ModelError> {
        let t0 = Instant::now();
        let rt = rt.into_runtime_arc();
        rt.bind_current_thread()?;

        let (meta, kv_dtype) = parse_hybrid_meta_config(gguf, &opts)?;
        let (
            planner,
            raw_embed,
            raw_final_norm,
            raw_lm_head,
            raw_layers,
            expert_specs,
            bell_group_keys,
        ) = plan_dense_and_experts(gguf, &meta)?;

        let dense_bytes = align_up(planner.cursor.max(TENSOR_ALIGN), TENSOR_ALIGN);
        let dense_buf = GpuBuffer::alloc_zeroed(&rt, dense_bytes, rt.copy_stream)?;
        rt.blocking_sync_copy()?;
        let dense_slab = dense_buf.dev_ptr();
        let dense_read_bytes = planner.upload_to_vram(&rt, dense_slab)?;

        let embed_tokens = raw_embed.rebase(0, dense_slab);
        let final_norm = raw_final_norm.rebase(0, dense_slab);
        let lm_head = raw_lm_head.rebase(0, dense_slab);
        let layers: Vec<HybridLayerWeights> = raw_layers
            .into_iter()
            .map(|l| l.rebase(0, dense_slab))
            .collect();

        let (ple_state, ple_load_bytes) = if let Some(ref ple_meta) = meta.ple {
            let (st, lb) = load_ple_state(&rt, gguf, ple_meta, opts.max_ram_bytes)?;
            (Some(st), lb)
        } else {
            (None, 0u64)
        };
        let ple_host_bytes = ple_state.as_ref().map_or(0, |p| p.backing.host_bytes());

        let is_shared_vram_broker = opts.vram_broker.is_some();
        let vram_broker = match opts.vram_broker {
            Some(b) => b,
            None => create_local_vram_broker(&rt, opts.max_vram_arena_bytes)?,
        };
        let vram_owner_id = vram_broker.register_owner(&meta.model_config.model_id);
        let mut vram_owner_guard = VramOwnerGuard::new(Arc::clone(&vram_broker), vram_owner_id);

        let kv_pool = KvPagePool::new(&rt, &vram_broker, vram_owner_id, &meta, kv_dtype)?;
        let max_pages_per_layer = kv_pool.max_pages_total.max(1);
        let max_chunk_tokens = if meta.model_config.hidden_size >= 2048 {
            64
        } else {
            128
        };
        let scratch = HybridScratch::alloc(&rt, &meta, max_chunk_tokens, max_pages_per_layer)?;
        let mut seq_slots = Vec::with_capacity(MAX_BATCH_SLOTS);
        for _ in 0..MAX_BATCH_SLOTS {
            seq_slots.push(HybridSeqSlot::alloc(&rt, &meta)?);
        }

        let num_moe_layers = expert_specs.len();
        let expert_blob_bytes = expert_specs.iter().map(|s| s.blob_bytes).max().unwrap_or(0);

        let mut total_load_bytes = dense_read_bytes.saturating_add(ple_load_bytes);

        let (
            expert_store,
            disk_fallback,
            shared_bell,
            bell_groups,
            expert_vmm,
            expert_sb_bytes,
            expert_arena,
            expert_cache,
            initial_expert_slabs,
            expert_ptrs_buf,
        ) = if num_moe_layers > 0 && meta.num_experts > 0 {
            let fallback = Arc::new(GgufExpertDiskFallback::new(
                expert_specs,
                meta.num_experts,
                opts.shared_uring.clone(),
            ));
            let page = system_page_size().max(4096) as usize;
            let total_expert_bytes = num_moe_layers
                .saturating_mul(meta.num_experts)
                .saturating_mul(expert_blob_bytes);
            let chunk_bytes = if total_expert_bytes >= (64 << 20) {
                align_up(expert_blob_bytes.max(16 << 20), page)
            } else {
                let per_layer = meta.num_experts.saturating_mul(expert_blob_bytes);
                align_up(per_layer.min(4 << 20).max(expert_blob_bytes), page)
            };
            let store = Arc::new(HostVmmExpertStore::new(
                &rt,
                num_moe_layers,
                meta.num_experts,
                expert_blob_bytes,
                chunk_bytes,
            )?);

            let ram_remaining = match opts.max_ram_bytes {
                Some(b) => b.saturating_sub(ple_host_bytes),
                None => {
                    let mem = read_mem_snapshot();
                    (mem.effective_available_bytes() as usize)
                        .saturating_sub(2usize << 30)
                        .saturating_sub(ple_host_bytes)
                }
            };
            let target_host_bytes = ram_remaining.min(store.reserved_bytes());
            if target_host_bytes >= chunk_bytes {
                let experts_per_chunk = store.experts_per_chunk();
                let chunks_per_layer = store.chunks_per_layer();
                let n_exp = meta.num_experts;
                let blob = expert_blob_bytes;
                let fb_ref = Arc::clone(&fallback);
                let mut loaded_exp = 0u64;
                store.regrow_chunks(target_host_bytes, |chunk_idx, slice| {
                    let layer = chunk_idx / chunks_per_layer;
                    let in_layer = chunk_idx % chunks_per_layer;
                    let e_start = in_layer * experts_per_chunk;
                    let e_end = (e_start + experts_per_chunk).min(n_exp);
                    for (local_i, eid) in (e_start..e_end).enumerate() {
                        let off = local_i * blob;
                        let got = fb_ref.read_expert(layer, eid, &mut slice[off..off + blob])?;
                        loaded_exp = loaded_exp.saturating_add(got as u64);
                    }
                    Ok(())
                })?;
                total_load_bytes = total_load_bytes.saturating_add(loaded_exp);
            }

            let bell = match opts.shared_bell {
                Some(b) => b,
                None => {
                    let caps = HardwareCaps::detect();
                    SharedMoeBell::from_topology(&caps.cpu).map_err(|e| {
                        ModelError::InvalidConfig(format!("SharedMoeBell init: {e}"))
                    })?
                }
            };

            let payload_elems =
                (DEFAULT_BELL_MAX_TASKS * 2 * meta.model_config.hidden_size).max(4096);
            let mut bell_groups = Vec::with_capacity(bell_group_keys.len());
            for &(cpu_gu_fmt, cpu_dn_fmt, up_off, dn_off) in &bell_group_keys {
                let ctrl = MappedBellBuffer::allocate(
                    &rt,
                    std::mem::size_of::<BellControlBlock>().max(4096),
                )?;
                let payload = MappedBellBuffer::allocate(&rt, payload_elems * 4)?;
                let reg = register_store_on_shared_bell_with_kind(
                    &bell,
                    &ctrl,
                    &payload,
                    Arc::clone(&store),
                    Arc::clone(&fallback) as Arc<dyn HostExpertDiskFallback>,
                    false,
                    BellExpertKind::swiglu_with_offsets(cpu_gu_fmt, cpu_dn_fmt, up_off, dn_off),
                )?;
                bell_groups.push(BellGroupRuntime {
                    _ctrl: ctrl,
                    _payload: payload,
                    reg,
                    payload_elems,
                    seq: 0,
                });
            }

            let slab_bytes = vram_broker.slab_bytes();
            let expert_sb_bytes = SUPERBLOCK_BYTES.min(slab_bytes);
            if expert_blob_bytes == 0 || expert_blob_bytes > expert_sb_bytes {
                return Err(ModelError::InvalidConfig(format!(
                    "expert_blob_bytes {expert_blob_bytes} out of valid range 1..={expert_sb_bytes}"
                )));
            }
            let slots_per_sb = expert_sb_bytes / expert_blob_bytes;
            let sbs_per_slab = (slab_bytes / expert_sb_bytes).max(1);
            let all_slots = num_moe_layers * meta.num_experts;
            let requested_slots = opts.expert_cache_slots.map(|s| s.min(all_slots));
            let sbs_for_slots = |slots: usize| -> usize {
                if slots == 0 {
                    0
                } else if slots_per_sb >= 1 {
                    slots.div_ceil(slots_per_sb)
                } else {
                    slots * expert_blob_bytes.div_ceil(expert_sb_bytes)
                }
            };

            let snap = vram_broker.snapshot();
            let avail_broker_slabs = vram_broker
                .max_slabs()
                .saturating_sub(snap.total_leased_slabs() + snap.transient_slabs);
            let (free_vram, total_vram) = rt.free_vram()?;
            let headroom = if is_shared_vram_broker {
                snap.headroom_bytes
            } else {
                default_vram_headroom_mib_for_total(total_vram) << 20
            };
            let pooled_bytes = snap.free_physical_slabs.saturating_mul(slab_bytes);
            let live_usable = if opts.max_vram_arena_bytes.is_some() {
                free_vram.saturating_add(pooled_bytes)
            } else {
                let raw = free_vram
                    .saturating_sub(headroom)
                    .saturating_add(pooled_bytes);
                if total_vram <= (9usize << 30) {
                    let spent = dense_bytes + scratch.byte_len() + kv_pool.vmm.mapped_bytes();
                    raw.min(recommended_sm89_vram_budget_bytes(total_vram).saturating_sub(spent))
                } else {
                    raw
                }
            };
            let live_slabs = (live_usable / slab_bytes).min(avail_broker_slabs);

            let max_slabs_for_all = sbs_for_slots(all_slots).div_ceil(sbs_per_slab).max(1);
            let target_slabs = if let Some(cap_bytes) = opts.max_vram_arena_bytes {
                let cap_slabs = cap_bytes / slab_bytes;
                cap_slabs.min(live_slabs).min(max_slabs_for_all)
            } else if let Some(req_slots) = requested_slots {
                sbs_for_slots(req_slots)
                    .div_ceil(sbs_per_slab)
                    .min(live_slabs)
            } else {
                live_slabs.min(max_slabs_for_all)
            };

            let reserve_slabs = target_slabs.max(1);
            let mut expert_vmm =
                vram_broker.create_arena(vram_owner_id, reserve_slabs * slab_bytes)?;
            let mut mapped_slabs = 0usize;
            for idx in 0..target_slabs {
                match expert_vmm.map_slab(idx) {
                    Ok(_) => mapped_slabs += 1,
                    Err(CudaError::OutOfArena) => break,
                    Err(e) => return Err(ModelError::Cuda(e)),
                }
            }
            let mapped_sbs = mapped_slabs * sbs_per_slab;
            let max_slots_in_mapped = if slots_per_sb >= 1 {
                mapped_sbs * slots_per_sb
            } else {
                let sbs_per_slot = expert_blob_bytes.div_ceil(expert_sb_bytes);
                mapped_sbs / sbs_per_slot
            };
            let total_slots = match requested_slots {
                Some(req) => req.min(max_slots_in_mapped).min(all_slots),
                None => max_slots_in_mapped.min(all_slots),
            };

            let mut expert_arena = TwoSidedSuperblockArena::new(
                expert_vmm.base_ptr(),
                expert_vmm.reserved_bytes(),
                expert_sb_bytes,
            );
            let weights = vec![1u32; num_moe_layers];
            let slots_per_layer = allocate_weighted_slots(total_slots, meta.num_experts, &weights);
            let mut expert_cache = ExpertCacheBank::with_layer_slots_and_policy(
                meta.num_experts,
                &slots_per_layer,
                K_ADMIT_USES,
                K_VICTIM_HALF_LIFE,
            );
            expert_cache.allocate_striped_slots_from_arena(
                &mut expert_arena,
                expert_blob_bytes,
                &weights,
            )?;
            if total_slots > 0 {
                let seeded = expert_cache.seed_deterministic_fallback();
                seed_expert_cache_to_vram(
                    &rt,
                    &store,
                    fallback.as_ref(),
                    seeded,
                    expert_blob_bytes,
                )?;
            }

            let flat_ptrs = expert_cache.flat_vram_table();
            let expert_ptrs_buf = GpuBuffer::alloc(&rt, flat_ptrs.len().max(1) * 8)?;
            if !flat_ptrs.is_empty() {
                expert_ptrs_buf.copy_from_slice_sync(0, &flat_ptrs)?;
            }

            (
                Some(store),
                Some(fallback),
                Some(bell),
                bell_groups,
                expert_vmm,
                expert_sb_bytes,
                expert_arena,
                expert_cache,
                mapped_slabs,
                expert_ptrs_buf,
            )
        } else {
            let slab_bytes = vram_broker.slab_bytes();
            let expert_sb_bytes = SUPERBLOCK_BYTES.min(slab_bytes);
            let expert_vmm = vram_broker.create_arena(vram_owner_id, slab_bytes)?;
            let expert_arena =
                TwoSidedSuperblockArena::new(expert_vmm.base_ptr(), 0, expert_sb_bytes);
            let expert_cache = ExpertCacheBank::new(0, 0, 0, K_VICTIM_HALF_LIFE);
            (
                None,
                None,
                None,
                Vec::new(),
                expert_vmm,
                expert_sb_bytes,
                expert_arena,
                expert_cache,
                0,
                GpuBuffer::empty(&rt),
            )
        };

        let warm_dense_bundle = WarmRamBundle::new_immutable(&rt);
        let promo_stream = OwnedCuStream::new_non_blocking(&rt)?;
        let promo_comp_ev = OwnedCuEvent::new_blocking(&rt)?;
        let route_ready_ev = OwnedCuEvent::new_blocking(&rt)?;

        let host_broker_reg = if let Some(ref hmb) = opts.host_memory_broker {
            let mut client_ids = Vec::new();
            if let Some(ref store) = expert_store {
                client_ids.push(hmb.register_client(
                    EvictionTier::HostExpertVmm,
                    &format!("{}:experts", meta.model_config.model_id),
                    Arc::clone(store) as Arc<dyn HostEvictionCallback>,
                ));
            }
            client_ids.push(hmb.register_client(
                EvictionTier::WarmRamStandby,
                &format!("{}:warm_dense", meta.model_config.model_id),
                Arc::new(HybridWarmShadowEvictor {
                    bundle: Arc::clone(&warm_dense_bundle),
                }),
            ));
            if ple_host_bytes > 0
                && let Ok(pos) = isize::try_from(ple_host_bytes)
            {
                hmb.record_accounted_bytes(EvictionTier::AccountedPinned, pos);
            }
            Some(HybridHostBrokerReg {
                broker: Arc::clone(hmb),
                client_ids,
                accounted_pinned: ple_host_bytes,
            })
        } else {
            None
        };

        let topology = build_hybrid_topology(&meta, kv_dtype, kv_pool.page_tokens);
        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let load_gb_s = if load_ms > 0.0 {
            (total_load_bytes as f64) / (load_ms * 1e6)
        } else {
            0.0
        };
        let seq_vram: usize = seq_slots.iter().map(HybridSeqSlot::vram_bytes).sum();
        let ple_gpu_bytes = ple_state.as_ref().map_or(0, PleRuntimeState::gpu_bytes);
        let host_ram_bytes = expert_store
            .as_ref()
            .map_or(0, |s| s.mapped_bytes())
            .saturating_add(ple_host_bytes);
        let phase_profile = HybridMoePhaseProfile {
            load_ms,
            load_bytes: total_load_bytes,
            load_gb_s,
            dense_vram_bytes: dense_bytes + expert_ptrs_buf.len() + ple_gpu_bytes,
            expert_cache_vram_bytes: expert_vmm.mapped_bytes(),
            kv_vram_bytes: kv_pool.vmm.mapped_bytes() + seq_vram,
            scratch_vram_bytes: scratch.byte_len(),
            host_ram_bytes,
            ple_host_bytes,
            expert_slots_total: expert_cache.total_slots(),
            expert_hits: 0,
            expert_total: 0,
        };

        let m_cap = scratch.max_tokens;
        let h = meta.model_config.hidden_size;
        let top_k = meta.top_k.max(1);
        let vocab = meta.model_config.vocab_size;
        vram_owner_guard.disarm();

        Ok(Self {
            rt,
            sm89,
            sm89_moe,
            gemm,
            gguf_path: gguf.path.clone(),
            meta,
            topology,
            kv_dtype,
            dense_buf,
            dense_slab,
            dense_bytes,
            warm_dense_bundle,
            embed_tokens,
            final_norm,
            lm_head,
            layers,
            ple_state,
            num_moe_layers,
            expert_blob_bytes,
            expert_store,
            disk_fallback,
            _shared_bell: shared_bell,
            bell_groups,
            vram_broker,
            vram_owner_id,
            is_shared_vram_broker,
            kv_pool,
            expert_vmm,
            expert_sb_bytes,
            expert_arena,
            expert_cache,
            expert_cache_slots_cap: opts.expert_cache_slots,
            initial_expert_slabs,
            expert_ptrs_buf,
            expert_ptrs_dirty: false,
            promo_stream,
            promo_comp_ev,
            route_ready_ev,
            in_flight_promotions: Vec::new(),
            scratch,
            seq_slots,
            host_top_ids: vec![0u32; m_cap * top_k],
            host_top_weights: vec![0.0f32; m_cap * top_k],
            host_x_f32: vec![0.0f32; m_cap * h],
            host_x_bf16: vec![0u16; m_cap * h],
            host_cold_out: vec![0.0f32; m_cap * h],
            host_logits: vec![0.0f32; vocab],
            is_demoted: AtomicBool::new(false),
            all_res_expert_hits: 0,
            phase_profile,
            _host_broker_reg: host_broker_reg,
        })
    }

    pub fn runtime(&self) -> &Arc<CudaRuntime> {
        &self.rt
    }

    pub fn is_qwen4exp(&self) -> bool {
        self.meta.arch_kind == HybridArchKind::Qwen4Exp
    }

    pub fn phase_profile(&self) -> HybridMoePhaseProfile {
        let mut prof = self.phase_profile.clone();
        let tel = self.expert_cache.telemetry();
        prof.expert_cache_vram_bytes = self.expert_vmm.mapped_bytes();
        prof.kv_vram_bytes = self.kv_pool.vmm.mapped_bytes()
            + self
                .seq_slots
                .iter()
                .map(HybridSeqSlot::vram_bytes)
                .sum::<usize>();
        prof.host_ram_bytes = self.host_ram_used_bytes();
        prof.expert_slots_total = self.expert_cache.total_slots();
        prof.expert_hits = tel.total_vram_hits.saturating_add(self.all_res_expert_hits);
        prof.expert_total = tel.total_lookups.saturating_add(self.all_res_expert_hits);
        prof
    }

    pub fn reset_phase_profile(&mut self) {
        self.expert_cache.reset_telemetry();
        self.all_res_expert_hits = 0;
        self.phase_profile.expert_hits = 0;
        self.phase_profile.expert_total = 0;
    }

    pub fn expert_cache_telemetry(&self) -> ExpertCacheTelemetry {
        self.expert_cache.telemetry()
    }

    pub fn expert_hit_pct(&self) -> f32 {
        let (hits, misses) = self.expert_cache_stats();
        let total = hits.saturating_add(misses);
        if total > 0 {
            (hits as f64 / total as f64 * 100.0) as f32
        } else {
            100.0
        }
    }

    pub fn host_vmm_mapped_bytes(&self) -> usize {
        self.expert_store.as_ref().map_or(0, |s| s.mapped_bytes())
    }

    pub fn dense_vram_bytes(&self) -> usize {
        if self.is_demoted.load(Ordering::Acquire) {
            0
        } else {
            self.dense_buf.len()
                + self.expert_ptrs_buf.len()
                + self
                    .ple_state
                    .as_ref()
                    .map_or(0, PleRuntimeState::gpu_bytes)
        }
    }

    pub fn expert_cache_vram_bytes(&self) -> usize {
        self.expert_vmm.mapped_bytes()
    }

    fn ensure_not_demoted(&self) -> Result<(), ModelError> {
        if self.is_demoted.load(Ordering::Acquire) {
            return Err(ModelError::InvalidConfig(
                "HybridMoeGgufModel is demoted to warm RAM".into(),
            ));
        }
        Ok(())
    }

    fn sync_and_upload_expert_ptrs(&mut self, sync_all: bool) -> Result<(), ModelError> {
        if self.num_moe_layers == 0 {
            return Ok(());
        }
        let completed = if let Some(ref store) = self.expert_store {
            poll_and_sync_promotions_common(
                &self.rt,
                store,
                &mut self.expert_cache,
                &mut self.in_flight_promotions,
                sync_all,
            )?
        } else {
            false
        };
        if completed || self.expert_ptrs_dirty {
            let flat = self.expert_cache.flat_vram_table();
            if !flat.is_empty() && self.expert_ptrs_buf.len() >= flat.len() * 8 {
                self.expert_ptrs_buf
                    .copy_from_slice_async(0, &flat, self.rt.compute_stream)?;
            }
            self.expert_ptrs_dirty = false;
        }
        Ok(())
    }

    fn upload_expert_ptrs_now(&mut self) -> Result<(), ModelError> {
        if self.num_moe_layers == 0 {
            return Ok(());
        }
        let flat = self.expert_cache.flat_vram_table();
        if !flat.is_empty() && self.expert_ptrs_buf.len() >= flat.len() * 8 {
            self.expert_ptrs_buf
                .copy_from_slice_async(0, &flat, self.rt.compute_stream)?;
            self.rt.blocking_sync_compute()?;
        }
        self.expert_ptrs_dirty = false;
        Ok(())
    }

    fn launch_embed_lookup(
        &self,
        stream: CuStream,
        token_ids: CuDevicePtr,
        out_bf16: CuDevicePtr,
        num_tokens: usize,
    ) -> Result<(), ModelError> {
        let p = Sm89EmbedLookupParams {
            table: self.embed_tokens.ptr,
            token_ids,
            out: out_bf16,
            num_tokens: num_tokens as u32,
            hidden_size: self.meta.model_config.hidden_size as u32,
            vocab_size: self.meta.model_config.vocab_size as u32,
        };
        match self.embed_tokens.format {
            WeightFormat::Bf16 => self.sm89.launch_embed_lookup_bf16(stream, p)?,
            WeightFormat::F16 => self.sm89.launch_embed_lookup_f16(stream, p)?,
            WeightFormat::Q8_0 => self.sm89.launch_embed_lookup_q8_0(stream, p)?,
            WeightFormat::Q4K => self.sm89.launch_embed_lookup_q4_k(stream, p)?,
            WeightFormat::Q5K => self.sm89.launch_embed_lookup_q5_k(stream, p)?,
            WeightFormat::Q6K => self.sm89.launch_embed_lookup_q6_k(stream, p)?,
            WeightFormat::MxFp4 => self.sm89.launch_embed_lookup_mxfp4(stream, p)?,
            WeightFormat::NvFp4 => self.sm89.launch_embed_lookup_nvfp4(
                stream,
                Sm89NvFp4EmbedLookupParams {
                    table: self.embed_tokens.ptr,
                    token_ids,
                    out: out_bf16,
                    num_tokens: num_tokens as u32,
                    hidden_size: self.meta.model_config.hidden_size as u32,
                    vocab_size: self.meta.model_config.vocab_size as u32,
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

    #[allow(clippy::too_many_arguments)]
    fn launch_gemv_tiled(
        &self,
        stream: CuStream,
        x: CuDevicePtr,
        x_dtype: DType,
        w: DenseMatrix,
        y: CuDevicePtr,
        y_dtype: DType,
        m: usize,
    ) -> Result<(), ModelError> {
        let x_eb = if x_dtype == DType::F32 {
            4usize
        } else {
            2usize
        };
        let y_eb = if y_dtype == DType::F32 {
            4usize
        } else {
            2usize
        };
        let mut t0 = 0usize;
        while t0 < m {
            let m_sub = (m - t0).min(8);
            let x_ptr = x + (t0 * w.cols * x_eb) as u64;
            let y_ptr = y + (t0 * w.rows * y_eb) as u64;
            let p = Sm89GemvParams {
                x: x_ptr,
                w: w.ptr,
                y: y_ptr,
                m: m_sub as u32,
                n: w.rows as u32,
                k: w.cols as u32,
                x_dtype,
                y_dtype,
            };
            match w.format {
                WeightFormat::Bf16 => self.sm89.launch_gemv_bf16(stream, p)?,
                WeightFormat::F16 => self.sm89.launch_gemv_f16(stream, p)?,
                WeightFormat::Q8_0 => self.sm89.launch_gemv_q8_0(stream, p)?,
                WeightFormat::Q4K => self.sm89.launch_gemv_q4_k(stream, p)?,
                WeightFormat::Q5K => self.sm89.launch_gemv_q5_k(stream, p)?,
                WeightFormat::Q6K => self.sm89.launch_gemv_q6_k(stream, p)?,
                WeightFormat::MxFp4 => self.sm89.launch_gemv_mxfp4(stream, p)?,
                WeightFormat::NvFp4 => self.sm89.launch_gemv_nvfp4(
                    stream,
                    Sm89NvFp4GemvParams {
                        x: x_ptr,
                        w: w.ptr,
                        y: y_ptr,
                        m: m_sub as u32,
                        n: w.rows as u32,
                        k: w.cols as u32,
                        x_dtype,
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
            t0 += m_sub;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn linear_proj(
        &self,
        stream: CuStream,
        x: CuDevicePtr,
        x_dtype: DType,
        w: DenseMatrix,
        y: CuDevicePtr,
        y_dtype: DType,
        m: usize,
    ) -> Result<(), ModelError> {
        if m == 0 {
            return Ok(());
        }
        if w.format == WeightFormat::F32 {
            let (a_ptr, a_dt) = if x_dtype == DType::F32 {
                (x, DType::F32)
            } else {
                self.sm89_moe.launch_moe_combine_f32(
                    stream,
                    Sm89MoeCombineParams {
                        expert_outs: None,
                        top_weights: None,
                        routed_out: None,
                        shexp_out: Some(x),
                        shexp_gate: None,
                        out: self.scratch.x_in_f32,
                        num_tokens: m as u32,
                        hidden_size: w.cols as u32,
                        top_k: 0,
                        shexp_dtype: x_dtype,
                    },
                )?;
                (self.scratch.x_in_f32, DType::F32)
            };
            let _ = a_dt;
            let dst_f32 = if y_dtype == DType::F32 {
                y
            } else {
                self.scratch.block_out
            };
            self.gemm.matmul_ex(
                stream,
                GemmExOp {
                    m,
                    n: w.rows,
                    k: w.cols,
                    a: a_ptr,
                    b: w.ptr,
                    c: 0,
                    d: dst_f32,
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
            if y_dtype != DType::F32 {
                return Err(ModelError::InvalidConfig(
                    "F32 dense weight projection requires F32 output".into(),
                ));
            }
            return Ok(());
        }

        if m <= 8 || x_dtype != DType::Bf16 {
            return self.launch_gemv_tiled(stream, x, x_dtype, w, y, y_dtype, m);
        }

        match w.format {
            WeightFormat::Bf16 => {
                if y_dtype == DType::Bf16 {
                    self.gemm.matmul_nt(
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
                } else {
                    self.gemm.matmul_ex(
                        stream,
                        GemmExOp {
                            m,
                            n: w.rows,
                            k: w.cols,
                            a: x,
                            b: w.ptr,
                            c: 0,
                            d: y,
                            a_dtype: DType::Bf16,
                            b_dtype: DType::Bf16,
                            c_dtype: y_dtype,
                            d_dtype: y_dtype,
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
            }
            WeightFormat::F16 => {
                self.sm89.launch_cvt_bf16_to_f16(
                    stream,
                    x,
                    self.scratch.act_f16,
                    (m * w.cols) as u32,
                )?;
                self.gemm.matmul_ex(
                    stream,
                    GemmExOp {
                        m,
                        n: w.rows,
                        k: w.cols,
                        a: self.scratch.act_f16,
                        b: w.ptr,
                        c: 0,
                        d: y,
                        a_dtype: DType::F16,
                        b_dtype: DType::F16,
                        c_dtype: y_dtype,
                        d_dtype: y_dtype,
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
                    dst: self.scratch.dequant_w,
                    row_start: 0,
                    num_rows: w.rows as u32,
                    k: w.cols as u32,
                    dst_f16: false,
                };
                match wf {
                    WeightFormat::Q8_0 => self.sm89.launch_dequant_q8_0(stream, deq_p)?,
                    WeightFormat::Q4K => self.sm89.launch_dequant_q4_k(stream, deq_p)?,
                    WeightFormat::Q5K => self.sm89.launch_dequant_q5_k(stream, deq_p)?,
                    WeightFormat::Q6K => self.sm89.launch_dequant_q6_k(stream, deq_p)?,
                    WeightFormat::MxFp4 => self.sm89.launch_dequant_mxfp4(stream, deq_p)?,
                    WeightFormat::NvFp4 => self.sm89.launch_dequant_nvfp4(
                        stream,
                        Sm89NvFp4DequantParams {
                            w: w.ptr,
                            dst: self.scratch.dequant_w,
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
                            "unsupported SM89 prefill dequant format {other:?}"
                        )));
                    }
                }
                self.gemm.matmul_ex(
                    stream,
                    GemmExOp {
                        m,
                        n: w.rows,
                        k: w.cols,
                        a: x,
                        b: self.scratch.dequant_w,
                        c: 0,
                        d: y,
                        a_dtype: DType::Bf16,
                        b_dtype: DType::Bf16,
                        c_dtype: y_dtype,
                        d_dtype: y_dtype,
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
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_gate_up_swiglu_dense(
        &self,
        stream: CuStream,
        x: CuDevicePtr,
        x_dtype: DType,
        gate: DenseMatrix,
        up: DenseMatrix,
        out_bf16: CuDevicePtr,
        m: usize,
    ) -> Result<(), ModelError> {
        if m == 1
            && gate.format == up.format
            && gate.format != WeightFormat::F32
            && gate.nvfp4_ggml_interleaved == up.nvfp4_ggml_interleaved
        {
            let p = Sm89GateUpSwigluParams {
                x,
                w_gate: gate.ptr,
                w_up: up.ptr,
                out: out_bf16,
                n: gate.rows as u32,
                k: gate.cols as u32,
                x_dtype,
            };
            match gate.format {
                WeightFormat::Bf16 => self.sm89.launch_gemv_gate_up_swiglu_bf16(stream, p)?,
                WeightFormat::F16 => self.sm89.launch_gemv_gate_up_swiglu_f16(stream, p)?,
                WeightFormat::Q8_0 => self.sm89.launch_gemv_gate_up_swiglu_q8_0(stream, p)?,
                WeightFormat::Q4K => self.sm89.launch_gemv_gate_up_swiglu_q4_k(stream, p)?,
                WeightFormat::Q5K => self.sm89.launch_gemv_gate_up_swiglu_q5_k(stream, p)?,
                WeightFormat::Q6K => self.sm89.launch_gemv_gate_up_swiglu_q6_k(stream, p)?,
                WeightFormat::MxFp4 => self.sm89.launch_gemv_gate_up_swiglu_mxfp4(stream, p)?,
                WeightFormat::NvFp4 => self.sm89.launch_gemv_gate_up_swiglu_nvfp4(
                    stream,
                    Sm89NvFp4GateUpSwigluParams {
                        x,
                        w_gate: gate.ptr,
                        w_up: up.ptr,
                        out: out_bf16,
                        n: gate.rows as u32,
                        k: gate.cols as u32,
                        x_dtype,
                        ggml_interleaved: gate.nvfp4_ggml_interleaved,
                        w_scale: 1.0,
                    },
                )?,
                other => {
                    return Err(ModelError::InvalidConfig(format!(
                        "unsupported GateUpSwiGLU format {other:?}"
                    )));
                }
            }
            return Ok(());
        }
        self.linear_proj(
            stream,
            x,
            x_dtype,
            gate,
            self.scratch.shexp_gate_buf,
            DType::Bf16,
            m,
        )?;
        self.linear_proj(
            stream,
            x,
            x_dtype,
            up,
            self.scratch.shexp_up_buf,
            DType::Bf16,
            m,
        )?;
        self.sm89.launch_swiglu_bf16(
            stream,
            self.scratch.shexp_gate_buf,
            self.scratch.shexp_up_buf,
            out_bf16,
            (m * gate.rows) as u32,
        )?;
        Ok(())
    }

    fn gather_ple_for_chunk(&mut self, seq_slot: usize, chunk: &[u32]) -> Result<(), ModelError> {
        let Some(ref ple) = self.ple_state else {
            return Ok(());
        };
        let m = chunk.len();
        let ple_heads = ple.meta.total_heads();
        let ple_hd = ple.meta.embedding_length_per_layer_input;
        let ple_dim = ple_heads * ple_hd;
        let eos_id = ple.meta.eos_token_id as i32;

        let can_use_gpu_gather = ple.meta.ngram_size == 3
            && matches!(ple.backing, PleTableBacking::PinnedZeroCopy { .. });

        if can_use_gpu_gather {
            let PleTableBacking::PinnedZeroCopy {
                dev_ptr,
                table_dtype,
                table_scale,
                ..
            } = ple.backing
            else {
                unreachable!()
            };
            let prev_dev = self.seq_slots[seq_slot].ple_prev_tokens_dev.dev_ptr();
            self.sm89_moe.launch_ple_ngram_gather_f32(
                self.rt.compute_stream,
                Sm89PleNgramGatherParams {
                    ple_table: dev_ptr,
                    token_ids: self.scratch.token_ids,
                    prev_tokens: Some(prev_dev),
                    multipliers: ple.mults_buf.dev_ptr(),
                    head_vocab_sizes: ple.vocab_sizes_buf.dev_ptr(),
                    head_offsets: ple.offsets_buf.dev_ptr(),
                    ple_emb_out: self.scratch.ple_emb,
                    token_offset: 0,
                    num_tokens: m as u32,
                    ple_num_heads: ple_heads as u32,
                    ple_head_dim: ple_hd as u32,
                    eos_token_id: eos_id,
                    table_dtype,
                    table_scale,
                    advance_prev: true,
                },
            )?;
            let prev_host = &mut self.seq_slots[seq_slot].ple_prev_tokens_host;
            if m >= 2 {
                prev_host[0] = chunk[m - 2] as i32;
                prev_host[1] = chunk[m - 1] as i32;
            } else if m == 1 {
                prev_host[0] = prev_host[1];
                prev_host[1] = chunk[0] as i32;
            }
            return Ok(());
        }

        let n_gram = ple.meta.ngram_size;
        let per_gram = ple.meta.heads_per_ngram;
        let n_prev = n_gram - 1;
        let mut out_host = vec![0.0f32; m * ple_dim];
        let prev_host = &mut self.seq_slots[seq_slot].ple_prev_tokens_host;
        let mut ctx = vec![0i64; n_gram];
        for (ti, &tok) in chunk.iter().enumerate() {
            ctx[0] = tok as i64;
            let mut cut = false;
            for s in 1..n_gram {
                let p_tok = if ti >= s {
                    chunk[ti - s] as i32
                } else {
                    let back = s - ti;
                    if back <= n_prev {
                        prev_host[n_prev - back]
                    } else {
                        -1
                    }
                };
                if cut || p_tok < 0 || p_tok == eos_id {
                    cut = true;
                    ctx[s] = eos_id as i64;
                } else {
                    ctx[s] = p_tok as i64;
                }
            }
            for n in 2..=n_gram {
                let mut mixed = (ctx[0] as u64).wrapping_mul(ple.meta.layer_multipliers[0]);
                for (&c_tok, &mult) in ctx[1..n].iter().zip(&ple.meta.layer_multipliers[1..n]) {
                    mixed ^= (c_tok as u64).wrapping_mul(mult);
                }
                let base_h = (n - 2) * per_gram;
                for g in 0..per_gram {
                    let hi = base_h + g;
                    let row = ((mixed % ple.meta.head_vocab_sizes[hi]) + ple.meta.head_offsets[hi])
                        as usize;
                    let dst_off = ti * ple_dim + hi * ple_hd;
                    ple.backing.read_row_f32(
                        row,
                        ple_hd,
                        &mut out_host[dst_off..dst_off + ple_hd],
                    )?;
                }
            }
        }
        for &tok in chunk {
            if n_prev >= 1 {
                for i in 0..(n_prev - 1) {
                    prev_host[i] = prev_host[i + 1];
                }
                prev_host[n_prev - 1] = tok as i32;
            }
        }
        self.rt
            .copy_htod_slice_async(self.scratch.ple_emb, &out_host, self.rt.compute_stream)?;
        Ok(())
    }

    fn execute_cold_experts_on_cpu(
        &mut self,
        moe: &MoeFfnWeights,
        m: usize,
        cold_groups: &[(usize, Vec<(usize, f32)>)],
    ) -> Result<(), ModelError> {
        let h = self.meta.model_config.hidden_size;
        let eff = self.meta.expert_ff_size;
        let cold_out = &mut self.host_cold_out[..m * h];
        cold_out.fill(0.0);
        if cold_groups.is_empty() {
            return Ok(());
        }

        let grp = &mut self.bell_groups[moe.bell_group];
        let max_rows_per_wave = (grp.payload_elems / (2 * h)).max(1);
        let input_half_elems = max_rows_per_wave * h;

        let mut g_idx = 0usize;
        while g_idx < cold_groups.len() {
            let mut tasks: Vec<BellExpertTask> = Vec::new();
            let mut wave_map: Vec<(usize, Vec<(usize, f32)>)> = Vec::new();
            let mut row_cursor = 0usize;

            while g_idx < cold_groups.len() {
                let (eid, ref entries) = cold_groups[g_idx];
                if entries.len() > max_rows_per_wave {
                    if row_cursor > 0 {
                        break;
                    }
                    let mut sub_off = 0usize;
                    while sub_off < entries.len() {
                        let take = (entries.len() - sub_off).min(max_rows_per_wave);
                        let slice = &entries[sub_off..sub_off + take];
                        let lat_off = 0usize;
                        let out_off = input_half_elems;
                        for (bi, &(tok, _)) in slice.iter().enumerate() {
                            grp.reg
                                .write_payload_f32(
                                    lat_off + bi * h,
                                    &self.host_x_f32[tok * h..(tok + 1) * h],
                                )
                                .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
                        }
                        tasks.push(BellExpertTask {
                            expert_id: eid as u32,
                            batch_count: take as u32,
                            lat_offset_elems: lat_off as u32,
                            out_offset_elems: out_off as u32,
                            weight: 1.0,
                            flags: BELL_FLAG_ALLOW_MULTI_BATCH,
                            status: 0,
                            reserved: 0,
                        });
                        wave_map.push((out_off, slice.to_vec()));
                        sub_off += take;

                        grp.seq = grp.seq.wrapping_add(1);
                        if grp.seq == 0 {
                            grp.seq = 1;
                        }
                        grp.reg
                            .dispatch_host_async(
                                moe.moe_idx as u32,
                                h as u32,
                                eff as u32,
                                0.0,
                                std::mem::take(&mut tasks),
                                grp.seq,
                            )
                            .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
                        grp.reg
                            .wait_done(grp.seq)
                            .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
                        if grp
                            .reg
                            .control_snapshot()
                            .is_some_and(|s| s.status == caldera_cpu::BELL_STATUS_ERROR)
                        {
                            return Err(ModelError::InvalidConfig(
                                "SharedMoeBell returned error status during cold SwiGLU wave"
                                    .into(),
                            ));
                        }
                        let mut tmp = vec![0.0f32; h];
                        for (out_base, mapped) in wave_map.drain(..) {
                            for (bi, (tok, w)) in mapped.into_iter().enumerate() {
                                grp.reg
                                    .read_payload_f32(out_base + bi * h, &mut tmp)
                                    .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
                                let dst = &mut cold_out[tok * h..(tok + 1) * h];
                                for d in 0..h {
                                    dst[d] += w * tmp[d];
                                }
                            }
                        }
                    }
                    g_idx += 1;
                    continue;
                }

                if row_cursor + entries.len() > max_rows_per_wave {
                    break;
                }
                let lat_off = row_cursor * h;
                let out_off = input_half_elems + row_cursor * h;
                for (bi, &(tok, _)) in entries.iter().enumerate() {
                    grp.reg
                        .write_payload_f32(
                            lat_off + bi * h,
                            &self.host_x_f32[tok * h..(tok + 1) * h],
                        )
                        .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
                }
                tasks.push(BellExpertTask {
                    expert_id: eid as u32,
                    batch_count: entries.len() as u32,
                    lat_offset_elems: lat_off as u32,
                    out_offset_elems: out_off as u32,
                    weight: 1.0,
                    flags: BELL_FLAG_ALLOW_MULTI_BATCH,
                    status: 0,
                    reserved: 0,
                });
                wave_map.push((out_off, entries.clone()));
                row_cursor += entries.len();
                g_idx += 1;
            }

            if !tasks.is_empty() {
                grp.seq = grp.seq.wrapping_add(1);
                if grp.seq == 0 {
                    grp.seq = 1;
                }
                grp.reg
                    .dispatch_host_async(
                        moe.moe_idx as u32,
                        h as u32,
                        eff as u32,
                        0.0,
                        tasks,
                        grp.seq,
                    )
                    .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
                grp.reg
                    .wait_done(grp.seq)
                    .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
                if grp
                    .reg
                    .control_snapshot()
                    .is_some_and(|s| s.status == caldera_cpu::BELL_STATUS_ERROR)
                {
                    return Err(ModelError::InvalidConfig(
                        "SharedMoeBell returned error status during cold SwiGLU wave".into(),
                    ));
                }
                let mut tmp = vec![0.0f32; h];
                for (out_base, mapped) in wave_map {
                    for (bi, (tok, w)) in mapped.into_iter().enumerate() {
                        grp.reg
                            .read_payload_f32(out_base + bi * h, &mut tmp)
                            .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
                        let dst = &mut cold_out[tok * h..(tok + 1) * h];
                        for d in 0..h {
                            dst[d] += w * tmp[d];
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_moe_layer(
        &mut self,
        moe: &MoeFfnWeights,
        x_ptr: CuDevicePtr,
        x_dtype: DType,
        m: usize,
        layer_routed: &mut [Vec<usize>],
        step_hits: &mut u64,
        step_misses: &mut u64,
    ) -> Result<CuDevicePtr, ModelError> {
        let h = self.meta.model_config.hidden_size;
        let n_exp = self.meta.num_experts;
        let top_k = self.meta.top_k;
        let eff = self.meta.expert_ff_size;
        let stream = self.rt.compute_stream;

        self.linear_proj(
            stream,
            x_ptr,
            x_dtype,
            moe.router,
            self.scratch.router_logits,
            DType::F32,
            m,
        )?;

        self.sm89_moe.launch_moe_router_topk_f32(
            stream,
            Sm89MoeRouterTopkParams {
                logits: self.scratch.router_logits,
                top_ids: self.scratch.top_ids,
                top_weights: self.scratch.top_weights,
                num_tokens: m as u32,
                num_experts: n_exp as u32,
                top_k: top_k as u32,
                use_sigmoid: self.meta.use_sigmoid_router,
                norm_weights: self.meta.norm_router_weights,
            },
        )?;

        if (self.meta.expert_weights_scale - 1.0).abs() > 1e-7 {
            let n_w = m * top_k;
            self.rt
                .copy_dtoh_sync(&mut self.host_top_weights[..n_w], self.scratch.top_weights)?;
            for w in &mut self.host_top_weights[..n_w] {
                *w *= self.meta.expert_weights_scale;
            }
            self.rt
                .copy_htod_sync(self.scratch.top_weights, &self.host_top_weights[..n_w])?;
        }

        let all_resident = self.expert_cache.is_layer_all_resident(moe.moe_idx);
        let eptrs_layer = self.expert_ptrs_buf.dev_ptr() + ((moe.moe_idx * n_exp) * 8) as u64;
        let nv_params = Sm89MoeNvFp4ScaleParams {
            ggml_interleaved: moe.nvfp4_ggml_interleaved,
            ..Sm89MoeNvFp4ScaleParams::default()
        };

        if !all_resident {
            self.route_ready_ev.record(stream)?;
            self.route_ready_ev.stream_wait(self.rt.copy_stream)?;
            self.rt.copy_dtoh_slice_async(
                &mut self.host_top_ids[..m * top_k],
                self.scratch.top_ids,
                self.rt.copy_stream,
            )?;
            self.rt.copy_dtoh_slice_async(
                &mut self.host_top_weights[..m * top_k],
                self.scratch.top_weights,
                self.rt.copy_stream,
            )?;
            if x_dtype == DType::F32 {
                self.rt.copy_dtoh_slice_async(
                    &mut self.host_x_f32[..m * h],
                    x_ptr,
                    self.rt.copy_stream,
                )?;
            } else {
                self.rt.copy_dtoh_slice_async(
                    &mut self.host_x_bf16[..m * h],
                    x_ptr,
                    self.rt.copy_stream,
                )?;
            }
        }

        self.sm89_moe.launch_moe_gate_up_swiglu(
            stream,
            moe.gate_up_fmt,
            Sm89MoeGateUpSwigluParams {
                x: x_ptr,
                expert_ptrs: eptrs_layer,
                top_ids: self.scratch.top_ids,
                inter_out: self.scratch.moe_inter,
                up_offset_bytes: moe.up_offset as u64,
                num_tokens: m as u32,
                top_k: top_k as u32,
                num_experts: n_exp as u32,
                hidden_size: h as u32,
                ff_size: eff as u32,
                x_dtype,
                nvfp4: nv_params,
            },
        )?;
        self.sm89_moe.launch_moe_down_accum(
            stream,
            moe.down_fmt,
            Sm89MoeDownAccumParams {
                inter: self.scratch.moe_inter,
                expert_ptrs: eptrs_layer,
                top_ids: self.scratch.top_ids,
                top_weights: self.scratch.top_weights,
                out: self.scratch.routed_out,
                down_offset_bytes: moe.down_offset as u64,
                num_tokens: m as u32,
                top_k: top_k as u32,
                num_experts: n_exp as u32,
                hidden_size: h as u32,
                ff_size: eff as u32,
                accumulate: false,
                nvfp4: nv_params,
            },
        )?;

        let (shexp_out_opt, shexp_gate_opt) = if let Some(ref sh) = moe.shexp {
            self.launch_gate_up_swiglu_dense(
                stream,
                x_ptr,
                x_dtype,
                sh.gate_proj,
                sh.up_proj,
                self.scratch.shexp_gate_buf,
                m,
            )?;
            self.linear_proj(
                stream,
                self.scratch.shexp_gate_buf,
                DType::Bf16,
                sh.down_proj,
                self.scratch.shexp_out,
                DType::F32,
                m,
            )?;
            let g_ptr = if let Some(gi) = sh.gate_inp {
                self.sm89_moe.launch_shexp_gate_sigmoid_f32(
                    stream,
                    Sm89ShexpGateSigmoidParams {
                        x: x_ptr,
                        w_shexp: gi.ptr,
                        out_gate: self.scratch.shexp_sig,
                        num_tokens: m as u32,
                        hidden_size: h as u32,
                        x_dtype,
                        w_dtype: gi.dtype,
                    },
                )?;
                Some(self.scratch.shexp_sig)
            } else {
                None
            };
            (Some(self.scratch.shexp_out), g_ptr)
        } else {
            (None, None)
        };

        if all_resident {
            let count = (m * top_k) as u64;
            *step_hits += count;
            self.all_res_expert_hits = self.all_res_expert_hits.saturating_add(count);
            if shexp_out_opt.is_some() {
                self.sm89_moe.launch_moe_combine_f32(
                    stream,
                    Sm89MoeCombineParams {
                        expert_outs: None,
                        top_weights: None,
                        routed_out: Some(self.scratch.routed_out),
                        shexp_out: shexp_out_opt,
                        shexp_gate: shexp_gate_opt,
                        out: self.scratch.moe_out,
                        num_tokens: m as u32,
                        hidden_size: h as u32,
                        top_k: top_k as u32,
                        shexp_dtype: DType::F32,
                    },
                )?;
                return Ok(self.scratch.moe_out);
            }
            return Ok(self.scratch.routed_out);
        }

        self.rt.blocking_sync_copy()?;
        if x_dtype != DType::F32 {
            for i in 0..(m * h) {
                self.host_x_f32[i] = bf16_to_f32(self.host_x_bf16[i]);
            }
        }

        let vram_row = self
            .expert_cache
            .layer_vram_table(moe.moe_idx)
            .ok_or_else(|| ModelError::InvalidConfig("missing expert vram table".into()))?;
        let mut cold_map: HashMap<usize, Vec<(usize, f32)>> = HashMap::new();
        let routed_log = &mut layer_routed[moe.moe_idx];
        routed_log.reserve(m * top_k);

        for tok in 0..m {
            for ks in 0..top_k {
                let idx = tok * top_k + ks;
                let eid = self.host_top_ids[idx] as usize;
                if eid >= n_exp {
                    continue;
                }
                routed_log.push(eid);
                if vram_row[eid] != 0 {
                    *step_hits += 1;
                } else {
                    *step_misses += 1;
                    let wk = self.host_top_weights[idx];
                    cold_map.entry(eid).or_default().push((tok, wk));
                }
            }
        }

        if !cold_map.is_empty() {
            let mut cold_groups: Vec<(usize, Vec<(usize, f32)>)> = cold_map.into_iter().collect();
            cold_groups.sort_unstable_by_key(|(eid, _)| *eid);
            self.execute_cold_experts_on_cpu(moe, m, &cold_groups)?;
            self.rt.copy_htod_slice_async(
                self.scratch.cold_out,
                &self.host_cold_out[..m * h],
                stream,
            )?;
            self.sm89_moe.launch_moe_combine_f32(
                stream,
                Sm89MoeCombineParams {
                    expert_outs: None,
                    top_weights: None,
                    routed_out: Some(self.scratch.routed_out),
                    shexp_out: Some(self.scratch.cold_out),
                    shexp_gate: None,
                    out: self.scratch.routed_out,
                    num_tokens: m as u32,
                    hidden_size: h as u32,
                    top_k: top_k as u32,
                    shexp_dtype: DType::F32,
                },
            )?;
        }

        if shexp_out_opt.is_some() {
            self.sm89_moe.launch_moe_combine_f32(
                stream,
                Sm89MoeCombineParams {
                    expert_outs: None,
                    top_weights: None,
                    routed_out: Some(self.scratch.routed_out),
                    shexp_out: shexp_out_opt,
                    shexp_gate: shexp_gate_opt,
                    out: self.scratch.moe_out,
                    num_tokens: m as u32,
                    hidden_size: h as u32,
                    top_k: top_k as u32,
                    shexp_dtype: DType::F32,
                },
            )?;
            Ok(self.scratch.moe_out)
        } else {
            Ok(self.scratch.routed_out)
        }
    }

    fn ensure_kv_pages_for_chunk(
        &mut self,
        seq_slot: usize,
        new_total_len: usize,
    ) -> Result<usize, ModelError> {
        let n_attn = self.meta.num_attn_layers();
        if n_attn == 0 {
            return Ok(0);
        }
        let needed_pages = new_total_len.div_ceil(self.kv_pool.page_tokens);
        if needed_pages > self.scratch.max_pages_per_layer {
            return Err(ModelError::InvalidConfig(format!(
                "KV pages {needed_pages} exceeds capacity {}",
                self.scratch.max_pages_per_layer
            )));
        }
        for a_idx in 0..n_attn {
            while self.seq_slots[seq_slot].attn_pages[a_idx].len() < needed_pages {
                let p = self.kv_pool.alloc_page(&self.rt)?;
                self.seq_slots[seq_slot].attn_pages[a_idx].push(p);
            }
        }
        let mut flat_bt = vec![0u32; n_attn * self.scratch.max_pages_per_layer];
        for (a_idx, pages) in self.seq_slots[seq_slot].attn_pages.iter().enumerate() {
            let dst = a_idx * self.scratch.max_pages_per_layer;
            flat_bt[dst..dst + needed_pages].copy_from_slice(&pages[..needed_pages]);
        }
        self.rt.copy_htod_slice_async(
            self.scratch.block_tables,
            &flat_bt,
            self.rt.compute_stream,
        )?;
        Ok(needed_pages)
    }

    fn forward_tokens_inner(
        &mut self,
        seq_slot: usize,
        tokens: &[u32],
        want_logits: bool,
    ) -> Result<ForwardStepOutput, ModelError> {
        self.ensure_not_demoted()?;
        if seq_slot >= self.seq_slots.len() {
            return Err(ModelError::InvalidConfig(format!(
                "seq_slot {seq_slot} out of bounds ({})",
                self.seq_slots.len()
            )));
        }
        if tokens.is_empty() {
            return Err(ModelError::InvalidConfig(
                "forward requires at least 1 token".into(),
            ));
        }
        self.rt.bind_current_thread()?;

        let cfg = self.meta.model_config.clone();
        let h = cfg.hidden_size;
        let hc = self.meta.hc_count;
        let eps = cfg.rms_norm_eps as f32;
        let rope_theta = cfg.rope_theta as f32;
        let attn_scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
        let qsa_kv_fmt = if self.kv_dtype == DType::Q8_0 {
            Sm89QsaKvFormat::Q8_0
        } else {
            Sm89QsaKvFormat::Bf16
        };

        let mut total_hits = 0u64;
        let mut total_misses = 0u64;
        let mut offset = 0usize;
        let total_tokens = tokens.len();

        while offset < total_tokens {
            self.sync_and_upload_expert_ptrs(true)?;
            let m = (total_tokens - offset).min(self.scratch.max_tokens);
            let is_last_chunk = offset + m == total_tokens;
            let chunk = &tokens[offset..offset + m];
            let cur_past = self.seq_slots[seq_slot].seq_len;
            let new_len = cur_past + m;
            if new_len > cfg.max_context_len {
                return Err(ModelError::InvalidConfig(format!(
                    "sequence length {new_len} exceeds max_context_len {}",
                    cfg.max_context_len
                )));
            }

            let _ = self.ensure_kv_pages_for_chunk(seq_slot, new_len)?;
            self.rt
                .copy_htod_slice_async(self.scratch.token_ids, chunk, self.rt.compute_stream)?;
            self.gather_ple_for_chunk(seq_slot, chunk)?;

            self.launch_embed_lookup(
                self.rt.compute_stream,
                self.scratch.token_ids,
                self.scratch.embed_bf16,
                m,
            )?;
            self.sm89_moe.launch_hc_write_f32(
                self.rt.compute_stream,
                Sm89HcWriteParams {
                    r_mixed: self.scratch.zeros_hc,
                    inject_scale: None,
                    block_out: self.scratch.embed_bf16,
                    r_out: self.scratch.r_streams,
                    num_tokens: m as u32,
                    hidden_size: h as u32,
                    hc_count: hc as u32,
                    block_out_dtype: DType::Bf16,
                },
            )?;

            let mut layer_routed: Vec<Vec<usize>> =
                (0..self.num_moe_layers).map(|_| Vec::new()).collect();

            let num_layers = self.layers.len();
            for l in 0..num_layers {
                let lw = self.layers[l];
                let stream = self.rt.compute_stream;

                if let Some(ple_w) = lw.ple
                    && let Some(ref ple_st) = self.ple_state
                {
                    self.linear_proj(
                        stream,
                        self.scratch.ple_emb,
                        DType::F32,
                        ple_w.key,
                        self.scratch.ple_key_proj,
                        DType::F32,
                        m,
                    )?;
                    self.linear_proj(
                        stream,
                        self.scratch.ple_emb,
                        DType::F32,
                        ple_w.value,
                        self.scratch.ple_val_proj,
                        DType::F32,
                        m,
                    )?;
                    let hist_ptr =
                        self.seq_slots[seq_slot].ple_hists[ple_w.ple_layer_slot].dev_ptr();
                    self.sm89_moe.launch_ple_gate_conv_f32(
                        stream,
                        Sm89PleGateConvParams {
                            ple_key_proj: self.scratch.ple_key_proj,
                            ple_val_proj: self.scratch.ple_val_proj,
                            norm_key_w: ple_w.norm_key.ptr,
                            norm_query_w: ple_w.norm_query.ptr,
                            norm_conv_w: ple_w.norm_conv.ptr,
                            conv_w: ple_w.conv1d.ptr,
                            ple_hist: Some(hist_ptr),
                            r_streams: self.scratch.r_streams,
                            num_tokens: m as u32,
                            hidden_size: h as u32,
                            hc_count: hc as u32,
                            conv_kernel: ple_st.meta.conv_kernel as u32,
                            conv_dilation: ple_st.meta.ngram_size as u32,
                            norm_w_dtype: ple_w.norm_key.dtype,
                            conv_w_dtype: ple_w.conv1d.dtype,
                            eps,
                        },
                    )?;
                }

                let (mixer_in_ptr, mixer_in_dtype, has_hc_attn) = if let Some(hc_a) = lw.hc_attn {
                    self.sm89_moe.launch_hc_read_f32(
                        stream,
                        Sm89HcReadParams {
                            r_streams: self.scratch.r_streams,
                            norm_w: hc_a.norm.ptr,
                            down_w: Some(hc_a.down.ptr),
                            down_scales: None,
                            up_w: Some(hc_a.up.ptr),
                            up_scales: None,
                            inject_w: hc_a.inject.map(|t| t.ptr),
                            pre_gates: None,
                            pre_inject: None,
                            r_mix_w: None,
                            r_mixed_out: None,
                            x_in_out: Some(self.scratch.x_in_f32),
                            inject_scale_out: Some(self.scratch.inject_scale),
                            num_tokens: m as u32,
                            hidden_size: h as u32,
                            hc_count: hc as u32,
                            hc_lr: self.meta.hc_lr as u32,
                            norm_w_dtype: hc_a.norm.dtype,
                            down_w_dtype: hc_a.down.dtype,
                            down_scale_dtype: DType::F32,
                            up_w_dtype: hc_a.up.dtype,
                            up_scale_dtype: DType::F32,
                            inject_w_dtype: hc_a.inject.map_or(DType::F32, |t| t.dtype),
                            r_mix_per_token: false,
                            eps,
                        },
                    )?;
                    (self.scratch.x_in_f32, DType::F32, true)
                } else {
                    let an_ptr = lw
                        .attn_norm_bf16
                        .ok_or_else(|| ModelError::InvalidConfig("missing attn_norm".into()))?;
                    self.sm89.launch_rmsnorm_f32_bf16(
                        stream,
                        Sm89RmsNormParams {
                            x: self.scratch.r_streams,
                            weight: an_ptr,
                            out: self.scratch.norm_x_bf16,
                            rows: m as u32,
                            hidden_size: h as u32,
                            x_is_bf16: false,
                            w_is_bf16: true,
                            eps,
                        },
                    )?;
                    (self.scratch.norm_x_bf16, DType::Bf16, false)
                };

                match lw.mixer {
                    LayerTokenMixer::Gdn(gdn) => {
                        let conv_ch = self.meta.gdn_conv_channels();
                        let val_dim = self.meta.gdn_inner_size();
                        let key_dim = self.meta.gdn_qk_heads * self.meta.gdn_head_dim;
                        let (qkv_ptr, qkv_stride, z_ptr, z_stride) = match gdn.qkv_proj {
                            GdnQkvProj::Merged(mat) => {
                                self.linear_proj(
                                    stream,
                                    mixer_in_ptr,
                                    mixer_in_dtype,
                                    mat,
                                    self.scratch.gdn_qkvz,
                                    DType::F32,
                                    m,
                                )?;
                                let stride = conv_ch + val_dim;
                                (
                                    self.scratch.gdn_qkvz,
                                    stride,
                                    self.scratch.gdn_qkvz + (conv_ch * 4) as u64,
                                    stride,
                                )
                            }
                            GdnQkvProj::Separate { qkv, gate } => {
                                let z_base = self.scratch.gdn_qkvz + (m * conv_ch * 4) as u64;
                                self.linear_proj(
                                    stream,
                                    mixer_in_ptr,
                                    mixer_in_dtype,
                                    qkv,
                                    self.scratch.gdn_qkvz,
                                    DType::F32,
                                    m,
                                )?;
                                self.linear_proj(
                                    stream,
                                    mixer_in_ptr,
                                    mixer_in_dtype,
                                    gate,
                                    z_base,
                                    DType::F32,
                                    m,
                                )?;
                                (self.scratch.gdn_qkvz, conv_ch, z_base, val_dim)
                            }
                        };
                        let vh = self.meta.gdn_v_heads;
                        let (beta_raw_ptr, alpha_ptr, a_stride, b_stride) = match gdn.ba_proj {
                            GdnBaProj::Merged(mat) => {
                                self.linear_proj(
                                    stream,
                                    mixer_in_ptr,
                                    mixer_in_dtype,
                                    mat,
                                    self.scratch.gdn_ba,
                                    DType::F32,
                                    m,
                                )?;
                                (
                                    self.scratch.gdn_ba,
                                    self.scratch.gdn_ba + (vh * 4) as u64,
                                    2 * vh,
                                    2 * vh,
                                )
                            }
                            GdnBaProj::Separate { beta, alpha } => {
                                let a_base = self.scratch.gdn_ba + (m * vh * 4) as u64;
                                self.linear_proj(
                                    stream,
                                    mixer_in_ptr,
                                    mixer_in_dtype,
                                    beta,
                                    self.scratch.gdn_ba,
                                    DType::F32,
                                    m,
                                )?;
                                self.linear_proj(
                                    stream,
                                    mixer_in_ptr,
                                    mixer_in_dtype,
                                    alpha,
                                    a_base,
                                    DType::F32,
                                    m,
                                )?;
                                (self.scratch.gdn_ba, a_base, vh, vh)
                            }
                        };

                        self.sm89_moe.launch_gdn_alpha_beta_f32(
                            stream,
                            Sm89GdnAlphaBetaParams {
                                alpha_in: alpha_ptr,
                                beta_raw_in: beta_raw_ptr,
                                a_log: gdn.ssm_a_f32,
                                dt_bias: Some(gdn.dt_bias.ptr),
                                g_out: self.scratch.gdn_g,
                                beta_out: self.scratch.gdn_beta,
                                num_tokens: m as u32,
                                num_v_heads: vh as u32,
                                alpha_stride: a_stride as u32,
                                beta_stride: b_stride as u32,
                                ab_dtype: DType::F32,
                                dt_bias_dtype: gdn.dt_bias.dtype,
                                a_is_neg_exp: true,
                            },
                        )?;

                        let conv_state_ptr =
                            self.seq_slots[seq_slot].gdn_conv_states[gdn.gdn_slot].dev_ptr();
                        self.sm89_moe.launch_gdn_conv1d_silu_f32(
                            stream,
                            Sm89GdnConv1dSiluParams {
                                qkv_in: qkv_ptr,
                                conv_w: gdn.conv1d.ptr,
                                conv_bias: None,
                                conv_state: Some(conv_state_ptr),
                                out: self.scratch.gdn_conv_out,
                                num_tokens: m as u32,
                                channels: conv_ch as u32,
                                kernel_size: self.meta.gdn_conv_kernel as u32,
                                in_stride: qkv_stride as u32,
                                out_stride: conv_ch as u32,
                                in_dtype: DType::F32,
                                w_dtype: gdn.conv1d.dtype,
                                bias_dtype: DType::F32,
                            },
                        )?;

                        let s_state_ptr =
                            self.seq_slots[seq_slot].gdn_s_states[gdn.gdn_slot].dev_ptr();
                        self.sm89_moe.launch_gdn_recurrent_step_f32(
                            stream,
                            Sm89GdnRecurrentStepParams {
                                q_in: self.scratch.gdn_conv_out,
                                k_in: self.scratch.gdn_conv_out + (key_dim * 4) as u64,
                                v_in: self.scratch.gdn_conv_out + (2 * key_dim * 4) as u64,
                                z_in: Some(z_ptr),
                                g_in: self.scratch.gdn_g,
                                beta_in: self.scratch.gdn_beta,
                                ssm_norm_w: Some(gdn.ssm_norm.ptr),
                                s_state: s_state_ptr,
                                out: Some(self.scratch.gdn_out),
                                num_tokens: m as u32,
                                num_qk_heads: self.meta.gdn_qk_heads as u32,
                                num_v_heads: vh as u32,
                                d_k: self.meta.gdn_head_dim as u32,
                                d_v: self.meta.gdn_head_dim as u32,
                                q_stride: conv_ch as u32,
                                k_stride: conv_ch as u32,
                                v_stride: conv_ch as u32,
                                z_stride: z_stride as u32,
                                z_dtype: DType::F32,
                                norm_w_dtype: gdn.ssm_norm.dtype,
                                l2_norm_qk: true,
                                gqa_modulo: self.meta.gdn_gqa_modulo,
                                gate_sigmoid: self.meta.gdn_gate_sigmoid,
                                l2_eps: eps,
                                rms_eps: eps,
                            },
                        )?;

                        self.linear_proj(
                            stream,
                            self.scratch.gdn_out,
                            DType::F32,
                            gdn.ssm_out,
                            self.scratch.block_out,
                            DType::F32,
                            m,
                        )?;
                    }
                    LayerTokenMixer::Qsa(qsa) => {
                        let bt_ptr = self.scratch.block_tables
                            + (qsa.attn_slot * self.scratch.max_pages_per_layer * 4) as u64;
                        self.linear_proj(
                            stream,
                            mixer_in_ptr,
                            mixer_in_dtype,
                            qsa.q_gate_proj,
                            self.scratch.q_or_qg,
                            DType::F32,
                            m,
                        )?;
                        self.linear_proj(
                            stream,
                            mixer_in_ptr,
                            mixer_in_dtype,
                            qsa.k_proj,
                            self.scratch.k_buf,
                            DType::F32,
                            m,
                        )?;
                        self.linear_proj(
                            stream,
                            mixer_in_ptr,
                            mixer_in_dtype,
                            qsa.v_proj,
                            self.scratch.v_buf,
                            DType::F32,
                            m,
                        )?;

                        let (idx_k_in, idx_k_norm, idx_tail, idx_pooled, blk_sz, idx_d) =
                            if let Some(ix) = qsa.indexer {
                                self.linear_proj(
                                    stream,
                                    mixer_in_ptr,
                                    mixer_in_dtype,
                                    ix.q_proj,
                                    self.scratch.idx_q,
                                    DType::F32,
                                    m,
                                )?;
                                self.linear_proj(
                                    stream,
                                    mixer_in_ptr,
                                    mixer_in_dtype,
                                    ix.k_proj,
                                    self.scratch.idx_k,
                                    DType::F32,
                                    m,
                                )?;
                                (
                                    Some(self.scratch.idx_k),
                                    Some(ix.k_norm.ptr),
                                    Some(
                                        self.seq_slots[seq_slot].qsa_idx_tails[qsa.attn_slot]
                                            .dev_ptr(),
                                    ),
                                    Some(
                                        self.seq_slots[seq_slot].qsa_idx_pooled[qsa.attn_slot]
                                            .dev_ptr(),
                                    ),
                                    ix.compress_ratio as u32,
                                    self.meta.qsa_idx_dim as u32,
                                )
                            } else {
                                (None, None, None, None, 1u32, 0u32)
                            };

                        let norm_dt = qsa
                            .q_norm
                            .map(|t| t.dtype)
                            .or_else(|| qsa.k_norm.map(|t| t.dtype))
                            .unwrap_or(DType::F32);
                        self.sm89_moe.launch_qsa_prep_kv_append_f32(
                            stream,
                            Sm89QsaPrepKvAppendParams {
                                q_gate_in: self.scratch.q_or_qg,
                                k_in: self.scratch.k_buf,
                                v_in: self.scratch.v_buf,
                                idx_k_in,
                                q_norm_w: qsa.q_norm.map(|t| t.ptr),
                                k_norm_w: qsa.k_norm.map(|t| t.ptr),
                                idx_k_norm_w: idx_k_norm,
                                positions: None,
                                mrope_pos3: None,
                                block_table: Some(bt_ptr),
                                q_out: self.scratch.q_out,
                                gate_out: Some(self.scratch.gate_out),
                                k_cache: self.kv_pool.k_cache_base,
                                v_cache: self.kv_pool.v_cache_base,
                                idx_k_tail: idx_tail,
                                idx_pooled_k: idx_pooled,
                                num_tokens: m as u32,
                                num_q_heads: cfg.num_q_heads as u32,
                                num_kv_heads: cfg.num_kv_heads as u32,
                                head_dim: cfg.head_dim as u32,
                                idx_dim: idx_d,
                                rotary_dim: self.meta.rotary_dim as u32,
                                mrope_sections: self.meta.mrope_sections,
                                mrope_interleaved: self.meta.mrope_interleaved,
                                page_size: self.kv_pool.page_tokens as u32,
                                block_size: blk_sz,
                                start_pos: cur_past as u32,
                                q_gate_stride: (cfg.q_dim() * 2) as u32,
                                k_stride: cfg.kv_dim() as u32,
                                v_stride: cfg.kv_dim() as u32,
                                idx_k_stride: idx_d,
                                in_dtype: DType::F32,
                                norm_w_dtype: norm_dt,
                                q_out_dtype: DType::F32,
                                gate_out_dtype: DType::F32,
                                kv_format: qsa_kv_fmt,
                                eps,
                                rope_theta,
                            },
                        )?;

                        let (sel_blk_sz, max_sel_cur) = if let Some(ix) = qsa.indexer {
                            let top_k_blocks = (self.meta.qsa_idx_top_k / ix.compress_ratio) as u32;
                            self.sm89_moe.launch_qsa_indexer_select_f32(
                                stream,
                                Sm89QsaIndexerSelectParams {
                                    idx_q_in: self.scratch.idx_q,
                                    idx_q_norm_w: Some(ix.q_norm.ptr),
                                    idx_pooled_k: idx_pooled.expect("qsa idx_pooled allocated"),
                                    positions: None,
                                    mrope_pos3: None,
                                    scores_scratch: self.scratch.idx_scores,
                                    selected_blocks: self.scratch.idx_sel_blocks,
                                    selected_counts: self.scratch.idx_sel_counts,
                                    num_queries: m as u32,
                                    idx_heads: self.meta.qsa_idx_heads as u32,
                                    idx_dim: self.meta.qsa_idx_dim as u32,
                                    rotary_dim: self.meta.rotary_dim as u32,
                                    mrope_sections: self.meta.mrope_sections,
                                    mrope_interleaved: self.meta.mrope_interleaved,
                                    start_pos: cur_past as u32,
                                    block_size: ix.compress_ratio as u32,
                                    top_k_budget: top_k_blocks,
                                    max_sel: self.scratch.max_sel as u32,
                                    idx_q_stride: (self.meta.qsa_idx_heads * self.meta.qsa_idx_dim)
                                        as u32,
                                    max_blocks_stride: self.scratch.max_idx_blocks_stride as u32,
                                    emit_token_indices: false,
                                    idx_q_dtype: DType::F32,
                                    norm_w_dtype: ix.q_norm.dtype,
                                    eps,
                                    rope_theta,
                                },
                            )?;
                            (ix.compress_ratio as u32, self.scratch.max_sel as u32)
                        } else {
                            let all_kv = new_len as u32;
                            let sel_blocks: Vec<u32> = (0..m).flat_map(|_| 0..all_kv).collect();
                            let sel_counts: Vec<u32> =
                                (0..m).map(|i| (cur_past + i + 1) as u32).collect();
                            let tmp_sel = GpuBuffer::alloc(&self.rt, sel_blocks.len().max(1) * 4)?;
                            tmp_sel.copy_from_slice_async(0, &sel_blocks, stream)?;
                            let tmp_cnt = GpuBuffer::alloc(&self.rt, sel_counts.len().max(1) * 4)?;
                            tmp_cnt.copy_from_slice_async(0, &sel_counts, stream)?;
                            let attn_out_dt = if m > 8 { DType::Bf16 } else { DType::F32 };
                            self.sm89_moe.launch_qsa_indexed_attn_f32(
                                stream,
                                Sm89QsaIndexedAttnParams {
                                    q: self.scratch.q_out,
                                    gate: Some(self.scratch.gate_out),
                                    k_cache: self.kv_pool.k_cache_base,
                                    v_cache: self.kv_pool.v_cache_base,
                                    block_table: Some(bt_ptr),
                                    selected_blocks: tmp_sel.dev_ptr(),
                                    selected_counts: tmp_cnt.dev_ptr(),
                                    positions: None,
                                    out: self.scratch.attn_out,
                                    num_queries: m as u32,
                                    num_q_heads: cfg.num_q_heads as u32,
                                    num_kv_heads: cfg.num_kv_heads as u32,
                                    head_dim: cfg.head_dim as u32,
                                    page_size: self.kv_pool.page_tokens as u32,
                                    sel_block_size: 1,
                                    max_sel: all_kv,
                                    start_pos: cur_past as u32,
                                    total_kv_len: new_len as u32,
                                    q_dtype: DType::F32,
                                    gate_dtype: DType::F32,
                                    out_dtype: attn_out_dt,
                                    kv_format: qsa_kv_fmt,
                                    causal: true,
                                    scale: attn_scale,
                                },
                            )?;
                            self.rt.blocking_sync_compute()?;
                            self.linear_proj(
                                stream,
                                self.scratch.attn_out,
                                attn_out_dt,
                                qsa.o_proj,
                                self.scratch.block_out,
                                DType::F32,
                                m,
                            )?;
                            (0u32, 0u32)
                        };

                        if sel_blk_sz > 0 {
                            let attn_out_dt = if m > 8 { DType::Bf16 } else { DType::F32 };
                            self.sm89_moe.launch_qsa_indexed_attn_f32(
                                stream,
                                Sm89QsaIndexedAttnParams {
                                    q: self.scratch.q_out,
                                    gate: Some(self.scratch.gate_out),
                                    k_cache: self.kv_pool.k_cache_base,
                                    v_cache: self.kv_pool.v_cache_base,
                                    block_table: Some(bt_ptr),
                                    selected_blocks: self.scratch.idx_sel_blocks,
                                    selected_counts: self.scratch.idx_sel_counts,
                                    positions: None,
                                    out: self.scratch.attn_out,
                                    num_queries: m as u32,
                                    num_q_heads: cfg.num_q_heads as u32,
                                    num_kv_heads: cfg.num_kv_heads as u32,
                                    head_dim: cfg.head_dim as u32,
                                    page_size: self.kv_pool.page_tokens as u32,
                                    sel_block_size: sel_blk_sz,
                                    max_sel: max_sel_cur,
                                    start_pos: cur_past as u32,
                                    total_kv_len: new_len as u32,
                                    q_dtype: DType::F32,
                                    gate_dtype: DType::F32,
                                    out_dtype: attn_out_dt,
                                    kv_format: qsa_kv_fmt,
                                    causal: true,
                                    scale: attn_scale,
                                },
                            )?;
                            self.linear_proj(
                                stream,
                                self.scratch.attn_out,
                                attn_out_dt,
                                qsa.o_proj,
                                self.scratch.block_out,
                                DType::F32,
                                m,
                            )?;
                        }
                    }
                    LayerTokenMixer::Gqa(gqa) => {
                        let bt_ptr = self.scratch.block_tables
                            + (gqa.attn_slot * self.scratch.max_pages_per_layer * 4) as u64;
                        self.linear_proj(
                            stream,
                            mixer_in_ptr,
                            mixer_in_dtype,
                            gqa.q_proj,
                            self.scratch.q_out,
                            DType::Bf16,
                            m,
                        )?;
                        self.linear_proj(
                            stream,
                            mixer_in_ptr,
                            mixer_in_dtype,
                            gqa.k_proj,
                            self.scratch.k_buf,
                            DType::Bf16,
                            m,
                        )?;
                        self.linear_proj(
                            stream,
                            mixer_in_ptr,
                            mixer_in_dtype,
                            gqa.v_proj,
                            self.scratch.v_buf,
                            DType::Bf16,
                            m,
                        )?;
                        self.sm89.launch_qk_norm_rope_kv_append_bf16(
                            stream,
                            Sm89QkNormRopeKvAppendParams {
                                q_io: self.scratch.q_out,
                                k_in: self.scratch.k_buf,
                                v_in: self.scratch.v_buf,
                                q_bias: gqa.q_bias,
                                k_bias: gqa.k_bias,
                                v_bias: gqa.v_bias,
                                q_norm: gqa.q_norm,
                                k_norm: gqa.k_norm,
                                k_cache: self.kv_pool.k_cache_base,
                                v_cache: self.kv_pool.v_cache_base,
                                block_table: Some(bt_ptr),
                                step_meta: None,
                                num_tokens: m as u32,
                                num_q_heads: cfg.num_q_heads as u32,
                                num_kv_heads: cfg.num_kv_heads as u32,
                                head_dim: cfg.head_dim as u32,
                                rotary_dim: self.meta.rotary_dim as u32,
                                page_size: self.kv_pool.page_tokens as u32,
                                start_pos: cur_past as u32,
                                norm_w_is_bf16: true,
                                interleaved: self.meta.rope_interleaved,
                                eps,
                                rope_theta,
                                k_scale: 1.0,
                                v_scale: 1.0,
                            },
                        )?;
                        if m <= 8 {
                            let splits = choose_sm89_decode_splits(
                                cfg.num_q_heads as u32,
                                new_len as u32,
                                false,
                            );
                            self.sm89.launch_flash_attn_decode_splitk_bf16(
                                stream,
                                Sm89FlashAttnSplitKParams {
                                    q: self.scratch.q_out,
                                    k_cache: self.kv_pool.k_cache_base,
                                    v_cache: self.kv_pool.v_cache_base,
                                    block_table: Some(bt_ptr),
                                    step_meta: None,
                                    partial_ml: (splits > 1).then_some(self.scratch.splitk_ml),
                                    partial_o: (splits > 1).then_some(self.scratch.splitk_o),
                                    out: self.scratch.attn_out,
                                    q_len: m as u32,
                                    past_len: cur_past as u32,
                                    total_kv_len: new_len as u32,
                                    num_q_heads: cfg.num_q_heads as u32,
                                    num_kv_heads: cfg.num_kv_heads as u32,
                                    head_dim: cfg.head_dim as u32,
                                    page_size: self.kv_pool.page_tokens as u32,
                                    num_splits: splits,
                                    scale: attn_scale,
                                    k_scale: 1.0,
                                    v_scale: 1.0,
                                    causal: true,
                                },
                            )?;
                        } else {
                            self.sm89.launch_flash_attn_prefill_bf16(
                                stream,
                                Sm89FlashAttnParams {
                                    q: self.scratch.q_out,
                                    k_cache: self.kv_pool.k_cache_base,
                                    v_cache: self.kv_pool.v_cache_base,
                                    block_table: Some(bt_ptr),
                                    out: self.scratch.attn_out,
                                    q_len: m as u32,
                                    past_len: cur_past as u32,
                                    total_kv_len: new_len as u32,
                                    num_q_heads: cfg.num_q_heads as u32,
                                    num_kv_heads: cfg.num_kv_heads as u32,
                                    head_dim: cfg.head_dim as u32,
                                    page_size: self.kv_pool.page_tokens as u32,
                                    scale: attn_scale,
                                    causal: true,
                                },
                            )?;
                        }
                        self.linear_proj(
                            stream,
                            self.scratch.attn_out,
                            DType::Bf16,
                            gqa.o_proj,
                            self.scratch.block_out,
                            DType::F32,
                            m,
                        )?;
                    }
                }

                self.sm89_moe.launch_hc_write_f32(
                    stream,
                    Sm89HcWriteParams {
                        r_mixed: self.scratch.r_streams,
                        inject_scale: if has_hc_attn {
                            Some(self.scratch.inject_scale)
                        } else {
                            None
                        },
                        block_out: self.scratch.block_out,
                        r_out: self.scratch.r_streams,
                        num_tokens: m as u32,
                        hidden_size: h as u32,
                        hc_count: hc as u32,
                        block_out_dtype: DType::F32,
                    },
                )?;

                let (ffn_in_ptr, ffn_in_dtype, has_hc_ffn) = if let Some(hc_f) = lw.hc_ffn {
                    self.sm89_moe.launch_hc_read_f32(
                        stream,
                        Sm89HcReadParams {
                            r_streams: self.scratch.r_streams,
                            norm_w: hc_f.norm.ptr,
                            down_w: Some(hc_f.down.ptr),
                            down_scales: None,
                            up_w: Some(hc_f.up.ptr),
                            up_scales: None,
                            inject_w: hc_f.inject.map(|t| t.ptr),
                            pre_gates: None,
                            pre_inject: None,
                            r_mix_w: None,
                            r_mixed_out: None,
                            x_in_out: Some(self.scratch.x_in_f32),
                            inject_scale_out: Some(self.scratch.inject_scale),
                            num_tokens: m as u32,
                            hidden_size: h as u32,
                            hc_count: hc as u32,
                            hc_lr: self.meta.hc_lr as u32,
                            norm_w_dtype: hc_f.norm.dtype,
                            down_w_dtype: hc_f.down.dtype,
                            down_scale_dtype: DType::F32,
                            up_w_dtype: hc_f.up.dtype,
                            up_scale_dtype: DType::F32,
                            inject_w_dtype: hc_f.inject.map_or(DType::F32, |t| t.dtype),
                            r_mix_per_token: false,
                            eps,
                        },
                    )?;
                    (self.scratch.x_in_f32, DType::F32, true)
                } else {
                    let fn_ptr = lw
                        .ffn_norm_bf16
                        .ok_or_else(|| ModelError::InvalidConfig("missing ffn_norm".into()))?;
                    self.sm89.launch_rmsnorm_f32_bf16(
                        stream,
                        Sm89RmsNormParams {
                            x: self.scratch.r_streams,
                            weight: fn_ptr,
                            out: self.scratch.norm_x_bf16,
                            rows: m as u32,
                            hidden_size: h as u32,
                            x_is_bf16: false,
                            w_is_bf16: true,
                            eps,
                        },
                    )?;
                    (self.scratch.norm_x_bf16, DType::Bf16, false)
                };

                let ffn_out_ptr = match lw.ffn {
                    LayerFfnWeights::Dense { gate, up, down } => {
                        self.launch_gate_up_swiglu_dense(
                            stream,
                            ffn_in_ptr,
                            ffn_in_dtype,
                            gate,
                            up,
                            self.scratch.shexp_gate_buf,
                            m,
                        )?;
                        self.linear_proj(
                            stream,
                            self.scratch.shexp_gate_buf,
                            DType::Bf16,
                            down,
                            self.scratch.block_out,
                            DType::F32,
                            m,
                        )?;
                        self.scratch.block_out
                    }
                    LayerFfnWeights::Moe(moe) => self.run_moe_layer(
                        &moe,
                        ffn_in_ptr,
                        ffn_in_dtype,
                        m,
                        &mut layer_routed,
                        &mut total_hits,
                        &mut total_misses,
                    )?,
                };

                self.sm89_moe.launch_hc_write_f32(
                    stream,
                    Sm89HcWriteParams {
                        r_mixed: self.scratch.r_streams,
                        inject_scale: if has_hc_ffn {
                            Some(self.scratch.inject_scale)
                        } else {
                            None
                        },
                        block_out: ffn_out_ptr,
                        r_out: self.scratch.r_streams,
                        num_tokens: m as u32,
                        hidden_size: h as u32,
                        hc_count: hc as u32,
                        block_out_dtype: DType::F32,
                    },
                )?;
            }

            if self.num_moe_layers > 0
                && layer_routed.iter().any(|v| !v.is_empty())
                && let (Some(store), Some(fb)) =
                    (self.expert_store.as_ref(), self.disk_fallback.as_ref())
            {
                let phase = if m <= 8 {
                    CachePhase::Decode
                } else {
                    CachePhase::Prefill
                };
                let max_promos = ExpertCacheBank::default_decode_promo_cap(m);
                let (_h, _ms, queued) = self.expert_cache.record_step_async_tokens_with_phase(
                    &layer_routed,
                    m,
                    max_promos,
                    phase,
                );
                if !queued.is_empty() {
                    self.expert_ptrs_dirty = true;
                    let store_arc = Arc::clone(store);
                    let fb_arc = Arc::clone(fb);
                    let _ = schedule_async_promotions_common(
                        &self.rt,
                        self.promo_stream.raw(),
                        &self.promo_comp_ev,
                        &store_arc,
                        fb_arc.as_ref(),
                        &mut self.expert_cache,
                        &mut self.in_flight_promotions,
                        self.expert_blob_bytes,
                        queued,
                    )?;
                }
            }

            if is_last_chunk {
                let last_r_ptr = self.scratch.r_streams + (((m - 1) * hc * h) * 4) as u64;
                let (head_in_ptr, head_in_dt) = match self.final_norm {
                    FinalNormWeights::HcHead(hc_head) => {
                        self.sm89_moe.launch_hc_read_f32(
                            self.rt.compute_stream,
                            Sm89HcReadParams {
                                r_streams: last_r_ptr,
                                norm_w: hc_head.norm.ptr,
                                down_w: Some(hc_head.down.ptr),
                                down_scales: None,
                                up_w: Some(hc_head.up.ptr),
                                up_scales: None,
                                inject_w: None,
                                pre_gates: None,
                                pre_inject: None,
                                r_mix_w: None,
                                r_mixed_out: None,
                                x_in_out: Some(self.scratch.x_in_f32),
                                inject_scale_out: None,
                                num_tokens: 1,
                                hidden_size: h as u32,
                                hc_count: hc as u32,
                                hc_lr: self.meta.hc_lr as u32,
                                norm_w_dtype: hc_head.norm.dtype,
                                down_w_dtype: hc_head.down.dtype,
                                down_scale_dtype: DType::F32,
                                up_w_dtype: hc_head.up.dtype,
                                up_scale_dtype: DType::F32,
                                inject_w_dtype: DType::F32,
                                r_mix_per_token: false,
                                eps,
                            },
                        )?;
                        (self.scratch.x_in_f32, DType::F32)
                    }
                    FinalNormWeights::RmsNormBf16(norm_w) => {
                        self.sm89.launch_rmsnorm_f32_bf16(
                            self.rt.compute_stream,
                            Sm89RmsNormParams {
                                x: last_r_ptr,
                                weight: norm_w,
                                out: self.scratch.norm_x_bf16,
                                rows: 1,
                                hidden_size: h as u32,
                                x_is_bf16: false,
                                w_is_bf16: true,
                                eps,
                            },
                        )?;
                        (self.scratch.norm_x_bf16, DType::Bf16)
                    }
                };
                self.linear_proj(
                    self.rt.compute_stream,
                    head_in_ptr,
                    head_in_dt,
                    self.lm_head,
                    self.scratch.logits_f32,
                    DType::F32,
                    1,
                )?;
                self.rt.copy_dtoh_slice_async(
                    &mut self.host_logits,
                    self.scratch.logits_f32,
                    self.rt.compute_stream,
                )?;
                self.rt.blocking_sync_compute()?;
            } else {
                self.rt.blocking_sync_compute()?;
            }

            self.seq_slots[seq_slot].seq_len = new_len;
            offset += m;
        }

        self.sync_and_upload_expert_ptrs(false)?;

        let (argmax_token, p_max) = compute_argmax_and_pmax(&self.host_logits, &[]);
        let logits_f32 = if want_logits {
            Some(self.host_logits.clone())
        } else {
            None
        };
        Ok(ForwardStepOutput {
            logits_f32,
            argmax_token,
            p_max,
            expert_hits: total_hits,
            expert_misses: total_misses,
        })
    }

    fn quiesce_all_streams(&mut self) -> Result<(), ModelError> {
        self.rt.bind_current_thread()?;
        self.sync_and_upload_expert_ptrs(true)?;
        self.promo_stream.synchronize()?;
        self.rt.blocking_sync_side()?;
        self.rt.blocking_sync_copy()?;
        self.rt.blocking_sync_compute()?;
        Ok(())
    }

    fn reset_all_slots(&mut self) -> Result<(), ModelError> {
        for slot in 0..self.seq_slots.len() {
            self.reset_seq(slot)?;
        }
        Ok(())
    }
}

impl Model for HybridMoeGgufModel {
    fn config(&self) -> &ModelConfig {
        &self.meta.model_config
    }

    fn estimated_cold_weights_bytes(&self) -> u64 {
        self.expert_store
            .as_ref()
            .map_or(0, |s| s.reserved_bytes() as u64)
            .saturating_add(
                self.ple_state
                    .as_ref()
                    .map_or(0, |p| (p.backing.row_bytes() * p.backing.num_rows()) as u64),
            )
    }

    fn estimated_kv_bytes_per_token(&self) -> usize {
        let cfg = &self.meta.model_config;
        let slot_b = if self.kv_dtype == DType::Q8_0 {
            Sm89QsaKvFormat::Q8_0.slot_bytes(cfg.head_dim)
        } else {
            Sm89QsaKvFormat::Bf16.slot_bytes(cfg.head_dim)
        };
        2 * self.meta.num_attn_layers() * cfg.num_kv_heads * slot_b
    }
}

impl ModelBackend for HybridMoeGgufModel {
    fn topology(&self) -> &ModelTopology {
        &self.topology
    }

    fn seq_len(&self, seq_slot: usize) -> usize {
        self.seq_slots.get(seq_slot).map_or(0, |s| s.seq_len)
    }

    fn reset_seq(&mut self, seq_slot: usize) -> Result<(), ModelError> {
        if seq_slot >= self.seq_slots.len() {
            return Err(ModelError::InvalidConfig(format!(
                "seq_slot {seq_slot} out of bounds"
            )));
        }
        if self.is_demoted.load(Ordering::Acquire) {
            self.seq_slots[seq_slot].seq_len = 0;
            for pages in &mut self.seq_slots[seq_slot].attn_pages {
                pages.clear();
            }
            return Ok(());
        }
        self.rt.bind_current_thread()?;
        self.rt.blocking_sync_compute()?;
        for pages in &mut self.seq_slots[seq_slot].attn_pages {
            for p in pages.drain(..) {
                self.kv_pool.free_page(p);
            }
        }
        self.seq_slots[seq_slot].clear_device_states(&self.rt)?;
        self.seq_slots[seq_slot].seq_len = 0;
        Ok(())
    }

    fn rewind_seq(&mut self, seq_slot: usize, target_len: usize) -> Result<bool, ModelError> {
        if seq_slot >= self.seq_slots.len() {
            return Err(ModelError::InvalidConfig(format!(
                "seq_slot {seq_slot} out of bounds"
            )));
        }
        let cur = self.seq_slots[seq_slot].seq_len;
        if target_len > cur {
            return Ok(false);
        }
        if target_len == cur {
            return Ok(true);
        }
        if target_len == 0 {
            self.reset_seq(seq_slot)?;
            return Ok(true);
        }
        if self.meta.num_gdn_layers() > 0 || self.ple_state.is_some() {
            return Ok(false);
        }
        if self.meta.arch_kind == HybridArchKind::Qwen4Exp
            && !target_len.is_multiple_of(self.meta.qsa_block_size.max(1))
        {
            return Ok(false);
        }
        self.rt.bind_current_thread()?;
        self.rt.blocking_sync_compute()?;
        let keep_pages = target_len.div_ceil(self.kv_pool.page_tokens);
        for pages in &mut self.seq_slots[seq_slot].attn_pages {
            while pages.len() > keep_pages {
                if let Some(p) = pages.pop() {
                    self.kv_pool.free_page(p);
                }
            }
        }
        self.seq_slots[seq_slot].seq_len = target_len;
        Ok(true)
    }

    fn clone_seq_prefix(
        &mut self,
        src_slot: usize,
        dst_slot: usize,
        prefix_len: usize,
    ) -> Result<bool, ModelError> {
        if src_slot >= self.seq_slots.len() || dst_slot >= self.seq_slots.len() {
            return Err(ModelError::InvalidConfig("seq_slot out of bounds".into()));
        }
        if src_slot == dst_slot {
            return self.rewind_seq(src_slot, prefix_len);
        }
        if prefix_len == 0 {
            self.reset_seq(dst_slot)?;
            return Ok(true);
        }
        let src_len = self.seq_slots[src_slot].seq_len;
        if prefix_len > src_len {
            return Ok(false);
        }
        let has_recurrent = self.meta.num_gdn_layers() > 0 || self.ple_state.is_some();
        if has_recurrent && prefix_len != src_len {
            return Ok(false);
        }
        if self.meta.arch_kind == HybridArchKind::Qwen4Exp
            && prefix_len != src_len
            && !prefix_len.is_multiple_of(self.meta.qsa_block_size.max(1))
        {
            return Ok(false);
        }
        self.ensure_not_demoted()?;
        self.reset_seq(dst_slot)?;
        self.rt.bind_current_thread()?;

        let need_pages = prefix_len.div_ceil(self.kv_pool.page_tokens);
        let n_attn = self.meta.num_attn_layers();
        let mut all_dst_pages: Vec<Vec<u32>> = Vec::with_capacity(n_attn);
        for a_idx in 0..n_attn {
            let src_pages: Vec<u32> =
                self.seq_slots[src_slot].attn_pages[a_idx][..need_pages].to_vec();
            let mut dst_pages = Vec::with_capacity(need_pages);
            for sp in src_pages {
                let dp = match self.kv_pool.alloc_page(&self.rt) {
                    Ok(p) => p,
                    Err(e) => {
                        for p in dst_pages {
                            self.kv_pool.free_page(p);
                        }
                        for layer_pages in all_dst_pages {
                            for p in layer_pages {
                                self.kv_pool.free_page(p);
                            }
                        }
                        return Err(e);
                    }
                };
                if let Err(e) = self.kv_pool.copy_page_dtod(&self.rt, sp, dp) {
                    self.kv_pool.free_page(dp);
                    for p in dst_pages {
                        self.kv_pool.free_page(p);
                    }
                    for layer_pages in all_dst_pages {
                        for p in layer_pages {
                            self.kv_pool.free_page(p);
                        }
                    }
                    return Err(e);
                }
                dst_pages.push(dp);
            }
            all_dst_pages.push(dst_pages);
        }
        for (a_idx, dst_pages) in all_dst_pages.into_iter().enumerate() {
            self.seq_slots[dst_slot].attn_pages[a_idx] = dst_pages;
        }
        for i in 0..self.seq_slots[src_slot].gdn_conv_states.len() {
            let len = self.seq_slots[src_slot].gdn_conv_states[i].len();
            if len > 0 {
                self.rt.copy_dtod_async(
                    self.seq_slots[dst_slot].gdn_conv_states[i].dev_ptr(),
                    self.seq_slots[src_slot].gdn_conv_states[i].dev_ptr(),
                    len,
                    self.rt.compute_stream,
                )?;
            }
        }
        for i in 0..self.seq_slots[src_slot].gdn_s_states.len() {
            let len = self.seq_slots[src_slot].gdn_s_states[i].len();
            if len > 0 {
                self.rt.copy_dtod_async(
                    self.seq_slots[dst_slot].gdn_s_states[i].dev_ptr(),
                    self.seq_slots[src_slot].gdn_s_states[i].dev_ptr(),
                    len,
                    self.rt.compute_stream,
                )?;
            }
        }
        for i in 0..self.seq_slots[src_slot].qsa_idx_tails.len() {
            let len = self.seq_slots[src_slot].qsa_idx_tails[i].len();
            if len > 0 {
                self.rt.copy_dtod_async(
                    self.seq_slots[dst_slot].qsa_idx_tails[i].dev_ptr(),
                    self.seq_slots[src_slot].qsa_idx_tails[i].dev_ptr(),
                    len,
                    self.rt.compute_stream,
                )?;
            }
        }
        for i in 0..self.seq_slots[src_slot].qsa_idx_pooled.len() {
            let len = self.seq_slots[src_slot].qsa_idx_pooled[i].len();
            if len > 0 {
                self.rt.copy_dtod_async(
                    self.seq_slots[dst_slot].qsa_idx_pooled[i].dev_ptr(),
                    self.seq_slots[src_slot].qsa_idx_pooled[i].dev_ptr(),
                    len,
                    self.rt.compute_stream,
                )?;
            }
        }
        for i in 0..self.seq_slots[src_slot].ple_hists.len() {
            let len = self.seq_slots[src_slot].ple_hists[i].len();
            if len > 0 {
                self.rt.copy_dtod_async(
                    self.seq_slots[dst_slot].ple_hists[i].dev_ptr(),
                    self.seq_slots[src_slot].ple_hists[i].dev_ptr(),
                    len,
                    self.rt.compute_stream,
                )?;
            }
        }
        let prev_len = self.seq_slots[src_slot].ple_prev_tokens_dev.len();
        if prev_len > 0 {
            self.rt.copy_dtod_async(
                self.seq_slots[dst_slot].ple_prev_tokens_dev.dev_ptr(),
                self.seq_slots[src_slot].ple_prev_tokens_dev.dev_ptr(),
                prev_len,
                self.rt.compute_stream,
            )?;
            let copied = self.seq_slots[src_slot].ple_prev_tokens_host.clone();
            self.seq_slots[dst_slot].ple_prev_tokens_host = copied;
        }
        self.rt.blocking_sync_compute()?;
        self.seq_slots[dst_slot].seq_len = prefix_len;
        Ok(true)
    }

    fn prefill_chunk(
        &mut self,
        seq_slot: usize,
        tokens: &[u32],
        _media: &[EncodedMediaSpan],
    ) -> Result<ForwardStepOutput, ModelError> {
        self.forward_tokens_inner(seq_slot, tokens, true)
    }

    fn decode_one(
        &mut self,
        seq_slot: usize,
        token: u32,
        want_logits: bool,
    ) -> Result<ForwardStepOutput, ModelError> {
        self.forward_tokens_inner(seq_slot, &[token], want_logits)
    }

    fn bind_current_thread(&self) -> Result<(), ModelError> {
        self.rt.bind_current_thread()?;
        Ok(())
    }

    fn sync_streams(&self) -> Result<(), ModelError> {
        self.rt.bind_current_thread()?;
        self.promo_stream.synchronize()?;
        self.rt.blocking_sync_side()?;
        self.rt.blocking_sync_copy()?;
        self.rt.blocking_sync_compute()?;
        Ok(())
    }

    fn expert_cache_stats(&self) -> (u64, u64) {
        let tel = self.expert_cache.telemetry();
        (
            tel.total_vram_hits.saturating_add(self.all_res_expert_hits),
            tel.total_cpu_misses,
        )
    }

    fn vram_used_bytes(&self) -> usize {
        if self.is_demoted.load(Ordering::Acquire) {
            return 0;
        }
        let seq_vram: usize = self.seq_slots.iter().map(HybridSeqSlot::vram_bytes).sum();
        self.dense_vram_bytes()
            + self.scratch.byte_len()
            + self.kv_pool.vmm.mapped_bytes()
            + seq_vram
            + self.expert_vmm.mapped_bytes()
    }

    fn host_ram_used_bytes(&self) -> usize {
        let store_bytes = self.expert_store.as_ref().map_or(0, |s| s.mapped_bytes());
        let ple_bytes = self
            .ple_state
            .as_ref()
            .map_or(0, |p| p.backing.host_bytes());
        let warm_bytes = self.warm_dense_bundle.shadow_bytes();
        store_bytes
            .saturating_add(ple_bytes)
            .saturating_add(warm_bytes)
    }

    fn as_vram_shrinkable(&mut self) -> Option<&mut dyn VramShrinkable> {
        Some(self)
    }

    fn as_warm_ram_standby(&mut self) -> Option<&mut dyn WarmRamStandby> {
        Some(self)
    }
}

impl VramShrinkable for HybridMoeGgufModel {
    fn shrink_vram_bytes(&mut self, target_bytes: usize) -> Result<usize, ModelError> {
        if target_bytes == 0 || self.is_demoted.load(Ordering::Acquire) || self.num_moe_layers == 0
        {
            return Ok(0);
        }
        self.quiesce_all_streams()?;
        let slab_bytes = self.expert_vmm.slab_bytes();
        let sbs_per_slab = (slab_bytes / self.expert_sb_bytes.max(1)).max(1);
        let mapped_slabs = self.expert_vmm.mapped_slabs();
        if mapped_slabs == 0 {
            return Ok(0);
        }
        let drop_slabs = target_bytes.div_ceil(slab_bytes).min(mapped_slabs);
        let keep_slabs = mapped_slabs - drop_slabs;
        let keep_sbs = keep_slabs * sbs_per_slab;
        if self.expert_arena.expert_hi > keep_sbs {
            let need_reclaim = self.expert_arena.expert_hi - keep_sbs;
            let _ = self
                .expert_cache
                .shrink_top_superblocks(&mut self.expert_arena, need_reclaim);
            self.expert_ptrs_dirty = true;
        }
        let expert_hi = self.expert_arena.expert_hi;
        let shrink_res = self
            .expert_vmm
            .shrink_slabs_excluding(target_bytes, |s| s * sbs_per_slab < expert_hi);
        let released = match shrink_res {
            Ok(r) => r,
            Err(e) => {
                if self.expert_ptrs_dirty {
                    let _ = self.upload_expert_ptrs_now();
                    self.phase_profile.expert_cache_vram_bytes = self.expert_vmm.mapped_bytes();
                    self.phase_profile.expert_slots_total = self.expert_cache.total_slots();
                }
                return Err(ModelError::Cuda(e));
            }
        };
        if released > 0 && !self.is_shared_vram_broker {
            let _ = self.vram_broker.release_all_free_slabs();
        }
        if self.expert_ptrs_dirty || released > 0 {
            self.upload_expert_ptrs_now()?;
            self.phase_profile.expert_cache_vram_bytes = self.expert_vmm.mapped_bytes();
            self.phase_profile.expert_slots_total = self.expert_cache.total_slots();
        }
        Ok(released)
    }

    fn regrow_vram_bytes(&mut self, target_bytes: usize) -> Result<usize, ModelError> {
        if target_bytes == 0 || self.is_demoted.load(Ordering::Acquire) || self.num_moe_layers == 0
        {
            return Ok(0);
        }
        self.rt.bind_current_thread()?;
        let added = self.expert_vmm.regrow_slabs(target_bytes)?;
        if added > 0 {
            let slab_bytes = self.expert_vmm.slab_bytes();
            let sbs_per_slab = (slab_bytes / self.expert_sb_bytes.max(1)).max(1);
            let mapped_sbs = self.expert_vmm.mapped_slabs() * sbs_per_slab;
            if mapped_sbs > self.expert_arena.expert_hi {
                let mut add_sbs = mapped_sbs - self.expert_arena.expert_hi;
                if let Some(cap_slots) = self.expert_cache_slots_cap {
                    let cur_slots = self.expert_cache.total_slots();
                    if cur_slots >= cap_slots {
                        add_sbs = 0;
                    } else {
                        let rem_slots = cap_slots - cur_slots;
                        let slots_per_sb = self.expert_sb_bytes / self.expert_blob_bytes.max(1);
                        let max_sbs = if slots_per_sb >= 1 {
                            rem_slots.div_ceil(slots_per_sb)
                        } else {
                            rem_slots * self.expert_blob_bytes.div_ceil(self.expert_sb_bytes)
                        };
                        add_sbs = add_sbs.min(max_sbs);
                    }
                }
                if add_sbs > 0 {
                    let weights = vec![1u32; self.num_moe_layers];
                    let _ = self.expert_cache.grow_striped_slots_from_arena(
                        &mut self.expert_arena,
                        add_sbs,
                        &weights,
                    )?;
                }
            }
            self.upload_expert_ptrs_now()?;
            self.phase_profile.expert_cache_vram_bytes = self.expert_vmm.mapped_bytes();
            self.phase_profile.expert_slots_total = self.expert_cache.total_slots();
        }
        Ok(added)
    }

    fn vram_min_resident_bytes(&self) -> usize {
        if self.is_demoted.load(Ordering::Acquire) {
            return 0;
        }
        let seq_vram: usize = self.seq_slots.iter().map(HybridSeqSlot::vram_bytes).sum();
        self.dense_vram_bytes()
            + self.scratch.byte_len()
            + self.kv_pool.vmm.mapped_bytes()
            + seq_vram
    }

    fn vram_elastic_bytes(&self) -> usize {
        if self.is_demoted.load(Ordering::Acquire) {
            return 0;
        }
        self.expert_vmm.mapped_bytes()
    }
}

impl WarmRamStandby for HybridMoeGgufModel {
    fn demote_to_warm_ram(&mut self) -> Result<usize, ModelError> {
        if self.is_demoted.load(Ordering::Acquire) {
            return Ok(0);
        }
        let before = self.vram_used_bytes();
        self.quiesce_all_streams()?;
        self.reset_all_slots()?;

        let slices = [WarmGpuSlice::new(
            self.dense_buf.dev_ptr(),
            self.dense_bytes,
        )];
        self.warm_dense_bundle
            .demote_gpu_slices_to_warm_ram(&slices, self.rt.copy_stream)?;

        if self.num_moe_layers > 0 {
            let hi = self.expert_arena.expert_hi;
            if hi > 0 {
                let _ = self
                    .expert_cache
                    .shrink_top_superblocks(&mut self.expert_arena, hi);
            }
            self.expert_vmm.unmap_all()?;
            self.expert_arena =
                TwoSidedSuperblockArena::new(self.expert_vmm.base_ptr(), 0, self.expert_sb_bytes);
            self.expert_ptrs_buf = GpuBuffer::empty(&self.rt);
        }
        self.kv_pool.unmap_all()?;
        if !self.is_shared_vram_broker {
            let _ = self.vram_broker.release_all_free_slabs();
        }
        for slot in &mut self.seq_slots {
            slot.release_gpu(&self.rt);
        }
        if let Some(ref mut ple) = self.ple_state {
            ple.release_gpu_buffers(&self.rt);
        }
        self.scratch.release(&self.rt);
        self.dense_buf = GpuBuffer::empty(&self.rt);

        self.is_demoted.store(true, Ordering::Release);
        self.phase_profile.expert_cache_vram_bytes = 0;
        self.phase_profile.kv_vram_bytes = 0;
        self.phase_profile.expert_slots_total = 0;
        Ok(before)
    }

    fn promote_from_warm_ram(&mut self) -> Result<usize, ModelError> {
        if !self.is_demoted.load(Ordering::Acquire) {
            return Ok(0);
        }
        self.rt.bind_current_thread()?;

        let promote_res: Result<(), ModelError> = (|| {
            let new_dense_buf =
                GpuBuffer::alloc_zeroed(&self.rt, self.dense_bytes, self.rt.copy_stream)?;
            self.rt.blocking_sync_copy()?;
            let new_dense = new_dense_buf.dev_ptr();
            let slices = [WarmGpuSlice::new(new_dense, self.dense_bytes)];
            if self
                .warm_dense_bundle
                .try_promote_warm_ram_to_gpu(&slices, self.rt.copy_stream)?
                .is_none()
            {
                let path = self.gguf_path.as_ref().ok_or_else(|| {
                    ModelError::InvalidConfig(
                        "warm RAM shadow evicted and GGUF path unavailable for reload".into(),
                    )
                })?;
                let gguf = GgufFile::open(path)?;
                let (planner, _, _, _, _, _, _) = plan_dense_and_experts(&gguf, &self.meta)?;
                let _ = planner.upload_to_vram(&self.rt, new_dense)?;
            }

            if let Some(ref mut ple) = self.ple_state {
                ple.upload_meta_buffers(&self.rt)?;
            }

            self.kv_pool.remap_initial(&self.rt)?;
            let max_pages = self.kv_pool.max_pages_total.max(1);
            let max_toks = self.scratch.max_tokens;
            let new_scratch = HybridScratch::alloc(&self.rt, &self.meta, max_toks, max_pages)?;
            let mut rebuilt_slots = Vec::with_capacity(self.seq_slots.len());
            for _ in 0..self.seq_slots.len() {
                rebuilt_slots.push(HybridSeqSlot::alloc(&self.rt, &self.meta)?);
            }

            let new_moe_state = if self.num_moe_layers > 0 {
                let slab_bytes = self.expert_vmm.slab_bytes();
                let sbs_per_slab = (slab_bytes / self.expert_sb_bytes.max(1)).max(1);
                let mut mapped_slabs = 0usize;
                for idx in 0..self.initial_expert_slabs {
                    match self.expert_vmm.map_slab(idx) {
                        Ok(_) => mapped_slabs += 1,
                        Err(CudaError::OutOfArena) => break,
                        Err(e) => return Err(ModelError::Cuda(e)),
                    }
                }
                let mapped_sbs = mapped_slabs * sbs_per_slab;
                let slots_per_sb = self.expert_sb_bytes / self.expert_blob_bytes.max(1);
                let max_slots_in_mapped = if slots_per_sb >= 1 {
                    mapped_sbs * slots_per_sb
                } else {
                    let sbs_per_slot = self.expert_blob_bytes.div_ceil(self.expert_sb_bytes);
                    mapped_sbs / sbs_per_slot
                };
                let all_slots = self.num_moe_layers * self.meta.num_experts;
                let total_slots = match self.expert_cache_slots_cap {
                    Some(cap) => cap.min(max_slots_in_mapped).min(all_slots),
                    None => max_slots_in_mapped.min(all_slots),
                };
                let mut new_arena = TwoSidedSuperblockArena::new(
                    self.expert_vmm.base_ptr(),
                    self.expert_vmm.reserved_bytes(),
                    self.expert_sb_bytes,
                );
                let weights = vec![1u32; self.num_moe_layers];
                let slots_per_layer =
                    allocate_weighted_slots(total_slots, self.meta.num_experts, &weights);
                let mut new_cache = ExpertCacheBank::with_layer_slots_and_policy(
                    self.meta.num_experts,
                    &slots_per_layer,
                    K_ADMIT_USES,
                    K_VICTIM_HALF_LIFE,
                );
                new_cache.allocate_striped_slots_from_arena(
                    &mut new_arena,
                    self.expert_blob_bytes,
                    &weights,
                )?;
                if total_slots > 0
                    && let (Some(store), Some(fb)) =
                        (self.expert_store.as_ref(), self.disk_fallback.as_ref())
                {
                    let seeded = new_cache.seed_deterministic_fallback();
                    seed_expert_cache_to_vram(
                        &self.rt,
                        store,
                        fb.as_ref(),
                        seeded,
                        self.expert_blob_bytes,
                    )?;
                }
                let flat = new_cache.flat_vram_table();
                let ptrs_buf = GpuBuffer::alloc(&self.rt, flat.len().max(1) * 8)?;
                if !flat.is_empty() {
                    ptrs_buf.copy_from_slice_sync(0, &flat)?;
                }
                Some((new_arena, new_cache, ptrs_buf))
            } else {
                None
            };

            let old_dense = self.dense_slab;
            self.embed_tokens = self.embed_tokens.rebase(old_dense, new_dense);
            self.final_norm = self.final_norm.rebase(old_dense, new_dense);
            self.lm_head = self.lm_head.rebase(old_dense, new_dense);
            for l in &mut self.layers {
                *l = l.rebase(old_dense, new_dense);
            }
            self.dense_slab = new_dense;
            self.dense_buf = new_dense_buf;
            self.scratch = new_scratch;
            self.seq_slots = rebuilt_slots;
            if let Some((new_arena, new_cache, ptrs_buf)) = new_moe_state {
                self.expert_arena = new_arena;
                self.expert_cache = new_cache;
                self.expert_ptrs_buf = ptrs_buf;
            }
            self.expert_ptrs_dirty = false;
            Ok(())
        })();

        if let Err(e) = promote_res {
            let _ = self.rt.blocking_sync_copy();
            let _ = self.rt.blocking_sync_compute();
            if self.num_moe_layers > 0 {
                let _ = self.expert_vmm.unmap_all();
                self.expert_arena = TwoSidedSuperblockArena::new(
                    self.expert_vmm.base_ptr(),
                    0,
                    self.expert_sb_bytes,
                );
                self.expert_ptrs_buf = GpuBuffer::empty(&self.rt);
            }
            let _ = self.kv_pool.unmap_all();
            if !self.is_shared_vram_broker {
                let _ = self.vram_broker.release_all_free_slabs();
            }
            for slot in &mut self.seq_slots {
                slot.release_gpu(&self.rt);
            }
            if let Some(ref mut ple) = self.ple_state {
                ple.release_gpu_buffers(&self.rt);
            }
            self.scratch.release(&self.rt);
            self.dense_buf = GpuBuffer::empty(&self.rt);
            self.is_demoted.store(true, Ordering::Release);
            self.phase_profile.expert_cache_vram_bytes = 0;
            self.phase_profile.kv_vram_bytes = 0;
            self.phase_profile.expert_slots_total = 0;
            return Err(e);
        }

        let seq_vram: usize = self.seq_slots.iter().map(HybridSeqSlot::vram_bytes).sum();
        self.is_demoted.store(false, Ordering::Release);
        self.phase_profile.expert_cache_vram_bytes = self.expert_vmm.mapped_bytes();
        self.phase_profile.kv_vram_bytes = self.kv_pool.vmm.mapped_bytes() + seq_vram;
        self.phase_profile.expert_slots_total = self.expert_cache.total_slots();
        Ok(self.vram_used_bytes())
    }

    fn is_demoted(&self) -> bool {
        self.is_demoted.load(Ordering::Acquire)
    }

    fn warm_ram_demote_extra_bytes(&self) -> usize {
        if self.is_demoted.load(Ordering::Acquire) {
            return 0;
        }
        self.dense_bytes
            .saturating_sub(self.warm_dense_bundle.shadow_bytes())
    }
}

impl Drop for HybridMoeGgufModel {
    fn drop(&mut self) {
        for mut batch in self.in_flight_promotions.drain(..) {
            let _ = batch.event.synchronize();
            batch.leases.clear();
        }
        let _ = self.rt.bind_current_thread();
        let _ = self.promo_stream.synchronize();
        let _ = self.rt.blocking_sync_side();
        let _ = self.rt.blocking_sync_copy();
        let _ = self.rt.blocking_sync_compute();
        self.bell_groups.clear();
        let _ = self.expert_vmm.unmap_all();
        let _ = self.kv_pool.unmap_all();
        if !self.is_shared_vram_broker {
            let _ = self.vram_broker.release_all_free_slabs();
        }
        self.vram_broker.unregister_owner(self.vram_owner_id);
    }
}

fn synth_lcg_u32(state: &mut u64) -> u32 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*state >> 32) as u32
}

fn synth_lcg_f32(state: &mut u64) -> f32 {
    let u = (synth_lcg_u32(state) >> 8) as f32 / ((1u32 << 24) as f32);
    u * 2.0 - 1.0
}

fn synth_push_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn synth_kv_str(s: &str) -> Vec<u8> {
    let mut out = Vec::new();
    synth_push_str(&mut out, s);
    out
}

fn synth_kv_u32_arr(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(GgufValueType::U32 as u32).to_le_bytes());
    out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn synth_kv_u64_arr(vals: &[u64]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(GgufValueType::U64 as u32).to_le_bytes());
    out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn synth_kv_str_arr(vals: &[String]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(GgufValueType::String as u32).to_le_bytes());
    out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for s in vals {
        synth_push_str(&mut out, s);
    }
    out
}

fn synth_build_gguf(
    kvs: &[(&str, GgufValueType, Vec<u8>)],
    tensors: &[(&str, Vec<u64>, u32, Vec<u8>)],
) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (k, vt, payload) in kvs {
        synth_push_str(&mut buf, k);
        buf.extend_from_slice(&(*vt as u32).to_le_bytes());
        buf.extend_from_slice(payload);
    }
    let mut rel = 0u64;
    let mut offsets = Vec::with_capacity(tensors.len());
    for (name, dims, gtype, payload) in tensors {
        synth_push_str(&mut buf, name);
        buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&gtype.to_le_bytes());
        buf.extend_from_slice(&rel.to_le_bytes());
        offsets.push(rel);
        rel = (rel + payload.len() as u64).div_ceil(32) * 32;
    }
    let pad = (32 - (buf.len() % 32)) % 32;
    buf.resize(buf.len() + pad, 0);
    let data_start = buf.len();
    buf.resize(data_start + rel as usize, 0);
    for (idx, (_, _, _, payload)) in tensors.iter().enumerate() {
        let start = data_start + offsets[idx] as usize;
        buf[start..start + payload.len()].copy_from_slice(payload);
    }
    buf
}

fn synth_bf16_bytes(elems: usize, scale: f32, rng: &mut u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(elems * 2);
    for _ in 0..elems {
        let b = f32_to_bf16(synth_lcg_f32(rng) * scale);
        out.extend_from_slice(&b.to_le_bytes());
    }
    out
}

fn synth_f32_bytes(elems: usize, base: f32, scale: f32, rng: &mut u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(elems * 4);
    for _ in 0..elems {
        let v = base + synth_lcg_f32(rng) * scale;
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn synth_q8_0_bytes(rows: usize, cols: usize, scale: f32, rng: &mut u64) -> Vec<u8> {
    let nb = cols / 32;
    let mut out = vec![0u8; rows * nb * 34];
    for r in 0..rows {
        for b in 0..nb {
            let off = (r * nb + b) * 34;
            let d16 = caldera_cpu::f32_to_f16(scale * (0.6 + 0.8 * synth_lcg_f32(rng).abs()));
            out[off..off + 2].copy_from_slice(&d16.to_le_bytes());
            for i in 0..32 {
                let qi = ((synth_lcg_u32(rng) % 201) as i32 - 100) as i8;
                out[off + 2 + i] = qi as u8;
            }
        }
    }
    out
}

fn synth_q4k_bytes(rows: usize, cols: usize, scale: f32, rng: &mut u64) -> Vec<u8> {
    let nb = cols / 256;
    let mut out = vec![0u8; rows * nb * 144];
    for r in 0..rows {
        for b in 0..nb {
            let off = (r * nb + b) * 144;
            let d = caldera_cpu::f32_to_f16(scale).to_le_bytes();
            let dm = caldera_cpu::f32_to_f16(scale * 0.45).to_le_bytes();
            out[off..off + 2].copy_from_slice(&d);
            out[off + 2..off + 4].copy_from_slice(&dm);
            for j in 0..12 {
                out[off + 4 + j] = (synth_lcg_u32(rng) % 19) as u8;
            }
            for i in 0..128 {
                out[off + 16 + i] = (synth_lcg_u32(rng) & 0xff) as u8;
            }
        }
    }
    out
}

pub fn write_synthetic_qwen4exp_sharded_gguf(dir: &Path, seed: u64) -> Result<PathBuf, ModelError> {
    std::fs::create_dir_all(dir)?;
    let mut rng = seed;
    let h = 256usize;
    let vocab = 256usize;
    let hc = 4usize;
    let hc_lr = 32usize;
    let hc_dim = hc * h;
    let n_exp = 8usize;
    let top_k = 2usize;
    let eff = 256usize;
    let sh_ff = 256usize;
    let gdn_qk = 2usize;
    let gdn_v = 4usize;
    let gdn_hd = 64usize;
    let gdn_conv_ch = (2 * gdn_qk + gdn_v) * gdn_hd;
    let gdn_inner = gdn_v * gdn_hd;
    let qsa_nq = 4usize;
    let qsa_nkv = 2usize;
    let qsa_hd = 64usize;
    let qsa_idx_h = 2usize;
    let qsa_idx_d = 64usize;
    let qsa_compress = 4usize;
    let qsa_top_k = 8usize;
    let ple_hd = 128usize;
    let ple_in_dim = 2 * ple_hd;
    let ple_rows = 128usize;
    let ple_scale = 0.125f32;
    let eps = 1e-6f32;
    let theta = 10_000_000.0f32;
    let ple_mults = [10007u64, 20011, 30013];
    let ple_vocabs = [64u64, 64];
    let ple_offsets = [0u64, 64];

    let ple_raw: Vec<u8> = (0..ple_rows * ple_hd)
        .map(|_| (synth_lcg_u32(&mut rng) % 96) as u8)
        .collect();
    let mut ssm_a_raw = Vec::with_capacity(gdn_v * 4);
    for _ in 0..gdn_v {
        let v = -(-1.2 + 0.4 * synth_lcg_f32(&mut rng)).exp();
        ssm_a_raw.extend_from_slice(&v.to_le_bytes());
    }

    let shard0_tensors: Vec<(&str, Vec<u64>, u32, Vec<u8>)> = vec![
        (
            "token_embd.weight",
            vec![h as u64, vocab as u64],
            8,
            synth_q8_0_bytes(vocab, h, 0.008, &mut rng),
        ),
        (
            "per_layer_token_embd.weight",
            vec![ple_hd as u64, ple_rows as u64],
            43,
            ple_raw,
        ),
        (
            "per_layer_token_embd.scale",
            vec![1],
            0,
            ple_scale.to_le_bytes().to_vec(),
        ),
        (
            "blk.0.ple_key.weight",
            vec![ple_in_dim as u64, hc_dim as u64],
            8,
            synth_q8_0_bytes(hc_dim, ple_in_dim, 0.002, &mut rng),
        ),
        (
            "blk.0.ple_value.weight",
            vec![ple_in_dim as u64, h as u64],
            8,
            synth_q8_0_bytes(h, ple_in_dim, 0.002, &mut rng),
        ),
        (
            "blk.0.ple_norm_key.weight",
            vec![hc_dim as u64],
            0,
            synth_f32_bytes(hc_dim, 1.0, 0.15, &mut rng),
        ),
        (
            "blk.0.ple_norm_query.weight",
            vec![hc_dim as u64],
            0,
            synth_f32_bytes(hc_dim, 1.0, 0.15, &mut rng),
        ),
        (
            "blk.0.ple_norm_conv.weight",
            vec![hc_dim as u64],
            0,
            synth_f32_bytes(hc_dim, 1.0, 0.15, &mut rng),
        ),
        (
            "blk.0.ple_conv1d.weight",
            vec![4, hc_dim as u64],
            0,
            synth_f32_bytes(4 * hc_dim, 0.0, 0.2, &mut rng),
        ),
        (
            "blk.0.hc_attn_norm.weight",
            vec![hc_dim as u64],
            0,
            synth_f32_bytes(hc_dim, 1.0, 0.15, &mut rng),
        ),
        (
            "blk.0.hc_attn_down_inject.weight",
            vec![hc_dim as u64, (hc_lr + hc) as u64],
            30,
            synth_bf16_bytes((hc_lr + hc) * hc_dim, 0.06, &mut rng),
        ),
        (
            "blk.0.hc_attn_up.weight",
            vec![hc_lr as u64, hc_dim as u64],
            30,
            synth_bf16_bytes(hc_dim * hc_lr, 0.08, &mut rng),
        ),
        (
            "blk.0.hc_ffn_norm.weight",
            vec![hc_dim as u64],
            0,
            synth_f32_bytes(hc_dim, 1.0, 0.15, &mut rng),
        ),
        (
            "blk.0.hc_ffn_down_inject.weight",
            vec![hc_dim as u64, (hc_lr + hc) as u64],
            30,
            synth_bf16_bytes((hc_lr + hc) * hc_dim, 0.06, &mut rng),
        ),
        (
            "blk.0.hc_ffn_up.weight",
            vec![hc_lr as u64, hc_dim as u64],
            30,
            synth_bf16_bytes(hc_dim * hc_lr, 0.08, &mut rng),
        ),
        (
            "blk.0.attn_qkv_gate.weight",
            vec![h as u64, (gdn_conv_ch + gdn_inner) as u64],
            12,
            synth_q4k_bytes(gdn_conv_ch + gdn_inner, h, 0.0008, &mut rng),
        ),
        (
            "blk.0.ssm_beta_alpha.weight",
            vec![h as u64, (2 * gdn_v) as u64],
            30,
            synth_bf16_bytes(2 * gdn_v * h, 0.06, &mut rng),
        ),
        (
            "blk.0.ssm_conv1d.weight",
            vec![4, gdn_conv_ch as u64],
            0,
            synth_f32_bytes(4 * gdn_conv_ch, 0.0, 0.2, &mut rng),
        ),
        (
            "blk.0.ssm_dt.bias",
            vec![gdn_v as u64],
            0,
            synth_f32_bytes(gdn_v, 0.0, 0.2, &mut rng),
        ),
        ("blk.0.ssm_a", vec![gdn_v as u64], 0, ssm_a_raw),
        (
            "blk.0.ssm_norm.weight",
            vec![gdn_hd as u64],
            0,
            synth_f32_bytes(gdn_hd, 1.0, 0.15, &mut rng),
        ),
        (
            "blk.0.ssm_out.weight",
            vec![gdn_inner as u64, h as u64],
            12,
            synth_q4k_bytes(h, gdn_inner, 0.0008, &mut rng),
        ),
        (
            "blk.0.ffn_gate_inp.weight",
            vec![h as u64, n_exp as u64],
            0,
            synth_f32_bytes(n_exp * h, 0.0, 0.15, &mut rng),
        ),
        (
            "blk.0.ffn_gate_exps.weight",
            vec![h as u64, eff as u64, n_exp as u64],
            12,
            synth_q4k_bytes(n_exp * eff, h, 0.0007, &mut rng),
        ),
        (
            "blk.0.ffn_up_exps.weight",
            vec![h as u64, eff as u64, n_exp as u64],
            12,
            synth_q4k_bytes(n_exp * eff, h, 0.0007, &mut rng),
        ),
        (
            "blk.0.ffn_down_exps.weight",
            vec![eff as u64, h as u64, n_exp as u64],
            8,
            synth_q8_0_bytes(n_exp * h, eff, 0.0012, &mut rng),
        ),
        (
            "blk.0.ffn_gate_shexp.weight",
            vec![h as u64, sh_ff as u64],
            12,
            synth_q4k_bytes(sh_ff, h, 0.0007, &mut rng),
        ),
        (
            "blk.0.ffn_up_shexp.weight",
            vec![h as u64, sh_ff as u64],
            12,
            synth_q4k_bytes(sh_ff, h, 0.0007, &mut rng),
        ),
        (
            "blk.0.ffn_down_shexp.weight",
            vec![sh_ff as u64, h as u64],
            8,
            synth_q8_0_bytes(h, sh_ff, 0.0012, &mut rng),
        ),
        (
            "blk.0.ffn_gate_inp_shexp.weight",
            vec![h as u64],
            0,
            synth_f32_bytes(h, 0.0, 0.1, &mut rng),
        ),
    ];

    let shard1_tensors: Vec<(&str, Vec<u64>, u32, Vec<u8>)> = vec![
        (
            "blk.1.hc_attn_norm.weight",
            vec![hc_dim as u64],
            0,
            synth_f32_bytes(hc_dim, 1.0, 0.15, &mut rng),
        ),
        (
            "blk.1.hc_attn_down.weight",
            vec![hc_dim as u64, hc_lr as u64],
            30,
            synth_bf16_bytes(hc_lr * hc_dim, 0.06, &mut rng),
        ),
        (
            "blk.1.hc_attn_up.weight",
            vec![hc_lr as u64, hc_dim as u64],
            30,
            synth_bf16_bytes(hc_dim * hc_lr, 0.08, &mut rng),
        ),
        (
            "blk.1.hc_attn_inject.weight",
            vec![hc_dim as u64, hc as u64],
            30,
            synth_bf16_bytes(hc * hc_dim, 0.06, &mut rng),
        ),
        (
            "blk.1.hc_ffn_norm.weight",
            vec![hc_dim as u64],
            0,
            synth_f32_bytes(hc_dim, 1.0, 0.15, &mut rng),
        ),
        (
            "blk.1.hc_ffn_down.weight",
            vec![hc_dim as u64, hc_lr as u64],
            30,
            synth_bf16_bytes(hc_lr * hc_dim, 0.06, &mut rng),
        ),
        (
            "blk.1.hc_ffn_up.weight",
            vec![hc_lr as u64, hc_dim as u64],
            30,
            synth_bf16_bytes(hc_dim * hc_lr, 0.08, &mut rng),
        ),
        (
            "blk.1.hc_ffn_inject.weight",
            vec![hc_dim as u64, hc as u64],
            30,
            synth_bf16_bytes(hc * hc_dim, 0.06, &mut rng),
        ),
        (
            "blk.1.attn_q.weight",
            vec![h as u64, (2 * qsa_nq * qsa_hd) as u64],
            12,
            synth_q4k_bytes(2 * qsa_nq * qsa_hd, h, 0.0008, &mut rng),
        ),
        (
            "blk.1.attn_k.weight",
            vec![h as u64, (qsa_nkv * qsa_hd) as u64],
            8,
            synth_q8_0_bytes(qsa_nkv * qsa_hd, h, 0.0018, &mut rng),
        ),
        (
            "blk.1.attn_v.weight",
            vec![h as u64, (qsa_nkv * qsa_hd) as u64],
            8,
            synth_q8_0_bytes(qsa_nkv * qsa_hd, h, 0.0018, &mut rng),
        ),
        (
            "blk.1.attn_output.weight",
            vec![(qsa_nq * qsa_hd) as u64, h as u64],
            12,
            synth_q4k_bytes(h, qsa_nq * qsa_hd, 0.0008, &mut rng),
        ),
        (
            "blk.1.attn_q_norm.weight",
            vec![qsa_hd as u64],
            0,
            synth_f32_bytes(qsa_hd, 1.0, 0.15, &mut rng),
        ),
        (
            "blk.1.attn_k_norm.weight",
            vec![qsa_hd as u64],
            0,
            synth_f32_bytes(qsa_hd, 1.0, 0.15, &mut rng),
        ),
        (
            "blk.1.indexer.q_proj.weight",
            vec![h as u64, (qsa_idx_h * qsa_idx_d) as u64],
            8,
            synth_q8_0_bytes(qsa_idx_h * qsa_idx_d, h, 0.002, &mut rng),
        ),
        (
            "blk.1.indexer.k_proj.weight",
            vec![h as u64, qsa_idx_d as u64],
            8,
            synth_q8_0_bytes(qsa_idx_d, h, 0.002, &mut rng),
        ),
        (
            "blk.1.indexer.q_norm.weight",
            vec![qsa_idx_d as u64],
            0,
            synth_f32_bytes(qsa_idx_d, 1.0, 0.15, &mut rng),
        ),
        (
            "blk.1.indexer.k_norm.weight",
            vec![qsa_idx_d as u64],
            0,
            synth_f32_bytes(qsa_idx_d, 1.0, 0.15, &mut rng),
        ),
        (
            "blk.1.ffn_gate_inp.weight",
            vec![h as u64, n_exp as u64],
            0,
            synth_f32_bytes(n_exp * h, 0.0, 0.15, &mut rng),
        ),
        (
            "blk.1.ffn_gate_up_exps.weight",
            vec![h as u64, (2 * eff) as u64, n_exp as u64],
            12,
            synth_q4k_bytes(n_exp * 2 * eff, h, 0.0007, &mut rng),
        ),
        (
            "blk.1.ffn_down_exps.weight",
            vec![eff as u64, h as u64, n_exp as u64],
            12,
            synth_q4k_bytes(n_exp * h, eff, 0.0007, &mut rng),
        ),
        (
            "blk.1.ffn_gate_shexp.weight",
            vec![h as u64, sh_ff as u64],
            12,
            synth_q4k_bytes(sh_ff, h, 0.0007, &mut rng),
        ),
        (
            "blk.1.ffn_up_shexp.weight",
            vec![h as u64, sh_ff as u64],
            12,
            synth_q4k_bytes(sh_ff, h, 0.0007, &mut rng),
        ),
        (
            "blk.1.ffn_down_shexp.weight",
            vec![sh_ff as u64, h as u64],
            8,
            synth_q8_0_bytes(h, sh_ff, 0.0012, &mut rng),
        ),
        (
            "output_hc_norm.weight",
            vec![hc_dim as u64],
            0,
            synth_f32_bytes(hc_dim, 1.0, 0.15, &mut rng),
        ),
        (
            "output_hc_down.weight",
            vec![hc_dim as u64, hc_lr as u64],
            30,
            synth_bf16_bytes(hc_lr * hc_dim, 0.06, &mut rng),
        ),
        (
            "output_hc_up.weight",
            vec![hc_lr as u64, hc_dim as u64],
            30,
            synth_bf16_bytes(hc_dim * hc_lr, 0.08, &mut rng),
        ),
        (
            "output.weight",
            vec![h as u64, vocab as u64],
            8,
            synth_q8_0_bytes(vocab, h, 0.004, &mut rng),
        ),
    ];

    let total_tensors = (shard0_tensors.len() + shard1_tensors.len()) as i32;
    let mut vocab_tokens = Vec::with_capacity(vocab);
    for i in 0..vocab {
        let s = match i {
            250 => "<|endoftext|>".to_string(),
            251 => "<|im_start|>".to_string(),
            252 => "<|im_end|>".to_string(),
            32..=126 => ((i as u8) as char).to_string(),
            _ => format!("t{i}"),
        };
        vocab_tokens.push(s);
    }
    let empty_merges: Vec<String> = Vec::new();

    let shard0_kvs: Vec<(&str, GgufValueType, Vec<u8>)> = vec![
        (
            "general.architecture",
            GgufValueType::String,
            synth_kv_str("qwen4exp"),
        ),
        (
            "general.name",
            GgufValueType::String,
            synth_kv_str("synth-qwen4exp"),
        ),
        ("split.no", GgufValueType::U16, 0u16.to_le_bytes().to_vec()),
        (
            "split.count",
            GgufValueType::U16,
            2u16.to_le_bytes().to_vec(),
        ),
        (
            "split.tensors.count",
            GgufValueType::I32,
            total_tensors.to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.embedding_length",
            GgufValueType::U32,
            (h as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.block_count",
            GgufValueType::U32,
            2u32.to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.vocab_size",
            GgufValueType::U32,
            (vocab as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.context_length",
            GgufValueType::U32,
            256u32.to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.attention.layer_norm_rms_epsilon",
            GgufValueType::F32,
            eps.to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.rope.freq_base",
            GgufValueType::F32,
            theta.to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.rope.dimension_count",
            GgufValueType::U32,
            64u32.to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.rope.dimension_sections",
            GgufValueType::Array,
            synth_kv_u32_arr(&[11, 11, 10, 0]),
        ),
        (
            "qwen4exp.rope.mrope_interleaved",
            GgufValueType::Bool,
            vec![1u8],
        ),
        (
            "qwen4exp.hyper_connection.count",
            GgufValueType::U32,
            (hc as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.hyper_connection.low_rank",
            GgufValueType::U32,
            (hc_lr as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.expert_count",
            GgufValueType::U32,
            (n_exp as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.expert_used_count",
            GgufValueType::U32,
            (top_k as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.expert_feed_forward_length",
            GgufValueType::U32,
            (eff as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.expert_shared_feed_forward_length",
            GgufValueType::U32,
            (sh_ff as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.ssm.conv_kernel",
            GgufValueType::U32,
            4u32.to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.ssm.inner_size",
            GgufValueType::U32,
            (gdn_inner as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.ssm.state_size",
            GgufValueType::U32,
            (gdn_hd as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.ssm.time_step_rank",
            GgufValueType::U32,
            (gdn_v as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.ssm.group_count",
            GgufValueType::U32,
            (gdn_qk as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.attention.head_count",
            GgufValueType::U32,
            (qsa_nq as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.attention.head_count_kv",
            GgufValueType::U32,
            (qsa_nkv as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.attention.key_length",
            GgufValueType::U32,
            (qsa_hd as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.attention.value_length",
            GgufValueType::U32,
            (qsa_hd as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.full_attention_interval",
            GgufValueType::U32,
            2u32.to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.attention.compress_ratios",
            GgufValueType::Array,
            synth_kv_u32_arr(&[0, qsa_compress as u32]),
        ),
        (
            "qwen4exp.attention.indexer.head_count",
            GgufValueType::U32,
            (qsa_idx_h as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.attention.indexer.key_length",
            GgufValueType::U32,
            (qsa_idx_d as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.attention.indexer.top_k",
            GgufValueType::U32,
            (qsa_top_k as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.ple.layers",
            GgufValueType::Array,
            synth_kv_u32_arr(&[0]),
        ),
        (
            "qwen4exp.ple.ngram_size",
            GgufValueType::U32,
            3u32.to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.ple.heads_per_ngram",
            GgufValueType::U32,
            1u32.to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.ple.conv_kernel",
            GgufValueType::U32,
            4u32.to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.ple.layer_multipliers",
            GgufValueType::Array,
            synth_kv_u64_arr(&ple_mults),
        ),
        (
            "qwen4exp.ple.head_offsets",
            GgufValueType::Array,
            synth_kv_u64_arr(&ple_offsets),
        ),
        (
            "qwen4exp.ple.head_vocab_sizes",
            GgufValueType::Array,
            synth_kv_u64_arr(&ple_vocabs),
        ),
        (
            "qwen4exp.ple.eos_token_id",
            GgufValueType::U32,
            250u32.to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.embedding_length_per_layer_input",
            GgufValueType::U32,
            (ple_hd as u32).to_le_bytes().to_vec(),
        ),
        (
            "tokenizer.ggml.model",
            GgufValueType::String,
            synth_kv_str("gpt2"),
        ),
        (
            "tokenizer.ggml.tokens",
            GgufValueType::Array,
            synth_kv_str_arr(&vocab_tokens),
        ),
        (
            "tokenizer.ggml.merges",
            GgufValueType::Array,
            synth_kv_str_arr(&empty_merges),
        ),
        (
            "tokenizer.ggml.bos_token_id",
            GgufValueType::U32,
            250u32.to_le_bytes().to_vec(),
        ),
        (
            "tokenizer.ggml.eos_token_id",
            GgufValueType::U32,
            252u32.to_le_bytes().to_vec(),
        ),
    ];

    let shard1_kvs: Vec<(&str, GgufValueType, Vec<u8>)> = vec![
        ("split.no", GgufValueType::U16, 1u16.to_le_bytes().to_vec()),
        (
            "split.count",
            GgufValueType::U16,
            2u16.to_le_bytes().to_vec(),
        ),
        (
            "split.tensors.count",
            GgufValueType::I32,
            total_tensors.to_le_bytes().to_vec(),
        ),
    ];

    let p0 = dir.join("qwen4exp-00001-of-00002.gguf");
    let p1 = dir.join("qwen4exp-00002-of-00002.gguf");
    std::fs::write(&p0, synth_build_gguf(&shard0_kvs, &shard0_tensors))?;
    std::fs::write(&p1, synth_build_gguf(&shard1_kvs, &shard1_tensors))?;
    Ok(p0)
}
