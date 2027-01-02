use crate::backend::{
    DraftProposal, EncodedMedia, EncodedMediaSpan, ForwardStepOutput, MediaInput, ModelBackend,
    ModelTopology, ParkedRunningStateBlob, PlannedMedia, PosEncodingKind, PrefixParkable,
    SideTableSchema, SpeculativeBackend, VerifyOutcome, VisionBackend, VramShrinkable,
    WarmRamStandby, compute_argmax_and_pmax,
};
use crate::common::arena_host::decide_host_load_tightness;
use crate::common::dflash2::tree_primary_chain;
use crate::common::graph::ModelGraphCache;
use crate::common::moe::{
    HostBrokerRegistration, HostExpertStoreEvictor, InFlightPromotionBatch, SharedBellRegistration,
    VramOwnerGuard, WarmShadowEvictor, poll_and_sync_promotions_common,
    register_store_on_shared_bell_with_kind, resolve_or_spawn_shared_bell,
    schedule_async_promotions_common, seed_expert_cache_to_vram,
};
use crate::common::prefix_park::{
    PagedKvLayerSpan, decode_parked_running_state, encode_parked_running_state,
    export_paged_kv_pages_staged, import_paged_kv_pages_staged, validate_restore_page_counts,
};
use crate::common::readback::PinnedReadbackBuf;
use crate::common::vision::{
    Qwen3VlVisionEncoder, VisionEmbeddingCache, VisionMediaCache, decode_image_bytes,
    encode_qwen3vl_image_cached_arc_with_broker, encode_qwen3vl_image_cached_arc_with_hash,
    plan_image, read_mmproj_plan_params_from_path,
};
use crate::common::{SUPERBLOCK_BYTES, TENSOR_ALIGN, align_up};
use crate::cpu_backend::{dequantize_row_to_f32, detect_gguf_rope_interleaved};
use crate::{Model, ModelArch, ModelConfig, ModelError};
use caldera_cpu::{
    BELL_FLAG_ALLOW_MULTI_BATCH, BellControlBlock, BellExpertKind, BellExpertTask, BellStats,
    CpuExpertFormat, SharedMoeBell, bf16_to_f32, f16_to_f32, f32_to_bf16,
};
use caldera_cuda::sm89::{
    SM89_MAX_ATTN_SPLITS, Sm89FlashAttnSplitKParams, Sm89GateUpSwigluParams,
    Sm89NvFp4EmbedLookupParams, Sm89NvFp4GateUpSwigluParams, Sm89QkNormRopeKvAppendParams,
    choose_sm89_decode_splits,
};
use caldera_cuda::sm89_moe::{Sm89NextnEhConcatParams, Sm89QsaFullAttnParams};
use caldera_cuda::{
    ArenaOwnerId, AsyncStagingBuf, BrokeredVmmArena, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
    CapturedGraph, CuDevicePtr, CuStream, CudaError, CudaRuntime, CudaRuntimeRef,
    DEFAULT_FINE_HOST_CHUNK_BYTES, GemmExOp, GemmOp, GpuBuffer, HostExpertDiskFallback,
    HostMmapBuffer, HostVmmExpertStore, MappedBellBuffer, NvrtcGemmBackend, OwnedCuEvent,
    OwnedCuStream, PinnedHostMmap, SegmentedCudaGraph, Sm89DequantParams, Sm89EmbedLookupParams,
    Sm89FlashAttnParams, Sm89GdnAlphaBetaParams, Sm89GdnConv1dSiluParams,
    Sm89GdnRecurrentStepParams, Sm89GemvParams, Sm89HcReadParams, Sm89HcWriteParams, Sm89Kernels,
    Sm89MoeCombineParams, Sm89MoeDownAccumParams, Sm89MoeGateUpSwigluParams, Sm89MoeKernels,
    Sm89MoeNvFp4ScaleParams, Sm89MoeRouterTopkParams, Sm89MoeWeightFormat, Sm89NvFp4DequantParams,
    Sm89NvFp4GemvParams, Sm89PleGateConvParams, Sm89PleNgramGatherParams, Sm89QsaIndexedAttnParams,
    Sm89QsaIndexerSelectParams, Sm89QsaKvFormat, Sm89QsaPrepKvAppendParams, Sm89RmsNormParams,
    Sm89ShexpGateSigmoidParams, TwoSidedSuperblockArena, VramBroker, VramBrokerConfig,
    WarmGpuSlice, WarmRamBundle, default_vram_headroom_mib_for_total,
    recommended_sm89_vram_budget_bytes,
};
use caldera_formats::{
    BASALT_TYPE_NVFP4_GGML, GgufFile, GgufQwen4ExpPleMeta, GgufValue, GgufValueType, HfModelFamily,
    WeightFormat, fp8_e4m3_to_f32,
};
use caldera_hal::{
    DType, EvictionTier, HostMemoryBroker, log_info, read_mem_snapshot, system_page_size,
};
use caldera_io::SharedUringDiskFallback;
use caldera_kv::{
    CachePhase, ExpertCacheBank, ExpertCacheTelemetry, K_ADMIT_USES, K_VICTIM_HALF_LIFE,
    KvSlotKind, KvSlotSchema, RunningStateRegion, RunningStateSchema, allocate_weighted_slots,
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

const HYBRID_MAX_SLOTS: usize = 2;
const HYBRID_MAX_SLOTS_CAP: usize = 8;
const DEFAULT_BELL_MAX_TASKS: usize = 128;
const MAX_SPEC_DRAFT_DEPTH: usize = 7;
const MAX_SPEC_VERIFY_TOKENS: usize = MAX_SPEC_DRAFT_DEPTH + 1;
const HYBRID_MOE_RUNNING_STATE_MAGIC: [u8; 4] = *b"HMRS";

#[derive(Clone)]
pub struct HybridMoeLoadOptions {
    pub max_ram_bytes: Option<usize>,
    pub max_vram_arena_bytes: Option<usize>,
    pub expert_cache_slots: Option<usize>,
    pub kv_dtype: DType,
    pub max_context_len: usize,
    pub mmproj_path: Option<PathBuf>,
    pub max_slots: Option<usize>,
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
            .field("mmproj_path", &self.mmproj_path)
            .field("max_slots", &self.max_slots)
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
            mmproj_path: None,
            max_slots: None,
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
    mtp_layer_idx: Option<usize>,
    mtp_compress_ratio: usize,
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

    fn has_mtp(&self) -> bool {
        self.mtp_layer_idx.is_some()
    }

    fn total_attn_slots(&self) -> usize {
        self.num_attn_layers() + usize::from(self.has_mtp())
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

#[derive(Debug, Clone, Copy)]
struct HybridMtpWeights {
    eh_proj: DenseMatrix,
    enorm: TypedPtr,
    hnorm: TypedPtr,
    hc_head: HcModuleWeights,
    layer: HybridLayerWeights,
}

impl HybridMtpWeights {
    fn rebase(self, old_base: CuDevicePtr, new_base: CuDevicePtr) -> Self {
        Self {
            eh_proj: self.eh_proj.rebase(old_base, new_base),
            enorm: self.enorm.rebase(old_base, new_base),
            hnorm: self.hnorm.rebase(old_base, new_base),
            hc_head: self.hc_head.rebase(old_base, new_base),
            layer: self.layer.rebase(old_base, new_base),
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
    shared_uring: Arc<SharedUringDiskFallback>,
}

impl GgufExpertDiskFallback {
    fn new(
        layers: Vec<LayerExpertDiskSpec>,
        num_experts: usize,
        shared_uring: Arc<SharedUringDiskFallback>,
    ) -> Self {
        Self {
            layers,
            num_experts,
            shared_uring,
        }
    }

    fn is_layer_native(spec: &LayerExpertDiskSpec) -> bool {
        let native_gate_up = match &spec.gate_up {
            GateUpDiskSpec::Fused { wf, .. } => {
                sm89_moe_fmt_matches_wf(spec.stored_gate_up_fmt, *wf)
            }
            GateUpDiskSpec::Separate { gate_wf, up_wf, .. } => {
                sm89_moe_fmt_matches_wf(spec.stored_gate_up_fmt, *gate_wf)
                    && sm89_moe_fmt_matches_wf(spec.stored_gate_up_fmt, *up_wf)
            }
        };
        native_gate_up && sm89_moe_fmt_matches_wf(spec.stored_down_fmt, spec.down_wf)
    }

    fn read_file_exact(&self, path: &Path, offset: u64, dst: &mut [u8]) -> Result<(), CudaError> {
        if dst.is_empty() {
            return Ok(());
        }
        let got = self
            .shared_uring
            .read_exact_into(path, offset, dst)
            .map_err(|e| CudaError::InvalidArg(e.to_string()))?;
        if got != dst.len() {
            return Err(CudaError::InvalidArg(format!(
                "short uring read from {}: got {got} expected {}",
                path.display(),
                dst.len()
            )));
        }
        Ok(())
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

    fn read_expert_converted(
        &self,
        spec: &LayerExpertDiskSpec,
        expert_id: usize,
        dst: &mut [u8],
    ) -> Result<usize, CudaError> {
        dst.fill(0);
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
        if Self::is_layer_native(spec) {
            self.read_experts_batch(layer, &mut [(expert_id, dst)])
        } else {
            self.read_expert_converted(spec, expert_id, dst)
        }
    }

    fn read_experts_batch(
        &self,
        layer: usize,
        reqs: &mut [(usize, &mut [u8])],
    ) -> Result<usize, CudaError> {
        if reqs.is_empty() {
            return Ok(0);
        }
        let mut multi: Vec<(usize, usize, &mut [u8])> = reqs
            .iter_mut()
            .map(|(expert_id, dst)| (layer, *expert_id, &mut **dst))
            .collect();
        self.read_experts_multi_layer(&mut multi)
    }

    fn read_experts_multi_layer(
        &self,
        reqs: &mut [(usize, usize, &mut [u8])],
    ) -> Result<usize, CudaError> {
        if reqs.is_empty() {
            return Ok(0);
        }

        type SpanSlice<'a> = (u64, &'a mut [u8]);
        type PathSpanGroup<'a> = (&'a Path, Vec<SpanSlice<'a>>);
        let mut grouped: Vec<PathSpanGroup<'_>> = Vec::with_capacity(4);
        let mut expected_blobs = 0usize;
        let mut expected_raw = 0usize;

        for (layer, expert_id, dst) in reqs.iter_mut() {
            let spec = self
                .layers
                .get(*layer)
                .ok_or_else(|| CudaError::InvalidArg(format!("invalid moe layer {layer}")))?;
            if *expert_id >= self.num_experts {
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
            expected_blobs = expected_blobs
                .checked_add(spec.blob_bytes)
                .ok_or_else(|| CudaError::InvalidArg("expert batch byte count overflow".into()))?;
            if !Self::is_layer_native(spec) {
                let _ = self.read_expert_converted(spec, *expert_id, dst)?;
                continue;
            }
            let (blob, tail) = dst.split_at_mut(spec.blob_bytes);
            if !tail.is_empty() {
                tail.fill(0);
            }
            let (gate_region, rest) = blob.split_at_mut(spec.up_offset);
            let (up_region, down_region) = rest.split_at_mut(spec.down_offset - spec.up_offset);
            if spec.up_offset > spec.gate_bytes_stored {
                gate_region[spec.gate_bytes_stored..].fill(0);
            }
            if spec.down_offset - spec.up_offset > spec.gate_bytes_stored {
                up_region[spec.gate_bytes_stored..].fill(0);
            }
            if spec.blob_bytes - spec.down_offset > spec.down_bytes_stored {
                down_region[spec.down_bytes_stored..].fill(0);
            }
            let (gate_dst, up_dst, down_dst) = (
                &mut gate_region[..spec.gate_bytes_stored],
                &mut up_region[..spec.gate_bytes_stored],
                &mut down_region[..spec.down_bytes_stored],
            );
            let raw_gate_up = match &spec.gate_up {
                GateUpDiskSpec::Fused {
                    path,
                    base_offset,
                    expert_bytes,
                    ..
                } => {
                    let half_src = *expert_bytes / 2;
                    if gate_dst.len() < half_src || up_dst.len() < half_src {
                        return Err(CudaError::InvalidArg("expert dst slice too small".into()));
                    }
                    let off_g = base_offset + (*expert_id as u64) * (*expert_bytes as u64);
                    let off_u = off_g + half_src as u64;
                    let p = path.as_path();
                    if let Some((_, list)) = grouped.iter_mut().find(|(gp, _)| *gp == p) {
                        list.push((off_g, &mut gate_dst[..half_src]));
                        list.push((off_u, &mut up_dst[..half_src]));
                    } else {
                        grouped.push((
                            p,
                            vec![
                                (off_g, &mut gate_dst[..half_src]),
                                (off_u, &mut up_dst[..half_src]),
                            ],
                        ));
                    }
                    half_src.checked_mul(2).ok_or_else(|| {
                        CudaError::InvalidArg("expert batch byte count overflow".into())
                    })?
                }
                GateUpDiskSpec::Separate {
                    gate_path,
                    gate_base_offset,
                    gate_expert_bytes,
                    up_path,
                    up_base_offset,
                    up_expert_bytes,
                    ..
                } => {
                    if gate_dst.len() < *gate_expert_bytes || up_dst.len() < *up_expert_bytes {
                        return Err(CudaError::InvalidArg("expert dst slice too small".into()));
                    }
                    let off_g =
                        gate_base_offset + (*expert_id as u64) * (*gate_expert_bytes as u64);
                    let off_u = up_base_offset + (*expert_id as u64) * (*up_expert_bytes as u64);
                    let gp_path = gate_path.as_path();
                    if let Some((_, list)) = grouped.iter_mut().find(|(gp, _)| *gp == gp_path) {
                        list.push((off_g, &mut gate_dst[..*gate_expert_bytes]));
                    } else {
                        grouped.push((gp_path, vec![(off_g, &mut gate_dst[..*gate_expert_bytes])]));
                    }
                    let up_p = up_path.as_path();
                    if let Some((_, list)) = grouped.iter_mut().find(|(gp, _)| *gp == up_p) {
                        list.push((off_u, &mut up_dst[..*up_expert_bytes]));
                    } else {
                        grouped.push((up_p, vec![(off_u, &mut up_dst[..*up_expert_bytes])]));
                    }
                    gate_expert_bytes
                        .checked_add(*up_expert_bytes)
                        .ok_or_else(|| {
                            CudaError::InvalidArg("expert batch byte count overflow".into())
                        })?
                }
            };
            if down_dst.len() < spec.down_expert_bytes {
                return Err(CudaError::InvalidArg("expert dst slice too small".into()));
            }
            let off_d =
                spec.down_base_offset + (*expert_id as u64) * (spec.down_expert_bytes as u64);
            let dp = spec.down_path.as_path();
            if let Some((_, list)) = grouped.iter_mut().find(|(gp, _)| *gp == dp) {
                list.push((off_d, &mut down_dst[..spec.down_expert_bytes]));
            } else {
                grouped.push((dp, vec![(off_d, &mut down_dst[..spec.down_expert_bytes])]));
            }
            let raw_exp = raw_gate_up
                .checked_add(spec.down_expert_bytes)
                .ok_or_else(|| CudaError::InvalidArg("expert batch byte count overflow".into()))?;
            expected_raw = expected_raw
                .checked_add(raw_exp)
                .ok_or_else(|| CudaError::InvalidArg("expert batch byte count overflow".into()))?;
        }

        let mut total_got = 0usize;
        for (path, mut spans) in grouped {
            let group_expected = spans
                .iter()
                .try_fold(0usize, |acc, (_, s)| acc.checked_add(s.len()))
                .ok_or_else(|| CudaError::InvalidArg("expert batch byte count overflow".into()))?;
            let got = self.shared_uring.read_spans_into_slices(path, &mut spans)?;
            if got < group_expected {
                return Err(CudaError::Io(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    format!("short batched expert read: got {got}, expected {group_expected}"),
                )));
            }
            total_got = total_got.saturating_add(got);
        }
        if total_got < expected_raw {
            return Err(CudaError::Io(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                format!("short batched expert read: got {total_got}, expected {expected_raw}"),
            )));
        }
        Ok(expected_blobs)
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
    mrope_pos3: CuDevicePtr,
    block_tables: CuDevicePtr,
    logits_f32: CuDevicePtr,
    dequant_w: CuDevicePtr,
    act_f16: CuDevicePtr,
    splitk_ml: CuDevicePtr,
    splitk_o: CuDevicePtr,
    step_meta: CuDevicePtr,
    argmax_token: CuDevicePtr,
    argmax_pmax: CuDevicePtr,
    mtp_h_in: CuDevicePtr,
    mtp_eh_concat: CuDevicePtr,
    mtp_r_streams: CuDevicePtr,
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
        let n_attn = meta.total_attn_slots().max(1);
        let pages_cap = max_pages_per_layer.max(1);
        let has_mtp = meta.has_mtp();

        let gdn_conv_ch = meta.gdn_conv_channels();
        let gdn_inner = meta.gdn_inner_size();
        let gdn_vh = meta.gdn_v_heads;

        let idx_h = meta.qsa_idx_heads;
        let idx_d = meta.qsa_idx_dim;
        let min_qsa_ratio = match (meta.qsa_block_size >= 2, meta.mtp_compress_ratio >= 2) {
            (true, true) => meta.qsa_block_size.min(meta.mtp_compress_ratio),
            (false, true) => meta.mtp_compress_ratio,
            _ => meta.qsa_block_size.max(1),
        };
        let blk_sz = min_qsa_ratio.max(1);
        let max_sel = if meta.arch_kind == HybridArchKind::Qwen4Exp && meta.qsa_idx_top_k > 0 {
            (meta.qsa_idx_top_k / blk_sz) + 1
        } else {
            1
        };
        let max_idx_blocks = cfg
            .max_context_len
            .saturating_add(if has_mtp { MAX_SPEC_VERIFY_TOKENS } else { 0 })
            .div_ceil(blk_sz)
            .max(1);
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
        let max_dense_cols = h
            .max(qd)
            .max(sh_ff)
            .max(gdn_inner)
            .max(ple_total_dim)
            .max(if has_mtp { 2 * h } else { 0 });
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
        let off_mrope_pos3 = reserve(m * 3 * 4);
        let off_block_tables = reserve(n_attn * pages_cap * 4);
        let logits_rows = if has_mtp { MAX_SPEC_VERIFY_TOKENS } else { 1 };
        let off_logits_f32 = reserve(logits_rows * cfg.vocab_size.max(1) * 4);

        let off_dequant_w = reserve(
            max_dense_rows
                .saturating_mul(max_dense_cols)
                .saturating_mul(2),
        );
        let act_rows = if has_mtp { m * hc } else { m };
        let off_act_f16 = reserve(act_rows.saturating_mul(max_dense_cols).saturating_mul(2));

        let splits = SM89_MAX_ATTN_SPLITS as usize;
        let max_dec_q = m.clamp(1, 8);
        let off_splitk_ml = reserve(max_dec_q * n_qh * splits * 2 * 4);
        let off_splitk_o = reserve(max_dec_q * n_qh * splits * hd * 4);
        let off_step_meta = reserve(32);
        let off_argmax_token = reserve(4);
        let off_argmax_pmax = reserve(4);
        let off_mtp_h_in = reserve(if has_mtp {
            m * hc_dim * 4
        } else {
            TENSOR_ALIGN
        });
        let off_mtp_eh_concat = reserve(if has_mtp {
            m * hc * 2 * h * 4
        } else {
            TENSOR_ALIGN
        });
        let off_mtp_r_streams = reserve(if has_mtp {
            m * hc_dim * 4
        } else {
            TENSOR_ALIGN
        });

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
            mrope_pos3: base + off_mrope_pos3 as u64,
            block_tables: base + off_block_tables as u64,
            logits_f32: base + off_logits_f32 as u64,
            dequant_w: base + off_dequant_w as u64,
            act_f16: base + off_act_f16 as u64,
            splitk_ml: base + off_splitk_ml as u64,
            splitk_o: base + off_splitk_o as u64,
            step_meta: base + off_step_meta as u64,
            argmax_token: base + off_argmax_token as u64,
            argmax_pmax: base + off_argmax_pmax as u64,
            mtp_h_in: base + off_mtp_h_in as u64,
            mtp_eh_concat: base + off_mtp_eh_concat as u64,
            mtp_r_streams: base + off_mtp_r_streams as u64,
        })
    }

    fn byte_len(&self) -> usize {
        self.slab.len()
    }

    fn release(&mut self, rt: &Arc<CudaRuntime>) {
        self.slab = GpuBuffer::empty(rt);
    }
}

struct HybridVerifySnapshot {
    gdn_conv_states: Vec<GpuBuffer>,
    gdn_s_states: Vec<GpuBuffer>,
    qsa_idx_tails: Vec<GpuBuffer>,
    ple_hists: Vec<GpuBuffer>,
    ple_prev_tokens_dev: GpuBuffer,
    ple_prev_tokens_host: Vec<i32>,
    pending_pos3: [i32; 3],
    mtp_pending_r: GpuBuffer,
    mtp_seq_len: usize,
    mtp_has_pending_r: bool,
    mtp_pages_len: usize,
}

impl HybridVerifySnapshot {
    fn alloc_matching(rt: &Arc<CudaRuntime>, slot: &HybridSeqSlot) -> Result<Self, ModelError> {
        let mut gdn_conv_states = Vec::with_capacity(slot.gdn_conv_states.len());
        for b in &slot.gdn_conv_states {
            gdn_conv_states.push(if b.is_empty() {
                GpuBuffer::empty(rt)
            } else {
                GpuBuffer::alloc(rt, b.len())?
            });
        }
        let mut gdn_s_states = Vec::with_capacity(slot.gdn_s_states.len());
        for b in &slot.gdn_s_states {
            gdn_s_states.push(if b.is_empty() {
                GpuBuffer::empty(rt)
            } else {
                GpuBuffer::alloc(rt, b.len())?
            });
        }
        let mut qsa_idx_tails = Vec::with_capacity(slot.qsa_idx_tails.len());
        for b in &slot.qsa_idx_tails {
            qsa_idx_tails.push(if b.is_empty() {
                GpuBuffer::empty(rt)
            } else {
                GpuBuffer::alloc(rt, b.len())?
            });
        }
        let mut ple_hists = Vec::with_capacity(slot.ple_hists.len());
        for b in &slot.ple_hists {
            ple_hists.push(if b.is_empty() {
                GpuBuffer::empty(rt)
            } else {
                GpuBuffer::alloc(rt, b.len())?
            });
        }
        let ple_prev_tokens_dev = if slot.ple_prev_tokens_dev.is_empty() {
            GpuBuffer::empty(rt)
        } else {
            GpuBuffer::alloc(rt, slot.ple_prev_tokens_dev.len())?
        };
        let mtp_pending_r = if slot.mtp_pending_r.is_empty() {
            GpuBuffer::empty(rt)
        } else {
            GpuBuffer::alloc(rt, slot.mtp_pending_r.len())?
        };
        Ok(Self {
            gdn_conv_states,
            gdn_s_states,
            qsa_idx_tails,
            ple_hists,
            ple_prev_tokens_dev,
            ple_prev_tokens_host: slot.ple_prev_tokens_host.clone(),
            pending_pos3: slot.pending_pos3,
            mtp_pending_r,
            mtp_seq_len: slot.mtp_seq_len,
            mtp_has_pending_r: slot.mtp_has_pending_r,
            mtp_pages_len: slot.mtp_pages.len(),
        })
    }

    fn vram_bytes(&self) -> usize {
        let mut sum = self.ple_prev_tokens_dev.len() + self.mtp_pending_r.len();
        for b in &self.gdn_conv_states {
            sum += b.len();
        }
        for b in &self.gdn_s_states {
            sum += b.len();
        }
        for b in &self.qsa_idx_tails {
            sum += b.len();
        }
        for b in &self.ple_hists {
            sum += b.len();
        }
        sum
    }
}

struct HybridSeqSlot {
    seq_len: usize,
    rope_delta: i32,
    attn_pages: Vec<Vec<u32>>,
    gpu_bt_pages: Vec<Vec<u32>>,
    gdn_conv_states: Vec<GpuBuffer>,
    gdn_s_states: Vec<GpuBuffer>,
    qsa_idx_tails: Vec<GpuBuffer>,
    qsa_idx_pooled: Vec<GpuBuffer>,
    ple_hists: Vec<GpuBuffer>,
    ple_prev_tokens_dev: GpuBuffer,
    ple_prev_tokens_host: Vec<i32>,
    mtp_seq_len: usize,
    mtp_has_pending_r: bool,
    pending_pos3: [i32; 3],
    mtp_pending_r: GpuBuffer,
    mtp_pages: Vec<u32>,
    mtp_gpu_bt_pages: Vec<u32>,
    mtp_idx_tail: GpuBuffer,
    mtp_idx_tail_snap: GpuBuffer,
    mtp_idx_pooled: GpuBuffer,
    pending_draft_anchor: Option<u32>,
    verify_snap: Option<HybridVerifySnapshot>,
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

        let (mtp_pending_r, mtp_idx_tail, mtp_idx_tail_snap, mtp_idx_pooled) = if meta.has_mtp() {
            let pend = GpuBuffer::alloc_zeroed(rt, meta.hc_dim().max(1) * 4, rt.compute_stream)?;
            if meta.mtp_compress_ratio > 1 && meta.qsa_idx_dim > 0 {
                let blk_sz = meta.mtp_compress_ratio;
                let tail_bytes = ((blk_sz - 1) * meta.qsa_idx_dim).max(1) * 4;
                let max_blks = meta
                    .model_config
                    .max_context_len
                    .saturating_add(MAX_SPEC_VERIFY_TOKENS)
                    .div_ceil(blk_sz)
                    .max(1);
                let tail = GpuBuffer::alloc_zeroed(rt, tail_bytes, rt.compute_stream)?;
                let tail_s = GpuBuffer::alloc_zeroed(rt, tail_bytes, rt.compute_stream)?;
                let pooled = GpuBuffer::alloc_zeroed(
                    rt,
                    max_blks * meta.qsa_idx_dim * 4,
                    rt.compute_stream,
                )?;
                (pend, tail, tail_s, pooled)
            } else {
                (
                    pend,
                    GpuBuffer::empty(rt),
                    GpuBuffer::empty(rt),
                    GpuBuffer::empty(rt),
                )
            }
        } else {
            (
                GpuBuffer::empty(rt),
                GpuBuffer::empty(rt),
                GpuBuffer::empty(rt),
                GpuBuffer::empty(rt),
            )
        };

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
            rope_delta: 0,
            attn_pages: (0..n_attn).map(|_| Vec::new()).collect(),
            gpu_bt_pages: (0..n_attn).map(|_| Vec::new()).collect(),
            gdn_conv_states,
            gdn_s_states,
            qsa_idx_tails,
            qsa_idx_pooled,
            ple_hists,
            ple_prev_tokens_dev,
            ple_prev_tokens_host,
            mtp_seq_len: 0,
            mtp_has_pending_r: false,
            pending_pos3: [0, 0, 0],
            mtp_pending_r,
            mtp_pages: Vec::new(),
            mtp_gpu_bt_pages: Vec::new(),
            mtp_idx_tail,
            mtp_idx_tail_snap,
            mtp_idx_pooled,
            pending_draft_anchor: None,
            verify_snap: None,
        })
    }

    fn clear_gpu_bt(&mut self) {
        for v in &mut self.gpu_bt_pages {
            v.clear();
        }
        self.mtp_gpu_bt_pages.clear();
    }

    fn vram_bytes(&self) -> usize {
        let mut sum = self.ple_prev_tokens_dev.len()
            + self.mtp_pending_r.len()
            + self.mtp_idx_tail.len()
            + self.mtp_idx_tail_snap.len()
            + self.mtp_idx_pooled.len()
            + self
                .verify_snap
                .as_ref()
                .map_or(0, HybridVerifySnapshot::vram_bytes);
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
        if !self.mtp_pending_r.is_empty() {
            rt.memset_async(
                self.mtp_pending_r.dev_ptr(),
                0,
                self.mtp_pending_r.len(),
                rt.compute_stream,
            )?;
        }
        if !self.mtp_idx_tail.is_empty() {
            rt.memset_async(
                self.mtp_idx_tail.dev_ptr(),
                0,
                self.mtp_idx_tail.len(),
                rt.compute_stream,
            )?;
        }
        if !self.mtp_idx_pooled.is_empty() {
            rt.memset_async(
                self.mtp_idx_pooled.dev_ptr(),
                0,
                self.mtp_idx_pooled.len(),
                rt.compute_stream,
            )?;
        }
        self.rope_delta = 0;
        self.mtp_seq_len = 0;
        self.mtp_has_pending_r = false;
        self.pending_pos3 = [0, 0, 0];
        self.pending_draft_anchor = None;
        self.clear_gpu_bt();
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
        self.rope_delta = 0;
        for pages in &mut self.attn_pages {
            pages.clear();
        }
        self.clear_gpu_bt();
        self.gdn_conv_states.clear();
        self.gdn_s_states.clear();
        self.qsa_idx_tails.clear();
        self.qsa_idx_pooled.clear();
        self.ple_hists.clear();
        self.ple_prev_tokens_dev = GpuBuffer::empty(rt);
        self.ple_prev_tokens_host.fill(-1);
        self.mtp_seq_len = 0;
        self.mtp_has_pending_r = false;
        self.pending_pos3 = [0, 0, 0];
        self.mtp_pending_r = GpuBuffer::empty(rt);
        self.mtp_pages.clear();
        self.mtp_idx_tail = GpuBuffer::empty(rt);
        self.mtp_idx_tail_snap = GpuBuffer::empty(rt);
        self.mtp_idx_pooled = GpuBuffer::empty(rt);
        self.pending_draft_anchor = None;
        self.verify_snap = None;
    }
}

struct KvPagePool {
    vmm: BrokeredVmmArena,
    half_slabs: usize,
    k_cache_base: CuDevicePtr,
    v_cache_base: CuDevicePtr,
    slot_bytes: usize,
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
        max_slots: usize,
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

        let n_attn = meta.total_attn_slots().max(1);
        let desired_pages = cfg
            .max_context_len
            .saturating_add(if meta.has_mtp() {
                MAX_SPEC_VERIFY_TOKENS
            } else {
                0
            })
            .max(page_tokens)
            .div_ceil(page_tokens)
            .saturating_mul(n_attn)
            .saturating_mul(max_slots.max(1));
        let slab_bytes = broker.slab_bytes();
        let desired_half_bytes = desired_pages.saturating_mul(page_bytes);
        let desired_half_slabs = desired_half_bytes.div_ceil(slab_bytes).max(1);

        let snap = broker.snapshot();
        let avail_slabs = broker
            .max_slabs()
            .saturating_sub(snap.total_leased_slabs() + snap.transient_slabs)
            .max(2);
        let half_slabs = desired_half_slabs
            .min(avail_slabs / 2)
            .clamp(1, 8.max(max_slots * 2));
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
            slot_bytes,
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

pub struct HybridMoeGgufModel {
    _host_broker_reg: Option<HostBrokerRegistration>,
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
    mtp: Option<HybridMtpWeights>,
    ple_state: Option<PleRuntimeState>,
    num_moe_layers: usize,
    expert_blob_bytes: usize,
    bell_groups: Vec<BellGroupRuntime>,
    expert_store: Option<Arc<HostVmmExpertStore>>,
    disk_fallback: Option<Arc<GgufExpertDiskFallback>>,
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
    elastic_cap_slabs: usize,
    expert_ptrs_buf: GpuBuffer,
    expert_ptrs_dirty: bool,
    promo_stream: OwnedCuStream,
    promo_comp_ev: OwnedCuEvent,
    route_ready_ev: OwnedCuEvent,
    in_flight_promotions: Vec<InFlightPromotionBatch>,
    scratch: HybridScratch,
    slot_bt_buf: GpuBuffer,
    step_staging: AsyncStagingBuf<u32>,
    readback: PinnedReadbackBuf,
    decode_graphs: ModelGraphCache<(usize, bool)>,
    decode_graph_launches: u64,
    slot_graph_invalidations: u64,
    cuda_graphs_enabled: bool,
    seq_slots: Vec<HybridSeqSlot>,
    host_top_ids: Vec<u32>,
    host_top_weights: Vec<f32>,
    host_x_f32: Vec<f32>,
    host_x_bf16: Vec<u16>,
    host_cold_out: Vec<f32>,
    host_logits: Vec<f32>,
    spec_rng_state: u64,
    park_staging: Option<PinnedHostMmap>,
    vision_encoder: Option<Arc<Mutex<Qwen3VlVisionEncoder>>>,
    vision_plan_params: Option<(usize, usize, usize)>,
    vision_media_cache: VisionMediaCache,
    vision_embedding_cache: VisionEmbeddingCache,
    vision_placeholder_id: u32,
    is_demoted: Arc<AtomicBool>,
    all_res_expert_hits: u64,
    phase_profile: HybridMoePhaseProfile,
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

    let scan_max_dense_ff =
        |num_layers: usize, extra_layer: Option<usize>| -> Result<usize, ModelError> {
            let mut max_ff = 0usize;
            for l in (0..num_layers).chain(extra_layer) {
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
        let (trunk_block_count, mtp_layer_idx) = if q4.nextn_predict_layers > 0 {
            let cand_after = q4.block_count;
            if gguf
                .tensor(&format!("blk.{cand_after}.nextn.eh_proj.weight"))
                .is_some()
            {
                (q4.block_count, Some(cand_after))
            } else if q4.block_count > q4.nextn_predict_layers {
                let cand_in = q4.block_count - q4.nextn_predict_layers;
                if gguf
                    .tensor(&format!("blk.{cand_in}.nextn.eh_proj.weight"))
                    .is_some()
                {
                    (cand_in, Some(cand_in))
                } else if gguf
                    .tensor(&format!("blk.{}.hc_attn_norm.weight", q4.block_count - 1))
                    .is_none()
                {
                    (cand_in, None)
                } else {
                    (q4.block_count, None)
                }
            } else {
                (q4.block_count, None)
            }
        } else {
            (q4.block_count, None)
        };
        if trunk_block_count == 0 {
            return Err(ModelError::InvalidConfig(
                "qwen4exp trunk_block_count must be > 0".into(),
            ));
        }
        let layer_is_gdn = q4.recurrent_layers[..trunk_block_count].to_vec();
        let qsa_compress_ratios = q4.attention_compress_ratios[..trunk_block_count].to_vec();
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
        let mtp_compress_ratio = if let Some(mtp_il) = mtp_layer_idx {
            if gguf
                .tensor(&format!("blk.{mtp_il}.indexer.q_proj.weight"))
                .is_some()
            {
                let raw_r = q4
                    .attention_compress_ratios
                    .get(mtp_il)
                    .copied()
                    .unwrap_or(0);
                let eff_r = if raw_r > 0 {
                    raw_r
                } else {
                    uniform_qsa_ratio.unwrap_or(0)
                };
                if eff_r == 1 {
                    return Err(ModelError::InvalidConfig(format!(
                        "qwen4exp MTP layer {mtp_il} compress_ratio=1 is unsupported; expected 0 or >= 2"
                    )));
                }
                eff_r
            } else {
                0
            }
        } else {
            0
        };
        let qsa_block_size = uniform_qsa_ratio.unwrap_or(1);
        let max_dense_ff = scan_max_dense_ff(trunk_block_count, mtp_layer_idx)?;
        let shared_ff_size = q4.expert_shared_feed_forward_length.max(max_dense_ff);
        let num_gdn = layer_is_gdn.iter().filter(|&&r| r).count();
        let num_qsa = trunk_block_count.saturating_sub(num_gdn);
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
            num_layers: trunk_block_count,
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
            ple: q4.ple.map(|mut p| {
                p.layers.retain(|&il| il < trunk_block_count);
                p
            }),
            mtp_layer_idx,
            mtp_compress_ratio,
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
    let max_dense_ff = scan_max_dense_ff(num_layers, None)?;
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
        mtp_layer_idx: None,
        mtp_compress_ratio: 0,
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
        Option<HybridMtpWeights>,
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
    let mut mtp_layer_opt: Option<HybridLayerWeights> = None;
    let mut expert_specs: Vec<LayerExpertDiskSpec> = Vec::new();
    let mut bell_group_keys: Vec<(CpuExpertFormat, CpuExpertFormat, usize, usize)> = Vec::new();
    let mut attn_slot_cursor = 0usize;
    let mut gdn_slot_cursor = 0usize;
    let mut ple_slot_cursor = 0usize;

    let layer_plan_iter = (0..cfg.num_layers)
        .map(|l| {
            (
                l,
                true,
                meta.layer_is_gdn[l],
                meta.qsa_compress_ratios.get(l).copied().unwrap_or(0),
            )
        })
        .chain(
            meta.mtp_layer_idx
                .map(|mtp_il| (mtp_il, false, false, meta.mtp_compress_ratio)),
        );

    for (l, is_trunk, is_gdn, qsa_ratio) in layer_plan_iter {
        let lp = format!("blk.{l}");

        let ple_w = if is_trunk
            && let Some(ref ple_meta) = meta.ple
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

        let mixer = if is_gdn {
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
                let ratio = qsa_ratio;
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

        let built_layer = HybridLayerWeights {
            ple: ple_w,
            hc_attn,
            hc_ffn,
            attn_norm_bf16,
            ffn_norm_bf16,
            mixer,
            ffn,
        };
        if is_trunk {
            layers.push(built_layer);
        } else {
            mtp_layer_opt = Some(built_layer);
        }
    }

    let mtp_weights = if let (Some(mtp_il), Some(mtp_layer)) = (meta.mtp_layer_idx, mtp_layer_opt) {
        if !matches!(mtp_layer.mixer, LayerTokenMixer::Qsa(_)) {
            return Err(ModelError::InvalidConfig(format!(
                "qwen4exp MTP layer {mtp_il} requires QSA attention mixer"
            )));
        }
        let mp = format!("blk.{mtp_il}.nextn");
        let eh_proj = planner.plan_matrix(format!("{mp}.eh_proj.weight"), h, 2 * h)?;
        let enorm = planner.plan_typed_vec(format!("{mp}.enorm.weight"), h)?;
        let hnorm = planner.plan_typed_vec(format!("{mp}.hnorm.weight"), hc_dim)?;
        let hc_head = planner.plan_hc_module(
            format!("{mp}.hc_head_norm.weight"),
            None,
            format!("{mp}.hc_head_down.weight"),
            format!("{mp}.hc_head_up.weight"),
            None,
            hc_dim,
            hc_lr,
            hc,
        )?;
        Some(HybridMtpWeights {
            eh_proj,
            enorm,
            hnorm,
            hc_head,
            layer: mtp_layer,
        })
    } else {
        None
    };

    Ok((
        planner,
        embed_tokens,
        final_norm,
        lm_head,
        layers,
        mtp_weights,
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
        caldera_hal::advise_file_dontneed(&f);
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
    max_slots: usize,
) -> ModelTopology {
    let cfg = &meta.model_config;
    let attn_layers: Vec<usize> = (0..cfg.num_layers)
        .filter(|&l| !meta.layer_is_gdn[l])
        .collect();
    let bits: u8 = if kv_dtype == DType::Q8_0 { 8 } else { 16 };
    let mut kv_slots = if attn_layers.is_empty() {
        Vec::new()
    } else {
        vec![KvSlotSchema {
            name: if meta.arch_kind == HybridArchKind::Qwen4Exp {
                "qsa_kv".to_string()
            } else {
                "gqa_kv".to_string()
            },
            layer_indices: attn_layers.clone(),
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
    if let Some(mtp_il) = meta.mtp_layer_idx {
        kv_slots.push(KvSlotSchema {
            name: "mtp_kv".to_string(),
            layer_indices: vec![mtp_il],
            kind: KvSlotKind::SeparateKv {
                k_dtype: kv_dtype,
                v_dtype: kv_dtype,
                kv_heads: cfg.num_kv_heads.max(1),
                head_dim: cfg.head_dim.max(1),
                k_bits: bits,
                v_bits: bits,
            },
            page_tokens: kv_page_tokens.max(1),
            sliding_window: None,
        });
    }
    let mut regions = Vec::new();
    let n_ple_prev = meta
        .ple
        .as_ref()
        .map_or(0, |p| p.ngram_size.saturating_sub(1).max(2));
    regions.push(RunningStateRegion {
        name: "meta_hdr".to_string(),
        byte_len: 32 + n_ple_prev * 4,
        align: 8,
    });
    let n_gdn = meta.num_gdn_layers();
    if n_gdn > 0 {
        let conv_ch = meta.gdn_conv_channels();
        let conv_hist = meta.gdn_conv_kernel.saturating_sub(1);
        let s_elems = meta.gdn_v_heads * meta.gdn_head_dim * meta.gdn_head_dim;
        regions.push(RunningStateRegion {
            name: "gdn_conv".to_string(),
            byte_len: n_gdn * ((conv_ch * conv_hist).max(1) * 4),
            align: 16,
        });
        regions.push(RunningStateRegion {
            name: "gdn_s".to_string(),
            byte_len: n_gdn * (s_elems.max(1) * 4),
            align: 16,
        });
    }
    let n_attn = attn_layers.len();
    if meta.arch_kind == HybridArchKind::Qwen4Exp && meta.qsa_idx_dim > 0 && n_attn > 0 {
        let blk_sz = meta.qsa_block_size.max(1);
        let tail_elems = blk_sz.saturating_sub(1) * meta.qsa_idx_dim;
        regions.push(RunningStateRegion {
            name: "qsa_idx_tails".to_string(),
            byte_len: n_attn * (tail_elems.max(1) * 4),
            align: 16,
        });
    }
    if let Some(ref ple) = meta.ple
        && !ple.layers.is_empty()
    {
        let hist_len = ple.conv_kernel.saturating_sub(1) * ple.ngram_size;
        let hist_elems = meta.hc_dim() * hist_len;
        regions.push(RunningStateRegion {
            name: "ple_hists".to_string(),
            byte_len: ple.layers.len() * (hist_elems.max(1) * 4),
            align: 16,
        });
    }
    if meta.has_mtp() {
        let pend_bytes = meta.hc_dim().max(1) * 4;
        let mtp_tail_bytes = if meta.mtp_compress_ratio > 1 && meta.qsa_idx_dim > 0 {
            ((meta.mtp_compress_ratio - 1) * meta.qsa_idx_dim).max(1) * 4
        } else {
            0
        };
        regions.push(RunningStateRegion {
            name: "mtp_state".to_string(),
            byte_len: pend_bytes + mtp_tail_bytes,
            align: 16,
        });
    }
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
        max_batch_slots: max_slots,
        max_context_len: cfg.max_context_len,
        vocab_size: cfg.vocab_size,
        pos_encoding: if meta.arch_kind == HybridArchKind::Qwen4Exp {
            PosEncodingKind::MRoPE3D
        } else {
            PosEncodingKind::Linear1D
        },
        kv_slots,
        running_state: RunningStateSchema { regions },
        side_tables,
        expert_layout: None,
    }
}

fn resolve_mmproj_path(mmproj_path: &Path) -> Result<PathBuf, ModelError> {
    if mmproj_path.is_dir() {
        let mut cands = Vec::new();
        for entry in std::fs::read_dir(mmproj_path)? {
            let entry = entry?;
            let p = entry.path();
            if p.is_file()
                && let Some(name) = p.file_name().and_then(|s| s.to_str())
            {
                let low = name.to_ascii_lowercase();
                if low.starts_with("mmproj") && low.ends_with(".gguf") {
                    cands.push(p);
                }
            }
        }
        cands.sort();
        cands.into_iter().next().ok_or_else(|| {
            ModelError::InvalidConfig(format!(
                "no mmproj*.gguf found in directory {}",
                mmproj_path.display()
            ))
        })
    } else if mmproj_path.is_file() {
        Ok(mmproj_path.to_path_buf())
    } else {
        Err(ModelError::InvalidConfig(format!(
            "mmproj_path {} does not exist",
            mmproj_path.display()
        )))
    }
}

fn resolve_vision_placeholder_token_id(gguf: &GgufFile, vocab_size: usize) -> u32 {
    if let Some(arch) = gguf.architecture() {
        for key in [
            format!("{arch}.ple.image_token_id"),
            format!("{arch}.image_token_id"),
        ] {
            if let Some(id) = gguf.meta_u32(&key)
                && (id as usize) < vocab_size
            {
                return id;
            }
        }
    }
    if let Some(arr) = gguf
        .meta("tokenizer.ggml.tokens")
        .and_then(GgufValue::as_array)
    {
        for needle in ["<|image_pad|>", "<|vision_pad|>", "<image>", "<|img|>"] {
            if let Some(pos) = arr.values.iter().position(|v| v.as_str() == Some(needle))
                && pos < vocab_size
            {
                return pos as u32;
            }
        }
    }
    if 151_655 < vocab_size {
        151_655
    } else {
        vocab_size.saturating_sub(1) as u32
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

fn sliding_window_u32(sliding_window: Option<usize>) -> u32 {
    sliding_window.map_or(0, |w| u32::try_from(w).unwrap_or(u32::MAX))
}

#[allow(clippy::too_many_arguments)]
fn compute_hybrid_expert_slab_caps(
    total_vram: usize,
    free_vram: usize,
    headroom: usize,
    pooled_bytes: usize,
    fixed_vram_spent: usize,
    slab_bytes: usize,
    avail_broker_slabs: usize,
    broker_max_slabs: usize,
    max_slabs_for_all: usize,
    max_vram_arena_bytes: Option<usize>,
    requested_slabs: Option<usize>,
) -> (usize, usize) {
    let live_usable = if max_vram_arena_bytes.is_some() {
        free_vram.saturating_add(pooled_bytes)
    } else {
        let raw = free_vram
            .saturating_sub(headroom)
            .saturating_add(pooled_bytes);
        if total_vram <= (9usize << 30) {
            raw.min(recommended_sm89_vram_budget_bytes(total_vram).saturating_sub(fixed_vram_spent))
        } else {
            raw
        }
    };
    let live_slabs = (live_usable / slab_bytes).min(avail_broker_slabs);

    let sm89_cap_slabs = if total_vram <= (9usize << 30) {
        recommended_sm89_vram_budget_bytes(total_vram).saturating_sub(fixed_vram_spent) / slab_bytes
    } else {
        usize::MAX
    };
    let mut elastic_cap_slabs = if let Some(cap_bytes) = max_vram_arena_bytes {
        max_slabs_for_all.min(cap_bytes / slab_bytes)
    } else {
        max_slabs_for_all.min(sm89_cap_slabs)
    };
    if let Some(req_slabs) = requested_slabs {
        elastic_cap_slabs = elastic_cap_slabs.min(req_slabs);
    }
    elastic_cap_slabs = elastic_cap_slabs.min(broker_max_slabs);
    (live_slabs, elastic_cap_slabs)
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
            raw_mtp,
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
        let mtp = raw_mtp.map(|m| m.rebase(0, dense_slab));

        if let Some(ref hmb) = opts.host_memory_broker {
            hmb.notify_model_load_burst(std::time::Duration::from_secs(5));
        }

        let (ple_state, ple_load_bytes) = if let Some(ref ple_meta) = meta.ple {
            let (st, lb) = load_ple_state(&rt, gguf, ple_meta, opts.max_ram_bytes)?;
            (Some(st), lb)
        } else {
            (None, 0u64)
        };
        let ple_host_bytes = ple_state.as_ref().map_or(0, |p| p.backing.host_bytes());

        let max_slots = opts
            .max_slots
            .unwrap_or(HYBRID_MAX_SLOTS)
            .clamp(1, HYBRID_MAX_SLOTS_CAP);
        let vision_placeholder_id =
            resolve_vision_placeholder_token_id(gguf, meta.model_config.vocab_size);
        let (vision_encoder, vision_plan_params, vision_host_bytes, vision_load_bytes) =
            if let Some(ref req_mmproj) = opts.mmproj_path {
                let resolved_mmproj = resolve_mmproj_path(req_mmproj)?;
                let mmproj_len = std::fs::metadata(&resolved_mmproj).map_or(0, |m| m.len());
                let plan_params = read_mmproj_plan_params_from_path(&resolved_mmproj)?;
                let expert_blob_est = expert_specs.iter().map(|s| s.blob_bytes).max().unwrap_or(0);
                let cold_experts_est = (expert_specs.len() as u64)
                    .saturating_mul(meta.num_experts as u64)
                    .saturating_mul(expert_blob_est as u64);
                let (broker_tracked, broker_max_ram) = if let Some(ref hb) = opts.host_memory_broker
                {
                    (
                        hb.snapshot().total_tracked_bytes() as u64,
                        hb.max_ram_override(),
                    )
                } else {
                    (0u64, None)
                };
                let eff_max_ram = match (opts.max_ram_bytes.map(|b| b as u64), broker_max_ram) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (a, b) => a.or(b),
                };
                let tightness = decide_host_load_tightness(
                    eff_max_ram,
                    broker_tracked.saturating_add(ple_host_bytes as u64),
                    cold_experts_est,
                    0,
                    mmproj_len,
                );
                let (enc, load_b) = if tightness.vision_on_demand {
                    let e = Qwen3VlVisionEncoder::open_on_demand_from_gguf_path(
                        &rt,
                        &resolved_mmproj,
                        meta.model_config.hidden_size,
                        None,
                    )?;
                    log_info(
                        "ram",
                        &format!(
                            "using on-demand Qwen3-VL vision encoder saved_mib={}",
                            mmproj_len >> 20
                        ),
                    );
                    (e, 0u64)
                } else {
                    let e = Qwen3VlVisionEncoder::load_from_gguf_path(
                        &rt,
                        &resolved_mmproj,
                        meta.model_config.hidden_size,
                        None,
                    )?;
                    (e, mmproj_len)
                };
                let pinned_bytes = enc.host_pinned_bytes();
                (
                    Some(Arc::new(Mutex::new(enc))),
                    Some(plan_params),
                    pinned_bytes,
                    load_b,
                )
            } else {
                (None, None, 0usize, 0u64)
            };
        let pinned_aux_host_bytes = ple_host_bytes.saturating_add(vision_host_bytes);

        let is_shared_vram_broker = opts.vram_broker.is_some();
        let vram_broker = match opts.vram_broker {
            Some(b) => b,
            None => create_local_vram_broker(&rt, opts.max_vram_arena_bytes)?,
        };
        let vram_owner_id = vram_broker.register_owner(&meta.model_config.model_id);
        let mut vram_owner_guard = VramOwnerGuard::new(Arc::clone(&vram_broker), vram_owner_id);

        let kv_pool =
            KvPagePool::new(&rt, &vram_broker, vram_owner_id, &meta, kv_dtype, max_slots)?;
        let max_pages_per_layer = kv_pool.max_pages_total.max(1);
        let max_chunk_tokens = if meta.model_config.hidden_size >= 2048 {
            64
        } else {
            128
        };
        let scratch = HybridScratch::alloc(&rt, &meta, max_chunk_tokens, max_pages_per_layer)?;
        let n_bt_slots = meta.total_attn_slots().max(1);
        let slot_bt_bytes = align_up(max_slots * n_bt_slots * max_pages_per_layer * 4, 256);
        let slot_bt_buf = GpuBuffer::alloc_zeroed(&rt, slot_bt_bytes, rt.compute_stream)?;
        let step_staging = AsyncStagingBuf::<u32>::new(&rt, 16 + n_bt_slots * max_pages_per_layer)?;
        let logits_rows_cap = if meta.has_mtp() {
            MAX_SPEC_VERIFY_TOKENS
        } else {
            1
        };
        let readback =
            PinnedReadbackBuf::for_vocab(&rt, logits_rows_cap, meta.model_config.vocab_size)?;
        let mut seq_slots = Vec::with_capacity(max_slots);
        for _ in 0..max_slots {
            seq_slots.push(HybridSeqSlot::alloc(&rt, &meta)?);
        }
        let seq_vram: usize = seq_slots.iter().map(HybridSeqSlot::vram_bytes).sum();
        let ple_gpu_bytes = ple_state.as_ref().map_or(0, PleRuntimeState::gpu_bytes);

        let num_moe_layers = expert_specs.len();
        let expert_blob_bytes = expert_specs.iter().map(|s| s.blob_bytes).max().unwrap_or(0);

        let mut total_load_bytes = dense_read_bytes
            .saturating_add(ple_load_bytes)
            .saturating_add(vision_load_bytes);

        let (
            expert_store,
            disk_fallback,
            bell_groups,
            expert_vmm,
            expert_sb_bytes,
            expert_arena,
            expert_cache,
            initial_expert_slabs,
            elastic_cap_slabs,
            expert_ptrs_buf,
        ) = if num_moe_layers > 0 && meta.num_experts > 0 {
            let shared_uring = match opts.shared_uring {
                Some(ref u) => Arc::clone(u),
                None => SharedUringDiskFallback::new_arc().map_err(|e| {
                    ModelError::InvalidConfig(format!("SharedUringDiskFallback init: {e}"))
                })?,
            };
            let fallback = Arc::new(GgufExpertDiskFallback::new(
                expert_specs,
                meta.num_experts,
                shared_uring,
            ));
            let page = system_page_size().max(4096) as usize;
            let total_expert_bytes = num_moe_layers
                .saturating_mul(meta.num_experts)
                .saturating_mul(expert_blob_bytes);
            let chunk_bytes = if total_expert_bytes >= (128 << 20) {
                align_up(expert_blob_bytes.max(DEFAULT_FINE_HOST_CHUNK_BYTES), page)
            } else if total_expert_bytes >= (64 << 20) {
                align_up(expert_blob_bytes.max(16 << 20), page)
            } else {
                let per_layer = meta.num_experts.saturating_mul(expert_blob_bytes);
                align_up(per_layer.min(4 << 20).max(expert_blob_bytes), page)
            };
            let store = Arc::new(HostVmmExpertStore::with_chunk_bytes(
                &rt,
                num_moe_layers,
                meta.num_experts,
                expert_blob_bytes,
                chunk_bytes,
            )?);

            let ram_remaining = match opts.max_ram_bytes {
                Some(b) => b.saturating_sub(pinned_aux_host_bytes),
                None => {
                    let mem = read_mem_snapshot();
                    (mem.effective_available_bytes() as usize)
                        .saturating_sub(2usize << 30)
                        .saturating_sub(pinned_aux_host_bytes)
                }
            };
            let target_host_bytes = ram_remaining.min(store.reserved_bytes());
            if target_host_bytes >= store.chunk_alloc_bytes(0) {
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
                    let count = e_end.saturating_sub(e_start);
                    if count == 0 {
                        return Ok(());
                    }
                    let payload_bytes = count * blob;
                    let mut reqs: Vec<(usize, &mut [u8])> = slice[..payload_bytes]
                        .chunks_exact_mut(blob)
                        .enumerate()
                        .map(|(local_i, dst)| (e_start + local_i, dst))
                        .collect();
                    let got = fb_ref.read_experts_batch(layer, &mut reqs)?;
                    loaded_exp = loaded_exp.saturating_add(got as u64);
                    Ok(())
                })?;
                total_load_bytes = total_load_bytes.saturating_add(loaded_exp);
            }

            let bell = resolve_or_spawn_shared_bell(opts.shared_bell.as_ref(), None, None)?;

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
            if expert_blob_bytes == 0 {
                return Err(ModelError::InvalidConfig(
                    "expert_blob_bytes must be > 0".into(),
                ));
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
            let fixed_vram_spent = dense_bytes
                .saturating_add(ple_gpu_bytes)
                .saturating_add(scratch.byte_len())
                .saturating_add(slot_bt_buf.len())
                .saturating_add(kv_pool.vmm.mapped_bytes())
                .saturating_add(seq_vram);
            let max_slabs_for_all = sbs_for_slots(all_slots).div_ceil(sbs_per_slab).max(1);
            let requested_slabs =
                requested_slots.map(|req| sbs_for_slots(req).div_ceil(sbs_per_slab));
            let (live_slabs, elastic_cap_slabs) = compute_hybrid_expert_slab_caps(
                total_vram,
                free_vram,
                headroom,
                pooled_bytes,
                fixed_vram_spent,
                slab_bytes,
                avail_broker_slabs,
                vram_broker.max_slabs(),
                max_slabs_for_all,
                opts.max_vram_arena_bytes,
                requested_slabs,
            );
            let target_slabs = live_slabs.min(elastic_cap_slabs);
            let reserve_slabs = elastic_cap_slabs.max(target_slabs).max(1);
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
                bell_groups,
                expert_vmm,
                expert_sb_bytes,
                expert_arena,
                expert_cache,
                mapped_slabs,
                elastic_cap_slabs,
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
                Vec::new(),
                expert_vmm,
                expert_sb_bytes,
                expert_arena,
                expert_cache,
                0,
                0,
                GpuBuffer::empty(&rt),
            )
        };

        let warm_dense_bundle = WarmRamBundle::new_immutable(&rt);
        let is_demoted = Arc::new(AtomicBool::new(false));
        let promo_stream = OwnedCuStream::new_non_blocking(&rt)?;
        let promo_comp_ev = OwnedCuEvent::new_blocking(&rt)?;
        let route_ready_ev = OwnedCuEvent::new_blocking(&rt)?;

        let host_broker_reg = if let Some(ref hmb) = opts.host_memory_broker {
            let alive = Arc::new(AtomicBool::new(true));
            let mut client_ids = Vec::new();
            if let (Some(store), Some(fb)) = (&expert_store, &disk_fallback) {
                let desired_bytes = match opts.max_ram_bytes {
                    Some(b) => {
                        let rem = b
                            .saturating_sub(pinned_aux_host_bytes)
                            .min(store.reserved_bytes());
                        let chunk = store.chunk_bytes().max(1);
                        (rem / chunk) * chunk
                    }
                    None => store.reserved_bytes(),
                };
                client_ids.push(hmb.register_client(
                    EvictionTier::HostExpertVmm,
                    &format!("{}:experts", meta.model_config.model_id),
                    Arc::new(HostExpertStoreEvictor::new(
                        Arc::clone(store),
                        Arc::clone(fb) as Arc<dyn HostExpertDiskFallback>,
                        desired_bytes,
                        Arc::clone(&is_demoted),
                        Arc::clone(&alive),
                        None,
                    )),
                ));
            }
            client_ids.push(hmb.register_client(
                EvictionTier::WarmRamStandby,
                &format!("{}:warm_dense", meta.model_config.model_id),
                Arc::new(WarmShadowEvictor::new(Arc::clone(&warm_dense_bundle))),
            ));
            if pinned_aux_host_bytes > 0
                && let Ok(pos) = isize::try_from(pinned_aux_host_bytes)
            {
                hmb.record_accounted_bytes(EvictionTier::AccountedPinned, pos);
            }
            hmb.notify_model_load_burst(std::time::Duration::from_secs(5));
            Some(HostBrokerRegistration::new(
                Arc::clone(hmb),
                client_ids,
                pinned_aux_host_bytes,
                alive,
            ))
        } else {
            None
        };

        let topology = build_hybrid_topology(&meta, kv_dtype, kv_pool.page_tokens, max_slots);
        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let load_gb_s = if load_ms > 0.0 {
            (total_load_bytes as f64) / (load_ms * 1e6)
        } else {
            0.0
        };
        let host_ram_bytes = expert_store
            .as_ref()
            .map_or(0, |s| s.mapped_bytes())
            .saturating_add(pinned_aux_host_bytes);
        let phase_profile = HybridMoePhaseProfile {
            load_ms,
            load_bytes: total_load_bytes,
            load_gb_s,
            dense_vram_bytes: dense_bytes + expert_ptrs_buf.len() + ple_gpu_bytes,
            expert_cache_vram_bytes: expert_vmm.mapped_bytes(),
            kv_vram_bytes: kv_pool.vmm.mapped_bytes() + seq_vram,
            scratch_vram_bytes: scratch.byte_len() + slot_bt_buf.len(),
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
            _host_broker_reg: host_broker_reg,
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
            mtp,
            ple_state,
            num_moe_layers,
            expert_blob_bytes,
            bell_groups,
            expert_store,
            disk_fallback,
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
            elastic_cap_slabs,
            expert_ptrs_buf,
            expert_ptrs_dirty: false,
            promo_stream,
            promo_comp_ev,
            route_ready_ev,
            in_flight_promotions: Vec::new(),
            scratch,
            slot_bt_buf,
            step_staging,
            readback,
            decode_graphs: ModelGraphCache::with_capacity(max_slots * 2),
            decode_graph_launches: 0,
            slot_graph_invalidations: 0,
            cuda_graphs_enabled: true,
            seq_slots,
            host_top_ids: vec![0u32; m_cap * top_k],
            host_top_weights: vec![0.0f32; m_cap * top_k],
            host_x_f32: vec![0.0f32; m_cap * h],
            host_x_bf16: vec![0u16; m_cap * h],
            host_cold_out: vec![0.0f32; m_cap * h],
            host_logits: vec![0.0f32; logits_rows_cap * vocab],
            spec_rng_state: 0x9e37_79b9_7f4a_7c15,
            park_staging: None,
            vision_encoder,
            vision_plan_params,
            vision_media_cache: VisionMediaCache::default(),
            vision_embedding_cache: VisionEmbeddingCache::default(),
            vision_placeholder_id,
            is_demoted,
            all_res_expert_hits: 0,
            phase_profile,
        })
    }

    pub fn runtime(&self) -> &Arc<CudaRuntime> {
        &self.rt
    }

    pub fn is_qwen4exp(&self) -> bool {
        self.meta.arch_kind == HybridArchKind::Qwen4Exp
    }

    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    pub fn cuda_graphs_enabled(&self) -> bool {
        self.cuda_graphs_enabled && self.decode_graphs.is_enabled()
    }

    pub fn set_cuda_graphs_enabled(&mut self, enabled: bool) {
        self.cuda_graphs_enabled = enabled;
        if !enabled {
            self.invalidate_all_graphs();
        }
        self.decode_graphs.set_enabled(enabled);
    }

    pub fn decode_graph_stats(&self) -> (u64, u64, u64) {
        (
            self.decode_graphs.hits(),
            self.decode_graphs.misses(),
            self.decode_graphs
                .invalidations()
                .saturating_add(self.slot_graph_invalidations),
        )
    }

    pub fn decode_graph_launches(&self) -> u64 {
        self.decode_graph_launches
    }

    pub fn as_vision_mut(&mut self) -> Option<&mut dyn VisionBackend> {
        if self.vision_encoder.is_some() {
            Some(self)
        } else {
            None
        }
    }

    pub fn as_prefix_parkable_mut(&mut self) -> Option<&mut dyn PrefixParkable> {
        Some(self)
    }

    pub fn vision_vram_cache_bytes(&self) -> usize {
        0
    }

    pub fn vision_host_cache_bytes(&self) -> usize {
        self.vision_embedding_cache.byte_len()
    }

    pub fn evict_vision_cache(&mut self) {
        self.vision_embedding_cache.clear();
        self.vision_media_cache = VisionMediaCache::default();
    }

    pub fn prefill_chunk_multimodal(
        &mut self,
        seq_slot: usize,
        tokens: &[u32],
        media: &[EncodedMediaSpan],
    ) -> Result<ForwardStepOutput, ModelError> {
        ModelBackend::prefill_chunk(self, seq_slot, tokens, media)
    }

    fn slot_bt_base(&self, seq_slot: usize) -> CuDevicePtr {
        let stride = self.meta.total_attn_slots().max(1) * self.scratch.max_pages_per_layer * 4;
        self.slot_bt_buf.dev_ptr() + (seq_slot * stride) as u64
    }

    fn invalidate_slot_graphs(&mut self, seq_slot: usize) {
        let k0 = (seq_slot, false);
        let k1 = (seq_slot, true);
        if self.decode_graphs.contains(&k0) || self.decode_graphs.contains(&k1) {
            let _ = self.rt.bind_current_thread();
            let _ = self.rt.blocking_sync_compute();
            let r0 = self.decode_graphs.remove(&k0).is_some();
            let r1 = self.decode_graphs.remove(&k1).is_some();
            if r0 || r1 {
                self.slot_graph_invalidations = self.slot_graph_invalidations.saturating_add(1);
            }
        }
        if let Some(slot) = self.seq_slots.get_mut(seq_slot) {
            slot.clear_gpu_bt();
        }
    }

    fn invalidate_all_graphs(&mut self) {
        if !self.decode_graphs.is_empty() {
            let _ = self.rt.bind_current_thread();
            let _ = self.rt.blocking_sync_compute();
            self.decode_graphs.invalidate_all();
        }
        for slot in &mut self.seq_slots {
            slot.clear_gpu_bt();
        }
    }

    fn trunk_moe_hit_per_token(&self) -> u64 {
        let trunk_moe = self
            .layers
            .iter()
            .filter(|lw| matches!(lw.ffn, LayerFfnWeights::Moe(_)))
            .count();
        (trunk_moe * self.meta.top_k) as u64
    }

    fn can_capture_decode_graph(&self, seq_slot: usize) -> bool {
        if !self.cuda_graphs_enabled || !self.decode_graphs.is_enabled() {
            return false;
        }
        if self.seq_slots.get(seq_slot).is_none_or(|s| {
            let exp_p = s.seq_len.saturating_sub(1) as i32;
            s.rope_delta != 0
                || (self.mtp.is_some()
                    && s.mtp_has_pending_r
                    && s.pending_pos3 != [exp_p, exp_p, exp_p])
        }) {
            return false;
        }
        if let Some(ref ple) = self.ple_state
            && (ple.meta.ngram_size != 3
                || !matches!(ple.backing, PleTableBacking::PinnedZeroCopy { .. }))
        {
            return false;
        }
        for lw in &self.layers {
            if let LayerFfnWeights::Moe(moe) = lw.ffn
                && !self.expert_cache.is_layer_all_resident(moe.moe_idx)
            {
                return false;
            }
        }
        true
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

    pub fn host_vmm_total_bytes(&self) -> usize {
        self.expert_store.as_ref().map_or(0, |s| s.reserved_bytes())
    }

    pub fn bell_stats(&self) -> Option<BellStats> {
        self.bell_groups.first().map(|g| g.reg.stats())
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
        if (1..=8).contains(&m)
            && gate.format == up.format
            && gate.format != WeightFormat::F32
            && gate.nvfp4_ggml_interleaved == up.nvfp4_ggml_interleaved
        {
            let x_eb = if x_dtype == DType::F32 {
                4usize
            } else {
                2usize
            };
            for row in 0..m {
                let x_row = x + (row * gate.cols * x_eb) as u64;
                let out_row = out_bf16 + (row * gate.rows * 2) as u64;
                let p = Sm89GateUpSwigluParams {
                    x: x_row,
                    w_gate: gate.ptr,
                    w_up: up.ptr,
                    out: out_row,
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
                            x: x_row,
                            w_gate: gate.ptr,
                            w_up: up.ptr,
                            out: out_row,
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
    fn enqueue_moe_layer_all_resident(
        &self,
        stream: CuStream,
        moe: &MoeFfnWeights,
        x_ptr: CuDevicePtr,
        x_dtype: DType,
        m: usize,
    ) -> Result<CuDevicePtr, ModelError> {
        let h = self.meta.model_config.hidden_size;
        let n_exp = self.meta.num_experts;
        let top_k = self.meta.top_k;
        let eff = self.meta.expert_ff_size;

        self.linear_proj(
            stream,
            x_ptr,
            x_dtype,
            moe.router,
            self.scratch.router_logits,
            DType::F32,
            m,
        )?;
        self.sm89_moe.launch_moe_router_topk_scaled_f32(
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
            self.meta.expert_weights_scale,
        )?;

        let eptrs_layer = self.expert_ptrs_buf.dev_ptr() + ((moe.moe_idx * n_exp) * 8) as u64;
        let nv_params = Sm89MoeNvFp4ScaleParams {
            ggml_interleaved: moe.nvfp4_ggml_interleaved,
            ..Sm89MoeNvFp4ScaleParams::default()
        };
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

        if let Some(ref sh) = moe.shexp {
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
            self.sm89_moe.launch_moe_combine_f32(
                stream,
                Sm89MoeCombineParams {
                    expert_outs: None,
                    top_weights: None,
                    routed_out: Some(self.scratch.routed_out),
                    shexp_out: Some(self.scratch.shexp_out),
                    shexp_gate: g_ptr,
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

        if self.expert_cache.is_layer_all_resident(moe.moe_idx) {
            let out_ptr = self.enqueue_moe_layer_all_resident(stream, moe, x_ptr, x_dtype, m)?;
            let count = (m * top_k) as u64;
            *step_hits += count;
            self.all_res_expert_hits = self.all_res_expert_hits.saturating_add(count);
            return Ok(out_ptr);
        }

        self.linear_proj(
            stream,
            x_ptr,
            x_dtype,
            moe.router,
            self.scratch.router_logits,
            DType::F32,
            m,
        )?;

        self.sm89_moe.launch_moe_router_topk_scaled_f32(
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
            self.meta.expert_weights_scale,
        )?;

        let eptrs_layer = self.expert_ptrs_buf.dev_ptr() + ((moe.moe_idx * n_exp) * 8) as u64;
        let nv_params = Sm89MoeNvFp4ScaleParams {
            ggml_interleaved: moe.nvfp4_ggml_interleaved,
            ..Sm89MoeNvFp4ScaleParams::default()
        };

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
        let mut pages_grew = false;
        for a_idx in 0..n_attn {
            while self.seq_slots[seq_slot].attn_pages[a_idx].len() < needed_pages {
                if !self.seq_slots[seq_slot].gpu_bt_pages[a_idx].is_empty() {
                    pages_grew = true;
                }
                let p = self.kv_pool.alloc_page(&self.rt)?;
                self.seq_slots[seq_slot].attn_pages[a_idx].push(p);
            }
        }
        if pages_grew {
            self.invalidate_slot_graphs(seq_slot);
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

    fn ensure_mtp_kv_pages_for_chunk(
        &mut self,
        seq_slot: usize,
        new_mtp_len: usize,
    ) -> Result<CuDevicePtr, ModelError> {
        let mtp_attn_slot = self.meta.num_attn_layers();
        let bt_ptr = self.scratch.block_tables
            + (mtp_attn_slot * self.scratch.max_pages_per_layer * 4) as u64;
        if new_mtp_len == 0 {
            return Ok(bt_ptr);
        }
        let needed_pages = new_mtp_len.div_ceil(self.kv_pool.page_tokens);
        if needed_pages > self.scratch.max_pages_per_layer {
            return Err(ModelError::InvalidConfig(format!(
                "MTP KV pages {needed_pages} exceeds capacity {}",
                self.scratch.max_pages_per_layer
            )));
        }
        let mut pages_grew = false;
        while self.seq_slots[seq_slot].mtp_pages.len() < needed_pages {
            if !self.seq_slots[seq_slot].mtp_gpu_bt_pages.is_empty() {
                pages_grew = true;
            }
            let p = self.kv_pool.alloc_page(&self.rt)?;
            self.seq_slots[seq_slot].mtp_pages.push(p);
        }
        if pages_grew {
            self.invalidate_slot_graphs(seq_slot);
        }
        self.rt.copy_htod_slice_async(
            bt_ptr,
            &self.seq_slots[seq_slot].mtp_pages[..needed_pages],
            self.rt.compute_stream,
        )?;
        Ok(bt_ptr)
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_mtp_kv_append_ops(
        &self,
        stream: CuStream,
        seq_slot: usize,
        embed_bf16_ptr: CuDevicePtr,
        h_in_ptr: CuDevicePtr,
        mtp_bt_ptr: CuDevicePtr,
        n_tok: usize,
        start_pos: u32,
        positions_ptr: Option<CuDevicePtr>,
        mrope_pos3_ptr: Option<CuDevicePtr>,
    ) -> Result<(), ModelError> {
        let Some(mtp) = self.mtp else {
            return Ok(());
        };
        if n_tok == 0 {
            return Ok(());
        }
        let cfg = &self.meta.model_config;
        let h = cfg.hidden_size;
        let hc = self.meta.hc_count;
        let eps = cfg.rms_norm_eps as f32;
        let rope_theta = cfg.rope_theta as f32;
        let qsa_kv_fmt = if self.kv_dtype == DType::Q8_0 {
            Sm89QsaKvFormat::Q8_0
        } else {
            Sm89QsaKvFormat::Bf16
        };

        self.sm89_moe.launch_nextn_eh_concat_f32(
            stream,
            Sm89NextnEhConcatParams {
                e_in: embed_bf16_ptr,
                enorm_w: mtp.enorm.ptr,
                h_in: h_in_ptr,
                hnorm_w: mtp.hnorm.ptr,
                eh_out: self.scratch.mtp_eh_concat,
                num_tokens: n_tok as u32,
                hidden_size: h as u32,
                hc_count: hc as u32,
                e_dtype: DType::Bf16,
                enorm_w_dtype: mtp.enorm.dtype,
                hnorm_w_dtype: mtp.hnorm.dtype,
                out_dtype: DType::F32,
                eps,
            },
        )?;
        self.linear_proj(
            stream,
            self.scratch.mtp_eh_concat,
            DType::F32,
            mtp.eh_proj,
            self.scratch.mtp_r_streams,
            DType::F32,
            n_tok * hc,
        )?;
        let hc_a = mtp
            .layer
            .hc_attn
            .ok_or_else(|| ModelError::InvalidConfig("MTP missing hc_attn".into()))?;
        self.sm89_moe.launch_hc_read_f32(
            stream,
            Sm89HcReadParams {
                r_streams: self.scratch.mtp_r_streams,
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
                inject_scale_out: None,
                num_tokens: n_tok as u32,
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
        let LayerTokenMixer::Qsa(qsa) = mtp.layer.mixer else {
            return Err(ModelError::InvalidConfig(
                "MTP layer requires Qsa mixer".into(),
            ));
        };
        self.linear_proj(
            stream,
            self.scratch.x_in_f32,
            DType::F32,
            qsa.k_proj,
            self.scratch.k_buf,
            DType::F32,
            n_tok,
        )?;
        self.linear_proj(
            stream,
            self.scratch.x_in_f32,
            DType::F32,
            qsa.v_proj,
            self.scratch.v_buf,
            DType::F32,
            n_tok,
        )?;
        let (idx_k_in, idx_k_norm, idx_tail, idx_pooled, blk_sz, idx_d) =
            if let Some(ix) = qsa.indexer {
                self.linear_proj(
                    stream,
                    self.scratch.x_in_f32,
                    DType::F32,
                    ix.k_proj,
                    self.scratch.idx_k,
                    DType::F32,
                    n_tok,
                )?;
                (
                    Some(self.scratch.idx_k),
                    Some(ix.k_norm.ptr),
                    Some(self.seq_slots[seq_slot].mtp_idx_tail.dev_ptr()),
                    Some(self.seq_slots[seq_slot].mtp_idx_pooled.dev_ptr()),
                    ix.compress_ratio as u32,
                    self.meta.qsa_idx_dim as u32,
                )
            } else {
                (None, None, None, None, 1u32, 0u32)
            };
        let norm_dt = qsa
            .k_norm
            .map(|t| t.dtype)
            .or_else(|| qsa.q_norm.map(|t| t.dtype))
            .unwrap_or(DType::F32);
        self.sm89_moe.launch_qsa_prep_kv_append_f32(
            stream,
            Sm89QsaPrepKvAppendParams {
                q_gate_in: self.scratch.q_or_qg,
                k_in: self.scratch.k_buf,
                v_in: self.scratch.v_buf,
                idx_k_in,
                q_norm_w: None,
                k_norm_w: qsa.k_norm.map(|t| t.ptr),
                idx_k_norm_w: idx_k_norm,
                positions: positions_ptr,
                mrope_pos3: mrope_pos3_ptr,
                block_table: Some(mtp_bt_ptr),
                q_out: self.scratch.q_out,
                gate_out: None,
                k_cache: self.kv_pool.k_cache_base,
                v_cache: self.kv_pool.v_cache_base,
                idx_k_tail: idx_tail,
                idx_pooled_k: idx_pooled,
                num_tokens: n_tok as u32,
                num_q_heads: 0,
                num_kv_heads: cfg.num_kv_heads as u32,
                head_dim: cfg.head_dim as u32,
                idx_dim: idx_d,
                rotary_dim: self.meta.rotary_dim as u32,
                mrope_sections: self.meta.mrope_sections,
                mrope_interleaved: self.meta.mrope_interleaved,
                page_size: self.kv_pool.page_tokens as u32,
                block_size: blk_sz,
                start_pos,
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
        Ok(())
    }

    fn apply_media_spans_to_embed_bf16(
        &mut self,
        media: &[EncodedMediaSpan],
        slice_offset: usize,
        slice_len: usize,
    ) -> Result<(), ModelError> {
        if media.is_empty() || slice_len == 0 {
            return Ok(());
        }
        let h = self.meta.model_config.hidden_size;
        let slice_end = slice_offset + slice_len;
        for span in media {
            let ov_start = span.token_start.max(slice_offset);
            let ov_end = span.token_end.min(slice_end);
            if ov_start < ov_end {
                let ov_toks = ov_end - ov_start;
                let src_off = (ov_start - span.token_start) * h;
                let dst_tok_off = (ov_start - slice_offset) * h;
                let elems = ov_toks * h;
                for (dst, &v) in self.host_x_bf16[..elems]
                    .iter_mut()
                    .zip(&span.media.embeddings_f32[src_off..src_off + elems])
                {
                    *dst = f32_to_bf16(v);
                }
                self.rt.copy_htod_slice_async(
                    self.scratch.embed_bf16 + (dst_tok_off * 2) as u64,
                    &self.host_x_bf16[..elems],
                    self.rt.compute_stream,
                )?;
            }
        }
        Ok(())
    }

    fn commit_mtp_after_trunk_chunk(
        &mut self,
        seq_slot: usize,
        chunk: &[u32],
        media: &[EncodedMediaSpan],
        chunk_offset: usize,
        chunk_pos3: Option<&[i32]>,
    ) -> Result<(), ModelError> {
        if self.mtp.is_none() || chunk.is_empty() {
            return Ok(());
        }
        let m = chunk.len();
        let hc_bytes = self.meta.hc_dim() * 4;
        let stream = self.rt.compute_stream;
        let had_pending = self.seq_slots[seq_slot].mtp_has_pending_r;

        if had_pending {
            let pend_ptr = self.seq_slots[seq_slot].mtp_pending_r.dev_ptr();
            self.rt
                .copy_dtod_async(self.scratch.mtp_h_in, pend_ptr, hc_bytes, stream)?;
            if m >= 2 {
                self.rt.copy_dtod_async(
                    self.scratch.mtp_h_in + hc_bytes as u64,
                    self.scratch.r_streams,
                    (m - 1) * hc_bytes,
                    stream,
                )?;
            }
            self.rt.copy_dtod_async(
                pend_ptr,
                self.scratch.r_streams + ((m - 1) * hc_bytes) as u64,
                hc_bytes,
                stream,
            )?;
            let start_pos = self.seq_slots[seq_slot].mtp_seq_len;
            let new_mtp_len = start_pos + m;
            let mtp_bt_ptr = self.ensure_mtp_kv_pages_for_chunk(seq_slot, new_mtp_len)?;
            self.rt
                .copy_htod_slice_async(self.scratch.token_ids, chunk, stream)?;
            self.launch_embed_lookup(stream, self.scratch.token_ids, self.scratch.embed_bf16, m)?;
            self.apply_media_spans_to_embed_bf16(media, chunk_offset, m)?;
            let (step_pos3, new_pending) = compute_mtp_trunk_chunk_pos3(
                true,
                self.seq_slots[seq_slot].pending_pos3,
                start_pos,
                m,
                self.seq_slots[seq_slot].rope_delta,
                chunk_pos3,
            );
            let mtp_pos3_ptr = if let Some(ref step_p3) = step_pos3 {
                self.rt
                    .copy_htod_slice_async(self.scratch.mrope_pos3, step_p3, stream)?;
                Some(self.scratch.mrope_pos3)
            } else {
                None
            };
            self.enqueue_mtp_kv_append_ops(
                stream,
                seq_slot,
                self.scratch.embed_bf16,
                self.scratch.mtp_h_in,
                mtp_bt_ptr,
                m,
                start_pos as u32,
                None,
                mtp_pos3_ptr,
            )?;
            self.seq_slots[seq_slot].pending_pos3 = new_pending;
            self.seq_slots[seq_slot].mtp_seq_len = new_mtp_len;
        } else {
            let pend_ptr = self.seq_slots[seq_slot].mtp_pending_r.dev_ptr();
            self.rt.copy_dtod_async(
                pend_ptr,
                self.scratch.r_streams + ((m - 1) * hc_bytes) as u64,
                hc_bytes,
                stream,
            )?;
            let (step_pos3, new_pending) = compute_mtp_trunk_chunk_pos3(
                false,
                self.seq_slots[seq_slot].pending_pos3,
                0,
                m,
                self.seq_slots[seq_slot].rope_delta,
                chunk_pos3,
            );
            self.seq_slots[seq_slot].mtp_has_pending_r = true;
            if m >= 2 {
                let n_tok = m - 1;
                let start_pos = self.seq_slots[seq_slot].mtp_seq_len;
                let new_mtp_len = start_pos + n_tok;
                let mtp_bt_ptr = self.ensure_mtp_kv_pages_for_chunk(seq_slot, new_mtp_len)?;
                self.rt
                    .copy_htod_slice_async(self.scratch.token_ids, &chunk[1..], stream)?;
                self.launch_embed_lookup(
                    stream,
                    self.scratch.token_ids,
                    self.scratch.embed_bf16,
                    n_tok,
                )?;
                self.apply_media_spans_to_embed_bf16(media, chunk_offset + 1, n_tok)?;
                let mtp_pos3_ptr = if let Some(ref step_p3) = step_pos3 {
                    self.rt
                        .copy_htod_slice_async(self.scratch.mrope_pos3, step_p3, stream)?;
                    Some(self.scratch.mrope_pos3)
                } else {
                    None
                };
                self.enqueue_mtp_kv_append_ops(
                    stream,
                    seq_slot,
                    self.scratch.embed_bf16,
                    self.scratch.r_streams,
                    mtp_bt_ptr,
                    n_tok,
                    start_pos as u32,
                    None,
                    mtp_pos3_ptr,
                )?;
                self.seq_slots[seq_slot].mtp_seq_len = new_mtp_len;
            }
            self.seq_slots[seq_slot].pending_pos3 = new_pending;
        }
        Ok(())
    }

    fn forward_tokens_inner(
        &mut self,
        seq_slot: usize,
        tokens: &[u32],
        want_logits: bool,
    ) -> Result<ForwardStepOutput, ModelError> {
        self.forward_tokens_with_media_inner(seq_slot, tokens, &[], want_logits)
    }

    fn forward_tokens_with_media_inner(
        &mut self,
        seq_slot: usize,
        tokens: &[u32],
        media: &[EncodedMediaSpan],
        want_logits: bool,
    ) -> Result<ForwardStepOutput, ModelError> {
        let (out, _) = self.forward_tokens_mode_with_media(
            seq_slot,
            tokens,
            media,
            if want_logits { 1 } else { 0 },
            true,
            true,
        )?;
        Ok(out)
    }

    fn forward_tokens_mode(
        &mut self,
        seq_slot: usize,
        tokens: &[u32],
        logits_mode: u8,
        commit_lfu: bool,
        commit_mtp: bool,
    ) -> Result<(ForwardStepOutput, Vec<Vec<usize>>), ModelError> {
        self.forward_tokens_mode_with_media(
            seq_slot,
            tokens,
            &[],
            logits_mode,
            commit_lfu,
            commit_mtp,
        )
    }

    fn forward_tokens_mode_with_media(
        &mut self,
        seq_slot: usize,
        tokens: &[u32],
        media: &[EncodedMediaSpan],
        logits_mode: u8,
        commit_lfu: bool,
        commit_mtp: bool,
    ) -> Result<(ForwardStepOutput, Vec<Vec<usize>>), ModelError> {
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

        let mut sorted_media_idx: Vec<usize> = (0..media.len()).collect();
        if !media.is_empty() {
            sorted_media_idx.sort_by_key(|&idx| media[idx].token_start);
            let mut prev_end = 0usize;
            for &idx in &sorted_media_idx {
                let span = &media[idx];
                if span.token_start >= span.token_end || span.token_end > tokens.len() {
                    return Err(ModelError::InvalidConfig(format!(
                        "invalid media span [{}..{}) for tokens len {}",
                        span.token_start,
                        span.token_end,
                        tokens.len()
                    )));
                }
                if span.token_start < prev_end {
                    return Err(ModelError::InvalidConfig(
                        "overlapping EncodedMediaSpan ranges in prefill".into(),
                    ));
                }
                let span_len = span.token_end - span.token_start;
                if span_len != span.media.token_count {
                    return Err(ModelError::ShapeMismatch(format!(
                        "media span [{}..{}) len {span_len} != media token_count {}",
                        span.token_start, span.token_end, span.media.token_count
                    )));
                }
                if span.media.hidden_size != h {
                    return Err(ModelError::ShapeMismatch(format!(
                        "media hidden_size {} != model hidden_size {h}",
                        span.media.hidden_size
                    )));
                }
                if span.media.embeddings_f32.len() != span_len * h {
                    return Err(ModelError::ShapeMismatch(format!(
                        "media embeddings len {} != expected {}",
                        span.media.embeddings_f32.len(),
                        span_len * h
                    )));
                }
                prev_end = span.token_end;
            }
        }

        let base_past = self.seq_slots[seq_slot].seq_len;
        let mut final_rope_delta = self.seq_slots[seq_slot].rope_delta;
        let use_mrope3 = self.meta.arch_kind == HybridArchKind::Qwen4Exp
            && (!media.is_empty() || final_rope_delta != 0);
        let all_pos3_flat = if use_mrope3 {
            let mut pos3 = Vec::with_capacity(tokens.len() * 3);
            let mut tok_cursor = 0usize;
            for &idx in &sorted_media_idx {
                let span = &media[idx];
                while tok_cursor < span.token_start {
                    let p = ((base_past + tok_cursor) as i32).saturating_add(final_rope_delta);
                    pos3.extend_from_slice(&[p, p, p]);
                    tok_cursor += 1;
                }
                let span_len = span.token_end - span.token_start;
                let (cols, _rows) = if let Some(ref mp) = span.media.mrope_positions {
                    let max_y = mp.iter().map(|p| p[1]).max().unwrap_or(0).max(0) as usize;
                    let max_x = mp.iter().map(|p| p[2]).max().unwrap_or(0).max(0) as usize;
                    let r = max_y + 1;
                    let c = max_x + 1;
                    if c * r == span_len {
                        (c, r)
                    } else {
                        (span_len, 1)
                    }
                } else {
                    (span_len, 1)
                };
                let base_p =
                    ((base_past + span.token_start) as i32).saturating_add(final_rope_delta);
                let mut max_axis = 1i32;
                for k in 0..span_len {
                    let rel = if let Some(ref mp) = span.media.mrope_positions
                        && let Some(&rp) = mp.get(k)
                    {
                        rp
                    } else {
                        [0, (k / cols) as i32, (k % cols) as i32]
                    };
                    max_axis = max_axis
                        .max(rel[0].saturating_add(1))
                        .max(rel[1].saturating_add(1))
                        .max(rel[2].saturating_add(1));
                    pos3.push(base_p.saturating_add(rel[0]));
                    pos3.push(base_p.saturating_add(rel[1]));
                    pos3.push(base_p.saturating_add(rel[2]));
                }
                final_rope_delta = final_rope_delta.saturating_add(max_axis - (span_len as i32));
                tok_cursor = span.token_end;
            }
            while tok_cursor < tokens.len() {
                let p = ((base_past + tok_cursor) as i32).saturating_add(final_rope_delta);
                pos3.extend_from_slice(&[p, p, p]);
                tok_cursor += 1;
            }
            Some(pos3)
        } else {
            None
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
            let chunk_mrope_ptr = if let Some(ref p3) = all_pos3_flat {
                self.rt.copy_htod_slice_async(
                    self.scratch.mrope_pos3,
                    &p3[offset * 3..(offset + m) * 3],
                    self.rt.compute_stream,
                )?;
                Some(self.scratch.mrope_pos3)
            } else {
                None
            };
            self.gather_ple_for_chunk(seq_slot, chunk)?;

            self.launch_embed_lookup(
                self.rt.compute_stream,
                self.scratch.token_ids,
                self.scratch.embed_bf16,
                m,
            )?;
            self.apply_media_spans_to_embed_bf16(media, offset, m)?;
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
                                mrope_pos3: chunk_mrope_ptr,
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
                                    mrope_pos3: chunk_mrope_ptr,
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
                            let attn_out_dt = if m > 8 { DType::Bf16 } else { DType::F32 };
                            self.sm89_moe.launch_qsa_full_attn_f32(
                                stream,
                                Sm89QsaFullAttnParams {
                                    q: self.scratch.q_out,
                                    gate: Some(self.scratch.gate_out),
                                    k_cache: self.kv_pool.k_cache_base,
                                    v_cache: self.kv_pool.v_cache_base,
                                    block_table: Some(bt_ptr),
                                    positions: None,
                                    out: self.scratch.attn_out,
                                    num_queries: m as u32,
                                    num_q_heads: cfg.num_q_heads as u32,
                                    num_kv_heads: cfg.num_kv_heads as u32,
                                    head_dim: cfg.head_dim as u32,
                                    page_size: self.kv_pool.page_tokens as u32,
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
                        let sw = sliding_window_u32(cfg.sliding_window);
                        if m <= 8 {
                            let splits = choose_sm89_decode_splits(
                                cfg.num_q_heads as u32,
                                new_len as u32,
                                m == 1,
                            );
                            self.sm89.launch_flash_attn_decode_splitk_bf16_window(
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
                                sw,
                            )?;
                        } else {
                            self.sm89.launch_flash_attn_prefill_bf16_window(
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
                                sw,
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

            if commit_lfu
                && self.num_moe_layers > 0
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

            if is_last_chunk && logits_mode != 3 {
                let (r_ptr, head_rows) = if logits_mode == 2 {
                    (self.scratch.r_streams, m)
                } else {
                    (
                        self.scratch.r_streams + (((m - 1) * hc * h) * 4) as u64,
                        1usize,
                    )
                };
                let (head_in_ptr, head_in_dt) = match self.final_norm {
                    FinalNormWeights::HcHead(hc_head) => {
                        self.sm89_moe.launch_hc_read_f32(
                            self.rt.compute_stream,
                            Sm89HcReadParams {
                                r_streams: r_ptr,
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
                                num_tokens: head_rows as u32,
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
                                x: r_ptr,
                                weight: norm_w,
                                out: self.scratch.norm_x_bf16,
                                rows: head_rows as u32,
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
                    head_rows,
                )?;
                self.rt.copy_dtoh_slice_async(
                    &mut self.host_logits[..head_rows * cfg.vocab_size],
                    self.scratch.logits_f32,
                    self.rt.compute_stream,
                )?;
            }

            if commit_mtp {
                let chunk_pos3_slice = all_pos3_flat
                    .as_ref()
                    .map(|p3| &p3[offset * 3..(offset + m) * 3]);
                self.commit_mtp_after_trunk_chunk(
                    seq_slot,
                    chunk,
                    media,
                    offset,
                    chunk_pos3_slice,
                )?;
            }
            self.rt.blocking_sync_compute()?;

            self.seq_slots[seq_slot].seq_len = new_len;
            offset += m;
            if is_last_chunk {
                if use_mrope3 {
                    self.seq_slots[seq_slot].rope_delta = final_rope_delta;
                }
                if commit_lfu {
                    self.sync_and_upload_expert_ptrs(false)?;
                }
                let (argmax_token, p_max, logits_f32) = match logits_mode {
                    0 => {
                        let (am, pm) =
                            compute_argmax_and_pmax(&self.host_logits[..cfg.vocab_size], &[]);
                        (am, pm, None)
                    }
                    1 => {
                        let sl = &self.host_logits[..cfg.vocab_size];
                        let (am, pm) = compute_argmax_and_pmax(sl, &[]);
                        (am, pm, Some(sl.to_vec()))
                    }
                    2 => {
                        let sl = &self.host_logits[(m - 1) * cfg.vocab_size..m * cfg.vocab_size];
                        let (am, pm) = compute_argmax_and_pmax(sl, &[]);
                        (am, pm, None)
                    }
                    _ => (0, 0.0, None),
                };
                return Ok((
                    ForwardStepOutput {
                        logits_f32,
                        argmax_token,
                        p_max,
                        expert_hits: total_hits,
                        expert_misses: total_misses,
                    },
                    layer_routed,
                ));
            }
        }

        unreachable!("tokens non-empty checked above")
    }

    fn record_deferred_lfu_promotions(
        &mut self,
        layer_routed: &[Vec<usize>],
        m: usize,
    ) -> Result<(), ModelError> {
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
                layer_routed,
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
        self.sync_and_upload_expert_ptrs(false)?;
        Ok(())
    }

    fn enqueue_graph_decode_one(
        &self,
        stream: CuStream,
        seq_slot: usize,
        bt_base_ptr: CuDevicePtr,
        has_mtp_prev: bool,
    ) -> Result<(), ModelError> {
        let cfg = &self.meta.model_config;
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
        let step_meta_ptr = self.scratch.step_meta;
        let pos_ptr = step_meta_ptr + 4;
        let pages_cap = self.scratch.max_pages_per_layer;

        if let Some(ref ple) = self.ple_state {
            let PleTableBacking::PinnedZeroCopy {
                dev_ptr,
                table_dtype,
                table_scale,
                ..
            } = ple.backing
            else {
                return Err(ModelError::InvalidConfig(
                    "CUDA Graph decode requires PinnedZeroCopy PLE table".into(),
                ));
            };
            let prev_dev = self.seq_slots[seq_slot].ple_prev_tokens_dev.dev_ptr();
            self.sm89_moe.launch_ple_ngram_gather_f32(
                stream,
                Sm89PleNgramGatherParams {
                    ple_table: dev_ptr,
                    token_ids: step_meta_ptr,
                    prev_tokens: Some(prev_dev),
                    multipliers: ple.mults_buf.dev_ptr(),
                    head_vocab_sizes: ple.vocab_sizes_buf.dev_ptr(),
                    head_offsets: ple.offsets_buf.dev_ptr(),
                    ple_emb_out: self.scratch.ple_emb,
                    token_offset: 0,
                    num_tokens: 1,
                    ple_num_heads: ple.meta.total_heads() as u32,
                    ple_head_dim: ple.meta.embedding_length_per_layer_input as u32,
                    eos_token_id: ple.meta.eos_token_id as i32,
                    table_dtype,
                    table_scale,
                    advance_prev: true,
                },
            )?;
        }

        self.launch_embed_lookup(stream, step_meta_ptr, self.scratch.embed_bf16, 1)?;
        self.sm89_moe.launch_hc_write_f32(
            stream,
            Sm89HcWriteParams {
                r_mixed: self.scratch.zeros_hc,
                inject_scale: None,
                block_out: self.scratch.embed_bf16,
                r_out: self.scratch.r_streams,
                num_tokens: 1,
                hidden_size: h as u32,
                hc_count: hc as u32,
                block_out_dtype: DType::Bf16,
            },
        )?;

        for lw in &self.layers {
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
                    1,
                )?;
                self.linear_proj(
                    stream,
                    self.scratch.ple_emb,
                    DType::F32,
                    ple_w.value,
                    self.scratch.ple_val_proj,
                    DType::F32,
                    1,
                )?;
                let hist_ptr = self.seq_slots[seq_slot].ple_hists[ple_w.ple_layer_slot].dev_ptr();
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
                        num_tokens: 1,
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
                        num_tokens: 1,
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
                        rows: 1,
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
                                1,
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
                            let z_base = self.scratch.gdn_qkvz + (conv_ch * 4) as u64;
                            self.linear_proj(
                                stream,
                                mixer_in_ptr,
                                mixer_in_dtype,
                                qkv,
                                self.scratch.gdn_qkvz,
                                DType::F32,
                                1,
                            )?;
                            self.linear_proj(
                                stream,
                                mixer_in_ptr,
                                mixer_in_dtype,
                                gate,
                                z_base,
                                DType::F32,
                                1,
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
                                1,
                            )?;
                            (
                                self.scratch.gdn_ba,
                                self.scratch.gdn_ba + (vh * 4) as u64,
                                2 * vh,
                                2 * vh,
                            )
                        }
                        GdnBaProj::Separate { beta, alpha } => {
                            let a_base = self.scratch.gdn_ba + (vh * 4) as u64;
                            self.linear_proj(
                                stream,
                                mixer_in_ptr,
                                mixer_in_dtype,
                                beta,
                                self.scratch.gdn_ba,
                                DType::F32,
                                1,
                            )?;
                            self.linear_proj(
                                stream,
                                mixer_in_ptr,
                                mixer_in_dtype,
                                alpha,
                                a_base,
                                DType::F32,
                                1,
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
                            num_tokens: 1,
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
                            num_tokens: 1,
                            channels: conv_ch as u32,
                            kernel_size: self.meta.gdn_conv_kernel as u32,
                            in_stride: qkv_stride as u32,
                            out_stride: conv_ch as u32,
                            in_dtype: DType::F32,
                            w_dtype: gdn.conv1d.dtype,
                            bias_dtype: DType::F32,
                        },
                    )?;
                    let s_state_ptr = self.seq_slots[seq_slot].gdn_s_states[gdn.gdn_slot].dev_ptr();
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
                            num_tokens: 1,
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
                        1,
                    )?;
                }
                LayerTokenMixer::Qsa(qsa) => {
                    let bt_ptr = bt_base_ptr + (qsa.attn_slot * pages_cap * 4) as u64;
                    self.linear_proj(
                        stream,
                        mixer_in_ptr,
                        mixer_in_dtype,
                        qsa.q_gate_proj,
                        self.scratch.q_or_qg,
                        DType::F32,
                        1,
                    )?;
                    self.linear_proj(
                        stream,
                        mixer_in_ptr,
                        mixer_in_dtype,
                        qsa.k_proj,
                        self.scratch.k_buf,
                        DType::F32,
                        1,
                    )?;
                    self.linear_proj(
                        stream,
                        mixer_in_ptr,
                        mixer_in_dtype,
                        qsa.v_proj,
                        self.scratch.v_buf,
                        DType::F32,
                        1,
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
                                1,
                            )?;
                            self.linear_proj(
                                stream,
                                mixer_in_ptr,
                                mixer_in_dtype,
                                ix.k_proj,
                                self.scratch.idx_k,
                                DType::F32,
                                1,
                            )?;
                            (
                                Some(self.scratch.idx_k),
                                Some(ix.k_norm.ptr),
                                Some(
                                    self.seq_slots[seq_slot].qsa_idx_tails[qsa.attn_slot].dev_ptr(),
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
                            positions: Some(pos_ptr),
                            mrope_pos3: None,
                            block_table: Some(bt_ptr),
                            q_out: self.scratch.q_out,
                            gate_out: Some(self.scratch.gate_out),
                            k_cache: self.kv_pool.k_cache_base,
                            v_cache: self.kv_pool.v_cache_base,
                            idx_k_tail: idx_tail,
                            idx_pooled_k: idx_pooled,
                            num_tokens: 1,
                            num_q_heads: cfg.num_q_heads as u32,
                            num_kv_heads: cfg.num_kv_heads as u32,
                            head_dim: cfg.head_dim as u32,
                            idx_dim: idx_d,
                            rotary_dim: self.meta.rotary_dim as u32,
                            mrope_sections: self.meta.mrope_sections,
                            mrope_interleaved: self.meta.mrope_interleaved,
                            page_size: self.kv_pool.page_tokens as u32,
                            block_size: blk_sz,
                            start_pos: 0,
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
                    if let Some(ix) = qsa.indexer {
                        let top_k_blocks = (self.meta.qsa_idx_top_k / ix.compress_ratio) as u32;
                        self.sm89_moe.launch_qsa_indexer_select_f32(
                            stream,
                            Sm89QsaIndexerSelectParams {
                                idx_q_in: self.scratch.idx_q,
                                idx_q_norm_w: Some(ix.q_norm.ptr),
                                idx_pooled_k: idx_pooled.expect("qsa idx_pooled allocated"),
                                positions: Some(pos_ptr),
                                mrope_pos3: None,
                                scores_scratch: self.scratch.idx_scores,
                                selected_blocks: self.scratch.idx_sel_blocks,
                                selected_counts: self.scratch.idx_sel_counts,
                                num_queries: 1,
                                idx_heads: self.meta.qsa_idx_heads as u32,
                                idx_dim: self.meta.qsa_idx_dim as u32,
                                rotary_dim: self.meta.rotary_dim as u32,
                                mrope_sections: self.meta.mrope_sections,
                                mrope_interleaved: self.meta.mrope_interleaved,
                                start_pos: 0,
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
                                positions: Some(pos_ptr),
                                out: self.scratch.attn_out,
                                num_queries: 1,
                                num_q_heads: cfg.num_q_heads as u32,
                                num_kv_heads: cfg.num_kv_heads as u32,
                                head_dim: cfg.head_dim as u32,
                                page_size: self.kv_pool.page_tokens as u32,
                                sel_block_size: ix.compress_ratio as u32,
                                max_sel: self.scratch.max_sel as u32,
                                start_pos: 0,
                                total_kv_len: 0,
                                q_dtype: DType::F32,
                                gate_dtype: DType::F32,
                                out_dtype: DType::F32,
                                kv_format: qsa_kv_fmt,
                                causal: true,
                                scale: attn_scale,
                            },
                        )?;
                    } else {
                        self.sm89_moe.launch_qsa_full_attn_f32(
                            stream,
                            Sm89QsaFullAttnParams {
                                q: self.scratch.q_out,
                                gate: Some(self.scratch.gate_out),
                                k_cache: self.kv_pool.k_cache_base,
                                v_cache: self.kv_pool.v_cache_base,
                                block_table: Some(bt_ptr),
                                positions: Some(pos_ptr),
                                out: self.scratch.attn_out,
                                num_queries: 1,
                                num_q_heads: cfg.num_q_heads as u32,
                                num_kv_heads: cfg.num_kv_heads as u32,
                                head_dim: cfg.head_dim as u32,
                                page_size: self.kv_pool.page_tokens as u32,
                                start_pos: 0,
                                total_kv_len: 0,
                                q_dtype: DType::F32,
                                gate_dtype: DType::F32,
                                out_dtype: DType::F32,
                                kv_format: qsa_kv_fmt,
                                causal: true,
                                scale: attn_scale,
                            },
                        )?;
                    }
                    self.linear_proj(
                        stream,
                        self.scratch.attn_out,
                        DType::F32,
                        qsa.o_proj,
                        self.scratch.block_out,
                        DType::F32,
                        1,
                    )?;
                }
                LayerTokenMixer::Gqa(gqa) => {
                    let bt_ptr = bt_base_ptr + (gqa.attn_slot * pages_cap * 4) as u64;
                    self.linear_proj(
                        stream,
                        mixer_in_ptr,
                        mixer_in_dtype,
                        gqa.q_proj,
                        self.scratch.q_out,
                        DType::Bf16,
                        1,
                    )?;
                    self.linear_proj(
                        stream,
                        mixer_in_ptr,
                        mixer_in_dtype,
                        gqa.k_proj,
                        self.scratch.k_buf,
                        DType::Bf16,
                        1,
                    )?;
                    self.linear_proj(
                        stream,
                        mixer_in_ptr,
                        mixer_in_dtype,
                        gqa.v_proj,
                        self.scratch.v_buf,
                        DType::Bf16,
                        1,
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
                            step_meta: Some(step_meta_ptr),
                            num_tokens: 1,
                            num_q_heads: cfg.num_q_heads as u32,
                            num_kv_heads: cfg.num_kv_heads as u32,
                            head_dim: cfg.head_dim as u32,
                            rotary_dim: self.meta.rotary_dim as u32,
                            page_size: self.kv_pool.page_tokens as u32,
                            start_pos: 0,
                            norm_w_is_bf16: true,
                            interleaved: self.meta.rope_interleaved,
                            eps,
                            rope_theta,
                            k_scale: 1.0,
                            v_scale: 1.0,
                        },
                    )?;
                    let sw = sliding_window_u32(cfg.sliding_window);
                    let splits = choose_sm89_decode_splits(cfg.num_q_heads as u32, 0, true);
                    self.sm89.launch_flash_attn_decode_splitk_bf16_window(
                        stream,
                        Sm89FlashAttnSplitKParams {
                            q: self.scratch.q_out,
                            k_cache: self.kv_pool.k_cache_base,
                            v_cache: self.kv_pool.v_cache_base,
                            block_table: Some(bt_ptr),
                            step_meta: Some(step_meta_ptr),
                            partial_ml: (splits > 1).then_some(self.scratch.splitk_ml),
                            partial_o: (splits > 1).then_some(self.scratch.splitk_o),
                            out: self.scratch.attn_out,
                            q_len: 1,
                            past_len: 0,
                            total_kv_len: 0,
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
                        sw,
                    )?;
                    self.linear_proj(
                        stream,
                        self.scratch.attn_out,
                        DType::Bf16,
                        gqa.o_proj,
                        self.scratch.block_out,
                        DType::F32,
                        1,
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
                    num_tokens: 1,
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
                        num_tokens: 1,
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
                        rows: 1,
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
                        1,
                    )?;
                    self.linear_proj(
                        stream,
                        self.scratch.shexp_gate_buf,
                        DType::Bf16,
                        down,
                        self.scratch.block_out,
                        DType::F32,
                        1,
                    )?;
                    self.scratch.block_out
                }
                LayerFfnWeights::Moe(ref moe) => {
                    self.enqueue_moe_layer_all_resident(stream, moe, ffn_in_ptr, ffn_in_dtype, 1)?
                }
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
                    num_tokens: 1,
                    hidden_size: h as u32,
                    hc_count: hc as u32,
                    block_out_dtype: DType::F32,
                },
            )?;
        }

        let (head_in_ptr, head_in_dt) = match self.final_norm {
            FinalNormWeights::HcHead(hc_head) => {
                self.sm89_moe.launch_hc_read_f32(
                    stream,
                    Sm89HcReadParams {
                        r_streams: self.scratch.r_streams,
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
                    stream,
                    Sm89RmsNormParams {
                        x: self.scratch.r_streams,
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
            stream,
            head_in_ptr,
            head_in_dt,
            self.lm_head,
            self.scratch.logits_f32,
            DType::F32,
            1,
        )?;
        self.sm89.launch_argmax_pmax_f32(
            stream,
            self.scratch.logits_f32,
            self.scratch.argmax_token,
            self.scratch.argmax_pmax,
            cfg.vocab_size as u32,
        )?;

        if self.mtp.is_some() {
            let pend_ptr = self.seq_slots[seq_slot].mtp_pending_r.dev_ptr();
            if has_mtp_prev {
                let mtp_attn_slot = self.meta.num_attn_layers();
                let mtp_bt_ptr = bt_base_ptr + (mtp_attn_slot * pages_cap * 4) as u64;
                self.enqueue_mtp_kv_append_ops(
                    stream,
                    seq_slot,
                    self.scratch.embed_bf16,
                    pend_ptr,
                    mtp_bt_ptr,
                    1,
                    0,
                    Some(step_meta_ptr + 16),
                    None,
                )?;
            }
            self.rt.copy_dtod_async(
                pend_ptr,
                self.scratch.r_streams,
                self.meta.hc_dim() * 4,
                stream,
            )?;
        }

        Ok(())
    }

    fn step_decode_one_graph(
        &mut self,
        seq_slot: usize,
        token: u32,
        want_logits: bool,
    ) -> Result<ForwardStepOutput, ModelError> {
        let cur_past = self.seq_slots[seq_slot].seq_len;
        let new_len = cur_past + 1;
        let max_ctx = self.meta.model_config.max_context_len;
        if new_len > max_ctx {
            return Err(ModelError::InvalidConfig(format!(
                "sequence length {new_len} exceeds max_context_len {max_ctx}"
            )));
        }

        let n_attn = self.meta.num_attn_layers();
        let pages_cap = self.scratch.max_pages_per_layer;
        let needed_pages = if n_attn > 0 {
            new_len.div_ceil(self.kv_pool.page_tokens)
        } else {
            0
        };
        if needed_pages > pages_cap {
            return Err(ModelError::InvalidConfig(format!(
                "KV pages {needed_pages} exceeds capacity {pages_cap}"
            )));
        }

        let has_mtp_prev = self.mtp.is_some() && cur_past >= 1;
        let needed_mtp_pages = if has_mtp_prev {
            cur_past.div_ceil(self.kv_pool.page_tokens)
        } else {
            0
        };
        if needed_mtp_pages > pages_cap {
            return Err(ModelError::InvalidConfig(format!(
                "MTP KV pages {needed_mtp_pages} exceeds capacity {pages_cap}"
            )));
        }

        let mut pages_grew = false;
        for a_idx in 0..n_attn {
            while self.seq_slots[seq_slot].attn_pages[a_idx].len() < needed_pages {
                if !self.seq_slots[seq_slot].gpu_bt_pages[a_idx].is_empty() {
                    pages_grew = true;
                }
                let p = self.kv_pool.alloc_page(&self.rt)?;
                self.seq_slots[seq_slot].attn_pages[a_idx].push(p);
            }
        }
        if has_mtp_prev {
            while self.seq_slots[seq_slot].mtp_pages.len() < needed_mtp_pages {
                if !self.seq_slots[seq_slot].mtp_gpu_bt_pages.is_empty() {
                    pages_grew = true;
                }
                let p = self.kv_pool.alloc_page(&self.rt)?;
                self.seq_slots[seq_slot].mtp_pages.push(p);
            }
        }
        if pages_grew {
            self.invalidate_slot_graphs(seq_slot);
        }

        let trunk_bt_synced = (0..n_attn).all(|a_idx| {
            let prev = &self.seq_slots[seq_slot].gpu_bt_pages[a_idx];
            prev.len() == needed_pages
                && prev.as_slice() == &self.seq_slots[seq_slot].attn_pages[a_idx][..needed_pages]
        });
        let mtp_bt_synced = !has_mtp_prev
            || (self.seq_slots[seq_slot].mtp_gpu_bt_pages.len() == needed_mtp_pages
                && self.seq_slots[seq_slot].mtp_gpu_bt_pages.as_slice()
                    == &self.seq_slots[seq_slot].mtp_pages[..needed_mtp_pages]);

        let bt_base = self.slot_bt_base(seq_slot);
        let step_meta_ptr = self.scratch.step_meta;
        {
            let staging = self.step_staging.write_mut()?;
            staging[0] = token;
            staging[1] = cur_past as u32;
            staging[2] = new_len as u32;
            staging[3] = needed_pages as u32;
            staging[4] = cur_past.saturating_sub(1) as u32;
            let mut cursor = 8usize;
            if !trunk_bt_synced && needed_pages > 0 {
                for attn_pages in self.seq_slots[seq_slot].attn_pages.iter().take(n_attn) {
                    let pages = &attn_pages[..needed_pages];
                    staging[cursor..cursor + needed_pages].copy_from_slice(pages);
                    cursor += needed_pages;
                }
            }
            if !mtp_bt_synced && needed_mtp_pages > 0 {
                let pages = &self.seq_slots[seq_slot].mtp_pages[..needed_mtp_pages];
                staging[cursor..cursor + needed_mtp_pages].copy_from_slice(pages);
            }
        }
        self.step_staging
            .copy_htod_range_async(step_meta_ptr, 0, 5, self.rt.compute_stream)?;
        let mut cursor = 8usize;
        if !trunk_bt_synced && needed_pages > 0 {
            for a_idx in 0..n_attn {
                let dst_ptr = bt_base + (a_idx * pages_cap * 4) as u64;
                self.step_staging.copy_htod_range_async(
                    dst_ptr,
                    cursor,
                    needed_pages,
                    self.rt.compute_stream,
                )?;
                cursor += needed_pages;
                let slot = &mut self.seq_slots[seq_slot];
                slot.gpu_bt_pages[a_idx].clear();
                slot.gpu_bt_pages[a_idx].extend_from_slice(&slot.attn_pages[a_idx][..needed_pages]);
            }
        }
        if !mtp_bt_synced && needed_mtp_pages > 0 {
            let dst_ptr = bt_base + (n_attn * pages_cap * 4) as u64;
            self.step_staging.copy_htod_range_async(
                dst_ptr,
                cursor,
                needed_mtp_pages,
                self.rt.compute_stream,
            )?;
            let slot = &mut self.seq_slots[seq_slot];
            slot.mtp_gpu_bt_pages.clear();
            slot.mtp_gpu_bt_pages
                .extend_from_slice(&slot.mtp_pages[..needed_mtp_pages]);
        }

        let key = (seq_slot, has_mtp_prev);
        if !self.decode_graphs.contains(&key) {
            let rt = Arc::clone(&self.rt);
            let captured = CapturedGraph::capture(
                &rt,
                rt.compute_stream,
                CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                |cap_stream| {
                    self.enqueue_graph_decode_one(cap_stream, seq_slot, bt_base, has_mtp_prev)
                        .map_err(|e| match e {
                            ModelError::Cuda(ce) => ce,
                            other => CudaError::InvalidArg(other.to_string()),
                        })
                },
            )?;
            let graph = self.decode_graphs.get_or_capture(key, || {
                let mut seg = SegmentedCudaGraph::new();
                seg.push_segment(captured);
                Ok(seg)
            })?;
            graph.launch_all(self.rt.compute_stream)?;
            self.decode_graph_launches = self.decode_graph_launches.saturating_add(1);
        } else if let Some(graph) = self.decode_graphs.get(&key) {
            graph.launch_all(self.rt.compute_stream)?;
            self.decode_graph_launches = self.decode_graph_launches.saturating_add(1);
        }

        let vocab_size = self.meta.model_config.vocab_size;
        let (argmax_token, p_max, logits_f32) = if want_logits {
            self.readback.read_argmax_and_pmax_from_logits(
                self.scratch.logits_f32,
                vocab_size,
                &[],
                true,
                self.rt.compute_stream,
            )?
        } else {
            self.readback.enqueue_tokens_dtoh(
                self.scratch.argmax_token,
                1,
                self.rt.compute_stream,
            )?;
            self.readback.enqueue_scalars_dtoh(
                self.scratch.argmax_pmax,
                1,
                self.rt.compute_stream,
            )?;
            let tok = self.readback.read_tokens(1)?[0];
            let pm = self.readback.read_scalars(1)?[0];
            (tok, pm, None)
        };

        if self.ple_state.is_some() {
            let prev_host = &mut self.seq_slots[seq_slot].ple_prev_tokens_host;
            if prev_host.len() >= 2 {
                prev_host[0] = prev_host[1];
                prev_host[1] = token as i32;
            }
        }
        if self.mtp.is_some() {
            if has_mtp_prev {
                self.seq_slots[seq_slot].mtp_seq_len = cur_past;
            } else {
                self.seq_slots[seq_slot].mtp_has_pending_r = true;
            }
            let p = (cur_past as i32)
                .saturating_add(self.seq_slots[seq_slot].rope_delta)
                .max(0);
            self.seq_slots[seq_slot].pending_pos3 = [p, p, p];
        }
        self.seq_slots[seq_slot].seq_len = new_len;
        let step_hits = self.trunk_moe_hit_per_token();
        self.all_res_expert_hits = self.all_res_expert_hits.saturating_add(step_hits);

        Ok(ForwardStepOutput {
            logits_f32,
            argmax_token,
            p_max,
            expert_hits: step_hits,
            expert_misses: 0,
        })
    }

    fn take_verify_snapshot(&mut self, seq_slot: usize) -> Result<(), ModelError> {
        if self.seq_slots[seq_slot].verify_snap.is_none() {
            let snap = HybridVerifySnapshot::alloc_matching(&self.rt, &self.seq_slots[seq_slot])?;
            self.seq_slots[seq_slot].verify_snap = Some(snap);
        }
        let slot = &mut self.seq_slots[seq_slot];
        let snap = slot.verify_snap.as_mut().expect("allocated above");
        let stream = self.rt.compute_stream;
        for (dst, src) in snap.gdn_conv_states.iter().zip(slot.gdn_conv_states.iter()) {
            if !src.is_empty() {
                self.rt
                    .copy_dtod_async(dst.dev_ptr(), src.dev_ptr(), src.len(), stream)?;
            }
        }
        for (dst, src) in snap.gdn_s_states.iter().zip(slot.gdn_s_states.iter()) {
            if !src.is_empty() {
                self.rt
                    .copy_dtod_async(dst.dev_ptr(), src.dev_ptr(), src.len(), stream)?;
            }
        }
        for (dst, src) in snap.qsa_idx_tails.iter().zip(slot.qsa_idx_tails.iter()) {
            if !src.is_empty() {
                self.rt
                    .copy_dtod_async(dst.dev_ptr(), src.dev_ptr(), src.len(), stream)?;
            }
        }
        for (dst, src) in snap.ple_hists.iter().zip(slot.ple_hists.iter()) {
            if !src.is_empty() {
                self.rt
                    .copy_dtod_async(dst.dev_ptr(), src.dev_ptr(), src.len(), stream)?;
            }
        }
        if !slot.ple_prev_tokens_dev.is_empty() {
            self.rt.copy_dtod_async(
                snap.ple_prev_tokens_dev.dev_ptr(),
                slot.ple_prev_tokens_dev.dev_ptr(),
                slot.ple_prev_tokens_dev.len(),
                stream,
            )?;
        }
        if !slot.mtp_pending_r.is_empty() {
            self.rt.copy_dtod_async(
                snap.mtp_pending_r.dev_ptr(),
                slot.mtp_pending_r.dev_ptr(),
                slot.mtp_pending_r.len(),
                stream,
            )?;
        }
        if !slot.mtp_idx_tail.is_empty() {
            self.rt.copy_dtod_async(
                slot.mtp_idx_tail_snap.dev_ptr(),
                slot.mtp_idx_tail.dev_ptr(),
                slot.mtp_idx_tail.len(),
                stream,
            )?;
        }
        snap.ple_prev_tokens_host.clear();
        snap.ple_prev_tokens_host
            .extend_from_slice(&slot.ple_prev_tokens_host);
        snap.pending_pos3 = slot.pending_pos3;
        snap.mtp_seq_len = slot.mtp_seq_len;
        snap.mtp_has_pending_r = slot.mtp_has_pending_r;
        snap.mtp_pages_len = slot.mtp_pages.len();
        Ok(())
    }

    fn restore_verify_snapshot(
        &mut self,
        seq_slot: usize,
        pos0: usize,
        target_keep_len: usize,
    ) -> Result<(), ModelError> {
        let keep_pages = target_keep_len.div_ceil(self.kv_pool.page_tokens);
        let mut trimmed_any = false;
        for pages in &mut self.seq_slots[seq_slot].attn_pages {
            while pages.len() > keep_pages {
                if let Some(p) = pages.pop() {
                    self.kv_pool.free_page(p);
                    trimmed_any = true;
                }
            }
        }
        let restore_mtp = target_keep_len == pos0;
        if restore_mtp {
            let keep_mtp_pages = self.seq_slots[seq_slot]
                .verify_snap
                .as_ref()
                .ok_or_else(|| ModelError::InvalidConfig("missing verify snapshot".into()))?
                .mtp_pages_len;
            while self.seq_slots[seq_slot].mtp_pages.len() > keep_mtp_pages {
                if let Some(p) = self.seq_slots[seq_slot].mtp_pages.pop() {
                    self.kv_pool.free_page(p);
                    trimmed_any = true;
                }
            }
        }
        if trimmed_any {
            self.invalidate_slot_graphs(seq_slot);
        }
        let slot = &mut self.seq_slots[seq_slot];
        let snap = slot
            .verify_snap
            .as_ref()
            .ok_or_else(|| ModelError::InvalidConfig("missing verify snapshot".into()))?;
        let stream = self.rt.compute_stream;
        for (dst, src) in slot.gdn_conv_states.iter().zip(snap.gdn_conv_states.iter()) {
            if !dst.is_empty() {
                self.rt
                    .copy_dtod_async(dst.dev_ptr(), src.dev_ptr(), dst.len(), stream)?;
            }
        }
        for (dst, src) in slot.gdn_s_states.iter().zip(snap.gdn_s_states.iter()) {
            if !dst.is_empty() {
                self.rt
                    .copy_dtod_async(dst.dev_ptr(), src.dev_ptr(), dst.len(), stream)?;
            }
        }
        for (dst, src) in slot.qsa_idx_tails.iter().zip(snap.qsa_idx_tails.iter()) {
            if !dst.is_empty() {
                self.rt
                    .copy_dtod_async(dst.dev_ptr(), src.dev_ptr(), dst.len(), stream)?;
            }
        }
        for (dst, src) in slot.ple_hists.iter().zip(snap.ple_hists.iter()) {
            if !dst.is_empty() {
                self.rt
                    .copy_dtod_async(dst.dev_ptr(), src.dev_ptr(), dst.len(), stream)?;
            }
        }
        if !slot.ple_prev_tokens_dev.is_empty() {
            self.rt.copy_dtod_async(
                slot.ple_prev_tokens_dev.dev_ptr(),
                snap.ple_prev_tokens_dev.dev_ptr(),
                slot.ple_prev_tokens_dev.len(),
                stream,
            )?;
        }
        if restore_mtp {
            if !slot.mtp_pending_r.is_empty() {
                self.rt.copy_dtod_async(
                    slot.mtp_pending_r.dev_ptr(),
                    snap.mtp_pending_r.dev_ptr(),
                    slot.mtp_pending_r.len(),
                    stream,
                )?;
            }
            if !slot.mtp_idx_tail.is_empty() {
                self.rt.copy_dtod_async(
                    slot.mtp_idx_tail.dev_ptr(),
                    slot.mtp_idx_tail_snap.dev_ptr(),
                    slot.mtp_idx_tail.len(),
                    stream,
                )?;
            }
            slot.mtp_seq_len = snap.mtp_seq_len;
            slot.mtp_has_pending_r = snap.mtp_has_pending_r;
        }
        slot.ple_prev_tokens_host.clear();
        slot.ple_prev_tokens_host
            .extend_from_slice(&snap.ple_prev_tokens_host);
        slot.pending_pos3 = snap.pending_pos3;
        slot.seq_len = pos0;
        Ok(())
    }

    fn run_mtp_draft_chain(
        &mut self,
        seq_slot: usize,
        last_token: u32,
        depth: usize,
    ) -> Result<(Vec<u32>, Vec<f32>), ModelError> {
        let mtp = self
            .mtp
            .ok_or_else(|| ModelError::InvalidConfig("model has no nextn MTP head".into()))?;
        if depth == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        if self.seq_slots[seq_slot].seq_len == 0 || !self.seq_slots[seq_slot].mtp_has_pending_r {
            return Err(ModelError::InvalidConfig(
                "draft_proposal requires a non-empty prefilled sequence".into(),
            ));
        }
        let LayerTokenMixer::Qsa(qsa) = mtp.layer.mixer else {
            return Err(ModelError::InvalidConfig(
                "MTP layer requires Qsa mixer".into(),
            ));
        };
        let hc_a = mtp
            .layer
            .hc_attn
            .ok_or_else(|| ModelError::InvalidConfig("MTP missing hc_attn".into()))?;
        let hc_f = mtp
            .layer
            .hc_ffn
            .ok_or_else(|| ModelError::InvalidConfig("MTP missing hc_ffn".into()))?;
        self.rt.bind_current_thread()?;
        self.sync_and_upload_expert_ptrs(true)?;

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

        let base_mtp_len = self.seq_slots[seq_slot].mtp_seq_len;
        let base_mtp_pages = self.seq_slots[seq_slot].mtp_pages.len();
        let tail_len = self.seq_slots[seq_slot].mtp_idx_tail.len();
        if tail_len > 0 {
            self.rt.copy_dtod_async(
                self.seq_slots[seq_slot].mtp_idx_tail_snap.dev_ptr(),
                self.seq_slots[seq_slot].mtp_idx_tail.dev_ptr(),
                tail_len,
                self.rt.compute_stream,
            )?;
        }

        let mtp_bt_ptr = self.ensure_mtp_kv_pages_for_chunk(seq_slot, base_mtp_len + depth)?;
        let mut draft_tokens = Vec::with_capacity(depth);
        let mut draft_probs = Vec::with_capacity(depth);
        let mut dummy_routed: Vec<Vec<usize>> =
            (0..self.num_moe_layers).map(|_| Vec::new()).collect();
        let mut dummy_hits = 0u64;
        let mut dummy_misses = 0u64;

        let draft_res: Result<(), ModelError> = (|| {
            let mut cur_tok = last_token;
            for step in 0..depth {
                let stream = self.rt.compute_stream;
                let mtp_pos = base_mtp_len + step;
                let h_in_ptr = if step == 0 {
                    self.seq_slots[seq_slot].mtp_pending_r.dev_ptr()
                } else {
                    self.scratch.mtp_r_streams
                };

                self.rt
                    .copy_htod_slice_async(self.scratch.token_ids, &[cur_tok], stream)?;
                self.launch_embed_lookup(
                    stream,
                    self.scratch.token_ids,
                    self.scratch.embed_bf16,
                    1,
                )?;
                self.sm89_moe.launch_nextn_eh_concat_f32(
                    stream,
                    Sm89NextnEhConcatParams {
                        e_in: self.scratch.embed_bf16,
                        enorm_w: mtp.enorm.ptr,
                        h_in: h_in_ptr,
                        hnorm_w: mtp.hnorm.ptr,
                        eh_out: self.scratch.mtp_eh_concat,
                        num_tokens: 1,
                        hidden_size: h as u32,
                        hc_count: hc as u32,
                        e_dtype: DType::Bf16,
                        enorm_w_dtype: mtp.enorm.dtype,
                        hnorm_w_dtype: mtp.hnorm.dtype,
                        out_dtype: DType::F32,
                        eps,
                    },
                )?;
                self.linear_proj(
                    stream,
                    self.scratch.mtp_eh_concat,
                    DType::F32,
                    mtp.eh_proj,
                    self.scratch.mtp_r_streams,
                    DType::F32,
                    hc,
                )?;

                self.sm89_moe.launch_hc_read_f32(
                    stream,
                    Sm89HcReadParams {
                        r_streams: self.scratch.mtp_r_streams,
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
                        num_tokens: 1,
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

                self.linear_proj(
                    stream,
                    self.scratch.x_in_f32,
                    DType::F32,
                    qsa.q_gate_proj,
                    self.scratch.q_or_qg,
                    DType::F32,
                    1,
                )?;
                self.linear_proj(
                    stream,
                    self.scratch.x_in_f32,
                    DType::F32,
                    qsa.k_proj,
                    self.scratch.k_buf,
                    DType::F32,
                    1,
                )?;
                self.linear_proj(
                    stream,
                    self.scratch.x_in_f32,
                    DType::F32,
                    qsa.v_proj,
                    self.scratch.v_buf,
                    DType::F32,
                    1,
                )?;

                let (idx_k_in, idx_k_norm, idx_tail, idx_pooled, blk_sz, idx_d) =
                    if let Some(ix) = qsa.indexer {
                        self.linear_proj(
                            stream,
                            self.scratch.x_in_f32,
                            DType::F32,
                            ix.q_proj,
                            self.scratch.idx_q,
                            DType::F32,
                            1,
                        )?;
                        self.linear_proj(
                            stream,
                            self.scratch.x_in_f32,
                            DType::F32,
                            ix.k_proj,
                            self.scratch.idx_k,
                            DType::F32,
                            1,
                        )?;
                        (
                            Some(self.scratch.idx_k),
                            Some(ix.k_norm.ptr),
                            Some(self.seq_slots[seq_slot].mtp_idx_tail.dev_ptr()),
                            Some(self.seq_slots[seq_slot].mtp_idx_pooled.dev_ptr()),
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
                let draft_pos3 = compute_mtp_draft_step_pos3(
                    step,
                    mtp_pos,
                    self.seq_slots[seq_slot].pending_pos3,
                    self.seq_slots[seq_slot].rope_delta,
                );
                let default_pos = mtp_pos as i32;
                let draft_mrope_ptr = if draft_pos3 != [default_pos, default_pos, default_pos]
                    || self.seq_slots[seq_slot].rope_delta != 0
                {
                    self.rt
                        .copy_htod_slice_async(self.scratch.mrope_pos3, &draft_pos3, stream)?;
                    Some(self.scratch.mrope_pos3)
                } else {
                    None
                };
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
                        mrope_pos3: draft_mrope_ptr,
                        block_table: Some(mtp_bt_ptr),
                        q_out: self.scratch.q_out,
                        gate_out: Some(self.scratch.gate_out),
                        k_cache: self.kv_pool.k_cache_base,
                        v_cache: self.kv_pool.v_cache_base,
                        idx_k_tail: idx_tail,
                        idx_pooled_k: idx_pooled,
                        num_tokens: 1,
                        num_q_heads: cfg.num_q_heads as u32,
                        num_kv_heads: cfg.num_kv_heads as u32,
                        head_dim: cfg.head_dim as u32,
                        idx_dim: idx_d,
                        rotary_dim: self.meta.rotary_dim as u32,
                        mrope_sections: self.meta.mrope_sections,
                        mrope_interleaved: self.meta.mrope_interleaved,
                        page_size: self.kv_pool.page_tokens as u32,
                        block_size: blk_sz,
                        start_pos: mtp_pos as u32,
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

                if let Some(ix) = qsa.indexer {
                    let top_k_blocks = (self.meta.qsa_idx_top_k / ix.compress_ratio) as u32;
                    self.sm89_moe.launch_qsa_indexer_select_f32(
                        stream,
                        Sm89QsaIndexerSelectParams {
                            idx_q_in: self.scratch.idx_q,
                            idx_q_norm_w: Some(ix.q_norm.ptr),
                            idx_pooled_k: idx_pooled.expect("mtp idx_pooled allocated"),
                            positions: None,
                            mrope_pos3: draft_mrope_ptr,
                            scores_scratch: self.scratch.idx_scores,
                            selected_blocks: self.scratch.idx_sel_blocks,
                            selected_counts: self.scratch.idx_sel_counts,
                            num_queries: 1,
                            idx_heads: self.meta.qsa_idx_heads as u32,
                            idx_dim: self.meta.qsa_idx_dim as u32,
                            rotary_dim: self.meta.rotary_dim as u32,
                            mrope_sections: self.meta.mrope_sections,
                            mrope_interleaved: self.meta.mrope_interleaved,
                            start_pos: mtp_pos as u32,
                            block_size: ix.compress_ratio as u32,
                            top_k_budget: top_k_blocks,
                            max_sel: self.scratch.max_sel as u32,
                            idx_q_stride: (self.meta.qsa_idx_heads * self.meta.qsa_idx_dim) as u32,
                            max_blocks_stride: self.scratch.max_idx_blocks_stride as u32,
                            emit_token_indices: false,
                            idx_q_dtype: DType::F32,
                            norm_w_dtype: ix.q_norm.dtype,
                            eps,
                            rope_theta,
                        },
                    )?;
                    self.sm89_moe.launch_qsa_indexed_attn_f32(
                        stream,
                        Sm89QsaIndexedAttnParams {
                            q: self.scratch.q_out,
                            gate: Some(self.scratch.gate_out),
                            k_cache: self.kv_pool.k_cache_base,
                            v_cache: self.kv_pool.v_cache_base,
                            block_table: Some(mtp_bt_ptr),
                            selected_blocks: self.scratch.idx_sel_blocks,
                            selected_counts: self.scratch.idx_sel_counts,
                            positions: None,
                            out: self.scratch.attn_out,
                            num_queries: 1,
                            num_q_heads: cfg.num_q_heads as u32,
                            num_kv_heads: cfg.num_kv_heads as u32,
                            head_dim: cfg.head_dim as u32,
                            page_size: self.kv_pool.page_tokens as u32,
                            sel_block_size: ix.compress_ratio as u32,
                            max_sel: self.scratch.max_sel as u32,
                            start_pos: mtp_pos as u32,
                            total_kv_len: (mtp_pos + 1) as u32,
                            q_dtype: DType::F32,
                            gate_dtype: DType::F32,
                            out_dtype: DType::F32,
                            kv_format: qsa_kv_fmt,
                            causal: true,
                            scale: attn_scale,
                        },
                    )?;
                } else {
                    self.sm89_moe.launch_qsa_full_attn_f32(
                        stream,
                        Sm89QsaFullAttnParams {
                            q: self.scratch.q_out,
                            gate: Some(self.scratch.gate_out),
                            k_cache: self.kv_pool.k_cache_base,
                            v_cache: self.kv_pool.v_cache_base,
                            block_table: Some(mtp_bt_ptr),
                            positions: None,
                            out: self.scratch.attn_out,
                            num_queries: 1,
                            num_q_heads: cfg.num_q_heads as u32,
                            num_kv_heads: cfg.num_kv_heads as u32,
                            head_dim: cfg.head_dim as u32,
                            page_size: self.kv_pool.page_tokens as u32,
                            start_pos: mtp_pos as u32,
                            total_kv_len: (mtp_pos + 1) as u32,
                            q_dtype: DType::F32,
                            gate_dtype: DType::F32,
                            out_dtype: DType::F32,
                            kv_format: qsa_kv_fmt,
                            causal: true,
                            scale: attn_scale,
                        },
                    )?;
                }

                self.linear_proj(
                    stream,
                    self.scratch.attn_out,
                    DType::F32,
                    qsa.o_proj,
                    self.scratch.block_out,
                    DType::F32,
                    1,
                )?;
                self.sm89_moe.launch_hc_write_f32(
                    stream,
                    Sm89HcWriteParams {
                        r_mixed: self.scratch.mtp_r_streams,
                        inject_scale: Some(self.scratch.inject_scale),
                        block_out: self.scratch.block_out,
                        r_out: self.scratch.mtp_r_streams,
                        num_tokens: 1,
                        hidden_size: h as u32,
                        hc_count: hc as u32,
                        block_out_dtype: DType::F32,
                    },
                )?;

                self.sm89_moe.launch_hc_read_f32(
                    stream,
                    Sm89HcReadParams {
                        r_streams: self.scratch.mtp_r_streams,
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
                        num_tokens: 1,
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

                for v in &mut dummy_routed {
                    v.clear();
                }
                let ffn_out_ptr = match mtp.layer.ffn {
                    LayerFfnWeights::Dense { gate, up, down } => {
                        self.launch_gate_up_swiglu_dense(
                            stream,
                            self.scratch.x_in_f32,
                            DType::F32,
                            gate,
                            up,
                            self.scratch.shexp_gate_buf,
                            1,
                        )?;
                        self.linear_proj(
                            stream,
                            self.scratch.shexp_gate_buf,
                            DType::Bf16,
                            down,
                            self.scratch.block_out,
                            DType::F32,
                            1,
                        )?;
                        self.scratch.block_out
                    }
                    LayerFfnWeights::Moe(ref moe) => self.run_moe_layer(
                        moe,
                        self.scratch.x_in_f32,
                        DType::F32,
                        1,
                        &mut dummy_routed,
                        &mut dummy_hits,
                        &mut dummy_misses,
                    )?,
                };

                self.sm89_moe.launch_hc_write_f32(
                    stream,
                    Sm89HcWriteParams {
                        r_mixed: self.scratch.mtp_r_streams,
                        inject_scale: Some(self.scratch.inject_scale),
                        block_out: ffn_out_ptr,
                        r_out: self.scratch.mtp_r_streams,
                        num_tokens: 1,
                        hidden_size: h as u32,
                        hc_count: hc as u32,
                        block_out_dtype: DType::F32,
                    },
                )?;

                self.sm89_moe.launch_hc_read_f32(
                    stream,
                    Sm89HcReadParams {
                        r_streams: self.scratch.mtp_r_streams,
                        norm_w: mtp.hc_head.norm.ptr,
                        down_w: Some(mtp.hc_head.down.ptr),
                        down_scales: None,
                        up_w: Some(mtp.hc_head.up.ptr),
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
                        norm_w_dtype: mtp.hc_head.norm.dtype,
                        down_w_dtype: mtp.hc_head.down.dtype,
                        down_scale_dtype: DType::F32,
                        up_w_dtype: mtp.hc_head.up.dtype,
                        up_scale_dtype: DType::F32,
                        inject_w_dtype: DType::F32,
                        r_mix_per_token: false,
                        eps,
                    },
                )?;
                self.linear_proj(
                    stream,
                    self.scratch.x_in_f32,
                    DType::F32,
                    self.lm_head,
                    self.scratch.logits_f32,
                    DType::F32,
                    1,
                )?;
                self.sm89.launch_argmax_pmax_f32(
                    stream,
                    self.scratch.logits_f32,
                    self.scratch.argmax_token,
                    self.scratch.argmax_pmax,
                    cfg.vocab_size as u32,
                )?;
                self.readback
                    .enqueue_tokens_dtoh(self.scratch.argmax_token, 1, stream)?;
                self.readback
                    .enqueue_scalars_dtoh(self.scratch.argmax_pmax, 1, stream)?;
                let next_tok = self.readback.read_tokens(1)?[0];
                let next_prob = self.readback.read_scalars(1)?[0];
                draft_tokens.push(next_tok);
                draft_probs.push(next_prob);
                cur_tok = next_tok;
            }
            Ok(())
        })();

        if tail_len > 0 {
            let _ = self.rt.copy_dtod_async(
                self.seq_slots[seq_slot].mtp_idx_tail.dev_ptr(),
                self.seq_slots[seq_slot].mtp_idx_tail_snap.dev_ptr(),
                tail_len,
                self.rt.compute_stream,
            );
        }
        let _ = self.rt.blocking_sync_compute();
        while self.seq_slots[seq_slot].mtp_pages.len() > base_mtp_pages {
            if let Some(p) = self.seq_slots[seq_slot].mtp_pages.pop() {
                self.kv_pool.free_page(p);
            }
        }
        self.seq_slots[seq_slot]
            .mtp_gpu_bt_pages
            .truncate(base_mtp_pages);

        draft_res?;
        Ok((draft_tokens, draft_probs))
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

    fn reset_profile_detail(&mut self) {
        self.reset_phase_profile();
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
        self.invalidate_slot_graphs(seq_slot);
        if self.is_demoted.load(Ordering::Acquire) {
            self.seq_slots[seq_slot].seq_len = 0;
            self.seq_slots[seq_slot].rope_delta = 0;
            self.seq_slots[seq_slot].mtp_seq_len = 0;
            self.seq_slots[seq_slot].mtp_has_pending_r = false;
            self.seq_slots[seq_slot].pending_pos3 = [0, 0, 0];
            self.seq_slots[seq_slot].pending_draft_anchor = None;
            for pages in &mut self.seq_slots[seq_slot].attn_pages {
                pages.clear();
            }
            self.seq_slots[seq_slot].mtp_pages.clear();
            return Ok(());
        }
        self.rt.bind_current_thread()?;
        self.rt.blocking_sync_compute()?;
        for pages in &mut self.seq_slots[seq_slot].attn_pages {
            for p in pages.drain(..) {
                self.kv_pool.free_page(p);
            }
        }
        for p in self.seq_slots[seq_slot].mtp_pages.drain(..) {
            self.kv_pool.free_page(p);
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
        if self.meta.num_gdn_layers() > 0
            || self.ple_state.is_some()
            || self.mtp.is_some()
            || self.seq_slots[seq_slot].rope_delta != 0
        {
            return Ok(false);
        }
        if self.meta.arch_kind == HybridArchKind::Qwen4Exp
            && !target_len.is_multiple_of(self.meta.qsa_block_size.max(1))
        {
            return Ok(false);
        }
        self.invalidate_slot_graphs(seq_slot);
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
        let has_recurrent = self.meta.num_gdn_layers() > 0
            || self.ple_state.is_some()
            || self.mtp.is_some()
            || self.seq_slots[src_slot].rope_delta != 0;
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
        if self.mtp.is_some() {
            let src_mtp_len = self.seq_slots[src_slot].mtp_seq_len;
            let need_mtp_pages = src_mtp_len.div_ceil(self.kv_pool.page_tokens);
            let src_mtp_pages: Vec<u32> =
                self.seq_slots[src_slot].mtp_pages[..need_mtp_pages].to_vec();
            let mut dst_mtp_pages = Vec::with_capacity(need_mtp_pages);
            for sp in src_mtp_pages {
                let dp = match self.kv_pool.alloc_page(&self.rt) {
                    Ok(p) => p,
                    Err(e) => {
                        for p in dst_mtp_pages {
                            self.kv_pool.free_page(p);
                        }
                        for pages in &mut self.seq_slots[dst_slot].attn_pages {
                            for p in pages.drain(..) {
                                self.kv_pool.free_page(p);
                            }
                        }
                        return Err(e);
                    }
                };
                if let Err(e) = self.kv_pool.copy_page_dtod(&self.rt, sp, dp) {
                    self.kv_pool.free_page(dp);
                    for p in dst_mtp_pages {
                        self.kv_pool.free_page(p);
                    }
                    for pages in &mut self.seq_slots[dst_slot].attn_pages {
                        for p in pages.drain(..) {
                            self.kv_pool.free_page(p);
                        }
                    }
                    return Err(e);
                }
                dst_mtp_pages.push(dp);
            }
            self.seq_slots[dst_slot].mtp_pages = dst_mtp_pages;
            let pend_len = self.seq_slots[src_slot].mtp_pending_r.len();
            if pend_len > 0 {
                self.rt.copy_dtod_async(
                    self.seq_slots[dst_slot].mtp_pending_r.dev_ptr(),
                    self.seq_slots[src_slot].mtp_pending_r.dev_ptr(),
                    pend_len,
                    self.rt.compute_stream,
                )?;
            }
            let mtail_len = self.seq_slots[src_slot].mtp_idx_tail.len();
            if mtail_len > 0 {
                self.rt.copy_dtod_async(
                    self.seq_slots[dst_slot].mtp_idx_tail.dev_ptr(),
                    self.seq_slots[src_slot].mtp_idx_tail.dev_ptr(),
                    mtail_len,
                    self.rt.compute_stream,
                )?;
            }
            let mpool_len = self.seq_slots[src_slot].mtp_idx_pooled.len();
            if mpool_len > 0 {
                self.rt.copy_dtod_async(
                    self.seq_slots[dst_slot].mtp_idx_pooled.dev_ptr(),
                    self.seq_slots[src_slot].mtp_idx_pooled.dev_ptr(),
                    mpool_len,
                    self.rt.compute_stream,
                )?;
            }
            self.seq_slots[dst_slot].mtp_seq_len = src_mtp_len;
            self.seq_slots[dst_slot].mtp_has_pending_r = self.seq_slots[src_slot].mtp_has_pending_r;
        }
        self.rt.blocking_sync_compute()?;
        self.seq_slots[dst_slot].rope_delta = self.seq_slots[src_slot].rope_delta;
        self.seq_slots[dst_slot].pending_pos3 = self.seq_slots[src_slot].pending_pos3;
        self.seq_slots[dst_slot].seq_len = prefix_len;
        Ok(true)
    }

    fn prefill_chunk(
        &mut self,
        seq_slot: usize,
        tokens: &[u32],
        media: &[EncodedMediaSpan],
    ) -> Result<ForwardStepOutput, ModelError> {
        self.forward_tokens_with_media_inner(seq_slot, tokens, media, true)
    }

    fn decode_one(
        &mut self,
        seq_slot: usize,
        token: u32,
        want_logits: bool,
    ) -> Result<ForwardStepOutput, ModelError> {
        self.ensure_not_demoted()?;
        if seq_slot >= self.seq_slots.len() {
            return Err(ModelError::InvalidConfig(format!(
                "seq_slot {seq_slot} out of bounds ({})",
                self.seq_slots.len()
            )));
        }
        self.rt.bind_current_thread()?;
        self.sync_and_upload_expert_ptrs(true)?;
        if self.can_capture_decode_graph(seq_slot) {
            return self.step_decode_one_graph(seq_slot, token, want_logits);
        }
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
            + self.slot_bt_buf.len()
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
        let park_bytes = self.park_staging.as_ref().map_or(0, PinnedHostMmap::len);
        let vis_pinned = self
            .vision_encoder
            .as_ref()
            .and_then(|e| e.lock().ok().map(|g| g.host_pinned_bytes()))
            .unwrap_or(0);
        let vis_cache = self.vision_embedding_cache.byte_len();
        store_bytes
            .saturating_add(ple_bytes)
            .saturating_add(warm_bytes)
            .saturating_add(park_bytes)
            .saturating_add(vis_pinned)
            .saturating_add(vis_cache)
    }

    fn as_speculative(&mut self) -> Option<&mut dyn SpeculativeBackend> {
        if self.mtp.is_some() { Some(self) } else { None }
    }

    fn as_vision(&mut self) -> Option<&mut dyn VisionBackend> {
        if self.vision_encoder.is_some() {
            Some(self)
        } else {
            None
        }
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

impl VisionBackend for HybridMoeGgufModel {
    fn plan_media(&self, input: &MediaInput) -> Result<PlannedMedia, ModelError> {
        let (image_size, patch_size, merge_size) = self.vision_plan_params.ok_or_else(|| {
            ModelError::InvalidConfig("HybridMoeGgufModel has no mmproj vision encoder".into())
        })?;
        match input {
            MediaInput::Image { bytes, .. } => {
                let img = decode_image_bytes(bytes)?;
                let plan = plan_image(img.width, img.height, image_size, patch_size, merge_size)?;
                let token_count = plan.merged_count();
                let content_hash = VisionEmbeddingCache::hash_media_input(input);
                let expanded_placeholder_tokens = vec![self.vision_placeholder_id; token_count];
                Ok(PlannedMedia {
                    token_count,
                    grid_thw: [1, plan.rows, plan.cols],
                    content_hash,
                    expanded_placeholder_tokens,
                })
            }
            MediaInput::VideoFrames { .. } => Err(ModelError::UnsupportedArch(
                "HybridMoeGgufModel VisionBackend supports Image media only".into(),
            )),
        }
    }

    fn encode_media(&mut self, input: &MediaInput) -> Result<Arc<EncodedMedia>, ModelError> {
        self.ensure_not_demoted()?;
        let content_hash = VisionEmbeddingCache::hash_media_input(input);
        if let Some(hit) = self.vision_embedding_cache.get(&content_hash) {
            return Ok(hit);
        }
        let enc_arc = self
            .vision_encoder
            .as_ref()
            .map(Arc::clone)
            .ok_or_else(|| {
                ModelError::InvalidConfig("HybridMoeGgufModel has no mmproj vision encoder".into())
            })?;
        match input {
            MediaInput::Image { bytes, .. } => {
                self.rt.bind_current_thread()?;
                let img_hash = VisionMediaCache::hash_bytes(bytes);
                let mut enc = enc_arc.lock().map_err(|_| {
                    ModelError::InvalidConfig("vision encoder mutex poisoned".into())
                })?;
                let pre_free = self.vram_broker.snapshot().free_physical_slabs;
                let cached = match encode_qwen3vl_image_cached_arc_with_broker(
                    &mut enc,
                    &mut self.vision_media_cache,
                    &self.vram_broker,
                    &self.gemm,
                    bytes,
                    img_hash,
                ) {
                    Ok(res) => {
                        let post_free = self.vram_broker.snapshot().free_physical_slabs;
                        if post_free > pre_free {
                            let _ = self.vram_broker.reclaim_free_slabs(post_free - pre_free);
                        }
                        res
                    }
                    Err(ModelError::Cuda(CudaError::OutOfArena)) => {
                        encode_qwen3vl_image_cached_arc_with_hash(
                            &mut enc,
                            &mut self.vision_media_cache,
                            &self.gemm,
                            bytes,
                            img_hash,
                            None,
                        )?
                    }
                    Err(e) => return Err(e),
                };
                drop(enc);
                let cols = cached.plan.cols;
                let rows = cached.plan.rows;
                let token_count = cols * rows;
                let mut mrope = Vec::with_capacity(token_count);
                for r in 0..rows {
                    for c in 0..cols {
                        mrope.push([0i32, r as i32, c as i32]);
                    }
                }
                let encoded = Arc::new(EncodedMedia {
                    embeddings_f32: cached.rows_f32.clone(),
                    token_count,
                    hidden_size: cached.hidden_size,
                    mrope_positions: Some(mrope),
                    content_hash,
                });
                self.vision_embedding_cache.insert(Arc::clone(&encoded));
                Ok(encoded)
            }
            MediaInput::VideoFrames { .. } => Err(ModelError::UnsupportedArch(
                "HybridMoeGgufModel VisionBackend supports Image media only".into(),
            )),
        }
    }

    fn placeholder_token_id(&self) -> u32 {
        self.vision_placeholder_id
    }
}

impl HybridMoeGgufModel {
    fn has_trunk_qsa_indexer(&self) -> bool {
        self.meta.arch_kind == HybridArchKind::Qwen4Exp
            && self.meta.qsa_idx_dim > 0
            && self.meta.qsa_block_size >= 2
            && self.meta.num_attn_layers() > 0
    }

    fn has_mtp_qsa_indexer(&self) -> bool {
        self.mtp.is_some() && self.meta.qsa_idx_dim > 0 && self.meta.mtp_compress_ratio >= 2
    }

    fn park_expected_page_bytes(&self) -> Result<usize, ModelError> {
        let n_attn = self.meta.num_attn_layers();
        let kv_page = self.kv_pool.page_bytes;
        let page_tokens = self.kv_pool.page_tokens.max(1);
        let mut total = n_attn
            .checked_mul(2)
            .and_then(|v| v.checked_mul(kv_page))
            .ok_or_else(|| ModelError::InvalidConfig("park trunk KV page size overflow".into()))?;
        if self.has_trunk_qsa_indexer() {
            let blks_cap = page_tokens.div_ceil(self.meta.qsa_block_size);
            let layer_idx_bytes = blks_cap * self.meta.qsa_idx_dim * 4;
            total = total.checked_add(n_attn * layer_idx_bytes).ok_or_else(|| {
                ModelError::InvalidConfig("park QSA indexer size overflow".into())
            })?;
        }
        if self.mtp.is_some() {
            let kv_row_bytes = self.meta.model_config.num_kv_heads.max(1) * self.kv_pool.slot_bytes;
            total = total
                .checked_add(2 * kv_page + 2 * kv_row_bytes)
                .ok_or_else(|| {
                    ModelError::InvalidConfig("park MTP KV page size overflow".into())
                })?;
            if self.has_mtp_qsa_indexer() {
                let m_blks_cap = page_tokens.div_ceil(self.meta.mtp_compress_ratio);
                total = total
                    .checked_add(m_blks_cap * self.meta.qsa_idx_dim * 4)
                    .ok_or_else(|| {
                        ModelError::InvalidConfig("park MTP indexer size overflow".into())
                    })?;
            }
        }
        Ok(total)
    }
}

impl PrefixParkable for HybridMoeGgufModel {
    fn park_schema_hash(&self) -> [u8; 32] {
        self.topology.v3_schema_hash()
    }

    fn park_page_tokens(&self) -> usize {
        self.kv_pool.page_tokens
    }

    fn export_kv_page(&mut self, seq_slot: usize, page_idx: usize) -> Result<Vec<u8>, ModelError> {
        self.ensure_not_demoted()?;
        if seq_slot >= self.seq_slots.len() {
            return Err(ModelError::InvalidConfig(format!(
                "seq_slot {seq_slot} out of bounds {}",
                self.seq_slots.len()
            )));
        }
        let page_tokens = self.kv_pool.page_tokens;
        let seq_len = self.seq_slots[seq_slot].seq_len;
        let token_start = page_idx
            .checked_mul(page_tokens)
            .ok_or_else(|| ModelError::InvalidConfig("export_kv_page index overflow".into()))?;
        if token_start >= seq_len {
            return Err(ModelError::InvalidConfig(format!(
                "export_kv_page page {page_idx} starts at {token_start} >= seq_len {seq_len}"
            )));
        }
        let expected_bytes = self.park_expected_page_bytes()?;
        if expected_bytes == 0 {
            self.rt.bind_current_thread()?;
            self.rt.blocking_sync_compute()?;
            return Ok(Vec::new());
        }

        let n_attn = self.meta.num_attn_layers();
        let kv_page = self.kv_pool.page_bytes;
        let has_live_mtp_page =
            self.mtp.is_some() && page_idx < self.seq_slots[seq_slot].mtp_pages.len();
        let mut spans = Vec::with_capacity(n_attn + usize::from(has_live_mtp_page));
        for a_idx in 0..n_attn {
            let page_id = *self.seq_slots[seq_slot].attn_pages[a_idx]
                .get(page_idx)
                .ok_or_else(|| {
                    ModelError::InvalidConfig(format!(
                        "export_kv_page missing trunk page {page_idx} at attn_slot {a_idx}"
                    ))
                })?;
            let off = (page_id as u64) * (kv_page as u64);
            spans.push(PagedKvLayerSpan {
                k_ptr: self.kv_pool.k_cache_base + off,
                v_ptr: self.kv_pool.v_cache_base + off,
                page_bytes: kv_page,
            });
        }
        if has_live_mtp_page {
            let mp = self.seq_slots[seq_slot].mtp_pages[page_idx];
            let moff = (mp as u64) * (kv_page as u64);
            spans.push(PagedKvLayerSpan {
                k_ptr: self.kv_pool.k_cache_base + moff,
                v_ptr: self.kv_pool.v_cache_base + moff,
                page_bytes: kv_page,
            });
        }

        let staged_bytes = if spans.is_empty() {
            self.rt.bind_current_thread()?;
            self.rt.blocking_sync_compute()?;
            Vec::new()
        } else {
            let mut pages =
                export_paged_kv_pages_staged(&self.rt, &mut self.park_staging, &[&spans])?;
            pages.pop().unwrap_or_default()
        };

        let trunk_kv_total = 2 * n_attn * kv_page;
        let mut out = Vec::with_capacity(expected_bytes);
        out.extend_from_slice(&staged_bytes[..trunk_kv_total]);

        if self.has_trunk_qsa_indexer() {
            let blk_sz = self.meta.qsa_block_size;
            let idx_blk_bytes = self.meta.qsa_idx_dim * 4;
            let layer_idx_bytes = page_tokens.div_ceil(blk_sz) * idx_blk_bytes;
            let blk_lo = (page_idx * page_tokens) / blk_sz;
            let blk_hi = (((page_idx + 1) * page_tokens) / blk_sz).min(seq_len / blk_sz);
            let valid_bytes = blk_hi.saturating_sub(blk_lo) * idx_blk_bytes;
            for a_idx in 0..n_attn {
                let start = out.len();
                out.resize(start + layer_idx_bytes, 0);
                if valid_bytes > 0 {
                    let src = self.seq_slots[seq_slot].qsa_idx_pooled[a_idx].dev_ptr()
                        + (blk_lo * idx_blk_bytes) as u64;
                    self.rt
                        .copy_dtoh_sync(&mut out[start..start + valid_bytes], src)?;
                }
            }
        }

        if self.mtp.is_some() {
            let n_kvh = self.meta.model_config.num_kv_heads.max(1);
            let slot_b = self.kv_pool.slot_bytes;
            let kv_row_bytes = n_kvh * slot_b;
            let mtp_kv_start = out.len();
            if has_live_mtp_page {
                out.extend_from_slice(&staged_bytes[trunk_kv_total..trunk_kv_total + 2 * kv_page]);
                for half in [0usize, kv_page] {
                    for h in 0..n_kvh {
                        let cell_off =
                            mtp_kv_start + half + (h * page_tokens + (page_tokens - 1)) * slot_b;
                        out[cell_off..cell_off + slot_b].fill(0);
                    }
                }
            } else {
                out.resize(mtp_kv_start + 2 * kv_page, 0);
            }

            let bnd_start = out.len();
            out.resize(bnd_start + 2 * kv_row_bytes, 0);
            if page_idx >= 1 && self.seq_slots[seq_slot].mtp_seq_len >= page_idx * page_tokens {
                let prev_mp = *self.seq_slots[seq_slot]
                    .mtp_pages
                    .get(page_idx - 1)
                    .ok_or_else(|| {
                        ModelError::InvalidConfig("export_kv_page missing prior MTP KV page".into())
                    })?;
                let prev_page_off = (prev_mp as u64) * (kv_page as u64);
                for (half_i, cache_base) in [
                    (0usize, self.kv_pool.k_cache_base),
                    (1usize, self.kv_pool.v_cache_base),
                ] {
                    for h in 0..n_kvh {
                        let src = cache_base
                            + prev_page_off
                            + ((h * page_tokens + (page_tokens - 1)) * slot_b) as u64;
                        let dst_off = bnd_start + half_i * kv_row_bytes + h * slot_b;
                        self.rt
                            .copy_dtoh_sync(&mut out[dst_off..dst_off + slot_b], src)?;
                    }
                }
            }

            if self.has_mtp_qsa_indexer() {
                let m_blk_sz = self.meta.mtp_compress_ratio;
                let idx_blk_bytes = self.meta.qsa_idx_dim * 4;
                let m_layer_bytes = page_tokens.div_ceil(m_blk_sz) * idx_blk_bytes;
                let m_cell_lo = if page_idx == 0 {
                    0
                } else {
                    page_idx * page_tokens - 1
                };
                let m_cell_hi = (page_idx + 1) * page_tokens - 1;
                let m_blk_lo = m_cell_lo / m_blk_sz;
                let m_blk_hi =
                    (m_cell_hi / m_blk_sz).min(self.seq_slots[seq_slot].mtp_seq_len / m_blk_sz);
                let m_valid_bytes = m_blk_hi.saturating_sub(m_blk_lo) * idx_blk_bytes;
                let m_start = out.len();
                out.resize(m_start + m_layer_bytes, 0);
                if m_valid_bytes > 0 {
                    let src = self.seq_slots[seq_slot].mtp_idx_pooled.dev_ptr()
                        + (m_blk_lo * idx_blk_bytes) as u64;
                    self.rt
                        .copy_dtoh_sync(&mut out[m_start..m_start + m_valid_bytes], src)?;
                }
            }
        }

        debug_assert_eq!(out.len(), expected_bytes);
        Ok(out)
    }

    fn export_running_state(
        &mut self,
        seq_slot: usize,
    ) -> Result<ParkedRunningStateBlob, ModelError> {
        self.ensure_not_demoted()?;
        if seq_slot >= self.seq_slots.len() {
            return Err(ModelError::InvalidConfig(format!(
                "seq_slot {seq_slot} out of bounds {}",
                self.seq_slots.len()
            )));
        }
        self.rt.bind_current_thread()?;
        self.rt.blocking_sync_compute()?;

        let slot = &self.seq_slots[seq_slot];
        let token_count = slot.seq_len;

        let mut meta_sec = Vec::with_capacity(32 + slot.ple_prev_tokens_host.len() * 4);
        meta_sec.extend_from_slice(&slot.rope_delta.to_le_bytes());
        meta_sec.extend_from_slice(&(slot.mtp_seq_len as u64).to_le_bytes());
        meta_sec.push(u8::from(slot.mtp_has_pending_r));
        meta_sec.extend_from_slice(&[0u8; 3]);
        for &coord in &slot.pending_pos3 {
            meta_sec.extend_from_slice(&coord.to_le_bytes());
        }
        meta_sec.extend_from_slice(&(slot.ple_prev_tokens_host.len() as u32).to_le_bytes());
        for &pt in &slot.ple_prev_tokens_host {
            meta_sec.extend_from_slice(&pt.to_le_bytes());
        }

        let copy_buf_vec = |bufs: &[GpuBuffer]| -> Result<Vec<u8>, ModelError> {
            let total: usize = bufs.iter().map(GpuBuffer::len).sum();
            let mut dst = vec![0u8; total];
            let mut cur = 0usize;
            for b in bufs {
                if !b.is_empty() {
                    self.rt
                        .copy_dtoh_sync(&mut dst[cur..cur + b.len()], b.dev_ptr())?;
                    cur += b.len();
                }
            }
            Ok(dst)
        };

        let gdn_conv_sec = copy_buf_vec(&slot.gdn_conv_states)?;
        let gdn_s_sec = copy_buf_vec(&slot.gdn_s_states)?;
        let qsa_tail_sec = copy_buf_vec(&slot.qsa_idx_tails)?;
        let ple_hist_sec = copy_buf_vec(&slot.ple_hists)?;
        let mut mtp_sec = Vec::new();
        if self.mtp.is_some() {
            let pend_len = slot.mtp_pending_r.len();
            let tail_len = slot.mtp_idx_tail.len();
            mtp_sec.resize(pend_len + tail_len, 0);
            if pend_len > 0 {
                self.rt
                    .copy_dtoh_sync(&mut mtp_sec[..pend_len], slot.mtp_pending_r.dev_ptr())?;
            }
            if tail_len > 0 {
                self.rt.copy_dtoh_sync(
                    &mut mtp_sec[pend_len..pend_len + tail_len],
                    slot.mtp_idx_tail.dev_ptr(),
                )?;
            }
        }

        let sections: [&[u8]; 6] = [
            &meta_sec,
            &gdn_conv_sec,
            &gdn_s_sec,
            &qsa_tail_sec,
            &ple_hist_sec,
            &mtp_sec,
        ];
        Ok(encode_parked_running_state(
            HYBRID_MOE_RUNNING_STATE_MAGIC,
            &self.topology,
            token_count,
            &sections,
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
        if seq_slot >= self.seq_slots.len() {
            return Err(ModelError::InvalidConfig(format!(
                "seq_slot {seq_slot} out of bounds {}",
                self.seq_slots.len()
            )));
        }
        let sections =
            decode_parked_running_state(state, HYBRID_MOE_RUNNING_STATE_MAGIC, &self.topology)?;
        if sections.len() != 6 {
            return Err(ModelError::InvalidConfig(format!(
                "HybridMoeGgufModel expected 6 running state sections, got {}",
                sections.len()
            )));
        }

        let exp_prev_len = self.seq_slots[seq_slot].ple_prev_tokens_host.len();
        let exp_meta_bytes = 32 + exp_prev_len * 4;
        if sections[0].len() != exp_meta_bytes {
            return Err(ModelError::ShapeMismatch(format!(
                "running state meta section len {} != expected {exp_meta_bytes}",
                sections[0].len()
            )));
        }
        let rope_delta = i32::from_le_bytes(sections[0][0..4].try_into().expect("4 bytes"));
        let mtp_seq_len =
            u64::from_le_bytes(sections[0][4..12].try_into().expect("8 bytes")) as usize;
        let mtp_has_pending_r = match sections[0][12] {
            0 => false,
            1 => true,
            other => {
                return Err(ModelError::InvalidConfig(format!(
                    "invalid mtp_has_pending_r byte {other}"
                )));
            }
        };
        let pending_pos3 = [
            i32::from_le_bytes(sections[0][16..20].try_into().expect("4 bytes")),
            i32::from_le_bytes(sections[0][20..24].try_into().expect("4 bytes")),
            i32::from_le_bytes(sections[0][24..28].try_into().expect("4 bytes")),
        ];
        if pending_pos3.iter().any(|&c| c < 0) {
            return Err(ModelError::InvalidConfig(format!(
                "running state pending_pos3 has negative coordinate: {pending_pos3:?}"
            )));
        }
        let rec_prev_len =
            u32::from_le_bytes(sections[0][28..32].try_into().expect("4 bytes")) as usize;
        if rec_prev_len != exp_prev_len {
            return Err(ModelError::ShapeMismatch(format!(
                "running state ple_prev_tokens count {rec_prev_len} != {exp_prev_len}"
            )));
        }
        let mut restored_prev_tokens = Vec::with_capacity(exp_prev_len);
        for i in 0..exp_prev_len {
            let off = 32 + i * 4;
            restored_prev_tokens.push(i32::from_le_bytes(
                sections[0][off..off + 4].try_into().expect("4 bytes"),
            ));
        }

        if self.mtp.is_some() {
            if state.token_count == 0 {
                if mtp_seq_len != 0 || mtp_has_pending_r {
                    return Err(ModelError::InvalidConfig(
                        "non-zero MTP state at token_count == 0".into(),
                    ));
                }
            } else if mtp_seq_len != state.token_count - 1 || !mtp_has_pending_r {
                return Err(ModelError::InvalidConfig(format!(
                    "inconsistent MTP running state (mtp_seq_len={mtp_seq_len}, pending={mtp_has_pending_r}) for token_count={}",
                    state.token_count
                )));
            }
        } else if mtp_seq_len != 0 || mtp_has_pending_r {
            return Err(ModelError::InvalidConfig(
                "unexpected MTP running state on model without MTP".into(),
            ));
        }

        let sum_len = |bufs: &[GpuBuffer]| -> usize { bufs.iter().map(GpuBuffer::len).sum() };
        let exp_gdn_conv = sum_len(&self.seq_slots[seq_slot].gdn_conv_states);
        let exp_gdn_s = sum_len(&self.seq_slots[seq_slot].gdn_s_states);
        let exp_qsa_tail = sum_len(&self.seq_slots[seq_slot].qsa_idx_tails);
        let exp_ple_hist = sum_len(&self.seq_slots[seq_slot].ple_hists);
        let exp_mtp_sec = if self.mtp.is_some() {
            self.seq_slots[seq_slot].mtp_pending_r.len()
                + self.seq_slots[seq_slot].mtp_idx_tail.len()
        } else {
            0
        };
        for (sec_idx, (got, exp)) in [
            (sections[1].len(), exp_gdn_conv),
            (sections[2].len(), exp_gdn_s),
            (sections[3].len(), exp_qsa_tail),
            (sections[4].len(), exp_ple_hist),
            (sections[5].len(), exp_mtp_sec),
        ]
        .into_iter()
        .enumerate()
        {
            if got != exp {
                return Err(ModelError::ShapeMismatch(format!(
                    "running state section[{}] len {got} != expected {exp}",
                    sec_idx + 1
                )));
            }
        }

        let page_tokens = self.kv_pool.page_tokens;
        let live_seq_len = self.seq_slots[seq_slot].seq_len;
        validate_restore_page_counts(
            &self.topology,
            keep_pages,
            pages.len(),
            state.token_count,
            live_seq_len,
            page_tokens,
        )?;
        let n_attn = self.meta.num_attn_layers();
        for (a_idx, attn_pages) in self.seq_slots[seq_slot]
            .attn_pages
            .iter()
            .enumerate()
            .take(n_attn)
        {
            if keep_pages > attn_pages.len() {
                return Err(ModelError::InvalidConfig(format!(
                    "restore keep_pages {keep_pages} exceeds allocated attn_slot {a_idx} pages {}",
                    attn_pages.len()
                )));
            }
        }
        if self.mtp.is_some()
            && keep_pages > 0
            && keep_pages > self.seq_slots[seq_slot].mtp_pages.len()
        {
            return Err(ModelError::InvalidConfig(format!(
                "restore keep_pages {keep_pages} exceeds allocated MTP pages {}",
                self.seq_slots[seq_slot].mtp_pages.len()
            )));
        }

        let expected_page_bytes = self.park_expected_page_bytes()?;
        for (i, p) in pages.iter().enumerate() {
            if p.len() != expected_page_bytes {
                return Err(ModelError::ShapeMismatch(format!(
                    "restore_kv_pages_and_state page[{i}] len {} != expected {expected_page_bytes}",
                    p.len()
                )));
            }
        }

        self.rt.bind_current_thread()?;
        self.rt.blocking_sync_compute()?;
        self.invalidate_slot_graphs(seq_slot);

        let need_mtp_pages = if self.mtp.is_some() {
            mtp_seq_len.div_ceil(page_tokens)
        } else {
            0
        };
        let keep_mtp_pages = keep_pages.min(need_mtp_pages);
        let new_mtp_pages_count = need_mtp_pages.saturating_sub(keep_mtp_pages);

        let mut alloc_trunk: Vec<Vec<u32>> = Vec::with_capacity(pages.len());
        let mut alloc_mtp: Vec<u32> = Vec::with_capacity(new_mtp_pages_count);
        let alloc_res: Result<(), ModelError> = (|| {
            if n_attn > 0 {
                for _ in 0..pages.len() {
                    let mut layer_pids = Vec::with_capacity(n_attn);
                    for _ in 0..n_attn {
                        layer_pids.push(self.kv_pool.alloc_page(&self.rt)?);
                    }
                    alloc_trunk.push(layer_pids);
                }
            }
            for _ in 0..new_mtp_pages_count {
                alloc_mtp.push(self.kv_pool.alloc_page(&self.rt)?);
            }
            Ok(())
        })();
        if let Err(e) = alloc_res {
            for layer_pids in alloc_trunk {
                for pid in layer_pids {
                    self.kv_pool.free_page(pid);
                }
            }
            for pid in alloc_mtp {
                self.kv_pool.free_page(pid);
            }
            return Err(e);
        }

        let kv_page = self.kv_pool.page_bytes;
        let trunk_kv_total = 2 * n_attn * kv_page;
        let trunk_idx_layer_bytes = if self.has_trunk_qsa_indexer() {
            page_tokens.div_ceil(self.meta.qsa_block_size) * self.meta.qsa_idx_dim * 4
        } else {
            0
        };
        let trunk_idx_total = n_attn * trunk_idx_layer_bytes;
        let mtp_kv_off = trunk_kv_total + trunk_idx_total;

        let import_res: Result<(), ModelError> = (|| {
            if n_attn > 0 && !pages.is_empty() {
                let mut span_pages: Vec<Vec<PagedKvLayerSpan>> =
                    Vec::with_capacity(alloc_trunk.len());
                for layer_pids in &alloc_trunk {
                    let mut spans = Vec::with_capacity(n_attn);
                    for &pid in layer_pids {
                        let off = (pid as u64) * (kv_page as u64);
                        spans.push(PagedKvLayerSpan {
                            k_ptr: self.kv_pool.k_cache_base + off,
                            v_ptr: self.kv_pool.v_cache_base + off,
                            page_bytes: kv_page,
                        });
                    }
                    span_pages.push(spans);
                }
                let reqs: Vec<(&[u8], &[PagedKvLayerSpan])> = pages
                    .iter()
                    .zip(span_pages.iter())
                    .map(|(&blob, spans)| (&blob[..trunk_kv_total], spans.as_slice()))
                    .collect();
                import_paged_kv_pages_staged(&self.rt, &mut self.park_staging, &reqs)?;
            }
            if !alloc_mtp.is_empty() {
                let mut mtp_spans: Vec<[PagedKvLayerSpan; 1]> = Vec::with_capacity(alloc_mtp.len());
                for &pid in &alloc_mtp {
                    let off = (pid as u64) * (kv_page as u64);
                    mtp_spans.push([PagedKvLayerSpan {
                        k_ptr: self.kv_pool.k_cache_base + off,
                        v_ptr: self.kv_pool.v_cache_base + off,
                        page_bytes: kv_page,
                    }]);
                }
                let reqs: Vec<(&[u8], &[PagedKvLayerSpan])> = pages[..alloc_mtp.len()]
                    .iter()
                    .zip(mtp_spans.iter())
                    .map(|(&blob, sp)| (&blob[mtp_kv_off..mtp_kv_off + 2 * kv_page], &sp[..]))
                    .collect();
                import_paged_kv_pages_staged(&self.rt, &mut self.park_staging, &reqs)?;
            }
            Ok(())
        })();
        if let Err(e) = import_res {
            for layer_pids in alloc_trunk {
                for pid in layer_pids {
                    self.kv_pool.free_page(pid);
                }
            }
            for pid in alloc_mtp {
                self.kv_pool.free_page(pid);
            }
            return Err(e);
        }

        for a_idx in 0..n_attn {
            for pid in self.seq_slots[seq_slot].attn_pages[a_idx].drain(keep_pages..) {
                self.kv_pool.free_page(pid);
            }
        }
        for layer_pids in alloc_trunk {
            for (a_idx, pid) in layer_pids.into_iter().enumerate() {
                self.seq_slots[seq_slot].attn_pages[a_idx].push(pid);
            }
        }
        if self.mtp.is_some() {
            for pid in self.seq_slots[seq_slot].mtp_pages.drain(keep_mtp_pages..) {
                self.kv_pool.free_page(pid);
            }
            self.seq_slots[seq_slot].mtp_pages.extend(alloc_mtp);
        }

        let stream = self.rt.compute_stream;
        if self.has_trunk_qsa_indexer() {
            let blk_sz = self.meta.qsa_block_size;
            let idx_blk_bytes = self.meta.qsa_idx_dim * 4;
            let total_full_blks = state.token_count / blk_sz;
            for (i, &blob) in pages.iter().enumerate() {
                let page_idx = keep_pages + i;
                let blk_lo = (page_idx * page_tokens) / blk_sz;
                let blk_hi = (((page_idx + 1) * page_tokens) / blk_sz).min(total_full_blks);
                let valid_bytes = blk_hi.saturating_sub(blk_lo) * idx_blk_bytes;
                if valid_bytes > 0 {
                    for a_idx in 0..n_attn {
                        let src_off = trunk_kv_total + a_idx * trunk_idx_layer_bytes;
                        let dst = self.seq_slots[seq_slot].qsa_idx_pooled[a_idx].dev_ptr()
                            + (blk_lo * idx_blk_bytes) as u64;
                        self.rt.copy_htod_slice_async(
                            dst,
                            &blob[src_off..src_off + valid_bytes],
                            stream,
                        )?;
                    }
                }
            }
            let used_idx_bytes = total_full_blks * idx_blk_bytes;
            for a_idx in 0..n_attn {
                let cap = self.seq_slots[seq_slot].qsa_idx_pooled[a_idx].len();
                if cap > used_idx_bytes {
                    self.rt.memset_async(
                        self.seq_slots[seq_slot].qsa_idx_pooled[a_idx].dev_ptr()
                            + used_idx_bytes as u64,
                        0,
                        cap - used_idx_bytes,
                        stream,
                    )?;
                }
            }
        }

        if self.mtp.is_some() {
            let n_kvh = self.meta.model_config.num_kv_heads.max(1);
            let slot_b = self.kv_pool.slot_bytes;
            let kv_row_bytes = n_kvh * slot_b;
            let mtp_bnd_off = mtp_kv_off + 2 * kv_page;
            let mtp_idx_off = mtp_bnd_off + 2 * kv_row_bytes;
            let total_mtp_blks = if self.has_mtp_qsa_indexer() {
                mtp_seq_len / self.meta.mtp_compress_ratio
            } else {
                0
            };

            for (i, &blob) in pages.iter().enumerate() {
                let page_idx = keep_pages + i;
                if page_idx >= 1 && mtp_seq_len >= page_idx * page_tokens {
                    let prev_mp = self.seq_slots[seq_slot].mtp_pages[page_idx - 1];
                    let prev_page_off = (prev_mp as u64) * (kv_page as u64);
                    for (half_i, cache_base) in [
                        (0usize, self.kv_pool.k_cache_base),
                        (1usize, self.kv_pool.v_cache_base),
                    ] {
                        for h in 0..n_kvh {
                            let dst = cache_base
                                + prev_page_off
                                + ((h * page_tokens + (page_tokens - 1)) * slot_b) as u64;
                            let src_off = mtp_bnd_off + half_i * kv_row_bytes + h * slot_b;
                            self.rt.copy_htod_slice_async(
                                dst,
                                &blob[src_off..src_off + slot_b],
                                stream,
                            )?;
                        }
                    }
                }
                if self.has_mtp_qsa_indexer() {
                    let m_blk_sz = self.meta.mtp_compress_ratio;
                    let idx_blk_bytes = self.meta.qsa_idx_dim * 4;
                    let m_cell_lo = if page_idx == 0 {
                        0
                    } else {
                        page_idx * page_tokens - 1
                    };
                    let m_cell_hi = (page_idx + 1) * page_tokens - 1;
                    let m_blk_lo = m_cell_lo / m_blk_sz;
                    let m_blk_hi = (m_cell_hi / m_blk_sz).min(total_mtp_blks);
                    let m_valid_bytes = m_blk_hi.saturating_sub(m_blk_lo) * idx_blk_bytes;
                    if m_valid_bytes > 0 {
                        let dst = self.seq_slots[seq_slot].mtp_idx_pooled.dev_ptr()
                            + (m_blk_lo * idx_blk_bytes) as u64;
                        self.rt.copy_htod_slice_async(
                            dst,
                            &blob[mtp_idx_off..mtp_idx_off + m_valid_bytes],
                            stream,
                        )?;
                    }
                }
            }
            if self.has_mtp_qsa_indexer() {
                let used_m_bytes = total_mtp_blks * self.meta.qsa_idx_dim * 4;
                let cap = self.seq_slots[seq_slot].mtp_idx_pooled.len();
                if cap > used_m_bytes {
                    self.rt.memset_async(
                        self.seq_slots[seq_slot].mtp_idx_pooled.dev_ptr() + used_m_bytes as u64,
                        0,
                        cap - used_m_bytes,
                        stream,
                    )?;
                }
            }
        }

        let upload_buf_vec = |bufs: &[GpuBuffer], raw: &[u8]| -> Result<(), ModelError> {
            let mut cur = 0usize;
            for b in bufs {
                if !b.is_empty() {
                    self.rt
                        .copy_htod_slice_async(b.dev_ptr(), &raw[cur..cur + b.len()], stream)?;
                    cur += b.len();
                }
            }
            Ok(())
        };
        upload_buf_vec(&self.seq_slots[seq_slot].gdn_conv_states, sections[1])?;
        upload_buf_vec(&self.seq_slots[seq_slot].gdn_s_states, sections[2])?;
        upload_buf_vec(&self.seq_slots[seq_slot].qsa_idx_tails, sections[3])?;
        upload_buf_vec(&self.seq_slots[seq_slot].ple_hists, sections[4])?;
        if self.mtp.is_some() {
            let pend_len = self.seq_slots[seq_slot].mtp_pending_r.len();
            let tail_len = self.seq_slots[seq_slot].mtp_idx_tail.len();
            if pend_len > 0 {
                self.rt.copy_htod_slice_async(
                    self.seq_slots[seq_slot].mtp_pending_r.dev_ptr(),
                    &sections[5][..pend_len],
                    stream,
                )?;
            }
            if tail_len > 0 {
                self.rt.copy_htod_slice_async(
                    self.seq_slots[seq_slot].mtp_idx_tail.dev_ptr(),
                    &sections[5][pend_len..pend_len + tail_len],
                    stream,
                )?;
            }
        }
        if !self.seq_slots[seq_slot].ple_prev_tokens_dev.is_empty() {
            self.seq_slots[seq_slot]
                .ple_prev_tokens_dev
                .copy_from_slice_async(0, &restored_prev_tokens, stream)?;
        }
        self.rt.blocking_sync_compute()?;

        let slot = &mut self.seq_slots[seq_slot];
        slot.ple_prev_tokens_host = restored_prev_tokens;
        slot.rope_delta = rope_delta;
        slot.mtp_seq_len = mtp_seq_len;
        slot.mtp_has_pending_r = mtp_has_pending_r;
        slot.pending_pos3 = if state.token_count == 0 {
            [0, 0, 0]
        } else {
            pending_pos3
        };
        slot.pending_draft_anchor = None;
        slot.seq_len = state.token_count;
        Ok(state.token_count)
    }
}

fn spec_next_unit_f32(state: &mut u64) -> f32 {
    let mut x = *state;
    if x == 0 {
        x = 0x9e37_79b9_7f4a_7c15;
    }
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    let hi = (x.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 40) as u32;
    (hi as f32) / ((1u32 << 24) as f32)
}

fn sample_spec_logits_row(
    row: &[f32],
    temperature: f32,
    top_p: f32,
    banned_tokens: &[u32],
    rng_state: &mut u64,
) -> (u32, f32) {
    let (argmax, raw_pmax) = compute_argmax_and_pmax(row, banned_tokens);
    if temperature <= 0.0 || !temperature.is_finite() || row.is_empty() {
        return (argmax, raw_pmax);
    }
    let max_val = row
        .get(argmax as usize)
        .copied()
        .unwrap_or(f32::NEG_INFINITY);
    if !max_val.is_finite() {
        return (argmax, raw_pmax);
    }
    let inv_t = 1.0f32 / temperature;
    let cutoff = max_val - 20.0 * temperature;
    let is_banned = |idx: usize| -> bool {
        u32::try_from(idx)
            .ok()
            .is_some_and(|id| banned_tokens.contains(&id))
    };
    let mut probs: Vec<(u32, f32)> = Vec::with_capacity(128);
    let mut sum_p = 0.0f64;
    for (idx, &v) in row.iter().enumerate() {
        if v < cutoff || !v.is_finite() {
            continue;
        }
        if !banned_tokens.is_empty() && is_banned(idx) {
            continue;
        }
        let w = ((v - max_val) * inv_t).exp();
        if w > 0.0 && w.is_finite() {
            probs.push((idx as u32, w));
            sum_p += w as f64;
        }
    }
    if probs.is_empty() || sum_p <= 0.0 || !sum_p.is_finite() {
        return (argmax, raw_pmax);
    }
    let inv_sum = (1.0 / sum_p) as f32;
    for (_, w) in &mut probs {
        *w *= inv_sum;
    }
    if top_p > 0.0 && top_p < 1.0 && probs.len() > 1 {
        probs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        let mut cum = 0.0f64;
        let mut keep = 0usize;
        for &(_, w) in &probs {
            cum += w as f64;
            keep += 1;
            if cum >= top_p as f64 {
                break;
            }
        }
        probs.truncate(keep.max(1));
        let norm: f64 = probs.iter().map(|&(_, w)| w as f64).sum();
        if norm > 0.0 {
            let inv_n = (1.0 / norm) as f32;
            for (_, w) in &mut probs {
                *w *= inv_n;
            }
        }
    }
    let u = spec_next_unit_f32(rng_state);
    let mut acc = 0.0f32;
    for &(tok, w) in &probs {
        acc += w;
        if u <= acc {
            return (tok, raw_pmax);
        }
    }
    (probs.last().map_or(argmax, |&(t, _)| t), raw_pmax)
}

impl SpeculativeBackend for HybridMoeGgufModel {
    fn max_draft_depth(&self) -> usize {
        if self.mtp.is_some() {
            MAX_SPEC_DRAFT_DEPTH
        } else {
            0
        }
    }

    fn owns_kv_cache(&self) -> bool {
        true
    }

    fn draft_proposal(
        &mut self,
        seq_slot: usize,
        last_token: u32,
        depth: usize,
    ) -> Result<DraftProposal, ModelError> {
        self.ensure_not_demoted()?;
        if seq_slot >= self.seq_slots.len() {
            return Err(ModelError::InvalidConfig(format!(
                "seq_slot {seq_slot} out of bounds ({})",
                self.seq_slots.len()
            )));
        }
        if self.mtp.is_none() {
            return Err(ModelError::InvalidConfig(
                "HybridMoeGgufModel has no nextn MTP head".into(),
            ));
        }
        self.seq_slots[seq_slot].pending_draft_anchor = Some(last_token);
        let cap = depth.min(self.max_draft_depth());
        if cap == 0 {
            return Ok(DraftProposal::Chain {
                tokens: Vec::new(),
                proposal_probs: Some(Vec::new()),
            });
        }
        let (tokens, conf) = self.run_mtp_draft_chain(seq_slot, last_token, cap)?;
        Ok(DraftProposal::Chain {
            tokens,
            proposal_probs: Some(conf),
        })
    }

    fn verify_proposal(
        &mut self,
        seq_slot: usize,
        proposal: &DraftProposal,
        temperature: f32,
        top_p: f32,
        banned_tokens: &[u32],
    ) -> Result<VerifyOutcome, ModelError> {
        self.ensure_not_demoted()?;
        if seq_slot >= self.seq_slots.len() {
            return Err(ModelError::InvalidConfig(format!(
                "seq_slot {seq_slot} out of bounds ({})",
                self.seq_slots.len()
            )));
        }
        if self.mtp.is_none() {
            return Err(ModelError::InvalidConfig(
                "HybridMoeGgufModel has no nextn MTP head".into(),
            ));
        }
        let anchor = match proposal {
            DraftProposal::Tree { tokens, depths, .. }
                if depths.first() == Some(&0) && !tokens.is_empty() =>
            {
                self.seq_slots[seq_slot].pending_draft_anchor = None;
                tokens[0]
            }
            _ => self.seq_slots[seq_slot]
                .pending_draft_anchor
                .take()
                .ok_or_else(|| {
                    ModelError::InvalidConfig(
                        "verify_proposal requires prior draft_proposal anchor".into(),
                    )
                })?,
        };
        let chain = tree_primary_chain(proposal)?;
        let mut drafts = chain.tokens();
        if drafts.len() > MAX_SPEC_DRAFT_DEPTH {
            drafts = &drafts[..MAX_SPEC_DRAFT_DEPTH];
        }
        let d_len = drafts.len();
        if d_len == 0 {
            let step = self.decode_one(seq_slot, anchor, true)?;
            let row = step
                .logits_f32
                .as_deref()
                .ok_or_else(|| ModelError::InvalidConfig("missing anchor logits".into()))?;
            let (bonus, pm) = sample_spec_logits_row(
                row,
                temperature,
                top_p,
                banned_tokens,
                &mut self.spec_rng_state,
            );
            return Ok(VerifyOutcome {
                accepted_tokens: Vec::new(),
                bonus_token: bonus,
                p_max_values: vec![pm],
                expert_hits: step.expert_hits,
                expert_misses: step.expert_misses,
            });
        }

        let m = 1 + d_len;
        let mut verify_in = Vec::with_capacity(m);
        verify_in.push(anchor);
        verify_in.extend_from_slice(drafts);

        let pos0 = self.seq_slots[seq_slot].seq_len;
        self.rt.bind_current_thread()?;
        self.take_verify_snapshot(seq_slot)?;
        let (verify_out, verify_routed) =
            match self.forward_tokens_mode(seq_slot, &verify_in, 2, false, false) {
                Ok(res) => res,
                Err(e) => {
                    let _ = self.rt.blocking_sync_compute();
                    let _ = self.restore_verify_snapshot(seq_slot, pos0, pos0);
                    let _ = self.rt.blocking_sync_compute();
                    return Err(e);
                }
            };

        let vocab = self.meta.model_config.vocab_size;
        let mut accepted_tokens = Vec::with_capacity(d_len);
        let mut p_max_values = Vec::with_capacity(m);
        let mut bonus_token = 0u32;
        let mut diverged = false;
        for (k, &draft_tok) in drafts.iter().enumerate() {
            let row = &self.host_logits[k * vocab..(k + 1) * vocab];
            let (pick, pm) = sample_spec_logits_row(
                row,
                temperature,
                top_p,
                banned_tokens,
                &mut self.spec_rng_state,
            );
            p_max_values.push(pm);
            if pick == draft_tok {
                accepted_tokens.push(draft_tok);
            } else {
                bonus_token = pick;
                diverged = true;
                break;
            }
        }
        if !diverged {
            let row = &self.host_logits[d_len * vocab..(d_len + 1) * vocab];
            let (pick, pm) = sample_spec_logits_row(
                row,
                temperature,
                top_p,
                banned_tokens,
                &mut self.spec_rng_state,
            );
            bonus_token = pick;
            p_max_values.push(pm);
        }

        let n_keep = 1 + accepted_tokens.len();
        if n_keep == m {
            let verify_pos3 = if self.meta.arch_kind == HybridArchKind::Qwen4Exp
                && self.seq_slots[seq_slot].rope_delta != 0
            {
                let d = self.seq_slots[seq_slot].rope_delta;
                let mut v = Vec::with_capacity(m * 3);
                for k in 0..m {
                    let p = ((pos0 + k) as i32).saturating_add(d);
                    v.extend_from_slice(&[p, p, p]);
                }
                Some(v)
            } else {
                None
            };
            let commit_res: Result<(), ModelError> = (|| {
                self.commit_mtp_after_trunk_chunk(
                    seq_slot,
                    &verify_in,
                    &[],
                    0,
                    verify_pos3.as_deref(),
                )?;
                self.rt.blocking_sync_compute()?;
                self.record_deferred_lfu_promotions(&verify_routed, m)?;
                Ok(())
            })();
            if let Err(e) = commit_res {
                let _ = self.rt.blocking_sync_compute();
                let _ = self.restore_verify_snapshot(seq_slot, pos0, pos0);
                let _ = self.rt.blocking_sync_compute();
                return Err(e);
            }
        } else {
            let replay_res: Result<(), ModelError> = (|| {
                self.restore_verify_snapshot(seq_slot, pos0, pos0 + n_keep)?;
                let _ = self.forward_tokens_mode(seq_slot, &verify_in[..n_keep], 3, true, true)?;
                Ok(())
            })();
            if let Err(e) = replay_res {
                let _ = self.rt.blocking_sync_compute();
                let _ = self.restore_verify_snapshot(seq_slot, pos0, pos0);
                let _ = self.rt.blocking_sync_compute();
                return Err(e);
            }
        }

        Ok(VerifyOutcome {
            accepted_tokens,
            bonus_token,
            p_max_values,
            expert_hits: verify_out.expert_hits,
            expert_misses: verify_out.expert_misses,
        })
    }
}

impl VramShrinkable for HybridMoeGgufModel {
    fn shrink_vram_bytes(&mut self, target_bytes: usize) -> Result<usize, ModelError> {
        if target_bytes == 0 || self.is_demoted.load(Ordering::Acquire) || self.num_moe_layers == 0
        {
            return Ok(0);
        }
        self.quiesce_all_streams()?;
        self.invalidate_all_graphs();
        let slab_bytes = self.expert_vmm.slab_bytes();
        let sbs_per_slab = (slab_bytes / self.expert_sb_bytes.max(1)).max(1);
        let mapped_slabs = self.expert_vmm.mapped_slabs();
        if mapped_slabs == 0 {
            return Ok(0);
        }
        let drop_slabs = target_bytes.div_ceil(slab_bytes).min(mapped_slabs);
        let keep_slabs = mapped_slabs - drop_slabs;
        let raw_keep_sbs = keep_slabs * sbs_per_slab;
        let keep_sbs = if self.expert_blob_bytes > self.expert_sb_bytes && self.expert_sb_bytes > 0
        {
            let sbs_per_slot = self.expert_blob_bytes.div_ceil(self.expert_sb_bytes).max(1);
            (raw_keep_sbs / sbs_per_slot) * sbs_per_slot
        } else {
            raw_keep_sbs
        };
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
        let cap_slabs = self.elastic_cap_slabs.min(self.expert_vmm.slab_count());
        if self.expert_vmm.mapped_slabs() >= cap_slabs {
            return Ok(0);
        }
        self.rt.bind_current_thread()?;
        let slab_bytes = self.expert_vmm.slab_bytes();
        let mut added = 0usize;
        for idx in 0..self.expert_vmm.slab_count() {
            if added >= target_bytes || self.expert_vmm.mapped_slabs() >= cap_slabs {
                break;
            }
            if !self.expert_vmm.is_slab_mapped(idx) {
                match self.expert_vmm.map_slab(idx) {
                    Ok(_) => added = added.saturating_add(slab_bytes),
                    Err(CudaError::OutOfArena) => break,
                    Err(e) => return Err(ModelError::Cuda(e)),
                }
            }
        }
        if added > 0 {
            self.invalidate_all_graphs();
            self.initial_expert_slabs = self
                .initial_expert_slabs
                .max(self.expert_vmm.mapped_slabs());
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
            + self.slot_bt_buf.len()
            + self.kv_pool.vmm.mapped_bytes()
            + seq_vram
    }

    fn vram_elastic_bytes(&self) -> usize {
        if self.is_demoted.load(Ordering::Acquire) {
            return 0;
        }
        self.expert_vmm.mapped_bytes()
    }

    fn has_unmapped_elastic_vram(&self) -> bool {
        if self.is_demoted.load(Ordering::Acquire) || self.num_moe_layers == 0 {
            return false;
        }
        let cap_slabs = self.elastic_cap_slabs.min(self.expert_vmm.slab_count());
        if self.expert_vmm.mapped_slabs() >= cap_slabs {
            return false;
        }
        let max_slots = self
            .expert_cache_slots_cap
            .unwrap_or(self.num_moe_layers * self.meta.num_experts);
        if self.expert_cache.total_slots() >= max_slots {
            return false;
        }
        let snap = self.vram_broker.snapshot();
        snap.free_physical_slabs > 0 || snap.total_physical_slabs < self.vram_broker.max_slabs()
    }
}

impl WarmRamStandby for HybridMoeGgufModel {
    fn demote_to_warm_ram(&mut self) -> Result<usize, ModelError> {
        if self.is_demoted.load(Ordering::Acquire) {
            return Ok(0);
        }
        let before = self.vram_used_bytes();
        self.quiesce_all_streams()?;
        self.invalidate_all_graphs();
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
        self.slot_bt_buf = GpuBuffer::empty(&self.rt);
        self.dense_buf = GpuBuffer::empty(&self.rt);
        self.park_staging = None;
        self.evict_vision_cache();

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
                let (planner, _, _, _, _, _, _, _) = plan_dense_and_experts(&gguf, &self.meta)?;
                let _ = planner.upload_to_vram(&self.rt, new_dense)?;
            }

            if let Some(ref mut ple) = self.ple_state {
                ple.upload_meta_buffers(&self.rt)?;
            }

            self.kv_pool.remap_initial(&self.rt)?;
            let max_pages = self.kv_pool.max_pages_total.max(1);
            let max_toks = self.scratch.max_tokens;
            let new_scratch = HybridScratch::alloc(&self.rt, &self.meta, max_toks, max_pages)?;
            let n_bt_slots = self.meta.total_attn_slots().max(1);
            let slot_bt_bytes = align_up(
                self.seq_slots.len().max(1) * n_bt_slots * max_pages * 4,
                256,
            );
            let new_slot_bt_buf =
                GpuBuffer::alloc_zeroed(&self.rt, slot_bt_bytes, self.rt.compute_stream)?;
            let mut rebuilt_slots = Vec::with_capacity(self.seq_slots.len());
            for _ in 0..self.seq_slots.len() {
                rebuilt_slots.push(HybridSeqSlot::alloc(&self.rt, &self.meta)?);
            }

            let new_moe_state = if self.num_moe_layers > 0 {
                let slab_bytes = self.expert_vmm.slab_bytes();
                let sbs_per_slab = (slab_bytes / self.expert_sb_bytes.max(1)).max(1);
                let mut mapped_slabs = 0usize;
                for idx in 0..self.initial_expert_slabs.min(self.elastic_cap_slabs) {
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
            if let Some(ref mut mtp) = self.mtp {
                *mtp = mtp.rebase(old_dense, new_dense);
            }
            self.dense_slab = new_dense;
            self.dense_buf = new_dense_buf;
            self.scratch = new_scratch;
            self.slot_bt_buf = new_slot_bt_buf;
            self.seq_slots = rebuilt_slots;
            self.decode_graphs.invalidate_all();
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
            self.slot_bt_buf = GpuBuffer::empty(&self.rt);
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
        self._host_broker_reg = None;
        for mut batch in self.in_flight_promotions.drain(..) {
            let _ = batch.event.synchronize();
            batch.leases.clear();
        }
        let _ = self.rt.bind_current_thread();
        let _ = self.promo_stream.synchronize();
        let _ = self.rt.blocking_sync_side();
        let _ = self.rt.blocking_sync_copy();
        let _ = self.rt.blocking_sync_compute();
        self.decode_graphs.invalidate_all();
        self.park_staging = None;
        self.evict_vision_cache();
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
            253 => "<|image_pad|>".to_string(),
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

fn compute_mtp_trunk_chunk_pos3(
    had_pending: bool,
    prev_pending_pos3: [i32; 3],
    start_pos: usize,
    m: usize,
    rope_delta: i32,
    chunk_pos3: Option<&[i32]>,
) -> (Option<Vec<i32>>, [i32; 3]) {
    debug_assert!(m >= 1);
    if had_pending {
        if let Some(p3) = chunk_pos3 {
            let mut step_pos3 = Vec::with_capacity(m * 3);
            step_pos3.extend_from_slice(&prev_pending_pos3);
            if m >= 2 {
                step_pos3.extend_from_slice(&p3[..(m - 1) * 3]);
            }
            let new_pending = [p3[(m - 1) * 3], p3[(m - 1) * 3 + 1], p3[(m - 1) * 3 + 2]];
            (Some(step_pos3), new_pending)
        } else {
            let last_pos_1d = (start_pos + m) as i32;
            let last_p = last_pos_1d.saturating_add(rope_delta).max(0);
            let new_pending = [last_p, last_p, last_p];
            let start_p = (start_pos as i32).saturating_add(rope_delta).max(0);
            if prev_pending_pos3 != [start_p, start_p, start_p] || rope_delta != 0 {
                let mut step_pos3 = Vec::with_capacity(m * 3);
                step_pos3.extend_from_slice(&prev_pending_pos3);
                for j in 1..m {
                    let pj = ((start_pos + j) as i32).saturating_add(rope_delta).max(0);
                    step_pos3.extend_from_slice(&[pj, pj, pj]);
                }
                (Some(step_pos3), new_pending)
            } else {
                (None, new_pending)
            }
        }
    } else if let Some(p3) = chunk_pos3 {
        let new_pending = [p3[(m - 1) * 3], p3[(m - 1) * 3 + 1], p3[(m - 1) * 3 + 2]];
        let step_pos3 = if m >= 2 {
            Some(p3[..(m - 1) * 3].to_vec())
        } else {
            None
        };
        (step_pos3, new_pending)
    } else {
        let last_pos_1d = (m - 1) as i32;
        let last_p = last_pos_1d.saturating_add(rope_delta).max(0);
        let new_pending = [last_p, last_p, last_p];
        let step_pos3 = if m >= 2 && rope_delta != 0 {
            let mut v = Vec::with_capacity((m - 1) * 3);
            for j in 0..(m - 1) {
                let pj = (j as i32).saturating_add(rope_delta).max(0);
                v.extend_from_slice(&[pj, pj, pj]);
            }
            Some(v)
        } else {
            None
        };
        (step_pos3, new_pending)
    }
}

fn compute_mtp_draft_step_pos3(
    step: usize,
    mtp_pos: usize,
    pending_pos3: [i32; 3],
    rope_delta: i32,
) -> [i32; 3] {
    if step == 0 {
        pending_pos3
    } else {
        let p = (mtp_pos as i32).saturating_add(rope_delta).max(0);
        [p, p, p]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::EncodedMedia;
    use caldera_cuda::{SharedDeviceRuntime, VramBrokerConfig};
    use caldera_hal::{HardwareCaps, HostMemoryBrokerConfig};
    use std::sync::atomic::AtomicU64;

    static HYB_UNIT_SEQ: AtomicU64 = AtomicU64::new(1);

    struct HybUnitDir {
        path: PathBuf,
    }

    impl HybUnitDir {
        fn new(tag: &str) -> Self {
            let seq = HYB_UNIT_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "caldera_hybrid_moe_unit_{tag}_{}_{seq}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).unwrap();
            Self { path }
        }
    }

    impl Drop for HybUnitDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    fn make_unit_shared_rt(
        budget_bytes: usize,
        slab_bytes: usize,
    ) -> Option<Arc<SharedDeviceRuntime>> {
        let srt = SharedDeviceRuntime::new_lazy(
            0,
            VramBrokerConfig {
                budget_bytes: Some(budget_bytes),
                headroom_bytes: 0,
                slab_bytes,
                enforce_live_headroom: false,
            },
            None,
        );
        srt.runtime().ok()?;
        Some(srt)
    }

    fn unit_bf16_round(v: f32) -> f32 {
        bf16_to_f32(f32_to_bf16(v))
    }

    fn unit_rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
        let sq: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let inv = (((sq / (x.len() as f64)) as f32) + eps).sqrt().recip();
        x.iter()
            .zip(w.iter())
            .map(|(&xi, &wi)| xi * inv * wi)
            .collect()
    }

    fn unit_rope_neox(v: &mut [f32], pos: usize, theta: f32) {
        let hd = v.len();
        let half = hd / 2;
        for d in 0..half {
            let freq = theta.powf(-(2.0 * (d as f32)) / (hd as f32));
            let ang = (pos as f32) * freq;
            let (sn, cs) = ang.sin_cos();
            let v0 = v[d];
            let v1 = v[d + half];
            v[d] = v0 * cs - v1 * sn;
            v[d + half] = v1 * cs + v0 * sn;
        }
    }

    fn unit_matvec_bf16(w_f32: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; rows];
        for (r, out_r) in out.iter_mut().enumerate() {
            let row = &w_f32[r * cols..(r + 1) * cols];
            let acc: f64 = row
                .iter()
                .zip(x.iter())
                .map(|(&wi, &xi)| (wi as f64) * (xi as f64))
                .sum();
            *out_r = acc as f32;
        }
        out
    }

    fn unit_cos_and_max_abs(a: &[f32], b: &[f32]) -> (f64, f32) {
        assert_eq!(a.len(), b.len());
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        let mut mx = 0.0f32;
        for (&x, &y) in a.iter().zip(b.iter()) {
            assert!(x.is_finite() && y.is_finite());
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
            mx = mx.max((x - y).abs());
        }
        let cos = if na > 0.0 && nb > 0.0 {
            dot / (na * nb).sqrt()
        } else {
            1.0
        };
        (cos, mx)
    }

    #[test]
    fn unit_gguf_expert_disk_fallback_batch_read_and_short_read_rejection() {
        let dir = HybUnitDir::new("disk_fallback_short_read");
        let gu_path = dir.path.join("gate_up.bin");
        let dn_path = dir.path.join("down.bin");

        let h = 32usize;
        let eff = 32usize;
        let n_exp = 3usize;
        let gate_bytes = eff * (h / 32) * 34;
        let down_bytes = h * (eff / 32) * 34;
        let up_offset = align_up(gate_bytes, TENSOR_ALIGN);
        let down_offset = align_up(up_offset + gate_bytes, TENSOR_ALIGN);
        let blob_bytes = align_up(down_offset + down_bytes, TENSOR_ALIGN);
        assert!(up_offset > gate_bytes);

        let gu_total = n_exp * 2 * gate_bytes;
        let dn_total = n_exp * down_bytes;
        let gu_data: Vec<u8> = (0..gu_total).map(|i| ((i * 13 + 5) & 0xff) as u8).collect();
        let dn_data: Vec<u8> = (0..dn_total)
            .map(|i| ((i * 29 + 11) & 0xff) as u8)
            .collect();
        std::fs::write(&gu_path, &gu_data).unwrap();
        std::fs::write(&dn_path, &dn_data).unwrap();

        let spec = LayerExpertDiskSpec {
            hidden_size: h,
            ff_size: eff,
            stored_gate_up_fmt: Sm89MoeWeightFormat::Q8_0,
            stored_down_fmt: Sm89MoeWeightFormat::Q8_0,
            gate_bytes_stored: gate_bytes,
            down_bytes_stored: down_bytes,
            up_offset,
            down_offset,
            blob_bytes,
            gate_up: GateUpDiskSpec::Fused {
                path: gu_path.clone(),
                base_offset: 0,
                expert_bytes: 2 * gate_bytes,
                wf: WeightFormat::Q8_0,
            },
            down_path: dn_path.clone(),
            down_base_offset: 0,
            down_expert_bytes: down_bytes,
            down_wf: WeightFormat::Q8_0,
        };
        let uring = SharedUringDiskFallback::new_arc().unwrap();
        let fb = GgufExpertDiskFallback::new(vec![spec], n_exp, uring);

        let mut single0 = vec![0u8; blob_bytes];
        let mut single2 = vec![0u8; blob_bytes];
        assert_eq!(fb.read_expert(0, 0, &mut single0).unwrap(), blob_bytes);
        assert_eq!(fb.read_expert(0, 2, &mut single2).unwrap(), blob_bytes);

        let mut batch0 = vec![0xabu8; blob_bytes];
        let mut batch2 = vec![0xcdu8; blob_bytes];
        {
            let mut reqs: [(usize, &mut [u8]); 2] = [(0, &mut batch0), (2, &mut batch2)];
            let got = fb.read_experts_batch(0, &mut reqs).unwrap();
            assert_eq!(got, 2 * blob_bytes);
        }
        assert_eq!(batch0, single0);
        assert_eq!(batch2, single2);

        let mut multi0 = vec![0x11u8; blob_bytes];
        let mut multi2 = vec![0x22u8; blob_bytes];
        {
            let mut reqs: [(usize, usize, &mut [u8]); 2] =
                [(0, 0, &mut multi0), (0, 2, &mut multi2)];
            let got = fb.read_experts_multi_layer(&mut reqs).unwrap();
            assert_eq!(got, 2 * blob_bytes);
        }
        assert_eq!(multi0, single0);
        assert_eq!(multi2, single2);

        std::fs::write(&dn_path, &dn_data[..dn_data.len() - 16]).unwrap();
        let mut short0 = vec![0u8; blob_bytes];
        let mut short2 = vec![0u8; blob_bytes];
        let mut bad_reqs: [(usize, &mut [u8]); 2] = [(0, &mut short0), (2, &mut short2)];
        let err = fb.read_experts_batch(0, &mut bad_reqs);
        assert!(err.is_err());
    }

    #[test]
    fn unit_hybrid_moe_gqa_sliding_window_prefill_decode_and_graph_parity() {
        let Some(srt) = make_unit_shared_rt(64 << 20, 2 << 20) else {
            return;
        };
        let rt = srt.runtime().unwrap();
        let sm89 = srt.sm89_kernels().unwrap();
        let sm89_moe = srt.sm89_moe_kernels().unwrap();
        let gemm = srt.gemm_backend().unwrap();
        let broker = srt.vram_broker().unwrap();
        let caps = HardwareCaps::detect();
        let bell = SharedMoeBell::from_topology(&caps.cpu).unwrap();

        let h = 64usize;
        let vocab = 64usize;
        let nq = 2usize;
        let nkv = 1usize;
        let hd = 32usize;
        let n_exp = 2usize;
        let top_k = 1usize;
        let eff = 64usize;
        let eps = 1e-6f32;
        let theta = 10_000.0f32;

        let mut rng = 0x2026_1226_7108u64;
        let mk_bf16_mat = |rows: usize, cols: usize, sc: f32, r: &mut u64| -> (Vec<u8>, Vec<f32>) {
            let mut raw = Vec::with_capacity(rows * cols * 2);
            let mut f = Vec::with_capacity(rows * cols);
            for _ in 0..(rows * cols) {
                let b = f32_to_bf16(synth_lcg_f32(r) * sc);
                raw.extend_from_slice(&b.to_le_bytes());
                f.push(bf16_to_f32(b));
            }
            (raw, f)
        };
        let mk_bf16_norm = |len: usize, r: &mut u64| -> (Vec<u8>, Vec<f32>) {
            let mut raw = Vec::with_capacity(len * 2);
            let mut f = Vec::with_capacity(len);
            for _ in 0..len {
                let b = f32_to_bf16(1.0 + synth_lcg_f32(r) * 0.15);
                raw.extend_from_slice(&b.to_le_bytes());
                f.push(bf16_to_f32(b));
            }
            (raw, f)
        };
        let mk_f32_mat = |rows: usize, cols: usize, sc: f32, r: &mut u64| -> (Vec<u8>, Vec<f32>) {
            let mut raw = Vec::with_capacity(rows * cols * 4);
            let mut f = Vec::with_capacity(rows * cols);
            for _ in 0..(rows * cols) {
                let v = synth_lcg_f32(r) * sc;
                raw.extend_from_slice(&v.to_le_bytes());
                f.push(v);
            }
            (raw, f)
        };

        let (emb_raw, emb_f) = mk_bf16_mat(vocab, h, 0.35, &mut rng);
        let (on_raw, on_f) = mk_bf16_norm(h, &mut rng);
        let (lm_raw, lm_f) = mk_bf16_mat(vocab, h, 0.25, &mut rng);
        let (an_raw, an_f) = mk_bf16_norm(h, &mut rng);
        let (fn_raw, fn_f) = mk_bf16_norm(h, &mut rng);
        let (q_raw, q_f) = mk_bf16_mat(nq * hd, h, 0.35, &mut rng);
        let (k_raw, k_f) = mk_bf16_mat(nkv * hd, h, 0.35, &mut rng);
        let (v_raw, v_f) = mk_bf16_mat(nkv * hd, h, 0.45, &mut rng);
        let (o_raw, o_f) = mk_bf16_mat(h, nq * hd, 0.35, &mut rng);
        let (qn_raw, qn_f) = mk_bf16_norm(hd, &mut rng);
        let (kn_raw, kn_f) = mk_bf16_norm(hd, &mut rng);
        let (rt_raw, rt_f) = mk_f32_mat(n_exp, h, 0.2, &mut rng);

        let mut gate_exps_raw = Vec::new();
        let mut up_exps_raw = Vec::new();
        let mut down_exps_raw = Vec::new();
        let mut gate_exps_f = Vec::new();
        let mut up_exps_f = Vec::new();
        let mut down_exps_f = Vec::new();
        for _ in 0..n_exp {
            let (gr, gf) = mk_bf16_mat(eff, h, 0.2, &mut rng);
            let (ur, uf) = mk_bf16_mat(eff, h, 0.2, &mut rng);
            let (dr, df) = mk_bf16_mat(h, eff, 0.2, &mut rng);
            gate_exps_raw.extend_from_slice(&gr);
            up_exps_raw.extend_from_slice(&ur);
            down_exps_raw.extend_from_slice(&dr);
            gate_exps_f.push(gf);
            up_exps_f.push(uf);
            down_exps_f.push(df);
        }

        let dir = HybUnitDir::new("gqa_sliding_window");
        let write_variant = |fname: &str, sw: Option<u32>| -> PathBuf {
            let vocab_tokens: Vec<String> = (0..vocab).map(|i| format!("t{i}")).collect();
            let empty_merges: Vec<String> = Vec::new();
            let mut kvs: Vec<(&str, GgufValueType, Vec<u8>)> = vec![
                (
                    "general.architecture",
                    GgufValueType::String,
                    synth_kv_str("qwen3moe"),
                ),
                (
                    "general.name",
                    GgufValueType::String,
                    synth_kv_str("unit-sw-qwen3moe"),
                ),
                (
                    "qwen3moe.embedding_length",
                    GgufValueType::U32,
                    (h as u32).to_le_bytes().to_vec(),
                ),
                (
                    "qwen3moe.block_count",
                    GgufValueType::U32,
                    1u32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen3moe.vocab_size",
                    GgufValueType::U32,
                    (vocab as u32).to_le_bytes().to_vec(),
                ),
                (
                    "qwen3moe.context_length",
                    GgufValueType::U32,
                    128u32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen3moe.attention.head_count",
                    GgufValueType::U32,
                    (nq as u32).to_le_bytes().to_vec(),
                ),
                (
                    "qwen3moe.attention.head_count_kv",
                    GgufValueType::U32,
                    (nkv as u32).to_le_bytes().to_vec(),
                ),
                (
                    "qwen3moe.attention.key_length",
                    GgufValueType::U32,
                    (hd as u32).to_le_bytes().to_vec(),
                ),
                (
                    "qwen3moe.attention.layer_norm_rms_epsilon",
                    GgufValueType::F32,
                    eps.to_le_bytes().to_vec(),
                ),
                (
                    "qwen3moe.rope.freq_base",
                    GgufValueType::F32,
                    theta.to_le_bytes().to_vec(),
                ),
                (
                    "qwen3moe.expert_count",
                    GgufValueType::U32,
                    (n_exp as u32).to_le_bytes().to_vec(),
                ),
                (
                    "qwen3moe.expert_used_count",
                    GgufValueType::U32,
                    (top_k as u32).to_le_bytes().to_vec(),
                ),
                (
                    "qwen3moe.expert_feed_forward_length",
                    GgufValueType::U32,
                    (eff as u32).to_le_bytes().to_vec(),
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
            ];
            if let Some(w) = sw {
                kvs.push((
                    "qwen3moe.attention.sliding_window",
                    GgufValueType::U32,
                    w.to_le_bytes().to_vec(),
                ));
            }
            let tensors: Vec<(&str, Vec<u64>, u32, Vec<u8>)> = vec![
                (
                    "token_embd.weight",
                    vec![h as u64, vocab as u64],
                    30,
                    emb_raw.clone(),
                ),
                ("output_norm.weight", vec![h as u64], 30, on_raw.clone()),
                (
                    "output.weight",
                    vec![h as u64, vocab as u64],
                    30,
                    lm_raw.clone(),
                ),
                ("blk.0.attn_norm.weight", vec![h as u64], 30, an_raw.clone()),
                ("blk.0.ffn_norm.weight", vec![h as u64], 30, fn_raw.clone()),
                (
                    "blk.0.attn_q.weight",
                    vec![h as u64, (nq * hd) as u64],
                    30,
                    q_raw.clone(),
                ),
                (
                    "blk.0.attn_k.weight",
                    vec![h as u64, (nkv * hd) as u64],
                    30,
                    k_raw.clone(),
                ),
                (
                    "blk.0.attn_v.weight",
                    vec![h as u64, (nkv * hd) as u64],
                    30,
                    v_raw.clone(),
                ),
                (
                    "blk.0.attn_output.weight",
                    vec![(nq * hd) as u64, h as u64],
                    30,
                    o_raw.clone(),
                ),
                (
                    "blk.0.attn_q_norm.weight",
                    vec![hd as u64],
                    30,
                    qn_raw.clone(),
                ),
                (
                    "blk.0.attn_k_norm.weight",
                    vec![hd as u64],
                    30,
                    kn_raw.clone(),
                ),
                (
                    "blk.0.ffn_gate_inp.weight",
                    vec![h as u64, n_exp as u64],
                    0,
                    rt_raw.clone(),
                ),
                (
                    "blk.0.ffn_gate_exps.weight",
                    vec![h as u64, eff as u64, n_exp as u64],
                    30,
                    gate_exps_raw.clone(),
                ),
                (
                    "blk.0.ffn_up_exps.weight",
                    vec![h as u64, eff as u64, n_exp as u64],
                    30,
                    up_exps_raw.clone(),
                ),
                (
                    "blk.0.ffn_down_exps.weight",
                    vec![eff as u64, h as u64, n_exp as u64],
                    30,
                    down_exps_raw.clone(),
                ),
            ];
            let p = dir.path.join(fname);
            std::fs::write(&p, synth_build_gguf(&kvs, &tensors)).unwrap();
            p
        };

        let cpu_forward = |tokens: &[u32], sw: Option<usize>| -> Vec<f32> {
            let mut k_cache: Vec<Vec<f32>> = Vec::new();
            let mut v_cache: Vec<Vec<f32>> = Vec::new();
            let scale = (hd as f32).sqrt().recip();
            let mut last_logits = vec![0.0f32; vocab];
            for (pos, &tok) in tokens.iter().enumerate() {
                let mut x = emb_f[(tok as usize) * h..(tok as usize + 1) * h].to_vec();
                let xn: Vec<f32> = unit_rms_norm(&x, &an_f, eps)
                    .into_iter()
                    .map(unit_bf16_round)
                    .collect();
                let mut qv: Vec<f32> = unit_matvec_bf16(&q_f, nq * hd, h, &xn)
                    .into_iter()
                    .map(unit_bf16_round)
                    .collect();
                let mut kv: Vec<f32> = unit_matvec_bf16(&k_f, nkv * hd, h, &xn)
                    .into_iter()
                    .map(unit_bf16_round)
                    .collect();
                let vv: Vec<f32> = unit_matvec_bf16(&v_f, nkv * hd, h, &xn)
                    .into_iter()
                    .map(unit_bf16_round)
                    .collect();
                for qh in 0..nq {
                    let sl = &mut qv[qh * hd..(qh + 1) * hd];
                    let nrm = unit_rms_norm(sl, &qn_f, eps);
                    sl.copy_from_slice(&nrm);
                    unit_rope_neox(sl, pos, theta);
                    for val in sl.iter_mut() {
                        *val = unit_bf16_round(*val);
                    }
                }
                for kh in 0..nkv {
                    let sl = &mut kv[kh * hd..(kh + 1) * hd];
                    let nrm = unit_rms_norm(sl, &kn_f, eps);
                    sl.copy_from_slice(&nrm);
                    unit_rope_neox(sl, pos, theta);
                    for val in sl.iter_mut() {
                        *val = unit_bf16_round(*val);
                    }
                }
                k_cache.push(kv);
                v_cache.push(vv);
                let kv_end = k_cache.len();
                let kv_start = match sw {
                    Some(w) if w > 0 && kv_end > w => kv_end - w,
                    _ => 0,
                };
                let mut attn_out = vec![0.0f32; nq * hd];
                for qh in 0..nq {
                    let kvh = qh / (nq / nkv);
                    let q_head = &qv[qh * hd..(qh + 1) * hd];
                    let scores: Vec<f32> = (kv_start..kv_end)
                        .map(|tp| {
                            let k_head = &k_cache[tp][kvh * hd..(kvh + 1) * hd];
                            let dot: f64 = q_head
                                .iter()
                                .zip(k_head.iter())
                                .map(|(&a, &b)| (a as f64) * (b as f64))
                                .sum();
                            (dot as f32) * scale
                        })
                        .collect();
                    let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let exps: Vec<f64> = scores.iter().map(|&s| ((s - mx) as f64).exp()).collect();
                    let sum_e: f64 = exps.iter().sum();
                    for d in 0..hd {
                        let mut acc = 0.0f64;
                        for (i, &ex) in exps.iter().enumerate() {
                            acc += ex * (v_cache[kv_start + i][kvh * hd + d] as f64);
                        }
                        attn_out[qh * hd + d] = unit_bf16_round((acc / sum_e) as f32);
                    }
                }
                let o_out = unit_matvec_bf16(&o_f, h, nq * hd, &attn_out);
                for d in 0..h {
                    x[d] += o_out[d];
                }
                let fn_in: Vec<f32> = unit_rms_norm(&x, &fn_f, eps)
                    .into_iter()
                    .map(unit_bf16_round)
                    .collect();
                let r_scores = unit_matvec_bf16(&rt_f, n_exp, h, &fn_in);
                let best_e = if r_scores[1] > r_scores[0] { 1 } else { 0 };
                let g_out = unit_matvec_bf16(&gate_exps_f[best_e], eff, h, &fn_in);
                let u_out = unit_matvec_bf16(&up_exps_f[best_e], eff, h, &fn_in);
                let act: Vec<f32> = g_out
                    .into_iter()
                    .zip(u_out)
                    .map(|(g, u)| {
                        let silu = g / (1.0 + (-g).exp());
                        unit_bf16_round(silu * u)
                    })
                    .collect();
                let ffn_out = unit_matvec_bf16(&down_exps_f[best_e], h, eff, &act);
                for d in 0..h {
                    x[d] += ffn_out[d];
                }
                if pos + 1 == tokens.len() {
                    let hn: Vec<f32> = unit_rms_norm(&x, &on_f, eps)
                        .into_iter()
                        .map(unit_bf16_round)
                        .collect();
                    last_logits = unit_matvec_bf16(&lm_f, vocab, h, &hn);
                }
            }
            last_logits
        };

        let sw_path = write_variant("sw4.gguf", Some(4));
        let full_path = write_variant("full.gguf", None);

        let open_m = |p: &Path| {
            HybridMoeGgufModel::open_gguf(
                Arc::clone(&rt),
                Arc::clone(&sm89),
                Arc::clone(&sm89_moe),
                Arc::clone(&gemm),
                p,
                HybridMoeLoadOptions {
                    max_ram_bytes: Some(64 << 20),
                    max_vram_arena_bytes: Some(8 << 20),
                    expert_cache_slots: Some(2),
                    kv_dtype: DType::Bf16,
                    max_context_len: 64,
                    vram_broker: Some(Arc::clone(&broker)),
                    shared_bell: Some(Arc::clone(&bell)),
                    shared_uring: None,
                    host_memory_broker: None,
                    mmproj_path: None,
                    max_slots: Some(2),
                },
            )
            .unwrap()
        };

        let mut m_sw = open_m(&sw_path);
        let mut m_full = open_m(&full_path);
        assert_eq!(m_sw.config().sliding_window, Some(4));
        assert_eq!(m_full.config().sliding_window, None);

        let seq8 = [3u32, 11, 27, 45, 8, 52, 19, 61];
        let gpu_sw8 = m_sw
            .prefill_chunk(0, &seq8, &[])
            .unwrap()
            .logits_f32
            .unwrap();
        let gpu_full8 = m_full
            .prefill_chunk(0, &seq8, &[])
            .unwrap()
            .logits_f32
            .unwrap();
        let cpu_sw8 = cpu_forward(&seq8, Some(4));
        let (_, diff_8) = unit_cos_and_max_abs(&gpu_sw8, &gpu_full8);
        assert!(
            diff_8 > 1e-3,
            "seq_len=8 sw=4 must differ from unwindowed, max_diff={diff_8}"
        );
        let (cos_8, max_8) = unit_cos_and_max_abs(&cpu_sw8, &gpu_sw8);
        assert!(
            cos_8 >= 0.9999 && max_8 < 1e-2,
            "seq_len=8 cos={cos_8} max={max_8}"
        );

        let dec_tok = 34u32;
        let mut seq9 = seq8.to_vec();
        seq9.push(dec_tok);
        let gpu_sw_graph = m_sw
            .decode_one(0, dec_tok, true)
            .unwrap()
            .logits_f32
            .unwrap();
        let gpu_full_graph = m_full
            .decode_one(0, dec_tok, true)
            .unwrap()
            .logits_f32
            .unwrap();
        assert!(m_sw.decode_graph_launches() >= 1);
        let cpu_sw9 = cpu_forward(&seq9, Some(4));
        let (_, diff_graph) = unit_cos_and_max_abs(&gpu_sw_graph, &gpu_full_graph);
        assert!(
            diff_graph > 1e-3,
            "CUDA Graph decode sw=4 must differ from unwindowed"
        );
        let (cos_9, max_9) = unit_cos_and_max_abs(&cpu_sw9, &gpu_sw_graph);
        assert!(
            cos_9 >= 0.9999 && max_9 < 1e-2,
            "graph decode cos={cos_9} max={max_9}"
        );

        m_sw.reset_seq(0).unwrap();
        m_full.reset_seq(0).unwrap();
        let seq12 = [3u32, 11, 27, 45, 8, 52, 19, 61, 34, 2, 49, 14];
        let gpu_sw12 = m_sw
            .prefill_chunk(0, &seq12, &[])
            .unwrap()
            .logits_f32
            .unwrap();
        let gpu_full12 = m_full
            .prefill_chunk(0, &seq12, &[])
            .unwrap()
            .logits_f32
            .unwrap();
        let cpu_sw12 = cpu_forward(&seq12, Some(4));
        let (_, diff_12) = unit_cos_and_max_abs(&gpu_sw12, &gpu_full12);
        assert!(
            diff_12 > 1e-3,
            "seq_len=12 prefill sw=4 must differ from unwindowed"
        );
        let (cos_12, max_12) = unit_cos_and_max_abs(&cpu_sw12, &gpu_sw12);
        assert!(
            cos_12 >= 0.9999 && max_12 < 1e-2,
            "seq_len=12 prefill cos={cos_12} max={max_12}"
        );
    }

    fn write_unit_qwen4exp_with_mtp_gguf(dir: &Path, seed: u64) -> PathBuf {
        let base_dir = dir.join("base");
        let base_p0 = write_synthetic_qwen4exp_sharded_gguf(&base_dir, seed).unwrap();
        let base_gguf = GgufFile::open(&base_p0).unwrap();

        let mut rng = seed ^ 0x9e37_79b9_1234_5678;
        let h = 256usize;
        let vocab = 256usize;
        let hc = 4usize;
        let hc_lr = 32usize;
        let hc_dim = hc * h;
        let n_exp = 8usize;
        let top_k = 2usize;
        let eff = 256usize;
        let sh_ff = 256usize;
        let qsa_nq = 4usize;
        let qsa_nkv = 2usize;
        let qsa_hd = 64usize;
        let qsa_idx_h = 2usize;
        let qsa_idx_d = 64usize;
        let qsa_compress = 4usize;
        let qsa_top_k = 8usize;
        let ple_hd = 128usize;

        let mut owned: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
        let mut names: Vec<String> = base_gguf.tensors.keys().cloned().collect();
        names.sort();
        for name in names {
            let tm = base_gguf.tensor_meta(&name).unwrap();
            let raw = base_gguf.read_tensor_bytes(&name).unwrap();
            let dims = tm.shape.iter().map(|&d| d as u64).collect();
            owned.push((name, dims, tm.ggml_type, raw));
        }

        let extra: Vec<(&str, Vec<u64>, u32, Vec<u8>)> = vec![
            (
                "blk.2.nextn.eh_proj.weight",
                vec![(2 * h) as u64, h as u64],
                8,
                synth_q8_0_bytes(h, 2 * h, 0.004, &mut rng),
            ),
            (
                "blk.2.nextn.enorm.weight",
                vec![h as u64],
                0,
                synth_f32_bytes(h, 1.0, 0.1, &mut rng),
            ),
            (
                "blk.2.nextn.hnorm.weight",
                vec![h as u64, hc as u64],
                0,
                synth_f32_bytes(hc_dim, 1.0, 0.1, &mut rng),
            ),
            (
                "blk.2.nextn.hc_head_norm.weight",
                vec![h as u64, hc as u64],
                0,
                synth_f32_bytes(hc_dim, 1.0, 0.1, &mut rng),
            ),
            (
                "blk.2.nextn.hc_head_down.weight",
                vec![hc_dim as u64, hc_lr as u64],
                30,
                synth_bf16_bytes(hc_lr * hc_dim, 0.06, &mut rng),
            ),
            (
                "blk.2.nextn.hc_head_up.weight",
                vec![hc_lr as u64, hc_dim as u64],
                30,
                synth_bf16_bytes(hc_dim * hc_lr, 0.08, &mut rng),
            ),
            (
                "blk.2.hc_attn_norm.weight",
                vec![hc_dim as u64],
                0,
                synth_f32_bytes(hc_dim, 1.0, 0.1, &mut rng),
            ),
            (
                "blk.2.hc_attn_down_inject.weight",
                vec![hc_dim as u64, (hc_lr + hc) as u64],
                30,
                synth_bf16_bytes((hc_lr + hc) * hc_dim, 0.06, &mut rng),
            ),
            (
                "blk.2.hc_attn_up.weight",
                vec![hc_lr as u64, hc_dim as u64],
                30,
                synth_bf16_bytes(hc_dim * hc_lr, 0.08, &mut rng),
            ),
            (
                "blk.2.hc_ffn_norm.weight",
                vec![hc_dim as u64],
                0,
                synth_f32_bytes(hc_dim, 1.0, 0.1, &mut rng),
            ),
            (
                "blk.2.hc_ffn_down_inject.weight",
                vec![hc_dim as u64, (hc_lr + hc) as u64],
                30,
                synth_bf16_bytes((hc_lr + hc) * hc_dim, 0.06, &mut rng),
            ),
            (
                "blk.2.hc_ffn_up.weight",
                vec![hc_lr as u64, hc_dim as u64],
                30,
                synth_bf16_bytes(hc_dim * hc_lr, 0.08, &mut rng),
            ),
            (
                "blk.2.attn_q.weight",
                vec![h as u64, (2 * qsa_nq * qsa_hd) as u64],
                8,
                synth_q8_0_bytes(2 * qsa_nq * qsa_hd, h, 0.002, &mut rng),
            ),
            (
                "blk.2.attn_k.weight",
                vec![h as u64, (qsa_nkv * qsa_hd) as u64],
                8,
                synth_q8_0_bytes(qsa_nkv * qsa_hd, h, 0.002, &mut rng),
            ),
            (
                "blk.2.attn_v.weight",
                vec![h as u64, (qsa_nkv * qsa_hd) as u64],
                8,
                synth_q8_0_bytes(qsa_nkv * qsa_hd, h, 0.002, &mut rng),
            ),
            (
                "blk.2.attn_output.weight",
                vec![(qsa_nq * qsa_hd) as u64, h as u64],
                8,
                synth_q8_0_bytes(h, qsa_nq * qsa_hd, 0.002, &mut rng),
            ),
            (
                "blk.2.attn_q_norm.weight",
                vec![qsa_hd as u64],
                0,
                synth_f32_bytes(qsa_hd, 1.0, 0.1, &mut rng),
            ),
            (
                "blk.2.attn_k_norm.weight",
                vec![qsa_hd as u64],
                0,
                synth_f32_bytes(qsa_hd, 1.0, 0.1, &mut rng),
            ),
            (
                "blk.2.indexer.q_proj.weight",
                vec![h as u64, (qsa_idx_h * qsa_idx_d) as u64],
                8,
                synth_q8_0_bytes(qsa_idx_h * qsa_idx_d, h, 0.002, &mut rng),
            ),
            (
                "blk.2.indexer.k_proj.weight",
                vec![h as u64, qsa_idx_d as u64],
                8,
                synth_q8_0_bytes(qsa_idx_d, h, 0.002, &mut rng),
            ),
            (
                "blk.2.indexer.q_norm.weight",
                vec![qsa_idx_d as u64],
                0,
                synth_f32_bytes(qsa_idx_d, 1.0, 0.1, &mut rng),
            ),
            (
                "blk.2.indexer.k_norm.weight",
                vec![qsa_idx_d as u64],
                0,
                synth_f32_bytes(qsa_idx_d, 1.0, 0.1, &mut rng),
            ),
            (
                "blk.2.ffn_gate.weight",
                vec![h as u64, sh_ff as u64],
                8,
                synth_q8_0_bytes(sh_ff, h, 0.002, &mut rng),
            ),
            (
                "blk.2.ffn_up.weight",
                vec![h as u64, sh_ff as u64],
                8,
                synth_q8_0_bytes(sh_ff, h, 0.002, &mut rng),
            ),
            (
                "blk.2.ffn_down.weight",
                vec![sh_ff as u64, h as u64],
                8,
                synth_q8_0_bytes(h, sh_ff, 0.002, &mut rng),
            ),
        ];
        for (n, d, t, b) in extra {
            owned.push((n.to_string(), d, t, b));
        }

        let vocab_tokens: Vec<String> = (0..vocab).map(|i| format!("t{i}")).collect();
        let empty_merges: Vec<String> = Vec::new();
        let kvs: Vec<(&str, GgufValueType, Vec<u8>)> = vec![
            (
                "general.architecture",
                GgufValueType::String,
                synth_kv_str("qwen4exp"),
            ),
            (
                "general.name",
                GgufValueType::String,
                synth_kv_str("unit-qwen4exp-mtp"),
            ),
            (
                "qwen4exp.embedding_length",
                GgufValueType::U32,
                (h as u64 as u32).to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.block_count",
                GgufValueType::U32,
                2u32.to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.nextn_predict_layers",
                GgufValueType::U32,
                1u32.to_le_bytes().to_vec(),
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
                1e-6f32.to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.rope.freq_base",
                GgufValueType::F32,
                10_000_000.0f32.to_le_bytes().to_vec(),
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
                256u32.to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.ssm.state_size",
                GgufValueType::U32,
                64u32.to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.ssm.time_step_rank",
                GgufValueType::U32,
                4u32.to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.ssm.group_count",
                GgufValueType::U32,
                2u32.to_le_bytes().to_vec(),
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
                synth_kv_u32_arr(&[0, qsa_compress as u32, qsa_compress as u32]),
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
                synth_kv_u64_arr(&[10007, 20011, 30013]),
            ),
            (
                "qwen4exp.ple.head_offsets",
                GgufValueType::Array,
                synth_kv_u64_arr(&[0, 64]),
            ),
            (
                "qwen4exp.ple.head_vocab_sizes",
                GgufValueType::Array,
                synth_kv_u64_arr(&[64, 64]),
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

        let refs: Vec<(&str, Vec<u64>, u32, Vec<u8>)> = owned
            .iter()
            .map(|(n, d, t, b)| (n.as_str(), d.clone(), *t, b.clone()))
            .collect();
        let out_path = dir.join("qwen4exp-mtp.gguf");
        std::fs::write(&out_path, synth_build_gguf(&kvs, &refs)).unwrap();
        out_path
    }

    #[test]
    fn unit_hybrid_moe_multimodal_mtp_mrope_pos3_park_restore_and_verify_rollback() {
        let img0_pos3 = [0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1];
        let (steps0, pend0) =
            compute_mtp_trunk_chunk_pos3(false, [0, 0, 0], 0, 4, 0, Some(&img0_pos3));
        let steps0 = steps0.unwrap();
        assert!(steps0.iter().all(|&c| c >= 0));
        assert!(pend0.iter().all(|&c| c >= 0));
        assert_eq!(steps0, vec![0, 0, 0, 0, 0, 1, 0, 1, 0]);
        assert_eq!(pend0, [0, 1, 1]);
        assert_eq!(compute_mtp_draft_step_pos3(0, 3, pend0, -2), [0, 1, 1]);
        assert_eq!(compute_mtp_draft_step_pos3(1, 4, pend0, -2), [2, 2, 2]);
        assert_eq!(compute_mtp_draft_step_pos3(2, 5, pend0, -2), [3, 3, 3]);

        let mut img10_pos3 = Vec::with_capacity(14 * 3);
        for t in 0..10i32 {
            img10_pos3.extend_from_slice(&[t, t, t]);
        }
        img10_pos3.extend_from_slice(&[10, 10, 10, 10, 10, 11, 10, 11, 10, 10, 11, 11]);
        let (steps10, pend10) =
            compute_mtp_trunk_chunk_pos3(false, [0, 0, 0], 0, 14, 0, Some(&img10_pos3));
        let steps10 = steps10.unwrap();
        assert!(steps10.iter().all(|&c| c >= 0));
        assert_eq!(steps10, img10_pos3[..13 * 3].to_vec());
        assert_eq!(pend10, [10, 11, 11]);
        assert_eq!(compute_mtp_draft_step_pos3(0, 13, pend10, -2), [10, 11, 11]);
        assert_eq!(compute_mtp_draft_step_pos3(1, 14, pend10, -2), [12, 12, 12]);

        let (c1_steps, c1_pend) =
            compute_mtp_trunk_chunk_pos3(false, [0, 0, 0], 0, 6, 0, Some(&img10_pos3[..6 * 3]));
        let (c2_steps, c2_pend) =
            compute_mtp_trunk_chunk_pos3(true, c1_pend, 5, 6, 0, Some(&img10_pos3[6 * 3..12 * 3]));
        let (c3_steps, c3_pend) = compute_mtp_trunk_chunk_pos3(
            true,
            c2_pend,
            11,
            2,
            0,
            Some(&img10_pos3[12 * 3..14 * 3]),
        );
        let mut concat_steps = c1_steps.unwrap();
        concat_steps.extend_from_slice(&c2_steps.unwrap());
        concat_steps.extend_from_slice(&c3_steps.unwrap());
        assert_eq!(concat_steps, steps10);
        assert_eq!(c3_pend, [10, 11, 11]);

        let Some(srt) = make_unit_shared_rt(96 << 20, 2 << 20) else {
            return;
        };
        let rt = srt.runtime().unwrap();
        let sm89 = srt.sm89_kernels().unwrap();
        let sm89_moe = srt.sm89_moe_kernels().unwrap();
        let gemm = srt.gemm_backend().unwrap();
        let broker = srt.vram_broker().unwrap();
        let caps = HardwareCaps::detect();
        let bell = SharedMoeBell::from_topology(&caps.cpu).unwrap();

        let dir = HybUnitDir::new("multimodal_mtp_mrope");
        let gguf_path = write_unit_qwen4exp_with_mtp_gguf(&dir.path, 0x2026_8884);

        let mut model = HybridMoeGgufModel::open_gguf(
            Arc::clone(&rt),
            Arc::clone(&sm89),
            Arc::clone(&sm89_moe),
            Arc::clone(&gemm),
            &gguf_path,
            HybridMoeLoadOptions {
                max_ram_bytes: Some(128 << 20),
                max_vram_arena_bytes: Some(16 << 20),
                expert_cache_slots: Some(8),
                kv_dtype: DType::Bf16,
                max_context_len: 128,
                vram_broker: Some(Arc::clone(&broker)),
                shared_bell: Some(Arc::clone(&bell)),
                shared_uring: None,
                host_memory_broker: None,
                mmproj_path: None,
                max_slots: Some(2),
            },
        )
        .unwrap();
        assert!(model.has_mtp());

        let h = 256usize;
        let mut emb_rng = 0x7777_0001u64;
        let img_embeds: Vec<f32> = (0..(4 * h))
            .map(|_| synth_lcg_f32(&mut emb_rng) * 0.25)
            .collect();
        let encoded_2x2 = Arc::new(EncodedMedia {
            embeddings_f32: img_embeds,
            token_count: 4,
            hidden_size: h,
            mrope_positions: Some(vec![[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1]]),
            content_hash: [0x42; 32],
        });

        for &(token_start, expected_pending) in &[(0usize, [0, 1, 1]), (10usize, [10, 11, 11])] {
            model.reset_seq(0).unwrap();
            model.reset_seq(1).unwrap();
            assert_eq!(model.seq_slots[0].pending_pos3, [0, 0, 0]);

            let total_len = token_start + 4;
            let mut prompt = Vec::with_capacity(total_len);
            for i in 0..token_start {
                prompt.push(((i * 7 + 5) % 200) as u32);
            }
            prompt.extend_from_slice(&[253, 253, 253, 253]);
            let span = EncodedMediaSpan {
                token_start,
                token_end: token_start + 4,
                media: Arc::clone(&encoded_2x2),
            };

            let pf = model.prefill_chunk(0, &prompt, &[span]).unwrap();
            assert_eq!(model.seq_slots[0].seq_len, total_len);
            assert_eq!(model.seq_slots[0].mtp_seq_len, total_len - 1);
            assert!(model.seq_slots[0].mtp_has_pending_r);
            assert_eq!(model.seq_slots[0].rope_delta, -2);
            assert_eq!(model.seq_slots[0].pending_pos3, expected_pending);

            assert!(model.clone_seq_prefix(0, 1, total_len).unwrap());
            assert_eq!(model.seq_slots[1].pending_pos3, expected_pending);
            assert_eq!(model.seq_slots[1].rope_delta, -2);
            model.reset_seq(1).unwrap();
            assert_eq!(model.seq_slots[1].pending_pos3, [0, 0, 0]);

            let page_toks = model.park_page_tokens();
            let n_pages = total_len.div_ceil(page_toks);
            let mut exported_pages = Vec::with_capacity(n_pages);
            for p_idx in 0..n_pages {
                exported_pages.push(model.export_kv_page(0, p_idx).unwrap());
            }
            let state_blob = model.export_running_state(0).unwrap();

            let page_refs: Vec<&[u8]> = exported_pages.iter().map(Vec::as_slice).collect();
            let restored = model
                .restore_kv_pages_and_state(1, 0, &page_refs, &state_blob)
                .unwrap();
            assert_eq!(restored, total_len);
            assert_eq!(model.seq_slots[1].pending_pos3, expected_pending);
            assert_eq!(model.seq_slots[1].rope_delta, -2);

            let anchor = pf.argmax_token;
            let prop0 = model.draft_proposal(0, anchor, 3).unwrap();
            let prop1 = model.draft_proposal(1, anchor, 3).unwrap();
            assert_eq!(prop0, prop1);

            let ver0 = model.verify_proposal(0, &prop0, 0.0, 1.0, &[]).unwrap();
            let ver1 = model.verify_proposal(1, &prop1, 0.0, 1.0, &[]).unwrap();
            assert_eq!(ver0.accepted_tokens, ver1.accepted_tokens);
            assert_eq!(ver0.bonus_token, ver1.bonus_token);
            assert_eq!(ver0.p_max_values.len(), ver1.p_max_values.len());
            for (&a, &b) in ver0.p_max_values.iter().zip(ver1.p_max_values.iter()) {
                assert!((a - b).abs() <= 1e-6, "p_max mismatch {a} vs {b}");
            }
            assert_eq!(
                model.seq_slots[0].pending_pos3,
                model.seq_slots[1].pending_pos3
            );
            assert!(model.seq_slots[0].pending_pos3.iter().all(|&c| c >= 0));
            let post_dec0 = model.decode_one(0, ver0.bonus_token, true).unwrap();
            let post_dec1 = model.decode_one(1, ver1.bonus_token, true).unwrap();
            assert_eq!(post_dec0.argmax_token, post_dec1.argmax_token);
            assert_eq!(post_dec0.logits_f32, post_dec1.logits_f32);
        }
        drop(model);

        let mut short_model = HybridMoeGgufModel::open_gguf(
            Arc::clone(&rt),
            sm89,
            sm89_moe,
            gemm,
            &gguf_path,
            HybridMoeLoadOptions {
                max_ram_bytes: Some(128 << 20),
                max_vram_arena_bytes: Some(16 << 20),
                expert_cache_slots: Some(8),
                kv_dtype: DType::Bf16,
                max_context_len: 16,
                vram_broker: Some(broker),
                shared_bell: Some(bell),
                shared_uring: None,
                host_memory_broker: None,
                mmproj_path: None,
                max_slots: Some(2),
            },
        )
        .unwrap();

        let prompt15: Vec<u32> = (0..15).map(|i| ((i * 5 + 3) % 200) as u32).collect();
        let pf0 = short_model.prefill_chunk(0, &prompt15, &[]).unwrap();
        let _ = short_model.prefill_chunk(1, &prompt15, &[]).unwrap();
        assert_eq!(short_model.seq_slots[0].pending_pos3, [14, 14, 14]);
        let pages_before = short_model.seq_slots[0].attn_pages[0].len();

        let anchor = pf0.argmax_token;
        let prop = short_model.draft_proposal(0, anchor, 2).unwrap();
        let ver_err = short_model.verify_proposal(0, &prop, 0.0, 1.0, &[]);
        assert!(ver_err.is_err());
        assert_eq!(short_model.seq_len(0), 15);
        assert_eq!(short_model.seq_slots[0].pending_pos3, [14, 14, 14]);
        assert_eq!(short_model.seq_slots[0].attn_pages[0].len(), pages_before);

        let dec0 = short_model.decode_one(0, anchor, true).unwrap();
        let dec1 = short_model.decode_one(1, anchor, true).unwrap();
        assert_eq!(dec0.argmax_token, dec1.argmax_token);
        assert_eq!(dec0.logits_f32, dec1.logits_f32);
    }

    #[test]
    fn unit_hybrid_moe_elastic_cap_slabs_and_host_broker_drop_order() {
        let slab = 2usize << 20;
        let Some(srt) = make_unit_shared_rt(32 * slab, slab) else {
            return;
        };
        let rt = srt.runtime().unwrap();
        let sm89 = srt.sm89_kernels().unwrap();
        let sm89_moe = srt.sm89_moe_kernels().unwrap();
        let gemm = srt.gemm_backend().unwrap();
        let broker = srt.vram_broker().unwrap();
        let caps = HardwareCaps::detect();
        let bell = SharedMoeBell::from_topology(&caps.cpu).unwrap();
        let host_broker = Arc::new(HostMemoryBroker::new(HostMemoryBrokerConfig::manual()));

        let dir = HybUnitDir::new("elastic_cap_slabs");
        let p0 = write_synthetic_qwen4exp_sharded_gguf(&dir.path, 0x2026_4255).unwrap();

        let mut model = HybridMoeGgufModel::open_gguf(
            rt,
            sm89,
            sm89_moe,
            gemm,
            &p0,
            HybridMoeLoadOptions {
                max_ram_bytes: Some(128 << 20),
                max_vram_arena_bytes: Some(2 * slab),
                expert_cache_slots: None,
                kv_dtype: DType::Bf16,
                max_context_len: 128,
                vram_broker: Some(Arc::clone(&broker)),
                shared_bell: Some(bell),
                shared_uring: None,
                host_memory_broker: Some(Arc::clone(&host_broker)),
                mmproj_path: None,
                max_slots: Some(1),
            },
        )
        .unwrap();

        assert!(host_broker.snapshot().total_tracked_bytes() > 0);
        assert!(model.elastic_cap_slabs <= 2);
        assert!(!model.has_unmapped_elastic_vram());
        assert_eq!(model.regrow_vram_bytes(4 * slab).unwrap(), 0);

        let initial_mapped = model.expert_vmm.mapped_slabs();
        assert!(initial_mapped >= 1);
        let shrunk = model.shrink_vram_bytes(initial_mapped * slab).unwrap();
        assert_eq!(shrunk, initial_mapped * slab);
        assert_eq!(model.expert_vmm.mapped_slabs(), 0);

        model.elastic_cap_slabs = 0;
        assert!(!model.has_unmapped_elastic_vram());
        assert_eq!(model.regrow_vram_bytes(4 * slab).unwrap(), 0);
        assert_eq!(model.expert_vmm.mapped_slabs(), 0);

        model.elastic_cap_slabs = 1;
        assert!(model.has_unmapped_elastic_vram());
        let regrown = model.regrow_vram_bytes(4 * slab).unwrap();
        assert_eq!(regrown, slab);
        assert_eq!(model.expert_vmm.mapped_slabs(), 1);
        assert!(!model.has_unmapped_elastic_vram());
        assert_eq!(model.regrow_vram_bytes(4 * slab).unwrap(), 0);

        drop(model);
        assert_eq!(host_broker.snapshot().total_tracked_bytes(), 0);
    }

    #[test]
    fn unit_hybrid_moe_sm89_cap_includes_seq_ple_and_allows_explicit_override() {
        let total_8g = 8usize << 30;
        let slab = 16usize << 20;
        let budget = recommended_sm89_vram_budget_bytes(total_8g);
        let base_spent = 1usize << 30;
        let seq_and_ple = 512usize << 20;

        let (_, cap_without_seq_ple) = compute_hybrid_expert_slab_caps(
            total_8g,
            6usize << 30,
            1usize << 30,
            0,
            base_spent,
            slab,
            512,
            512,
            512,
            None,
            None,
        );
        let (_, cap_with_seq_ple) = compute_hybrid_expert_slab_caps(
            total_8g,
            6usize << 30,
            1usize << 30,
            0,
            base_spent + seq_and_ple,
            slab,
            512,
            512,
            512,
            None,
            None,
        );
        assert_eq!(
            cap_without_seq_ple,
            budget.saturating_sub(base_spent) / slab
        );
        assert_eq!(
            cap_with_seq_ple,
            budget.saturating_sub(base_spent + seq_and_ple) / slab
        );
        assert_eq!(cap_without_seq_ple - cap_with_seq_ple, seq_and_ple / slab);

        let explicit_bytes = (cap_with_seq_ple + 8) * slab;
        let (_, cap_explicit) = compute_hybrid_expert_slab_caps(
            total_8g,
            6usize << 30,
            1usize << 30,
            0,
            base_spent + seq_and_ple,
            slab,
            512,
            512,
            512,
            Some(explicit_bytes),
            None,
        );
        assert_eq!(cap_explicit, cap_with_seq_ple + 8);

        assert_eq!(sliding_window_u32(None), 0);
        assert_eq!(sliding_window_u32(Some(4096)), 4096);
        assert_eq!(sliding_window_u32(Some(usize::MAX)), u32::MAX);
    }

    #[test]
    fn unit_hybrid_moe_p2_release_gpu_negative_pos3_and_mtp_verify_rollback() {
        let Some(srt) = make_unit_shared_rt(96 << 20, 2 << 20) else {
            return;
        };
        let rt = srt.runtime().unwrap();
        let sm89 = srt.sm89_kernels().unwrap();
        let sm89_moe = srt.sm89_moe_kernels().unwrap();
        let gemm = srt.gemm_backend().unwrap();
        let broker = srt.vram_broker().unwrap();
        let caps = HardwareCaps::detect();
        let bell = SharedMoeBell::from_topology(&caps.cpu).unwrap();

        let dir = HybUnitDir::new("p2_rollback_and_pos3");
        let gguf_path = write_unit_qwen4exp_with_mtp_gguf(&dir.path, 0x2026_9911);

        let mut model = HybridMoeGgufModel::open_gguf(
            Arc::clone(&rt),
            sm89,
            sm89_moe,
            gemm,
            &gguf_path,
            HybridMoeLoadOptions {
                max_ram_bytes: Some(128 << 20),
                max_vram_arena_bytes: Some(16 << 20),
                expert_cache_slots: None,
                kv_dtype: DType::Bf16,
                max_context_len: 128,
                vram_broker: Some(broker),
                shared_bell: Some(bell),
                shared_uring: None,
                host_memory_broker: None,
                mmproj_path: None,
                max_slots: Some(2),
            },
        )
        .unwrap();

        let prompt: Vec<u32> = (0..10).map(|i| ((i * 7 + 3) % 200) as u32).collect();
        let pf0 = model.prefill_chunk(0, &prompt, &[]).unwrap();
        let _ = model.prefill_chunk(1, &prompt, &[]).unwrap();
        let anchor = pf0.argmax_token;

        let valid_blob = model.export_running_state(0).unwrap();
        let page0 = model.export_kv_page(0, 0).unwrap();
        let mut sections = decode_parked_running_state(
            &valid_blob,
            HYBRID_MOE_RUNNING_STATE_MAGIC,
            &model.topology,
        )
        .unwrap();
        for coord_idx in 0..3usize {
            let mut bad_meta = sections[0].to_vec();
            let off = 16 + coord_idx * 4;
            bad_meta[off..off + 4].copy_from_slice(&(-1i32).to_le_bytes());
            let bad_sections: [&[u8]; 6] = [
                &bad_meta,
                sections[1],
                sections[2],
                sections[3],
                sections[4],
                sections[5],
            ];
            let bad_blob = encode_parked_running_state(
                HYBRID_MOE_RUNNING_STATE_MAGIC,
                &model.topology,
                valid_blob.token_count,
                &bad_sections,
            );
            let err = model.restore_kv_pages_and_state(1, 0, &[page0.as_slice()], &bad_blob);
            assert!(
                matches!(err, Err(ModelError::InvalidConfig(_))),
                "expected InvalidConfig for negative pending_pos3 coord {coord_idx}, got {err:?}"
            );
        }
        sections.clear();

        let saved_hc_attn = model.mtp.as_mut().unwrap().layer.hc_attn.take();
        let mtp_pages_before = model.seq_slots[0].mtp_pages.len();
        let mtp_cap_toks = model.scratch.max_pages_per_layer * model.kv_pool.page_tokens;
        let orig_mtp_len = model.seq_slots[0].mtp_seq_len;
        model.seq_slots[0].mtp_seq_len = model.kv_pool.page_tokens;
        let bad_draft = model.draft_proposal(0, anchor, 2);
        assert!(matches!(bad_draft, Err(ModelError::InvalidConfig(_))));
        assert_eq!(model.seq_slots[0].mtp_pages.len(), mtp_pages_before);
        model.seq_slots[0].mtp_seq_len = orig_mtp_len;
        model.mtp.as_mut().unwrap().layer.hc_attn = saved_hc_attn;

        let prop_full = model.draft_proposal(0, anchor, 1).unwrap();
        let pos3_before = model.seq_slots[0].pending_pos3;
        model.seq_slots[0].mtp_seq_len = mtp_cap_toks;
        let err_full = model.verify_proposal(0, &prop_full, 0.0, 1.0, &[]);
        assert!(err_full.is_err());
        assert_eq!(model.seq_len(0), prompt.len());
        assert_eq!(model.seq_slots[0].mtp_seq_len, mtp_cap_toks);
        assert_eq!(model.seq_slots[0].pending_pos3, pos3_before);
        model.seq_slots[0].mtp_seq_len = orig_mtp_len;

        let _ = model.draft_proposal(0, anchor, 1).unwrap();
        let bad_tok = (prop_full.tokens()[0] + 1) % 200;
        let prop_partial = DraftProposal::Chain {
            tokens: vec![bad_tok],
            proposal_probs: None,
        };
        model.seq_slots[0].mtp_seq_len = mtp_cap_toks;
        let err_partial = model.verify_proposal(0, &prop_partial, 0.0, 1.0, &[]);
        assert!(err_partial.is_err());
        assert_eq!(model.seq_len(0), prompt.len());
        assert_eq!(model.seq_slots[0].mtp_seq_len, mtp_cap_toks);
        assert_eq!(model.seq_slots[0].pending_pos3, pos3_before);
        model.seq_slots[0].mtp_seq_len = orig_mtp_len;

        let draft_after0 = model.draft_proposal(0, anchor, 2).unwrap();
        let draft_after1 = model.draft_proposal(1, anchor, 2).unwrap();
        assert_eq!(draft_after0, draft_after1);

        let dec0 = model.decode_one(0, anchor, true).unwrap();
        let dec1 = model.decode_one(1, anchor, true).unwrap();
        assert_eq!(dec0.argmax_token, dec1.argmax_token);
        assert_eq!(dec0.logits_f32, dec1.logits_f32);

        assert_ne!(model.seq_slots[0].pending_pos3, [0, 0, 0]);
        let _ = model.demote_to_warm_ram().unwrap();
        assert_eq!(model.seq_slots[0].pending_pos3, [0, 0, 0]);
    }
}
