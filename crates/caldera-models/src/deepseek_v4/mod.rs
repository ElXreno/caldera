pub mod cpu_ref;
pub mod dspark;
pub mod forward;
pub mod kv;
pub mod loader;
pub mod moe;
pub mod vision;

pub use cpu_ref::CpuDeepSeekV4Ref;

use crate::backend::{
    DraftProposal, EncodedMedia, EncodedMediaSpan, ForwardStepOutput, GpuTimestampProfile,
    LayerGpuTiming, MediaInput, ModelBackend, ModelExpertLayerMap, ModelGpuPhaseBreakdown,
    ModelLayerTiming, ModelProfileDetail, ModelRooflineStats, ModelTopology, ModelVHeadStats,
    ParkedRunningStateBlob, PlannedMedia, PosEncodingKind, PrefillChunkOptions, PrefixParkable,
    SideTableSchema, SpeculativeBackend, StepBatchItem, VerifyOutcome, VisionBackend,
    VramShrinkable, WarmRamStandby, compute_argmax_and_pmax,
};
use crate::common::arena_host::{
    HostTokenEmbd, decide_host_load_tightness, reclaim_expert_sbs, usable_live_vmm_slabs,
};
use crate::common::moe::{
    HostBrokerRegistration, poll_and_sync_promotions_common, seed_expert_cache_to_vram,
};
use crate::common::vision::{VisionEmbeddingCache, decode_image_bytes};
use crate::deepseek_v4::dspark::Ds41DSparkDrafter;
use crate::deepseek_v4::forward::{
    DS41_MAX_PREFILL_CHUNK, DS41_STAMPS_PER_LAYER, Ds41DecodeStepMetrics, Ds41ForwardScratch,
    ds41_decode_stamp_count, run_contiguous_forward, run_multi_slot_decode_forward,
};
use crate::deepseek_v4::kv::{
    DS41_PARK_PAGE_TOKENS, DS41_SWA_SLACK, Ds41PagedKvManager, Ds41WarmSlotSnapshot,
    build_ds41_kv_slots, build_ds41_running_state_schema,
};
use crate::deepseek_v4::loader::{
    Ds41GpuLoraSet, Ds41HybridExperts, Ds41MatrixDType, Ds41TrunkDenseGpu, Exl3DiskFallback,
    init_arena_and_hybrid_experts, inspect_ds41_token_embd, load_ds41_token_embd,
    load_trunk_dense_gpu, open_engram_if_configured,
};
use crate::deepseek_v4::vision::{Ds41VisionEncoder, plan_ds41_image};
use crate::{CapturedLayerOutput, CapturedTrace, Model, ModelConfig, ModelError};
use caldera_cpu::SharedMoeBell;
use caldera_cuda::{
    ArenaOwnerId, BrokeredVmmArena, CudaError, CudaRuntime, DeepSeekV4Kernels, EagerDebugTap,
    GpuBuffer, NvrtcGemmBackend, Sm89Kernels, TwoSidedSuperblockArena, VramBroker, WarmGpuSlice,
    WarmRamBundle,
};
use caldera_formats::{DeepSeek41EngramReader, DeepSeek41GgufMeta, DenseLoraFile, GgufFile};
use caldera_hal::{DType, HostMemoryBroker, log_info, log_warn, read_mem_snapshot};
use caldera_io::{DirectReadPool, SharedUringDiskFallback};
use caldera_kv::{ExpertCacheBank, K_VICTIM_HALF_LIFE};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

pub const DS41_DEFAULT_MAX_CONTEXT_LEN: usize = 262_144;

fn build_target_probs(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    banned_tokens: &[u32],
) -> (Vec<f32>, f32) {
    let v = logits.len();
    if v == 0 {
        return (Vec::new(), 0.0);
    }
    let mut masked = logits.to_vec();
    for &b in banned_tokens {
        if (b as usize) < v {
            masked[b as usize] = f32::NEG_INFINITY;
        }
    }
    let (_, raw_pmax) = compute_argmax_and_pmax(&masked, &[]);
    let inv_t = 1.0f32 / temperature.max(1.0e-5);
    let mut mx = f32::NEG_INFINITY;
    for &x in &masked {
        let s = x * inv_t;
        if s > mx {
            mx = s;
        }
    }
    if !mx.is_finite() {
        let mut uni = vec![0.0f32; v];
        uni[0] = 1.0;
        return (uni, 0.0);
    }
    let mut probs = vec![0.0f32; v];
    let mut sum = 0.0f64;
    for (i, &x) in masked.iter().enumerate() {
        if x.is_finite() {
            let p = ((x * inv_t) - mx).exp();
            probs[i] = p;
            sum += p as f64;
        }
    }
    if sum <= 0.0 {
        probs.fill(0.0);
        probs[0] = 1.0;
        return (probs, 0.0);
    }
    let inv_s = (1.0 / sum) as f32;
    for p in &mut probs {
        *p *= inv_s;
    }
    let tp = top_p.clamp(0.0, 1.0);
    if tp > 0.0 && tp < 1.0 {
        let mut order: Vec<usize> = (0..v).filter(|&i| probs[i] > 0.0).collect();
        order.sort_unstable_by(|&a, &b| probs[b].total_cmp(&probs[a]).then(a.cmp(&b)));
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for &idx in &order {
            cum += probs[idx];
            keep += 1;
            if cum >= tp {
                break;
            }
        }
        for &idx in order.iter().skip(keep.max(1)) {
            probs[idx] = 0.0;
        }
        let kept_sum: f64 = probs.iter().map(|&p| p as f64).sum();
        if kept_sum > 0.0 {
            let inv_k = (1.0 / kept_sum) as f32;
            for p in &mut probs {
                *p *= inv_k;
            }
        }
    }
    (probs, raw_pmax)
}

fn sample_categorical(probs: &[f32], u: f32) -> u32 {
    let mut cum = 0.0f32;
    let mut last_nonzero = 0usize;
    for (i, &p) in probs.iter().enumerate() {
        if p > 0.0 {
            last_nonzero = i;
            cum += p;
            if u < cum {
                return i as u32;
            }
        }
    }
    last_nonzero as u32
}

#[derive(Clone)]
pub struct DeepSeekV4LoadOptions {
    pub gguf_path: PathBuf,
    pub exl3_experts: PathBuf,
    pub exl3_mirror: Option<PathBuf>,
    pub rank_path: Option<PathBuf>,
    pub engram_paths: Vec<PathBuf>,
    pub engram_hot_path: Option<PathBuf>,
    pub dspark_gguf: Option<PathBuf>,
    pub dspark_exl3: Option<PathBuf>,
    pub mmproj_path: Option<PathBuf>,
    pub lora_path: Option<PathBuf>,
    pub lora_scale: f32,
    pub dense_requant_q6k: bool,
    pub kv_fp4: bool,
    pub route_bias: f32,
    pub route_bias_file: f32,
    pub max_ram_bytes: Option<u64>,
    pub max_vram_arena_bytes: Option<usize>,
    pub expert_cache_slots: Option<usize>,
    pub arena_skip_resident: bool,
    pub max_context_len: usize,
    pub max_slots: usize,
    pub vram_headroom_bytes: u64,
    pub vram_broker: Option<Arc<VramBroker>>,
    pub shared_bell: Option<Arc<SharedMoeBell>>,
    pub shared_uring: Option<Arc<SharedUringDiskFallback>>,
    pub host_broker: Option<Arc<HostMemoryBroker>>,
    pub ds41_kernels: Option<Arc<DeepSeekV4Kernels>>,
    pub sm89_kernels: Option<Arc<Sm89Kernels>>,
    pub gemm: Option<Arc<NvrtcGemmBackend>>,
    pub runtime: Option<Arc<CudaRuntime>>,
}

impl DeepSeekV4LoadOptions {
    pub fn new(gguf_path: impl Into<PathBuf>, exl3_experts: impl Into<PathBuf>) -> Self {
        Self {
            gguf_path: gguf_path.into(),
            exl3_experts: exl3_experts.into(),
            exl3_mirror: None,
            rank_path: None,
            engram_paths: Vec::new(),
            engram_hot_path: None,
            dspark_gguf: None,
            dspark_exl3: None,
            mmproj_path: None,
            lora_path: None,
            lora_scale: 1.0,
            dense_requant_q6k: false,
            kv_fp4: true,
            route_bias: 0.0,
            route_bias_file: 0.0,
            max_ram_bytes: None,
            max_vram_arena_bytes: None,
            expert_cache_slots: None,
            arena_skip_resident: true,
            max_context_len: DS41_DEFAULT_MAX_CONTEXT_LEN,
            max_slots: 4,
            vram_headroom_bytes: 512 << 20,
            vram_broker: None,
            shared_bell: None,
            shared_uring: None,
            host_broker: None,
            ds41_kernels: None,
            sm89_kernels: None,
            gemm: None,
            runtime: None,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct DeepSeekV4PhaseProfile {
    pub dense_vram_bytes: usize,
    pub dspark_vram_bytes: usize,
    pub scratch_vram_bytes: usize,
    pub arena_reserved_bytes: usize,
    pub arena_mapped_bytes: usize,
    pub arena_superblock_bytes: usize,
    pub vram_expert_slots: usize,
    pub host_expert_bytes: usize,
    pub token_embd_host_bytes: usize,
    pub vision_host_bytes: usize,
    pub load_ms: f64,
    #[serde(default)]
    pub decode_hit_experts: u64,
    #[serde(default)]
    pub decode_pcie_experts: u64,
    #[serde(default)]
    pub decode_cpu_experts: u64,
    #[serde(default)]
    pub decode_fileg_experts: u64,
    #[serde(default)]
    pub decode_readback_ns: u64,
    #[serde(default)]
    pub decode_pcie_ns: u64,
    #[serde(default)]
    pub decode_cpu_ns: u64,
    #[serde(default)]
    pub decode_fileg_ns: u64,
    #[serde(default)]
    pub dspark_draft_ns: u64,
    #[serde(default)]
    pub dspark_calls: u64,
    #[serde(default)]
    pub dspark_drafted_tokens: u64,
}

#[derive(Debug, Clone)]
pub struct DeepSeekV4ForwardOutput {
    pub logits: Vec<f32>,
    pub argmax_token: u32,
    pub p_max: f32,
    pub layers: Vec<CapturedLayerOutput>,
    pub expert_hits: u64,
    pub expert_misses: u64,
}

#[derive(Debug, Clone)]
pub struct DeepSeekV4SpecStepResult {
    pub accepted_draft_count: usize,
    pub drafted_count: usize,
    pub emitted_tokens: Vec<u32>,
    pub emitted_pmax: Vec<f32>,
    pub next_anchor: u32,
}

pub struct DeepSeekV4Model {
    _host_broker_reg: Option<HostBrokerRegistration>,
    host_broker: Option<Arc<HostMemoryBroker>>,
    gguf_path: PathBuf,
    dense_requant_q6k: bool,
    max_ram_bytes: Option<u64>,
    cancel_flag: Option<Arc<AtomicBool>>,
    scratch: Option<Ds41ForwardScratch>,
    dspark: Option<Ds41DSparkDrafter>,
    vision: Option<Ds41VisionEncoder>,
    engram: Option<DeepSeek41EngramReader>,
    kv_mgr: Ds41PagedKvManager,
    experts: Ds41HybridExperts,
    dense: Ds41TrunkDenseGpu,
    lora: Ds41GpuLoraSet,
    lora_file: Option<DenseLoraFile>,
    lora_scale: f32,
    token_embd: HostTokenEmbd,
    token_embd_dtype: Ds41MatrixDType,
    warm_dense_bundle: Arc<WarmRamBundle>,
    warm_slot_snaps: Vec<Ds41WarmSlotSnapshot>,
    is_demoted: Arc<AtomicBool>,
    arena: TwoSidedSuperblockArena,
    arena_superblock_bytes: usize,
    initial_expert_slots_cap: Option<usize>,
    vram_vmm: BrokeredVmmArena,
    vram_owner_id: ArenaOwnerId,
    is_shared_vram_broker: bool,
    vram_broker: Arc<VramBroker>,
    meta: DeepSeek41GgufMeta,
    model_config: ModelConfig,
    topology: ModelTopology,
    phase_profile: DeepSeekV4PhaseProfile,
    cuda_graphs_enabled: bool,
    profile_timestamps: bool,
    gpu_ts_profile: GpuTimestampProfile,
    decode_dense_read_bytes: u64,
    decode_gpu_bytes_total: u64,
    decode_ts_gpu_bytes_total: u64,
    decode_byte_steps: u64,
    decode_wall_ns: u64,
    dspark_draft_ns: u64,
    dspark_calls: u64,
    dspark_drafted_tokens: u64,
    spec_pending: Vec<Option<u32>>,
    spec_rng_state: u64,
    ds41_kernels: Arc<DeepSeekV4Kernels>,
    sm89_kernels: Arc<Sm89Kernels>,
    gemm: Arc<NvrtcGemmBackend>,
    rt: Arc<CudaRuntime>,
}

impl DeepSeekV4Model {
    pub fn load(opts: DeepSeekV4LoadOptions) -> Result<Self, ModelError> {
        let t0 = Instant::now();
        if !opts.kv_fp4 {
            return Err(ModelError::InvalidConfig(
                "DeepSeekV4Model requires kv_fp4 = true for NVFP4/MXFP4 paged CSA cache".into(),
            ));
        }
        let max_slots = opts.max_slots.max(1);
        let max_context_len = opts.max_context_len.max(DS41_PARK_PAGE_TOKENS);

        let rt = match opts.runtime {
            Some(ref r) => Arc::clone(r),
            None => CudaRuntime::new(0)?,
        };
        rt.bind_current_thread()?;

        let ds41_kernels = match opts.ds41_kernels {
            Some(ref k) => Arc::clone(k),
            None => DeepSeekV4Kernels::load(&rt, None)?,
        };
        let sm89_kernels = match opts.sm89_kernels {
            Some(ref k) => Arc::clone(k),
            None => Sm89Kernels::load(&rt, None)?,
        };
        let gemm = match opts.gemm {
            Some(ref g) => Arc::clone(g),
            None => Arc::new(NvrtcGemmBackend::new(&rt, None)?),
        };

        let gguf = GgufFile::open(&opts.gguf_path)?;
        let meta = DeepSeek41GgufMeta::from_gguf(&gguf)?;
        if meta.head_dim != 512 || meta.rope_dim != 64 {
            return Err(ModelError::UnsupportedArch(format!(
                "DeepSeekV4Model requires head_dim=512, rope_dim=64; got ({}, {})",
                meta.head_dim, meta.rope_dim
            )));
        }
        if meta.hc_count != 4 {
            return Err(ModelError::UnsupportedArch(format!(
                "DeepSeekV4Model requires hc_count=4, got {}",
                meta.hc_count
            )));
        }
        if !meta.hidden_size.is_multiple_of(128) || !meta.moe_intermediate_size.is_multiple_of(128)
        {
            return Err(ModelError::UnsupportedArch(format!(
                "EXL3 Hadamard-128 requires hidden_size ({}) and moe_intermediate_size ({}) divisible by 128",
                meta.hidden_size, meta.moe_intermediate_size
            )));
        }

        let direct_pool = DirectReadPool::with_workers_arc(16).map_err(CudaError::from)?;
        let pack = Arc::new(caldera_formats::Exl3PackFile::open(&opts.exl3_experts)?);
        let active_cold_bytes = pack
            .entries
            .iter()
            .fold(0u64, |acc, e| acc.saturating_add(u64::from(e.bytes)));
        let token_embd_spec = inspect_ds41_token_embd(&gguf, meta.hidden_size, meta.vocab_size)?;
        let vision_host_est = opts
            .mmproj_path
            .as_ref()
            .and_then(|p| std::fs::metadata(p).ok().map(|m| m.len()))
            .unwrap_or(0);
        let (existing_broker_bytes, broker_max_ram) = if let Some(ref hb) = opts.host_broker {
            (
                hb.snapshot().total_tracked_bytes() as u64,
                hb.max_ram_override(),
            )
        } else {
            (0u64, None)
        };
        let eff_max_ram = match (opts.max_ram_bytes, broker_max_ram) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        let tightness = decide_host_load_tightness(
            eff_max_ram,
            existing_broker_bytes,
            active_cold_bytes,
            token_embd_spec.total_bytes as u64,
            vision_host_est,
        );

        let token_embd_dtype = token_embd_spec.dtype;
        let token_embd = load_ds41_token_embd(
            &rt,
            &token_embd_spec,
            meta.vocab_size,
            token_embd_spec
                .total_bytes
                .saturating_add(usize::try_from(active_cold_bytes).unwrap_or(usize::MAX)),
            &direct_pool,
            tightness.embd_demand_lru,
        )?;

        let image_token_id = meta.image_token_id.unwrap_or(128_798);
        let vision = match opts.mmproj_path {
            Some(ref mp) if tightness.vision_on_demand => {
                let enc = Ds41VisionEncoder::open_on_demand(
                    mp,
                    meta.hidden_size,
                    image_token_id,
                    opts.shared_uring.as_ref(),
                )?;
                log_info(
                    "ram",
                    &format!(
                        "using on-demand DeepSeek-V4 vision encoder saved_mib={}",
                        vision_host_est >> 20
                    ),
                );
                Some(enc)
            }
            Some(ref mp) => Some(Ds41VisionEncoder::load(
                mp,
                meta.hidden_size,
                image_token_id,
                opts.shared_uring.as_ref(),
            )?),
            None => None,
        };
        let vision_host_bytes = vision.as_ref().map_or(0, Ds41VisionEncoder::host_bytes);

        let dense = load_trunk_dense_gpu(
            &rt,
            &gguf,
            &opts.gguf_path,
            &meta,
            opts.dense_requant_q6k,
            &direct_pool,
        )?;

        let lora_file = match opts.lora_path {
            Some(ref lp) => Some(DenseLoraFile::open(lp)?),
            None => None,
        };
        let lora = match lora_file {
            Some(ref lf) => Ds41GpuLoraSet::upload(&rt, lf, opts.lora_scale, meta.num_layers)?,
            None => Ds41GpuLoraSet::empty(&rt),
        };

        let dspark = match (&opts.dspark_gguf, &opts.dspark_exl3) {
            (Some(dg), Some(de)) => Some(Ds41DSparkDrafter::load(
                &rt,
                dg,
                de,
                &meta,
                max_slots,
                opts.dense_requant_q6k,
                &direct_pool,
            )?),
            (None, None) => None,
            _ => {
                return Err(ModelError::InvalidConfig(
                    "DSpark requires both dspark_gguf and dspark_exl3 paths".into(),
                ));
            }
        };

        let max_blob_bytes = pack
            .rate_classes
            .iter()
            .map(|rc| rc.layout.bytes)
            .max()
            .ok_or_else(|| ModelError::InvalidConfig("EXL3 pack has no rate classes".into()))?;
        let max_chunk = DS41_MAX_PREFILL_CHUNK.min(max_context_len).max(8);
        let scratch = Ds41ForwardScratch::alloc(&rt, &meta, max_chunk, max_blob_bytes)?;

        let mut phase_profile = DeepSeekV4PhaseProfile {
            dense_vram_bytes: dense.slab_bytes + lora.slab.len(),
            dspark_vram_bytes: dspark
                .as_ref()
                .map_or(0, |d| d.resident_vram_bytes() + d.slot_rings_vram_bytes()),
            scratch_vram_bytes: scratch.vram_bytes(),
            ..Default::default()
        };

        let scratch_pinned_host_bytes = scratch.pinned_host_bytes().saturating_add(
            dspark
                .as_ref()
                .map_or(0, Ds41DSparkDrafter::pinned_host_bytes),
        );

        let arena_init = init_arena_and_hybrid_experts(
            &rt,
            &opts,
            &meta,
            pack,
            direct_pool,
            token_embd.host_bytes(),
            vision_host_bytes,
            scratch_pinned_host_bytes,
            &mut phase_profile,
        )?;

        struct LoadVramOwnerGuard {
            broker: Arc<VramBroker>,
            owner_id: ArenaOwnerId,
            armed: bool,
        }
        impl Drop for LoadVramOwnerGuard {
            fn drop(&mut self) {
                if self.armed {
                    self.broker.unregister_owner(self.owner_id);
                }
            }
        }
        let mut load_owner_guard = LoadVramOwnerGuard {
            broker: Arc::clone(&arena_init.vram_broker),
            owner_id: arena_init.vram_owner_id,
            armed: true,
        };

        let kv_mgr = Ds41PagedKvManager::new(
            &rt,
            &meta,
            max_slots,
            max_context_len,
            arena_init.vram_vmm.base_ptr(),
            arena_init.arena_superblock_bytes,
        )?;

        let engram = open_engram_if_configured(&meta, &opts)?;
        load_owner_guard.armed = false;

        let model_id = opts
            .gguf_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("deepseek-v4")
            .to_string();
        let model_config =
            ModelConfig::from_deepseek_v4(model_id.clone(), &meta, max_context_len, DType::NvFp4);

        let side_tables = if engram.is_some() {
            let entry_bytes = meta.engram_head_dim * 2;
            let total_entries: usize = meta
                .engram_rows
                .iter()
                .copied()
                .map(|r| usize::try_from(r).unwrap_or(usize::MAX))
                .fold(0usize, usize::saturating_add);
            vec![SideTableSchema {
                name: "deepseek41_engram".to_string(),
                entry_bytes,
                num_entries: total_entries,
                o_direct_async: true,
            }]
        } else {
            Vec::new()
        };

        let topology = ModelTopology {
            model_id,
            num_weight_layers: meta.num_layers,
            num_exec_slots: meta.num_layers,
            residual_streams: meta.hc_count,
            max_batch_slots: max_slots,
            max_context_len,
            vocab_size: meta.vocab_size,
            pos_encoding: PosEncodingKind::Linear1D,
            kv_slots: build_ds41_kv_slots(&meta),
            running_state: build_ds41_running_state_schema(&meta),
            side_tables,
            expert_layout: Some(arena_init.experts.pack.layout_table.clone()),
        };

        phase_profile.load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let decode_dense_read_bytes = dense.decode_read_bytes(engram.is_some());
        let layer_templates: Vec<LayerGpuTiming> = (0..meta.num_layers)
            .map(|l| {
                let has_csa = meta.compress_ratios[l] > 0;
                let has_eng = meta.engram_slot(l).is_some();
                let kind = match (has_csa, has_eng) {
                    (true, true) => "mla_csa_engram_moe",
                    (true, false) => "mla_csa_moe",
                    (false, true) => "mla_swa_engram_moe",
                    (false, false) => "mla_swa_moe",
                };
                LayerGpuTiming {
                    block_idx: l,
                    kind: kind.to_string(),
                    expert_layer: Some(l),
                    ..Default::default()
                }
            })
            .collect();
        let gpu_ts_profile = GpuTimestampProfile::from_layers(layer_templates);

        Ok(Self {
            rt,
            ds41_kernels,
            sm89_kernels,
            gemm,
            meta,
            model_config,
            topology,
            phase_profile,
            cuda_graphs_enabled: true,
            profile_timestamps: false,
            gpu_ts_profile,
            decode_dense_read_bytes,
            decode_gpu_bytes_total: 0,
            decode_ts_gpu_bytes_total: 0,
            decode_byte_steps: 0,
            decode_wall_ns: 0,
            dspark_draft_ns: 0,
            dspark_calls: 0,
            dspark_drafted_tokens: 0,
            token_embd,
            token_embd_dtype,
            dense,
            lora,
            lora_file,
            lora_scale: opts.lora_scale,
            vram_broker: arena_init.vram_broker,
            is_shared_vram_broker: arena_init.is_shared_vram_broker,
            vram_owner_id: arena_init.vram_owner_id,
            vram_vmm: arena_init.vram_vmm,
            arena: arena_init.arena,
            arena_superblock_bytes: arena_init.arena_superblock_bytes,
            initial_expert_slots_cap: opts.expert_cache_slots,
            experts: arena_init.experts,
            kv_mgr,
            engram,
            dspark,
            vision,
            scratch: Some(scratch),
            spec_pending: vec![None; max_slots],
            spec_rng_state: 0x9e37_79b9_7f4a_7c15,
            warm_dense_bundle: arena_init.warm_dense_bundle,
            warm_slot_snaps: Vec::new(),
            is_demoted: arena_init.is_demoted,
            _host_broker_reg: arena_init.host_broker_reg,
            host_broker: opts.host_broker.clone(),
            gguf_path: opts.gguf_path,
            dense_requant_q6k: opts.dense_requant_q6k,
            max_ram_bytes: opts.max_ram_bytes,
            cancel_flag: None,
        })
    }

    pub fn meta(&self) -> &DeepSeek41GgufMeta {
        &self.meta
    }

    pub fn phase_profile(&self) -> DeepSeekV4PhaseProfile {
        let mut p = self.phase_profile.clone();
        p.vram_expert_slots = self.experts.expert_cache.total_slots();
        p.arena_mapped_bytes = self.vram_vmm.mapped_bytes();
        p.host_expert_bytes = self.experts.expert_store.mapped_bytes();
        p.decode_hit_experts = self.experts.decode_hit_experts;
        p.decode_pcie_experts = self.experts.decode_pcie_experts;
        p.decode_cpu_experts = self.experts.decode_cpu_experts;
        p.decode_fileg_experts = self.experts.decode_fileg_experts;
        p.decode_readback_ns = self.experts.decode_readback_ns;
        p.decode_pcie_ns = self.experts.decode_pcie_ns;
        p.decode_cpu_ns = self.experts.decode_cpu_ns;
        p.decode_fileg_ns = self.experts.decode_fileg_ns;
        p.dspark_draft_ns = self.dspark_draft_ns;
        p.dspark_calls = self.dspark_calls;
        p.dspark_drafted_tokens = self.dspark_drafted_tokens;
        p
    }

    pub fn disk_fallback_handle(&self) -> Arc<Exl3DiskFallback> {
        Arc::clone(&self.experts.disk_fallback)
    }

    pub fn disk_fallback_stats(&self) -> (u64, u64) {
        self.experts.disk_fallback.stats()
    }

    pub fn route_bias_table_snapshot(&mut self) -> Result<Option<Vec<f32>>, ModelError> {
        self.ensure_not_demoted()?;
        self.rt.bind_current_thread()?;
        if !self.experts.has_route_bias() {
            return Ok(None);
        }
        if self.experts.route_bias_needs_refresh() {
            self.experts
                .sync_route_bias_to_gpu_async(&self.rt, self.rt.compute_stream)?;
        }
        self.experts.drain_expert_ptrs_sync();
        self.rt.blocking_sync_compute()?;
        let Some(ref buf) = self.experts.route_bias_gpu else {
            return Ok(None);
        };
        let total = self.meta.num_layers * self.meta.num_experts;
        let mut out = vec![0.0f32; total];
        self.rt.copy_dtoh_sync(&mut out, buf.dev_ptr())?;
        Ok(Some(out))
    }

    pub fn expert_tier_snapshot(&self) -> (Vec<bool>, Vec<bool>) {
        let nl = self.meta.num_layers;
        let ne = self.meta.num_experts;
        let mut vram = Vec::with_capacity(nl * ne);
        let mut ram = Vec::with_capacity(nl * ne);
        for l in 0..nl {
            for e in 0..ne {
                let in_vram = self.experts.expert_ptrs_shadow[l * ne + e] != 0;
                let in_ram = !in_vram
                    && self
                        .experts
                        .expert_store
                        .locate(l, e)
                        .is_ok_and(|c| self.experts.expert_store.is_chunk_mapped(c.chunk_idx));
                vram.push(in_vram);
                ram.push(in_ram);
            }
        }
        (vram, ram)
    }

    pub fn vram_broker(&self) -> &Arc<VramBroker> {
        &self.vram_broker
    }

    pub fn arena_superblock_bytes(&self) -> usize {
        self.arena_superblock_bytes
    }

    pub fn vision_encoder(&self) -> Option<&Ds41VisionEncoder> {
        self.vision.as_ref()
    }

    pub fn dspark_drafter(&self) -> Option<&Ds41DSparkDrafter> {
        self.dspark.as_ref()
    }

    pub fn dspark_drafter_mut(&mut self) -> Option<&mut Ds41DSparkDrafter> {
        self.dspark.as_mut()
    }

    pub fn host_vmm_mapped_bytes(&self) -> usize {
        self.experts.expert_store.mapped_bytes()
    }

    pub fn host_vmm_total_bytes(&self) -> usize {
        self.experts.expert_store.reserved_bytes()
    }

    pub fn expert_hit_pct(&self) -> f32 {
        let dec_total = self
            .experts
            .decode_hits
            .saturating_add(self.experts.decode_misses);
        if dec_total > 0 {
            return (self.experts.decode_hits as f64 / dec_total as f64 * 100.0) as f32;
        }
        let (hits, misses) = self.expert_cache_stats();
        let total = hits.saturating_add(misses);
        if total > 0 {
            (hits as f64 / total as f64 * 100.0) as f32
        } else {
            100.0
        }
    }

    pub fn reset_phase_profile(&mut self) {
        self.experts.expert_cache.reset_telemetry();
        self.experts.total_hits = 0;
        self.experts.total_misses = 0;
        self.experts.decode_hits = 0;
        self.experts.decode_misses = 0;
        self.experts.decode_hit_experts = 0;
        self.experts.decode_pcie_experts = 0;
        self.experts.decode_cpu_experts = 0;
        self.experts.decode_fileg_experts = 0;
        self.experts.decode_readback_ns = 0;
        self.experts.decode_pcie_ns = 0;
        self.experts.decode_cpu_ns = 0;
        self.experts.decode_fileg_ns = 0;
        self.experts.layer_decode_vram_hits.fill(0);
        self.experts.layer_decode_ram_hits.fill(0);
        self.experts.layer_decode_disk_misses.fill(0);
        self.experts.layer_total_vram_hits.fill(0);
        self.experts.layer_total_ram_hits.fill(0);
        self.experts.layer_total_disk_misses.fill(0);
        self.experts.layer_disk_fallback_ns.fill(0);
        self.experts.layer_evictions.fill(0);
        self.experts.bell.reset_timing_stats();
        self.gpu_ts_profile.reset_counters();
        self.decode_gpu_bytes_total = 0;
        self.decode_ts_gpu_bytes_total = 0;
        self.decode_byte_steps = 0;
        self.decode_wall_ns = 0;
        self.dspark_draft_ns = 0;
        self.dspark_calls = 0;
        self.dspark_drafted_tokens = 0;
    }

    pub fn set_profile_timestamps(&mut self, enabled: bool) {
        self.profile_timestamps = enabled;
    }

    pub fn profile_timestamps_enabled(&self) -> bool {
        self.profile_timestamps
    }

    pub fn set_cuda_graphs_enabled(&mut self, enabled: bool) {
        self.cuda_graphs_enabled = enabled;
        if let Some(ref mut scr) = self.scratch {
            scr.layer_graphs.set_enabled(enabled);
        }
        if let Some(ref mut dsp) = self.dspark {
            dsp.set_cuda_graphs_enabled(enabled);
        }
    }

    pub fn cuda_graphs_enabled(&self) -> bool {
        self.cuda_graphs_enabled
    }

    pub fn invalidate_cuda_graphs(&mut self) {
        if let Some(ref mut scr) = self.scratch {
            scr.layer_graphs.invalidate_all();
        }
        if let Some(ref mut dsp) = self.dspark {
            dsp.invalidate_graphs();
        }
    }

    pub fn cuda_graph_stats(&self) -> (u64, u64, u64) {
        let (th, tm, ti) = self.scratch.as_ref().map_or((0, 0, 0), |s| {
            (
                s.layer_graphs.hits(),
                s.layer_graphs.misses(),
                s.layer_graphs.invalidations(),
            )
        });
        let (dh, dm, di) = self
            .dspark
            .as_ref()
            .map_or((0, 0, 0), Ds41DSparkDrafter::cuda_graph_stats);
        (th + dh, tm + dm, ti + di)
    }

    fn lm_head_mode_label(&self) -> &'static str {
        match self.dense.output_weight.dtype {
            Ds41MatrixDType::Q6K => "exact_q6k",
            Ds41MatrixDType::Q8_0 => "exact_q8_0",
            Ds41MatrixDType::Q5K => "exact_q5k",
            Ds41MatrixDType::Bf16 => "exact_bf16",
            Ds41MatrixDType::F16 => "exact_f16",
            Ds41MatrixDType::F32 => "exact_f32",
        }
    }

    fn record_decode_step_metrics(
        &mut self,
        is_verify: bool,
        wall_ns: u64,
        metrics: &Ds41DecodeStepMetrics,
    ) {
        let step_gpu_bytes = self
            .decode_dense_read_bytes
            .saturating_add(self.lora.slab.len() as u64)
            .saturating_add(metrics.hit_exl3_bytes)
            .saturating_add(metrics.kv_read_bytes);
        self.decode_wall_ns = self.decode_wall_ns.saturating_add(wall_ns);
        self.decode_gpu_bytes_total = self.decode_gpu_bytes_total.saturating_add(step_gpu_bytes);
        self.decode_byte_steps = self.decode_byte_steps.saturating_add(1);

        let Some(ref stamps) = metrics.timestamps else {
            return;
        };
        let n_layers = self.meta.num_layers;
        if stamps.len() < ds41_decode_stamp_count(n_layers) {
            return;
        }
        self.decode_ts_gpu_bytes_total = self
            .decode_ts_gpu_bytes_total
            .saturating_add(step_gpu_bytes);

        let mut step_sdsa = 0u64;
        let mut step_shexp = 0u64;
        let mut step_mlp = 0u64;
        let mut step_moe_router = 0u64;
        let mut step_moe_gpu = 0u64;
        let mut step_bell_exposed = 0u64;
        let mut step_moe_finish = 0u64;

        for l in 0..n_layers {
            let base = l * DS41_STAMPS_PER_LAYER;
            let s = &stamps[base..base + DS41_STAMPS_PER_LAYER];
            let mlp_ns = s[1]
                .saturating_sub(s[0])
                .saturating_add(s[3].saturating_sub(s[2]));
            let sdsa_ns = s[2].saturating_sub(s[1]);
            let moe_router_ns = s[4]
                .saturating_sub(s[3])
                .saturating_add(s[6].saturating_sub(s[5]));
            let shexp_ns = s[5].saturating_sub(s[4]);
            let moe_gpu_ns = s[7].saturating_sub(s[6]);
            let bell_exposed_ns = s[8].saturating_sub(s[7]);
            let moe_finish_ns = s[9].saturating_sub(s[8]);
            let blk_total = s[9].saturating_sub(s[0]);

            step_mlp = step_mlp.saturating_add(mlp_ns);
            step_sdsa = step_sdsa.saturating_add(sdsa_ns);
            step_moe_router = step_moe_router.saturating_add(moe_router_ns);
            step_shexp = step_shexp.saturating_add(shexp_ns);
            step_moe_gpu = step_moe_gpu.saturating_add(moe_gpu_ns);
            step_bell_exposed = step_bell_exposed.saturating_add(bell_exposed_ns);
            step_moe_finish = step_moe_finish.saturating_add(moe_finish_ns);

            let update_layer = |lt: &mut LayerGpuTiming| {
                lt.calls += 1;
                lt.sdsa.record(sdsa_ns);
                lt.shexp.record(shexp_ns);
                lt.mlp.record(mlp_ns);
                lt.moe_router.record(moe_router_ns);
                lt.moe_gpu.record(moe_gpu_ns);
                lt.bell_wait_exposed.record(bell_exposed_ns);
                lt.moe_finish.record(moe_finish_ns);
                lt.total.record(blk_total);
            };
            if let Some(lt) = self.gpu_ts_profile.layers_all.get_mut(l) {
                update_layer(lt);
            }
            let bucket_layers = if is_verify {
                &mut self.gpu_ts_profile.verify.layers
            } else {
                &mut self.gpu_ts_profile.decode_k1.layers
            };
            if let Some(lt) = bucket_layers.get_mut(l) {
                update_layer(lt);
            }
        }

        let tail = n_layers * DS41_STAMPS_PER_LAYER;
        let lm_head_ns = stamps[tail + 2].saturating_sub(stamps[tail + 1]);
        let t_step_start = if n_layers > 0 {
            stamps[0]
        } else {
            stamps[tail + 1]
        };
        let step_total_ns = stamps[tail + 2].saturating_sub(t_step_start);
        let step_active_ns = step_total_ns.saturating_sub(step_bell_exposed);

        let bucket = if is_verify {
            &mut self.gpu_ts_profile.verify
        } else {
            &mut self.gpu_ts_profile.decode_k1
        };
        bucket.steps += 1;
        bucket.sdsa_ns = bucket.sdsa_ns.saturating_add(step_sdsa);
        bucket.shexp_ns = bucket.shexp_ns.saturating_add(step_shexp);
        bucket.mlp_ns = bucket.mlp_ns.saturating_add(step_mlp);
        bucket.moe_router_ns = bucket.moe_router_ns.saturating_add(step_moe_router);
        bucket.moe_gpu_ns = bucket.moe_gpu_ns.saturating_add(step_moe_gpu);
        bucket.moe_finish_ns = bucket.moe_finish_ns.saturating_add(step_moe_finish);
        bucket.bell_wait_exposed_ns = bucket
            .bell_wait_exposed_ns
            .saturating_add(step_bell_exposed);
        bucket.lm_head_ns = bucket.lm_head_ns.saturating_add(lm_head_ns);
        bucket.step_gpu_total_ns = bucket.step_gpu_total_ns.saturating_add(step_total_ns);
        bucket.step_gpu_active_ns = bucket.step_gpu_active_ns.saturating_add(step_active_ns);
        self.gpu_ts_profile.lm_head_mode = self.lm_head_mode_label().to_string();
    }

    fn record_dspark_timestamps(&mut self, draft_ts: Option<(u64, u64)>) {
        if let Some((backbone_ns, head_ns)) = draft_ts {
            self.gpu_ts_profile.draft_steps = self.gpu_ts_profile.draft_steps.saturating_add(1);
            self.gpu_ts_profile.draft_backbone_ns = self
                .gpu_ts_profile
                .draft_backbone_ns
                .saturating_add(backbone_ns);
            self.gpu_ts_profile.draft_head_ns =
                self.gpu_ts_profile.draft_head_ns.saturating_add(head_ns);
            self.gpu_ts_profile.draft_head_mode = "dspark_markov_conf".to_string();
        }
    }

    pub fn profile_detail(&self) -> ModelProfileDetail {
        let k1 = &self.gpu_ts_profile.decode_k1;
        let ver = &self.gpu_ts_profile.verify;
        let ts_steps = k1.steps.saturating_add(ver.steps);
        let avg_step_us = |a: u64, b: u64| -> f64 {
            if ts_steps == 0 {
                0.0
            } else {
                a.saturating_add(b) as f64 / (ts_steps as f64 * 1000.0)
            }
        };
        let draft_steps = if self.gpu_ts_profile.draft_steps > 0 {
            self.gpu_ts_profile.draft_steps
        } else {
            self.dspark_calls
        };
        let (draft_backbone_us, draft_head_us) = if self.gpu_ts_profile.draft_steps > 0 {
            let ds = self.gpu_ts_profile.draft_steps as f64 * 1000.0;
            (
                self.gpu_ts_profile.draft_backbone_ns as f64 / ds,
                self.gpu_ts_profile.draft_head_ns as f64 / ds,
            )
        } else if self.dspark_calls > 0 {
            (
                self.dspark_draft_ns as f64 / (self.dspark_calls as f64 * 1000.0),
                0.0,
            )
        } else {
            (0.0, 0.0)
        };

        let lm_head_mode = if self.gpu_ts_profile.lm_head_mode.is_empty() {
            self.lm_head_mode_label().to_string()
        } else {
            self.gpu_ts_profile.lm_head_mode.clone()
        };
        let draft_head_mode = if !self.gpu_ts_profile.draft_head_mode.is_empty() {
            self.gpu_ts_profile.draft_head_mode.clone()
        } else if self.dspark.is_some() {
            "dspark_markov_conf".to_string()
        } else {
            String::new()
        };

        let gpu_phases = ModelGpuPhaseBreakdown {
            decode_k1_steps: k1.steps,
            verify_steps: ver.steps,
            draft_steps,
            gdp_linear_us: 0.0,
            gdp_scan_us: 0.0,
            sdsa_us: avg_step_us(k1.sdsa_ns, ver.sdsa_ns),
            shexp_us: avg_step_us(k1.shexp_ns, ver.shexp_ns),
            mlp_us: avg_step_us(k1.mlp_ns, ver.mlp_ns),
            moe_router_us: avg_step_us(k1.moe_router_ns, ver.moe_router_ns),
            moe_gpu_us: avg_step_us(k1.moe_gpu_ns, ver.moe_gpu_ns),
            moe_finish_us: avg_step_us(k1.moe_finish_ns, ver.moe_finish_ns),
            bell_wait_exposed_us: avg_step_us(k1.bell_wait_exposed_ns, ver.bell_wait_exposed_ns),
            bell_overlapped_us: avg_step_us(k1.bell_overlapped_ns, ver.bell_overlapped_ns),
            lm_head_us: avg_step_us(k1.lm_head_ns, ver.lm_head_ns),
            lm_head_mode,
            draft_backbone_us,
            draft_head_us,
            draft_head_mode,
            sampler_us: 0.0,
            step_gpu_total_us: avg_step_us(k1.step_gpu_total_ns, ver.step_gpu_total_ns),
            step_gpu_active_us: avg_step_us(k1.step_gpu_active_ns, ver.step_gpu_active_ns),
        };

        let layers: Vec<ModelLayerTiming> = self
            .gpu_ts_profile
            .layers_all
            .iter()
            .map(LayerGpuTiming::to_profile_entry)
            .collect();

        let num_layers = self.meta.num_layers;
        let total_experts = self.meta.num_experts;
        let mut expert_map = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let vram_slots = self.experts.expert_cache.layer_slots(l).unwrap_or(0);
            let all_resident = self.experts.expert_cache.is_layer_all_resident(l);
            let ram_mapped_experts = (0..total_experts)
                .filter(|&e| {
                    self.experts
                        .expert_store
                        .locate(l, e)
                        .is_ok_and(|c| self.experts.expert_store.is_chunk_mapped(c.chunk_idx))
                })
                .count();
            let decode_vram_hits = self
                .experts
                .layer_decode_vram_hits
                .get(l)
                .copied()
                .unwrap_or(0);
            let decode_ram_hits = self
                .experts
                .layer_decode_ram_hits
                .get(l)
                .copied()
                .unwrap_or(0);
            let decode_disk_misses = self
                .experts
                .layer_decode_disk_misses
                .get(l)
                .copied()
                .unwrap_or(0);
            let decode_tot = decode_vram_hits
                .saturating_add(decode_ram_hits)
                .saturating_add(decode_disk_misses);
            let decode_vram_hit_pct = if decode_tot > 0 {
                (decode_vram_hits as f64 / decode_tot as f64) * 100.0
            } else if all_resident {
                100.0
            } else {
                0.0
            };
            let total_vram_hits = self
                .experts
                .layer_total_vram_hits
                .get(l)
                .copied()
                .unwrap_or(0);
            let total_ram_hits = self
                .experts
                .layer_total_ram_hits
                .get(l)
                .copied()
                .unwrap_or(0);
            let total_disk_misses = self
                .experts
                .layer_total_disk_misses
                .get(l)
                .copied()
                .unwrap_or(0);
            let promotions = self
                .experts
                .expert_cache
                .layer_telemetry(l)
                .map_or(0, |t| t.total_h2d_promotions);
            let evictions = self.experts.layer_evictions.get(l).copied().unwrap_or(0);
            let disk_fallback_ms = self
                .experts
                .layer_disk_fallback_ns
                .get(l)
                .copied()
                .unwrap_or(0) as f64
                / 1e6;
            expert_map.push(ModelExpertLayerMap {
                expert_layer: l,
                block_idx: l,
                role: "backbone".to_string(),
                vram_slots,
                total_experts,
                ram_mapped_experts,
                all_resident,
                decode_vram_hits,
                decode_ram_hits,
                decode_disk_misses,
                decode_vram_hit_pct,
                total_vram_hits,
                total_ram_hits,
                total_disk_misses,
                promotions,
                evictions,
                disk_fallback_ms,
            });
        }

        let bell_timing = self.experts.bell.timing_stats();
        let bell_bytes = bell_timing.total_bytes_processed;
        let bell_busy_ns = bell_timing.total_busy_ns;
        let achieved_cpu_bell_gb_s = if bell_busy_ns > 0 {
            (bell_bytes as f64 / (bell_busy_ns as f64 * 1e-9)) / 1e9
        } else {
            0.0
        };

        let sum_step_gpu_active_ns = k1.step_gpu_active_ns.saturating_add(ver.step_gpu_active_ns);
        let total_gpu_bytes = self.decode_gpu_bytes_total;
        let ts_gpu_bytes = self.decode_ts_gpu_bytes_total;
        let decode_steps = self.decode_byte_steps;
        let avg_gpu_bytes_per_step = total_gpu_bytes.checked_div(decode_steps).unwrap_or(0);
        let vram_roofline_gb_s = self.rt.info.vram_roofline_gb_s();
        let achieved_vram_gb_s_gpu_active = if sum_step_gpu_active_ns > 0 {
            (ts_gpu_bytes as f64 / (sum_step_gpu_active_ns as f64 * 1e-9)) / 1e9
        } else {
            0.0
        };
        let achieved_vram_gb_s_wall = if self.decode_wall_ns > 0 {
            (total_gpu_bytes as f64 / (self.decode_wall_ns as f64 * 1e-9)) / 1e9
        } else {
            0.0
        };
        let vram_roofline_util_pct =
            if vram_roofline_gb_s > 0.0 && achieved_vram_gb_s_gpu_active > 0.0 {
                100.0 * achieved_vram_gb_s_gpu_active / vram_roofline_gb_s
            } else {
                0.0
            };

        let roofline = ModelRooflineStats {
            mem_clock_khz: self.rt.info.mem_clock_khz,
            mem_bus_width_bits: self.rt.info.mem_bus_width_bits,
            vram_roofline_gb_s,
            achieved_vram_gb_s_gpu_active,
            achieved_vram_gb_s_wall,
            vram_roofline_util_pct,
            achieved_cpu_bell_gb_s,
            avg_gpu_bytes_per_step,
            total_gpu_bytes,
            decode_steps,
            sum_step_gpu_active_ns,
        };

        ModelProfileDetail {
            profile_timestamps_enabled: self.profile_timestamps,
            gpu_phases,
            raw_timestamps: self.gpu_ts_profile.clone(),
            layers,
            expert_map,
            roofline,
            vhead: ModelVHeadStats::default(),
            decode_wall_ns: self.decode_wall_ns,
            bell_bytes,
            bell_busy_ns,
        }
    }

    pub fn swap_lora(&mut self, path: Option<&Path>, scale: f32) -> Result<(), ModelError> {
        self.ensure_not_demoted()?;
        self.rt.bind_current_thread()?;
        self.rt.blocking_sync_compute()?;
        self.invalidate_cuda_graphs();
        match path {
            Some(p) => {
                let lf = DenseLoraFile::open(p)?;
                self.lora = Ds41GpuLoraSet::upload(&self.rt, &lf, scale, self.meta.num_layers)?;
                self.lora_file = Some(lf);
                self.lora_scale = scale;
            }
            None => {
                self.lora = Ds41GpuLoraSet::empty(&self.rt);
                self.lora_file = None;
                self.lora_scale = scale;
            }
        }
        Ok(())
    }

    pub fn forward_with_tap(
        &mut self,
        seq_slot: usize,
        tokens: &[u32],
        media: &[EncodedMediaSpan],
        tap: &mut EagerDebugTap,
    ) -> Result<DeepSeekV4ForwardOutput, ModelError> {
        self.ensure_not_demoted()?;
        self.spec_pending[seq_slot] = None;
        let is_dec = tokens.len() <= 8 && media.is_empty();
        let t_step = Instant::now();
        let rec_ts = self.profile_timestamps && is_dec;
        let scr = self
            .scratch
            .as_mut()
            .ok_or_else(|| ModelError::InvalidConfig("model scratch unallocated".into()))?;
        let (step, all_logits, layers, metrics) = run_contiguous_forward(
            &self.rt,
            &self.ds41_kernels,
            &self.sm89_kernels,
            &self.gemm,
            &self.meta,
            &self.dense,
            &self.token_embd,
            self.token_embd_dtype,
            &self.lora,
            &mut self.vram_vmm,
            &mut self.arena,
            &mut self.experts,
            &mut self.kv_mgr,
            self.engram.as_mut(),
            self.dspark.as_mut(),
            scr,
            seq_slot,
            tokens,
            media,
            is_dec,
            true,
            false,
            true,
            rec_ts,
            tap,
            self.cancel_flag.as_deref(),
        )?;
        if is_dec {
            self.record_decode_step_metrics(
                tokens.len() > 1,
                t_step.elapsed().as_nanos() as u64,
                &metrics,
            );
        }
        Ok(DeepSeekV4ForwardOutput {
            logits: all_logits,
            argmax_token: step.argmax_token,
            p_max: step.p_max,
            layers,
            expert_hits: step.expert_hits,
            expert_misses: step.expert_misses,
        })
    }

    pub fn capture_oracle_trace(
        &mut self,
        seq_slot: usize,
        prompt_tokens: &[u32],
    ) -> Result<CapturedTrace, ModelError> {
        self.reset_seq(seq_slot)?;
        let mut tap = EagerDebugTap::enabled(None);
        let out = self.forward_with_tap(seq_slot, prompt_tokens, &[], &mut tap)?;
        let n = prompt_tokens.len();
        let v = self.meta.vocab_size;
        let final_logits = out.logits[(n - 1) * v..n * v].to_vec();
        Ok(CapturedTrace {
            model_id: self.topology.model_id.clone(),
            prompt_tokens: prompt_tokens.to_vec(),
            hidden_size: self.meta.hidden_size as u32,
            vocab_size: v as u32,
            layers: out.layers,
            final_logits,
        })
    }

    fn ensure_not_demoted(&self) -> Result<(), ModelError> {
        if self.is_demoted.load(Ordering::Acquire) {
            return Err(ModelError::InvalidConfig(
                "DeepSeekV4Model is currently demoted to warm host RAM".into(),
            ));
        }
        Ok(())
    }

    fn drain_background_gpu(&mut self) -> Result<(), ModelError> {
        self.rt.bind_current_thread()?;
        if let Some(ref mut scr) = self.scratch {
            scr.drain_all_async();
        }
        self.experts.drain_expert_ptrs_sync();
        let completed = poll_and_sync_promotions_common(
            &self.rt,
            &self.experts.expert_store,
            &mut self.experts.expert_cache,
            &mut self.experts.in_flight_promotions,
            true,
        )?;
        if completed {
            self.experts.sync_expert_ptrs_to_gpu(&self.rt)?;
        }
        self.rt.blocking_sync_side()?;
        self.rt.blocking_sync_copy()?;
        self.rt.blocking_sync_compute()?;
        Ok(())
    }

    fn next_spec_rand_f32(&mut self) -> f32 {
        let mut z = self.spec_rng_state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        self.spec_rng_state = z;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        (((z >> 40) as u32) as f32) * (1.0 / 16_777_216.0)
    }

    fn reseed_expert_cache_for_expert_slabs(
        &mut self,
        mapped_expert_slabs: usize,
    ) -> Result<(), ModelError> {
        let total_experts = self.meta.num_layers * self.meta.num_experts;
        let slots_per_sb = (self.arena_superblock_bytes / self.experts.max_blob_bytes).max(1);
        let max_slots = self
            .initial_expert_slots_cap
            .unwrap_or(mapped_expert_slabs * slots_per_sb)
            .min(mapped_expert_slabs * slots_per_sb)
            .min(total_experts);
        let sbs_to_use = if max_slots == 0 {
            0
        } else {
            max_slots.div_ceil(slots_per_sb).min(mapped_expert_slabs)
        };
        let per_layer_slots = caldera_kv::allocate_weighted_slots(
            max_slots.min(sbs_to_use * slots_per_sb),
            self.meta.num_experts,
            &self.experts.slot_weights,
        );
        self.arena.expert_hi = 0;
        let mut cache = ExpertCacheBank::with_layer_slots(
            self.meta.num_experts,
            &per_layer_slots,
            K_VICTIM_HALF_LIFE,
        );
        if sbs_to_use > 0 {
            cache.allocate_striped_slots_from_arena(
                &mut self.arena,
                self.experts.max_blob_bytes,
                &self.experts.slot_weights,
            )?;
            while self.arena.expert_hi > sbs_to_use {
                let drop_n = self.arena.expert_hi - sbs_to_use;
                let _ = cache.shrink_top_superblocks(&mut self.arena, drop_n);
            }
            let mut per_layer_ranked: Vec<Vec<usize>> = vec![Vec::new(); self.meta.num_layers];
            let mut seen = vec![false; total_experts];
            for &(l, e) in &self.experts.rank_order {
                if l < self.meta.num_layers
                    && e < self.meta.num_experts
                    && !seen[l * self.meta.num_experts + e]
                {
                    seen[l * self.meta.num_experts + e] = true;
                    per_layer_ranked[l].push(e);
                }
            }
            for (l, ranked) in per_layer_ranked.iter_mut().enumerate() {
                for e in 0..self.meta.num_experts {
                    if !seen[l * self.meta.num_experts + e] {
                        ranked.push(e);
                    }
                }
            }
            let seeded = cache.seed_from_layer_profiles(&per_layer_ranked);
            if !seeded.is_empty() {
                seed_expert_cache_to_vram(
                    &self.rt,
                    &self.experts.expert_store,
                    self.experts.disk_fallback.as_ref(),
                    seeded,
                    self.experts.max_blob_bytes,
                )?;
            }
        }
        self.experts.expert_cache = cache;
        self.experts.sync_expert_ptrs_to_gpu(&self.rt)?;
        self.phase_profile.vram_expert_slots = self.experts.expert_cache.total_slots();
        self.phase_profile.arena_mapped_bytes = self.vram_vmm.mapped_bytes();
        Ok(())
    }

    fn save_slot_boundary_checkpoint_if_needed(
        &mut self,
        seq_slot: usize,
    ) -> Result<(), ModelError> {
        let cur_len = self.kv_mgr.slots[seq_slot].seq_len;
        if cur_len == 0
            || !cur_len.is_multiple_of(DS41_PARK_PAGE_TOKENS)
            || self.kv_mgr.slots[seq_slot]
                .checkpoints
                .contains_key(&cur_len)
        {
            return Ok(());
        }
        let dsp_bytes = if let Some(ref dsp) = self.dspark {
            dsp.export_slot_running_bytes(&self.rt, seq_slot)?
        } else {
            let dspark_raw_cap = crate::deepseek_v4::kv::DS41_DSPARK_SWA_WIN + DS41_SWA_SLACK;
            vec![
                0u8;
                crate::deepseek_v4::kv::DS41_DSPARK_STAGES
                    * dspark_raw_cap
                    * (self.meta.head_dim * 2 + 4)
                    + 3 * self.meta.hidden_size * 4
            ]
        };
        self.kv_mgr.save_page_boundary_checkpoint(
            &self.rt,
            seq_slot,
            self.engram.as_ref(),
            dsp_bytes,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn speculative_pair_b2_greedy_with_stops(
        &mut self,
        slot_a: usize,
        tok_a: u32,
        max_new_a: usize,
        banned_a: &[u32],
        stop_tokens_a: &[u32],
        slot_b: usize,
        tok_b: u32,
        max_new_b: usize,
        banned_b: &[u32],
        stop_tokens_b: &[u32],
    ) -> Result<(DeepSeekV4SpecStepResult, DeepSeekV4SpecStepResult), ModelError> {
        self.ensure_not_demoted()?;
        self.kv_mgr.validate_slot(slot_a)?;
        self.kv_mgr.validate_slot(slot_b)?;
        if slot_a == slot_b {
            return Err(ModelError::InvalidConfig(format!(
                "speculative_pair_b2_greedy_with_stops requires distinct slots, got {slot_a}"
            )));
        }
        self.spec_pending[slot_a] = None;
        self.spec_pending[slot_b] = None;

        let pos_a = self.kv_mgr.slots[slot_a].seq_len;
        let pos_b = self.kv_mgr.slots[slot_b].seq_len;
        let want_a = max_new_a.saturating_sub(1).min(3);
        let want_b = max_new_b.saturating_sub(1).min(3);

        let rec_ts = self.profile_timestamps;
        let mut draft_ts_a = None;
        let mut draft_ts_b = None;
        let (drafts_a, drafts_b) = if let Some(ref mut dsp) = self.dspark
            && dsp.is_resident()
        {
            let da = if want_a > 0 && pos_a > 0 {
                let t_d = Instant::now();
                let (toks, _, dts) = dsp.draft_chain(
                    &self.rt,
                    &self.ds41_kernels,
                    &self.sm89_kernels,
                    &self.gemm,
                    &self.meta,
                    &self.token_embd,
                    self.token_embd_dtype,
                    self.dense.output_weight,
                    slot_a,
                    pos_a,
                    tok_a,
                    want_a,
                    rec_ts,
                )?;
                draft_ts_a = dts;
                self.dspark_draft_ns = self
                    .dspark_draft_ns
                    .saturating_add(t_d.elapsed().as_nanos() as u64);
                self.dspark_calls = self.dspark_calls.saturating_add(1);
                self.dspark_drafted_tokens =
                    self.dspark_drafted_tokens.saturating_add(toks.len() as u64);
                toks
            } else {
                Vec::new()
            };
            let db = if want_b > 0 && pos_b > 0 {
                let t_d = Instant::now();
                let (toks, _, dts) = dsp.draft_chain(
                    &self.rt,
                    &self.ds41_kernels,
                    &self.sm89_kernels,
                    &self.gemm,
                    &self.meta,
                    &self.token_embd,
                    self.token_embd_dtype,
                    self.dense.output_weight,
                    slot_b,
                    pos_b,
                    tok_b,
                    want_b,
                    rec_ts,
                )?;
                draft_ts_b = dts;
                self.dspark_draft_ns = self
                    .dspark_draft_ns
                    .saturating_add(t_d.elapsed().as_nanos() as u64);
                self.dspark_calls = self.dspark_calls.saturating_add(1);
                self.dspark_drafted_tokens =
                    self.dspark_drafted_tokens.saturating_add(toks.len() as u64);
                toks
            } else {
                Vec::new()
            };
            (da, db)
        } else {
            (Vec::new(), Vec::new())
        };
        self.record_dspark_timestamps(draft_ts_a);
        self.record_dspark_timestamps(draft_ts_b);

        let mut ver_a = Vec::with_capacity(1 + drafts_a.len());
        ver_a.push(tok_a);
        ver_a.extend_from_slice(&drafts_a);
        let mut ver_b = Vec::with_capacity(1 + drafts_b.len());
        ver_b.push(tok_b);
        ver_b.extend_from_slice(&drafts_b);

        let t_step = Instant::now();
        let scr = self
            .scratch
            .as_mut()
            .ok_or_else(|| ModelError::InvalidConfig("model scratch unallocated".into()))?;
        let (all_logits, _, _, metrics) = run_multi_slot_decode_forward(
            &self.rt,
            &self.ds41_kernels,
            &self.sm89_kernels,
            &self.gemm,
            &self.meta,
            &self.dense,
            &self.token_embd,
            self.token_embd_dtype,
            &self.lora,
            &mut self.vram_vmm,
            &mut self.arena,
            &mut self.experts,
            &mut self.kv_mgr,
            self.engram.as_mut(),
            self.dspark.as_mut(),
            scr,
            &[(slot_a, &ver_a), (slot_b, &ver_b)],
            true,
            rec_ts,
            self.cancel_flag.as_deref(),
        )?;
        self.record_decode_step_metrics(
            ver_a.len() > 1 || ver_b.len() > 1,
            t_step.elapsed().as_nanos() as u64,
            &metrics,
        );

        let v = self.meta.vocab_size;
        let accept_slot = |row_offset: usize,
                           drafts: &[u32],
                           max_new: usize,
                           banned: &[u32],
                           stops: &[u32]|
         -> (usize, Vec<u32>, Vec<f32>) {
            let d_len = drafts.len();
            let cap = max_new.max(1).min(1 + d_len);
            let mut accepted = 0usize;
            let mut emitted = Vec::with_capacity(1 + d_len);
            let mut emitted_pmax = Vec::with_capacity(1 + d_len);
            for (k, &d_tok) in drafts.iter().enumerate() {
                let row = &all_logits[(row_offset + k) * v..(row_offset + k + 1) * v];
                let (pick, pm) = compute_argmax_and_pmax(row, banned);
                emitted.push(pick);
                emitted_pmax.push(pm);
                if emitted.len() >= cap || stops.contains(&pick) {
                    if pick == d_tok {
                        accepted += 1;
                    }
                    break;
                }
                if pick == d_tok {
                    accepted += 1;
                } else {
                    break;
                }
            }
            if accepted == d_len && emitted.len() < cap {
                let stopped = emitted.last().is_some_and(|t| stops.contains(t));
                if !stopped {
                    let row = &all_logits[(row_offset + d_len) * v..(row_offset + d_len + 1) * v];
                    let (pick, pm) = compute_argmax_and_pmax(row, banned);
                    emitted.push(pick);
                    emitted_pmax.push(pm);
                }
            }
            (accepted, emitted, emitted_pmax)
        };

        let (acc_a, emitted_a, pmax_a) =
            accept_slot(0, &drafts_a, max_new_a, banned_a, stop_tokens_a);
        let (acc_b, emitted_b, pmax_b) =
            accept_slot(ver_a.len(), &drafts_b, max_new_b, banned_b, stop_tokens_b);

        let keep_a = emitted_a.len();
        if keep_a < ver_a.len() {
            let rewound = self.rewind_seq(slot_a, pos_a + keep_a)?;
            if !rewound {
                return Err(ModelError::InvalidConfig(
                    "DSpark B=2 verify rejection rewind failed on slot_a".into(),
                ));
            }
        }
        self.save_slot_boundary_checkpoint_if_needed(slot_a)?;

        let keep_b = emitted_b.len();
        if keep_b < ver_b.len() {
            let rewound = self.rewind_seq(slot_b, pos_b + keep_b)?;
            if !rewound {
                return Err(ModelError::InvalidConfig(
                    "DSpark B=2 verify rejection rewind failed on slot_b".into(),
                ));
            }
        }
        self.save_slot_boundary_checkpoint_if_needed(slot_b)?;

        let next_a = *emitted_a.last().expect("emitted_a non-empty");
        let next_b = *emitted_b.last().expect("emitted_b non-empty");

        Ok((
            DeepSeekV4SpecStepResult {
                accepted_draft_count: acc_a,
                drafted_count: drafts_a.len(),
                emitted_tokens: emitted_a,
                emitted_pmax: pmax_a,
                next_anchor: next_a,
            },
            DeepSeekV4SpecStepResult {
                accepted_draft_count: acc_b,
                drafted_count: drafts_b.len(),
                emitted_tokens: emitted_b,
                emitted_pmax: pmax_b,
                next_anchor: next_b,
            },
        ))
    }

    fn promote_from_warm_ram_try(&mut self) -> Result<usize, ModelError> {
        self.rt.bind_current_thread()?;
        let _ = self.vram_broker.release_all_free_slabs();

        let mut promoted_from_warm = false;
        if self.warm_dense_bundle.is_populated() {
            let new_dense_slab = GpuBuffer::alloc(&self.rt, self.dense.slab_bytes)?;
            let dense_slice = [WarmGpuSlice::new(
                new_dense_slab.dev_ptr(),
                self.dense.slab_bytes,
            )];
            if self
                .warm_dense_bundle
                .try_promote_warm_ram_to_gpu(&dense_slice, self.rt.copy_stream)?
                .is_some()
            {
                self.dense.rebase(new_dense_slab);
                promoted_from_warm = true;
            }
        }
        if !promoted_from_warm {
            let gguf = GgufFile::open(&self.gguf_path)?;
            self.dense = load_trunk_dense_gpu(
                &self.rt,
                &gguf,
                &self.gguf_path,
                &self.meta,
                self.dense_requant_q6k,
                self.experts.disk_fallback.direct_pool(),
            )?;
        }

        if let Some(ref lf) = self.lora_file {
            self.lora =
                Ds41GpuLoraSet::upload(&self.rt, lf, self.lora_scale, self.meta.num_layers)?;
        }

        if let Some(ref mut dsp) = self.dspark {
            dsp.promote_slot_rings(&self.rt)?;
            let _ = dsp.reload_to_gpu(&self.rt)?;
            dsp.set_cuda_graphs_enabled(self.cuda_graphs_enabled);
        }

        let max_chunk = DS41_MAX_PREFILL_CHUNK
            .min(self.topology.max_context_len)
            .max(8);
        let mut new_scr = Ds41ForwardScratch::alloc(
            &self.rt,
            &self.meta,
            max_chunk,
            self.experts.max_blob_bytes,
        )?;
        new_scr.layer_graphs.set_enabled(self.cuda_graphs_enabled);
        self.scratch = Some(new_scr);

        let reserve_slabs = self.vram_vmm.slab_count();
        let target_slabs = if self.is_shared_vram_broker {
            usable_live_vmm_slabs(&self.rt, &self.vram_broker, reserve_slabs)?
        } else {
            reserve_slabs
        };
        let kv_top = reserve_slabs - 1;
        self.vram_vmm.map_slab(kv_top)?;
        let exp_target = target_slabs.saturating_sub(1).min(kv_top);
        let mut mapped_exp = 0usize;
        for idx in 0..exp_target {
            match self.vram_vmm.map_slab(idx) {
                Ok(_) => mapped_exp += 1,
                Err(CudaError::OutOfArena) => break,
                Err(e) => return Err(ModelError::Cuda(e)),
            }
        }
        self.arena = TwoSidedSuperblockArena::new(
            self.vram_vmm.base_ptr(),
            self.vram_vmm.reserved_bytes(),
            self.arena_superblock_bytes,
        );

        self.experts.reload_tables_to_gpu(&self.rt)?;
        self.reseed_expert_cache_for_expert_slabs(mapped_exp)?;

        let mut dspark_ref = self.dspark.as_mut();
        let mut dsp_restore =
            |_rt: &CudaRuntime, sl: usize, _toks: usize, blob: &[u8]| -> Result<(), ModelError> {
                if let Some(ref mut d) = dspark_ref {
                    d.import_slot_running_bytes(sl, blob)?;
                }
                Ok(())
            };
        let arena_base_ptr = self.vram_vmm.base_ptr();
        let reclaimed = self.kv_mgr.promote_all_slots(
            &self.rt,
            &mut self.vram_vmm,
            &mut self.arena,
            &mut self.experts.expert_cache,
            &self.topology,
            arena_base_ptr,
            &self.warm_slot_snaps,
            self.engram.as_mut(),
            &mut dsp_restore,
        )?;
        if reclaimed {
            self.experts.sync_expert_ptrs_to_gpu(&self.rt)?;
        }
        self.warm_slot_snaps.clear();

        self.is_demoted.store(false, Ordering::Release);
        Ok(self.vram_used_bytes())
    }
}

impl Model for DeepSeekV4Model {
    fn config(&self) -> &ModelConfig {
        &self.model_config
    }

    fn estimated_cold_weights_bytes(&self) -> u64 {
        self.experts.pack.file_len
    }

    fn estimated_kv_bytes_per_token(&self) -> usize {
        self.kv_mgr
            .sources
            .iter()
            .map(|s| (s.comp_row_bytes + s.idxk_row_bytes).div_ceil(s.ratio))
            .sum()
    }
}

impl ModelBackend for DeepSeekV4Model {
    fn topology(&self) -> &ModelTopology {
        &self.topology
    }

    fn seq_len(&self, seq_slot: usize) -> usize {
        self.kv_mgr.slots.get(seq_slot).map_or(0, |s| s.seq_len)
    }

    fn reset_seq(&mut self, seq_slot: usize) -> Result<(), ModelError> {
        self.ensure_not_demoted()?;
        self.kv_mgr.validate_slot(seq_slot)?;
        self.spec_pending[seq_slot] = None;
        self.invalidate_cuda_graphs();
        self.kv_mgr.reset_slot(&self.rt, seq_slot)?;
        if let Some(ref mut eng) = self.engram {
            eng.reset_history(seq_slot);
        }
        if let Some(ref mut dsp) = self.dspark {
            dsp.reset_slot(seq_slot)?;
        }
        Ok(())
    }

    fn rewind_seq(&mut self, seq_slot: usize, target_len: usize) -> Result<bool, ModelError> {
        self.ensure_not_demoted()?;
        self.kv_mgr.validate_slot(seq_slot)?;
        self.spec_pending[seq_slot] = None;
        let pages_before = self.kv_mgr.slots[seq_slot].page_handles.len();
        let mut dspark_ref = self.dspark.as_mut();
        let mut dspark_rw = |rt: &CudaRuntime,
                             sl: usize,
                             tl: usize,
                             blob: Option<&[u8]>|
         -> Result<(), ModelError> {
            if let Some(ref mut d) = dspark_ref {
                d.rewind_slot(rt, sl, tl, blob)?;
            }
            Ok(())
        };
        let ok = self.kv_mgr.rewind_slot(
            &self.rt,
            seq_slot,
            target_len,
            self.engram.as_mut(),
            &mut dspark_rw,
        )?;
        if self.kv_mgr.slots[seq_slot].page_handles.len() != pages_before
            && let Some(ref mut scr) = self.scratch
        {
            scr.layer_graphs.invalidate_all();
        }
        Ok(ok)
    }

    fn rewind_candidates_le(&self, seq_slot: usize, max_len: usize) -> Option<Vec<usize>> {
        let s = self.kv_mgr.slots.get(seq_slot)?;
        let cur = s.seq_len;
        let mut cands: Vec<usize> = s
            .checkpoints
            .keys()
            .copied()
            .filter(|&p| p <= max_len && p <= cur)
            .collect();
        let lo = cur.saturating_sub(DS41_SWA_SLACK);
        for p in lo..=cur.min(max_len) {
            if p > 0 && !cands.contains(&p) {
                cands.push(p);
            }
        }
        cands.sort_unstable_by(|a, b| b.cmp(a));
        Some(cands)
    }

    fn clone_seq_prefix(
        &mut self,
        src_slot: usize,
        dst_slot: usize,
        prefix_len: usize,
    ) -> Result<bool, ModelError> {
        self.ensure_not_demoted()?;
        self.kv_mgr.validate_slot(src_slot)?;
        self.kv_mgr.validate_slot(dst_slot)?;
        self.spec_pending[dst_slot] = None;

        let dspark_ptr = self.dspark.as_mut();
        let (ok, reclaimed) = if let Some(dsp) = dspark_ptr {
            let mut dsp_clone =
                |rt: &CudaRuntime, src: usize, dst: usize, plen: usize, blob: Option<&[u8]>| {
                    dsp.clone_slot(rt, src, dst, plen, blob)
                };
            let dsp_exp = |_rt: &CudaRuntime, _sl: usize| Ok(Vec::new());
            self.kv_mgr.clone_prefix(
                &self.rt,
                &mut self.vram_vmm,
                &mut self.arena,
                &mut self.experts.expert_cache,
                src_slot,
                dst_slot,
                prefix_len,
                self.engram.as_mut(),
                &mut dsp_clone,
                &dsp_exp,
            )?
        } else {
            let mut noop_clone =
                |_rt: &CudaRuntime, _s: usize, _d: usize, _p: usize, _b: Option<&[u8]>| Ok(());
            let noop_exp = |_rt: &CudaRuntime, _sl: usize| Ok(Vec::new());
            self.kv_mgr.clone_prefix(
                &self.rt,
                &mut self.vram_vmm,
                &mut self.arena,
                &mut self.experts.expert_cache,
                src_slot,
                dst_slot,
                prefix_len,
                self.engram.as_mut(),
                &mut noop_clone,
                &noop_exp,
            )?
        };
        if reclaimed {
            self.experts.sync_expert_ptrs_to_gpu(&self.rt)?;
        }
        self.invalidate_cuda_graphs();
        Ok(ok)
    }

    fn set_cancel_flag(&mut self, cancel: Option<Arc<AtomicBool>>) {
        self.cancel_flag = cancel;
    }

    fn prefill_chunk(
        &mut self,
        seq_slot: usize,
        tokens: &[u32],
        media: &[EncodedMediaSpan],
    ) -> Result<ForwardStepOutput, ModelError> {
        self.prefill_chunk_with_opts(
            seq_slot,
            tokens,
            media,
            PrefillChunkOptions {
                want_logits: true,
                want_greedy: true,
                populate_drafter: true,
            },
            &[],
        )
    }

    fn prefill_chunk_with_opts(
        &mut self,
        seq_slot: usize,
        tokens: &[u32],
        media: &[EncodedMediaSpan],
        opts: PrefillChunkOptions,
        banned_tokens: &[u32],
    ) -> Result<ForwardStepOutput, ModelError> {
        self.ensure_not_demoted()?;
        self.kv_mgr.validate_slot(seq_slot)?;
        self.spec_pending[seq_slot] = None;
        let scr = self
            .scratch
            .as_mut()
            .ok_or_else(|| ModelError::InvalidConfig("model scratch unallocated".into()))?;
        let need_logits = opts.want_logits || !banned_tokens.is_empty();
        let mut no_tap = EagerDebugTap::disabled();
        let (mut step, _, _, _) = run_contiguous_forward(
            &self.rt,
            &self.ds41_kernels,
            &self.sm89_kernels,
            &self.gemm,
            &self.meta,
            &self.dense,
            &self.token_embd,
            self.token_embd_dtype,
            &self.lora,
            &mut self.vram_vmm,
            &mut self.arena,
            &mut self.experts,
            &mut self.kv_mgr,
            self.engram.as_mut(),
            self.dspark.as_mut(),
            scr,
            seq_slot,
            tokens,
            media,
            false,
            false,
            need_logits,
            opts.populate_drafter,
            false,
            &mut no_tap,
            self.cancel_flag.as_deref(),
        )?;
        if !banned_tokens.is_empty()
            && let Some(ref mut lg) = step.logits_f32
        {
            for &b in banned_tokens {
                if let Some(v) = lg.get_mut(b as usize) {
                    *v = f32::NEG_INFINITY;
                }
            }
            let (am, pm) = compute_argmax_and_pmax(lg, &[]);
            step.argmax_token = am;
            step.p_max = pm;
            if !opts.want_logits {
                step.logits_f32 = None;
            }
        }
        Ok(step)
    }

    fn decode_one(
        &mut self,
        seq_slot: usize,
        token: u32,
        want_logits: bool,
    ) -> Result<ForwardStepOutput, ModelError> {
        self.ensure_not_demoted()?;
        self.kv_mgr.validate_slot(seq_slot)?;
        self.spec_pending[seq_slot] = None;
        let t_step = Instant::now();
        let rec_ts = self.profile_timestamps;
        let scr = self
            .scratch
            .as_mut()
            .ok_or_else(|| ModelError::InvalidConfig("model scratch unallocated".into()))?;
        let mut no_tap = EagerDebugTap::disabled();
        let (step, _, _, metrics) = run_contiguous_forward(
            &self.rt,
            &self.ds41_kernels,
            &self.sm89_kernels,
            &self.gemm,
            &self.meta,
            &self.dense,
            &self.token_embd,
            self.token_embd_dtype,
            &self.lora,
            &mut self.vram_vmm,
            &mut self.arena,
            &mut self.experts,
            &mut self.kv_mgr,
            self.engram.as_mut(),
            self.dspark.as_mut(),
            scr,
            seq_slot,
            &[token],
            &[],
            true,
            false,
            want_logits,
            true,
            rec_ts,
            &mut no_tap,
            self.cancel_flag.as_deref(),
        )?;
        self.record_decode_step_metrics(false, t_step.elapsed().as_nanos() as u64, &metrics);
        Ok(step)
    }

    fn decode_batch(
        &mut self,
        items: &[StepBatchItem<'_>],
        want_logits: bool,
    ) -> Result<Vec<ForwardStepOutput>, ModelError> {
        self.ensure_not_demoted()?;
        if items.is_empty() {
            return Ok(Vec::new());
        }
        let mut outs = Vec::with_capacity(items.len());
        let mut cursor = 0usize;
        while cursor < items.len() {
            let mut end = cursor + 1;
            while end < items.len() && end - cursor < 8 {
                let s = items[end].seq_slot;
                if items[cursor..end].iter().any(|prev| prev.seq_slot == s) {
                    break;
                }
                end += 1;
            }
            let group = &items[cursor..end];
            if group.len() == 1 {
                let item = &group[0];
                let need_lg = want_logits || !item.banned_tokens.is_empty();
                let mut step = self.decode_one(item.seq_slot, item.token, need_lg)?;
                if !item.banned_tokens.is_empty()
                    && let Some(ref mut lg) = step.logits_f32
                {
                    for &b in item.banned_tokens {
                        if let Some(v) = lg.get_mut(b as usize) {
                            *v = f32::NEG_INFINITY;
                        }
                    }
                    let (am, pm) = compute_argmax_and_pmax(lg, &[]);
                    step.argmax_token = am;
                    step.p_max = pm;
                    if !want_logits {
                        step.logits_f32 = None;
                    }
                }
                outs.push(step);
            } else {
                let mut tok_storage: Vec<[u32; 1]> = Vec::with_capacity(group.len());
                for item in group {
                    self.kv_mgr.validate_slot(item.seq_slot)?;
                    self.spec_pending[item.seq_slot] = None;
                    tok_storage.push([item.token]);
                }
                let spans: Vec<(usize, &[u32])> = group
                    .iter()
                    .zip(tok_storage.iter())
                    .map(|(it, tk)| (it.seq_slot, tk.as_slice()))
                    .collect();
                let t_step = Instant::now();
                let rec_ts = self.profile_timestamps;
                let scr = self
                    .scratch
                    .as_mut()
                    .ok_or_else(|| ModelError::InvalidConfig("model scratch unallocated".into()))?;
                let (all_logits, hits, misses, metrics) = run_multi_slot_decode_forward(
                    &self.rt,
                    &self.ds41_kernels,
                    &self.sm89_kernels,
                    &self.gemm,
                    &self.meta,
                    &self.dense,
                    &self.token_embd,
                    self.token_embd_dtype,
                    &self.lora,
                    &mut self.vram_vmm,
                    &mut self.arena,
                    &mut self.experts,
                    &mut self.kv_mgr,
                    self.engram.as_mut(),
                    self.dspark.as_mut(),
                    scr,
                    &spans,
                    true,
                    rec_ts,
                    self.cancel_flag.as_deref(),
                )?;
                self.record_decode_step_metrics(
                    false,
                    t_step.elapsed().as_nanos() as u64,
                    &metrics,
                );
                let v = self.meta.vocab_size;
                for (i, item) in group.iter().enumerate() {
                    let row = &all_logits[i * v..(i + 1) * v];
                    let (argmax_token, p_max, logits_f32) = if want_logits {
                        let mut lg = row.to_vec();
                        for &b in item.banned_tokens {
                            if let Some(val) = lg.get_mut(b as usize) {
                                *val = f32::NEG_INFINITY;
                            }
                        }
                        let (am, pm) = compute_argmax_and_pmax(&lg, &[]);
                        (am, pm, Some(lg))
                    } else {
                        let (am, pm) = compute_argmax_and_pmax(row, item.banned_tokens);
                        (am, pm, None)
                    };
                    outs.push(ForwardStepOutput {
                        logits_f32,
                        argmax_token,
                        p_max,
                        expert_hits: if i == 0 { hits } else { 0 },
                        expert_misses: if i == 0 { misses } else { 0 },
                    });
                }
            }
            cursor = end;
        }
        Ok(outs)
    }

    fn bind_current_thread(&self) -> Result<(), ModelError> {
        Ok(self.rt.bind_current_thread()?)
    }

    fn sync_streams(&self) -> Result<(), ModelError> {
        self.rt.bind_current_thread()?;
        self.rt.blocking_sync_side()?;
        self.rt.blocking_sync_copy()?;
        self.rt.blocking_sync_compute()?;
        Ok(())
    }

    fn expert_cache_stats(&self) -> (u64, u64) {
        (self.experts.total_hits, self.experts.total_misses)
    }

    fn expert_cache_decode_stats(&self) -> Option<(u64, u64)> {
        Some((self.experts.decode_hits, self.experts.decode_misses))
    }

    fn disk_fallback_stats(&self) -> (u64, u64) {
        self.experts.disk_fallback.stats()
    }

    fn vram_used_bytes(&self) -> usize {
        if self.is_demoted.load(Ordering::Acquire) {
            return 0;
        }
        let dense_b = self.dense.slab.len() + self.lora.slab.len();
        let dsp_b = self
            .dspark
            .as_ref()
            .map_or(0, |d| d.resident_vram_bytes() + d.slot_rings_vram_bytes());
        let scr_b = self
            .scratch
            .as_ref()
            .map_or(0, Ds41ForwardScratch::vram_bytes);
        let tbl_b = self.experts.vram_bytes();
        let kv_run_b = self.kv_mgr.running_gpu_bytes();
        dense_b + dsp_b + scr_b + tbl_b + kv_run_b + self.vram_vmm.mapped_bytes()
    }

    fn host_ram_used_bytes(&self) -> usize {
        self.token_embd.host_bytes()
            + self.experts.expert_store.mapped_bytes()
            + self.experts.pinned_host_bytes()
            + self
                .scratch
                .as_ref()
                .map_or(0, Ds41ForwardScratch::pinned_host_bytes)
            + self
                .dspark
                .as_ref()
                .map_or(0, Ds41DSparkDrafter::pinned_host_bytes)
            + self
                .vision
                .as_ref()
                .map_or(0, Ds41VisionEncoder::host_bytes)
            + self.warm_dense_bundle.shadow_bytes()
    }

    fn set_profile_timestamps(&mut self, enabled: bool) -> bool {
        DeepSeekV4Model::set_profile_timestamps(self, enabled);
        DeepSeekV4Model::profile_timestamps_enabled(self)
    }

    fn profile_timestamps_enabled(&self) -> bool {
        DeepSeekV4Model::profile_timestamps_enabled(self)
    }

    fn profile_detail(&self) -> Option<ModelProfileDetail> {
        Some(DeepSeekV4Model::profile_detail(self))
    }

    fn reset_profile_detail(&mut self) {
        DeepSeekV4Model::reset_phase_profile(self);
    }

    fn as_speculative(&mut self) -> Option<&mut dyn SpeculativeBackend> {
        Some(self)
    }

    fn as_vision(&mut self) -> Option<&mut dyn VisionBackend> {
        self.vision
            .is_some()
            .then_some(self as &mut dyn VisionBackend)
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

impl SpeculativeBackend for DeepSeekV4Model {
    fn max_draft_depth(&self) -> usize {
        5
    }

    fn owns_kv_cache(&self) -> bool {
        true
    }

    fn has_neural_drafter(&self) -> bool {
        self.dspark
            .as_ref()
            .is_some_and(Ds41DSparkDrafter::is_resident)
    }

    fn draft_proposal(
        &mut self,
        seq_slot: usize,
        last_token: u32,
        depth: usize,
    ) -> Result<DraftProposal, ModelError> {
        self.ensure_not_demoted()?;
        self.kv_mgr.validate_slot(seq_slot)?;
        self.spec_pending[seq_slot] = Some(last_token);
        let want = depth.min(self.max_draft_depth());
        let seq_len = self.kv_mgr.slots[seq_slot].seq_len;
        let Some(ref mut dsp) = self.dspark else {
            return Ok(DraftProposal::Chain {
                tokens: Vec::new(),
                proposal_probs: None,
            });
        };
        if want == 0 || !dsp.is_resident() || seq_len == 0 {
            return Ok(DraftProposal::Chain {
                tokens: Vec::new(),
                proposal_probs: None,
            });
        }
        let t_draft = Instant::now();
        let rec_ts = self.profile_timestamps;
        let (tokens, probs, draft_ts) = dsp.draft_chain(
            &self.rt,
            &self.ds41_kernels,
            &self.sm89_kernels,
            &self.gemm,
            &self.meta,
            &self.token_embd,
            self.token_embd_dtype,
            self.dense.output_weight,
            seq_slot,
            seq_len,
            last_token,
            want,
            rec_ts,
        )?;
        self.dspark_draft_ns = self
            .dspark_draft_ns
            .saturating_add(t_draft.elapsed().as_nanos() as u64);
        self.dspark_calls = self.dspark_calls.saturating_add(1);
        self.dspark_drafted_tokens = self
            .dspark_drafted_tokens
            .saturating_add(tokens.len() as u64);
        self.record_dspark_timestamps(draft_ts);
        Ok(DraftProposal::Chain {
            proposal_probs: (!tokens.is_empty()).then_some(probs),
            tokens,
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
        self.kv_mgr.validate_slot(seq_slot)?;
        let last_token = self.spec_pending[seq_slot].take().ok_or_else(|| {
            ModelError::InvalidConfig(
                "verify_proposal called without a preceding draft_proposal on seq_slot".into(),
            )
        })?;
        let (drafts, prop_probs) = match proposal {
            DraftProposal::Chain {
                tokens,
                proposal_probs,
            } => (tokens.as_slice(), proposal_probs.as_deref()),
            DraftProposal::Tree { .. } => {
                return Err(ModelError::UnsupportedArch(
                    "DeepSeekV4Model DSpark verifier supports Chain proposals only".into(),
                ));
            }
        };

        let pre_len = self.kv_mgr.slots[seq_slot].seq_len;
        let mut verify_tokens = Vec::with_capacity(1 + drafts.len());
        verify_tokens.push(last_token);
        verify_tokens.extend_from_slice(drafts);

        let t_step = Instant::now();
        let is_dec = verify_tokens.len() <= 8;
        let rec_ts = self.profile_timestamps && is_dec;
        let scr = self
            .scratch
            .as_mut()
            .ok_or_else(|| ModelError::InvalidConfig("model scratch unallocated".into()))?;
        let mut no_tap = EagerDebugTap::disabled();
        let (step, all_logits, _, metrics) = run_contiguous_forward(
            &self.rt,
            &self.ds41_kernels,
            &self.sm89_kernels,
            &self.gemm,
            &self.meta,
            &self.dense,
            &self.token_embd,
            self.token_embd_dtype,
            &self.lora,
            &mut self.vram_vmm,
            &mut self.arena,
            &mut self.experts,
            &mut self.kv_mgr,
            self.engram.as_mut(),
            self.dspark.as_mut(),
            scr,
            seq_slot,
            &verify_tokens,
            &[],
            is_dec,
            true,
            false,
            true,
            rec_ts,
            &mut no_tap,
            self.cancel_flag.as_deref(),
        )?;
        if is_dec {
            self.record_decode_step_metrics(
                verify_tokens.len() > 1,
                t_step.elapsed().as_nanos() as u64,
                &metrics,
            );
        }

        let v = self.meta.vocab_size;
        let mut accepted_tokens = Vec::with_capacity(drafts.len());
        let mut p_max_values = Vec::with_capacity(drafts.len() + 1);
        let bonus_token: u32 = if temperature <= 0.0 {
            let mut b_tok = 0u32;
            let mut all_accepted = true;
            for (i, &d_tok) in drafts.iter().enumerate() {
                let row = &all_logits[i * v..(i + 1) * v];
                let (target_tok, pm) = compute_argmax_and_pmax(row, banned_tokens);
                p_max_values.push(pm);
                if target_tok == d_tok {
                    accepted_tokens.push(d_tok);
                } else {
                    b_tok = target_tok;
                    all_accepted = false;
                    break;
                }
            }
            if all_accepted {
                let row = &all_logits[drafts.len() * v..(drafts.len() + 1) * v];
                let (target_tok, pm) = compute_argmax_and_pmax(row, banned_tokens);
                p_max_values.push(pm);
                b_tok = target_tok;
            }
            b_tok
        } else {
            let mut b_tok = 0u32;
            let mut all_accepted = true;
            for (i, &d_tok) in drafts.iter().enumerate() {
                let row = &all_logits[i * v..(i + 1) * v];
                let (p_dist, pm) = build_target_probs(row, temperature, top_p, banned_tokens);
                p_max_values.push(pm);
                let p_d = p_dist.get(d_tok as usize).copied().unwrap_or(0.0);
                let q_d = prop_probs
                    .and_then(|ps| ps.get(i))
                    .copied()
                    .unwrap_or(1.0)
                    .max(1.0e-6);
                let accept_p = (p_d / q_d).min(1.0);
                let r = self.next_spec_rand_f32();
                if r < accept_p && p_d > 0.0 {
                    accepted_tokens.push(d_tok);
                } else {
                    let mut resid = p_dist;
                    if let Some(slot) = resid.get_mut(d_tok as usize) {
                        *slot = (*slot - q_d).max(0.0);
                    }
                    let r_sum: f32 = resid.iter().sum();
                    let u = self.next_spec_rand_f32();
                    if r_sum > 1.0e-8 {
                        let inv = 1.0 / r_sum;
                        for val in &mut resid {
                            *val *= inv;
                        }
                        b_tok = sample_categorical(&resid, u);
                    } else {
                        let (fb_dist, _) =
                            build_target_probs(row, temperature, top_p, banned_tokens);
                        b_tok = sample_categorical(&fb_dist, u);
                    }
                    all_accepted = false;
                    break;
                }
            }
            if all_accepted {
                let row = &all_logits[drafts.len() * v..(drafts.len() + 1) * v];
                let (p_dist, pm) = build_target_probs(row, temperature, top_p, banned_tokens);
                p_max_values.push(pm);
                let u = self.next_spec_rand_f32();
                b_tok = sample_categorical(&p_dist, u);
            }
            b_tok
        };

        let accepted_chain_len = 1 + accepted_tokens.len();
        if accepted_chain_len < verify_tokens.len() {
            let rewound = self.rewind_seq(seq_slot, pre_len + accepted_chain_len)?;
            if !rewound {
                return Err(ModelError::InvalidConfig(
                    "DSpark verify rejection rewind failed within SWA slack".into(),
                ));
            }
        }
        self.save_slot_boundary_checkpoint_if_needed(seq_slot)?;

        Ok(VerifyOutcome {
            accepted_tokens,
            bonus_token,
            p_max_values,
            expert_hits: step.expert_hits,
            expert_misses: step.expert_misses,
        })
    }
}

impl VisionBackend for DeepSeekV4Model {
    fn plan_media(&self, input: &MediaInput) -> Result<PlannedMedia, ModelError> {
        let vis = self
            .vision
            .as_ref()
            .ok_or_else(|| ModelError::InvalidConfig("model has no vision encoder".into()))?;
        vis.plan_media(input)
    }

    fn encode_media(&mut self, input: &MediaInput) -> Result<Arc<EncodedMedia>, ModelError> {
        self.ensure_not_demoted()?;
        if self.vision.is_none() {
            return Err(ModelError::InvalidConfig(
                "model has no vision encoder".into(),
            ));
        }
        match input {
            MediaInput::Image { bytes, .. } => {
                let content_hash = VisionEmbeddingCache::hash_bytes(bytes);
                if let Some(hit) = self
                    .vision
                    .as_mut()
                    .and_then(|v| v.cache.get(&content_hash))
                {
                    return Ok(hit);
                }
                let decoded = decode_image_bytes(bytes)?;
                let (plan, n_slabs) = {
                    let vis = self.vision.as_ref().expect("checked Some");
                    let p = plan_ds41_image(decoded.width, decoded.height, &vis.cfg)?;
                    let req = vis.required_transient_bytes(p);
                    let slabs = req.div_ceil(self.vram_broker.slab_bytes().max(1)).max(1);
                    (p, slabs)
                };

                let mut shrunk_bytes = 0usize;
                let lease = match self.vram_broker.borrow_transient(n_slabs) {
                    Ok(l) => l,
                    Err(CudaError::OutOfArena) => {
                        let need_bytes = n_slabs * self.vram_broker.slab_bytes();
                        shrunk_bytes = self.shrink_vram_bytes(need_bytes)?;
                        let _ = self.vram_broker.release_all_free_slabs();
                        match self.vram_broker.borrow_transient(n_slabs) {
                            Ok(l) => l,
                            Err(e) => {
                                if shrunk_bytes > 0
                                    && let Err(re) = self.regrow_vram_bytes(shrunk_bytes)
                                {
                                    log_warn(
                                        "vision",
                                        &format!(
                                            "DeepSeek-V4 VRAM regrow after transient borrow failure failed: {re}"
                                        ),
                                    );
                                }
                                return Err(ModelError::Cuda(e));
                            }
                        }
                    }
                    Err(e) => return Err(ModelError::Cuda(e)),
                };

                let encode_res = {
                    let vis = self.vision.as_mut().expect("checked Some");
                    vis.encode_image_with_lease(
                        &self.rt,
                        &self.ds41_kernels,
                        &self.sm89_kernels,
                        &self.gemm,
                        lease,
                        &decoded,
                        plan,
                        content_hash,
                    )
                };
                if shrunk_bytes > 0
                    && let Err(re) = self.regrow_vram_bytes(shrunk_bytes)
                {
                    log_warn(
                        "vision",
                        &format!("DeepSeek-V4 VRAM regrow after vision encode failed: {re}"),
                    );
                }
                encode_res
            }
            MediaInput::VideoFrames { .. } => Err(ModelError::UnsupportedArch(
                "DeepSeek-V4.1 ViT encoder does not support VideoFrames".into(),
            )),
        }
    }

    fn placeholder_token_id(&self) -> u32 {
        self.meta.image_token_id.unwrap_or(128_798)
    }
}

impl PrefixParkable for DeepSeekV4Model {
    fn park_schema_hash(&self) -> [u8; 32] {
        self.topology.v3_schema_hash()
    }

    fn park_page_tokens(&self) -> usize {
        DS41_PARK_PAGE_TOKENS
    }

    fn export_kv_page(&mut self, seq_slot: usize, page_idx: usize) -> Result<Vec<u8>, ModelError> {
        self.ensure_not_demoted()?;
        self.kv_mgr.export_kv_page(&self.rt, seq_slot, page_idx)
    }

    fn export_running_state(
        &mut self,
        seq_slot: usize,
    ) -> Result<ParkedRunningStateBlob, ModelError> {
        self.ensure_not_demoted()?;
        let dsp_bytes = if let Some(ref d) = self.dspark {
            d.export_slot_running_bytes(&self.rt, seq_slot)?
        } else {
            let dspark_raw_cap = crate::deepseek_v4::kv::DS41_DSPARK_SWA_WIN
                + crate::deepseek_v4::kv::DS41_SWA_SLACK;
            vec![
                0u8;
                crate::deepseek_v4::kv::DS41_DSPARK_STAGES
                    * dspark_raw_cap
                    * (self.meta.head_dim * 2 + 4)
                    + 3 * self.meta.hidden_size * 4
            ]
        };
        self.kv_mgr.export_parked_running_state(
            &self.rt,
            &self.topology,
            seq_slot,
            self.engram.as_ref(),
            dsp_bytes,
        )
    }

    fn restore_kv_pages_and_state(
        &mut self,
        seq_slot: usize,
        keep_pages: usize,
        pages: &[&[u8]],
        state: &ParkedRunningStateBlob,
    ) -> Result<usize, ModelError> {
        self.ensure_not_demoted()?;
        self.spec_pending[seq_slot] = None;
        let mut dspark_ref = self.dspark.as_mut();
        let mut dsp_restore =
            |_rt: &CudaRuntime, sl: usize, _toks: usize, blob: &[u8]| -> Result<(), ModelError> {
                if let Some(ref mut d) = dspark_ref {
                    d.import_slot_running_bytes(sl, blob)?;
                }
                Ok(())
            };
        let (restored_len, reclaimed) = self.kv_mgr.restore_parked_pages_and_state(
            &self.rt,
            &mut self.vram_vmm,
            &mut self.arena,
            &mut self.experts.expert_cache,
            &self.topology,
            seq_slot,
            keep_pages,
            pages,
            state,
            self.engram.as_mut(),
            &mut dsp_restore,
        )?;
        if reclaimed {
            self.experts.sync_expert_ptrs_to_gpu(&self.rt)?;
        }
        self.invalidate_cuda_graphs();
        Ok(restored_len)
    }

    fn pin_prefill_checkpoint(&mut self, seq_slot: usize) {
        if let Some(s) = self.kv_mgr.slots.get_mut(seq_slot) {
            s.pinned_ckpt_pos = s.checkpoints.keys().next_back().copied();
        }
    }
}

impl VramShrinkable for DeepSeekV4Model {
    fn shrink_vram_bytes(&mut self, target_bytes: usize) -> Result<usize, ModelError> {
        if target_bytes == 0 || self.is_demoted.load(Ordering::Acquire) {
            return Ok(0);
        }
        self.drain_background_gpu()?;
        let slab_bytes = self.vram_vmm.slab_bytes();
        let mut freed = 0usize;

        for idx in (self.arena.expert_hi..self.arena.kv_lo).rev() {
            if freed >= target_bytes {
                break;
            }
            if self.vram_vmm.is_slab_mapped(idx) {
                self.vram_vmm.unmap_slab(idx)?;
                freed += slab_bytes;
            }
        }

        let mut reclaimed_any = false;
        while freed < target_bytes && self.arena.expert_hi > 0 {
            let top_sb = self.arena.expert_hi - 1;
            let got = reclaim_expert_sbs(&mut self.arena, &mut self.experts.expert_cache, 1);
            if got == 0 {
                break;
            }
            reclaimed_any = true;
            if self.vram_vmm.is_slab_mapped(top_sb) {
                self.vram_vmm.unmap_slab(top_sb)?;
                freed += slab_bytes;
            }
        }
        if reclaimed_any {
            self.experts.sync_expert_ptrs_to_gpu(&self.rt)?;
        }

        if freed < target_bytes
            && let Some(ref mut dsp) = self.dspark
            && dsp.is_resident()
        {
            freed += dsp.evict_to_host(&self.rt)?;
        }

        self.phase_profile.arena_mapped_bytes = self.vram_vmm.mapped_bytes();
        self.phase_profile.vram_expert_slots = self.experts.expert_cache.total_slots();
        self.invalidate_cuda_graphs();
        Ok(freed)
    }

    fn regrow_vram_bytes(&mut self, target_bytes: usize) -> Result<usize, ModelError> {
        if target_bytes == 0 || self.is_demoted.load(Ordering::Acquire) {
            return Ok(0);
        }
        self.drain_background_gpu()?;
        self.invalidate_cuda_graphs();
        let mut added = 0usize;

        if let Some(ref mut dsp) = self.dspark
            && !dsp.is_resident()
        {
            match dsp.reload_to_gpu(&self.rt) {
                Ok(b) => added += b,
                Err(ModelError::Cuda(CudaError::OutOfArena)) => return Ok(added),
                Err(e) => return Err(e),
            }
        }
        if added >= target_bytes {
            return Ok(added);
        }

        let slab_bytes = self.vram_vmm.slab_bytes();
        let total_experts = self.meta.num_layers * self.meta.num_experts;
        let slots_per_sb = (self.arena_superblock_bytes / self.experts.max_blob_bytes).max(1);
        let max_expert_sbs = total_experts.div_ceil(slots_per_sb).min(self.arena.kv_lo);

        let mut target_hi = self.arena.expert_hi;
        while added < target_bytes && target_hi < max_expert_sbs {
            if !self.vram_vmm.is_slab_mapped(target_hi) {
                match self.vram_vmm.map_slab(target_hi) {
                    Ok(_) => added += slab_bytes,
                    Err(CudaError::OutOfArena) => break,
                    Err(e) => return Err(ModelError::Cuda(e)),
                }
            }
            target_hi += 1;
        }
        if target_hi > self.arena.expert_hi {
            self.reseed_expert_cache_for_expert_slabs(target_hi)?;
        }
        Ok(added)
    }

    fn vram_min_resident_bytes(&self) -> usize {
        if self.is_demoted.load(Ordering::Acquire) {
            return 0;
        }
        let dense_b = self.dense.slab.len() + self.lora.slab.len();
        let scr_b = self
            .scratch
            .as_ref()
            .map_or(0, Ds41ForwardScratch::vram_bytes);
        let tbl_b = self.experts.vram_bytes();
        let kv_run_b = self.kv_mgr.running_gpu_bytes()
            + self
                .dspark
                .as_ref()
                .map_or(0, Ds41DSparkDrafter::slot_rings_vram_bytes);
        let kv_slabs = (self.arena.kv_lo..self.arena.total_blocks)
            .filter(|&i| self.vram_vmm.is_slab_mapped(i))
            .count()
            .max(1);
        dense_b + scr_b + tbl_b + kv_run_b + kv_slabs * self.vram_vmm.slab_bytes()
    }

    fn vram_elastic_bytes(&self) -> usize {
        if self.is_demoted.load(Ordering::Acquire) {
            return 0;
        }
        let exp_slabs = (0..self.arena.kv_lo)
            .filter(|&i| self.vram_vmm.is_slab_mapped(i))
            .count();
        let dsp_b = self
            .dspark
            .as_ref()
            .map_or(0, Ds41DSparkDrafter::resident_vram_bytes);
        exp_slabs * self.vram_vmm.slab_bytes() + dsp_b
    }

    fn has_unmapped_elastic_vram(&self) -> bool {
        if self.is_demoted.load(Ordering::Acquire) {
            return false;
        }
        if self.dspark.as_ref().is_some_and(|d| !d.is_resident()) {
            return true;
        }
        let total_experts = self.meta.num_layers * self.meta.num_experts;
        if self.experts.expert_cache.total_slots() >= total_experts {
            return false;
        }
        let snap = self.vram_broker.snapshot();
        let broker_avail = self
            .vram_broker
            .max_slabs()
            .saturating_sub(snap.total_leased_slabs() + snap.transient_slabs);
        broker_avail > 0 && self.arena.expert_hi < self.arena.kv_lo
    }
}

impl WarmRamStandby for DeepSeekV4Model {
    fn demote_to_warm_ram(&mut self) -> Result<usize, ModelError> {
        if self.is_demoted.load(Ordering::Acquire) {
            return Ok(0);
        }
        self.drain_background_gpu()?;
        self.invalidate_cuda_graphs();
        let before_vram = self.vram_used_bytes();

        let need_bytes = self.warm_ram_demote_extra_bytes();
        if need_bytes > 0 {
            let mut shrink_target = 0usize;
            if let Some(ref hb) = self.host_broker {
                let snap = hb.snapshot();
                let tracked = snap.total_tracked_bytes();
                let eff_max = match (self.max_ram_bytes, hb.max_ram_override()) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (a, b) => a.or(b),
                };
                if let Some(max_ov) = eff_max {
                    let max_u = usize::try_from(max_ov).unwrap_or(usize::MAX);
                    let margin = (128usize << 20).min(max_u / 8);
                    shrink_target = shrink_target.max(
                        tracked
                            .saturating_add(need_bytes)
                            .saturating_add(margin)
                            .saturating_sub(max_u),
                    );
                }
                hb.notify_model_load_burst(Duration::from_secs(5));
            } else if let Some(max_ov) = self.max_ram_bytes {
                let max_u = usize::try_from(max_ov).unwrap_or(usize::MAX);
                let tracked = self.host_ram_used_bytes();
                shrink_target =
                    shrink_target.max(tracked.saturating_add(need_bytes).saturating_sub(max_u));
            }
            let ms = read_mem_snapshot();
            let avail = usize::try_from(ms.effective_available_bytes()).unwrap_or(usize::MAX);
            let floor = 6usize << 30;
            shrink_target =
                shrink_target.max(need_bytes.saturating_add(floor).saturating_sub(avail));
            if shrink_target > 0 && self.experts.expert_store.mapped_bytes() > 0 {
                if let Err(e) = self.experts.expert_store.shrink_unpinned(shrink_target) {
                    log_warn(
                        "warm_ram",
                        &format!("DeepSeek-V4 host expert store shrink before demote failed: {e}"),
                    );
                }
                self.phase_profile.host_expert_bytes = self.experts.expert_store.mapped_bytes();
            }
        }

        let dense_slice = [WarmGpuSlice::new(
            self.dense.slab.dev_ptr(),
            self.dense.slab_bytes,
        )];
        let _ = self
            .warm_dense_bundle
            .demote_gpu_slices_to_warm_ram(&dense_slice, self.rt.copy_stream)?;

        let dsp_ref = self.dspark.as_ref();
        let dsp_export = |rt: &CudaRuntime, sl: usize| -> Result<Vec<u8>, ModelError> {
            if let Some(d) = dsp_ref {
                d.export_slot_running_bytes(rt, sl)
            } else {
                let dspark_raw_cap = crate::deepseek_v4::kv::DS41_DSPARK_SWA_WIN
                    + crate::deepseek_v4::kv::DS41_SWA_SLACK;
                Ok(vec![
                    0u8;
                    crate::deepseek_v4::kv::DS41_DSPARK_STAGES
                        * dspark_raw_cap
                        * (self.meta.head_dim * 2 + 4)
                        + 3 * self.meta.hidden_size * 4
                ])
            }
        };
        let slot_snaps = self.kv_mgr.export_all_slot_snapshots(
            &self.rt,
            &self.topology,
            self.engram.as_ref(),
            &dsp_export,
        )?;
        self.rt.blocking_sync_copy()?;
        self.rt.blocking_sync_compute()?;

        self.warm_slot_snaps = slot_snaps;
        self.kv_mgr.clear_gpu_buffers(&self.rt);

        if let Some(ref mut dsp) = self.dspark {
            if let Err(e) = dsp.evict_to_host(&self.rt) {
                log_warn(
                    "warm_ram",
                    &format!("DeepSeek-V4 DSpark evict during demote failed: {e}"),
                );
            }
            dsp.demote_slot_rings(&self.rt);
        }

        self.scratch = None;
        self.dense.slab = GpuBuffer::empty(&self.rt);
        self.lora = Ds41GpuLoraSet::empty(&self.rt);
        self.experts.rate_descs_gpu = GpuBuffer::empty(&self.rt);
        self.experts.rate_buckets_gpu = GpuBuffer::empty(&self.rt);
        self.experts.expert_ptrs_gpu = GpuBuffer::empty(&self.rt);
        self.experts.route_bias_gpu = None;
        self.experts.route_bias_last_mapped_bytes = usize::MAX;
        self.experts.expert_ptrs_shadow.fill(0);
        self.experts.expert_cache = ExpertCacheBank::with_layer_slots(
            self.meta.num_experts,
            &vec![0; self.meta.num_layers],
            K_VICTIM_HALF_LIFE,
        );

        let unmap_res = self.vram_vmm.unmap_all();
        if let Err(ref e) = unmap_res {
            log_warn(
                "warm_ram",
                &format!("DeepSeek-V4 VMM unmap_all during demote failed: {e}"),
            );
        }
        let _ = self.vram_broker.release_all_free_slabs();
        self.arena = TwoSidedSuperblockArena::new(
            self.vram_vmm.base_ptr(),
            self.vram_vmm.reserved_bytes(),
            self.arena_superblock_bytes,
        );
        self.phase_profile.arena_mapped_bytes = 0;
        self.phase_profile.vram_expert_slots = 0;
        self.is_demoted.store(true, Ordering::Release);
        unmap_res?;
        Ok(before_vram)
    }

    fn promote_from_warm_ram(&mut self) -> Result<usize, ModelError> {
        if !self.is_demoted.load(Ordering::Acquire) {
            return Ok(0);
        }
        match self.promote_from_warm_ram_try() {
            Ok(bytes) => Ok(bytes),
            Err(e) => {
                let _ = self.rt.blocking_sync_copy();
                let _ = self.rt.blocking_sync_compute();
                self.kv_mgr.clear_gpu_buffers(&self.rt);
                self.scratch = None;
                self.dense.slab = GpuBuffer::empty(&self.rt);
                self.lora = Ds41GpuLoraSet::empty(&self.rt);
                if let Some(ref mut dsp) = self.dspark {
                    if let Err(de) = dsp.evict_to_host(&self.rt) {
                        log_warn(
                            "warm_ram",
                            &format!(
                                "DeepSeek-V4 DSpark evict during promote rollback failed: {de}"
                            ),
                        );
                    }
                    dsp.demote_slot_rings(&self.rt);
                }
                self.experts.rate_descs_gpu = GpuBuffer::empty(&self.rt);
                self.experts.rate_buckets_gpu = GpuBuffer::empty(&self.rt);
                self.experts.expert_ptrs_gpu = GpuBuffer::empty(&self.rt);
                self.experts.route_bias_gpu = None;
                self.experts.route_bias_last_mapped_bytes = usize::MAX;
                self.experts.expert_ptrs_shadow.fill(0);
                self.experts.expert_cache = ExpertCacheBank::with_layer_slots(
                    self.meta.num_experts,
                    &vec![0; self.meta.num_layers],
                    K_VICTIM_HALF_LIFE,
                );
                if let Err(ue) = self.vram_vmm.unmap_all() {
                    log_warn(
                        "warm_ram",
                        &format!("DeepSeek-V4 VMM unmap_all during promote rollback failed: {ue}"),
                    );
                }
                let _ = self.vram_broker.release_all_free_slabs();
                self.arena = TwoSidedSuperblockArena::new(
                    self.vram_vmm.base_ptr(),
                    self.vram_vmm.reserved_bytes(),
                    self.arena_superblock_bytes,
                );
                self.phase_profile.arena_mapped_bytes = 0;
                self.phase_profile.vram_expert_slots = 0;
                Err(e)
            }
        }
    }

    fn is_demoted(&self) -> bool {
        self.is_demoted.load(Ordering::Acquire)
    }

    fn warm_ram_demote_extra_bytes(&self) -> usize {
        if self.is_demoted.load(Ordering::Acquire) {
            return 0;
        }
        self.dense
            .slab_bytes
            .saturating_sub(self.warm_dense_bundle.shadow_bytes())
    }
}

impl Drop for DeepSeekV4Model {
    fn drop(&mut self) {
        let _ = self.drain_background_gpu();
        self.invalidate_cuda_graphs();
        self.scratch = None;
        self.dspark = None;
        self.vision = None;
        let _ = self.vram_vmm.unmap_all();
        if !self.is_shared_vram_broker {
            let _ = self.vram_broker.release_all_free_slabs();
        }
        self.vram_broker.unregister_owner(self.vram_owner_id);
    }
}
