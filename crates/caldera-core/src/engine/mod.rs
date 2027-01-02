pub mod driver;
pub mod prefix_store;
pub mod slots;
pub mod vram_pressure;

pub use crate::daemon::SleepGate;
pub use driver::{
    BackendRuntimeView, BackendSlotHost, ClosureMaskProvider, GpuTokenConstraintCheck,
    LogitConstraintProvider, run_generation_generic, run_generation_generic_constrained,
};
pub use prefix_store::{
    ParkedLegacyEntry, ParkedV3Hit, V3_CKPT_MAGIC, V3_PAGE_MAGIC, V3CheckpointHeader, V3DiskCkpt,
    V3PagedPrefixStore, V3ParkWriteOp, V3ParkWriter, decode_v3_ckpt_bytes, decode_v3_page_bytes,
    encode_v3_ckpt_bytes, encode_v3_page_bytes, find_best_parked_v3, park_extra_ckpt_v3,
    park_prefix_v3, restore_prefix_v3, sanitize_model_id, v3_ckpt_path, v3_model_root,
    v3_page_path,
};
pub use slots::{
    BatchCoordinator, DecodeStepOut, DraftChanceCalib, PriorityGate, PriorityLease, SeqSlotLease,
    SeqSlotTracker, VerifySessionGuard, sample_logits_checked, sample_logits_constrained,
};
pub use vram_pressure::{
    NvmlPendingShrink, VramPressureState, poll_vram_pressure_for_model, vram_exceeds_quota,
};

use crate::engine::vram_pressure::{VramPressureTarget, poll_vram_pressure_target};

use crate::daemon::{DaemonEngineHook, DaemonRuntime, SchedulerClass};
use crate::engine::driver::{
    CpuDenseGqaHost, DeepSeekV4Host, DenseGqaHost, HybridMoeHost, Mistral5Host, MuseGlimmerHost,
    Qwen4Host,
};
use crate::engine::prefix_store::scan_park_dir;
use crate::engine::slots::{ActiveRequestGuard, is_cancelled};
use crate::sampler::SamplingParams;
use crate::{
    CascadeUtilityGate, DeepSeekV4Sidecars, EngineError, PolicyConfig, RequestPriority,
    is_basalt_path, is_deepseek_v4_gguf, is_deepseek_v4_path, is_gguf_path,
};
use caldera_codec::{GrammarStats, ImageAttachment, LoopAction, Ngram4Index};
use caldera_cuda::{
    CudaRuntime, DeepSeekV4Kernels, DeviceRuntimeLease, KernelLibrary, NvrtcGemmBackend,
    Sm89Kernels, Sm89MoeKernels, TwoSidedSuperblockArena, VramBroker,
};
use caldera_formats::{Abl4File, BasaltFile, DenseLoraFile, GgufFile, SafetensorsModel};
use caldera_hal::{
    DType, HardwareCaps, HostMemoryBroker, HostMemoryEvent, RamAction, RamBudgetController,
    VramAction, VramSnapshot, log_info, log_warn, read_mem_snapshot,
};
use caldera_io::{DirectUringReader, MISTRAL5_GDP_CHECKPOINT_BYTES, PrefixParkReader};
use caldera_kv::{BlockHash, ExpertCacheBank, MISTRAL5_SDSA_TOKENS_PER_PAGE};
use caldera_models::common::adapters::load_abliteration_adapter;
use caldera_models::{
    CapturedTrace, CpuDeepSeekV4Ref, CpuDenseGqaBackend, CpuDenseGqaRef, CpuMistral5Ref,
    CpuMuseGlimmerRef, CpuQwen4Ref, DeepSeekV4LoadOptions, DeepSeekV4Model, DenseGqaModel,
    HybridMoeGgufModel, HybridMoeLoadOptions, MediaInput, MemAuditSnapshot, Mistral5LoadOptions,
    Mistral5Model, Mistral5PhaseProfile, Model, ModelArch, ModelBackend, ModelConfig, ModelError,
    ModelProfileDetail, ModelTopology, MuseGlimmerLoadOptions, MuseGlimmerModel, PlannedMedia,
    Qwen4LoadOptions, Qwen4Model, WarmRamStandby, capture_mem_audit,
};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const IDLE_POLL_INTERVAL: Duration = Duration::from_millis(500);

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DebugTapSettings {
    pub enabled: bool,
    pub layers: Vec<usize>,
    pub capture_hidden: bool,
    pub capture_router_logits: bool,
    pub capture_final_logits: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Abl4State {
    pub path: Option<String>,
    pub scale: f32,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LoraState {
    pub path: Option<String>,
    pub scale: f32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuSamplerStats {
    pub gpu_sampler_attempts: u64,
    pub gpu_sampler_fallbacks_sentinel: u64,
    pub gpu_sampler_fallbacks_banned: u64,
    pub gpu_sampler_fallbacks_verify_replay: u64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SuffixLookupStats {
    pub probes: u64,
    pub pure_hits: u64,
    pub tail_ext_hits: u64,
    pub draft_tokens: u64,
    pub accepted_tokens: u64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoopBreakerStats {
    pub total: u64,
    pub observed: u64,
    pub nudge_bans: u64,
    pub force_close_rollbacks: u64,
    pub terminates: u64,
}

impl LoopBreakerStats {
    pub fn record(&mut self, action: LoopAction) {
        match action {
            LoopAction::None => {}
            LoopAction::Observed => {
                self.total = self.total.saturating_add(1);
                self.observed = self.observed.saturating_add(1);
            }
            LoopAction::NudgeBanToken(_) => {
                self.total = self.total.saturating_add(1);
                self.nudge_bans = self.nudge_bans.saturating_add(1);
            }
            LoopAction::ForceCloseAndRollback { .. } => {
                self.total = self.total.saturating_add(1);
                self.force_close_rollbacks = self.force_close_rollbacks.saturating_add(1);
            }
            LoopAction::Terminate => {
                self.total = self.total.saturating_add(1);
                self.terminates = self.terminates.saturating_add(1);
            }
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineFastPathStats {
    pub gpu_sampler: GpuSamplerStats,
    pub suffix_lookup: SuffixLookupStats,
    pub grammar: GrammarStats,
    pub loop_breaker: LoopBreakerStats,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EngineProfileDetail {
    #[serde(alias = "mistral5_detail")]
    pub model_detail: Option<ModelProfileDetail>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deepseek_v4_detail: Option<caldera_models::deepseek_v4::DeepSeekV4PhaseProfile>,
    pub mtp: MtpBenchStats,
    pub calib_next_rate: f64,
    pub calib_mean_obs: Option<f64>,
    pub fast_paths: EngineFastPathStats,
    pub mem_clock_khz: i32,
    pub mem_bus_width_bits: i32,
    pub vram_roofline_gb_s: f64,
    pub arch_name: String,
    pub kv_dtype: DType,
    pub ctx_size: usize,
    pub spec_depth: usize,
    pub use_mtp: bool,
    pub profile_timestamps_enabled: bool,
    pub decode_wall_ns: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MtpBenchStats {
    pub spec_steps: u64,
    pub k0_steps: u64,
    pub total_drafts: u64,
    pub total_accepted: u64,
    #[serde(default)]
    pub neural_spec_steps: u64,
    #[serde(default)]
    pub neural_drafts: u64,
    #[serde(default)]
    pub neural_accepted: u64,
    pub full_accepts: u64,
    pub partial_replays: u64,
    pub draft_ns: u64,
    pub verify_ns: u64,
    pub replay_ns: u64,
    pub commit_ns: u64,
    pub single_decode_ns: u64,
    pub sample_ns: u64,
    pub utility_ema_accepted: f64,
    pub utility_ema_cost_ratio: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Mistral5EngineProfile {
    pub phase: Mistral5PhaseProfile,
    pub mtp: MtpBenchStats,
    pub bell_dispatches: u64,
    pub bell_tasks: u64,
    pub bell_bytes: u64,
    pub bell_busy_ns: u64,
    pub bell_acquire_ns: u64,
    pub bell_phase1_ns: u64,
    pub bell_pack_ns: u64,
    pub bell_phase2_ns: u64,
    pub expert_cache: caldera_kv::ExpertCacheTelemetry,
    pub end_mem: MemAuditSnapshot,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EngineTelemetry {
    pub active_model: String,
    pub device: String,
    pub cc: String,
    pub vram_used_mib: u64,
    pub vram_free_mib: u64,
    pub vram_peak_mib: u64,
    pub ram_pool_mib: u64,
    #[serde(default)]
    pub host_vmm_mapped_mib: u64,
    #[serde(default)]
    pub host_vmm_total_mib: u64,
    #[serde(default)]
    pub disk_fallback_reads: u64,
    #[serde(default)]
    pub disk_fallback_ms: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_ram_event: Option<HostMemoryEvent>,
    pub expert_hit_pct: f32,
    pub active_requests: usize,
    pub loop_breaker_events: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenStepDecision {
    Continue,
    Stop,
    RollbackAndInject {
        rollback_tokens: usize,
        inject_tokens: Vec<u32>,
    },
}

#[derive(Debug, Clone)]
pub struct EngineSlotSnapshot {
    pub id: usize,
    pub busy: bool,
    pub in_decode: bool,
    pub tokens: usize,
    pub ctx_size: usize,
}

#[derive(Debug, Clone)]
pub struct EngineUiSnapshot {
    pub telemetry: EngineTelemetry,
    pub vram_total_mib: u64,
    pub vram_weights_mib: u64,
    pub vram_experts_mib: u64,
    pub vram_kv_mib: u64,
    pub ram_total_mib: u64,
    pub ram_available_mib: u64,
    pub cgroup_limit_mib: Option<u64>,
    pub zfs_arc_mib: Option<u64>,
    pub ctx_size: usize,
    pub kv_dtype: DType,
    pub slots: Vec<EngineSlotSnapshot>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepTokenInfo {
    pub step: usize,
    pub token_id: u32,
    pub p_max: f32,
    pub loop_action: LoopAction,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineStartupInfo {
    pub device_name: String,
    pub device_cc: String,
    pub vram_total_mib: u64,
    pub vram_weights_mib: u64,
    pub vram_experts_mib: u64,
    pub vram_kv_mib: u64,
    pub vram_free_mib: u64,
    pub load_ms: f64,
    pub load_gb_s: f64,
    pub load_bytes: u64,
    pub model_id: String,
    pub model_path: PathBuf,
    pub abl4: Option<String>,
    pub lora: Option<String>,
    pub ctx_size: usize,
    pub kv_dtype: DType,
    pub allow_bg_batch_2: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct IdleReleaseResult {
    pub released: bool,
    pub already_released: bool,
    pub active_requests: usize,
    pub vram_used_mib: u64,
}

#[derive(Debug, Clone)]
pub struct RunResult {
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub generated_tokens: Vec<u32>,
    pub trace: Option<CapturedTrace>,
    pub ttft_ns: u64,
    pub decode_ns: u64,
    pub hit_max_tokens: bool,
    pub expert_hit_pct: f32,
    pub mtp_accepted: u64,
    pub mtp_drafts: u64,
    pub batch_size: usize,
}

pub(crate) struct SlotRuntimeState {
    pub(crate) seq_trackers: Vec<SeqSlotTracker>,
    pub(crate) v3_store: Option<V3PagedPrefixStore>,
    pub(crate) ema_decode1_ms: f64,
    pub(crate) b2_batches_executed: u64,
    pub(crate) mtp_stats: MtpBenchStats,
    pub(crate) paired_ema_p: f64,
    pub(crate) chance_calib: DraftChanceCalib,
}

impl SlotRuntimeState {
    fn new(max_batch_slots: usize, v3_store: Option<V3PagedPrefixStore>) -> Self {
        Self {
            seq_trackers: vec![SeqSlotTracker::default(); max_batch_slots.max(1)],
            v3_store,
            ema_decode1_ms: 0.0,
            b2_batches_executed: 0,
            mtp_stats: MtpBenchStats::default(),
            paired_ema_p: 0.60,
            chance_calib: DraftChanceCalib::default(),
        }
    }
}

pub(crate) struct CpuDenseGqaRuntime {
    pub(crate) model: CpuDenseGqaBackend,
    pub(crate) slots: SlotRuntimeState,
}

pub(crate) struct DenseGqaRuntime {
    pub(crate) model: DenseGqaModel,
    pub(crate) slots: SlotRuntimeState,
}

pub(crate) struct Mistral5Runtime {
    pub(crate) model: Mistral5Model,
    pub(crate) desired_host_bytes: u64,
    pub(crate) legacy_fc_states: HashMap<BlockHash, ParkedLegacyEntry>,
    pub(crate) slots: SlotRuntimeState,
}

pub(crate) struct MuseGlimmerRuntime {
    pub(crate) model: MuseGlimmerModel,
    pub(crate) slots: SlotRuntimeState,
}

pub(crate) struct Qwen4Runtime {
    pub(crate) model: Qwen4Model,
    pub(crate) slots: SlotRuntimeState,
}

pub(crate) struct HybridMoeRuntime {
    pub(crate) model: HybridMoeGgufModel,
    pub(crate) slots: SlotRuntimeState,
}

pub(crate) struct DeepSeekV4Runtime {
    pub(crate) model: DeepSeekV4Model,
    pub(crate) slots: SlotRuntimeState,
}

pub(crate) fn build_v3_store_for_backend(
    backend: &mut dyn ModelBackend,
    model_id: &str,
    park_dir: Option<PathBuf>,
    host_broker: &Arc<HostMemoryBroker>,
) -> Option<V3PagedPrefixStore> {
    let parkable = backend.as_prefix_parkable()?;
    Some(V3PagedPrefixStore::new(
        model_id,
        parkable.park_schema_hash(),
        parkable.park_page_tokens(),
        park_dir,
        Some(Arc::clone(host_broker)),
    ))
}

pub(crate) fn park_backend_slot_v3(
    backend: &mut dyn ModelBackend,
    tracker: &mut SeqSlotTracker,
    v3_store: &V3PagedPrefixStore,
    seq_slot: usize,
    force_disk: bool,
) -> Result<Option<(BlockHash, usize)>, EngineError> {
    let cur = backend.seq_len(seq_slot);
    if cur == 0 {
        return Ok(None);
    }
    let (align_rewind, pinned_pre) = match backend.as_prefix_parkable() {
        Some(p) => (
            p.align_rewind_on_park(),
            p.pinned_extra_checkpoint(seq_slot),
        ),
        None => return Ok(None),
    };
    if align_rewind {
        let pt = v3_store.page_tokens();
        if cur >= pt && !cur.is_multiple_of(pt) {
            let aligned = (cur / pt) * pt;
            if backend.rewind_seq(seq_slot, aligned).unwrap_or(false) {
                tracker.truncate(aligned);
            }
        }
    }
    let Some(parkable) = backend.as_prefix_parkable() else {
        return Ok(None);
    };
    let res = park_prefix_v3(parkable, v3_store, seq_slot, tracker, force_disk)?;
    if let (Some((_, tip_len)), Some((ckpt_pos, ckpt_buf))) = (res, pinned_pre)
        && ckpt_pos < tip_len
    {
        let _ = park_extra_ckpt_v3(v3_store, tracker, ckpt_pos, ckpt_buf, force_disk);
    }
    Ok(res)
}

pub(crate) enum LoadedModel {
    CpuDenseGqa(Box<CpuDenseGqaRuntime>),
    DenseGqa(Box<DenseGqaRuntime>),
    Mistral5(Box<Mistral5Runtime>),
    MuseGlimmer(Box<MuseGlimmerRuntime>),
    Qwen4(Box<Qwen4Runtime>),
    HybridMoe(Box<HybridMoeRuntime>),
    DeepSeekV4(Box<DeepSeekV4Runtime>),
}

impl LoadedModel {
    fn as_backend(&self) -> &dyn ModelBackend {
        match self {
            Self::CpuDenseGqa(cpu) => &cpu.model,
            Self::DenseGqa(dg) => &dg.model,
            Self::Mistral5(m5) => &m5.model,
            Self::MuseGlimmer(mg) => &mg.model,
            Self::Qwen4(q4) => &q4.model,
            Self::HybridMoe(hm) => &hm.model,
            Self::DeepSeekV4(ds) => &ds.model,
        }
    }

    fn as_backend_mut(&mut self) -> &mut dyn ModelBackend {
        self.backend_and_slots_mut().0
    }

    fn slot_state(&self) -> &SlotRuntimeState {
        match self {
            Self::CpuDenseGqa(cpu) => &cpu.slots,
            Self::DenseGqa(dg) => &dg.slots,
            Self::Mistral5(m5) => &m5.slots,
            Self::MuseGlimmer(mg) => &mg.slots,
            Self::Qwen4(q4) => &q4.slots,
            Self::HybridMoe(hm) => &hm.slots,
            Self::DeepSeekV4(ds) => &ds.slots,
        }
    }

    fn backend_and_slots_mut(&mut self) -> (&mut dyn ModelBackend, &mut SlotRuntimeState) {
        match self {
            Self::CpuDenseGqa(cpu) => (&mut cpu.model, &mut cpu.slots),
            Self::DenseGqa(dg) => (&mut dg.model, &mut dg.slots),
            Self::Mistral5(m5) => (&mut m5.model, &mut m5.slots),
            Self::MuseGlimmer(mg) => (&mut mg.model, &mut mg.slots),
            Self::Qwen4(q4) => (&mut q4.model, &mut q4.slots),
            Self::HybridMoe(hm) => (&mut hm.model, &mut hm.slots),
            Self::DeepSeekV4(ds) => (&mut ds.model, &mut ds.slots),
        }
    }

    fn slot_count(&self) -> usize {
        self.slot_state().seq_trackers.len()
    }

    fn v3_store(&self) -> Option<&V3PagedPrefixStore> {
        self.slot_state().v3_store.as_ref()
    }

    fn park_slot_to_v3(&mut self, slot: usize, force_disk: bool) {
        let (backend, slots) = self.backend_and_slots_mut();
        if let (Some(store), Some(tracker)) =
            (slots.v3_store.as_ref(), slots.seq_trackers.get_mut(slot))
            && let Err(e) = park_backend_slot_v3(backend, tracker, store, slot, force_disk)
        {
            log_warn("park", &format!("slot={slot} park failed: {e}"));
        }
    }

    fn park_and_reset_unprotected_slots(&mut self, protected: &[bool]) -> Result<(), EngineError> {
        let num_slots = self.slot_count();
        for slot in 0..num_slots {
            if protected.get(slot).copied().unwrap_or(false) {
                continue;
            }
            self.park_slot_to_v3(slot, true);
            let (backend, slots) = self.backend_and_slots_mut();
            if backend.slot_has_state(slot) {
                backend.reset_seq(slot)?;
            }
            slots.seq_trackers[slot] = SeqSlotTracker::default();
        }
        Ok(())
    }
}

pub(crate) struct GpuContext {
    pub(crate) loaded: LoadedModel,
    #[allow(dead_code)]
    pub(crate) gemm: Arc<NvrtcGemmBackend>,
    #[allow(dead_code)]
    pub(crate) kernels: Option<Arc<KernelLibrary>>,
    #[allow(dead_code)]
    pub(crate) sm89_kernels: Option<Arc<Sm89Kernels>>,
    #[allow(dead_code)]
    pub(crate) sm89_moe_kernels: Option<Arc<Sm89MoeKernels>>,
    #[allow(dead_code)]
    pub(crate) deepseek_v4_kernels: Option<Arc<DeepSeekV4Kernels>>,
    pub(crate) rt: Arc<CudaRuntime>,
    pub(crate) _device_lease: DeviceRuntimeLease,
}

impl GpuContext {
    pub(crate) fn rt(&self) -> &CudaRuntime {
        &self.rt
    }

    pub(crate) fn bind_ctx(&self) -> Result<(), EngineError> {
        self.rt.bind_current_thread()?;
        Ok(())
    }

    pub(crate) fn sync_all_streams(&self) {
        let _ = self.bind_ctx();
        let _ = self.rt.blocking_sync_compute();
        let _ = self.rt.blocking_sync_copy();
        let _ = self.rt.blocking_sync_side();
    }
}

impl Drop for GpuContext {
    fn drop(&mut self) {
        self.sync_all_streams();
        let num_slots = self.loaded.slot_count();
        for slot in 0..num_slots {
            self.loaded.park_slot_to_v3(slot, true);
        }
        if let Some(store) = self.loaded.v3_store() {
            store.flush();
        }
    }
}

pub(crate) enum ActiveModelContext {
    Gpu(GpuContext),
    Cpu(LoadedModel),
}

pub(crate) struct EngineInner {
    pub(crate) daemon: Arc<DaemonRuntime>,
    pub(crate) policy: PolicyConfig,
    pub(crate) caps: HardwareCaps,
    pub(crate) active: Option<ActiveModelContext>,
    pub(crate) startup_info: EngineStartupInfo,
    pub(crate) cached_topology: Option<ModelTopology>,
    pub(crate) ram_budget: RamBudgetController,
    pub(crate) ram_watch_errors: AtomicU64,
    pub(crate) ngram_index: Ngram4Index,
    pub(crate) utility_gate: CascadeUtilityGate,
    pub(crate) abl4_state: Abl4State,
    pub(crate) lora_state: LoraState,
    pub(crate) abl4_hash: [u8; 32],
    pub(crate) trunk_hash: [u8; 32],
    pub(crate) adapter_hash: [u8; 32],
    pub(crate) debug_taps: DebugTapSettings,
    pub(crate) vram_pressure: VramPressureState,
    pub(crate) vram_resident: Arc<AtomicBool>,
    pub(crate) model_resident: Arc<AtomicBool>,
    pub(crate) unmapped_elastic_vram: Arc<AtomicBool>,
    pub(crate) loop_breaker_events: u64,
    pub(crate) loop_breaker_stats: LoopBreakerStats,
    pub(crate) gpu_sampler_stats: GpuSamplerStats,
    pub(crate) suffix_stats: SuffixLookupStats,
    pub(crate) grammar_stats: GrammarStats,
    pub(crate) paired_burst_stop_tokens: Vec<u32>,
}

impl EngineInner {
    pub(crate) fn refresh_vram_hook_flags(&mut self) {
        let (vram_res, model_res, unmapped) = match self.active {
            Some(ActiveModelContext::Gpu(ref mut gpu)) => {
                let demoted = gpu
                    .loaded
                    .as_backend_mut()
                    .as_warm_ram_standby()
                    .is_some_and(|s| s.is_demoted());
                if demoted {
                    (false, false, false)
                } else {
                    let unmapped = gpu
                        .loaded
                        .as_backend_mut()
                        .as_vram_shrinkable()
                        .is_some_and(|s| s.has_unmapped_elastic_vram());
                    (true, true, unmapped)
                }
            }
            Some(ActiveModelContext::Cpu(_)) => (false, true, false),
            None => (false, false, false),
        };
        self.vram_resident.store(vram_res, Ordering::Release);
        self.model_resident.store(model_res, Ordering::Release);
        self.unmapped_elastic_vram
            .store(unmapped, Ordering::Release);
    }
    pub(crate) fn gpu_ref(&self) -> Option<&GpuContext> {
        match self.active {
            Some(ActiveModelContext::Gpu(ref g)) => Some(g),
            _ => None,
        }
    }

    pub(crate) fn gpu_mut(&mut self) -> Option<&mut GpuContext> {
        match self.active {
            Some(ActiveModelContext::Gpu(ref mut g)) => Some(g),
            _ => None,
        }
    }

    pub(crate) fn rt(&self) -> Result<&CudaRuntime, EngineError> {
        self.gpu_ref()
            .map(GpuContext::rt)
            .ok_or_else(|| EngineError::Invalid("gpu context is released".to_string()))
    }

    pub(crate) fn bind_ctx(&self) -> Result<(), EngineError> {
        match self.active {
            Some(ActiveModelContext::Gpu(ref g)) => g.bind_ctx(),
            Some(ActiveModelContext::Cpu(_)) => Ok(()),
            None => Err(EngineError::Invalid(
                "model context is released".to_string(),
            )),
        }
    }

    pub(crate) fn loaded_ref(&self) -> Option<&LoadedModel> {
        match self.active {
            Some(ActiveModelContext::Gpu(ref g)) => Some(&g.loaded),
            Some(ActiveModelContext::Cpu(ref c)) => Some(c),
            None => None,
        }
    }

    pub(crate) fn loaded_mut(&mut self) -> Option<&mut LoadedModel> {
        match self.active {
            Some(ActiveModelContext::Gpu(ref mut g)) => Some(&mut g.loaded),
            Some(ActiveModelContext::Cpu(ref mut c)) => Some(c),
            None => None,
        }
    }

    pub(crate) fn ensure_loaded(&mut self) -> Result<(), EngineError> {
        match self.active {
            Some(ActiveModelContext::Cpu(_)) => return Ok(()),
            Some(ActiveModelContext::Gpu(ref mut gpu)) => {
                if let Some(standby) = gpu.loaded.as_backend_mut().as_warm_ram_standby()
                    && standby.is_demoted()
                {
                    let _ = standby.promote_from_warm_ram()?;
                    self.update_vram_peak();
                }
                self.refresh_vram_hook_flags();
                return Ok(());
            }
            None => {}
        }
        if self.daemon.is_cpu_only() {
            let (cpu_ctx, _cfg, info, topo) = load_cpu_context(&self.policy)?;
            self.startup_info = info;
            self.cached_topology = Some(topo);
            self.active = Some(cpu_ctx);
            self.refresh_vram_hook_flags();
            log_info(
                "elastic",
                &format!(
                    "cpu model reloaded model={} load_s={:.2}",
                    self.startup_info.model_id,
                    self.startup_info.load_ms / 1000.0
                ),
            );
            return Ok(());
        }
        let (gpu, _cfg, info, topo) = load_gpu_context(
            &self.daemon,
            &self.policy,
            &self.caps,
            &self.ram_budget,
            &self.abl4_state,
            &self.lora_state,
        )?;
        self.startup_info = info;
        self.cached_topology = Some(topo);
        self.active = Some(ActiveModelContext::Gpu(gpu));
        self.vram_pressure.reset_backoff();
        self.update_vram_peak();
        self.refresh_vram_hook_flags();
        log_info(
            "elastic",
            &format!(
                "gpu context reloaded model={} load_s={:.2} vram_free_mib={}",
                self.startup_info.model_id,
                self.startup_info.load_ms / 1000.0,
                self.startup_info.vram_free_mib
            ),
        );
        Ok(())
    }

    pub(crate) fn update_vram_peak(&mut self) {
        if let Some(ActiveModelContext::Gpu(ref gpu)) = self.active {
            self.vram_pressure.update_peak(gpu.rt());
        }
    }

    pub(crate) fn poll_ram_budget(&mut self) -> Result<RamAction, EngineError> {
        let broker_freed = self.daemon.host_memory_broker.poll_once();
        if broker_freed > 0 {
            return Ok(RamAction::Shrink {
                target_release_bytes: broker_freed as u64,
            });
        }
        if self.gpu_ref().is_none() {
            return Ok(RamAction::Hold);
        }
        self.bind_ctx()?;
        let Some(ActiveModelContext::Gpu(gpu)) = self.active.as_mut() else {
            return Ok(RamAction::Hold);
        };
        let LoadedModel::Mistral5(ref mut m5) = gpu.loaded else {
            return Ok(RamAction::Hold);
        };
        let snap = read_mem_snapshot();
        let prefix_ram = m5
            .slots
            .v3_store
            .as_ref()
            .map_or(0, V3PagedPrefixStore::current_ram_bytes);
        let current_bytes = (m5.model.host_vmm_mapped_bytes() + prefix_ram) as u64;
        let action =
            self.ram_budget
                .evaluate(&snap, current_bytes, m5.desired_host_bytes, Instant::now());
        match action {
            RamAction::Hold => {}
            RamAction::Shrink {
                target_release_bytes,
            } => {
                let target = target_release_bytes as usize;
                let tier1 = m5
                    .slots
                    .v3_store
                    .as_ref()
                    .map_or(0, |s| s.evict_ram_bytes(target));
                let rem = target.saturating_sub(tier1);
                if rem > 0 {
                    let _ = m5.model.shrink_host_vmm(rem)?;
                }
            }
            RamAction::Regrow { target_add_bytes } => {
                let _ = m5.model.regrow_host_vmm(target_add_bytes as usize)?;
            }
        }
        Ok(action)
    }

    pub(crate) fn enforce_vram_quota(
        &mut self,
        protected_slots: &[bool],
    ) -> Result<(), EngineError> {
        let headroom_bytes = self.policy.vram_headroom_mib.saturating_mul(1 << 20);
        if headroom_bytes == 0 {
            return Ok(());
        }
        let below_headroom = self.gpu_ref().is_some_and(|g| {
            g.rt()
                .free_vram()
                .is_ok_and(|(free, total)| total > 0 && free < headroom_bytes)
        });
        if !below_headroom {
            return Ok(());
        }
        if let Some(gpu) = self.gpu_mut() {
            let _ = gpu.bind_ctx();
            gpu.loaded
                .park_and_reset_unprotected_slots(protected_slots)?;
        }
        Ok(())
    }

    pub(crate) fn apply_pending_vram_pressure(
        &mut self,
        protected_slots: &[bool],
        pending_vram: &Mutex<Option<(u64, VramAction, VramSnapshot)>>,
        daemon: &DaemonRuntime,
    ) {
        if daemon.is_cpu_only() {
            return;
        }
        let is_demoted = self
            .loaded_mut()
            .and_then(|m| m.as_backend_mut().as_warm_ram_standby())
            .is_some_and(|s| s.is_demoted());
        if is_demoted {
            let _ = pending_vram
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take();
            self.refresh_vram_hook_flags();
            return;
        }
        let queued = pending_vram
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        let cur_epoch = daemon.nvml_pending_shrink.epoch();
        let daemon_need = daemon.nvml_pending_shrink.pending_bytes();
        let mut action_opt = match queued {
            Some((queued_epoch, action @ VramAction::Regrow { .. }, snap)) => {
                if queued_epoch == cur_epoch && daemon_need == 0 {
                    Some((action, snap))
                } else {
                    None
                }
            }
            Some((_, action, snap)) => Some((action, snap)),
            None => None,
        };
        if daemon_need > 0 && !matches!(action_opt, Some((VramAction::Shrink { .. }, _))) {
            let snap = daemon.latest_vram_snapshot().unwrap_or_default();
            action_opt = Some((
                VramAction::Shrink {
                    target_release_bytes: daemon_need as u64,
                },
                snap,
            ));
        }
        let Some((action, snap)) = action_opt else {
            return;
        };
        let Some(ActiveModelContext::Gpu(ref mut gpu)) = self.active else {
            return;
        };
        if matches!(action, VramAction::Shrink { .. })
            && (!self.vram_pressure.can_shrink_at(Instant::now())
                || daemon.nvml_pending_shrink.pending_bytes() == 0)
        {
            return;
        }
        if matches!(action, VramAction::Regrow { .. }) {
            let _ = gpu.bind_ctx();
        }
        struct GpuShrinkTarget<'a> {
            gpu: &'a mut GpuContext,
            protected_slots: &'a [bool],
        }

        impl VramPressureTarget for GpuShrinkTarget<'_> {
            fn has_shrinkable(&mut self) -> bool {
                self.gpu
                    .loaded
                    .as_backend_mut()
                    .as_vram_shrinkable()
                    .is_some()
            }

            fn prepare_for_shrink(&mut self) {
                let _ = self.gpu.bind_ctx();
                let _ = self
                    .gpu
                    .loaded
                    .park_and_reset_unprotected_slots(self.protected_slots);
            }

            fn shrink_vram_bytes(
                &mut self,
                target_bytes: usize,
            ) -> Result<usize, caldera_models::ModelError> {
                match self.gpu.loaded.as_backend_mut().as_vram_shrinkable() {
                    Some(s) => s.shrink_vram_bytes(target_bytes),
                    None => Ok(0),
                }
            }

            fn regrow_vram_bytes(
                &mut self,
                target_bytes: usize,
            ) -> Result<usize, caldera_models::ModelError> {
                match self.gpu.loaded.as_backend_mut().as_vram_shrinkable() {
                    Some(s) => s.regrow_vram_bytes(target_bytes),
                    None => Ok(0),
                }
            }
        }

        let headroom_mib = self.policy.vram_headroom_mib;
        let broker_opt = daemon.vram_broker().ok();
        let mut target = GpuShrinkTarget {
            gpu,
            protected_slots,
        };
        let _ = poll_vram_pressure_target(
            &mut target,
            broker_opt.as_deref(),
            &mut self.vram_pressure,
            action,
            snap,
            headroom_mib,
            daemon.nvml_shrunk_bytes(),
            &daemon.nvml_pending_shrink,
        );
        self.refresh_vram_hook_flags();
    }

    pub(crate) fn release_model_context(&mut self) -> bool {
        let Some(taken) = self.active.take() else {
            return false;
        };
        self.vram_resident.store(false, Ordering::Release);
        self.model_resident.store(false, Ordering::Release);
        self.unmapped_elastic_vram.store(false, Ordering::Release);
        match taken {
            ActiveModelContext::Gpu(gpu) => {
                drop(gpu);
                if let Ok(broker) = self.daemon.vram_broker() {
                    let _ = broker.release_all_free_slabs();
                }
            }
            ActiveModelContext::Cpu(cpu) => {
                drop(cpu);
            }
        }
        self.daemon.shared_uring.clear_file_cache();
        true
    }
}

fn is_qwen4_basalt(path: &Path) -> bool {
    is_basalt_path(path)
        && BasaltFile::open(path)
            .ok()
            .and_then(|b| b.meta.as_ref().map(|m| m.architecture() == "qwen4exp"))
            .unwrap_or(false)
}

fn open_abl_adapter(path: &Path) -> Result<Abl4File, EngineError> {
    Ok(load_abliteration_adapter(path, None)?.abl4)
}

fn hash_adapter_key(path: &Path, scale: f32) -> [u8; 32] {
    BlockHash::compute(
        BlockHash::ROOT,
        &[scale.to_bits()],
        &path.to_string_lossy(),
        &[0; 32],
        &[0; 32],
    )
    .0
}

fn hash_trunk_overlays(paths: &[PathBuf]) -> Result<[u8; 32], EngineError> {
    if paths.is_empty() {
        return Ok([0u8; 32]);
    }
    let mut acc = BlockHash::ROOT;
    for path in paths {
        let digest = BasaltFile::trunk_overlay_header_digest(path)?;
        acc = BlockHash::compute(acc, &[], &path.to_string_lossy(), &digest, &[0; 32]);
    }
    Ok(acc.0)
}

fn combine_adapter_hashes(trunk_hash: [u8; 32], lora_hash: [u8; 32]) -> [u8; 32] {
    if trunk_hash == [0u8; 32] {
        return lora_hash;
    }
    if lora_hash == [0u8; 32] {
        return trunk_hash;
    }
    BlockHash::compute(BlockHash::ROOT, &[], "trunk+lora", &trunk_hash, &lora_hash).0
}

pub fn capture_cpu_golden_trace(
    model_path: &Path,
    tokens: &[u32],
    abl_proj: Option<&Path>,
    lora: Option<&Path>,
) -> Result<CapturedTrace, EngineError> {
    capture_cpu_golden_trace_with_sidecars(
        model_path,
        tokens,
        abl_proj,
        lora,
        &DeepSeekV4Sidecars::default(),
    )
}

pub fn capture_cpu_golden_trace_with_sidecars(
    model_path: &Path,
    tokens: &[u32],
    abl_proj: Option<&Path>,
    lora: Option<&Path>,
    deepseek_v4: &DeepSeekV4Sidecars,
) -> Result<CapturedTrace, EngineError> {
    if is_qwen4_basalt(model_path) {
        let mut cpu = CpuQwen4Ref::open(model_path)?;
        if let Some(ap) = abl_proj {
            cpu.set_abl4(Some(open_abl_adapter(ap)?), 1.0);
        }
        return Ok(cpu.capture_trace(tokens)?);
    }
    if is_basalt_path(model_path) {
        let is_glimmer = BasaltFile::open(model_path)
            .ok()
            .and_then(|b| b.meta)
            .is_some_and(|m| m.arch == "museglimmer");
        if is_glimmer {
            let mut cpu = CpuMuseGlimmerRef::open(model_path)?;
            if let Some(ap) = abl_proj {
                let loaded = load_abliteration_adapter(ap, Some(cpu.config().hidden_size))?;
                cpu.set_abl4(Some(loaded.abl4), 1.0);
            }
            return Ok(cpu.capture_trace(tokens)?);
        }
        let mut cpu = CpuMistral5Ref::open(model_path)?;
        if let Some(ap) = abl_proj {
            let loaded = load_abliteration_adapter(ap, Some(cpu.config().hidden_size))?;
            cpu.set_abl4(Some(loaded.abl4), 1.0);
        }
        if let Some(lp) = lora {
            cpu.set_lora(Some(DenseLoraFile::open(lp)?), 1.0);
        }
        return Ok(cpu.capture_trace(tokens)?);
    }

    if is_gguf_path(model_path) {
        let gguf = GgufFile::open(model_path)?;
        if is_deepseek_v4_gguf(&gguf) {
            if abl_proj.is_some() {
                return Err(EngineError::Invalid(
                    "runtime abl4 projection sidecar is not supported for DeepSeek-V4 models"
                        .to_string(),
                ));
            }
            let exl3_path = deepseek_v4
                .exl3_experts
                .clone()
                .or_else(|| {
                    model_path
                        .parent()
                        .map(|p| p.join("experts.exl3e"))
                        .filter(|p| p.is_file())
                })
                .ok_or_else(|| {
                    EngineError::Invalid(
                        "DeepSeek-V4 CPU reference requires --exl3-experts path".to_string(),
                    )
                })?;
            let dense_requant_q6k = deepseek_v4.resolve_dense_requant_q6k()?;
            let route_bias = deepseek_v4.route_bias.unwrap_or(0.0);
            let mut cpu = CpuDeepSeekV4Ref::load(
                model_path,
                &exl3_path,
                deepseek_v4.exl3_mirror.as_deref(),
                &deepseek_v4.engram,
                lora,
                1.0,
                dense_requant_q6k,
                route_bias,
            )?;
            let model_id = model_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("deepseek-v4");
            return Ok(cpu.capture_trace(model_id, tokens)?);
        }
        let mut cpu = CpuDenseGqaBackend::load_gguf(model_path, tokens.len().max(64))?;
        let cfg = cpu.config().clone();
        let logits = cpu.forward_tokens_logits(0, tokens)?;
        return Ok(CapturedTrace {
            model_id: cfg.model_id,
            prompt_tokens: tokens.to_vec(),
            hidden_size: cfg.hidden_size as u32,
            vocab_size: cfg.vocab_size as u32,
            layers: Vec::new(),
            final_logits: logits,
        });
    }

    let st = SafetensorsModel::open(model_path)?;
    let cfg = ModelConfig::load_for_path(model_path, &st, DType::Bf16)?;
    let mut cpu = CpuDenseGqaRef::load(&st, cfg.clone(), None)?;
    if let Some(ap) = abl_proj {
        let loaded = load_abliteration_adapter(ap, Some(cfg.hidden_size))?;
        cpu.set_abl4(&loaded.abl4, 1.0);
    }
    let out = cpu.forward_tokens(tokens);
    Ok(CapturedTrace {
        model_id: cfg.model_id,
        prompt_tokens: tokens.to_vec(),
        hidden_size: cfg.hidden_size as u32,
        vocab_size: cfg.vocab_size as u32,
        layers: out.layers,
        final_logits: out.logits,
    })
}

fn load_cpu_context(
    policy: &PolicyConfig,
) -> Result<
    (
        ActiveModelContext,
        ModelConfig,
        EngineStartupInfo,
        ModelTopology,
    ),
    EngineError,
> {
    if is_basalt_path(&policy.model_path) {
        return Err(EngineError::Invalid(
            "CPU backend supports GGUF and Safetensors dense GQA models; .basalt requires CUDA"
                .to_string(),
        ));
    }
    if is_deepseek_v4_path(&policy.model_path) {
        return Err(EngineError::Invalid(
            "CPU backend does not support DeepSeek-V4 EXL3 hybrid models; use CUDA backend"
                .to_string(),
        ));
    }
    let t_load = Instant::now();
    let requested_slots = policy.max_running.clamp(1, 8);
    let model = if is_gguf_path(&policy.model_path) {
        CpuDenseGqaBackend::load_gguf_with_max_slots(
            &policy.model_path,
            policy.ctx_size.max(64),
            requested_slots,
        )?
    } else {
        let st = SafetensorsModel::open(&policy.model_path)?;
        let cfg = ModelConfig::load_for_path(&policy.model_path, &st, DType::F32)?;
        CpuDenseGqaBackend::load_safetensors_with_max_slots(
            &st,
            cfg,
            policy.ctx_size.max(64),
            requested_slots,
        )?
    };
    let config = model.config().clone();
    let topology = model.topology().clone();
    let load_bytes = model.host_ram_used_bytes() as u64;
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    let load_gb_s = if load_ms > 0.0 {
        (load_bytes as f64) / (load_ms * 1e6)
    } else {
        0.0
    };
    let info = EngineStartupInfo {
        device_name: "CPU".to_string(),
        device_cc: "cpu".to_string(),
        vram_total_mib: 0,
        vram_weights_mib: 0,
        vram_experts_mib: 0,
        vram_kv_mib: 0,
        vram_free_mib: 0,
        load_ms,
        load_gb_s,
        load_bytes,
        model_id: config.model_id.clone(),
        model_path: policy.model_path.clone(),
        abl4: None,
        lora: None,
        ctx_size: config.max_context_len,
        kv_dtype: DType::F32,
        allow_bg_batch_2: policy.allow_bg_batch_2,
    };
    let slots = SlotRuntimeState::new(topology.max_batch_slots, None);
    let cpu_rt = CpuDenseGqaRuntime { model, slots };
    Ok((
        ActiveModelContext::Cpu(LoadedModel::CpuDenseGqa(Box::new(cpu_rt))),
        config,
        info,
        topology,
    ))
}

#[allow(clippy::type_complexity)]
fn finish_dense_gqa_load(
    mut model: DenseGqaModel,
    rt: &Arc<CudaRuntime>,
    abl_file: Option<&(Abl4File, f32)>,
    policy: &PolicyConfig,
    daemon: &Arc<DaemonRuntime>,
    t_load: Instant,
) -> Result<
    (
        LoadedModel,
        ModelConfig,
        ModelTopology,
        u64,
        u64,
        u64,
        u64,
        f64,
        f64,
    ),
    EngineError,
> {
    if let Some((abl, scale)) = abl_file {
        model.load_abl4(rt, abl, *scale)?;
    }
    let config = model.config().clone();
    let topology = model.topology().clone();
    let v3_store = build_v3_store_for_backend(
        &mut model,
        &config.model_id,
        policy.park_dir.clone(),
        &daemon.host_memory_broker,
    );
    let weights_mib = model.weights_bytes() / (1 << 20);
    let kv_mib = (model.vram_used_bytes() as u64 / (1 << 20)).saturating_sub(weights_mib);
    let l_bytes = model.weights_bytes();
    let l_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    let l_gbs = if l_ms > 0.0 {
        (l_bytes as f64) / (l_ms * 1e6)
    } else {
        0.0
    };
    let slots = SlotRuntimeState::new(topology.max_batch_slots, v3_store);
    let dg_rt = DenseGqaRuntime { model, slots };
    Ok((
        LoadedModel::DenseGqa(Box::new(dg_rt)),
        config,
        topology,
        weights_mib,
        0u64,
        kv_mib,
        l_bytes,
        l_ms,
        l_gbs,
    ))
}

pub fn resolved_kv_dtype_for_policy(policy: &PolicyConfig) -> DType {
    if is_qwen4_basalt(&policy.model_path) {
        return DType::Q8_0;
    }
    if is_deepseek_v4_path(&policy.model_path) {
        return DType::NvFp4;
    }
    if is_basalt_path(&policy.model_path) {
        let is_glimmer = BasaltFile::open(&policy.model_path)
            .ok()
            .and_then(|b| b.meta)
            .is_some_and(|m| m.arch == "museglimmer");
        if is_glimmer {
            return match policy.kv_dtype {
                DType::F16 | DType::Bf16 => policy.kv_dtype,
                _ => DType::NvFp4,
            };
        }
        return DType::MxFp8;
    }
    match policy.kv_dtype {
        DType::MxFp8 => DType::Fp8E4m3,
        other => other,
    }
}

fn load_gpu_context(
    daemon: &Arc<DaemonRuntime>,
    policy: &PolicyConfig,
    caps: &HardwareCaps,
    ram_budget: &RamBudgetController,
    abl4_state: &Abl4State,
    lora_state: &LoraState,
) -> Result<(GpuContext, ModelConfig, EngineStartupInfo, ModelTopology), EngineError> {
    let t_load = Instant::now();
    let is_qwen4 = is_qwen4_basalt(&policy.model_path);
    let kv_dtype = match policy.kv_dtype {
        _ if is_qwen4 => DType::Q8_0,
        DType::Fp8E4m3 | DType::MxFp8 => DType::Fp8E4m3,
        _ => DType::Bf16,
    };
    let is_basalt = is_basalt_path(&policy.model_path);
    let is_gguf = is_gguf_path(&policy.model_path);
    let preloaded_gguf = if is_gguf {
        Some(GgufFile::open(&policy.model_path)?)
    } else {
        None
    };
    let is_deepseek_v4_gguf = preloaded_gguf.as_ref().is_some_and(is_deepseek_v4_gguf);
    let is_hybrid_moe_gguf = !is_deepseek_v4_gguf
        && preloaded_gguf
            .as_ref()
            .is_some_and(HybridMoeGgufModel::is_hybrid_moe_gguf);
    if is_deepseek_v4_gguf {
        if policy.deepseek_v4.exl3_experts.is_none() {
            return Err(EngineError::Model(ModelError::InvalidConfig(
                "DeepSeek-V4 model requires exl3_experts sidecar path (--exl3-experts)".to_string(),
            )));
        }
        if abl4_state.path.is_some() {
            return Err(EngineError::Invalid(
                "runtime abl4 projection sidecar is not supported for DeepSeek-V4 models"
                    .to_string(),
            ));
        }
        let _ = policy.deepseek_v4.resolve_dense_requant_q6k()?;
    }
    if is_hybrid_moe_gguf {
        if abl4_state.path.is_some() {
            return Err(EngineError::Invalid(
                "runtime abl4 projection sidecar is not supported for HybridMoe GGUF models"
                    .to_string(),
            ));
        }
        if lora_state.path.is_some() {
            return Err(EngineError::Invalid(
                "dense LoRA is not supported for HybridMoe GGUF models".to_string(),
            ));
        }
    }

    let device_lease = daemon.acquire_device_lease()?;
    let rt = daemon.device.runtime()?;
    rt.bind_current_thread()?;
    let device_name = rt.info.name.clone();
    let device_cc = format!("{}.{}", rt.info.cc_major, rt.info.cc_minor);
    let use_sm89_dense = !is_basalt
        && !is_qwen4
        && !is_hybrid_moe_gguf
        && !is_deepseek_v4_gguf
        && !rt.caps().mxfp_block_tc;
    let kernels = if use_sm89_dense || is_hybrid_moe_gguf || is_deepseek_v4_gguf {
        None
    } else {
        Some(daemon.device.kernel_library()?)
    };
    let sm89_kernels = if use_sm89_dense || is_hybrid_moe_gguf || is_deepseek_v4_gguf {
        Some(daemon.device.sm89_kernels()?)
    } else {
        None
    };
    let sm89_moe_kernels = if is_hybrid_moe_gguf {
        Some(daemon.device.sm89_moe_kernels()?)
    } else {
        None
    };
    let deepseek_v4_kernels = if is_deepseek_v4_gguf {
        Some(daemon.device.deepseek_v4_kernels()?)
    } else {
        None
    };
    let gemm = daemon.device.gemm_backend()?;
    let cache_dir = daemon.nvrtc_cache_dir().map(Path::to_path_buf);

    let abl_file: Option<(Abl4File, f32)> = if let Some(ref abl_path) = abl4_state.path {
        let loaded = load_abliteration_adapter(Path::new(abl_path), None)?;
        Some((loaded.abl4, abl4_state.scale))
    } else {
        None
    };
    let lora_file = if !is_deepseek_v4_gguf && let Some(ref lora_path) = lora_state.path {
        Some((DenseLoraFile::open(Path::new(lora_path))?, lora_state.scale))
    } else {
        None
    };

    let (
        loaded,
        config,
        topology,
        weights_mib,
        experts_mib,
        kv_mib,
        load_bytes,
        load_ms,
        load_gb_s,
    ) = if is_qwen4 {
        if !policy.trunk_overlays.is_empty() {
            return Err(EngineError::Invalid(
                "trunk overlays are only supported for Mistral5 packs".to_string(),
            ));
        }
        if lora_file.is_some() {
            return Err(EngineError::Invalid(
                "dense LoRA is not supported for Qwen4 packs".to_string(),
            ));
        }
        let opts = Qwen4LoadOptions {
            max_ram_bytes: policy.max_ram_gib.map(|g| g << 30),
            nvrtc_cache_dir: cache_dir,
            verify_section_checksums: false,
            abl4: abl_file,
            kv_dtype: DType::Q8_0,
            max_context_len: policy.ctx_size,
            vram_broker: Some(daemon.vram_broker()?),
            shared_uring: Some(Arc::clone(&daemon.shared_uring)),
            host_memory_broker: Some(Arc::clone(&daemon.host_memory_broker)),
        };
        let mut model = Qwen4Model::open_with_shared(
            &rt,
            Arc::clone(kernels.as_ref().expect("kernel library loaded")),
            Arc::clone(&gemm),
            &policy.model_path,
            opts,
        )?;
        let config = model.config().clone();
        let topology = model.topology().clone();
        let v3_store = build_v3_store_for_backend(
            &mut model,
            &config.model_id,
            policy.park_dir.clone(),
            &daemon.host_memory_broker,
        );
        let prof = model.phase_profile().clone();
        let mib = 1u64 << 20;
        let q4_rt = Qwen4Runtime {
            model,
            slots: SlotRuntimeState::new(topology.max_batch_slots, v3_store),
        };
        (
            LoadedModel::Qwen4(Box::new(q4_rt)),
            config,
            topology,
            (prof.dense_bytes as u64) / mib,
            (prof.experts_bytes as u64) / mib,
            ((prof.seq_states_bytes + prof.scratch_bytes) as u64) / mib,
            prof.load_bytes,
            prof.load_ms,
            prof.load_gb_s,
        )
    } else if is_basalt {
        let is_glimmer = BasaltFile::open(&policy.model_path)
            .ok()
            .and_then(|b| b.meta)
            .is_some_and(|m| m.arch == "museglimmer");

        if is_glimmer {
            if !policy.trunk_overlays.is_empty() {
                return Err(EngineError::Invalid(
                    "trunk overlays are only supported for Mistral5 packs".to_string(),
                ));
            }
            if lora_file.is_some() {
                return Err(EngineError::Invalid(
                    "dense LoRA is not supported for MuseGlimmer packs".to_string(),
                ));
            }
            let mg_kv_dtype = match policy.kv_dtype {
                DType::F16 | DType::Bf16 => policy.kv_dtype,
                _ => DType::NvFp4,
            };
            let opts = MuseGlimmerLoadOptions {
                ctx_size: policy.ctx_size,
                near_kv_cells: None,
                farkv_chunk_cells: None,
                nvrtc_cache_dir: cache_dir,
                abl4: abl_file,
                kv_dtype: mg_kv_dtype,
                vram_broker: Some(daemon.vram_broker()?),
                shared_uring: Some(Arc::clone(&daemon.shared_uring)),
                host_memory_broker: Some(Arc::clone(&daemon.host_memory_broker)),
                elastic_kv_initial_slabs: None,
            };
            let mut model = MuseGlimmerModel::open(
                &rt,
                Arc::clone(kernels.as_ref().expect("kernel library loaded")),
                Arc::clone(&gemm),
                &policy.model_path,
                opts,
            )?;
            let config = model.config().clone();
            let topology = model.topology().clone();
            let v3_store = build_v3_store_for_backend(
                &mut model,
                &config.model_id,
                policy.park_dir.clone(),
                &daemon.host_memory_broker,
            );
            let prof = model.phase_profile();
            let l_ms = if prof.load_ms > 0.0 {
                prof.load_ms
            } else {
                t_load.elapsed().as_secs_f64() * 1000.0
            };
            let l_bytes = prof.load_bytes;
            let l_gbs = if prof.load_gb_s > 0.0 {
                prof.load_gb_s
            } else if l_ms > 0.0 {
                (l_bytes as f64) / (l_ms * 1e6)
            } else {
                0.0
            };
            let weights_mib = (prof.dense_vram_bytes as u64) / (1 << 20);
            let kv_mib = ((prof.kv_vram_bytes + prof.scratch_vram_bytes) as u64) / (1 << 20);
            let mg_rt = MuseGlimmerRuntime {
                model,
                slots: SlotRuntimeState::new(topology.max_batch_slots, v3_store),
            };
            (
                LoadedModel::MuseGlimmer(Box::new(mg_rt)),
                config,
                topology,
                weights_mib,
                0u64,
                kv_mib,
                l_bytes,
                l_ms,
                l_gbs,
            )
        } else {
            let opts = Mistral5LoadOptions {
                max_ram_bytes: policy.max_ram_gib.map(|g| g << 30),
                max_vram_arena_bytes: None,
                expert_cache_slots: None,
                nvrtc_cache_dir: cache_dir,
                verify_section_checksums: false,
                use_mtp: policy.use_mtp,
                abl4: abl_file,
                lora: lora_file,
                trunk_overlays: policy.trunk_overlays.clone(),
                moe_worker_cores: None,
                io_core: Some(caps.cpu.host_core()),
                kv_dtype: DType::MxFp8,
                vram_broker: Some(daemon.vram_broker()?),
                shared_bell: Some(Arc::clone(&daemon.shared_bell)),
                shared_uring: Some(Arc::clone(&daemon.shared_uring)),
                host_memory_broker: Some(Arc::clone(&daemon.host_memory_broker)),
            };
            let mut model = Mistral5Model::open(
                &rt,
                Arc::clone(kernels.as_ref().expect("kernel library loaded")),
                Arc::clone(&gemm),
                &policy.model_path,
                opts,
            )?;
            let config = model.config().clone();
            let topology = model.topology().clone();
            let prof = model.phase_profile();
            let mem = read_mem_snapshot();
            let desired_host_bytes =
                ram_budget.max_pool_cap_bytes(&mem, model.estimated_cold_weights_bytes());
            let elapsed_ms = t_load.elapsed().as_secs_f64() * 1000.0;
            let l_ms = if prof.load_ms > 0.0 {
                prof.load_ms
            } else {
                elapsed_ms
            };
            let l_bytes = prof.load_bytes;
            let l_gbs = if prof.load_gb_s > 0.0 {
                prof.load_gb_s
            } else if l_ms > 0.0 {
                (l_bytes as f64) / (l_ms * 1e6)
            } else {
                0.0
            };
            let weights_mib = (prof.dense_bytes as u64) / (1 << 20);
            let experts_mib = (prof.arena_bytes as u64) / (1 << 20);
            let kv_mib = ((prof.seq_states_bytes + prof.scratch_bytes + prof.staging_bytes) as u64)
                / (1 << 20);
            let (legacy_fc_states, _) = policy
                .park_dir
                .as_ref()
                .map(|dir| scan_park_dir(dir))
                .unwrap_or_else(|| (HashMap::new(), 0));
            let v3_store = build_v3_store_for_backend(
                &mut model,
                &config.model_id,
                policy.park_dir.clone(),
                &daemon.host_memory_broker,
            );
            let disk_ckpts = v3_store
                .as_ref()
                .map_or(0, V3PagedPrefixStore::disk_ckpt_count);
            if (disk_ckpts > 0 || !legacy_fc_states.is_empty())
                && let Some(ref dir) = policy.park_dir
            {
                log_info(
                    "park",
                    &format!(
                        "indexed {} v3 paged checkpoints + {} legacy bundles from {}",
                        disk_ckpts,
                        legacy_fc_states.len(),
                        dir.display()
                    ),
                );
            }
            let m5_rt = Mistral5Runtime {
                model,
                desired_host_bytes,
                legacy_fc_states,
                slots: SlotRuntimeState::new(topology.max_batch_slots, v3_store),
            };
            (
                LoadedModel::Mistral5(Box::new(m5_rt)),
                config,
                topology,
                weights_mib,
                experts_mib,
                kv_mib,
                l_bytes,
                l_ms,
                l_gbs,
            )
        }
    } else if is_gguf {
        if !policy.trunk_overlays.is_empty() {
            return Err(EngineError::Invalid(
                "trunk overlays are only supported for Mistral5 packs".to_string(),
            ));
        }
        let gguf = preloaded_gguf.expect("gguf preloaded");
        let broker = daemon.vram_broker()?;
        if is_deepseek_v4_gguf {
            let exl3_experts = policy.deepseek_v4.exl3_experts.clone().ok_or_else(|| {
                EngineError::Model(ModelError::InvalidConfig(
                    "DeepSeek-V4 model requires exl3_experts sidecar path (--exl3-experts)"
                        .to_string(),
                ))
            })?;
            let dense_requant_q6k = policy.deepseek_v4.resolve_dense_requant_q6k()?;
            let mut opts = DeepSeekV4LoadOptions::new(&policy.model_path, exl3_experts);
            opts.exl3_mirror = policy.deepseek_v4.exl3_mirror.clone();
            opts.rank_path = policy.deepseek_v4.rank.clone();
            opts.engram_paths = policy.deepseek_v4.engram.clone();
            if policy.use_mtp {
                opts.dspark_gguf = policy.deepseek_v4.dspark.clone();
                opts.dspark_exl3 = policy.deepseek_v4.dspark_exl3.clone();
            }
            opts.mmproj_path = policy.deepseek_v4.mmproj.clone();
            opts.lora_path = lora_state.path.as_ref().map(PathBuf::from);
            opts.lora_scale = lora_state.scale;
            opts.dense_requant_q6k = dense_requant_q6k;
            opts.kv_fp4 = policy.kv_dtype == DType::NvFp4;
            opts.route_bias = policy.deepseek_v4.route_bias.unwrap_or(0.0);
            opts.route_bias_file = policy.deepseek_v4.route_bias_file.unwrap_or(0.0);
            opts.max_ram_bytes = policy.max_ram_gib.map(|g| g << 30);
            opts.max_context_len = policy.ctx_size.max(64);
            opts.max_slots = policy.max_running.clamp(1, 8);
            opts.vram_headroom_bytes = (policy.vram_headroom_mib as u64) << 20;
            opts.vram_broker = Some(broker);
            opts.shared_bell = Some(Arc::clone(&daemon.shared_bell));
            opts.shared_uring = Some(Arc::clone(&daemon.shared_uring));
            opts.host_broker = Some(Arc::clone(&daemon.host_memory_broker));
            opts.ds41_kernels = Some(Arc::clone(
                deepseek_v4_kernels
                    .as_ref()
                    .expect("deepseek_v4 kernels loaded"),
            ));
            opts.sm89_kernels = Some(Arc::clone(
                sm89_kernels.as_ref().expect("sm89 kernels loaded"),
            ));
            opts.gemm = Some(Arc::clone(&gemm));
            opts.runtime = Some(Arc::clone(&rt));

            drop(gguf);
            let mut model = DeepSeekV4Model::load(opts)?;
            let config = model.config().clone();
            let topology = model.topology().clone();
            let v3_store = build_v3_store_for_backend(
                &mut model,
                &config.model_id,
                policy.park_dir.clone(),
                &daemon.host_memory_broker,
            );
            let prof = model.phase_profile();
            let mib = 1u64 << 20;
            let weights_mib = ((prof.dense_vram_bytes + prof.dspark_vram_bytes) as u64) / mib;
            let kv_slab_bytes = prof.arena_superblock_bytes.min(prof.arena_mapped_bytes);
            let experts_mib = (prof.arena_mapped_bytes.saturating_sub(kv_slab_bytes) as u64) / mib;
            let kv_mib = ((prof.scratch_vram_bytes + kv_slab_bytes) as u64) / mib;
            let load_bytes = (prof.dense_vram_bytes
                + prof.dspark_vram_bytes
                + prof.host_expert_bytes
                + prof.token_embd_host_bytes
                + prof.vision_host_bytes) as u64;
            let load_ms = if prof.load_ms > 0.0 {
                prof.load_ms
            } else {
                t_load.elapsed().as_secs_f64() * 1000.0
            };
            let load_gb_s = if load_ms > 0.0 {
                (load_bytes as f64) / (load_ms * 1e6)
            } else {
                0.0
            };
            let ds_rt = DeepSeekV4Runtime {
                model,
                slots: SlotRuntimeState::new(topology.max_batch_slots, v3_store),
            };
            (
                LoadedModel::DeepSeekV4(Box::new(ds_rt)),
                config,
                topology,
                weights_mib,
                experts_mib,
                kv_mib,
                load_bytes,
                load_ms,
                load_gb_s,
            )
        } else if is_hybrid_moe_gguf {
            if abl_file.is_some() {
                return Err(EngineError::Invalid(
                    "runtime abl4 projection sidecar is not supported for HybridMoe GGUF models"
                        .to_string(),
                ));
            }
            if lora_file.is_some() {
                return Err(EngineError::Invalid(
                    "dense LoRA is not supported for HybridMoe GGUF models".to_string(),
                ));
            }
            let moe_kv_dtype = if policy.kv_dtype == DType::Q8_0 {
                DType::Q8_0
            } else {
                DType::Bf16
            };
            let opts = HybridMoeLoadOptions {
                max_ram_bytes: policy.max_ram_gib.map(|g| (g as usize) << 30),
                max_vram_arena_bytes: None,
                expert_cache_slots: None,
                kv_dtype: moe_kv_dtype,
                max_context_len: policy.ctx_size.max(64),
                max_slots: Some(policy.max_running.clamp(1, 8)),
                mmproj_path: None,
                vram_broker: Some(broker),
                shared_bell: Some(Arc::clone(&daemon.shared_bell)),
                shared_uring: Some(Arc::clone(&daemon.shared_uring)),
                host_memory_broker: Some(Arc::clone(&daemon.host_memory_broker)),
            };
            let mut model = HybridMoeGgufModel::open_gguf_file(
                &rt,
                Arc::clone(sm89_kernels.as_ref().expect("sm89 kernels loaded")),
                Arc::clone(sm89_moe_kernels.as_ref().expect("sm89 moe kernels loaded")),
                Arc::clone(&gemm),
                &gguf,
                opts,
            )?;
            let config = model.config().clone();
            let topology = model.topology().clone();
            let v3_store = build_v3_store_for_backend(
                &mut model,
                &config.model_id,
                policy.park_dir.clone(),
                &daemon.host_memory_broker,
            );
            let prof = model.phase_profile();
            let weights_mib = (prof.dense_vram_bytes as u64) / (1 << 20);
            let experts_mib = (prof.expert_cache_vram_bytes as u64) / (1 << 20);
            let kv_mib = ((prof.kv_vram_bytes + prof.scratch_vram_bytes) as u64) / (1 << 20);
            let hm_rt = HybridMoeRuntime {
                model,
                slots: SlotRuntimeState::new(topology.max_batch_slots, v3_store),
            };
            (
                LoadedModel::HybridMoe(Box::new(hm_rt)),
                config,
                topology,
                weights_mib,
                experts_mib,
                kv_mib,
                prof.load_bytes,
                prof.load_ms,
                prof.load_gb_s,
            )
        } else {
            let requested_slots = policy.max_running.clamp(1, 8);
            let model = if let Some(ref sm89) = sm89_kernels {
                DenseGqaModel::open_backend_sm89_gguf(
                    &rt,
                    Arc::clone(sm89),
                    Arc::clone(&gemm),
                    Some(&broker),
                    &gguf,
                    policy.ctx_size.max(64),
                    requested_slots,
                    None,
                )?
            } else {
                DenseGqaModel::open_backend_gguf(
                    &rt,
                    Arc::clone(kernels.as_ref().expect("kernel library loaded")),
                    Arc::clone(&gemm),
                    Some(&broker),
                    &gguf,
                    policy.ctx_size.max(64),
                    requested_slots,
                    None,
                )?
            };
            finish_dense_gqa_load(model, &rt, abl_file.as_ref(), policy, daemon, t_load)?
        }
    } else {
        let st = SafetensorsModel::open(&policy.model_path)?;
        let mut config = ModelConfig::load_for_path(&policy.model_path, &st, kv_dtype)?;
        config.max_context_len = policy.ctx_size.max(64);
        let broker = daemon.vram_broker()?;
        let requested_slots = policy.max_running.clamp(1, 8);
        let model = if let Some(ref sm89) = sm89_kernels {
            DenseGqaModel::open_backend_sm89(
                &rt,
                Arc::clone(sm89),
                Arc::clone(&gemm),
                Some(&broker),
                &st,
                config.clone(),
                requested_slots,
                None,
            )?
        } else {
            DenseGqaModel::open_backend(
                &rt,
                Arc::clone(kernels.as_ref().expect("kernel library loaded")),
                Arc::clone(&gemm),
                Some(&broker),
                &st,
                config.clone(),
                requested_slots,
                None,
            )?
        };
        finish_dense_gqa_load(model, &rt, abl_file.as_ref(), policy, daemon, t_load)?
    };

    let (post_free, total_vram) = rt.free_vram()?;
    let info = EngineStartupInfo {
        device_name,
        device_cc,
        vram_total_mib: (total_vram as u64) / (1 << 20),
        vram_weights_mib: weights_mib,
        vram_experts_mib: experts_mib,
        vram_kv_mib: kv_mib,
        vram_free_mib: (post_free as u64) / (1 << 20),
        load_ms,
        load_gb_s,
        load_bytes,
        model_id: config.model_id.clone(),
        model_path: policy.model_path.clone(),
        abl4: abl4_state.path.clone(),
        lora: lora_state.path.clone(),
        ctx_size: policy.ctx_size,
        kv_dtype: config.kv_dtype,
        allow_bg_batch_2: policy.allow_bg_batch_2,
    };
    let gpu = GpuContext {
        loaded,
        gemm,
        kernels,
        sm89_kernels,
        sm89_moe_kernels,
        deepseek_v4_kernels,
        rt,
        _device_lease: device_lease,
    };
    Ok((gpu, config, info, topology))
}

struct IdleMonitorStop {
    stop: Mutex<bool>,
    cv: Condvar,
}

struct IdleMonitorGuard {
    signal: Arc<IdleMonitorStop>,
    handle: Option<JoinHandle<()>>,
}

impl Drop for IdleMonitorGuard {
    fn drop(&mut self) {
        {
            let mut stop = self.signal.stop.lock().unwrap_or_else(|e| e.into_inner());
            *stop = true;
            self.signal.cv.notify_all();
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

struct EngineDaemonHookImpl {
    daemon: Arc<DaemonRuntime>,
    gate: Arc<PriorityGate>,
    inner: Arc<Mutex<EngineInner>>,
    pending_vram: Arc<Mutex<Option<(u64, VramAction, VramSnapshot)>>>,
    vram_resident: Arc<AtomicBool>,
    unmapped_elastic_vram: Arc<AtomicBool>,
}

impl DaemonEngineHook for EngineDaemonHookImpl {
    fn on_prepare_for_sleep(&self, going_to_sleep: bool) {
        if going_to_sleep {
            let _lease = self.gate.acquire(RequestPriority::Interactive);
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(gpu) = guard.gpu_mut() {
                gpu.sync_all_streams();
                let num_slots = gpu.loaded.slot_count();
                for slot in 0..num_slots {
                    gpu.loaded.park_slot_to_v3(slot, true);
                }
                if let Some(store) = gpu.loaded.v3_store() {
                    store.flush();
                }
            }
        } else {
            let _lease = self.gate.acquire(RequestPriority::Interactive);
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(gpu) = guard.gpu_ref() {
                let healthy = gpu.bind_ctx().is_ok()
                    && gpu.rt().blocking_sync_compute().is_ok()
                    && gpu.rt().free_vram().is_ok();
                if !healthy {
                    log_warn(
                        "sleep",
                        "PrepareForSleep(false): CUDA context unhealthy after wake, reloading",
                    );
                    let _ = guard.active.take();
                    guard.refresh_vram_hook_flags();
                    if let Err(e) = guard.ensure_loaded() {
                        log_warn("sleep", &format!("CUDA reload after wake failed: {e}"));
                    }
                }
            }
        }
    }

    fn on_nvml_vram_action(&self, action: VramAction, snap: VramSnapshot) {
        if !self.vram_resident.load(Ordering::Acquire) {
            return;
        }
        if matches!(action, VramAction::Hold) {
            return;
        }
        let epoch = self.daemon.nvml_pending_shrink.epoch();
        *self.pending_vram.lock().unwrap_or_else(|e| e.into_inner()) = Some((epoch, action, snap));
        if self.gate.active_requests.load(Ordering::Acquire) == 0
            && let Ok(mut guard) = self.inner.try_lock()
        {
            guard.apply_pending_vram_pressure(&[], &self.pending_vram, &self.daemon);
        }
    }

    fn try_shrink_for_peer(&self, target_bytes: usize) -> usize {
        if !self.vram_resident.load(Ordering::Acquire)
            || self.gate.active_requests.load(Ordering::Acquire) > 0
        {
            return 0;
        }
        let Ok(mut guard) = self.inner.try_lock() else {
            return 0;
        };
        if guard
            .loaded_mut()
            .and_then(|m| m.as_backend_mut().as_warm_ram_standby())
            .is_some_and(|s| s.is_demoted())
        {
            guard.refresh_vram_hook_flags();
            return 0;
        }
        let Some(gpu) = guard.gpu_mut() else {
            return 0;
        };
        let _ = gpu.bind_ctx();
        let before = gpu.loaded.as_backend().vram_used_bytes();
        let _ = gpu.loaded.park_and_reset_unprotected_slots(&[]);
        let shrunk = gpu
            .loaded
            .as_backend_mut()
            .as_vram_shrinkable()
            .and_then(|s| s.shrink_vram_bytes(target_bytes).ok())
            .unwrap_or(0);
        let after = gpu.loaded.as_backend().vram_used_bytes();
        guard.refresh_vram_hook_flags();
        shrunk.max(before.saturating_sub(after))
    }

    fn is_vram_resident(&self) -> bool {
        self.vram_resident.load(Ordering::Acquire)
    }

    fn has_unmapped_elastic_vram(&self) -> bool {
        if let Ok(mut guard) = self.inner.try_lock() {
            guard.refresh_vram_hook_flags();
        }
        self.unmapped_elastic_vram.load(Ordering::Acquire)
    }
}

struct CachedEngineUi {
    snapshot: EngineUiSnapshot,
    startup_info: EngineStartupInfo,
    vram_used_bytes: usize,
    host_ram_used_bytes: usize,
    is_demoted: bool,
    is_gpu_resident: bool,
    is_cpu_resident: bool,
    ds41_disk_fallback: Option<Arc<caldera_models::deepseek_v4::loader::Exl3DiskFallback>>,
}

pub struct CalderaEngine {
    pub(crate) daemon: Arc<DaemonRuntime>,
    daemon_hook_id: u64,
    _daemon_hook: Arc<EngineDaemonHookImpl>,
    _idle_monitor: Option<IdleMonitorGuard>,
    pub(crate) gate: Arc<PriorityGate>,
    pub(crate) batch_coord: BatchCoordinator,
    pub(crate) inner: Arc<Mutex<EngineInner>>,
    model_resident: Arc<AtomicBool>,
    cached_ui: Mutex<CachedEngineUi>,
    pub(crate) pending_vram: Arc<Mutex<Option<(u64, VramAction, VramSnapshot)>>>,
    epoch: Instant,
    last_activity_ms: Arc<AtomicU64>,
    pub(crate) model_config: ModelConfig,
    pub(crate) policy: PolicyConfig,
    caps: HardwareCaps,
    device_name: String,
    device_cc: String,
    is_cpu_only: bool,
    is_mistral5: bool,
    is_muse_glimmer: bool,
    is_qwen4: bool,
    is_hybrid_moe: bool,
    is_deepseek_v4: bool,
}

impl Drop for CalderaEngine {
    fn drop(&mut self) {
        self.daemon.unregister_engine_hook(self.daemon_hook_id);
    }
}

impl CalderaEngine {
    pub fn load(policy: PolicyConfig) -> Result<Self, EngineError> {
        let daemon = DaemonRuntime::shared_for_policy(&policy)?;
        Self::load_with_daemon(policy, daemon)
    }

    pub fn open_with_daemon(
        policy: PolicyConfig,
        daemon: Arc<DaemonRuntime>,
    ) -> Result<Self, EngineError> {
        Self::load_with_daemon(policy, daemon)
    }

    pub fn load_with_daemon(
        policy: PolicyConfig,
        daemon: Arc<DaemonRuntime>,
    ) -> Result<Self, EngineError> {
        let caps = daemon.caps.clone();
        let ram_budget = RamBudgetController::new(policy.max_ram_gib.map(|g| g << 30));
        let is_basalt = is_basalt_path(&policy.model_path);
        let is_qwen4 = is_qwen4_basalt(&policy.model_path);
        let is_cpu_only = daemon.is_cpu_only();

        let mut abl4_state = Abl4State::default();
        let mut abl4_hash = [0u8; 32];
        if let Some(ref abl_path) = policy.abl_proj {
            abl4_state = Abl4State {
                path: Some(abl_path.display().to_string()),
                scale: 1.0,
            };
            abl4_hash = hash_adapter_key(abl_path, 1.0);
        }

        let trunk_hash = if !policy.trunk_overlays.is_empty() {
            if is_cpu_only || !is_basalt || is_qwen4 {
                return Err(EngineError::Invalid(
                    "trunk overlays are only supported for Mistral5 GPU packs".to_string(),
                ));
            }
            hash_trunk_overlays(&policy.trunk_overlays)?
        } else {
            [0u8; 32]
        };

        let mut lora_state = LoraState::default();
        let mut lora_hash = [0u8; 32];
        if let Some(ref lora_path) = policy.lora {
            lora_state = LoraState {
                path: Some(lora_path.display().to_string()),
                scale: 1.0,
            };
            lora_hash = hash_adapter_key(lora_path, 1.0);
        }
        let adapter_hash = combine_adapter_hashes(trunk_hash, lora_hash);

        let (active, config, startup_info, topology) = if is_cpu_only {
            load_cpu_context(&policy)?
        } else {
            let (gpu, cfg, info, topo) = load_gpu_context(
                &daemon,
                &policy,
                &caps,
                &ram_budget,
                &abl4_state,
                &lora_state,
            )?;
            (ActiveModelContext::Gpu(gpu), cfg, info, topo)
        };
        let device_name = startup_info.device_name.clone();
        let device_cc = startup_info.device_cc.clone();
        let vram_peak_mib = startup_info
            .vram_total_mib
            .saturating_sub(startup_info.vram_free_mib);
        let idle_unload_secs = policy.idle_unload_secs;
        let effective_max_slots = topology
            .max_batch_slots
            .max(1)
            .min(policy.max_running.clamp(1, 8));

        let is_hybrid_moe = matches!(
            &active,
            ActiveModelContext::Gpu(g) if matches!(g.loaded, LoadedModel::HybridMoe(_))
        );
        let is_deepseek_v4 = matches!(
            &active,
            ActiveModelContext::Gpu(g) if matches!(g.loaded, LoadedModel::DeepSeekV4(_))
        );
        let vram_resident = Arc::new(AtomicBool::new(!is_cpu_only));
        let model_resident = Arc::new(AtomicBool::new(true));
        let unmapped_elastic_vram = Arc::new(AtomicBool::new(false));
        let engine_policy = policy.clone();
        let mut inner = EngineInner {
            daemon: Arc::clone(&daemon),
            policy,
            caps: caps.clone(),
            active: Some(active),
            startup_info,
            cached_topology: Some(topology),
            ram_budget,
            ram_watch_errors: AtomicU64::new(0),
            ngram_index: Ngram4Index::new(22, 1 << 20),
            utility_gate: CascadeUtilityGate::default(),
            abl4_state,
            lora_state,
            abl4_hash,
            trunk_hash,
            adapter_hash,
            debug_taps: DebugTapSettings::default(),
            vram_pressure: VramPressureState {
                vram_peak_mib,
                ..VramPressureState::default()
            },
            vram_resident: Arc::clone(&vram_resident),
            model_resident: Arc::clone(&model_resident),
            unmapped_elastic_vram: Arc::clone(&unmapped_elastic_vram),
            loop_breaker_events: 0,
            loop_breaker_stats: LoopBreakerStats::default(),
            gpu_sampler_stats: GpuSamplerStats::default(),
            suffix_stats: SuffixLookupStats::default(),
            grammar_stats: GrammarStats::default(),
            paired_burst_stop_tokens: Vec::new(),
        };
        inner.refresh_vram_hook_flags();

        let inner_arc = Arc::new(Mutex::new(inner));
        let gate = Arc::new(PriorityGate::new());
        let pending_vram: Arc<Mutex<Option<(u64, VramAction, VramSnapshot)>>> =
            Arc::new(Mutex::new(None));
        let epoch = Instant::now();
        let last_activity_ms = Arc::new(AtomicU64::new(0));

        let hook_impl = Arc::new(EngineDaemonHookImpl {
            daemon: Arc::clone(&daemon),
            gate: Arc::clone(&gate),
            inner: Arc::clone(&inner_arc),
            pending_vram: Arc::clone(&pending_vram),
            vram_resident,
            unmapped_elastic_vram,
        });
        let daemon_hook_id = daemon.register_engine_hook(
            Arc::downgrade(&hook_impl) as std::sync::Weak<dyn DaemonEngineHook>
        );

        let idle_monitor = if idle_unload_secs > 0 {
            let signal = Arc::new(IdleMonitorStop {
                stop: Mutex::new(false),
                cv: Condvar::new(),
            });
            let sig_clone = Arc::clone(&signal);
            let inner_clone = Arc::clone(&inner_arc);
            let gate_clone = Arc::clone(&gate);
            let pending_clone = Arc::clone(&pending_vram);
            let daemon_clone = Arc::clone(&daemon);
            let last_act_clone = Arc::clone(&last_activity_ms);
            let handle = thread::Builder::new()
                .name("caldera-idle-watch".to_string())
                .spawn(move || {
                    loop {
                        let guard = sig_clone.stop.lock().unwrap_or_else(|e| e.into_inner());
                        if *guard {
                            break;
                        }
                        let (guard, _) = sig_clone
                            .cv
                            .wait_timeout(guard, IDLE_POLL_INTERVAL)
                            .unwrap_or_else(|e| e.into_inner());
                        if *guard {
                            break;
                        }
                        drop(guard);

                        let mut did_idle_release = false;
                        if gate_clone.active_requests.load(Ordering::Acquire) == 0
                            && let Ok(mut inner_guard) = inner_clone.try_lock()
                            && gate_clone.active_requests.load(Ordering::Acquire) == 0
                        {
                            inner_guard.apply_pending_vram_pressure(
                                &[],
                                &pending_clone,
                                &daemon_clone,
                            );
                            if inner_guard.active.is_some() {
                                let now_ms = epoch.elapsed().as_millis() as u64;
                                let last_ms = last_act_clone.load(Ordering::Acquire);
                                let idle_ms = now_ms.saturating_sub(last_ms);
                                if idle_ms >= idle_unload_secs.saturating_mul(1000)
                                    && inner_guard.release_model_context()
                                {
                                    did_idle_release = true;
                                    log_info(
                                        "elastic",
                                        &format!(
                                            "idle unload after {idle_unload_secs}s: released model context and host weight mappings"
                                        ),
                                    );
                                }
                            }
                        }
                        if did_idle_release {
                            let _ = daemon_clone.release_device_if_idle();
                        }
                    }
                })
                .ok();
            Some(IdleMonitorGuard { signal, handle })
        } else {
            None
        };

        let is_muse_glimmer = !is_cpu_only && config.arch == ModelArch::MuseGlimmerHybrid;
        let is_m5_only = !is_cpu_only && is_basalt && !is_muse_glimmer && !is_qwen4;
        let (init_startup, init_ds41_fb) = {
            let guard = inner_arc.lock().unwrap_or_else(|e| e.into_inner());
            let fb = match guard.loaded_ref() {
                Some(LoadedModel::DeepSeekV4(ds)) => Some(ds.model.disk_fallback_handle()),
                _ => None,
            };
            (guard.startup_info.clone(), fb)
        };
        let init_ui = EngineUiSnapshot {
            telemetry: EngineTelemetry {
                active_model: config.model_id.clone(),
                device: device_name.clone(),
                cc: device_cc.clone(),
                vram_used_mib: init_startup
                    .vram_total_mib
                    .saturating_sub(init_startup.vram_free_mib),
                vram_free_mib: init_startup.vram_free_mib,
                vram_peak_mib,
                ram_pool_mib: 0,
                host_vmm_mapped_mib: 0,
                host_vmm_total_mib: 0,
                disk_fallback_reads: 0,
                disk_fallback_ms: 0.0,
                last_ram_event: None,
                expert_hit_pct: 100.0,
                active_requests: 0,
                loop_breaker_events: 0,
            },
            vram_total_mib: init_startup.vram_total_mib,
            vram_weights_mib: init_startup.vram_weights_mib,
            vram_experts_mib: init_startup.vram_experts_mib,
            vram_kv_mib: init_startup.vram_kv_mib,
            ram_total_mib: 0,
            ram_available_mib: 0,
            cgroup_limit_mib: None,
            zfs_arc_mib: None,
            ctx_size: init_startup.ctx_size,
            kv_dtype: init_startup.kv_dtype,
            slots: Vec::new(),
        };
        let eng = Self {
            daemon,
            daemon_hook_id,
            _daemon_hook: hook_impl,
            _idle_monitor: idle_monitor,
            gate,
            batch_coord: BatchCoordinator::with_max_slots(effective_max_slots),
            inner: inner_arc,
            model_resident,
            cached_ui: Mutex::new(CachedEngineUi {
                snapshot: init_ui,
                startup_info: init_startup,
                vram_used_bytes: 0,
                host_ram_used_bytes: 0,
                is_demoted: false,
                is_gpu_resident: !is_cpu_only,
                is_cpu_resident: is_cpu_only,
                ds41_disk_fallback: init_ds41_fb,
            }),
            pending_vram,
            epoch,
            last_activity_ms,
            model_config: config,
            policy: engine_policy,
            caps,
            device_name,
            device_cc,
            is_cpu_only,
            is_mistral5: is_m5_only,
            is_muse_glimmer,
            is_qwen4: !is_cpu_only && is_qwen4,
            is_hybrid_moe,
            is_deepseek_v4,
        };
        let _ = eng.ui_snapshot();
        Ok(eng)
    }

    pub fn daemon(&self) -> &Arc<DaemonRuntime> {
        &self.daemon
    }

    pub fn demote_to_warm_ram(&self) -> Result<usize, EngineError> {
        if self.is_cpu_only {
            return Err(EngineError::Invalid(format!(
                "model {} runs on CPU backend and does not support warm RAM demote",
                self.model_config.model_id
            )));
        }
        self.daemon.sleep_gate.wait_while_sleeping();
        let _quantum = self.daemon.gpu_scheduler.acquire_quantum(
            SchedulerClass::Interactive {
                model_id: self.model_config.model_id.clone(),
            },
            None,
        )?;
        let _lease = self.gate.acquire(RequestPriority::Interactive);
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let Some(gpu) = guard.gpu_mut() else {
            return Ok(0);
        };
        gpu.bind_ctx()?;
        gpu.sync_all_streams();
        gpu.loaded.park_and_reset_unprotected_slots(&[])?;
        if let Some(store) = gpu.loaded.v3_store() {
            store.flush();
        }
        let Some(standby) = gpu.loaded.as_backend_mut().as_warm_ram_standby() else {
            return Err(EngineError::Invalid(format!(
                "model {} does not support warm RAM standby",
                self.model_config.model_id
            )));
        };
        if standby.is_demoted() {
            guard.refresh_vram_hook_flags();
            return Ok(0);
        }
        let freed = standby.demote_to_warm_ram()?;
        *self.pending_vram.lock().unwrap_or_else(|e| e.into_inner()) = None;
        guard.refresh_vram_hook_flags();
        Ok(freed)
    }

    pub fn promote_from_warm_ram(&self) -> Result<usize, EngineError> {
        self.daemon.sleep_gate.wait_while_sleeping();
        let _quantum = self.daemon.gpu_scheduler.acquire_quantum(
            SchedulerClass::Interactive {
                model_id: self.model_config.model_id.clone(),
            },
            None,
        )?;
        let _lease = self.gate.acquire(RequestPriority::Interactive);
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let inner = &mut *guard;
        if inner.active.is_none() {
            inner.ensure_loaded()?;
            let used = inner
                .loaded_ref()
                .map_or(0, |m| m.as_backend().vram_used_bytes());
            return Ok(used);
        }
        if matches!(inner.active, Some(ActiveModelContext::Cpu(_))) {
            return Ok(0);
        }
        inner.bind_ctx()?;
        let restored = {
            let gpu = inner.gpu_mut().unwrap();
            let Some(standby) = gpu.loaded.as_backend_mut().as_warm_ram_standby() else {
                return Err(EngineError::Invalid(format!(
                    "model {} does not support warm RAM standby",
                    self.model_config.model_id
                )));
            };
            if !standby.is_demoted() {
                return Ok(0);
            }
            standby.promote_from_warm_ram()?
        };
        inner.update_vram_peak();
        inner.refresh_vram_hook_flags();
        Ok(restored)
    }

    pub fn is_demoted(&self) -> bool {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .loaded_mut()
            .and_then(|m| m.as_backend_mut().as_warm_ram_standby())
            .is_some_and(|s| s.is_demoted())
    }

    pub fn warm_ram_demote_extra_bytes(&self) -> usize {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let Some(loaded) = guard.loaded_mut() else {
            return 0;
        };
        if let Some(standby) = loaded.as_backend_mut().as_warm_ram_standby() {
            standby.warm_ram_demote_extra_bytes()
        } else {
            loaded.as_backend().vram_used_bytes()
        }
    }

    pub fn shrink_vram_for_peer(&self, target_bytes: usize) -> Result<usize, EngineError> {
        if target_bytes == 0 || self.is_cpu_only {
            return Ok(0);
        }
        self.daemon.sleep_gate.wait_while_sleeping();
        let _quantum = self.daemon.gpu_scheduler.acquire_quantum(
            SchedulerClass::Interactive {
                model_id: self.model_config.model_id.clone(),
            },
            None,
        )?;
        let _lease = self.gate.acquire(RequestPriority::Interactive);
        let protected = self.batch_coord.slot_busy_flags();
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let Some(gpu) = guard.gpu_mut() else {
            return Ok(0);
        };
        gpu.bind_ctx()?;
        let before = gpu.loaded.as_backend().vram_used_bytes();
        gpu.loaded.park_and_reset_unprotected_slots(&protected)?;
        let shrunk = if let Some(shrinkable) = gpu.loaded.as_backend_mut().as_vram_shrinkable() {
            shrinkable.shrink_vram_bytes(target_bytes)?
        } else {
            0
        };
        let after = gpu.loaded.as_backend().vram_used_bytes();
        guard.refresh_vram_hook_flags();
        Ok(shrunk.max(before.saturating_sub(after)))
    }

    pub fn vram_used_bytes(&self) -> usize {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let Some(loaded) = guard.loaded_ref() else {
            return 0;
        };
        loaded.as_backend().vram_used_bytes()
    }

    pub fn host_ram_used_bytes(&self) -> usize {
        self.ui_model_metrics_nonblocking().2
    }

    pub fn model_topology(&self) -> Option<ModelTopology> {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(loaded) = guard.loaded_ref() {
            return Some(loaded.as_backend().topology().clone());
        }
        guard.cached_topology.clone()
    }

    pub(crate) fn poll_pending_vram_if_needed(
        &self,
        protected_slots: &[bool],
        priority: RequestPriority,
    ) {
        if self.is_cpu_only {
            return;
        }
        if !self._daemon_hook.is_vram_resident() {
            let _ = self
                .pending_vram
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take();
            return;
        }
        let has_local = self
            .pending_vram
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some();
        let has_daemon = self.daemon.nvml_pending_shrink.pending_bytes() > 0;
        if !has_local && !has_daemon {
            return;
        }
        let _lease = self.gate.acquire(priority);
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.apply_pending_vram_pressure(protected_slots, &self.pending_vram, &self.daemon);
    }

    pub fn startup_info(&self) -> EngineStartupInfo {
        if let Ok(guard) = self.inner.try_lock() {
            let info = guard.startup_info.clone();
            if let Ok(mut cached) = self.cached_ui.lock() {
                cached.startup_info = info.clone();
            }
            return info;
        }
        self.cached_ui
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .startup_info
            .clone()
    }

    pub fn is_cpu_only(&self) -> bool {
        self.is_cpu_only
    }

    pub fn is_cpu_resident(&self) -> bool {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        matches!(guard.active, Some(ActiveModelContext::Cpu(_)))
    }

    pub fn is_loaded(&self) -> bool {
        let (_, _, _, _, gpu_res, cpu_res) = self.ui_model_metrics_nonblocking();
        gpu_res || cpu_res
    }

    pub fn is_gpu_resident(&self) -> bool {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let Some(gpu) = guard.gpu_mut() else {
            return false;
        };
        !gpu.loaded
            .as_backend_mut()
            .as_warm_ram_standby()
            .is_some_and(|s| s.is_demoted())
    }

    pub fn handle_prepare_for_sleep(&self, going_to_sleep: bool) {
        if going_to_sleep {
            self.daemon.sleep_gate.set_sleeping(true);
            self._daemon_hook.on_prepare_for_sleep(true);
        } else {
            self._daemon_hook.on_prepare_for_sleep(false);
            self.daemon.sleep_gate.set_sleeping(false);
        }
    }

    pub fn idle_release(&self) -> IdleReleaseResult {
        let active = self.gate.active_requests.load(Ordering::Acquire);
        if active > 0 {
            let used_mib = self.telemetry().vram_used_mib;
            return IdleReleaseResult {
                released: false,
                already_released: false,
                active_requests: active,
                vram_used_mib: used_mib,
            };
        }
        let _lease = self.gate.acquire(RequestPriority::Interactive);
        let active_now = self.gate.active_requests.load(Ordering::Acquire);
        if active_now > 0 {
            let used_mib = self.telemetry().vram_used_mib;
            return IdleReleaseResult {
                released: false,
                already_released: false,
                active_requests: active_now,
                vram_used_mib: used_mib,
            };
        }
        let released = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if guard.active.is_none() {
                drop(guard);
                self.daemon.shared_uring.clear_file_cache();
                let _ = self.daemon.release_device_if_idle();
                return IdleReleaseResult {
                    released: false,
                    already_released: true,
                    active_requests: 0,
                    vram_used_mib: 0,
                };
            }
            guard.release_model_context()
        };
        if released {
            self.daemon.shared_uring.clear_file_cache();
            let _ = self.daemon.release_device_if_idle();
            log_info(
                "elastic",
                "idle-release completed: model context and host weight mappings released",
            );
        }
        IdleReleaseResult {
            released,
            already_released: !released,
            active_requests: 0,
            vram_used_mib: 0,
        }
    }

    fn touch_activity(&self) {
        let now_ms = self.epoch.elapsed().as_millis() as u64;
        self.last_activity_ms.store(now_ms, Ordering::Release);
    }

    pub fn config(&self) -> &ModelConfig {
        &self.model_config
    }

    pub fn caps(&self) -> &HardwareCaps {
        &self.caps
    }

    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    pub fn device_cc(&self) -> &str {
        &self.device_cc
    }

    pub fn is_mistral5(&self) -> bool {
        self.is_mistral5
    }

    pub fn is_muse_glimmer(&self) -> bool {
        self.is_muse_glimmer
    }

    pub fn is_qwen4(&self) -> bool {
        self.is_qwen4
    }

    pub fn is_hybrid_moe(&self) -> bool {
        self.is_hybrid_moe
    }

    pub fn is_deepseek_v4(&self) -> bool {
        self.is_deepseek_v4
    }

    pub fn kv_allocated_pages(&self) -> usize {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        match guard.loaded_ref() {
            Some(LoadedModel::DenseGqa(dg)) => {
                let page_tokens = dg
                    .model
                    .topology()
                    .kv_slots
                    .first()
                    .map_or(1, |s| s.page_tokens.max(1));
                let nl = dg.model.config().num_layers;
                (0..dg.slots.seq_trackers.len())
                    .map(|s| dg.model.seq_len(s).div_ceil(page_tokens) * nl)
                    .sum()
            }
            _ => 0,
        }
    }

    pub fn prefix_cache_len(&self) -> usize {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        match guard.loaded_ref() {
            Some(LoadedModel::CpuDenseGqa(cpu)) => {
                cpu.slots.seq_trackers.iter().map(|t| t.tokens.len()).sum()
            }
            Some(LoadedModel::DenseGqa(dg)) => {
                let page_tokens = dg
                    .model
                    .topology()
                    .kv_slots
                    .first()
                    .map_or(1, |s| s.page_tokens.max(1));
                dg.slots
                    .seq_trackers
                    .iter()
                    .map(|t| t.tokens.len() / page_tokens)
                    .sum()
            }
            Some(LoadedModel::Mistral5(m5)) => {
                m5.slots
                    .v3_store
                    .as_ref()
                    .map_or(0, V3PagedPrefixStore::unique_ckpt_count)
                    + m5.legacy_fc_states.len()
            }
            Some(LoadedModel::MuseGlimmer(mg)) => {
                let live = mg
                    .slots
                    .seq_trackers
                    .iter()
                    .filter(|t| !t.tokens.is_empty())
                    .count();
                mg.slots
                    .v3_store
                    .as_ref()
                    .map_or(0, V3PagedPrefixStore::unique_ckpt_count)
                    .max(live)
            }
            Some(LoadedModel::Qwen4(q4)) => {
                let live = q4
                    .slots
                    .seq_trackers
                    .iter()
                    .filter(|t| !t.tokens.is_empty())
                    .count();
                q4.slots
                    .v3_store
                    .as_ref()
                    .map_or(0, V3PagedPrefixStore::unique_ckpt_count)
                    .max(live)
            }
            Some(LoadedModel::HybridMoe(hm)) => {
                let live: usize = hm.slots.seq_trackers.iter().map(|t| t.tokens.len()).sum();
                hm.slots
                    .v3_store
                    .as_ref()
                    .map_or(0, V3PagedPrefixStore::unique_ckpt_count)
                    .max(live)
            }
            Some(LoadedModel::DeepSeekV4(ds)) => {
                let live: usize = ds.slots.seq_trackers.iter().map(|t| t.tokens.len()).sum();
                ds.slots
                    .v3_store
                    .as_ref()
                    .map_or(0, V3PagedPrefixStore::unique_ckpt_count)
                    .max(live)
            }
            None => 0,
        }
    }

    pub fn host_vmm_mapped_bytes(&self) -> usize {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        match guard.loaded_ref() {
            Some(LoadedModel::Mistral5(m5)) => m5.model.host_vmm_mapped_bytes(),
            Some(LoadedModel::HybridMoe(hm)) => hm.model.host_vmm_mapped_bytes(),
            Some(LoadedModel::DeepSeekV4(ds)) => ds.model.host_vmm_mapped_bytes(),
            _ => 0,
        }
    }

    pub fn host_vmm_total_bytes(&self) -> usize {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        match guard.loaded_ref() {
            Some(LoadedModel::Mistral5(m5)) => m5.model.host_vmm_total_bytes(),
            Some(LoadedModel::HybridMoe(hm)) => hm.model.host_vmm_total_bytes(),
            Some(LoadedModel::DeepSeekV4(ds)) => ds.model.host_vmm_total_bytes(),
            _ => 0,
        }
    }

    pub fn b2_batch_count(&self) -> u64 {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .loaded_ref()
            .map_or(0, |m| m.slot_state().b2_batches_executed)
    }

    pub fn set_profile_gpu_phases(&self, enabled: bool) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(LoadedModel::Mistral5(m5)) = guard.loaded_mut() {
            m5.model.set_profile_gpu_phases(enabled);
        }
    }

    pub fn set_profile_timestamps(&self, enabled: bool) -> bool {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .loaded_mut()
            .is_some_and(|l| l.as_backend_mut().set_profile_timestamps(enabled))
    }

    pub fn profile_timestamps_enabled(&self) -> bool {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .loaded_ref()
            .is_some_and(|l| l.as_backend().profile_timestamps_enabled())
    }

    pub fn model_load_bytes(&self) -> u64 {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        match guard.loaded_ref() {
            Some(LoadedModel::Mistral5(m5)) => m5.model.phase_profile().load_bytes,
            Some(LoadedModel::MuseGlimmer(mg)) => mg.model.phase_profile().load_bytes,
            Some(LoadedModel::Qwen4(q4)) => q4.model.phase_profile().load_bytes,
            Some(LoadedModel::DeepSeekV4(ds)) => {
                let p = ds.model.phase_profile();
                (p.dense_vram_bytes
                    + p.dspark_vram_bytes
                    + p.host_expert_bytes
                    + p.token_embd_host_bytes
                    + p.vision_host_bytes) as u64
            }
            Some(LoadedModel::HybridMoe(hm)) => hm.model.phase_profile().load_bytes,
            Some(LoadedModel::CpuDenseGqa(_)) | Some(LoadedModel::DenseGqa(_)) | None => 0,
        }
    }

    pub fn record_grammar_stats(&self, stats: GrammarStats) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.grammar_stats.unconstrained_steps = guard
            .grammar_stats
            .unconstrained_steps
            .saturating_add(stats.unconstrained_steps);
        guard.grammar_stats.constrained_steps = guard
            .grammar_stats
            .constrained_steps
            .saturating_add(stats.constrained_steps);
        guard.grammar_stats.activations = guard
            .grammar_stats
            .activations
            .saturating_add(stats.activations);
        guard.grammar_stats.rollbacks = guard
            .grammar_stats
            .rollbacks
            .saturating_add(stats.rollbacks);
        guard.grammar_stats.total_constrained_mask_ns = guard
            .grammar_stats
            .total_constrained_mask_ns
            .saturating_add(stats.total_constrained_mask_ns);
    }

    pub fn reset_bench_state(&self) {
        {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            guard.ngram_index = Ngram4Index::new(22, 1 << 20);
            guard.utility_gate = CascadeUtilityGate::default();
        }
        self.reset_profile();
    }

    pub fn reset_profile(&self) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.gpu_sampler_stats = GpuSamplerStats::default();
        guard.suffix_stats = SuffixLookupStats::default();
        guard.loop_breaker_stats = LoopBreakerStats::default();
        guard.grammar_stats = GrammarStats::default();
        if let Some(loaded) = guard.loaded_mut() {
            loaded.backend_and_slots_mut().1.mtp_stats = MtpBenchStats::default();
            loaded.as_backend_mut().reset_profile_detail();
        }
    }

    pub fn engine_profile_detail(&self) -> EngineProfileDetail {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let inner = &mut *guard;
        let is_demoted = inner
            .loaded_mut()
            .and_then(|l| l.as_backend_mut().as_warm_ram_standby())
            .is_some_and(|s| s.is_demoted());
        if !is_demoted && self.daemon.device().is_context_retained() {
            let _ = inner.bind_ctx();
        }
        let utility_acc = inner.utility_gate.ema_accepted;
        let utility_ratio = inner.utility_gate.ema_verify_cost_ratio;
        let (mem_clock_khz, mem_bus_width_bits, vram_roofline_gb_s) = inner
            .gpu_ref()
            .map(|g| {
                let info = &g.rt().info;
                (
                    info.mem_clock_khz,
                    info.mem_bus_width_bits,
                    info.vram_roofline_gb_s(),
                )
            })
            .unwrap_or((0, 0, 0.0));
        let (
            model_detail,
            deepseek_v4_detail,
            mut mtp,
            calib_next_rate,
            calib_mean_obs,
            profile_timestamps_enabled,
        ) = match inner.loaded_ref() {
            Some(loaded) => {
                let slots = loaded.slot_state();
                let (next_r, mean_obs) = slots.chance_calib.summary_stats();
                let mean_opt = (slots.chance_calib.observed_samples() > 0.0).then_some(mean_obs);
                let backend = loaded.as_backend();
                let m_det = backend.profile_detail();
                let ts_en = backend.profile_timestamps_enabled();
                let ds41_det = match loaded {
                    LoadedModel::DeepSeekV4(ds) => Some(ds.model.phase_profile()),
                    _ => None,
                };
                (
                    m_det,
                    ds41_det,
                    slots.mtp_stats.clone(),
                    next_r,
                    mean_opt,
                    ts_en,
                )
            }
            None => (None, None, MtpBenchStats::default(), 0.0, None, false),
        };
        mtp.utility_ema_accepted = utility_acc;
        mtp.utility_ema_cost_ratio = utility_ratio;
        let decode_wall_ns = model_detail.as_ref().map_or(0, |d| d.decode_wall_ns);
        EngineProfileDetail {
            model_detail,
            deepseek_v4_detail,
            mtp,
            calib_next_rate,
            calib_mean_obs,
            fast_paths: EngineFastPathStats {
                gpu_sampler: inner.gpu_sampler_stats,
                suffix_lookup: inner.suffix_stats,
                grammar: inner.grammar_stats,
                loop_breaker: inner.loop_breaker_stats,
            },
            mem_clock_khz,
            mem_bus_width_bits,
            vram_roofline_gb_s,
            arch_name: format!("{:?}", self.model_config.arch),
            kv_dtype: self.model_config.kv_dtype,
            ctx_size: inner.policy.ctx_size,
            spec_depth: inner.policy.spec_depth,
            use_mtp: inner.policy.use_mtp,
            profile_timestamps_enabled,
            decode_wall_ns,
        }
    }

    pub fn deepseek_v4_phase_profile(
        &self,
    ) -> Option<caldera_models::deepseek_v4::DeepSeekV4PhaseProfile> {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        match guard.loaded_ref() {
            Some(LoadedModel::DeepSeekV4(ds)) => Some(ds.model.phase_profile()),
            _ => None,
        }
    }

    pub fn mistral5_profile(&self) -> Option<Mistral5EngineProfile> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let inner = &mut *guard;
        let _ = inner.bind_ctx();
        let utility_acc = inner.utility_gate.ema_accepted;
        let utility_ratio = inner.utility_gate.ema_verify_cost_ratio;
        let gpu = inner.gpu_ref()?;
        let rt = gpu.rt();
        let LoadedModel::Mistral5(ref m5) = gpu.loaded else {
            return None;
        };
        let mut mtp = m5.slots.mtp_stats.clone();
        mtp.utility_ema_accepted = utility_acc;
        mtp.utility_ema_cost_ratio = utility_ratio;
        let bt = m5.model.bell_timing_stats().unwrap_or_default();
        Some(Mistral5EngineProfile {
            phase: m5.model.phase_profile(),
            mtp,
            bell_dispatches: bt.dispatches,
            bell_tasks: bt.executed_cpu_tasks,
            bell_bytes: bt.total_bytes_processed,
            bell_busy_ns: bt.total_busy_ns,
            bell_acquire_ns: bt.acquire_ns,
            bell_phase1_ns: bt.phase1_ns,
            bell_pack_ns: bt.pack_ns,
            bell_phase2_ns: bt.phase2_ns,
            expert_cache: m5.model.expert_cache_telemetry(),
            end_mem: capture_mem_audit("end_bench", Some(rt)),
        })
    }

    pub fn poll_ram_budget(&self) -> Result<RamAction, EngineError> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.poll_ram_budget()
    }

    pub fn ram_watch_error_count(&self) -> u64 {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.ram_watch_errors.load(Ordering::Acquire)
    }

    pub fn set_paired_burst_stop_tokens(&self, tokens: Vec<u32>) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.paired_burst_stop_tokens = tokens;
    }

    pub fn park_s_state_now(&self, seq_slot: usize) -> Result<usize, EngineError> {
        self.daemon.sleep_gate.wait_while_sleeping();
        let _quantum = self.daemon.gpu_scheduler.acquire_quantum(
            SchedulerClass::Interactive {
                model_id: self.model_config.model_id.clone(),
            },
            None,
        )?;
        let _lease = self.gate.acquire(RequestPriority::Interactive);
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let Some(gpu) = guard.gpu_mut() else {
            return Ok(0);
        };
        gpu.bind_ctx()?;
        let extra_legacy = match gpu.loaded {
            LoadedModel::Mistral5(ref m5) => m5.legacy_fc_states.len(),
            _ => 0,
        };
        let (backend, slots) = gpu.loaded.backend_and_slots_mut();
        let Some(store) = slots.v3_store.as_ref() else {
            return Ok(extra_legacy);
        };
        let Some(tracker) = slots.seq_trackers.get_mut(seq_slot) else {
            return Err(EngineError::Invalid(format!(
                "seq_slot {seq_slot} out of bounds {}",
                slots.seq_trackers.len()
            )));
        };
        let _ = park_backend_slot_v3(backend, tracker, store, seq_slot, true)?;
        store.flush();
        Ok(store.disk_ckpt_count() + extra_legacy)
    }

    pub fn restore_parked_prefix_bundle(
        &self,
        bundle_path: &Path,
        hash: BlockHash,
        token_count: usize,
    ) -> Result<(usize, usize), EngineError> {
        self.daemon.sleep_gate.wait_while_sleeping();
        let _quantum = self.daemon.gpu_scheduler.acquire_quantum(
            SchedulerClass::Interactive {
                model_id: self.model_config.model_id.clone(),
            },
            None,
        )?;
        let _lease = self.gate.acquire(RequestPriority::Interactive);
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let inner = &mut *guard;
        inner.ensure_loaded()?;
        inner.bind_ctx()?;
        let is_ckpt_file = bundle_path.extension().and_then(|e| e.to_str()) == Some("ckpt");

        let Some(loaded) = inner.loaded_mut() else {
            return Ok((0, 0));
        };
        if let LoadedModel::Mistral5(m5) = loaded {
            if let Some(store) = m5.slots.v3_store.as_ref()
                && (is_ckpt_file || store.has_ckpt_available(&hash))
            {
                store.flush();
                let hit =
                    self.resolve_v3_hit_from_store_or_path(store, bundle_path, hash, token_count)?;
                if restore_prefix_v3(&mut m5.model, store, 0, &SeqSlotTracker::default(), &hit)
                    .is_none()
                {
                    return Err(EngineError::Kv(caldera_kv::KvError::MissingPrefixNode));
                }
                m5.slots.seq_trackers[0] = SeqSlotTracker::default();
                let kv_bytes = hit.page_hashes.len() * m5.model.sdsa_page_bundle_bytes();
                return Ok((kv_bytes, MISTRAL5_GDP_CHECKPOINT_BYTES));
            }
            let (kv_bytes, gdp_bytes) =
                m5.model
                    .restore_seq_prefix_bundle(0, bundle_path, hash, token_count)?;
            m5.slots.seq_trackers[0] = SeqSlotTracker::default();
            return Ok((kv_bytes, gdp_bytes));
        }

        let kv_per_tok = match loaded {
            LoadedModel::DenseGqa(dg) => dg.model.estimated_kv_bytes_per_token(),
            LoadedModel::MuseGlimmer(mg) => mg.model.estimated_kv_bytes_per_token(),
            LoadedModel::Qwen4(q4) => q4.model.estimated_kv_bytes_per_token(),
            LoadedModel::HybridMoe(hm) => hm.model.estimated_kv_bytes_per_token(),
            LoadedModel::DeepSeekV4(ds) => ds.model.estimated_kv_bytes_per_token(),
            LoadedModel::CpuDenseGqa(_) | LoadedModel::Mistral5(_) => 0,
        };
        let (backend, slots) = loaded.backend_and_slots_mut();
        let Some(store) = slots.v3_store.as_ref() else {
            return Ok((0, 0));
        };
        store.flush();
        let hit = self.resolve_v3_hit_from_store_or_path(store, bundle_path, hash, token_count)?;
        let parkable = backend
            .as_prefix_parkable()
            .ok_or(EngineError::Kv(caldera_kv::KvError::MissingPrefixNode))?;
        let restored = restore_prefix_v3(parkable, store, 0, &SeqSlotTracker::default(), &hit)
            .ok_or(EngineError::Kv(caldera_kv::KvError::MissingPrefixNode))?;
        if let Some(tr) = slots.seq_trackers.first_mut() {
            *tr = SeqSlotTracker::default();
        }
        Ok((restored * kv_per_tok, 1))
    }

    fn resolve_v3_hit_from_store_or_path(
        &self,
        store: &V3PagedPrefixStore,
        bundle_path: &Path,
        hash: BlockHash,
        _fallback_token_count: usize,
    ) -> Result<ParkedV3Hit, EngineError> {
        if let Some(hit) = store.lookup_hit_by_tip(&hash) {
            return Ok(hit);
        }
        if let Ok(raw) = std::fs::read(bundle_path)
            && let Some((hdr, _)) = decode_v3_ckpt_bytes(
                &raw,
                Some(store.schema_hash()),
                None,
                Some(store.page_tokens()),
            )
        {
            return Ok(ParkedV3Hit {
                tip_hash: hash,
                token_count: hdr.token_count,
                page_hashes: hdr.page_hashes,
            });
        }
        Err(EngineError::Kv(caldera_kv::KvError::MissingPrefixNode))
    }

    pub fn restore_parked_s_state(
        &self,
        bundle_path: &Path,
        hash: BlockHash,
    ) -> Result<usize, EngineError> {
        let is_ckpt = bundle_path.extension().and_then(|e| e.to_str()) == Some("ckpt");
        if is_ckpt {
            let (_, rs_bytes) = self.restore_parked_prefix_bundle(bundle_path, hash, 0)?;
            return Ok(rs_bytes);
        }
        {
            let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(loaded) = guard.loaded_ref()
                && loaded
                    .v3_store()
                    .is_some_and(|s| s.has_ckpt_available(&hash))
            {
                drop(guard);
                let (_, rs_bytes) = self.restore_parked_prefix_bundle(bundle_path, hash, 0)?;
                return Ok(rs_bytes);
            }
        }

        self.daemon.sleep_gate.wait_while_sleeping();
        let _quantum = self.daemon.gpu_scheduler.acquire_quantum(
            SchedulerClass::Interactive {
                model_id: self.model_config.model_id.clone(),
            },
            None,
        )?;
        let _lease = self.gate.acquire(RequestPriority::Interactive);
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let inner = &mut *guard;
        inner.ensure_loaded()?;
        inner.bind_ctx()?;
        let mut ring = DirectUringReader::new(32, 8 << 20)?;
        let reader = PrefixParkReader::open(bundle_path, &mut ring)?;
        let rec = reader
            .find_record(&hash.0)
            .copied()
            .ok_or(EngineError::Kv(caldera_kv::KvError::MissingPrefixNode))?;
        let token_count = rec.token_count as usize;
        drop(reader);
        drop(ring);
        if let Some(LoadedModel::Mistral5(m5)) = inner.loaded_mut() {
            let (_kv_bytes, gdp_bytes) =
                m5.model
                    .restore_seq_prefix_bundle(0, bundle_path, hash, token_count)?;
            m5.slots.seq_trackers[0] = SeqSlotTracker::default();
            return Ok(gdp_bytes);
        }
        Ok(0)
    }

    pub fn lookup_parked_s_state(
        &self,
        prefix_tokens: &[u32],
    ) -> Option<(PathBuf, BlockHash, usize)> {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let loaded = guard.loaded_ref()?;
        if let Some(store) = loaded.v3_store() {
            let pt = store.page_tokens();
            if prefix_tokens.len() >= pt {
                let aligned_len = (prefix_tokens.len() / pt) * pt;
                let page_hashes = BlockHash::compute_page_chain(
                    &prefix_tokens[..aligned_len],
                    pt,
                    &[],
                    store.model_id(),
                    &guard.adapter_hash,
                    &guard.abl4_hash,
                );
                for p in (1..=page_hashes.len()).rev() {
                    let tip = page_hashes[p - 1];
                    if store.has_ckpt_available(&tip) {
                        let path = store.ckpt_path_for_tip(&tip).unwrap_or_default();
                        return Some((path, tip, p * pt));
                    }
                }
            }
        }
        if let LoadedModel::Mistral5(m5) = loaded
            && prefix_tokens.len() >= MISTRAL5_SDSA_TOKENS_PER_PAGE
        {
            let aligned_len = (prefix_tokens.len() / MISTRAL5_SDSA_TOKENS_PER_PAGE)
                * MISTRAL5_SDSA_TOKENS_PER_PAGE;
            let hash = BlockHash::compute(
                BlockHash::ROOT,
                &prefix_tokens[..aligned_len],
                m5.model.config().model_id.as_str(),
                &guard.adapter_hash,
                &guard.abl4_hash,
            );
            return m5.legacy_fc_states.get(&hash).and_then(|e| {
                e.bundle_path
                    .exists()
                    .then(|| (e.bundle_path.clone(), e.hash, e.token_count))
            });
        }
        None
    }

    pub fn swap_abl4(&self, path: Option<&Path>, scale: f32) -> Result<Abl4State, EngineError> {
        self.touch_activity();
        self.daemon.sleep_gate.wait_while_sleeping();
        let _lease = self.gate.acquire(RequestPriority::Interactive);
        let busy_slots = self.batch_coord.slot_busy_flags();
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let inner = &mut *guard;
        inner.ensure_loaded()?;
        if matches!(inner.active, Some(ActiveModelContext::Cpu(_))) {
            return Err(EngineError::Invalid(
                "ABL4 hot-swap is not supported on CPU backend".to_string(),
            ));
        }
        inner.bind_ctx()?;
        let gpu = inner.gpu_mut().unwrap();
        let rt = Arc::clone(&gpu.rt);

        match path {
            Some(p) => {
                let abl = load_abliteration_adapter(p, None)?.abl4;
                match gpu.loaded {
                    LoadedModel::CpuDenseGqa(_) => {
                        return Err(EngineError::Invalid(
                            "ABL4 hot-swap is not supported on CPU backend".to_string(),
                        ));
                    }
                    LoadedModel::DenseGqa(ref mut dg) => dg.model.load_abl4(&rt, &abl, scale)?,
                    LoadedModel::Mistral5(ref mut m5) => m5.model.swap_abl4(Some(&abl), scale)?,
                    LoadedModel::MuseGlimmer(ref mut mg) => {
                        mg.model.swap_abl4(Some(&abl), scale)?
                    }
                    LoadedModel::Qwen4(ref mut q4) => {
                        let _ = q4.model.swap_abl4(Some(&abl), scale)?;
                    }
                    LoadedModel::HybridMoe(_) => {
                        return Err(EngineError::Invalid(
                            "ABL4 hot-swap is not supported on HybridMoe GGUF backend".to_string(),
                        ));
                    }
                    LoadedModel::DeepSeekV4(_) => {
                        return Err(EngineError::Invalid(
                            "ABL4 hot-swap is not supported on DeepSeek-V4 backend".to_string(),
                        ));
                    }
                }
                inner.abl4_state = Abl4State {
                    path: Some(p.display().to_string()),
                    scale,
                };
                inner.abl4_hash = hash_adapter_key(p, scale);
            }
            None => {
                match gpu.loaded {
                    LoadedModel::CpuDenseGqa(_)
                    | LoadedModel::HybridMoe(_)
                    | LoadedModel::DeepSeekV4(_) => {}
                    LoadedModel::DenseGqa(ref mut dg) => dg.model.clear_abl4(&rt),
                    LoadedModel::Mistral5(ref mut m5) => m5.model.swap_abl4(None, scale)?,
                    LoadedModel::MuseGlimmer(ref mut mg) => mg.model.swap_abl4(None, scale)?,
                    LoadedModel::Qwen4(ref mut q4) => {
                        let _ = q4.model.swap_abl4(None, scale)?;
                    }
                }
                inner.abl4_state = Abl4State { path: None, scale };
                inner.abl4_hash = [0u8; 32];
            }
        }
        if let Some(LoadedModel::DenseGqa(dg)) = inner.loaded_mut() {
            for s in 0..dg.slots.seq_trackers.len() {
                if !busy_slots.get(s).copied().unwrap_or(false) {
                    let _ = dg.model.reset_seq(s);
                    dg.slots.seq_trackers[s] = SeqSlotTracker::default();
                }
            }
        }
        inner.startup_info.abl4 = inner.abl4_state.path.clone();
        log_info(
            "adapter",
            &format!(
                "abl4 swap path={} scale={:.3}",
                inner.abl4_state.path.as_deref().unwrap_or("none"),
                scale
            ),
        );
        Ok(inner.abl4_state.clone())
    }

    pub fn swap_lora(&self, path: Option<&Path>, scale: f32) -> Result<LoraState, EngineError> {
        self.touch_activity();
        self.daemon.sleep_gate.wait_while_sleeping();
        let _lease = self.gate.acquire(RequestPriority::Interactive);
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let inner = &mut *guard;
        inner.ensure_loaded()?;
        inner.bind_ctx()?;

        match path {
            Some(p) => {
                match inner.loaded_mut() {
                    Some(LoadedModel::Mistral5(m5)) => {
                        let lora = DenseLoraFile::open(p)?;
                        m5.model.swap_lora(Some(&lora), scale)?;
                    }
                    Some(LoadedModel::DeepSeekV4(ds)) => {
                        ds.model.swap_lora(Some(p), scale)?;
                    }
                    Some(_) => {
                        return Err(EngineError::Invalid(
                            "dense LoRA hot-swap requires Mistral5 or DeepSeek-V4 model"
                                .to_string(),
                        ));
                    }
                    None => {
                        return Err(EngineError::Invalid("gpu context is released".to_string()));
                    }
                }
                inner.lora_state = LoraState {
                    path: Some(p.display().to_string()),
                    scale,
                };
                inner.adapter_hash =
                    combine_adapter_hashes(inner.trunk_hash, hash_adapter_key(p, scale));
            }
            None => {
                match inner.loaded_mut() {
                    Some(LoadedModel::Mistral5(m5)) => m5.model.swap_lora(None, scale)?,
                    Some(LoadedModel::DeepSeekV4(ds)) => ds.model.swap_lora(None, scale)?,
                    _ => {}
                }
                inner.lora_state = LoraState { path: None, scale };
                inner.adapter_hash = inner.trunk_hash;
            }
        }
        inner.startup_info.lora = inner.lora_state.path.clone();
        log_info(
            "adapter",
            &format!(
                "lora swap path={} scale={:.3}",
                inner.lora_state.path.as_deref().unwrap_or("none"),
                scale
            ),
        );
        Ok(inner.lora_state.clone())
    }

    pub fn set_debug_taps(&self, settings: DebugTapSettings) -> DebugTapSettings {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.debug_taps = settings.clone();
        settings
    }

    pub fn get_debug_taps(&self) -> DebugTapSettings {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .debug_taps
            .clone()
    }

    fn telemetry_from_inner(&self, inner: &mut EngineInner) -> EngineTelemetry {
        let last_ram_event = self.daemon.host_memory_broker.snapshot().last_event;
        let (host_vmm_mapped_mib, host_vmm_total_mib, bell_stats, model_fb_reads, model_fb_ns) =
            match inner.loaded_ref() {
                Some(LoadedModel::Mistral5(m5)) => (
                    (m5.model.host_vmm_mapped_bytes() as u64) / (1 << 20),
                    (m5.model.host_vmm_total_bytes() as u64) / (1 << 20),
                    m5.model
                        .bell_stats()
                        .unwrap_or_else(|| self.daemon.shared_bell.stats()),
                    0,
                    0,
                ),
                Some(LoadedModel::HybridMoe(hm)) => (
                    (hm.model.host_vmm_mapped_bytes() as u64) / (1 << 20),
                    (hm.model.host_vmm_total_bytes() as u64) / (1 << 20),
                    hm.model
                        .bell_stats()
                        .unwrap_or_else(|| self.daemon.shared_bell.stats()),
                    0,
                    0,
                ),
                Some(LoadedModel::DeepSeekV4(ds)) => {
                    let (fb_reads, fb_ns) = ds.model.disk_fallback_stats();
                    (
                        (ds.model.host_vmm_mapped_bytes() as u64) / (1 << 20),
                        (ds.model.host_vmm_total_bytes() as u64) / (1 << 20),
                        self.daemon.shared_bell.stats(),
                        fb_reads,
                        fb_ns,
                    )
                }
                _ => (0, 0, self.daemon.shared_bell.stats(), 0, 0),
            };
        let disk_fallback_reads = bell_stats.disk_fallbacks.max(model_fb_reads);
        let disk_fallback_ms = (bell_stats.disk_fallback_ns.max(model_fb_ns) as f64) / 1e6;
        if let Some(ActiveModelContext::Cpu(LoadedModel::CpuDenseGqa(ref cpu))) = inner.active {
            return EngineTelemetry {
                active_model: cpu.model.config().model_id.clone(),
                device: self.device_name.clone(),
                cc: self.device_cc.clone(),
                vram_used_mib: 0,
                vram_free_mib: 0,
                vram_peak_mib: 0,
                ram_pool_mib: (cpu.model.host_ram_used_bytes() as u64) / (1 << 20),
                host_vmm_mapped_mib,
                host_vmm_total_mib,
                disk_fallback_reads,
                disk_fallback_ms,
                last_ram_event,
                expert_hit_pct: 100.0,
                active_requests: self.gate.active_requests.load(Ordering::Acquire),
                loop_breaker_events: inner.loop_breaker_events,
            };
        }
        let is_demoted = inner
            .loaded_mut()
            .and_then(|m| m.as_backend_mut().as_warm_ram_standby())
            .is_some_and(|s| s.is_demoted());
        if inner.gpu_ref().is_none() || is_demoted {
            let free_mib = self
                .daemon
                .latest_vram_snapshot()
                .map(|s| s.free_bytes / (1 << 20))
                .unwrap_or(0);
            return EngineTelemetry {
                active_model: self.model_config.model_id.clone(),
                device: self.device_name.clone(),
                cc: self.device_cc.clone(),
                vram_used_mib: 0,
                vram_free_mib: free_mib,
                vram_peak_mib: inner.vram_pressure.vram_peak_mib,
                ram_pool_mib: host_vmm_mapped_mib,
                host_vmm_mapped_mib,
                host_vmm_total_mib,
                disk_fallback_reads,
                disk_fallback_ms,
                last_ram_event,
                expert_hit_pct: 100.0,
                active_requests: self.gate.active_requests.load(Ordering::Acquire),
                loop_breaker_events: inner.loop_breaker_events,
            };
        }
        let _ = inner.bind_ctx();
        inner.update_vram_peak();
        let (free, total) = inner
            .rt()
            .ok()
            .and_then(|rt| rt.free_vram().ok())
            .unwrap_or((0, 0));
        let used_mib = total.saturating_sub(free) as u64 / (1 << 20);
        let free_mib = free as u64 / (1 << 20);
        let mem = read_mem_snapshot();
        let (active_model, ram_pool_mib, expert_hit_pct) = match inner.loaded_ref() {
            Some(LoadedModel::CpuDenseGqa(cpu)) => (
                cpu.model.config().model_id.clone(),
                (cpu.model.host_ram_used_bytes() as u64) / (1 << 20),
                100.0f32,
            ),
            Some(LoadedModel::DenseGqa(dg)) => (
                dg.model.config().model_id.clone(),
                inner
                    .ram_budget
                    .max_pool_cap_bytes(&mem, dg.model.estimated_cold_weights_bytes())
                    / (1 << 20),
                100.0f32,
            ),
            Some(LoadedModel::Mistral5(m5)) => {
                let stats = m5.model.expert_cache_telemetry();
                let hit_pct = if stats.total_lookups > 0 {
                    stats.hit_rate_pct as f32
                } else {
                    100.0
                };
                (
                    m5.model.config().model_id.clone(),
                    (m5.model.host_vmm_mapped_bytes() as u64) / (1 << 20),
                    hit_pct,
                )
            }
            Some(LoadedModel::MuseGlimmer(mg)) => (
                mg.model.config().model_id.clone(),
                (mg.model.pinned_embed_bytes() as u64) / (1 << 20),
                100.0f32,
            ),
            Some(LoadedModel::Qwen4(q4)) => (
                q4.model.config().model_id.clone(),
                (q4.model.host_pinned_bytes() as u64) / (1 << 20),
                100.0f32,
            ),
            Some(LoadedModel::HybridMoe(hm)) => (
                hm.model.config().model_id.clone(),
                (hm.model.host_ram_used_bytes() as u64) / (1 << 20),
                hm.model.expert_hit_pct(),
            ),
            Some(LoadedModel::DeepSeekV4(ds)) => (
                ds.model.config().model_id.clone(),
                (ds.model.host_ram_used_bytes() as u64) / (1 << 20),
                ds.model.expert_hit_pct(),
            ),
            None => (self.model_config.model_id.clone(), 0, 100.0),
        };
        EngineTelemetry {
            active_model,
            device: self.device_name.clone(),
            cc: self.device_cc.clone(),
            vram_used_mib: used_mib,
            vram_free_mib: free_mib,
            vram_peak_mib: inner.vram_pressure.vram_peak_mib,
            ram_pool_mib,
            host_vmm_mapped_mib,
            host_vmm_total_mib,
            disk_fallback_reads,
            disk_fallback_ms,
            last_ram_event,
            expert_hit_pct,
            active_requests: self.gate.active_requests.load(Ordering::Acquire),
            loop_breaker_events: inner.loop_breaker_events,
        }
    }

    fn capture_cached_ui_from_inner(
        &self,
        inner: &mut EngineInner,
    ) -> (EngineUiSnapshot, usize, usize, bool, bool, bool) {
        let telemetry = self.telemetry_from_inner(inner);
        let mem = read_mem_snapshot();
        let (slot_owners, in_decode) = self.batch_coord.snapshot_flags();
        let startup_info = inner.startup_info.clone();
        let ctx_size = inner.policy.ctx_size;
        let kv_dtype = startup_info.kv_dtype;
        let slots = inner
            .loaded_ref()
            .map(|m| {
                m.slot_state()
                    .seq_trackers
                    .iter()
                    .enumerate()
                    .map(|(id, tr)| EngineSlotSnapshot {
                        id,
                        busy: slot_owners.get(id).is_some_and(Option::is_some),
                        in_decode: in_decode.get(id).copied().unwrap_or(false),
                        tokens: tr.tokens.len(),
                        ctx_size,
                    })
                    .collect()
            })
            .unwrap_or_default();
        let is_cpu_resident = matches!(inner.active, Some(ActiveModelContext::Cpu(_)));
        let is_demoted = inner
            .loaded_mut()
            .and_then(|m| m.as_backend_mut().as_warm_ram_standby())
            .is_some_and(|s| s.is_demoted());
        let is_gpu_resident = inner.gpu_ref().is_some() && !is_demoted;
        let vram_used_bytes = inner
            .loaded_ref()
            .map_or(0, |m| m.as_backend().vram_used_bytes());
        let host_ram_used_bytes = inner.loaded_ref().map_or(0, |m| {
            let model_ram = m.as_backend().host_ram_used_bytes();
            let prefix_ram = m
                .v3_store()
                .map_or(0, V3PagedPrefixStore::current_ram_bytes);
            model_ram.saturating_add(prefix_ram)
        });
        let snapshot = EngineUiSnapshot {
            telemetry,
            vram_total_mib: startup_info.vram_total_mib,
            vram_weights_mib: if is_gpu_resident {
                startup_info.vram_weights_mib
            } else {
                0
            },
            vram_experts_mib: if is_gpu_resident {
                startup_info.vram_experts_mib
            } else {
                0
            },
            vram_kv_mib: if is_gpu_resident {
                startup_info.vram_kv_mib
            } else {
                0
            },
            ram_total_mib: mem.mem_total_bytes / (1 << 20),
            ram_available_mib: mem.effective_available_bytes() / (1 << 20),
            cgroup_limit_mib: mem.cgroup_memory_max.map(|v| v / (1 << 20)),
            zfs_arc_mib: mem.zfs_arc_size_bytes.map(|v| v / (1 << 20)),
            ctx_size,
            kv_dtype,
            slots,
        };
        let ds41_fb = match inner.loaded_ref() {
            Some(LoadedModel::DeepSeekV4(ds)) => Some(ds.model.disk_fallback_handle()),
            _ => None,
        };
        if let Ok(mut cached) = self.cached_ui.lock() {
            cached.snapshot = snapshot.clone();
            cached.startup_info = startup_info;
            cached.vram_used_bytes = vram_used_bytes;
            cached.host_ram_used_bytes = host_ram_used_bytes;
            cached.is_demoted = is_demoted;
            cached.is_gpu_resident = is_gpu_resident;
            cached.is_cpu_resident = is_cpu_resident;
            cached.ds41_disk_fallback = ds41_fb;
        }
        (
            snapshot,
            vram_used_bytes,
            host_ram_used_bytes,
            is_demoted,
            is_gpu_resident,
            is_cpu_resident,
        )
    }

    fn overlay_live_nonblocking(
        &self,
        snap: &mut EngineUiSnapshot,
        ds41_fb: Option<&Arc<caldera_models::deepseek_v4::loader::Exl3DiskFallback>>,
    ) {
        let mem = read_mem_snapshot();
        let (slot_owners, in_decode) = self.batch_coord.snapshot_flags();
        snap.ram_total_mib = mem.mem_total_bytes / (1 << 20);
        snap.ram_available_mib = mem.effective_available_bytes() / (1 << 20);
        snap.cgroup_limit_mib = mem.cgroup_memory_max.map(|v| v / (1 << 20));
        snap.zfs_arc_mib = mem.zfs_arc_size_bytes.map(|v| v / (1 << 20));
        snap.telemetry.active_requests = self.gate.active_requests.load(Ordering::Acquire);
        snap.telemetry.last_ram_event = self.daemon.host_memory_broker.snapshot().last_event;
        if let Some(vs) = self.daemon.latest_vram_snapshot() {
            snap.telemetry.vram_used_mib = vs.used_bytes / (1 << 20);
            snap.telemetry.vram_free_mib = vs.free_bytes / (1 << 20);
            if vs.total_bytes > 0 {
                snap.vram_total_mib = vs.total_bytes / (1 << 20);
            }
        }
        let bell_stats = self.daemon.shared_bell.stats();
        let (model_fb_reads, model_fb_ns) = ds41_fb.map_or((0, 0), |fb| fb.stats());
        let live_reads = bell_stats.disk_fallbacks.max(model_fb_reads);
        let live_ms = (bell_stats.disk_fallback_ns.max(model_fb_ns) as f64) / 1e6;
        if live_reads >= snap.telemetry.disk_fallback_reads {
            snap.telemetry.disk_fallback_reads = live_reads;
            snap.telemetry.disk_fallback_ms = live_ms.max(snap.telemetry.disk_fallback_ms);
        }
        for s in &mut snap.slots {
            s.busy = slot_owners.get(s.id).is_some_and(Option::is_some);
            s.in_decode = in_decode.get(s.id).copied().unwrap_or(false);
        }
    }

    pub fn ui_model_metrics_nonblocking(
        &self,
    ) -> (EngineUiSnapshot, usize, usize, bool, bool, bool) {
        if let Ok(mut guard) = self.inner.try_lock() {
            return self.capture_cached_ui_from_inner(&mut guard);
        }
        let cached = self.cached_ui.lock().unwrap_or_else(|e| e.into_inner());
        let mut snap = cached.snapshot.clone();
        let vram = cached.vram_used_bytes;
        let host_ram = cached.host_ram_used_bytes;
        let demoted = cached.is_demoted;
        let gpu_res = cached.is_gpu_resident;
        let cpu_res = cached.is_cpu_resident;
        let ds41_fb = cached.ds41_disk_fallback.clone();
        drop(cached);
        self.overlay_live_nonblocking(&mut snap, ds41_fb.as_ref());
        (snap, vram, host_ram, demoted, gpu_res, cpu_res)
    }

    pub fn telemetry(&self) -> EngineTelemetry {
        self.ui_model_metrics_nonblocking().0.telemetry
    }

    pub fn ui_snapshot(&self) -> EngineUiSnapshot {
        self.ui_model_metrics_nonblocking().0
    }

    pub fn run_aux_coordinated<T, F>(&self, f: F) -> Result<T, EngineError>
    where
        F: FnOnce(
            Option<(
                &mut TwoSidedSuperblockArena,
                &mut ExpertCacheBank,
                usize,
                &[u32],
            )>,
        ) -> Result<T, ModelError>,
    {
        self.daemon.sleep_gate.wait_while_sleeping();
        let _quantum = self
            .daemon
            .gpu_scheduler
            .acquire_quantum(SchedulerClass::Aux, None)?;
        let _lease = self.gate.acquire(RequestPriority::Interactive);
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let inner = &mut *guard;
        if let Some(gpu) = inner.gpu_mut() {
            let _ = gpu.bind_ctx();
            gpu.sync_all_streams();
            if let LoadedModel::Mistral5(ref mut m5) = gpu.loaded
                && !m5.model.is_demoted()
            {
                let res =
                    m5.model
                        .run_with_borrowed_arena(|arena, cache, max_shrink, weights| {
                            f(Some((arena, cache, max_shrink, weights)))
                        })?;
                return Ok(res);
            }
        }
        Ok(f(None)?)
    }

    pub fn run_aux_with_broker<T, F>(
        &self,
        cancel: Option<&AtomicBool>,
        f: F,
    ) -> Result<T, EngineError>
    where
        F: FnOnce(&VramBroker) -> Result<T, ModelError>,
    {
        self.daemon.run_aux_with_broker(cancel, f)
    }

    pub fn capture_prefill_trace(
        &self,
        prompt_tokens: &[u32],
    ) -> Result<CapturedTrace, EngineError> {
        let res = self.run_generation(
            prompt_tokens,
            0,
            SamplingParams::greedy(),
            RequestPriority::Interactive,
            true,
            |_| Ok(()),
            |_| Ok(false),
        )?;
        res.trace
            .ok_or_else(|| EngineError::Invalid("failed to capture prefill trace".to_string()))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_generation_unmasked<F>(
        &self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        sampling: SamplingParams,
        priority: RequestPriority,
        capture_trace: bool,
        on_token: F,
    ) -> Result<RunResult, EngineError>
    where
        F: FnMut(StepTokenInfo) -> Result<bool, EngineError>,
    {
        self.run_generation_lazy_mask(
            prompt_tokens,
            max_new_tokens,
            sampling,
            priority,
            capture_trace,
            &[],
            true,
            || false,
            |_| Ok(()),
            on_token,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_generation<M, F>(
        &self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        sampling: SamplingParams,
        priority: RequestPriority,
        capture_trace: bool,
        mask_logits: M,
        on_token: F,
    ) -> Result<RunResult, EngineError>
    where
        M: FnMut(&mut [f32]) -> Result<(), EngineError>,
        F: FnMut(StepTokenInfo) -> Result<bool, EngineError>,
    {
        self.run_generation_lazy_mask(
            prompt_tokens,
            max_new_tokens,
            sampling,
            priority,
            capture_trace,
            &[],
            false,
            || true,
            mask_logits,
            on_token,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_generation_lazy_mask<A, M, F>(
        &self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        sampling: SamplingParams,
        priority: RequestPriority,
        capture_trace: bool,
        persistent_banned_tokens: &[u32],
        allow_paired_spec: bool,
        is_mask_active: A,
        mask_logits: M,
        on_token: F,
    ) -> Result<RunResult, EngineError>
    where
        A: FnMut() -> bool,
        M: FnMut(&mut [f32]) -> Result<(), EngineError>,
        F: FnMut(StepTokenInfo) -> Result<bool, EngineError>,
    {
        self.run_generation_lazy_mask_with_images(
            prompt_tokens,
            &[],
            max_new_tokens,
            sampling,
            priority,
            capture_trace,
            persistent_banned_tokens,
            allow_paired_spec,
            is_mask_active,
            mask_logits,
            on_token,
        )
    }

    pub fn has_vision(&self) -> bool {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .loaded_mut()
            .and_then(|m| m.as_backend_mut().as_vision())
            .is_some()
    }

    pub fn vision_placeholder_token_id(&self) -> Option<u32> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .loaded_mut()
            .and_then(|m| m.as_backend_mut().as_vision())
            .map(|v| v.placeholder_token_id())
    }

    pub fn plan_media(&self, input: &MediaInput) -> Result<PlannedMedia, EngineError> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if guard.active.is_none() {
            guard.ensure_loaded()?;
        }
        let vis = guard
            .loaded_mut()
            .and_then(|m| m.as_backend_mut().as_vision())
            .ok_or_else(|| {
                EngineError::Invalid("active model does not have a vision encoder".to_string())
            })?;
        Ok(vis.plan_media(input)?)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_generation_lazy_mask_with_images<A, M, F>(
        &self,
        prompt_tokens: &[u32],
        images: &[ImageAttachment],
        max_new_tokens: usize,
        sampling: SamplingParams,
        priority: RequestPriority,
        capture_trace: bool,
        persistent_banned_tokens: &[u32],
        allow_paired_spec: bool,
        is_mask_active: A,
        mask_logits: M,
        mut on_token: F,
    ) -> Result<RunResult, EngineError>
    where
        A: FnMut() -> bool,
        M: FnMut(&mut [f32]) -> Result<(), EngineError>,
        F: FnMut(StepTokenInfo) -> Result<bool, EngineError>,
    {
        self.run_generation_controlled(
            prompt_tokens,
            images,
            max_new_tokens,
            sampling,
            priority,
            capture_trace,
            persistent_banned_tokens,
            allow_paired_spec,
            None,
            None,
            is_mask_active,
            mask_logits,
            |info| {
                if on_token(info)? {
                    Ok(TokenStepDecision::Continue)
                } else {
                    Ok(TokenStepDecision::Stop)
                }
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_generation_controlled<A, M, F>(
        &self,
        prompt_tokens: &[u32],
        images: &[ImageAttachment],
        max_new_tokens: usize,
        sampling: SamplingParams,
        priority: RequestPriority,
        capture_trace: bool,
        persistent_banned_tokens: &[u32],
        allow_paired_spec: bool,
        cancel: Option<Arc<AtomicBool>>,
        on_prefill_progress: Option<&mut dyn FnMut(u32, u32, f64)>,
        is_mask_active: A,
        mask_logits: M,
        on_token: F,
    ) -> Result<RunResult, EngineError>
    where
        A: FnMut() -> bool,
        M: FnMut(&mut [f32]) -> Result<(), EngineError>,
        F: FnMut(StepTokenInfo) -> Result<TokenStepDecision, EngineError>,
    {
        let mut provider = ClosureMaskProvider::new(is_mask_active, mask_logits);
        self.run_generation_constrained(
            prompt_tokens,
            images,
            max_new_tokens,
            sampling,
            priority,
            capture_trace,
            persistent_banned_tokens,
            allow_paired_spec,
            cancel,
            on_prefill_progress,
            None,
            &mut provider,
            on_token,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_generation_constrained<P, F>(
        &self,
        prompt_tokens: &[u32],
        images: &[ImageAttachment],
        max_new_tokens: usize,
        sampling: SamplingParams,
        priority: RequestPriority,
        capture_trace: bool,
        persistent_banned_tokens: &[u32],
        allow_paired_spec: bool,
        cancel: Option<Arc<AtomicBool>>,
        on_prefill_progress: Option<&mut dyn FnMut(u32, u32, f64)>,
        on_prefill_done: Option<&mut dyn FnMut(u32)>,
        constraint: &mut P,
        on_token: F,
    ) -> Result<RunResult, EngineError>
    where
        P: LogitConstraintProvider + ?Sized,
        F: FnMut(StepTokenInfo) -> Result<TokenStepDecision, EngineError>,
    {
        if prompt_tokens.is_empty() {
            return Err(EngineError::Invalid(
                "prompt_tokens must not be empty".to_string(),
            ));
        }
        if is_cancelled(cancel.as_ref()) {
            return Ok(RunResult {
                prompt_tokens: prompt_tokens.len(),
                cached_tokens: 0,
                generated_tokens: Vec::new(),
                trace: None,
                ttft_ns: 0,
                decode_ns: 0,
                hit_max_tokens: false,
                expert_hit_pct: 100.0,
                mtp_accepted: 0,
                mtp_drafts: 0,
                batch_size: 1,
            });
        }
        self.daemon.sleep_gate.wait_while_sleeping();
        self.touch_activity();
        self.gate.active_requests.fetch_add(1, Ordering::AcqRel);
        let _active_guard = ActiveRequestGuard(&self.gate.active_requests);
        if !self.model_resident.load(Ordering::Acquire) {
            let _lease = self.gate.acquire(priority);
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            guard.ensure_loaded()?;
        }

        macro_rules! run_with_host {
            ($host:expr) => {
                run_generation_generic_constrained(
                    &$host,
                    prompt_tokens,
                    images,
                    max_new_tokens,
                    sampling,
                    priority,
                    capture_trace,
                    persistent_banned_tokens,
                    allow_paired_spec,
                    cancel.as_ref(),
                    on_prefill_progress,
                    on_prefill_done,
                    constraint,
                    on_token,
                )
            };
        }

        let res = if self.is_cpu_only {
            run_with_host!(CpuDenseGqaHost(self))
        } else if self.is_deepseek_v4 {
            run_with_host!(DeepSeekV4Host(self))
        } else if self.is_hybrid_moe {
            run_with_host!(HybridMoeHost(self))
        } else if self.is_qwen4 {
            run_with_host!(Qwen4Host(self))
        } else if self.is_muse_glimmer {
            run_with_host!(MuseGlimmerHost(self))
        } else if self.is_mistral5 {
            run_with_host!(Mistral5Host(self))
        } else {
            run_with_host!(DenseGqaHost(self))
        };
        self.touch_activity();
        res
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::daemon::DaemonRuntimeConfig;
    use crate::engine::slots::{mix_image_hashes_into_adapter, mtp_k0_sync_target};
    use caldera_cuda::{VRAM_BROKER_SLAB_BYTES, VramBrokerConfig};
    use caldera_hal::HostMemoryBrokerConfig;
    use caldera_models::muse_glimmer::{
        make_synthetic_muse_glimmer, write_synthetic_muse_glimmer_basalt,
    };
    use caldera_models::{
        Qwen4Config, write_synthetic_qwen4_basalt, write_synthetic_qwen4exp_sharded_gguf,
    };
    use std::sync::atomic::AtomicUsize;
    use std::time::SystemTime;

    fn compute_tracker_block_hash(
        model_id: &str,
        tracker: &SeqSlotTracker,
        aligned_len: usize,
    ) -> BlockHash {
        let eff_adapter = mix_image_hashes_into_adapter(
            &tracker.adapter_hash,
            &tracker.image_hashes,
            aligned_len,
        );
        BlockHash::compute(
            BlockHash::ROOT,
            &tracker.tokens[..aligned_len],
            model_id,
            &eff_adapter,
            &tracker.abl4_hash,
        )
    }

    #[test]
    fn cascade_utility_gate_auto_drops_to_k0_and_ngram4_20mib() {
        let mut gate = CascadeUtilityGate::default();
        assert!(gate.should_draft());
        for _ in 0..32 {
            gate.record(1.0, 2.5, 1.0);
        }
        assert!(!gate.should_draft());
        let interval = gate.probe_interval();
        assert_eq!(interval, 16);
        for _ in 0..(interval - 1) {
            gate.record_k0_step();
            assert!(!gate.should_draft());
        }
        gate.record_k0_step();
        assert!(gate.should_draft());

        gate.record(1.0, 2.5, 1.0);
        assert!(!gate.should_draft());
        for _ in 0..(interval - 1) {
            gate.record_k0_step();
            assert!(!gate.should_draft());
        }
        gate.record_k0_step();
        assert!(gate.should_draft());
        gate.record(2.5, 2.0, 1.0);
        assert!(gate.should_draft());

        let mut idx = Ngram4Index::new(22, 1 << 20);
        for tok in [10u32, 20, 30, 40, 50, 60] {
            idx.push(tok);
        }
        let mut out = Vec::new();
        idx.draft(&[10, 20, 30, 40], 3, &mut out);
        assert_eq!(out, vec![50, 60]);
    }

    #[test]
    fn cascade_utility_gate_reset_and_no_false_shutoff_when_mtp_wins() {
        let mut gate = CascadeUtilityGate::default();
        for _ in 0..64 {
            gate.record(2.3, 26.0, 0.0);
            assert!(gate.should_draft());
        }
        assert!(!gate.has_real_decode1_baseline());

        for step in 0..64 {
            let acc = if step % 7 == 0 { 1.0 } else { 2.4 };
            gate.record(acc, 26.2, 13.5);
            assert!(
                gate.should_draft(),
                "false MTP shutoff at step {step}: ema_acc={} ema_ratio={}",
                gate.ema_accepted,
                gate.ema_verify_cost_ratio
            );
        }
        assert!(gate.has_real_decode1_baseline());

        let mut poisoned = CascadeUtilityGate::default();
        for _ in 0..20 {
            poisoned.record(1.0, 28.0, 13.0);
        }
        assert!(!poisoned.should_draft());
        poisoned.reset();
        assert!(poisoned.should_draft());
    }

    #[test]
    fn policy_defaults_and_batch_coordinator_slots() {
        let basalt_pol = PolicyConfig::default_for(PathBuf::from("synthetic/test.basalt"));
        assert_eq!(basalt_pol.kv_dtype, DType::Fp8E4m3);
        assert_eq!(
            basalt_pol.loop_breaker,
            caldera_codec::LoopBreakerMode::Nudge
        );
        assert_eq!(basalt_pol.spec_depth, 3);
        assert!(basalt_pol.use_mtp);
        assert!(basalt_pol.allow_bg_batch_2);

        let st_pol = PolicyConfig::default_for(PathBuf::from("synthetic/qwen.safetensors"));
        assert_eq!(st_pol.loop_breaker, caldera_codec::LoopBreakerMode::Observe);
        assert_eq!(st_pol.spec_depth, 0);
        assert!(!st_pol.use_mtp);

        let coord = BatchCoordinator::new();
        let s_int = coord.acquire_slot(RequestPriority::Interactive, true);
        assert_eq!(s_int.slot, 0);
        assert!(!coord.other_slot_busy(0));
        let s_bg = coord.acquire_slot(RequestPriority::Background, true);
        assert_eq!(s_bg.slot, 1);
        assert!(coord.other_slot_busy(0));
        assert!(coord.other_slot_busy(1));
        drop(s_bg);
        drop(s_int);
    }

    #[test]
    fn batch_coordinator_preempts_two_bg_slots_for_interactive() {
        let coord = Arc::new(BatchCoordinator::new());
        let bg1_ready = Arc::new(AtomicBool::new(false));
        let bg2_ready = Arc::new(AtomicBool::new(false));
        let int_acquired = Arc::new(AtomicBool::new(false));
        let bg1_yielded = Arc::new(AtomicBool::new(false));

        let c1 = Arc::clone(&coord);
        let r1 = Arc::clone(&bg1_ready);
        let y1 = Arc::clone(&bg1_yielded);
        let t1 = thread::spawn(move || {
            let lease = c1.acquire_slot(RequestPriority::Background, true);
            r1.store(true, Ordering::Release);
            while !c1.interactive_waiting() {
                thread::yield_now();
            }
            y1.store(true, Ordering::Release);
            drop(lease);
            c1.wait_while_interactive(None);
            let resumed = c1.acquire_slot(RequestPriority::Background, true);
            assert!(resumed.slot <= 1);
            drop(resumed);
        });

        let c2 = Arc::clone(&coord);
        let r2 = Arc::clone(&bg2_ready);
        let ia2 = Arc::clone(&int_acquired);
        let t2 = thread::spawn(move || {
            let lease = c2.acquire_slot(RequestPriority::Background, true);
            r2.store(true, Ordering::Release);
            while !ia2.load(Ordering::Acquire) {
                thread::yield_now();
            }
            drop(lease);
        });

        while !bg1_ready.load(Ordering::Acquire) || !bg2_ready.load(Ordering::Acquire) {
            thread::yield_now();
        }
        let s_int = coord.acquire_slot(RequestPriority::Interactive, true);
        assert!(bg1_yielded.load(Ordering::Acquire));
        int_acquired.store(true, Ordering::Release);
        drop(s_int);

        t1.join().unwrap();
        t2.join().unwrap();
        assert!(!coord.interactive_waiting());
    }

    #[test]
    fn ram_watch_context_bind_and_drop_order_safe() {
        let Ok(rt) = CudaRuntime::new(0) else {
            return;
        };
        let err_count = Arc::new(AtomicU64::new(0));
        let ec = Arc::clone(&err_count);
        let rt_t = Arc::clone(&rt);
        let handle = thread::spawn(move || {
            if rt_t.bind_current_thread().is_err() {
                ec.fetch_add(1, Ordering::AcqRel);
            }
        });
        handle.join().unwrap();
        assert_eq!(err_count.load(Ordering::Acquire), 0);
        drop(rt);
    }

    #[test]
    fn tracker_block_hash_uses_tracker_adapters_and_mtp_k0_sync_target() {
        let tokens: Vec<u32> = (0..384).collect();
        let old_abl4 = [0x11u8; 32];
        let old_lora = [0x22u8; 32];
        let new_abl4 = [0x33u8; 32];
        let new_lora = [0x44u8; 32];
        let tracker = SeqSlotTracker {
            tokens: tokens.clone(),
            abl4_hash: old_abl4,
            adapter_hash: old_lora,
            image_hashes: Vec::new(),
            ckpt_positions: Vec::new(),
        };
        let parked_hash = compute_tracker_block_hash("m5", &tracker, 384);
        let expected_old = BlockHash::compute(BlockHash::ROOT, &tokens, "m5", &old_lora, &old_abl4);
        let wrong_new = BlockHash::compute(BlockHash::ROOT, &tokens, "m5", &new_lora, &new_abl4);
        assert_eq!(parked_hash, expected_old);
        assert_ne!(parked_hash, wrong_new);

        assert_eq!(mtp_k0_sync_target(false, 5), None);
        assert_eq!(mtp_k0_sync_target(true, 0), None);
        assert_eq!(mtp_k0_sync_target(true, 12), Some(13));
    }

    #[test]
    fn sleep_gate_pauses_and_resumes_cleanly_on_prepare_for_sleep() {
        let sleep_gate = Arc::new(SleepGate::new());
        let gate = Arc::new(PriorityGate::new());
        let entered_step2 = Arc::new(AtomicBool::new(false));
        let finished_step1 = Arc::new(AtomicBool::new(false));

        let sg_w = Arc::clone(&sleep_gate);
        let g_w = Arc::clone(&gate);
        let e2 = Arc::clone(&entered_step2);
        let f1 = Arc::clone(&finished_step1);

        let worker = thread::spawn(move || {
            {
                let _lease = g_w.acquire(RequestPriority::Interactive);
                thread::sleep(Duration::from_millis(30));
                f1.store(true, Ordering::Release);
            }
            sg_w.wait_while_sleeping();
            let _lease = g_w.acquire(RequestPriority::Interactive);
            e2.store(true, Ordering::Release);
        });

        thread::sleep(Duration::from_millis(5));
        sleep_gate.set_sleeping(true);
        {
            let _drain = gate.acquire(RequestPriority::Interactive);
            assert!(finished_step1.load(Ordering::Acquire));
        }
        thread::sleep(Duration::from_millis(30));
        assert!(!entered_step2.load(Ordering::Acquire));
        assert!(sleep_gate.is_sleeping());

        sleep_gate.set_sleeping(false);
        worker.join().unwrap();
        assert!(entered_step2.load(Ordering::Acquire));
        assert!(!sleep_gate.is_sleeping());
    }

    #[test]
    fn batch_coordinator_verify_session_and_sleep_gate_concurrency_stress() {
        let coord = Arc::new(BatchCoordinator::new());
        let sleep_gate = Arc::new(SleepGate::new());
        let gate = Arc::new(PriorityGate::new());
        let active_verifiers = Arc::new(AtomicUsize::new(0));
        let max_verifiers = Arc::new(AtomicUsize::new(0));
        let stop = Arc::new(AtomicBool::new(false));

        let mut handles = Vec::new();
        for tid in 0..4usize {
            let c = Arc::clone(&coord);
            let sg = Arc::clone(&sleep_gate);
            let gt = Arc::clone(&gate);
            let av = Arc::clone(&active_verifiers);
            let mv = Arc::clone(&max_verifiers);
            handles.push(thread::spawn(move || {
                let prio = if tid % 2 == 0 {
                    RequestPriority::Interactive
                } else {
                    RequestPriority::Background
                };
                for _ in 0..40 {
                    sg.wait_while_sleeping();
                    let lease = c.acquire_slot(prio, true);
                    let _vg = c.acquire_verify(lease.slot);
                    let cur = av.fetch_add(1, Ordering::AcqRel) + 1;
                    mv.fetch_max(cur, Ordering::AcqRel);
                    let _pl = gt.acquire(prio);
                    thread::yield_now();
                    av.fetch_sub(1, Ordering::AcqRel);
                }
            }));
        }

        let sg_t = Arc::clone(&sleep_gate);
        let st_t = Arc::clone(&stop);
        let sleeper = thread::spawn(move || {
            while !st_t.load(Ordering::Acquire) {
                sg_t.set_sleeping(true);
                thread::sleep(Duration::from_millis(2));
                sg_t.set_sleeping(false);
                thread::sleep(Duration::from_millis(3));
            }
        });

        for h in handles {
            h.join().unwrap();
        }
        stop.store(true, Ordering::Release);
        sleeper.join().unwrap();
        assert_eq!(max_verifiers.load(Ordering::Acquire), 1);
        assert_eq!(active_verifiers.load(Ordering::Acquire), 0);
    }

    #[test]
    fn daemon_runtime_co_resident_two_synthetic_models() {
        let Ok(probe_rt) = CudaRuntime::new(0) else {
            eprintln!("skipping co-resident synthetic daemon test: no CUDA runtime");
            return;
        };
        if !probe_rt.caps().mxfp_block_tc {
            eprintln!(
                "skipping co-resident synthetic daemon test: requires SM120, found {}.{}",
                probe_rt.info.cc_major, probe_rt.info.cc_minor
            );
            return;
        }
        drop(probe_rt);

        let dir = std::env::temp_dir().join(format!(
            "caldera-coresident-daemon-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let park_dir = dir.join("park");
        std::fs::create_dir_all(&park_dir).unwrap();

        let q4_path = dir.join("qwen4_synth.basalt");
        let q4_cfg = Qwen4Config::synthetic_tiny();
        write_synthetic_qwen4_basalt(&q4_path, &q4_cfg, 0x5177_656e_3400_0042).unwrap();

        let mg_dir = dir.join("glimmer_synth");
        let (mg_cfg, mg_synth) = make_synthetic_muse_glimmer(8, true);
        let mg_path = write_synthetic_muse_glimmer_basalt(&mg_dir, &mg_cfg, &mg_synth).unwrap();

        let daemon_cfg = DaemonRuntimeConfig {
            vram_broker: VramBrokerConfig {
                budget_bytes: Some(8 * VRAM_BROKER_SLAB_BYTES),
                headroom_bytes: 256 << 20,
                slab_bytes: VRAM_BROKER_SLAB_BYTES,
                enforce_live_headroom: false,
            },
            host_memory_broker: HostMemoryBrokerConfig::manual(),
            spawn_nvml_watcher: false,
            spawn_sleep_monitor: false,
            ..DaemonRuntimeConfig::default()
        };
        let daemon = DaemonRuntime::new(daemon_cfg).unwrap();
        assert_eq!(daemon.snapshot().vram_broker.total_leased_slabs(), 0);
        assert!(daemon.snapshot().cuda_context_retained);

        {
            let mut pol_q4 = PolicyConfig::default_for(q4_path);
            pol_q4.ctx_size = 512;
            pol_q4.park_dir = Some(park_dir.clone());

            let mut pol_mg = PolicyConfig::default_for(mg_path);
            pol_mg.ctx_size = 512;
            pol_mg.park_dir = Some(park_dir.clone());

            let eng_q4 =
                Arc::new(CalderaEngine::load_with_daemon(pol_q4, Arc::clone(&daemon)).unwrap());
            let eng_mg =
                Arc::new(CalderaEngine::load_with_daemon(pol_mg, Arc::clone(&daemon)).unwrap());

            assert!(Arc::ptr_eq(eng_q4.daemon(), &daemon));
            assert!(Arc::ptr_eq(eng_mg.daemon(), &daemon));
            assert!(eng_q4.vram_used_bytes() > 0);
            assert!(eng_mg.vram_used_bytes() > 0);
            assert!(eng_q4.host_ram_used_bytes() > 0);
            assert!(eng_mg.host_ram_used_bytes() > 0);
            assert!(eng_q4.model_topology().is_some());
            assert!(eng_mg.model_topology().is_some());
            assert_eq!(daemon.active_engine_count(), 2);

            let snap_loaded = daemon.vram_broker().unwrap().snapshot();
            assert!(
                snap_loaded.leased_by_owner.len() >= 2,
                "both co-resident models must lease slabs from the shared VramBroker: {snap_loaded:?}"
            );

            let q4_c = Arc::clone(&eng_q4);
            let t_q4 = thread::spawn(move || {
                let mut outs = Vec::new();
                for r in 0..3u32 {
                    let prompt: Vec<u32> =
                        (0..72u32).map(|i| ((i * 5 + r + 3) % 120) + 1).collect();
                    let res = q4_c
                        .run_generation_unmasked(
                            &prompt,
                            8,
                            SamplingParams::greedy(),
                            RequestPriority::Interactive,
                            false,
                            |_| Ok(true),
                        )
                        .unwrap();
                    assert_eq!(res.generated_tokens.len(), 8);
                    outs.push(res.generated_tokens);
                }
                outs
            });

            let mg_c = Arc::clone(&eng_mg);
            let t_mg = thread::spawn(move || {
                let mut outs = Vec::new();
                for r in 0..3u32 {
                    let prompt: Vec<u32> =
                        (0..72u32).map(|i| ((i * 7 + r + 9) % 120) + 1).collect();
                    let res = mg_c
                        .run_generation_unmasked(
                            &prompt,
                            8,
                            SamplingParams::greedy(),
                            RequestPriority::Interactive,
                            false,
                            |_| Ok(true),
                        )
                        .unwrap();
                    assert_eq!(res.generated_tokens.len(), 8);
                    outs.push(res.generated_tokens);
                }
                outs
            });

            let q4_outs = t_q4.join().unwrap();
            let mg_outs = t_mg.join().unwrap();
            assert_eq!(q4_outs.len(), 3);
            assert_eq!(mg_outs.len(), 3);

            let sched_snap = daemon.gpu_scheduler().snapshot();
            assert!(sched_snap.total_quanta >= 12);
            assert!(
                sched_snap.round_robin_switches >= 1,
                "expected cross-model round-robin switches > 0: {sched_snap:?}"
            );

            let t1_prompt: Vec<u32> = (0..80u32).map(|i| ((i * 3 + 11) % 120) + 1).collect();
            let t1_res = eng_q4
                .run_generation_unmasked(
                    &t1_prompt,
                    6,
                    SamplingParams::greedy(),
                    RequestPriority::Interactive,
                    false,
                    |_| Ok(true),
                )
                .unwrap();
            let mut t2_prompt = t1_prompt.clone();
            t2_prompt.extend_from_slice(&t1_res.generated_tokens);
            t2_prompt.extend_from_slice(&[17, 23, 31, 43, 59]);
            let t2_res = eng_q4
                .run_generation_unmasked(
                    &t2_prompt,
                    6,
                    SamplingParams::greedy(),
                    RequestPriority::Interactive,
                    false,
                    |_| Ok(true),
                )
                .unwrap();
            assert!(t2_res.cached_tokens >= t1_prompt.len());

            let mut t3_branch = t1_prompt.clone();
            t3_branch.extend_from_slice(&[91, 97, 101, 103, 107]);
            let t3_res = eng_q4
                .run_generation_unmasked(
                    &t3_branch,
                    6,
                    SamplingParams::greedy(),
                    RequestPriority::Interactive,
                    false,
                    |_| Ok(true),
                )
                .unwrap();
            assert!(
                t3_res.cached_tokens > 0,
                "Qwen4 turn-3 branch rewind must hit cached prefix, got 0"
            );

            let mg_ref_prompt: Vec<u32> = (0..80u32).map(|i| ((i * 11 + 5) % 120) + 1).collect();
            let mg_before = eng_mg
                .run_generation_unmasked(
                    &mg_ref_prompt,
                    6,
                    SamplingParams::greedy(),
                    RequestPriority::Interactive,
                    false,
                    |_| Ok(true),
                )
                .unwrap();

            let freed_mg = eng_mg.demote_to_warm_ram().unwrap();
            assert!(freed_mg > 0);
            assert!(eng_mg.is_demoted());
            assert_eq!(eng_mg.vram_used_bytes(), 0);
            assert!(daemon.vram_broker().unwrap().snapshot().free_physical_slabs >= 1);

            let q4_while_mg_demoted = eng_q4
                .run_generation_unmasked(
                    &t1_prompt,
                    4,
                    SamplingParams::greedy(),
                    RequestPriority::Interactive,
                    false,
                    |_| Ok(true),
                )
                .unwrap();
            assert_eq!(q4_while_mg_demoted.generated_tokens.len(), 4);

            let restored_mg = eng_mg.promote_from_warm_ram().unwrap();
            assert!(restored_mg > 0);
            assert!(!eng_mg.is_demoted());
            assert!(eng_mg.vram_used_bytes() > 0);

            let mg_after = eng_mg
                .run_generation_unmasked(
                    &mg_ref_prompt,
                    6,
                    SamplingParams::greedy(),
                    RequestPriority::Interactive,
                    false,
                    |_| Ok(true),
                )
                .unwrap();
            assert_eq!(mg_before.generated_tokens, mg_after.generated_tokens);
            assert!(
                mg_after.cached_tokens >= 64,
                "MuseGlimmer should restore V3 parked prefix after WarmRam promote, got {}",
                mg_after.cached_tokens
            );
        }

        assert_eq!(daemon.active_engine_count(), 0);
        {
            let broker = daemon.vram_broker().unwrap();
            assert!(broker.is_idle());
            let after_drop = broker.snapshot();
            assert_eq!(after_drop.total_leased_slabs(), 0);
            assert_eq!(after_drop.transient_slabs, 0);
            broker.release_all_free_slabs().unwrap();
            assert_eq!(broker.snapshot().total_physical_slabs, 0);
        }
        assert!(daemon.release_device_if_idle().unwrap());
        assert!(!daemon.snapshot().cuda_context_retained);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn caldera_engine_loads_multishard_qwen4exp_gguf_and_generates() {
        let Ok(probe_rt) = CudaRuntime::new(0) else {
            eprintln!("skipping multishard qwen4exp CalderaEngine test: no CUDA runtime");
            return;
        };
        drop(probe_rt);

        let dir = std::env::temp_dir().join(format!(
            "caldera-qwen4exp-engine-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let shard0_path = write_synthetic_qwen4exp_sharded_gguf(&dir, 0x2026_4e01).unwrap();

        let daemon_cfg = DaemonRuntimeConfig {
            vram_broker: VramBrokerConfig {
                budget_bytes: Some(64 << 20),
                headroom_bytes: 0,
                slab_bytes: 2 << 20,
                enforce_live_headroom: false,
            },
            host_memory_broker: HostMemoryBrokerConfig::manual(),
            spawn_nvml_watcher: false,
            spawn_sleep_monitor: false,
            ..DaemonRuntimeConfig::default()
        };
        let daemon = DaemonRuntime::new(daemon_cfg).unwrap();

        {
            let mut pol_abl = PolicyConfig::default_for(shard0_path.clone());
            pol_abl.abl_proj = Some(dir.join("dummy.abl4"));
            let err_abl = match CalderaEngine::load_with_daemon(pol_abl, Arc::clone(&daemon)) {
                Err(e) => e,
                Ok(_) => panic!("expected error when abl_proj is set on HybridMoe GGUF"),
            };
            assert!(
                matches!(err_abl, EngineError::Invalid(_)),
                "expected Invalid error for abl_proj, got {err_abl:?}"
            );

            let mut pol_lora = PolicyConfig::default_for(shard0_path.clone());
            pol_lora.lora = Some(dir.join("dummy.lora"));
            let err_lora = match CalderaEngine::load_with_daemon(pol_lora, Arc::clone(&daemon)) {
                Err(e) => e,
                Ok(_) => panic!("expected error when lora is set on HybridMoe GGUF"),
            };
            assert!(
                matches!(err_lora, EngineError::Invalid(_)),
                "expected Invalid error for lora, got {err_lora:?}"
            );

            let mut pol = PolicyConfig::default_for(shard0_path);
            pol.ctx_size = 128;
            pol.kv_dtype = DType::Bf16;
            let eng = CalderaEngine::load_with_daemon(pol, Arc::clone(&daemon)).unwrap();
            let prompt = [12u32, 34, 56, 78, 90, 250, 14, 29];
            let run1 = eng
                .run_generation_unmasked(
                    &prompt,
                    6,
                    SamplingParams::greedy(),
                    RequestPriority::Interactive,
                    false,
                    |_| Ok(true),
                )
                .unwrap();
            assert_eq!(run1.generated_tokens.len(), 6);
            let tel = eng.telemetry();
            assert_eq!(tel.active_model, "synth-qwen4exp");
            assert!(tel.expert_hit_pct >= 0.0 && tel.expert_hit_pct <= 100.0);

            let freed = eng.demote_to_warm_ram().unwrap();
            assert!(freed > 0);
            assert!(eng.is_demoted());
            assert_eq!(eng.vram_used_bytes(), 0);

            let restored = eng.promote_from_warm_ram().unwrap();
            assert!(restored > 0);
            assert!(!eng.is_demoted());

            let run2 = eng
                .run_generation_unmasked(
                    &prompt,
                    6,
                    SamplingParams::greedy(),
                    RequestPriority::Interactive,
                    false,
                    |_| Ok(true),
                )
                .unwrap();
            assert_eq!(run1.generated_tokens, run2.generated_tokens);
        }

        assert_eq!(daemon.active_engine_count(), 0);
        {
            let broker = daemon.vram_broker().unwrap();
            assert_eq!(broker.snapshot().total_leased_slabs(), 0);
            broker.release_all_free_slabs().unwrap();
        }
        assert!(daemon.release_device_if_idle().unwrap());
        let _ = std::fs::remove_dir_all(&dir);
    }

    struct SynthDenseTestCfg {
        vocab_size: usize,
        hidden_size: usize,
        intermediate_size: usize,
        num_layers: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        context_length: usize,
        seed: u64,
    }

    fn write_synthetic_dense_gqa_gguf_for_test(path: &Path, cfg: SynthDenseTestCfg) {
        let SynthDenseTestCfg {
            vocab_size,
            hidden_size,
            intermediate_size,
            num_layers,
            num_q_heads,
            num_kv_heads,
            head_dim,
            context_length,
            seed: seed_init,
        } = cfg;
        struct TensorSpec {
            name: String,
            dims: Vec<u64>,
            ggml_type: u32,
            data: Vec<u8>,
        }

        let align_up = |v: usize, align: usize| -> usize {
            let rem = v % align;
            if rem == 0 { v } else { v + (align - rem) }
        };
        let next_f32 = |s: &mut u64, scale: f32| -> f32 {
            *s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((*s >> 32) as u32 as f32) / (u32::MAX as f32);
            (u * 2.0 - 1.0) * scale
        };
        let write_str = |out: &mut Vec<u8>, s: &str| {
            out.extend_from_slice(&(s.len() as u64).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
        };
        let write_str_kv = |out: &mut Vec<u8>, k: &str, v: &str| {
            write_str(out, k);
            out.extend_from_slice(&8u32.to_le_bytes());
            write_str(out, v);
        };
        let write_u32_kv = |out: &mut Vec<u8>, k: &str, v: u32| {
            write_str(out, k);
            out.extend_from_slice(&4u32.to_le_bytes());
            out.extend_from_slice(&v.to_le_bytes());
        };
        let write_f32_kv = |out: &mut Vec<u8>, k: &str, v: f32| {
            write_str(out, k);
            out.extend_from_slice(&6u32.to_le_bytes());
            out.extend_from_slice(&v.to_le_bytes());
        };

        let mut seed = seed_init;
        let mk_bf16 =
            |s: &mut u64, name: String, rows: usize, cols: usize, scale: f32| -> TensorSpec {
                let mut data = Vec::with_capacity(rows * cols * 2);
                for _ in 0..(rows * cols) {
                    data.extend_from_slice(
                        &caldera_cpu::f32_to_bf16(next_f32(s, scale)).to_le_bytes(),
                    );
                }
                TensorSpec {
                    name,
                    dims: vec![cols as u64, rows as u64],
                    ggml_type: 30,
                    data,
                }
            };
        let mk_norm = |s: &mut u64, name: String, len: usize| -> TensorSpec {
            let mut data = Vec::with_capacity(len * 4);
            for _ in 0..len {
                let v = 1.0 + next_f32(s, 0.15);
                data.extend_from_slice(&v.to_le_bytes());
            }
            TensorSpec {
                name,
                dims: vec![len as u64],
                ggml_type: 0,
                data,
            }
        };

        let qd = num_q_heads * head_dim;
        let kvd = num_kv_heads * head_dim;
        let mut tensors = vec![
            mk_bf16(
                &mut seed,
                "token_embd.weight".into(),
                vocab_size,
                hidden_size,
                0.25,
            ),
            mk_norm(&mut seed, "output_norm.weight".into(), hidden_size),
            mk_bf16(
                &mut seed,
                "output.weight".into(),
                vocab_size,
                hidden_size,
                0.12,
            ),
        ];
        for l in 0..num_layers {
            let pfx = format!("blk.{l}");
            tensors.push(mk_norm(
                &mut seed,
                format!("{pfx}.attn_norm.weight"),
                hidden_size,
            ));
            tensors.push(mk_norm(
                &mut seed,
                format!("{pfx}.ffn_norm.weight"),
                hidden_size,
            ));
            tensors.push(mk_bf16(
                &mut seed,
                format!("{pfx}.attn_q.weight"),
                qd,
                hidden_size,
                0.15,
            ));
            tensors.push(mk_bf16(
                &mut seed,
                format!("{pfx}.attn_k.weight"),
                kvd,
                hidden_size,
                0.15,
            ));
            tensors.push(mk_bf16(
                &mut seed,
                format!("{pfx}.attn_v.weight"),
                kvd,
                hidden_size,
                0.15,
            ));
            tensors.push(mk_bf16(
                &mut seed,
                format!("{pfx}.attn_output.weight"),
                hidden_size,
                qd,
                0.12,
            ));
            tensors.push(mk_norm(
                &mut seed,
                format!("{pfx}.attn_q_norm.weight"),
                head_dim,
            ));
            tensors.push(mk_norm(
                &mut seed,
                format!("{pfx}.attn_k_norm.weight"),
                head_dim,
            ));
            tensors.push(mk_bf16(
                &mut seed,
                format!("{pfx}.ffn_gate.weight"),
                intermediate_size,
                hidden_size,
                0.12,
            ));
            tensors.push(mk_bf16(
                &mut seed,
                format!("{pfx}.ffn_up.weight"),
                intermediate_size,
                hidden_size,
                0.12,
            ));
            tensors.push(mk_bf16(
                &mut seed,
                format!("{pfx}.ffn_down.weight"),
                hidden_size,
                intermediate_size,
                0.12,
            ));
        }

        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&12u64.to_le_bytes());

        write_str_kv(&mut out, "general.architecture", "qwen3");
        write_str_kv(&mut out, "general.name", "synth-dense-4slot");
        write_u32_kv(&mut out, "qwen3.vocab_size", vocab_size as u32);
        write_u32_kv(&mut out, "qwen3.embedding_length", hidden_size as u32);
        write_u32_kv(
            &mut out,
            "qwen3.feed_forward_length",
            intermediate_size as u32,
        );
        write_u32_kv(&mut out, "qwen3.block_count", num_layers as u32);
        write_u32_kv(&mut out, "qwen3.attention.head_count", num_q_heads as u32);
        write_u32_kv(
            &mut out,
            "qwen3.attention.head_count_kv",
            num_kv_heads as u32,
        );
        write_u32_kv(&mut out, "qwen3.attention.key_length", head_dim as u32);
        write_u32_kv(&mut out, "qwen3.context_length", context_length as u32);
        write_f32_kv(&mut out, "qwen3.attention.layer_norm_rms_epsilon", 1e-6);
        write_f32_kv(&mut out, "qwen3.rope.freq_base", 1_000_000.0);

        let mut data_off = 0u64;
        let mut offsets = Vec::with_capacity(tensors.len());
        for t in &tensors {
            data_off = align_up(data_off as usize, 32) as u64;
            offsets.push(data_off);
            data_off += t.data.len() as u64;
        }
        for (t, &off) in tensors.iter().zip(offsets.iter()) {
            write_str(&mut out, &t.name);
            out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for &d in &t.dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&t.ggml_type.to_le_bytes());
            out.extend_from_slice(&off.to_le_bytes());
        }
        let header_end = align_up(out.len(), 32);
        out.resize(header_end, 0);
        for (t, &off) in tensors.iter().zip(offsets.iter()) {
            let target = header_end + off as usize;
            if out.len() < target {
                out.resize(target, 0);
            }
            out.extend_from_slice(&t.data);
        }
        std::fs::write(path, out).unwrap();
    }

    #[test]
    fn cpu_dense_gqa_four_slot_continuous_batching_exact_parity() {
        use std::sync::Barrier;

        let dir = std::env::temp_dir().join(format!(
            "caldera-cpu-4slot-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let gguf_path = dir.join("synth_cpu_4slot.gguf");
        write_synthetic_dense_gqa_gguf_for_test(
            &gguf_path,
            SynthDenseTestCfg {
                vocab_size: 128,
                hidden_size: 128,
                intermediate_size: 256,
                num_layers: 2,
                num_q_heads: 4,
                num_kv_heads: 2,
                head_dim: 32,
                context_length: 256,
                seed: 0x4350_5534_534c_4f54,
            },
        );

        let prompts: Vec<Vec<u32>> = (0..4u32)
            .map(|r| {
                (0..18u32)
                    .map(|i| ((i * (3 + r * 2) + r * 11 + 5) % 120) + 1)
                    .collect()
            })
            .collect();

        let daemon_1 = DaemonRuntime::new(DaemonRuntimeConfig {
            backend: crate::BackendMode::Cpu,
            host_memory_broker: HostMemoryBrokerConfig::manual(),
            spawn_nvml_watcher: false,
            spawn_sleep_monitor: false,
            ..DaemonRuntimeConfig::default()
        })
        .unwrap();
        let mut pol_1 = PolicyConfig::default_for(gguf_path.clone());
        pol_1.backend = crate::BackendMode::Cpu;
        pol_1.ctx_size = 256;
        pol_1.max_running = 1;
        let eng_1 = CalderaEngine::load_with_daemon(pol_1, daemon_1).unwrap();
        assert_eq!(eng_1.model_topology().unwrap().max_batch_slots, 1);
        assert_eq!(eng_1.ui_snapshot().slots.len(), 1);
        let mut ref_outputs = Vec::with_capacity(4);
        for p in &prompts {
            let res = eng_1
                .run_generation_unmasked(
                    p,
                    16,
                    SamplingParams::greedy(),
                    RequestPriority::Interactive,
                    false,
                    |_| Ok(true),
                )
                .unwrap();
            assert_eq!(res.batch_size, 1);
            assert_eq!(res.generated_tokens.len(), 16);
            ref_outputs.push(res.generated_tokens);
        }
        drop(eng_1);

        let daemon_4 = DaemonRuntime::new(DaemonRuntimeConfig {
            backend: crate::BackendMode::Cpu,
            host_memory_broker: HostMemoryBrokerConfig::manual(),
            spawn_nvml_watcher: false,
            spawn_sleep_monitor: false,
            ..DaemonRuntimeConfig::default()
        })
        .unwrap();
        let mut pol_4 = PolicyConfig::default_for(gguf_path);
        pol_4.backend = crate::BackendMode::Cpu;
        pol_4.ctx_size = 256;
        pol_4.max_running = 4;
        pol_4.allow_bg_batch_2 = true;
        let eng_4 = Arc::new(CalderaEngine::load_with_daemon(pol_4, daemon_4).unwrap());
        assert_eq!(eng_4.model_topology().unwrap().max_batch_slots, 4);
        assert_eq!(eng_4.ui_snapshot().slots.len(), 4);

        let barrier = Arc::new(Barrier::new(4));
        let mut handles = Vec::new();
        for (idx, p) in prompts.iter().enumerate() {
            let e = Arc::clone(&eng_4);
            let b = Arc::clone(&barrier);
            let prompt = p.clone();
            handles.push(thread::spawn(move || {
                let prio = if idx < 2 {
                    RequestPriority::Interactive
                } else {
                    RequestPriority::Background
                };
                b.wait();
                e.run_generation_unmasked(
                    &prompt,
                    16,
                    SamplingParams::greedy(),
                    prio,
                    false,
                    |_| Ok(true),
                )
                .unwrap()
            }));
        }

        let mut max_batch = 1usize;
        for (idx, h) in handles.into_iter().enumerate() {
            let res = h.join().unwrap();
            assert_eq!(
                res.generated_tokens, ref_outputs[idx],
                "4-slot CPU concurrent output mismatch for request {idx}"
            );
            max_batch = max_batch.max(res.batch_size);
        }
        assert!(
            max_batch >= 2,
            "expected concurrent 4-slot CPU batch_size >= 2, got {max_batch}"
        );
        assert!(
            eng_4.b2_batch_count() > 0,
            "expected multi-slot CPU batches > 0"
        );
        drop(eng_4);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn gpu_dense_gqa_four_slot_batching_v3_prefix_park_and_warm_ram() {
        use std::sync::Barrier;

        let Ok(probe_rt) = CudaRuntime::new(0) else {
            eprintln!("skipping 4-slot GPU DenseGqa test: no CUDA runtime");
            return;
        };
        drop(probe_rt);

        let dir = std::env::temp_dir().join(format!(
            "caldera-gpu-4slot-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let park_dir = dir.join("park");
        std::fs::create_dir_all(&park_dir).unwrap();
        let gguf_path = dir.join("synth_gpu_4slot.gguf");
        write_synthetic_dense_gqa_gguf_for_test(
            &gguf_path,
            SynthDenseTestCfg {
                vocab_size: 256,
                hidden_size: 512,
                intermediate_size: 512,
                num_layers: 2,
                num_q_heads: 8,
                num_kv_heads: 4,
                head_dim: 128,
                context_length: 512,
                seed: 0x4750_5534_534c_4f54,
            },
        );

        let daemon_cfg = DaemonRuntimeConfig {
            vram_broker: VramBrokerConfig {
                budget_bytes: Some(8 * VRAM_BROKER_SLAB_BYTES),
                headroom_bytes: 0,
                slab_bytes: 16 << 20,
                enforce_live_headroom: false,
            },
            host_memory_broker: HostMemoryBrokerConfig::manual(),
            spawn_nvml_watcher: false,
            spawn_sleep_monitor: false,
            ..DaemonRuntimeConfig::default()
        };
        let daemon = DaemonRuntime::new(daemon_cfg).unwrap();

        let prompts: Vec<Vec<u32>> = (0..4u32)
            .map(|r| {
                (0..20u32)
                    .map(|i| ((i * (5 + r * 2) + r * 13 + 7) % 240) + 1)
                    .collect()
            })
            .collect();

        {
            let mut pol_1 = PolicyConfig::default_for(gguf_path.clone());
            pol_1.ctx_size = 256;
            pol_1.max_running = 1;
            let eng_1 = CalderaEngine::load_with_daemon(pol_1, Arc::clone(&daemon)).unwrap();
            let mut ref_outputs = Vec::with_capacity(4);
            for p in &prompts {
                let res = eng_1
                    .run_generation_unmasked(
                        p,
                        14,
                        SamplingParams::greedy(),
                        RequestPriority::Interactive,
                        false,
                        |_| Ok(true),
                    )
                    .unwrap();
                assert_eq!(res.generated_tokens.len(), 14);
                ref_outputs.push(res.generated_tokens);
            }
            drop(eng_1);

            let mut pol_4 = PolicyConfig::default_for(gguf_path);
            pol_4.ctx_size = 256;
            pol_4.max_running = 4;
            pol_4.allow_bg_batch_2 = true;
            pol_4.park_dir = Some(park_dir.clone());
            let eng_4 =
                Arc::new(CalderaEngine::load_with_daemon(pol_4, Arc::clone(&daemon)).unwrap());
            assert_eq!(eng_4.model_topology().unwrap().max_batch_slots, 4);
            assert_eq!(eng_4.ui_snapshot().slots.len(), 4);

            let barrier = Arc::new(Barrier::new(4));
            let mut handles = Vec::new();
            for (idx, p) in prompts.iter().enumerate() {
                let e = Arc::clone(&eng_4);
                let b = Arc::clone(&barrier);
                let prompt = p.clone();
                handles.push(thread::spawn(move || {
                    let prio = if idx < 2 {
                        RequestPriority::Interactive
                    } else {
                        RequestPriority::Background
                    };
                    b.wait();
                    e.run_generation_unmasked(
                        &prompt,
                        14,
                        SamplingParams::greedy(),
                        prio,
                        false,
                        |_| Ok(true),
                    )
                    .unwrap()
                }));
            }

            let mut max_batch = 1usize;
            for (idx, h) in handles.into_iter().enumerate() {
                let res = h.join().unwrap();
                assert_eq!(
                    res.generated_tokens, ref_outputs[idx],
                    "4-slot GPU DenseGqa output mismatch for request {idx}"
                );
                max_batch = max_batch.max(res.batch_size);
            }
            assert!(
                max_batch >= 2,
                "expected concurrent 4-slot GPU batch_size >= 2, got {max_batch}"
            );
            assert!(
                eng_4.b2_batch_count() > 0,
                "expected multi-slot GPU batches > 0"
            );

            let long_prompt: Vec<u32> = (0..80u32).map(|i| ((i * 7 + 19) % 240) + 1).collect();
            let before = eng_4
                .run_generation_unmasked(
                    &long_prompt,
                    6,
                    SamplingParams::greedy(),
                    RequestPriority::Interactive,
                    false,
                    |_| Ok(true),
                )
                .unwrap();
            assert_eq!(before.generated_tokens.len(), 6);

            let freed = eng_4.demote_to_warm_ram().unwrap();
            assert!(freed > 0);
            assert!(eng_4.is_demoted());
            assert_eq!(eng_4.vram_used_bytes(), 0);

            let restored = eng_4.promote_from_warm_ram().unwrap();
            assert!(restored > 0);
            assert!(!eng_4.is_demoted());
            assert!(eng_4.vram_used_bytes() > 0);

            let after = eng_4
                .run_generation_unmasked(
                    &long_prompt,
                    6,
                    SamplingParams::greedy(),
                    RequestPriority::Interactive,
                    false,
                    |_| Ok(true),
                )
                .unwrap();
            assert_eq!(before.generated_tokens, after.generated_tokens);
            assert!(
                after.cached_tokens >= 64,
                "DenseGqa should restore V3 parked prefix after WarmRam promote, got {}",
                after.cached_tokens
            );
        }

        assert_eq!(daemon.active_engine_count(), 0);
        {
            let broker = daemon.vram_broker().unwrap();
            assert_eq!(broker.snapshot().total_leased_slabs(), 0);
            broker.release_all_free_slabs().unwrap();
        }
        assert!(daemon.release_device_if_idle().unwrap());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn apply_pending_vram_pressure_does_not_park_during_cooldown_backoff_or_zero_pending() {
        let Ok(probe_rt) = CudaRuntime::new(0) else {
            return;
        };
        drop(probe_rt);

        let dir = std::env::temp_dir().join(format!(
            "caldera-vram-park-guard-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let gguf_path = dir.join("synth_park_guard.gguf");
        write_synthetic_dense_gqa_gguf_for_test(
            &gguf_path,
            SynthDenseTestCfg {
                vocab_size: 256,
                hidden_size: 512,
                intermediate_size: 512,
                num_layers: 2,
                num_q_heads: 8,
                num_kv_heads: 4,
                head_dim: 128,
                context_length: 512,
                seed: 0x5652_414d_5041_524b,
            },
        );

        let daemon_cfg = DaemonRuntimeConfig {
            vram_broker: VramBrokerConfig {
                budget_bytes: Some(8 * VRAM_BROKER_SLAB_BYTES),
                headroom_bytes: 0,
                slab_bytes: 16 << 20,
                enforce_live_headroom: false,
            },
            host_memory_broker: HostMemoryBrokerConfig::manual(),
            spawn_nvml_watcher: false,
            spawn_sleep_monitor: false,
            ..DaemonRuntimeConfig::default()
        };
        let daemon = DaemonRuntime::new(daemon_cfg).unwrap();

        {
            let mut pol = PolicyConfig::default_for(gguf_path);
            pol.ctx_size = 256;
            pol.max_running = 2;
            let eng = CalderaEngine::load_with_daemon(pol, Arc::clone(&daemon)).unwrap();
            let prompt: Vec<u32> = (0..16u32).map(|i| ((i * 5 + 3) % 240) + 1).collect();

            let snap = VramSnapshot {
                total_bytes: 24 << 30,
                used_bytes: 23 << 30,
                free_bytes: 1 << 30,
            };
            let shrink = VramAction::Shrink {
                target_release_bytes: 32 << 20,
            };

            let mut guard = eng.inner.lock().unwrap();
            {
                let gpu = guard.gpu_mut().unwrap();
                gpu.bind_ctx().unwrap();
                let _ = gpu
                    .loaded
                    .as_backend_mut()
                    .prefill_chunk(0, &prompt, &[])
                    .unwrap();
            }
            let live_len = guard.gpu_ref().unwrap().loaded.as_backend().seq_len(0);
            assert_eq!(live_len, prompt.len());

            let ep0 = daemon.nvml_pending_shrink.set_new_target(0);
            *eng.pending_vram.lock().unwrap() = Some((ep0, shrink, snap));
            guard.apply_pending_vram_pressure(&[], &eng.pending_vram, &daemon);
            assert_eq!(
                guard.gpu_ref().unwrap().loaded.as_backend().seq_len(0),
                live_len
            );

            let ep1 = daemon.nvml_pending_shrink.set_new_target(32 << 20);
            guard.vram_pressure.last_release_at = Some(Instant::now());
            *eng.pending_vram.lock().unwrap() = Some((ep1, shrink, snap));
            guard.apply_pending_vram_pressure(&[], &eng.pending_vram, &daemon);
            assert_eq!(
                guard.gpu_ref().unwrap().loaded.as_backend().seq_len(0),
                live_len
            );
            assert_eq!(daemon.nvml_pending_shrink.pending_bytes(), 32 << 20);

            guard.vram_pressure.last_release_at = None;
            guard.vram_pressure.shrink_backoff_until =
                Some(Instant::now() + Duration::from_secs(10));
            *eng.pending_vram.lock().unwrap() = Some((ep1, shrink, snap));
            guard.apply_pending_vram_pressure(&[], &eng.pending_vram, &daemon);
            assert_eq!(
                guard.gpu_ref().unwrap().loaded.as_backend().seq_len(0),
                live_len
            );
            assert_eq!(daemon.nvml_pending_shrink.pending_bytes(), 32 << 20);

            let stale_regrow_ep = daemon.nvml_pending_shrink.set_new_target(0);
            let _new_shrink_ep = daemon.nvml_pending_shrink.set_new_target(32 << 20);
            let (_, claimed_by_peer) = daemon.nvml_pending_shrink.claim(32 << 20);
            assert_eq!(claimed_by_peer, 32 << 20);
            assert_eq!(daemon.nvml_pending_shrink.pending_bytes(), 0);
            guard.vram_pressure.shrink_exhausted = true;
            *eng.pending_vram.lock().unwrap() = Some((
                stale_regrow_ep,
                VramAction::Regrow {
                    target_add_bytes: 32 << 20,
                },
                snap,
            ));
            guard.apply_pending_vram_pressure(&[], &eng.pending_vram, &daemon);
            assert!(guard.vram_pressure.shrink_exhausted);

            let ep2 = daemon.nvml_pending_shrink.set_new_target(32 << 20);
            guard.vram_pressure.shrink_backoff_until = None;
            *eng.pending_vram.lock().unwrap() = Some((ep2, shrink, snap));
            guard.apply_pending_vram_pressure(&[], &eng.pending_vram, &daemon);
            assert_eq!(guard.gpu_ref().unwrap().loaded.as_backend().seq_len(0), 0);
        }

        let _ = daemon.release_device_if_idle();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mistral5_unified_generic_driver_spec_park_clone_b2_and_rollback() {
        use caldera_models::write_synthetic_mistral5_basalt;
        use std::sync::Barrier;

        let Ok(probe_rt) = CudaRuntime::new(0) else {
            return;
        };
        if !probe_rt.caps().fp8_tc {
            return;
        }
        drop(probe_rt);

        let dir = std::env::temp_dir().join(format!(
            "caldera-m5-generic-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let park_dir = dir.join("park");
        std::fs::create_dir_all(&park_dir).unwrap();
        let basalt_path = dir.join("synth_m5_generic.basalt");
        write_synthetic_mistral5_basalt(&basalt_path, 2048).unwrap();

        let daemon_cfg = DaemonRuntimeConfig {
            vram_broker: VramBrokerConfig {
                budget_bytes: Some(3 * VRAM_BROKER_SLAB_BYTES),
                headroom_bytes: 0,
                slab_bytes: VRAM_BROKER_SLAB_BYTES,
                enforce_live_headroom: false,
            },
            host_memory_broker: HostMemoryBrokerConfig::manual(),
            spawn_nvml_watcher: false,
            spawn_sleep_monitor: false,
            ..DaemonRuntimeConfig::default()
        };
        let daemon = DaemonRuntime::new(daemon_cfg).unwrap();

        let prompt_short: Vec<u32> = (0..48u32).map(|i| ((i % 12) * 5 + 3) % 120 + 1).collect();

        {
            let mut pol_k0 = PolicyConfig::default_for(basalt_path.clone());
            pol_k0.ctx_size = 2048;
            pol_k0.use_mtp = false;
            pol_k0.spec_depth = 0;
            let eng_k0 = CalderaEngine::load_with_daemon(pol_k0, Arc::clone(&daemon)).unwrap();
            let res_k0 = eng_k0
                .run_generation_unmasked(
                    &prompt_short,
                    12,
                    SamplingParams::greedy(),
                    RequestPriority::Interactive,
                    false,
                    |_| Ok(true),
                )
                .unwrap();
            assert_eq!(res_k0.generated_tokens.len(), 12);

            let banned_list = [res_k0.generated_tokens[0], res_k0.generated_tokens[2]];
            let res_k0_banned = eng_k0
                .run_generation_controlled(
                    &prompt_short,
                    &[],
                    10,
                    SamplingParams::greedy(),
                    RequestPriority::Interactive,
                    false,
                    &banned_list,
                    false,
                    None,
                    None,
                    || false,
                    |_| Ok(()),
                    |_| Ok(TokenStepDecision::Continue),
                )
                .unwrap();
            assert_eq!(res_k0_banned.generated_tokens.len(), 10);
            for b in banned_list {
                assert!(!res_k0_banned.generated_tokens.contains(&b));
            }
            drop(eng_k0);

            let mut pol_lookup = PolicyConfig::default_for(basalt_path.clone());
            pol_lookup.ctx_size = 2048;
            pol_lookup.use_mtp = false;
            pol_lookup.spec_depth = 3;
            let eng_lookup =
                CalderaEngine::load_with_daemon(pol_lookup, Arc::clone(&daemon)).unwrap();
            let res_lookup = eng_lookup
                .run_generation_unmasked(
                    &prompt_short,
                    12,
                    SamplingParams::greedy(),
                    RequestPriority::Interactive,
                    false,
                    |_| Ok(true),
                )
                .unwrap();
            assert_eq!(res_lookup.generated_tokens, res_k0.generated_tokens);
            drop(eng_lookup);

            let mut pol_mtp = PolicyConfig::default_for(basalt_path.clone());
            pol_mtp.ctx_size = 2048;
            pol_mtp.use_mtp = true;
            pol_mtp.spec_depth = 3;
            pol_mtp.allow_bg_batch_2 = true;
            pol_mtp.park_dir = Some(park_dir.clone());
            let eng =
                Arc::new(CalderaEngine::load_with_daemon(pol_mtp, Arc::clone(&daemon)).unwrap());

            let res_mtp = eng
                .run_generation_unmasked(
                    &prompt_short,
                    12,
                    SamplingParams::greedy(),
                    RequestPriority::Interactive,
                    false,
                    |_| Ok(true),
                )
                .unwrap();
            assert_eq!(res_mtp.generated_tokens, res_k0.generated_tokens);
            assert!(res_mtp.mtp_drafts > 0);
            assert!((0.0..=100.0).contains(&res_mtp.expert_hit_pct));

            let res_mtp_banned = eng
                .run_generation_controlled(
                    &prompt_short,
                    &[],
                    10,
                    SamplingParams::greedy(),
                    RequestPriority::Interactive,
                    false,
                    &banned_list,
                    false,
                    None,
                    None,
                    || false,
                    |_| Ok(()),
                    |_| Ok(TokenStepDecision::Continue),
                )
                .unwrap();
            assert_eq!(
                res_mtp_banned.generated_tokens,
                res_k0_banned.generated_tokens
            );

            let stoch_params = SamplingParams {
                temperature: 0.7,
                top_p: 0.9,
                top_k: 32,
                min_p: 0.05,
                seed: 0x5150_4c54,
                ..SamplingParams::greedy()
            };
            let res_stoch = eng
                .run_generation_controlled(
                    &prompt_short,
                    &[],
                    10,
                    stoch_params.clone(),
                    RequestPriority::Interactive,
                    false,
                    &[banned_list[0]],
                    false,
                    None,
                    None,
                    || false,
                    |_| Ok(()),
                    |_| Ok(TokenStepDecision::Continue),
                )
                .unwrap();
            assert_eq!(res_stoch.generated_tokens.len(), 10);
            assert!(!res_stoch.generated_tokens.contains(&banned_list[0]));
            assert!(res_stoch.generated_tokens.iter().all(|&t| t < 128));

            let mut injected_once = false;
            let res_rb = eng
                .run_generation_controlled(
                    &prompt_short,
                    &[],
                    10,
                    SamplingParams::greedy(),
                    RequestPriority::Interactive,
                    false,
                    &[],
                    false,
                    None,
                    None,
                    || false,
                    |_| Ok(()),
                    |info| {
                        if !injected_once && info.step >= 3 {
                            injected_once = true;
                            return Ok(TokenStepDecision::RollbackAndInject {
                                rollback_tokens: 2,
                                inject_tokens: vec![7, 11, 13],
                            });
                        }
                        Ok(TokenStepDecision::Continue)
                    },
                )
                .unwrap();
            assert!(injected_once);
            assert_eq!(res_rb.generated_tokens.len(), 10);
            assert!(res_rb.generated_tokens.windows(3).any(|w| w == [7, 11, 13]));

            let res_trace = eng
                .run_generation_unmasked(
                    &prompt_short[..8],
                    1,
                    SamplingParams::greedy(),
                    RequestPriority::Interactive,
                    true,
                    |_| Ok(true),
                )
                .unwrap();
            let tr = res_trace.trace.expect("expected captured trace");
            assert_eq!(tr.layers.len(), 3);
            assert_eq!(tr.hidden_size, 384);

            let long_prompt: Vec<u32> = (0..400u32).map(|i| ((i * 7 + 5) % 120) + 1).collect();
            let r_long = eng
                .run_generation_unmasked(
                    &long_prompt,
                    6,
                    SamplingParams::greedy(),
                    RequestPriority::Interactive,
                    false,
                    |_| Ok(true),
                )
                .unwrap();
            assert_eq!(r_long.generated_tokens.len(), 6);

            let mut branch_prompt = long_prompt.clone();
            branch_prompt.extend_from_slice(&[91, 92, 93, 94]);
            let r_branch = eng
                .run_generation_unmasked(
                    &branch_prompt,
                    4,
                    SamplingParams::greedy(),
                    RequestPriority::Interactive,
                    false,
                    |_| Ok(true),
                )
                .unwrap();
            assert_eq!(r_branch.cached_tokens, 384);

            let mut exact_cont = branch_prompt.clone();
            exact_cont.extend_from_slice(&r_branch.generated_tokens);
            let expected_exact_cached = exact_cont.len() - 1;
            exact_cont.extend_from_slice(&[51, 52, 53]);
            let r_exact = eng
                .run_generation_unmasked(
                    &exact_cont,
                    4,
                    SamplingParams::greedy(),
                    RequestPriority::Interactive,
                    false,
                    |_| Ok(true),
                )
                .unwrap();
            assert_eq!(r_exact.cached_tokens, expected_exact_cached);

            let parked_ckpts = eng.park_s_state_now(0).unwrap();
            assert!(parked_ckpts >= 1);
            let freed = eng.demote_to_warm_ram().unwrap();
            assert!(freed > 0);
            assert_eq!(eng.vram_used_bytes(), 0);
            let restored = eng.promote_from_warm_ram().unwrap();
            assert!(restored > 0);

            let r_after_warm = eng
                .run_generation_unmasked(
                    &long_prompt,
                    6,
                    SamplingParams::greedy(),
                    RequestPriority::Interactive,
                    false,
                    |_| Ok(true),
                )
                .unwrap();
            assert_eq!(r_after_warm.cached_tokens, 384);
            assert_eq!(r_after_warm.generated_tokens, r_long.generated_tokens);

            let p_a: Vec<u32> = (0..24u32).map(|i| ((i * 3 + 7) % 120) + 1).collect();
            let p_b: Vec<u32> = (0..24u32).map(|i| ((i * 5 + 11) % 120) + 1).collect();
            let ref_a = eng
                .run_generation_unmasked(
                    &p_a,
                    10,
                    SamplingParams::greedy(),
                    RequestPriority::Interactive,
                    false,
                    |_| Ok(true),
                )
                .unwrap()
                .generated_tokens;
            let ref_b = eng
                .run_generation_unmasked(
                    &p_b,
                    10,
                    SamplingParams::greedy(),
                    RequestPriority::Interactive,
                    false,
                    |_| Ok(true),
                )
                .unwrap()
                .generated_tokens;

            let barrier = Arc::new(Barrier::new(2));
            let decode_barrier = Arc::new(Barrier::new(2));
            let e_a = Arc::clone(&eng);
            let b_a = Arc::clone(&barrier);
            let db_a = Arc::clone(&decode_barrier);
            let pa_c = p_a.clone();
            let t_a = thread::spawn(move || {
                b_a.wait();
                e_a.run_generation_controlled(
                    &pa_c,
                    &[],
                    10,
                    SamplingParams::greedy(),
                    RequestPriority::Background,
                    false,
                    &[],
                    true,
                    None,
                    None,
                    || false,
                    |_| Ok(()),
                    |info| {
                        if info.step == 0 {
                            db_a.wait();
                        }
                        Ok(TokenStepDecision::Continue)
                    },
                )
                .unwrap()
            });
            let e_b = Arc::clone(&eng);
            let b_b = Arc::clone(&barrier);
            let db_b = Arc::clone(&decode_barrier);
            let pb_c = p_b.clone();
            let t_b = thread::spawn(move || {
                b_b.wait();
                e_b.run_generation_controlled(
                    &pb_c,
                    &[],
                    10,
                    SamplingParams::greedy(),
                    RequestPriority::Background,
                    false,
                    &[],
                    true,
                    None,
                    None,
                    || false,
                    |_| Ok(()),
                    |info| {
                        if info.step == 0 {
                            db_b.wait();
                        }
                        Ok(TokenStepDecision::Continue)
                    },
                )
                .unwrap()
            });
            let out_a = t_a.join().unwrap();
            let out_b = t_b.join().unwrap();
            assert_eq!(out_a.generated_tokens, ref_a);
            assert_eq!(out_b.generated_tokens, ref_b);
            assert!(out_a.batch_size >= 2 && out_b.batch_size >= 2);
            assert!(eng.b2_batch_count() > 0);
        }

        assert_eq!(daemon.active_engine_count(), 0);
        {
            let broker = daemon.vram_broker().unwrap();
            assert_eq!(broker.snapshot().total_leased_slabs(), 0);
            broker.release_all_free_slabs().unwrap();
        }
        assert!(daemon.release_device_if_idle().unwrap());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn loop_breaker_stats_breakdown_and_calib_summary_stats() {
        let mut stats = LoopBreakerStats::default();
        stats.record(LoopAction::None);
        assert_eq!(stats, LoopBreakerStats::default());
        stats.record(LoopAction::Observed);
        stats.record(LoopAction::NudgeBanToken(42));
        stats.record(LoopAction::ForceCloseAndRollback { rollback_tokens: 4 });
        stats.record(LoopAction::Terminate);
        assert_eq!(stats.total, 4);
        assert_eq!(stats.observed, 1);
        assert_eq!(stats.nudge_bans, 1);
        assert_eq!(stats.force_close_rollbacks, 1);
        assert_eq!(stats.terminates, 1);

        let mut lb =
            caldera_codec::ConservativeLoopBreaker::new(caldera_codec::LoopBreakerMode::Observe);
        let mut sp = SamplingParams::greedy();
        let mut ev_count = 0u64;
        let mut obs_stats = LoopBreakerStats::default();
        let mut saw_observed = false;
        for _ in 0..600 {
            let act = crate::engine::slots::observe_loop_breaker_step(
                &mut lb,
                7,
                0.99,
                &mut sp,
                &mut ev_count,
                &mut obs_stats,
            );
            if act == LoopAction::Observed {
                saw_observed = true;
            }
        }
        assert!(saw_observed);
        assert_eq!(ev_count, obs_stats.total);
        assert_eq!(obs_stats.observed, obs_stats.total);
        assert_eq!(obs_stats.nudge_bans, 0);

        let mut lb_nudge =
            caldera_codec::ConservativeLoopBreaker::new(caldera_codec::LoopBreakerMode::Nudge);
        let mut sp_nudge = SamplingParams::greedy();
        let mut nudge_ev = 0u64;
        let mut nudge_stats = LoopBreakerStats::default();
        for _ in 0..600 {
            let _ = crate::engine::slots::observe_loop_breaker_step(
                &mut lb_nudge,
                9,
                0.99,
                &mut sp_nudge,
                &mut nudge_ev,
                &mut nudge_stats,
            );
        }
        assert!(nudge_stats.nudge_bans > 0);
        assert_eq!(nudge_ev, nudge_stats.total);
        assert!(sp_nudge.banned_tokens.contains(&9));

        let mut calib = DraftChanceCalib::default();
        assert_eq!(calib.summary_stats(), (0.0, 0.0));
        calib.observe(&[0.9, 0.8], 3, 1);
        let (next_rate, mean_obs) = calib.summary_stats();
        assert!(next_rate > 0.0 && next_rate <= 1.0);
        assert!((mean_obs - 0.5).abs() < 0.05);
    }

    #[test]
    fn engine_record_grammar_stats_profile_detail_and_reset_profile() {
        let dir =
            std::env::temp_dir().join(format!("caldera_profile_detail_cpu_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let gguf_path = dir.join("tiny-profile.gguf");
        write_synthetic_dense_gqa_gguf_for_test(
            &gguf_path,
            SynthDenseTestCfg {
                vocab_size: 32,
                hidden_size: 32,
                intermediate_size: 64,
                num_layers: 2,
                num_q_heads: 4,
                num_kv_heads: 2,
                head_dim: 8,
                context_length: 128,
                seed: 1337,
            },
        );
        let mut policy = PolicyConfig::default_for(gguf_path);
        policy.backend = crate::BackendMode::Cpu;
        policy.ctx_size = 128;
        let daemon = DaemonRuntime::new(crate::daemon::DaemonRuntimeConfig {
            backend: crate::BackendMode::Cpu,
            host_memory_broker: caldera_hal::HostMemoryBrokerConfig::manual(),
            spawn_nvml_watcher: false,
            spawn_sleep_monitor: false,
            ..crate::daemon::DaemonRuntimeConfig::default()
        })
        .unwrap();
        let eng = CalderaEngine::load_with_daemon(policy, daemon).unwrap();
        assert!(!eng.profile_timestamps_enabled());
        assert!(!eng.set_profile_timestamps(true));

        eng.record_grammar_stats(GrammarStats {
            unconstrained_steps: 10,
            constrained_steps: 4,
            activations: 1,
            rollbacks: 0,
            total_constrained_mask_ns: 200_000,
        });
        eng.record_grammar_stats(GrammarStats {
            unconstrained_steps: 5,
            constrained_steps: 6,
            activations: 2,
            rollbacks: 1,
            total_constrained_mask_ns: 300_000,
        });

        let detail = eng.engine_profile_detail();
        assert!(detail.model_detail.is_none());
        assert_eq!(detail.arch_name, "LlamaDense");
        assert_eq!(detail.ctx_size, 128);
        assert_eq!(detail.fast_paths.grammar.unconstrained_steps, 15);
        assert_eq!(detail.fast_paths.grammar.constrained_steps, 10);
        assert_eq!(detail.fast_paths.grammar.activations, 3);
        assert_eq!(detail.fast_paths.grammar.rollbacks, 1);
        assert_eq!(detail.fast_paths.grammar.total_constrained_mask_ns, 500_000);

        eng.reset_profile();
        let after_reset = eng.engine_profile_detail();
        assert_eq!(after_reset.fast_paths.grammar, GrammarStats::default());
        assert_eq!(
            after_reset.fast_paths.gpu_sampler,
            GpuSamplerStats::default()
        );
        assert_eq!(
            after_reset.fast_paths.suffix_lookup,
            SuffixLookupStats::default()
        );
        assert_eq!(
            after_reset.fast_paths.loop_breaker,
            LoopBreakerStats::default()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
