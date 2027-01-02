use crate::commands::{load_chat_codec, parse_kv_dtype, parse_loop_breaker};
use crate::service_adapter::daemon_snapshot_to_telemetry;
use crate::{AuxModelsHost, EngineService};
use caldera_codec::LoopBreakerMode;
use caldera_core::{
    BackendMode, CalderaEngine, DaemonRuntime, DaemonRuntimeConfig, DeepSeekV4Sidecars,
    EngineError, PolicyConfig, is_basalt_path, is_deepseek_v4_gguf, is_deepseek_v4_path,
    is_gguf_path,
};
use caldera_cuda::{VRAM_BROKER_SLAB_BYTES, VramBrokerConfig};
use caldera_formats::{BasaltFile, GgufFile};
use caldera_hal::{
    DType, EvictionTier, HostMemoryBrokerConfig, MemSnapshot, log_info, log_warn,
    purge_host_allocator, read_mem_snapshot,
};
use caldera_models::HybridMoeGgufModel;
use caldera_server::{
    ControlAck, ControlTelemetryResponse, DebugTapConfig, DebugTapStatus, EmbeddingsRequest,
    EmbeddingsResponse, GenerationRequest, GenerationStream, HardwareMemoryState, IdleReleaseAck,
    InferenceService, ModelDescriptor, ModelResidency, ModelRuntimeState, ModelSlotTelemetry,
    ProfileControlRequest, ProfileControlResponse, RerankRequest, RerankResponse, ServerError,
    ServiceUiSnapshot, SlotState, SwapAbl4Request, SwapLoraRequest, TelemetryMetadata,
};
use serde::{Deserialize, Deserializer};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const IDLE_SWEEPER_POLL: Duration = Duration::from_millis(250);
const STATE_CV_WAIT_POLL: Duration = Duration::from_millis(50);
const LIFECYCLE_LOCK_POLL: Duration = Duration::from_millis(25);
const BUSY_PEER_WAIT_POLL: Duration = Duration::from_millis(50);
const BUSY_PEER_WAIT_TIMEOUT: Duration = Duration::from_secs(15);
const DEFAULT_VRAM_HEADROOM_MIB: usize = 768;
const MIN_HOST_FREE_FOR_WARM_RAM_BYTES: u64 = 2 << 30;
const WARM_RAM_EVICT_HEADROOM_BYTES: u64 = 16 << 30;
const HEAVY_MODEL_RAM_THRESHOLD_BYTES: u64 = 16 << 30;
const HEAVY_MODEL_VRAM_THRESHOLD_BYTES: u64 = 16 << 30;
const HEAVY_MODEL_SAFE_HEADROOM_BYTES: u64 = 32 << 30;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelSlotState {
    Cold,
    Loading,
    CoResidentVram,
    Demoting,
    WarmRam,
    Promoting,
}

impl ModelSlotState {
    pub const fn to_residency(self) -> ModelResidency {
        match self {
            Self::Cold => ModelResidency::Cold,
            Self::Loading => ModelResidency::Loading,
            Self::CoResidentVram => ModelResidency::CoResidentVram,
            Self::Demoting => ModelResidency::Demoting,
            Self::WarmRam => ModelResidency::WarmRam,
            Self::Promoting => ModelResidency::Promoting,
        }
    }

    pub const fn as_str(self) -> &'static str {
        self.to_residency().as_snake_str()
    }

    const fn is_transitioning(self) -> bool {
        matches!(self, Self::Loading | Self::Demoting | Self::Promoting)
    }
}

fn deserialize_preload<'de, D>(deserializer: D) -> Result<Vec<String>, D::Error>
where
    D: Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum OneOrMany {
        One(String),
        Many(Vec<String>),
    }
    match Option::<OneOrMany>::deserialize(deserializer)? {
        None => Ok(Vec::new()),
        Some(OneOrMany::One(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                Ok(Vec::new())
            } else {
                Ok(vec![trimmed.to_string()])
            }
        }
        Some(OneOrMany::Many(v)) => Ok(v
            .into_iter()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect()),
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct RegistryModelConfig {
    pub id: String,
    #[serde(default)]
    pub aliases: Vec<String>,
    pub model: PathBuf,
    #[serde(default)]
    pub tokenizer: Option<PathBuf>,
    #[serde(default)]
    pub ctx_size: Option<usize>,
    #[serde(default)]
    pub kv_dtype: Option<String>,
    #[serde(default)]
    pub abl_proj: Option<PathBuf>,
    #[serde(default)]
    pub lora: Option<PathBuf>,
    #[serde(default, alias = "trunk_overlays")]
    pub trunk: Vec<PathBuf>,
    #[serde(default)]
    pub loop_breaker: Option<String>,
    #[serde(default)]
    pub spec_depth: Option<usize>,
    #[serde(default)]
    pub no_mtp: bool,
    #[serde(default)]
    pub allow_bg_batch_2: Option<bool>,
    #[serde(default)]
    pub max_running: Option<usize>,
    #[serde(default)]
    pub max_ram_gib: Option<u64>,
    #[serde(default)]
    pub vram_headroom_mib: Option<usize>,
    #[serde(default)]
    pub park_dir: Option<PathBuf>,
    #[serde(default)]
    pub idle_demote_secs: Option<u64>,
    #[serde(default)]
    pub idle_unload_secs: Option<u64>,
    #[serde(default)]
    pub exl3_experts: Option<PathBuf>,
    #[serde(default)]
    pub exl3_mirror: Option<PathBuf>,
    #[serde(default)]
    pub rank: Option<PathBuf>,
    #[serde(default)]
    pub engram: Vec<PathBuf>,
    #[serde(default)]
    pub dspark: Option<PathBuf>,
    #[serde(default)]
    pub dspark_exl3: Option<PathBuf>,
    #[serde(default)]
    pub mmproj: Option<PathBuf>,
    #[serde(default)]
    pub dense_requant: Option<String>,
    #[serde(default)]
    pub route_bias: Option<f32>,
    #[serde(default)]
    pub route_bias_file: Option<f32>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ServeConfig {
    #[serde(default)]
    pub host: Option<String>,
    #[serde(default)]
    pub port: Option<u16>,
    #[serde(default)]
    pub backend: BackendMode,
    #[serde(default)]
    pub log_level: Option<String>,
    #[serde(default)]
    pub default_model: Option<String>,
    #[serde(default, deserialize_with = "deserialize_preload")]
    pub preload: Vec<String>,
    #[serde(default)]
    pub embed_model: Option<PathBuf>,
    #[serde(default)]
    pub rerank_model: Option<PathBuf>,
    #[serde(default)]
    pub vram_headroom_mib: Option<usize>,
    #[serde(default)]
    pub idle_demote_secs: Option<u64>,
    #[serde(default)]
    pub idle_unload_secs: Option<u64>,
    #[serde(default)]
    pub max_running: Option<usize>,
    #[serde(default)]
    pub ui_monitor: Option<bool>,
    #[serde(default)]
    pub models: Vec<RegistryModelConfig>,
}

pub type RegistryConfig = ServeConfig;

impl ServeConfig {
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read config {}: {e}", path.display()))?;
        serde_json::from_str(&raw)
            .map_err(|e| format!("failed to parse config {}: {e}", path.display()))
    }
}

#[derive(Clone)]
struct ResolvedModelEntry {
    id: String,
    aliases: Vec<String>,
    policy: PolicyConfig,
    tokenizer_dir: Option<PathBuf>,
    loop_breaker: LoopBreakerMode,
    idle_demote_secs: u64,
    idle_unload_secs: u64,
}

struct SlotInner {
    state: ModelSlotState,
    service: Option<Arc<EngineService>>,
    pending_dispatch: usize,
    last_used_ms: u64,
    last_vram_bytes: usize,
    demote_fail_backoff_until: Option<Instant>,
    demote_fail_streak: u32,
}

fn demote_fail_backoff_duration(streak: u32) -> Duration {
    match streak {
        0 | 1 => Duration::from_secs(5),
        2 => Duration::from_secs(15),
        _ => Duration::from_secs(60),
    }
}

fn is_cancelled(cancel: Option<&Arc<AtomicBool>>) -> bool {
    cancel.is_some_and(|c| c.load(Ordering::Acquire))
}

fn cancelled_error(model_id: &str) -> ServerError {
    ServerError::ServiceUnavailable(format!(
        "request cancelled while preparing model '{model_id}'"
    ))
}

struct ModelSlot {
    entry: ResolvedModelEntry,
    cold_kv_dtype: DType,
    is_default: bool,
    inner: Mutex<SlotInner>,
    state_cv: Condvar,
    last_used_atomic: Arc<AtomicU64>,
}

impl ModelSlot {
    fn new(entry: ResolvedModelEntry, is_default: bool) -> Arc<Self> {
        let cold_kv_dtype = caldera_core::resolved_kv_dtype_for_policy(&entry.policy);
        Arc::new(Self {
            entry,
            cold_kv_dtype,
            is_default,
            inner: Mutex::new(SlotInner {
                state: ModelSlotState::Cold,
                service: None,
                pending_dispatch: 0,
                last_used_ms: 0,
                last_vram_bytes: 0,
                demote_fail_backoff_until: None,
                demote_fail_streak: 0,
            }),
            state_cv: Condvar::new(),
            last_used_atomic: Arc::new(AtomicU64::new(0)),
        })
    }

    fn effective_last_used_ms(&self, inner: &SlotInner) -> u64 {
        inner
            .last_used_ms
            .max(self.last_used_atomic.load(Ordering::Acquire))
    }

    fn active_count_locked(&self, inner: &SlotInner) -> usize {
        inner
            .pending_dispatch
            .saturating_add(inner.service.as_ref().map_or(0, |s| s.in_flight()))
    }

    fn touch_locked(&self, inner: &mut SlotInner, epoch: Instant) {
        let now = elapsed_ms(epoch);
        inner.last_used_ms = now;
        Self::clear_demote_failure_locked(inner);
        self.last_used_atomic.store(now, Ordering::Release);
    }

    fn clear_demote_failure_locked(inner: &mut SlotInner) {
        inner.demote_fail_streak = 0;
        inner.demote_fail_backoff_until = None;
    }

    fn is_demote_backed_off_locked(inner: &SlotInner, now: Instant) -> bool {
        inner
            .demote_fail_backoff_until
            .is_some_and(|until| now < until)
    }

    fn record_demote_failure(&self, now: Instant) -> Duration {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.demote_fail_streak = inner.demote_fail_streak.saturating_add(1);
        let backoff = demote_fail_backoff_duration(inner.demote_fail_streak);
        inner.demote_fail_backoff_until = Some(now + backoff);
        backoff
    }

    fn runtime_state(&self) -> ModelRuntimeState {
        let (state, svc_opt, pending, last_used_ms) = {
            let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            (
                inner.state,
                inner.service.clone(),
                inner.pending_dispatch,
                self.effective_last_used_ms(&inner),
            )
        };
        let (vram_mib, host_ram_mib, ctx_size, kv_dtype, in_flight, residency) =
            if let Some(ref svc) = svc_opt {
                let eng = svc.engine();
                let (snap, vram_b, host_ram_b, _, _, _) = eng.ui_model_metrics_nonblocking();
                let vram = if state == ModelSlotState::CoResidentVram {
                    (vram_b as u64) / (1 << 20)
                } else {
                    0
                };
                let host_ram = if state != ModelSlotState::Cold {
                    (host_ram_b as u64) / (1 << 20)
                } else {
                    0
                };
                let res = if state == ModelSlotState::CoResidentVram && eng.is_cpu_only() {
                    ModelResidency::WarmRam
                } else {
                    state.to_residency()
                };
                (
                    vram,
                    host_ram,
                    Some(snap.ctx_size),
                    Some(kv_dtype_label(snap.kv_dtype).to_string()),
                    svc.in_flight(),
                    res,
                )
            } else {
                (
                    0,
                    0,
                    Some(self.entry.policy.ctx_size),
                    Some(kv_dtype_label(self.cold_kv_dtype).to_string()),
                    0,
                    state.to_residency(),
                )
            };
        ModelRuntimeState {
            id: self.entry.id.clone(),
            residency,
            active: state == ModelSlotState::CoResidentVram,
            vram_mib,
            ram_mib: host_ram_mib,
            host_ram_mib,
            ctx_size,
            kv_dtype,
            active_requests: pending.saturating_add(in_flight),
            last_used_ms,
            aliases: self.entry.aliases.clone(),
            is_default: self.is_default,
            role: Some("llm".to_string()),
        }
    }
}

struct SlotDispatchGuard {
    slot: Arc<ModelSlot>,
}

impl Drop for SlotDispatchGuard {
    fn drop(&mut self) {
        let mut inner = self.slot.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.pending_dispatch = inner.pending_dispatch.saturating_sub(1);
        self.slot.state_cv.notify_all();
    }
}

struct SlotRollbackGuard {
    slot: Arc<ModelSlot>,
    revert_state: ModelSlotState,
    armed: bool,
}

impl SlotRollbackGuard {
    fn new(slot: Arc<ModelSlot>, revert_state: ModelSlotState) -> Self {
        Self {
            slot,
            revert_state,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for SlotRollbackGuard {
    fn drop(&mut self) {
        if self.armed {
            let mut inner = self.slot.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.state = self.revert_state;
            self.slot.state_cv.notify_all();
        }
    }
}

fn elapsed_ms(epoch: Instant) -> u64 {
    epoch.elapsed().as_millis() as u64
}

fn kv_dtype_label(dt: DType) -> &'static str {
    match dt {
        DType::NvFp4 => "nvfp4",
        DType::MxFp8 => "mxfp8",
        DType::Q8_0 => "int8",
        DType::F16 => "fp16",
        DType::Fp8E4m3 => "fp8",
        DType::Bf16 => "bf16",
        _ => "other",
    }
}

fn is_oom_engine_error(err: &EngineError) -> bool {
    let msg = err.to_string().to_ascii_lowercase();
    msg.contains("out of memory")
        || msg.contains("outofarena")
        || msg.contains("out of arena")
        || msg.contains("driver(2)")
}

fn estimate_model_min_vram_bytes(entry: &ResolvedModelEntry) -> usize {
    let path = &entry.policy.model_path;
    if is_basalt_path(path)
        && let Ok(bf) = BasaltFile::open(path)
    {
        if bf.experts_layout.is_some() {
            let mut non_expert: u64 = 0;
            for sec in bf.sections() {
                let lc = sec.name.to_ascii_lowercase();
                if !lc.contains("expert") {
                    non_expert = non_expert.saturating_add(sec.bytes);
                }
            }
            let min_arena = if non_expert > (512 << 20) {
                2u64 << 30
            } else {
                256u64 << 20
            };
            return usize::try_from(non_expert.saturating_add(min_arena)).unwrap_or(usize::MAX);
        }
        let mut gpu_bytes: u64 = 0;
        for sec in bf.sections() {
            let lc = sec.name.to_ascii_lowercase();
            if !lc.contains("embed") && !lc.contains("tok") {
                gpu_bytes = gpu_bytes.saturating_add(sec.bytes);
            }
        }
        if gpu_bytes == 0 {
            gpu_bytes = bf.header.file_bytes;
        }
        let overhead = if gpu_bytes > (1u64 << 30) {
            512u64 << 20
        } else {
            256u64 << 20
        };
        return usize::try_from(gpu_bytes.saturating_add(overhead)).unwrap_or(usize::MAX);
    }
    if is_gguf_path(path)
        && let Ok(gguf) = GgufFile::open(path)
    {
        if is_deepseek_v4_gguf(&gguf) {
            let mut dense_bytes = 0u64;
            for (name, meta) in &gguf.tensor_meta {
                if name != "token_embd.weight" {
                    dense_bytes = dense_bytes.saturating_add(meta.byte_len);
                }
            }
            let dspark_extra =
                if entry.policy.use_mtp && entry.policy.deepseek_v4.dspark_exl3.is_some() {
                    3u64 << 30
                } else {
                    0
                };
            let floor = (12u64 << 30).saturating_add(dspark_extra);
            let est = dense_bytes
                .saturating_add(4u64 << 30)
                .saturating_add(dspark_extra)
                .max(floor);
            return usize::try_from(est).unwrap_or(usize::MAX);
        }
        if HybridMoeGgufModel::is_hybrid_moe_gguf(&gguf) {
            let mut dense_bytes = 0u64;
            for (name, meta) in &gguf.tensor_meta {
                let is_expert = name.contains("_exps.");
                let is_ple = name == "per_layer_token_embd.weight";
                if !is_expert && !is_ple {
                    dense_bytes = dense_bytes.saturating_add(meta.byte_len);
                }
            }
            let overhead = 512u64 << 20;
            return usize::try_from(dense_bytes.saturating_add(overhead)).unwrap_or(usize::MAX);
        }
        let total = gguf.total_tensor_bytes();
        let overhead = if total > (1u64 << 30) {
            512u64 << 20
        } else {
            256u64 << 20
        };
        return usize::try_from(total.saturating_add(overhead)).unwrap_or(usize::MAX);
    }
    if path.is_file()
        && let Ok(meta) = std::fs::metadata(path)
    {
        return usize::try_from(meta.len().saturating_add(256u64 << 20)).unwrap_or(usize::MAX);
    }
    if path.is_dir()
        && let Ok(rd) = std::fs::read_dir(path)
    {
        let mut sum = 0u64;
        for item in rd.flatten() {
            let p = item.path();
            if p.extension().and_then(|e| e.to_str()) == Some("safetensors")
                && let Ok(meta) = item.metadata()
            {
                sum = sum.saturating_add(meta.len());
            }
        }
        if sum > 0 {
            return usize::try_from(sum.saturating_add(256u64 << 20)).unwrap_or(usize::MAX);
        }
    }
    256usize << 20
}

fn estimate_model_host_ram_bytes(entry: &ResolvedModelEntry, cpu_only: bool) -> u64 {
    let path = &entry.policy.model_path;
    let cap_override = |raw: u64| match entry.policy.max_ram_gib {
        Some(g) => raw.min(g << 30),
        None => raw,
    };
    if is_basalt_path(path)
        && let Ok(bf) = BasaltFile::open(path)
    {
        if bf.experts_layout.is_some() {
            let mut host_bytes: u64 = 0;
            for sec in bf.sections() {
                let lc = sec.name.to_ascii_lowercase();
                if lc.contains("expert")
                    || lc.contains("embed")
                    || lc.contains("tok")
                    || lc.contains("vision")
                {
                    host_bytes = host_bytes.saturating_add(sec.bytes);
                }
            }
            let overhead = if host_bytes > (4u64 << 30) {
                2u64 << 30
            } else {
                256u64 << 20
            };
            return cap_override(host_bytes.saturating_add(overhead));
        }
        if cpu_only {
            return cap_override(bf.header.file_bytes);
        }
        let mut host_bytes: u64 = 0;
        for sec in bf.sections() {
            let lc = sec.name.to_ascii_lowercase();
            if lc.contains("embed") || lc.contains("tok") {
                host_bytes = host_bytes.saturating_add(sec.bytes);
            }
        }
        return cap_override(host_bytes);
    }
    if is_gguf_path(path)
        && let Ok(gguf) = GgufFile::open(path)
    {
        if is_deepseek_v4_gguf(&gguf) {
            let token_embd_bytes = gguf
                .tensor_meta("token_embd.weight")
                .map_or(0, |m| m.byte_len);
            let mmproj_bytes = entry
                .policy
                .deepseek_v4
                .mmproj
                .as_deref()
                .and_then(|p| std::fs::metadata(p).ok())
                .map_or(0, |m| m.len());
            if let Some(ref exl3_path) = entry.policy.deepseek_v4.exl3_experts {
                let default_cap = 68u64 << 30;
                let total = match std::fs::metadata(exl3_path).ok() {
                    Some(meta) => meta
                        .len()
                        .saturating_add(token_embd_bytes)
                        .saturating_add(mmproj_bytes)
                        .saturating_add(2u64 << 30),
                    None => default_cap,
                };
                return match entry.policy.max_ram_gib {
                    Some(g) => total.min(g << 30),
                    None => total.min(default_cap),
                };
            }
            return cap_override(token_embd_bytes.saturating_add(mmproj_bytes));
        }
        if HybridMoeGgufModel::is_hybrid_moe_gguf(&gguf) {
            let mut host_bytes = 0u64;
            for (name, meta) in &gguf.tensor_meta {
                if name.contains("_exps.") || name == "per_layer_token_embd.weight" {
                    host_bytes = host_bytes.saturating_add(meta.byte_len);
                }
            }
            return cap_override(host_bytes);
        }
        if cpu_only {
            return cap_override(gguf.total_tensor_bytes());
        }
        return 0;
    }
    if cpu_only
        && path.is_file()
        && let Ok(meta) = std::fs::metadata(path)
    {
        return cap_override(meta.len());
    }
    0
}

fn host_ram_is_tight_for_warm_ram(mem: &MemSnapshot, extra_bytes: u64) -> bool {
    let avail = mem.effective_available_bytes();
    if avail > 0 && avail < extra_bytes.saturating_add(MIN_HOST_FREE_FOR_WARM_RAM_BYTES) {
        return true;
    }
    if let (Some(max_b), Some(cur_b)) = (mem.cgroup_memory_max, mem.effective_cgroup_used_bytes())
        && max_b > 0
        && cur_b.saturating_add(extra_bytes).saturating_mul(10) >= max_b.saturating_mul(9)
    {
        return true;
    }
    false
}

fn should_unload_peer_instead_of_warm_ram(
    mem: &MemSnapshot,
    peer_extra_bytes: u64,
    incoming_host_ram_bytes: u64,
) -> bool {
    let extra_host_bytes = peer_extra_bytes.saturating_add(incoming_host_ram_bytes);
    if host_ram_is_tight_for_warm_ram(mem, extra_host_bytes) {
        return true;
    }
    let avail = mem.effective_available_bytes();
    if avail == 0 {
        return false;
    }
    let headroom = if incoming_host_ram_bytes >= HEAVY_MODEL_RAM_THRESHOLD_BYTES {
        HEAVY_MODEL_SAFE_HEADROOM_BYTES
    } else {
        WARM_RAM_EVICT_HEADROOM_BYTES
    };
    avail < extra_host_bytes.saturating_add(headroom)
}

fn driver_free_vram_bytes(daemon: &DaemonRuntime) -> Option<usize> {
    if daemon.is_cpu_only() || !daemon.device().is_context_retained() {
        return None;
    }
    let rt = daemon.device().runtime().ok()?;
    let _ = rt.bind_current_thread();
    rt.free_vram().ok().map(|(free, _)| free)
}

fn build_resolved_entries(cfg: &ServeConfig) -> Result<Vec<ResolvedModelEntry>, String> {
    let mut seen_ids = HashSet::new();
    let mut out = Vec::with_capacity(cfg.models.len());
    for m in &cfg.models {
        let id = m.id.trim().to_string();
        if id.is_empty() {
            return Err("registry model id must not be empty".to_string());
        }
        if !seen_ids.insert(id.clone()) {
            return Err(format!("duplicate model id or alias '{id}' in config"));
        }
        let mut aliases = Vec::with_capacity(m.aliases.len());
        for a in &m.aliases {
            let trimmed = a.trim().to_string();
            if trimmed.is_empty() {
                continue;
            }
            if !seen_ids.insert(trimmed.clone()) {
                return Err(format!("duplicate model id or alias '{trimmed}' in config"));
            }
            aliases.push(trimmed);
        }

        let is_basalt = is_basalt_path(&m.model);
        let is_ds41 = is_deepseek_v4_path(&m.model);
        let mut policy = PolicyConfig::default_for(m.model.clone());
        policy.ctx_size = m.ctx_size.unwrap_or(if is_basalt || is_ds41 {
            policy.ctx_size
        } else {
            32_768
        });
        let kv_dtype = match m.kv_dtype.as_deref() {
            Some(s) => Some(parse_kv_dtype(s)?),
            None => None,
        };
        policy.kv_dtype = kv_dtype.unwrap_or(if is_basalt || is_ds41 {
            policy.kv_dtype
        } else {
            DType::Bf16
        });
        policy.abl_proj = m.abl_proj.clone();
        policy.lora = m.lora.clone();
        policy.trunk_overlays = m.trunk.clone();
        let resolved_lb = match m.loop_breaker.as_deref() {
            Some(s) => parse_loop_breaker(s)?,
            None => {
                if is_basalt || is_ds41 {
                    LoopBreakerMode::Nudge
                } else {
                    LoopBreakerMode::Observe
                }
            }
        };
        policy.loop_breaker = resolved_lb;
        if let Some(depth) = m.spec_depth {
            if depth > 15 {
                return Err(format!(
                    "model '{id}': spec_depth must be in 0..=15, got {depth}"
                ));
            }
            policy.spec_depth = depth;
        }
        if m.no_mtp {
            policy.use_mtp = false;
        }
        if let Some(bg) = m.allow_bg_batch_2 {
            policy.allow_bg_batch_2 = bg;
        }
        if let Some(mr) = m.max_running.or(cfg.max_running) {
            if !(1..=8).contains(&mr) {
                return Err(format!(
                    "model '{id}': max_running must be in 1..=8, got {mr}"
                ));
            }
            policy.max_running = mr;
        }
        policy.max_ram_gib = m.max_ram_gib;
        policy.backend = cfg.backend;
        if let Some(headroom) = m.vram_headroom_mib.or(cfg.vram_headroom_mib) {
            policy.vram_headroom_mib = headroom;
            policy.vram_headroom_explicit = true;
        }
        policy.park_dir = m.park_dir.clone();
        policy.idle_unload_secs = 0;
        if let Some(rb) = m.route_bias
            && !rb.is_finite()
        {
            return Err(format!("model '{id}': route_bias must be finite"));
        }
        if let Some(rbf) = m.route_bias_file
            && !rbf.is_finite()
        {
            return Err(format!("model '{id}': route_bias_file must be finite"));
        }
        policy.deepseek_v4 = DeepSeekV4Sidecars {
            exl3_experts: m.exl3_experts.clone(),
            exl3_mirror: m.exl3_mirror.clone(),
            rank: m.rank.clone(),
            engram: m.engram.clone(),
            dspark: m.dspark.clone(),
            dspark_exl3: m.dspark_exl3.clone(),
            mmproj: m.mmproj.clone(),
            dense_requant: m.dense_requant.clone(),
            route_bias: m.route_bias,
            route_bias_file: m.route_bias_file,
        };
        policy
            .deepseek_v4
            .resolve_dense_requant_q6k()
            .map_err(|e| format!("model '{id}': {e}"))?;

        let idle_demote_secs = m.idle_demote_secs.or(cfg.idle_demote_secs).unwrap_or(0);
        let idle_unload_secs = m.idle_unload_secs.or(cfg.idle_unload_secs).unwrap_or(0);

        out.push(ResolvedModelEntry {
            id,
            aliases,
            policy,
            tokenizer_dir: m.tokenizer.clone(),
            loop_breaker: resolved_lb,
            idle_demote_secs,
            idle_unload_secs,
        });
    }
    Ok(out)
}

fn demote_slot_inner(
    slot: &Arc<ModelSlot>,
    allow_unload_fallback: bool,
) -> Result<bool, ServerError> {
    let svc = {
        let mut inner = slot.inner.lock().unwrap_or_else(|e| e.into_inner());
        match inner.state {
            ModelSlotState::WarmRam => return Ok(false),
            ModelSlotState::Cold => {
                return Err(ServerError::BadRequest(format!(
                    "model '{}' is cold and cannot be demoted",
                    slot.entry.id
                )));
            }
            ModelSlotState::Loading | ModelSlotState::Demoting | ModelSlotState::Promoting => {
                return Err(ServerError::ServiceUnavailable(format!(
                    "model '{}' is currently {}",
                    slot.entry.id,
                    inner.state.as_str()
                )));
            }
            ModelSlotState::CoResidentVram => {
                let active = slot.active_count_locked(&inner);
                if active > 0 {
                    return Err(ServerError::ServiceUnavailable(format!(
                        "model '{}' has {active} active requests",
                        slot.entry.id
                    )));
                }
                let Some(svc) = inner.service.clone() else {
                    inner.state = ModelSlotState::Cold;
                    slot.state_cv.notify_all();
                    return Ok(false);
                };
                inner.last_vram_bytes = svc.engine().vram_used_bytes();
                inner.state = ModelSlotState::Demoting;
                svc
            }
        }
    };

    match svc.engine().demote_to_warm_ram() {
        Ok(freed_bytes) => {
            if let Ok(broker) = svc.engine().daemon().vram_broker()
                && let Err(err) = broker.release_all_free_slabs()
            {
                log_warn(
                    "registry",
                    &format!(
                        "failed to release free VRAM slabs after demoting model=\"{}\": {err}",
                        slot.entry.id
                    ),
                );
            }
            let host_ram_mib = (svc.engine().host_ram_used_bytes() as u64) / (1 << 20);
            {
                let mut inner = slot.inner.lock().unwrap_or_else(|e| e.into_inner());
                inner.state = ModelSlotState::WarmRam;
                ModelSlot::clear_demote_failure_locked(&mut inner);
                slot.state_cv.notify_all();
            }
            log_info(
                "registry",
                &format!(
                    "demoted model=\"{}\" freed_vram_mib={} host_ram_mib={}",
                    slot.entry.id,
                    (freed_bytes as u64) / (1 << 20),
                    host_ram_mib
                ),
            );
            let _ = purge_host_allocator();
            Ok(true)
        }
        Err(err) => {
            if allow_unload_fallback {
                let old = {
                    let mut inner = slot.inner.lock().unwrap_or_else(|e| e.into_inner());
                    inner.state = ModelSlotState::Cold;
                    inner.last_vram_bytes = 0;
                    ModelSlot::clear_demote_failure_locked(&mut inner);
                    let taken = inner.service.take();
                    slot.state_cv.notify_all();
                    taken
                };
                if let Some(old_svc) = old {
                    old_svc.mark_retired();
                    let _ = old_svc.engine().idle_release();
                    drop(old_svc);
                    let _ = purge_host_allocator();
                }
                log_info(
                    "registry",
                    &format!(
                        "demote unsupported for model=\"{}\" ({err}); unloaded to cold",
                        slot.entry.id
                    ),
                );
                Ok(true)
            } else {
                let mut inner = slot.inner.lock().unwrap_or_else(|e| e.into_inner());
                inner.state = if svc.engine().is_gpu_resident() || svc.engine().is_cpu_resident() {
                    ModelSlotState::CoResidentVram
                } else if svc.engine().is_demoted() {
                    ModelSlotState::WarmRam
                } else {
                    ModelSlotState::Cold
                };
                slot.state_cv.notify_all();
                Err(ServerError::BadRequest(err.to_string()))
            }
        }
    }
}

fn unload_slot_inner(slot: &Arc<ModelSlot>, wait_for_in_flight: bool) -> (bool, usize) {
    let old = {
        let mut inner = slot.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.state == ModelSlotState::Cold && inner.service.is_none() {
            return (false, 0);
        }
        let active = slot.active_count_locked(&inner);
        if active > 0 && !wait_for_in_flight {
            return (false, active);
        }
        inner.state = ModelSlotState::Cold;
        inner.last_vram_bytes = 0;
        ModelSlot::clear_demote_failure_locked(&mut inner);
        let taken = inner.service.take();
        slot.state_cv.notify_all();
        taken
    };
    if let Some(svc) = old {
        svc.mark_retired();
        if wait_for_in_flight {
            while svc.in_flight() > 0 {
                thread::sleep(Duration::from_millis(20));
            }
        }
        let _ = svc.engine().idle_release();
        drop(svc);
        let _ = purge_host_allocator();
        return (true, 0);
    }
    (false, 0)
}

fn all_slots_cold(slots: &HashMap<String, Arc<ModelSlot>>) -> bool {
    slots.values().all(|slot| {
        let inner = slot.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.state == ModelSlotState::Cold && inner.service.is_none()
    })
}

fn no_slots_in_vram(slots: &HashMap<String, Arc<ModelSlot>>) -> bool {
    slots.values().all(|slot| {
        let inner = slot.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.state != ModelSlotState::CoResidentVram
    })
}

fn sync_aux_vram_suppression(
    slots: &HashMap<String, Arc<ModelSlot>>,
    aux: Option<&Arc<AuxModelsHost>>,
) {
    if let Some(aux_ref) = aux {
        let _ = aux_ref.set_vram_cache_suppressed(!no_slots_in_vram(slots));
    }
}

fn is_aux_idle_due(
    aux: Option<&Arc<AuxModelsHost>>,
    slots: &HashMap<String, Arc<ModelSlot>>,
    aux_idle_unload_secs: u64,
) -> bool {
    aux_idle_unload_secs > 0
        && aux.is_some_and(|a| {
            (a.vram_cache_bytes() > 0 || (a.has_gpu_handles() && all_slots_cold(slots)))
                && a.idle_ms() >= aux_idle_unload_secs.saturating_mul(1000)
        })
        && no_slots_in_vram(slots)
}

type VramPeerBuckets = (Vec<Arc<EngineService>>, Vec<(Arc<EngineService>, usize)>);

fn release_device_if_all_cold(
    slots: &HashMap<String, Arc<ModelSlot>>,
    daemon_slot: &Mutex<Option<Arc<DaemonRuntime>>>,
    aux: Option<&Arc<AuxModelsHost>>,
) -> bool {
    if !all_slots_cold(slots) {
        return false;
    }
    let aux_released = aux.is_some_and(|a| a.release_gpu_handles());
    let daemon_opt = daemon_slot
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let dev_released = daemon_opt
        .and_then(|daemon| daemon.release_device_if_idle().ok())
        .unwrap_or(false);
    aux_released || dev_released
}

pub struct ModelRegistryService {
    entries: Vec<ResolvedModelEntry>,
    slots: Arc<HashMap<String, Arc<ModelSlot>>>,
    default_model: Option<String>,
    aux: Option<Arc<AuxModelsHost>>,
    aux_idle_unload_secs: u64,
    daemon: Arc<Mutex<Option<Arc<DaemonRuntime>>>>,
    daemon_config: DaemonRuntimeConfig,
    lifecycle_mu: Arc<Mutex<()>>,
    epoch: Instant,
    created: u64,
    idle_stop: Arc<(Mutex<bool>, Condvar)>,
    idle_thread: Mutex<Option<JoinHandle<()>>>,
}

impl ModelRegistryService {
    pub fn daemon_config_for(cfg: &ServeConfig) -> DaemonRuntimeConfig {
        let explicit_headroom = cfg
            .vram_headroom_mib
            .or_else(|| cfg.models.iter().find_map(|m| m.vram_headroom_mib));
        let headroom_mib = explicit_headroom.unwrap_or(DEFAULT_VRAM_HEADROOM_MIB);
        let headroom_bytes = headroom_mib.saturating_mul(1 << 20);
        let max_ram_gib = cfg.models.iter().filter_map(|m| m.max_ram_gib).max();
        DaemonRuntimeConfig {
            backend: cfg.backend,
            vram_broker: VramBrokerConfig {
                budget_bytes: None,
                headroom_bytes,
                slab_bytes: VRAM_BROKER_SLAB_BYTES,
                enforce_live_headroom: headroom_bytes > 0,
            },
            vram_headroom_explicit: explicit_headroom.is_some(),
            host_memory_broker: HostMemoryBrokerConfig::with_max_ram(max_ram_gib.map(|g| g << 30)),
            spawn_nvml_watcher: cfg.backend != BackendMode::Cpu && headroom_bytes > 0,
            ..DaemonRuntimeConfig::default()
        }
    }

    pub fn from_config(cfg: &ServeConfig, aux: Option<Arc<AuxModelsHost>>) -> Result<Self, String> {
        let daemon = aux.as_ref().and_then(|a| a.daemon().cloned());
        Self::from_config_with_daemon(cfg, daemon, aux)
    }

    pub fn from_config_with_daemon(
        cfg: &ServeConfig,
        daemon: Option<Arc<DaemonRuntime>>,
        aux: Option<Arc<AuxModelsHost>>,
    ) -> Result<Self, String> {
        let entries = build_resolved_entries(cfg)?;
        if entries.is_empty() && aux.is_none() {
            return Err(
                "config must declare at least one model, embed_model, or rerank_model".to_string(),
            );
        }

        let default_model = if let Some(ref def) = cfg.default_model {
            let resolved = entries
                .iter()
                .find(|e| e.id == *def || e.aliases.iter().any(|a| a == def))
                .map(|e| e.id.clone())
                .ok_or_else(|| format!("default_model '{def}' not found in config models"))?;
            Some(resolved)
        } else {
            entries.first().map(|e| e.id.clone())
        };

        let created = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(1_700_000_000);
        let epoch = Instant::now();

        let mut slots_map = HashMap::with_capacity(entries.len());
        for entry in &entries {
            let is_def = default_model.as_deref() == Some(entry.id.as_str());
            slots_map.insert(entry.id.clone(), ModelSlot::new(entry.clone(), is_def));
        }
        let slots = Arc::new(slots_map);
        let initial_daemon = daemon.or_else(|| aux.as_ref().and_then(|a| a.daemon().cloned()));
        let daemon_slot = Arc::new(Mutex::new(initial_daemon));
        let daemon_config = Self::daemon_config_for(cfg);
        let lifecycle_mu = Arc::new(Mutex::new(()));
        let idle_stop = Arc::new((Mutex::new(false), Condvar::new()));

        let aux_idle_unload_secs = cfg
            .idle_demote_secs
            .filter(|&s| s > 0)
            .or_else(|| {
                entries
                    .iter()
                    .filter(|e| e.idle_demote_secs > 0)
                    .map(|e| e.idle_demote_secs)
                    .min()
            })
            .or_else(|| cfg.idle_unload_secs.filter(|&s| s > 0))
            .unwrap_or_else(|| {
                entries
                    .iter()
                    .filter(|e| e.idle_unload_secs > 0)
                    .map(|e| e.idle_unload_secs)
                    .min()
                    .unwrap_or(0)
            });
        let any_idle = entries
            .iter()
            .any(|e| e.idle_unload_secs > 0 || e.idle_demote_secs > 0)
            || (aux.is_some() && aux_idle_unload_secs > 0);
        let idle_handle = if any_idle {
            let stop_c = Arc::clone(&idle_stop);
            let slots_c = Arc::clone(&slots);
            let lifecycle_c = Arc::clone(&lifecycle_mu);
            let daemon_c = Arc::clone(&daemon_slot);
            let aux_c = aux.clone();
            Some(thread::spawn(move || {
                let (lock, cv) = &*stop_c;
                let mut stop = lock.lock().unwrap_or_else(|e| e.into_inner());
                while !*stop {
                    let (g, _) = cv
                        .wait_timeout(stop, IDLE_SWEEPER_POLL)
                        .unwrap_or_else(|e| e.into_inner());
                    stop = g;
                    if *stop {
                        break;
                    }
                    drop(stop);

                    let now_ms = elapsed_ms(epoch);
                    let now_inst = Instant::now();
                    let mut to_unload: Vec<Arc<ModelSlot>> = Vec::new();
                    let mut to_demote: Vec<Arc<ModelSlot>> = Vec::new();
                    for slot in slots_c.values() {
                        let inner = slot.inner.lock().unwrap_or_else(|e| e.into_inner());
                        if !matches!(
                            inner.state,
                            ModelSlotState::CoResidentVram | ModelSlotState::WarmRam
                        ) {
                            continue;
                        }
                        if slot.active_count_locked(&inner) > 0 {
                            continue;
                        }
                        let idle_ms = now_ms.saturating_sub(slot.effective_last_used_ms(&inner));
                        if slot.entry.idle_unload_secs > 0
                            && idle_ms >= slot.entry.idle_unload_secs.saturating_mul(1000)
                        {
                            to_unload.push(Arc::clone(slot));
                        } else if inner.state == ModelSlotState::CoResidentVram
                            && slot.entry.idle_demote_secs > 0
                            && idle_ms >= slot.entry.idle_demote_secs.saturating_mul(1000)
                            && !ModelSlot::is_demote_backed_off_locked(&inner, now_inst)
                        {
                            to_demote.push(Arc::clone(slot));
                        }
                    }

                    let aux_idle_due =
                        is_aux_idle_due(aux_c.as_ref(), &slots_c, aux_idle_unload_secs);

                    if (!to_unload.is_empty() || !to_demote.is_empty() || aux_idle_due)
                        && let Ok(_life_guard) = lifecycle_c.try_lock()
                    {
                        let mut any_unloaded = false;
                        for slot in to_unload {
                            let still_due = {
                                let inner = slot.inner.lock().unwrap_or_else(|e| e.into_inner());
                                matches!(
                                    inner.state,
                                    ModelSlotState::CoResidentVram | ModelSlotState::WarmRam
                                ) && slot.active_count_locked(&inner) == 0
                                    && elapsed_ms(epoch)
                                        .saturating_sub(slot.effective_last_used_ms(&inner))
                                        >= slot.entry.idle_unload_secs.saturating_mul(1000)
                            };
                            if still_due {
                                let (released, _) = unload_slot_inner(&slot, false);
                                if released {
                                    any_unloaded = true;
                                    log_info(
                                        "registry",
                                        &format!("idle-unloaded model=\"{}\"", slot.entry.id),
                                    );
                                }
                            }
                        }
                        for slot in to_demote {
                            let now_check = Instant::now();
                            let still_due = {
                                let inner = slot.inner.lock().unwrap_or_else(|e| e.into_inner());
                                inner.state == ModelSlotState::CoResidentVram
                                    && slot.active_count_locked(&inner) == 0
                                    && !ModelSlot::is_demote_backed_off_locked(&inner, now_check)
                                    && elapsed_ms(epoch)
                                        .saturating_sub(slot.effective_last_used_ms(&inner))
                                        >= slot.entry.idle_demote_secs.saturating_mul(1000)
                            };
                            if still_due && let Err(err) = demote_slot_inner(&slot, false) {
                                let backoff = slot.record_demote_failure(Instant::now());
                                log_warn(
                                    "registry",
                                    &format!(
                                        "idle-demote skipped model=\"{}\" backoff_s={}: {err}",
                                        slot.entry.id,
                                        backoff.as_secs()
                                    ),
                                );
                            }
                        }
                        sync_aux_vram_suppression(&slots_c, aux_c.as_ref());
                        let aux_still_due =
                            is_aux_idle_due(aux_c.as_ref(), &slots_c, aux_idle_unload_secs);
                        if any_unloaded || aux_still_due {
                            if all_slots_cold(&slots_c) {
                                let release_aux = if aux_still_due { aux_c.as_ref() } else { None };
                                let _ =
                                    release_device_if_all_cold(&slots_c, &daemon_c, release_aux);
                            } else if aux_still_due && let Some(aux_ref) = aux_c.as_ref() {
                                let freed = aux_ref.evict_vram_cache();
                                if freed > 0
                                    && let Some(daemon) =
                                        daemon_c.lock().unwrap_or_else(|e| e.into_inner()).clone()
                                    && let Ok(broker) = daemon.vram_broker()
                                {
                                    let slab = broker.slab_bytes().max(1);
                                    let _ = broker.reclaim_free_slabs(freed.div_ceil(slab));
                                }
                            }
                        }
                    }

                    stop = lock.lock().unwrap_or_else(|e| e.into_inner());
                }
            }))
        } else {
            None
        };

        let svc = Self {
            entries,
            slots,
            default_model,
            aux,
            aux_idle_unload_secs,
            daemon: daemon_slot,
            daemon_config,
            lifecycle_mu,
            epoch,
            created,
            idle_stop,
            idle_thread: Mutex::new(idle_handle),
        };

        for preload_id in &cfg.preload {
            let target = svc
                .resolve_entry(preload_id)
                .map_err(|e| format!("preload failed: {e}"))?;
            let (_eng_svc, _guard) = svc
                .ensure_resident(&target, false, None)
                .map_err(|e| format!("preload '{}' failed: {e}", target.id))?;
        }

        Ok(svc)
    }

    pub fn daemon(&self) -> Option<Arc<DaemonRuntime>> {
        self.daemon
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn slot_state(&self, model_id: &str) -> Option<ModelSlotState> {
        let resolved = self.resolve_entry(model_id).ok()?;
        let slot = self.slots.get(&resolved.id)?;
        let inner = slot.inner.lock().unwrap_or_else(|e| e.into_inner());
        Some(inner.state)
    }

    fn get_or_init_daemon(&self) -> Result<Arc<DaemonRuntime>, ServerError> {
        let mut guard = self.daemon.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref existing) = *guard {
            return Ok(Arc::clone(existing));
        }
        let created = DaemonRuntime::new(self.daemon_config.clone())
            .map_err(|e| ServerError::Internal(format!("daemon runtime init failed: {e}")))?;
        *guard = Some(Arc::clone(&created));
        Ok(created)
    }

    pub fn model_ids(&self) -> Vec<String> {
        self.entries.iter().map(|e| e.id.clone()).collect()
    }

    pub fn resolve_model_id(&self, requested: &str) -> Result<String, ServerError> {
        self.resolve_entry(requested).map(|e| e.id)
    }

    fn resolve_entry(&self, requested: &str) -> Result<ResolvedModelEntry, ServerError> {
        let trimmed = requested.trim();
        let needle = if trimmed.is_empty() {
            self.default_model.as_deref().ok_or_else(|| {
                ServerError::NotFound("no LLM models configured in registry".to_string())
            })?
        } else {
            trimmed
        };
        self.entries
            .iter()
            .find(|e| e.id == needle || e.aliases.iter().any(|a| a == needle))
            .cloned()
            .ok_or_else(|| {
                let known: Vec<&str> = self.entries.iter().map(|e| e.id.as_str()).collect();
                ServerError::BadRequest(format!(
                    "unknown model '{needle}' (available: {})",
                    known.join(", ")
                ))
            })
    }

    fn slot_for(&self, id: &str) -> Result<Arc<ModelSlot>, ServerError> {
        self.slots
            .get(id)
            .cloned()
            .ok_or_else(|| ServerError::NotFound(format!("model '{id}' not found")))
    }

    fn pick_lru_idle_peer(&self, exclude_id: &str) -> Option<(Arc<ModelSlot>, Arc<EngineService>)> {
        let mut best: Option<(u64, Arc<ModelSlot>, Arc<EngineService>)> = None;
        for (id, slot) in self.slots.iter() {
            if id == exclude_id {
                continue;
            }
            let inner = slot.inner.lock().unwrap_or_else(|e| e.into_inner());
            if inner.state != ModelSlotState::CoResidentVram {
                continue;
            }
            if slot.active_count_locked(&inner) > 0 {
                continue;
            }
            let Some(ref svc) = inner.service else {
                continue;
            };
            let ts = slot.effective_last_used_ms(&inner);
            if best.as_ref().is_none_or(|(best_ts, _, _)| ts < *best_ts) {
                best = Some((ts, Arc::clone(slot), Arc::clone(svc)));
            }
        }
        best.map(|(_, slot, svc)| (slot, svc))
    }

    fn pick_lru_idle_warm_ram_peer(
        &self,
        exclude_id: &str,
    ) -> Option<(Arc<ModelSlot>, Option<Arc<EngineService>>)> {
        let mut best: Option<(u64, Arc<ModelSlot>, Option<Arc<EngineService>>)> = None;
        for (id, slot) in self.slots.iter() {
            if id == exclude_id {
                continue;
            }
            let inner = slot.inner.lock().unwrap_or_else(|e| e.into_inner());
            if inner.state != ModelSlotState::WarmRam {
                continue;
            }
            if slot.active_count_locked(&inner) > 0 {
                continue;
            }
            let ts = slot.effective_last_used_ms(&inner);
            if best.as_ref().is_none_or(|(best_ts, _, _)| ts < *best_ts) {
                best = Some((ts, Arc::clone(slot), inner.service.clone()));
            }
        }
        best.map(|(_, slot, svc)| (slot, svc))
    }

    fn evict_peer_warm_ram_if_tight_with_avail(
        &self,
        daemon: &Arc<DaemonRuntime>,
        target_id: &str,
        est_host_ram_bytes: u64,
        est_min_vram_bytes: u64,
        initial_avail_bytes: u64,
        recheck_live_mem: bool,
    ) -> usize {
        let heavy_model = est_host_ram_bytes >= HEAVY_MODEL_RAM_THRESHOLD_BYTES
            || est_min_vram_bytes >= HEAVY_MODEL_VRAM_THRESHOLD_BYTES;
        let needed_avail = if heavy_model {
            est_host_ram_bytes.saturating_add(HEAVY_MODEL_SAFE_HEADROOM_BYTES)
        } else {
            est_host_ram_bytes.saturating_add(WARM_RAM_EVICT_HEADROOM_BYTES)
        };
        let mut avail = initial_avail_bytes;
        if avail >= needed_avail {
            return 0;
        }
        let mut evicted = 0usize;
        while avail < needed_avail {
            let Some((peer_slot, peer_svc)) = self.pick_lru_idle_warm_ram_peer(target_id) else {
                break;
            };
            let peer_ram = peer_svc
                .as_ref()
                .map_or(0, |s| s.engine().host_ram_used_bytes() as u64);
            let (unloaded, _) = unload_slot_inner(&peer_slot, false);
            let now_cold = peer_slot
                .inner
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .state
                == ModelSlotState::Cold;
            if unloaded || now_cold {
                evicted += 1;
                log_info(
                    "registry",
                    &format!(
                        "evicted warm_ram peer model=\"{}\" to cold before loading \"{}\" peer_ram_mib={} est_ram_mib={} avail_mib={}",
                        peer_slot.entry.id,
                        target_id,
                        peer_ram / (1 << 20),
                        est_host_ram_bytes / (1 << 20),
                        avail / (1 << 20),
                    ),
                );
                if recheck_live_mem {
                    avail = read_mem_snapshot().effective_available_bytes();
                } else {
                    avail = avail.saturating_add(peer_ram);
                }
            } else {
                break;
            }
        }
        if avail < needed_avail {
            let deficit = usize::try_from(needed_avail - avail).unwrap_or(usize::MAX);
            let _ = daemon
                .host_memory_broker()
                .evict_tier_bytes(EvictionTier::WarmRamStandby, deficit);
        }
        evicted
    }

    fn evict_one_lru_idle_peer_locked(
        &self,
        exclude_id: &str,
        incoming_host_ram_bytes: u64,
    ) -> bool {
        let Some((peer_slot, peer_svc)) = self.pick_lru_idle_peer(exclude_id) else {
            return false;
        };
        let peer_extra_bytes = peer_svc.engine().warm_ram_demote_extra_bytes() as u64;
        let mem = read_mem_snapshot();
        if should_unload_peer_instead_of_warm_ram(&mem, peer_extra_bytes, incoming_host_ram_bytes) {
            let (unloaded, _) = unload_slot_inner(&peer_slot, false);
            if unloaded {
                log_info(
                    "registry",
                    &format!(
                        "evicted model=\"{}\" to cold (host RAM tight)",
                        peer_slot.entry.id
                    ),
                );
            }
            return unloaded;
        }
        match demote_slot_inner(&peer_slot, true) {
            Ok(changed) => changed,
            Err(e) => {
                log_warn(
                    "registry",
                    &format!(
                        "demote peer model=\"{}\" failed, unloading to cold: {e}",
                        peer_slot.entry.id
                    ),
                );
                let (unloaded, _) = unload_slot_inner(&peer_slot, false);
                unloaded
            }
        }
    }

    fn promote_peer_demote_extra_bytes(&self, target_id: &str) -> u64 {
        let mut total = 0u64;
        for (id, slot) in self.slots.iter() {
            if id == target_id {
                continue;
            }
            let svc_opt = {
                let inner = slot.inner.lock().unwrap_or_else(|e| e.into_inner());
                (inner.state == ModelSlotState::CoResidentVram)
                    .then(|| inner.service.clone())
                    .flatten()
            };
            if let Some(svc) = svc_opt {
                total = total.saturating_add(svc.engine().warm_ram_demote_extra_bytes() as u64);
            }
        }
        total
    }

    #[allow(clippy::too_many_arguments)]
    fn evict_peer_warm_ram_for_promote_with_avail(
        &self,
        daemon: &Arc<DaemonRuntime>,
        target_id: &str,
        needed_vram_bytes: u64,
        extra_self_ram_bytes: u64,
        peer_demote_extra_bytes: u64,
        initial_avail_bytes: u64,
        recheck_live_mem: bool,
    ) -> usize {
        let host_ram_impact = extra_self_ram_bytes.saturating_add(peer_demote_extra_bytes);
        self.evict_peer_warm_ram_if_tight_with_avail(
            daemon,
            target_id,
            host_ram_impact,
            needed_vram_bytes,
            initial_avail_bytes,
            recheck_live_mem,
        )
    }

    fn has_busy_vram_peer(&self, exclude_id: &str) -> bool {
        for (id, slot) in self.slots.iter() {
            if id == exclude_id {
                continue;
            }
            let inner = slot.inner.lock().unwrap_or_else(|e| e.into_inner());
            if inner.state == ModelSlotState::CoResidentVram && slot.active_count_locked(&inner) > 0
            {
                return true;
            }
        }
        false
    }

    fn collect_vram_peers_split(&self, exclude_id: &str) -> VramPeerBuckets {
        let mut idle = Vec::new();
        let mut busy = Vec::new();
        for (id, slot) in self.slots.iter() {
            if id == exclude_id {
                continue;
            }
            let (is_vram, is_busy, svc_opt) = {
                let inner = slot.inner.lock().unwrap_or_else(|e| e.into_inner());
                (
                    inner.state == ModelSlotState::CoResidentVram,
                    slot.active_count_locked(&inner) > 0,
                    inner.service.clone(),
                )
            };
            if is_vram && let Some(svc) = svc_opt {
                if is_busy {
                    let (snap, _, _, _, _, _) = svc.engine().ui_model_metrics_nonblocking();
                    let shrinkable = usize::try_from(snap.vram_experts_mib.saturating_mul(1 << 20))
                        .unwrap_or(usize::MAX);
                    busy.push((svc, shrinkable));
                } else {
                    idle.push(svc);
                }
            }
        }
        (idle, busy)
    }

    fn lock_lifecycle_cancellable(
        &self,
        cancel: Option<&Arc<AtomicBool>>,
        model_id: &str,
    ) -> Result<std::sync::MutexGuard<'_, ()>, ServerError> {
        let Some(flag) = cancel else {
            return Ok(self.lifecycle_mu.lock().unwrap_or_else(|e| e.into_inner()));
        };
        loop {
            if flag.load(Ordering::Acquire) {
                return Err(cancelled_error(model_id));
            }
            match self.lifecycle_mu.try_lock() {
                Ok(guard) => {
                    if flag.load(Ordering::Acquire) {
                        drop(guard);
                        return Err(cancelled_error(model_id));
                    }
                    return Ok(guard);
                }
                Err(std::sync::TryLockError::Poisoned(e)) => {
                    let guard = e.into_inner();
                    if flag.load(Ordering::Acquire) {
                        drop(guard);
                        return Err(cancelled_error(model_id));
                    }
                    return Ok(guard);
                }
                Err(std::sync::TryLockError::WouldBlock) => {
                    thread::sleep(LIFECYCLE_LOCK_POLL);
                }
            }
        }
    }

    fn ensure_vram_headroom_locked(
        &self,
        daemon: &Arc<DaemonRuntime>,
        target_id: &str,
        needed_bytes: usize,
        incoming_host_ram_bytes: u64,
        cancel: Option<&Arc<AtomicBool>>,
    ) -> Result<(), ServerError> {
        if daemon.is_cpu_only() {
            return Ok(());
        }
        if is_cancelled(cancel) {
            return Err(cancelled_error(target_id));
        }
        let Ok(broker) = daemon.vram_broker() else {
            return Ok(());
        };
        let broker_snap = broker.snapshot();
        let headroom = broker_snap.headroom_bytes;
        let desired_driver_free = needed_bytes.saturating_add(headroom);
        let slab_bytes = broker.slab_bytes();

        let broker_tight = |snap: &caldera_cuda::VramBrokerSnapshot| -> bool {
            if snap.budget_bytes == 0 {
                return false;
            }
            let max_slabs = broker.max_slabs();
            let used_slabs = snap
                .total_leased_slabs()
                .saturating_add(snap.transient_slabs);
            let avail_slabs = max_slabs.saturating_sub(used_slabs);
            avail_slabs == 0
        };

        let driver_short = || -> usize {
            driver_free_vram_bytes(daemon)
                .map(|free| desired_driver_free.saturating_sub(free))
                .unwrap_or(0)
        };

        let release_free = || {
            if driver_short() > 0
                && broker.snapshot().free_physical_slabs > 0
                && let Err(err) = broker.release_all_free_slabs()
            {
                log_warn(
                    "registry",
                    &format!("failed to release free VRAM slabs for \"{target_id}\": {err}"),
                );
            }
        };

        release_free();
        if driver_short() == 0 && !broker_tight(&broker.snapshot()) {
            return Ok(());
        }

        let (idle_peers, _) = self.collect_vram_peers_split(target_id);
        let deficit = driver_short();
        if !idle_peers.is_empty() && (deficit > 0 || broker_tight(&broker.snapshot())) {
            let shrink_target = deficit.max(slab_bytes);
            let mut shrunk_total = 0usize;
            for peer in idle_peers {
                if is_cancelled(cancel) {
                    return Err(cancelled_error(target_id));
                }
                if shrunk_total >= shrink_target && !broker_tight(&broker.snapshot()) {
                    break;
                }
                let rem = shrink_target.saturating_sub(shrunk_total).max(slab_bytes);
                match peer.engine().shrink_vram_for_peer(rem) {
                    Ok(freed) => {
                        shrunk_total = shrunk_total.saturating_add(freed);
                    }
                    Err(err) => {
                        log_warn(
                            "registry",
                            &format!("idle peer VRAM shrink failed for \"{target_id}\": {err}"),
                        );
                    }
                }
            }
            release_free();
        }

        while driver_short() > 0 || broker_tight(&broker.snapshot()) {
            if is_cancelled(cancel) {
                return Err(cancelled_error(target_id));
            }
            if !self.evict_one_lru_idle_peer_locked(target_id, incoming_host_ram_bytes) {
                break;
            }
            release_free();
        }

        if driver_short() == 0 && !broker_tight(&broker.snapshot()) {
            return Ok(());
        }

        let wait_for_busy_peers = |deadline: Instant| -> Result<bool, ServerError> {
            loop {
                if is_cancelled(cancel) {
                    return Err(cancelled_error(target_id));
                }
                while driver_short() > 0 || broker_tight(&broker.snapshot()) {
                    if !self.evict_one_lru_idle_peer_locked(target_id, incoming_host_ram_bytes) {
                        break;
                    }
                    release_free();
                }
                if driver_short() == 0 && !broker_tight(&broker.snapshot()) {
                    return Ok(true);
                }
                if !self.has_busy_vram_peer(target_id) {
                    return Ok(false);
                }
                if Instant::now() >= deadline {
                    log_warn(
                        "registry",
                        &format!(
                            "busy peer holds required VRAM for model=\"{target_id}\" after {}s wait; failing fast",
                            BUSY_PEER_WAIT_TIMEOUT.as_secs()
                        ),
                    );
                    return Err(ServerError::ServiceUnavailable(format!(
                        "insufficient VRAM for model '{target_id}' while another model is serving active requests"
                    )));
                }
                thread::sleep(BUSY_PEER_WAIT_POLL);
            }
        };

        let (_, busy_peers) = self.collect_vram_peers_split(target_id);
        if !busy_peers.is_empty() {
            let short_now = driver_short();
            let aux_freeable = self.aux.as_ref().map_or(0, |a| a.vram_cache_bytes());
            let busy_shrinkable = busy_peers
                .iter()
                .map(|(_, b)| *b)
                .fold(0usize, usize::saturating_add);
            let tight_now = broker_tight(&broker.snapshot());
            let can_satisfy_without_evict = short_now
                <= aux_freeable.saturating_add(busy_shrinkable)
                && (!tight_now || aux_freeable >= slab_bytes || busy_shrinkable >= slab_bytes);

            if !can_satisfy_without_evict {
                let deadline = Instant::now() + BUSY_PEER_WAIT_TIMEOUT;
                if wait_for_busy_peers(deadline)? {
                    return Ok(());
                }
            } else {
                if let Some(ref aux) = self.aux
                    && aux.evict_vram_cache() > 0
                {
                    release_free();
                }
                if driver_short() == 0 && !broker_tight(&broker.snapshot()) {
                    return Ok(());
                }
                let shrink_target = driver_short().max(slab_bytes);
                let mut shrunk_total = 0usize;
                for (peer, _) in busy_peers {
                    if is_cancelled(cancel) {
                        return Err(cancelled_error(target_id));
                    }
                    if shrunk_total >= shrink_target && !broker_tight(&broker.snapshot()) {
                        break;
                    }
                    let rem = shrink_target.saturating_sub(shrunk_total).max(slab_bytes);
                    match peer.engine().shrink_vram_for_peer(rem) {
                        Ok(freed) => {
                            shrunk_total = shrunk_total.saturating_add(freed);
                        }
                        Err(err) => {
                            log_warn(
                                "registry",
                                &format!("busy peer VRAM shrink failed for \"{target_id}\": {err}"),
                            );
                        }
                    }
                }
                release_free();
                if (driver_short() > 0 || broker_tight(&broker.snapshot()))
                    && self.has_busy_vram_peer(target_id)
                {
                    let deadline = Instant::now() + BUSY_PEER_WAIT_TIMEOUT;
                    if wait_for_busy_peers(deadline)? {
                        return Ok(());
                    }
                }
            }
        }

        if (driver_short() > 0 || broker_tight(&broker.snapshot()))
            && let Some(ref aux) = self.aux
            && aux.evict_vram_cache() > 0
            && let Err(err) = broker.release_all_free_slabs()
        {
            log_warn(
                "registry",
                &format!("failed to release free VRAM slabs after aux eviction: {err}"),
            );
        }
        Ok(())
    }

    fn ensure_resident(
        &self,
        entry: &ResolvedModelEntry,
        reserve_dispatch: bool,
        cancel: Option<&Arc<AtomicBool>>,
    ) -> Result<(Arc<EngineService>, Option<SlotDispatchGuard>), ServerError> {
        let slot = self.slot_for(&entry.id)?;

        loop {
            if is_cancelled(cancel) {
                return Err(cancelled_error(&entry.id));
            }
            {
                let mut inner = slot.inner.lock().unwrap_or_else(|e| e.into_inner());
                while inner.state.is_transitioning() {
                    if is_cancelled(cancel) {
                        return Err(cancelled_error(&entry.id));
                    }
                    let (g, _) = slot
                        .state_cv
                        .wait_timeout(inner, STATE_CV_WAIT_POLL)
                        .unwrap_or_else(|e| e.into_inner());
                    inner = g;
                }
                if is_cancelled(cancel) {
                    return Err(cancelled_error(&entry.id));
                }
                if inner.state == ModelSlotState::CoResidentVram
                    && let Some(ref svc) = inner.service
                {
                    let svc = Arc::clone(svc);
                    slot.touch_locked(&mut inner, self.epoch);
                    let guard = if reserve_dispatch {
                        inner.pending_dispatch = inner.pending_dispatch.saturating_add(1);
                        Some(SlotDispatchGuard {
                            slot: Arc::clone(&slot),
                        })
                    } else {
                        None
                    };
                    return Ok((svc, guard));
                }
            }

            let _life_guard = self.lock_lifecycle_cancellable(cancel, &entry.id)?;
            let action = {
                let mut inner = slot.inner.lock().unwrap_or_else(|e| e.into_inner());
                if is_cancelled(cancel) {
                    return Err(cancelled_error(&entry.id));
                }
                match inner.state {
                    ModelSlotState::CoResidentVram => {
                        if let Some(ref svc) = inner.service {
                            let svc = Arc::clone(svc);
                            slot.touch_locked(&mut inner, self.epoch);
                            let guard = if reserve_dispatch {
                                inner.pending_dispatch = inner.pending_dispatch.saturating_add(1);
                                Some(SlotDispatchGuard {
                                    slot: Arc::clone(&slot),
                                })
                            } else {
                                None
                            };
                            return Ok((svc, guard));
                        }
                        inner.state = ModelSlotState::Loading;
                        None
                    }
                    ModelSlotState::WarmRam => {
                        if let Some(svc) = inner.service.clone() {
                            inner.state = ModelSlotState::Promoting;
                            Some((svc, inner.last_vram_bytes))
                        } else {
                            inner.state = ModelSlotState::Loading;
                            None
                        }
                    }
                    ModelSlotState::Cold => {
                        inner.state = ModelSlotState::Loading;
                        None
                    }
                    ModelSlotState::Loading
                    | ModelSlotState::Demoting
                    | ModelSlotState::Promoting => continue,
                }
            };

            if let Some((svc, last_vram_bytes)) = action {
                return self.promote_slot_locked(
                    &slot,
                    svc,
                    last_vram_bytes,
                    reserve_dispatch,
                    cancel,
                );
            }
            return self.cold_load_slot_locked(&slot, entry, reserve_dispatch, cancel);
        }
    }

    fn promote_slot_locked(
        &self,
        slot: &Arc<ModelSlot>,
        svc: Arc<EngineService>,
        last_vram_bytes: usize,
        reserve_dispatch: bool,
        cancel: Option<&Arc<AtomicBool>>,
    ) -> Result<(Arc<EngineService>, Option<SlotDispatchGuard>), ServerError> {
        let mut rollback = SlotRollbackGuard::new(Arc::clone(slot), ModelSlotState::WarmRam);
        if is_cancelled(cancel) {
            return Err(cancelled_error(&slot.entry.id));
        }
        let daemon = Arc::clone(svc.engine().daemon());
        let needed_bytes = if last_vram_bytes > 0 {
            last_vram_bytes
        } else {
            estimate_model_min_vram_bytes(&slot.entry)
        };
        let extra_self_ram = estimate_model_host_ram_bytes(&slot.entry, daemon.is_cpu_only())
            .saturating_sub(svc.engine().host_ram_used_bytes() as u64);
        let peer_demote_extra = self.promote_peer_demote_extra_bytes(&slot.entry.id);
        let live_avail = read_mem_snapshot().effective_available_bytes();
        self.evict_peer_warm_ram_for_promote_with_avail(
            &daemon,
            &slot.entry.id,
            needed_bytes as u64,
            extra_self_ram,
            peer_demote_extra,
            live_avail,
            true,
        );
        if is_cancelled(cancel) {
            return Err(cancelled_error(&slot.entry.id));
        }
        if let Err(err) = self.ensure_vram_headroom_locked(
            &daemon,
            &slot.entry.id,
            needed_bytes,
            extra_self_ram,
            cancel,
        ) {
            sync_aux_vram_suppression(&self.slots, self.aux.as_ref());
            return Err(err);
        }
        if is_cancelled(cancel) {
            sync_aux_vram_suppression(&self.slots, self.aux.as_ref());
            return Err(cancelled_error(&slot.entry.id));
        }
        if let Some(ref aux) = self.aux
            && aux.set_vram_cache_suppressed(true) > 0
            && let Ok(broker) = daemon.vram_broker()
            && let Err(err) = broker.release_all_free_slabs()
        {
            log_warn(
                "registry",
                &format!("failed to release free VRAM slabs for aux suppression: {err}"),
            );
        }

        let t0 = Instant::now();
        let mut promote_res = svc.engine().promote_from_warm_ram();
        let mut oom_retries = 0usize;
        let max_oom_retries = self.slots.len().saturating_add(1);
        while let Err(ref err) = promote_res
            && is_oom_engine_error(err)
            && oom_retries < max_oom_retries
        {
            if is_cancelled(cancel) {
                sync_aux_vram_suppression(&self.slots, self.aux.as_ref());
                return Err(cancelled_error(&slot.entry.id));
            }
            let freed_peer = self.evict_one_lru_idle_peer_locked(&slot.entry.id, extra_self_ram);
            let freed_aux =
                !freed_peer && self.aux.as_ref().is_some_and(|a| a.evict_vram_cache() > 0);
            if !freed_peer && !freed_aux {
                break;
            }
            if let Ok(broker) = daemon.vram_broker() {
                let _ = broker.release_all_free_slabs();
            }
            oom_retries += 1;
            promote_res = svc.engine().promote_from_warm_ram();
        }

        let restored_bytes = promote_res.map_err(|e| {
            if let Ok(broker) = daemon.vram_broker()
                && let Err(err) = broker.release_all_free_slabs()
            {
                log_warn(
                    "registry",
                    &format!(
                        "failed to release free VRAM slabs after failed promote model=\"{}\": {err}",
                        slot.entry.id
                    ),
                );
            }
            sync_aux_vram_suppression(&self.slots, self.aux.as_ref());
            log_warn(
                "registry",
                &format!("promote failed model=\"{}\": {e}", slot.entry.id),
            );
            if is_oom_engine_error(&e) {
                ServerError::ServiceUnavailable(format!(
                    "insufficient VRAM to promote model '{}': {e}",
                    slot.entry.id
                ))
            } else {
                ServerError::Internal(format!("failed to promote model '{}': {e}", slot.entry.id))
            }
        })?;

        let vram_now = svc.engine().vram_used_bytes();
        let guard = {
            let mut inner = slot.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.state = ModelSlotState::CoResidentVram;
            inner.last_vram_bytes = vram_now;
            slot.touch_locked(&mut inner, self.epoch);
            let g = if reserve_dispatch {
                inner.pending_dispatch = inner.pending_dispatch.saturating_add(1);
                Some(SlotDispatchGuard {
                    slot: Arc::clone(slot),
                })
            } else {
                None
            };
            slot.state_cv.notify_all();
            g
        };
        rollback.disarm();
        log_info(
            "registry",
            &format!(
                "promoted model=\"{}\" restored_mib={} vram_mib={} promote_ms={:.1}",
                slot.entry.id,
                (restored_bytes as u64) / (1 << 20),
                (vram_now as u64) / (1 << 20),
                t0.elapsed().as_secs_f64() * 1000.0
            ),
        );
        Ok((svc, guard))
    }

    fn cold_load_slot_locked(
        &self,
        slot: &Arc<ModelSlot>,
        entry: &ResolvedModelEntry,
        reserve_dispatch: bool,
        cancel: Option<&Arc<AtomicBool>>,
    ) -> Result<(Arc<EngineService>, Option<SlotDispatchGuard>), ServerError> {
        let mut rollback = SlotRollbackGuard::new(Arc::clone(slot), ModelSlotState::Cold);
        if is_cancelled(cancel) {
            return Err(cancelled_error(&entry.id));
        }
        let t0 = Instant::now();

        let codec = load_chat_codec(&entry.policy.model_path, entry.tokenizer_dir.as_deref())
            .map_err(|e| {
                log_warn(
                    "registry",
                    &format!("codec load failed model=\"{}\": {e}", entry.id),
                );
                ServerError::Internal(format!("failed to load codec for '{}': {e}", entry.id))
            })?;
        if is_cancelled(cancel) {
            return Err(cancelled_error(&entry.id));
        }

        let daemon = self.get_or_init_daemon()?;
        let est_host_ram_bytes = estimate_model_host_ram_bytes(entry, daemon.is_cpu_only());
        let min_vram_bytes = if daemon.is_cpu_only() {
            0
        } else {
            estimate_model_min_vram_bytes(entry)
        };
        let live_avail = read_mem_snapshot().effective_available_bytes();
        self.evict_peer_warm_ram_if_tight_with_avail(
            &daemon,
            &entry.id,
            est_host_ram_bytes,
            min_vram_bytes as u64,
            live_avail,
            true,
        );
        if is_cancelled(cancel) {
            return Err(cancelled_error(&entry.id));
        }
        if !daemon.is_cpu_only() {
            if let Err(err) = self.ensure_vram_headroom_locked(
                &daemon,
                &entry.id,
                min_vram_bytes,
                est_host_ram_bytes,
                cancel,
            ) {
                sync_aux_vram_suppression(&self.slots, self.aux.as_ref());
                return Err(err);
            }
            if is_cancelled(cancel) {
                sync_aux_vram_suppression(&self.slots, self.aux.as_ref());
                return Err(cancelled_error(&entry.id));
            }
            if let Some(ref aux) = self.aux
                && aux.set_vram_cache_suppressed(true) > 0
                && let Ok(broker) = daemon.vram_broker()
                && let Err(err) = broker.release_all_free_slabs()
            {
                log_warn(
                    "registry",
                    &format!("failed to release free VRAM slabs for aux suppression: {err}"),
                );
            }
        }
        let load_burst_dur = if est_host_ram_bytes >= HEAVY_MODEL_RAM_THRESHOLD_BYTES {
            Duration::from_secs(30)
        } else {
            Duration::from_secs(5)
        };
        daemon
            .host_memory_broker()
            .notify_model_load_burst(load_burst_dur);

        let mut engine_res =
            CalderaEngine::load_with_daemon(entry.policy.clone(), Arc::clone(&daemon));
        let mut oom_retries = 0usize;
        let max_oom_retries = self.slots.len().saturating_add(1);
        while !daemon.is_cpu_only()
            && let Err(ref err) = engine_res
            && is_oom_engine_error(err)
            && oom_retries < max_oom_retries
        {
            if is_cancelled(cancel) {
                sync_aux_vram_suppression(&self.slots, self.aux.as_ref());
                return Err(cancelled_error(&entry.id));
            }
            let freed_peer = self.evict_one_lru_idle_peer_locked(&entry.id, est_host_ram_bytes);
            let freed_aux =
                !freed_peer && self.aux.as_ref().is_some_and(|a| a.evict_vram_cache() > 0);
            if !freed_peer && !freed_aux {
                break;
            }
            if let Ok(broker) = daemon.vram_broker() {
                let _ = broker.release_all_free_slabs();
            }
            daemon
                .host_memory_broker()
                .notify_model_load_burst(load_burst_dur);
            oom_retries += 1;
            engine_res = CalderaEngine::load_with_daemon(entry.policy.clone(), Arc::clone(&daemon));
        }

        let engine = Arc::new(engine_res.map_err(|e| {
            sync_aux_vram_suppression(&self.slots, self.aux.as_ref());
            log_warn(
                "registry",
                &format!("model load failed model=\"{}\": {e}", entry.id),
            );
            if is_oom_engine_error(&e) {
                ServerError::ServiceUnavailable(format!(
                    "insufficient VRAM to load model '{}': {e}",
                    entry.id
                ))
            } else {
                ServerError::Internal(format!("failed to load model '{}': {e}", entry.id))
            }
        })?);
        daemon
            .host_memory_broker()
            .notify_model_load_burst(Duration::from_secs(5));

        let load_s = t0.elapsed().as_secs_f64();
        let info = engine.startup_info();
        let vram_bytes = engine.vram_used_bytes();
        let load_gb = info.load_bytes as f64 / 1e9;
        let load_gb_s = if load_s > 0.0 && info.load_bytes > 0 {
            load_gb / load_s
        } else {
            0.0
        };
        let resident_peers = self
            .slots
            .iter()
            .filter(|(id, s)| {
                id.as_str() != entry.id
                    && s.inner.lock().unwrap_or_else(|e| e.into_inner()).state
                        == ModelSlotState::CoResidentVram
            })
            .count();
        log_info(
            "registry",
            &format!(
                "loaded model=\"{}\" co_resident_peers={} load_gb={:.2} load_s={:.3} load_gb_s={:.2} vram_split_mib=weights:{}/experts:{}/kv:{}/free:{}",
                entry.id,
                resident_peers,
                load_gb,
                load_s,
                load_gb_s,
                info.vram_weights_mib,
                info.vram_experts_mib,
                info.vram_kv_mib,
                info.vram_free_mib,
            ),
        );

        let service = Arc::new(
            EngineService::new_with_served_name(
                engine,
                codec,
                entry.loop_breaker,
                Some(entry.id.clone()),
            )
            .with_aux(self.aux.clone())
            .with_activity_clock(self.epoch, Arc::clone(&slot.last_used_atomic)),
        );

        let guard = {
            let mut inner = slot.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.service = Some(Arc::clone(&service));
            inner.state = ModelSlotState::CoResidentVram;
            inner.last_vram_bytes = vram_bytes;
            slot.touch_locked(&mut inner, self.epoch);
            let g = if reserve_dispatch {
                inner.pending_dispatch = inner.pending_dispatch.saturating_add(1);
                Some(SlotDispatchGuard {
                    slot: Arc::clone(slot),
                })
            } else {
                None
            };
            slot.state_cv.notify_all();
            g
        };
        rollback.disarm();
        Ok((service, guard))
    }

    fn pick_control_target_slot(
        &self,
        requested: Option<&str>,
    ) -> Result<Arc<ModelSlot>, ServerError> {
        if let Some(m) = requested.map(str::trim).filter(|s| !s.is_empty()) {
            let entry = self.resolve_entry(m)?;
            return self.slot_for(&entry.id);
        }
        if let Some(ref def_id) = self.default_model
            && let Some(slot) = self.slots.get(def_id)
        {
            let inner = slot.inner.lock().unwrap_or_else(|e| e.into_inner());
            if matches!(
                inner.state,
                ModelSlotState::CoResidentVram | ModelSlotState::WarmRam
            ) {
                return Ok(Arc::clone(slot));
            }
        }
        let mut best_vram: Option<(u64, Arc<ModelSlot>)> = None;
        let mut best_warm: Option<(u64, Arc<ModelSlot>)> = None;
        for slot in self.slots.values() {
            let inner = slot.inner.lock().unwrap_or_else(|e| e.into_inner());
            let ts = slot.effective_last_used_ms(&inner);
            match inner.state {
                ModelSlotState::CoResidentVram
                    if best_vram.as_ref().is_none_or(|(b, _)| ts >= *b) =>
                {
                    best_vram = Some((ts, Arc::clone(slot)));
                }
                ModelSlotState::WarmRam if best_warm.as_ref().is_none_or(|(b, _)| ts >= *b) => {
                    best_warm = Some((ts, Arc::clone(slot)));
                }
                _ => {}
            }
        }
        best_vram.or(best_warm).map(|(_, s)| s).ok_or_else(|| {
            ServerError::ServiceUnavailable("no active LLM model loaded".to_string())
        })
    }

    fn loaded_service_for_profile(
        &self,
        requested: Option<&str>,
    ) -> Result<Arc<EngineService>, ServerError> {
        let slot = self.pick_control_target_slot(requested)?;
        let inner = slot.inner.lock().unwrap_or_else(|e| e.into_inner());
        match (inner.state, inner.service.as_ref()) {
            (ModelSlotState::CoResidentVram | ModelSlotState::WarmRam, Some(svc)) => {
                Ok(Arc::clone(svc))
            }
            _ => Err(ServerError::ServiceUnavailable(format!(
                "model '{}' is not loaded",
                slot.entry.id
            ))),
        }
    }

    fn control_service_for_locked(
        &self,
        requested: Option<&str>,
    ) -> Result<Arc<EngineService>, ServerError> {
        let slot = self.pick_control_target_slot(requested)?;
        let (state, svc_opt, last_vram) = {
            let mut inner = slot.inner.lock().unwrap_or_else(|e| e.into_inner());
            match inner.state {
                ModelSlotState::CoResidentVram => {
                    (inner.state, inner.service.clone(), inner.last_vram_bytes)
                }
                ModelSlotState::WarmRam => {
                    let svc = inner.service.clone();
                    let lv = inner.last_vram_bytes;
                    if svc.is_some() {
                        inner.state = ModelSlotState::Promoting;
                    }
                    (ModelSlotState::WarmRam, svc, lv)
                }
                _ => (inner.state, None, 0),
            }
        };
        match (state, svc_opt) {
            (ModelSlotState::CoResidentVram, Some(svc)) => Ok(svc),
            (ModelSlotState::WarmRam, Some(svc)) => {
                let (promoted, _) = self.promote_slot_locked(&slot, svc, last_vram, false, None)?;
                Ok(promoted)
            }
            _ => Err(ServerError::ServiceUnavailable(format!(
                "model '{}' is not loaded",
                slot.entry.id
            ))),
        }
    }

    fn current_vram_used_free_mib(&self) -> (u64, u64) {
        if let Some(daemon) = self.daemon() {
            if daemon.is_cpu_only() {
                return (0, 0);
            }
            if daemon.device().is_context_retained()
                && let Ok(rt) = daemon.device().runtime()
            {
                let _ = rt.bind_current_thread();
                if let Ok((free, total)) = rt.free_vram() {
                    return (
                        (total.saturating_sub(free) as u64) / (1 << 20),
                        (free as u64) / (1 << 20),
                    );
                }
            }
        }
        self.aux
            .as_ref()
            .map(|a| a.vram_used_free_mib())
            .unwrap_or((0, 0))
    }

    fn current_vram_total_mib(&self) -> u64 {
        if let Some(daemon) = self.daemon() {
            if daemon.is_cpu_only() {
                return 0;
            }
            if daemon.device().is_context_retained()
                && let Ok(rt) = daemon.device().runtime()
            {
                return (rt.info.vram_total as u64) / (1 << 20);
            }
        }
        self.aux.as_ref().map(|a| a.vram_total_mib()).unwrap_or(0)
    }

    fn model_slots_telemetry(&self) -> Vec<ModelSlotTelemetry> {
        self.entries
            .iter()
            .filter_map(|e| self.slots.get(&e.id))
            .map(|slot| ModelSlotTelemetry::from_runtime_state(&slot.runtime_state()))
            .collect()
    }
}

impl Drop for ModelRegistryService {
    fn drop(&mut self) {
        {
            let (lock, cv) = &*self.idle_stop;
            *lock.lock().unwrap_or_else(|e| e.into_inner()) = true;
            cv.notify_all();
        }
        if let Some(handle) = self
            .idle_thread
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            let _ = handle.join();
        }
        let _life_guard = self.lifecycle_mu.lock().unwrap_or_else(|e| e.into_inner());
        for slot in self.slots.values() {
            let _ = unload_slot_inner(slot, true);
        }
        sync_aux_vram_suppression(&self.slots, self.aux.as_ref());
        let _ = release_device_if_all_cold(&self.slots, &self.daemon, self.aux.as_ref());
    }
}

impl InferenceService for ModelRegistryService {
    fn served_model_name(&self) -> Option<String> {
        None
    }

    fn resolve_model_name(&self, requested: &str) -> Option<String> {
        self.resolve_entry(requested).ok().map(|e| e.id)
    }

    fn list_models(&self) -> Vec<ModelDescriptor> {
        let mut out: Vec<ModelDescriptor> = self
            .entries
            .iter()
            .map(|e| ModelDescriptor {
                id: e.id.clone(),
                created: self.created,
                owned_by: "caldera".to_string(),
            })
            .collect();
        if let Some(ref aux) = self.aux {
            out.extend(aux.list_models());
        }
        out
    }

    fn telemetry(&self) -> TelemetryMetadata {
        let mut best_model: Option<(u64, String, f32)> = None;
        let mut total_ram_mib = self
            .aux
            .as_ref()
            .map(|a| (a.pinned_host_bytes() as u64) / (1 << 20))
            .unwrap_or(0);
        let mut total_active_reqs = 0usize;
        let mut total_loop_events = 0u64;
        let mut total_vmm_mapped_mib = 0u64;
        let mut total_vmm_total_mib = 0u64;
        let mut max_fb_reads = 0u64;
        let mut max_fb_ms = 0.0f64;

        for entry in &self.entries {
            let Some(slot) = self.slots.get(&entry.id) else {
                continue;
            };
            let (state, svc_opt, pending, last_ms) = {
                let inner = slot.inner.lock().unwrap_or_else(|e| e.into_inner());
                (
                    inner.state,
                    inner.service.clone(),
                    inner.pending_dispatch,
                    slot.effective_last_used_ms(&inner),
                )
            };
            total_active_reqs = total_active_reqs.saturating_add(pending);
            if let Some(ref svc) = svc_opt {
                total_active_reqs = total_active_reqs.saturating_add(svc.in_flight());
                let eng = svc.engine();
                total_ram_mib =
                    total_ram_mib.saturating_add((eng.host_ram_used_bytes() as u64) / (1 << 20));
                let tel = svc.telemetry();
                total_loop_events = total_loop_events.saturating_add(tel.loop_breaker_events);
                total_vmm_mapped_mib = total_vmm_mapped_mib.saturating_add(tel.host_vmm_mapped_mib);
                total_vmm_total_mib = total_vmm_total_mib.saturating_add(tel.host_vmm_total_mib);
                max_fb_reads = max_fb_reads.max(tel.disk_fallback_reads);
                max_fb_ms = max_fb_ms.max(tel.disk_fallback_ms);
                if state == ModelSlotState::CoResidentVram
                    && best_model.as_ref().is_none_or(|(ts, _, _)| last_ms >= *ts)
                {
                    best_model = Some((last_ms, entry.id.clone(), tel.expert_hit_pct));
                }
            }
        }

        let (disk_fallback_reads, disk_fallback_ms) = if let Some(d) = self.daemon() {
            let st = d.shared_bell().stats();
            (
                st.disk_fallbacks.max(max_fb_reads),
                ((st.disk_fallback_ns as f64) / 1e6).max(max_fb_ms),
            )
        } else {
            (max_fb_reads, max_fb_ms)
        };

        let (vram_used_mib, vram_free_mib) = self.current_vram_used_free_mib();
        let (active_model, expert_hit_pct) = best_model
            .map(|(_, id, hit)| (id, hit))
            .unwrap_or_else(|| (String::new(), 0.0));

        TelemetryMetadata {
            active_model,
            vram_used_mib,
            vram_free_mib,
            ram_pool_mib: total_ram_mib,
            host_vmm_mapped_mib: total_vmm_mapped_mib,
            host_vmm_total_mib: total_vmm_total_mib,
            disk_fallback_reads,
            disk_fallback_ms,
            expert_hit_pct,
            active_requests: total_active_reqs,
            loop_breaker_events: total_loop_events,
        }
    }

    fn control_telemetry(&self) -> ControlTelemetryResponse {
        let base = self.telemetry();
        let models = self.model_slots_telemetry();
        let (vram_broker, host_memory_broker, gpu_scheduler) = self
            .daemon()
            .map(|d| {
                let (vb, hb, gs) = daemon_snapshot_to_telemetry(&d.snapshot());
                (Some(vb), Some(hb), Some(gs))
            })
            .unwrap_or((None, None, None));
        ControlTelemetryResponse {
            active_model: base.active_model,
            vram_used_mib: base.vram_used_mib,
            vram_free_mib: base.vram_free_mib,
            ram_pool_mib: base.ram_pool_mib,
            host_vmm_mapped_mib: base.host_vmm_mapped_mib,
            host_vmm_total_mib: base.host_vmm_total_mib,
            disk_fallback_reads: base.disk_fallback_reads,
            disk_fallback_ms: base.disk_fallback_ms,
            expert_hit_pct: base.expert_hit_pct,
            active_requests: base.active_requests,
            loop_breaker_events: base.loop_breaker_events,
            models,
            vram_broker,
            host_memory_broker,
            gpu_scheduler,
        }
    }

    fn swap_abl4(&self, mut req: SwapAbl4Request) -> Result<ControlAck, ServerError> {
        let _life_guard = self.lifecycle_mu.lock().unwrap_or_else(|e| e.into_inner());
        let target = req.model.take();
        let svc = self.control_service_for_locked(target.as_deref())?;
        svc.swap_abl4(req)
    }

    fn swap_lora(&self, mut req: SwapLoraRequest) -> Result<ControlAck, ServerError> {
        let _life_guard = self.lifecycle_mu.lock().unwrap_or_else(|e| e.into_inner());
        let target = req.model.take();
        let svc = self.control_service_for_locked(target.as_deref())?;
        svc.swap_lora(req)
    }

    fn set_debug_taps(&self, mut req: DebugTapConfig) -> Result<DebugTapStatus, ServerError> {
        let _life_guard = self.lifecycle_mu.lock().unwrap_or_else(|e| e.into_inner());
        let target = req.model.take();
        let svc = self.control_service_for_locked(target.as_deref())?;
        svc.set_debug_taps(req)
    }

    fn get_debug_taps(&self) -> DebugTapStatus {
        self.get_debug_taps_for(None)
    }

    fn get_debug_taps_for(&self, model: Option<&str>) -> DebugTapStatus {
        let Ok(slot) = self.pick_control_target_slot(model) else {
            return DebugTapStatus::default();
        };
        let svc = slot
            .inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .service
            .clone();
        svc.map(|s| s.get_debug_taps()).unwrap_or_default()
    }

    fn get_profile_detail(
        &self,
        model: Option<&str>,
    ) -> Result<ProfileControlResponse, ServerError> {
        let svc = self.loaded_service_for_profile(model)?;
        svc.get_profile_detail(None)
    }

    fn set_profile_control(
        &self,
        mut req: ProfileControlRequest,
    ) -> Result<ProfileControlResponse, ServerError> {
        let target = req.model.take();
        let svc = self.loaded_service_for_profile(target.as_deref())?;
        svc.set_profile_control(req)
    }

    fn idle_release(&self) -> Result<IdleReleaseAck, ServerError> {
        self.idle_release_model(None)
    }

    fn idle_release_model(&self, model: Option<&str>) -> Result<IdleReleaseAck, ServerError> {
        if let Some(m) = model.map(str::trim).filter(|s| !s.is_empty()) {
            return self.unload_model(m);
        }
        let _life_guard = self.lifecycle_mu.lock().unwrap_or_else(|e| e.into_inner());
        let mut any_released = false;
        let mut any_was_loaded = false;
        let mut total_busy = 0usize;
        for entry in &self.entries {
            let Some(slot) = self.slots.get(&entry.id) else {
                continue;
            };
            let is_loaded = {
                let inner = slot.inner.lock().unwrap_or_else(|e| e.into_inner());
                inner.state != ModelSlotState::Cold || inner.service.is_some()
            };
            if is_loaded {
                any_was_loaded = true;
            }
            let (released, busy) = unload_slot_inner(slot, false);
            if released {
                any_released = true;
                log_info(
                    "registry",
                    &format!("released model=\"{}\" on control request", entry.id),
                );
            }
            total_busy = total_busy.saturating_add(busy);
        }
        let dev_released = if total_busy == 0 {
            release_device_if_all_cold(&self.slots, &self.daemon, self.aux.as_ref())
        } else {
            false
        };
        sync_aux_vram_suppression(&self.slots, self.aux.as_ref());
        let (vram_used_mib, _) = self.current_vram_used_free_mib();
        Ok(IdleReleaseAck {
            released: any_released || dev_released,
            already_released: !any_was_loaded && !dev_released && total_busy == 0,
            active_requests: total_busy,
            vram_used_mib,
        })
    }

    fn generate(&self, mut req: GenerationRequest) -> Result<GenerationStream, ServerError> {
        let entry = self.resolve_entry(&req.model)?;
        req.model = entry.id.clone();
        let (service, _dispatch_guard) = self.ensure_resident(&entry, true, Some(&req.cancel))?;
        if req.cancel.load(Ordering::Acquire) {
            return Err(cancelled_error(&entry.id));
        }
        service.generate(req)
    }

    fn embeddings(&self, req: EmbeddingsRequest) -> Result<EmbeddingsResponse, ServerError> {
        let Some(ref aux) = self.aux else {
            return Err(ServerError::NotFound(
                "embeddings model is not loaded".to_string(),
            ));
        };
        aux.embeddings(req)
    }

    fn rerank(&self, req: RerankRequest) -> Result<RerankResponse, ServerError> {
        let Some(ref aux) = self.aux else {
            return Err(ServerError::NotFound(
                "reranker model is not loaded".to_string(),
            ));
        };
        aux.rerank(req)
    }

    fn cancel_request(&self, request_id: &str) -> bool {
        let mut cancelled = false;
        for slot in self.slots.values() {
            let svc = slot
                .inner
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .service
                .clone();
            if let Some(s) = svc
                && s.cancel_request(request_id)
            {
                cancelled = true;
            }
        }
        cancelled
    }

    fn models_state(&self) -> Vec<ModelRuntimeState> {
        let mut out: Vec<ModelRuntimeState> = self
            .entries
            .iter()
            .filter_map(|e| self.slots.get(&e.id))
            .map(|slot| slot.runtime_state())
            .collect();
        if let Some(ref aux) = self.aux {
            out.extend(aux.model_runtime_states());
        }
        out
    }

    fn ui_state(&self) -> ServiceUiSnapshot {
        let telemetry = self.telemetry();
        let models = self.models_state();
        let mem = read_mem_snapshot();
        let mut all_slots: Vec<SlotState> = Vec::new();
        let mut vram_weights_mib = 0u64;
        let mut vram_experts_mib = 0u64;
        let mut vram_kv_mib = 0u64;
        let mut vram_total_mib = self.current_vram_total_mib();

        for entry in &self.entries {
            let Some(slot) = self.slots.get(&entry.id) else {
                continue;
            };
            let (state, svc_opt) = {
                let inner = slot.inner.lock().unwrap_or_else(|e| e.into_inner());
                (inner.state, inner.service.clone())
            };
            if state != ModelSlotState::CoResidentVram {
                continue;
            }
            if let Some(svc) = svc_opt {
                let ui = svc.ui_state_with_aux(false);
                if vram_total_mib == 0 {
                    vram_total_mib = ui.hardware.vram_total_mib;
                }
                vram_weights_mib = vram_weights_mib.saturating_add(ui.hardware.vram_weights_mib);
                vram_experts_mib = vram_experts_mib.saturating_add(ui.hardware.vram_experts_mib);
                vram_kv_mib = vram_kv_mib.saturating_add(ui.hardware.vram_kv_mib);
                all_slots.extend(ui.slots);
            }
        }

        if let Some(ref aux) = self.aux {
            let aux_vram_mib = (aux.vram_cache_bytes() as u64) / (1 << 20);
            vram_weights_mib = vram_weights_mib.saturating_add(aux_vram_mib);
        }

        if vram_total_mib == 0 {
            vram_total_mib = telemetry
                .vram_used_mib
                .saturating_add(telemetry.vram_free_mib);
        }

        let hardware = HardwareMemoryState {
            vram_total_mib,
            vram_used_mib: telemetry.vram_used_mib,
            vram_free_mib: telemetry.vram_free_mib,
            vram_weights_mib,
            vram_experts_mib,
            vram_kv_mib,
            ram_total_mib: mem.mem_total_bytes / (1 << 20),
            ram_available_mib: mem.effective_available_bytes() / (1 << 20),
            ram_pool_mib: telemetry.ram_pool_mib,
            cgroup_limit_mib: mem.cgroup_memory_max.map(|v| v / (1 << 20)),
            zfs_arc_mib: mem.zfs_arc_size_bytes.map(|v| v / (1 << 20)),
        };
        let (vram_broker, host_memory_broker, gpu_scheduler) = self
            .daemon()
            .map(|d| {
                let (vb, hb, gs) = daemon_snapshot_to_telemetry(&d.snapshot());
                (Some(vb), Some(hb), Some(gs))
            })
            .unwrap_or((None, None, None));
        ServiceUiSnapshot {
            telemetry,
            models,
            slots: all_slots,
            hardware,
            vram_broker,
            host_memory_broker,
            gpu_scheduler,
        }
    }

    fn load_model(&self, model_id: &str) -> Result<ModelRuntimeState, ServerError> {
        let entry = self.resolve_entry(model_id)?;
        let (_svc, _guard) = self.ensure_resident(&entry, false, None)?;
        let slot = self.slot_for(&entry.id)?;
        Ok(slot.runtime_state())
    }

    fn unload_model(&self, model_id: &str) -> Result<IdleReleaseAck, ServerError> {
        let trimmed = model_id.trim();
        if trimmed.is_empty() {
            return self.idle_release();
        }
        let entry = self.resolve_entry(trimmed)?;
        let slot = self.slot_for(&entry.id)?;
        let _life_guard = self.lifecycle_mu.lock().unwrap_or_else(|e| e.into_inner());
        let was_loaded = {
            let inner = slot.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.state != ModelSlotState::Cold || inner.service.is_some()
        };
        if !was_loaded {
            let (used, _) = self.current_vram_used_free_mib();
            return Ok(IdleReleaseAck {
                released: false,
                already_released: true,
                active_requests: 0,
                vram_used_mib: used,
            });
        }
        let (released, busy) = unload_slot_inner(&slot, false);
        if released {
            log_info(
                "registry",
                &format!("unloaded model=\"{}\" on control request", entry.id),
            );
            let release_aux =
                if is_aux_idle_due(self.aux.as_ref(), &self.slots, self.aux_idle_unload_secs) {
                    self.aux.as_ref()
                } else {
                    None
                };
            let _ = release_device_if_all_cold(&self.slots, &self.daemon, release_aux);
            sync_aux_vram_suppression(&self.slots, self.aux.as_ref());
        }
        let (used, _) = self.current_vram_used_free_mib();
        Ok(IdleReleaseAck {
            released,
            already_released: !released && busy == 0,
            active_requests: busy,
            vram_used_mib: used,
        })
    }

    fn demote_model(&self, model_id: &str) -> Result<ModelRuntimeState, ServerError> {
        let entry = self.resolve_entry(model_id)?;
        let slot = self.slot_for(&entry.id)?;
        let _life_guard = self.lifecycle_mu.lock().unwrap_or_else(|e| e.into_inner());
        let res = demote_slot_inner(&slot, false);
        sync_aux_vram_suppression(&self.slots, self.aux.as_ref());
        let _ = res?;
        Ok(slot.runtime_state())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use caldera_codec::ChatMessage;
    use caldera_cuda::CudaRuntime;
    use caldera_models::muse_glimmer::{
        make_synthetic_muse_glimmer, write_synthetic_muse_glimmer_basalt,
    };
    use caldera_models::{Qwen4Config, write_synthetic_qwen4_basalt};
    use caldera_server::{GenerationEvent, ToolChoice};
    use serde_json::json;

    fn write_tiny_hf_tokenizer_dir(dir: &Path) {
        std::fs::create_dir_all(dir).unwrap();
        let mut vocab = serde_json::Map::new();
        let mut id = 0usize;
        for byte in 0x20u8..=0x7eu8 {
            let sym = if byte == b' ' {
                "\u{0120}".to_string()
            } else {
                (byte as char).to_string()
            };
            vocab.insert(sym, json!(id));
            id += 1;
        }
        vocab.insert("\u{010a}".to_string(), json!(id));
        id += 1;
        let specials = ["<|im_start|>", "<|im_end|>", "<|endoftext|>"];
        let added: Vec<serde_json::Value> = specials
            .iter()
            .enumerate()
            .map(|(i, tok)| {
                json!({
                    "id": id + i,
                    "content": tok,
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": true
                })
            })
            .collect();
        let tok_json = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added,
            "normalizer": null,
            "pre_tokenizer": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": true,
                "use_regex": false
            },
            "post_processor": null,
            "decoder": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": true,
                "use_regex": false
            },
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": "",
                "end_of_word_suffix": "",
                "fuse_unk": false,
                "byte_fallback": false,
                "ignore_merges": false,
                "vocab": vocab,
                "merges": []
            }
        });
        std::fs::write(
            dir.join("tokenizer.json"),
            serde_json::to_vec(&tok_json).unwrap(),
        )
        .unwrap();
    }

    #[test]
    fn registry_parses_config_resolves_aliases_and_rejects_unknown_model() {
        let raw = r#"{
            "host": "127.0.0.1",
            "port": 8090,
            "default_model": "mistral-5-nano",
            "idle_demote_secs": 120,
            "idle_unload_secs": 3600,
            "models": [
                {
                    "id": "mistral-5-nano",
                    "aliases": ["mistral5"],
                    "model": "/path/to/mistral-5-nano/Mistral-5-Nano-Preview-MXFP4.basalt",
                    "ctx_size": 1048576,
                    "kv_dtype": "fp8"
                },
                {
                    "id": "muse-glimmer-1.5-30b",
                    "aliases": ["glimmer"],
                    "model": "/path/to/muse-glimmer/Muse-Glimmer-1.5-30B-NVFP4.basalt",
                    "ctx_size": 524288,
                    "kv_dtype": "nvfp4",
                    "idle_demote_secs": 45
                },
                {
                    "id": "qwen4-35b-a3b",
                    "aliases": ["qwen4"],
                    "model": "/path/to/qwen4/Qwen4-35B-A3B-STQ.basalt",
                    "ctx_size": 262144,
                    "kv_dtype": "int8"
                }
            ]
        }"#;
        let cfg: ServeConfig = serde_json::from_str(raw).unwrap();
        assert!(cfg.preload.is_empty());
        assert_eq!(cfg.idle_demote_secs, Some(120));
        assert_eq!(cfg.models[1].idle_demote_secs, Some(45));

        let svc = ModelRegistryService::from_config(&cfg, None).unwrap();

        let ids: Vec<String> = svc.list_models().into_iter().map(|m| m.id).collect();
        assert_eq!(
            ids,
            vec!["mistral-5-nano", "muse-glimmer-1.5-30b", "qwen4-35b-a3b"]
        );
        assert_eq!(svc.resolve_model_id("").unwrap(), "mistral-5-nano");
        assert_eq!(svc.resolve_model_id("mistral5").unwrap(), "mistral-5-nano");
        assert_eq!(
            svc.resolve_model_id("glimmer").unwrap(),
            "muse-glimmer-1.5-30b"
        );
        assert_eq!(svc.resolve_model_id("qwen4").unwrap(), "qwen4-35b-a3b");
        assert!(svc.resolve_model_id("nonexistent").is_err());
        assert_eq!(svc.served_model_name(), None);
        assert!(svc.idle_release().unwrap().already_released);
        assert_eq!(svc.models_state().len(), 3);
        assert_eq!(svc.ui_state().models.len(), 3);
        assert!(!svc.cancel_request("nonexistent-req"));
        assert!(svc.unload_model("mistral-5-nano").unwrap().already_released);
        assert_eq!(svc.slot_state("mistral5"), Some(ModelSlotState::Cold));
        assert!(svc.demote_model("mistral-5-nano").is_err());

        let tel = svc.control_telemetry();
        assert_eq!(tel.models.len(), 3);
        assert_eq!(tel.models[0].id, "mistral-5-nano");
        assert_eq!(tel.models[0].state, "cold");
        assert!(tel.models[0].is_default);
        assert_eq!(tel.models[0].aliases, vec!["mistral5"]);
        assert!(!tel.models[1].is_default);
        assert_eq!(tel.models[1].aliases, vec!["glimmer"]);

        let legacy_preload: ServeConfig = serde_json::from_str(
            r#"{
                "preload": "m1",
                "models": [
                    { "id": "m1", "model": "/path/to/m1.basalt" },
                    { "id": "m2", "model": "/path/to/m2.basalt" }
                ]
            }"#,
        )
        .unwrap();
        assert_eq!(legacy_preload.preload, vec!["m1"]);

        let multi_preload: ServeConfig = serde_json::from_str(
            r#"{
                "preload": ["m1", "m2"],
                "idle_demote_secs": 30,
                "models": [
                    { "id": "m1", "model": "/path/to/m1.basalt" },
                    { "id": "m2", "model": "/path/to/m2.basalt" }
                ]
            }"#,
        )
        .unwrap();
        assert_eq!(multi_preload.preload, vec!["m1", "m2"]);
        assert_eq!(multi_preload.idle_demote_secs, Some(30));

        let null_preload: ServeConfig = serde_json::from_str(
            r#"{
                "preload": null,
                "models": [
                    { "id": "m1", "model": "/path/to/m1.basalt" }
                ]
            }"#,
        )
        .unwrap();
        assert!(null_preload.preload.is_empty());
    }

    #[test]
    fn registry_concurrent_resolve_idle_release_and_telemetry_stress() {
        let raw = r#"{
            "default_model": "m1",
            "models": [
                { "id": "m1", "aliases": ["a1"], "model": "/path/to/m1.basalt" },
                { "id": "m2", "aliases": ["a2"], "model": "/path/to/m2.basalt" }
            ]
        }"#;
        let cfg: ServeConfig = serde_json::from_str(raw).unwrap();
        let svc = Arc::new(ModelRegistryService::from_config(&cfg, None).unwrap());
        let mut threads = Vec::new();
        for tid in 0..6 {
            let s = Arc::clone(&svc);
            threads.push(thread::spawn(move || {
                for _ in 0..50 {
                    if tid % 3 == 0 {
                        assert_eq!(s.resolve_model_id("a1").unwrap(), "m1");
                        assert_eq!(s.resolve_model_id("a2").unwrap(), "m2");
                    } else if tid % 3 == 1 {
                        let ack = s.idle_release().unwrap();
                        assert!(ack.already_released);
                    } else {
                        let ui = s.ui_state();
                        assert_eq!(ui.models.len(), 2);
                    }
                }
            }));
        }
        for t in threads {
            t.join().unwrap();
        }
    }

    #[tokio::test]
    async fn registry_multi_model_coresident_demote_promote_idle_and_model_scoped_controls() {
        let Ok(probe_rt) = CudaRuntime::new(0) else {
            return;
        };
        if probe_rt.info.cc_major != 12 {
            return;
        }
        drop(probe_rt);

        let dir = std::env::temp_dir().join(format!(
            "caldera-registry-coresident-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let tok_dir = dir.join("tok");
        write_tiny_hf_tokenizer_dir(&tok_dir);
        let park_dir = dir.join("park");
        std::fs::create_dir_all(&park_dir).unwrap();

        let q4_path = dir.join("qwen4_synth.basalt");
        let q4_cfg = Qwen4Config::synthetic_tiny();
        write_synthetic_qwen4_basalt(&q4_path, &q4_cfg, 0x5177_656e_3400_0099).unwrap();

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

        let cfg_val = json!({
            "default_model": "qwen4-synth",
            "preload": ["qwen4-synth"],
            "models": [
                {
                    "id": "qwen4-synth",
                    "aliases": ["q4"],
                    "model": q4_path,
                    "tokenizer": tok_dir,
                    "ctx_size": 512,
                    "park_dir": park_dir,
                    "vram_headroom_mib": 256
                },
                {
                    "id": "glimmer-synth",
                    "aliases": ["mg"],
                    "model": mg_path,
                    "tokenizer": tok_dir,
                    "ctx_size": 512,
                    "park_dir": park_dir,
                    "vram_headroom_mib": 256,
                    "idle_demote_secs": 1
                }
            ]
        });
        let cfg: ServeConfig = serde_json::from_value(cfg_val).unwrap();
        let svc = Arc::new(
            ModelRegistryService::from_config_with_daemon(&cfg, Some(Arc::clone(&daemon)), None)
                .unwrap(),
        );

        assert_eq!(
            svc.slot_state("qwen4-synth"),
            Some(ModelSlotState::CoResidentVram)
        );
        assert_eq!(svc.slot_state("glimmer-synth"), Some(ModelSlotState::Cold));

        let loaded_mg = svc.load_model("mg").unwrap();
        assert_eq!(loaded_mg.id, "glimmer-synth");
        assert_eq!(loaded_mg.residency, ModelResidency::CoResidentVram);
        assert_eq!(
            svc.slot_state("qwen4-synth"),
            Some(ModelSlotState::CoResidentVram)
        );
        assert_eq!(
            svc.slot_state("glimmer-synth"),
            Some(ModelSlotState::CoResidentVram)
        );

        let tel_both = svc.control_telemetry();
        assert_eq!(tel_both.models.len(), 2);
        assert_eq!(tel_both.models[0].state, "co_resident_vram");
        assert_eq!(tel_both.models[1].state, "co_resident_vram");
        assert!(tel_both.vram_broker.is_some());
        assert!(tel_both.host_memory_broker.is_some());
        assert!(tel_both.gpu_scheduler.is_some());

        let make_req = |model: &str, req_id: &str| GenerationRequest {
            model: model.to_string(),
            messages: vec![ChatMessage::user("hello world".to_string())],
            images: Vec::new(),
            tools: Vec::new(),
            prompt_tools: Vec::new(),
            tool_choice: ToolChoice::Auto,
            keep_tool_prefix: false,
            max_tokens: Some(4),
            temperature: Some(0.0),
            top_p: Some(1.0),
            min_p: None,
            top_k: None,
            seed: Some(7),
            presence_penalty: None,
            frequency_penalty: None,
            repetition_penalty: None,
            stop_sequences: Vec::new(),
            enable_thinking: false,
            reasoning_effort: None,
            json_schema: None,
            stream: false,
            cancel: Arc::new(AtomicBool::new(false)),
            request_id: req_id.to_string(),
        };

        let mut rx_q4 = svc.generate(make_req("q4", "req-q4")).unwrap();
        let mut rx_mg = svc.generate(make_req("mg", "req-mg")).unwrap();
        let mut q4_done = false;
        let mut mg_done = false;
        while let Some(ev) = rx_q4.recv().await {
            if matches!(ev, GenerationEvent::Done(_)) {
                q4_done = true;
            }
        }
        while let Some(ev) = rx_mg.recv().await {
            if matches!(ev, GenerationEvent::Done(_)) {
                mg_done = true;
            }
        }
        assert!(q4_done);
        assert!(mg_done);

        let tap_q4 = svc
            .set_debug_taps(DebugTapConfig {
                model: Some("q4".to_string()),
                enabled: true,
                layers: vec![0],
                capture_hidden: true,
                capture_router_logits: false,
                capture_final_logits: true,
            })
            .unwrap();
        assert!(tap_q4.enabled);
        assert!(svc.get_debug_taps_for(Some("qwen4-synth")).enabled);
        assert!(!svc.get_debug_taps_for(Some("glimmer-synth")).enabled);

        let demoted = svc.demote_model("glimmer-synth").unwrap();
        assert_eq!(demoted.residency, ModelResidency::WarmRam);
        assert_eq!(demoted.vram_mib, 0);
        assert_eq!(
            svc.slot_state("glimmer-synth"),
            Some(ModelSlotState::WarmRam)
        );
        assert_eq!(
            svc.slot_state("qwen4-synth"),
            Some(ModelSlotState::CoResidentVram)
        );

        let tel_warm = svc.control_telemetry();
        assert_eq!(tel_warm.models[0].state, "co_resident_vram");
        assert_eq!(tel_warm.models[1].state, "warm_ram");

        let mut rx_promo = svc
            .generate(make_req("glimmer-synth", "req-promo"))
            .unwrap();
        let mut promo_done = false;
        while let Some(ev) = rx_promo.recv().await {
            if matches!(ev, GenerationEvent::Done(_)) {
                promo_done = true;
            }
        }
        assert!(promo_done);
        assert_eq!(
            svc.slot_state("glimmer-synth"),
            Some(ModelSlotState::CoResidentVram)
        );

        let deadline = Instant::now() + Duration::from_secs(4);
        while Instant::now() < deadline {
            if svc.slot_state("glimmer-synth") == Some(ModelSlotState::WarmRam) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        assert_eq!(
            svc.slot_state("glimmer-synth"),
            Some(ModelSlotState::WarmRam),
            "idle_demote_secs=1 must demote idle glimmer-synth to WarmRam"
        );
        assert_eq!(
            svc.slot_state("qwen4-synth"),
            Some(ModelSlotState::CoResidentVram)
        );

        let ack_mg = svc.idle_release_model(Some("glimmer-synth")).unwrap();
        assert!(ack_mg.released);
        assert_eq!(svc.slot_state("glimmer-synth"), Some(ModelSlotState::Cold));
        assert_eq!(
            svc.slot_state("qwen4-synth"),
            Some(ModelSlotState::CoResidentVram)
        );

        let ack_all = svc.idle_release().unwrap();
        assert!(ack_all.released);
        assert_eq!(svc.slot_state("qwen4-synth"), Some(ModelSlotState::Cold));

        drop(svc);
        drop(daemon);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn registry_evicts_peer_warm_ram_when_ram_tight_before_load() {
        use caldera_hal::HostEvictionCallback;
        use std::sync::atomic::AtomicUsize;

        struct MockWarmStandby(AtomicUsize);
        impl HostEvictionCallback for MockWarmStandby {
            fn current_bytes(&self) -> usize {
                self.0.load(Ordering::Acquire)
            }
            fn evict_bytes(&self, target_bytes: usize) -> usize {
                let cur = self.0.load(Ordering::Acquire);
                let take = cur.min(target_bytes);
                self.0.store(cur - take, Ordering::Release);
                take
            }
        }

        let daemon = DaemonRuntime::new(DaemonRuntimeConfig {
            backend: BackendMode::Cpu,
            host_memory_broker: HostMemoryBrokerConfig::manual(),
            spawn_nvml_watcher: false,
            spawn_sleep_monitor: false,
            ..DaemonRuntimeConfig::default()
        })
        .unwrap();

        let cfg: ServeConfig = serde_json::from_value(json!({
            "backend": "cpu",
            "default_model": "heavy-moe",
            "models": [
                { "id": "heavy-moe", "model": "/nonexistent/heavy.basalt" },
                { "id": "peer-old", "model": "/nonexistent/peer_old.basalt" },
                { "id": "peer-new", "model": "/nonexistent/peer_new.basalt" }
            ]
        }))
        .unwrap();
        let svc =
            ModelRegistryService::from_config_with_daemon(&cfg, Some(Arc::clone(&daemon)), None)
                .unwrap();

        {
            let old_slot = svc.slot_for("peer-old").unwrap();
            let mut inner = old_slot.inner.lock().unwrap();
            inner.state = ModelSlotState::WarmRam;
            inner.last_used_ms = 100;
        }
        {
            let new_slot = svc.slot_for("peer-new").unwrap();
            let mut inner = new_slot.inner.lock().unwrap();
            inner.state = ModelSlotState::WarmRam;
            inner.last_used_ms = 200;
        }

        let warm_shadow = Arc::new(MockWarmStandby(AtomicUsize::new(18 << 30)));
        let _cid = daemon.host_memory_broker().register_client(
            EvictionTier::WarmRamStandby,
            "peer-old:warm_dense",
            warm_shadow.clone(),
        );

        let kept = svc.evict_peer_warm_ram_if_tight_with_avail(
            &daemon,
            "heavy-moe",
            2 << 30,
            2 << 30,
            64 << 30,
            false,
        );
        assert_eq!(kept, 0);
        assert_eq!(svc.slot_state("peer-old"), Some(ModelSlotState::WarmRam));
        assert_eq!(svc.slot_state("peer-new"), Some(ModelSlotState::WarmRam));
        assert_eq!(warm_shadow.current_bytes(), 18 << 30);

        let evicted = svc.evict_peer_warm_ram_if_tight_with_avail(
            &daemon,
            "heavy-moe",
            48 << 30,
            8 << 30,
            54 << 30,
            false,
        );
        assert_eq!(evicted, 2);
        assert_eq!(svc.slot_state("peer-old"), Some(ModelSlotState::Cold));
        assert_eq!(svc.slot_state("peer-new"), Some(ModelSlotState::Cold));
        assert_eq!(warm_shadow.current_bytes(), 0);
    }

    #[test]
    fn registry_max_running_config_defaults_inherits_and_validates() {
        let cfg: ServeConfig = serde_json::from_value(json!({
            "max_running": 4,
            "models": [
                { "id": "m-inherit", "model": "/nonexistent/a.gguf" },
                { "id": "m-override", "model": "/nonexistent/b.gguf", "max_running": 6 }
            ]
        }))
        .unwrap();
        let entries = build_resolved_entries(&cfg).unwrap();
        assert_eq!(entries[0].policy.max_running, 4);
        assert_eq!(entries[1].policy.max_running, 6);

        let default_cfg: ServeConfig = serde_json::from_value(json!({
            "models": [{ "id": "m-def", "model": "/nonexistent/c.gguf" }]
        }))
        .unwrap();
        let def_entries = build_resolved_entries(&default_cfg).unwrap();
        assert_eq!(def_entries[0].policy.max_running, 2);

        for bad in [0usize, 9usize] {
            let bad_cfg: ServeConfig = serde_json::from_value(json!({
                "models": [{ "id": "m-bad", "model": "/nonexistent/d.gguf", "max_running": bad }]
            }))
            .unwrap();
            assert!(build_resolved_entries(&bad_cfg).is_err());
        }
    }

    #[test]
    fn registry_unloads_peer_instead_of_warm_ram_for_heavy_model_switch() {
        let mem_74g = MemSnapshot {
            mem_total_bytes: 93 << 30,
            mem_available_bytes: 74 << 30,
            ..Default::default()
        };
        assert!(should_unload_peer_instead_of_warm_ram(
            &mem_74g,
            17 << 30,
            50 << 30,
        ));
        assert!(!should_unload_peer_instead_of_warm_ram(
            &mem_74g,
            17 << 30,
            2 << 30,
        ));
        let mem_30g = MemSnapshot {
            mem_total_bytes: 93 << 30,
            mem_available_bytes: 30 << 30,
            ..Default::default()
        };
        assert!(should_unload_peer_instead_of_warm_ram(
            &mem_30g,
            17 << 30,
            2 << 30,
        ));
    }

    #[test]
    fn registry_no_slots_in_vram_tracks_slot_states() {
        let raw = r#"{
            "default_model": "m1",
            "models": [
                { "id": "m1", "model": "/nonexistent/m1.basalt" },
                { "id": "m2", "model": "/nonexistent/m2.basalt" }
            ]
        }"#;
        let cfg: ServeConfig = serde_json::from_str(raw).unwrap();
        let svc = ModelRegistryService::from_config(&cfg, None).unwrap();
        assert!(no_slots_in_vram(&svc.slots));

        {
            let mut inner = svc.slots["m1"].inner.lock().unwrap();
            inner.state = ModelSlotState::CoResidentVram;
        }
        assert!(!no_slots_in_vram(&svc.slots));

        {
            let mut inner = svc.slots["m1"].inner.lock().unwrap();
            inner.state = ModelSlotState::WarmRam;
        }
        assert!(no_slots_in_vram(&svc.slots));
    }

    #[test]
    fn registry_resolve_model_name_returns_canonical_id_for_aliases_and_default() {
        let raw = r#"{
            "default_model": "mistral-5-nano",
            "models": [
                { "id": "mistral-5-nano", "aliases": ["mistral5", "m5"], "model": "/nonexistent/m5.basalt" },
                { "id": "muse-glimmer-1.5-30b", "aliases": ["glimmer"], "model": "/nonexistent/mg.basalt" },
                { "id": "qwen4-35b-a3b", "aliases": ["qwen4"], "model": "/nonexistent/q4.basalt" }
            ]
        }"#;
        let cfg: ServeConfig = serde_json::from_str(raw).unwrap();
        let svc = ModelRegistryService::from_config(&cfg, None).unwrap();

        assert_eq!(svc.served_model_name(), None);
        assert_eq!(
            svc.resolve_model_name("mistral5").as_deref(),
            Some("mistral-5-nano")
        );
        assert_eq!(
            svc.resolve_model_name("m5").as_deref(),
            Some("mistral-5-nano")
        );
        assert_eq!(
            svc.resolve_model_name("glimmer").as_deref(),
            Some("muse-glimmer-1.5-30b")
        );
        assert_eq!(
            svc.resolve_model_name("qwen4").as_deref(),
            Some("qwen4-35b-a3b")
        );
        assert_eq!(
            svc.resolve_model_name("").as_deref(),
            Some("mistral-5-nano")
        );
        assert_eq!(svc.resolve_model_name("does-not-exist"), None);
    }

    #[test]
    fn registry_cancelled_ensure_resident_aborts_without_evicting_loaded_peer() {
        let raw = r#"{
            "backend": "cpu",
            "default_model": "m1",
            "models": [
                { "id": "m1", "model": "/nonexistent/m1.basalt" },
                { "id": "m2", "model": "/nonexistent/m2.basalt" }
            ]
        }"#;
        let cfg: ServeConfig = serde_json::from_str(raw).unwrap();
        let svc = Arc::new(ModelRegistryService::from_config(&cfg, None).unwrap());

        {
            let mut inner = svc.slots["m1"].inner.lock().unwrap();
            inner.state = ModelSlotState::CoResidentVram;
        }
        {
            let mut inner = svc.slots["m2"].inner.lock().unwrap();
            inner.state = ModelSlotState::Loading;
        }

        let entry_m2 = svc.resolve_entry("m2").unwrap();
        let cancel_now = Arc::new(AtomicBool::new(true));
        let res_immediate = svc.ensure_resident(&entry_m2, true, Some(&cancel_now));
        assert!(matches!(
            res_immediate,
            Err(ServerError::ServiceUnavailable(_))
        ));
        assert_eq!(svc.slot_state("m1"), Some(ModelSlotState::CoResidentVram));

        let cancel_delayed = Arc::new(AtomicBool::new(false));
        let cancel_trigger = Arc::clone(&cancel_delayed);
        let svc_waiter = Arc::clone(&svc);
        let entry_waiter = entry_m2.clone();
        let waiter = thread::spawn(move || {
            svc_waiter.ensure_resident(&entry_waiter, true, Some(&cancel_delayed))
        });

        thread::sleep(Duration::from_millis(80));
        cancel_trigger.store(true, Ordering::Release);
        let waiter_res = waiter.join().unwrap();
        assert!(matches!(
            waiter_res,
            Err(ServerError::ServiceUnavailable(_))
        ));
        assert_eq!(svc.slot_state("m1"), Some(ModelSlotState::CoResidentVram));
        assert_eq!(svc.slot_state("m2"), Some(ModelSlotState::Loading));

        {
            let mut inner = svc.slots["m2"].inner.lock().unwrap();
            inner.state = ModelSlotState::Cold;
            svc.slots["m2"].state_cv.notify_all();
        }
        let life_guard = svc.lifecycle_mu.lock().unwrap();
        let cancel_contended = Arc::new(AtomicBool::new(false));
        let cancel_contended_trigger = Arc::clone(&cancel_contended);
        let svc_contended = Arc::clone(&svc);
        let contended_waiter = thread::spawn(move || {
            svc_contended.ensure_resident(&entry_m2, true, Some(&cancel_contended))
        });
        thread::sleep(Duration::from_millis(60));
        cancel_contended_trigger.store(true, Ordering::Release);
        let contended_res = contended_waiter.join().unwrap();
        drop(life_guard);
        assert!(matches!(
            contended_res,
            Err(ServerError::ServiceUnavailable(_))
        ));
        assert_eq!(svc.slot_state("m1"), Some(ModelSlotState::CoResidentVram));
        assert_eq!(svc.slot_state("m2"), Some(ModelSlotState::Cold));
    }

    #[test]
    fn registry_demote_failure_exponential_backoff_and_reset_on_touch() {
        let raw = r#"{
            "default_model": "m1",
            "idle_demote_secs": 1,
            "models": [
                { "id": "m1", "model": "/nonexistent/m1.basalt" }
            ]
        }"#;
        let cfg: ServeConfig = serde_json::from_str(raw).unwrap();
        let svc = ModelRegistryService::from_config(&cfg, None).unwrap();
        let slot = svc.slot_for("m1").unwrap();

        let t0 = Instant::now();
        {
            let inner = slot.inner.lock().unwrap();
            assert!(!ModelSlot::is_demote_backed_off_locked(&inner, t0));
        }

        let b1 = slot.record_demote_failure(t0);
        assert_eq!(b1, Duration::from_secs(5));
        {
            let inner = slot.inner.lock().unwrap();
            assert!(ModelSlot::is_demote_backed_off_locked(
                &inner,
                t0 + Duration::from_secs(4)
            ));
            assert!(!ModelSlot::is_demote_backed_off_locked(
                &inner,
                t0 + Duration::from_secs(5)
            ));
        }

        let b2 = slot.record_demote_failure(t0 + Duration::from_secs(5));
        assert_eq!(b2, Duration::from_secs(15));
        let b3 = slot.record_demote_failure(t0 + Duration::from_secs(20));
        assert_eq!(b3, Duration::from_secs(60));
        let b4 = slot.record_demote_failure(t0 + Duration::from_secs(80));
        assert_eq!(b4, Duration::from_secs(60));

        {
            let mut inner = slot.inner.lock().unwrap();
            slot.touch_locked(&mut inner, svc.epoch);
            assert_eq!(inner.demote_fail_streak, 0);
            assert!(inner.demote_fail_backoff_until.is_none());
            assert!(!ModelSlot::is_demote_backed_off_locked(&inner, t0));
        }
    }

    #[test]
    fn registry_promote_evicts_peer_warm_ram_when_host_ram_is_tight() {
        let daemon = DaemonRuntime::new(DaemonRuntimeConfig {
            backend: BackendMode::Cpu,
            host_memory_broker: HostMemoryBrokerConfig::manual(),
            spawn_nvml_watcher: false,
            spawn_sleep_monitor: false,
            ..DaemonRuntimeConfig::default()
        })
        .unwrap();

        let cfg: ServeConfig = serde_json::from_value(json!({
            "backend": "cpu",
            "default_model": "glimmer",
            "models": [
                { "id": "glimmer", "model": "/nonexistent/glimmer.basalt" },
                { "id": "qwen4", "model": "/nonexistent/qwen4.basalt" }
            ]
        }))
        .unwrap();
        let svc =
            ModelRegistryService::from_config_with_daemon(&cfg, Some(Arc::clone(&daemon)), None)
                .unwrap();

        {
            let mut inner = svc.slots["glimmer"].inner.lock().unwrap();
            inner.state = ModelSlotState::WarmRam;
            inner.last_used_ms = 200;
        }
        {
            let mut inner = svc.slots["qwen4"].inner.lock().unwrap();
            inner.state = ModelSlotState::WarmRam;
            inner.last_used_ms = 100;
        }

        let kept = svc.evict_peer_warm_ram_for_promote_with_avail(
            &daemon,
            "glimmer",
            18 << 30,
            0,
            18 << 30,
            64 << 30,
            false,
        );
        assert_eq!(kept, 0);
        assert_eq!(svc.slot_state("qwen4"), Some(ModelSlotState::WarmRam));

        let evicted = svc.evict_peer_warm_ram_for_promote_with_avail(
            &daemon,
            "glimmer",
            18 << 30,
            0,
            18 << 30,
            24 << 30,
            false,
        );
        assert_eq!(evicted, 1);
        assert_eq!(svc.slot_state("qwen4"), Some(ModelSlotState::Cold));
        assert_eq!(svc.slot_state("glimmer"), Some(ModelSlotState::WarmRam));
    }

    #[test]
    fn registry_parses_deepseek_v4_sidecars_and_estimates_vram_and_host_ram() {
        let dir = std::env::temp_dir().join(format!("caldera_reg_ds41_est_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let gguf_path = dir.join("ds41.gguf");
        let mut raw = Vec::new();
        raw.extend_from_slice(b"GGUF");
        raw.extend_from_slice(&3u32.to_le_bytes());
        raw.extend_from_slice(&0u64.to_le_bytes());
        raw.extend_from_slice(&1u64.to_le_bytes());
        let key = "general.architecture";
        raw.extend_from_slice(&(key.len() as u64).to_le_bytes());
        raw.extend_from_slice(key.as_bytes());
        raw.extend_from_slice(&(caldera_formats::GgufValueType::String as u32).to_le_bytes());
        let val = "deepseek41";
        raw.extend_from_slice(&(val.len() as u64).to_le_bytes());
        raw.extend_from_slice(val.as_bytes());
        while !raw.len().is_multiple_of(32) {
            raw.push(0);
        }
        std::fs::write(&gguf_path, &raw).unwrap();

        let cfg: ServeConfig = serde_json::from_value(json!({
            "models": [
                {
                    "id": "ds41-dspark",
                    "model": gguf_path.display().to_string(),
                    "exl3_experts": "/nonexistent/experts.exl3e",
                    "exl3_mirror": "/nonexistent/experts.mirror",
                    "rank": "/nonexistent/rank.bin",
                    "engram": ["/nonexistent/engram-a", "/nonexistent/engram-b"],
                    "dspark": "/nonexistent/dspark.gguf",
                    "dspark_exl3": "/nonexistent/dspark.exl3",
                    "mmproj": "/nonexistent/mmproj.gguf",
                    "dense_requant": "q6_k",
                    "route_bias": 0.125,
                    "route_bias_file": 0.25
                },
                {
                    "id": "ds41-no-mtp",
                    "model": gguf_path.display().to_string(),
                    "exl3_experts": "/nonexistent/experts.exl3e",
                    "dspark": "/nonexistent/dspark.gguf",
                    "dspark_exl3": "/nonexistent/dspark.exl3",
                    "no_mtp": true,
                    "max_ram_gib": 54
                }
            ]
        }))
        .unwrap();

        let entries = build_resolved_entries(&cfg).unwrap();
        assert_eq!(entries.len(), 2);

        let e0 = &entries[0];
        assert_eq!(e0.policy.kv_dtype, DType::NvFp4);
        assert_eq!(e0.policy.ctx_size, 262_144);
        assert_eq!(e0.policy.spec_depth, 5);
        assert!(e0.policy.use_mtp);
        assert_eq!(
            e0.policy.deepseek_v4.exl3_experts.as_deref(),
            Some(Path::new("/nonexistent/experts.exl3e"))
        );
        assert_eq!(
            e0.policy.deepseek_v4.exl3_mirror.as_deref(),
            Some(Path::new("/nonexistent/experts.mirror"))
        );
        assert_eq!(
            e0.policy.deepseek_v4.rank.as_deref(),
            Some(Path::new("/nonexistent/rank.bin"))
        );
        assert_eq!(e0.policy.deepseek_v4.engram.len(), 2);
        assert_eq!(
            e0.policy.deepseek_v4.dspark.as_deref(),
            Some(Path::new("/nonexistent/dspark.gguf"))
        );
        assert_eq!(
            e0.policy.deepseek_v4.dspark_exl3.as_deref(),
            Some(Path::new("/nonexistent/dspark.exl3"))
        );
        assert_eq!(
            e0.policy.deepseek_v4.mmproj.as_deref(),
            Some(Path::new("/nonexistent/mmproj.gguf"))
        );
        assert_eq!(e0.policy.deepseek_v4.dense_requant.as_deref(), Some("q6_k"));
        assert_eq!(e0.policy.deepseek_v4.route_bias, Some(0.125));
        assert_eq!(e0.policy.deepseek_v4.route_bias_file, Some(0.25));
        assert!(e0.policy.deepseek_v4.resolve_dense_requant_q6k().unwrap());

        assert_eq!(estimate_model_min_vram_bytes(e0), 15usize << 30);
        assert_eq!(estimate_model_host_ram_bytes(e0, false), 68u64 << 30);

        let e1 = &entries[1];
        assert!(!e1.policy.use_mtp);
        assert_eq!(estimate_model_min_vram_bytes(e1), 12usize << 30);
        assert_eq!(estimate_model_host_ram_bytes(e1, false), 54u64 << 30);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
