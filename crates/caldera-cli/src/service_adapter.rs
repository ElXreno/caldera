use crate::registry::ModelRegistryService;
use caldera_codec::{
    ChatCodec, ChatDialect, ChatRenderRequest, CodecError, DS41_DSML_TOKEN, DS41_IMAGE_PLACEHOLDER,
    DeepSeekV41ReasoningEffort, GrammarEngine, ImageAttachment, LazyGrammarConfig,
    LazyGrammarController, LoopBreakerMode, MaskActionRef, ParseEvent, RecoveryAction,
    StreamingToolParser, TokenAllowCheck, ToolParserConfig, parse_deepseek_v41_reasoning_effort,
    unclosed_think_close_tag, validate_image_bytes,
};
use caldera_core::daemon::DaemonRuntimeHook;
use caldera_core::{
    CalderaEngine, DaemonRuntime, DaemonRuntimeSnapshot, DebugTapSettings, EngineError,
    GpuTokenConstraintCheck, LogitConstraintProvider, MediaInput, RequestPriority, SamplingParams,
    TokenConstraint, TokenStepDecision, sample_logits_constrained,
};
use caldera_cuda::{CudaRuntime, DeviceRuntimeLease, NvrtcGemmBackend, VramBroker};
use caldera_hal::{
    DType, EvictionTier, NvmlTelemetryReader, VramAction, VramSnapshot, log_warn, read_mem_snapshot,
};
use caldera_models::{
    AuxQwen3Config, CpuEmbedderModel, CpuRerankerModel, EmbedderModel, ModelError, RerankerModel,
    l2_normalize_f32,
};
use caldera_oracle::{
    NvmlBenchSummary, build_profile_detail_report, nvml_snapshot_to_report, sanitize_model_id,
};
use caldera_server::{
    AbortReason, ControlAck, ControlTelemetryResponse, DebugTapConfig, DebugTapStatus,
    EmbeddingItem, EmbeddingsRequest, EmbeddingsResponse, GenerationEvent, GenerationMetrics,
    GenerationRequest, GenerationStop, GenerationStream, GenerationSummary, GpuSchedulerTelemetry,
    HardwareMemoryState, HostMemoryBrokerTelemetry, HostMemoryEventTelemetry, IdleReleaseAck,
    InferenceService, ModelDescriptor, ModelResidency, ModelRuntimeState, ModelSlotTelemetry,
    ProfileControlRequest, ProfileControlResponse, RerankRequest, RerankResponse, RerankResultItem,
    ServerError, ServiceUiSnapshot, SlotState, SwapAbl4Request, SwapLoraRequest, TelemetryMetadata,
    TokenUsage, ToolChoice, VramBrokerTelemetry,
};
use std::cell::RefCell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock, Weak};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;

static SEED_COUNTER: AtomicU64 = AtomicU64::new(1);

fn next_random_seed() -> u64 {
    let t = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0x9e37_79b9_7f4a_7c15);
    let c = SEED_COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut z = t ^ c.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn map_aux_model_error(e: ModelError) -> ServerError {
    match e {
        ModelError::InvalidConfig(msg) => ServerError::BadRequest(msg),
        ModelError::Cuda(ref ce) => {
            let msg = ce.to_string();
            if msg.to_ascii_lowercase().contains("out of memory") || msg.contains("Driver(2)") {
                ServerError::ServiceUnavailable(format!("insufficient VRAM for aux request: {msg}"))
            } else {
                ServerError::Internal(msg)
            }
        }
        other => ServerError::Internal(other.to_string()),
    }
}

fn map_aux_engine_error(e: EngineError) -> ServerError {
    match e {
        EngineError::Model(me) => map_aux_model_error(me),
        EngineError::Invalid(msg) => ServerError::BadRequest(msg),
        other => ServerError::Internal(other.to_string()),
    }
}

fn normalize_model_key(s: &str) -> String {
    let raw_tail = s.trim().rsplit('/').next().unwrap_or("");
    let tail = if raw_tail.len() >= 5
        && raw_tail.as_bytes()[raw_tail.len() - 5..].eq_ignore_ascii_case(b".gguf")
    {
        &raw_tail[..raw_tail.len() - 5]
    } else {
        raw_tail
    };
    let mut out = String::with_capacity(tail.len());
    let mut prev_dash = true;
    for ch in tail.chars() {
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
            prev_dash = false;
        } else if !prev_dash {
            out.push('-');
            prev_dash = true;
        }
    }
    while out.ends_with('-') {
        out.pop();
    }
    out
}

fn strip_quant_suffix(norm_key: &str) -> &str {
    for suffix in [
        "-f16", "-bf16", "-f32", "-q8-0", "-q4-k-m", "-q4-k", "-q5-k", "-q6-k",
    ] {
        if let Some(base) = norm_key.strip_suffix(suffix) {
            return base;
        }
    }
    norm_key
}

fn strip_duplicated_vendor_prefix(norm_key: &str) -> Option<&str> {
    let (first, rest) = norm_key.split_once('-')?;
    if !first.is_empty() && rest.starts_with(first) {
        Some(rest)
    } else {
        None
    }
}

fn aux_model_matches(requested: &str, model_id: &str, path: &Path) -> bool {
    let req = requested.trim();
    if req.is_empty() {
        return true;
    }
    let norm_req = normalize_model_key(req);
    if norm_req.is_empty() {
        return false;
    }
    let base_req = strip_quant_suffix(&norm_req);
    let matches_key = |cand: &str| !cand.is_empty() && (norm_req == cand || base_req == cand);
    let norm_id = normalize_model_key(model_id);
    if !norm_id.is_empty() {
        let base_id = strip_quant_suffix(&norm_id);
        if matches_key(&norm_id) || matches_key(base_id) {
            return true;
        }
        if let Some(trimmed) = strip_duplicated_vendor_prefix(&norm_id) {
            let trimmed_base = strip_quant_suffix(trimmed);
            if matches_key(trimmed) || matches_key(trimmed_base) {
                return true;
            }
        }
    }
    if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
        let norm_stem = normalize_model_key(stem);
        if !norm_stem.is_empty() {
            let base_stem = strip_quant_suffix(&norm_stem);
            if matches_key(&norm_stem) || matches_key(base_stem) {
                return true;
            }
        }
    }
    false
}

fn kv_dtype_name(dt: DType) -> &'static str {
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

pub(crate) fn daemon_snapshot_to_telemetry(
    snap: &DaemonRuntimeSnapshot,
) -> (
    VramBrokerTelemetry,
    HostMemoryBrokerTelemetry,
    GpuSchedulerTelemetry,
) {
    let mib = 1u64 << 20;
    let mib_usize = 1usize << 20;
    let vb = VramBrokerTelemetry {
        budget_mib: (snap.vram_broker.budget_bytes as u64) / mib,
        headroom_mib: (snap.vram_broker.headroom_bytes as u64) / mib,
        slab_mib: (snap.vram_broker.slab_bytes as u64) / mib,
        total_physical_slabs: snap.vram_broker.total_physical_slabs,
        free_physical_slabs: snap.vram_broker.free_physical_slabs,
        transient_slabs: snap.vram_broker.transient_slabs,
        swap_count: snap.vram_broker.swap_count,
        reclaim_count: snap.vram_broker.reclaim_count,
    };
    let hb = HostMemoryBrokerTelemetry {
        cgroup_max_mib: snap.host_memory_broker.cgroup_max_bytes.map(|b| b / mib),
        cgroup_current_mib: snap
            .host_memory_broker
            .cgroup_current_bytes
            .map(|b| b / mib),
        mem_available_mib: snap.host_memory_broker.mem_available_bytes / mib,
        psi_some_avg10: snap.host_memory_broker.psi_some_avg10,
        tier_mib: [
            snap.host_memory_broker.tier_bytes[0] / mib_usize,
            snap.host_memory_broker.tier_bytes[1] / mib_usize,
            snap.host_memory_broker.tier_bytes[2] / mib_usize,
            snap.host_memory_broker.tier_bytes[3] / mib_usize,
        ],
        evictions_by_tier: snap.host_memory_broker.evictions_by_tier,
        last_ram_event: snap.host_memory_broker.last_event.as_ref().map(|ev| {
            HostMemoryEventTelemetry {
                kind: ev.kind.clone(),
                reason: ev.reason.clone(),
                tier: ev.tier,
                bytes: ev.bytes,
                avail_mib: ev.avail_mib,
                timestamp_ms: ev.timestamp_ms,
            }
        }),
    };
    let gs = GpuSchedulerTelemetry {
        queued_interactive: snap.gpu_scheduler.queued_interactive,
        queued_aux: snap.gpu_scheduler.queued_aux,
        queued_background: snap.gpu_scheduler.queued_background,
        total_quanta: snap.gpu_scheduler.total_quanta,
        aux_promotions: snap.gpu_scheduler.aux_promotions,
        round_robin_switches: snap.gpu_scheduler.round_robin_switches,
    };
    (vb, hb, gs)
}

enum AuxEmbedder {
    Cuda(Box<EmbedderModel>),
    Cpu(Box<CpuEmbedderModel>),
}

impl AuxEmbedder {
    fn config(&self) -> &AuxQwen3Config {
        match self {
            Self::Cuda(m) => m.config(),
            Self::Cpu(m) => m.config(),
        }
    }

    fn host_bytes(&self) -> usize {
        match self {
            Self::Cuda(m) => m.pinned_host_bytes(),
            Self::Cpu(m) => m.host_ram_used_bytes(),
        }
    }

    fn evict_vram_cache(&self) -> usize {
        match self {
            Self::Cuda(m) => m.evict_vram_cache(),
            Self::Cpu(_) => 0,
        }
    }

    fn set_vram_cache_suppressed(&self, suppressed: bool) {
        if let Self::Cuda(m) = self {
            m.set_vram_cache_suppressed(suppressed);
        }
    }

    fn vram_cache_bytes(&self) -> usize {
        match self {
            Self::Cuda(m) => m.vram_cache_bytes(),
            Self::Cpu(_) => 0,
        }
    }
}

enum AuxReranker {
    Cuda(Box<RerankerModel>),
    Cpu(Box<CpuRerankerModel>),
}

impl AuxReranker {
    fn config(&self) -> &AuxQwen3Config {
        match self {
            Self::Cuda(m) => m.config(),
            Self::Cpu(m) => m.config(),
        }
    }

    fn host_bytes(&self) -> usize {
        match self {
            Self::Cuda(m) => m.pinned_host_bytes(),
            Self::Cpu(m) => m.host_ram_used_bytes(),
        }
    }

    fn evict_vram_cache(&self) -> usize {
        match self {
            Self::Cuda(m) => m.evict_vram_cache(),
            Self::Cpu(_) => 0,
        }
    }

    fn set_vram_cache_suppressed(&self, suppressed: bool) {
        if let Self::Cuda(m) = self {
            m.set_vram_cache_suppressed(suppressed);
        }
    }

    fn vram_cache_bytes(&self) -> usize {
        match self {
            Self::Cuda(m) => m.vram_cache_bytes(),
            Self::Cpu(_) => 0,
        }
    }
}

struct AuxCudaState {
    #[allow(dead_code)]
    gemm: Arc<NvrtcGemmBackend>,
    vram_broker: Arc<VramBroker>,
    rt: Arc<CudaRuntime>,
    #[allow(dead_code)]
    device_lease: DeviceRuntimeLease,
}

struct AuxModelMeta {
    model_id: String,
    path: PathBuf,
    hidden_size: usize,
    max_context_len: usize,
}

struct AuxLoadedState {
    reranker: Option<AuxReranker>,
    embedder: Option<AuxEmbedder>,
    cuda: Option<AuxCudaState>,
    tracked_host_bytes: usize,
}

struct AuxCachedMetrics {
    embed_vram_bytes: AtomicUsize,
    rerank_vram_bytes: AtomicUsize,
    embed_host_bytes: AtomicUsize,
    rerank_host_bytes: AtomicUsize,
    embed_in_flight: AtomicUsize,
    rerank_in_flight: AtomicUsize,
    has_gpu_handles: AtomicBool,
}

impl AuxCachedMetrics {
    fn new(embed_host: usize, rerank_host: usize, has_gpu: bool) -> Self {
        Self {
            embed_vram_bytes: AtomicUsize::new(0),
            rerank_vram_bytes: AtomicUsize::new(0),
            embed_host_bytes: AtomicUsize::new(embed_host),
            rerank_host_bytes: AtomicUsize::new(rerank_host),
            embed_in_flight: AtomicUsize::new(0),
            rerank_in_flight: AtomicUsize::new(0),
            has_gpu_handles: AtomicBool::new(has_gpu),
        }
    }

    fn sync_from_state(&self, st: &AuxLoadedState) {
        self.embed_vram_bytes.store(
            st.embedder
                .as_ref()
                .map_or(0, AuxEmbedder::vram_cache_bytes),
            Ordering::Release,
        );
        self.rerank_vram_bytes.store(
            st.reranker
                .as_ref()
                .map_or(0, AuxReranker::vram_cache_bytes),
            Ordering::Release,
        );
        self.embed_host_bytes.store(
            st.embedder.as_ref().map_or(0, AuxEmbedder::host_bytes),
            Ordering::Release,
        );
        self.rerank_host_bytes.store(
            st.reranker.as_ref().map_or(0, AuxReranker::host_bytes),
            Ordering::Release,
        );
        self.has_gpu_handles.store(
            st.cuda.is_some()
                || matches!(st.embedder, Some(AuxEmbedder::Cuda(_)))
                || matches!(st.reranker, Some(AuxReranker::Cuda(_))),
            Ordering::Release,
        );
    }
}

struct AuxDaemonHookImpl {
    daemon: Arc<DaemonRuntime>,
    state: Arc<Mutex<AuxLoadedState>>,
    metrics: Arc<AuxCachedMetrics>,
    run_mu: Arc<Mutex<()>>,
    in_flight: Arc<AtomicUsize>,
    evict_pending: Arc<AtomicBool>,
    evict_from_nvml: Arc<AtomicBool>,
}

fn record_aux_nvml_shrink(daemon: &DaemonRuntime, freed: usize) {
    if freed == 0 {
        return;
    }
    daemon
        .nvml_shrunk_bytes()
        .fetch_add(freed as u64, Ordering::AcqRel);
    daemon.nvml_pending_shrink.saturating_sub_current(freed);
}

impl AuxDaemonHookImpl {
    fn evict_now(&self, reclaim_driver: bool) -> usize {
        if self.in_flight.load(Ordering::Acquire) > 0 {
            if reclaim_driver {
                self.evict_from_nvml.store(true, Ordering::Release);
            }
            self.evict_pending.store(true, Ordering::Release);
            return 0;
        }
        let Ok(_run) = self.run_mu.try_lock() else {
            if reclaim_driver {
                self.evict_from_nvml.store(true, Ordering::Release);
            }
            self.evict_pending.store(true, Ordering::Release);
            return 0;
        };
        let Ok(st) = self.state.try_lock() else {
            if reclaim_driver {
                self.evict_from_nvml.store(true, Ordering::Release);
            }
            self.evict_pending.store(true, Ordering::Release);
            return 0;
        };
        self.evict_pending.store(false, Ordering::Release);
        self.evict_from_nvml.store(false, Ordering::Release);
        let freed = st
            .embedder
            .as_ref()
            .map_or(0, AuxEmbedder::evict_vram_cache)
            .saturating_add(
                st.reranker
                    .as_ref()
                    .map_or(0, AuxReranker::evict_vram_cache),
            );
        self.metrics.sync_from_state(&st);
        if freed > 0
            && reclaim_driver
            && let Ok(broker) = self.daemon.vram_broker()
        {
            let slab = broker.slab_bytes().max(1);
            let _ = broker.reclaim_free_slabs(freed.div_ceil(slab));
        }
        freed
    }
}

impl DaemonRuntimeHook for AuxDaemonHookImpl {
    fn on_prepare_for_sleep(&self, going_to_sleep: bool) {
        if going_to_sleep {
            let _run = self.run_mu.lock().unwrap_or_else(|e| e.into_inner());
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(ref cuda) = st.cuda {
                let _ = cuda.rt.bind_current_thread();
                let _ = cuda.rt.blocking_sync_compute();
                let _ = cuda.rt.blocking_sync_copy();
            }
            let freed = st
                .embedder
                .as_ref()
                .map_or(0, AuxEmbedder::evict_vram_cache)
                .saturating_add(
                    st.reranker
                        .as_ref()
                        .map_or(0, AuxReranker::evict_vram_cache),
                );
            self.metrics.sync_from_state(&st);
            if freed > 0
                && let Ok(broker) = self.daemon.vram_broker()
            {
                let slab = broker.slab_bytes().max(1);
                let _ = broker.reclaim_free_slabs(freed.div_ceil(slab));
            }
        }
    }

    fn on_nvml_vram_action(&self, action: VramAction, _snap: VramSnapshot) {
        if matches!(action, VramAction::Shrink { .. }) {
            let freed = self.evict_now(true);
            record_aux_nvml_shrink(&self.daemon, freed);
        }
    }

    fn try_shrink_for_peer(&self, target_bytes: usize) -> usize {
        if target_bytes == 0 {
            return 0;
        }
        self.evict_now(false)
    }
}

pub struct AuxModelsHost {
    embed_meta: Option<AuxModelMeta>,
    rerank_meta: Option<AuxModelMeta>,
    state: Arc<Mutex<AuxLoadedState>>,
    metrics: Arc<AuxCachedMetrics>,
    daemon: Option<Arc<DaemonRuntime>>,
    daemon_hook_id: Option<u64>,
    _daemon_hook: Option<Arc<AuxDaemonHookImpl>>,
    run_mu: Arc<Mutex<()>>,
    epoch: Instant,
    last_used_ms: AtomicU64,
    in_flight: Arc<AtomicUsize>,
    evict_pending: Arc<AtomicBool>,
    evict_from_nvml: Arc<AtomicBool>,
    vram_cache_suppressed: AtomicBool,
    created: u64,
    device_name: String,
    device_cc: String,
    vram_total_mib: u64,
}

struct AuxActivityGuard<'a> {
    host: &'a AuxModelsHost,
    is_rerank: bool,
}

impl<'a> AuxActivityGuard<'a> {
    fn new(host: &'a AuxModelsHost, is_rerank: bool) -> Self {
        host.in_flight.fetch_add(1, Ordering::AcqRel);
        if is_rerank {
            host.metrics.rerank_in_flight.fetch_add(1, Ordering::AcqRel);
        } else {
            host.metrics.embed_in_flight.fetch_add(1, Ordering::AcqRel);
        }
        host.touch_activity();
        Self { host, is_rerank }
    }
}

impl Drop for AuxActivityGuard<'_> {
    fn drop(&mut self) {
        self.host.touch_activity();
        if self.is_rerank {
            self.host
                .metrics
                .rerank_in_flight
                .fetch_sub(1, Ordering::AcqRel);
        } else {
            self.host
                .metrics
                .embed_in_flight
                .fetch_sub(1, Ordering::AcqRel);
        }
        let prev = self.host.in_flight.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 && self.host.evict_pending.swap(false, Ordering::AcqRel) {
            let from_nvml = self.host.evict_from_nvml.swap(false, Ordering::AcqRel);
            let freed = self.host.evict_vram_cache();
            if freed > 0
                && let Some(ref daemon) = self.host.daemon
            {
                if let Ok(broker) = daemon.vram_broker() {
                    let slab = broker.slab_bytes().max(1);
                    let _ = broker.reclaim_free_slabs(freed.div_ceil(slab));
                }
                if from_nvml {
                    record_aux_nvml_shrink(daemon, freed);
                }
            }
        }
    }
}

struct AuxIdleWatcherGuard {
    stop: Arc<(Mutex<bool>, Condvar)>,
    handle: Option<JoinHandle<()>>,
}

impl AuxIdleWatcherGuard {
    fn start(
        aux: Arc<AuxModelsHost>,
        engine: Option<Arc<CalderaEngine>>,
        idle_unload_secs: u64,
    ) -> Option<Self> {
        if idle_unload_secs == 0 {
            return None;
        }
        let stop = Arc::new((Mutex::new(false), Condvar::new()));
        let stop_c = Arc::clone(&stop);
        let threshold_ms = idle_unload_secs.saturating_mul(1000);
        let handle = thread::Builder::new()
            .name("caldera-aux-idle".to_string())
            .spawn(move || {
                let (lock, cv) = &*stop_c;
                let mut stopped = lock.lock().unwrap_or_else(|e| e.into_inner());
                while !*stopped {
                    let (g, _) = cv
                        .wait_timeout(stopped, Duration::from_secs(1))
                        .unwrap_or_else(|e| e.into_inner());
                    stopped = g;
                    if *stopped {
                        break;
                    }
                    drop(stopped);
                    let llm_idle = engine.as_ref().is_none_or(|e| !e.is_gpu_resident());
                    if llm_idle && aux.has_gpu_handles() && aux.idle_ms() >= threshold_ms {
                        let _ = aux.release_gpu_handles();
                        if let Some(daemon) = aux.daemon() {
                            let _ = daemon.release_device_if_idle();
                        }
                    }
                    stopped = lock.lock().unwrap_or_else(|e| e.into_inner());
                }
            })
            .ok()?;
        Some(Self {
            stop,
            handle: Some(handle),
        })
    }
}

impl Drop for AuxIdleWatcherGuard {
    fn drop(&mut self) {
        {
            let (lock, cv) = &*self.stop;
            let mut stopped = lock.lock().unwrap_or_else(|e| e.into_inner());
            *stopped = true;
            cv.notify_all();
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl AuxModelsHost {
    pub fn load(embed_path: Option<&Path>, rerank_path: Option<&Path>) -> Result<Self, String> {
        if embed_path.is_none() && rerank_path.is_none() {
            return Err("at least one of --embed-model or --rerank-model is required".to_string());
        }
        let daemon = DaemonRuntime::default_runtime()
            .map_err(|e| format!("daemon runtime init failed: {e}"))?;
        Self::load_with_daemon(daemon, embed_path, rerank_path)
    }

    pub fn load_with_daemon(
        daemon: Arc<DaemonRuntime>,
        embed_path: Option<&Path>,
        rerank_path: Option<&Path>,
    ) -> Result<Self, String> {
        if embed_path.is_none() && rerank_path.is_none() {
            return Err("at least one of --embed-model or --rerank-model is required".to_string());
        }
        let created = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(1_700_000_000);

        if daemon.is_cpu_only() {
            let embedder = match embed_path {
                Some(p) => Some(AuxEmbedder::Cpu(Box::new(
                    CpuEmbedderModel::open(p).map_err(|e| {
                        format!("failed to load CPU embed model {}: {e}", p.display())
                    })?,
                ))),
                None => None,
            };
            let reranker = match rerank_path {
                Some(p) => Some(AuxReranker::Cpu(Box::new(
                    CpuRerankerModel::open(p).map_err(|e| {
                        format!("failed to load CPU rerank model {}: {e}", p.display())
                    })?,
                ))),
                None => None,
            };
            let embed_meta = embedder.as_ref().map(|m| AuxModelMeta {
                model_id: m.config().model_id.clone(),
                path: m.config().path.clone(),
                hidden_size: m.config().hidden_size,
                max_context_len: m.config().max_context_len,
            });
            let rerank_meta = reranker.as_ref().map(|m| AuxModelMeta {
                model_id: m.config().model_id.clone(),
                path: m.config().path.clone(),
                hidden_size: m.config().hidden_size,
                max_context_len: m.config().max_context_len,
            });
            let emb_host = embedder.as_ref().map_or(0, AuxEmbedder::host_bytes);
            let rr_host = reranker.as_ref().map_or(0, AuxReranker::host_bytes);
            let host_bytes = emb_host.saturating_add(rr_host);
            if host_bytes > 0 {
                daemon
                    .host_memory_broker()
                    .record_accounted_bytes(EvictionTier::AccountedPinned, host_bytes as isize);
            }
            let metrics = Arc::new(AuxCachedMetrics::new(emb_host, rr_host, false));
            return Ok(Self {
                embed_meta,
                rerank_meta,
                state: Arc::new(Mutex::new(AuxLoadedState {
                    reranker,
                    embedder,
                    cuda: None,
                    tracked_host_bytes: host_bytes,
                })),
                metrics,
                daemon: Some(daemon),
                daemon_hook_id: None,
                _daemon_hook: None,
                run_mu: Arc::new(Mutex::new(())),
                epoch: Instant::now(),
                last_used_ms: AtomicU64::new(0),
                in_flight: Arc::new(AtomicUsize::new(0)),
                evict_pending: Arc::new(AtomicBool::new(false)),
                evict_from_nvml: Arc::new(AtomicBool::new(false)),
                vram_cache_suppressed: AtomicBool::new(false),
                created,
                device_name: "CPU".to_string(),
                device_cc: "cpu".to_string(),
                vram_total_mib: 0,
            });
        }

        let rt = daemon
            .device()
            .runtime()
            .map_err(|e| format!("cuda init failed: {e}"))?;
        rt.bind_current_thread()
            .map_err(|e| format!("cuda context bind failed: {e}"))?;
        let device_name = rt.info.name.clone();
        let device_cc = format!("{}.{}", rt.info.cc_major, rt.info.cc_minor);
        let vram_total_mib = (rt.info.vram_total as u64) / (1 << 20);
        let gemm = daemon
            .device()
            .gemm_backend()
            .map_err(|e| format!("nvrtc gemm init failed: {e}"))?;
        let vram_broker = daemon
            .vram_broker()
            .map_err(|e| format!("vram broker init failed: {e}"))?;

        let embedder = match embed_path {
            Some(p) => Some(AuxEmbedder::Cuda(Box::new(
                EmbedderModel::open(&rt, &gemm, p)
                    .map_err(|e| format!("failed to load embed model {}: {e}", p.display()))?,
            ))),
            None => None,
        };

        let reranker = match rerank_path {
            Some(p) => Some(AuxReranker::Cuda(Box::new(
                RerankerModel::open(&rt, &gemm, p)
                    .map_err(|e| format!("failed to load rerank model {}: {e}", p.display()))?,
            ))),
            None => None,
        };

        let embed_meta = embedder.as_ref().map(|m| AuxModelMeta {
            model_id: m.config().model_id.clone(),
            path: m.config().path.clone(),
            hidden_size: m.config().hidden_size,
            max_context_len: m.config().max_context_len,
        });
        let rerank_meta = reranker.as_ref().map(|m| AuxModelMeta {
            model_id: m.config().model_id.clone(),
            path: m.config().path.clone(),
            hidden_size: m.config().hidden_size,
            max_context_len: m.config().max_context_len,
        });

        let emb_host = embedder.as_ref().map_or(0, AuxEmbedder::host_bytes);
        let rr_host = reranker.as_ref().map_or(0, AuxReranker::host_bytes);
        let pinned = emb_host.saturating_add(rr_host);
        if pinned > 0 {
            daemon
                .host_memory_broker()
                .record_accounted_bytes(EvictionTier::AccountedPinned, pinned as isize);
        }

        let device_lease = daemon
            .acquire_device_lease()
            .map_err(|e| format!("cuda device lease failed: {e}"))?;
        let state = Arc::new(Mutex::new(AuxLoadedState {
            reranker,
            embedder,
            cuda: Some(AuxCudaState {
                gemm,
                vram_broker,
                rt,
                device_lease,
            }),
            tracked_host_bytes: pinned,
        }));
        let metrics = Arc::new(AuxCachedMetrics::new(emb_host, rr_host, true));
        let run_mu = Arc::new(Mutex::new(()));
        let in_flight = Arc::new(AtomicUsize::new(0));
        let evict_pending = Arc::new(AtomicBool::new(false));
        let evict_from_nvml = Arc::new(AtomicBool::new(false));
        let hook = Arc::new(AuxDaemonHookImpl {
            daemon: Arc::clone(&daemon),
            state: Arc::clone(&state),
            metrics: Arc::clone(&metrics),
            run_mu: Arc::clone(&run_mu),
            in_flight: Arc::clone(&in_flight),
            evict_pending: Arc::clone(&evict_pending),
            evict_from_nvml: Arc::clone(&evict_from_nvml),
        });
        let daemon_hook_id =
            daemon.register_runtime_hook(Arc::downgrade(&hook) as Weak<dyn DaemonRuntimeHook>);

        Ok(Self {
            embed_meta,
            rerank_meta,
            state,
            metrics,
            daemon: Some(daemon),
            daemon_hook_id: Some(daemon_hook_id),
            _daemon_hook: Some(hook),
            run_mu,
            epoch: Instant::now(),
            last_used_ms: AtomicU64::new(0),
            in_flight,
            evict_pending,
            evict_from_nvml,
            vram_cache_suppressed: AtomicBool::new(false),
            created,
            device_name,
            device_cc,
            vram_total_mib,
        })
    }

    pub fn set_vram_cache_suppressed(&self, suppressed: bool) -> usize {
        self.vram_cache_suppressed
            .store(suppressed, Ordering::Release);
        {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(ref emb) = st.embedder {
                emb.set_vram_cache_suppressed(suppressed);
            }
            if let Some(ref rr) = st.reranker {
                rr.set_vram_cache_suppressed(suppressed);
            }
        }
        if suppressed {
            self.evict_vram_cache()
        } else {
            0
        }
    }

    pub fn evict_vram_cache(&self) -> usize {
        let _run = self.run_mu.lock().unwrap_or_else(|e| e.into_inner());
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.evict_pending.store(false, Ordering::Release);
        self.evict_from_nvml.store(false, Ordering::Release);
        let freed = st
            .embedder
            .as_ref()
            .map_or(0, AuxEmbedder::evict_vram_cache)
            .saturating_add(
                st.reranker
                    .as_ref()
                    .map_or(0, AuxReranker::evict_vram_cache),
            );
        self.metrics.sync_from_state(&st);
        freed
    }

    pub fn vram_cache_bytes(&self) -> usize {
        self.metrics
            .embed_vram_bytes
            .load(Ordering::Acquire)
            .saturating_add(self.metrics.rerank_vram_bytes.load(Ordering::Acquire))
    }

    pub fn has_gpu_handles(&self) -> bool {
        self.metrics.has_gpu_handles.load(Ordering::Acquire)
    }

    pub fn idle_ms(&self) -> u64 {
        if self.in_flight.load(Ordering::Acquire) > 0 {
            return 0;
        }
        let now = self.epoch.elapsed().as_millis() as u64;
        now.saturating_sub(self.last_used_ms.load(Ordering::Acquire))
    }

    fn touch_activity(&self) {
        let now = self.epoch.elapsed().as_millis() as u64;
        self.last_used_ms.store(now, Ordering::Release);
    }

    pub fn release_gpu_handles(&self) -> bool {
        let Some(ref daemon) = self.daemon else {
            return false;
        };
        if daemon.is_cpu_only() {
            return false;
        }
        let _run = self.run_mu.lock().unwrap_or_else(|e| e.into_inner());
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let had_any = st.cuda.is_some()
            || matches!(st.embedder, Some(AuxEmbedder::Cuda(_)))
            || matches!(st.reranker, Some(AuxReranker::Cuda(_)));
        if !had_any {
            return false;
        }
        if let Some(ref cuda) = st.cuda {
            let _ = cuda.rt.bind_current_thread();
            let _ = cuda.rt.blocking_sync_compute();
            let _ = cuda.rt.blocking_sync_copy();
        }
        let evicted = st
            .embedder
            .as_ref()
            .map_or(0, AuxEmbedder::evict_vram_cache)
            .saturating_add(
                st.reranker
                    .as_ref()
                    .map_or(0, AuxReranker::evict_vram_cache),
            );
        if evicted > 0
            && let Some(ref cuda) = st.cuda
        {
            let slab = cuda.vram_broker.slab_bytes().max(1);
            let _ = cuda.vram_broker.reclaim_free_slabs(evicted.div_ceil(slab));
        }
        if matches!(st.embedder, Some(AuxEmbedder::Cuda(_))) {
            st.embedder = None;
        }
        if matches!(st.reranker, Some(AuxReranker::Cuda(_))) {
            st.reranker = None;
        }
        st.cuda = None;
        if st.tracked_host_bytes > 0 {
            let prev = st.tracked_host_bytes;
            st.tracked_host_bytes = 0;
            daemon
                .host_memory_broker()
                .record_accounted_bytes(EvictionTier::AccountedPinned, -(prev as isize));
        }
        self.metrics.sync_from_state(&st);
        true
    }

    fn ensure_cuda_loaded_locked(&self, st: &mut AuxLoadedState) -> Result<(), ModelError> {
        let need_embed = self.embed_meta.is_some() && st.embedder.is_none();
        let need_rerank = self.rerank_meta.is_some() && st.reranker.is_none();
        if !need_embed && !need_rerank && st.cuda.is_some() {
            return Ok(());
        }
        let Some(ref daemon) = self.daemon else {
            return Err(ModelError::InvalidConfig(
                "missing daemon runtime to reload GPU aux models".to_string(),
            ));
        };
        let rt = daemon.device().runtime().map_err(ModelError::Cuda)?;
        rt.bind_current_thread().map_err(ModelError::Cuda)?;
        let gemm = daemon.device().gemm_backend().map_err(ModelError::Cuda)?;
        let vram_broker = daemon
            .vram_broker()
            .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
        let new_embedder = if need_embed && let Some(ref meta) = self.embed_meta {
            Some(AuxEmbedder::Cuda(Box::new(EmbedderModel::open(
                &rt, &gemm, &meta.path,
            )?)))
        } else {
            None
        };
        let new_reranker = if need_rerank && let Some(ref meta) = self.rerank_meta {
            Some(AuxReranker::Cuda(Box::new(RerankerModel::open(
                &rt, &gemm, &meta.path,
            )?)))
        } else {
            None
        };
        let suppressed = self.vram_cache_suppressed.load(Ordering::Acquire);
        if let Some(emb) = new_embedder {
            emb.set_vram_cache_suppressed(suppressed);
            st.embedder = Some(emb);
        }
        if let Some(rr) = new_reranker {
            rr.set_vram_cache_suppressed(suppressed);
            st.reranker = Some(rr);
        }
        let device_lease = daemon
            .acquire_device_lease()
            .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
        st.cuda = Some(AuxCudaState {
            gemm,
            vram_broker,
            rt,
            device_lease,
        });
        let new_pinned = st
            .embedder
            .as_ref()
            .map_or(0, AuxEmbedder::host_bytes)
            .saturating_add(st.reranker.as_ref().map_or(0, AuxReranker::host_bytes));
        let delta = (new_pinned as isize) - (st.tracked_host_bytes as isize);
        if delta != 0 {
            daemon
                .host_memory_broker()
                .record_accounted_bytes(EvictionTier::AccountedPinned, delta);
            st.tracked_host_bytes = new_pinned;
        }
        self.metrics.sync_from_state(st);
        Ok(())
    }

    pub fn daemon(&self) -> Option<&Arc<DaemonRuntime>> {
        self.daemon.as_ref()
    }

    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    pub fn device_cc(&self) -> &str {
        &self.device_cc
    }

    pub fn vram_total_mib(&self) -> u64 {
        self.vram_total_mib
    }

    pub fn embed_model_id(&self) -> Option<&str> {
        self.embed_meta.as_ref().map(|m| m.model_id.as_str())
    }

    pub fn rerank_model_id(&self) -> Option<&str> {
        self.rerank_meta.as_ref().map(|m| m.model_id.as_str())
    }

    pub fn pinned_host_bytes(&self) -> usize {
        self.metrics
            .embed_host_bytes
            .load(Ordering::Acquire)
            .saturating_add(self.metrics.rerank_host_bytes.load(Ordering::Acquire))
    }

    pub fn vram_used_free_mib(&self) -> (u64, u64) {
        if let Some(ref daemon) = self.daemon
            && let Some(vs) = daemon.latest_vram_snapshot()
        {
            return (vs.used_bytes / (1 << 20), vs.free_bytes / (1 << 20));
        }
        let Ok(st) = self.state.try_lock() else {
            return (0, 0);
        };
        let Some(ref cuda) = st.cuda else {
            return (0, 0);
        };
        let _ = cuda.rt.bind_current_thread();
        match cuda.rt.free_vram() {
            Ok((free, total)) => (
                total.saturating_sub(free) as u64 / (1 << 20),
                free as u64 / (1 << 20),
            ),
            Err(_) => (0, 0),
        }
    }

    pub fn list_models(&self) -> Vec<ModelDescriptor> {
        let mut out = Vec::new();
        if let Some(ref emb) = self.embed_meta {
            out.push(ModelDescriptor {
                id: emb.model_id.clone(),
                created: self.created,
                owned_by: "caldera".to_string(),
            });
        }
        if let Some(ref rr) = self.rerank_meta {
            out.push(ModelDescriptor {
                id: rr.model_id.clone(),
                created: self.created,
                owned_by: "caldera".to_string(),
            });
        }
        out
    }

    pub fn model_runtime_states(&self) -> Vec<ModelRuntimeState> {
        let mut out = Vec::new();
        if let Some(ref emb) = self.embed_meta {
            let host_ram_mib =
                (self.metrics.embed_host_bytes.load(Ordering::Acquire) as u64) / (1 << 20);
            let vram_mib =
                (self.metrics.embed_vram_bytes.load(Ordering::Acquire) as u64) / (1 << 20);
            let residency = if vram_mib > 0 {
                ModelResidency::CoResidentVram
            } else if host_ram_mib > 0 {
                ModelResidency::WarmRam
            } else {
                ModelResidency::Cold
            };
            out.push(ModelRuntimeState {
                id: emb.model_id.clone(),
                residency,
                active: vram_mib > 0,
                vram_mib,
                ram_mib: host_ram_mib,
                host_ram_mib,
                ctx_size: Some(emb.max_context_len),
                kv_dtype: None,
                active_requests: self.metrics.embed_in_flight.load(Ordering::Acquire),
                last_used_ms: 0,
                aliases: Vec::new(),
                is_default: false,
                role: Some("embed".to_string()),
            });
        }
        if let Some(ref rr) = self.rerank_meta {
            let host_ram_mib =
                (self.metrics.rerank_host_bytes.load(Ordering::Acquire) as u64) / (1 << 20);
            let vram_mib =
                (self.metrics.rerank_vram_bytes.load(Ordering::Acquire) as u64) / (1 << 20);
            let residency = if vram_mib > 0 {
                ModelResidency::CoResidentVram
            } else if host_ram_mib > 0 {
                ModelResidency::WarmRam
            } else {
                ModelResidency::Cold
            };
            out.push(ModelRuntimeState {
                id: rr.model_id.clone(),
                residency,
                active: vram_mib > 0,
                vram_mib,
                ram_mib: host_ram_mib,
                host_ram_mib,
                ctx_size: Some(rr.max_context_len),
                kv_dtype: None,
                active_requests: self.metrics.rerank_in_flight.load(Ordering::Acquire),
                last_used_ms: 0,
                aliases: Vec::new(),
                is_default: false,
                role: Some("rerank".to_string()),
            });
        }
        out
    }

    pub fn embeddings(&self, req: EmbeddingsRequest) -> Result<EmbeddingsResponse, ServerError> {
        self.embeddings_with_engine(req, None)
    }

    pub fn embeddings_with_engine(
        &self,
        req: EmbeddingsRequest,
        engine: Option<&CalderaEngine>,
    ) -> Result<EmbeddingsResponse, ServerError> {
        let Some(ref meta) = self.embed_meta else {
            return Err(ServerError::NotFound(
                "embeddings model is not loaded".to_string(),
            ));
        };
        let loaded_id = meta.model_id.as_str();
        if let Some(ref requested) = req.model
            && !aux_model_matches(requested, loaded_id, &meta.path)
        {
            return Err(ServerError::NotFound(format!(
                "embeddings model '{}' not found (loaded: '{loaded_id}')",
                requested.trim()
            )));
        }
        let hidden = meta.hidden_size;
        if let Some(dims) = req.dimensions
            && (dims == 0 || dims > hidden)
        {
            return Err(ServerError::BadRequest(format!(
                "dimensions {dims} must be in 1..={hidden}"
            )));
        }
        let pre_tokenized: Option<Vec<Vec<u32>>> = if !req.token_inputs.is_empty() {
            let max_ctx = meta.max_context_len.max(1);
            let mut out = Vec::with_capacity(req.token_inputs.len());
            for toks in &req.token_inputs {
                if toks.is_empty() {
                    return Err(ServerError::BadRequest(
                        "token input sequence must not be empty".to_string(),
                    ));
                }
                let capped = if toks.len() > max_ctx {
                    toks[..max_ctx].to_vec()
                } else {
                    toks.clone()
                };
                out.push(capped);
            }
            Some(out)
        } else {
            if req.inputs.is_empty() {
                return Err(ServerError::BadRequest(
                    "input must not be empty".to_string(),
                ));
            }
            None
        };
        let is_cpu = self.daemon.as_ref().is_some_and(|d| d.is_cpu_only());
        let _activity = AuxActivityGuard::new(self, false);
        let res = if is_cpu {
            let _run = self.run_mu.lock().unwrap_or_else(|e| e.into_inner());
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let Some(AuxEmbedder::Cpu(ref cpu_emb)) = st.embedder else {
                return Err(ServerError::NotFound(
                    "embeddings model is not loaded".to_string(),
                ));
            };
            let seqs = match pre_tokenized {
                Some(s) => s,
                None => {
                    let refs: Vec<&str> = req.inputs.iter().map(String::as_str).collect();
                    cpu_emb.tokenize_texts(&refs).map_err(map_aux_model_error)?
                }
            };
            cpu_emb
                .embed_token_batches(&seqs, true)
                .map_err(map_aux_model_error)?
        } else if let Some(ref daemon) = self.daemon {
            daemon
                .run_aux_with_broker(None, |broker| {
                    let _run = self.run_mu.lock().unwrap_or_else(|e| e.into_inner());
                    let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    self.ensure_cuda_loaded_locked(&mut st)?;
                    let Some(AuxEmbedder::Cuda(ref gpu_emb)) = st.embedder else {
                        return Err(ModelError::InvalidConfig(
                            "embeddings model is not loaded".to_string(),
                        ));
                    };
                    let seqs = match &pre_tokenized {
                        Some(s) => s.clone(),
                        None => {
                            let refs: Vec<&str> = req.inputs.iter().map(String::as_str).collect();
                            gpu_emb.tokenize_texts(&refs)?
                        }
                    };
                    let out = gpu_emb.embed_token_batches_with_broker(broker, &seqs, true);
                    self.metrics.sync_from_state(&st);
                    out
                })
                .map_err(map_aux_engine_error)?
        } else if let Some(eng) = engine {
            eng.run_aux_with_broker(None, |broker| {
                let _run = self.run_mu.lock().unwrap_or_else(|e| e.into_inner());
                let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                let Some(AuxEmbedder::Cuda(ref gpu_emb)) = st.embedder else {
                    return Err(ModelError::InvalidConfig(
                        "embeddings model is not loaded".to_string(),
                    ));
                };
                let seqs = match &pre_tokenized {
                    Some(s) => s.clone(),
                    None => {
                        let refs: Vec<&str> = req.inputs.iter().map(String::as_str).collect();
                        gpu_emb.tokenize_texts(&refs)?
                    }
                };
                let out = gpu_emb.embed_token_batches_with_broker(broker, &seqs, true);
                self.metrics.sync_from_state(&st);
                out
            })
            .map_err(map_aux_engine_error)?
        } else {
            let _run = self.run_mu.lock().unwrap_or_else(|e| e.into_inner());
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let cuda = st.cuda.as_ref().ok_or_else(|| {
                ServerError::Internal("missing CUDA state for GPU embedder".to_string())
            })?;
            let Some(AuxEmbedder::Cuda(ref gpu_emb)) = st.embedder else {
                return Err(ServerError::NotFound(
                    "embeddings model is not loaded".to_string(),
                ));
            };
            let seqs = match pre_tokenized {
                Some(s) => s,
                None => {
                    let refs: Vec<&str> = req.inputs.iter().map(String::as_str).collect();
                    gpu_emb.tokenize_texts(&refs).map_err(map_aux_model_error)?
                }
            };
            let out = gpu_emb
                .embed_token_batches_with_broker(&cuda.vram_broker, &seqs, true)
                .map_err(map_aux_model_error);
            self.metrics.sync_from_state(&st);
            out?
        };
        let data = res
            .embeddings
            .into_iter()
            .enumerate()
            .map(|(index, mut vec)| {
                if let Some(dims) = req.dimensions
                    && dims < vec.len()
                {
                    vec.truncate(dims);
                    l2_normalize_f32(&mut vec);
                }
                EmbeddingItem {
                    index,
                    embedding: vec,
                }
            })
            .collect();
        Ok(EmbeddingsResponse {
            model: req
                .model
                .filter(|m| !m.trim().is_empty())
                .unwrap_or_else(|| loaded_id.to_string()),
            data,
            prompt_tokens: res.total_tokens as u32,
            borrow_ms: res.borrow_ms,
            compute_ms: res.h2d_compute_ms,
            total_ms: res.total_ms,
        })
    }

    pub fn rerank(&self, req: RerankRequest) -> Result<RerankResponse, ServerError> {
        self.rerank_with_engine(req, None)
    }

    pub fn rerank_with_engine(
        &self,
        req: RerankRequest,
        engine: Option<&CalderaEngine>,
    ) -> Result<RerankResponse, ServerError> {
        let Some(ref meta) = self.rerank_meta else {
            return Err(ServerError::NotFound(
                "reranker model is not loaded".to_string(),
            ));
        };
        let loaded_id = meta.model_id.as_str();
        if let Some(ref requested) = req.model
            && !aux_model_matches(requested, loaded_id, &meta.path)
        {
            return Err(ServerError::NotFound(format!(
                "reranker model '{}' not found (loaded: '{loaded_id}')",
                requested.trim()
            )));
        }
        let model_label = req
            .model
            .filter(|m| !m.trim().is_empty())
            .unwrap_or_else(|| loaded_id.to_string());
        if req.documents.is_empty() || req.top_n == Some(0) {
            return Ok(RerankResponse {
                model: model_label,
                results: Vec::new(),
                prompt_tokens: 0,
                borrow_ms: 0.0,
                compute_ms: 0.0,
                total_ms: 0.0,
            });
        }
        let t0 = Instant::now();
        let _activity = AuxActivityGuard::new(self, true);
        let refs: Vec<&str> = req.documents.iter().map(String::as_str).collect();
        let is_cpu = self.daemon.as_ref().is_some_and(|d| d.is_cpu_only());
        let (scores, borrow_ms, compute_ms, total_tokens) = if is_cpu {
            let t_comp = Instant::now();
            let _run = self.run_mu.lock().unwrap_or_else(|e| e.into_inner());
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let Some(AuxReranker::Cpu(ref cpu_rr)) = st.reranker else {
                return Err(ServerError::NotFound(
                    "reranker model is not loaded".to_string(),
                ));
            };
            let seqs = cpu_rr
                .tokenize_pairs(&req.query, &refs)
                .map_err(map_aux_model_error)?;
            let total_tokens: usize = seqs.iter().map(Vec::len).sum();
            let scores = cpu_rr
                .score_token_batches(&seqs)
                .map_err(map_aux_model_error)?;
            (
                scores,
                0.0,
                t_comp.elapsed().as_secs_f64() * 1000.0,
                total_tokens,
            )
        } else if let Some(ref daemon) = self.daemon {
            daemon
                .run_aux_with_broker(None, |broker| {
                    let _run = self.run_mu.lock().unwrap_or_else(|e| e.into_inner());
                    let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    self.ensure_cuda_loaded_locked(&mut st)?;
                    let Some(AuxReranker::Cuda(ref gpu_rr)) = st.reranker else {
                        return Err(ModelError::InvalidConfig(
                            "reranker model is not loaded".to_string(),
                        ));
                    };
                    let seqs = gpu_rr.tokenize_pairs(&req.query, &refs)?;
                    let total_tokens: usize = seqs.iter().map(Vec::len).sum();
                    let res = gpu_rr.score_token_batches_with_broker(broker, &seqs);
                    self.metrics.sync_from_state(&st);
                    let (scores, b_ms, c_ms, _) = res?;
                    Ok((scores, b_ms, c_ms, total_tokens))
                })
                .map_err(map_aux_engine_error)?
        } else if let Some(eng) = engine {
            eng.run_aux_with_broker(None, |broker| {
                let _run = self.run_mu.lock().unwrap_or_else(|e| e.into_inner());
                let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                let Some(AuxReranker::Cuda(ref gpu_rr)) = st.reranker else {
                    return Err(ModelError::InvalidConfig(
                        "reranker model is not loaded".to_string(),
                    ));
                };
                let seqs = gpu_rr.tokenize_pairs(&req.query, &refs)?;
                let total_tokens: usize = seqs.iter().map(Vec::len).sum();
                let res = gpu_rr.score_token_batches_with_broker(broker, &seqs);
                self.metrics.sync_from_state(&st);
                let (scores, b_ms, c_ms, _) = res?;
                Ok((scores, b_ms, c_ms, total_tokens))
            })
            .map_err(map_aux_engine_error)?
        } else {
            let _run = self.run_mu.lock().unwrap_or_else(|e| e.into_inner());
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let cuda = st.cuda.as_ref().ok_or_else(|| {
                ServerError::Internal("missing CUDA state for GPU reranker".to_string())
            })?;
            let Some(AuxReranker::Cuda(ref gpu_rr)) = st.reranker else {
                return Err(ServerError::NotFound(
                    "reranker model is not loaded".to_string(),
                ));
            };
            let seqs = gpu_rr
                .tokenize_pairs(&req.query, &refs)
                .map_err(map_aux_model_error)?;
            let total_tokens: usize = seqs.iter().map(Vec::len).sum();
            let res = gpu_rr
                .score_token_batches_with_broker(&cuda.vram_broker, &seqs)
                .map_err(map_aux_model_error);
            self.metrics.sync_from_state(&st);
            let (scores, b_ms, c_ms, _) = res?;
            (scores, b_ms, c_ms, total_tokens)
        };
        let mut indexed: Vec<RerankResultItem> = scores
            .into_iter()
            .enumerate()
            .map(|(index, relevance_score)| RerankResultItem {
                index,
                relevance_score,
            })
            .collect();
        indexed.sort_by(|a, b| {
            b.relevance_score
                .total_cmp(&a.relevance_score)
                .then_with(|| a.index.cmp(&b.index))
        });
        if let Some(n) = req.top_n {
            indexed.truncate(n);
        }
        Ok(RerankResponse {
            model: model_label,
            results: indexed,
            prompt_tokens: total_tokens as u32,
            borrow_ms,
            compute_ms,
            total_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }
}

impl Drop for AuxModelsHost {
    fn drop(&mut self) {
        if let (Some(daemon), Some(hook_id)) = (self.daemon.as_ref(), self.daemon_hook_id) {
            daemon.unregister_runtime_hook(hook_id);
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref cuda) = st.cuda {
            let _ = cuda.rt.bind_current_thread();
            let _ = cuda.rt.blocking_sync_compute();
            let _ = cuda.rt.blocking_sync_copy();
        }
        let evicted = st
            .embedder
            .as_ref()
            .map_or(0, AuxEmbedder::evict_vram_cache)
            .saturating_add(
                st.reranker
                    .as_ref()
                    .map_or(0, AuxReranker::evict_vram_cache),
            );
        if evicted > 0
            && let Some(ref cuda) = st.cuda
        {
            let slab = cuda.vram_broker.slab_bytes().max(1);
            let _ = cuda.vram_broker.reclaim_free_slabs(evicted.div_ceil(slab));
        }
        st.embedder = None;
        st.reranker = None;
        st.cuda = None;
        if let Some(ref daemon) = self.daemon
            && st.tracked_host_bytes > 0
        {
            let prev = st.tracked_host_bytes;
            st.tracked_host_bytes = 0;
            daemon
                .host_memory_broker()
                .record_accounted_bytes(EvictionTier::AccountedPinned, -(prev as isize));
        }
    }
}

pub struct AuxOnlyService {
    aux: Arc<AuxModelsHost>,
    served_model_name: Option<String>,
    _idle_watcher: Option<AuxIdleWatcherGuard>,
}

impl AuxOnlyService {
    pub fn new(aux: Arc<AuxModelsHost>, served_model_name: Option<String>) -> Self {
        Self {
            aux,
            served_model_name: served_model_name.filter(|s| !s.trim().is_empty()),
            _idle_watcher: None,
        }
    }

    pub fn with_idle_unload_secs(mut self, idle_unload_secs: u64) -> Self {
        self._idle_watcher =
            AuxIdleWatcherGuard::start(Arc::clone(&self.aux), None, idle_unload_secs);
        self
    }
}

impl InferenceService for AuxOnlyService {
    fn served_model_name(&self) -> Option<String> {
        self.served_model_name.clone()
    }

    fn list_models(&self) -> Vec<ModelDescriptor> {
        self.aux.list_models()
    }

    fn models_state(&self) -> Vec<ModelRuntimeState> {
        self.aux.model_runtime_states()
    }

    fn telemetry(&self) -> TelemetryMetadata {
        let (used_mib, free_mib) = self.aux.vram_used_free_mib();
        let active_model = self
            .served_model_name
            .clone()
            .or_else(|| self.aux.embed_model_id().map(ToOwned::to_owned))
            .or_else(|| self.aux.rerank_model_id().map(ToOwned::to_owned))
            .unwrap_or_default();
        TelemetryMetadata {
            active_model,
            vram_used_mib: used_mib,
            vram_free_mib: free_mib,
            ram_pool_mib: (self.aux.pinned_host_bytes() as u64) / (1 << 20),
            ..TelemetryMetadata::default()
        }
    }

    fn control_telemetry(&self) -> ControlTelemetryResponse {
        let base = self.telemetry();
        let models = self
            .models_state()
            .iter()
            .map(ModelSlotTelemetry::from_runtime_state)
            .collect();
        let (vram_broker, host_memory_broker, gpu_scheduler) = self
            .aux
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

    fn ui_state(&self) -> ServiceUiSnapshot {
        let telemetry = self.telemetry();
        let models = self.models_state();
        let mem = read_mem_snapshot();
        let (vram_broker, host_memory_broker, gpu_scheduler) = self
            .aux
            .daemon()
            .map(|d| {
                let (vb, hb, gs) = daemon_snapshot_to_telemetry(&d.snapshot());
                (Some(vb), Some(hb), Some(gs))
            })
            .unwrap_or((None, None, None));
        let aux_vram_mib = (self.aux.vram_cache_bytes() as u64) / (1 << 20);
        let hardware = HardwareMemoryState {
            vram_total_mib: self.aux.vram_total_mib(),
            vram_used_mib: telemetry.vram_used_mib,
            vram_free_mib: telemetry.vram_free_mib,
            vram_weights_mib: aux_vram_mib,
            ram_total_mib: mem.mem_total_bytes / (1 << 20),
            ram_available_mib: mem.effective_available_bytes() / (1 << 20),
            ram_pool_mib: telemetry.ram_pool_mib,
            cgroup_limit_mib: mem.cgroup_memory_max.map(|v| v / (1 << 20)),
            zfs_arc_mib: mem.zfs_arc_size_bytes.map(|v| v / (1 << 20)),
            ..HardwareMemoryState::default()
        };
        ServiceUiSnapshot {
            telemetry,
            models,
            slots: Vec::new(),
            hardware,
            vram_broker,
            host_memory_broker,
            gpu_scheduler,
        }
    }

    fn swap_abl4(&self, _req: SwapAbl4Request) -> Result<ControlAck, ServerError> {
        Err(ServerError::NotFound("no chat model is loaded".to_string()))
    }

    fn swap_lora(&self, _req: SwapLoraRequest) -> Result<ControlAck, ServerError> {
        Err(ServerError::NotFound("no chat model is loaded".to_string()))
    }

    fn set_debug_taps(&self, _req: DebugTapConfig) -> Result<DebugTapStatus, ServerError> {
        Err(ServerError::NotFound("no chat model is loaded".to_string()))
    }

    fn get_debug_taps(&self) -> DebugTapStatus {
        DebugTapStatus::default()
    }

    fn generate(&self, _req: GenerationRequest) -> Result<GenerationStream, ServerError> {
        Err(ServerError::NotFound("no chat model is loaded".to_string()))
    }

    fn embeddings(&self, req: EmbeddingsRequest) -> Result<EmbeddingsResponse, ServerError> {
        self.aux.embeddings(req)
    }

    fn rerank(&self, req: RerankRequest) -> Result<RerankResponse, ServerError> {
        self.aux.rerank(req)
    }

    fn idle_release(&self) -> Result<IdleReleaseAck, ServerError> {
        let aux_released = self.aux.release_gpu_handles();
        if let Some(d) = self.aux.daemon() {
            d.shared_uring().clear_file_cache();
        }
        let dev_released = self
            .aux
            .daemon()
            .and_then(|d| d.release_device_if_idle().ok())
            .unwrap_or(false);
        let released = aux_released || dev_released;
        let (vram_used_mib, _) = self.aux.vram_used_free_mib();
        Ok(IdleReleaseAck {
            released,
            already_released: !released,
            active_requests: 0,
            vram_used_mib,
        })
    }
}

struct CodecStreamDecoder {
    codec: Arc<dyn ChatCodec>,
    anchor: Vec<u32>,
    anchor_str: String,
    pending: Vec<u32>,
}

impl CodecStreamDecoder {
    fn new(codec: Arc<dyn ChatCodec>) -> Self {
        Self {
            codec,
            anchor: Vec::new(),
            anchor_str: String::new(),
            pending: Vec::new(),
        }
    }

    fn step(&mut self, token: u32) -> Result<Option<String>, CodecError> {
        let mut buf = Vec::with_capacity(self.anchor.len() + self.pending.len() + 1);
        buf.extend_from_slice(&self.anchor);
        buf.extend_from_slice(&self.pending);
        buf.push(token);

        let full = self.codec.decode_raw(&buf)?;
        let delta = if !self.anchor_str.is_empty() && full.starts_with(&self.anchor_str) {
            &full[self.anchor_str.len()..]
        } else {
            full.as_str()
        };

        if delta.ends_with(char::REPLACEMENT_CHARACTER) && self.pending.len() < 7 {
            self.pending.push(token);
            return Ok(None);
        }

        let out = delta.to_string();
        self.pending.clear();
        let single = self.codec.decode_raw(&[token]).unwrap_or_default();
        if !single.contains(char::REPLACEMENT_CHARACTER) {
            self.anchor = vec![token];
            self.anchor_str = single;
        } else {
            self.anchor.clear();
            self.anchor_str.clear();
        }
        if out.is_empty() {
            Ok(None)
        } else {
            Ok(Some(out))
        }
    }
}

struct InFlightGuard {
    in_flight: Arc<AtomicUsize>,
    active_cancels: Arc<Mutex<HashMap<String, Arc<AtomicBool>>>>,
    request_id: String,
    activity_clock: Option<(Instant, Arc<AtomicU64>)>,
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        if !self.request_id.is_empty() {
            self.active_cancels
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&self.request_id);
        }
        if let Some((epoch, ref last_ms)) = self.activity_clock {
            last_ms.store(epoch.elapsed().as_millis() as u64, Ordering::Release);
        }
        self.in_flight.fetch_sub(1, Ordering::AcqRel);
    }
}

struct ServiceConstraintProvider<'a> {
    step_counter: &'a RefCell<usize>,
    step0_allowed: Option<&'a [u32]>,
    pending_banned_tokens: &'a RefCell<Vec<u32>>,
    grammar_ctrl: &'a RefCell<Option<LazyGrammarController>>,
    grammar_stopped: &'a RefCell<bool>,
    eos_ids: &'a [u32],
}

impl LogitConstraintProvider for ServiceConstraintProvider<'_> {
    fn is_active(&mut self) -> bool {
        (*self.step_counter.borrow() == 0 && self.step0_allowed.is_some())
            || !self.pending_banned_tokens.borrow().is_empty()
            || self
                .grammar_ctrl
                .borrow()
                .as_ref()
                .is_some_and(|ctrl| ctrl.is_active())
    }

    fn check_gpu_token(&mut self, token_id: u32) -> Result<GpuTokenConstraintCheck, EngineError> {
        let step0 = if *self.step_counter.borrow() == 0 {
            self.step0_allowed
        } else {
            None
        };
        if let Some(allowed) = step0
            && !allowed.contains(&token_id)
        {
            return Ok(GpuTokenConstraintCheck::NeedLogits);
        }
        if self.pending_banned_tokens.borrow().contains(&token_id) {
            return Ok(GpuTokenConstraintCheck::NeedLogits);
        }
        let check = if let Some(ref mut ctrl) = *self.grammar_ctrl.borrow_mut() {
            match ctrl.check_token_allowed(token_id) {
                Ok(TokenAllowCheck::Unconstrained) => GpuTokenConstraintCheck::Unconstrained,
                Ok(TokenAllowCheck::Allowed) => GpuTokenConstraintCheck::Allowed,
                Ok(TokenAllowCheck::ForceToken(ft)) => {
                    let step0_ok = step0.is_none_or(|allowed| allowed.contains(&ft));
                    let banned_ok = !self.pending_banned_tokens.borrow().contains(&ft);
                    if step0_ok && banned_ok {
                        GpuTokenConstraintCheck::ForceToken(ft)
                    } else {
                        GpuTokenConstraintCheck::NeedLogits
                    }
                }
                Ok(TokenAllowCheck::Denied) => GpuTokenConstraintCheck::NeedLogits,
                Ok(TokenAllowCheck::Stop) => {
                    *self.grammar_stopped.borrow_mut() = true;
                    GpuTokenConstraintCheck::Stop
                }
                Err(e) => {
                    log_warn("grammar", &format!("check_token_allowed failed: {e}"));
                    GpuTokenConstraintCheck::Unconstrained
                }
            }
        } else if step0.is_some() || !self.pending_banned_tokens.borrow().is_empty() {
            GpuTokenConstraintCheck::Allowed
        } else {
            GpuTokenConstraintCheck::Unconstrained
        };
        Ok(check)
    }

    fn check_forced_token(&mut self) -> Result<Option<u32>, EngineError> {
        if (*self.step_counter.borrow() == 0 && self.step0_allowed.is_some())
            || !self.pending_banned_tokens.borrow().is_empty()
        {
            return Ok(None);
        }
        if let Some(ref mut ctrl) = *self.grammar_ctrl.borrow_mut() {
            match ctrl.compute_mask_ref() {
                Ok(MaskActionRef::ForceToken(ft)) => Ok(Some(ft)),
                Ok(MaskActionRef::Stop) => {
                    *self.grammar_stopped.borrow_mut() = true;
                    Ok(self.eos_ids.first().copied())
                }
                Ok(MaskActionRef::AllowedBits(_) | MaskActionRef::Unconstrained) => Ok(None),
                Err(e) => {
                    log_warn("grammar", &format!("compute_mask_ref failed: {e}"));
                    Ok(None)
                }
            }
        } else {
            Ok(None)
        }
    }

    fn sample_from_logits(
        &mut self,
        logits: &mut [f32],
        history: &[u32],
        params: &SamplingParams,
        step: u64,
    ) -> Result<(u32, f32), EngineError> {
        let extra_banned: Vec<u32> = self.pending_banned_tokens.borrow_mut().drain(..).collect();
        let step0 = if *self.step_counter.borrow() == 0 {
            self.step0_allowed
        } else {
            None
        };
        if let Some(allowed) = step0 {
            if let Some(ref mut ctrl) = *self.grammar_ctrl.borrow_mut() {
                match ctrl.compute_mask_ref() {
                    Ok(MaskActionRef::AllowedBits(bits)) => {
                        let filtered: Vec<u32> = allowed
                            .iter()
                            .copied()
                            .filter(|&tok| {
                                let idx = tok as usize;
                                let w = idx >> 5;
                                w < bits.len() && ((bits[w] >> (idx & 31)) & 1) != 0
                            })
                            .collect();
                        return sample_logits_constrained(
                            logits,
                            history,
                            TokenConstraint::AllowedList {
                                tokens: filtered.as_slice(),
                                banned: &extra_banned,
                            },
                            params,
                            step,
                        );
                    }
                    Ok(MaskActionRef::ForceToken(ft)) => {
                        let constraint = if allowed.contains(&ft)
                            && !extra_banned.contains(&ft)
                            && (ft as usize) < logits.len()
                        {
                            TokenConstraint::ForceToken(ft)
                        } else {
                            TokenConstraint::AllowedList {
                                tokens: &[],
                                banned: &extra_banned,
                            }
                        };
                        return sample_logits_constrained(
                            logits, history, constraint, params, step,
                        );
                    }
                    Ok(MaskActionRef::Stop) => {
                        *self.grammar_stopped.borrow_mut() = true;
                        if let Some(&eos) = self.eos_ids.first() {
                            return Ok((eos, 1.0));
                        }
                    }
                    Ok(MaskActionRef::Unconstrained) => {}
                    Err(e) => {
                        log_warn("grammar", &format!("compute_mask_ref failed: {e}"));
                    }
                }
            }
            return sample_logits_constrained(
                logits,
                history,
                TokenConstraint::AllowedList {
                    tokens: allowed,
                    banned: &extra_banned,
                },
                params,
                step,
            );
        }

        if let Some(ref mut ctrl) = *self.grammar_ctrl.borrow_mut() {
            match ctrl.compute_mask_ref() {
                Ok(MaskActionRef::ForceToken(ft)) => {
                    let constraint = if !extra_banned.contains(&ft) && (ft as usize) < logits.len()
                    {
                        TokenConstraint::ForceToken(ft)
                    } else {
                        TokenConstraint::AllowedList {
                            tokens: &[],
                            banned: &extra_banned,
                        }
                    };
                    return sample_logits_constrained(logits, history, constraint, params, step);
                }
                Ok(MaskActionRef::AllowedBits(bits)) => {
                    return sample_logits_constrained(
                        logits,
                        history,
                        TokenConstraint::AllowedBitset {
                            bits,
                            banned: &extra_banned,
                        },
                        params,
                        step,
                    );
                }
                Ok(MaskActionRef::Stop) => {
                    *self.grammar_stopped.borrow_mut() = true;
                    if let Some(&eos) = self.eos_ids.first() {
                        return Ok((eos, 1.0));
                    }
                }
                Ok(MaskActionRef::Unconstrained) => {}
                Err(e) => {
                    log_warn("grammar", &format!("compute_mask_ref failed: {e}"));
                }
            }
        }

        for tok in extra_banned {
            let idx = tok as usize;
            if idx < logits.len() {
                logits[idx] = f32::NEG_INFINITY;
            }
        }
        sample_logits_constrained(
            logits,
            history,
            TokenConstraint::Unconstrained,
            params,
            step,
        )
    }
}

struct StopSequenceFilter {
    stops: Vec<String>,
    holdback_bytes: usize,
    buf: String,
}

impl StopSequenceFilter {
    fn new(stop_sequences: &[String]) -> Self {
        let stops: Vec<String> = stop_sequences
            .iter()
            .filter(|s| !s.is_empty())
            .cloned()
            .collect();
        let max_len = stops.iter().map(String::len).max().unwrap_or(0);
        Self {
            stops,
            holdback_bytes: max_len.saturating_sub(1),
            buf: String::new(),
        }
    }

    fn is_active(&self) -> bool {
        !self.stops.is_empty()
    }

    fn push(&mut self, delta: &str) -> (String, Option<String>) {
        if self.stops.is_empty() {
            return (delta.to_string(), None);
        }
        self.buf.push_str(delta);
        let mut earliest: Option<(usize, &str)> = None;
        for stop in &self.stops {
            if let Some(pos) = self.buf.find(stop.as_str()) {
                match earliest {
                    None => earliest = Some((pos, stop.as_str())),
                    Some((prev_pos, prev_s))
                        if pos < prev_pos || (pos == prev_pos && stop.len() > prev_s.len()) =>
                    {
                        earliest = Some((pos, stop.as_str()));
                    }
                    _ => {}
                }
            }
        }
        if let Some((pos, stop_s)) = earliest {
            let emit = self.buf[..pos].to_string();
            let matched = stop_s.to_string();
            self.buf.clear();
            return (emit, Some(matched));
        }
        if self.buf.len() <= self.holdback_bytes {
            return (String::new(), None);
        }
        let mut cut = self.buf.len() - self.holdback_bytes;
        while cut > 0 && !self.buf.is_char_boundary(cut) {
            cut -= 1;
        }
        if cut == 0 {
            return (String::new(), None);
        }
        let emit = self.buf[..cut].to_string();
        self.buf.drain(..cut);
        (emit, None)
    }

    fn flush_remaining(&mut self) -> String {
        std::mem::take(&mut self.buf)
    }
}

pub struct EngineService {
    engine: Arc<CalderaEngine>,
    codec: Arc<dyn ChatCodec>,
    grammar_engine: Option<Arc<GrammarEngine>>,
    loop_breaker_mode: LoopBreakerMode,
    served_model_name: Option<String>,
    aux: Option<Arc<AuxModelsHost>>,
    _aux_idle_watcher: Option<AuxIdleWatcherGuard>,
    in_flight: Arc<AtomicUsize>,
    retired: AtomicBool,
    active_cancels: Arc<Mutex<HashMap<String, Arc<AtomicBool>>>>,
    activity_clock: Option<(Instant, Arc<AtomicU64>)>,
    created: u64,
}

impl EngineService {
    pub fn new(
        engine: Arc<CalderaEngine>,
        codec: Arc<dyn ChatCodec>,
        loop_breaker_mode: LoopBreakerMode,
    ) -> Self {
        Self::new_with_served_name(engine, codec, loop_breaker_mode, None)
    }

    pub fn new_with_served_name(
        engine: Arc<CalderaEngine>,
        codec: Arc<dyn ChatCodec>,
        loop_breaker_mode: LoopBreakerMode,
        served_model_name: Option<String>,
    ) -> Self {
        let grammar_engine = GrammarEngine::from_chat_codec(codec.as_ref())
            .ok()
            .map(Arc::new);
        let tags = codec.dialect().tags();
        let mut stop_tokens = codec.eos_token_ids().to_vec();
        for tag in [
            Some(tags.tool_call_open),
            Some(tags.think_close),
            tags.alt_think_close,
            (codec.dialect() == ChatDialect::DeepSeekV41).then_some(DS41_DSML_TOKEN),
        ]
        .into_iter()
        .flatten()
        {
            if let Ok(ids) = codec.encode(tag)
                && ids.len() == 1
                && !stop_tokens.contains(&ids[0])
            {
                stop_tokens.push(ids[0]);
            }
        }
        engine.set_paired_burst_stop_tokens(stop_tokens);
        let created = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(1_700_000_000);
        Self {
            engine,
            codec,
            grammar_engine,
            loop_breaker_mode,
            served_model_name: served_model_name.filter(|s| !s.trim().is_empty()),
            aux: None,
            _aux_idle_watcher: None,
            in_flight: Arc::new(AtomicUsize::new(0)),
            retired: AtomicBool::new(false),
            active_cancels: Arc::new(Mutex::new(HashMap::new())),
            activity_clock: None,
            created,
        }
    }

    pub fn in_flight(&self) -> usize {
        self.in_flight.load(Ordering::Acquire)
    }

    pub fn mark_retired(&self) {
        self.retired.store(true, Ordering::Release);
        let cancels = self
            .active_cancels
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        for c in cancels.values() {
            c.store(true, Ordering::Release);
        }
    }

    pub fn with_aux(mut self, aux: Option<Arc<AuxModelsHost>>) -> Self {
        self.aux = aux;
        self
    }

    pub fn with_aux_idle_unload_secs(mut self, idle_unload_secs: u64) -> Self {
        self._aux_idle_watcher = self.aux.as_ref().and_then(|aux| {
            AuxIdleWatcherGuard::start(
                Arc::clone(aux),
                Some(Arc::clone(&self.engine)),
                idle_unload_secs,
            )
        });
        self
    }

    pub fn with_activity_clock(mut self, epoch: Instant, last_used_ms: Arc<AtomicU64>) -> Self {
        self.activity_clock = Some((epoch, last_used_ms));
        self
    }

    pub fn engine(&self) -> &Arc<CalderaEngine> {
        &self.engine
    }

    fn effective_model_id(&self) -> String {
        self.served_model_name
            .clone()
            .unwrap_or_else(|| self.engine.config().model_id.clone())
    }

    fn check_model_match(&self, model: Option<&str>) -> Result<(), ServerError> {
        if let Some(requested) = model.map(str::trim).filter(|m| !m.is_empty()) {
            let eff = self.effective_model_id();
            let raw = self.engine.config().model_id.as_str();
            if requested != eff && requested != raw {
                return Err(ServerError::NotFound(format!(
                    "model '{requested}' not found (active: '{eff}')"
                )));
            }
        }
        Ok(())
    }

    fn build_profile_response(&self) -> Result<ProfileControlResponse, ServerError> {
        if !self.engine.is_loaded() && !self.engine.is_demoted() {
            return Err(ServerError::ServiceUnavailable(format!(
                "model '{}' is not loaded",
                sanitize_model_id(&self.effective_model_id())
            )));
        }
        let detail = self.engine.engine_profile_detail();
        let allow_nvml = !self.engine.daemon().is_cpu_only()
            && self.engine.daemon().device().is_context_retained();
        let nvml = if allow_nvml {
            NvmlTelemetryReader::open(0).and_then(|reader| {
                let snap = nvml_snapshot_to_report(reader.sample());
                NvmlBenchSummary::from_snapshots(None, Some(snap), None)
            })
        } else {
            None
        };
        let report = build_profile_detail_report(&detail, nvml, 0.0);
        let profile =
            serde_json::to_value(&report).map_err(|e| ServerError::Internal(e.to_string()))?;
        Ok(ProfileControlResponse {
            model: sanitize_model_id(&self.effective_model_id()),
            timestamps_enabled: detail.profile_timestamps_enabled,
            profile,
        })
    }
}

#[derive(Clone)]
enum ReadyService {
    Engine(Arc<EngineService>),
    AuxOnly(Arc<AuxOnlyService>),
    Registry(Arc<ModelRegistryService>),
}

pub struct DeferredEngineService {
    inner: RwLock<Option<ReadyService>>,
    served_model_name: Option<String>,
}

impl DeferredEngineService {
    pub fn new(served_model_name: Option<String>) -> Self {
        Self {
            inner: RwLock::new(None),
            served_model_name: served_model_name.filter(|s| !s.trim().is_empty()),
        }
    }

    pub fn set_ready(&self, svc: Arc<EngineService>) {
        *self.inner.write().unwrap() = Some(ReadyService::Engine(svc));
    }

    pub fn set_ready_aux_only(&self, svc: Arc<AuxOnlyService>) {
        *self.inner.write().unwrap() = Some(ReadyService::AuxOnly(svc));
    }

    pub fn set_ready_registry(&self, svc: Arc<ModelRegistryService>) {
        *self.inner.write().unwrap() = Some(ReadyService::Registry(svc));
    }

    fn ready(&self) -> Result<ReadyService, ServerError> {
        self.inner
            .read()
            .unwrap()
            .clone()
            .ok_or_else(|| ServerError::ServiceUnavailable("model is still loading".to_string()))
    }
}

impl InferenceService for DeferredEngineService {
    fn is_loaded(&self) -> bool {
        self.inner.read().unwrap().is_some()
    }

    fn served_model_name(&self) -> Option<String> {
        match self.inner.read().unwrap().as_ref() {
            Some(ReadyService::Engine(svc)) => svc.served_model_name(),
            Some(ReadyService::AuxOnly(svc)) => svc.served_model_name(),
            Some(ReadyService::Registry(svc)) => svc.served_model_name(),
            None => self.served_model_name.clone(),
        }
    }

    fn resolve_model_name(&self, requested: &str) -> Option<String> {
        match self.inner.read().unwrap().as_ref() {
            Some(ReadyService::Engine(svc)) => svc.resolve_model_name(requested),
            Some(ReadyService::AuxOnly(svc)) => svc.resolve_model_name(requested),
            Some(ReadyService::Registry(svc)) => svc.resolve_model_name(requested),
            None => self.served_model_name.clone(),
        }
    }

    fn list_models(&self) -> Vec<ModelDescriptor> {
        match self.inner.read().unwrap().as_ref() {
            Some(ReadyService::Engine(svc)) => svc.list_models(),
            Some(ReadyService::AuxOnly(svc)) => svc.list_models(),
            Some(ReadyService::Registry(svc)) => svc.list_models(),
            None => Vec::new(),
        }
    }

    fn telemetry(&self) -> TelemetryMetadata {
        match self.inner.read().unwrap().as_ref() {
            Some(ReadyService::Engine(svc)) => svc.telemetry(),
            Some(ReadyService::AuxOnly(svc)) => svc.telemetry(),
            Some(ReadyService::Registry(svc)) => svc.telemetry(),
            None => TelemetryMetadata {
                active_model: self.served_model_name.clone().unwrap_or_default(),
                ..TelemetryMetadata::default()
            },
        }
    }

    fn control_telemetry(&self) -> ControlTelemetryResponse {
        match self.inner.read().unwrap().as_ref() {
            Some(ReadyService::Engine(svc)) => svc.control_telemetry(),
            Some(ReadyService::AuxOnly(svc)) => svc.control_telemetry(),
            Some(ReadyService::Registry(svc)) => svc.control_telemetry(),
            None => ControlTelemetryResponse {
                active_model: self.served_model_name.clone().unwrap_or_default(),
                vram_used_mib: 0,
                vram_free_mib: 0,
                ram_pool_mib: 0,
                host_vmm_mapped_mib: 0,
                host_vmm_total_mib: 0,
                disk_fallback_reads: 0,
                disk_fallback_ms: 0.0,
                expert_hit_pct: 0.0,
                active_requests: 0,
                loop_breaker_events: 0,
                models: Vec::new(),
                vram_broker: None,
                host_memory_broker: None,
                gpu_scheduler: None,
            },
        }
    }

    fn swap_abl4(&self, req: SwapAbl4Request) -> Result<ControlAck, ServerError> {
        match self.ready()? {
            ReadyService::Engine(svc) => svc.swap_abl4(req),
            ReadyService::AuxOnly(svc) => svc.swap_abl4(req),
            ReadyService::Registry(svc) => svc.swap_abl4(req),
        }
    }

    fn swap_lora(&self, req: SwapLoraRequest) -> Result<ControlAck, ServerError> {
        match self.ready()? {
            ReadyService::Engine(svc) => svc.swap_lora(req),
            ReadyService::AuxOnly(svc) => svc.swap_lora(req),
            ReadyService::Registry(svc) => svc.swap_lora(req),
        }
    }

    fn set_debug_taps(&self, req: DebugTapConfig) -> Result<DebugTapStatus, ServerError> {
        match self.ready()? {
            ReadyService::Engine(svc) => svc.set_debug_taps(req),
            ReadyService::AuxOnly(svc) => svc.set_debug_taps(req),
            ReadyService::Registry(svc) => svc.set_debug_taps(req),
        }
    }

    fn get_debug_taps(&self) -> DebugTapStatus {
        match self.inner.read().unwrap().as_ref() {
            Some(ReadyService::Engine(svc)) => svc.get_debug_taps(),
            Some(ReadyService::AuxOnly(svc)) => svc.get_debug_taps(),
            Some(ReadyService::Registry(svc)) => svc.get_debug_taps(),
            None => DebugTapStatus::default(),
        }
    }

    fn get_debug_taps_for(&self, model: Option<&str>) -> DebugTapStatus {
        match self.inner.read().unwrap().as_ref() {
            Some(ReadyService::Engine(svc)) => svc.get_debug_taps_for(model),
            Some(ReadyService::AuxOnly(svc)) => svc.get_debug_taps_for(model),
            Some(ReadyService::Registry(svc)) => svc.get_debug_taps_for(model),
            None => DebugTapStatus::default(),
        }
    }

    fn get_profile_detail(
        &self,
        model: Option<&str>,
    ) -> Result<ProfileControlResponse, ServerError> {
        match self.ready()? {
            ReadyService::Engine(svc) => svc.get_profile_detail(model),
            ReadyService::AuxOnly(svc) => svc.get_profile_detail(model),
            ReadyService::Registry(svc) => svc.get_profile_detail(model),
        }
    }

    fn set_profile_control(
        &self,
        req: ProfileControlRequest,
    ) -> Result<ProfileControlResponse, ServerError> {
        match self.ready()? {
            ReadyService::Engine(svc) => svc.set_profile_control(req),
            ReadyService::AuxOnly(svc) => svc.set_profile_control(req),
            ReadyService::Registry(svc) => svc.set_profile_control(req),
        }
    }

    fn idle_release(&self) -> Result<IdleReleaseAck, ServerError> {
        match self.ready()? {
            ReadyService::Engine(svc) => svc.idle_release(),
            ReadyService::AuxOnly(svc) => svc.idle_release(),
            ReadyService::Registry(svc) => svc.idle_release(),
        }
    }

    fn idle_release_model(&self, model: Option<&str>) -> Result<IdleReleaseAck, ServerError> {
        match self.ready()? {
            ReadyService::Engine(svc) => svc.idle_release_model(model),
            ReadyService::AuxOnly(svc) => svc.idle_release_model(model),
            ReadyService::Registry(svc) => svc.idle_release_model(model),
        }
    }

    fn generate(&self, req: GenerationRequest) -> Result<GenerationStream, ServerError> {
        match self.ready()? {
            ReadyService::Engine(svc) => svc.generate(req),
            ReadyService::AuxOnly(svc) => svc.generate(req),
            ReadyService::Registry(svc) => svc.generate(req),
        }
    }

    fn embeddings(&self, req: EmbeddingsRequest) -> Result<EmbeddingsResponse, ServerError> {
        match self.ready()? {
            ReadyService::Engine(svc) => svc.embeddings(req),
            ReadyService::AuxOnly(svc) => svc.embeddings(req),
            ReadyService::Registry(svc) => svc.embeddings(req),
        }
    }

    fn rerank(&self, req: RerankRequest) -> Result<RerankResponse, ServerError> {
        match self.ready()? {
            ReadyService::Engine(svc) => svc.rerank(req),
            ReadyService::AuxOnly(svc) => svc.rerank(req),
            ReadyService::Registry(svc) => svc.rerank(req),
        }
    }

    fn cancel_request(&self, request_id: &str) -> bool {
        match self.inner.read().unwrap().as_ref() {
            Some(ReadyService::Engine(svc)) => svc.cancel_request(request_id),
            Some(ReadyService::AuxOnly(svc)) => svc.cancel_request(request_id),
            Some(ReadyService::Registry(svc)) => svc.cancel_request(request_id),
            None => false,
        }
    }

    fn models_state(&self) -> Vec<ModelRuntimeState> {
        match self.inner.read().unwrap().as_ref() {
            Some(ReadyService::Engine(svc)) => svc.models_state(),
            Some(ReadyService::AuxOnly(svc)) => svc.models_state(),
            Some(ReadyService::Registry(svc)) => svc.models_state(),
            None => Vec::new(),
        }
    }

    fn ui_state(&self) -> ServiceUiSnapshot {
        match self.inner.read().unwrap().as_ref() {
            Some(ReadyService::Engine(svc)) => svc.ui_state(),
            Some(ReadyService::AuxOnly(svc)) => svc.ui_state(),
            Some(ReadyService::Registry(svc)) => svc.ui_state(),
            None => {
                let mem = read_mem_snapshot();
                ServiceUiSnapshot {
                    telemetry: self.telemetry(),
                    models: Vec::new(),
                    slots: Vec::new(),
                    hardware: HardwareMemoryState {
                        ram_total_mib: mem.mem_total_bytes / (1 << 20),
                        ram_available_mib: mem.effective_available_bytes() / (1 << 20),
                        cgroup_limit_mib: mem.cgroup_memory_max.map(|v| v / (1 << 20)),
                        zfs_arc_mib: mem.zfs_arc_size_bytes.map(|v| v / (1 << 20)),
                        ..HardwareMemoryState::default()
                    },
                    vram_broker: None,
                    host_memory_broker: None,
                    gpu_scheduler: None,
                }
            }
        }
    }

    fn load_model(&self, model_id: &str) -> Result<ModelRuntimeState, ServerError> {
        match self.ready()? {
            ReadyService::Engine(svc) => svc.load_model(model_id),
            ReadyService::AuxOnly(svc) => svc.load_model(model_id),
            ReadyService::Registry(svc) => svc.load_model(model_id),
        }
    }

    fn unload_model(&self, model_id: &str) -> Result<IdleReleaseAck, ServerError> {
        match self.ready()? {
            ReadyService::Engine(svc) => svc.unload_model(model_id),
            ReadyService::AuxOnly(svc) => svc.unload_model(model_id),
            ReadyService::Registry(svc) => svc.unload_model(model_id),
        }
    }

    fn demote_model(&self, model_id: &str) -> Result<ModelRuntimeState, ServerError> {
        match self.ready()? {
            ReadyService::Engine(svc) => svc.demote_model(model_id),
            ReadyService::AuxOnly(svc) => svc.demote_model(model_id),
            ReadyService::Registry(svc) => svc.demote_model(model_id),
        }
    }
}

impl InferenceService for EngineService {
    fn served_model_name(&self) -> Option<String> {
        self.served_model_name.clone()
    }

    fn list_models(&self) -> Vec<ModelDescriptor> {
        let mut out = vec![ModelDescriptor {
            id: self.effective_model_id(),
            created: self.created,
            owned_by: "caldera".to_string(),
        }];
        if let Some(ref aux) = self.aux {
            out.extend(aux.list_models());
        }
        out
    }

    fn telemetry(&self) -> TelemetryMetadata {
        let t = self.engine.telemetry();
        TelemetryMetadata {
            active_model: self.served_model_name.clone().unwrap_or(t.active_model),
            vram_used_mib: t.vram_used_mib,
            vram_free_mib: t.vram_free_mib,
            ram_pool_mib: t.ram_pool_mib,
            host_vmm_mapped_mib: t.host_vmm_mapped_mib,
            host_vmm_total_mib: t.host_vmm_total_mib,
            disk_fallback_reads: t.disk_fallback_reads,
            disk_fallback_ms: t.disk_fallback_ms,
            expert_hit_pct: t.expert_hit_pct,
            active_requests: t.active_requests,
            loop_breaker_events: t.loop_breaker_events,
        }
    }

    fn control_telemetry(&self) -> ControlTelemetryResponse {
        let base = self.telemetry();
        let models = self
            .models_state()
            .iter()
            .map(ModelSlotTelemetry::from_runtime_state)
            .collect();
        let (vb, hb, gs) = daemon_snapshot_to_telemetry(&self.engine.daemon().snapshot());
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
            vram_broker: Some(vb),
            host_memory_broker: Some(hb),
            gpu_scheduler: Some(gs),
        }
    }

    fn swap_abl4(&self, req: SwapAbl4Request) -> Result<ControlAck, ServerError> {
        if self.retired.load(Ordering::Acquire) {
            return Err(ServerError::ServiceUnavailable(
                "model instance is unloading".to_string(),
            ));
        }
        self.check_model_match(req.model.as_deref())?;
        let scale = req.scale.unwrap_or(1.0);
        let state = self
            .engine
            .swap_abl4(req.path.as_deref().map(Path::new), scale)
            .map_err(|e| ServerError::Internal(e.to_string()))?;
        Ok(ControlAck {
            applied: true,
            active_path: state.path,
            scale: state.scale,
        })
    }

    fn swap_lora(&self, req: SwapLoraRequest) -> Result<ControlAck, ServerError> {
        if self.retired.load(Ordering::Acquire) {
            return Err(ServerError::ServiceUnavailable(
                "model instance is unloading".to_string(),
            ));
        }
        self.check_model_match(req.model.as_deref())?;
        let scale = req.scale.unwrap_or(1.0);
        let state = self
            .engine
            .swap_lora(req.path.as_deref().map(Path::new), scale)
            .map_err(|e| ServerError::Internal(e.to_string()))?;
        Ok(ControlAck {
            applied: true,
            active_path: state.path,
            scale: state.scale,
        })
    }

    fn set_debug_taps(&self, req: DebugTapConfig) -> Result<DebugTapStatus, ServerError> {
        if self.retired.load(Ordering::Acquire) {
            return Err(ServerError::ServiceUnavailable(
                "model instance is unloading".to_string(),
            ));
        }
        self.check_model_match(req.model.as_deref())?;
        let applied = self.engine.set_debug_taps(DebugTapSettings {
            enabled: req.enabled,
            layers: req.layers,
            capture_hidden: req.capture_hidden,
            capture_router_logits: req.capture_router_logits,
            capture_final_logits: req.capture_final_logits,
        });
        Ok(DebugTapStatus {
            enabled: applied.enabled,
            layers: applied.layers,
            capture_hidden: applied.capture_hidden,
            capture_router_logits: applied.capture_router_logits,
            capture_final_logits: applied.capture_final_logits,
            overhead_active: applied.enabled,
        })
    }

    fn get_debug_taps(&self) -> DebugTapStatus {
        let s = self.engine.get_debug_taps();
        DebugTapStatus {
            enabled: s.enabled,
            layers: s.layers,
            capture_hidden: s.capture_hidden,
            capture_router_logits: s.capture_router_logits,
            capture_final_logits: s.capture_final_logits,
            overhead_active: s.enabled,
        }
    }

    fn get_profile_detail(
        &self,
        model: Option<&str>,
    ) -> Result<ProfileControlResponse, ServerError> {
        if self.retired.load(Ordering::Acquire) {
            return Err(ServerError::ServiceUnavailable(
                "model instance is unloading".to_string(),
            ));
        }
        self.check_model_match(model)?;
        self.build_profile_response()
    }

    fn set_profile_control(
        &self,
        req: ProfileControlRequest,
    ) -> Result<ProfileControlResponse, ServerError> {
        if self.retired.load(Ordering::Acquire) {
            return Err(ServerError::ServiceUnavailable(
                "model instance is unloading".to_string(),
            ));
        }
        self.check_model_match(req.model.as_deref())?;
        if !self.engine.is_loaded() && !self.engine.is_demoted() {
            return Err(ServerError::ServiceUnavailable(format!(
                "model '{}' is not loaded",
                sanitize_model_id(&self.effective_model_id())
            )));
        }
        if let Some(ts) = req.timestamps {
            let _ = self.engine.set_profile_timestamps(ts);
        }
        if req.reset.unwrap_or(false) {
            self.engine.reset_profile();
        }
        self.build_profile_response()
    }

    fn idle_release(&self) -> Result<IdleReleaseAck, ServerError> {
        let res = self.engine.idle_release();
        let mut aux_or_dev_released = false;
        if res.active_requests == 0 {
            if let Some(ref aux) = self.aux
                && aux.release_gpu_handles()
            {
                aux_or_dev_released = true;
            }
            if self
                .engine
                .daemon()
                .release_device_if_idle()
                .unwrap_or(false)
            {
                aux_or_dev_released = true;
            }
        }
        let vram_used_mib =
            if res.active_requests == 0 && !self.engine.daemon().device().is_context_retained() {
                0
            } else {
                res.vram_used_mib
            };
        Ok(IdleReleaseAck {
            released: res.released || aux_or_dev_released,
            already_released: res.already_released && !aux_or_dev_released,
            active_requests: res.active_requests,
            vram_used_mib,
        })
    }

    fn idle_release_model(&self, model: Option<&str>) -> Result<IdleReleaseAck, ServerError> {
        self.check_model_match(model)?;
        self.idle_release()
    }

    fn load_model(&self, model_id: &str) -> Result<ModelRuntimeState, ServerError> {
        self.check_model_match(Some(model_id))?;
        self.engine
            .promote_from_warm_ram()
            .map_err(|e| ServerError::Internal(e.to_string()))?;
        self.models_state()
            .into_iter()
            .next()
            .ok_or_else(|| ServerError::NotFound(format!("model '{model_id}' not found")))
    }

    fn unload_model(&self, model_id: &str) -> Result<IdleReleaseAck, ServerError> {
        self.check_model_match(Some(model_id))?;
        self.idle_release()
    }

    fn demote_model(&self, model_id: &str) -> Result<ModelRuntimeState, ServerError> {
        self.check_model_match(Some(model_id))?;
        let active = self.in_flight();
        if active > 0 {
            return Err(ServerError::ServiceUnavailable(format!(
                "model '{}' has {active} active requests",
                self.effective_model_id()
            )));
        }
        self.engine
            .demote_to_warm_ram()
            .map_err(|e| ServerError::BadRequest(e.to_string()))?;
        self.models_state()
            .into_iter()
            .next()
            .ok_or_else(|| ServerError::NotFound(format!("model '{model_id}' not found")))
    }

    fn generate(&self, req: GenerationRequest) -> Result<GenerationStream, ServerError> {
        if self.retired.load(Ordering::Acquire) {
            return Err(ServerError::ServiceUnavailable(
                "model instance is unloading".to_string(),
            ));
        }
        let render_req = ChatRenderRequest {
            messages: req.messages.clone(),
            tools: req.prompt_tools.clone(),
            add_generation_prompt: true,
            enable_thinking: Some(req.enable_thinking),
            reasoning_effort: req.reasoning_effort.clone(),
            json_schema: req.json_schema.clone(),
        };
        let encoded = self
            .codec
            .encode_chat(&render_req)
            .map_err(|e| ServerError::BadRequest(e.to_string()))?;
        let rendered_prompt = encoded.rendered;
        let mut prompt_tokens = encoded.tokens;
        let prompt_images: Vec<ImageAttachment> = if !encoded.images.is_empty() {
            encoded.images.into_iter().map(|e| e.image).collect()
        } else {
            req.images.clone()
        };
        for img in &prompt_images {
            validate_image_bytes(&img.bytes)
                .map_err(|e| ServerError::BadRequest(format!("invalid image attachment: {e}")))?;
        }
        if !prompt_images.is_empty() && !self.engine.has_vision() {
            return Err(ServerError::BadRequest(
                "active model does not support image inputs".to_string(),
            ));
        }
        if !prompt_images.is_empty() && self.codec.dialect() == ChatDialect::DeepSeekV41 {
            let codec_img_id = self
                .codec
                .encode(DS41_IMAGE_PLACEHOLDER)
                .ok()
                .and_then(|v| (v.len() == 1).then_some(v[0]))
                .or_else(|| self.engine.vision_placeholder_token_id())
                .ok_or_else(|| {
                    ServerError::BadRequest(
                        "deepseek-v41 codec missing image placeholder token".to_string(),
                    )
                })?;
            let mut planned_list = Vec::with_capacity(prompt_images.len());
            for img in &prompt_images {
                let planned = self
                    .engine
                    .plan_media(&MediaInput::Image {
                        bytes: img.bytes.clone(),
                        media_type: img.media_type.clone(),
                    })
                    .map_err(|e| ServerError::BadRequest(e.to_string()))?;
                planned_list.push(planned);
            }
            let mut expanded = Vec::with_capacity(prompt_tokens.len());
            let mut img_idx = 0usize;
            for &tok in &prompt_tokens {
                if tok == codec_img_id {
                    let planned = planned_list.get(img_idx).ok_or_else(|| {
                        ServerError::BadRequest(
                            "prompt contains more image placeholders than attached images"
                                .to_string(),
                        )
                    })?;
                    expanded.extend_from_slice(&planned.expanded_placeholder_tokens);
                    img_idx += 1;
                } else {
                    expanded.push(tok);
                }
            }
            if img_idx != planned_list.len() {
                return Err(ServerError::BadRequest(format!(
                    "prompt contained {} image placeholders for {} images",
                    img_idx,
                    planned_list.len()
                )));
            }
            prompt_tokens = expanded;
        }
        if prompt_tokens.is_empty() {
            let fallback = if self.codec.dialect() == ChatDialect::MistralTekken {
                1
            } else {
                0
            };
            prompt_tokens.push(fallback);
        }

        let vocab = self.engine.config().vocab_size as u32;
        if let Some(&bad_tok) = prompt_tokens.iter().find(|&&t| t >= vocab) {
            return Err(ServerError::BadRequest(format!(
                "prompt contains out-of-range token id {bad_tok} >= vocab_size {vocab}"
            )));
        }

        let dialect = self.codec.dialect();
        let tags = dialect.tags();
        let disable_mistral_think = dialect == ChatDialect::MistralTekken
            && !req.enable_thinking
            && matches!(req.reasoning_effort.as_deref(), None | Some("none"));
        let disable_ds41_think = dialect == ChatDialect::DeepSeekV41
            && (!req.enable_thinking
                || req.reasoning_effort.as_deref().is_some_and(|e| {
                    matches!(
                        parse_deepseek_v41_reasoning_effort(e),
                        Ok(DeepSeekV41ReasoningEffort::Disabled)
                    )
                }));
        let disable_think = disable_mistral_think || disable_ds41_think;
        let mut persistent_banned = Vec::new();
        if disable_mistral_think {
            for tag in [Some(tags.think_open), tags.alt_think_open]
                .into_iter()
                .flatten()
            {
                if let Ok(ids) = self.codec.encode(tag)
                    && ids.len() == 1
                {
                    persistent_banned.push(ids[0]);
                }
            }
        }
        if req.tool_choice == ToolChoice::None
            && !req.prompt_tools.is_empty()
            && let Ok(ids) = self.codec.encode(tags.tool_call_open)
            && ids.len() == 1
        {
            persistent_banned.push(ids[0]);
        }

        let start_think_close = unclosed_think_close_tag(dialect, &rendered_prompt);
        let step0_allowed: Option<Vec<u32>> = match &req.tool_choice {
            ToolChoice::Any | ToolChoice::Tool(_)
                if req.enable_thinking && !disable_think && start_think_close.is_none() =>
            {
                let mut allowed = Vec::new();
                for tag in [
                    Some(tags.think_open),
                    tags.alt_think_open,
                    Some(tags.tool_call_open),
                ]
                .into_iter()
                .flatten()
                {
                    if let Ok(ids) = self.codec.encode(tag)
                        && ids.len() == 1
                        && !allowed.contains(&ids[0])
                    {
                        allowed.push(ids[0]);
                    }
                }
                if allowed.len() >= 2 {
                    Some(allowed)
                } else {
                    None
                }
            }
            _ => None,
        };

        let ctx_size = self
            .engine
            .startup_info()
            .ctx_size
            .max(prompt_tokens.len() + 1);
        let default_max_tokens = ctx_size.saturating_sub(prompt_tokens.len()).max(1);
        let max_new_tokens = req
            .max_tokens
            .map(|m| (m as usize).max(1))
            .unwrap_or(default_max_tokens);
        let initial_sampling = SamplingParams {
            temperature: req.temperature.unwrap_or(0.0),
            top_p: req.top_p.unwrap_or(1.0),
            top_k: req.top_k.unwrap_or(0) as usize,
            min_p: req.min_p.unwrap_or(0.0),
            repetition_penalty: req.repetition_penalty.unwrap_or(1.0),
            presence_penalty: req.presence_penalty.unwrap_or(0.0),
            frequency_penalty: req.frequency_penalty.unwrap_or(0.0),
            seed: req.seed.unwrap_or_else(next_random_seed),
            banned_tokens: Vec::new(),
            eos_fallback_token: self.codec.eos_token_ids().first().copied(),
        };

        let (tx, rx) = mpsc::channel(64);
        let engine = Arc::clone(&self.engine);
        let codec = Arc::clone(&self.codec);
        let grammar_engine = self.grammar_engine.clone();
        let loop_mode = self.loop_breaker_mode;
        let prompt_len = prompt_tokens.len() as u32;
        let cancel_flag = Arc::clone(&req.cancel);
        let request_id = req.request_id.clone();
        if !request_id.is_empty() {
            self.active_cancels
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(request_id.clone(), Arc::clone(&cancel_flag));
        }
        self.in_flight.fetch_add(1, Ordering::AcqRel);
        let in_flight_guard = InFlightGuard {
            in_flight: Arc::clone(&self.in_flight),
            active_cancels: Arc::clone(&self.active_cancels),
            request_id,
            activity_clock: self
                .activity_clock
                .as_ref()
                .map(|(e, a)| (*e, Arc::clone(a))),
        };

        tokio::task::spawn_blocking(move || {
            let _in_flight = in_flight_guard;
            let prompt_usage_sent = RefCell::new(false);

            let eos_ids = codec.eos_token_ids().to_vec();
            let mut sampling = initial_sampling;
            let mut completion_tokens: u32;
            let mut saw_tool_calls = false;
            let mut aborted = false;
            let mut loop_terminated = false;
            let mut hit_eos = false;
            let mut hit_stop_seq: Option<String> = None;
            let mut emitted_any_client_event = false;
            let mut retry_used = false;
            let mut stop_filter: StopSequenceFilter;

            let (mut parser, res) = loop {
                completion_tokens = 0;
                stop_filter = StopSequenceFilter::new(&req.stop_sequences);
                let active_tools = match &req.tool_choice {
                    ToolChoice::None => Vec::new(),
                    ToolChoice::Tool(name) => req
                        .tools
                        .iter()
                        .filter(|t| &t.name == name)
                        .cloned()
                        .collect(),
                    ToolChoice::Auto | ToolChoice::Any => req.tools.clone(),
                };
                let mut parser_cfg = ToolParserConfig::new(codec.dialect());
                parser_cfg.tools = active_tools.clone();
                parser_cfg.stream_tools = req.stream;
                parser_cfg.loop_breaker_mode = loop_mode;
                parser_cfg.json_answer = req.json_schema.is_some();
                parser_cfg.enable_thinking = req.enable_thinking && !disable_think;
                parser_cfg.stop_on_tool_prefix = req.keep_tool_prefix
                    || (req.tool_choice == ToolChoice::None && !req.prompt_tools.is_empty());
                let mut parser =
                    StreamingToolParser::from_rendered_prompt(parser_cfg, &rendered_prompt);

                let allow_thinking_first = req.enable_thinking
                    && !disable_think
                    && (start_think_close.is_some() || step0_allowed.is_some());
                let thinking_enabled_eff = req.enable_thinking && !disable_think;

                let grammar_ctrl = RefCell::new(if let Some(ref ge) = grammar_engine {
                    let built = if !active_tools.is_empty() {
                        let cfg = match &req.tool_choice {
                            ToolChoice::Any | ToolChoice::Tool(_) => {
                                let base = LazyGrammarConfig::forced_tool_calls(
                                    codec.dialect(),
                                    active_tools.clone(),
                                    allow_thinking_first,
                                );
                                if thinking_enabled_eff && !allow_thinking_first {
                                    base.with_optional_think(true)
                                } else {
                                    base
                                }
                            }
                            _ => {
                                if let Some(ref schema) = req.json_schema {
                                    LazyGrammarConfig::tool_calls_or_json_schema_with_thinking(
                                        codec.dialect(),
                                        active_tools.clone(),
                                        schema.clone(),
                                        start_think_close.is_some(),
                                        thinking_enabled_eff,
                                    )
                                } else {
                                    LazyGrammarConfig::for_tool_calls(
                                        codec.dialect(),
                                        active_tools.clone(),
                                    )
                                }
                            }
                        };
                        ge.create_lazy_controller(cfg).ok()
                    } else if let Some(ref schema) = req.json_schema {
                        ge.create_lazy_controller(LazyGrammarConfig::json_schema_with_thinking(
                            codec.dialect(),
                            schema.clone(),
                            start_think_close.is_some(),
                            thinking_enabled_eff,
                        ))
                        .ok()
                    } else {
                        None
                    };
                    built.map(|mut ctrl| {
                        if start_think_close.is_some() {
                            ctrl.set_in_think(true);
                        }
                        ctrl
                    })
                } else {
                    None
                });

                let pending_banned_tokens: RefCell<Vec<u32>> = RefCell::new(Vec::new());
                let grammar_stopped: RefCell<bool> = RefCell::new(false);
                let step_counter: RefCell<usize> = RefCell::new(0);
                let mut decode_stream = CodecStreamDecoder::new(Arc::clone(&codec));
                let mut retry_temp: Option<f32> = None;
                let mut failed_tool_token: Option<u32> = None;
                let mut recent_tokens: Vec<u32> = Vec::new();
                let tool_close_tok: Option<u32> = tags
                    .tool_call_close
                    .and_then(|t| codec.encode(t).ok())
                    .and_then(|v| (v.len() == 1).then_some(v[0]));

                let single_tok_triggers = matches!(codec.dialect(), ChatDialect::MistralTekken)
                    && codec.encode("[TOOL_CALLS]").is_ok_and(|v| v.len() == 1)
                    && codec.encode("[/THINK]").is_ok_and(|v| v.len() == 1);
                let allow_paired_spec = step0_allowed.is_none()
                    && (grammar_ctrl.borrow().is_none() || single_tok_triggers);
                let mut prefill_cb = |done: u32, total: u32, tok_s: f64| {
                    let _ = tx.try_send(GenerationEvent::PrefillProgress { done, total, tok_s });
                };
                let mut prefill_done_cb = |cached_tokens: u32| {
                    if !*prompt_usage_sent.borrow() {
                        *prompt_usage_sent.borrow_mut() = true;
                        let _ = tx.blocking_send(GenerationEvent::PromptUsage {
                            prompt_tokens: prompt_len,
                            cached_tokens,
                        });
                    }
                };
                let mut constraint_provider = ServiceConstraintProvider {
                    step_counter: &step_counter,
                    step0_allowed: step0_allowed.as_deref(),
                    pending_banned_tokens: &pending_banned_tokens,
                    grammar_ctrl: &grammar_ctrl,
                    grammar_stopped: &grammar_stopped,
                    eos_ids: &eos_ids,
                };
                let res = engine.run_generation_constrained(
                    &prompt_tokens,
                    &prompt_images,
                    max_new_tokens,
                    sampling.clone(),
                    RequestPriority::Interactive,
                    false,
                    &persistent_banned,
                    allow_paired_spec,
                    Some(Arc::clone(&cancel_flag)),
                    Some(&mut prefill_cb),
                    Some(&mut prefill_done_cb),
                    &mut constraint_provider,
                    |info| {
                        *step_counter.borrow_mut() += 1;
                        pending_banned_tokens.borrow_mut().clear();
                        if *grammar_stopped.borrow() || eos_ids.contains(&info.token_id) {
                            hit_eos = true;
                            return Ok(TokenStepDecision::Stop);
                        }
                        completion_tokens += 1;
                        recent_tokens.push(info.token_id);
                        if recent_tokens.len() > 256 {
                            recent_tokens.drain(..128);
                        }
                        let piece = match decode_stream.step(info.token_id) {
                            Ok(Some(text)) => text,
                            Ok(None) => String::new(),
                            Err(_) => {
                                decode_stream = CodecStreamDecoder::new(Arc::clone(&codec));
                                decode_stream
                                    .step(info.token_id)
                                    .ok()
                                    .flatten()
                                    .unwrap_or_default()
                            }
                        };
                        if let Some(ref mut ctrl) = *grammar_ctrl.borrow_mut() {
                            let _ = ctrl.commit_token(info.token_id, &piece);
                        }
                        let step_out = parser.observe_token(info.token_id, info.p_max, &piece);
                        let mut hit_tool_prefix_stop = false;
                        match step_out.recovery {
                            RecoveryAction::None | RecoveryAction::Observed => {}
                            RecoveryAction::StopSequence => {
                                hit_tool_prefix_stop = true;
                            }
                            RecoveryAction::NudgeBanToken(ban) => {
                                pending_banned_tokens.borrow_mut().push(ban);
                            }
                            RecoveryAction::ForceCloseThinkAndRollback { rollback_tokens } => {
                                let thinking_streamed = req.enable_thinking && !disable_think;
                                let effective_rb = if thinking_streamed { 0 } else { rollback_tokens };
                                if effective_rb == 0 {
                                    for ev in step_out.events {
                                        if let ParseEvent::ThinkingDelta(t) = ev {
                                            if thinking_streamed {
                                                emitted_any_client_event = true;
                                            }
                                            if tx
                                                .blocking_send(GenerationEvent::ThinkingDelta(t))
                                                .is_err()
                                            {
                                                cancel_flag.store(true, Ordering::Release);
                                                return Ok(TokenStepDecision::Stop);
                                            }
                                        }
                                    }
                                }
                                if effective_rb > 0
                                    && let Some(ref mut ctrl) = *grammar_ctrl.borrow_mut()
                                    && let Err(e) = ctrl.rollback(effective_rb)
                                {
                                    log_warn("grammar", &format!("think-close rollback failed: {e}"));
                                }
                                decode_stream = CodecStreamDecoder::new(Arc::clone(&codec));
                                let close_str = parser
                                    .active_think_close_tag()
                                    .or(start_think_close)
                                    .unwrap_or(tags.think_close);
                                let expects_structured_after_think =
                                    grammar_ctrl.borrow().is_some();
                                let close_injected = if thinking_streamed
                                    && !expects_structured_after_think
                                    && codec.dialect() != ChatDialect::MuseGlimmer
                                {
                                    format!("{close_str}\n")
                                } else {
                                    close_str.to_string()
                                };
                                let inject_tokens = codec.encode(&close_injected).unwrap_or_default();
                                if let Some(ref mut ctrl) = *grammar_ctrl.borrow_mut() {
                                    for &itok in &inject_tokens {
                                        let ipiece = codec.decode_raw(&[itok]).unwrap_or_default();
                                        if let Err(e) = ctrl.commit_token(itok, &ipiece) {
                                            log_warn(
                                                "grammar",
                                                &format!(
                                                    "think-close inject commit_token failed: {e}"
                                                ),
                                            );
                                        }
                                    }
                                }
                                completion_tokens = completion_tokens
                                    .saturating_sub(effective_rb as u32)
                                    .saturating_add(inject_tokens.len() as u32);
                                parser.force_exit_thinking();
                                log_warn(
                                    "loop",
                                    &format!(
                                        "force-closing thinking block after dead cycle rollback={effective_rb} completion_tokens={completion_tokens}"
                                    ),
                                );
                                return Ok(TokenStepDecision::RollbackAndInject {
                                    rollback_tokens: effective_rb,
                                    inject_tokens,
                                });
                            }
                            RecoveryAction::TerminateLoop => {
                                loop_terminated = true;
                                log_warn(
                                    "loop",
                                    &format!(
                                        "terminating generation after sustained dead cycle completion_tokens={completion_tokens}"
                                    ),
                                );
                                return Ok(TokenStepDecision::Stop);
                            }
                            RecoveryAction::RollbackAndRetryTool {
                                rollback_tokens,
                                retry_temperature,
                            } => {
                                let offending = if tool_close_tok == Some(info.token_id) {
                                    let back = rollback_tokens.min(recent_tokens.len());
                                    recent_tokens
                                        .get(recent_tokens.len().saturating_sub(back))
                                        .copied()
                                        .filter(|&t| Some(t) != tool_close_tok)
                                } else {
                                    Some(info.token_id)
                                };
                                if !retry_used && !emitted_any_client_event {
                                    if let Some(ref mut ctrl) = *grammar_ctrl.borrow_mut()
                                        && let Err(e) = ctrl.rollback(rollback_tokens)
                                    {
                                        log_warn(
                                            "grammar",
                                            &format!("tool retry rollback failed: {e}"),
                                        );
                                    }
                                    decode_stream = CodecStreamDecoder::new(Arc::clone(&codec));
                                    retry_temp = Some(retry_temperature);
                                    failed_tool_token = offending;
                                    return Ok(TokenStepDecision::Stop);
                                }
                                if !saw_tool_calls && rollback_tokens > 0 {
                                    if let Some(ref mut ctrl) = *grammar_ctrl.borrow_mut()
                                        && let Err(e) = ctrl.rollback(rollback_tokens)
                                    {
                                        log_warn(
                                            "grammar",
                                            &format!("in-place tool rollback failed: {e}"),
                                        );
                                    }
                                    decode_stream = CodecStreamDecoder::new(Arc::clone(&codec));
                                    if let Some(tok) = offending {
                                        pending_banned_tokens.borrow_mut().push(tok);
                                    }
                                    completion_tokens =
                                        completion_tokens.saturating_sub(rollback_tokens as u32);
                                    return Ok(TokenStepDecision::RollbackAndInject {
                                        rollback_tokens,
                                        inject_tokens: Vec::new(),
                                    });
                                }
                                aborted = true;
                                return Ok(TokenStepDecision::Stop);
                            }
                            RecoveryAction::AbortToolCall { .. } => {
                                aborted = true;
                            }
                        }
                        let usage = TokenUsage {
                            prompt_tokens: prompt_len,
                            completion_tokens,
                        };
                        let mut emitted_monitor_tick = false;
                        for ev in step_out.events {
                            match ev {
                                ParseEvent::TextDelta(t) => {
                                    let (safe, matched) = stop_filter.push(&t);
                                    if !safe.is_empty() {
                                        emitted_any_client_event = true;
                                        emitted_monitor_tick = true;
                                        if tx
                                            .blocking_send(GenerationEvent::TextDelta(safe))
                                            .is_err()
                                        {
                                            cancel_flag.store(true, Ordering::Release);
                                            return Ok(TokenStepDecision::Stop);
                                        }
                                    }
                                    if let Some(stop_s) = matched {
                                        hit_stop_seq = Some(stop_s);
                                        return Ok(TokenStepDecision::Stop);
                                    }
                                }
                                ParseEvent::ThinkingDelta(t) => {
                                    if req.enable_thinking && !disable_think {
                                        emitted_any_client_event = true;
                                    }
                                    if !t.is_empty() {
                                        emitted_monitor_tick = true;
                                    }
                                    if tx.blocking_send(GenerationEvent::ThinkingDelta(t)).is_err()
                                    {
                                        cancel_flag.store(true, Ordering::Release);
                                        return Ok(TokenStepDecision::Stop);
                                    }
                                }
                                other => {
                                    if stop_filter.is_active() {
                                        let tail = stop_filter.flush_remaining();
                                        if !tail.is_empty() {
                                            emitted_any_client_event = true;
                                            emitted_monitor_tick = true;
                                            if tx
                                                .blocking_send(GenerationEvent::TextDelta(tail))
                                                .is_err()
                                            {
                                                cancel_flag.store(true, Ordering::Release);
                                                return Ok(TokenStepDecision::Stop);
                                            }
                                        }
                                    }
                                    match &other {
                                        ParseEvent::ToolCallStart { name, .. } => {
                                            saw_tool_calls = true;
                                            if !name.is_empty() {
                                                emitted_monitor_tick = true;
                                            }
                                        }
                                        ParseEvent::ToolCallArgsDelta { delta, .. } => {
                                            if !delta.is_empty() {
                                                emitted_monitor_tick = true;
                                            }
                                        }
                                        ParseEvent::ToolCallComplete(_) => saw_tool_calls = true,
                                        ParseEvent::ToolCallAborted { .. } => {
                                            aborted = true;
                                            return Ok(TokenStepDecision::Stop);
                                        }
                                        _ => {}
                                    }
                                    emitted_any_client_event = true;
                                    if tx
                                        .blocking_send(GenerationEvent::from_parse_event(
                                            other, usage,
                                        ))
                                        .is_err()
                                    {
                                        cancel_flag.store(true, Ordering::Release);
                                        return Ok(TokenStepDecision::Stop);
                                    }
                                }
                            }
                        }
                        if !aborted && !hit_tool_prefix_stop && !emitted_monitor_tick {
                            let tool_preview = if parser.in_tool_call() {
                                piece
                            } else {
                                String::new()
                            };
                            let _ = tx.try_send(GenerationEvent::DecodeTick { tool_preview });
                        }
                        if aborted {
                            return Ok(TokenStepDecision::Stop);
                        }
                        if hit_tool_prefix_stop {
                            hit_stop_seq = Some(tags.tool_call_open.to_string());
                            return Ok(TokenStepDecision::Stop);
                        }
                        Ok(TokenStepDecision::Continue)
                    },
                );

                if let Some(ref ctrl) = *grammar_ctrl.borrow() {
                    engine.record_grammar_stats(ctrl.stats());
                }

                if res.is_ok()
                    && let Some(temp) = retry_temp
                    && !retry_used
                {
                    retry_used = true;
                    aborted = false;
                    loop_terminated = false;
                    hit_eos = false;
                    hit_stop_seq = None;
                    saw_tool_calls = false;
                    sampling.temperature = temp;
                    sampling.seed = sampling.seed.wrapping_add(1);
                    if let Some(tok) = failed_tool_token {
                        sampling.banned_tokens.push(tok);
                    }
                    continue;
                }
                break (parser, res);
            };

            let usage = TokenUsage {
                prompt_tokens: prompt_len,
                completion_tokens,
            };
            match res {
                Ok(run) => {
                    if cancel_flag.load(Ordering::Acquire) {
                        return;
                    }
                    if !*prompt_usage_sent.borrow() {
                        *prompt_usage_sent.borrow_mut() = true;
                        let _ = tx.blocking_send(GenerationEvent::PromptUsage {
                            prompt_tokens: prompt_len,
                            cached_tokens: run.cached_tokens as u32,
                        });
                    }
                    if !aborted && hit_stop_seq.is_none() {
                        let tail = stop_filter.flush_remaining();
                        if !tail.is_empty() {
                            let _ = tx.blocking_send(GenerationEvent::TextDelta(tail));
                        }
                    }
                    if !aborted {
                        for ev in parser.finish() {
                            if matches!(ev, ParseEvent::ToolCallComplete(_)) {
                                saw_tool_calls = true;
                            }
                            if matches!(ev, ParseEvent::ToolCallAborted { .. }) {
                                aborted = true;
                                continue;
                            }
                            let _ = tx.blocking_send(GenerationEvent::from_parse_event(ev, usage));
                        }
                    }
                    let ttft_ms = (run.ttft_ns as f64) / 1e6;
                    let dec_tok_s = if run.decode_ns > 0 && completion_tokens > 0 {
                        (completion_tokens as f64) / ((run.decode_ns as f64) / 1e9)
                    } else {
                        0.0
                    };
                    let metrics = GenerationMetrics {
                        cached_tokens: run.cached_tokens as u32,
                        ttft_ms,
                        dec_tok_s,
                        expert_hit_pct: run.expert_hit_pct,
                        mtp_accepted: run.mtp_accepted,
                        mtp_drafts: run.mtp_drafts,
                        batch_size: run.batch_size,
                    };
                    if aborted {
                        let _ = tx.blocking_send(GenerationEvent::Metrics(metrics));
                        let _ = tx.blocking_send(GenerationEvent::Abort {
                            reason: AbortReason::RetryableToolFailure,
                            usage,
                        });
                    } else if loop_terminated {
                        let _ = tx.blocking_send(GenerationEvent::Metrics(metrics));
                        let _ = tx.blocking_send(GenerationEvent::Abort {
                            reason: AbortReason::LoopTerminated,
                            usage,
                        });
                    } else {
                        let stop = resolve_generation_stop(
                            saw_tool_calls,
                            hit_eos,
                            hit_stop_seq.is_some(),
                            run.hit_max_tokens,
                            completion_tokens,
                            max_new_tokens,
                        );
                        let _ = tx.blocking_send(GenerationEvent::Done(GenerationSummary {
                            stop,
                            stop_sequence: hit_stop_seq,
                            usage,
                            metrics,
                        }));
                    }
                }
                Err(e) => {
                    if cancel_flag.load(Ordering::Acquire) {
                        return;
                    }
                    log_warn("engine", &format!("generation failed: {e}"));
                    let _ = tx.blocking_send(GenerationEvent::Abort {
                        reason: AbortReason::InternalError,
                        usage,
                    });
                }
            }
        });

        Ok(rx)
    }

    fn embeddings(&self, req: EmbeddingsRequest) -> Result<EmbeddingsResponse, ServerError> {
        let Some(ref aux) = self.aux else {
            return Err(ServerError::NotFound(
                "embeddings model is not loaded".to_string(),
            ));
        };
        aux.embeddings_with_engine(req, Some(&self.engine))
    }

    fn rerank(&self, req: RerankRequest) -> Result<RerankResponse, ServerError> {
        let Some(ref aux) = self.aux else {
            return Err(ServerError::NotFound(
                "reranker model is not loaded".to_string(),
            ));
        };
        aux.rerank_with_engine(req, Some(&self.engine))
    }

    fn cancel_request(&self, request_id: &str) -> bool {
        if let Some(flag) = self
            .active_cancels
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(request_id)
        {
            flag.store(true, Ordering::Release);
            true
        } else {
            false
        }
    }

    fn models_state(&self) -> Vec<ModelRuntimeState> {
        let (snap, vram_b, host_ram_b, demoted, gpu_active, cpu_active) =
            self.engine.ui_model_metrics_nonblocking();
        let active = gpu_active || cpu_active;
        let residency = if gpu_active {
            ModelResidency::CoResidentVram
        } else if cpu_active || demoted {
            ModelResidency::WarmRam
        } else {
            ModelResidency::Cold
        };
        let host_ram_mib = (host_ram_b as u64) / (1 << 20);
        let ram_mib = host_ram_mib.max(snap.telemetry.ram_pool_mib);
        let vram_mib = if gpu_active {
            let model_vram = (vram_b as u64) / (1 << 20);
            if model_vram > 0 {
                model_vram
            } else {
                snap.telemetry.vram_used_mib
            }
        } else {
            0
        };
        let last_used_ms = self
            .activity_clock
            .as_ref()
            .map(|(_, a)| a.load(Ordering::Acquire))
            .unwrap_or(0);
        let mut out = vec![ModelRuntimeState {
            id: self.effective_model_id(),
            residency,
            active,
            vram_mib,
            ram_mib,
            host_ram_mib: ram_mib,
            ctx_size: Some(snap.ctx_size),
            kv_dtype: Some(kv_dtype_name(snap.kv_dtype).to_string()),
            active_requests: self.in_flight(),
            last_used_ms,
            aliases: Vec::new(),
            is_default: true,
            role: Some("llm".to_string()),
        }];
        if let Some(ref aux) = self.aux {
            out.extend(aux.model_runtime_states());
        }
        out
    }

    fn ui_state(&self) -> ServiceUiSnapshot {
        self.ui_state_with_aux(true)
    }
}

impl EngineService {
    pub(crate) fn ui_state_with_aux(&self, include_aux: bool) -> ServiceUiSnapshot {
        let snap = self.engine.ui_snapshot();
        let model_id = self.effective_model_id();
        let mut telemetry = TelemetryMetadata {
            active_model: model_id.clone(),
            vram_used_mib: snap.telemetry.vram_used_mib,
            vram_free_mib: snap.telemetry.vram_free_mib,
            ram_pool_mib: snap.telemetry.ram_pool_mib,
            host_vmm_mapped_mib: snap.telemetry.host_vmm_mapped_mib,
            host_vmm_total_mib: snap.telemetry.host_vmm_total_mib,
            disk_fallback_reads: snap.telemetry.disk_fallback_reads,
            disk_fallback_ms: snap.telemetry.disk_fallback_ms,
            expert_hit_pct: snap.telemetry.expert_hit_pct,
            active_requests: snap.telemetry.active_requests,
            loop_breaker_events: snap.telemetry.loop_breaker_events,
        };
        if !self.engine.is_loaded() {
            telemetry.active_model.clear();
        }
        let slots = snap
            .slots
            .into_iter()
            .map(|s| SlotState {
                id: s.id,
                state: if s.in_decode {
                    "decode".to_string()
                } else if s.busy {
                    "prefill".to_string()
                } else if s.tokens > 0 {
                    "cached".to_string()
                } else {
                    "idle".to_string()
                },
                request_id: None,
                model: Some(model_id.clone()),
                prompt_tokens: s.tokens as u32,
                cached_tokens: if s.busy { 0 } else { s.tokens as u32 },
                generated_tokens: 0,
                ctx_size: Some(s.ctx_size),
            })
            .collect();
        let aux_vram_mib = if include_aux {
            self.aux
                .as_ref()
                .map_or(0, |a| (a.vram_cache_bytes() as u64) / (1 << 20))
        } else {
            0
        };
        let hardware = HardwareMemoryState {
            vram_total_mib: snap.vram_total_mib,
            vram_used_mib: snap.telemetry.vram_used_mib,
            vram_free_mib: snap.telemetry.vram_free_mib,
            vram_weights_mib: snap.vram_weights_mib.saturating_add(aux_vram_mib),
            vram_experts_mib: snap.vram_experts_mib,
            vram_kv_mib: snap.vram_kv_mib,
            ram_total_mib: snap.ram_total_mib,
            ram_available_mib: snap.ram_available_mib,
            ram_pool_mib: snap.telemetry.ram_pool_mib,
            cgroup_limit_mib: snap.cgroup_limit_mib,
            zfs_arc_mib: snap.zfs_arc_mib,
        };
        if include_aux {
            let (vb, hb, gs) = daemon_snapshot_to_telemetry(&self.engine.daemon().snapshot());
            ServiceUiSnapshot {
                telemetry,
                models: self.models_state(),
                slots,
                hardware,
                vram_broker: Some(vb),
                host_memory_broker: Some(hb),
                gpu_scheduler: Some(gs),
            }
        } else {
            ServiceUiSnapshot {
                telemetry,
                models: Vec::new(),
                slots,
                hardware,
                vram_broker: None,
                host_memory_broker: None,
                gpu_scheduler: None,
            }
        }
    }
}

fn resolve_generation_stop(
    saw_tool_calls: bool,
    hit_eos: bool,
    hit_stop_seq: bool,
    hit_max_tokens: bool,
    completion_tokens: u32,
    max_new_tokens: usize,
) -> GenerationStop {
    if hit_stop_seq {
        GenerationStop::StopSequence
    } else if hit_eos {
        if saw_tool_calls {
            GenerationStop::ToolCalls
        } else {
            GenerationStop::Stop
        }
    } else if hit_max_tokens || completion_tokens as usize >= max_new_tokens {
        GenerationStop::Length
    } else if saw_tool_calls {
        GenerationStop::ToolCalls
    } else {
        GenerationStop::Stop
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use caldera_codec::HfChatCodec;
    use serde_json::json;
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

    fn gpt2_byte_to_unicode() -> [char; 256] {
        let mut bs: Vec<u8> = (b'!'..=b'~')
            .chain(0xa1u8..=0xacu8)
            .chain(0xaeu8..=0xffu8)
            .collect();
        let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
        let mut n = 0u32;
        for b in 0u8..=255u8 {
            if !bs.contains(&b) {
                bs.push(b);
                cs.push(256 + n);
                n += 1;
            }
        }
        let mut table = ['\0'; 256];
        for (b, c) in bs.into_iter().zip(cs) {
            table[b as usize] = char::from_u32(c).unwrap();
        }
        table
    }

    #[test]
    fn aux_model_matches_normalized_hf_and_gguf_names() {
        let emb_id = "Jina Embeddings v5 Text Small Retrieval";
        let emb_path = Path::new("v5-small-retrieval-F16.gguf");
        assert!(aux_model_matches(
            "jinaai/jina-embeddings-v5-text-small-retrieval",
            emb_id,
            emb_path
        ));
        assert!(aux_model_matches("v5-small-retrieval", emb_id, emb_path));
        assert!(aux_model_matches(
            "v5-small-retrieval-F16",
            emb_id,
            emb_path
        ));
        assert!(aux_model_matches(
            "Jina Embeddings v5 Text Small Retrieval",
            emb_id,
            emb_path
        ));
        assert!(aux_model_matches("", emb_id, emb_path));
        assert!(aux_model_matches("   ", emb_id, emb_path));
        assert!(!aux_model_matches(
            "totally-different-model",
            emb_id,
            emb_path
        ));
        assert!(!aux_model_matches("---", emb_id, emb_path));
        assert!(!aux_model_matches("org/", emb_id, emb_path));
        assert!(!aux_model_matches("retrieval", emb_id, emb_path));
        assert!(!aux_model_matches("f16", emb_id, emb_path));
        assert!(!aux_model_matches("small-retrieval", emb_id, emb_path));
        assert!(!aux_model_matches("bogus/retrieval", emb_id, emb_path));
        assert!(!aux_model_matches("модель", emb_id, emb_path));
        assert!(!aux_model_matches("ééé", emb_id, emb_path));

        let rr_id = "Qwen Qwen3 Reranker 0.6B";
        let rr_path = Path::new("Qwen3-Reranker-0.6B-BF16.gguf");
        assert!(aux_model_matches(
            "Qwen/Qwen3-Reranker-0.6B",
            rr_id,
            rr_path
        ));
        assert!(aux_model_matches("Qwen3-Reranker-0.6B", rr_id, rr_path));
        assert!(aux_model_matches(
            "Qwen3-Reranker-0.6B-BF16.gguf",
            rr_id,
            rr_path
        ));
        assert!(aux_model_matches(
            "Qwen Qwen3 Reranker 0.6B",
            rr_id,
            rr_path
        ));
        assert!(aux_model_matches("", rr_id, rr_path));
        assert!(!aux_model_matches("6b", rr_id, rr_path));
        assert!(!aux_model_matches("0.6B", rr_id, rr_path));
        assert!(!aux_model_matches("bf16", rr_id, rr_path));
        assert!(!aux_model_matches("bogus/6b", rr_id, rr_path));
        assert!(!aux_model_matches(
            "totally-different-model",
            rr_id,
            rr_path
        ));

        let quant_path = Path::new("custom-embed-Q4_K_M.gguf");
        assert!(aux_model_matches("custom-embed", "other-name", quant_path));
        let q5_path = Path::new("custom-embed-Q5_K.gguf");
        assert!(aux_model_matches("custom-embed", "other-name", q5_path));
        let q6_path = Path::new("custom-embed-Q6_K.gguf");
        assert!(aux_model_matches("custom-embed", "other-name", q6_path));
        let q8_path = Path::new("custom-embed-Q8_0.gguf");
        assert!(aux_model_matches("custom-embed", "other-name", q8_path));
        let generic_path = Path::new("model.gguf");
        assert!(!aux_model_matches(
            "totally-different-model",
            emb_id,
            generic_path
        ));
    }

    #[test]
    fn resolve_generation_stop_prefers_eos_on_final_step() {
        assert_eq!(
            resolve_generation_stop(false, true, false, false, 8, 8),
            GenerationStop::Stop
        );
        assert_eq!(
            resolve_generation_stop(false, false, false, true, 8, 8),
            GenerationStop::Length
        );
        assert_eq!(
            resolve_generation_stop(false, false, true, false, 8, 8),
            GenerationStop::StopSequence
        );
        assert_eq!(
            resolve_generation_stop(true, true, false, false, 8, 8),
            GenerationStop::ToolCalls
        );
        assert_eq!(
            resolve_generation_stop(true, false, true, false, 4, 8),
            GenerationStop::StopSequence
        );
        assert_eq!(
            resolve_generation_stop(true, false, false, true, 8, 8),
            GenerationStop::Length
        );
    }

    #[test]
    fn decode_stream_reassembles_split_multibyte_utf8() {
        let table = gpt2_byte_to_unicode();
        let mut vocab = serde_json::Map::new();
        for (b, ch) in table.iter().enumerate() {
            vocab.insert(ch.to_string(), json!(b));
        }
        let tok_json = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {
                    "id": 256,
                    "content": "<|im_end|>",
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": true
                }
            ],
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
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "caldera_decode_stream_{}_{}",
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("tokenizer.json"),
            serde_json::to_vec(&tok_json).unwrap(),
        )
        .unwrap();
        let codec: Arc<dyn ChatCodec> = Arc::new(HfChatCodec::from_dir(&dir).unwrap());
        let generated = codec.encode("\u{20AC}\u{1F600}").unwrap();
        assert_eq!(generated.len(), 7);

        let mut stream = CodecStreamDecoder::new(Arc::clone(&codec));
        let mut out = String::new();
        for tok in generated {
            if let Some(piece) = stream.step(tok).unwrap() {
                assert!(!piece.contains(char::REPLACEMENT_CHARACTER));
                out.push_str(&piece);
            }
        }
        assert_eq!(out, "\u{20AC}\u{1F600}");
        let _ = fs::remove_dir_all(&dir);
    }

    async fn http_json(
        addr: std::net::SocketAddr,
        method: &str,
        path: &str,
        body: Option<&str>,
    ) -> (u16, serde_json::Value) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        let payload = body.unwrap_or("");
        let req = if body.is_some() {
            format!(
                "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                payload.len()
            )
        } else {
            format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
        };
        stream.write_all(req.as_bytes()).await.unwrap();
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).await.unwrap();
        let text = String::from_utf8(raw).unwrap();
        let (head, body_str) = text.split_once("\r\n\r\n").unwrap();
        let status: u16 = head
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        (status, serde_json::from_str(body_str).unwrap())
    }

    #[test]
    fn stop_sequence_filter_holds_back_without_leakage() {
        let mut f = StopSequenceFilter::new(&["STOP".to_string(), "END!".to_string()]);
        let mut emitted = String::new();
        let mut matched = None;
        for chunk in ["hel", "lo ST", "OP trailing"] {
            let (out, m) = f.push(chunk);
            emitted.push_str(&out);
            if m.is_some() {
                matched = m;
                break;
            }
        }
        assert_eq!(matched.as_deref(), Some("STOP"));
        assert_eq!(emitted, "hello ");

        let mut f2 = StopSequenceFilter::new(&["</done>".to_string()]);
        let (o1, m1) = f2.push("abc</done>xyz");
        assert_eq!(o1, "abc");
        assert_eq!(m1.as_deref(), Some("</done>"));

        let mut f3 = StopSequenceFilter::new(&["STOP".to_string()]);
        let mut clean = String::new();
        for chunk in ["привет ", "ST", " мир"] {
            let (out, m) = f3.push(chunk);
            assert!(m.is_none());
            clean.push_str(&out);
        }
        clean.push_str(&f3.flush_remaining());
        assert_eq!(clean, "привет ST мир");
    }

    #[tokio::test]
    async fn aux_only_http_server_serves_real_embeddings_and_rerank() {
        let Ok(emb_env) = std::env::var("CALDERA_TEST_EMBED_MODEL") else {
            return;
        };
        let Ok(rr_env) = std::env::var("CALDERA_TEST_RERANK_MODEL") else {
            return;
        };
        let emb_path = Path::new(&emb_env);
        let rr_path = Path::new(&rr_env);
        if !emb_path.exists() || !rr_path.exists() {
            return;
        }
        let aux = Arc::new(AuxModelsHost::load(Some(emb_path), Some(rr_path)).unwrap());
        let aux_ref = Arc::clone(&aux);
        let svc = Arc::new(AuxOnlyService::new(aux, None));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = caldera_server::serve_listener(listener, svc).await;
        });

        let (st, health) = http_json(addr, "GET", "/health", None).await;
        assert_eq!(st, 200);
        assert_eq!(health["loaded"], true);

        let (st, models) = http_json(addr, "GET", "/v1/models", None).await;
        assert_eq!(st, 200);
        assert_eq!(models["data"].as_array().unwrap().len(), 2);

        for req_model in [
            "v5-small-retrieval",
            "jinaai/jina-embeddings-v5-text-small-retrieval",
        ] {
            let emb_body = json!({
                "model": req_model,
                "input": ["Rust CUDA inference engine", "NixOS flakes"],
                "dimensions": 256
            })
            .to_string();
            let (st, emb_json) = http_json(addr, "POST", "/v1/embeddings", Some(&emb_body)).await;
            assert_eq!(st, 200);
            assert_eq!(emb_json["object"], "list");
            let emb_data = emb_json["data"].as_array().unwrap();
            assert_eq!(emb_data.len(), 2);
            assert_eq!(emb_data[0]["embedding"].as_array().unwrap().len(), 256);
        }

        let rr_body = json!({
            "model": "Qwen/Qwen3-Reranker-0.6B",
            "query": "How to build a NixOS flake?",
            "documents": [
                "Chocolate cake baking recipe.",
                "Run nix build .#package to evaluate and build a Nix flake output."
            ],
            "top_n": 2,
            "return_documents": true
        })
        .to_string();
        for route in ["/v1/rerank", "/rerank"] {
            let (st, rr_json) = http_json(addr, "POST", route, Some(&rr_body)).await;
            assert_eq!(st, 200);
            let results = rr_json["results"].as_array().unwrap();
            assert_eq!(results.len(), 2);
            assert_eq!(results[0]["index"], 1);
            assert!(results[0]["relevance_score"].as_f64().unwrap() > 0.7);
            assert!(results[1]["relevance_score"].as_f64().unwrap() < 0.3);
            assert!(
                results[0]["document"]["text"]
                    .as_str()
                    .unwrap()
                    .contains("nix build")
            );
        }

        if aux_ref.vram_cache_bytes() > 0
            && let Some(daemon) = aux_ref.daemon()
        {
            let freed = daemon.request_peer_vram_shrink(1 << 20, None);
            assert!(freed > 0);
            assert_eq!(aux_ref.vram_cache_bytes(), 0);
        }

        server.abort();
    }

    #[tokio::test]
    async fn multishard_qwen4exp_gguf_chat_completions_and_inspect_e2e() {
        let Ok(probe_rt) = CudaRuntime::new(0) else {
            return;
        };
        drop(probe_rt);

        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "caldera-cli-qwen4exp-e2e-{}-{}",
            std::process::id(),
            seq
        ));
        let _ = fs::remove_dir_all(&dir);
        let shard0 =
            caldera_models::write_synthetic_qwen4exp_sharded_gguf(&dir, 0x2026_c101).unwrap();

        let insp = crate::commands::inspect_gguf(&shard0).unwrap();
        assert_eq!(insp["architecture"], "qwen4exp");
        assert_eq!(insp["shard_count"], 2);
        assert_eq!(insp["qwen4exp"]["hyper_connection_count"], 4);
        assert_eq!(insp["qwen4exp"]["ple_layers"], 1);

        let codec = crate::commands::load_chat_codec(&shard0, None).unwrap();
        assert_eq!(codec.dialect(), ChatDialect::Qwen);

        let daemon_cfg = caldera_core::DaemonRuntimeConfig {
            vram_broker: caldera_cuda::VramBrokerConfig {
                budget_bytes: Some(64 << 20),
                headroom_bytes: 0,
                slab_bytes: 2 << 20,
                enforce_live_headroom: false,
            },
            host_memory_broker: caldera_hal::HostMemoryBrokerConfig::manual(),
            spawn_nvml_watcher: false,
            spawn_sleep_monitor: false,
            ..caldera_core::DaemonRuntimeConfig::default()
        };
        let daemon = DaemonRuntime::new(daemon_cfg).unwrap();
        let mut pol = caldera_core::PolicyConfig::default_for(shard0.clone());
        pol.ctx_size = 128;
        pol.kv_dtype = DType::Bf16;
        let engine = Arc::new(CalderaEngine::load_with_daemon(pol, Arc::clone(&daemon)).unwrap());
        let svc = Arc::new(EngineService::new(
            Arc::clone(&engine),
            codec,
            LoopBreakerMode::Observe,
        ));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = caldera_server::serve_listener(listener, svc).await;
        });

        let (st, models) = http_json(addr, "GET", "/v1/models", None).await;
        assert_eq!(st, 200);
        assert_eq!(models["data"].as_array().unwrap().len(), 1);

        let req_body = json!({
            "model": "synth-qwen4exp",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 6,
            "temperature": 0.0,
            "stream": false
        })
        .to_string();
        let (st, resp) = http_json(addr, "POST", "/v1/chat/completions", Some(&req_body)).await;
        assert_eq!(st, 200, "unexpected chat completions response: {resp}");
        assert_eq!(resp["object"], "chat.completion");
        let choices = resp["choices"].as_array().unwrap();
        assert_eq!(choices.len(), 1);
        assert_eq!(choices[0]["message"]["role"], "assistant");
        assert!(resp["usage"]["prompt_tokens"].as_u64().unwrap() >= 1);
        assert!(resp["usage"]["completion_tokens"].as_u64().unwrap() >= 1);

        server.abort();
        drop(engine);
        let _ = fs::remove_dir_all(&dir);
    }
}
