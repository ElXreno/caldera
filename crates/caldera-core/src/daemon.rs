use crate::engine::vram_pressure::NvmlPendingShrink;
use crate::{EngineError, PolicyConfig};
use caldera_cpu::SharedMoeBell;
use caldera_cuda::{
    CudaRuntime, DeviceRuntimeLease, SharedDeviceRuntime, VRAM_BROKER_SLAB_BYTES, VramBroker,
    VramBrokerConfig, VramBrokerSnapshot, default_vram_headroom_mib_for_total,
};
use caldera_hal::{
    HardwareCaps, HostMemoryBroker, HostMemoryBrokerConfig, HostMemoryBrokerSnapshot,
    NvmlVramWatcher, SleepMonitor, VramAction, VramSnapshot, allowed_cpu_set, intersect_cpu_list,
    log_debug, log_info,
};
use caldera_io::{
    DEFAULT_QUEUE_DEPTH, DEFAULT_SHARED_URING_STAGING_BYTES, SharedUringDiskFallback,
};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

pub const AUX_PROMOTION_WAIT: Duration = Duration::from_millis(50);
const QUANTUM_POLL_SLICE: Duration = Duration::from_millis(5);
const MAX_RR_MODELS: usize = 64;

pub struct SleepGate {
    sleeping: Mutex<bool>,
    cv: Condvar,
}

impl Default for SleepGate {
    fn default() -> Self {
        Self::new()
    }
}

impl SleepGate {
    pub fn new() -> Self {
        Self {
            sleeping: Mutex::new(false),
            cv: Condvar::new(),
        }
    }

    pub fn is_sleeping(&self) -> bool {
        *self.sleeping.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn set_sleeping(&self, sleeping: bool) {
        let mut guard = self.sleeping.lock().unwrap_or_else(|e| e.into_inner());
        *guard = sleeping;
        self.cv.notify_all();
    }

    pub fn wait_while_sleeping(&self) {
        let mut guard = self.sleeping.lock().unwrap_or_else(|e| e.into_inner());
        while *guard {
            guard = self.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SchedulerClass {
    Interactive { model_id: String },
    Aux,
    Background { model_id: String },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuSchedulerSnapshot {
    pub active_class: Option<SchedulerClass>,
    pub queued_interactive: usize,
    pub queued_aux: usize,
    pub queued_background: usize,
    pub total_quanta: u64,
    pub aux_promotions: u64,
    pub round_robin_switches: u64,
}

struct QueuedQuantumWaiter {
    ticket: u64,
    class: SchedulerClass,
    enqueued_at: Instant,
}

struct GpuSchedulerState {
    active: Option<(u64, SchedulerClass)>,
    waiters: Vec<QueuedQuantumWaiter>,
    rr_interactive: VecDeque<String>,
    rr_background: VecDeque<String>,
    last_interactive_model: Option<String>,
    total_quanta: u64,
    aux_promotions: u64,
    round_robin_switches: u64,
}

struct GpuSchedulerInner {
    next_ticket: AtomicU64,
    state: Mutex<GpuSchedulerState>,
    cv: Condvar,
}

fn record_rr_touch(order: &mut VecDeque<String>, model_id: &str) {
    if let Some(pos) = order.iter().position(|m| m == model_id) {
        order.remove(pos);
    }
    order.push_back(model_id.to_string());
    while order.len() > MAX_RR_MODELS {
        order.pop_front();
    }
}

fn record_interactive_grant(st: &mut GpuSchedulerState, model_id: &str) {
    if st
        .last_interactive_model
        .as_deref()
        .is_some_and(|prev| prev != model_id)
    {
        st.round_robin_switches = st.round_robin_switches.saturating_add(1);
    }
    st.last_interactive_model = Some(model_id.to_string());
    record_rr_touch(&mut st.rr_interactive, model_id);
}

fn pick_rr_waiter_index<F>(
    waiters: &[QueuedQuantumWaiter],
    rr_order: &VecDeque<String>,
    extract_model: F,
) -> Option<usize>
where
    F: Fn(&SchedulerClass) -> Option<&str>,
{
    for (idx, w) in waiters.iter().enumerate() {
        if let Some(mid) = extract_model(&w.class)
            && !rr_order.iter().any(|m| m == mid)
        {
            return Some(idx);
        }
    }
    for rr_mid in rr_order {
        if let Some((idx, _)) = waiters
            .iter()
            .enumerate()
            .find(|(_, w)| extract_model(&w.class) == Some(rr_mid.as_str()))
        {
            return Some(idx);
        }
    }
    waiters
        .iter()
        .enumerate()
        .find(|(_, w)| extract_model(&w.class).is_some())
        .map(|(idx, _)| idx)
}

fn select_next_waiter(st: &mut GpuSchedulerState, now: Instant) -> bool {
    if st.waiters.is_empty() {
        return false;
    }

    let promoted_aux_idx = st
        .waiters
        .iter()
        .enumerate()
        .filter(|(_, w)| {
            matches!(w.class, SchedulerClass::Aux)
                && now.saturating_duration_since(w.enqueued_at) >= AUX_PROMOTION_WAIT
        })
        .min_by_key(|(_, w)| w.enqueued_at)
        .map(|(idx, _)| idx);

    if let Some(idx) = promoted_aux_idx {
        let winner = st.waiters.remove(idx);
        st.aux_promotions = st.aux_promotions.saturating_add(1);
        st.total_quanta = st.total_quanta.saturating_add(1);
        st.active = Some((winner.ticket, winner.class));
        return true;
    }

    if let Some(idx) = pick_rr_waiter_index(&st.waiters, &st.rr_interactive, |cls| match cls {
        SchedulerClass::Interactive { model_id } => Some(model_id.as_str()),
        _ => None,
    }) {
        let winner = st.waiters.remove(idx);
        if let SchedulerClass::Interactive { ref model_id } = winner.class {
            record_interactive_grant(st, model_id);
        }
        st.total_quanta = st.total_quanta.saturating_add(1);
        st.active = Some((winner.ticket, winner.class));
        return true;
    }

    if let Some((idx, _)) = st
        .waiters
        .iter()
        .enumerate()
        .find(|(_, w)| matches!(w.class, SchedulerClass::Aux))
    {
        let winner = st.waiters.remove(idx);
        st.total_quanta = st.total_quanta.saturating_add(1);
        st.active = Some((winner.ticket, winner.class));
        return true;
    }

    if let Some(idx) = pick_rr_waiter_index(&st.waiters, &st.rr_background, |cls| match cls {
        SchedulerClass::Background { model_id } => Some(model_id.as_str()),
        _ => None,
    }) {
        let winner = st.waiters.remove(idx);
        if let SchedulerClass::Background { ref model_id } = winner.class {
            record_rr_touch(&mut st.rr_background, model_id);
        }
        st.total_quanta = st.total_quanta.saturating_add(1);
        st.active = Some((winner.ticket, winner.class));
        return true;
    }

    false
}

pub struct GpuQuantumLease {
    inner: Arc<GpuSchedulerInner>,
    ticket: u64,
}

impl Drop for GpuQuantumLease {
    fn drop(&mut self) {
        let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.active.as_ref().is_some_and(|(t, _)| *t == self.ticket) {
            st.active = None;
            let _ = select_next_waiter(&mut st, Instant::now());
            self.inner.cv.notify_all();
        }
    }
}

#[derive(Clone)]
pub struct GpuScheduler {
    inner: Arc<GpuSchedulerInner>,
}

impl Default for GpuScheduler {
    fn default() -> Self {
        Self::new()
    }
}

impl GpuScheduler {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(GpuSchedulerInner {
                next_ticket: AtomicU64::new(1),
                state: Mutex::new(GpuSchedulerState {
                    active: None,
                    waiters: Vec::new(),
                    rr_interactive: VecDeque::new(),
                    rr_background: VecDeque::new(),
                    last_interactive_model: None,
                    total_quanta: 0,
                    aux_promotions: 0,
                    round_robin_switches: 0,
                }),
                cv: Condvar::new(),
            }),
        }
    }

    pub fn new_arc() -> Arc<Self> {
        Arc::new(Self::new())
    }

    pub fn acquire_quantum(
        &self,
        class: SchedulerClass,
        cancel: Option<&AtomicBool>,
    ) -> Result<GpuQuantumLease, EngineError> {
        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            return Err(EngineError::Invalid(
                "request cancelled before GPU quantum acquisition".to_string(),
            ));
        }

        let ticket = self.inner.next_ticket.fetch_add(1, Ordering::Relaxed);
        let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.active.is_none() && st.waiters.is_empty() {
            match class {
                SchedulerClass::Interactive { ref model_id } => {
                    record_interactive_grant(&mut st, model_id);
                }
                SchedulerClass::Background { ref model_id } => {
                    record_rr_touch(&mut st.rr_background, model_id);
                }
                SchedulerClass::Aux => {}
            }
            st.total_quanta = st.total_quanta.saturating_add(1);
            st.active = Some((ticket, class));
            return Ok(GpuQuantumLease {
                inner: Arc::clone(&self.inner),
                ticket,
            });
        }

        let enqueued_at = Instant::now();
        let is_aux = matches!(class, SchedulerClass::Aux);
        st.waiters.push(QueuedQuantumWaiter {
            ticket,
            class,
            enqueued_at,
        });
        self.inner.cv.notify_all();

        loop {
            if st.active.as_ref().is_some_and(|(t, _)| *t == ticket) {
                return Ok(GpuQuantumLease {
                    inner: Arc::clone(&self.inner),
                    ticket,
                });
            }
            if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                st.waiters.retain(|w| w.ticket != ticket);
                if st.active.as_ref().is_some_and(|(t, _)| *t == ticket) {
                    st.active = None;
                    let _ = select_next_waiter(&mut st, Instant::now());
                }
                self.inner.cv.notify_all();
                return Err(EngineError::Invalid(
                    "request cancelled while waiting for GPU quantum".to_string(),
                ));
            }
            if st.active.is_none() {
                let _ = select_next_waiter(&mut st, Instant::now());
                if st.active.as_ref().is_some_and(|(t, _)| *t == ticket) {
                    self.inner.cv.notify_all();
                    return Ok(GpuQuantumLease {
                        inner: Arc::clone(&self.inner),
                        ticket,
                    });
                }
            }

            let wait_timeout = if cancel.is_some() {
                Some(QUANTUM_POLL_SLICE)
            } else if is_aux {
                let elapsed = Instant::now().saturating_duration_since(enqueued_at);
                if elapsed < AUX_PROMOTION_WAIT {
                    Some((AUX_PROMOTION_WAIT - elapsed).min(QUANTUM_POLL_SLICE))
                } else {
                    None
                }
            } else {
                None
            };

            st = match wait_timeout {
                Some(dur) => {
                    self.inner
                        .cv
                        .wait_timeout(st, dur)
                        .unwrap_or_else(|e| e.into_inner())
                        .0
                }
                None => self.inner.cv.wait(st).unwrap_or_else(|e| e.into_inner()),
            };
        }
    }

    pub fn should_yield_background(&self) -> bool {
        let st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        st.waiters.iter().any(|w| {
            matches!(
                w.class,
                SchedulerClass::Interactive { .. } | SchedulerClass::Aux
            )
        }) || st.active.as_ref().is_some_and(|(_, cls)| {
            matches!(
                cls,
                SchedulerClass::Interactive { .. } | SchedulerClass::Aux
            )
        })
    }

    pub fn has_waiters(&self) -> bool {
        let st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        !st.waiters.is_empty()
    }

    pub fn wait_until_no_interactive_or_aux(&self, cancel: Option<&AtomicBool>) {
        let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                break;
            }
            let high_prio_waiting = st.waiters.iter().any(|w| {
                matches!(
                    w.class,
                    SchedulerClass::Interactive { .. } | SchedulerClass::Aux
                )
            });
            let high_prio_active = st.active.as_ref().is_some_and(|(_, cls)| {
                matches!(
                    cls,
                    SchedulerClass::Interactive { .. } | SchedulerClass::Aux
                )
            });
            if !high_prio_waiting && !high_prio_active {
                break;
            }
            st = self
                .inner
                .cv
                .wait_timeout(st, QUANTUM_POLL_SLICE)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
    }

    pub fn snapshot(&self) -> GpuSchedulerSnapshot {
        let st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut queued_interactive = 0usize;
        let mut queued_aux = 0usize;
        let mut queued_background = 0usize;
        for w in &st.waiters {
            match w.class {
                SchedulerClass::Interactive { .. } => queued_interactive += 1,
                SchedulerClass::Aux => queued_aux += 1,
                SchedulerClass::Background { .. } => queued_background += 1,
            }
        }
        GpuSchedulerSnapshot {
            active_class: st.active.as_ref().map(|(_, cls)| cls.clone()),
            queued_interactive,
            queued_aux,
            queued_background,
            total_quanta: st.total_quanta,
            aux_promotions: st.aux_promotions,
            round_robin_switches: st.round_robin_switches,
        }
    }
}

pub(crate) trait DaemonEngineHook: Send + Sync {
    fn on_prepare_for_sleep(&self, going_to_sleep: bool);
    fn on_nvml_vram_action(&self, action: VramAction, snap: VramSnapshot);
    fn try_shrink_for_peer(&self, target_bytes: usize) -> usize;
    fn is_vram_resident(&self) -> bool {
        true
    }
    fn has_unmapped_elastic_vram(&self) -> bool {
        false
    }
}

pub trait DaemonRuntimeHook: Send + Sync {
    fn on_prepare_for_sleep(&self, _going_to_sleep: bool) {}
    fn on_nvml_vram_action(&self, _action: VramAction, _snap: VramSnapshot) {}
    fn try_shrink_for_peer(&self, _target_bytes: usize) -> usize {
        0
    }
}

pub fn default_nvrtc_cache_dir() -> Option<PathBuf> {
    std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
        .map(|p| p.join("caldera").join("cubin"))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BackendMode {
    #[default]
    Auto,
    Cuda,
    Cpu,
}

impl BackendMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "cuda" | "gpu" => Ok(Self::Cuda),
            "cpu" => Ok(Self::Cpu),
            other => Err(format!(
                "unsupported --backend '{other}' (use auto|cuda|cpu)"
            )),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Cuda => "cuda",
            Self::Cpu => "cpu",
        }
    }
}

#[derive(Debug, Clone)]
pub struct DaemonRuntimeConfig {
    pub device_id: i32,
    pub backend: BackendMode,
    pub vram_broker: VramBrokerConfig,
    pub vram_headroom_explicit: bool,
    pub host_memory_broker: HostMemoryBrokerConfig,
    pub nvrtc_cache_dir: Option<PathBuf>,
    pub bell_cores: Option<Vec<usize>>,
    pub uring_entries: u32,
    pub uring_staging_bytes: usize,
    pub spawn_nvml_watcher: bool,
    pub nvml_poll_interval: Duration,
    pub spawn_sleep_monitor: bool,
}

impl Default for DaemonRuntimeConfig {
    fn default() -> Self {
        Self {
            device_id: 0,
            backend: BackendMode::Auto,
            vram_broker: VramBrokerConfig::default(),
            vram_headroom_explicit: false,
            host_memory_broker: HostMemoryBrokerConfig::default(),
            nvrtc_cache_dir: default_nvrtc_cache_dir(),
            bell_cores: None,
            uring_entries: DEFAULT_QUEUE_DEPTH as u32,
            uring_staging_bytes: DEFAULT_SHARED_URING_STAGING_BYTES,
            spawn_nvml_watcher: true,
            nvml_poll_interval: Duration::from_millis(300),
            spawn_sleep_monitor: true,
        }
    }
}

impl DaemonRuntimeConfig {
    pub fn from_policy(policy: &PolicyConfig) -> Self {
        let headroom_bytes = policy.vram_headroom_mib.saturating_mul(1 << 20);
        Self {
            backend: policy.backend,
            vram_broker: VramBrokerConfig {
                budget_bytes: None,
                headroom_bytes,
                slab_bytes: VRAM_BROKER_SLAB_BYTES,
                enforce_live_headroom: headroom_bytes > 0,
            },
            vram_headroom_explicit: policy.vram_headroom_explicit,
            host_memory_broker: HostMemoryBrokerConfig::with_max_ram(
                policy.max_ram_gib.map(|g| g << 30),
            ),
            spawn_nvml_watcher: policy.backend != BackendMode::Cpu && headroom_bytes > 0,
            ..Self::default()
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct DaemonRuntimeSnapshot {
    pub vram_broker: VramBrokerSnapshot,
    pub host_memory_broker: HostMemoryBrokerSnapshot,
    pub gpu_scheduler: GpuSchedulerSnapshot,
    pub sleep_inhibited: bool,
    pub cuda_context_retained: bool,
}

type RegisteredHooks = Vec<(u64, Weak<dyn DaemonEngineHook>)>;
type RegisteredRuntimeHooks = Vec<(u64, Weak<dyn DaemonRuntimeHook>)>;

fn collect_live_hooks(hooks_lock: &Mutex<RegisteredHooks>) -> Vec<Arc<dyn DaemonEngineHook>> {
    let mut guard = hooks_lock.lock().unwrap_or_else(|e| e.into_inner());
    let mut live = Vec::with_capacity(guard.len());
    guard.retain(|(_, weak)| {
        if let Some(arc) = weak.upgrade() {
            live.push(arc);
            true
        } else {
            false
        }
    });
    live
}

fn collect_live_runtime_hooks(
    hooks_lock: &Mutex<RegisteredRuntimeHooks>,
) -> Vec<Arc<dyn DaemonRuntimeHook>> {
    let mut guard = hooks_lock.lock().unwrap_or_else(|e| e.into_inner());
    let mut live = Vec::with_capacity(guard.len());
    guard.retain(|(_, weak)| {
        if let Some(arc) = weak.upgrade() {
            live.push(arc);
            true
        } else {
            false
        }
    });
    live
}

fn dispatch_daemon_sleep(
    going_to_sleep: bool,
    sleep_gate: &SleepGate,
    hooks_lock: &Mutex<RegisteredHooks>,
    runtime_hooks_lock: &Mutex<RegisteredRuntimeHooks>,
) {
    let live_runtime = collect_live_runtime_hooks(runtime_hooks_lock);
    let live = collect_live_hooks(hooks_lock);
    if going_to_sleep {
        sleep_gate.set_sleeping(true);
        for hook in &live_runtime {
            hook.on_prepare_for_sleep(true);
        }
        for hook in &live {
            hook.on_prepare_for_sleep(true);
        }
        log_info(
            "sleep",
            "PrepareForSleep(true): drained active daemon steps and synchronized GPU streams",
        );
    } else {
        for hook in &live_runtime {
            hook.on_prepare_for_sleep(false);
        }
        for hook in &live {
            hook.on_prepare_for_sleep(false);
        }
        sleep_gate.set_sleeping(false);
        log_info("sleep", "PrepareForSleep(false): resumed daemon after wake");
    }
}

fn dispatch_nvml_vram_action(
    action: VramAction,
    snap: VramSnapshot,
    pending_ref: &NvmlPendingShrink,
    rr_cursor: &AtomicUsize,
    hooks_lock: &Mutex<RegisteredHooks>,
    runtime_hooks_lock: &Mutex<RegisteredRuntimeHooks>,
) {
    match action {
        VramAction::Shrink {
            target_release_bytes,
        } => {
            let target = usize::try_from(target_release_bytes).unwrap_or(usize::MAX);
            pending_ref.set_new_target(target);
        }
        VramAction::Regrow { .. } => {
            pending_ref.set_new_target(0);
        }
        VramAction::Hold => return,
    }
    for hook in collect_live_runtime_hooks(runtime_hooks_lock) {
        hook.on_nvml_vram_action(action, snap);
    }
    let resident_hooks: Vec<Arc<dyn DaemonEngineHook>> = collect_live_hooks(hooks_lock)
        .into_iter()
        .filter(|h| h.is_vram_resident())
        .collect();
    if resident_hooks.is_empty() {
        return;
    }
    let n = resident_hooks.len();
    match action {
        VramAction::Hold => {}
        VramAction::Regrow { target_add_bytes } => {
            let start = rr_cursor.fetch_add(1, Ordering::Relaxed) % n;
            let chosen = (0..n)
                .map(|off| &resident_hooks[(start + off) % n])
                .find(|h| h.has_unmapped_elastic_vram())
                .unwrap_or(&resident_hooks[start]);
            chosen.on_nvml_vram_action(VramAction::Regrow { target_add_bytes }, snap);
        }
        VramAction::Shrink {
            target_release_bytes,
        } => {
            let rem = pending_ref.pending_bytes() as u64;
            if rem == 0 {
                return;
            }
            let act = VramAction::Shrink {
                target_release_bytes: target_release_bytes.min(rem),
            };
            let start = rr_cursor.fetch_add(1, Ordering::Relaxed) % n;
            for off in 0..n {
                if pending_ref.pending_bytes() == 0 {
                    break;
                }
                resident_hooks[(start + off) % n].on_nvml_vram_action(act, snap);
            }
        }
    }
}

pub struct DaemonRuntime {
    pub caps: HardwareCaps,
    pub device: Arc<SharedDeviceRuntime>,
    pub host_memory_broker: Arc<HostMemoryBroker>,
    pub shared_bell: Arc<SharedMoeBell>,
    pub shared_uring: Arc<SharedUringDiskFallback>,
    pub sleep_gate: Arc<SleepGate>,
    pub gpu_scheduler: Arc<GpuScheduler>,
    pub nvml_pending_shrink: Arc<NvmlPendingShrink>,
    requested_backend: BackendMode,
    resolved_backend: BackendMode,
    nvrtc_cache_dir: Option<PathBuf>,
    nvml_shrunk_bytes: Arc<AtomicU64>,
    #[allow(dead_code)]
    nvml_rr_cursor: Arc<AtomicUsize>,
    nvml_watcher: Option<NvmlVramWatcher>,
    sleep_monitor: Option<SleepMonitor>,
    hooks: Arc<Mutex<RegisteredHooks>>,
    runtime_hooks: Arc<Mutex<RegisteredRuntimeHooks>>,
    next_hook_id: AtomicU64,
}

impl DaemonRuntime {
    pub fn new(config: DaemonRuntimeConfig) -> Result<Arc<Self>, EngineError> {
        let caps = HardwareCaps::detect();
        let allowed = allowed_cpu_set();
        let bell_cores = if let Some(ref requested) = config.bell_cores {
            let inter = intersect_cpu_list(requested, &allowed);
            if inter.is_empty() {
                intersect_cpu_list(&caps.cpu.e_cores, &allowed)
            } else {
                inter
            }
        } else {
            intersect_cpu_list(&caps.cpu.e_cores, &allowed)
        };
        let shared_bell = if !bell_cores.is_empty() {
            SharedMoeBell::with_cores(bell_cores, 80, caps.cpu.umwait_max_time)?
        } else {
            SharedMoeBell::from_topology(&caps.cpu)?
        };

        let shared_uring = Arc::new(SharedUringDiskFallback::with_config(
            config.uring_entries,
            config.uring_staging_bytes,
        )?);

        let mut vram_broker_cfg = config.vram_broker;
        let (device, resolved_backend) = match config.backend {
            BackendMode::Cpu => (
                SharedDeviceRuntime::new_lazy(
                    config.device_id,
                    vram_broker_cfg,
                    config.nvrtc_cache_dir.clone(),
                ),
                BackendMode::Cpu,
            ),
            BackendMode::Cuda => {
                let probe = CudaRuntime::new(config.device_id)?;
                let vram_total = probe.info.vram_total;
                drop(probe);
                if !config.vram_headroom_explicit
                    && vram_broker_cfg.enforce_live_headroom
                    && vram_total <= (9usize << 30)
                {
                    vram_broker_cfg.headroom_bytes =
                        default_vram_headroom_mib_for_total(vram_total) << 20;
                }
                let dev = SharedDeviceRuntime::new(
                    config.device_id,
                    vram_broker_cfg,
                    config.nvrtc_cache_dir.clone(),
                )?;
                (dev, BackendMode::Cuda)
            }
            BackendMode::Auto => match CudaRuntime::new(config.device_id) {
                Ok(probe) => {
                    let vram_total = probe.info.vram_total;
                    drop(probe);
                    if !config.vram_headroom_explicit
                        && vram_broker_cfg.enforce_live_headroom
                        && vram_total <= (9usize << 30)
                    {
                        vram_broker_cfg.headroom_bytes =
                            default_vram_headroom_mib_for_total(vram_total) << 20;
                    }
                    let dev = SharedDeviceRuntime::new(
                        config.device_id,
                        vram_broker_cfg,
                        config.nvrtc_cache_dir.clone(),
                    )?;
                    (dev, BackendMode::Cuda)
                }
                Err(e) => {
                    log_info(
                        "daemon",
                        &format!("CUDA unavailable ({e}); using CPU backend"),
                    );
                    (
                        SharedDeviceRuntime::new_lazy(
                            config.device_id,
                            vram_broker_cfg,
                            config.nvrtc_cache_dir.clone(),
                        ),
                        BackendMode::Cpu,
                    )
                }
            },
        };
        let host_memory_broker = HostMemoryBroker::new(config.host_memory_broker);
        let sleep_gate = Arc::new(SleepGate::new());
        let gpu_scheduler = GpuScheduler::new_arc();
        let nvml_pending_shrink = Arc::new(NvmlPendingShrink::new(0));
        let nvml_shrunk_bytes = Arc::new(AtomicU64::new(0));
        let nvml_rr_cursor = Arc::new(AtomicUsize::new(0));
        let hooks: Arc<Mutex<RegisteredHooks>> = Arc::new(Mutex::new(Vec::new()));
        let runtime_hooks: Arc<Mutex<RegisteredRuntimeHooks>> = Arc::new(Mutex::new(Vec::new()));

        let nvml_watcher = if resolved_backend == BackendMode::Cuda
            && config.spawn_nvml_watcher
            && vram_broker_cfg.headroom_bytes > 0
        {
            let pending_ref = Arc::clone(&nvml_pending_shrink);
            let rr_ref = Arc::clone(&nvml_rr_cursor);
            let hooks_ref = Arc::clone(&hooks);
            let hooks_want = Arc::clone(&hooks);
            let runtime_hooks_ref = Arc::clone(&runtime_hooks);
            let dev_idx = u32::try_from(config.device_id.max(0)).unwrap_or(0);
            match NvmlVramWatcher::start_with_shared_shrunk_and_want_regrow(
                dev_idx,
                vram_broker_cfg.headroom_bytes as u64,
                config.nvml_poll_interval,
                Arc::clone(&nvml_shrunk_bytes),
                move || {
                    collect_live_hooks(&hooks_want)
                        .into_iter()
                        .any(|h| h.is_vram_resident() && h.has_unmapped_elastic_vram())
                },
                move |action, snap| {
                    dispatch_nvml_vram_action(
                        action,
                        snap,
                        &pending_ref,
                        &rr_ref,
                        &hooks_ref,
                        &runtime_hooks_ref,
                    );
                },
            ) {
                Ok(w) => Some(w),
                Err(e) => {
                    log_debug("vram", &format!("daemon nvml watcher unavailable: {e}"));
                    None
                }
            }
        } else {
            None
        };

        let sleep_monitor = if config.spawn_sleep_monitor {
            let sg = Arc::clone(&sleep_gate);
            let hooks_ref = Arc::clone(&hooks);
            let runtime_hooks_ref = Arc::clone(&runtime_hooks);
            let mon = SleepMonitor::start_system(move |going_to_sleep| {
                dispatch_daemon_sleep(going_to_sleep, &sg, &hooks_ref, &runtime_hooks_ref);
            });
            if mon.is_none() {
                log_debug(
                    "sleep",
                    "system dbus socket unavailable; daemon PrepareForSleep listener disabled",
                );
            }
            mon
        } else {
            None
        };

        Ok(Arc::new(Self {
            caps,
            device,
            host_memory_broker,
            shared_bell,
            shared_uring,
            sleep_gate,
            gpu_scheduler,
            nvml_pending_shrink,
            requested_backend: config.backend,
            resolved_backend,
            nvrtc_cache_dir: config.nvrtc_cache_dir,
            nvml_shrunk_bytes,
            nvml_rr_cursor,
            nvml_watcher,
            sleep_monitor,
            hooks,
            runtime_hooks,
            next_hook_id: AtomicU64::new(1),
        }))
    }

    pub fn default_runtime() -> Result<Arc<Self>, EngineError> {
        Self::new(DaemonRuntimeConfig::default())
    }

    pub fn requested_backend(&self) -> BackendMode {
        self.requested_backend
    }

    pub fn resolved_backend(&self) -> BackendMode {
        self.resolved_backend
    }

    pub fn is_cpu_only(&self) -> bool {
        self.resolved_backend == BackendMode::Cpu
    }

    pub fn is_nvml_watcher_paused(&self) -> bool {
        self.nvml_watcher
            .as_ref()
            .is_some_and(NvmlVramWatcher::is_paused)
    }

    pub fn resume_nvml_watcher(&self) {
        if let Some(ref watcher) = self.nvml_watcher
            && watcher.is_paused()
        {
            watcher.set_paused(false);
        }
    }

    pub fn acquire_device_lease(&self) -> Result<DeviceRuntimeLease, EngineError> {
        if self.is_cpu_only() {
            return Err(EngineError::Invalid(
                "CUDA device lease unavailable in CPU backend mode".to_string(),
            ));
        }
        let lease = self.device.acquire_client_lease()?;
        self.resume_nvml_watcher();
        Ok(lease)
    }

    pub(crate) fn shared_for_policy(policy: &PolicyConfig) -> Result<Arc<Self>, EngineError> {
        static SHARED: OnceLock<Mutex<Weak<DaemonRuntime>>> = OnceLock::new();
        let lock = SHARED.get_or_init(|| Mutex::new(Weak::new()));
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = guard.upgrade()
            && existing.requested_backend == policy.backend
        {
            return Ok(existing);
        }
        let created = Self::new(DaemonRuntimeConfig::from_policy(policy))?;
        *guard = Arc::downgrade(&created);
        Ok(created)
    }

    pub(crate) fn register_engine_hook(&self, hook: Weak<dyn DaemonEngineHook>) -> u64 {
        let id = self.next_hook_id.fetch_add(1, Ordering::Relaxed);
        let mut guard = self.hooks.lock().unwrap_or_else(|e| e.into_inner());
        guard.retain(|(_, w)| w.strong_count() > 0);
        guard.push((id, hook));
        id
    }

    pub(crate) fn unregister_engine_hook(&self, id: u64) {
        let mut guard = self.hooks.lock().unwrap_or_else(|e| e.into_inner());
        guard.retain(|(hid, w)| *hid != id && w.strong_count() > 0);
    }

    pub fn register_runtime_hook(&self, hook: Weak<dyn DaemonRuntimeHook>) -> u64 {
        let id = self.next_hook_id.fetch_add(1, Ordering::Relaxed);
        let mut guard = self.runtime_hooks.lock().unwrap_or_else(|e| e.into_inner());
        guard.retain(|(_, w)| w.strong_count() > 0);
        guard.push((id, hook));
        id
    }

    pub fn unregister_runtime_hook(&self, id: u64) {
        let mut guard = self.runtime_hooks.lock().unwrap_or_else(|e| e.into_inner());
        guard.retain(|(hid, w)| *hid != id && w.strong_count() > 0);
    }

    pub fn active_engine_count(&self) -> usize {
        collect_live_hooks(&self.hooks).len()
    }

    pub fn active_vram_engine_count(&self) -> usize {
        collect_live_hooks(&self.hooks)
            .into_iter()
            .filter(|h| h.is_vram_resident())
            .count()
    }

    pub fn nvml_shrunk_bytes(&self) -> &Arc<AtomicU64> {
        &self.nvml_shrunk_bytes
    }

    pub fn nvrtc_cache_dir(&self) -> Option<&Path> {
        self.nvrtc_cache_dir.as_deref()
    }

    pub fn latest_vram_snapshot(&self) -> Option<VramSnapshot> {
        self.nvml_watcher
            .as_ref()
            .map(NvmlVramWatcher::latest_snapshot)
    }

    pub fn handle_prepare_for_sleep(&self, going_to_sleep: bool) {
        dispatch_daemon_sleep(
            going_to_sleep,
            &self.sleep_gate,
            &self.hooks,
            &self.runtime_hooks,
        );
    }

    pub fn request_peer_vram_shrink(
        &self,
        target_bytes: usize,
        exclude_hook_id: Option<u64>,
    ) -> usize {
        self.request_peer_vram_shrink_inner(target_bytes, exclude_hook_id, true)
    }

    fn request_peer_vram_shrink_inner(
        &self,
        target_bytes: usize,
        exclude_hook_id: Option<u64>,
        include_runtime_hooks: bool,
    ) -> usize {
        if target_bytes == 0 {
            return 0;
        }
        let mut freed = 0usize;
        if include_runtime_hooks {
            let runtime_candidates: Vec<Arc<dyn DaemonRuntimeHook>> = {
                let mut guard = self.runtime_hooks.lock().unwrap_or_else(|e| e.into_inner());
                let mut out = Vec::new();
                guard.retain(|(hid, weak)| {
                    if let Some(arc) = weak.upgrade() {
                        if exclude_hook_id != Some(*hid) {
                            out.push(arc);
                        }
                        true
                    } else {
                        false
                    }
                });
                out
            };
            for hook in runtime_candidates {
                if freed >= target_bytes {
                    break;
                }
                freed = freed.saturating_add(hook.try_shrink_for_peer(target_bytes - freed));
            }
            if freed >= target_bytes {
                return freed;
            }
        }
        let candidates: Vec<Arc<dyn DaemonEngineHook>> = {
            let mut guard = self.hooks.lock().unwrap_or_else(|e| e.into_inner());
            let mut out = Vec::new();
            guard.retain(|(hid, weak)| {
                if let Some(arc) = weak.upgrade() {
                    if exclude_hook_id != Some(*hid) {
                        out.push(arc);
                    }
                    true
                } else {
                    false
                }
            });
            out
        };
        for hook in candidates {
            if freed >= target_bytes {
                break;
            }
            freed = freed.saturating_add(hook.try_shrink_for_peer(target_bytes - freed));
        }
        freed
    }

    pub fn run_aux_with_broker<T, F>(
        &self,
        cancel: Option<&AtomicBool>,
        f: F,
    ) -> Result<T, EngineError>
    where
        F: FnOnce(&VramBroker) -> Result<T, caldera_models::ModelError>,
    {
        if self.is_cpu_only() {
            return Err(EngineError::Invalid(
                "GPU aux broker unavailable in CPU backend mode".to_string(),
            ));
        }
        self.sleep_gate.wait_while_sleeping();
        let _quantum = self
            .gpu_scheduler
            .acquire_quantum(SchedulerClass::Aux, cancel)?;
        let broker = self.device.vram_broker()?;
        self.resume_nvml_watcher();
        let snap = broker.snapshot();
        if snap.free_physical_slabs == 0 && snap.total_physical_slabs >= broker.max_slabs() {
            let _ = self.request_peer_vram_shrink_inner(broker.slab_bytes(), None, false);
        }
        let rt = self.device.runtime()?;
        rt.bind_current_thread()?;
        Ok(f(&broker)?)
    }

    pub fn vram_broker(&self) -> Result<Arc<VramBroker>, EngineError> {
        if self.is_cpu_only() {
            return Err(EngineError::Invalid(
                "VRAM broker unavailable in CPU backend mode".to_string(),
            ));
        }
        let broker = self.device.vram_broker()?;
        self.resume_nvml_watcher();
        Ok(broker)
    }

    pub fn release_device_if_idle(&self) -> Result<bool, EngineError> {
        if self.is_cpu_only() {
            return Ok(false);
        }
        let released = self.device.release_if_idle()?;
        if released && let Some(ref watcher) = self.nvml_watcher {
            watcher.set_paused(true);
        }
        Ok(released)
    }

    pub fn host_memory_broker(&self) -> &Arc<HostMemoryBroker> {
        &self.host_memory_broker
    }

    pub fn gpu_scheduler(&self) -> &Arc<GpuScheduler> {
        &self.gpu_scheduler
    }

    pub fn device(&self) -> &Arc<SharedDeviceRuntime> {
        &self.device
    }

    pub fn shared_bell(&self) -> &Arc<SharedMoeBell> {
        &self.shared_bell
    }

    pub fn shared_uring(&self) -> &Arc<SharedUringDiskFallback> {
        &self.shared_uring
    }

    pub fn sleep_gate(&self) -> &Arc<SleepGate> {
        &self.sleep_gate
    }

    pub fn snapshot(&self) -> DaemonRuntimeSnapshot {
        DaemonRuntimeSnapshot {
            vram_broker: self.device.vram_broker_snapshot_if_active(),
            host_memory_broker: self.host_memory_broker.snapshot(),
            gpu_scheduler: self.gpu_scheduler.snapshot(),
            sleep_inhibited: self.sleep_monitor.is_some() && !self.sleep_gate.is_sleeping(),
            cuda_context_retained: self.device.is_context_retained(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    #[test]
    fn gpu_scheduler_round_robin_aux_antistarvation_and_bg_yield() {
        let sched = GpuScheduler::new_arc();

        let hold_initial = sched
            .acquire_quantum(
                SchedulerClass::Interactive {
                    model_id: "bootstrap".to_string(),
                },
                None,
            )
            .unwrap();

        let order = Arc::new(Mutex::new(Vec::<String>::new()));
        let barrier_queued = Arc::new(AtomicUsize::new(0));

        let spawn_interactive = |model: &'static str| {
            let s = Arc::clone(&sched);
            let ord = Arc::clone(&order);
            let q = Arc::clone(&barrier_queued);
            thread::spawn(move || {
                for step in 0..6usize {
                    if step == 0 {
                        q.fetch_add(1, Ordering::AcqRel);
                    }
                    let lease = s
                        .acquire_quantum(
                            SchedulerClass::Interactive {
                                model_id: model.to_string(),
                            },
                            None,
                        )
                        .unwrap();
                    ord.lock().unwrap().push(model.to_string());
                    thread::sleep(Duration::from_millis(12));
                    drop(lease);
                }
            })
        };

        let s_bg = Arc::clone(&sched);
        let ord_bg = Arc::clone(&order);
        let q_bg = Arc::clone(&barrier_queued);
        let bg_handle = thread::spawn(move || {
            q_bg.fetch_add(1, Ordering::AcqRel);
            let lease = s_bg
                .acquire_quantum(
                    SchedulerClass::Background {
                        model_id: "bg-worker".to_string(),
                    },
                    None,
                )
                .unwrap();
            ord_bg.lock().unwrap().push("bg".to_string());
            drop(lease);
        });

        let t_a = spawn_interactive("mistral-5-nano");
        let t_b = spawn_interactive("muse-glimmer-1.5-30b");

        while barrier_queued.load(Ordering::Acquire) < 3 {
            thread::sleep(Duration::from_millis(1));
        }
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline {
            let snap = sched.snapshot();
            if snap.queued_interactive == 2 && snap.queued_background == 1 {
                break;
            }
            thread::sleep(Duration::from_millis(1));
        }

        let s_aux = Arc::clone(&sched);
        let ord_aux = Arc::clone(&order);
        let aux_enqueued = Arc::new(AtomicBool::new(false));
        let aux_enq_flag = Arc::clone(&aux_enqueued);
        let aux_handle = thread::spawn(move || {
            thread::sleep(Duration::from_millis(8));
            aux_enq_flag.store(true, Ordering::Release);
            let t0 = Instant::now();
            let lease = s_aux.acquire_quantum(SchedulerClass::Aux, None).unwrap();
            let waited = t0.elapsed();
            ord_aux.lock().unwrap().push("aux".to_string());
            drop(lease);
            waited
        });

        drop(hold_initial);

        let aux_waited = aux_handle.join().unwrap();
        t_a.join().unwrap();
        t_b.join().unwrap();
        bg_handle.join().unwrap();

        assert!(aux_enqueued.load(Ordering::Acquire));
        let timeline = order.lock().unwrap().clone();
        let snap = sched.snapshot();

        assert_eq!(
            timeline.last().map(String::as_str),
            Some("bg"),
            "background must yield until all interactive and aux work completes: {timeline:?}"
        );
        let aux_pos = timeline
            .iter()
            .position(|x| x == "aux")
            .expect("aux ran in timeline");
        assert!(
            aux_pos < timeline.len() - 2,
            "aux must be promoted under interactive load before interactive finishes: pos={aux_pos} timeline={timeline:?}"
        );
        assert!(
            aux_waited >= Duration::from_millis(45) && aux_waited < Duration::from_millis(120),
            "aux wait should promote around 50ms: waited={aux_waited:?}"
        );
        assert!(
            snap.aux_promotions >= 1,
            "expected at least 1 aux anti-starvation promotion, got {snap:?}"
        );
        assert!(
            snap.round_robin_switches >= 8,
            "expected cross-model round-robin switches >= 8 across 12 interactive quanta, got {} timeline={timeline:?}",
            snap.round_robin_switches
        );

        let interactive_only: Vec<&str> = timeline
            .iter()
            .map(String::as_str)
            .filter(|&s| s == "mistral-5-nano" || s == "muse-glimmer-1.5-30b")
            .collect();
        assert_eq!(interactive_only.len(), 12);
        let mut max_streak = 1usize;
        let mut cur_streak = 1usize;
        for w in interactive_only.windows(2) {
            if w[0] == w[1] {
                cur_streak += 1;
                max_streak = max_streak.max(cur_streak);
            } else {
                cur_streak = 1;
            }
        }
        assert_eq!(
            max_streak, 1,
            "interactive models must alternate round-robin without streaks: {interactive_only:?}"
        );

        let cancel_flag = AtomicBool::new(true);
        assert!(
            sched
                .acquire_quantum(SchedulerClass::Aux, Some(&cancel_flag))
                .is_err()
        );
    }

    #[test]
    fn daemon_cpu_mode_never_retains_cuda_context_or_nvml() {
        let cfg = DaemonRuntimeConfig {
            backend: BackendMode::Cpu,
            spawn_nvml_watcher: true,
            spawn_sleep_monitor: false,
            ..DaemonRuntimeConfig::default()
        };
        let daemon = DaemonRuntime::new(cfg).unwrap();
        assert_eq!(daemon.requested_backend(), BackendMode::Cpu);
        assert_eq!(daemon.resolved_backend(), BackendMode::Cpu);
        assert!(daemon.is_cpu_only());
        assert!(!daemon.device().is_context_retained());
        assert!(!daemon.snapshot().cuda_context_retained);
        assert!(daemon.latest_vram_snapshot().is_none());
        assert!(daemon.vram_broker().is_err());
        assert!(daemon.acquire_device_lease().is_err());
        assert!(!daemon.release_device_if_idle().unwrap());
    }

    #[test]
    fn daemon_d3cold_release_pauses_nvml_watcher_and_reacquire_resumes() {
        let cfg = DaemonRuntimeConfig {
            backend: BackendMode::Auto,
            spawn_nvml_watcher: true,
            spawn_sleep_monitor: false,
            ..DaemonRuntimeConfig::default()
        };
        let daemon = DaemonRuntime::new(cfg).unwrap();
        if daemon.is_cpu_only() {
            return;
        }
        assert!(daemon.device().is_context_retained());
        assert!(!daemon.is_nvml_watcher_paused());
        assert!(daemon.release_device_if_idle().unwrap());
        assert!(!daemon.device().is_context_retained());
        if daemon.latest_vram_snapshot().is_some() {
            assert!(daemon.is_nvml_watcher_paused());
        }
        let lease = daemon.acquire_device_lease().unwrap();
        assert!(daemon.device().is_context_retained());
        assert!(!daemon.is_nvml_watcher_paused());
        drop(lease);
        assert!(daemon.release_device_if_idle().unwrap());
    }

    #[test]
    fn daemon_runtime_hook_peer_shrink_does_not_inflate_engine_count() {
        struct FakeAuxHook {
            cached: AtomicUsize,
            sleep_calls: AtomicUsize,
        }

        impl DaemonRuntimeHook for FakeAuxHook {
            fn on_prepare_for_sleep(&self, going_to_sleep: bool) {
                if going_to_sleep {
                    self.sleep_calls.fetch_add(1, Ordering::AcqRel);
                    self.cached.store(0, Ordering::Release);
                }
            }

            fn try_shrink_for_peer(&self, target_bytes: usize) -> usize {
                if target_bytes == 0 {
                    return 0;
                }
                self.cached.swap(0, Ordering::AcqRel)
            }
        }

        let cfg = DaemonRuntimeConfig {
            backend: BackendMode::Cpu,
            spawn_nvml_watcher: false,
            spawn_sleep_monitor: false,
            ..DaemonRuntimeConfig::default()
        };
        let daemon = DaemonRuntime::new(cfg).unwrap();
        let hook = Arc::new(FakeAuxHook {
            cached: AtomicUsize::new(512 << 20),
            sleep_calls: AtomicUsize::new(0),
        });
        let id = daemon.register_runtime_hook(Arc::downgrade(&hook) as Weak<dyn DaemonRuntimeHook>);
        assert_eq!(daemon.active_engine_count(), 0);
        let freed = daemon.request_peer_vram_shrink(256 << 20, None);
        assert_eq!(freed, 512 << 20);
        assert_eq!(hook.cached.load(Ordering::Acquire), 0);

        hook.cached.store(256 << 20, Ordering::Release);
        daemon.handle_prepare_for_sleep(true);
        assert_eq!(hook.sleep_calls.load(Ordering::Acquire), 1);
        assert_eq!(hook.cached.load(Ordering::Acquire), 0);
        daemon.handle_prepare_for_sleep(false);

        daemon.unregister_runtime_hook(id);
        hook.cached.store(256 << 20, Ordering::Release);
        assert_eq!(daemon.request_peer_vram_shrink(256 << 20, None), 0);
    }

    #[test]
    fn active_vram_engine_count_excludes_demoted_warm_ram_peer() {
        struct FakeEngineHook {
            vram_resident: AtomicBool,
            unmapped_elastic: AtomicBool,
        }

        impl DaemonEngineHook for FakeEngineHook {
            fn on_prepare_for_sleep(&self, _going_to_sleep: bool) {}
            fn on_nvml_vram_action(&self, _action: VramAction, _snap: VramSnapshot) {}
            fn try_shrink_for_peer(&self, _target_bytes: usize) -> usize {
                0
            }
            fn is_vram_resident(&self) -> bool {
                self.vram_resident.load(Ordering::Acquire)
            }
            fn has_unmapped_elastic_vram(&self) -> bool {
                self.unmapped_elastic.load(Ordering::Acquire)
            }
        }

        let cfg = DaemonRuntimeConfig {
            backend: BackendMode::Cpu,
            spawn_nvml_watcher: false,
            spawn_sleep_monitor: false,
            ..DaemonRuntimeConfig::default()
        };
        let daemon = DaemonRuntime::new(cfg).unwrap();
        let active_gpu = Arc::new(FakeEngineHook {
            vram_resident: AtomicBool::new(true),
            unmapped_elastic: AtomicBool::new(true),
        });
        let warm_ram_peer = Arc::new(FakeEngineHook {
            vram_resident: AtomicBool::new(false),
            unmapped_elastic: AtomicBool::new(false),
        });

        let id_a =
            daemon.register_engine_hook(Arc::downgrade(&active_gpu) as Weak<dyn DaemonEngineHook>);
        let id_b = daemon
            .register_engine_hook(Arc::downgrade(&warm_ram_peer) as Weak<dyn DaemonEngineHook>);

        assert_eq!(daemon.active_engine_count(), 2);
        assert_eq!(daemon.active_vram_engine_count(), 1);

        warm_ram_peer.vram_resident.store(true, Ordering::Release);
        assert_eq!(daemon.active_vram_engine_count(), 2);

        warm_ram_peer.vram_resident.store(false, Ordering::Release);
        assert_eq!(daemon.active_vram_engine_count(), 1);

        daemon.unregister_engine_hook(id_b);
        daemon.unregister_engine_hook(id_a);
        assert_eq!(daemon.active_engine_count(), 0);
        assert_eq!(daemon.active_vram_engine_count(), 0);
    }

    #[test]
    fn nvml_vram_dispatch_skips_demoted_and_prevents_multi_model_overshoot() {
        struct RecordingEngineHook {
            vram_resident: AtomicBool,
            unmapped_elastic: AtomicBool,
            shrink_capacity: AtomicUsize,
            pending_ref: Arc<NvmlPendingShrink>,
            events: Mutex<Vec<VramAction>>,
        }

        impl DaemonEngineHook for RecordingEngineHook {
            fn on_prepare_for_sleep(&self, _going_to_sleep: bool) {}

            fn on_nvml_vram_action(&self, action: VramAction, _snap: VramSnapshot) {
                self.events.lock().unwrap().push(action);
                if let VramAction::Shrink {
                    target_release_bytes,
                } = action
                {
                    let want = usize::try_from(target_release_bytes).unwrap_or(usize::MAX);
                    let (epoch, claimed) = self.pending_ref.claim(want);
                    if claimed == 0 {
                        return;
                    }
                    let cap = self.shrink_capacity.load(Ordering::Acquire);
                    let take = claimed.min(cap);
                    self.shrink_capacity.store(cap - take, Ordering::Release);
                    if take < claimed {
                        assert!(self.pending_ref.refund_if_epoch(epoch, claimed - take));
                    }
                }
            }

            fn try_shrink_for_peer(&self, _target_bytes: usize) -> usize {
                0
            }

            fn is_vram_resident(&self) -> bool {
                self.vram_resident.load(Ordering::Acquire)
            }

            fn has_unmapped_elastic_vram(&self) -> bool {
                self.unmapped_elastic.load(Ordering::Acquire)
            }
        }

        let cfg = DaemonRuntimeConfig {
            backend: BackendMode::Cpu,
            spawn_nvml_watcher: false,
            spawn_sleep_monitor: false,
            ..DaemonRuntimeConfig::default()
        };
        let daemon = DaemonRuntime::new(cfg).unwrap();

        let h_a = Arc::new(RecordingEngineHook {
            vram_resident: AtomicBool::new(true),
            unmapped_elastic: AtomicBool::new(true),
            shrink_capacity: AtomicUsize::new(512 << 20),
            pending_ref: Arc::clone(&daemon.nvml_pending_shrink),
            events: Mutex::new(Vec::new()),
        });
        let h_b = Arc::new(RecordingEngineHook {
            vram_resident: AtomicBool::new(true),
            unmapped_elastic: AtomicBool::new(true),
            shrink_capacity: AtomicUsize::new(512 << 20),
            pending_ref: Arc::clone(&daemon.nvml_pending_shrink),
            events: Mutex::new(Vec::new()),
        });
        let h_demoted = Arc::new(RecordingEngineHook {
            vram_resident: AtomicBool::new(false),
            unmapped_elastic: AtomicBool::new(false),
            shrink_capacity: AtomicUsize::new(0),
            pending_ref: Arc::clone(&daemon.nvml_pending_shrink),
            events: Mutex::new(Vec::new()),
        });

        let id_a = daemon.register_engine_hook(Arc::downgrade(&h_a) as Weak<dyn DaemonEngineHook>);
        let id_b = daemon.register_engine_hook(Arc::downgrade(&h_b) as Weak<dyn DaemonEngineHook>);
        let id_d =
            daemon.register_engine_hook(Arc::downgrade(&h_demoted) as Weak<dyn DaemonEngineHook>);

        let snap = VramSnapshot {
            total_bytes: 24 << 30,
            used_bytes: 20 << 30,
            free_bytes: 4 << 30,
        };
        let regrow_bytes = 256u64 << 20;
        dispatch_nvml_vram_action(
            VramAction::Regrow {
                target_add_bytes: regrow_bytes,
            },
            snap,
            &daemon.nvml_pending_shrink,
            &daemon.nvml_rr_cursor,
            &daemon.hooks,
            &daemon.runtime_hooks,
        );
        let a_ev = h_a.events.lock().unwrap().len();
        let b_ev = h_b.events.lock().unwrap().len();
        let d_ev = h_demoted.events.lock().unwrap().len();
        assert_eq!(a_ev + b_ev, 1);
        assert_eq!(d_ev, 0);

        dispatch_nvml_vram_action(
            VramAction::Regrow {
                target_add_bytes: regrow_bytes,
            },
            snap,
            &daemon.nvml_pending_shrink,
            &daemon.nvml_rr_cursor,
            &daemon.hooks,
            &daemon.runtime_hooks,
        );
        assert_eq!(h_a.events.lock().unwrap().len(), 1);
        assert_eq!(h_b.events.lock().unwrap().len(), 1);
        assert_eq!(h_demoted.events.lock().unwrap().len(), 0);

        h_a.events.lock().unwrap().clear();
        h_b.events.lock().unwrap().clear();

        dispatch_nvml_vram_action(
            VramAction::Shrink {
                target_release_bytes: 256 << 20,
            },
            snap,
            &daemon.nvml_pending_shrink,
            &daemon.nvml_rr_cursor,
            &daemon.hooks,
            &daemon.runtime_hooks,
        );
        assert_eq!(
            h_a.events.lock().unwrap().len() + h_b.events.lock().unwrap().len(),
            1
        );
        assert_eq!(h_demoted.events.lock().unwrap().len(), 0);
        assert_eq!(daemon.nvml_pending_shrink.pending_bytes(), 0);

        h_a.events.lock().unwrap().clear();
        h_b.events.lock().unwrap().clear();
        h_a.shrink_capacity.store(128 << 20, Ordering::Release);
        h_b.shrink_capacity.store(128 << 20, Ordering::Release);

        dispatch_nvml_vram_action(
            VramAction::Shrink {
                target_release_bytes: 256 << 20,
            },
            snap,
            &daemon.nvml_pending_shrink,
            &daemon.nvml_rr_cursor,
            &daemon.hooks,
            &daemon.runtime_hooks,
        );
        assert_eq!(h_a.events.lock().unwrap().len(), 1);
        assert_eq!(h_b.events.lock().unwrap().len(), 1);
        assert_eq!(h_demoted.events.lock().unwrap().len(), 0);
        assert_eq!(h_a.shrink_capacity.load(Ordering::Acquire), 0);
        assert_eq!(h_b.shrink_capacity.load(Ordering::Acquire), 0);
        assert_eq!(daemon.nvml_pending_shrink.pending_bytes(), 0);

        daemon.unregister_engine_hook(id_d);
        daemon.unregister_engine_hook(id_b);
        daemon.unregister_engine_hook(id_a);
    }
}
