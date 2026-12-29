use crate::{
    DEFAULT_PSI_MEMORY_PATH, DEFAULT_PSI_TRIGGER_SPEC, HardwareCaps, MemSnapshot, PsiMemoryMonitor,
    RamAction, RamBudgetController, allowed_cpu_set, intersect_cpu_list, log_info, log_warn,
    pin_current_thread, read_mem_snapshot,
};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(usize)]
pub enum EvictionTier {
    PrefixRam = 0,
    WarmRamStandby = 1,
    HostExpertVmm = 2,
    AccountedPinned = 3,
}

impl EvictionTier {
    pub const EVICTABLE_ORDER: [EvictionTier; 3] = [
        EvictionTier::PrefixRam,
        EvictionTier::WarmRamStandby,
        EvictionTier::HostExpertVmm,
    ];

    pub const ALL: [EvictionTier; 4] = [
        EvictionTier::PrefixRam,
        EvictionTier::WarmRamStandby,
        EvictionTier::HostExpertVmm,
        EvictionTier::AccountedPinned,
    ];

    pub const fn as_index(self) -> usize {
        self as usize
    }

    pub const fn is_evictable(self) -> bool {
        !matches!(self, EvictionTier::AccountedPinned)
    }
}

pub type BrokerClientId = u64;

pub trait HostEvictionCallback: Send + Sync {
    fn current_bytes(&self) -> usize;
    fn evict_bytes(&self, target_bytes: usize) -> usize;
    fn desired_bytes(&self) -> usize {
        self.current_bytes()
    }
    fn regrow_bytes(&self, _target_bytes: usize) -> usize {
        0
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HostMemoryBrokerConfig {
    pub soft_free_bytes: u64,
    pub regrow_free_bytes: u64,
    pub chunk_bytes: u64,
    pub shrink_step_bytes: u64,
    pub sustained_pressure_duration: Duration,
    pub psi_some_threshold_pct: f64,
    pub swap_drop_threshold_bps: f64,
    pub cgroup_high_utilization_ratio: f64,
    pub max_ram_override: Option<u64>,
    pub poll_interval: Duration,
    pub spawn_watcher: bool,
    pub psi_pressure_path: PathBuf,
    pub psi_trigger_spec: String,
}

impl Default for HostMemoryBrokerConfig {
    fn default() -> Self {
        Self {
            soft_free_bytes: 6 * (1 << 30),
            regrow_free_bytes: 11 * (1 << 30),
            chunk_bytes: 128 * (1 << 20),
            shrink_step_bytes: 512 * (1 << 20),
            sustained_pressure_duration: Duration::from_secs(2),
            psi_some_threshold_pct: 3.0,
            swap_drop_threshold_bps: 64.0 * 1024.0 * 1024.0,
            cgroup_high_utilization_ratio: 0.85,
            max_ram_override: None,
            poll_interval: Duration::from_millis(250),
            spawn_watcher: true,
            psi_pressure_path: PathBuf::from(DEFAULT_PSI_MEMORY_PATH),
            psi_trigger_spec: DEFAULT_PSI_TRIGGER_SPEC.to_string(),
        }
    }
}

impl HostMemoryBrokerConfig {
    pub fn manual() -> Self {
        Self {
            spawn_watcher: false,
            ..Self::default()
        }
    }

    pub fn with_max_ram(max_ram_override: Option<u64>) -> Self {
        Self {
            max_ram_override,
            ..Self::default()
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostMemoryEvent {
    pub kind: String,
    pub reason: String,
    pub tier: u8,
    pub bytes: usize,
    pub avail_mib: u64,
    pub timestamp_ms: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct HostMemoryBrokerSnapshot {
    pub cgroup_max_bytes: Option<u64>,
    pub cgroup_current_bytes: Option<u64>,
    pub mem_available_bytes: u64,
    pub psi_some_avg10: Option<f64>,
    pub tier_bytes: [usize; 4],
    pub evictions_by_tier: [u64; 4],
    pub active_clients: usize,
    #[serde(default)]
    pub last_event: Option<HostMemoryEvent>,
}

impl HostMemoryBrokerSnapshot {
    pub fn total_tracked_bytes(&self) -> usize {
        self.tier_bytes
            .iter()
            .fold(0usize, |acc, &b| acc.saturating_add(b))
    }

    pub fn evictable_bytes(&self) -> usize {
        self.tier_bytes[0]
            .saturating_add(self.tier_bytes[1])
            .saturating_add(self.tier_bytes[2])
    }
}

#[derive(Clone)]
struct RegisteredClient {
    id: BrokerClientId,
    tier: EvictionTier,
    name: String,
    cb: Arc<dyn HostEvictionCallback>,
}

struct BrokerMutableState {
    clients: Vec<RegisteredClient>,
    accounted_bytes: [usize; 4],
    evictions_by_tier: [u64; 4],
    evicted_bytes_by_tier: [u64; 4],
    last_mem_snapshot: MemSnapshot,
    last_event: Option<HostMemoryEvent>,
    controller: RamBudgetController,
}

struct BrokerInner {
    config: HostMemoryBrokerConfig,
    psi_monitor: PsiMemoryMonitor,
    next_id: AtomicU64,
    stop: AtomicBool,
    state: Mutex<BrokerMutableState>,
}

impl BrokerInner {
    fn select_watcher_cpu() -> Option<usize> {
        let allowed = allowed_cpu_set();
        let caps = HardwareCaps::detect();
        let e_allowed = intersect_cpu_list(&caps.cpu.e_cores, &allowed);
        e_allowed.last().or_else(|| allowed.last()).copied()
    }

    fn clients_snapshot(
        &self,
    ) -> (
        Vec<RegisteredClient>,
        [usize; 4],
        [u64; 4],
        MemSnapshot,
        Option<HostMemoryEvent>,
    ) {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        (
            guard.clients.clone(),
            guard.accounted_bytes,
            guard.evictions_by_tier,
            guard.last_mem_snapshot,
            guard.last_event.clone(),
        )
    }

    fn compute_tier_bytes(clients: &[RegisteredClient], accounted: [usize; 4]) -> [usize; 4] {
        let mut out = accounted;
        for c in clients {
            let idx = c.tier.as_index();
            out[idx] = out[idx].saturating_add(c.cb.current_bytes());
        }
        out
    }

    fn evict_for_pressure_with_reason(
        &self,
        target_bytes: usize,
        reason: &str,
        avail_mib: Option<u64>,
    ) -> usize {
        if target_bytes == 0 {
            return 0;
        }
        let clients = {
            let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.clients.clone()
        };

        let mut evicted_total = 0usize;
        let mut tier_event_deltas = [0u64; 4];
        let mut tier_byte_deltas = [0u64; 4];
        let mut last_tier = 0u8;

        let mut purged_before_vmm = false;
        for tier in EvictionTier::EVICTABLE_ORDER {
            if evicted_total >= target_bytes {
                break;
            }
            if tier == EvictionTier::HostExpertVmm && !purged_before_vmm {
                purged_before_vmm = true;
                let purged = crate::purge_host_allocator();
                if purged >= (4 << 20) && target_bytes >= (4 << 20) {
                    log_info(
                        "ram",
                        &format!("allocator_purge freed_mib={}", purged / (1 << 20)),
                    );
                    evicted_total = evicted_total.saturating_add(purged);
                    if evicted_total >= target_bytes {
                        break;
                    }
                }
            }
            let tier_idx = tier.as_index();
            for client in clients.iter().filter(|c| c.tier == tier) {
                if evicted_total >= target_bytes {
                    break;
                }
                let need = target_bytes - evicted_total;
                let freed = client.cb.evict_bytes(need);
                if freed > 0 {
                    evicted_total = evicted_total.saturating_add(freed);
                    tier_event_deltas[tier_idx] = tier_event_deltas[tier_idx].saturating_add(1);
                    tier_byte_deltas[tier_idx] =
                        tier_byte_deltas[tier_idx].saturating_add(freed as u64);
                    last_tier = tier_idx as u8;
                }
            }
            if tier != EvictionTier::HostExpertVmm && tier_byte_deltas[tier_idx] > 0 {
                let _ = crate::purge_host_allocator();
            }
        }

        if evicted_total > 0 {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            for i in 0..3 {
                guard.evictions_by_tier[i] =
                    guard.evictions_by_tier[i].saturating_add(tier_event_deltas[i]);
                guard.evicted_bytes_by_tier[i] =
                    guard.evicted_bytes_by_tier[i].saturating_add(tier_byte_deltas[i]);
            }
            let ev_avail = avail_mib
                .unwrap_or_else(|| guard.last_mem_snapshot.effective_available_bytes() / (1 << 20));
            guard.last_event = Some(HostMemoryEvent {
                kind: "shrink".to_string(),
                reason: reason.to_string(),
                tier: last_tier,
                bytes: evicted_total,
                avail_mib: ev_avail,
                timestamp_ms: now_epoch_ms(),
            });
        }

        evicted_total
    }

    fn evict_for_pressure(&self, target_bytes: usize) -> usize {
        self.evict_for_pressure_with_reason(target_bytes, "pressure", None)
    }

    fn evict_tier_bytes(&self, tier: EvictionTier, target_bytes: usize) -> usize {
        if !tier.is_evictable() || target_bytes == 0 {
            return 0;
        }
        let clients = {
            let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.clients.clone()
        };
        let mut evicted_total = 0usize;
        let mut events = 0u64;
        for client in clients.iter().filter(|c| c.tier == tier) {
            if evicted_total >= target_bytes {
                break;
            }
            let need = target_bytes - evicted_total;
            let freed = client.cb.evict_bytes(need);
            if freed > 0 {
                evicted_total = evicted_total.saturating_add(freed);
                events = events.saturating_add(1);
            }
        }
        if evicted_total > 0 {
            if tier != EvictionTier::HostExpertVmm {
                let _ = crate::purge_host_allocator();
            }
            let idx = tier.as_index();
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.evictions_by_tier[idx] = guard.evictions_by_tier[idx].saturating_add(events);
            guard.evicted_bytes_by_tier[idx] =
                guard.evicted_bytes_by_tier[idx].saturating_add(evicted_total as u64);
            let avail_mib = guard.last_mem_snapshot.effective_available_bytes() / (1 << 20);
            guard.last_event = Some(HostMemoryEvent {
                kind: "shrink".to_string(),
                reason: "evict_tier".to_string(),
                tier: idx as u8,
                bytes: evicted_total,
                avail_mib,
                timestamp_ms: now_epoch_ms(),
            });
            log_info(
                "ram",
                &format!(
                    "evict_tier tier={:?} freed_mib={}",
                    tier,
                    evicted_total / (1 << 20)
                ),
            );
        }
        evicted_total
    }

    fn regrow_for_headroom(&self, target_bytes: usize) -> (usize, u8) {
        if target_bytes == 0 {
            return (0, 0);
        }
        let clients = {
            let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.clients.clone()
        };
        let mut regrown_total = 0usize;
        let mut last_tier = EvictionTier::HostExpertVmm.as_index() as u8;
        for tier in EvictionTier::EVICTABLE_ORDER.into_iter().rev() {
            if regrown_total >= target_bytes {
                break;
            }
            for client in clients.iter().filter(|c| c.tier == tier) {
                if regrown_total >= target_bytes {
                    break;
                }
                let cur = client.cb.current_bytes();
                let desired = client.cb.desired_bytes();
                if cur >= desired {
                    continue;
                }
                let need = (target_bytes - regrown_total).min(desired - cur);
                if need == 0 {
                    continue;
                }
                let added = client.cb.regrow_bytes(need);
                if added > 0 {
                    regrown_total = regrown_total.saturating_add(added);
                    last_tier = tier.as_index() as u8;
                }
            }
        }
        (regrown_total, last_tier)
    }

    fn poll_once(&self) -> usize {
        let mut snap = read_mem_snapshot();
        if let Some(psi) = self.psi_monitor.read_stats() {
            snap.psi_some_avg10 = Some(psi.some_avg10);
            snap.psi_some_total_us = Some(psi.some_total_us);
        }
        self.poll_with_snapshot(snap, Instant::now())
    }

    fn poll_with_snapshot(&self, snap: MemSnapshot, now: Instant) -> usize {
        let (clients, accounted) = {
            let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            (guard.clients.clone(), guard.accounted_bytes)
        };
        let tier_bytes = Self::compute_tier_bytes(&clients, accounted);
        let evictable_bytes = tier_bytes[0]
            .saturating_add(tier_bytes[1])
            .saturating_add(tier_bytes[2]);
        let mut desired_evictable_bytes = accounted[0]
            .saturating_add(accounted[1])
            .saturating_add(accounted[2]);
        for c in &clients {
            if c.tier.is_evictable() {
                desired_evictable_bytes = desired_evictable_bytes
                    .saturating_add(c.cb.desired_bytes().max(c.cb.current_bytes()));
            }
        }
        let total_tracked = evictable_bytes.saturating_add(tier_bytes[3]);

        let (target_release, target_regrow, reason, logged_psi) = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.last_mem_snapshot = snap;
            let action = guard.controller.evaluate(
                &snap,
                evictable_bytes as u64,
                desired_evictable_bytes as u64,
                now,
            );
            let mut reason = guard.controller.last_pressure_reason();
            let mut release = match action {
                RamAction::Shrink {
                    target_release_bytes,
                } => usize::try_from(target_release_bytes).unwrap_or(usize::MAX),
                RamAction::Hold | RamAction::Regrow { .. } => 0usize,
            };
            if let Some(max_ov) = self.config.max_ram_override {
                let max_usize = usize::try_from(max_ov).unwrap_or(usize::MAX);
                if total_tracked > max_usize {
                    let over = total_tracked - max_usize;
                    release = release.max(over);
                    if reason.is_none() {
                        reason = Some("max_ram_override");
                    }
                }
            }
            if let (Some(cg_max), Some(cg_used)) =
                (snap.cgroup_memory_max, snap.effective_cgroup_used_bytes())
                && cg_max > 0
            {
                let thresh = ((cg_max as f64) * self.config.cgroup_high_utilization_ratio) as u64;
                let emerg_thresh =
                    ((cg_max as f64) * guard.controller.emergency_cgroup_utilization_ratio) as u64;
                if cg_used > emerg_thresh || (release > 0 && cg_used > thresh) {
                    let over =
                        usize::try_from(cg_used.saturating_sub(thresh)).unwrap_or(usize::MAX);
                    let step = usize::try_from(self.config.shrink_step_bytes).unwrap_or(512 << 20);
                    release = release.max(over.max(step));
                    if reason.is_none() {
                        reason = Some("cgroup_high");
                    }
                }
            }
            let release = release.min(evictable_bytes);
            let regrow = if release == 0 {
                match action {
                    RamAction::Regrow { target_add_bytes } => {
                        let mut add = usize::try_from(target_add_bytes).unwrap_or(usize::MAX);
                        if let Some(max_ov) = self.config.max_ram_override {
                            let max_usize = usize::try_from(max_ov).unwrap_or(usize::MAX);
                            add = add.min(max_usize.saturating_sub(total_tracked));
                        }
                        if add == 0 {
                            guard.controller.record_self_regrow(0);
                        }
                        add
                    }
                    RamAction::Hold | RamAction::Shrink { .. } => 0usize,
                }
            } else {
                if matches!(action, RamAction::Regrow { .. }) {
                    guard.controller.record_self_regrow(0);
                }
                0usize
            };
            let logged_psi = guard
                .controller
                .last_psi_pct()
                .or(snap.psi_some_avg10)
                .unwrap_or(0.0);
            (release, regrow, reason.unwrap_or("pressure"), logged_psi)
        };

        if target_release > 0 {
            let avail_mib = snap.effective_available_bytes() / (1 << 20);
            let freed =
                self.evict_for_pressure_with_reason(target_release, reason, Some(avail_mib));
            if freed > 0 {
                let (clients_after, accounted_after) = {
                    let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    (guard.clients.clone(), guard.accounted_bytes)
                };
                let after_tiers = Self::compute_tier_bytes(&clients_after, accounted_after);
                let cg_used_mib = snap
                    .effective_cgroup_used_bytes()
                    .map_or(0, |b| b / (1 << 20));
                log_warn(
                    "ram",
                    &format!(
                        "evict reason={reason} avail_mib={avail_mib} cg_used_mib={cg_used_mib} psi={logged_psi:.2} freed_mib={} tier_mib={}/{}/{}/{}",
                        freed / (1 << 20),
                        after_tiers[0] / (1 << 20),
                        after_tiers[1] / (1 << 20),
                        after_tiers[2] / (1 << 20),
                        after_tiers[3] / (1 << 20),
                    ),
                );
            }
            freed
        } else if target_regrow > 0 {
            let (regrown, regrown_tier) = self.regrow_for_headroom(target_regrow);
            let avail_mib = snap.effective_available_bytes() / (1 << 20);
            {
                let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
                guard.controller.record_self_regrow(regrown as u64);
                if regrown > 0 {
                    guard.last_event = Some(HostMemoryEvent {
                        kind: "regrow".to_string(),
                        reason: "headroom".to_string(),
                        tier: regrown_tier,
                        bytes: regrown,
                        avail_mib,
                        timestamp_ms: now_epoch_ms(),
                    });
                }
            }
            if regrown > 0 {
                log_info(
                    "ram",
                    &format!(
                        "regrow regrown_mib={} avail_mib={avail_mib}",
                        regrown / (1 << 20),
                    ),
                );
            }
            0
        } else {
            0
        }
    }
}

pub struct HostMemoryBroker {
    inner: Arc<BrokerInner>,
    watcher: Mutex<Option<JoinHandle<()>>>,
}

impl HostMemoryBroker {
    pub fn new(policy: HostMemoryBrokerConfig) -> Arc<Self> {
        let mut ctrl = RamBudgetController::new(policy.max_ram_override);
        ctrl.soft_free_bytes = policy.soft_free_bytes;
        ctrl.regrow_free_bytes = policy.regrow_free_bytes;
        ctrl.high_free_bytes = policy.regrow_free_bytes;
        ctrl.chunk_bytes = policy.chunk_bytes.max(1);
        ctrl.shrink_step_bytes = policy.shrink_step_bytes.max(ctrl.chunk_bytes);
        ctrl.sustained_pressure_duration = policy.sustained_pressure_duration;
        ctrl.psi_some_threshold_pct = policy.psi_some_threshold_pct;
        ctrl.swap_drop_threshold_bps = policy.swap_drop_threshold_bps;
        ctrl.cgroup_high_utilization_ratio = policy.cgroup_high_utilization_ratio;

        let psi_monitor = PsiMemoryMonitor::open_with_path(
            &policy.psi_pressure_path,
            &policy.psi_trigger_spec,
            policy.psi_some_threshold_pct,
        );
        let mut init_snap = read_mem_snapshot();
        if let Some(psi) = psi_monitor.read_stats() {
            init_snap.psi_some_avg10 = Some(psi.some_avg10);
            init_snap.psi_some_total_us = Some(psi.some_total_us);
        }

        let spawn_watcher = policy.spawn_watcher;
        let poll_interval = policy.poll_interval.max(Duration::from_millis(5));
        let inner = Arc::new(BrokerInner {
            config: policy,
            psi_monitor,
            next_id: AtomicU64::new(1),
            stop: AtomicBool::new(false),
            state: Mutex::new(BrokerMutableState {
                clients: Vec::new(),
                accounted_bytes: [0; 4],
                evictions_by_tier: [0; 4],
                evicted_bytes_by_tier: [0; 4],
                last_mem_snapshot: init_snap,
                last_event: None,
                controller: ctrl,
            }),
        });

        let watcher = if spawn_watcher {
            let inner_t = Arc::clone(&inner);
            thread::Builder::new()
                .name("caldera-ram-watch".to_string())
                .spawn(move || {
                    if let Some(cpu) = BrokerInner::select_watcher_cpu() {
                        let _ = pin_current_thread(&[cpu]);
                    }
                    while !inner_t.stop.load(Ordering::Acquire) {
                        let _ = inner_t.psi_monitor.poll_triggered(poll_interval);
                        if inner_t.stop.load(Ordering::Acquire) {
                            break;
                        }
                        let _ = inner_t.poll_once();
                    }
                })
                .ok()
        } else {
            None
        };

        Arc::new(Self {
            inner,
            watcher: Mutex::new(watcher),
        })
    }

    pub fn global() -> Arc<Self> {
        static GLOBAL: OnceLock<Mutex<Weak<HostMemoryBroker>>> = OnceLock::new();
        let slot = GLOBAL.get_or_init(|| Mutex::new(Weak::new()));
        let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = guard.upgrade() {
            return existing;
        }
        let created = Self::new(HostMemoryBrokerConfig::default());
        *guard = Arc::downgrade(&created);
        created
    }

    pub fn register_client(
        &self,
        tier: EvictionTier,
        name: &str,
        cb: Arc<dyn HostEvictionCallback>,
    ) -> BrokerClientId {
        let id = self.inner.next_id.fetch_add(1, Ordering::Relaxed);
        let mut guard = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .controller
            .suppress_burst_for(Duration::from_secs(5), Instant::now());
        guard.clients.push(RegisteredClient {
            id,
            tier,
            name: name.to_string(),
            cb,
        });
        id
    }

    pub fn notify_model_load_burst(&self, duration: Duration) {
        let mut guard = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .controller
            .suppress_burst_for(duration, Instant::now());
    }

    pub fn unregister_client(&self, id: BrokerClientId) {
        let mut guard = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.clients.retain(|c| c.id != id);
    }

    pub fn client_name(&self, id: BrokerClientId) -> Option<String> {
        let guard = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .clients
            .iter()
            .find(|c| c.id == id)
            .map(|c| c.name.clone())
    }

    pub fn record_accounted_bytes(&self, tier: EvictionTier, delta_signed: isize) {
        let idx = tier.as_index();
        let mut guard = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        if delta_signed >= 0 {
            guard.accounted_bytes[idx] =
                guard.accounted_bytes[idx].saturating_add(delta_signed as usize);
        } else {
            let sub = delta_signed.unsigned_abs();
            guard.accounted_bytes[idx] = guard.accounted_bytes[idx].saturating_sub(sub);
        }
    }

    pub fn evict_for_pressure(&self, target_bytes: usize) -> usize {
        self.inner.evict_for_pressure(target_bytes)
    }

    pub fn evict_tier_bytes(&self, tier: EvictionTier, target_bytes: usize) -> usize {
        self.inner.evict_tier_bytes(tier, target_bytes)
    }

    pub fn poll_once(&self) -> usize {
        self.inner.poll_once()
    }

    pub fn poll_with_snapshot(&self, snap: MemSnapshot, now: Instant) -> usize {
        self.inner.poll_with_snapshot(snap, now)
    }

    pub fn evicted_bytes_by_tier(&self) -> [u64; 4] {
        let guard = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.evicted_bytes_by_tier
    }

    pub fn max_ram_override(&self) -> Option<u64> {
        self.inner.config.max_ram_override
    }

    pub fn snapshot(&self) -> HostMemoryBrokerSnapshot {
        let (clients, accounted, evictions_by_tier, mem, last_event) =
            self.inner.clients_snapshot();
        let tier_bytes = BrokerInner::compute_tier_bytes(&clients, accounted);
        HostMemoryBrokerSnapshot {
            cgroup_max_bytes: mem.cgroup_memory_max,
            cgroup_current_bytes: mem.cgroup_memory_current,
            mem_available_bytes: mem.effective_available_bytes(),
            psi_some_avg10: mem.psi_some_avg10,
            tier_bytes,
            evictions_by_tier,
            active_clients: clients.len(),
            last_event,
        }
    }
}

impl Drop for HostMemoryBroker {
    fn drop(&mut self) {
        self.inner.stop.store(true, Ordering::Release);
        self.inner.psi_monitor.wake();
        if let Some(handle) = self
            .watcher
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    struct MockTierClient {
        tag: u8,
        bytes: AtomicUsize,
        log: Arc<Mutex<Vec<(u8, usize, usize)>>>,
    }

    impl MockTierClient {
        fn new(
            tag: u8,
            initial_bytes: usize,
            log: Arc<Mutex<Vec<(u8, usize, usize)>>>,
        ) -> Arc<Self> {
            Arc::new(Self {
                tag,
                bytes: AtomicUsize::new(initial_bytes),
                log,
            })
        }
    }

    impl HostEvictionCallback for MockTierClient {
        fn current_bytes(&self) -> usize {
            self.bytes.load(Ordering::Acquire)
        }

        fn evict_bytes(&self, target_bytes: usize) -> usize {
            let mut cur = self.bytes.load(Ordering::Acquire);
            let freed = loop {
                let take = cur.min(target_bytes);
                match self.bytes.compare_exchange_weak(
                    cur,
                    cur - take,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => break take,
                    Err(next) => cur = next,
                }
            };
            self.log
                .lock()
                .unwrap()
                .push((self.tag, target_bytes, freed));
            freed
        }
    }

    #[test]
    fn strict_tier_order_and_never_evicts_accounted_pinned() {
        let broker = HostMemoryBroker::new(HostMemoryBrokerConfig::manual());
        let log = Arc::new(Mutex::new(Vec::new()));

        let c_vmm = MockTierClient::new(2, 300, Arc::clone(&log));
        let c_warm = MockTierClient::new(1, 200, Arc::clone(&log));
        let c_prefix = MockTierClient::new(0, 100, Arc::clone(&log));
        let c_pinned = MockTierClient::new(3, 500, Arc::clone(&log));

        let id_vmm = broker.register_client(EvictionTier::HostExpertVmm, "vmm", c_vmm.clone());
        let _id_warm = broker.register_client(EvictionTier::WarmRamStandby, "warm", c_warm.clone());
        let _id_prefix =
            broker.register_client(EvictionTier::PrefixRam, "prefix", c_prefix.clone());
        let _id_pinned =
            broker.register_client(EvictionTier::AccountedPinned, "pinned", c_pinned.clone());
        broker.record_accounted_bytes(EvictionTier::AccountedPinned, 250);

        assert_eq!(broker.client_name(id_vmm).as_deref(), Some("vmm"));

        let snap0 = broker.snapshot();
        assert_eq!(snap0.active_clients, 4);
        assert_eq!(snap0.tier_bytes, [100, 200, 300, 750]);
        assert_eq!(snap0.evictions_by_tier, [0, 0, 0, 0]);

        let freed1 = broker.evict_for_pressure(60);
        assert_eq!(freed1, 60);
        assert_eq!(log.lock().unwrap().as_slice(), &[(0, 60, 60)]);
        assert_eq!(broker.snapshot().tier_bytes, [40, 200, 300, 750]);
        assert_eq!(broker.snapshot().evictions_by_tier, [1, 0, 0, 0]);

        log.lock().unwrap().clear();
        let freed2 = broker.evict_for_pressure(150);
        assert_eq!(freed2, 150);
        assert_eq!(
            log.lock().unwrap().as_slice(),
            &[(0, 150, 40), (1, 110, 110)]
        );
        assert_eq!(broker.snapshot().tier_bytes, [0, 90, 300, 750]);
        assert_eq!(broker.snapshot().evictions_by_tier, [2, 1, 0, 0]);

        log.lock().unwrap().clear();
        let freed3 = broker.evict_for_pressure(10_000);
        assert_eq!(freed3, 390);
        assert_eq!(
            log.lock().unwrap().as_slice(),
            &[(0, 10_000, 0), (1, 10_000, 90), (2, 9_910, 300)]
        );
        let snap3 = broker.snapshot();
        assert_eq!(snap3.tier_bytes, [0, 0, 0, 750]);
        assert_eq!(snap3.evictions_by_tier, [2, 2, 1, 0]);
        assert_eq!(c_pinned.current_bytes(), 500);
        assert_eq!(broker.evicted_bytes_by_tier(), [100, 200, 300, 0]);
    }

    #[test]
    fn accounting_unregister_pressure_poll_and_watcher_shutdown() {
        let mut cfg = HostMemoryBrokerConfig::manual();
        cfg.shrink_step_bytes = 128;
        cfg.chunk_bytes = 64;
        cfg.psi_some_threshold_pct = 3.0;
        cfg.cgroup_high_utilization_ratio = 0.80;
        cfg.max_ram_override = Some(1000);

        let broker = HostMemoryBroker::new(cfg);
        let log = Arc::new(Mutex::new(Vec::new()));
        let c0 = MockTierClient::new(0, 400, Arc::clone(&log));
        let c1 = MockTierClient::new(1, 400, Arc::clone(&log));
        let id0 = broker.register_client(EvictionTier::PrefixRam, "p0", c0.clone());
        let id1 = broker.register_client(EvictionTier::WarmRamStandby, "w1", c1.clone());

        broker.record_accounted_bytes(EvictionTier::AccountedPinned, 350);
        broker.record_accounted_bytes(EvictionTier::AccountedPinned, -50);
        assert_eq!(broker.snapshot().tier_bytes[3], 300);

        let t0 = Instant::now() + Duration::from_secs(6);
        let calm_snap = MemSnapshot {
            mem_total_bytes: 64 << 30,
            mem_available_bytes: 40 << 30,
            swap_total_bytes: 16 << 30,
            swap_free_bytes: 16 << 30,
            cgroup_memory_max: Some(32 << 30),
            cgroup_memory_current: Some(10 << 30),
            psi_some_avg10: Some(0.1),
            ..Default::default()
        };
        let over_cap_freed = broker.poll_with_snapshot(calm_snap, t0);
        assert_eq!(over_cap_freed, 100);
        assert_eq!(broker.snapshot().tier_bytes, [300, 400, 0, 300]);
        assert_eq!(broker.snapshot().mem_available_bytes, 22 << 30);

        let psi_high_avail = MemSnapshot {
            psi_some_avg10: Some(5.5),
            ..calm_snap
        };
        assert_eq!(
            broker.poll_with_snapshot(psi_high_avail, t0 + Duration::from_millis(100)),
            0
        );
        assert_eq!(
            broker.poll_with_snapshot(psi_high_avail, t0 + Duration::from_millis(2200)),
            0
        );

        let psi_snap = MemSnapshot {
            cgroup_memory_current: Some(23 << 30),
            psi_some_avg10: Some(5.5),
            ..calm_snap
        };
        assert_eq!(
            broker.poll_with_snapshot(psi_snap, t0 + Duration::from_millis(2300)),
            0
        );
        let psi_freed = broker.poll_with_snapshot(psi_snap, t0 + Duration::from_millis(4400));
        assert_eq!(psi_freed, 128);
        assert_eq!(broker.snapshot().tier_bytes, [172, 400, 0, 300]);

        broker.unregister_client(id0);
        assert_eq!(broker.snapshot().active_clients, 1);
        assert_eq!(broker.snapshot().tier_bytes, [0, 400, 0, 300]);

        assert_eq!(
            broker.poll_with_snapshot(calm_snap, t0 + Duration::from_millis(4500)),
            0
        );

        let swap_drop_1 = MemSnapshot {
            swap_free_bytes: (16 << 30) - (512 << 20),
            psi_some_avg10: Some(0.0),
            ..calm_snap
        };
        assert_eq!(
            broker.poll_with_snapshot(swap_drop_1, t0 + Duration::from_millis(4700)),
            0
        );
        let swap_drop_2 = MemSnapshot {
            swap_free_bytes: (16 << 30) - (1024 << 20),
            psi_some_avg10: Some(0.0),
            ..calm_snap
        };
        let swap_freed = broker.poll_with_snapshot(swap_drop_2, t0 + Duration::from_millis(6800));
        assert_eq!(swap_freed, 128);
        assert_eq!(broker.snapshot().tier_bytes, [0, 272, 0, 300]);

        broker.unregister_client(id1);
        broker.record_accounted_bytes(EvictionTier::AccountedPinned, -10_000);
        assert_eq!(broker.snapshot().tier_bytes, [0, 0, 0, 0]);
        assert_eq!(broker.snapshot().active_clients, 0);

        let live_cfg = HostMemoryBrokerConfig {
            poll_interval: Duration::from_millis(20),
            ..HostMemoryBrokerConfig::default()
        };
        let live_broker = HostMemoryBroker::new(live_cfg);
        let _ = live_broker.poll_once();
        let snap_live = live_broker.snapshot();
        assert!(snap_live.mem_available_bytes > 0);
        drop(live_broker);
    }

    struct RegrowableMockClient {
        bytes: AtomicUsize,
        desired: usize,
    }

    impl RegrowableMockClient {
        fn new(initial: usize, desired: usize) -> Arc<Self> {
            Arc::new(Self {
                bytes: AtomicUsize::new(initial),
                desired,
            })
        }
    }

    impl HostEvictionCallback for RegrowableMockClient {
        fn current_bytes(&self) -> usize {
            self.bytes.load(Ordering::Acquire)
        }

        fn desired_bytes(&self) -> usize {
            self.desired
        }

        fn evict_bytes(&self, target_bytes: usize) -> usize {
            let cur = self.bytes.load(Ordering::Acquire);
            let take = cur.min(target_bytes);
            self.bytes.store(cur - take, Ordering::Release);
            take
        }

        fn regrow_bytes(&self, target_bytes: usize) -> usize {
            let cur = self.bytes.load(Ordering::Acquire);
            let add = target_bytes.min(self.desired.saturating_sub(cur));
            self.bytes.store(cur + add, Ordering::Release);
            add
        }
    }

    #[test]
    fn broker_regrows_evicted_vmm_after_pressure_clears_and_evicts_specific_tier() {
        let broker = HostMemoryBroker::new(HostMemoryBrokerConfig::manual());
        let c_warm = RegrowableMockClient::new(2 << 30, 2 << 30);
        let c_vmm = RegrowableMockClient::new(10 << 30, 10 << 30);
        let _id_warm = broker.register_client(EvictionTier::WarmRamStandby, "warm", c_warm.clone());
        let _id_vmm = broker.register_client(EvictionTier::HostExpertVmm, "vmm", c_vmm.clone());

        let t0 = Instant::now() + Duration::from_secs(6);
        let tight = MemSnapshot {
            mem_total_bytes: 93 << 30,
            mem_available_bytes: 5 << 30,
            cgroup_memory_max: Some(88 << 30),
            cgroup_memory_current: Some(72 << 30),
            cgroup_inactive_file_bytes: Some(10 << 30),
            psi_some_avg10: Some(0.0),
            ..Default::default()
        };
        assert_eq!(broker.poll_with_snapshot(tight, t0), 0);
        assert_eq!(
            broker.poll_with_snapshot(tight, t0 + Duration::from_secs(1)),
            0
        );
        let freed1 = broker.poll_with_snapshot(tight, t0 + Duration::from_secs(2));
        assert_eq!(freed1, 512 << 20);
        assert_eq!(c_warm.current_bytes(), (2 << 30) - (512 << 20));
        assert_eq!(c_vmm.current_bytes(), 10 << 30);
        let ev1 = broker.snapshot().last_event.expect("shrink event recorded");
        assert_eq!(ev1.kind, "shrink");
        assert_eq!(ev1.tier, EvictionTier::WarmRamStandby.as_index() as u8);
        assert_eq!(ev1.bytes, 512 << 20);
        assert!(ev1.timestamp_ms > 0);

        let warm_cleared = broker.evict_tier_bytes(EvictionTier::WarmRamStandby, usize::MAX);
        assert_eq!(warm_cleared, (2 << 30) - (512 << 20));
        assert_eq!(c_warm.current_bytes(), 0);
        assert_eq!(c_vmm.current_bytes(), 10 << 30);
        let ev_tier = broker.snapshot().last_event.expect("evict_tier event");
        assert_eq!(ev_tier.kind, "shrink");
        assert_eq!(ev_tier.reason, "evict_tier");
        assert_eq!(ev_tier.tier, EvictionTier::WarmRamStandby.as_index() as u8);

        let emergency = MemSnapshot {
            psi_some_avg10: Some(16.0),
            ..tight
        };
        let freed_vmm = broker.poll_with_snapshot(emergency, t0 + Duration::from_secs(3));
        assert_eq!(freed_vmm, 512 << 20);
        assert_eq!(c_vmm.current_bytes(), (10 << 30) - (512 << 20));
        let ev_emerg = broker.snapshot().last_event.expect("emergency event");
        assert_eq!(ev_emerg.kind, "shrink");
        assert_eq!(ev_emerg.tier, EvictionTier::HostExpertVmm.as_index() as u8);
        assert_eq!(ev_emerg.bytes, 512 << 20);

        let calm = MemSnapshot {
            mem_total_bytes: 93 << 30,
            mem_available_bytes: 30 << 30,
            cgroup_memory_max: Some(88 << 30),
            cgroup_memory_current: Some(40 << 30),
            cgroup_inactive_file_bytes: Some(0),
            psi_some_avg10: Some(0.0),
            ..Default::default()
        };
        assert_eq!(
            broker.poll_with_snapshot(calm, t0 + Duration::from_secs(4)),
            0
        );
        assert_eq!(c_vmm.current_bytes(), (10 << 30) - (512 << 20));
        assert_eq!(
            broker.poll_with_snapshot(calm, t0 + Duration::from_secs(16)),
            0
        );
        assert_eq!(c_vmm.current_bytes(), 10 << 30);
        let ev_regrow = broker.snapshot().last_event.expect("regrow event");
        assert_eq!(ev_regrow.kind, "regrow");
        assert_eq!(ev_regrow.reason, "headroom");
        assert_eq!(ev_regrow.tier, EvictionTier::HostExpertVmm.as_index() as u8);
        assert_eq!(ev_regrow.bytes, 512 << 20);
    }

    #[test]
    fn regrow_override_clears_pending_self_regrow_and_snapshot_matches_effective_avail() {
        let mut cfg = HostMemoryBrokerConfig::manual();
        cfg.max_ram_override = Some(8 << 30);
        let broker = HostMemoryBroker::new(cfg);
        let c_vmm = RegrowableMockClient::new(9 << 30, 10 << 30);
        let _id = broker.register_client(EvictionTier::HostExpertVmm, "vmm", c_vmm.clone());

        let t0 = Instant::now() + Duration::from_secs(6);
        let high_avail = MemSnapshot {
            mem_total_bytes: 93 << 30,
            mem_available_bytes: 20 << 30,
            zfs_arc_size_bytes: Some(12 << 30),
            zfs_arc_data_bytes: Some(2 << 30),
            cgroup_memory_max: Some(88 << 30),
            cgroup_memory_current: Some(40 << 30),
            psi_some_avg10: Some(0.0),
            ..Default::default()
        };
        let freed0 = broker.poll_with_snapshot(high_avail, t0);
        assert_eq!(freed0, 1 << 30);
        assert_eq!(
            broker.snapshot().mem_available_bytes,
            high_avail.effective_available_bytes()
        );
        assert_eq!(broker.snapshot().mem_available_bytes, 28 << 30);

        broker.record_accounted_bytes(EvictionTier::AccountedPinned, 256 << 20);
        let freed1 = broker.poll_with_snapshot(high_avail, t0 + Duration::from_secs(13));
        assert_eq!(freed1, 256 << 20);

        let drop_snap = MemSnapshot {
            mem_available_bytes: 18 << 30,
            zfs_arc_size_bytes: None,
            zfs_arc_data_bytes: None,
            ..high_avail
        };
        let _ = broker.poll_with_snapshot(drop_snap, t0 + Duration::from_secs(14));
        let rate = {
            let guard = broker.inner.state.lock().unwrap();
            guard.controller.mem_avail_rate_bps()
        };
        assert!(
            (rate + (10.0 * (1u64 << 30) as f64)).abs() < (1u64 << 20) as f64,
            "pending_self_regrow_bytes leaked after release override: rate={rate}"
        );
    }
}
