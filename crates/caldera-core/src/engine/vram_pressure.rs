use caldera_cuda::{CudaRuntime, VramBroker};
use caldera_hal::{VramAction, VramSnapshot, log_info, log_warn};
use caldera_models::VramShrinkable;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

pub const VRAM_QUOTA_PCT: u128 = 85;
pub const VRAM_SHRINK_COOLDOWN: Duration = Duration::from_secs(5);

#[derive(Debug, Clone, Default)]
pub struct VramPressureState {
    pub vram_peak_mib: u64,
    pub shrink_exhausted: bool,
    pub shrink_backoff_until: Option<Instant>,
    pub shrink_backoff_secs: u64,
    pub last_shrink_at: Option<Instant>,
    pub last_release_at: Option<Instant>,
}

impl VramPressureState {
    pub fn reset_backoff(&mut self) {
        self.shrink_exhausted = false;
        self.shrink_backoff_until = None;
        self.shrink_backoff_secs = 0;
        self.last_shrink_at = None;
        self.last_release_at = None;
    }

    pub fn update_peak(&mut self, rt: &CudaRuntime) {
        if let Ok((free, total)) = rt.free_vram() {
            let used_mib = total.saturating_sub(free) as u64 / (1 << 20);
            self.vram_peak_mib = self.vram_peak_mib.max(used_mib);
        }
    }
}

pub fn vram_exceeds_quota(rt: &CudaRuntime) -> bool {
    let Ok((free, total)) = rt.free_vram() else {
        return false;
    };
    if total == 0 {
        return false;
    }
    let used = total.saturating_sub(free) as u128;
    used.saturating_mul(100) > (total as u128).saturating_mul(VRAM_QUOTA_PCT)
}

#[allow(clippy::too_many_arguments)]
pub fn poll_vram_pressure_for_model(
    shrinkable: &mut dyn VramShrinkable,
    vram_broker: Option<&VramBroker>,
    state: &mut VramPressureState,
    action: VramAction,
    snap: VramSnapshot,
    headroom_mib: usize,
    vram_shrunk_bytes: &AtomicU64,
    nvml_pending_shrink_bytes: &AtomicUsize,
) -> usize {
    let free_mib = snap.free_bytes / (1 << 20);
    match action {
        VramAction::Hold => 0,
        VramAction::Shrink {
            target_release_bytes,
        } => {
            let target_mib = target_release_bytes / (1 << 20);
            let now = Instant::now();
            if state
                .last_release_at
                .is_some_and(|t| now.saturating_duration_since(t) < VRAM_SHRINK_COOLDOWN)
            {
                return 0;
            }
            if state.shrink_backoff_until.is_some_and(|until| now < until) {
                return 0;
            }
            let new_episode = state
                .last_shrink_at
                .is_none_or(|t| now.saturating_duration_since(t) > Duration::from_secs(60));
            state.last_shrink_at = Some(now);
            if new_episode {
                state.shrink_exhausted = false;
                state.shrink_backoff_secs = 0;
            }
            let target_usize = usize::try_from(target_release_bytes).unwrap_or(usize::MAX);
            match shrinkable.shrink_vram_bytes(target_usize) {
                Ok(released) => {
                    if released > 0 {
                        if let Some(broker) = vram_broker {
                            let slab = broker.slab_bytes().max(1);
                            let _ = broker.reclaim_free_slabs(released.div_ceil(slab));
                        }
                        state.shrink_exhausted = false;
                        state.shrink_backoff_until = None;
                        state.shrink_backoff_secs = 0;
                        state.last_release_at = Some(now);
                        let rel_u64 = released as u64;
                        let prev = vram_shrunk_bytes.load(Ordering::Acquire);
                        vram_shrunk_bytes.store(prev.saturating_add(rel_u64), Ordering::Release);
                        let mut cur = nvml_pending_shrink_bytes.load(Ordering::Acquire);
                        while let Err(next) = nvml_pending_shrink_bytes.compare_exchange_weak(
                            cur,
                            cur.saturating_sub(released),
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        ) {
                            cur = next;
                        }
                        log_warn(
                            "vram",
                            &format!(
                                "nvml shrink free_mib={free_mib} headroom_mib={headroom_mib} target_mib={target_mib} released_mib={}",
                                released / (1 << 20)
                            ),
                        );
                        released
                    } else {
                        let next_backoff = if state.shrink_backoff_secs == 0 {
                            2
                        } else {
                            (state.shrink_backoff_secs.saturating_mul(2)).min(30)
                        };
                        state.shrink_backoff_secs = next_backoff;
                        state.shrink_backoff_until = Some(now + Duration::from_secs(next_backoff));
                        if !state.shrink_exhausted {
                            state.shrink_exhausted = true;
                            log_warn(
                                "vram",
                                &format!(
                                    "nvml shrink exhausted free_mib={free_mib} headroom_mib={headroom_mib} target_mib={target_mib} released_mib=0"
                                ),
                            );
                        }
                        0
                    }
                }
                Err(e) => {
                    log_warn("vram", &format!("nvml shrink error: {e}"));
                    0
                }
            }
        }
        VramAction::Regrow { target_add_bytes } => {
            state.reset_backoff();
            nvml_pending_shrink_bytes.store(0, Ordering::Release);
            let target_usize = usize::try_from(target_add_bytes).unwrap_or(usize::MAX);
            match shrinkable.regrow_vram_bytes(target_usize) {
                Ok(added) => {
                    let prev = vram_shrunk_bytes.load(Ordering::Acquire);
                    vram_shrunk_bytes.store(prev.saturating_sub(added as u64), Ordering::Release);
                    if added > 0 {
                        log_info(
                            "vram",
                            &format!(
                                "nvml regrow free_mib={free_mib} headroom_mib={headroom_mib} regrown_mib={}",
                                added / (1 << 20)
                            ),
                        );
                    }
                    added
                }
                Err(e) => {
                    log_warn("vram", &format!("nvml regrow error: {e}"));
                    0
                }
            }
        }
    }
}
