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

fn atomic_u64_saturating_add(atom: &AtomicU64, delta: u64) {
    let mut cur = atom.load(Ordering::Acquire);
    while let Err(next) = atom.compare_exchange_weak(
        cur,
        cur.saturating_add(delta),
        Ordering::AcqRel,
        Ordering::Acquire,
    ) {
        cur = next;
    }
}

fn atomic_u64_saturating_sub(atom: &AtomicU64, delta: u64) {
    let mut cur = atom.load(Ordering::Acquire);
    while let Err(next) = atom.compare_exchange_weak(
        cur,
        cur.saturating_sub(delta),
        Ordering::AcqRel,
        Ordering::Acquire,
    ) {
        cur = next;
    }
}

fn atomic_usize_saturating_sub(atom: &AtomicUsize, delta: usize) {
    let mut cur = atom.load(Ordering::Acquire);
    while let Err(next) = atom.compare_exchange_weak(
        cur,
        cur.saturating_sub(delta),
        Ordering::AcqRel,
        Ordering::Acquire,
    ) {
        cur = next;
    }
}

fn claim_pending_shrink_bytes(atom: &AtomicUsize, max_take: usize) -> usize {
    if max_take == 0 {
        return 0;
    }
    let mut cur = atom.load(Ordering::Acquire);
    loop {
        if cur == 0 {
            return 0;
        }
        let take = cur.min(max_take);
        match atom.compare_exchange_weak(cur, cur - take, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return take,
            Err(next) => cur = next,
        }
    }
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
            let target_usize = usize::try_from(target_release_bytes).unwrap_or(usize::MAX);
            let claimed = claim_pending_shrink_bytes(nvml_pending_shrink_bytes, target_usize);
            if claimed == 0 {
                return 0;
            }
            let target_mib = (claimed as u64) / (1 << 20);
            let new_episode = state
                .last_shrink_at
                .is_none_or(|t| now.saturating_duration_since(t) > Duration::from_secs(60));
            state.last_shrink_at = Some(now);
            if new_episode {
                state.shrink_exhausted = false;
                state.shrink_backoff_secs = 0;
            }
            match shrinkable.shrink_vram_bytes(claimed) {
                Ok(released) => {
                    if released < claimed {
                        nvml_pending_shrink_bytes.fetch_add(claimed - released, Ordering::AcqRel);
                    } else if released > claimed {
                        atomic_usize_saturating_sub(nvml_pending_shrink_bytes, released - claimed);
                    }
                    if released > 0 {
                        if let Some(broker) = vram_broker {
                            let slab = broker.slab_bytes().max(1);
                            let _ = broker.reclaim_free_slabs(released.div_ceil(slab));
                        }
                        state.shrink_exhausted = false;
                        state.shrink_backoff_until = None;
                        state.shrink_backoff_secs = 0;
                        state.last_release_at = Some(now);
                        atomic_u64_saturating_add(vram_shrunk_bytes, released as u64);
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
                    nvml_pending_shrink_bytes.fetch_add(claimed, Ordering::AcqRel);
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
                    atomic_u64_saturating_sub(vram_shrunk_bytes, added as u64);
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

#[cfg(test)]
mod tests {
    use super::*;
    use caldera_models::ModelError;

    struct MockShrinkable {
        available: usize,
        shrink_calls: usize,
    }

    impl VramShrinkable for MockShrinkable {
        fn vram_min_resident_bytes(&self) -> usize {
            0
        }

        fn vram_elastic_bytes(&self) -> usize {
            self.available
        }

        fn shrink_vram_bytes(&mut self, target_bytes: usize) -> Result<usize, ModelError> {
            self.shrink_calls += 1;
            let take = self.available.min(target_bytes);
            self.available -= take;
            Ok(take)
        }

        fn regrow_vram_bytes(&mut self, target_bytes: usize) -> Result<usize, ModelError> {
            self.available += target_bytes;
            Ok(target_bytes)
        }
    }

    #[test]
    fn atomic_claim_prevents_double_shrink_and_returns_unclaimed_remainder() {
        let snap = VramSnapshot {
            total_bytes: 24 << 30,
            used_bytes: 23 << 30,
            free_bytes: 1 << 30,
        };
        let shrunk = AtomicU64::new(0);
        let pending = AtomicUsize::new(256 << 20);
        let mut m1 = MockShrinkable {
            available: 512 << 20,
            shrink_calls: 0,
        };
        let mut m2 = MockShrinkable {
            available: 512 << 20,
            shrink_calls: 0,
        };
        let mut st1 = VramPressureState::default();
        let mut st2 = VramPressureState::default();
        let act = VramAction::Shrink {
            target_release_bytes: 256 << 20,
        };

        let r1 = poll_vram_pressure_for_model(
            &mut m1, None, &mut st1, act, snap, 1331, &shrunk, &pending,
        );
        assert_eq!(r1, 256 << 20);
        assert_eq!(pending.load(Ordering::Acquire), 0);

        let r2 = poll_vram_pressure_for_model(
            &mut m2, None, &mut st2, act, snap, 1331, &shrunk, &pending,
        );
        assert_eq!(r2, 0);
        assert_eq!(m2.shrink_calls, 0);
        assert!(!st2.shrink_exhausted);

        let pending2 = AtomicUsize::new(256 << 20);
        let mut m_empty = MockShrinkable {
            available: 0,
            shrink_calls: 0,
        };
        let mut m_partial = MockShrinkable {
            available: 128 << 20,
            shrink_calls: 0,
        };
        let mut m_full = MockShrinkable {
            available: 512 << 20,
            shrink_calls: 0,
        };
        let mut st_e = VramPressureState::default();
        let mut st_p = VramPressureState::default();
        let mut st_f = VramPressureState::default();

        assert_eq!(
            poll_vram_pressure_for_model(
                &mut m_empty,
                None,
                &mut st_e,
                act,
                snap,
                1331,
                &shrunk,
                &pending2,
            ),
            0
        );
        assert_eq!(pending2.load(Ordering::Acquire), 256 << 20);

        assert_eq!(
            poll_vram_pressure_for_model(
                &mut m_partial,
                None,
                &mut st_p,
                act,
                snap,
                1331,
                &shrunk,
                &pending2,
            ),
            128 << 20
        );
        assert_eq!(pending2.load(Ordering::Acquire), 128 << 20);

        assert_eq!(
            poll_vram_pressure_for_model(
                &mut m_full,
                None,
                &mut st_f,
                act,
                snap,
                1331,
                &shrunk,
                &pending2,
            ),
            128 << 20
        );
        assert_eq!(pending2.load(Ordering::Acquire), 0);
    }
}
