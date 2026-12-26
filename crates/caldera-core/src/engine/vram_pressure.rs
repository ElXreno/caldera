use caldera_cuda::{CudaRuntime, VramBroker};
use caldera_hal::{VramAction, VramSnapshot, log_info, log_warn};
use caldera_models::{ModelError, VramShrinkable};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

pub const VRAM_QUOTA_PCT: u128 = 85;
pub const VRAM_SHRINK_COOLDOWN: Duration = Duration::from_secs(5);

const PENDING_EPOCH_SHIFT: u32 = 40;
const PENDING_BYTES_MASK: u64 = (1u64 << PENDING_EPOCH_SHIFT) - 1;
const PENDING_EPOCH_MASK: u64 = (1u64 << (64 - PENDING_EPOCH_SHIFT)) - 1;

#[derive(Debug, Default)]
pub struct NvmlPendingShrink {
    packed: AtomicU64,
}

impl NvmlPendingShrink {
    pub const fn new(bytes: usize) -> Self {
        Self {
            packed: AtomicU64::new(Self::pack(0, bytes)),
        }
    }

    const fn pack(epoch: u64, bytes: usize) -> u64 {
        let clamped = if (bytes as u64) > PENDING_BYTES_MASK {
            PENDING_BYTES_MASK
        } else {
            bytes as u64
        };
        ((epoch & PENDING_EPOCH_MASK) << PENDING_EPOCH_SHIFT) | clamped
    }

    const fn unpack(v: u64) -> (u64, usize) {
        (v >> PENDING_EPOCH_SHIFT, (v & PENDING_BYTES_MASK) as usize)
    }

    pub fn pending_bytes(&self) -> usize {
        (self.packed.load(Ordering::Acquire) & PENDING_BYTES_MASK) as usize
    }

    pub fn epoch(&self) -> u64 {
        self.packed.load(Ordering::Acquire) >> PENDING_EPOCH_SHIFT
    }

    pub fn set_new_target(&self, bytes: usize) -> u64 {
        let mut cur = self.packed.load(Ordering::SeqCst);
        loop {
            let next_epoch = (cur >> PENDING_EPOCH_SHIFT).wrapping_add(1) & PENDING_EPOCH_MASK;
            let next = Self::pack(next_epoch, bytes);
            match self
                .packed
                .compare_exchange_weak(cur, next, Ordering::SeqCst, Ordering::SeqCst)
            {
                Ok(_) => return next_epoch,
                Err(actual) => cur = actual,
            }
        }
    }

    pub fn claim(&self, max_take: usize) -> (u64, usize) {
        if max_take == 0 {
            return (self.epoch(), 0);
        }
        let mut cur = self.packed.load(Ordering::SeqCst);
        loop {
            let (epoch, bytes) = Self::unpack(cur);
            if bytes == 0 {
                return (epoch, 0);
            }
            let take = bytes.min(max_take);
            let next = Self::pack(epoch, bytes - take);
            match self
                .packed
                .compare_exchange_weak(cur, next, Ordering::SeqCst, Ordering::SeqCst)
            {
                Ok(_) => return (epoch, take),
                Err(actual) => cur = actual,
            }
        }
    }

    pub fn refund_if_epoch(&self, claimed_epoch: u64, refund: usize) -> bool {
        if refund == 0 {
            return false;
        }
        let expected_epoch = claimed_epoch & PENDING_EPOCH_MASK;
        let mut cur = self.packed.load(Ordering::SeqCst);
        loop {
            let (epoch, bytes) = Self::unpack(cur);
            if epoch != expected_epoch {
                return false;
            }
            let next = Self::pack(epoch, bytes.saturating_add(refund));
            match self
                .packed
                .compare_exchange_weak(cur, next, Ordering::SeqCst, Ordering::SeqCst)
            {
                Ok(_) => return true,
                Err(actual) => cur = actual,
            }
        }
    }

    pub fn saturating_sub_if_epoch(&self, claimed_epoch: u64, delta: usize) -> bool {
        if delta == 0 {
            return false;
        }
        let expected_epoch = claimed_epoch & PENDING_EPOCH_MASK;
        let mut cur = self.packed.load(Ordering::SeqCst);
        loop {
            let (epoch, bytes) = Self::unpack(cur);
            if epoch != expected_epoch || bytes == 0 {
                return false;
            }
            let next = Self::pack(epoch, bytes.saturating_sub(delta));
            match self
                .packed
                .compare_exchange_weak(cur, next, Ordering::SeqCst, Ordering::SeqCst)
            {
                Ok(_) => return true,
                Err(actual) => cur = actual,
            }
        }
    }

    pub fn saturating_sub_current(&self, delta: usize) {
        if delta == 0 {
            return;
        }
        let mut cur = self.packed.load(Ordering::SeqCst);
        loop {
            let (epoch, bytes) = Self::unpack(cur);
            if bytes == 0 {
                return;
            }
            let next = Self::pack(epoch, bytes.saturating_sub(delta));
            match self
                .packed
                .compare_exchange_weak(cur, next, Ordering::SeqCst, Ordering::SeqCst)
            {
                Ok(_) => return,
                Err(actual) => cur = actual,
            }
        }
    }
}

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

    pub fn can_shrink_at(&self, now: Instant) -> bool {
        if self
            .last_release_at
            .is_some_and(|t| now.saturating_duration_since(t) < VRAM_SHRINK_COOLDOWN)
        {
            return false;
        }
        if self.shrink_backoff_until.is_some_and(|until| now < until) {
            return false;
        }
        true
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

pub(crate) trait VramPressureTarget {
    fn has_shrinkable(&mut self) -> bool {
        true
    }
    fn prepare_for_shrink(&mut self) {}
    fn shrink_vram_bytes(&mut self, target_bytes: usize) -> Result<usize, ModelError>;
    fn regrow_vram_bytes(&mut self, target_bytes: usize) -> Result<usize, ModelError>;
}

struct DirectShrinkableTarget<'a, 'd>(&'a mut (dyn VramShrinkable + 'd));

impl VramPressureTarget for DirectShrinkableTarget<'_, '_> {
    fn shrink_vram_bytes(&mut self, target_bytes: usize) -> Result<usize, ModelError> {
        self.0.shrink_vram_bytes(target_bytes)
    }

    fn regrow_vram_bytes(&mut self, target_bytes: usize) -> Result<usize, ModelError> {
        self.0.regrow_vram_bytes(target_bytes)
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn poll_vram_pressure_target<T: VramPressureTarget>(
    target: &mut T,
    vram_broker: Option<&VramBroker>,
    state: &mut VramPressureState,
    action: VramAction,
    snap: VramSnapshot,
    headroom_mib: usize,
    vram_shrunk_bytes: &AtomicU64,
    nvml_pending_shrink: &NvmlPendingShrink,
) -> usize {
    let free_mib = snap.free_bytes / (1 << 20);
    match action {
        VramAction::Hold => 0,
        VramAction::Shrink {
            target_release_bytes,
        } => {
            let now = Instant::now();
            if !state.can_shrink_at(now) {
                return 0;
            }
            if !target.has_shrinkable() {
                return 0;
            }
            let target_usize = usize::try_from(target_release_bytes).unwrap_or(usize::MAX);
            let (claimed_epoch, claimed) = nvml_pending_shrink.claim(target_usize);
            if claimed == 0 {
                return 0;
            }
            target.prepare_for_shrink();
            let target_mib = (claimed as u64) / (1 << 20);
            let new_episode = state
                .last_shrink_at
                .is_none_or(|t| now.saturating_duration_since(t) > Duration::from_secs(60));
            state.last_shrink_at = Some(now);
            if new_episode {
                state.shrink_exhausted = false;
                state.shrink_backoff_secs = 0;
            }
            match target.shrink_vram_bytes(claimed) {
                Ok(released) => {
                    if released < claimed {
                        let _ =
                            nvml_pending_shrink.refund_if_epoch(claimed_epoch, claimed - released);
                    } else if released > claimed {
                        let _ = nvml_pending_shrink
                            .saturating_sub_if_epoch(claimed_epoch, released - claimed);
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
                    let _ = nvml_pending_shrink.refund_if_epoch(claimed_epoch, claimed);
                    log_warn("vram", &format!("nvml shrink error: {e}"));
                    0
                }
            }
        }
        VramAction::Regrow { target_add_bytes } => {
            state.reset_backoff();
            if !target.has_shrinkable() {
                return 0;
            }
            let target_usize = usize::try_from(target_add_bytes).unwrap_or(usize::MAX);
            match target.regrow_vram_bytes(target_usize) {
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

#[allow(clippy::too_many_arguments)]
pub fn poll_vram_pressure_for_model<'d>(
    shrinkable: &mut (dyn VramShrinkable + 'd),
    vram_broker: Option<&VramBroker>,
    state: &mut VramPressureState,
    action: VramAction,
    snap: VramSnapshot,
    headroom_mib: usize,
    vram_shrunk_bytes: &AtomicU64,
    nvml_pending_shrink: &NvmlPendingShrink,
) -> usize {
    let mut target = DirectShrinkableTarget(shrinkable);
    poll_vram_pressure_target(
        &mut target,
        vram_broker,
        state,
        action,
        snap,
        headroom_mib,
        vram_shrunk_bytes,
        nvml_pending_shrink,
    )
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
        let pending = NvmlPendingShrink::new(256 << 20);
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
        assert_eq!(pending.pending_bytes(), 0);

        let r2 = poll_vram_pressure_for_model(
            &mut m2, None, &mut st2, act, snap, 1331, &shrunk, &pending,
        );
        assert_eq!(r2, 0);
        assert_eq!(m2.shrink_calls, 0);
        assert!(!st2.shrink_exhausted);

        let pending2 = NvmlPendingShrink::new(256 << 20);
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
        assert_eq!(pending2.pending_bytes(), 256 << 20);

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
        assert_eq!(pending2.pending_bytes(), 128 << 20);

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
        assert_eq!(pending2.pending_bytes(), 0);
    }

    #[test]
    fn stale_refund_suppressed_across_regrow_and_new_shrink_poll() {
        struct HookedShrinkable<F: FnMut(usize) -> Result<usize, ModelError>> {
            f: F,
        }

        impl<F: FnMut(usize) -> Result<usize, ModelError>> VramShrinkable for HookedShrinkable<F> {
            fn vram_min_resident_bytes(&self) -> usize {
                0
            }
            fn vram_elastic_bytes(&self) -> usize {
                512 << 20
            }
            fn shrink_vram_bytes(&mut self, target_bytes: usize) -> Result<usize, ModelError> {
                (self.f)(target_bytes)
            }
            fn regrow_vram_bytes(&mut self, target_bytes: usize) -> Result<usize, ModelError> {
                Ok(target_bytes)
            }
        }

        let snap = VramSnapshot {
            total_bytes: 24 << 30,
            used_bytes: 23 << 30,
            free_bytes: 1 << 30,
        };
        let act_shrink = VramAction::Shrink {
            target_release_bytes: 256 << 20,
        };

        let shrunk = AtomicU64::new(0);
        let pending = NvmlPendingShrink::new(256 << 20);
        let mut st = VramPressureState::default();
        let mut m_regrow_zero = HookedShrinkable {
            f: |_claimed| {
                pending.set_new_target(0);
                Ok(0)
            },
        };
        assert_eq!(
            poll_vram_pressure_for_model(
                &mut m_regrow_zero,
                None,
                &mut st,
                act_shrink,
                snap,
                1331,
                &shrunk,
                &pending,
            ),
            0
        );
        assert_eq!(pending.pending_bytes(), 0);

        let pending_err = NvmlPendingShrink::new(256 << 20);
        let mut st_err = VramPressureState::default();
        let mut m_regrow_err = HookedShrinkable {
            f: |_claimed| {
                pending_err.set_new_target(0);
                Err(ModelError::InvalidConfig("injected shrink failure".into()))
            },
        };
        assert_eq!(
            poll_vram_pressure_for_model(
                &mut m_regrow_err,
                None,
                &mut st_err,
                act_shrink,
                snap,
                1331,
                &shrunk,
                &pending_err,
            ),
            0
        );
        assert_eq!(pending_err.pending_bytes(), 0);

        let pending_next = NvmlPendingShrink::new(256 << 20);
        let mut st_next = VramPressureState::default();
        let mut m_next_poll = HookedShrinkable {
            f: |_claimed| {
                pending_next.set_new_target(128 << 20);
                Ok(64 << 20)
            },
        };
        assert_eq!(
            poll_vram_pressure_for_model(
                &mut m_next_poll,
                None,
                &mut st_next,
                act_shrink,
                snap,
                1331,
                &shrunk,
                &pending_next,
            ),
            64 << 20
        );
        assert_eq!(pending_next.pending_bytes(), 128 << 20);

        let pending_next_err = NvmlPendingShrink::new(256 << 20);
        let mut st_next_err = VramPressureState::default();
        let mut m_next_poll_err = HookedShrinkable {
            f: |_claimed| {
                pending_next_err.set_new_target(128 << 20);
                Err(ModelError::InvalidConfig("injected shrink failure".into()))
            },
        };
        assert_eq!(
            poll_vram_pressure_for_model(
                &mut m_next_poll_err,
                None,
                &mut st_next_err,
                act_shrink,
                snap,
                1331,
                &shrunk,
                &pending_next_err,
            ),
            0
        );
        assert_eq!(pending_next_err.pending_bytes(), 128 << 20);

        let pending_over = NvmlPendingShrink::new(256 << 20);
        let mut st_over = VramPressureState::default();
        let mut m_over_next = HookedShrinkable {
            f: |_claimed| {
                pending_over.set_new_target(192 << 20);
                Ok(384 << 20)
            },
        };
        assert_eq!(
            poll_vram_pressure_for_model(
                &mut m_over_next,
                None,
                &mut st_over,
                act_shrink,
                snap,
                1331,
                &shrunk,
                &pending_over,
            ),
            384 << 20
        );
        assert_eq!(pending_over.pending_bytes(), 192 << 20);
    }

    #[test]
    fn packed_pending_shrink_preserves_same_epoch_refund_and_rejects_stale_epoch() {
        let pending = NvmlPendingShrink::new(0);
        let e1 = pending.set_new_target(256 << 20);
        let (ce1, c1) = pending.claim(256 << 20);
        assert_eq!(ce1, e1);
        assert_eq!(c1, 256 << 20);
        assert_eq!(pending.pending_bytes(), 0);

        assert!(pending.refund_if_epoch(ce1, 128 << 20));
        assert_eq!(pending.pending_bytes(), 128 << 20);

        let (ce2, c2) = pending.claim(256 << 20);
        assert_eq!(ce2, e1);
        assert_eq!(c2, 128 << 20);
        assert_eq!(pending.pending_bytes(), 0);

        let e2 = pending.set_new_target(192 << 20);
        assert_ne!(e2, e1);
        assert!(!pending.refund_if_epoch(ce1, 64 << 20));
        assert!(!pending.saturating_sub_if_epoch(ce1, 64 << 20));
        assert_eq!(pending.pending_bytes(), 192 << 20);
    }

    #[test]
    fn prepare_shrink_skipped_during_cooldown_backoff_or_empty_pending() {
        struct PreparedMock {
            inner: MockShrinkable,
            prepare_calls: usize,
        }

        impl VramPressureTarget for PreparedMock {
            fn prepare_for_shrink(&mut self) {
                self.prepare_calls += 1;
            }
            fn shrink_vram_bytes(&mut self, target_bytes: usize) -> Result<usize, ModelError> {
                self.inner.shrink_vram_bytes(target_bytes)
            }
            fn regrow_vram_bytes(&mut self, target_bytes: usize) -> Result<usize, ModelError> {
                self.inner.regrow_vram_bytes(target_bytes)
            }
        }

        let snap = VramSnapshot {
            total_bytes: 24 << 30,
            used_bytes: 23 << 30,
            free_bytes: 1 << 30,
        };
        let act_shrink = VramAction::Shrink {
            target_release_bytes: 128 << 20,
        };
        let shrunk = AtomicU64::new(0);
        let mut target = PreparedMock {
            inner: MockShrinkable {
                available: 256 << 20,
                shrink_calls: 0,
            },
            prepare_calls: 0,
        };

        let pending_zero = NvmlPendingShrink::new(0);
        let mut st = VramPressureState::default();
        let r = poll_vram_pressure_target(
            &mut target,
            None,
            &mut st,
            act_shrink,
            snap,
            1331,
            &shrunk,
            &pending_zero,
        );
        assert_eq!(r, 0);
        assert_eq!(target.prepare_calls, 0);
        assert_eq!(target.inner.shrink_calls, 0);

        let pending = NvmlPendingShrink::new(128 << 20);
        st.last_release_at = Some(Instant::now());
        let r_cool = poll_vram_pressure_target(
            &mut target,
            None,
            &mut st,
            act_shrink,
            snap,
            1331,
            &shrunk,
            &pending,
        );
        assert_eq!(r_cool, 0);
        assert_eq!(target.prepare_calls, 0);
        assert_eq!(pending.pending_bytes(), 128 << 20);

        st.last_release_at = None;
        st.shrink_backoff_until = Some(Instant::now() + Duration::from_secs(10));
        let r_bo = poll_vram_pressure_target(
            &mut target,
            None,
            &mut st,
            act_shrink,
            snap,
            1331,
            &shrunk,
            &pending,
        );
        assert_eq!(r_bo, 0);
        assert_eq!(target.prepare_calls, 0);
        assert_eq!(pending.pending_bytes(), 128 << 20);

        st.shrink_backoff_until = None;
        let r_ok = poll_vram_pressure_target(
            &mut target,
            None,
            &mut st,
            act_shrink,
            snap,
            1331,
            &shrunk,
            &pending,
        );
        assert_eq!(r_ok, 128 << 20);
        assert_eq!(target.prepare_calls, 1);
        assert_eq!(target.inner.shrink_calls, 1);
        assert_eq!(pending.pending_bytes(), 0);

        let r_regrow = poll_vram_pressure_target(
            &mut target,
            None,
            &mut st,
            VramAction::Regrow {
                target_add_bytes: 128 << 20,
            },
            snap,
            1331,
            &shrunk,
            &pending,
        );
        assert_eq!(r_regrow, 128 << 20);
        assert_eq!(target.prepare_calls, 1);
    }
}
