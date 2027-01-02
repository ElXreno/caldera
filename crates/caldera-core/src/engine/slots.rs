use crate::sampler::{
    SamplingParams, TokenConstraint, apply_token_penalties, sample_next_token_checked,
    sample_next_token_constrained,
};
use crate::{EngineError, RequestPriority};
use caldera_codec::{ConservativeLoopBreaker, LoopAction};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

pub const BG_BATCH_WINDOW: Duration = Duration::from_millis(55);
pub const INTERACTIVE_PAIR_WINDOW: Duration = Duration::from_millis(4);
const CANCEL_POLL_INTERVAL: Duration = Duration::from_millis(10);

#[derive(Debug, Clone)]
pub struct DraftChanceCalib {
    c_ok: [f64; 9],
    c_n: [f64; 9],
    mean_ok: f64,
    mean_n: f64,
}

impl Default for DraftChanceCalib {
    fn default() -> Self {
        Self {
            c_ok: [0.0; 9],
            c_n: [0.0; 9],
            mean_ok: 0.0,
            mean_n: 0.0,
        }
    }
}

impl DraftChanceCalib {
    const EDGES: [f32; 8] = [0.20, 0.35, 0.50, 0.65, 0.80, 0.90, 0.95, 0.98];
    const PRIOR_N: f64 = 8.0;
    const DECAY: f64 = 0.98;

    fn bin(conf: f32) -> usize {
        let mut b = 0usize;
        while b < Self::EDGES.len() && conf >= Self::EDGES[b] {
            b += 1;
        }
        b
    }

    pub fn rate(&self, conf: f32) -> f64 {
        let b = Self::bin(conf);
        let c = (conf as f64).clamp(0.0, 1.0);
        (self.c_ok[b] + Self::PRIOR_N * c) / (self.c_n[b] + Self::PRIOR_N)
    }

    fn best_observed_rate(&self, fallback: f64) -> f64 {
        let mut hi = fallback;
        for b in 0..9 {
            if self.c_n[b] >= 2.0 {
                let r = (self.c_ok[b] + Self::PRIOR_N * fallback) / (self.c_n[b] + Self::PRIOR_N);
                if r > hi {
                    hi = r;
                }
            }
        }
        hi
    }

    pub fn next_rate(&self) -> f64 {
        let mean = (self.mean_ok + 2.6) / (self.mean_n + 4.0);
        let best = self.best_observed_rate(mean);
        let best_w = if self.mean_n >= 8.0 { 0.15 } else { 0.25 };
        ((1.0 - best_w) * mean + best_w * best).clamp(0.20, 0.95)
    }

    pub fn should_prefuse_two(
        &self,
        max_k: usize,
        ver_ms: &[f64],
        draft_step_ms: f64,
        r_rate: f64,
    ) -> bool {
        self.prefuse_depth(max_k, ver_ms, draft_step_ms, r_rate) >= 2
    }

    pub fn observed_rate(&self) -> f64 {
        if self.mean_n > 0.0 {
            self.mean_ok / self.mean_n
        } else {
            1.0
        }
    }

    pub fn observed_samples(&self) -> f64 {
        self.mean_n
    }

    pub fn summary_stats(&self) -> (f64, f64) {
        if self.mean_n <= 0.0 {
            (0.0, 0.0)
        } else {
            (self.next_rate(), self.observed_rate())
        }
    }

    pub fn prefuse_depth(
        &self,
        max_k: usize,
        ver_ms: &[f64],
        draft_step_ms: f64,
        r_rate: f64,
    ) -> usize {
        self.prefuse_depth_with_floor(max_k, ver_ms, draft_step_ms, r_rate, 1)
    }

    pub fn prefuse_depth_with_floor(
        &self,
        max_k: usize,
        ver_ms: &[f64],
        draft_step_ms: f64,
        r_rate: f64,
        min_k: usize,
    ) -> usize {
        if min_k == 0 && self.mean_n >= 3.5 && self.observed_rate() < 0.20 {
            return 0;
        }
        let base = if max_k < 2 || ver_ms.len() <= 3 || self.mean_n < 6.0 {
            1
        } else {
            let nq = self.next_rate();
            if nq < 0.70 {
                1
            } else {
                let marginal_2 = (ver_ms[3] - ver_ms[2]).max(0.0);
                if nq * nq > r_rate * (marginal_2 + 0.85 * draft_step_ms) {
                    2
                } else {
                    1
                }
            }
        };
        if min_k == 0 {
            base.min(max_k)
        } else {
            base.max(min_k)
        }
    }

    pub fn should_extend(
        &self,
        pairs: &[(u32, f32)],
        max_k: usize,
        ver_ms: &[f64],
        draft_step_ms: f64,
        r_rate: f64,
    ) -> bool {
        let k = pairs.len();
        if k == 0 || k >= max_k || ver_ms.len() <= 1 {
            return false;
        }
        let max_t = ver_ms.len() - 1;
        let mut e = 1.0f64;
        let mut joint = 1.0f64;
        let mut best_val = 1.0 - r_rate * ver_ms[1];
        for (i, &(_, c)) in pairs.iter().enumerate() {
            joint *= self.rate(c);
            e += joint;
            let t = (i + 2).min(max_t);
            let v = e - r_rate * ver_ms[t];
            if v > best_val {
                best_val = v;
            }
        }
        let nq = self.next_rate();
        let mut opt_e = e;
        let mut opt_joint = joint;
        for extra in 1..=(max_k - k) {
            opt_joint *= nq;
            opt_e += opt_joint;
            let t = (k + 1 + extra).min(max_t);
            let v = opt_e - r_rate * (ver_ms[t] + (extra as f64) * draft_step_ms);
            if v > best_val {
                return true;
            }
        }
        false
    }

    pub fn choose_window(&self, pairs: &[(u32, f32)], ver_ms: &[f64], r_rate: f64) -> usize {
        if ver_ms.len() <= 1 {
            return 1;
        }
        let max_t = ver_ms.len() - 1;
        let mut best_t = 1usize;
        let mut best_val = 1.0 - r_rate * ver_ms[1];
        let mut e = 1.0f64;
        let mut joint = 1.0f64;
        for (i, &(_, c)) in pairs.iter().enumerate() {
            let t = i + 2;
            if t > max_t {
                break;
            }
            joint *= self.rate(c);
            e += joint;
            let v = e - r_rate * ver_ms[t];
            if v > best_val {
                best_val = v;
                best_t = t;
            }
        }
        best_t
    }

    pub fn observe(&mut self, confs: &[f32], t: usize, accepted: usize) {
        let tested = t.saturating_sub(1).min(accepted + 1).min(confs.len());
        for (i, &c) in confs.iter().take(tested).enumerate() {
            let hit = if i < accepted { 1.0 } else { 0.0 };
            let b = Self::bin(c);
            self.c_ok[b] = Self::DECAY * self.c_ok[b] + hit;
            self.c_n[b] = Self::DECAY * self.c_n[b] + 1.0;
            self.mean_ok = 0.97 * self.mean_ok + hit;
            self.mean_n = 0.97 * self.mean_n + 1.0;
        }
    }
}

pub const SHORT_PREFILL_PREEMPT_TOKENS: usize = 2048;
pub const DECODE_INTERLEAVE_BUDGET: Duration = Duration::from_millis(200);
pub const MAX_SJF_PREFILL_YIELDS: usize = 2;

struct GateState {
    busy: bool,
    prefill_holder: bool,
    decode_window_active: bool,
    prefill_pending: usize,
    interactive_prefill_pending: usize,
    interactive_prefill_waiters: usize,
    next_waiter_id: u64,
    interactive_waiter_tokens: Vec<(u64, usize)>,
    incoming_short_waiters: Vec<(u64, usize)>,
}

fn is_shortest_interactive_waiter(
    waiters: &[(u64, usize)],
    incoming: &[(u64, usize)],
    my_id: u64,
    my_tokens: usize,
) -> bool {
    if my_tokens > SHORT_PREFILL_PREEMPT_TOKENS
        && incoming
            .iter()
            .any(|&(_, tok)| tok <= SHORT_PREFILL_PREEMPT_TOKENS && tok < my_tokens)
    {
        return false;
    }
    !waiters
        .iter()
        .any(|&(id, tok)| id != my_id && (tok < my_tokens || (tok == my_tokens && id < my_id)))
}

pub struct PriorityGate {
    state: Mutex<GateState>,
    cv: Condvar,
    pub(crate) interactive_waiting: AtomicUsize,
    pub(crate) active_requests: AtomicUsize,
    prefill_pending_fast: AtomicUsize,
    interactive_prefill_pending_fast: AtomicUsize,
    interactive_prefill_fast: AtomicUsize,
    incoming_short_fast: AtomicUsize,
    decode_window_fast: AtomicBool,
}

pub struct IncomingShortPrefillGuard<'a> {
    gate: &'a PriorityGate,
    id: u64,
}

impl Drop for IncomingShortPrefillGuard<'_> {
    fn drop(&mut self) {
        let mut st = self.gate.state.lock().unwrap_or_else(|e| e.into_inner());
        let before = st.incoming_short_waiters.len();
        st.incoming_short_waiters.retain(|&(id, _)| id != self.id);
        let removed = before.saturating_sub(st.incoming_short_waiters.len());
        if removed > 0 {
            self.gate
                .incoming_short_fast
                .fetch_sub(removed, Ordering::AcqRel);
            self.gate.cv.notify_all();
        }
    }
}

impl Default for PriorityGate {
    fn default() -> Self {
        Self::new()
    }
}

pub struct PrefillTurnGuard<'a> {
    gate: &'a PriorityGate,
    is_interactive: bool,
}

struct DecodeWindowGuard<'a> {
    gate: &'a PriorityGate,
}

impl Drop for DecodeWindowGuard<'_> {
    fn drop(&mut self) {
        let mut st = self.gate.state.lock().unwrap_or_else(|e| e.into_inner());
        st.decode_window_active = false;
        self.gate.decode_window_fast.store(false, Ordering::Release);
        self.gate.cv.notify_all();
    }
}

impl PrefillTurnGuard<'_> {
    pub fn run_decode_window(
        &self,
        budget: Duration,
        cancel: Option<&AtomicBool>,
        keep_going: impl Fn() -> bool,
    ) {
        if budget.is_zero() || !keep_going() {
            return;
        }
        {
            let mut st = self.gate.state.lock().unwrap_or_else(|e| e.into_inner());
            st.decode_window_active = true;
            self.gate.decode_window_fast.store(true, Ordering::Release);
            self.gate.cv.notify_all();
        }
        let _window_guard = DecodeWindowGuard { gate: self.gate };
        let deadline = Instant::now() + budget;
        loop {
            if cancel.is_some_and(|c| c.load(Ordering::Acquire)) || !keep_going() {
                break;
            }
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            let wait_for = (deadline - now).min(Duration::from_millis(5));
            let st = self.gate.state.lock().unwrap_or_else(|e| e.into_inner());
            let _ = self
                .gate
                .cv
                .wait_timeout(st, wait_for)
                .unwrap_or_else(|e| e.into_inner());
        }
    }
}

impl Drop for PrefillTurnGuard<'_> {
    fn drop(&mut self) {
        let mut st = self.gate.state.lock().unwrap_or_else(|e| e.into_inner());
        st.prefill_holder = false;
        st.decode_window_active = false;
        self.gate.decode_window_fast.store(false, Ordering::Release);
        st.prefill_pending = st.prefill_pending.saturating_sub(1);
        self.gate
            .prefill_pending_fast
            .fetch_sub(1, Ordering::AcqRel);
        if self.is_interactive {
            st.interactive_prefill_pending = st.interactive_prefill_pending.saturating_sub(1);
            self.gate
                .interactive_prefill_pending_fast
                .fetch_sub(1, Ordering::AcqRel);
        }
        self.gate.cv.notify_all();
    }
}

struct PrefillWaiterGuard<'a> {
    gate: &'a PriorityGate,
    is_interactive: bool,
    waiter_id: u64,
    active: bool,
}

impl Drop for PrefillWaiterGuard<'_> {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        let mut st = self.gate.state.lock().unwrap_or_else(|e| e.into_inner());
        st.prefill_pending = st.prefill_pending.saturating_sub(1);
        self.gate
            .prefill_pending_fast
            .fetch_sub(1, Ordering::AcqRel);
        if self.is_interactive {
            st.interactive_prefill_pending = st.interactive_prefill_pending.saturating_sub(1);
            self.gate
                .interactive_prefill_pending_fast
                .fetch_sub(1, Ordering::AcqRel);
            st.interactive_prefill_waiters = st.interactive_prefill_waiters.saturating_sub(1);
            self.gate
                .interactive_prefill_fast
                .fetch_sub(1, Ordering::AcqRel);
            st.interactive_waiter_tokens
                .retain(|&(id, _)| id != self.waiter_id);
        }
        self.gate.cv.notify_all();
    }
}

pub enum PrefillTurnOutcome<'a> {
    Acquired(PrefillTurnGuard<'a>),
    Cancelled,
    YieldForInteractive,
}

impl PriorityGate {
    pub fn new() -> Self {
        Self {
            state: Mutex::new(GateState {
                busy: false,
                prefill_holder: false,
                decode_window_active: false,
                prefill_pending: 0,
                interactive_prefill_pending: 0,
                interactive_prefill_waiters: 0,
                next_waiter_id: 1,
                interactive_waiter_tokens: Vec::new(),
                incoming_short_waiters: Vec::new(),
            }),
            cv: Condvar::new(),
            interactive_waiting: AtomicUsize::new(0),
            active_requests: AtomicUsize::new(0),
            prefill_pending_fast: AtomicUsize::new(0),
            interactive_prefill_pending_fast: AtomicUsize::new(0),
            interactive_prefill_fast: AtomicUsize::new(0),
            incoming_short_fast: AtomicUsize::new(0),
            decode_window_fast: AtomicBool::new(false),
        }
    }

    pub fn acquire(&self, priority: RequestPriority) -> PriorityLease<'_> {
        if priority == RequestPriority::Interactive {
            self.interactive_waiting.fetch_add(1, Ordering::AcqRel);
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while st.busy
            || (priority == RequestPriority::Background
                && self.interactive_waiting.load(Ordering::Acquire) > 0)
        {
            st = self.cv.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        st.busy = true;
        if priority == RequestPriority::Interactive {
            self.interactive_waiting.fetch_sub(1, Ordering::AcqRel);
        }
        PriorityLease { gate: self }
    }

    pub fn prefill_active_for(&self, priority: RequestPriority) -> bool {
        if self.decode_window_fast.load(Ordering::Acquire) {
            return false;
        }
        match priority {
            RequestPriority::Interactive => {
                self.interactive_prefill_pending_fast
                    .load(Ordering::Acquire)
                    > 0
            }
            RequestPriority::Background => self.prefill_pending_fast.load(Ordering::Acquire) > 0,
        }
    }

    pub fn has_other_prefill_pending(&self) -> bool {
        self.prefill_pending_fast.load(Ordering::Acquire) > 1
            || self.incoming_short_fast.load(Ordering::Acquire) > 0
    }

    pub fn has_any_prefill_pending(&self) -> bool {
        self.prefill_pending_fast.load(Ordering::Acquire) > 0
            || self.incoming_short_fast.load(Ordering::Acquire) > 0
    }

    pub fn register_incoming_short_prefill(&self, tokens: usize) -> IncomingShortPrefillGuard<'_> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let id = st.next_waiter_id;
        st.next_waiter_id = st.next_waiter_id.wrapping_add(1).max(1);
        st.incoming_short_waiters.push((id, tokens));
        self.incoming_short_fast.fetch_add(1, Ordering::AcqRel);
        self.cv.notify_all();
        IncomingShortPrefillGuard { gate: self, id }
    }

    pub fn has_shorter_prefill_waiter(
        &self,
        priority: RequestPriority,
        my_remaining_tokens: usize,
    ) -> bool {
        if priority != RequestPriority::Interactive
            || (self.interactive_prefill_fast.load(Ordering::Acquire) == 0
                && self.incoming_short_fast.load(Ordering::Acquire) == 0)
        {
            return false;
        }
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.interactive_waiter_tokens
            .iter()
            .chain(st.incoming_short_waiters.iter())
            .any(|&(_, tok)| tok <= SHORT_PREFILL_PREEMPT_TOKENS && tok < my_remaining_tokens)
    }

    pub fn should_yield_prefill(&self, priority: RequestPriority) -> bool {
        priority == RequestPriority::Background
            && (self.interactive_prefill_fast.load(Ordering::Acquire) > 0
                || self.interactive_waiting.load(Ordering::Acquire) > 0)
    }

    pub fn acquire_prefill_turn(
        &self,
        priority: RequestPriority,
        cancel: Option<&AtomicBool>,
        should_yield_bg: impl Fn() -> bool,
    ) -> PrefillTurnOutcome<'_> {
        self.acquire_prefill_turn_with_tokens(priority, usize::MAX, cancel, should_yield_bg)
    }

    pub fn acquire_prefill_turn_with_tokens(
        &self,
        priority: RequestPriority,
        remaining_tokens: usize,
        cancel: Option<&AtomicBool>,
        should_yield_bg: impl Fn() -> bool,
    ) -> PrefillTurnOutcome<'_> {
        let is_interactive = priority == RequestPriority::Interactive;
        let waiter_id = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let id = st.next_waiter_id;
            st.next_waiter_id = st.next_waiter_id.wrapping_add(1).max(1);
            st.prefill_pending += 1;
            self.prefill_pending_fast.fetch_add(1, Ordering::AcqRel);
            if is_interactive {
                st.interactive_prefill_pending += 1;
                self.interactive_prefill_pending_fast
                    .fetch_add(1, Ordering::AcqRel);
                st.interactive_prefill_waiters += 1;
                self.interactive_prefill_fast.fetch_add(1, Ordering::AcqRel);
                st.interactive_waiter_tokens.push((id, remaining_tokens));
            }
            self.cv.notify_all();
            id
        };
        let mut waiter = PrefillWaiterGuard {
            gate: self,
            is_interactive,
            waiter_id,
            active: true,
        };
        loop {
            let yield_bg = !is_interactive && should_yield_bg();
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let can_acquire = !st.prefill_holder
                && if is_interactive {
                    is_shortest_interactive_waiter(
                        &st.interactive_waiter_tokens,
                        &st.incoming_short_waiters,
                        waiter_id,
                        remaining_tokens,
                    )
                } else {
                    st.interactive_prefill_waiters == 0 && !yield_bg
                };
            if can_acquire {
                st.prefill_holder = true;
                if is_interactive {
                    st.interactive_prefill_waiters -= 1;
                    self.interactive_prefill_fast.fetch_sub(1, Ordering::AcqRel);
                    st.interactive_waiter_tokens
                        .retain(|&(id, _)| id != waiter_id);
                }
                waiter.active = false;
                return PrefillTurnOutcome::Acquired(PrefillTurnGuard {
                    gate: self,
                    is_interactive,
                });
            }
            if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                drop(st);
                drop(waiter);
                return PrefillTurnOutcome::Cancelled;
            }
            if yield_bg {
                drop(st);
                drop(waiter);
                return PrefillTurnOutcome::YieldForInteractive;
            }
            let _ = self
                .cv
                .wait_timeout(st, CANCEL_POLL_INTERVAL)
                .unwrap_or_else(|e| e.into_inner());
        }
    }

    pub fn wait_while_prefill_active(
        &self,
        priority: RequestPriority,
        cancel: Option<&AtomicBool>,
        should_wake: impl Fn() -> bool,
    ) {
        if !self.prefill_active_for(priority) {
            return;
        }
        loop {
            if cancel.is_some_and(|c| c.load(Ordering::Acquire)) || should_wake() {
                break;
            }
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.decode_window_active {
                break;
            }
            let still_active = match priority {
                RequestPriority::Interactive => st.interactive_prefill_pending > 0,
                RequestPriority::Background => st.prefill_pending > 0,
            };
            if !still_active {
                break;
            }
            let _ = self
                .cv
                .wait_timeout(st, CANCEL_POLL_INTERVAL)
                .unwrap_or_else(|e| e.into_inner());
        }
    }

    pub fn should_yield(&self, priority: RequestPriority) -> bool {
        priority == RequestPriority::Background
            && self.interactive_waiting.load(Ordering::Acquire) > 0
    }

    pub fn wait_until_no_interactive(&self, cancel: Option<&AtomicBool>) {
        if self.interactive_waiting.load(Ordering::Acquire) == 0 {
            return;
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while st.busy || self.interactive_waiting.load(Ordering::Acquire) > 0 {
            if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                break;
            }
            st = if cancel.is_some() {
                self.cv
                    .wait_timeout(st, CANCEL_POLL_INTERVAL)
                    .unwrap_or_else(|e| e.into_inner())
                    .0
            } else {
                self.cv.wait(st).unwrap_or_else(|e| e.into_inner())
            };
        }
    }
}

pub struct PriorityLease<'a> {
    gate: &'a PriorityGate,
}

impl Drop for PriorityLease<'_> {
    fn drop(&mut self) {
        let mut st = self.gate.state.lock().unwrap_or_else(|e| e.into_inner());
        st.busy = false;
        self.gate.cv.notify_all();
    }
}

pub(crate) struct ActiveRequestGuard<'a>(pub(crate) &'a AtomicUsize);

impl Drop for ActiveRequestGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

pub enum DecodeStepOut {
    Greedy(u32, f32),
    Full(Vec<f32>),
    GreedyBurst {
        extra_tokens: Vec<(u32, f32)>,
        next: Box<DecodeStepOut>,
    },
}

pub(crate) struct PendingBatchDecode {
    pub(crate) seq_slot: usize,
    pub(crate) token: u32,
    pub(crate) priority: RequestPriority,
    pub(crate) want_greedy: bool,
    pub(crate) sample_spec: Option<caldera_models::GpuSampleSpec>,
    pub(crate) paired_spec_k: usize,
    pub(crate) persistent_banned: Vec<u32>,
}

pub(crate) struct BatchState {
    pub(crate) max_slots: usize,
    pub(crate) slot_owners: Vec<Option<RequestPriority>>,
    pub(crate) in_decode: Vec<bool>,
    pub(crate) interactive_waiting: usize,
    pub(crate) pending: Vec<PendingBatchDecode>,
    pub(crate) batch_leader: Option<usize>,
    pub(crate) interactive_batch_deadline: Option<Instant>,
    pub(crate) in_flight: Vec<bool>,
    pub(crate) completed: Vec<Option<Result<(DecodeStepOut, usize), String>>>,
    pub(crate) verify_owner: Option<usize>,
}

impl BatchState {
    fn batch_target(&self, max_batch: usize) -> usize {
        let cap = max_batch.min(self.max_slots).max(1);
        let ready_decoders = (0..self.max_slots)
            .filter(|&s| self.in_decode[s] && !self.in_flight[s])
            .count()
            .clamp(1, cap);
        let active_slots = self
            .slot_owners
            .iter()
            .filter(|o| o.is_some())
            .count()
            .clamp(1, cap);
        let has_interactive = self
            .pending
            .iter()
            .any(|p| p.priority == RequestPriority::Interactive);
        if has_interactive {
            ready_decoders
        } else if active_slots >= 2 {
            ready_decoders.max(2).min(cap)
        } else {
            ready_decoders
        }
    }

    fn refresh_interactive_deadline(&mut self) {
        if !self
            .pending
            .iter()
            .any(|p| p.priority == RequestPriority::Interactive)
        {
            self.interactive_batch_deadline = None;
        }
    }

    fn claim_pending_for_caller(
        &mut self,
        caller_slot: usize,
        max_batch: usize,
    ) -> Vec<PendingBatchDecode> {
        let cap = max_batch.min(self.max_slots).max(1);
        let mut batch = Vec::with_capacity(cap.min(self.pending.len()));
        if let Some(pos) = self.pending.iter().position(|p| p.seq_slot == caller_slot) {
            batch.push(self.pending.remove(pos));
        }
        while batch.len() < cap && !self.pending.is_empty() {
            let next_idx = self
                .pending
                .iter()
                .position(|p| p.priority == RequestPriority::Interactive)
                .unwrap_or(0);
            batch.push(self.pending.remove(next_idx));
        }
        for item in &batch {
            self.in_flight[item.seq_slot] = true;
            self.completed[item.seq_slot] = None;
        }
        if self.batch_leader.is_some_and(|leader| {
            batch.iter().any(|p| p.seq_slot == leader)
                || !self.pending.iter().any(|p| p.seq_slot == leader)
        }) {
            self.batch_leader = None;
        }
        self.refresh_interactive_deadline();
        batch
    }
}

pub(crate) struct InFlightBatchGuard<'a> {
    coord: &'a BatchCoordinator,
    leader_slot: usize,
    peer_slots: Vec<usize>,
    active: bool,
}

impl<'a> InFlightBatchGuard<'a> {
    pub(crate) fn new(
        coord: &'a BatchCoordinator,
        leader_slot: usize,
        peer_slots: Vec<usize>,
    ) -> Self {
        Self {
            coord,
            leader_slot,
            peer_slots,
            active: true,
        }
    }

    pub(crate) fn finish_ok<I>(mut self, peer_outputs: I, batch_size: usize)
    where
        I: IntoIterator<Item = (usize, DecodeStepOut)>,
    {
        let mut st = self.coord.state.lock().unwrap_or_else(|e| e.into_inner());
        if self.leader_slot < st.in_flight.len() {
            st.in_flight[self.leader_slot] = false;
        }
        let mut delivered = vec![false; self.peer_slots.len()];
        for (slot, out) in peer_outputs {
            if let Some(pos) = self.peer_slots.iter().position(|&s| s == slot) {
                delivered[pos] = true;
            }
            if slot < st.in_flight.len() {
                st.in_flight[slot] = false;
                st.completed[slot] = Some(Ok((out, batch_size)));
            }
        }
        for (idx, &slot) in self.peer_slots.iter().enumerate() {
            if !delivered[idx] && slot < st.in_flight.len() {
                st.in_flight[slot] = false;
                st.completed[slot] = Some(Err("missing batched decode output".to_string()));
            }
        }
        self.active = false;
        self.coord.cv.notify_all();
    }

    pub(crate) fn finish_err(mut self, err_msg: String) {
        let mut st = self.coord.state.lock().unwrap_or_else(|e| e.into_inner());
        if self.leader_slot < st.in_flight.len() {
            st.in_flight[self.leader_slot] = false;
        }
        for &slot in &self.peer_slots {
            if slot < st.in_flight.len() {
                st.in_flight[slot] = false;
                st.completed[slot] = Some(Err(err_msg.clone()));
            }
        }
        self.active = false;
        self.coord.cv.notify_all();
    }

    pub(crate) fn requeue_peers<I>(mut self, peers: I)
    where
        I: IntoIterator<Item = PendingBatchDecode>,
    {
        let mut st = self.coord.state.lock().unwrap_or_else(|e| e.into_inner());
        if self.leader_slot < st.in_flight.len() {
            st.in_flight[self.leader_slot] = false;
        }
        let now = Instant::now();
        let mut requeued_slots = Vec::new();
        for peer in peers {
            let s = peer.seq_slot;
            requeued_slots.push(s);
            if s < st.in_flight.len() {
                st.in_flight[s] = false;
                st.completed[s] = None;
                if st.slot_owners[s].is_some() {
                    if peer.priority == RequestPriority::Interactive {
                        let d = now + INTERACTIVE_PAIR_WINDOW;
                        st.interactive_batch_deadline = Some(match st.interactive_batch_deadline {
                            Some(old) => old.min(d),
                            None => d,
                        });
                    }
                    st.pending.push(peer);
                }
            }
        }
        for &slot in &self.peer_slots {
            if !requeued_slots.contains(&slot) && slot < st.in_flight.len() {
                st.in_flight[slot] = false;
                st.completed[slot] = Some(Err("decode batch leader aborted".to_string()));
            }
        }
        self.active = false;
        self.coord.cv.notify_all();
    }
}

impl Drop for InFlightBatchGuard<'_> {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        let mut st = self.coord.state.lock().unwrap_or_else(|e| e.into_inner());
        if self.leader_slot < st.in_flight.len() {
            st.in_flight[self.leader_slot] = false;
        }
        for &slot in &self.peer_slots {
            if slot < st.in_flight.len() {
                st.in_flight[slot] = false;
                st.completed[slot] = Some(Err("decode batch leader aborted".to_string()));
            }
        }
        self.active = false;
        self.coord.cv.notify_all();
    }
}

pub(crate) enum DecodeBatchPlan<'a> {
    Execute {
        items: Vec<PendingBatchDecode>,
        batch_priority: RequestPriority,
        guard: InFlightBatchGuard<'a>,
    },
    Completed(Result<(DecodeStepOut, usize), String>),
}

pub struct BatchCoordinator {
    max_slots: usize,
    pub(crate) state: Mutex<BatchState>,
    pub(crate) cv: Condvar,
}

impl Default for BatchCoordinator {
    fn default() -> Self {
        Self::new()
    }
}

impl BatchCoordinator {
    pub fn with_max_slots(max_slots: usize) -> Self {
        let n = max_slots.max(1);
        Self {
            max_slots: n,
            state: Mutex::new(BatchState {
                max_slots: n,
                slot_owners: vec![None; n],
                in_decode: vec![false; n],
                interactive_waiting: 0,
                pending: Vec::with_capacity(n),
                batch_leader: None,
                interactive_batch_deadline: None,
                in_flight: vec![false; n],
                completed: (0..n).map(|_| None).collect(),
                verify_owner: None,
            }),
            cv: Condvar::new(),
        }
    }

    pub fn new() -> Self {
        Self::with_max_slots(2)
    }

    pub fn max_slots(&self) -> usize {
        self.max_slots
    }

    pub fn acquire_verify(&self, slot: usize) -> VerifySessionGuard<'_> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while st.verify_owner.is_some() {
            st = self.cv.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        st.verify_owner = Some(slot);
        VerifySessionGuard { coord: self, slot }
    }

    pub fn acquire_slot(
        &self,
        priority: RequestPriority,
        allow_bg_batch_2: bool,
    ) -> SeqSlotLease<'_> {
        self.acquire_slot_cancellable(priority, allow_bg_batch_2, None)
            .expect("uncancellable acquire_slot must return a lease")
    }

    pub fn acquire_slot_cancellable(
        &self,
        priority: RequestPriority,
        allow_bg_batch_2: bool,
        cancel: Option<&AtomicBool>,
    ) -> Option<SeqSlotLease<'_>> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut waited_as_interactive = false;
        loop {
            if priority == RequestPriority::Interactive {
                if let Some(slot) = st.slot_owners.iter().position(Option::is_none) {
                    if waited_as_interactive {
                        st.interactive_waiting -= 1;
                    }
                    st.slot_owners[slot] = Some(priority);
                    self.cv.notify_all();
                    return Some(SeqSlotLease { coord: self, slot });
                }
                if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                    if waited_as_interactive {
                        st.interactive_waiting -= 1;
                        self.cv.notify_all();
                    }
                    return None;
                }
                if !waited_as_interactive {
                    st.interactive_waiting += 1;
                    waited_as_interactive = true;
                    self.cv.notify_all();
                }
            } else {
                if st.interactive_waiting == 0 {
                    let chosen = if allow_bg_batch_2 && st.max_slots > 1 {
                        (1..st.max_slots)
                            .find(|&s| st.slot_owners[s].is_none())
                            .or_else(|| st.slot_owners[0].is_none().then_some(0))
                    } else {
                        st.slot_owners[0].is_none().then_some(0)
                    };
                    if let Some(slot) = chosen {
                        st.slot_owners[slot] = Some(priority);
                        self.cv.notify_all();
                        return Some(SeqSlotLease { coord: self, slot });
                    }
                }
                if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                    return None;
                }
            }
            st = if cancel.is_some() {
                self.cv
                    .wait_timeout(st, CANCEL_POLL_INTERVAL)
                    .unwrap_or_else(|e| e.into_inner())
                    .0
            } else {
                self.cv.wait(st).unwrap_or_else(|e| e.into_inner())
            };
        }
    }

    pub fn interactive_waiting(&self) -> bool {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.interactive_waiting > 0
    }

    pub fn should_yield_for_interactive(&self, my_slot: usize) -> bool {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.interactive_waiting == 0 {
            return false;
        }
        if st.slot_owners.get(my_slot).copied().flatten() != Some(RequestPriority::Background) {
            return false;
        }
        let free_slots = st.slot_owners.iter().filter(|o| o.is_none()).count();
        free_slots < st.interactive_waiting
    }

    pub fn wait_while_interactive(&self, cancel: Option<&AtomicBool>) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while st.interactive_waiting > 0 {
            if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                break;
            }
            st = if cancel.is_some() {
                self.cv
                    .wait_timeout(st, CANCEL_POLL_INTERVAL)
                    .unwrap_or_else(|e| e.into_inner())
                    .0
            } else {
                self.cv.wait(st).unwrap_or_else(|e| e.into_inner())
            };
        }
    }

    pub fn has_other_interactive_slot(&self, my_slot: usize) -> bool {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.slot_owners
            .iter()
            .enumerate()
            .any(|(i, &o)| i != my_slot && o == Some(RequestPriority::Interactive))
    }

    pub fn any_other_slot_busy(&self, my_slot: usize) -> bool {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.slot_owners
            .iter()
            .enumerate()
            .any(|(i, o)| i != my_slot && o.is_some())
    }

    pub fn other_slot_busy(&self, my_slot: usize) -> bool {
        self.any_other_slot_busy(my_slot)
    }

    pub fn any_other_slot_in_decode(&self, my_slot: usize) -> bool {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.in_decode
            .iter()
            .enumerate()
            .any(|(i, &active)| i != my_slot && active)
    }

    pub fn other_slot_in_decode(&self, my_slot: usize) -> bool {
        self.any_other_slot_in_decode(my_slot)
    }

    pub fn active_slot_count(&self) -> usize {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.slot_owners.iter().filter(|o| o.is_some()).count()
    }

    pub fn slot_busy_flags(&self) -> Vec<bool> {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.slot_owners.iter().map(Option::is_some).collect()
    }

    pub fn snapshot_flags(&self) -> (Vec<Option<RequestPriority>>, Vec<bool>) {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        (st.slot_owners.clone(), st.in_decode.clone())
    }

    pub fn set_in_decode(&self, slot: usize, active: bool) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if slot < st.in_decode.len() {
            st.in_decode[slot] = active;
            self.cv.notify_all();
        }
    }

    pub(crate) fn try_coalesce_decode_batch(
        &self,
        item: PendingBatchDecode,
        max_batch: usize,
        interactive_pair_window: Duration,
        should_yield_bg: impl Fn() -> bool,
        cancel: Option<&AtomicBool>,
    ) -> DecodeBatchPlan<'_> {
        let seq_slot = item.seq_slot;
        let my_priority = item.priority;
        let my_spec_k = item.paired_spec_k;
        let cap = max_batch.min(self.max_slots).max(1);

        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if cap <= 1 {
            st.in_flight[seq_slot] = true;
            st.completed[seq_slot] = None;
            return DecodeBatchPlan::Execute {
                items: vec![item],
                batch_priority: my_priority,
                guard: InFlightBatchGuard::new(self, seq_slot, Vec::new()),
            };
        }

        let other_ready_decoders = (0..st.max_slots)
            .filter(|&s| s != seq_slot && st.in_decode[s] && !st.in_flight[s])
            .count();
        if st.pending.is_empty()
            && my_priority == RequestPriority::Interactive
            && other_ready_decoders == 0
        {
            st.in_flight[seq_slot] = true;
            st.completed[seq_slot] = None;
            return DecodeBatchPlan::Execute {
                items: vec![item],
                batch_priority: my_priority,
                guard: InFlightBatchGuard::new(self, seq_slot, Vec::new()),
            };
        }

        let my_window = if my_priority == RequestPriority::Interactive {
            if my_spec_k > 0 {
                interactive_pair_window.max(Duration::from_millis(20))
            } else {
                interactive_pair_window
            }
        } else {
            BG_BATCH_WINDOW
        };
        let my_deadline = Instant::now() + my_window;

        st.pending.retain(|p| p.seq_slot != seq_slot);
        st.in_flight[seq_slot] = false;
        st.completed[seq_slot] = None;
        st.pending.push(item);
        if my_priority == RequestPriority::Interactive {
            st.interactive_batch_deadline = Some(match st.interactive_batch_deadline {
                Some(old) => old.min(my_deadline),
                None => my_deadline,
            });
        }

        let target = st.batch_target(cap);
        if st.pending.len() >= target {
            let items = st.claim_pending_for_caller(seq_slot, cap);
            let batch_priority = if items
                .iter()
                .any(|p| p.priority == RequestPriority::Interactive)
            {
                RequestPriority::Interactive
            } else {
                RequestPriority::Background
            };
            let peer_slots = items[1..].iter().map(|p| p.seq_slot).collect();
            self.cv.notify_all();
            return DecodeBatchPlan::Execute {
                items,
                batch_priority,
                guard: InFlightBatchGuard::new(self, seq_slot, peer_slots),
            };
        }

        self.cv.notify_all();

        loop {
            if let Some(res) = st.completed[seq_slot].take() {
                self.cv.notify_all();
                return DecodeBatchPlan::Completed(res);
            }
            if st.in_flight[seq_slot] {
                st = self.cv.wait(st).unwrap_or_else(|e| e.into_inner());
                continue;
            }
            let my_pos = st.pending.iter().position(|p| p.seq_slot == seq_slot);
            let Some(pos) = my_pos else {
                st = self.cv.wait(st).unwrap_or_else(|e| e.into_inner());
                continue;
            };

            let cancelled = cancel.is_some_and(|c| c.load(Ordering::Acquire));
            let bg_yield = my_priority == RequestPriority::Background
                && !st
                    .pending
                    .iter()
                    .any(|p| p.priority == RequestPriority::Interactive)
                && (st.interactive_waiting > 0 || should_yield_bg());
            if cancelled || bg_yield {
                let mine = st.pending.remove(pos);
                if st.batch_leader == Some(seq_slot) {
                    st.batch_leader = None;
                }
                st.refresh_interactive_deadline();
                st.in_flight[seq_slot] = true;
                st.completed[seq_slot] = None;
                self.cv.notify_all();
                return DecodeBatchPlan::Execute {
                    items: vec![mine],
                    batch_priority: my_priority,
                    guard: InFlightBatchGuard::new(self, seq_slot, Vec::new()),
                };
            }

            if st.batch_leader.is_none() {
                st.batch_leader = Some(seq_slot);
            }

            if st.batch_leader == Some(seq_slot) {
                let target = st.batch_target(cap);
                let eff_deadline = match st.interactive_batch_deadline {
                    Some(id) => my_deadline.min(id),
                    None => my_deadline,
                };
                let now = Instant::now();
                if st.pending.len() >= target || now >= eff_deadline {
                    let items = st.claim_pending_for_caller(seq_slot, cap);
                    let batch_priority = if items
                        .iter()
                        .any(|p| p.priority == RequestPriority::Interactive)
                    {
                        RequestPriority::Interactive
                    } else {
                        RequestPriority::Background
                    };
                    let peer_slots = items[1..].iter().map(|p| p.seq_slot).collect();
                    self.cv.notify_all();
                    return DecodeBatchPlan::Execute {
                        items,
                        batch_priority,
                        guard: InFlightBatchGuard::new(self, seq_slot, peer_slots),
                    };
                }
                let mut wait_dur = eff_deadline.saturating_duration_since(now);
                if cancel.is_some() || my_priority == RequestPriority::Background {
                    wait_dur = wait_dur.min(CANCEL_POLL_INTERVAL);
                }
                st = self
                    .cv
                    .wait_timeout(st, wait_dur)
                    .unwrap_or_else(|e| e.into_inner())
                    .0;
            } else if cancel.is_some() || my_priority == RequestPriority::Background {
                st = self
                    .cv
                    .wait_timeout(st, CANCEL_POLL_INTERVAL)
                    .unwrap_or_else(|e| e.into_inner())
                    .0;
            } else {
                st = self.cv.wait(st).unwrap_or_else(|e| e.into_inner());
            }
        }
    }
    #[cfg(test)]
    fn drain_pending_batch(
        &self,
        max_batch: usize,
    ) -> Option<(Vec<PendingBatchDecode>, InFlightBatchGuard<'_>)> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let first_slot = st.pending.first()?.seq_slot;
        let items = st.claim_pending_for_caller(first_slot, max_batch);
        if items.is_empty() {
            return None;
        }
        let leader_slot = items[0].seq_slot;
        let peer_slots = items[1..].iter().map(|p| p.seq_slot).collect();
        self.cv.notify_all();
        Some((
            items,
            InFlightBatchGuard::new(self, leader_slot, peer_slots),
        ))
    }
}

pub struct SeqSlotLease<'a> {
    coord: &'a BatchCoordinator,
    pub slot: usize,
}

impl Drop for SeqSlotLease<'_> {
    fn drop(&mut self) {
        let mut st = self.coord.state.lock().unwrap_or_else(|e| e.into_inner());
        if self.slot < st.slot_owners.len() {
            st.slot_owners[self.slot] = None;
            st.in_decode[self.slot] = false;
            st.in_flight[self.slot] = false;
            st.completed[self.slot] = None;
        }
        st.pending.retain(|p| p.seq_slot != self.slot);
        if st.batch_leader == Some(self.slot) {
            st.batch_leader = None;
        }
        st.refresh_interactive_deadline();
        if st.verify_owner == Some(self.slot) {
            st.verify_owner = None;
        }
        self.coord.cv.notify_all();
    }
}

pub struct VerifySessionGuard<'a> {
    coord: &'a BatchCoordinator,
    slot: usize,
}

impl Drop for VerifySessionGuard<'_> {
    fn drop(&mut self) {
        let mut st = self.coord.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.verify_owner == Some(self.slot) {
            st.verify_owner = None;
            self.coord.cv.notify_all();
        }
    }
}

pub(crate) struct DecodePhaseGuard<'a> {
    coord: &'a BatchCoordinator,
    slot: Option<usize>,
}

impl<'a> DecodePhaseGuard<'a> {
    pub(crate) fn enter(coord: &'a BatchCoordinator, slot: usize) -> Self {
        coord.set_in_decode(slot, true);
        Self {
            coord,
            slot: Some(slot),
        }
    }

    pub(crate) fn disarm(&mut self) {
        self.slot = None;
    }

    pub(crate) fn ensure_active(&mut self, new_slot: usize) {
        let mut st = self.coord.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut changed = false;
        if let Some(old_slot) = self.slot
            && old_slot != new_slot
            && st.in_decode[old_slot]
        {
            st.in_decode[old_slot] = false;
            changed = true;
        }
        self.slot = Some(new_slot);
        if !st.in_decode[new_slot] {
            st.in_decode[new_slot] = true;
            changed = true;
        }
        if changed {
            self.coord.cv.notify_all();
        }
    }
}

impl Drop for DecodePhaseGuard<'_> {
    fn drop(&mut self) {
        if let Some(slot) = self.slot {
            self.coord.set_in_decode(slot, false);
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct SeqSlotTracker {
    pub tokens: Vec<u32>,
    pub abl4_hash: [u8; 32],
    pub adapter_hash: [u8; 32],
    pub image_hashes: Vec<(usize, usize, [u8; 32])>,
    pub ckpt_positions: Vec<usize>,
}

impl SeqSlotTracker {
    pub fn reset_with_hashes(&mut self, abl4_hash: [u8; 32], adapter_hash: [u8; 32]) {
        self.tokens.clear();
        self.abl4_hash = abl4_hash;
        self.adapter_hash = adapter_hash;
        self.image_hashes.clear();
        self.ckpt_positions.clear();
    }

    pub fn record_ckpt_pos(&mut self, pos: usize) {
        if pos == 0 {
            return;
        }
        self.ckpt_positions.retain(|&p| p != pos);
        self.ckpt_positions.push(pos);
        if self.ckpt_positions.len() > 16 {
            let excess = self.ckpt_positions.len() - 16;
            self.ckpt_positions.drain(..excess);
        }
    }

    pub fn truncate(&mut self, target_len: usize) {
        if self.tokens.len() > target_len {
            self.tokens.truncate(target_len);
        }
        self.image_hashes.retain(|&(s, _, _)| s < target_len);
        self.ckpt_positions.retain(|&p| p <= target_len);
    }

    pub fn candidate_rewind_positions(
        &self,
        lcp: usize,
        page_tokens: usize,
        req_imgs: &[(usize, usize, [u8; 32])],
    ) -> Vec<usize> {
        let mut out = Vec::new();
        let mut push_valid = |p: usize| {
            if p > 0
                && p <= lcp
                && !out.contains(&p)
                && !req_imgs.iter().any(|&(s, e, _)| s < p && p < e)
                && image_hashes_match_prefix(&self.image_hashes, req_imgs, p)
            {
                out.push(p);
            }
        };
        push_valid(lcp);
        for &cp in self.ckpt_positions.iter().rev() {
            push_valid(cp);
        }
        if page_tokens > 0 && lcp >= page_tokens {
            let max_pages = lcp / page_tokens;
            for k in (1..=max_pages).rev() {
                push_valid(k * page_tokens);
            }
        }
        out.sort_unstable_by(|a, b| b.cmp(a));
        out
    }
}

pub fn sample_logits_checked(
    logits: &mut [f32],
    history: &[u32],
    params: &SamplingParams,
    step: u64,
) -> Result<(u32, f32), EngineError> {
    if params.has_penalties() {
        apply_token_penalties(logits, history, params);
    }
    if let Some(pair) = sample_next_token_checked(logits, params, step) {
        Ok(pair)
    } else if let Some(eos) = params.eos_fallback_token {
        Ok((eos, 1.0))
    } else {
        Err(EngineError::Invalid(
            "all candidate logits are masked or non-finite".to_string(),
        ))
    }
}

pub fn sample_logits_constrained(
    logits: &mut [f32],
    history: &[u32],
    constraint: TokenConstraint<'_>,
    params: &SamplingParams,
    step: u64,
) -> Result<(u32, f32), EngineError> {
    if params.has_penalties() && !matches!(constraint, TokenConstraint::ForceToken(_)) {
        apply_token_penalties(logits, history, params);
    }
    if let Some(pair) = sample_next_token_constrained(logits, constraint, params, step) {
        Ok(pair)
    } else if let Some(eos) = params.eos_fallback_token {
        Ok((eos, 1.0))
    } else {
        Err(EngineError::Invalid(
            "all candidate logits are masked or non-finite".to_string(),
        ))
    }
}

pub fn observe_loop_breaker_step(
    loop_breaker: &mut ConservativeLoopBreaker,
    token: u32,
    p_max: f32,
    active_sampling: &mut SamplingParams,
    event_counter: &mut u64,
    stats: &mut crate::engine::LoopBreakerStats,
) -> LoopAction {
    let action = loop_breaker.observe_generated(token, p_max, false);
    if action != LoopAction::None {
        *event_counter = event_counter.saturating_add(1);
        stats.record(action);
        if let LoopAction::NudgeBanToken(ban) = action {
            active_sampling.banned_tokens.push(ban);
        }
    }
    action
}

pub fn is_cancelled(cancel: Option<&Arc<AtomicBool>>) -> bool {
    cancel.is_some_and(|c| c.load(Ordering::Acquire))
}

pub fn cancel_atomic_ref(cancel: Option<&Arc<AtomicBool>>) -> Option<&AtomicBool> {
    cancel.map(Arc::as_ref)
}

pub fn longest_common_token_prefix(a: &[u32], b: &[u32], max_len: usize) -> usize {
    a.iter()
        .zip(b.iter())
        .take(max_len)
        .take_while(|(x, y)| x == y)
        .count()
}

pub fn clamp_prefix_outside_images(
    mut prefix_len: usize,
    req_imgs: &[(usize, usize, [u8; 32])],
) -> usize {
    for &(start, end, _) in req_imgs {
        if start < prefix_len && prefix_len < end {
            prefix_len = start;
            break;
        }
    }
    prefix_len
}

pub fn extend_chunk_past_images(mut end: usize, req_imgs: &[(usize, usize, [u8; 32])]) -> usize {
    for &(start, span_end, _) in req_imgs {
        if start < end && end < span_end {
            end = span_end;
            break;
        }
    }
    end
}

pub fn image_hashes_match_prefix(
    tracker_imgs: &[(usize, usize, [u8; 32])],
    req_imgs: &[(usize, usize, [u8; 32])],
    prefix_len: usize,
) -> bool {
    let mut t_it = tracker_imgs.iter().filter(|&&(s, _, _)| s < prefix_len);
    let mut r_it = req_imgs.iter().filter(|&&(s, _, _)| s < prefix_len);
    loop {
        match (t_it.next(), r_it.next()) {
            (None, None) => return true,
            (Some(&(ts, te, th)), Some(&(rs, re, rh))) => {
                if ts != rs || te != re || th != rh || te > prefix_len {
                    return false;
                }
            }
            _ => return false,
        }
    }
}

pub fn image_hashes_match_live_prefix(
    tracker_imgs: &[(usize, usize, [u8; 32])],
    req_imgs: &[(usize, usize, [u8; 32])],
    prefix_len: usize,
) -> bool {
    let mut t_it = tracker_imgs.iter().filter(|&&(s, _, _)| s < prefix_len);
    let mut r_it = req_imgs.iter().filter(|&&(s, _, _)| s < prefix_len);
    loop {
        match (t_it.next(), r_it.next()) {
            (None, None) => return true,
            (Some(&(ts, te, th)), Some(&(rs, re, rh))) => {
                if ts != rs || te != re || th != rh {
                    return false;
                }
            }
            _ => return false,
        }
    }
}

pub fn mix_image_hashes_into_adapter(
    adapter_hash: &[u8; 32],
    image_hashes: &[(usize, usize, [u8; 32])],
    prefix_len: usize,
) -> [u8; 32] {
    let mut active = false;
    let mut buf = Vec::new();
    for &(start, end, h) in image_hashes {
        if start < prefix_len {
            if !active {
                buf.extend_from_slice(adapter_hash);
                active = true;
            }
            buf.extend_from_slice(&(start as u64).to_le_bytes());
            buf.extend_from_slice(&(end as u64).to_le_bytes());
            buf.extend_from_slice(&h);
        }
    }
    if active {
        caldera_models::mistral5::VisionMediaCache::hash_bytes(&buf)
    } else {
        *adapter_hash
    }
}

pub fn mtp_k0_sync_target(has_mtp: bool, mtp_before: usize) -> Option<usize> {
    if has_mtp && mtp_before > 0 {
        Some(mtp_before + 1)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;
    use std::thread;

    #[test]
    fn four_slot_concurrent_interactive_and_background_coalescing() {
        let coord = Arc::new(BatchCoordinator::with_max_slots(4));
        let barrier = Arc::new(Barrier::new(4));
        let max_batch_seen = Arc::new(AtomicUsize::new(1));
        let total_batches = Arc::new(AtomicUsize::new(0));
        let total_steps_done = Arc::new(AtomicUsize::new(0));

        let mut handles = Vec::new();
        for tid in 0..4usize {
            let c = Arc::clone(&coord);
            let b = Arc::clone(&barrier);
            let mb = Arc::clone(&max_batch_seen);
            let tb = Arc::clone(&total_batches);
            let td = Arc::clone(&total_steps_done);
            handles.push(thread::spawn(move || {
                let prio = if tid < 2 {
                    RequestPriority::Interactive
                } else {
                    RequestPriority::Background
                };
                let lease = c.acquire_slot(prio, true);
                let slot = lease.slot;
                let _dp = DecodePhaseGuard::enter(&c, slot);
                b.wait();
                for step in 0..24u32 {
                    let tok = (tid as u32) * 100 + step;
                    let plan = c.try_coalesce_decode_batch(
                        PendingBatchDecode {
                            seq_slot: slot,
                            token: tok,
                            priority: prio,
                            want_greedy: true,
                            sample_spec: None,
                            paired_spec_k: 0,
                            persistent_banned: Vec::new(),
                        },
                        4,
                        Duration::from_millis(20),
                        || false,
                        None,
                    );
                    let (out_tok, bs) = match plan {
                        DecodeBatchPlan::Execute { items, guard, .. } => {
                            let bs = items.len();
                            mb.fetch_max(bs, Ordering::AcqRel);
                            tb.fetch_add(1, Ordering::AcqRel);
                            thread::sleep(Duration::from_millis(1));
                            let my_out = items[0].token + 10_000;
                            let peer_outs: Vec<(usize, DecodeStepOut)> = items[1..]
                                .iter()
                                .map(|p| (p.seq_slot, DecodeStepOut::Greedy(p.token + 10_000, 1.0)))
                                .collect();
                            guard.finish_ok(peer_outs, bs);
                            (my_out, bs)
                        }
                        DecodeBatchPlan::Completed(res) => match res.unwrap() {
                            (DecodeStepOut::Greedy(t, _), bs) => (t, bs),
                            _ => panic!("unexpected decode output variant"),
                        },
                    };
                    assert_eq!(out_tok, tok + 10_000);
                    mb.fetch_max(bs, Ordering::AcqRel);
                    td.fetch_add(1, Ordering::AcqRel);
                }
            }));
        }

        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(total_steps_done.load(Ordering::Acquire), 96);
        assert!(
            max_batch_seen.load(Ordering::Acquire) >= 3,
            "expected multi-slot coalesced batch >= 3, got {}",
            max_batch_seen.load(Ordering::Acquire)
        );
        assert!(
            total_batches.load(Ordering::Acquire) < 60,
            "expected coalesced execution far below 96 solo steps, got {}",
            total_batches.load(Ordering::Acquire)
        );
        assert_eq!(coord.active_slot_count(), 0);
    }

    #[test]
    fn four_slot_preemption_cancellation_and_requeue_no_deadlock() {
        let coord = Arc::new(BatchCoordinator::with_max_slots(4));

        let l0 = coord.acquire_slot(RequestPriority::Background, true);
        let l1 = coord.acquire_slot(RequestPriority::Background, true);
        let l2 = coord.acquire_slot(RequestPriority::Background, true);
        assert_eq!(l0.slot, 1);
        assert_eq!(l1.slot, 2);
        assert_eq!(l2.slot, 3);
        assert_eq!(coord.active_slot_count(), 3);

        let l_int = coord.acquire_slot(RequestPriority::Interactive, true);
        assert_eq!(l_int.slot, 0);
        assert!(!coord.interactive_waiting());
        assert!(!coord.should_yield_for_interactive(1));
        assert_eq!(coord.active_slot_count(), 4);

        let cancel_waiter = Arc::new(AtomicBool::new(false));
        let c_w = Arc::clone(&coord);
        let cw_flag = Arc::clone(&cancel_waiter);
        let cancelled_handle = thread::spawn(move || {
            c_w.acquire_slot_cancellable(RequestPriority::Interactive, true, Some(&cw_flag))
                .is_some()
        });
        while !coord.interactive_waiting() {
            thread::yield_now();
        }
        assert!(coord.should_yield_for_interactive(1));
        assert!(!coord.should_yield_for_interactive(0));
        cancel_waiter.store(true, Ordering::Release);
        assert!(!cancelled_handle.join().unwrap());
        assert!(!coord.interactive_waiting());

        let c_preempt = Arc::clone(&coord);
        let int_acquired = Arc::new(AtomicBool::new(false));
        let ia_c = Arc::clone(&int_acquired);
        let int_handle = thread::spawn(move || {
            let lease = c_preempt.acquire_slot(RequestPriority::Interactive, true);
            ia_c.store(true, Ordering::Release);
            let slot = lease.slot;
            drop(lease);
            slot
        });
        while !coord.interactive_waiting() {
            thread::yield_now();
        }
        assert!(coord.should_yield_for_interactive(3));
        drop(l2);
        assert!(!coord.should_yield_for_interactive(2));
        let got_slot = int_handle.join().unwrap();
        assert_eq!(got_slot, 3);
        assert!(int_acquired.load(Ordering::Acquire));

        let c_req = Arc::clone(&coord);
        let p_slot = l1.slot;
        coord.set_in_decode(l0.slot, true);
        coord.set_in_decode(p_slot, true);
        let requeue_thread = thread::spawn(move || {
            let plan = c_req.try_coalesce_decode_batch(
                PendingBatchDecode {
                    seq_slot: p_slot,
                    token: 777,
                    priority: RequestPriority::Background,
                    want_greedy: true,
                    sample_spec: None,
                    paired_spec_k: 0,
                    persistent_banned: Vec::new(),
                },
                4,
                Duration::from_millis(20),
                || false,
                None,
            );
            match plan {
                DecodeBatchPlan::Execute { items, guard, .. } => {
                    let tok = items[0].token;
                    guard.finish_ok(Vec::new(), items.len());
                    tok
                }
                DecodeBatchPlan::Completed(res) => match res.unwrap() {
                    (DecodeStepOut::Greedy(t, _), _) => t,
                    _ => panic!("unexpected variant"),
                },
            }
        });

        let mut coalesced = None;
        for _ in 0..200 {
            if let Some(pair) = coord.drain_pending_batch(4) {
                coalesced = Some(pair);
                break;
            }
            thread::sleep(Duration::from_millis(1));
        }
        let (items, guard) = coalesced.expect("expected pending peer to coalesce");
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].seq_slot, p_slot);
        guard.requeue_peers(items);

        assert_eq!(requeue_thread.join().unwrap(), 777);

        drop(l_int);
        drop(l1);
        drop(l0);
        assert_eq!(coord.active_slot_count(), 0);
    }

    #[test]
    fn solo_background_executes_immediately_without_batch_window_wait() {
        let coord = BatchCoordinator::with_max_slots(4);
        let lease = coord.acquire_slot(RequestPriority::Background, true);
        let _dp = DecodePhaseGuard::enter(&coord, lease.slot);

        let t0 = Instant::now();
        let plan = coord.try_coalesce_decode_batch(
            PendingBatchDecode {
                seq_slot: lease.slot,
                token: 42,
                priority: RequestPriority::Background,
                want_greedy: true,
                sample_spec: None,
                paired_spec_k: 0,
                persistent_banned: Vec::new(),
            },
            4,
            INTERACTIVE_PAIR_WINDOW,
            || false,
            None,
        );
        let elapsed = t0.elapsed();
        assert!(
            elapsed < Duration::from_millis(20),
            "solo background request must not sleep for BG_BATCH_WINDOW: elapsed={elapsed:?}"
        );
        match plan {
            DecodeBatchPlan::Execute { items, guard, .. } => {
                assert_eq!(items.len(), 1);
                guard.finish_ok(Vec::new(), 1);
            }
            DecodeBatchPlan::Completed(_) => panic!("solo background must execute directly"),
        }
    }

    #[test]
    fn draft_chance_calib_regimes_low_medium_and_high_acceptance() {
        let ver_ms = [0.0, 8.10, 9.48, 11.40, 13.80, 17.50];
        let draft_step_ms = 0.85;

        let mut low = DraftChanceCalib::default();
        for i in 0..60 {
            let accepted = usize::from(i % 20 < 9);
            low.observe(&[0.48], 2, accepted);
        }
        assert!(
            low.next_rate() < 0.52,
            "low regime next_rate={}",
            low.next_rate()
        );
        assert!(!low.should_prefuse_two(4, &ver_ms, draft_step_ms, 0.14));
        assert!(!low.should_extend(&[(10, 0.55)], 4, &ver_ms, draft_step_ms, 0.14));
        assert!(!low.should_extend(&[(10, 0.85), (11, 0.70)], 4, &ver_ms, draft_step_ms, 0.14));

        let mut med = DraftChanceCalib::default();
        for i in 0..60 {
            let accepted = usize::from(i % 5 < 3);
            med.observe(&[0.62], 2, accepted);
        }
        assert!(
            med.next_rate() > 0.54 && med.next_rate() < 0.68,
            "medium regime next_rate={}",
            med.next_rate()
        );
        assert!(!med.should_prefuse_two(4, &ver_ms, draft_step_ms, 0.155));
        assert!(!med.should_extend(&[(10, 0.62)], 4, &ver_ms, draft_step_ms, 0.155));
        assert!(!med.should_extend(&[(10, 0.90), (11, 0.75)], 4, &ver_ms, draft_step_ms, 0.155));

        let mut high = DraftChanceCalib::default();
        for i in 0..60 {
            let acc = if i % 12 == 0 { 0 } else { 3 };
            high.observe(&[0.94, 0.93, 0.92], 4, acc);
        }
        assert!(
            high.next_rate() > 0.88,
            "high regime next_rate={}",
            high.next_rate()
        );
        assert!(high.should_prefuse_two(4, &ver_ms, draft_step_ms, 0.19));
        assert!(high.should_extend(&[(10, 0.94)], 4, &ver_ms, draft_step_ms, 0.19));
        assert!(high.should_extend(&[(10, 0.94), (11, 0.93)], 4, &ver_ms, draft_step_ms, 0.19));

        let mut adversarial = DraftChanceCalib::default();
        for _ in 0..3 {
            adversarial.observe(&[0.50], 2, 0);
        }
        assert_eq!(
            adversarial.prefuse_depth_with_floor(4, &ver_ms, draft_step_ms, 0.15, 0),
            1
        );
        adversarial.observe(&[0.50], 2, 0);
        assert_eq!(
            adversarial.prefuse_depth_with_floor(4, &ver_ms, draft_step_ms, 0.15, 0),
            0
        );
        assert_eq!(
            adversarial.prefuse_depth_with_floor(4, &ver_ms, draft_step_ms, 0.15, 1),
            1
        );
        assert_eq!(
            adversarial.prefuse_depth(4, &ver_ms, draft_step_ms, 0.15),
            1
        );
    }

    #[test]
    fn sample_logits_constrained_penalties_forced_and_fallback() {
        let mut logits = vec![2.0f32, 1.9, 0.1, -1.0];
        let params = SamplingParams {
            repetition_penalty: 2.0,
            ..SamplingParams::greedy()
        };
        let bits = [0b0011u32];
        let (tok, _) = sample_logits_constrained(
            &mut logits,
            &[0],
            TokenConstraint::AllowedBitset {
                bits: &bits,
                banned: &[],
            },
            &params,
            0,
        )
        .unwrap();
        assert_eq!(tok, 1);

        let mut finite_forced = vec![0.25f32; 4];
        assert_eq!(
            sample_logits_constrained(
                &mut finite_forced,
                &[2],
                TokenConstraint::ForceToken(2),
                &params,
                0,
            )
            .unwrap(),
            (2, 1.0)
        );
        let mut non_finite_forced = vec![f32::NEG_INFINITY; 4];
        assert!(
            sample_logits_constrained(
                &mut non_finite_forced,
                &[2],
                TokenConstraint::ForceToken(2),
                &params,
                0,
            )
            .is_err()
        );
        let mut banned_params = SamplingParams::greedy();
        banned_params.banned_tokens = vec![2];
        banned_params.eos_fallback_token = Some(3);
        assert_eq!(
            sample_logits_constrained(
                &mut finite_forced,
                &[],
                TokenConstraint::ForceToken(2),
                &banned_params,
                0,
            )
            .unwrap(),
            (3, 1.0)
        );
        let mut empty_mask = vec![1.0f32; 4];
        assert!(
            sample_logits_constrained(
                &mut empty_mask,
                &[],
                TokenConstraint::AllowedBitset {
                    bits: &[0u32],
                    banned: &[],
                },
                &SamplingParams::greedy(),
                0,
            )
            .is_err()
        );
    }

    #[test]
    fn priority_gate_prefill_first_serializes_pauses_decode_and_cancels() {
        let gate = Arc::new(PriorityGate::new());
        assert!(!gate.prefill_active_for(RequestPriority::Interactive));
        assert!(!gate.prefill_active_for(RequestPriority::Background));

        let turn1 = match gate.acquire_prefill_turn(RequestPriority::Interactive, None, || false) {
            PrefillTurnOutcome::Acquired(g) => g,
            _ => panic!("first prefill must acquire immediately"),
        };
        assert!(gate.prefill_active_for(RequestPriority::Interactive));
        assert!(gate.prefill_active_for(RequestPriority::Background));

        let cancel_waiter = Arc::new(AtomicBool::new(false));
        let gate_c = Arc::clone(&gate);
        let cancel_c = Arc::clone(&cancel_waiter);
        let waiter_cancelled = thread::spawn(move || {
            matches!(
                gate_c.acquire_prefill_turn(RequestPriority::Interactive, Some(&cancel_c), || {
                    false
                }),
                PrefillTurnOutcome::Cancelled
            )
        });
        thread::sleep(Duration::from_millis(15));
        assert!(gate.should_yield_prefill(RequestPriority::Background));
        cancel_waiter.store(true, Ordering::Release);
        assert!(waiter_cancelled.join().unwrap());
        assert!(!gate.should_yield_prefill(RequestPriority::Background));

        let gate_d = Arc::clone(&gate);
        let decode_resumed = Arc::new(AtomicBool::new(false));
        let decode_resumed_c = Arc::clone(&decode_resumed);
        let decoder = thread::spawn(move || {
            gate_d.wait_while_prefill_active(RequestPriority::Interactive, None, || false);
            decode_resumed_c.store(true, Ordering::Release);
        });

        let gate_p2 = Arc::clone(&gate);
        let p2_acquired = Arc::new(AtomicBool::new(false));
        let p2_acquired_c = Arc::clone(&p2_acquired);
        let prefill2 = thread::spawn(move || {
            let _g =
                match gate_p2.acquire_prefill_turn(RequestPriority::Interactive, None, || false) {
                    PrefillTurnOutcome::Acquired(g) => g,
                    _ => panic!("second prefill must acquire after first drops"),
                };
            p2_acquired_c.store(true, Ordering::Release);
            thread::sleep(Duration::from_millis(25));
        });

        thread::sleep(Duration::from_millis(15));
        assert!(!decode_resumed.load(Ordering::Acquire));
        assert!(!p2_acquired.load(Ordering::Acquire));

        drop(turn1);
        prefill2.join().unwrap();
        decoder.join().unwrap();
        assert!(p2_acquired.load(Ordering::Acquire));
        assert!(decode_resumed.load(Ordering::Acquire));
        assert!(!gate.prefill_active_for(RequestPriority::Interactive));
        assert!(!gate.prefill_active_for(RequestPriority::Background));

        let turn_bg = match gate.acquire_prefill_turn(RequestPriority::Background, None, || false) {
            PrefillTurnOutcome::Acquired(g) => g,
            _ => panic!("bg prefill acquires when idle"),
        };
        assert!(!gate.prefill_active_for(RequestPriority::Interactive));
        assert!(gate.prefill_active_for(RequestPriority::Background));
        let bg_yielded = gate.acquire_prefill_turn(RequestPriority::Background, None, || true);
        assert!(matches!(
            bg_yielded,
            PrefillTurnOutcome::YieldForInteractive
        ));
        drop(turn_bg);
        assert!(!gate.prefill_active_for(RequestPriority::Background));

        let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = gate.acquire_prefill_turn(RequestPriority::Background, None, || {
                panic!("simulated yield predicate panic");
            });
        }));
        assert!(panic_res.is_err());
        assert!(!gate.prefill_active_for(RequestPriority::Background));
    }

    #[test]
    fn priority_gate_sjf_preempts_long_prefill_for_short_waiter() {
        let gate = Arc::new(PriorityGate::new());
        let turn_long = match gate.acquire_prefill_turn_with_tokens(
            RequestPriority::Interactive,
            32_768,
            None,
            || false,
        ) {
            PrefillTurnOutcome::Acquired(g) => g,
            _ => panic!("long prefill must acquire first"),
        };
        assert!(!gate.has_shorter_prefill_waiter(RequestPriority::Interactive, 24_576));
        assert!(!gate.has_other_prefill_pending());

        let order = Arc::new(Mutex::new(Vec::<&'static str>::new()));

        let g_med = Arc::clone(&gate);
        let ord_med = Arc::clone(&order);
        let t_med = thread::spawn(move || {
            let _g = match g_med.acquire_prefill_turn_with_tokens(
                RequestPriority::Interactive,
                8_192,
                None,
                || false,
            ) {
                PrefillTurnOutcome::Acquired(g) => g,
                _ => panic!("med waiter must acquire"),
            };
            ord_med.lock().unwrap().push("med");
        });

        let g_short = Arc::clone(&gate);
        let ord_short = Arc::clone(&order);
        let t_short = thread::spawn(move || {
            let _g = match g_short.acquire_prefill_turn_with_tokens(
                RequestPriority::Interactive,
                512,
                None,
                || false,
            ) {
                PrefillTurnOutcome::Acquired(g) => g,
                _ => panic!("short waiter must acquire"),
            };
            ord_short.lock().unwrap().push("short");
        });

        thread::sleep(Duration::from_millis(20));
        assert!(gate.has_other_prefill_pending());
        assert!(gate.has_shorter_prefill_waiter(RequestPriority::Interactive, 24_576));
        assert!(!gate.has_shorter_prefill_waiter(RequestPriority::Interactive, 512));

        drop(turn_long);
        t_short.join().unwrap();
        t_med.join().unwrap();
        assert_eq!(*order.lock().unwrap(), vec!["short", "med"]);
        assert!(!gate.has_any_prefill_pending());
    }

    #[test]
    fn priority_gate_decode_window_wakes_decoder_and_exits_early() {
        let gate = Arc::new(PriorityGate::new());
        let turn = match gate.acquire_prefill_turn_with_tokens(
            RequestPriority::Interactive,
            16_384,
            None,
            || false,
        ) {
            PrefillTurnOutcome::Acquired(g) => g,
            _ => panic!("prefill must acquire"),
        };
        assert!(gate.prefill_active_for(RequestPriority::Interactive));

        let decoding = Arc::new(AtomicBool::new(true));
        let steps_done = Arc::new(AtomicUsize::new(0));
        let g_dec = Arc::clone(&gate);
        let dec_flag = Arc::clone(&decoding);
        let dec_steps = Arc::clone(&steps_done);
        let dec_thread = thread::spawn(move || {
            g_dec.wait_while_prefill_active(RequestPriority::Interactive, None, || false);
            dec_steps.fetch_add(1, Ordering::AcqRel);
            dec_flag.store(false, Ordering::Release);
        });

        thread::sleep(Duration::from_millis(15));
        assert_eq!(steps_done.load(Ordering::Acquire), 0);

        let t0 = Instant::now();
        turn.run_decode_window(Duration::from_millis(500), None, || {
            decoding.load(Ordering::Acquire)
        });
        let elapsed = t0.elapsed();
        dec_thread.join().unwrap();

        assert_eq!(steps_done.load(Ordering::Acquire), 1);
        assert!(
            elapsed < Duration::from_millis(250),
            "decode window must exit early once decoder finishes, took {elapsed:?}"
        );
        assert!(gate.prefill_active_for(RequestPriority::Interactive));
        drop(turn);
        assert!(!gate.prefill_active_for(RequestPriority::Interactive));
    }

    #[test]
    fn priority_gate_incoming_short_prefill_blocks_long_reacquire() {
        let gate = Arc::new(PriorityGate::new());
        let turn_long = match gate.acquire_prefill_turn_with_tokens(
            RequestPriority::Interactive,
            24_576,
            None,
            || false,
        ) {
            PrefillTurnOutcome::Acquired(g) => g,
            _ => panic!("long prefill must acquire initially"),
        };

        let incoming = gate.register_incoming_short_prefill(128);
        assert!(gate.has_shorter_prefill_waiter(RequestPriority::Interactive, 16_384));
        assert!(gate.has_other_prefill_pending());

        drop(turn_long);

        let order = Arc::new(Mutex::new(Vec::<&'static str>::new()));
        let g_long = Arc::clone(&gate);
        let ord_long = Arc::clone(&order);
        let t_long = thread::spawn(move || {
            let _g = match g_long.acquire_prefill_turn_with_tokens(
                RequestPriority::Interactive,
                16_384,
                None,
                || false,
            ) {
                PrefillTurnOutcome::Acquired(g) => g,
                _ => panic!("long prefill must reacquire after short finishes"),
            };
            ord_long.lock().unwrap().push("long");
        });

        thread::sleep(Duration::from_millis(20));
        assert!(order.lock().unwrap().is_empty());

        let turn_short = match gate.acquire_prefill_turn_with_tokens(
            RequestPriority::Interactive,
            128,
            None,
            || false,
        ) {
            PrefillTurnOutcome::Acquired(g) => g,
            _ => panic!("short prefill must preempt waiting long prefill"),
        };
        drop(incoming);
        order.lock().unwrap().push("short");
        drop(turn_short);

        t_long.join().unwrap();
        assert_eq!(*order.lock().unwrap(), vec!["short", "long"]);
        assert!(!gate.has_any_prefill_pending());
    }
}
