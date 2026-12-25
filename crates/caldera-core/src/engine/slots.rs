use crate::sampler::{SamplingParams, apply_token_penalties, sample_next_token_checked};
use crate::{EngineError, RequestPriority};
use caldera_codec::{ConservativeLoopBreaker, LoopAction};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

pub const BG_BATCH_WINDOW: Duration = Duration::from_millis(55);
pub const INTERACTIVE_PAIR_WINDOW: Duration = Duration::from_millis(4);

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
    const TOPS: [f64; 9] = [0.20, 0.35, 0.50, 0.65, 0.80, 0.90, 0.95, 0.98, 1.00];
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

    fn best_rate(&self) -> f64 {
        let mut hi = 0.0f64;
        for b in 0..9 {
            let r = (self.c_ok[b] + Self::PRIOR_N * Self::TOPS[b]) / (self.c_n[b] + Self::PRIOR_N);
            if r > hi {
                hi = r;
            }
        }
        hi.clamp(0.5, 0.96)
    }

    fn next_rate(&self) -> f64 {
        let mean = (self.mean_ok + 2.0) / (self.mean_n + 4.0);
        let best = self.best_rate();
        (0.25 * mean + 0.75 * best).clamp(0.50, 0.96)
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

pub struct PriorityGate {
    busy: Mutex<bool>,
    cv: Condvar,
    pub(crate) interactive_waiting: AtomicUsize,
    pub(crate) active_requests: AtomicUsize,
}

impl Default for PriorityGate {
    fn default() -> Self {
        Self::new()
    }
}

impl PriorityGate {
    pub fn new() -> Self {
        Self {
            busy: Mutex::new(false),
            cv: Condvar::new(),
            interactive_waiting: AtomicUsize::new(0),
            active_requests: AtomicUsize::new(0),
        }
    }

    pub fn acquire(&self, priority: RequestPriority) -> PriorityLease<'_> {
        if priority == RequestPriority::Interactive {
            self.interactive_waiting.fetch_add(1, Ordering::AcqRel);
        }
        let mut busy = self.busy.lock().unwrap_or_else(|e| e.into_inner());
        while *busy
            || (priority == RequestPriority::Background
                && self.interactive_waiting.load(Ordering::Acquire) > 0)
        {
            busy = self.cv.wait(busy).unwrap_or_else(|e| e.into_inner());
        }
        *busy = true;
        if priority == RequestPriority::Interactive {
            self.interactive_waiting.fetch_sub(1, Ordering::AcqRel);
        }
        PriorityLease { gate: self }
    }

    pub fn should_yield(&self, priority: RequestPriority) -> bool {
        priority == RequestPriority::Background
            && self.interactive_waiting.load(Ordering::Acquire) > 0
    }

    pub fn wait_until_no_interactive(&self) {
        if self.interactive_waiting.load(Ordering::Acquire) == 0 {
            return;
        }
        let mut busy = self.busy.lock().unwrap_or_else(|e| e.into_inner());
        while *busy || self.interactive_waiting.load(Ordering::Acquire) > 0 {
            busy = self.cv.wait(busy).unwrap_or_else(|e| e.into_inner());
        }
    }
}

pub struct PriorityLease<'a> {
    gate: &'a PriorityGate,
}

impl Drop for PriorityLease<'_> {
    fn drop(&mut self) {
        let mut busy = self.gate.busy.lock().unwrap_or_else(|e| e.into_inner());
        *busy = false;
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
    pub(crate) want_greedy: bool,
    pub(crate) paired_spec_k: usize,
    pub(crate) persistent_banned: Vec<u32>,
}

pub(crate) struct BatchState {
    pub(crate) slot_owners: [Option<RequestPriority>; 2],
    pub(crate) in_decode: [bool; 2],
    pub(crate) interactive_waiting: usize,
    pub(crate) pending: Option<PendingBatchDecode>,
    pub(crate) in_flight: [bool; 2],
    pub(crate) completed: [Option<Result<DecodeStepOut, String>>; 2],
    pub(crate) verify_owner: Option<usize>,
}

pub struct BatchCoordinator {
    pub(crate) state: Mutex<BatchState>,
    pub(crate) cv: Condvar,
}

impl Default for BatchCoordinator {
    fn default() -> Self {
        Self::new()
    }
}

impl BatchCoordinator {
    pub fn new() -> Self {
        Self {
            state: Mutex::new(BatchState {
                slot_owners: [None, None],
                in_decode: [false, false],
                interactive_waiting: 0,
                pending: None,
                in_flight: [false, false],
                completed: [None, None],
                verify_owner: None,
            }),
            cv: Condvar::new(),
        }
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
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut waited_as_interactive = false;
        loop {
            if priority == RequestPriority::Interactive {
                if st.slot_owners[0].is_none() {
                    if waited_as_interactive {
                        st.interactive_waiting -= 1;
                    }
                    st.slot_owners[0] = Some(priority);
                    self.cv.notify_all();
                    return SeqSlotLease {
                        coord: self,
                        slot: 0,
                    };
                }
                if st.slot_owners[1].is_none() {
                    if waited_as_interactive {
                        st.interactive_waiting -= 1;
                    }
                    st.slot_owners[1] = Some(priority);
                    self.cv.notify_all();
                    return SeqSlotLease {
                        coord: self,
                        slot: 1,
                    };
                }
                if !waited_as_interactive {
                    st.interactive_waiting += 1;
                    waited_as_interactive = true;
                    self.cv.notify_all();
                }
            } else if st.interactive_waiting == 0 {
                if allow_bg_batch_2 {
                    if st.slot_owners[1].is_none() {
                        st.slot_owners[1] = Some(priority);
                        return SeqSlotLease {
                            coord: self,
                            slot: 1,
                        };
                    }
                    if st.slot_owners[0].is_none() {
                        st.slot_owners[0] = Some(priority);
                        return SeqSlotLease {
                            coord: self,
                            slot: 0,
                        };
                    }
                } else if st.slot_owners[0].is_none() {
                    st.slot_owners[0] = Some(priority);
                    return SeqSlotLease {
                        coord: self,
                        slot: 0,
                    };
                }
            }
            st = self.cv.wait(st).unwrap_or_else(|e| e.into_inner());
        }
    }

    pub fn interactive_waiting(&self) -> bool {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.interactive_waiting > 0
    }

    pub fn wait_while_interactive(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while st.interactive_waiting > 0 {
            st = self.cv.wait(st).unwrap_or_else(|e| e.into_inner());
        }
    }

    pub fn other_slot_busy(&self, my_slot: usize) -> bool {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.slot_owners[1 - my_slot].is_some()
    }

    pub fn other_slot_in_decode(&self, my_slot: usize) -> bool {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.in_decode[1 - my_slot]
    }

    pub fn slot_busy_flags(&self) -> [bool; 2] {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        [st.slot_owners[0].is_some(), st.slot_owners[1].is_some()]
    }

    pub fn snapshot_flags(&self) -> ([Option<RequestPriority>; 2], [bool; 2]) {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        (st.slot_owners, st.in_decode)
    }

    pub fn set_in_decode(&self, slot: usize, active: bool) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.in_decode[slot] = active;
        self.cv.notify_all();
    }
}

pub struct SeqSlotLease<'a> {
    coord: &'a BatchCoordinator,
    pub slot: usize,
}

impl Drop for SeqSlotLease<'_> {
    fn drop(&mut self) {
        let mut st = self.coord.state.lock().unwrap_or_else(|e| e.into_inner());
        st.slot_owners[self.slot] = None;
        st.in_decode[self.slot] = false;
        st.in_flight[self.slot] = false;
        st.completed[self.slot] = None;
        if st.pending.as_ref().is_some_and(|p| p.seq_slot == self.slot) {
            st.pending = None;
        }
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
    slot: usize,
}

impl<'a> DecodePhaseGuard<'a> {
    pub(crate) fn enter(coord: &'a BatchCoordinator, slot: usize) -> Self {
        coord.set_in_decode(slot, true);
        Self { coord, slot }
    }

    pub(crate) fn ensure_active(&mut self, new_slot: usize) {
        let mut st = self.coord.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut changed = false;
        if self.slot != new_slot {
            if st.in_decode[self.slot] {
                st.in_decode[self.slot] = false;
                changed = true;
            }
            self.slot = new_slot;
        }
        if !st.in_decode[self.slot] {
            st.in_decode[self.slot] = true;
            changed = true;
        }
        if changed {
            self.coord.cv.notify_all();
        }
    }
}

impl Drop for DecodePhaseGuard<'_> {
    fn drop(&mut self) {
        self.coord.set_in_decode(self.slot, false);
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

pub fn observe_loop_breaker_step(
    loop_breaker: &mut ConservativeLoopBreaker,
    token: u32,
    p_max: f32,
    active_sampling: &mut SamplingParams,
    event_counter: &mut u64,
) -> LoopAction {
    let action = loop_breaker.observe_generated(token, p_max, false);
    if action != LoopAction::None {
        *event_counter = event_counter.saturating_add(1);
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
