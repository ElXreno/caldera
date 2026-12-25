use crate::ModelError;

pub const DRAFT_VOCAB_BASE_CAP: usize = 32_768;
pub const DRAFT_VOCAB_DYN_CAP: usize = 512;
pub const DRAFT_VOCAB_SPECIAL_END: usize = 64;
pub const DRAFT_VOCAB_MERGE_START: usize = 1000;

#[derive(Debug, Clone)]
pub struct SpeculativeDraftOutput {
    pub draft_tokens: Vec<u32>,
    pub confidences: Vec<f32>,
    pub logits_per_step: Vec<Vec<f32>>,
}

pub trait SpeculativeDrafter {
    fn max_draft_depth(&self) -> usize;

    fn draft_greedy_with_conf(
        &mut self,
        seq_slot: usize,
        start_token: u32,
        depth: usize,
    ) -> Result<Vec<(u32, f32)>, ModelError>;

    fn commit_accepted(&mut self, seq_slot: usize, target_draft_len: usize);

    fn observe_tokens(&mut self, tokens: &[u32]);
}

#[derive(Debug, Clone)]
pub struct CascadeUtilityGate {
    pub min_utility_ratio: f64,
    pub ema_accepted: f64,
    pub ema_verify_cost_ratio: f64,
    pub base_ver_ms: Vec<f64>,
    pub ver_ms: Vec<f64>,
    ver_seen: Vec<bool>,
    ver_hi_streak: Vec<u8>,
    disabled_steps: u64,
    probe_interval: u64,
    spec_samples: u64,
    has_real_d1: bool,
    consecutive_low: u32,
}

impl Default for CascadeUtilityGate {
    fn default() -> Self {
        Self::new(4)
    }
}

impl CascadeUtilityGate {
    const WARMUP_SAMPLES: u64 = 4;
    const HYSTERESIS_STEPS: u32 = 3;
    const DEFAULT_CURVE: [f64; 6] = [0.0, 8.10, 9.48, 11.65, 15.20, 19.40];

    fn default_base_for_verify_tokens(t: usize) -> f64 {
        if t < Self::DEFAULT_CURVE.len() {
            Self::DEFAULT_CURVE[t]
        } else {
            let extra = (t - (Self::DEFAULT_CURVE.len() - 1)) as f64;
            19.40 + 4.20 * extra
        }
    }

    pub fn new(max_draft_depth: usize) -> Self {
        let len = max_draft_depth.saturating_add(2).max(2);
        let base_ver_ms: Vec<f64> = (0..len).map(Self::default_base_for_verify_tokens).collect();
        let ver_ms = base_ver_ms.clone();
        Self {
            min_utility_ratio: 1.0,
            ema_accepted: 2.2,
            ema_verify_cost_ratio: 1.5,
            base_ver_ms,
            ver_ms,
            ver_seen: vec![false; len],
            ver_hi_streak: vec![0u8; len],
            disabled_steps: 0,
            probe_interval: 16,
            spec_samples: 0,
            has_real_d1: false,
            consecutive_low: 0,
        }
    }

    pub fn with_base_ver_ms(mut base_ver_ms: Vec<f64>) -> Self {
        if base_ver_ms.len() < 2 {
            base_ver_ms = vec![0.0, 8.10];
        }
        let len = base_ver_ms.len();
        let ver_ms = base_ver_ms.clone();
        Self {
            min_utility_ratio: 1.0,
            ema_accepted: 2.2,
            ema_verify_cost_ratio: 1.5,
            base_ver_ms,
            ver_ms,
            ver_seen: vec![false; len],
            ver_hi_streak: vec![0u8; len],
            disabled_steps: 0,
            probe_interval: 16,
            spec_samples: 0,
            has_real_d1: false,
            consecutive_low: 0,
        }
    }

    pub fn ensure_verify_tokens(&mut self, verify_tokens: usize) {
        let need_len = verify_tokens.saturating_add(1).max(2);
        if self.ver_ms.len() >= need_len {
            return;
        }
        let scale = if self.base_ver_ms.get(1).copied().unwrap_or(0.0) > 0.0 {
            self.ver_ms.get(1).copied().unwrap_or(8.10) / self.base_ver_ms[1]
        } else {
            1.0
        };
        for t in self.ver_ms.len()..need_len {
            let base = Self::default_base_for_verify_tokens(t);
            self.base_ver_ms.push(base);
            self.ver_ms.push(base * scale);
            self.ver_seen.push(false);
            self.ver_hi_streak.push(0);
        }
    }

    pub fn verify_cost_ms(&self, verify_tokens: usize) -> f64 {
        if let Some(&v) = self.ver_ms.get(verify_tokens) {
            return v;
        }
        let scale = if self.base_ver_ms.get(1).copied().unwrap_or(0.0) > 0.0 {
            self.ver_ms.get(1).copied().unwrap_or(8.10) / self.base_ver_ms[1]
        } else {
            1.0
        };
        Self::default_base_for_verify_tokens(verify_tokens) * scale
    }

    pub fn observe_verify_latency(&mut self, verify_tokens: usize, observed_ms: f64) {
        if verify_tokens == 0 || observed_ms <= 0.0 || !observed_ms.is_finite() {
            return;
        }
        self.ensure_verify_tokens(verify_tokens);
        let is_spike = observed_ms > self.ver_ms[verify_tokens] * 1.45;
        let accept_ms = if is_spike {
            self.ver_hi_streak[verify_tokens] = self.ver_hi_streak[verify_tokens].saturating_add(1);
            self.ver_hi_streak[verify_tokens] >= 2
        } else {
            self.ver_hi_streak[verify_tokens] = 0;
            true
        };
        if !accept_ms {
            return;
        }
        if !self.ver_seen[verify_tokens] {
            self.ver_ms[verify_tokens] = observed_ms;
            self.ver_seen[verify_tokens] = true;
        } else {
            self.ver_ms[verify_tokens] = 0.75 * self.ver_ms[verify_tokens] + 0.25 * observed_ms;
        }
        let base_ref = self.base_ver_ms[verify_tokens];
        if base_ref > 0.0 {
            let scale = self.ver_ms[verify_tokens] / base_ref;
            for j in 1..self.ver_ms.len() {
                if j == verify_tokens {
                    continue;
                }
                let implied = self.base_ver_ms[j] * scale;
                if !self.ver_seen[j] {
                    self.ver_ms[j] = implied;
                } else {
                    self.ver_ms[j] = 0.88 * self.ver_ms[j] + 0.12 * implied;
                }
            }
        }
    }

    pub fn reset(&mut self) {
        let max_depth = self.ver_ms.len().saturating_sub(2).max(1);
        self.reset_for_depth(max_depth);
    }

    pub fn reset_for_depth(&mut self, max_draft_depth: usize) {
        let min_utility_ratio = self.min_utility_ratio;
        let probe_interval = self.probe_interval;
        let mut fresh = Self::new(max_draft_depth);
        fresh.min_utility_ratio = min_utility_ratio;
        fresh.probe_interval = probe_interval;
        *self = fresh;
    }

    pub fn reset_for_k2(&mut self) {
        self.reset();
        self.ema_accepted = 1.70;
        self.ema_verify_cost_ratio = 1.35;
    }

    pub fn reset_for_k1(&mut self) {
        self.reset();
        self.ema_accepted = 1.40;
        self.ema_verify_cost_ratio = 1.12;
    }

    pub fn probe_interval(&self) -> u64 {
        self.probe_interval
    }

    pub fn set_probe_interval(&mut self, interval: u64) {
        self.probe_interval = interval;
    }

    pub fn has_real_decode1_baseline(&self) -> bool {
        self.has_real_d1
    }

    pub fn is_disabled(&self) -> bool {
        self.spec_samples >= Self::WARMUP_SAMPLES
            && self.consecutive_low >= Self::HYSTERESIS_STEPS
            && !self.is_utility_met()
    }

    pub fn record(&mut self, accepted: f64, verify_ms: f64, decode1_ms: f64) {
        let was_probing = self.is_disabled() && self.disabled_steps > 0;
        self.spec_samples = self.spec_samples.saturating_add(1);
        self.ema_accepted = 0.80 * self.ema_accepted + 0.20 * accepted;
        let step_ratio = if decode1_ms > 0.0 && verify_ms > 0.0 {
            let ratio = (verify_ms / decode1_ms).clamp(0.5, 8.0);
            if !self.has_real_d1 {
                self.ema_verify_cost_ratio = ratio;
                self.has_real_d1 = true;
            } else {
                self.ema_verify_cost_ratio = 0.80 * self.ema_verify_cost_ratio + 0.20 * ratio;
            }
            ratio
        } else {
            self.ema_verify_cost_ratio
        };

        if was_probing && (accepted / step_ratio.max(0.1)) >= self.min_utility_ratio {
            self.ema_accepted = self.ema_accepted.max(accepted);
            self.ema_verify_cost_ratio = step_ratio;
            self.disabled_steps = 0;
            self.consecutive_low = 0;
            return;
        }

        if self.is_utility_met() {
            self.disabled_steps = 0;
            self.consecutive_low = 0;
        } else {
            self.consecutive_low = self.consecutive_low.saturating_add(1);
            if was_probing {
                self.disabled_steps = 0;
            }
        }
    }

    pub fn record_k0_step(&mut self) {
        self.disabled_steps = self.disabled_steps.saturating_add(1);
    }

    fn is_utility_met(&self) -> bool {
        (self.ema_accepted / self.ema_verify_cost_ratio.max(0.1)) >= self.min_utility_ratio
    }

    pub fn should_draft(&self) -> bool {
        if !self.is_disabled() {
            return true;
        }
        self.probe_interval > 0
            && self.disabled_steps > 0
            && self.disabled_steps.is_multiple_of(self.probe_interval)
    }
}

pub struct DraftVocabState {
    pub vocab_size: usize,
    pub base_len: usize,
    pub dyn_cap: usize,
    pub special_end: usize,
    pub merge_start: usize,
    pub merge_end: usize,
    pub ids: Vec<u32>,
    in_dyn_bits: Vec<u64>,
    dyn_cursor: usize,
    pub dirty_dyn: bool,
}

impl DraftVocabState {
    pub fn new(vocab_size: usize) -> Self {
        Self::with_bounds(
            vocab_size,
            DRAFT_VOCAB_BASE_CAP,
            DRAFT_VOCAB_DYN_CAP,
            DRAFT_VOCAB_SPECIAL_END,
            DRAFT_VOCAB_MERGE_START,
        )
    }

    pub fn with_bounds(
        vocab_size: usize,
        base_cap: usize,
        dyn_cap: usize,
        special_end: usize,
        merge_start: usize,
    ) -> Self {
        let sub_cap = base_cap.saturating_add(dyn_cap);
        if vocab_size <= sub_cap || dyn_cap == 0 {
            let ids = (0..vocab_size as u32).collect();
            return Self {
                vocab_size,
                base_len: vocab_size,
                dyn_cap: 0,
                special_end: vocab_size,
                merge_start: vocab_size,
                merge_end: vocab_size,
                ids,
                in_dyn_bits: Vec::new(),
                dyn_cursor: 0,
                dirty_dyn: false,
            };
        }
        let spec_end = special_end.min(base_cap).min(vocab_size);
        let m_start = merge_start.max(spec_end).min(vocab_size);
        let merge_need = base_cap.saturating_sub(spec_end);
        let m_end = m_start.saturating_add(merge_need).min(vocab_size);
        let mut ids = Vec::with_capacity(sub_cap);
        for t in 0..spec_end {
            ids.push(t as u32);
        }
        for t in m_start..m_end {
            ids.push(t as u32);
        }
        let base_len = ids.len();
        ids.resize(base_len + dyn_cap, u32::MAX);
        Self {
            vocab_size,
            base_len,
            dyn_cap,
            special_end: spec_end,
            merge_start: m_start,
            merge_end: m_end,
            ids,
            in_dyn_bits: vec![0u64; vocab_size.div_ceil(64)],
            dyn_cursor: 0,
            dirty_dyn: false,
        }
    }

    pub fn is_in_base(&self, tok: u32) -> bool {
        let t = tok as usize;
        if self.dyn_cap == 0 {
            return t < self.vocab_size;
        }
        t < self.special_end || (t >= self.merge_start && t < self.merge_end)
    }

    pub fn observe_token(&mut self, tok: u32) {
        if self.dyn_cap == 0 {
            return;
        }
        let t = tok as usize;
        if t >= self.vocab_size || self.is_in_base(tok) {
            return;
        }
        let word = t >> 6;
        let bit = 1u64 << (t & 63);
        if (self.in_dyn_bits[word] & bit) != 0 {
            return;
        }
        let slot_idx = self.base_len + self.dyn_cursor;
        let prev = self.ids[slot_idx];
        if (prev as usize) < self.vocab_size {
            let pw = (prev as usize) >> 6;
            let pb = 1u64 << ((prev as usize) & 63);
            self.in_dyn_bits[pw] &= !pb;
        }
        self.ids[slot_idx] = tok;
        self.in_dyn_bits[word] |= bit;
        self.dyn_cursor = (self.dyn_cursor + 1) % self.dyn_cap;
        self.dirty_dyn = true;
    }

    pub fn observe_tokens(&mut self, tokens: &[u32]) {
        if self.dyn_cap == 0 {
            return;
        }
        for &tok in tokens {
            self.observe_token(tok);
        }
    }

    pub fn v_sub(&self) -> usize {
        self.ids.len()
    }

    pub fn dyn_slice(&self) -> &[u32] {
        &self.ids[self.base_len..self.base_len + self.dyn_cap]
    }
}

pub struct PendingVerifyRouting<const MAX_BATCH: usize> {
    pub layer_experts: Vec<Vec<usize>>,
    pub batch: usize,
    pub tokens_per_seq: usize,
    pub seq_slots: [usize; MAX_BATCH],
    pub accepted_lens: [usize; MAX_BATCH],
    pub resolved: [bool; MAX_BATCH],
}

impl<const MAX_BATCH: usize> PendingVerifyRouting<MAX_BATCH> {
    pub fn new(
        layer_experts: Vec<Vec<usize>>,
        batch: usize,
        tokens_per_seq: usize,
        seq_slots: [usize; MAX_BATCH],
    ) -> Self {
        Self {
            layer_experts,
            batch,
            tokens_per_seq,
            seq_slots,
            accepted_lens: [tokens_per_seq; MAX_BATCH],
            resolved: [false; MAX_BATCH],
        }
    }

    pub fn resolve_slot(&mut self, seq_slot: usize, accepted_len: usize) -> bool {
        for bi in 0..self.batch {
            if self.seq_slots[bi] == seq_slot && !self.resolved[bi] {
                self.accepted_lens[bi] = accepted_len.clamp(1, self.tokens_per_seq);
                self.resolved[bi] = true;
            }
        }
        self.resolved[..self.batch].iter().all(|&r| r)
    }

    pub fn drop_slot(&mut self, seq_slot: usize) -> bool {
        for bi in 0..self.batch {
            if self.seq_slots[bi] == seq_slot && !self.resolved[bi] {
                self.accepted_lens[bi] = 0;
                self.resolved[bi] = true;
            }
        }
        self.resolved[..self.batch].iter().all(|&r| r)
    }

    pub fn build_row_kept(&self) -> Vec<bool> {
        build_row_kept_mask(
            self.batch,
            self.tokens_per_seq,
            &self.accepted_lens[..self.batch],
        )
    }
}

pub struct DynamicPendingVerifyRouting {
    pub layer_experts: Vec<Vec<usize>>,
    pub tokens_per_seq: usize,
    pub seq_slots: Vec<usize>,
    pub accepted_lens: Vec<usize>,
    pub resolved: Vec<bool>,
}

impl DynamicPendingVerifyRouting {
    pub fn new(
        layer_experts: Vec<Vec<usize>>,
        tokens_per_seq: usize,
        seq_slots: Vec<usize>,
    ) -> Self {
        let batch = seq_slots.len();
        Self {
            layer_experts,
            tokens_per_seq,
            seq_slots,
            accepted_lens: vec![tokens_per_seq; batch],
            resolved: vec![false; batch],
        }
    }

    pub fn resolve_slot(&mut self, seq_slot: usize, accepted_len: usize) -> bool {
        for bi in 0..self.seq_slots.len() {
            if self.seq_slots[bi] == seq_slot && !self.resolved[bi] {
                self.accepted_lens[bi] = accepted_len.clamp(1, self.tokens_per_seq);
                self.resolved[bi] = true;
            }
        }
        self.resolved.iter().all(|&r| r)
    }

    pub fn drop_slot(&mut self, seq_slot: usize) -> bool {
        for bi in 0..self.seq_slots.len() {
            if self.seq_slots[bi] == seq_slot && !self.resolved[bi] {
                self.accepted_lens[bi] = 0;
                self.resolved[bi] = true;
            }
        }
        self.resolved.iter().all(|&r| r)
    }

    pub fn build_row_kept(&self) -> Vec<bool> {
        build_row_kept_mask(
            self.seq_slots.len(),
            self.tokens_per_seq,
            &self.accepted_lens,
        )
    }
}

pub fn build_row_kept_mask(
    batch: usize,
    tokens_per_seq: usize,
    accepted_lens: &[usize],
) -> Vec<bool> {
    let total_t = batch * tokens_per_seq;
    let mut row_kept = vec![false; total_t];
    for (bi, &acc_raw) in accepted_lens.iter().take(batch).enumerate() {
        let acc = acc_raw.min(tokens_per_seq);
        for ti in 0..acc {
            row_kept[bi * tokens_per_seq + ti] = true;
        }
    }
    row_kept
}

pub fn kept_token_count(row_kept: &[bool]) -> usize {
    row_kept.iter().filter(|&&k| k).count()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn draft_vocab_state_static_base_and_dynamic_ring() {
        let mut small = DraftVocabState::new(128);
        assert_eq!(small.v_sub(), 128);
        assert_eq!(small.dyn_cap, 0);
        assert!(!small.dirty_dyn);
        small.observe_tokens(&[0, 5, 127, 999]);
        assert!(!small.dirty_dyn);

        let mut large = DraftVocabState::with_bounds(262_144, 32_768, 4, 64, 1000);
        assert_eq!(large.v_sub(), 32_772);
        assert_eq!(large.ids[0], 0);
        assert_eq!(large.ids[63], 63);
        assert_eq!(large.ids[64], 1000);
        assert_eq!(large.ids[32_767], 33_703);
        assert_eq!(large.dyn_slice(), &[u32::MAX; 4]);

        large.observe_tokens(&[0, 37, 1000, 33_703]);
        assert!(!large.dirty_dyn);

        large.observe_tokens(&[50_000, 60_000, 50_000, 70_000, 80_000]);
        assert!(large.dirty_dyn);
        assert_eq!(large.dyn_slice(), &[50_000, 60_000, 70_000, 80_000]);

        large.observe_token(90_000);
        assert_eq!(large.dyn_slice(), &[90_000, 60_000, 70_000, 80_000]);

        large.observe_token(50_000);
        assert_eq!(large.dyn_slice(), &[90_000, 50_000, 70_000, 80_000]);
    }

    #[test]
    fn pending_verify_routing_row_kept_masks_rejected_drafts() {
        let mut p = PendingVerifyRouting::<2>::new(vec![vec![1, 2, 3, 4]], 2, 4, [0, 1]);
        assert!(!p.resolve_slot(0, 2));
        assert!(p.resolve_slot(1, 3));
        let mask = p.build_row_kept();
        assert_eq!(
            mask,
            vec![true, true, false, false, true, true, true, false]
        );
        assert_eq!(kept_token_count(&mask), 5);
    }

    #[test]
    fn cascade_utility_gate_dynamic_ver_ms_scales_to_arbitrary_depth() {
        let mut gate = CascadeUtilityGate::new(16);
        assert_eq!(gate.ver_ms.len(), 18);
        gate.observe_verify_latency(1, 4.05);
        assert!((gate.ver_ms[1] - 4.05).abs() < 1e-6);
        gate.observe_verify_latency(24, 60.0);
        assert!(gate.ver_ms.len() >= 25);
        assert!(gate.verify_cost_ms(24) > 0.0);
    }
}
