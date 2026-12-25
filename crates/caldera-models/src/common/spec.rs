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
}
