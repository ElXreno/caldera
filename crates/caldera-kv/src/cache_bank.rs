use crate::{InclusiveDecayLfuCache, KvError, PromotionOp, assert_arena_invariants};
use caldera_cuda::{CuDevicePtr, TwoSidedSuperblockArena};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

pub const MISTRAL5_EXPERT_LAYERS: usize = 29;
pub const MISTRAL5_EXPERTS_PER_LAYER: usize = 512;
pub const MISTRAL5_EXPERT_BLOB_BYTES: usize = 3_342_336;
pub const K_ADMIT_USES: u16 = 2;
pub const K_VICTIM_HALF_LIFE: u64 = 256;
pub const K_CLAIMS_PER_ROW: usize = 128;
pub const K_LAYER_SLOT_WEIGHTS: [u32; MISTRAL5_EXPERT_LAYERS] = [
    14, 13, 12, 12, 11, 11, 10, 10, 10, 9, 9, 9, 9, 9, 9, 9, 9, 10, 10, 10, 10, 11, 11, 11, 12, 12,
    13, 14, 4,
];

pub fn allocate_weighted_slots(
    total_slots: usize,
    num_experts: usize,
    weights: &[u32],
) -> Vec<usize> {
    let n = weights.len();
    if n == 0 || total_slots == 0 || num_experts == 0 {
        return vec![0; n];
    }
    let max_total = n.saturating_mul(num_experts);
    let target = total_slots.min(max_total);
    let weight_sum: u64 = weights.iter().map(|&w| w as u64).sum();
    if weight_sum == 0 {
        let base = target / n;
        let rem = target % n;
        return (0..n)
            .map(|i| (base + usize::from(i < rem)).min(num_experts))
            .collect();
    }

    let mut slots = vec![0usize; n];
    let mut remainders: Vec<(u128, usize)> = Vec::with_capacity(n);
    let mut assigned = 0usize;
    for (i, &w) in weights.iter().enumerate() {
        let num = (target as u128) * (w as u128);
        let floor_val = ((num / weight_sum as u128) as usize).min(num_experts);
        slots[i] = floor_val;
        assigned += floor_val;
        let rem = num % (weight_sum as u128);
        remainders.push((rem, i));
    }

    remainders.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut progress = true;
    while assigned < target && progress {
        progress = false;
        for &(_, idx) in &remainders {
            if assigned == target {
                break;
            }
            if slots[idx] < num_experts && weights[idx] > 0 {
                slots[idx] += 1;
                assigned += 1;
                progress = true;
            }
        }
    }
    if assigned < target {
        for slot in &mut slots {
            if assigned == target {
                break;
            }
            if *slot < num_experts {
                let add = (num_experts - *slot).min(target - assigned);
                *slot += add;
                assigned += add;
            }
        }
    }
    slots
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CachePhase {
    Prefill,
    Decode,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SeededSlot {
    pub layer: usize,
    pub slot: usize,
    pub expert_id: usize,
    pub dst_device_ptr: CuDevicePtr,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShrinkMigration {
    pub layer: usize,
    pub src_slot: usize,
    pub dst_slot: usize,
    pub src_ptr: CuDevicePtr,
    pub dst_ptr: CuDevicePtr,
    pub hot_eid: usize,
    pub cold_eid: Option<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerPromotionOp {
    pub layer: usize,
    pub slot: usize,
    pub expert_id: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AsyncPromotionOp {
    pub seq: u64,
    pub layer: usize,
    pub slot: usize,
    pub expert_id: usize,
    pub evicted_expert_id: Option<usize>,
    pub dst_device_ptr: CuDevicePtr,
    pub byte_len: usize,
    pub d2h_bytes: usize,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct ExpertCacheTelemetry {
    pub total_lookups: u64,
    pub total_vram_hits: u64,
    pub total_cpu_misses: u64,
    pub total_h2d_promotions: u64,
    pub total_steps: u64,
    pub hit_rate_pct: f64,
    pub ema_hit_rate_pct: f64,
    pub promotion_rate_pct: f64,
}

#[derive(Default, Clone, Copy)]
struct TelemetryAccumulator {
    lookups: u64,
    vram_hits: u64,
    cpu_misses: u64,
    h2d_promotions: u64,
    steps: u64,
    ema_hit_rate_pct: f64,
    ema_initialized: bool,
}

impl TelemetryAccumulator {
    fn record(&mut self, hits: usize, misses: usize, promotions: usize, count_step: bool) {
        let total = (hits + misses) as u64;
        self.lookups += total;
        self.vram_hits += hits as u64;
        self.cpu_misses += misses as u64;
        self.h2d_promotions += promotions as u64;
        if count_step {
            self.steps += 1;
        }
        if total > 0 {
            let step_pct = (hits as f64 / total as f64) * 100.0;
            if self.ema_initialized {
                self.ema_hit_rate_pct = 0.9 * self.ema_hit_rate_pct + 0.1 * step_pct;
            } else {
                self.ema_hit_rate_pct = step_pct;
                self.ema_initialized = true;
            }
        }
    }

    fn snapshot(&self) -> ExpertCacheTelemetry {
        let hit_rate_pct = if self.lookups > 0 {
            (self.vram_hits as f64 / self.lookups as f64) * 100.0
        } else {
            0.0
        };
        let promotion_rate_pct = if self.lookups > 0 {
            (self.h2d_promotions as f64 / self.lookups as f64) * 100.0
        } else {
            0.0
        };
        ExpertCacheTelemetry {
            total_lookups: self.lookups,
            total_vram_hits: self.vram_hits,
            total_cpu_misses: self.cpu_misses,
            total_h2d_promotions: self.h2d_promotions,
            total_steps: self.steps,
            hit_rate_pct,
            ema_hit_rate_pct: self.ema_hit_rate_pct,
            promotion_rate_pct,
        }
    }
}

pub struct ExpertCacheBank {
    num_experts: usize,
    layers: Vec<InclusiveDecayLfuCache>,
    layer_stats: Vec<TelemetryAccumulator>,
    total_stats: TelemetryAccumulator,
    decode_layer_stats: Vec<TelemetryAccumulator>,
    decode_stats: TelemetryAccumulator,
    prefill_stats: TelemetryAccumulator,
    slot_ptrs: Vec<Vec<CuDevicePtr>>,
    vram_table: Vec<Vec<CuDevicePtr>>,
    slot_pending: Vec<Vec<bool>>,
    expert_blob_bytes: usize,
    promotion_queue: VecDeque<AsyncPromotionOp>,
    next_promo_seq: u64,
    promo_layer_cursor: usize,
    total_d2h_swap_bytes: u64,
}

impl ExpertCacheBank {
    pub fn new(
        num_layers: usize,
        num_experts: usize,
        slots_per_layer: usize,
        decay_period: u64,
    ) -> Self {
        let slots = vec![slots_per_layer; num_layers];
        Self::with_layer_slots(num_experts, &slots, decay_period)
    }

    pub fn with_layer_slots(
        num_experts: usize,
        slots_per_layer: &[usize],
        decay_period: u64,
    ) -> Self {
        Self::with_layer_slots_and_policy(num_experts, slots_per_layer, K_ADMIT_USES, decay_period)
    }

    pub fn with_layer_slots_and_policy(
        num_experts: usize,
        slots_per_layer: &[usize],
        admit_uses: u16,
        victim_half_life: u64,
    ) -> Self {
        let layers = slots_per_layer
            .iter()
            .map(|&cap| {
                InclusiveDecayLfuCache::with_admit_uses(
                    num_experts,
                    cap,
                    victim_half_life,
                    admit_uses,
                )
            })
            .collect();
        let num_layers = slots_per_layer.len();
        let layer_stats = vec![TelemetryAccumulator::default(); num_layers];
        let decode_layer_stats = vec![TelemetryAccumulator::default(); num_layers];
        let slot_ptrs = slots_per_layer
            .iter()
            .map(|&cap| vec![0; cap.min(num_experts)])
            .collect();
        let vram_table = vec![vec![0; num_experts]; num_layers];
        let slot_pending = slots_per_layer
            .iter()
            .map(|&cap| vec![false; cap.min(num_experts)])
            .collect();
        Self {
            num_experts,
            layers,
            layer_stats,
            total_stats: TelemetryAccumulator::default(),
            decode_layer_stats,
            decode_stats: TelemetryAccumulator::default(),
            prefill_stats: TelemetryAccumulator::default(),
            slot_ptrs,
            vram_table,
            slot_pending,
            expert_blob_bytes: 0,
            promotion_queue: VecDeque::new(),
            next_promo_seq: 1,
            promo_layer_cursor: 0,
            total_d2h_swap_bytes: 0,
        }
    }

    pub fn for_mistral5(
        total_slots: usize,
        weights: Option<&[u32; MISTRAL5_EXPERT_LAYERS]>,
    ) -> Self {
        let w = weights.unwrap_or(&K_LAYER_SLOT_WEIGHTS);
        let slots_per_layer = allocate_weighted_slots(total_slots, MISTRAL5_EXPERTS_PER_LAYER, w);
        let mut bank = Self::with_layer_slots_and_policy(
            MISTRAL5_EXPERTS_PER_LAYER,
            &slots_per_layer,
            K_ADMIT_USES,
            K_VICTIM_HALF_LIFE,
        );
        bank.expert_blob_bytes = MISTRAL5_EXPERT_BLOB_BYTES;
        bank.reset_freq_zero();
        bank
    }

    pub fn bind_layer_slot_ptrs(
        &mut self,
        layer: usize,
        ptrs: Vec<CuDevicePtr>,
        expert_blob_bytes: usize,
    ) -> Result<(), KvError> {
        let num_layers = self.layers.len();
        let cache = self
            .layers
            .get(layer)
            .ok_or(KvError::InvalidLayer { layer, num_layers })?;
        if ptrs.len() != cache.num_slots() {
            return Err(KvError::InvalidSlotSize(ptrs.len()));
        }
        self.expert_blob_bytes = expert_blob_bytes;
        self.slot_ptrs[layer] = ptrs;
        self.vram_table[layer].fill(0);
        for slot in 0..cache.num_slots() {
            if let Some(eid) = cache.exp_in_slot(slot) {
                self.vram_table[layer][eid] = self.slot_ptrs[layer][slot];
            }
        }
        Ok(())
    }

    pub fn allocate_slots_from_arena(
        &mut self,
        arena: &mut TwoSidedSuperblockArena,
        expert_blob_bytes: usize,
    ) -> Result<usize, KvError> {
        assert_arena_invariants(arena)?;
        if expert_blob_bytes == 0 || arena.superblock_bytes == 0 {
            return Err(KvError::InvalidSlotSize(expert_blob_bytes));
        }
        let total_slots: usize = self.layers.iter().map(|c| c.num_slots()).sum();
        if total_slots == 0 {
            self.expert_blob_bytes = expert_blob_bytes;
            return Ok(0);
        }

        let slots_per_sb = arena.superblock_bytes / expert_blob_bytes;
        let needed_sbs = if slots_per_sb >= 1 {
            total_slots.div_ceil(slots_per_sb)
        } else {
            total_slots * expert_blob_bytes.div_ceil(arena.superblock_bytes)
        };
        if arena.free_blocks() < needed_sbs {
            return Err(KvError::Cuda(caldera_cuda::CudaError::OutOfArena));
        }

        let mut all_ptrs = Vec::with_capacity(total_slots);
        if slots_per_sb >= 1 {
            let mut cur_sb_ptr = 0u64;
            let mut used_in_sb = slots_per_sb;
            for _ in 0..total_slots {
                if used_in_sb == slots_per_sb {
                    let (_, ptr) = arena.alloc_expert_block()?;
                    cur_sb_ptr = ptr;
                    used_in_sb = 0;
                }
                all_ptrs.push(cur_sb_ptr + (used_in_sb * expert_blob_bytes) as u64);
                used_in_sb += 1;
            }
        } else {
            let sbs_per_slot = expert_blob_bytes.div_ceil(arena.superblock_bytes);
            for _ in 0..total_slots {
                let mut prev_idx: Option<usize> = None;
                let mut base_ptr = 0u64;
                for s in 0..sbs_per_slot {
                    let (idx, ptr) = arena.alloc_expert_block()?;
                    if s == 0 {
                        base_ptr = ptr;
                    } else if prev_idx.is_some_and(|p| idx != p + 1) {
                        return Err(KvError::ArenaMismatch);
                    }
                    prev_idx = Some(idx);
                }
                all_ptrs.push(base_ptr);
            }
        }

        let mut cursor = 0usize;
        for layer in 0..self.layers.len() {
            let cap = self.layers[layer].num_slots();
            let layer_ptrs = all_ptrs[cursor..cursor + cap].to_vec();
            cursor += cap;
            self.bind_layer_slot_ptrs(layer, layer_ptrs, expert_blob_bytes)?;
        }
        Ok(needed_sbs)
    }

    pub fn allocate_striped_slots_from_arena(
        &mut self,
        arena: &mut TwoSidedSuperblockArena,
        expert_blob_bytes: usize,
        weights: &[u32],
    ) -> Result<usize, KvError> {
        assert_arena_invariants(arena)?;
        if expert_blob_bytes == 0 || arena.superblock_bytes == 0 {
            return Err(KvError::InvalidSlotSize(expert_blob_bytes));
        }
        let total_slots: usize = self.layers.iter().map(|c| c.num_slots()).sum();
        if total_slots == 0 {
            self.expert_blob_bytes = expert_blob_bytes;
            return Ok(0);
        }

        let slots_per_sb = arena.superblock_bytes / expert_blob_bytes;
        let needed_sbs = if slots_per_sb >= 1 {
            total_slots.div_ceil(slots_per_sb)
        } else {
            total_slots * expert_blob_bytes.div_ceil(arena.superblock_bytes)
        };
        if arena.free_blocks() < needed_sbs {
            return Err(KvError::Cuda(caldera_cuda::CudaError::OutOfArena));
        }

        let mut all_ptrs = Vec::with_capacity(total_slots);
        if slots_per_sb >= 1 {
            let mut cur_sb_ptr = 0u64;
            let mut used_in_sb = slots_per_sb;
            for _ in 0..total_slots {
                if used_in_sb == slots_per_sb {
                    let (_, ptr) = arena.alloc_expert_block()?;
                    cur_sb_ptr = ptr;
                    used_in_sb = 0;
                }
                all_ptrs.push(cur_sb_ptr + (used_in_sb * expert_blob_bytes) as u64);
                used_in_sb += 1;
            }
        } else {
            let sbs_per_slot = expert_blob_bytes.div_ceil(arena.superblock_bytes);
            for _ in 0..total_slots {
                let mut prev_idx: Option<usize> = None;
                let mut base_ptr = 0u64;
                for s in 0..sbs_per_slot {
                    let (idx, ptr) = arena.alloc_expert_block()?;
                    if s == 0 {
                        base_ptr = ptr;
                    } else if prev_idx.is_some_and(|p| idx != p + 1) {
                        return Err(KvError::ArenaMismatch);
                    }
                    prev_idx = Some(idx);
                }
                all_ptrs.push(base_ptr);
            }
        }

        let n_layers = self.layers.len();
        let target_caps: Vec<usize> = self.layers.iter().map(|c| c.num_slots()).collect();
        let mut layer_ptrs: Vec<Vec<CuDevicePtr>> = target_caps
            .iter()
            .map(|&cap| Vec::with_capacity(cap))
            .collect();
        for ptr in all_ptrs {
            let mut best_layer: Option<usize> = None;
            let mut best_w = 0u128;
            let mut best_den = 1u128;
            for l in 0..n_layers {
                if layer_ptrs[l].len() >= target_caps[l] {
                    continue;
                }
                let w = weights.get(l).copied().unwrap_or(1).max(1) as u128;
                let den = (layer_ptrs[l].len() as u128) + 1;
                let better = match best_layer {
                    None => true,
                    Some(prev_l) => {
                        let lhs = w * best_den;
                        let rhs = best_w * den;
                        lhs > rhs || (lhs == rhs && (w > best_w || (w == best_w && l < prev_l)))
                    }
                };
                if better {
                    best_layer = Some(l);
                    best_w = w;
                    best_den = den;
                }
            }
            if let Some(l) = best_layer {
                layer_ptrs[l].push(ptr);
            }
        }

        for (layer, ptrs) in layer_ptrs.into_iter().enumerate() {
            self.bind_layer_slot_ptrs(layer, ptrs, expert_blob_bytes)?;
        }
        Ok(needed_sbs)
    }

    pub fn grow_striped_slots_from_arena(
        &mut self,
        arena: &mut TwoSidedSuperblockArena,
        blocks_to_add: usize,
        weights: &[u32],
    ) -> Result<usize, KvError> {
        assert_arena_invariants(arena)?;
        if blocks_to_add == 0
            || self.expert_blob_bytes == 0
            || arena.superblock_bytes == 0
            || arena.free_blocks() == 0
        {
            return Ok(0);
        }
        let max_add_slots: usize = self
            .layers
            .iter()
            .map(|c| self.num_experts.saturating_sub(c.num_slots()))
            .sum();
        if max_add_slots == 0 {
            return Ok(0);
        }
        let slots_per_sb = arena.superblock_bytes / self.expert_blob_bytes;
        let avail_sbs = blocks_to_add.min(arena.free_blocks());
        let mut added_sbs = 0usize;
        let mut new_ptrs = Vec::new();
        if slots_per_sb >= 1 {
            let need_sbs = max_add_slots.div_ceil(slots_per_sb).min(avail_sbs);
            new_ptrs.reserve((need_sbs * slots_per_sb).min(max_add_slots));
            for _ in 0..need_sbs {
                let (_, base) = arena.alloc_expert_block()?;
                added_sbs += 1;
                for s in 0..slots_per_sb {
                    if new_ptrs.len() >= max_add_slots {
                        break;
                    }
                    new_ptrs.push(base + (s * self.expert_blob_bytes) as u64);
                }
            }
        } else {
            let sbs_per_slot = self.expert_blob_bytes.div_ceil(arena.superblock_bytes);
            let can_slots = (avail_sbs / sbs_per_slot).min(max_add_slots);
            new_ptrs.reserve(can_slots);
            for _ in 0..can_slots {
                let mut prev_idx: Option<usize> = None;
                let mut base_ptr = 0u64;
                for s in 0..sbs_per_slot {
                    let (idx, ptr) = arena.alloc_expert_block()?;
                    if s == 0 {
                        base_ptr = ptr;
                    } else if prev_idx.is_some_and(|p| idx != p + 1) {
                        return Err(KvError::ArenaMismatch);
                    }
                    prev_idx = Some(idx);
                    added_sbs += 1;
                }
                new_ptrs.push(base_ptr);
            }
        }

        let n_layers = self.layers.len();
        for ptr in new_ptrs {
            let any_pos_room = (0..n_layers).any(|l| {
                self.layers[l].num_slots() < self.num_experts
                    && weights.get(l).copied().unwrap_or(1) > 0
            });
            let mut best_layer: Option<usize> = None;
            let mut best_w = 0u128;
            let mut best_den = 1u128;
            for l in 0..n_layers {
                let cur = self.layers[l].num_slots();
                if cur >= self.num_experts {
                    continue;
                }
                let raw_w = weights.get(l).copied().unwrap_or(1);
                if any_pos_room && raw_w == 0 {
                    continue;
                }
                let w = raw_w.max(1) as u128;
                let den = (cur as u128) + 1;
                let better = match best_layer {
                    None => true,
                    Some(prev_l) => {
                        let lhs = w * best_den;
                        let rhs = best_w * den;
                        lhs > rhs || (lhs == rhs && (w > best_w || (w == best_w && l < prev_l)))
                    }
                };
                if better {
                    best_layer = Some(l);
                    best_w = w;
                    best_den = den;
                }
            }
            if let Some(l) = best_layer
                && self.layers[l].extend_slots(1) == 1
            {
                self.slot_ptrs[l].push(ptr);
                self.slot_pending[l].push(false);
            }
        }
        Ok(added_sbs)
    }

    pub fn record_step<S: AsRef<[usize]>>(
        &mut self,
        layer_experts: &[S],
    ) -> (usize, usize, Vec<LayerPromotionOp>) {
        let mut total_hits = 0usize;
        let mut total_misses = 0usize;
        let mut promotions = Vec::new();

        for (layer_idx, experts) in layer_experts.iter().enumerate().take(self.layers.len()) {
            let cache = &mut self.layers[layer_idx];
            let mut layer_hits = 0usize;
            let mut layer_misses = 0usize;
            let mut layer_promos = 0usize;
            for &expert_id in experts.as_ref() {
                if cache.lookup(expert_id).is_some() {
                    layer_hits += 1;
                } else {
                    layer_misses += 1;
                    if let Some((op, evicted)) =
                        cache.consider_promote_with_mask(expert_id, &self.slot_pending[layer_idx])
                    {
                        if let Some(old_id) = evicted {
                            self.vram_table[layer_idx][old_id] = 0;
                        }
                        let ptr = self.slot_ptrs[layer_idx][op.slot];
                        if ptr != 0 {
                            self.vram_table[layer_idx][op.expert_id] = ptr;
                        }
                        layer_promos += 1;
                        promotions.push(LayerPromotionOp {
                            layer: layer_idx,
                            slot: op.slot,
                            expert_id: op.expert_id,
                        });
                    }
                }
            }
            self.layer_stats[layer_idx].record(layer_hits, layer_misses, layer_promos, true);
            total_hits += layer_hits;
            total_misses += layer_misses;
        }

        for cache in &mut self.layers {
            cache.end_token();
        }
        self.total_stats
            .record(total_hits, total_misses, promotions.len(), true);
        (total_hits, total_misses, promotions)
    }

    pub fn record_step_async<S: AsRef<[usize]>>(
        &mut self,
        layer_experts: &[S],
    ) -> (usize, usize, Vec<AsyncPromotionOp>) {
        self.record_step_async_capped(layer_experts, usize::MAX)
    }

    pub fn record_step_async_capped<S: AsRef<[usize]>>(
        &mut self,
        layer_experts: &[S],
        max_promotions: usize,
    ) -> (usize, usize, Vec<AsyncPromotionOp>) {
        self.record_step_async_tokens(layer_experts, 1, max_promotions)
    }

    pub fn default_decode_promo_cap(tokens: usize) -> usize {
        K_CLAIMS_PER_ROW.saturating_mul(tokens.max(1))
    }

    pub fn seed_from_profile(&mut self, ranked_pairs: &[(usize, usize)]) -> Vec<SeededSlot> {
        let n_layers = self.layers.len();
        let mut per_layer: Vec<Vec<usize>> = vec![Vec::new(); n_layers];
        for &(layer, expert_id) in ranked_pairs {
            if layer < n_layers && expert_id < self.num_experts {
                per_layer[layer].push(expert_id);
            }
        }
        self.seed_from_layer_profiles(&per_layer)
    }

    pub fn seed_from_layer_profiles<S: AsRef<[usize]>>(
        &mut self,
        per_layer_ranked: &[S],
    ) -> Vec<SeededSlot> {
        self.promotion_queue.clear();
        let n_layers = self.layers.len();
        let mut out = Vec::with_capacity(self.total_slots());
        for layer in 0..n_layers {
            let ranked = per_layer_ranked
                .get(layer)
                .map(AsRef::as_ref)
                .unwrap_or(&[]);
            let assigned = self.layers[layer].seed_experts(ranked);
            self.slot_pending[layer].fill(false);
            self.vram_table[layer].fill(0);
            for (slot, expert_id) in assigned {
                let ptr = self.slot_ptrs[layer].get(slot).copied().unwrap_or(0);
                if ptr != 0 {
                    self.vram_table[layer][expert_id] = ptr;
                }
                out.push(SeededSlot {
                    layer,
                    slot,
                    expert_id,
                    dst_device_ptr: ptr,
                });
            }
        }
        out
    }

    pub fn seed_deterministic_fallback(&mut self) -> Vec<SeededSlot> {
        let empty: [&[usize]; 0] = [];
        self.seed_from_layer_profiles(&empty)
    }

    pub fn seeded_slots(&self) -> Vec<SeededSlot> {
        let mut out = Vec::with_capacity(self.total_slots());
        for (layer, cache) in self.layers.iter().enumerate() {
            for slot in 0..cache.num_slots() {
                if let Some(expert_id) = cache.exp_in_slot(slot) {
                    let ptr = self.slot_ptrs[layer].get(slot).copied().unwrap_or(0);
                    out.push(SeededSlot {
                        layer,
                        slot,
                        expert_id,
                        dst_device_ptr: ptr,
                    });
                }
            }
        }
        out
    }

    pub fn record_step_async_tokens<S: AsRef<[usize]>>(
        &mut self,
        layer_experts: &[S],
        tokens: usize,
        max_promotions: usize,
    ) -> (usize, usize, Vec<AsyncPromotionOp>) {
        let phase = if tokens <= 8 {
            CachePhase::Decode
        } else {
            CachePhase::Prefill
        };
        self.record_step_async_tokens_with_phase(layer_experts, tokens, max_promotions, phase)
    }

    pub fn record_step_rows_async<S: AsRef<[usize]>>(
        &mut self,
        layer_experts: &[S],
        top_k: usize,
        row_kept: &[bool],
        max_promotions: usize,
        phase: CachePhase,
    ) -> (usize, usize, Vec<AsyncPromotionOp>) {
        let kept_tokens = row_kept.iter().filter(|&&k| k).count();
        if kept_tokens == 0 || top_k == 0 {
            return (0, 0, Vec::new());
        }
        let n_layers = layer_experts.len().min(self.layers.len());
        let mut filtered: Vec<Vec<usize>> = Vec::with_capacity(n_layers);
        for experts_ref in layer_experts.iter().take(n_layers) {
            let experts = experts_ref.as_ref();
            let avail_rows = row_kept.len().min(experts.len() / top_k);
            let mut layer_kept = Vec::with_capacity(kept_tokens * top_k);
            for (r, &kept) in row_kept.iter().enumerate().take(avail_rows) {
                if kept {
                    layer_kept.extend_from_slice(&experts[r * top_k..(r + 1) * top_k]);
                }
            }
            filtered.push(layer_kept);
        }
        self.record_step_async_tokens_with_phase(&filtered, kept_tokens, max_promotions, phase)
    }

    pub fn stamp_kept_rows<S: AsRef<[usize]>>(
        &mut self,
        layer_experts: &[S],
        top_k: usize,
        row_kept: &[bool],
    ) {
        if top_k == 0 {
            return;
        }
        let n_layers = layer_experts.len().min(self.layers.len());
        for (layer_idx, experts_ref) in layer_experts.iter().enumerate().take(n_layers) {
            let experts = experts_ref.as_ref();
            let avail_rows = row_kept.len().min(experts.len() / top_k);
            let cache = &mut self.layers[layer_idx];
            for (r, &kept) in row_kept.iter().enumerate().take(avail_rows) {
                if !kept {
                    continue;
                }
                for &expert_id in &experts[r * top_k..(r + 1) * top_k] {
                    cache.stamp_resident(expert_id);
                }
            }
        }
    }

    pub fn record_step_async_tokens_with_phase<S: AsRef<[usize]>>(
        &mut self,
        layer_experts: &[S],
        tokens: usize,
        max_promotions: usize,
        phase: CachePhase,
    ) -> (usize, usize, Vec<AsyncPromotionOp>) {
        let tok_u64 = (tokens.max(1)) as u64;
        if tok_u64 >= 32 {
            for cache in &mut self.layers {
                cache.advance_tokens(tok_u64);
            }
        }
        let mut total_hits = 0usize;
        let mut total_misses = 0usize;
        let mut queued = Vec::new();
        let n_layers = layer_experts.len().min(self.layers.len());
        let start_layer = if n_layers > 0 {
            self.promo_layer_cursor % n_layers
        } else {
            0
        };
        let mut last_promoted_layer = start_layer;

        for offset in 0..n_layers {
            let layer_idx = (start_layer + offset) % n_layers;
            let experts = layer_experts[layer_idx].as_ref();
            let cache = &mut self.layers[layer_idx];
            let mut layer_hits = 0usize;
            let mut layer_misses = 0usize;
            let mut layer_promos = 0usize;
            if tok_u64 > 4 {
                let mut seen_miss = vec![false; self.num_experts];
                let mut unique_misses = Vec::new();
                for &expert_id in experts {
                    if let Some(slot) = cache.lookup(expert_id) {
                        if self.slot_pending[layer_idx]
                            .get(slot)
                            .copied()
                            .unwrap_or(false)
                        {
                            layer_misses += 1;
                        } else {
                            layer_hits += 1;
                        }
                    } else {
                        layer_misses += 1;
                        if expert_id < self.num_experts && !seen_miss[expert_id] {
                            seen_miss[expert_id] = true;
                            unique_misses.push(expert_id);
                        }
                    }
                }
                if queued.len() < max_promotions && !unique_misses.is_empty() {
                    unique_misses.sort_unstable_by(|&a, &b| {
                        cache.freq(b).cmp(&cache.freq(a)).then(a.cmp(&b))
                    });
                    for expert_id in unique_misses {
                        if queued.len() >= max_promotions {
                            break;
                        }
                        if let Some((op, evicted)) = cache
                            .consider_promote_with_mask(expert_id, &self.slot_pending[layer_idx])
                        {
                            if let Some(old_id) = evicted {
                                self.vram_table[layer_idx][old_id] = 0;
                            }
                            self.vram_table[layer_idx][op.expert_id] = 0;
                            self.slot_pending[layer_idx][op.slot] = true;
                            let async_op = AsyncPromotionOp {
                                seq: self.next_promo_seq,
                                layer: layer_idx,
                                slot: op.slot,
                                expert_id: op.expert_id,
                                evicted_expert_id: evicted,
                                dst_device_ptr: self.slot_ptrs[layer_idx][op.slot],
                                byte_len: self.expert_blob_bytes,
                                d2h_bytes: 0,
                            };
                            self.next_promo_seq += 1;
                            self.promotion_queue.push_back(async_op);
                            queued.push(async_op);
                            layer_promos += 1;
                            last_promoted_layer = layer_idx;
                        }
                    }
                }
            } else {
                for &expert_id in experts {
                    if let Some(slot) = cache.lookup(expert_id) {
                        if self.slot_pending[layer_idx]
                            .get(slot)
                            .copied()
                            .unwrap_or(false)
                        {
                            layer_misses += 1;
                        } else {
                            layer_hits += 1;
                        }
                    } else {
                        layer_misses += 1;
                        if queued.len() < max_promotions
                            && let Some((op, evicted)) = cache.consider_promote_with_mask(
                                expert_id,
                                &self.slot_pending[layer_idx],
                            )
                        {
                            if let Some(old_id) = evicted {
                                self.vram_table[layer_idx][old_id] = 0;
                            }
                            self.vram_table[layer_idx][op.expert_id] = 0;
                            self.slot_pending[layer_idx][op.slot] = true;
                            let async_op = AsyncPromotionOp {
                                seq: self.next_promo_seq,
                                layer: layer_idx,
                                slot: op.slot,
                                expert_id: op.expert_id,
                                evicted_expert_id: evicted,
                                dst_device_ptr: self.slot_ptrs[layer_idx][op.slot],
                                byte_len: self.expert_blob_bytes,
                                d2h_bytes: 0,
                            };
                            self.next_promo_seq += 1;
                            self.promotion_queue.push_back(async_op);
                            queued.push(async_op);
                            layer_promos += 1;
                            last_promoted_layer = layer_idx;
                        }
                    }
                }
            }
            self.layer_stats[layer_idx].record(layer_hits, layer_misses, layer_promos, true);
            if phase == CachePhase::Decode {
                self.decode_layer_stats[layer_idx].record(
                    layer_hits,
                    layer_misses,
                    layer_promos,
                    true,
                );
            }
            total_hits += layer_hits;
            total_misses += layer_misses;
        }
        if n_layers > 0 && !queued.is_empty() {
            self.promo_layer_cursor = (last_promoted_layer + 1) % n_layers;
        }

        if tok_u64 < 32 {
            for cache in &mut self.layers {
                cache.advance_tokens(tok_u64);
            }
        }
        self.total_stats
            .record(total_hits, total_misses, queued.len(), true);
        match phase {
            CachePhase::Decode => {
                self.decode_stats
                    .record(total_hits, total_misses, queued.len(), true);
            }
            CachePhase::Prefill => {
                self.prefill_stats
                    .record(total_hits, total_misses, queued.len(), true);
            }
        }
        (total_hits, total_misses, queued)
    }

    pub fn record_layer(
        &mut self,
        layer: usize,
        experts: &[usize],
    ) -> Result<(usize, usize, Vec<PromotionOp>), KvError> {
        let num_layers = self.layers.len();
        let cache = self
            .layers
            .get_mut(layer)
            .ok_or(KvError::InvalidLayer { layer, num_layers })?;
        let mut hits = 0usize;
        let mut misses = 0usize;
        let mut promos = Vec::new();
        for &expert_id in experts {
            if cache.lookup(expert_id).is_some() {
                hits += 1;
            } else {
                misses += 1;
                if let Some((op, evicted)) =
                    cache.consider_promote_with_mask(expert_id, &self.slot_pending[layer])
                {
                    if let Some(old_id) = evicted {
                        self.vram_table[layer][old_id] = 0;
                    }
                    let ptr = self.slot_ptrs[layer][op.slot];
                    if ptr != 0 {
                        self.vram_table[layer][op.expert_id] = ptr;
                    }
                    promos.push(op);
                }
            }
        }
        self.layer_stats[layer].record(hits, misses, promos.len(), false);
        self.total_stats.record(hits, misses, promos.len(), false);
        Ok((hits, misses, promos))
    }

    pub fn record_layer_async_capped(
        &mut self,
        layer: usize,
        experts: &[usize],
        max_promotions: usize,
    ) -> Result<(usize, usize, Vec<AsyncPromotionOp>), KvError> {
        self.record_layer_async_capped_inner(layer, experts, max_promotions, false)
    }

    pub fn record_decode_layer_async_capped(
        &mut self,
        layer: usize,
        experts: &[usize],
        max_promotions: usize,
    ) -> Result<(usize, usize, Vec<AsyncPromotionOp>), KvError> {
        self.record_layer_async_capped_inner(layer, experts, max_promotions, true)
    }

    fn record_layer_async_capped_inner(
        &mut self,
        layer: usize,
        experts: &[usize],
        max_promotions: usize,
        record_decode: bool,
    ) -> Result<(usize, usize, Vec<AsyncPromotionOp>), KvError> {
        let num_layers = self.layers.len();
        let cache = self
            .layers
            .get_mut(layer)
            .ok_or(KvError::InvalidLayer { layer, num_layers })?;
        let mut hits = 0usize;
        let mut misses = 0usize;
        let mut queued = Vec::new();
        for &expert_id in experts {
            if let Some(slot) = cache.lookup(expert_id) {
                if self.slot_pending[layer].get(slot).copied().unwrap_or(false) {
                    misses += 1;
                } else {
                    hits += 1;
                }
            } else {
                misses += 1;
                if queued.len() < max_promotions
                    && let Some((op, evicted)) =
                        cache.consider_promote_with_mask(expert_id, &self.slot_pending[layer])
                {
                    if let Some(old_id) = evicted {
                        self.vram_table[layer][old_id] = 0;
                    }
                    self.vram_table[layer][op.expert_id] = 0;
                    self.slot_pending[layer][op.slot] = true;
                    let async_op = AsyncPromotionOp {
                        seq: self.next_promo_seq,
                        layer,
                        slot: op.slot,
                        expert_id: op.expert_id,
                        evicted_expert_id: evicted,
                        dst_device_ptr: self.slot_ptrs[layer][op.slot],
                        byte_len: self.expert_blob_bytes,
                        d2h_bytes: 0,
                    };
                    self.next_promo_seq += 1;
                    self.promotion_queue.push_back(async_op);
                    queued.push(async_op);
                }
            }
        }
        self.layer_stats[layer].record(hits, misses, queued.len(), false);
        if record_decode {
            self.decode_layer_stats[layer].record(hits, misses, queued.len(), false);
        }
        self.total_stats.record(hits, misses, queued.len(), false);
        Ok((hits, misses, queued))
    }

    pub fn end_step(&mut self) {
        for (cache, stat) in self.layers.iter_mut().zip(self.layer_stats.iter_mut()) {
            cache.end_token();
            stat.steps += 1;
        }
        self.total_stats.steps += 1;
    }

    pub fn pending_promotions(&self) -> &VecDeque<AsyncPromotionOp> {
        &self.promotion_queue
    }

    pub fn drain_pending_promotions(&mut self) -> Vec<AsyncPromotionOp> {
        self.promotion_queue.drain(..).collect()
    }

    pub fn complete_promotion(&mut self, op: &AsyncPromotionOp) -> Result<(), KvError> {
        let num_layers = self.layers.len();
        let cache = self.layers.get(op.layer).ok_or(KvError::InvalidLayer {
            layer: op.layer,
            num_layers,
        })?;
        if op.slot >= cache.num_slots() || op.expert_id >= self.num_experts {
            return Err(KvError::InvalidSlotSize(op.slot));
        }
        self.slot_pending[op.layer][op.slot] = false;
        if cache.exp_in_slot(op.slot) == Some(op.expert_id) && op.dst_device_ptr != 0 {
            self.vram_table[op.layer][op.expert_id] = op.dst_device_ptr;
        }
        Ok(())
    }

    pub fn abort_promotion(&mut self, op: &AsyncPromotionOp) {
        self.promotion_queue.retain(|q| q.seq != op.seq);
        if let Some(pend) = self.slot_pending.get_mut(op.layer)
            && let Some(flag) = pend.get_mut(op.slot)
        {
            *flag = false;
        }
        let is_unresident = self
            .vram_table
            .get(op.layer)
            .and_then(|tab| tab.get(op.expert_id))
            .copied()
            .unwrap_or(0)
            == 0;
        if is_unresident && let Some(cache) = self.layers.get_mut(op.layer) {
            cache.clear_slot_if_expert(op.slot, op.expert_id);
        }
    }

    pub fn flush_promotions_with<F>(&mut self, mut copy_fn: F) -> Result<usize, KvError>
    where
        F: FnMut(&AsyncPromotionOp) -> Result<(), KvError>,
    {
        let mut count = 0usize;
        while let Some(op) = self.promotion_queue.pop_front() {
            if let Err(e) = copy_fn(&op) {
                self.abort_promotion(&op);
                return Err(e);
            }
            self.complete_promotion(&op)?;
            count += 1;
        }
        Ok(count)
    }

    pub fn vram_slot_ptr(&self, layer: usize, expert_id: usize) -> CuDevicePtr {
        self.vram_table
            .get(layer)
            .and_then(|row| row.get(expert_id))
            .copied()
            .unwrap_or(0)
    }

    pub fn layer_vram_table(&self, layer: usize) -> Option<&[CuDevicePtr]> {
        self.vram_table.get(layer).map(Vec::as_slice)
    }

    pub fn flat_vram_table(&self) -> Vec<CuDevicePtr> {
        let mut out = Vec::with_capacity(self.layers.len() * self.num_experts);
        for row in &self.vram_table {
            out.extend_from_slice(row);
        }
        out
    }

    pub fn total_d2h_swap_bytes(&self) -> u64 {
        self.total_d2h_swap_bytes
    }

    pub fn expert_blob_bytes(&self) -> usize {
        self.expert_blob_bytes
    }

    pub fn peek_slot(&self, layer: usize, expert_id: usize) -> Option<usize> {
        self.layers.get(layer)?.peek_slot(expert_id)
    }

    pub fn telemetry(&self) -> ExpertCacheTelemetry {
        self.total_stats.snapshot()
    }

    pub fn decode_telemetry(&self) -> ExpertCacheTelemetry {
        self.decode_stats.snapshot()
    }

    pub fn prefill_telemetry(&self) -> ExpertCacheTelemetry {
        self.prefill_stats.snapshot()
    }

    pub fn layer_telemetry(&self, layer: usize) -> Option<ExpertCacheTelemetry> {
        self.layer_stats.get(layer).map(|s| s.snapshot())
    }

    pub fn decode_layer_telemetry(&self, layer: usize) -> Option<ExpertCacheTelemetry> {
        self.decode_layer_stats.get(layer).map(|s| s.snapshot())
    }

    pub fn reset_telemetry(&mut self) {
        self.total_stats = TelemetryAccumulator::default();
        self.decode_stats = TelemetryAccumulator::default();
        self.prefill_stats = TelemetryAccumulator::default();
        for stat in &mut self.layer_stats {
            *stat = TelemetryAccumulator::default();
        }
        for stat in &mut self.decode_layer_stats {
            *stat = TelemetryAccumulator::default();
        }
    }

    pub fn expert_freq(&self, layer: usize, expert_id: usize) -> u16 {
        self.layers
            .get(layer)
            .map(|c| c.freq(expert_id))
            .unwrap_or(0)
    }

    pub fn slot_last_use(&self, layer: usize, slot: usize) -> Option<u64> {
        self.layers.get(layer)?.last_use_of_slot(slot)
    }

    pub fn reset_freq_zero(&mut self) {
        for cache in &mut self.layers {
            cache.reset_freq_zero();
        }
    }

    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    pub fn num_experts(&self) -> usize {
        self.num_experts
    }

    pub fn layer_slots(&self, layer: usize) -> Option<usize> {
        self.layers.get(layer).map(|c| c.num_slots())
    }

    pub fn is_layer_all_resident(&self, layer: usize) -> bool {
        let Some(cache) = self.layers.get(layer) else {
            return false;
        };
        if cache.num_slots() < self.num_experts {
            return false;
        }
        self.vram_table
            .get(layer)
            .is_some_and(|tab| tab.len() == self.num_experts && tab.iter().all(|&p| p != 0))
            && self
                .slot_pending
                .get(layer)
                .is_some_and(|pend| pend.iter().all(|&p| !p))
    }

    pub fn total_slots(&self) -> usize {
        self.layers.iter().map(|c| c.num_slots()).sum()
    }

    pub fn set_initial_slot_freq(&mut self, freq: u16) {
        for cache in &mut self.layers {
            cache.set_initial_slot_freq(freq);
        }
    }

    pub fn set_promote_margin(&mut self, margin: u16) {
        for cache in &mut self.layers {
            cache.set_promote_margin(margin);
        }
    }

    pub fn set_max_freq(&mut self, max_freq: u16) {
        for cache in &mut self.layers {
            cache.set_max_freq(max_freq);
        }
    }

    pub fn set_decay_period(&mut self, decay_period: u64) {
        for cache in &mut self.layers {
            cache.set_decay_period(decay_period);
        }
    }

    pub fn plan_shrink_migrations(
        &self,
        arena: &TwoSidedSuperblockArena,
        blocks_to_free: usize,
    ) -> Vec<ShrinkMigration> {
        if blocks_to_free == 0 || arena.expert_hi == 0 || self.expert_blob_bytes == 0 {
            return Vec::new();
        }
        let free_n = blocks_to_free.min(arena.expert_hi);
        let new_expert_hi = arena.expert_hi - free_n;
        let cutoff_ptr = arena.block_ptr(new_expert_hi);
        let blob = self.expert_blob_bytes as u64;
        let mut out = Vec::new();

        for layer in 0..self.layers.len() {
            let cache = &self.layers[layer];
            let num_slots = cache.num_slots();
            let keep = self.slot_ptrs[layer]
                .iter()
                .take_while(|&&p| p == 0 || p.saturating_add(blob) <= cutoff_ptr)
                .count();
            if keep == 0 || keep >= num_slots {
                continue;
            }

            let mut hot_tail: Vec<(usize, CuDevicePtr, usize, u16, u64)> = Vec::new();
            for src_slot in keep..num_slots {
                if self.slot_pending[layer]
                    .get(src_slot)
                    .copied()
                    .unwrap_or(false)
                {
                    continue;
                }
                let src_ptr = self.slot_ptrs[layer].get(src_slot).copied().unwrap_or(0);
                if src_ptr == 0 {
                    continue;
                }
                let Some(hot_eid) = cache.exp_in_slot(src_slot) else {
                    continue;
                };
                if self.vram_table[layer].get(hot_eid).copied().unwrap_or(0) != src_ptr {
                    continue;
                }
                let f = cache.freq(hot_eid);
                let lu = cache.last_use_of_slot(src_slot).unwrap_or(0);
                hot_tail.push((src_slot, src_ptr, hot_eid, f, lu));
            }
            if hot_tail.is_empty() {
                continue;
            }
            hot_tail.sort_unstable_by(|a, b| {
                b.3.cmp(&a.3)
                    .then_with(|| b.4.cmp(&a.4))
                    .then_with(|| a.0.cmp(&b.0))
            });

            let mut cold_kept: Vec<(usize, CuDevicePtr, Option<usize>, u16, u64)> = Vec::new();
            for dst_slot in 0..keep {
                if self.slot_pending[layer]
                    .get(dst_slot)
                    .copied()
                    .unwrap_or(false)
                {
                    continue;
                }
                let dst_ptr = self.slot_ptrs[layer].get(dst_slot).copied().unwrap_or(0);
                if dst_ptr == 0 {
                    continue;
                }
                let cold_eid = cache.exp_in_slot(dst_slot);
                let f = cold_eid.map(|e| cache.freq(e)).unwrap_or(0);
                let lu = if cold_eid.is_some() {
                    cache.last_use_of_slot(dst_slot).unwrap_or(0)
                } else {
                    0
                };
                cold_kept.push((dst_slot, dst_ptr, cold_eid, f, lu));
            }
            if cold_kept.is_empty() {
                continue;
            }
            cold_kept.sort_unstable_by(|a, b| {
                b.2.is_none()
                    .cmp(&a.2.is_none())
                    .then_with(|| a.3.cmp(&b.3))
                    .then_with(|| a.4.cmp(&b.4))
                    .then_with(|| a.0.cmp(&b.0))
            });

            for (hot, cold) in hot_tail.into_iter().zip(cold_kept) {
                let (src_slot, src_ptr, hot_eid, hot_f, _) = hot;
                let (dst_slot, dst_ptr, cold_eid, cold_f, _) = cold;
                if cold_eid.is_some() && hot_f <= cold_f {
                    break;
                }
                out.push(ShrinkMigration {
                    layer,
                    src_slot,
                    dst_slot,
                    src_ptr,
                    dst_ptr,
                    hot_eid,
                    cold_eid,
                });
            }
        }
        out
    }

    pub fn commit_shrink_migrations(&mut self, migrations: &[ShrinkMigration]) {
        for m in migrations {
            if m.layer >= self.layers.len() {
                continue;
            }
            let num_slots = self.layers[m.layer].num_slots();
            if m.src_slot >= num_slots || m.dst_slot >= num_slots || m.src_slot == m.dst_slot {
                continue;
            }
            if self.slot_pending[m.layer][m.src_slot] || self.slot_pending[m.layer][m.dst_slot] {
                continue;
            }
            if self.layers[m.layer].exp_in_slot(m.src_slot) != Some(m.hot_eid)
                || self.layers[m.layer].exp_in_slot(m.dst_slot) != m.cold_eid
            {
                continue;
            }
            if let Some((hot_eid, evicted)) =
                self.layers[m.layer].migrate_slot(m.src_slot, m.dst_slot)
            {
                if let Some(ce) = evicted {
                    self.vram_table[m.layer][ce] = 0;
                }
                self.vram_table[m.layer][hot_eid] = m.dst_ptr;
            }
        }
    }

    pub fn refill_empty_slots_plan(&mut self, max_per_layer: usize) -> Vec<SeededSlot> {
        let empty: [&[usize]; 0] = [];
        self.refill_empty_slots_plan_with_ranked(max_per_layer, &empty)
    }

    pub fn refill_empty_slots_plan_with_ranked<S: AsRef<[usize]>>(
        &mut self,
        max_per_layer: usize,
        per_layer_ranked: &[S],
    ) -> Vec<SeededSlot> {
        if max_per_layer == 0 || self.num_experts == 0 {
            return Vec::new();
        }
        let mut out = Vec::new();
        for layer in 0..self.layers.len() {
            let num_slots = self.layers[layer].num_slots();
            let mut empty_slots: Vec<(usize, CuDevicePtr)> = Vec::new();
            for s in 0..num_slots {
                if empty_slots.len() >= max_per_layer {
                    break;
                }
                let ptr = self.slot_ptrs[layer].get(s).copied().unwrap_or(0);
                if ptr != 0
                    && !self.slot_pending[layer].get(s).copied().unwrap_or(false)
                    && self.layers[layer].exp_in_slot(s).is_none()
                {
                    empty_slots.push((s, ptr));
                }
            }
            if empty_slots.is_empty() {
                continue;
            }

            let need = empty_slots.len();
            let mut blocked = vec![false; self.num_experts];
            for s in 0..num_slots {
                if let Some(eid) = self.layers[layer].exp_in_slot(s)
                    && eid < self.num_experts
                {
                    blocked[eid] = true;
                }
            }
            for op in &self.promotion_queue {
                if op.layer == layer && op.expert_id < self.num_experts {
                    blocked[op.expert_id] = true;
                }
            }

            let mut warm: Vec<(u16, usize)> = Vec::new();
            for (eid, &is_blocked) in blocked.iter().enumerate() {
                if !is_blocked {
                    let f = self.layers[layer].freq(eid);
                    if f > 0 {
                        warm.push((f, eid));
                    }
                }
            }
            warm.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

            let mut chosen: Vec<usize> = Vec::with_capacity(need);
            for (_, eid) in warm {
                if chosen.len() >= need {
                    break;
                }
                blocked[eid] = true;
                chosen.push(eid);
            }
            if chosen.len() < need
                && let Some(ranked) = per_layer_ranked.get(layer)
            {
                for &eid in ranked.as_ref() {
                    if chosen.len() >= need {
                        break;
                    }
                    if eid < self.num_experts && !blocked[eid] {
                        blocked[eid] = true;
                        chosen.push(eid);
                    }
                }
            }
            if chosen.len() < need {
                for (eid, is_blocked) in blocked.iter_mut().enumerate() {
                    if chosen.len() >= need {
                        break;
                    }
                    if !*is_blocked {
                        *is_blocked = true;
                        chosen.push(eid);
                    }
                }
            }

            for ((slot, ptr), expert_id) in empty_slots.into_iter().zip(chosen) {
                if self.layers[layer].assign_empty_slot(slot, expert_id) {
                    self.vram_table[layer][expert_id] = ptr;
                    out.push(SeededSlot {
                        layer,
                        slot,
                        expert_id,
                        dst_device_ptr: ptr,
                    });
                }
            }
        }
        out
    }

    pub fn clear_refilled_slot(&mut self, slot: &SeededSlot) {
        if slot.layer < self.layers.len() {
            if slot.expert_id < self.num_experts {
                self.vram_table[slot.layer][slot.expert_id] = 0;
            }
            self.layers[slot.layer].clear_slot_if_expert(slot.slot, slot.expert_id);
        }
    }

    pub fn shrink_top_superblocks(
        &mut self,
        arena: &mut TwoSidedSuperblockArena,
        blocks_to_free: usize,
    ) -> usize {
        assert!(
            arena.expert_hi <= arena.kv_lo && arena.kv_lo <= arena.total_blocks,
            "arena invariant violated during expert shrink"
        );
        if blocks_to_free == 0 || arena.expert_hi == 0 {
            return 0;
        }
        let free_n = blocks_to_free.min(arena.expert_hi);
        let new_expert_hi = arena.expert_hi - free_n;
        let cutoff_ptr = arena.block_ptr(new_expert_hi);
        let blob = self.expert_blob_bytes as u64;
        for layer in 0..self.layers.len() {
            let keep = self.slot_ptrs[layer]
                .iter()
                .take_while(|&&p| p == 0 || p.saturating_add(blob) <= cutoff_ptr)
                .count();
            if keep < self.layers[layer].num_slots() {
                let evicted = self.layers[layer].truncate_slots(keep);
                for eid in evicted {
                    self.vram_table[layer][eid] = 0;
                }
                self.slot_ptrs[layer].truncate(keep);
                self.slot_pending[layer].truncate(keep);
            }
        }
        arena.expert_hi = new_expert_hi;
        self.promotion_queue.retain(|op| {
            op.layer < self.layers.len() && op.slot < self.layers[op.layer].num_slots()
        });
        free_n
    }
}
