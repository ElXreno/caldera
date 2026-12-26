#![forbid(unsafe_code)]

mod allocator;
mod cache_bank;
pub mod checkpoint_pool;
pub mod schema;

use caldera_cuda::CudaError;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use thiserror::Error;

pub use allocator::{
    GdpCheckpointMeta, GdpCheckpointPool, KvPageLayout, KvPageLease, MAX_KV_PAGE_BYTES,
    MIN_KV_PAGE_BYTES, MISTRAL5_GDP_CHECKPOINT_BYTES, MISTRAL5_SDSA_IDX_REGION_BYTES,
    MISTRAL5_SDSA_IDX_ROW_BYTES, MISTRAL5_SDSA_KV_REGION_BYTES, MISTRAL5_SDSA_KV_ROW_BYTES,
    MISTRAL5_SDSA_MAIN_LAYERS, MISTRAL5_SDSA_PAGE_BYTES, MISTRAL5_SDSA_TAIL_PAD_BYTES,
    MISTRAL5_SDSA_TOKENS_PER_PAGE, PagedKvAllocator, ParkedGdpCheckpointMeta, ParkedKvBlockMeta,
    assert_arena_invariants,
};
pub use cache_bank::{
    AsyncPromotionOp, CachePhase, ExpertCacheBank, ExpertCacheTelemetry, K_ADMIT_USES,
    K_CLAIMS_PER_ROW, K_LAYER_SLOT_WEIGHTS, K_VICTIM_HALF_LIFE, LayerPromotionOp,
    MISTRAL5_EXPERT_BLOB_BYTES, MISTRAL5_EXPERT_LAYERS, MISTRAL5_EXPERTS_PER_LAYER, SeededSlot,
    ShrinkMigration, allocate_weighted_slots,
};
pub use checkpoint_pool::{
    DEFAULT_CHECKPOINT_ALIGN_BYTES, ParkedStateCheckpointMeta, StateCheckpointHandle,
    StateCheckpointMeta, StateCheckpointPool,
};
pub use schema::{
    KvSlotKind, KvSlotSchema, RunningStateRegion, RunningStateSchema, combined_v3_schema_hash,
    schema_hex8, v3_ckpt_rel_path, v3_page_rel_path,
};

#[derive(Debug, Error)]
pub enum KvError {
    #[error("invalid kv page size {page_bytes} for superblock {superblock_bytes}")]
    InvalidPageSize {
        page_bytes: usize,
        superblock_bytes: usize,
    },
    #[error("invalid checkpoint slot size {0}")]
    InvalidSlotSize(usize),
    #[error("invalid schema: {0}")]
    InvalidSchema(String),
    #[error("arena base or superblock size does not match allocator")]
    ArenaMismatch,
    #[error(
        "arena invariant violated: expert_hi={expert_hi}, kv_lo={kv_lo}, total_blocks={total_blocks}"
    )]
    ArenaInvariantViolation {
        expert_hi: usize,
        kv_lo: usize,
        total_blocks: usize,
    },
    #[error("cuda arena error: {0}")]
    Cuda(#[from] CudaError),
    #[error("invalid kv page handle {0}")]
    InvalidPageHandle(u32),
    #[error("kv page handle {0} already freed")]
    DoubleFreePage(u32),
    #[error("kv page handle {0} refcount overflow")]
    RefcountOverflow(u32),
    #[error("out of gdp checkpoint slots")]
    OutOfCheckpoints,
    #[error("invalid gdp checkpoint handle {0}")]
    InvalidCheckpointHandle(u32),
    #[error("gdp checkpoint handle {0} already freed")]
    DoubleFreeCheckpoint(u32),
    #[error("checkpoint slot {0} is pinned")]
    PinnedCheckpoint(u32),
    #[error("prefix dag node not found")]
    MissingPrefixNode,
    #[error("layer {layer} out of range for bank with {num_layers} layers")]
    InvalidLayer { layer: usize, num_layers: usize },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BlockHash(pub [u8; 32]);

impl BlockHash {
    pub const ROOT: BlockHash = BlockHash([0u8; 32]);

    pub fn hash_bytes(data: &[u8]) -> [u8; 32] {
        *blake3::hash(data).as_bytes()
    }

    pub fn compute(
        parent: BlockHash,
        tokens: &[u32],
        model_id: &str,
        adapter_hash: &[u8; 32],
        abl_hash: &[u8; 32],
    ) -> Self {
        let mut hasher = blake3::Hasher::new();
        hasher.update(&parent.0);
        hasher.update(model_id.as_bytes());
        hasher.update(adapter_hash);
        hasher.update(abl_hash);
        for &t in tokens {
            hasher.update(&t.to_le_bytes());
        }
        Self(*hasher.finalize().as_bytes())
    }

    pub fn compute_prefixes(
        parent: BlockHash,
        tokens: &[u32],
        lengths_asc: &[usize],
        model_id: &str,
        adapter_hash: &[u8; 32],
        abl_hash: &[u8; 32],
    ) -> Vec<(usize, Self)> {
        let mut out = Vec::with_capacity(lengths_asc.len());
        if lengths_asc.is_empty() {
            return out;
        }
        let mut hasher = blake3::Hasher::new();
        hasher.update(&parent.0);
        hasher.update(model_id.as_bytes());
        hasher.update(adapter_hash);
        hasher.update(abl_hash);
        let mut prev = 0usize;
        for &len in lengths_asc {
            if len > tokens.len() || len < prev {
                continue;
            }
            for &t in &tokens[prev..len] {
                hasher.update(&t.to_le_bytes());
            }
            prev = len;
            out.push((len, Self(*hasher.clone().finalize().as_bytes())));
        }
        out
    }

    pub fn compute_page_chain(
        tokens: &[u32],
        page_tokens: usize,
        img_spans: &[(usize, usize, [u8; 32])],
        model_id: &str,
        adapter_hash: &[u8; 32],
        abl_hash: &[u8; 32],
    ) -> Vec<Self> {
        if page_tokens == 0 || tokens.len() < page_tokens {
            return Vec::new();
        }
        let n_pages = tokens.len() / page_tokens;
        let mut out = Vec::with_capacity(n_pages);
        let mut parent = Self::ROOT;
        for p in 0..n_pages {
            let start = p * page_tokens;
            let end = start + page_tokens;
            let mut hasher = blake3::Hasher::new();
            hasher.update(b"CALDERA_PAGE_V2");
            hasher.update(&parent.0);
            hasher.update(model_id.as_bytes());
            hasher.update(adapter_hash);
            hasher.update(abl_hash);
            for &t in &tokens[start..end] {
                hasher.update(&t.to_le_bytes());
            }
            for &(s, e, ref ih) in img_spans {
                if s < end && e > start {
                    hasher.update(&(s as u64).to_le_bytes());
                    hasher.update(&(e as u64).to_le_bytes());
                    hasher.update(ih);
                }
            }
            parent = Self(*hasher.finalize().as_bytes());
            out.push(parent);
        }
        out
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvPageHandle(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GdpCheckpointHandle(pub u32);

#[derive(Debug, Clone)]
pub struct PrefixNode {
    pub hash: BlockHash,
    pub parent: BlockHash,
    pub token_count: usize,
    pub kv_page: Option<KvPageHandle>,
    pub gdp_checkpoint: Option<GdpCheckpointHandle>,
    pub refcount: u32,
}

impl PrefixNode {
    pub fn sdsa_pages<'a>(&self, dag: &'a PrefixDag) -> Option<&'a [KvPageHandle]> {
        dag.sdsa_pages(self.hash)
    }
}

#[derive(Default)]
pub struct PrefixDag {
    nodes: HashMap<BlockHash, PrefixNode>,
    sdsa_pages: HashMap<BlockHash, Vec<KvPageHandle>>,
    overflow_sdsa_pages: HashMap<BlockHash, Vec<Vec<KvPageHandle>>>,
}

impl PrefixDag {
    pub fn insert(&mut self, node: PrefixNode) {
        self.nodes
            .entry(node.hash)
            .and_modify(|n| {
                assert!(n.refcount < u32::MAX, "prefix node refcount overflow");
                n.refcount += 1;
            })
            .or_insert(node);
    }

    pub fn insert_sdsa(
        &mut self,
        hash: BlockHash,
        parent: BlockHash,
        token_count: usize,
        pages: Vec<KvPageHandle>,
        gdp_checkpoint: Option<GdpCheckpointHandle>,
    ) {
        let first = pages.first().copied();
        match self.nodes.get_mut(&hash) {
            Some(existing) => {
                existing.refcount += 1;
                if existing.gdp_checkpoint.is_none() {
                    existing.gdp_checkpoint = gdp_checkpoint;
                }
                match self.sdsa_pages.entry(hash) {
                    std::collections::hash_map::Entry::Vacant(e) => {
                        existing.kv_page = first;
                        if !pages.is_empty() {
                            e.insert(pages);
                        }
                    }
                    std::collections::hash_map::Entry::Occupied(e) => {
                        if !pages.is_empty() && e.get() != &pages {
                            self.overflow_sdsa_pages
                                .entry(hash)
                                .or_default()
                                .push(pages);
                        }
                    }
                }
            }
            None => {
                self.nodes.insert(
                    hash,
                    PrefixNode {
                        hash,
                        parent,
                        token_count,
                        kv_page: first,
                        gdp_checkpoint,
                        refcount: 1,
                    },
                );
                if !pages.is_empty() {
                    self.sdsa_pages.insert(hash, pages);
                }
            }
        }
    }

    pub fn try_insert_sdsa(
        &mut self,
        hash: BlockHash,
        parent: BlockHash,
        token_count: usize,
        pages: Vec<KvPageHandle>,
        gdp_checkpoint: Option<GdpCheckpointHandle>,
    ) -> Result<(), Vec<KvPageHandle>> {
        let first = pages.first().copied();
        match self.nodes.get_mut(&hash) {
            Some(existing) => match self.sdsa_pages.entry(hash) {
                std::collections::hash_map::Entry::Occupied(_) => Err(pages),
                std::collections::hash_map::Entry::Vacant(e) => {
                    existing.refcount += 1;
                    existing.kv_page = first;
                    if existing.gdp_checkpoint.is_none() {
                        existing.gdp_checkpoint = gdp_checkpoint;
                    }
                    if !pages.is_empty() {
                        e.insert(pages);
                    }
                    Ok(())
                }
            },
            None => {
                self.nodes.insert(
                    hash,
                    PrefixNode {
                        hash,
                        parent,
                        token_count,
                        kv_page: first,
                        gdp_checkpoint,
                        refcount: 1,
                    },
                );
                if !pages.is_empty() {
                    self.sdsa_pages.insert(hash, pages);
                }
                Ok(())
            }
        }
    }

    pub fn set_sdsa_pages(
        &mut self,
        hash: BlockHash,
        pages: Vec<KvPageHandle>,
    ) -> Result<(), KvError> {
        let node = self
            .nodes
            .get_mut(&hash)
            .ok_or(KvError::MissingPrefixNode)?;
        node.kv_page = pages.first().copied();
        if let Some(prev) = self.sdsa_pages.insert(hash, pages)
            && !prev.is_empty()
            && self.sdsa_pages.get(&hash) != Some(&prev)
        {
            self.overflow_sdsa_pages.entry(hash).or_default().push(prev);
        }
        Ok(())
    }

    pub fn clear_sdsa_pages(&mut self, hash: BlockHash) -> Option<Vec<KvPageHandle>> {
        if let Some(node) = self.nodes.get_mut(&hash) {
            node.kv_page = None;
        }
        self.sdsa_pages.remove(&hash)
    }

    pub fn take_overflow_sdsa_pages(&mut self, hash: BlockHash) -> Vec<Vec<KvPageHandle>> {
        self.overflow_sdsa_pages.remove(&hash).unwrap_or_default()
    }

    pub fn sdsa_pages(&self, hash: BlockHash) -> Option<&[KvPageHandle]> {
        self.sdsa_pages.get(&hash).map(Vec::as_slice)
    }

    pub fn get(&self, hash: BlockHash) -> Option<&PrefixNode> {
        self.nodes.get(&hash)
    }

    pub fn get_mut(&mut self, hash: BlockHash) -> Option<&mut PrefixNode> {
        self.nodes.get_mut(&hash)
    }

    pub fn chain(&self, tip: BlockHash) -> Vec<&PrefixNode> {
        let mut out = Vec::new();
        let mut cur = tip;
        while cur != BlockHash::ROOT {
            if let Some(node) = self.nodes.get(&cur) {
                out.push(node);
                cur = node.parent;
            } else {
                break;
            }
        }
        out.reverse();
        out
    }

    pub fn fork_chain(&mut self, tip: BlockHash) -> Vec<BlockHash> {
        let mut chain = Vec::new();
        let mut cur = tip;
        while cur != BlockHash::ROOT {
            if let Some(node) = self.nodes.get_mut(&cur) {
                assert!(node.refcount < u32::MAX, "prefix node refcount overflow");
                node.refcount += 1;
                chain.push(cur);
                cur = node.parent;
            } else {
                break;
            }
        }
        chain.reverse();
        chain
    }

    pub fn release_chain(&mut self, tip: BlockHash) -> Vec<PrefixNode> {
        let mut freed = Vec::new();
        let mut cur = tip;
        while cur != BlockHash::ROOT {
            let (parent, remove) = if let Some(node) = self.nodes.get_mut(&cur) {
                assert!(node.refcount > 0, "prefix node refcount underflow");
                node.refcount -= 1;
                (node.parent, node.refcount == 0)
            } else {
                break;
            };
            if remove && let Some(n) = self.nodes.remove(&cur) {
                self.sdsa_pages.remove(&cur);
                self.overflow_sdsa_pages.remove(&cur);
                freed.push(n);
            }
            cur = parent;
        }
        freed
    }

    pub fn release_chain_sdsa(
        &mut self,
        tip: BlockHash,
    ) -> (Vec<PrefixNode>, Vec<Vec<KvPageHandle>>) {
        let mut freed_nodes = Vec::new();
        let mut freed_pages = Vec::new();
        let mut cur = tip;
        while cur != BlockHash::ROOT {
            let (parent, remove) = if let Some(node) = self.nodes.get_mut(&cur) {
                assert!(node.refcount > 0, "prefix node refcount underflow");
                node.refcount -= 1;
                (node.parent, node.refcount == 0)
            } else {
                break;
            };
            if remove {
                if let Some(n) = self.nodes.remove(&cur) {
                    if let Some(pages) = self.sdsa_pages.remove(&cur) {
                        freed_pages.push(pages);
                    }
                    if let Some(extra) = self.overflow_sdsa_pages.remove(&cur) {
                        freed_pages.extend(extra);
                    }
                    freed_nodes.push(n);
                }
            } else if let Some(stack) = self.overflow_sdsa_pages.get_mut(&cur) {
                if let Some(pages) = stack.pop() {
                    freed_pages.push(pages);
                }
                if stack.is_empty() {
                    self.overflow_sdsa_pages.remove(&cur);
                }
            }
            cur = parent;
        }
        (freed_nodes, freed_pages)
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PromotionOp {
    pub slot: usize,
    pub expert_id: usize,
}

pub struct InclusiveDecayLfuCache {
    num_experts: usize,
    num_slots: usize,
    slot_of_exp: Vec<i32>,
    exp_in_slot: Vec<i32>,
    last_use: Vec<u64>,
    freq: Vec<u16>,
    tick: u64,
    step_count: u64,
    decay_period: u64,
    admit_uses: u16,
    promote_margin: u16,
    max_freq: u16,
}

impl InclusiveDecayLfuCache {
    pub fn new(num_experts: usize, num_slots: usize, decay_period: u64) -> Self {
        Self::with_admit_uses(num_experts, num_slots, decay_period, K_ADMIT_USES)
    }

    pub fn with_admit_uses(
        num_experts: usize,
        num_slots: usize,
        decay_period: u64,
        admit_uses: u16,
    ) -> Self {
        let cap = num_slots.min(num_experts);
        let mut slot_of_exp = vec![-1i32; num_experts];
        let mut exp_in_slot = vec![-1i32; cap];
        let mut last_use = vec![0u64; cap];
        let mut freq = vec![0u16; num_experts];
        for s in 0..cap {
            slot_of_exp[s] = s as i32;
            exp_in_slot[s] = s as i32;
            last_use[s] = 1;
            freq[s] = 4;
        }
        Self {
            num_experts,
            num_slots: cap,
            slot_of_exp,
            exp_in_slot,
            last_use,
            freq,
            tick: 2,
            step_count: 0,
            decay_period: decay_period.max(1),
            admit_uses: admit_uses.max(1),
            promote_margin: 1,
            max_freq: 60_000,
        }
    }

    pub fn num_experts(&self) -> usize {
        self.num_experts
    }

    pub fn num_slots(&self) -> usize {
        self.num_slots
    }

    pub fn admit_uses(&self) -> u16 {
        self.admit_uses
    }

    pub fn decay_period(&self) -> u64 {
        self.decay_period
    }

    pub fn set_initial_slot_freq(&mut self, freq: u16) {
        for s in 0..self.num_slots {
            let eid = self.exp_in_slot[s];
            if eid >= 0 {
                self.freq[eid as usize] = freq;
            }
        }
    }

    pub fn set_promote_margin(&mut self, margin: u16) {
        self.promote_margin = margin.max(1);
    }

    pub fn set_max_freq(&mut self, max_freq: u16) {
        self.max_freq = max_freq.max(self.admit_uses.saturating_add(1));
        for f in &mut self.freq {
            if *f > self.max_freq {
                *f = self.max_freq;
            }
        }
    }

    pub fn set_decay_period(&mut self, decay_period: u64) {
        self.decay_period = decay_period.max(1);
    }

    pub fn reset_freq_zero(&mut self) {
        self.freq.fill(0);
    }

    pub fn last_use_of_slot(&self, slot: usize) -> Option<u64> {
        self.last_use.get(slot).copied()
    }

    pub fn stamp_resident(&mut self, expert_id: usize) {
        if expert_id >= self.num_experts {
            return;
        }
        let sl = self.slot_of_exp[expert_id];
        if sl >= 0 {
            self.tick += 1;
            self.last_use[sl as usize] = self.tick;
        }
    }

    pub fn seed_experts(&mut self, ranked_experts: &[usize]) -> Vec<(usize, usize)> {
        self.slot_of_exp.fill(-1);
        self.exp_in_slot.fill(-1);
        self.last_use.fill(0);
        self.freq.fill(0);
        self.step_count = 0;

        let cap = self.num_slots;
        let mut chosen = Vec::with_capacity(cap);
        let mut seen = vec![false; self.num_experts];
        for &eid in ranked_experts {
            if chosen.len() >= cap {
                break;
            }
            if eid < self.num_experts && !seen[eid] {
                seen[eid] = true;
                chosen.push(eid);
            }
        }
        for (eid, used) in seen.iter().enumerate() {
            if chosen.len() >= cap {
                break;
            }
            if !*used {
                chosen.push(eid);
            }
        }

        let mut assigned = Vec::with_capacity(chosen.len());
        for (s, eid) in chosen.into_iter().enumerate() {
            self.exp_in_slot[s] = eid as i32;
            self.slot_of_exp[eid] = s as i32;
            self.last_use[s] = (cap - s) as u64;
            assigned.push((s, eid));
        }
        self.tick = (cap as u64) + 1;
        assigned
    }

    pub fn truncate_slots(&mut self, new_num_slots: usize) -> Vec<usize> {
        let keep = new_num_slots.min(self.num_slots);
        let mut evicted = Vec::with_capacity(self.num_slots - keep);
        for s in keep..self.num_slots {
            let eid = self.exp_in_slot[s];
            if eid >= 0 {
                self.slot_of_exp[eid as usize] = -1;
                evicted.push(eid as usize);
            }
        }
        self.exp_in_slot.truncate(keep);
        self.last_use.truncate(keep);
        self.num_slots = keep;
        evicted
    }

    pub fn extend_slots(&mut self, add_slots: usize) -> usize {
        let can_add = add_slots.min(self.num_experts.saturating_sub(self.num_slots));
        if can_add == 0 {
            return 0;
        }
        self.exp_in_slot.resize(self.num_slots + can_add, -1i32);
        self.last_use.resize(self.num_slots + can_add, 0u64);
        self.num_slots += can_add;
        can_add
    }

    pub fn exp_in_slot(&self, slot: usize) -> Option<usize> {
        let e = *self.exp_in_slot.get(slot)?;
        (e >= 0).then_some(e as usize)
    }

    pub fn clear_slot_if_expert(&mut self, slot: usize, expert_id: usize) {
        if slot < self.num_slots && self.exp_in_slot[slot] == expert_id as i32 {
            self.exp_in_slot[slot] = -1;
            if expert_id < self.num_experts && self.slot_of_exp[expert_id] == slot as i32 {
                self.slot_of_exp[expert_id] = -1;
            }
            self.last_use[slot] = 0;
        }
    }

    pub fn assign_empty_slot(&mut self, slot: usize, expert_id: usize) -> bool {
        if slot >= self.num_slots
            || expert_id >= self.num_experts
            || self.exp_in_slot[slot] >= 0
            || self.slot_of_exp[expert_id] >= 0
        {
            return false;
        }
        self.exp_in_slot[slot] = expert_id as i32;
        self.slot_of_exp[expert_id] = slot as i32;
        self.last_use[slot] = 0;
        true
    }

    pub fn migrate_slot(
        &mut self,
        src_slot: usize,
        dst_slot: usize,
    ) -> Option<(usize, Option<usize>)> {
        if src_slot >= self.num_slots || dst_slot >= self.num_slots || src_slot == dst_slot {
            return None;
        }
        let hot_raw = self.exp_in_slot[src_slot];
        if hot_raw < 0 {
            return None;
        }
        let hot_eid = hot_raw as usize;
        let hot_lu = self.last_use[src_slot];
        let old_raw = self.exp_in_slot[dst_slot];
        let cold_eid = (old_raw >= 0).then_some(old_raw as usize);
        if let Some(ce) = cold_eid {
            self.slot_of_exp[ce] = -1;
        }
        self.exp_in_slot[dst_slot] = hot_eid as i32;
        self.slot_of_exp[hot_eid] = dst_slot as i32;
        self.last_use[dst_slot] = hot_lu;
        self.exp_in_slot[src_slot] = -1;
        self.last_use[src_slot] = 0;
        Some((hot_eid, cold_eid))
    }

    pub fn peek_slot(&self, expert_id: usize) -> Option<usize> {
        if expert_id >= self.num_experts {
            return None;
        }
        let sl = self.slot_of_exp[expert_id];
        (sl >= 0).then_some(sl as usize)
    }

    pub fn freq(&self, expert_id: usize) -> u16 {
        self.freq.get(expert_id).copied().unwrap_or(0)
    }

    pub fn lookup(&mut self, expert_id: usize) -> Option<usize> {
        if expert_id >= self.num_experts {
            return None;
        }
        self.freq[expert_id] = self.freq[expert_id].saturating_add(1).min(self.max_freq);
        let sl = self.slot_of_exp[expert_id];
        if sl >= 0 {
            self.tick += 1;
            self.last_use[sl as usize] = self.tick;
            Some(sl as usize)
        } else {
            None
        }
    }

    pub fn consider_promote(&mut self, expert_id: usize) -> Option<PromotionOp> {
        self.consider_promote_with_mask(expert_id, &[])
            .map(|(op, _)| op)
    }

    pub fn consider_promote_with_mask(
        &mut self,
        expert_id: usize,
        slot_busy: &[bool],
    ) -> Option<(PromotionOp, Option<usize>)> {
        if self.num_slots == 0
            || expert_id >= self.num_experts
            || self.slot_of_exp[expert_id] >= 0
            || self.freq[expert_id] == 0
        {
            return None;
        }
        let mut victim: Option<usize> = None;
        let mut best_empty = false;
        let mut best_f = u16::MAX;
        let mut best_t = u64::MAX;
        for s in 0..self.num_slots {
            if slot_busy.get(s).copied().unwrap_or(false) {
                continue;
            }
            let cur_exp = self.exp_in_slot[s];
            if cur_exp < 0 {
                victim = Some(s);
                best_empty = true;
                best_f = 0;
                break;
            }
            let f = self.freq[cur_exp as usize];
            if victim.is_none() || f < best_f || (f == best_f && self.last_use[s] < best_t) {
                best_f = f;
                best_t = self.last_use[s];
                victim = Some(s);
            }
        }
        if !best_empty && self.freq[expert_id] < self.admit_uses {
            return None;
        }
        let victim = victim?;
        let threshold = if best_empty || best_f == 0 {
            0
        } else {
            best_f.saturating_add(self.promote_margin.saturating_sub(1))
        };
        if self.freq[expert_id] > threshold {
            let old = self.exp_in_slot[victim];
            let evicted = (old >= 0).then_some(old as usize);
            if old >= 0 {
                self.slot_of_exp[old as usize] = -1;
            }
            self.exp_in_slot[victim] = expert_id as i32;
            self.slot_of_exp[expert_id] = victim as i32;
            self.tick += 1;
            self.last_use[victim] = self.tick;
            return Some((
                PromotionOp {
                    slot: victim,
                    expert_id,
                },
                evicted,
            ));
        }
        None
    }

    pub fn end_token(&mut self) {
        self.advance_tokens(1);
    }

    pub fn advance_tokens(&mut self, tokens: u64) {
        if tokens == 0 {
            return;
        }
        let prev_bucket = self.step_count / self.decay_period;
        self.step_count = self.step_count.saturating_add(tokens);
        let new_bucket = self.step_count / self.decay_period;
        let shifts = new_bucket - prev_bucket;
        if shifts >= 16 {
            self.freq.fill(0);
        } else if shifts > 0 {
            let s = shifts as u32;
            for f in &mut self.freq {
                *f >>= s;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use caldera_cuda::TwoSidedSuperblockArena;

    #[test]
    fn prefix_dag_cow_fork_and_release() {
        let mut dag = PrefixDag::default();
        let h1 = BlockHash::compute(BlockHash::ROOT, &[1, 2, 3], "m5", &[0; 32], &[0; 32]);
        let h2 = BlockHash::compute(h1, &[4, 5, 6], "m5", &[0; 32], &[0; 32]);
        dag.insert(PrefixNode {
            hash: h1,
            parent: BlockHash::ROOT,
            token_count: 3,
            kv_page: Some(KvPageHandle(1)),
            gdp_checkpoint: None,
            refcount: 1,
        });
        dag.insert(PrefixNode {
            hash: h2,
            parent: h1,
            token_count: 3,
            kv_page: Some(KvPageHandle(2)),
            gdp_checkpoint: Some(GdpCheckpointHandle(1)),
            refcount: 1,
        });
        let chain = dag.fork_chain(h2);
        assert_eq!(chain, vec![h1, h2]);
        assert!(dag.release_chain(h2).is_empty());
        assert_eq!(dag.release_chain(h2).len(), 2);
        assert!(dag.is_empty());
    }

    #[test]
    fn inclusive_decay_lfu_adapts_on_shift() {
        let mut cache = InclusiveDecayLfuCache::new(64, 8, 8);
        for _ in 0..40 {
            for e in 20..28 {
                if cache.lookup(e).is_none() {
                    let _ = cache.consider_promote(e);
                }
            }
            cache.end_token();
        }
        let mut hits = 0;
        for e in 20..28 {
            if cache.lookup(e).is_some() {
                hits += 1;
            }
        }
        assert_eq!(hits, 8);
    }

    #[test]
    fn paged_kv_allocator_top_down_superblocks_block_table_and_reclaim() {
        let base = 0x1000_0000u64;
        let sb = 4 << 20;
        let mut arena = TwoSidedSuperblockArena::new(base, 16 << 20, sb);
        let (e0, _) = arena.alloc_expert_block().unwrap();
        assert_eq!(e0, 0);
        assert_eq!(arena.free_blocks(), 3);

        assert!(PagedKvAllocator::for_arena(&arena, 32 << 10).is_err());
        assert!(PagedKvAllocator::for_arena(&arena, 512 << 10).is_err());
        assert!(PagedKvAllocator::for_arena(&arena, 96 << 10).is_err());

        let page_bytes = 256 << 10;
        let mut kv = PagedKvAllocator::for_arena(&arena, page_bytes).unwrap();
        assert_eq!(kv.pages_per_superblock(), 16);

        let first_sb_pages = kv.alloc_pages(&mut arena, 16).unwrap();
        assert_eq!(kv.owned_superblocks(), 1);
        assert_eq!(arena.kv_lo, 3);
        assert_eq!(
            kv.page_ptr(first_sb_pages[0]).unwrap(),
            base + (3 * sb) as u64
        );
        assert_eq!(
            kv.page_ptr(first_sb_pages[15]).unwrap(),
            base + (3 * sb + 15 * page_bytes) as u64
        );

        let p16 = kv.alloc_page(&mut arena).unwrap();
        assert_eq!(kv.owned_superblocks(), 2);
        assert_eq!(arena.kv_lo, 2);
        assert_eq!(kv.page_ptr(p16).unwrap(), base + (2 * sb) as u64);

        let mut dag = PrefixDag::default();
        let h0 = BlockHash::compute(BlockHash::ROOT, &[10, 20], "qwen", &[0; 32], &[0; 32]);
        let h1 = BlockHash::compute(h0, &[30, 40], "qwen", &[0; 32], &[0; 32]);
        dag.insert(PrefixNode {
            hash: h0,
            parent: BlockHash::ROOT,
            token_count: 2,
            kv_page: Some(first_sb_pages[0]),
            gdp_checkpoint: None,
            refcount: 1,
        });
        dag.insert(PrefixNode {
            hash: h1,
            parent: h0,
            token_count: 2,
            kv_page: Some(p16),
            gdp_checkpoint: None,
            refcount: 1,
        });

        let table = kv.build_block_table(&dag, h1).unwrap();
        assert_eq!(table, vec![first_sb_pages[0].0, p16.0]);
        assert_eq!(
            kv.block_table_from_handles(&[first_sb_pages[0], p16])
                .unwrap(),
            table
        );

        kv.free_page(p16).unwrap();
        assert!(kv.free_page(p16).is_err());
        let reclaimed = kv.reclaim_empty_superblocks(&mut arena);
        assert_eq!(reclaimed, 1);
        assert_eq!(arena.kv_lo, 3);
        assert_eq!(kv.owned_superblocks(), 1);
    }

    #[test]
    fn gdp_checkpoint_pool_attaches_and_releases_with_prefix_dag() {
        let mut arena = TwoSidedSuperblockArena::new(0x2000_0000, 16 << 20, 4 << 20);
        let mut pool = GdpCheckpointPool::empty(1 << 20).unwrap();
        let mut dag = PrefixDag::default();

        let h1 = BlockHash::compute(BlockHash::ROOT, &[1, 2], "m5", &[0; 32], &[0; 32]);
        let h2 = BlockHash::compute(h1, &[3, 4], "m5", &[0; 32], &[0; 32]);
        let h3 = BlockHash::compute(h2, &[5, 6], "m5", &[0; 32], &[0; 32]);
        for (h, p) in [(h1, BlockHash::ROOT), (h2, h1), (h3, h2)] {
            dag.insert(PrefixNode {
                hash: h,
                parent: p,
                token_count: 2,
                kv_page: None,
                gdp_checkpoint: None,
                refcount: 1,
            });
        }

        let ckpt1 = pool
            .attach_to_dag_or_grow(&mut arena, &mut dag, h1, 2)
            .unwrap();
        let ckpt2 = pool
            .attach_to_dag_or_grow(&mut arena, &mut dag, h2, 4)
            .unwrap();
        assert_eq!(pool.capacity(), 4);
        assert_eq!(pool.allocated_slots(), 2);
        assert_eq!(pool.free_slots(), 2);
        assert_ne!(pool.slot_ptr(ckpt1).unwrap(), pool.slot_ptr(ckpt2).unwrap());

        let latest = pool.find_latest_checkpoint(&dag, h3).unwrap();
        assert_eq!(latest.handle, ckpt2);
        assert_eq!(latest.block_hash, h2);
        assert_eq!(latest.token_pos, 4);

        let freed = dag.release_chain(h3);
        let released = pool.release_for_freed_nodes(&freed).unwrap();
        assert_eq!(released, 2);
        assert_eq!(pool.allocated_slots(), 0);
        assert_eq!(pool.free_slots(), 4);
    }

    #[test]
    fn expert_cache_bank_multilayer_step_and_telemetry() {
        let mut bank = ExpertCacheBank::new(4, 64, 8, 8);
        let initial_hot: [Vec<usize>; 4] = [
            vec![0, 1, 2, 3],
            vec![0, 1, 2, 3],
            vec![4, 5, 6, 7],
            vec![4, 5, 6, 7],
        ];
        let (hits, misses, promos) = bank.record_step(&initial_hot);
        assert_eq!(hits, 16);
        assert_eq!(misses, 0);
        assert!(promos.is_empty());
        assert!((bank.telemetry().hit_rate_pct - 100.0).abs() < 1e-9);

        let shifted: [Vec<usize>; 4] = [
            vec![20, 21, 22, 23],
            vec![24, 25, 26, 27],
            vec![28, 29, 30, 31],
            vec![32, 33, 34, 35],
        ];
        let mut total_promos = 0usize;
        for _ in 0..32 {
            let (_h, _m, p) = bank.record_step(&shifted);
            total_promos += p.len();
        }
        assert!(total_promos >= 16);

        let (hits_after, misses_after, promos_after) = bank.record_step(&shifted);
        assert_eq!(hits_after, 16);
        assert_eq!(misses_after, 0);
        assert!(promos_after.is_empty());

        let t = bank.telemetry();
        assert_eq!(t.total_steps, 34);
        assert_eq!(t.total_lookups, 34 * 16);
        assert_eq!(t.total_vram_hits + t.total_cpu_misses, t.total_lookups);
        assert!(t.ema_hit_rate_pct > 90.0);
        assert!(t.total_h2d_promotions >= 16);
        for l in 0..4 {
            let lt = bank.layer_telemetry(l).unwrap();
            assert_eq!(lt.total_steps, 34);
            assert!(lt.ema_hit_rate_pct > 90.0);
        }
    }

    #[test]
    fn paged_kv_page_sizes_and_oom_rollback() {
        let mut arena = TwoSidedSuperblockArena::new(0x3000_0000, 8 << 20, 4 << 20);
        for page_bytes in [64 << 10, 128 << 10, 256 << 10] {
            let kv = PagedKvAllocator::for_arena(&arena, page_bytes).unwrap();
            assert_eq!(kv.pages_per_superblock(), (4 << 20) / page_bytes);
        }
        let mut kv = PagedKvAllocator::for_arena(&arena, 256 << 10).unwrap();
        let _ = arena.alloc_expert_block().unwrap();
        assert_eq!(arena.free_blocks(), 1);
        assert!(kv.alloc_pages(&mut arena, 20).is_err());
        assert_eq!(kv.allocated_pages(), 0);
        assert_eq!(kv.owned_superblocks(), 0);
        assert_eq!(arena.free_blocks(), 1);
    }

    #[test]
    fn shared_arena_experts_kv_gdp_and_bank_oneshot_miss_protection() {
        let mut arena = TwoSidedSuperblockArena::new(0x4000_0000, 16 << 20, 4 << 20);
        let _ = arena.alloc_expert_block().unwrap();
        let mut kv = PagedKvAllocator::for_arena(&arena, 64 << 10).unwrap();
        let mut gdp = GdpCheckpointPool::empty(2 << 20).unwrap();
        let mut dag = PrefixDag::default();

        let p0 = kv.alloc_page(&mut arena).unwrap();
        let p1 = kv.alloc_page(&mut arena).unwrap();
        let h0 = BlockHash::compute(BlockHash::ROOT, &[1, 2], "m5", &[0; 32], &[0; 32]);
        let h1 = BlockHash::compute(h0, &[3, 4], "m5", &[0; 32], &[0; 32]);
        dag.insert(PrefixNode {
            hash: h0,
            parent: BlockHash::ROOT,
            token_count: 2,
            kv_page: Some(p0),
            gdp_checkpoint: None,
            refcount: 1,
        });
        dag.insert(PrefixNode {
            hash: h1,
            parent: h0,
            token_count: 2,
            kv_page: Some(p1),
            gdp_checkpoint: None,
            refcount: 1,
        });
        let _ckpt = gdp
            .attach_to_dag_or_grow(&mut arena, &mut dag, h0, 2)
            .unwrap();
        assert_eq!(kv.build_block_table(&dag, h1).unwrap(), vec![p0.0, p1.0]);
        assert_eq!(arena.free_blocks(), 1);

        let _fork = dag.fork_chain(h1);
        assert!(dag.release_chain(h1).is_empty());
        let freed = dag.release_chain(h1);
        assert_eq!(kv.release_for_freed_nodes(&freed).unwrap(), 2);
        assert_eq!(gdp.release_for_freed_nodes(&freed).unwrap(), 1);
        assert_eq!(kv.allocated_pages(), 0);
        assert_eq!(gdp.allocated_slots(), 0);

        let mut bank = ExpertCacheBank::with_layer_slots(64, &[4, 8], 16);
        assert_eq!(bank.layer_slots(0), Some(4));
        assert_eq!(bank.layer_slots(1), Some(8));
        let (h, m, p) = bank.record_layer(0, &[50]).unwrap();
        assert_eq!((h, m), (0, 1));
        assert!(p.is_empty());
        assert!(bank.peek_slot(0, 50).is_none());
        bank.end_step();
        bank.reset_telemetry();
        assert_eq!(bank.telemetry().total_lookups, 0);
    }

    #[test]
    fn mistral5_expert_cache_bank_weights_table_and_async_queue() {
        let bank = ExpertCacheBank::for_mistral5(580, None);
        assert_eq!(bank.num_layers(), MISTRAL5_EXPERT_LAYERS);
        assert_eq!(bank.num_experts(), MISTRAL5_EXPERTS_PER_LAYER);
        assert_eq!(bank.total_d2h_swap_bytes(), 0);
        let total_assigned: usize = (0..MISTRAL5_EXPERT_LAYERS)
            .map(|l| bank.layer_slots(l).unwrap())
            .sum();
        assert_eq!(total_assigned, 580);
        assert!(bank.layer_slots(0).unwrap() > bank.layer_slots(9).unwrap());
        assert!(bank.layer_slots(0).unwrap() > bank.layer_slots(28).unwrap());
        assert_eq!(bank.expert_freq(0, 0), 0);

        let mut small = ExpertCacheBank::with_layer_slots_and_policy(
            64,
            &[4, 2],
            K_ADMIT_USES,
            K_VICTIM_HALF_LIFE,
        );
        let mut arena = TwoSidedSuperblockArena::new(0x5000_0000, 16 << 20, 4 << 20);
        let used_sb = small
            .allocate_slots_from_arena(&mut arena, 512 * 1024)
            .unwrap();
        assert_eq!(used_sb, 1);
        assert_ne!(small.vram_slot_ptr(0, 0), 0);
        assert_ne!(small.vram_slot_ptr(0, 3), 0);
        assert_eq!(small.vram_slot_ptr(0, 4), 0);
        assert_eq!(small.vram_slot_ptr(1, 1), 0x5000_0000 + 5 * 512 * 1024);
        assert_eq!(small.flat_vram_table().len(), 2 * 64);

        for _ in 0..256 {
            small.end_step();
        }
        let step1 = [vec![40usize], vec![41usize]];
        let (_, _, q1) = small.record_step_async(&step1);
        assert!(q1.is_empty());

        let step2 = [vec![40usize], vec![41usize]];
        let (_, _, q2) = small.record_step_async(&step2);
        assert!(q2.is_empty());

        for _ in 0..256 {
            small.end_step();
        }
        let step3 = [vec![40usize], vec![41usize]];
        let (_, _, q3) = small.record_step_async(&step3);
        assert_eq!(q3.len(), 2);
        for op in &q3 {
            assert_eq!(op.d2h_bytes, 0);
            assert!(op.evicted_expert_id.is_some());
            assert_eq!(
                small.vram_slot_ptr(op.layer, op.evicted_expert_id.unwrap()),
                0
            );
            assert_eq!(small.vram_slot_ptr(op.layer, op.expert_id), 0);
        }

        let mut copied = Vec::new();
        let flushed = small
            .flush_promotions_with(|op| {
                copied.push((op.layer, op.expert_id, op.dst_device_ptr));
                Ok(())
            })
            .unwrap();
        assert_eq!(flushed, 2);
        assert_eq!(small.pending_promotions().len(), 0);
        assert_ne!(small.vram_slot_ptr(0, 40), 0);
        assert_ne!(small.vram_slot_ptr(1, 41), 0);
        assert_eq!(small.total_d2h_swap_bytes(), 0);
    }

    #[test]
    fn mistral5_sdsa_layout_and_prefix_dag_384_blocks() {
        let layout = KvPageLayout::mistral5_sdsa();
        assert!(layout.is_valid());
        assert_eq!(layout.page_bytes, 262_144);
        assert_eq!(layout.tokens_per_page, 384);
        assert_eq!(layout.kv_region_offset, 0);
        assert_eq!(layout.kv_region_bytes, 202_752);
        assert_eq!(layout.indexer_region_offset, 202_752);
        assert_eq!(layout.indexer_region_bytes, 50_688);
        assert_eq!(layout.tail_padding_bytes, 8_704);
        assert_eq!(layout.kv_offset(383), Some(383 * 528));
        assert_eq!(layout.kv_offset(384), None);
        assert_eq!(layout.indexer_offset(0), Some(202_752));
        assert_eq!(layout.indexer_offset(383), Some(202_752 + 383 * 132));
        assert_eq!(layout.indexer_offset(384), None);

        let pages_1m = 1_048_576usize.div_ceil(layout.tokens_per_page);
        let bytes_1m = pages_1m * MISTRAL5_SDSA_MAIN_LAYERS * layout.page_bytes;
        assert_eq!(bytes_1m, 5_727_322_112);

        let mut arena = TwoSidedSuperblockArena::new(0x6000_0000, 16 << 20, 4 << 20);
        let mut kv = PagedKvAllocator::for_mistral5_sdsa(&arena).unwrap();
        assert_eq!(kv.layout(), Some(layout));
        assert_eq!(kv.page_bytes(), 262_144);

        let mut dag = PrefixDag::default();
        let tokens = vec![7u32; 384];
        let h0 = BlockHash::compute(BlockHash::ROOT, &tokens, "mistral5", &[0; 32], &[0; 32]);
        let pages0 = kv
            .alloc_pages(&mut arena, MISTRAL5_SDSA_MAIN_LAYERS)
            .unwrap();
        dag.insert_sdsa(h0, BlockHash::ROOT, 384, pages0.clone(), None);
        assert_eq!(
            dag.get(h0).unwrap().sdsa_pages(&dag),
            Some(pages0.as_slice())
        );

        let tables = kv
            .build_sdsa_block_tables(&dag, h0, MISTRAL5_SDSA_MAIN_LAYERS)
            .unwrap();
        assert_eq!(tables.len(), MISTRAL5_SDSA_MAIN_LAYERS);
        for (l, tbl) in tables.iter().enumerate() {
            assert_eq!(tbl, &[pages0[l].0]);
        }

        let mut parked_extent = 0usize;
        let meta = kv
            .park_sdsa_block_with(&mut arena, &mut dag, h0, |m, ptrs| {
                assert_eq!(ptrs.len(), MISTRAL5_SDSA_MAIN_LAYERS);
                parked_extent = m.extent_bytes;
                Ok(())
            })
            .unwrap();
        assert_eq!(parked_extent, MISTRAL5_SDSA_MAIN_LAYERS * 262_144);
        assert_eq!(meta.token_count, 384);
        assert_eq!(kv.allocated_pages(), 0);
        assert_eq!(kv.owned_superblocks(), 0);
        assert!(dag.sdsa_pages(h0).is_none());

        let restored = kv
            .restore_sdsa_block_with(&mut arena, &mut dag, h0, |m, ptrs| {
                assert_eq!(m.block_hash, h0);
                assert_eq!(ptrs.len(), MISTRAL5_SDSA_MAIN_LAYERS);
                Ok(())
            })
            .unwrap();
        assert_eq!(restored.len(), MISTRAL5_SDSA_MAIN_LAYERS);
        assert_eq!(kv.allocated_pages(), MISTRAL5_SDSA_MAIN_LAYERS);
        assert!(kv.parked_kv_block(h0).is_none());

        let (_freed_nodes, freed_pages) = dag.release_chain_sdsa(h0);
        assert_eq!(
            kv.release_sdsa_pages(&freed_pages).unwrap(),
            MISTRAL5_SDSA_MAIN_LAYERS
        );
        assert_eq!(kv.reclaim_empty_superblocks(&mut arena), 1);
        assert_eq!(arena.free_blocks(), 4);
    }

    #[test]
    fn gdp_checkpoint_pool_31m_contiguous_alloc_spill_and_restore() {
        let base = 0x7000_0000u64;
        let sb = 4 << 20;
        let mut arena = TwoSidedSuperblockArena::new(base, 40 << 20, sb);
        let _ = arena.alloc_expert_block().unwrap();
        assert_eq!(arena.free_blocks(), 9);

        let mut pool = GdpCheckpointPool::for_mistral5();
        assert_eq!(pool.slot_bytes(), 31_653_888);

        let mut dag = PrefixDag::default();
        let h1 = BlockHash::compute(BlockHash::ROOT, &[10, 20], "mistral5", &[0; 32], &[0; 32]);
        dag.insert(PrefixNode {
            hash: h1,
            parent: BlockHash::ROOT,
            token_count: 384,
            kv_page: None,
            gdp_checkpoint: None,
            refcount: 1,
        });

        let ckpt = pool
            .attach_to_dag_or_grow(&mut arena, &mut dag, h1, 384)
            .unwrap();
        assert_eq!(pool.capacity(), 1);
        assert_eq!(pool.allocated_slots(), 1);
        assert_eq!(arena.kv_lo, 2);
        assert_eq!(arena.free_blocks(), 1);
        let ptr = pool.slot_ptr(ckpt).unwrap();
        assert_eq!(ptr, base + (2 * sb) as u64);
        assert_eq!(pool.meta(ckpt).unwrap().byte_len, 31_653_888);

        let h2 = BlockHash::compute(h1, &[30, 40], "mistral5", &[0; 32], &[0; 32]);
        dag.insert(PrefixNode {
            hash: h2,
            parent: h1,
            token_count: 384,
            kv_page: None,
            gdp_checkpoint: None,
            refcount: 1,
        });
        assert!(
            pool.attach_to_dag_or_grow(&mut arena, &mut dag, h2, 768)
                .is_err()
        );
        assert_eq!(arena.free_blocks(), 1);

        let mut spilled_ptr = 0u64;
        let parked = pool
            .spill_to_hook(&mut dag, ckpt, |m| {
                spilled_ptr = m.device_ptr;
                assert_eq!(m.byte_len, 31_653_888);
                Ok(())
            })
            .unwrap();
        assert_eq!(spilled_ptr, ptr);
        assert_eq!(parked.token_pos, 384);
        assert_eq!(pool.allocated_slots(), 0);
        assert_eq!(pool.free_slots(), 1);
        assert!(dag.get(h1).unwrap().gdp_checkpoint.is_none());

        let restored_meta = pool
            .restore_from_hook(&mut arena, &mut dag, h1, |p, dst| {
                assert_eq!(p.block_hash, h1);
                assert_eq!(p.byte_len, 31_653_888);
                assert_eq!(dst, ptr);
                Ok(())
            })
            .unwrap();
        assert_eq!(restored_meta.device_ptr, ptr);
        assert_eq!(pool.allocated_slots(), 1);
        assert!(pool.spilled_meta(h1).is_none());
    }

    #[test]
    fn striped_expert_lending_reclaim_regrow_and_ranked_prefill() {
        let base = 0x4000_0000u64;
        let sb = 16 << 20;
        let blob = 3_342_336usize;
        let mut arena = TwoSidedSuperblockArena::new(base, 40 * sb, sb);
        let weights = [10u32, 10, 10, 40];
        let slots_per_layer = allocate_weighted_slots(100, 32, &weights);
        let mut bank = ExpertCacheBank::with_layer_slots_and_policy(32, &slots_per_layer, 2, 512);
        let used_sbs = bank
            .allocate_striped_slots_from_arena(&mut arena, blob, &weights)
            .unwrap();
        assert_eq!(used_sbs, 20);
        assert_eq!(bank.total_slots(), 100);
        assert_eq!(bank.layer_slots(3), Some(32));
        for l in 0..4 {
            assert!(bank.layer_slots(l).unwrap() > 0);
        }

        for l in 0..4 {
            let cap = bank.layer_slots(l).unwrap();
            let mut ops_all = Vec::new();
            for eid in 0..cap {
                let (_, _, ops) = bank.record_layer_async_capped(l, &[eid, eid], 1).unwrap();
                ops_all.extend(ops);
            }
            for op in &ops_all {
                bank.complete_promotion(op).unwrap();
            }
            let _ = bank.drain_pending_promotions();
        }
        assert!(bank.is_layer_all_resident(3));
        assert!(!bank.is_layer_all_resident(0));

        let freed = bank.shrink_top_superblocks(&mut arena, 8);
        assert_eq!(freed, 8);
        assert_eq!(bank.total_d2h_swap_bytes(), 0);
        assert_eq!(arena.expert_hi, 12);
        assert!(bank.is_layer_all_resident(3));
        for l in 0..4 {
            assert!(bank.layer_slots(l).unwrap() > 0);
        }

        let freed2 = bank.shrink_top_superblocks(&mut arena, 6);
        assert_eq!(freed2, 6);
        assert_eq!(arena.expert_hi, 6);
        for l in 0..4 {
            assert!(bank.layer_slots(l).unwrap() > 0);
        }
        assert!(!bank.is_layer_all_resident(3));

        let regrown = bank
            .grow_striped_slots_from_arena(&mut arena, 14, &weights)
            .unwrap();
        assert_eq!(regrown, 14);
        assert_eq!(bank.total_slots(), 100);
        assert!(!bank.is_layer_all_resident(3));

        let mut ranked_bank = ExpertCacheBank::with_layer_slots_and_policy(32, &[4], 2, 512);
        let mut r_arena = TwoSidedSuperblockArena::new(base, 4 * sb, sb);
        ranked_bank
            .allocate_striped_slots_from_arena(&mut r_arena, blob, &[10])
            .unwrap();
        let mut chunk_ids = Vec::new();
        for eid in 0..10 {
            chunk_ids.push(eid);
            chunk_ids.push(eid);
        }
        for _ in 0..12 {
            chunk_ids.push(25);
            chunk_ids.push(27);
        }
        let (_, _, ops) = ranked_bank.record_step_async_tokens(&[chunk_ids], 16, 2);
        assert_eq!(ops.len(), 2);
        let promoted: Vec<usize> = ops.iter().map(|o| o.expert_id).collect();
        assert_eq!(promoted, vec![25, 27]);
    }

    #[test]
    fn expert_cache_bank_untouched_eviction_rejected_drafts_profile_seed_and_multi_promo() {
        let base = 0x8000_0000u64;
        let sb = 4 << 20;
        let blob = 64 << 10;
        let mut arena = TwoSidedSuperblockArena::new(base, 16 * sb, sb);
        let mut bank = ExpertCacheBank::with_layer_slots_and_policy(
            64,
            &[4, 4, 4, 4],
            K_ADMIT_USES,
            K_VICTIM_HALF_LIFE,
        );
        bank.allocate_slots_from_arena(&mut arena, blob).unwrap();
        bank.set_promote_margin(4);

        let profile = vec![(0, 50), (0, 51), (0, 52), (1, 60), (1, 61)];
        let seeded = bank.seed_from_profile(&profile);
        assert_eq!(seeded.len(), 16);
        assert_eq!(bank.peek_slot(0, 50), Some(0));
        assert_eq!(bank.peek_slot(0, 51), Some(1));
        assert_eq!(bank.peek_slot(0, 52), Some(2));
        assert_eq!(bank.peek_slot(0, 0), Some(3));
        assert_eq!(bank.peek_slot(1, 60), Some(0));
        assert_eq!(bank.peek_slot(1, 61), Some(1));
        assert_eq!(bank.peek_slot(1, 0), Some(2));
        assert_eq!(bank.peek_slot(1, 1), Some(3));
        assert_eq!(bank.expert_freq(0, 50), 0);
        assert_ne!(bank.vram_slot_ptr(0, 50), 0);
        assert_eq!(bank.vram_slot_ptr(0, 53), 0);

        let step_a = [vec![30, 31, 32], vec![], vec![], vec![]];
        let (_, _, p1) = bank.record_step_async_tokens_with_phase(
            &step_a,
            1,
            ExpertCacheBank::default_decode_promo_cap(1),
            CachePhase::Decode,
        );
        assert!(p1.is_empty());

        let (_, _, p2) =
            bank.record_step_async_tokens_with_phase(&step_a, 1, 28, CachePhase::Decode);
        assert_eq!(p2.len(), 3);
        assert!(p2.iter().all(|op| op.layer == 0));
        assert_eq!(p2[0].evicted_expert_id, Some(0));
        assert_eq!(p2[1].evicted_expert_id, Some(52));
        assert_eq!(p2[2].evicted_expert_id, Some(51));
        bank.flush_promotions_with(|_| Ok(())).unwrap();
        assert_eq!(bank.peek_slot(0, 50), Some(0));
        assert_ne!(bank.vram_slot_ptr(0, 30), 0);
        assert_ne!(bank.vram_slot_ptr(0, 31), 0);
        assert_ne!(bank.vram_slot_ptr(0, 32), 0);

        for _ in 0..3 {
            let _ = bank.record_step_async_tokens_with_phase(
                &[vec![50, 30, 31, 32], vec![], vec![], vec![]],
                1,
                16,
                CachePhase::Decode,
            );
        }
        let warm_step = [vec![40, 40], vec![], vec![], vec![]];
        let (_, _, blocked) =
            bank.record_step_async_tokens_with_phase(&warm_step, 1, 16, CachePhase::Decode);
        assert!(blocked.is_empty());

        let l1_slot0_before = bank.slot_last_use(1, 0).unwrap();
        let rows_with_rejected = [vec![], vec![60, 61, 44, 45, 44, 45, 44, 45], vec![], vec![]];
        let row_kept = [true, false, false, false];
        let (h_kept, m_kept, q_kept) = bank.record_step_rows_async(
            &rows_with_rejected,
            2,
            &row_kept,
            ExpertCacheBank::default_decode_promo_cap(4),
            CachePhase::Decode,
        );
        assert_eq!((h_kept, m_kept), (2, 0));
        assert!(q_kept.is_empty());
        assert_eq!(bank.expert_freq(1, 44), 0);
        assert_eq!(bank.expert_freq(1, 45), 0);
        assert!(bank.slot_last_use(1, 0).unwrap() > l1_slot0_before);

        let prefill_step = [vec![10, 11, 12, 13], vec![14, 15], vec![], vec![]];
        let (_, _, _) =
            bank.record_step_async_tokens_with_phase(&prefill_step, 64, 16, CachePhase::Prefill);
        assert_eq!(bank.prefill_telemetry().total_lookups, 6);
        assert_eq!(bank.prefill_telemetry().total_vram_hits, 0);
        assert!(bank.decode_telemetry().hit_rate_pct > bank.telemetry().hit_rate_pct);
        assert_eq!(
            bank.decode_telemetry().total_lookups + bank.prefill_telemetry().total_lookups,
            bank.telemetry().total_lookups
        );

        let before_decay = bank.expert_freq(0, 50);
        assert!(before_decay >= 2);
        for _ in 0..K_VICTIM_HALF_LIFE {
            bank.end_step();
        }
        assert!(bank.expert_freq(0, 50) <= before_decay / 2);

        let fb = bank.seed_deterministic_fallback();
        assert_eq!(fb.len(), 16);
        assert_eq!(bank.peek_slot(0, 0), Some(0));
        assert_eq!(bank.peek_slot(0, 3), Some(3));
        assert_eq!(bank.expert_freq(0, 0), 0);
    }

    #[test]
    fn expert_cache_bank_trace_replay_profile_seed_beats_naive() {
        let n_layers = 4usize;
        let n_experts = 64usize;
        let slots = [16usize; 4];
        let base = 0x9000_0000u64;
        let sb = 4 << 20;
        let blob = 64 << 10;

        let mut profile = Vec::new();
        for l in 0..n_layers {
            for r in 0..16 {
                profile.push((l, 32 + r));
            }
        }

        let mut prefill_trace: Vec<Vec<usize>> = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let mut v = Vec::new();
            for t in 0..64 {
                for k in 0..4 {
                    let e = if (t + k) % 5 != 0 {
                        32 + ((t * 3 + k + l) % 16)
                    } else {
                        48 + ((t + k) % 8)
                    };
                    v.push(e);
                }
            }
            prefill_trace.push(v);
        }

        let mut decode_steps: Vec<(Vec<Vec<usize>>, [bool; 4])> = Vec::new();
        for step in 0..40 {
            let mut per_l = Vec::with_capacity(n_layers);
            for l in 0..n_layers {
                let mut rows = Vec::with_capacity(16);
                for r in 0..4 {
                    for k in 0..4 {
                        let e = if r < 2 {
                            32 + ((step + r + k + l) % 18)
                        } else {
                            (step + r * 7 + k) % 24
                        };
                        rows.push(e);
                    }
                }
                per_l.push(rows);
            }
            decode_steps.push((per_l, [true, true, false, false]));
        }

        let run_sim = |use_profile: bool| -> (f64, f64) {
            let mut arena = TwoSidedSuperblockArena::new(base, 16 * sb, sb);
            let mut bank = ExpertCacheBank::with_layer_slots_and_policy(
                n_experts,
                &slots,
                K_ADMIT_USES,
                K_VICTIM_HALF_LIFE,
            );
            bank.allocate_slots_from_arena(&mut arena, blob).unwrap();
            if use_profile {
                bank.seed_from_profile(&profile);
            } else {
                bank.seed_deterministic_fallback();
            }
            let _ = bank.record_step_async_tokens_with_phase(
                &prefill_trace,
                64,
                ExpertCacheBank::default_decode_promo_cap(64),
                CachePhase::Prefill,
            );
            bank.flush_promotions_with(|_| Ok(())).unwrap();
            for (step_rows, kept) in &decode_steps {
                let _ = bank.record_step_rows_async(
                    step_rows,
                    4,
                    kept,
                    ExpertCacheBank::default_decode_promo_cap(2),
                    CachePhase::Decode,
                );
                bank.flush_promotions_with(|_| Ok(())).unwrap();
            }
            (
                bank.prefill_telemetry().hit_rate_pct,
                bank.decode_telemetry().hit_rate_pct,
            )
        };

        let (naive_pre, naive_dec) = run_sim(false);
        let (prof_pre, prof_dec) = run_sim(true);
        assert!(
            prof_pre > naive_pre + 50.0,
            "prof_pre={prof_pre} naive_pre={naive_pre}"
        );
        assert!(
            prof_dec >= 85.0,
            "prof_dec={prof_dec} naive_dec={naive_dec}"
        );
        assert!(prof_dec >= naive_dec);
    }

    #[test]
    fn gdp_grow_from_arena_rolls_back_partial_superblocks_and_reclaims() {
        let sb = 4 << 20;
        let ckpt_bytes = 6 << 20;
        let mut arena = TwoSidedSuperblockArena::new(0x1000_0000, 4 * sb, sb);
        for _ in 0..3 {
            arena.alloc_expert_block().unwrap();
        }
        assert_eq!(arena.free_blocks(), 1);
        let saved_kv_lo = arena.kv_lo;
        let mut gdp = GdpCheckpointPool::empty(ckpt_bytes).unwrap();
        assert!(matches!(
            gdp.grow_from_arena(&mut arena),
            Err(KvError::Cuda(caldera_cuda::CudaError::OutOfArena))
        ));
        assert_eq!(arena.kv_lo, saved_kv_lo);

        arena.expert_hi -= 1;
        assert_eq!(arena.free_blocks(), 2);
        let h = gdp
            .alloc_slot_or_grow(&mut arena, BlockHash([9u8; 32]), 384)
            .unwrap();
        assert_eq!(arena.kv_lo, 2);
        assert_eq!(gdp.owned_superblocks(), 2);
        assert_eq!(gdp.reclaim_empty_superblocks(&mut arena), 0);
        gdp.free_slot(h).unwrap();
        assert_eq!(gdp.reclaim_empty_superblocks(&mut arena), 2);
        assert_eq!(arena.kv_lo, 4);
        assert_eq!(gdp.capacity(), 0);
        assert_eq!(gdp.allocated_slots(), 0);
    }

    #[test]
    fn prefix_dag_duplicate_insert_sdsa_never_leaks_pages() {
        let sb = 4 << 20;
        let mut arena = TwoSidedSuperblockArena::new(0x2000_0000, 16 * sb, sb);
        let mut kv = PagedKvAllocator::for_mistral5_sdsa(&arena).unwrap();
        let mut dag = PrefixDag::default();
        let h0 = BlockHash([0x42; 32]);

        let pages_a = kv.alloc_pages(&mut arena, 4).unwrap();
        let pages_b = kv.alloc_pages(&mut arena, 4).unwrap();
        assert_eq!(kv.allocated_pages(), 8);

        dag.insert_sdsa(h0, BlockHash::ROOT, 384, pages_a, None);
        dag.insert_sdsa(h0, BlockHash::ROOT, 384, pages_b, None);
        assert_eq!(dag.get(h0).unwrap().refcount, 2);

        let (freed_nodes1, freed_pages1) = dag.release_chain_sdsa(h0);
        assert!(freed_nodes1.is_empty());
        assert_eq!(freed_pages1.len(), 1);
        for batch in freed_pages1 {
            for p in batch {
                kv.free_page(p).unwrap();
            }
        }
        assert_eq!(kv.allocated_pages(), 4);

        let (freed_nodes2, freed_pages2) = dag.release_chain_sdsa(h0);
        assert_eq!(freed_nodes2.len(), 1);
        assert_eq!(freed_pages2.len(), 1);
        for batch in freed_pages2 {
            for p in batch {
                kv.free_page(p).unwrap();
            }
        }
        assert_eq!(kv.allocated_pages(), 0);
        kv.reclaim_empty_superblocks(&mut arena);
        assert_eq!(arena.kv_lo, arena.total_blocks);
    }

    mod state_machine_proptests {
        use super::*;
        use proptest::prelude::*;
        use std::collections::HashSet;

        #[derive(Debug, Clone)]
        enum SmOp {
            AllocKv(u8),
            IncKv(usize),
            FreeKv(usize),
            AllocGdp(u8),
            FreeGdp(usize),
            ReclaimKvGdp,
            ExtendExperts(u8),
            SeedExperts,
            ShrinkExperts(u8),
            StepAsync(u8, u8, bool),
            FlushOrAbortPromos(bool),
        }

        fn op_strategy() -> impl Strategy<Value = SmOp> {
            prop_oneof![
                (1u8..=4).prop_map(SmOp::AllocKv),
                (0usize..64).prop_map(SmOp::IncKv),
                (0usize..64).prop_map(SmOp::FreeKv),
                (1u8..=2).prop_map(SmOp::AllocGdp),
                (0usize..32).prop_map(SmOp::FreeGdp),
                Just(SmOp::ReclaimKvGdp),
                (1u8..=3).prop_map(SmOp::ExtendExperts),
                Just(SmOp::SeedExperts),
                (1u8..=3).prop_map(SmOp::ShrinkExperts),
                (0u8..4, 0u8..8, any::<bool>()).prop_map(|(l, e, p)| SmOp::StepAsync(l, e, p)),
                any::<bool>().prop_map(SmOp::FlushOrAbortPromos),
            ]
        }

        proptest! {
            #![proptest_config(ProptestConfig::with_cases(16))]
            #[test]
            fn arena_kv_gdp_expert_invariants_hold_over_1000_random_ops(
                ops in proptest::collection::vec(op_strategy(), 1000)
            ) {
                let sb = 1usize << 20;
                let total_sbs = 24usize;
                let page_bytes = 256usize << 10;
                let ckpt_bytes = 1536usize << 10;
                let blob_bytes = 256usize << 10;
                let n_layers = 3usize;
                let n_experts = 6usize;
                let weights = [1u32, 1, 1];

                let mut arena = TwoSidedSuperblockArena::new(0x8000_0000, total_sbs * sb, sb);
                let mut kv =
                    PagedKvAllocator::new(arena.base_ptr, arena.superblock_bytes, page_bytes)
                        .unwrap();
                let mut gdp = GdpCheckpointPool::empty(ckpt_bytes).unwrap();
                let mut bank = ExpertCacheBank::with_layer_slots_and_policy(
                    n_experts,
                    &[2, 2, 2],
                    1,
                    8,
                );
                bank.allocate_slots_from_arena(&mut arena, blob_bytes).unwrap();
                bank.seed_deterministic_fallback();

                let mut held_kv: Vec<KvPageHandle> = Vec::new();
                let mut held_gdp: Vec<GdpCheckpointHandle> = Vec::new();
                let mut hash_seq = 1u64;

                for op in ops {
                    match op {
                        SmOp::AllocKv(cnt) => {
                            if let Ok(hs) = kv.alloc_pages(&mut arena, cnt as usize) {
                                held_kv.extend(hs);
                            }
                        }
                        SmOp::IncKv(idx) => {
                            if !held_kv.is_empty() {
                                let h = held_kv[idx % held_kv.len()];
                                kv.retain_page(h).unwrap();
                                held_kv.push(h);
                            }
                        }
                        SmOp::FreeKv(idx) => {
                            if !held_kv.is_empty() {
                                let h = held_kv.swap_remove(idx % held_kv.len());
                                kv.free_page(h).unwrap();
                            }
                        }
                        SmOp::AllocGdp(cnt) => {
                            for _ in 0..cnt {
                                let mut hb = [0u8; 32];
                                hb[..8].copy_from_slice(&hash_seq.to_le_bytes());
                                hash_seq += 1;
                                if let Ok(h) = gdp.alloc_slot_or_grow(&mut arena, BlockHash(hb), 128) {
                                    held_gdp.push(h);
                                }
                            }
                        }
                        SmOp::FreeGdp(idx) => {
                            if !held_gdp.is_empty() {
                                let h = held_gdp.swap_remove(idx % held_gdp.len());
                                gdp.free_slot(h).unwrap();
                            }
                        }
                        SmOp::ReclaimKvGdp => {
                            loop {
                                let r = kv.reclaim_empty_superblocks(&mut arena)
                                    + gdp.reclaim_empty_superblocks(&mut arena);
                                if r == 0 {
                                    break;
                                }
                            }
                        }
                        SmOp::ExtendExperts(sbs) => {
                            for op_p in bank.drain_pending_promotions() {
                                bank.abort_promotion(&op_p);
                            }
                            let _ = bank.grow_striped_slots_from_arena(
                                &mut arena,
                                sbs as usize,
                                &weights,
                            );
                        }
                        SmOp::SeedExperts => {
                            for op_p in bank.drain_pending_promotions() {
                                bank.abort_promotion(&op_p);
                            }
                            bank.seed_deterministic_fallback();
                        }
                        SmOp::ShrinkExperts(sbs) => {
                            for op_p in bank.drain_pending_promotions() {
                                bank.abort_promotion(&op_p);
                            }
                            bank.shrink_top_superblocks(&mut arena, sbs as usize);
                        }
                        SmOp::StepAsync(l_seed, e_seed, is_decode) => {
                            let mut trace = Vec::with_capacity(n_layers);
                            for l in 0..n_layers {
                                let e0 = ((e_seed as usize) + l + (l_seed as usize)) % n_experts;
                                let e1 = (e0 + 1) % n_experts;
                                trace.push(vec![e0, e1]);
                            }
                            let phase = if is_decode {
                                CachePhase::Decode
                            } else {
                                CachePhase::Prefill
                            };
                            let _ = bank.record_step_async_tokens_with_phase(&trace, 1, 4, phase);
                        }
                        SmOp::FlushOrAbortPromos(do_flush) => {
                            if do_flush {
                                bank.flush_promotions_with(|_| Ok(())).unwrap();
                            } else {
                                for op_p in bank.drain_pending_promotions() {
                                    bank.abort_promotion(&op_p);
                                }
                            }
                        }
                    }

                    prop_assert!(arena.expert_hi <= arena.kv_lo);
                    prop_assert!(arena.kv_lo <= arena.total_blocks);

                    let unique_kv: HashSet<u32> = held_kv.iter().map(|h| h.0).collect();
                    let active_unique = unique_kv
                        .iter()
                        .filter(|&&id| kv.page_refcount(KvPageHandle(id)) > 0)
                        .count();
                    prop_assert_eq!(kv.allocated_pages(), unique_kv.len());
                    prop_assert_eq!(kv.allocated_pages(), active_unique);

                    for &id in &unique_kv {
                        let expected_rc = held_kv.iter().filter(|h| h.0 == id).count() as u32;
                        prop_assert_eq!(kv.page_refcount(KvPageHandle(id)), expected_rc);
                    }

                    let all_on_card = (0..n_layers).all(|l| bank.is_layer_all_resident(l));
                    if all_on_card {
                        for l in 0..n_layers {
                            for eid in 0..n_experts {
                                prop_assert_ne!(bank.vram_slot_ptr(l, eid), 0);
                            }
                        }
                    }
                }

                for h in held_kv.drain(..) {
                    kv.free_page(h).unwrap();
                }
                for h in held_gdp.drain(..) {
                    gdp.free_slot(h).unwrap();
                }
                for op_p in bank.drain_pending_promotions() {
                    bank.abort_promotion(&op_p);
                }
                loop {
                    let r = kv.reclaim_empty_superblocks(&mut arena)
                        + gdp.reclaim_empty_superblocks(&mut arena);
                    if r == 0 {
                        break;
                    }
                }
                prop_assert_eq!(kv.allocated_pages(), 0);
                prop_assert_eq!(gdp.allocated_slots(), 0);
                prop_assert_eq!(arena.kv_lo, arena.total_blocks);
            }
        }
    }

    #[test]
    fn kv_page_lease_raii_clone_release_and_arena_invariant_checks() {
        use std::sync::{Arc, Mutex};

        let sb = 4 << 20;
        let mut arena = TwoSidedSuperblockArena::new(0x3000_0000, 4 * sb, sb);
        let alloc = Arc::new(Mutex::new(
            PagedKvAllocator::for_mistral5_sdsa(&arena).unwrap(),
        ));

        let lease1 = KvPageLease::alloc(&alloc, &mut arena).unwrap();
        let h = lease1.handle();
        assert_eq!(lease1.refcount(), 1);
        assert_ne!(lease1.device_ptr().unwrap(), 0);

        let lease2 = lease1.try_clone().unwrap();
        assert_eq!(lease2.handle(), h);
        assert_eq!(lease1.refcount(), 2);

        drop(lease1);
        assert_eq!(lease2.refcount(), 1);
        lease2.release().unwrap();
        assert_eq!(alloc.lock().unwrap().allocated_pages(), 0);
        assert!(matches!(
            alloc.lock().unwrap().free_page(h),
            Err(KvError::DoubleFreePage(_))
        ));
        assert_eq!(
            alloc.lock().unwrap().reclaim_empty_superblocks(&mut arena),
            1
        );
        assert_eq!(arena.kv_lo, arena.total_blocks);

        let batch = KvPageLease::alloc_batch(&alloc, &mut arena, 4).unwrap();
        assert_eq!(alloc.lock().unwrap().allocated_pages(), 4);
        assert!(KvPageLease::alloc_batch(&alloc, &mut arena, 1000).is_err());
        assert_eq!(alloc.lock().unwrap().allocated_pages(), 4);
        drop(batch);
        assert_eq!(alloc.lock().unwrap().allocated_pages(), 0);
        assert_eq!(
            alloc.lock().unwrap().reclaim_empty_superblocks(&mut arena),
            1
        );

        let mut broken = TwoSidedSuperblockArena::new(0x3000_0000, 4 * sb, sb);
        broken.expert_hi = 3;
        broken.kv_lo = 2;
        assert!(matches!(
            KvPageLease::alloc(&alloc, &mut broken),
            Err(KvError::ArenaInvariantViolation { .. })
        ));
    }

    #[test]
    fn empty_slots_admit_on_first_miss_while_occupied_require_admit_uses() {
        let mut cache = InclusiveDecayLfuCache::with_admit_uses(16, 4, 64, 2);
        cache.set_initial_slot_freq(0);
        assert!(cache.lookup(10).is_none());
        assert_eq!(cache.freq(10), 1);
        assert!(cache.consider_promote(10).is_none());

        cache.extend_slots(2);
        assert_eq!(cache.num_slots(), 6);
        assert!(cache.lookup(11).is_none());
        assert_eq!(cache.freq(11), 1);
        let (op11, ev11) = cache.consider_promote_with_mask(11, &[]).unwrap();
        assert_eq!(op11.slot, 4);
        assert_eq!(op11.expert_id, 11);
        assert!(ev11.is_none());
        assert_eq!(cache.peek_slot(11), Some(4));

        assert!(cache.lookup(12).is_none());
        let busy = [false, false, false, false, false, true];
        assert!(cache.consider_promote_with_mask(12, &busy).is_none());
        let (op12, ev12) = cache.consider_promote_with_mask(12, &[]).unwrap();
        assert_eq!(op12.slot, 5);
        assert!(ev12.is_none());

        assert!(cache.lookup(13).is_none());
        assert_eq!(cache.freq(13), 1);
        assert!(cache.consider_promote_with_mask(13, &[]).is_none());
        assert!(cache.lookup(13).is_none());
        assert_eq!(cache.freq(13), 2);
        let (_op13, ev13) = cache.consider_promote_with_mask(13, &[]).unwrap();
        assert!(ev13.is_some());
    }

    #[test]
    fn shrink_migrations_preserve_hottest_experts_and_refill_empty_slots() {
        let sb = 4 << 20;
        let blob = 1 << 20;
        let mut arena = TwoSidedSuperblockArena::new(0x7000_0000, 6 * sb, sb);
        let weights = [10u32, 10u32];
        let mut bank = ExpertCacheBank::with_layer_slots_and_policy(32, &[8, 8], K_ADMIT_USES, 256);
        let used_sbs = bank
            .allocate_striped_slots_from_arena(&mut arena, blob, &weights)
            .unwrap();
        assert_eq!(used_sbs, 4);
        let ranked = [(0usize..16).collect::<Vec<_>>(), (0usize..16).collect()];
        let _ = bank.seed_from_layer_profiles(&ranked);
        bank.set_initial_slot_freq(0);

        for _ in 0..5 {
            let _ = bank.record_layer(0, &[6, 7]).unwrap();
            let _ = bank.record_layer(1, &[5, 7]).unwrap();
        }
        for _ in 0..2 {
            let _ = bank.record_layer(0, &[0]).unwrap();
        }
        assert!(bank.expert_freq(0, 6) > bank.expert_freq(0, 1));
        assert!(bank.expert_freq(0, 7) > bank.expert_freq(0, 2));
        assert!(bank.expert_freq(1, 5) > bank.expert_freq(1, 0));
        assert!(bank.expert_freq(1, 7) > bank.expert_freq(1, 1));

        let migrations = bank.plan_shrink_migrations(&arena, 2);
        assert!(!migrations.is_empty());
        for m in &migrations {
            assert!(m.dst_slot < 4);
            assert!(m.src_slot >= 4);
            assert_ne!(m.src_ptr, 0);
            assert_ne!(m.dst_ptr, 0);
        }
        bank.commit_shrink_migrations(&migrations);
        let freed = bank.shrink_top_superblocks(&mut arena, 2);
        assert_eq!(freed, 2);
        assert_eq!(bank.layer_slots(0), Some(4));
        assert_eq!(bank.layer_slots(1), Some(4));

        assert_ne!(bank.vram_slot_ptr(0, 6), 0);
        assert_ne!(bank.vram_slot_ptr(0, 7), 0);
        assert_ne!(bank.vram_slot_ptr(0, 0), 0);
        assert_ne!(bank.vram_slot_ptr(1, 5), 0);
        assert_ne!(bank.vram_slot_ptr(1, 7), 0);

        for layer in 0..2 {
            let mut resident_count = 0usize;
            for eid in 0..32 {
                let ptr = bank.vram_slot_ptr(layer, eid);
                if let Some(slot) = bank.peek_slot(layer, eid) {
                    assert!(slot < 4);
                    assert_ne!(ptr, 0);
                    resident_count += 1;
                } else {
                    assert_eq!(ptr, 0);
                }
            }
            assert_eq!(resident_count, 4);
        }

        for _ in 0..4 {
            let _ = bank.record_step_async_tokens_with_phase(
                &[vec![20, 21], vec![25]],
                1,
                0,
                CachePhase::Prefill,
            );
        }
        let grown = bank
            .grow_striped_slots_from_arena(&mut arena, 2, &weights)
            .unwrap();
        assert_eq!(grown, 2);
        assert_eq!(bank.layer_slots(0), Some(8));
        assert_eq!(bank.layer_slots(1), Some(8));

        let fallback = [vec![15usize, 14, 13, 12, 11], vec![19usize, 18, 17, 16, 15]];
        let refilled = bank.refill_empty_slots_plan_with_ranked(usize::MAX, &fallback);
        assert_eq!(refilled.len(), 8);
        assert_ne!(bank.vram_slot_ptr(0, 20), 0);
        assert_ne!(bank.vram_slot_ptr(0, 21), 0);
        assert_ne!(bank.vram_slot_ptr(0, 15), 0);
        assert_ne!(bank.vram_slot_ptr(1, 25), 0);
        assert_ne!(bank.vram_slot_ptr(1, 19), 0);

        for layer in 0..2 {
            let mut seen_ptrs = std::collections::HashSet::new();
            let mut resident_count = 0usize;
            for eid in 0..32 {
                let ptr = bank.vram_slot_ptr(layer, eid);
                if let Some(slot) = bank.peek_slot(layer, eid) {
                    assert!(slot < 8);
                    assert_ne!(ptr, 0);
                    assert!(seen_ptrs.insert(ptr));
                    resident_count += 1;
                } else {
                    assert_eq!(ptr, 0);
                }
            }
            assert_eq!(resident_count, 8);
        }
    }

    mod lease_proptests {
        use super::*;
        use proptest::prelude::*;
        use std::sync::{Arc, Mutex};

        #[derive(Debug, Clone)]
        enum LeaseOp {
            Alloc,
            Clone(usize),
            DropLease(usize),
            ReleaseLease(usize),
            Reclaim,
        }

        fn lease_op_strategy() -> impl Strategy<Value = LeaseOp> {
            prop_oneof![
                Just(LeaseOp::Alloc),
                (0usize..32).prop_map(LeaseOp::Clone),
                (0usize..32).prop_map(LeaseOp::DropLease),
                (0usize..32).prop_map(LeaseOp::ReleaseLease),
                Just(LeaseOp::Reclaim),
            ]
        }

        proptest! {
            #![proptest_config(ProptestConfig::with_cases(32))]
            #[test]
            fn prop_kv_page_lease_raii_preserves_refcounts_and_arena(
                ops in proptest::collection::vec(lease_op_strategy(), 200)
            ) {
                let sb = 1usize << 20;
                let mut arena = TwoSidedSuperblockArena::new(0x6000_0000, 6 * sb, sb);
                let alloc = Arc::new(Mutex::new(
                    PagedKvAllocator::new(arena.base_ptr, arena.superblock_bytes, 256 << 10)
                        .unwrap(),
                ));
                let mut leases: Vec<KvPageLease> = Vec::new();
                for op in ops {
                    match op {
                        LeaseOp::Alloc => {
                            if let Ok(l) = KvPageLease::alloc(&alloc, &mut arena) {
                                leases.push(l);
                            }
                        }
                        LeaseOp::Clone(idx) => {
                            if !leases.is_empty() {
                                let cloned = leases[idx % leases.len()].try_clone().unwrap();
                                leases.push(cloned);
                            }
                        }
                        LeaseOp::DropLease(idx) => {
                            if !leases.is_empty() {
                                let l = leases.swap_remove(idx % leases.len());
                                drop(l);
                            }
                        }
                        LeaseOp::ReleaseLease(idx) => {
                            if !leases.is_empty() {
                                let l = leases.swap_remove(idx % leases.len());
                                l.release().unwrap();
                            }
                        }
                        LeaseOp::Reclaim => {
                            let _ = alloc.lock().unwrap().reclaim_empty_superblocks(&mut arena);
                        }
                    }
                    prop_assert!(arena.expert_hi <= arena.kv_lo);
                    prop_assert!(arena.kv_lo <= arena.total_blocks);
                }
                drop(leases);
                prop_assert_eq!(alloc.lock().unwrap().allocated_pages(), 0);
                let _ = alloc.lock().unwrap().reclaim_empty_superblocks(&mut arena);
                prop_assert_eq!(arena.kv_lo, arena.total_blocks);
            }
        }
    }
}
