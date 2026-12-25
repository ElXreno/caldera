use crate::{BlockHash, KvError, assert_arena_invariants};
use caldera_cuda::{CuDevicePtr, CudaError, TwoSidedSuperblockArena};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

pub const DEFAULT_CHECKPOINT_ALIGN_BYTES: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StateCheckpointHandle(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StateCheckpointMeta {
    pub handle: StateCheckpointHandle,
    pub block_hash: BlockHash,
    pub token_pos: usize,
    pub device_ptr: CuDevicePtr,
    pub byte_len: usize,
    pub pinned: bool,
    pub last_access_tick: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParkedStateCheckpointMeta {
    pub block_hash: BlockHash,
    pub parent_hash: BlockHash,
    pub token_pos: usize,
    pub byte_len: usize,
}

struct OwnedSpan {
    sb_count: usize,
    slots: Vec<u32>,
}

#[derive(Debug, Clone, Copy, Default)]
struct LruLink {
    prev: Option<u32>,
    next: Option<u32>,
    in_lru: bool,
}

fn align_slot_size(slot_bytes: usize, align: usize) -> Result<usize, KvError> {
    if slot_bytes == 0 || align == 0 || !align.is_power_of_two() {
        return Err(KvError::InvalidSlotSize(slot_bytes));
    }
    let mask = align - 1;
    slot_bytes
        .checked_add(mask)
        .map(|v| v & !mask)
        .ok_or(KvError::InvalidSlotSize(slot_bytes))
}

pub struct StateCheckpointPool {
    slot_bytes: usize,
    aligned_slot_bytes: usize,
    slot_align: usize,
    slot_ptrs: Vec<CuDevicePtr>,
    lru_links: Vec<LruLink>,
    lru_head: Option<u32>,
    lru_tail: Option<u32>,
    unpinned_count: usize,
    pinned_count: usize,
    tick: u64,
    free_slots: Vec<u32>,
    reusable_slot_ids: Vec<u32>,
    owned_spans: HashMap<usize, OwnedSpan>,
    active: HashMap<u32, StateCheckpointMeta>,
    spilled: HashMap<BlockHash, ParkedStateCheckpointMeta>,
}

impl StateCheckpointPool {
    pub fn new(base_ptr: CuDevicePtr, slot_bytes: usize, capacity: usize) -> Result<Self, KvError> {
        Self::new_aligned(
            base_ptr,
            slot_bytes,
            DEFAULT_CHECKPOINT_ALIGN_BYTES,
            capacity,
        )
    }

    pub fn new_aligned(
        base_ptr: CuDevicePtr,
        slot_bytes: usize,
        slot_align: usize,
        capacity: usize,
    ) -> Result<Self, KvError> {
        let aligned_slot_bytes = align_slot_size(slot_bytes, slot_align)?;
        if capacity > u32::MAX as usize {
            return Err(KvError::OutOfCheckpoints);
        }
        let mut slot_ptrs = Vec::with_capacity(capacity);
        let mut free_slots = Vec::with_capacity(capacity);
        for i in 0..capacity {
            let off = (i as u64)
                .checked_mul(aligned_slot_bytes as u64)
                .ok_or(KvError::InvalidSlotSize(slot_bytes))?;
            let ptr = base_ptr
                .checked_add(off)
                .ok_or(KvError::InvalidSlotSize(slot_bytes))?;
            slot_ptrs.push(ptr);
        }
        for i in (0..capacity as u32).rev() {
            free_slots.push(i);
        }
        Ok(Self {
            slot_bytes,
            aligned_slot_bytes,
            slot_align,
            slot_ptrs,
            lru_links: vec![LruLink::default(); capacity],
            lru_head: None,
            lru_tail: None,
            unpinned_count: 0,
            pinned_count: 0,
            tick: 0,
            free_slots,
            reusable_slot_ids: Vec::new(),
            owned_spans: HashMap::new(),
            active: HashMap::new(),
            spilled: HashMap::new(),
        })
    }

    pub fn empty(slot_bytes: usize) -> Result<Self, KvError> {
        Self::empty_aligned(slot_bytes, DEFAULT_CHECKPOINT_ALIGN_BYTES)
    }

    pub fn empty_aligned(slot_bytes: usize, slot_align: usize) -> Result<Self, KvError> {
        let aligned_slot_bytes = align_slot_size(slot_bytes, slot_align)?;
        Ok(Self {
            slot_bytes,
            aligned_slot_bytes,
            slot_align,
            slot_ptrs: Vec::new(),
            lru_links: Vec::new(),
            lru_head: None,
            lru_tail: None,
            unpinned_count: 0,
            pinned_count: 0,
            tick: 0,
            free_slots: Vec::new(),
            reusable_slot_ids: Vec::new(),
            owned_spans: HashMap::new(),
            active: HashMap::new(),
            spilled: HashMap::new(),
        })
    }

    #[inline]
    fn assert_invariants(&self) {
        assert_eq!(
            self.active.len(),
            self.pinned_count + self.unpinned_count,
            "checkpoint pool pin/unpin accounting mismatch"
        );
        assert_eq!(
            self.slot_ptrs.len(),
            self.lru_links.len(),
            "checkpoint pool lru_links size mismatch"
        );
        assert_eq!(
            self.unpinned_count == 0,
            self.lru_head.is_none() && self.lru_tail.is_none(),
            "checkpoint pool lru endpoints mismatch"
        );
    }

    fn lru_push_back(&mut self, id: u32) {
        let idx = id as usize;
        assert!(!self.lru_links[idx].in_lru, "slot already in lru list");
        let old_tail = self.lru_tail;
        self.lru_links[idx] = LruLink {
            prev: old_tail,
            next: None,
            in_lru: true,
        };
        if let Some(t) = old_tail {
            self.lru_links[t as usize].next = Some(id);
        } else {
            self.lru_head = Some(id);
        }
        self.lru_tail = Some(id);
        self.unpinned_count += 1;
    }

    fn lru_remove(&mut self, id: u32) {
        let idx = id as usize;
        assert!(self.lru_links[idx].in_lru, "slot not in lru list");
        let link = self.lru_links[idx];
        if let Some(p) = link.prev {
            self.lru_links[p as usize].next = link.next;
        } else {
            self.lru_head = link.next;
        }
        if let Some(n) = link.next {
            self.lru_links[n as usize].prev = link.prev;
        } else {
            self.lru_tail = link.prev;
        }
        self.lru_links[idx] = LruLink::default();
        assert!(self.unpinned_count > 0, "unpinned_count underflow");
        self.unpinned_count -= 1;
    }

    pub fn grow_from_arena(
        &mut self,
        arena: &mut TwoSidedSuperblockArena,
    ) -> Result<usize, KvError> {
        assert_arena_invariants(arena)?;
        if self.aligned_slot_bytes == 0 || arena.superblock_bytes == 0 {
            return Err(KvError::InvalidSlotSize(self.slot_bytes));
        }
        let saved_kv_lo = arena.kv_lo;
        let slots_in_sb = arena.superblock_bytes / self.aligned_slot_bytes;
        if slots_in_sb >= 1 {
            let need_fresh = slots_in_sb.saturating_sub(self.reusable_slot_ids.len());
            if need_fresh > 0
                && u32::try_from(
                    self.slot_ptrs
                        .len()
                        .saturating_add(need_fresh)
                        .saturating_sub(1),
                )
                .is_err()
            {
                return Err(KvError::OutOfCheckpoints);
            }
            let (sb_idx, ptr) = arena.alloc_kv_block()?;
            let mut span_slots = Vec::with_capacity(slots_in_sb);
            for i in 0..slots_in_sb {
                let slot_ptr = ptr + (i as u64) * (self.aligned_slot_bytes as u64);
                let slot_id = if let Some(reused) = self.reusable_slot_ids.pop() {
                    self.slot_ptrs[reused as usize] = slot_ptr;
                    self.lru_links[reused as usize] = LruLink::default();
                    reused
                } else {
                    let id = self.slot_ptrs.len() as u32;
                    self.slot_ptrs.push(slot_ptr);
                    self.lru_links.push(LruLink::default());
                    id
                };
                span_slots.push(slot_id);
            }
            for &slot_id in span_slots.iter().rev() {
                self.free_slots.push(slot_id);
            }
            self.owned_spans.insert(
                sb_idx,
                OwnedSpan {
                    sb_count: 1,
                    slots: span_slots,
                },
            );
            assert_arena_invariants(arena)?;
            self.assert_invariants();
            return Ok(slots_in_sb);
        }

        let n_sb = self.aligned_slot_bytes.div_ceil(arena.superblock_bytes);
        if arena.free_blocks() < n_sb {
            return Err(KvError::Cuda(CudaError::OutOfArena));
        }
        if self.reusable_slot_ids.is_empty() && u32::try_from(self.slot_ptrs.len()).is_err() {
            return Err(KvError::OutOfCheckpoints);
        }
        let mut prev: Option<(usize, CuDevicePtr)> = None;
        let mut min_ptr = 0u64;
        let mut min_idx = 0usize;
        for _ in 0..n_sb {
            let (idx, ptr) = match arena.alloc_kv_block() {
                Ok(v) => v,
                Err(e) => {
                    arena.kv_lo = saved_kv_lo;
                    return Err(KvError::Cuda(e));
                }
            };
            if let Some((prev_idx, prev_ptr)) = prev
                && (prev_idx != idx + 1 || prev_ptr != ptr + (arena.superblock_bytes as u64))
            {
                arena.kv_lo = saved_kv_lo;
                return Err(KvError::ArenaMismatch);
            }
            prev = Some((idx, ptr));
            min_ptr = ptr;
            min_idx = idx;
        }
        let slot_id = if let Some(reused) = self.reusable_slot_ids.pop() {
            self.slot_ptrs[reused as usize] = min_ptr;
            self.lru_links[reused as usize] = LruLink::default();
            reused
        } else {
            let id = self.slot_ptrs.len() as u32;
            self.slot_ptrs.push(min_ptr);
            self.lru_links.push(LruLink::default());
            id
        };
        self.free_slots.push(slot_id);
        self.owned_spans.insert(
            min_idx,
            OwnedSpan {
                sb_count: n_sb,
                slots: vec![slot_id],
            },
        );
        assert_arena_invariants(arena)?;
        self.assert_invariants();
        Ok(1)
    }

    pub fn reclaim_empty_superblocks(&mut self, arena: &mut TwoSidedSuperblockArena) -> usize {
        assert!(
            arena.expert_hi <= arena.kv_lo && arena.kv_lo <= arena.total_blocks,
            "arena invariant violated during state checkpoint reclaim"
        );
        let mut reclaimed = 0usize;
        while arena.kv_lo < arena.total_blocks {
            let frontier = arena.kv_lo;
            let can_reclaim = self
                .owned_spans
                .get(&frontier)
                .is_some_and(|span| span.slots.iter().all(|id| !self.active.contains_key(id)));
            if !can_reclaim {
                break;
            }
            let span = self.owned_spans.remove(&frontier).expect("checked above");
            self.free_slots.retain(|id| !span.slots.contains(id));
            for id in span.slots {
                if let Some(p) = self.slot_ptrs.get_mut(id as usize) {
                    *p = 0;
                }
                self.reusable_slot_ids.push(id);
            }
            arena.kv_lo += span.sb_count;
            reclaimed += span.sb_count;
        }
        assert!(
            arena.expert_hi <= arena.kv_lo && arena.kv_lo <= arena.total_blocks,
            "arena invariant violated after state checkpoint reclaim"
        );
        self.assert_invariants();
        reclaimed
    }

    pub fn alloc_slot(
        &mut self,
        block_hash: BlockHash,
        token_pos: usize,
    ) -> Result<StateCheckpointHandle, KvError> {
        let slot_id = self.free_slots.pop().ok_or(KvError::OutOfCheckpoints)?;
        self.tick = self.tick.wrapping_add(1);
        let handle = StateCheckpointHandle(slot_id);
        let meta = StateCheckpointMeta {
            handle,
            block_hash,
            token_pos,
            device_ptr: self.slot_ptrs[slot_id as usize],
            byte_len: self.slot_bytes,
            pinned: false,
            last_access_tick: self.tick,
        };
        let prev = self.active.insert(slot_id, meta);
        assert!(prev.is_none(), "free slot was already active");
        self.lru_push_back(slot_id);
        self.assert_invariants();
        Ok(handle)
    }

    pub fn alloc_slot_or_evict_lru(
        &mut self,
        block_hash: BlockHash,
        token_pos: usize,
    ) -> Result<(StateCheckpointHandle, Option<StateCheckpointMeta>), KvError> {
        if !self.free_slots.is_empty() {
            let h = self.alloc_slot(block_hash, token_pos)?;
            return Ok((h, None));
        }
        let evicted = self.evict_lru().ok_or(KvError::OutOfCheckpoints)?;
        let h = self.alloc_slot(block_hash, token_pos)?;
        Ok((h, Some(evicted)))
    }

    pub fn alloc_slot_or_grow(
        &mut self,
        arena: &mut TwoSidedSuperblockArena,
        block_hash: BlockHash,
        token_pos: usize,
    ) -> Result<StateCheckpointHandle, KvError> {
        if self.free_slots.is_empty() {
            self.grow_from_arena(arena)?;
        }
        self.alloc_slot(block_hash, token_pos)
    }

    pub fn alloc_slot_or_grow_or_evict(
        &mut self,
        arena: &mut TwoSidedSuperblockArena,
        block_hash: BlockHash,
        token_pos: usize,
    ) -> Result<(StateCheckpointHandle, Option<StateCheckpointMeta>), KvError> {
        if !self.free_slots.is_empty() {
            let h = self.alloc_slot(block_hash, token_pos)?;
            return Ok((h, None));
        }
        if self.grow_from_arena(arena).is_ok() {
            let h = self.alloc_slot(block_hash, token_pos)?;
            return Ok((h, None));
        }
        self.alloc_slot_or_evict_lru(block_hash, token_pos)
    }

    pub fn touch(&mut self, handle: StateCheckpointHandle) -> Result<(), KvError> {
        let meta = self
            .active
            .get_mut(&handle.0)
            .ok_or(KvError::InvalidCheckpointHandle(handle.0))?;
        self.tick = self.tick.wrapping_add(1);
        meta.last_access_tick = self.tick;
        let is_pinned = meta.pinned;
        if !is_pinned {
            self.lru_remove(handle.0);
            self.lru_push_back(handle.0);
        }
        self.assert_invariants();
        Ok(())
    }

    pub fn pin(&mut self, handle: StateCheckpointHandle) -> Result<(), KvError> {
        let meta = self
            .active
            .get_mut(&handle.0)
            .ok_or(KvError::InvalidCheckpointHandle(handle.0))?;
        if !meta.pinned {
            meta.pinned = true;
            self.lru_remove(handle.0);
            self.pinned_count += 1;
        }
        self.assert_invariants();
        Ok(())
    }

    pub fn unpin(&mut self, handle: StateCheckpointHandle) -> Result<(), KvError> {
        let meta = self
            .active
            .get_mut(&handle.0)
            .ok_or(KvError::InvalidCheckpointHandle(handle.0))?;
        if meta.pinned {
            meta.pinned = false;
            assert!(self.pinned_count > 0, "pinned_count underflow");
            self.pinned_count -= 1;
            self.tick = self.tick.wrapping_add(1);
            meta.last_access_tick = self.tick;
            self.lru_push_back(handle.0);
        }
        self.assert_invariants();
        Ok(())
    }

    pub fn is_pinned(&self, handle: StateCheckpointHandle) -> bool {
        self.active.get(&handle.0).is_some_and(|m| m.pinned)
    }

    pub fn peek_lru_victim(&self) -> Option<StateCheckpointMeta> {
        let id = self.lru_head?;
        self.active.get(&id).copied()
    }

    pub fn evict_lru(&mut self) -> Option<StateCheckpointMeta> {
        let id = self.lru_head?;
        let meta = self.active.remove(&id).expect("lru_head must be active");
        assert!(!meta.pinned, "pinned checkpoint must never be in lru list");
        self.lru_remove(id);
        self.free_slots.push(id);
        self.assert_invariants();
        Some(meta)
    }

    pub fn free_slot(&mut self, handle: StateCheckpointHandle) -> Result<(), KvError> {
        if (handle.0 as usize) >= self.slot_ptrs.len() {
            return Err(KvError::InvalidCheckpointHandle(handle.0));
        }
        let Some(meta) = self.active.remove(&handle.0) else {
            return Err(KvError::DoubleFreeCheckpoint(handle.0));
        };
        if meta.pinned {
            assert!(self.pinned_count > 0, "pinned_count underflow");
            self.pinned_count -= 1;
        } else {
            self.lru_remove(handle.0);
        }
        self.free_slots.push(handle.0);
        self.assert_invariants();
        Ok(())
    }

    pub fn spill_to_hook<F>(
        &mut self,
        handle: StateCheckpointHandle,
        parent_hash: BlockHash,
        mut write_extent: F,
    ) -> Result<ParkedStateCheckpointMeta, KvError>
    where
        F: FnMut(&StateCheckpointMeta) -> Result<(), KvError>,
    {
        let meta = self
            .active
            .get(&handle.0)
            .copied()
            .ok_or(KvError::InvalidCheckpointHandle(handle.0))?;
        if meta.pinned {
            return Err(KvError::PinnedCheckpoint(handle.0));
        }
        write_extent(&meta)?;
        self.free_slot(handle)?;
        let parked = ParkedStateCheckpointMeta {
            block_hash: meta.block_hash,
            parent_hash,
            token_pos: meta.token_pos,
            byte_len: meta.byte_len,
        };
        self.spilled.insert(meta.block_hash, parked);
        Ok(parked)
    }

    pub fn restore_from_hook<F>(
        &mut self,
        arena: &mut TwoSidedSuperblockArena,
        block_hash: BlockHash,
        mut read_extent: F,
    ) -> Result<StateCheckpointMeta, KvError>
    where
        F: FnMut(&ParkedStateCheckpointMeta, CuDevicePtr) -> Result<(), KvError>,
    {
        let parked = self
            .spilled
            .get(&block_hash)
            .copied()
            .ok_or(KvError::MissingPrefixNode)?;
        let (handle, _) = self.alloc_slot_or_grow_or_evict(arena, block_hash, parked.token_pos)?;
        let device_ptr = self.slot_ptr(handle)?;
        if let Err(e) = read_extent(&parked, device_ptr) {
            let _ = self.free_slot(handle);
            return Err(e);
        }
        self.spilled.remove(&block_hash);
        Ok(self.active[&handle.0])
    }

    pub fn spilled_meta(&self, block_hash: BlockHash) -> Option<&ParkedStateCheckpointMeta> {
        self.spilled.get(&block_hash)
    }

    pub fn slot_ptr(&self, handle: StateCheckpointHandle) -> Result<CuDevicePtr, KvError> {
        self.active
            .get(&handle.0)
            .map(|m| m.device_ptr)
            .ok_or(KvError::InvalidCheckpointHandle(handle.0))
    }

    pub fn meta(&self, handle: StateCheckpointHandle) -> Option<&StateCheckpointMeta> {
        self.active.get(&handle.0)
    }

    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    pub fn aligned_slot_bytes(&self) -> usize {
        self.aligned_slot_bytes
    }

    pub fn slot_align(&self) -> usize {
        self.slot_align
    }

    pub fn owned_superblocks(&self) -> usize {
        self.owned_spans.values().map(|s| s.sb_count).sum()
    }

    pub fn capacity(&self) -> usize {
        self.active.len() + self.free_slots.len()
    }

    pub fn allocated_slots(&self) -> usize {
        self.active.len()
    }

    pub fn free_slots(&self) -> usize {
        self.free_slots.len()
    }

    pub fn pinned_slots(&self) -> usize {
        self.pinned_count
    }

    pub fn unpinned_slots(&self) -> usize {
        self.unpinned_count
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn hash_id(v: u64) -> BlockHash {
        let mut b = [0u8; 32];
        b[..8].copy_from_slice(&v.to_le_bytes());
        BlockHash(b)
    }

    #[test]
    fn state_checkpoint_pool_lru_pin_evict_and_double_free() {
        let mut pool = StateCheckpointPool::new(0x1000_0000, 4096, 3).unwrap();
        let h0 = pool.alloc_slot(hash_id(1), 64).unwrap();
        let h1 = pool.alloc_slot(hash_id(2), 128).unwrap();
        let h2 = pool.alloc_slot(hash_id(3), 192).unwrap();
        assert_eq!(pool.allocated_slots(), 3);
        assert_eq!(pool.free_slots(), 0);
        assert_eq!(pool.peek_lru_victim().unwrap().handle, h0);

        pool.pin(h0).unwrap();
        assert!(pool.is_pinned(h0));
        assert_eq!(pool.pinned_slots(), 1);
        assert_eq!(pool.peek_lru_victim().unwrap().handle, h1);

        pool.touch(h1).unwrap();
        assert_eq!(pool.peek_lru_victim().unwrap().handle, h2);

        let (h3, evicted) = pool.alloc_slot_or_evict_lru(hash_id(4), 256).unwrap();
        assert_eq!(evicted.unwrap().handle, h2);
        assert_eq!(h3, h2);
        assert!(pool.is_pinned(h0));

        pool.pin(h1).unwrap();
        pool.pin(h3).unwrap();
        assert!(pool.evict_lru().is_none());
        assert!(matches!(
            pool.alloc_slot_or_evict_lru(hash_id(5), 320),
            Err(KvError::OutOfCheckpoints)
        ));

        pool.unpin(h0).unwrap();
        let ev = pool.evict_lru().unwrap();
        assert_eq!(ev.handle, h0);
        assert!(matches!(
            pool.free_slot(h0),
            Err(KvError::DoubleFreeCheckpoint(_))
        ));
    }

    #[test]
    fn state_checkpoint_pool_arbitrary_slot_bytes_arena_grow_spill_and_reclaim() {
        let sb = 4 << 20;
        let slot_bytes = 5_000_000usize;
        let mut arena = TwoSidedSuperblockArena::new(0x2000_0000, 6 * sb, sb);
        let mut pool = StateCheckpointPool::empty_aligned(slot_bytes, 4096).unwrap();
        assert_eq!(pool.aligned_slot_bytes(), slot_bytes.div_ceil(4096) * 4096);

        let h0 = pool
            .alloc_slot_or_grow(&mut arena, hash_id(10), 384)
            .unwrap();
        assert_eq!(pool.owned_superblocks(), 2);
        assert_eq!(arena.kv_lo, 4);

        let h1 = pool
            .alloc_slot_or_grow(&mut arena, hash_id(20), 768)
            .unwrap();
        assert_eq!(pool.owned_superblocks(), 4);
        assert_eq!(arena.kv_lo, 2);

        pool.pin(h0).unwrap();
        assert!(matches!(
            pool.spill_to_hook(h0, BlockHash::ROOT, |_| Ok(())),
            Err(KvError::PinnedCheckpoint(_))
        ));

        let parked = pool
            .spill_to_hook(h1, hash_id(10), |m| {
                assert_eq!(m.byte_len, slot_bytes);
                Ok(())
            })
            .unwrap();
        assert_eq!(parked.token_pos, 768);
        assert_eq!(pool.allocated_slots(), 1);

        let restored = pool
            .restore_from_hook(&mut arena, hash_id(20), |p, ptr| {
                assert_eq!(p.byte_len, slot_bytes);
                assert_ne!(ptr, 0);
                Ok(())
            })
            .unwrap();
        assert_eq!(restored.block_hash, hash_id(20));

        pool.free_slot(restored.handle).unwrap();
        pool.free_slot(h0).unwrap();
        let reclaimed = pool.reclaim_empty_superblocks(&mut arena);
        assert_eq!(reclaimed, 4);
        assert_eq!(arena.kv_lo, 6);
        assert_eq!(pool.capacity(), 0);
    }

    #[derive(Debug, Clone)]
    enum PoolOp {
        Alloc,
        Touch(usize),
        Pin(usize),
        Unpin(usize),
        Evict,
        Free(usize),
        Reclaim,
    }

    fn pool_op_strategy() -> impl Strategy<Value = PoolOp> {
        prop_oneof![
            Just(PoolOp::Alloc),
            (0usize..16).prop_map(PoolOp::Touch),
            (0usize..16).prop_map(PoolOp::Pin),
            (0usize..16).prop_map(PoolOp::Unpin),
            Just(PoolOp::Evict),
            (0usize..16).prop_map(PoolOp::Free),
            Just(PoolOp::Reclaim),
        ]
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(32))]
        #[test]
        fn prop_state_checkpoint_pool_invariants_hold(ops in proptest::collection::vec(pool_op_strategy(), 200)) {
            let sb = 1usize << 20;
            let mut arena = TwoSidedSuperblockArena::new(0x5000_0000, 8 * sb, sb);
            let mut pool = StateCheckpointPool::empty(300_000).unwrap();
            let mut live: Vec<StateCheckpointHandle> = Vec::new();
            let mut seq = 1u64;

            for op in ops {
                match op {
                    PoolOp::Alloc => {
                        seq += 1;
                        if let Ok((h, evicted)) = pool.alloc_slot_or_grow_or_evict(&mut arena, hash_id(seq), seq as usize) {
                            if let Some(ev) = evicted {
                                prop_assert!(!ev.pinned);
                                live.retain(|&x| x != ev.handle);
                            }
                            live.push(h);
                        }
                    }
                    PoolOp::Touch(i) => {
                        if !live.is_empty() {
                            let h = live[i % live.len()];
                            pool.touch(h).unwrap();
                        }
                    }
                    PoolOp::Pin(i) => {
                        if !live.is_empty() {
                            let h = live[i % live.len()];
                            pool.pin(h).unwrap();
                        }
                    }
                    PoolOp::Unpin(i) => {
                        if !live.is_empty() {
                            let h = live[i % live.len()];
                            pool.unpin(h).unwrap();
                        }
                    }
                    PoolOp::Evict => {
                        if let Some(ev) = pool.evict_lru() {
                            prop_assert!(!ev.pinned);
                            live.retain(|&x| x != ev.handle);
                        }
                    }
                    PoolOp::Free(i) => {
                        if !live.is_empty() {
                            let h = live.swap_remove(i % live.len());
                            pool.free_slot(h).unwrap();
                        }
                    }
                    PoolOp::Reclaim => {
                        let _ = pool.reclaim_empty_superblocks(&mut arena);
                    }
                }
                prop_assert!(arena.expert_hi <= arena.kv_lo);
                prop_assert!(arena.kv_lo <= arena.total_blocks);
                prop_assert_eq!(pool.allocated_slots(), live.len());
                prop_assert_eq!(pool.allocated_slots() + pool.free_slots(), pool.capacity());
            }

            for h in live.drain(..) {
                pool.free_slot(h).unwrap();
            }
            let _ = pool.reclaim_empty_superblocks(&mut arena);
            prop_assert_eq!(pool.allocated_slots(), 0);
            prop_assert_eq!(arena.kv_lo, arena.total_blocks);
        }
    }
}
