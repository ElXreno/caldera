use crate::{BlockHash, GdpCheckpointHandle, KvError, KvPageHandle, PrefixDag, PrefixNode};
use caldera_cuda::{CuDevicePtr, CudaError, TwoSidedSuperblockArena};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};

#[inline]
pub fn assert_arena_invariants(arena: &TwoSidedSuperblockArena) -> Result<(), KvError> {
    if arena.expert_hi > arena.kv_lo || arena.kv_lo > arena.total_blocks {
        return Err(KvError::ArenaInvariantViolation {
            expert_hi: arena.expert_hi,
            kv_lo: arena.kv_lo,
            total_blocks: arena.total_blocks,
        });
    }
    Ok(())
}

pub const MIN_KV_PAGE_BYTES: usize = 64 * 1024;
pub const MAX_KV_PAGE_BYTES: usize = 256 * 1024;

pub const MISTRAL5_SDSA_PAGE_BYTES: usize = 256 * 1024;
pub const MISTRAL5_SDSA_TOKENS_PER_PAGE: usize = 384;
pub const MISTRAL5_SDSA_KV_ROW_BYTES: usize = 528;
pub const MISTRAL5_SDSA_IDX_ROW_BYTES: usize = 132;
pub const MISTRAL5_SDSA_KV_REGION_BYTES: usize =
    MISTRAL5_SDSA_TOKENS_PER_PAGE * MISTRAL5_SDSA_KV_ROW_BYTES;
pub const MISTRAL5_SDSA_IDX_REGION_BYTES: usize =
    MISTRAL5_SDSA_TOKENS_PER_PAGE * MISTRAL5_SDSA_IDX_ROW_BYTES;
pub const MISTRAL5_SDSA_TAIL_PAD_BYTES: usize =
    MISTRAL5_SDSA_PAGE_BYTES - MISTRAL5_SDSA_KV_REGION_BYTES - MISTRAL5_SDSA_IDX_REGION_BYTES;
pub const MISTRAL5_SDSA_MAIN_LAYERS: usize = 8;
pub const MISTRAL5_GDP_CHECKPOINT_BYTES: usize = 31_653_888;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvPageLayout {
    pub page_bytes: usize,
    pub tokens_per_page: usize,
    pub kv_row_bytes: usize,
    pub kv_region_offset: usize,
    pub kv_region_bytes: usize,
    pub indexer_row_bytes: usize,
    pub indexer_region_offset: usize,
    pub indexer_region_bytes: usize,
    pub tail_padding_bytes: usize,
}

impl KvPageLayout {
    pub const fn mistral5_sdsa() -> Self {
        Self {
            page_bytes: MISTRAL5_SDSA_PAGE_BYTES,
            tokens_per_page: MISTRAL5_SDSA_TOKENS_PER_PAGE,
            kv_row_bytes: MISTRAL5_SDSA_KV_ROW_BYTES,
            kv_region_offset: 0,
            kv_region_bytes: MISTRAL5_SDSA_KV_REGION_BYTES,
            indexer_row_bytes: MISTRAL5_SDSA_IDX_ROW_BYTES,
            indexer_region_offset: MISTRAL5_SDSA_KV_REGION_BYTES,
            indexer_region_bytes: MISTRAL5_SDSA_IDX_REGION_BYTES,
            tail_padding_bytes: MISTRAL5_SDSA_TAIL_PAD_BYTES,
        }
    }

    pub fn dense_gqa(page_bytes: usize, kv_row_bytes: usize) -> Result<Self, KvError> {
        if !(MIN_KV_PAGE_BYTES..=MAX_KV_PAGE_BYTES).contains(&page_bytes)
            || !page_bytes.is_power_of_two()
            || kv_row_bytes == 0
            || !page_bytes.is_multiple_of(kv_row_bytes)
        {
            return Err(KvError::InvalidPageSize {
                page_bytes,
                superblock_bytes: page_bytes,
            });
        }
        let tokens_per_page = page_bytes / kv_row_bytes;
        Ok(Self {
            page_bytes,
            tokens_per_page,
            kv_row_bytes,
            kv_region_offset: 0,
            kv_region_bytes: page_bytes,
            indexer_row_bytes: 0,
            indexer_region_offset: page_bytes,
            indexer_region_bytes: 0,
            tail_padding_bytes: 0,
        })
    }

    pub const fn kv_offset(&self, slot_in_page: usize) -> Option<usize> {
        if slot_in_page >= self.tokens_per_page {
            return None;
        }
        Some(self.kv_region_offset + slot_in_page * self.kv_row_bytes)
    }

    pub const fn indexer_offset(&self, slot_in_page: usize) -> Option<usize> {
        if slot_in_page >= self.tokens_per_page || self.indexer_row_bytes == 0 {
            return None;
        }
        Some(self.indexer_region_offset + slot_in_page * self.indexer_row_bytes)
    }

    pub const fn used_bytes(&self) -> usize {
        self.kv_region_bytes + self.indexer_region_bytes
    }

    pub const fn is_valid(&self) -> bool {
        self.kv_region_offset == 0
            && self.indexer_region_offset == self.kv_region_bytes
            && self.kv_region_bytes + self.indexer_region_bytes + self.tail_padding_bytes
                == self.page_bytes
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParkedKvBlockMeta {
    pub block_hash: BlockHash,
    pub parent_hash: BlockHash,
    pub token_count: usize,
    pub num_layers: usize,
    pub page_bytes: usize,
    pub extent_bytes: usize,
}

struct KvSuperblockState {
    free_subpages: Vec<u32>,
    refcounts: Vec<u32>,
    allocated_count: usize,
}

impl KvSuperblockState {
    fn new(pages_per_superblock: usize) -> Self {
        let mut free_subpages = Vec::with_capacity(pages_per_superblock);
        for i in (0..pages_per_superblock as u32).rev() {
            free_subpages.push(i);
        }
        Self {
            free_subpages,
            refcounts: vec![0; pages_per_superblock],
            allocated_count: 0,
        }
    }
}

pub struct PagedKvAllocator {
    base_ptr: CuDevicePtr,
    superblock_bytes: usize,
    page_bytes: usize,
    pages_per_superblock: usize,
    superblocks: BTreeMap<usize, KvSuperblockState>,
    allocated_pages: usize,
    layout: Option<KvPageLayout>,
    parked_blocks: HashMap<BlockHash, ParkedKvBlockMeta>,
}

impl PagedKvAllocator {
    pub fn new(
        base_ptr: CuDevicePtr,
        superblock_bytes: usize,
        page_bytes: usize,
    ) -> Result<Self, KvError> {
        if !(MIN_KV_PAGE_BYTES..=MAX_KV_PAGE_BYTES).contains(&page_bytes)
            || !page_bytes.is_power_of_two()
            || superblock_bytes == 0
            || !superblock_bytes.is_multiple_of(page_bytes)
        {
            return Err(KvError::InvalidPageSize {
                page_bytes,
                superblock_bytes,
            });
        }
        let pages_per_superblock = superblock_bytes / page_bytes;
        Ok(Self {
            base_ptr,
            superblock_bytes,
            page_bytes,
            pages_per_superblock,
            superblocks: BTreeMap::new(),
            allocated_pages: 0,
            layout: None,
            parked_blocks: HashMap::new(),
        })
    }

    pub fn for_arena(arena: &TwoSidedSuperblockArena, page_bytes: usize) -> Result<Self, KvError> {
        Self::new(arena.base_ptr, arena.superblock_bytes, page_bytes)
    }

    pub fn for_mistral5_sdsa(arena: &TwoSidedSuperblockArena) -> Result<Self, KvError> {
        let layout = KvPageLayout::mistral5_sdsa();
        let mut alloc = Self::for_arena(arena, layout.page_bytes)?;
        alloc.layout = Some(layout);
        Ok(alloc)
    }

    pub fn layout(&self) -> Option<KvPageLayout> {
        self.layout
    }

    pub fn set_layout(&mut self, layout: KvPageLayout) -> Result<(), KvError> {
        if layout.page_bytes != self.page_bytes || !layout.is_valid() {
            return Err(KvError::InvalidPageSize {
                page_bytes: layout.page_bytes,
                superblock_bytes: self.superblock_bytes,
            });
        }
        self.layout = Some(layout);
        Ok(())
    }

    pub fn has_free_page(&self) -> bool {
        self.superblocks
            .values()
            .any(|state| !state.free_subpages.is_empty())
    }

    pub fn alloc_page(
        &mut self,
        arena: &mut TwoSidedSuperblockArena,
    ) -> Result<KvPageHandle, KvError> {
        self.validate_arena(arena)?;
        for (&sb_idx, state) in self.superblocks.iter_mut().rev() {
            if let Some(sub) = state.free_subpages.pop() {
                state.refcounts[sub as usize] = 1;
                state.allocated_count += 1;
                self.allocated_pages += 1;
                let page_id = self.encode_page_id(sb_idx, sub)?;
                return Ok(KvPageHandle(page_id));
            }
        }
        let (sb_idx, _) = arena.alloc_kv_block()?;
        let mut state = KvSuperblockState::new(self.pages_per_superblock);
        let sub = state.free_subpages.pop().ok_or(KvError::InvalidPageSize {
            page_bytes: self.page_bytes,
            superblock_bytes: self.superblock_bytes,
        })?;
        state.refcounts[sub as usize] = 1;
        state.allocated_count = 1;
        let page_id = self.encode_page_id(sb_idx, sub)?;
        self.superblocks.insert(sb_idx, state);
        self.allocated_pages += 1;
        Ok(KvPageHandle(page_id))
    }

    pub fn retain_page(&mut self, handle: KvPageHandle) -> Result<(), KvError> {
        let (sb_idx, sub) = self.decode_page_id(handle.0);
        let state = self
            .superblocks
            .get_mut(&sb_idx)
            .ok_or(KvError::InvalidPageHandle(handle.0))?;
        if sub >= self.pages_per_superblock || state.refcounts[sub] == 0 {
            return Err(KvError::InvalidPageHandle(handle.0));
        }
        state.refcounts[sub] = state.refcounts[sub]
            .checked_add(1)
            .ok_or(KvError::RefcountOverflow(handle.0))?;
        Ok(())
    }

    pub fn page_refcount(&self, handle: KvPageHandle) -> u32 {
        let (sb_idx, sub) = self.decode_page_id(handle.0);
        self.superblocks
            .get(&sb_idx)
            .and_then(|s| s.refcounts.get(sub).copied())
            .unwrap_or(0)
    }

    pub fn alloc_pages(
        &mut self,
        arena: &mut TwoSidedSuperblockArena,
        count: usize,
    ) -> Result<Vec<KvPageHandle>, KvError> {
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            match self.alloc_page(arena) {
                Ok(h) => out.push(h),
                Err(e) => {
                    for h in out {
                        let _ = self.free_page(h);
                    }
                    let _ = self.reclaim_empty_superblocks(arena);
                    return Err(e);
                }
            }
        }
        Ok(out)
    }

    pub fn free_page(&mut self, handle: KvPageHandle) -> Result<(), KvError> {
        let (sb_idx, sub) = self.decode_page_id(handle.0);
        let state = self
            .superblocks
            .get_mut(&sb_idx)
            .ok_or(KvError::InvalidPageHandle(handle.0))?;
        if sub >= self.pages_per_superblock {
            return Err(KvError::InvalidPageHandle(handle.0));
        }
        if state.refcounts[sub] == 0 {
            return Err(KvError::DoubleFreePage(handle.0));
        }
        state.refcounts[sub] -= 1;
        if state.refcounts[sub] == 0 {
            assert!(
                state.allocated_count > 0 && self.allocated_pages > 0,
                "paged kv allocator accounting underflow"
            );
            state.allocated_count -= 1;
            state.free_subpages.push(sub as u32);
            self.allocated_pages -= 1;
        }
        Ok(())
    }

    pub fn release_for_freed_nodes(&mut self, freed: &[PrefixNode]) -> Result<usize, KvError> {
        let mut count = 0usize;
        for node in freed {
            if let Some(h) = node.kv_page {
                self.free_page(h)?;
                count += 1;
            }
        }
        Ok(count)
    }

    pub fn release_sdsa_pages(
        &mut self,
        freed_pages: &[Vec<KvPageHandle>],
    ) -> Result<usize, KvError> {
        let mut count = 0usize;
        for pages in freed_pages {
            for &h in pages {
                self.free_page(h)?;
                count += 1;
            }
        }
        Ok(count)
    }

    pub fn park_sdsa_block_with<F>(
        &mut self,
        arena: &mut TwoSidedSuperblockArena,
        dag: &mut PrefixDag,
        hash: BlockHash,
        mut write_extent: F,
    ) -> Result<ParkedKvBlockMeta, KvError>
    where
        F: FnMut(&ParkedKvBlockMeta, &[CuDevicePtr]) -> Result<(), KvError>,
    {
        self.validate_arena(arena)?;
        let node = dag.get(hash).ok_or(KvError::MissingPrefixNode)?;
        let parent_hash = node.parent;
        let token_count = node.token_count;
        let pages = dag
            .sdsa_pages(hash)
            .ok_or(KvError::MissingPrefixNode)?
            .to_vec();
        let mut ptrs = Vec::with_capacity(pages.len());
        for &h in &pages {
            ptrs.push(self.page_ptr(h)?);
        }
        let meta = ParkedKvBlockMeta {
            block_hash: hash,
            parent_hash,
            token_count,
            num_layers: pages.len(),
            page_bytes: self.page_bytes,
            extent_bytes: pages.len() * self.page_bytes,
        };
        write_extent(&meta, &ptrs)?;
        for &h in &pages {
            self.free_page(h)?;
        }
        for extra in dag.take_overflow_sdsa_pages(hash) {
            for h in extra {
                self.free_page(h)?;
            }
        }
        self.reclaim_empty_superblocks(arena);
        dag.clear_sdsa_pages(hash);
        self.parked_blocks.insert(hash, meta);
        Ok(meta)
    }

    pub fn restore_sdsa_block_with<F>(
        &mut self,
        arena: &mut TwoSidedSuperblockArena,
        dag: &mut PrefixDag,
        hash: BlockHash,
        mut read_extent: F,
    ) -> Result<Vec<KvPageHandle>, KvError>
    where
        F: FnMut(&ParkedKvBlockMeta, &[CuDevicePtr]) -> Result<(), KvError>,
    {
        self.validate_arena(arena)?;
        let meta = self
            .parked_blocks
            .get(&hash)
            .copied()
            .ok_or(KvError::MissingPrefixNode)?;
        if dag.get(hash).is_none() {
            return Err(KvError::MissingPrefixNode);
        }
        let handles = self.alloc_pages(arena, meta.num_layers)?;
        let mut ptrs = Vec::with_capacity(handles.len());
        for &h in &handles {
            ptrs.push(self.page_ptr(h)?);
        }
        if let Err(e) = read_extent(&meta, &ptrs) {
            for &h in &handles {
                let _ = self.free_page(h);
            }
            self.reclaim_empty_superblocks(arena);
            return Err(e);
        }
        dag.set_sdsa_pages(hash, handles.clone())?;
        self.parked_blocks.remove(&hash);
        Ok(handles)
    }

    pub fn parked_kv_block(&self, hash: BlockHash) -> Option<&ParkedKvBlockMeta> {
        self.parked_blocks.get(&hash)
    }

    pub fn reclaim_empty_superblocks(&mut self, arena: &mut TwoSidedSuperblockArena) -> usize {
        if arena.base_ptr != self.base_ptr || arena.superblock_bytes != self.superblock_bytes {
            return 0;
        }
        assert!(
            arena.expert_hi <= arena.kv_lo && arena.kv_lo <= arena.total_blocks,
            "arena invariant violated during kv reclaim"
        );
        let mut reclaimed = 0usize;
        while arena.kv_lo < arena.total_blocks {
            let frontier = arena.kv_lo;
            let is_empty = self
                .superblocks
                .get(&frontier)
                .is_some_and(|s| s.allocated_count == 0);
            if !is_empty {
                break;
            }
            self.superblocks.remove(&frontier);
            arena.kv_lo += 1;
            reclaimed += 1;
        }
        assert!(
            arena.expert_hi <= arena.kv_lo && arena.kv_lo <= arena.total_blocks,
            "arena invariant violated after kv reclaim"
        );
        reclaimed
    }

    pub fn is_allocated(&self, handle: KvPageHandle) -> bool {
        self.page_refcount(handle) > 0
    }

    pub fn page_ptr(&self, handle: KvPageHandle) -> Result<CuDevicePtr, KvError> {
        if !self.is_allocated(handle) {
            return Err(KvError::InvalidPageHandle(handle.0));
        }
        Ok(self.base_ptr + (handle.0 as u64) * (self.page_bytes as u64))
    }

    pub fn block_table_from_handles(&self, handles: &[KvPageHandle]) -> Result<Vec<u32>, KvError> {
        let mut table = Vec::with_capacity(handles.len());
        for &h in handles {
            if !self.is_allocated(h) {
                return Err(KvError::InvalidPageHandle(h.0));
            }
            table.push(h.0);
        }
        Ok(table)
    }

    pub fn build_block_table(&self, dag: &PrefixDag, tip: BlockHash) -> Result<Vec<u32>, KvError> {
        let chain = dag.chain(tip);
        let mut table = Vec::with_capacity(chain.len());
        for node in chain {
            if let Some(h) = node.kv_page {
                if !self.is_allocated(h) {
                    return Err(KvError::InvalidPageHandle(h.0));
                }
                table.push(h.0);
            }
        }
        Ok(table)
    }

    pub fn build_sdsa_block_tables(
        &self,
        dag: &PrefixDag,
        tip: BlockHash,
        num_layers: usize,
    ) -> Result<Vec<Vec<u32>>, KvError> {
        let chain = dag.chain(tip);
        let mut tables = vec![Vec::with_capacity(chain.len()); num_layers];
        for node in chain {
            if let Some(pages) = dag.sdsa_pages(node.hash) {
                if pages.len() != num_layers {
                    return Err(KvError::InvalidLayer {
                        layer: pages.len(),
                        num_layers,
                    });
                }
                for (l, &h) in pages.iter().enumerate() {
                    if !self.is_allocated(h) {
                        return Err(KvError::InvalidPageHandle(h.0));
                    }
                    tables[l].push(h.0);
                }
            }
        }
        Ok(tables)
    }

    pub fn base_ptr(&self) -> CuDevicePtr {
        self.base_ptr
    }

    pub fn superblock_bytes(&self) -> usize {
        self.superblock_bytes
    }

    pub fn page_bytes(&self) -> usize {
        self.page_bytes
    }

    pub fn pages_per_superblock(&self) -> usize {
        self.pages_per_superblock
    }

    pub fn allocated_pages(&self) -> usize {
        self.allocated_pages
    }

    pub fn owned_superblocks(&self) -> usize {
        self.superblocks.len()
    }

    pub fn capacity_pages(&self) -> usize {
        self.superblocks.len() * self.pages_per_superblock
    }

    fn validate_arena(&self, arena: &TwoSidedSuperblockArena) -> Result<(), KvError> {
        if arena.base_ptr != self.base_ptr || arena.superblock_bytes != self.superblock_bytes {
            return Err(KvError::ArenaMismatch);
        }
        assert_arena_invariants(arena)
    }

    fn encode_page_id(&self, sb_idx: usize, sub: u32) -> Result<u32, KvError> {
        let raw = sb_idx
            .checked_mul(self.pages_per_superblock)
            .and_then(|v| v.checked_add(sub as usize))
            .ok_or(KvError::InvalidPageHandle(u32::MAX))?;
        u32::try_from(raw).map_err(|_| KvError::InvalidPageHandle(u32::MAX))
    }

    fn decode_page_id(&self, page_id: u32) -> (usize, usize) {
        let id = page_id as usize;
        (
            id / self.pages_per_superblock,
            id % self.pages_per_superblock,
        )
    }
}

pub struct KvPageLease {
    handle: KvPageHandle,
    allocator: Arc<Mutex<PagedKvAllocator>>,
    released: bool,
}

impl KvPageLease {
    pub fn alloc(
        allocator: &Arc<Mutex<PagedKvAllocator>>,
        arena: &mut TwoSidedSuperblockArena,
    ) -> Result<Self, KvError> {
        assert_arena_invariants(arena)?;
        let handle = {
            let mut guard = allocator.lock().expect("paged kv allocator mutex poisoned");
            guard.alloc_page(arena)?
        };
        assert_arena_invariants(arena)?;
        Ok(Self {
            handle,
            allocator: Arc::clone(allocator),
            released: false,
        })
    }

    pub fn alloc_batch(
        allocator: &Arc<Mutex<PagedKvAllocator>>,
        arena: &mut TwoSidedSuperblockArena,
        count: usize,
    ) -> Result<Vec<Self>, KvError> {
        assert_arena_invariants(arena)?;
        let mut leases = Vec::with_capacity(count);
        for _ in 0..count {
            match Self::alloc(allocator, arena) {
                Ok(lease) => leases.push(lease),
                Err(e) => {
                    drop(leases);
                    let mut guard = allocator.lock().expect("paged kv allocator mutex poisoned");
                    let _ = guard.reclaim_empty_superblocks(arena);
                    return Err(e);
                }
            }
        }
        Ok(leases)
    }

    pub fn acquire(
        allocator: &Arc<Mutex<PagedKvAllocator>>,
        handle: KvPageHandle,
    ) -> Result<Self, KvError> {
        {
            let mut guard = allocator.lock().expect("paged kv allocator mutex poisoned");
            guard.retain_page(handle)?;
        }
        Ok(Self {
            handle,
            allocator: Arc::clone(allocator),
            released: false,
        })
    }

    pub fn try_clone(&self) -> Result<Self, KvError> {
        if self.released {
            return Err(KvError::DoubleFreePage(self.handle.0));
        }
        Self::acquire(&self.allocator, self.handle)
    }

    pub fn handle(&self) -> KvPageHandle {
        self.handle
    }

    pub fn device_ptr(&self) -> Result<CuDevicePtr, KvError> {
        let guard = self
            .allocator
            .lock()
            .expect("paged kv allocator mutex poisoned");
        guard.page_ptr(self.handle)
    }

    pub fn refcount(&self) -> u32 {
        let guard = self
            .allocator
            .lock()
            .expect("paged kv allocator mutex poisoned");
        guard.page_refcount(self.handle)
    }

    pub fn release(mut self) -> Result<(), KvError> {
        if self.released {
            return Err(KvError::DoubleFreePage(self.handle.0));
        }
        self.released = true;
        let mut guard = self
            .allocator
            .lock()
            .expect("paged kv allocator mutex poisoned");
        guard.free_page(self.handle)
    }
}

impl Drop for KvPageLease {
    fn drop(&mut self) {
        if self.released {
            return;
        }
        self.released = true;
        if let Ok(mut guard) = self.allocator.lock() {
            let res = guard.free_page(self.handle);
            if !std::thread::panicking() {
                assert!(
                    res.is_ok(),
                    "kv page lease drop failed for handle {}: {:?}",
                    self.handle.0,
                    res.err()
                );
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdpCheckpointMeta {
    pub handle: GdpCheckpointHandle,
    pub block_hash: BlockHash,
    pub token_pos: usize,
    pub device_ptr: CuDevicePtr,
    pub byte_len: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParkedGdpCheckpointMeta {
    pub block_hash: BlockHash,
    pub parent_hash: BlockHash,
    pub token_pos: usize,
    pub byte_len: usize,
}

struct GdpOwnedSpan {
    sb_count: usize,
    slots: Vec<u32>,
}

pub struct GdpCheckpointPool {
    slot_bytes: usize,
    slot_ptrs: Vec<CuDevicePtr>,
    free_slots: Vec<u32>,
    reusable_slot_ids: Vec<u32>,
    owned_spans: HashMap<usize, GdpOwnedSpan>,
    active: HashMap<u32, GdpCheckpointMeta>,
    spilled: HashMap<BlockHash, ParkedGdpCheckpointMeta>,
}

impl GdpCheckpointPool {
    pub fn new(base_ptr: CuDevicePtr, slot_bytes: usize, capacity: usize) -> Result<Self, KvError> {
        if slot_bytes == 0 {
            return Err(KvError::InvalidSlotSize(slot_bytes));
        }
        let mut slot_ptrs = Vec::with_capacity(capacity);
        let mut free_slots = Vec::with_capacity(capacity);
        for i in 0..capacity {
            slot_ptrs.push(base_ptr + (i as u64) * (slot_bytes as u64));
        }
        for i in (0..capacity as u32).rev() {
            free_slots.push(i);
        }
        Ok(Self {
            slot_bytes,
            slot_ptrs,
            free_slots,
            reusable_slot_ids: Vec::new(),
            owned_spans: HashMap::new(),
            active: HashMap::new(),
            spilled: HashMap::new(),
        })
    }

    pub fn empty(slot_bytes: usize) -> Result<Self, KvError> {
        if slot_bytes == 0 {
            return Err(KvError::InvalidSlotSize(slot_bytes));
        }
        Ok(Self {
            slot_bytes,
            slot_ptrs: Vec::new(),
            free_slots: Vec::new(),
            reusable_slot_ids: Vec::new(),
            owned_spans: HashMap::new(),
            active: HashMap::new(),
            spilled: HashMap::new(),
        })
    }

    pub fn for_mistral5() -> Self {
        Self::empty(MISTRAL5_GDP_CHECKPOINT_BYTES).expect("nonzero checkpoint size")
    }

    pub fn grow_from_arena(
        &mut self,
        arena: &mut TwoSidedSuperblockArena,
    ) -> Result<usize, KvError> {
        assert_arena_invariants(arena)?;
        if self.slot_bytes == 0 || arena.superblock_bytes == 0 {
            return Err(KvError::InvalidSlotSize(self.slot_bytes));
        }
        let saved_kv_lo = arena.kv_lo;
        let slots_in_sb = arena.superblock_bytes / self.slot_bytes;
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
                let slot_ptr = ptr + (i as u64) * (self.slot_bytes as u64);
                let slot_id = if let Some(reused) = self.reusable_slot_ids.pop() {
                    self.slot_ptrs[reused as usize] = slot_ptr;
                    reused
                } else {
                    let id = self.slot_ptrs.len() as u32;
                    self.slot_ptrs.push(slot_ptr);
                    id
                };
                span_slots.push(slot_id);
            }
            for &slot_id in span_slots.iter().rev() {
                self.free_slots.push(slot_id);
            }
            self.owned_spans.insert(
                sb_idx,
                GdpOwnedSpan {
                    sb_count: 1,
                    slots: span_slots,
                },
            );
            return Ok(slots_in_sb);
        }

        let n_sb = self.slot_bytes.div_ceil(arena.superblock_bytes);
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
            reused
        } else {
            let id = self.slot_ptrs.len() as u32;
            self.slot_ptrs.push(min_ptr);
            id
        };
        self.free_slots.push(slot_id);
        self.owned_spans.insert(
            min_idx,
            GdpOwnedSpan {
                sb_count: n_sb,
                slots: vec![slot_id],
            },
        );
        Ok(1)
    }

    pub fn reclaim_empty_superblocks(&mut self, arena: &mut TwoSidedSuperblockArena) -> usize {
        assert!(
            arena.expert_hi <= arena.kv_lo && arena.kv_lo <= arena.total_blocks,
            "arena invariant violated during gdp checkpoint reclaim"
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
        reclaimed
    }

    pub fn owned_superblocks(&self) -> usize {
        self.owned_spans.values().map(|s| s.sb_count).sum()
    }

    pub fn alloc_slot(
        &mut self,
        block_hash: BlockHash,
        token_pos: usize,
    ) -> Result<GdpCheckpointHandle, KvError> {
        let slot_id = self.free_slots.pop().ok_or(KvError::OutOfCheckpoints)?;
        let handle = GdpCheckpointHandle(slot_id);
        let meta = GdpCheckpointMeta {
            handle,
            block_hash,
            token_pos,
            device_ptr: self.slot_ptrs[slot_id as usize],
            byte_len: self.slot_bytes,
        };
        self.active.insert(slot_id, meta);
        Ok(handle)
    }

    pub fn alloc_slot_or_grow(
        &mut self,
        arena: &mut TwoSidedSuperblockArena,
        block_hash: BlockHash,
        token_pos: usize,
    ) -> Result<GdpCheckpointHandle, KvError> {
        if self.free_slots.is_empty() {
            self.grow_from_arena(arena)?;
        }
        self.alloc_slot(block_hash, token_pos)
    }

    pub fn attach_to_dag(
        &mut self,
        dag: &mut PrefixDag,
        hash: BlockHash,
        token_pos: usize,
    ) -> Result<GdpCheckpointHandle, KvError> {
        let existing = dag
            .get(hash)
            .ok_or(KvError::MissingPrefixNode)?
            .gdp_checkpoint;
        if let Some(h) = existing
            && self.active.contains_key(&h.0)
        {
            return Ok(h);
        }
        let handle = self.alloc_slot(hash, token_pos)?;
        if let Some(node) = dag.get_mut(hash) {
            node.gdp_checkpoint = Some(handle);
        }
        Ok(handle)
    }

    pub fn attach_to_dag_or_grow(
        &mut self,
        arena: &mut TwoSidedSuperblockArena,
        dag: &mut PrefixDag,
        hash: BlockHash,
        token_pos: usize,
    ) -> Result<GdpCheckpointHandle, KvError> {
        let existing = dag
            .get(hash)
            .ok_or(KvError::MissingPrefixNode)?
            .gdp_checkpoint;
        if let Some(h) = existing
            && self.active.contains_key(&h.0)
        {
            return Ok(h);
        }
        let handle = self.alloc_slot_or_grow(arena, hash, token_pos)?;
        if let Some(node) = dag.get_mut(hash) {
            node.gdp_checkpoint = Some(handle);
        }
        Ok(handle)
    }

    pub fn spill_to_hook<F>(
        &mut self,
        dag: &mut PrefixDag,
        handle: GdpCheckpointHandle,
        mut write_extent: F,
    ) -> Result<ParkedGdpCheckpointMeta, KvError>
    where
        F: FnMut(&GdpCheckpointMeta) -> Result<(), KvError>,
    {
        let meta = self
            .active
            .get(&handle.0)
            .copied()
            .ok_or(KvError::InvalidCheckpointHandle(handle.0))?;
        let parent_hash = dag
            .get(meta.block_hash)
            .map(|n| n.parent)
            .unwrap_or(BlockHash::ROOT);
        write_extent(&meta)?;
        self.free_slot(handle)?;
        if let Some(node) = dag.get_mut(meta.block_hash)
            && node.gdp_checkpoint == Some(handle)
        {
            node.gdp_checkpoint = None;
        }
        let parked = ParkedGdpCheckpointMeta {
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
        dag: &mut PrefixDag,
        block_hash: BlockHash,
        mut read_extent: F,
    ) -> Result<GdpCheckpointMeta, KvError>
    where
        F: FnMut(&ParkedGdpCheckpointMeta, CuDevicePtr) -> Result<(), KvError>,
    {
        let parked = self
            .spilled
            .get(&block_hash)
            .copied()
            .ok_or(KvError::MissingPrefixNode)?;
        if dag.get(block_hash).is_none() {
            return Err(KvError::MissingPrefixNode);
        }
        let handle = self.alloc_slot_or_grow(arena, block_hash, parked.token_pos)?;
        let device_ptr = self.slot_ptr(handle)?;
        if let Err(e) = read_extent(&parked, device_ptr) {
            let _ = self.free_slot(handle);
            return Err(e);
        }
        if let Some(node) = dag.get_mut(block_hash) {
            node.gdp_checkpoint = Some(handle);
        }
        self.spilled.remove(&block_hash);
        Ok(self.active[&handle.0])
    }

    pub fn spilled_meta(&self, block_hash: BlockHash) -> Option<&ParkedGdpCheckpointMeta> {
        self.spilled.get(&block_hash)
    }

    pub fn find_latest_checkpoint(
        &self,
        dag: &PrefixDag,
        tip: BlockHash,
    ) -> Option<GdpCheckpointMeta> {
        let mut cur = tip;
        while cur != BlockHash::ROOT {
            let node = dag.get(cur)?;
            if let Some(h) = node.gdp_checkpoint
                && let Some(meta) = self.active.get(&h.0)
            {
                return Some(*meta);
            }
            cur = node.parent;
        }
        None
    }

    pub fn free_slot(&mut self, handle: GdpCheckpointHandle) -> Result<(), KvError> {
        if (handle.0 as usize) >= self.slot_ptrs.len() {
            return Err(KvError::InvalidCheckpointHandle(handle.0));
        }
        if self.active.remove(&handle.0).is_none() {
            return Err(KvError::DoubleFreeCheckpoint(handle.0));
        }
        self.free_slots.push(handle.0);
        Ok(())
    }

    pub fn release_for_freed_nodes(&mut self, freed: &[PrefixNode]) -> Result<usize, KvError> {
        let mut count = 0usize;
        for node in freed {
            if let Some(h) = node.gdp_checkpoint {
                self.free_slot(h)?;
                count += 1;
            }
        }
        Ok(count)
    }

    pub fn slot_ptr(&self, handle: GdpCheckpointHandle) -> Result<CuDevicePtr, KvError> {
        self.active
            .get(&handle.0)
            .map(|m| m.device_ptr)
            .ok_or(KvError::InvalidCheckpointHandle(handle.0))
    }

    pub fn meta(&self, handle: GdpCheckpointHandle) -> Option<&GdpCheckpointMeta> {
        self.active.get(&handle.0)
    }

    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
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
}
