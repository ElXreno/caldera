use crate::{
    CU_MEM_ACCESS_FLAGS_PROT_READWRITE, CU_MEM_ALLOC_GRANULARITY_MINIMUM,
    CU_MEM_ALLOCATION_TYPE_PINNED, CU_MEM_LOCATION_TYPE_DEVICE, CuDevicePtr, CuMemAccessDesc,
    CuMemAllocationProp, CuMemHandle, CuMemLocation, CuStream, CudaError, CudaRuntime,
    CudaRuntimeRef, OwnedCuEvent, PinnedHostMmap, cu_ok,
};
use caldera_hal::HostEvictionCallback;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub const VRAM_BROKER_SLAB_BYTES: usize = 256 << 20;

pub type ArenaOwnerId = u64;

#[derive(Debug, Clone, Copy)]
pub struct VramBrokerConfig {
    pub budget_bytes: Option<usize>,
    pub headroom_bytes: usize,
    pub slab_bytes: usize,
    pub enforce_live_headroom: bool,
}

impl Default for VramBrokerConfig {
    fn default() -> Self {
        Self {
            budget_bytes: None,
            headroom_bytes: 1536 << 20,
            slab_bytes: VRAM_BROKER_SLAB_BYTES,
            enforce_live_headroom: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VramBrokerSnapshot {
    pub budget_bytes: usize,
    pub headroom_bytes: usize,
    pub slab_bytes: usize,
    pub total_physical_slabs: usize,
    pub free_physical_slabs: usize,
    pub leased_by_owner: Vec<(ArenaOwnerId, usize)>,
    pub transient_slabs: usize,
    pub swap_count: u64,
    pub reclaim_count: u64,
}

impl VramBrokerSnapshot {
    pub fn total_leased_slabs(&self) -> usize {
        self.leased_by_owner.iter().map(|&(_, n)| n).sum()
    }

    pub fn leased_slabs_for(&self, owner: ArenaOwnerId) -> usize {
        self.leased_by_owner
            .iter()
            .find(|&&(id, _)| id == owner)
            .map(|&(_, n)| n)
            .unwrap_or(0)
    }
}

#[derive(Clone, Copy)]
struct PooledPhysicalSlab {
    handle: CuMemHandle,
    last_owner: Option<ArenaOwnerId>,
}

struct VramBrokerState {
    owners: HashMap<ArenaOwnerId, String>,
    free_slabs: Vec<PooledPhysicalSlab>,
    leased_slabs: HashMap<ArenaOwnerId, usize>,
    transient_slabs: usize,
    total_physical_slabs: usize,
    swap_count: u64,
    reclaim_count: u64,
}

struct VramBrokerInner {
    rt: Arc<CudaRuntime>,
    budget_bytes: usize,
    headroom_bytes: usize,
    slab_bytes: usize,
    max_slabs: usize,
    enforce_live_headroom: bool,
    next_owner_id: AtomicU64,
    state: Mutex<VramBrokerState>,
}

impl VramBrokerInner {
    fn device_alloc_prop(rt: &CudaRuntime) -> CuMemAllocationProp {
        CuMemAllocationProp {
            r#type: CU_MEM_ALLOCATION_TYPE_PINNED,
            location: CuMemLocation {
                r#type: CU_MEM_LOCATION_TYPE_DEVICE,
                id: rt.device,
            },
            ..Default::default()
        }
    }

    fn map_handle_at(&self, addr: CuDevicePtr, handle: CuMemHandle) -> Result<(), CudaError> {
        self.rt.bind_current_thread()?;
        unsafe {
            cu_ok((self.rt.api.cu_mem_map)(
                addr,
                self.slab_bytes,
                0,
                handle,
                0,
            ))?;
            let acc = CuMemAccessDesc {
                location: CuMemLocation {
                    r#type: CU_MEM_LOCATION_TYPE_DEVICE,
                    id: self.rt.device,
                },
                flags: CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
            };
            if let Err(e) = cu_ok((self.rt.api.cu_mem_set_access)(
                addr,
                self.slab_bytes,
                &acc,
                1,
            )) {
                let _ = (self.rt.api.cu_mem_unmap)(addr, self.slab_bytes);
                return Err(e);
            }
        }
        Ok(())
    }

    fn acquire_slab_for_owner(
        &self,
        owner: Option<ArenaOwnerId>,
    ) -> Result<CuMemHandle, CudaError> {
        {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(pooled) = guard.free_slabs.pop() {
                if let (Some(prev), Some(cur)) = (pooled.last_owner, owner)
                    && prev != cur
                {
                    guard.swap_count = guard.swap_count.saturating_add(1);
                }
                if let Some(owner_id) = owner {
                    *guard.leased_slabs.entry(owner_id).or_insert(0) += 1;
                } else {
                    guard.transient_slabs += 1;
                }
                return Ok(pooled.handle);
            }
            if guard.total_physical_slabs >= self.max_slabs {
                return Err(CudaError::OutOfArena);
            }
        }

        self.rt.bind_current_thread()?;
        {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(pooled) = guard.free_slabs.pop() {
                if pooled.last_owner != owner {
                    guard.swap_count = guard.swap_count.saturating_add(1);
                }
                if let Some(owner_id) = owner {
                    *guard.leased_slabs.entry(owner_id).or_insert(0) += 1;
                } else {
                    guard.transient_slabs += 1;
                }
                return Ok(pooled.handle);
            }
            if guard.total_physical_slabs >= self.max_slabs {
                return Err(CudaError::OutOfArena);
            }
            if self.enforce_live_headroom {
                let (free_now, _) = self.rt.free_vram()?;
                let need = self.slab_bytes.saturating_add(self.headroom_bytes);
                if free_now < need {
                    return Err(CudaError::OutOfArena);
                }
            }
            guard.total_physical_slabs += 1;
            if let Some(owner_id) = owner {
                *guard.leased_slabs.entry(owner_id).or_insert(0) += 1;
            } else {
                guard.transient_slabs += 1;
            }
        }

        let prop = Self::device_alloc_prop(&self.rt);
        let mut handle: CuMemHandle = 0;
        let create_res = unsafe {
            cu_ok((self.rt.api.cu_mem_create)(
                &mut handle,
                self.slab_bytes,
                &prop,
                0,
            ))
        };
        if let Err(e) = create_res {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.total_physical_slabs = guard.total_physical_slabs.saturating_sub(1);
            if let Some(owner_id) = owner {
                if let Some(cnt) = guard.leased_slabs.get_mut(&owner_id) {
                    *cnt = cnt.saturating_sub(1);
                    if *cnt == 0 {
                        guard.leased_slabs.remove(&owner_id);
                    }
                }
            } else {
                guard.transient_slabs = guard.transient_slabs.saturating_sub(1);
            }
            return Err(e);
        }
        Ok(handle)
    }

    fn return_slab_to_free_pool(&self, handle: CuMemHandle, owner: Option<ArenaOwnerId>) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(owner_id) = owner {
            if let Some(cnt) = guard.leased_slabs.get_mut(&owner_id) {
                *cnt = cnt.saturating_sub(1);
                if *cnt == 0 {
                    guard.leased_slabs.remove(&owner_id);
                }
            }
        } else {
            guard.transient_slabs = guard.transient_slabs.saturating_sub(1);
        }
        guard.free_slabs.push(PooledPhysicalSlab {
            handle,
            last_owner: owner,
        });
    }

    fn reclaim_free_slabs(&self, max_slabs: usize) -> Result<usize, CudaError> {
        if max_slabs == 0 {
            return Ok(0);
        }
        let mut to_release: Vec<PooledPhysicalSlab> = Vec::new();
        {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let take = max_slabs.min(guard.free_slabs.len());
            for _ in 0..take {
                if let Some(s) = guard.free_slabs.pop() {
                    to_release.push(s);
                }
            }
        }
        if to_release.is_empty() {
            return Ok(0);
        }
        if let Err(e) = self.rt.bind_current_thread() {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.free_slabs.extend(to_release);
            return Err(e);
        }
        let mut released = 0usize;
        let mut first_err: Option<CudaError> = None;
        let mut remaining: Vec<PooledPhysicalSlab> = Vec::new();
        for slab in to_release {
            if first_err.is_some() {
                remaining.push(slab);
                continue;
            }
            match unsafe { cu_ok((self.rt.api.cu_mem_release)(slab.handle)) } {
                Ok(()) => released += 1,
                Err(e) => {
                    remaining.push(slab);
                    first_err = Some(e);
                }
            }
        }
        {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.total_physical_slabs = guard.total_physical_slabs.saturating_sub(released);
            guard.reclaim_count = guard.reclaim_count.saturating_add(released as u64);
            guard.free_slabs.extend(remaining);
        }
        if let Some(e) = first_err {
            return Err(e);
        }
        Ok(released)
    }
}

impl Drop for VramBrokerInner {
    fn drop(&mut self) {
        let handles: Vec<CuMemHandle> = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let out = guard.free_slabs.drain(..).map(|s| s.handle).collect();
            guard.total_physical_slabs = 0;
            out
        };
        if !handles.is_empty() {
            let _ = self.rt.bind_current_thread();
            for h in handles {
                unsafe {
                    let _ = (self.rt.api.cu_mem_release)(h);
                }
            }
        }
    }
}

#[derive(Clone)]
pub struct VramBroker {
    inner: Arc<VramBrokerInner>,
}

impl VramBroker {
    pub fn new(rt: impl CudaRuntimeRef, config: VramBrokerConfig) -> Result<Arc<Self>, CudaError> {
        let rt = rt.into_runtime_arc();
        if config.slab_bytes == 0 {
            return Err(CudaError::InvalidArg(
                "VramBroker slab_bytes must be > 0".into(),
            ));
        }
        rt.bind_current_thread()?;
        let prop = VramBrokerInner::device_alloc_prop(&rt);
        let mut min_gran = 0usize;
        unsafe {
            cu_ok((rt.api.cu_mem_get_allocation_granularity)(
                &mut min_gran,
                &prop,
                CU_MEM_ALLOC_GRANULARITY_MINIMUM,
            ))?;
        }
        if min_gran == 0 || !config.slab_bytes.is_multiple_of(min_gran) {
            return Err(CudaError::InvalidArg(format!(
                "VramBroker slab_bytes {} must be a multiple of device granularity {}",
                config.slab_bytes, min_gran
            )));
        }

        let (free_vram, total_vram) = rt.free_vram()?;
        let raw_budget = match config.budget_bytes {
            Some(b) => b,
            None => total_vram
                .saturating_sub(config.headroom_bytes)
                .min(free_vram.saturating_sub(config.headroom_bytes / 2)),
        };
        let max_slabs = raw_budget / config.slab_bytes;
        let aligned_budget = max_slabs * config.slab_bytes;

        Ok(Arc::new(Self {
            inner: Arc::new(VramBrokerInner {
                rt,
                budget_bytes: aligned_budget,
                headroom_bytes: config.headroom_bytes,
                slab_bytes: config.slab_bytes,
                max_slabs,
                enforce_live_headroom: config.enforce_live_headroom,
                next_owner_id: AtomicU64::new(1),
                state: Mutex::new(VramBrokerState {
                    owners: HashMap::new(),
                    free_slabs: Vec::new(),
                    leased_slabs: HashMap::new(),
                    transient_slabs: 0,
                    total_physical_slabs: 0,
                    swap_count: 0,
                    reclaim_count: 0,
                }),
            }),
        }))
    }

    pub fn with_budget(
        rt: impl CudaRuntimeRef,
        budget_bytes: usize,
        headroom_bytes: usize,
    ) -> Result<Arc<Self>, CudaError> {
        Self::new(
            rt,
            VramBrokerConfig {
                budget_bytes: Some(budget_bytes),
                headroom_bytes,
                slab_bytes: VRAM_BROKER_SLAB_BYTES,
                enforce_live_headroom: false,
            },
        )
    }

    pub fn runtime(&self) -> &Arc<CudaRuntime> {
        &self.inner.rt
    }

    pub fn slab_bytes(&self) -> usize {
        self.inner.slab_bytes
    }

    pub fn max_slabs(&self) -> usize {
        self.inner.max_slabs
    }

    pub fn register_owner(&self, name: &str) -> ArenaOwnerId {
        let id = self.inner.next_owner_id.fetch_add(1, Ordering::Relaxed);
        let mut guard = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.owners.insert(id, name.to_string());
        id
    }

    pub fn unregister_owner(&self, owner_id: ArenaOwnerId) {
        let mut guard = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.owners.remove(&owner_id);
        if guard.leased_slabs.get(&owner_id).copied().unwrap_or(0) == 0 {
            guard.leased_slabs.remove(&owner_id);
        }
    }

    pub fn create_arena(
        &self,
        owner_id: ArenaOwnerId,
        max_bytes: usize,
    ) -> Result<BrokeredVmmArena, CudaError> {
        BrokeredVmmArena::new(self, owner_id, max_bytes)
    }

    pub fn borrow_transient(&self, n_slabs: usize) -> Result<TransientVramLease, CudaError> {
        if n_slabs == 0 {
            return Err(CudaError::InvalidArg(
                "borrow_transient n_slabs must be >= 1".into(),
            ));
        }
        let slab_bytes = self.inner.slab_bytes;
        let byte_len = n_slabs
            .checked_mul(slab_bytes)
            .ok_or_else(|| CudaError::InvalidArg("borrow_transient byte_len overflow".into()))?;
        self.inner.rt.bind_current_thread()?;
        let mut va_base: CuDevicePtr = 0;
        unsafe {
            cu_ok((self.inner.rt.api.cu_mem_address_reserve)(
                &mut va_base,
                byte_len,
                slab_bytes,
                0,
                0,
            ))?;
        }

        let mut lease = TransientVramLease {
            broker: Arc::clone(&self.inner),
            va_base,
            reserved_bytes: byte_len,
            slab_bytes,
            handles: Vec::with_capacity(n_slabs),
        };

        for idx in 0..n_slabs {
            let h = self.inner.acquire_slab_for_owner(None)?;
            let addr = va_base + (idx * slab_bytes) as u64;
            if let Err(e) = self.inner.map_handle_at(addr, h) {
                self.inner.return_slab_to_free_pool(h, None);
                return Err(e);
            }
            lease.handles.push(h);
        }

        Ok(lease)
    }

    pub fn swap_slabs(
        &self,
        donor: &mut BrokeredVmmArena,
        donor_slabs: &[usize],
        recipient: &mut BrokeredVmmArena,
        recipient_slabs: &[usize],
    ) -> Result<usize, CudaError> {
        if donor_slabs.len() != recipient_slabs.len() {
            return Err(CudaError::InvalidArg(
                "swap_slabs donor_slabs and recipient_slabs length mismatch".into(),
            ));
        }
        if !Arc::ptr_eq(&donor.broker, &self.inner) || !Arc::ptr_eq(&recipient.broker, &self.inner)
        {
            return Err(CudaError::InvalidArg(
                "swap_slabs arenas must belong to the same VramBroker".into(),
            ));
        }
        for (i, &d_idx) in donor_slabs.iter().enumerate() {
            if d_idx >= donor.handles.len() || donor.handles[d_idx].is_none() {
                return Err(CudaError::OutOfArena);
            }
            if donor_slabs[..i].contains(&d_idx) {
                return Err(CudaError::InvalidArg(format!(
                    "duplicate donor slab index {d_idx}"
                )));
            }
        }
        for (i, &r_idx) in recipient_slabs.iter().enumerate() {
            if r_idx >= recipient.handles.len() || recipient.handles[r_idx].is_some() {
                return Err(CudaError::InvalidArg(format!(
                    "recipient slab {r_idx} out of bounds or already mapped"
                )));
            }
            if recipient_slabs[..i].contains(&r_idx) {
                return Err(CudaError::InvalidArg(format!(
                    "duplicate recipient slab index {r_idx}"
                )));
            }
        }

        for (&d_idx, &r_idx) in donor_slabs.iter().zip(recipient_slabs.iter()) {
            donor.unmap_slab(d_idx)?;
            recipient.map_slab(r_idx)?;
        }
        Ok(donor_slabs.len())
    }

    pub fn reclaim_free_slabs(&self, max_slabs: usize) -> Result<usize, CudaError> {
        self.inner.reclaim_free_slabs(max_slabs)
    }

    pub fn release_all_free_slabs(&self) -> Result<usize, CudaError> {
        let free_now = self
            .inner
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .free_slabs
            .len();
        self.inner.reclaim_free_slabs(free_now)
    }

    pub fn is_idle(&self) -> bool {
        let guard = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.transient_slabs == 0 && guard.leased_slabs.values().all(|&n| n == 0)
    }

    pub fn snapshot(&self) -> VramBrokerSnapshot {
        let guard = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut leased_by_owner: Vec<(ArenaOwnerId, usize)> = guard
            .leased_slabs
            .iter()
            .filter(|&(_, &cnt)| cnt > 0)
            .map(|(&id, &cnt)| (id, cnt))
            .collect();
        leased_by_owner.sort_by_key(|&(id, _)| id);

        VramBrokerSnapshot {
            budget_bytes: self.inner.budget_bytes,
            headroom_bytes: self.inner.headroom_bytes,
            slab_bytes: self.inner.slab_bytes,
            total_physical_slabs: guard.total_physical_slabs,
            free_physical_slabs: guard.free_slabs.len(),
            leased_by_owner,
            transient_slabs: guard.transient_slabs,
            swap_count: guard.swap_count,
            reclaim_count: guard.reclaim_count,
        }
    }
}

pub struct TransientVramLease {
    broker: Arc<VramBrokerInner>,
    va_base: CuDevicePtr,
    reserved_bytes: usize,
    slab_bytes: usize,
    handles: Vec<CuMemHandle>,
}

unsafe impl Send for TransientVramLease {}
unsafe impl Sync for TransientVramLease {}

impl TransientVramLease {
    pub fn dev_ptr(&self) -> CuDevicePtr {
        self.va_base
    }

    pub fn byte_len(&self) -> usize {
        self.handles.len() * self.slab_bytes
    }

    pub fn slab_count(&self) -> usize {
        self.handles.len()
    }
}

impl Drop for TransientVramLease {
    fn drop(&mut self) {
        let _ = self.broker.rt.bind_current_thread();
        for (idx, &h) in self.handles.iter().enumerate() {
            let addr = self.va_base + (idx * self.slab_bytes) as u64;
            unsafe {
                let _ = (self.broker.rt.api.cu_mem_unmap)(addr, self.slab_bytes);
            }
            self.broker.return_slab_to_free_pool(h, None);
        }
        self.handles.clear();
        if self.va_base != 0 && self.reserved_bytes > 0 {
            unsafe {
                let _ = (self.broker.rt.api.cu_mem_address_free)(self.va_base, self.reserved_bytes);
            }
            self.va_base = 0;
            self.reserved_bytes = 0;
        }
    }
}

pub struct BrokeredVmmArena {
    broker: Arc<VramBrokerInner>,
    owner_id: ArenaOwnerId,
    va_base: CuDevicePtr,
    reserved_bytes: usize,
    slab_bytes: usize,
    handles: Vec<Option<CuMemHandle>>,
}

unsafe impl Send for BrokeredVmmArena {}
unsafe impl Sync for BrokeredVmmArena {}

impl BrokeredVmmArena {
    pub fn new(
        broker: &VramBroker,
        owner_id: ArenaOwnerId,
        max_bytes: usize,
    ) -> Result<Self, CudaError> {
        let slab_bytes = broker.inner.slab_bytes;
        let count = max_bytes / slab_bytes;
        if count == 0 {
            return Err(CudaError::InvalidArg(format!(
                "BrokeredVmmArena max_bytes {} smaller than slab_bytes {}",
                max_bytes, slab_bytes
            )));
        }
        let reserved = count.checked_mul(slab_bytes).ok_or_else(|| {
            CudaError::InvalidArg("BrokeredVmmArena reserved_bytes overflow".into())
        })?;
        broker.inner.rt.bind_current_thread()?;
        let mut va_base: CuDevicePtr = 0;
        unsafe {
            cu_ok((broker.inner.rt.api.cu_mem_address_reserve)(
                &mut va_base,
                reserved,
                slab_bytes,
                0,
                0,
            ))?;
        }
        Ok(Self {
            broker: Arc::clone(&broker.inner),
            owner_id,
            va_base,
            reserved_bytes: reserved,
            slab_bytes,
            handles: vec![None; count],
        })
    }

    pub fn owner_id(&self) -> ArenaOwnerId {
        self.owner_id
    }

    pub fn base_ptr(&self) -> CuDevicePtr {
        self.va_base
    }

    pub fn slab_bytes(&self) -> usize {
        self.slab_bytes
    }

    pub fn slab_count(&self) -> usize {
        self.handles.len()
    }

    pub fn reserved_bytes(&self) -> usize {
        self.reserved_bytes
    }

    pub fn mapped_slabs(&self) -> usize {
        self.handles.iter().filter(|h| h.is_some()).count()
    }

    pub fn mapped_bytes(&self) -> usize {
        self.mapped_slabs() * self.slab_bytes
    }

    pub fn is_slab_mapped(&self, idx: usize) -> bool {
        idx < self.handles.len() && self.handles[idx].is_some()
    }

    pub fn slab_ptr(&self, idx: usize) -> Option<CuDevicePtr> {
        if self.is_slab_mapped(idx) {
            Some(self.va_base + (idx * self.slab_bytes) as u64)
        } else {
            None
        }
    }

    pub fn checked_slab_ptr(&self, idx: usize) -> Result<CuDevicePtr, CudaError> {
        if idx >= self.handles.len() || self.handles[idx].is_none() {
            return Err(CudaError::OutOfArena);
        }
        Ok(self.va_base + (idx * self.slab_bytes) as u64)
    }

    pub fn check_mapped_range(
        &self,
        byte_offset: usize,
        byte_len: usize,
    ) -> Result<CuDevicePtr, CudaError> {
        let end = byte_offset.checked_add(byte_len).ok_or_else(|| {
            CudaError::InvalidArg("BrokeredVmmArena::check_mapped_range overflow".into())
        })?;
        if end > self.reserved_bytes {
            return Err(CudaError::OutOfArena);
        }
        if byte_len == 0 {
            let slab_idx = byte_offset / self.slab_bytes;
            if byte_offset < self.reserved_bytes && self.handles[slab_idx].is_none() {
                return Err(CudaError::OutOfArena);
            }
            return Ok(self.va_base + byte_offset as u64);
        }
        let first_slab = byte_offset / self.slab_bytes;
        let last_slab = (end - 1) / self.slab_bytes;
        for s in first_slab..=last_slab {
            if s >= self.handles.len() || self.handles[s].is_none() {
                return Err(CudaError::OutOfArena);
            }
        }
        Ok(self.va_base + byte_offset as u64)
    }

    pub fn map_slab(&mut self, idx: usize) -> Result<CuDevicePtr, CudaError> {
        if idx >= self.handles.len() {
            return Err(CudaError::OutOfArena);
        }
        let addr = self.va_base + (idx * self.slab_bytes) as u64;
        if self.handles[idx].is_some() {
            return Ok(addr);
        }
        let handle = self.broker.acquire_slab_for_owner(Some(self.owner_id))?;
        if let Err(e) = self.broker.map_handle_at(addr, handle) {
            self.broker
                .return_slab_to_free_pool(handle, Some(self.owner_id));
            return Err(e);
        }
        self.handles[idx] = Some(handle);
        Ok(addr)
    }

    pub fn map_range(&mut self, start_idx: usize, count: usize) -> Result<CuDevicePtr, CudaError> {
        let end = start_idx
            .checked_add(count)
            .ok_or_else(|| CudaError::InvalidArg("BrokeredVmmArena::map_range overflow".into()))?;
        if end > self.handles.len() {
            return Err(CudaError::OutOfArena);
        }
        let mut newly_mapped = Vec::new();
        for idx in start_idx..end {
            let was_mapped = self.handles[idx].is_some();
            if let Err(e) = self.map_slab(idx) {
                for &m_idx in newly_mapped.iter().rev() {
                    let _ = self.unmap_slab(m_idx);
                }
                return Err(e);
            }
            if !was_mapped {
                newly_mapped.push(idx);
            }
        }
        Ok(self.va_base + (start_idx * self.slab_bytes) as u64)
    }

    pub fn unmap_slab(&mut self, idx: usize) -> Result<(), CudaError> {
        if idx >= self.handles.len() {
            return Err(CudaError::OutOfArena);
        }
        if let Some(h) = self.handles[idx] {
            self.broker.rt.bind_current_thread()?;
            let addr = self.va_base + (idx * self.slab_bytes) as u64;
            unsafe {
                cu_ok((self.broker.rt.api.cu_mem_unmap)(addr, self.slab_bytes))?;
            }
            self.handles[idx] = None;
            self.broker.return_slab_to_free_pool(h, Some(self.owner_id));
        }
        Ok(())
    }

    pub fn remap_slab(
        &mut self,
        donor_idx: usize,
        dst_idx: usize,
    ) -> Result<CuDevicePtr, CudaError> {
        if donor_idx >= self.handles.len() || dst_idx >= self.handles.len() {
            return Err(CudaError::OutOfArena);
        }
        if donor_idx == dst_idx {
            return self.checked_slab_ptr(dst_idx);
        }
        if self.handles[dst_idx].is_some() {
            return Err(CudaError::InvalidArg(format!(
                "remap_slab dst_idx {dst_idx} is already mapped"
            )));
        }
        let Some(handle) = self.handles[donor_idx] else {
            return Err(CudaError::OutOfArena);
        };
        self.broker.rt.bind_current_thread()?;
        let donor_addr = self.va_base + (donor_idx * self.slab_bytes) as u64;
        let dst_addr = self.va_base + (dst_idx * self.slab_bytes) as u64;
        unsafe {
            cu_ok((self.broker.rt.api.cu_mem_unmap)(
                donor_addr,
                self.slab_bytes,
            ))?;
        }
        self.handles[donor_idx] = None;
        if let Err(e) = self.broker.map_handle_at(dst_addr, handle) {
            if self.broker.map_handle_at(donor_addr, handle).is_ok() {
                self.handles[donor_idx] = Some(handle);
            } else {
                self.broker
                    .return_slab_to_free_pool(handle, Some(self.owner_id));
            }
            return Err(e);
        }
        self.handles[dst_idx] = Some(handle);
        Ok(dst_addr)
    }

    pub fn unmap_all(&mut self) -> Result<usize, CudaError> {
        let mut count = 0usize;
        for idx in (0..self.handles.len()).rev() {
            if self.handles[idx].is_some() {
                self.unmap_slab(idx)?;
                count += 1;
            }
        }
        Ok(count)
    }

    pub fn regrow_slabs(&mut self, target_add_bytes: usize) -> Result<usize, CudaError> {
        let mut added = 0usize;
        for idx in 0..self.handles.len() {
            if added >= target_add_bytes {
                break;
            }
            if self.handles[idx].is_none() {
                self.map_slab(idx)?;
                added += self.slab_bytes;
            }
        }
        Ok(added)
    }

    pub fn shrink_slabs_excluding(
        &mut self,
        target_release_bytes: usize,
        is_pinned: impl Fn(usize) -> bool,
    ) -> Result<usize, CudaError> {
        let mut released = 0usize;
        for idx in (0..self.handles.len()).rev() {
            if released >= target_release_bytes {
                break;
            }
            if self.handles[idx].is_some() && !is_pinned(idx) {
                self.unmap_slab(idx)?;
                released += self.slab_bytes;
            }
        }
        Ok(released)
    }
}

impl Drop for BrokeredVmmArena {
    fn drop(&mut self) {
        let _ = self.broker.rt.bind_current_thread();
        for idx in (0..self.handles.len()).rev() {
            if let Some(h) = self.handles[idx].take() {
                let addr = self.va_base + (idx * self.slab_bytes) as u64;
                unsafe {
                    let _ = (self.broker.rt.api.cu_mem_unmap)(addr, self.slab_bytes);
                }
                self.broker.return_slab_to_free_pool(h, Some(self.owner_id));
            }
        }
        if self.va_base != 0 && self.reserved_bytes > 0 {
            unsafe {
                let _ = (self.broker.rt.api.cu_mem_address_free)(self.va_base, self.reserved_bytes);
            }
            self.va_base = 0;
            self.reserved_bytes = 0;
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WarmGpuSlice {
    pub dev_ptr: CuDevicePtr,
    pub byte_len: usize,
}

impl WarmGpuSlice {
    pub const fn new(dev_ptr: CuDevicePtr, byte_len: usize) -> Self {
        Self { dev_ptr, byte_len }
    }
}

pub trait AsWarmGpuSlice: Copy {
    fn warm_dev_ptr(self) -> CuDevicePtr;
    fn warm_byte_len(self) -> usize;
}

impl AsWarmGpuSlice for WarmGpuSlice {
    fn warm_dev_ptr(self) -> CuDevicePtr {
        self.dev_ptr
    }

    fn warm_byte_len(self) -> usize {
        self.byte_len
    }
}

impl AsWarmGpuSlice for (CuDevicePtr, usize) {
    fn warm_dev_ptr(self) -> CuDevicePtr {
        self.0
    }

    fn warm_byte_len(self) -> usize {
        self.1
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WarmDemoteOutcome {
    pub copied_bytes: usize,
    pub skipped_immutable: bool,
    pub elapsed: Duration,
}

struct WarmRamBundleState {
    shadow: Option<PinnedHostMmap>,
    slice_lengths: Vec<usize>,
    payload_bytes: usize,
    populated: bool,
    demote_count: u64,
    skipped_demote_count: u64,
    promote_count: u64,
}

pub struct WarmRamBundle {
    rt: Arc<CudaRuntime>,
    immutable: bool,
    state: Mutex<WarmRamBundleState>,
}

impl WarmRamBundle {
    pub fn new(rt: impl CudaRuntimeRef, immutable: bool) -> Arc<Self> {
        Arc::new(Self {
            rt: rt.into_runtime_arc(),
            immutable,
            state: Mutex::new(WarmRamBundleState {
                shadow: None,
                slice_lengths: Vec::new(),
                payload_bytes: 0,
                populated: false,
                demote_count: 0,
                skipped_demote_count: 0,
                promote_count: 0,
            }),
        })
    }

    pub fn new_immutable(rt: impl CudaRuntimeRef) -> Arc<Self> {
        Self::new(rt, true)
    }

    pub fn new_mutable(rt: impl CudaRuntimeRef) -> Arc<Self> {
        Self::new(rt, false)
    }

    pub fn is_immutable(&self) -> bool {
        self.immutable
    }

    pub fn is_populated(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .populated
    }

    pub fn shadow_bytes(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .shadow
            .as_ref()
            .map(|b| b.len())
            .unwrap_or(0)
    }

    pub fn payload_bytes(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .payload_bytes
    }

    pub fn demote_count(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .demote_count
    }

    pub fn skipped_demote_count(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .skipped_demote_count
    }

    pub fn promote_count(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .promote_count
    }

    pub fn clear_shadow(&self) -> usize {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let freed = guard.shadow.take().map(|b| b.len()).unwrap_or(0);
        guard.populated = false;
        guard.payload_bytes = 0;
        guard.slice_lengths.clear();
        freed
    }

    pub fn demote_gpu_slices_to_warm_ram<S: AsWarmGpuSlice>(
        &self,
        slices: &[S],
        stream: CuStream,
    ) -> Result<WarmDemoteOutcome, CudaError> {
        let t0 = Instant::now();
        let mut total_bytes = 0usize;
        let mut lengths = Vec::with_capacity(slices.len());
        for &s in slices {
            let len = s.warm_byte_len();
            if len > 0 && s.warm_dev_ptr() == 0 {
                return Err(CudaError::InvalidArg(
                    "demote_gpu_slices_to_warm_ram null device pointer with non-zero length".into(),
                ));
            }
            total_bytes = total_bytes.checked_add(len).ok_or_else(|| {
                CudaError::InvalidArg("demote_gpu_slices_to_warm_ram total size overflow".into())
            })?;
            lengths.push(len);
        }

        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if self.immutable
            && guard.populated
            && guard.shadow.is_some()
            && guard.slice_lengths == lengths
        {
            guard.demote_count = guard.demote_count.saturating_add(1);
            guard.skipped_demote_count = guard.skipped_demote_count.saturating_add(1);
            return Ok(WarmDemoteOutcome {
                copied_bytes: 0,
                skipped_immutable: true,
                elapsed: t0.elapsed(),
            });
        }

        if total_bytes == 0 {
            guard.slice_lengths = lengths;
            guard.payload_bytes = 0;
            guard.populated = true;
            guard.demote_count = guard.demote_count.saturating_add(1);
            return Ok(WarmDemoteOutcome {
                copied_bytes: 0,
                skipped_immutable: false,
                elapsed: t0.elapsed(),
            });
        }

        self.rt.bind_current_thread()?;
        let need_alloc = guard.shadow.as_ref().is_none_or(|b| b.len() < total_bytes);
        guard.populated = false;
        if need_alloc {
            guard.shadow = None;
            guard.shadow = Some(PinnedHostMmap::alloc_and_register(
                &self.rt,
                total_bytes,
                total_bytes,
            )?);
        }

        let shadow = guard.shadow.as_mut().unwrap();
        let mut cursor = 0usize;
        let mut any_queued = false;
        let mut copy_res: Result<(), CudaError> = Ok(());
        for &s in slices {
            let len = s.warm_byte_len();
            if len > 0 {
                if let Err(e) =
                    self.rt
                        .copy_dtoh_pinned_async(shadow, cursor, s.warm_dev_ptr(), len, stream)
                {
                    copy_res = Err(e);
                    break;
                }
                any_queued = true;
                cursor += len;
            }
        }
        if copy_res.is_ok() {
            copy_res = (|| -> Result<(), CudaError> {
                let ev = OwnedCuEvent::new_blocking(&self.rt)?;
                ev.record(stream)?;
                ev.synchronize()?;
                Ok(())
            })();
        }
        if let Err(e) = copy_res {
            if any_queued {
                let _ = unsafe { cu_ok((self.rt.api.cu_stream_synchronize)(stream)) };
            }
            return Err(e);
        }

        guard.slice_lengths = lengths;
        guard.payload_bytes = total_bytes;
        guard.populated = true;
        guard.demote_count = guard.demote_count.saturating_add(1);

        Ok(WarmDemoteOutcome {
            copied_bytes: total_bytes,
            skipped_immutable: false,
            elapsed: t0.elapsed(),
        })
    }

    pub fn try_promote_warm_ram_to_gpu<S: AsWarmGpuSlice>(
        &self,
        slices: &[S],
        stream: CuStream,
    ) -> Result<Option<usize>, CudaError> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !guard.populated {
            return Ok(None);
        }
        if slices.len() != guard.slice_lengths.len() {
            return Err(CudaError::InvalidArg(format!(
                "promote_warm_ram_to_gpu slice count {} != stored {}",
                slices.len(),
                guard.slice_lengths.len()
            )));
        }
        for (&s, &expected_len) in slices.iter().zip(guard.slice_lengths.iter()) {
            if s.warm_byte_len() != expected_len {
                return Err(CudaError::InvalidArg(format!(
                    "promote_warm_ram_to_gpu slice byte_len {} != stored {}",
                    s.warm_byte_len(),
                    expected_len
                )));
            }
            if expected_len > 0 && s.warm_dev_ptr() == 0 {
                return Err(CudaError::InvalidArg(
                    "promote_warm_ram_to_gpu null destination device pointer".into(),
                ));
            }
        }

        if guard.payload_bytes == 0 {
            guard.promote_count = guard.promote_count.saturating_add(1);
            return Ok(Some(0));
        }

        let Some(shadow) = guard.shadow.as_ref() else {
            return Ok(None);
        };

        let mut dsts = Vec::with_capacity(slices.len());
        let mut srcs = Vec::with_capacity(slices.len());
        let mut sizes = Vec::with_capacity(slices.len());
        let mut cursor = 0usize;
        for &s in slices {
            let len = s.warm_byte_len();
            if len > 0 {
                if cursor + len > shadow.len() {
                    return Err(CudaError::OutOfArena);
                }
                dsts.push(s.warm_dev_ptr());
                srcs.push(unsafe { shadow.as_ptr().add(cursor) as *const c_void });
                sizes.push(len);
                cursor += len;
            }
        }

        self.rt.bind_current_thread()?;
        self.rt
            .memcpy_htod_batch_async(&dsts, &srcs, &sizes, stream)?;
        let sync_res = (|| -> Result<(), CudaError> {
            let ev = OwnedCuEvent::new_blocking(&self.rt)?;
            ev.record(stream)?;
            ev.synchronize()?;
            Ok(())
        })();
        if let Err(e) = sync_res {
            let _ = unsafe { cu_ok((self.rt.api.cu_stream_synchronize)(stream)) };
            return Err(e);
        }

        guard.promote_count = guard.promote_count.saturating_add(1);
        Ok(Some(cursor))
    }

    pub fn promote_warm_ram_to_gpu<S: AsWarmGpuSlice>(
        &self,
        slices: &[S],
        stream: CuStream,
    ) -> Result<usize, CudaError> {
        self.try_promote_warm_ram_to_gpu(slices, stream)?
            .ok_or_else(|| {
                CudaError::InvalidArg(
                    "promote_warm_ram_to_gpu called on unpopulated WarmRamBundle".into(),
                )
            })
    }
}

impl HostEvictionCallback for WarmRamBundle {
    fn current_bytes(&self) -> usize {
        self.shadow_bytes()
    }

    fn evict_bytes(&self, target_bytes: usize) -> usize {
        if target_bytes == 0 {
            return 0;
        }
        self.clear_shadow()
    }
}
