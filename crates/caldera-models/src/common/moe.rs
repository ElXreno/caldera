use crate::ModelError;
use crate::common::align_up;
use caldera_cpu::{
    BellExpertKind, BellSourceLayout, CallbackExpertSource, CpuError, ExpertHostSource,
    ExpertWeightSource, FallbackExpertHostSource, MAX_BELL_TASKS, MoeBell, PinnedChunkPtr,
    SharedBellClient, SharedMoeBell, mxfp4_permute_down_colmajor, mxfp4_sparse_down_fits,
};
use caldera_cuda::{
    ArenaOwnerId, ChunkPinLease, CuDevicePtr, CuStream, CudaError, CudaRuntime,
    HostExpertDiskFallback, HostVmmExpertStore, MappedBellBuffer, OwnedCuEvent, PinnedHostMmap,
    SideStreamForkJoin, VramBroker, WarmRamBundle,
};
use caldera_hal::{
    BrokerClientId, EvictionTier, HardwareCaps, HostEvictionCallback, HostMemoryBroker,
};
use caldera_kv::{AsyncPromotionOp, ExpertCacheBank, SeededSlot};
use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

pub struct HostExpertStoreEvictor {
    store: Arc<HostVmmExpertStore>,
    disk_fallback: Arc<dyn HostExpertDiskFallback>,
    desired_bytes: usize,
    is_demoted: Arc<AtomicBool>,
    alive: Arc<AtomicBool>,
    down_colmajor_geom: Option<DownColmajorGeom>,
}

impl HostExpertStoreEvictor {
    pub fn new(
        store: Arc<HostVmmExpertStore>,
        disk_fallback: Arc<dyn HostExpertDiskFallback>,
        desired_bytes: usize,
        is_demoted: Arc<AtomicBool>,
        alive: Arc<AtomicBool>,
        down_colmajor_geom: Option<DownColmajorGeom>,
    ) -> Self {
        Self {
            store,
            disk_fallback,
            desired_bytes,
            is_demoted,
            alive,
            down_colmajor_geom,
        }
    }
}

impl HostEvictionCallback for HostExpertStoreEvictor {
    fn current_bytes(&self) -> usize {
        self.store.mapped_bytes()
    }

    fn desired_bytes(&self) -> usize {
        if !self.alive.load(Ordering::Acquire) || self.is_demoted.load(Ordering::Acquire) {
            return self.store.mapped_bytes();
        }
        self.desired_bytes
    }

    fn evict_bytes(&self, target_bytes: usize) -> usize {
        if target_bytes == 0 {
            return 0;
        }
        self.store.shrink_unpinned(target_bytes).unwrap_or(0)
    }

    fn regrow_bytes(&self, target_bytes: usize) -> usize {
        if target_bytes == 0
            || !self.alive.load(Ordering::Acquire)
            || self.is_demoted.load(Ordering::Acquire)
        {
            return 0;
        }
        let before = self.store.mapped_bytes();
        let capped = target_bytes.min(self.desired_bytes.saturating_sub(before));
        if capped == 0 {
            return 0;
        }
        let experts_per_chunk = self.store.experts_per_chunk();
        let chunks_per_layer = self.store.chunks_per_layer();
        let experts_per_layer = self.store.experts_per_layer();
        let blob_bytes = self.store.expert_blob_bytes();
        let fb = &self.disk_fallback;
        let alive = &self.alive;
        let is_demoted = &self.is_demoted;
        let down_colmajor_geom = self.down_colmajor_geom;
        match self.store.regrow_chunks(capped, |chunk_idx, slice| {
            if !alive.load(Ordering::Acquire) || is_demoted.load(Ordering::Acquire) {
                return Err(CudaError::InvalidArg("host expert regrow cancelled".into()));
            }
            let layer = chunk_idx / chunks_per_layer;
            let in_layer = chunk_idx % chunks_per_layer;
            let e_start = in_layer * experts_per_chunk;
            let e_end = (e_start + experts_per_chunk).min(experts_per_layer);
            let count = e_end.saturating_sub(e_start);
            if count == 0 {
                return Ok(());
            }
            let payload_bytes = count * blob_bytes;
            let mut reqs: Vec<(usize, &mut [u8])> = slice[..payload_bytes]
                .chunks_exact_mut(blob_bytes)
                .enumerate()
                .map(|(local_i, dst)| (e_start + local_i, dst))
                .collect();
            let _ = fb.read_experts_batch(layer, &mut reqs)?;
            if let Some(geom) = down_colmajor_geom {
                permute_expert_chunk_down_colmajor(
                    &mut slice[..payload_bytes],
                    blob_bytes,
                    count,
                    geom,
                );
            }
            Ok(())
        }) {
            Ok(added) => added,
            Err(_) => self.store.mapped_bytes().saturating_sub(before),
        }
    }
}

pub struct WarmShadowEvictor {
    bundle: Arc<WarmRamBundle>,
}

impl WarmShadowEvictor {
    pub fn new(bundle: Arc<WarmRamBundle>) -> Self {
        Self { bundle }
    }
}

impl HostEvictionCallback for WarmShadowEvictor {
    fn current_bytes(&self) -> usize {
        self.bundle.shadow_bytes()
    }

    fn evict_bytes(&self, target_bytes: usize) -> usize {
        if target_bytes == 0 {
            return 0;
        }
        self.bundle.clear_shadow()
    }
}

pub struct HostBrokerRegistration {
    broker: Arc<HostMemoryBroker>,
    client_ids: Vec<BrokerClientId>,
    accounted_pinned: usize,
    alive: Arc<AtomicBool>,
}

impl HostBrokerRegistration {
    pub fn new(
        broker: Arc<HostMemoryBroker>,
        client_ids: Vec<BrokerClientId>,
        accounted_pinned: usize,
        alive: Arc<AtomicBool>,
    ) -> Self {
        Self {
            broker,
            client_ids,
            accounted_pinned,
            alive,
        }
    }
}

impl Drop for HostBrokerRegistration {
    fn drop(&mut self) {
        self.alive.store(false, Ordering::Release);
        for id in self.client_ids.drain(..) {
            self.broker.unregister_client(id);
        }
        if self.accounted_pinned > 0
            && let Ok(pos) = isize::try_from(self.accounted_pinned)
        {
            self.broker
                .record_accounted_bytes(EvictionTier::AccountedPinned, -pos);
        }
    }
}

pub struct VramOwnerGuard {
    broker: Option<Arc<VramBroker>>,
    owner_id: ArenaOwnerId,
}

impl VramOwnerGuard {
    pub fn new(broker: Arc<VramBroker>, owner_id: ArenaOwnerId) -> Self {
        Self {
            broker: Some(broker),
            owner_id,
        }
    }

    pub fn disarm(&mut self) {
        self.broker = None;
    }
}

impl Drop for VramOwnerGuard {
    fn drop(&mut self) {
        if let Some(ref broker) = self.broker {
            broker.unregister_owner(self.owner_id);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DownColmajorGeom {
    pub up_bytes: usize,
    pub n_embd: usize,
    pub n_ff: usize,
}

pub fn detect_mxfp4_down_colmajor(
    expert_up_bytes: usize,
    n_embd: usize,
    n_ff: usize,
) -> Option<DownColmajorGeom> {
    if mxfp4_sparse_down_fits(n_embd, n_ff)
        && n_embd.is_multiple_of(128)
        && n_ff.is_multiple_of(128)
        && expert_up_bytes.is_multiple_of(16)
    {
        Some(DownColmajorGeom {
            up_bytes: expert_up_bytes,
            n_embd,
            n_ff,
        })
    } else {
        None
    }
}

pub fn permute_expert_blob_down_colmajor(blob: &mut [u8], geom: DownColmajorGeom) {
    if geom.up_bytes < blob.len() {
        mxfp4_permute_down_colmajor(&mut blob[geom.up_bytes..], geom.n_embd, geom.n_ff);
    }
}

pub fn permute_expert_chunk_down_colmajor(
    chunk: &mut [u8],
    expert_blob_bytes: usize,
    count: usize,
    geom: DownColmajorGeom,
) {
    if geom.up_bytes >= expert_blob_bytes {
        return;
    }
    for ei in 0..count {
        let base = ei * expert_blob_bytes;
        if base + expert_blob_bytes <= chunk.len() {
            mxfp4_permute_down_colmajor(
                &mut chunk[base + geom.up_bytes..base + expert_blob_bytes],
                geom.n_embd,
                geom.n_ff,
            );
        }
    }
}

pub struct InFlightPromotionBatch {
    pub ops: Vec<AsyncPromotionOp>,
    pub leases: Vec<ChunkPinLease>,
    pub event: OwnedCuEvent,
}

impl Drop for InFlightPromotionBatch {
    fn drop(&mut self) {
        if !self.leases.is_empty() {
            let _ = self.event.synchronize();
            self.leases.clear();
        }
    }
}

pub fn build_bell_weight_source(
    expert_store: Arc<HostVmmExpertStore>,
    fallback: Arc<dyn HostExpertDiskFallback>,
    blob_bytes: usize,
) -> Arc<dyn ExpertWeightSource> {
    let store_for_pin = Arc::clone(&expert_store);
    let store_for_unpin = expert_store;
    let fb_single = Arc::clone(&fallback);
    let fb_batch = fallback;
    Arc::new(CallbackExpertSource::with_batch(
        move |layer: u32, expert_id: u32| -> Option<PinnedChunkPtr> {
            let coord = store_for_pin
                .locate(layer as usize, expert_id as usize)
                .ok()?;
            let (chunk_addr, chunk_len) = store_for_pin.pin_chunk(coord.chunk_idx)?;
            let end = coord.offset_in_chunk.checked_add(blob_bytes)?;
            if end > chunk_len {
                store_for_pin.unpin_chunk(coord.chunk_idx);
                return None;
            }
            Some(PinnedChunkPtr {
                ptr: (chunk_addr + coord.offset_in_chunk as u64) as *const u8,
                len: blob_bytes,
                chunk_id: coord.chunk_idx as u32,
            })
        },
        move |chunk_id: u32| {
            store_for_unpin.unpin_chunk(chunk_id as usize);
        },
        move |layer: u32, expert_id: u32, fallback_buf: &mut Vec<u8>| -> Result<usize, CpuError> {
            if fallback_buf.len() < blob_bytes {
                fallback_buf.resize(blob_bytes, 0);
            }
            fb_single
                .read_expert(
                    layer as usize,
                    expert_id as usize,
                    &mut fallback_buf[..blob_bytes],
                )
                .map_err(|e| CpuError::InvalidDimensions(e.to_string()))
        },
        move |layer: u32, reqs: &mut [(u32, &mut [u8])]| -> Result<usize, CpuError> {
            let mut conv: Vec<(usize, &mut [u8])> = reqs
                .iter_mut()
                .map(|(eid, dst)| (*eid as usize, &mut **dst))
                .collect();
            fb_batch
                .read_experts_batch(layer as usize, &mut conv)
                .map_err(|e| CpuError::InvalidDimensions(e.to_string()))
        },
    ))
}

#[allow(clippy::too_many_arguments)]
pub fn create_moe_bell_for_store(
    caps: &HardwareCaps,
    bell_ctrl: &MappedBellBuffer,
    bell_payload: &MappedBellBuffer,
    expert_store: Arc<HostVmmExpertStore>,
    disk_fallback: Arc<dyn HostExpertDiskFallback>,
    expert_blob_bytes: usize,
    worker_cores: Vec<usize>,
    down_colmajor: bool,
) -> Result<MoeBell, ModelError> {
    let bell_region = bell_ctrl.as_bell_region(bell_payload)?;
    let bell_source = build_bell_weight_source(expert_store, disk_fallback, expert_blob_bytes);
    let bell = MoeBell::with_cores(
        bell_region,
        worker_cores,
        20,
        caps.cpu.umwait_max_time,
        bell_source,
    )
    .map_err(|e| ModelError::InvalidConfig(format!("failed to start MoeBell: {e}")))?;
    bell.set_down_colmajor(down_colmajor);
    Ok(bell)
}

pub struct SharedBellRegistration {
    client: SharedBellClient,
}

impl SharedBellRegistration {
    pub fn client(&self) -> &SharedBellClient {
        &self.client
    }
}

impl std::ops::Deref for SharedBellRegistration {
    type Target = SharedBellClient;

    fn deref(&self) -> &Self::Target {
        &self.client
    }
}

impl Drop for SharedBellRegistration {
    fn drop(&mut self) {
        self.client
            .shared_bell()
            .unregister_source(self.client.source_id());
    }
}

pub fn register_store_on_shared_bell(
    shared_bell: &Arc<SharedMoeBell>,
    bell_ctrl: &MappedBellBuffer,
    bell_payload: &MappedBellBuffer,
    expert_store: Arc<HostVmmExpertStore>,
    disk_fallback: Arc<dyn HostExpertDiskFallback>,
    down_colmajor: bool,
) -> Result<SharedBellRegistration, ModelError> {
    register_store_on_shared_bell_with_kind(
        shared_bell,
        bell_ctrl,
        bell_payload,
        expert_store,
        disk_fallback,
        down_colmajor,
        BellExpertKind::MxFp4Relu2,
    )
}

pub fn register_store_on_shared_bell_with_kind(
    shared_bell: &Arc<SharedMoeBell>,
    bell_ctrl: &MappedBellBuffer,
    bell_payload: &MappedBellBuffer,
    expert_store: Arc<HostVmmExpertStore>,
    disk_fallback: Arc<dyn HostExpertDiskFallback>,
    down_colmajor: bool,
    expert_kind: BellExpertKind,
) -> Result<SharedBellRegistration, ModelError> {
    let region = bell_ctrl.as_bell_region(bell_payload)?;
    let layout = BellSourceLayout::new(
        expert_store.num_layers(),
        expert_store.experts_per_layer(),
        expert_store.expert_blob_bytes(),
        expert_store.chunk_bytes(),
    )
    .with_region(region)
    .with_down_colmajor(down_colmajor)
    .with_expert_kind(expert_kind);
    let primary: Arc<dyn ExpertHostSource> = expert_store;
    let fb_single = Arc::clone(&disk_fallback);
    let fb_batch = disk_fallback;
    let source = Arc::new(FallbackExpertHostSource::with_batch(
        primary,
        move |layer, expert_id, dst| {
            fb_single
                .read_expert(layer, expert_id, dst)
                .map_err(|e| CpuError::InvalidDimensions(e.to_string()))
        },
        move |layer, reqs| {
            fb_batch
                .read_experts_batch(layer, reqs)
                .map_err(|e| CpuError::InvalidDimensions(e.to_string()))
        },
    ));
    let id = shared_bell
        .try_register_source(source, layout)
        .map_err(|e| ModelError::InvalidConfig(format!("failed to register SharedMoeBell: {e}")))?;
    Ok(SharedBellRegistration {
        client: shared_bell.client(id),
    })
}

pub fn seed_expert_cache_to_vram(
    rt: &CudaRuntime,
    expert_store: &HostVmmExpertStore,
    disk_fallback: &dyn HostExpertDiskFallback,
    seeded_slots: Vec<SeededSlot>,
    expert_blob_bytes: usize,
) -> Result<(), ModelError> {
    let mut init_leases: Vec<ChunkPinLease> = Vec::with_capacity(256);
    let mut init_dsts: Vec<CuDevicePtr> = Vec::with_capacity(256);
    let mut init_srcs: Vec<*const c_void> = Vec::with_capacity(256);
    let mut init_sizes: Vec<usize> = Vec::with_capacity(256);
    let mut disk_only: Vec<SeededSlot> = Vec::new();

    let flush_batch = |leases: &mut Vec<ChunkPinLease>,
                       dsts: &mut Vec<CuDevicePtr>,
                       srcs: &mut Vec<*const c_void>,
                       sizes: &mut Vec<usize>|
     -> Result<(), ModelError> {
        if leases.is_empty() {
            return Ok(());
        }
        let copy_res = rt.memcpy_htod_batch_async(dsts, srcs, sizes, rt.copy_stream);
        let sync_res = rt.blocking_sync_copy();
        dsts.clear();
        srcs.clear();
        sizes.clear();
        leases.clear();
        copy_res?;
        sync_res?;
        Ok(())
    };

    for slot_info in seeded_slots {
        if slot_info.dst_device_ptr == 0 {
            continue;
        }
        let coord = expert_store.locate(slot_info.layer, slot_info.expert_id)?;
        if let Ok(lease) = expert_store.pin_chunk_lease(coord.chunk_idx) {
            let end = coord
                .offset_in_chunk
                .checked_add(expert_blob_bytes)
                .ok_or_else(|| ModelError::InvalidConfig("expert slice offset overflow".into()))?;
            let chunk_slice = lease.as_slice();
            if end > chunk_slice.len() {
                drop(lease);
                return Err(ModelError::Cuda(CudaError::OutOfArena));
            }
            let exp_slice = &chunk_slice[coord.offset_in_chunk..end];
            init_dsts.push(slot_info.dst_device_ptr);
            init_srcs.push(exp_slice.as_ptr() as *const c_void);
            init_sizes.push(expert_blob_bytes);
            init_leases.push(lease);
            if init_leases.len() >= 256 {
                flush_batch(
                    &mut init_leases,
                    &mut init_dsts,
                    &mut init_srcs,
                    &mut init_sizes,
                )?;
            }
        } else {
            disk_only.push(slot_info);
        }
    }
    flush_batch(
        &mut init_leases,
        &mut init_dsts,
        &mut init_srcs,
        &mut init_sizes,
    )?;

    if disk_only.is_empty() {
        return Ok(());
    }

    disk_only.sort_unstable_by_key(|s| (s.layer, s.expert_id));
    let slot_stride = align_up(expert_blob_bytes.max(1), 4096);
    let batch_n = ((128 << 20) / slot_stride)
        .clamp(1, 16)
        .min(disk_only.len());
    let bank_bytes = batch_n * slot_stride;
    let store_rt = expert_store.runtime();
    let mut banks = [
        PinnedHostMmap::alloc_and_register(store_rt, bank_bytes, 0)?,
        PinnedHostMmap::alloc_and_register(store_rt, bank_bytes, 0)?,
    ];
    let evs = [
        OwnedCuEvent::new_blocking(store_rt)?,
        OwnedCuEvent::new_blocking(store_rt)?,
    ];
    let mut in_flight = [false; 2];
    let mut cur = 0usize;

    let res: Result<(), ModelError> = (|| {
        for chunk in disk_only.chunks(batch_n) {
            if in_flight[cur] {
                evs[cur].synchronize()?;
                in_flight[cur] = false;
            }
            {
                let bank_slice = &mut banks[cur].as_bytes_mut()[..chunk.len() * slot_stride];
                let mut reqs: Vec<(usize, usize, &mut [u8])> = chunk
                    .iter()
                    .zip(bank_slice.chunks_exact_mut(slot_stride))
                    .map(|(slot, slice)| {
                        (slot.layer, slot.expert_id, &mut slice[..expert_blob_bytes])
                    })
                    .collect();
                let _ = disk_fallback.read_experts_multi_layer(&mut reqs)?;
            }
            for (i, slot) in chunk.iter().enumerate() {
                rt.copy_htod_pinned_async(
                    slot.dst_device_ptr,
                    &banks[cur],
                    i * slot_stride,
                    expert_blob_bytes,
                    rt.copy_stream,
                )?;
            }
            evs[cur].record(rt.copy_stream)?;
            in_flight[cur] = true;
            cur ^= 1;
        }
        Ok(())
    })();
    let sync_res = rt.blocking_sync_copy();
    res?;
    sync_res?;
    Ok(())
}

pub fn poll_and_sync_promotions_common(
    _rt: &CudaRuntime,
    _expert_store: &HostVmmExpertStore,
    expert_cache: &mut ExpertCacheBank,
    in_flight_promotions: &mut Vec<InFlightPromotionBatch>,
    sync_all: bool,
) -> Result<bool, ModelError> {
    if in_flight_promotions.is_empty() {
        return Ok(false);
    }
    let mut remaining = Vec::new();
    let mut any_completed = false;
    let mut iter = std::mem::take(in_flight_promotions).into_iter();
    while let Some(mut batch) = iter.next() {
        let ready = if sync_all {
            match batch.event.synchronize() {
                Ok(()) => true,
                Err(e) => {
                    remaining.push(batch);
                    remaining.extend(iter);
                    *in_flight_promotions = remaining;
                    return Err(ModelError::Cuda(e));
                }
            }
        } else {
            match batch.event.query_ready() {
                Ok(r) => r,
                Err(e) => {
                    remaining.push(batch);
                    remaining.extend(iter);
                    *in_flight_promotions = remaining;
                    return Err(ModelError::Cuda(e));
                }
            }
        };
        if ready {
            batch.leases.clear();
            let ops = std::mem::take(&mut batch.ops);
            let mut ops_iter = ops.into_iter();
            while let Some(op) = ops_iter.next() {
                if let Err(e) = expert_cache.complete_promotion(&op) {
                    expert_cache.abort_promotion(&op);
                    for rest_op in ops_iter {
                        expert_cache.abort_promotion(&rest_op);
                    }
                    remaining.extend(iter);
                    *in_flight_promotions = remaining;
                    return Err(ModelError::Kv(e));
                }
            }
            any_completed = true;
        } else {
            remaining.push(batch);
        }
    }
    *in_flight_promotions = remaining;
    Ok(any_completed)
}

struct PromoBatchLeaseGuard<'a> {
    rt: &'a CudaRuntime,
    stream: CuStream,
    leases: Vec<ChunkPinLease>,
    needs_sync: bool,
}

impl Drop for PromoBatchLeaseGuard<'_> {
    fn drop(&mut self) {
        if !self.leases.is_empty() {
            if self.needs_sync {
                let _ = self.rt.blocking_sync_stream(self.stream);
            }
            self.leases.clear();
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn schedule_async_promotions_common(
    rt: &CudaRuntime,
    promo_stream: CuStream,
    promo_comp_ev: &OwnedCuEvent,
    expert_store: &HostVmmExpertStore,
    disk_fallback: &dyn HostExpertDiskFallback,
    expert_cache: &mut ExpertCacheBank,
    in_flight_promotions: &mut Vec<InFlightPromotionBatch>,
    expert_blob_bytes: usize,
    queued: Vec<AsyncPromotionOp>,
) -> Result<bool, ModelError> {
    if queued.is_empty() {
        return Ok(false);
    }
    const PROMO_SUB_BATCH: usize = 64;
    let store_rt = expert_store.runtime();
    let mut queued_iter = queued.into_iter();
    let mut batch_ops: Vec<AsyncPromotionOp> = Vec::with_capacity(PROMO_SUB_BATCH);
    let mut disk_ops: Vec<AsyncPromotionOp> = Vec::new();
    let mut cur_op: Option<AsyncPromotionOp> = None;

    let res: Result<(), ModelError> = (|| {
        promo_comp_ev.record(rt.compute_stream)?;
        promo_comp_ev.stream_wait(promo_stream)?;

        let mut lease_guard = PromoBatchLeaseGuard {
            rt,
            stream: promo_stream,
            leases: Vec::with_capacity(PROMO_SUB_BATCH),
            needs_sync: false,
        };
        let mut batch_dsts: Vec<CuDevicePtr> = Vec::with_capacity(PROMO_SUB_BATCH);
        let mut batch_srcs: Vec<*const c_void> = Vec::with_capacity(PROMO_SUB_BATCH);
        let mut batch_sizes: Vec<usize> = Vec::with_capacity(PROMO_SUB_BATCH);

        let flush_sub_batch = |batch_ops: &mut Vec<AsyncPromotionOp>,
                               lease_guard: &mut PromoBatchLeaseGuard<'_>,
                               batch_dsts: &mut Vec<CuDevicePtr>,
                               batch_srcs: &mut Vec<*const c_void>,
                               batch_sizes: &mut Vec<usize>,
                               in_flight: &mut Vec<InFlightPromotionBatch>|
         -> Result<(), ModelError> {
            if batch_ops.is_empty() {
                return Ok(());
            }
            lease_guard.needs_sync = true;
            rt.memcpy_htod_batch_async(batch_dsts, batch_srcs, batch_sizes, promo_stream)?;
            batch_dsts.clear();
            batch_srcs.clear();
            batch_sizes.clear();
            let ev = OwnedCuEvent::new_blocking(store_rt)?;
            ev.record(promo_stream)?;
            let committed_leases = std::mem::take(&mut lease_guard.leases);
            lease_guard.needs_sync = false;
            in_flight.push(InFlightPromotionBatch {
                ops: std::mem::take(batch_ops),
                leases: committed_leases,
                event: ev,
            });
            Ok(())
        };

        for op in queued_iter.by_ref() {
            if op.dst_device_ptr == 0 {
                if let Err(e) = expert_cache.complete_promotion(&op) {
                    cur_op = Some(op);
                    return Err(ModelError::Kv(e));
                }
                continue;
            }
            cur_op = Some(op);
            let coord = expert_store.locate(op.layer, op.expert_id)?;
            if let Ok(lease) = expert_store.pin_chunk_lease(coord.chunk_idx) {
                let end = coord
                    .offset_in_chunk
                    .checked_add(expert_blob_bytes)
                    .ok_or_else(|| {
                        ModelError::InvalidConfig("promotion offset_in_chunk overflow".into())
                    })?;
                let slice = lease.as_slice();
                if end > slice.len() {
                    drop(lease);
                    return Err(ModelError::Cuda(CudaError::OutOfArena));
                }
                let exp_slice = &slice[coord.offset_in_chunk..end];
                batch_dsts.push(op.dst_device_ptr);
                batch_srcs.push(exp_slice.as_ptr() as *const c_void);
                batch_sizes.push(expert_blob_bytes);
                lease_guard.leases.push(lease);
                batch_ops.push(op);
                cur_op = None;
                if batch_ops.len() >= PROMO_SUB_BATCH {
                    flush_sub_batch(
                        &mut batch_ops,
                        &mut lease_guard,
                        &mut batch_dsts,
                        &mut batch_srcs,
                        &mut batch_sizes,
                        in_flight_promotions,
                    )?;
                }
            } else {
                disk_ops.push(op);
                cur_op = None;
            }
        }
        flush_sub_batch(
            &mut batch_ops,
            &mut lease_guard,
            &mut batch_dsts,
            &mut batch_srcs,
            &mut batch_sizes,
            in_flight_promotions,
        )?;
        if !disk_ops.is_empty() {
            disk_ops.sort_unstable_by_key(|o| (o.layer, o.expert_id));
            let slot_stride = align_up(expert_blob_bytes.max(1), 4096);
            let batch_n = disk_ops.len().min(16);
            let mut stage = PinnedHostMmap::alloc_and_register(store_rt, batch_n * slot_stride, 0)?;
            let ev = OwnedCuEvent::new_blocking(store_rt)?;
            while !disk_ops.is_empty() {
                let take = disk_ops.len().min(batch_n);
                let chunk: Vec<AsyncPromotionOp> = disk_ops.drain(..take).collect();
                let res_chunk: Result<(), ModelError> = (|| {
                    {
                        let stage_bytes = &mut stage.as_bytes_mut()[..chunk.len() * slot_stride];
                        let mut reqs: Vec<(usize, usize, &mut [u8])> = chunk
                            .iter()
                            .zip(stage_bytes.chunks_exact_mut(slot_stride))
                            .map(|(op, dst)| {
                                (op.layer, op.expert_id, &mut dst[..expert_blob_bytes])
                            })
                            .collect();
                        let _ = disk_fallback.read_experts_multi_layer(&mut reqs)?;
                    }
                    for (i, op) in chunk.iter().enumerate() {
                        if let Err(e) = rt.copy_htod_pinned_async(
                            op.dst_device_ptr,
                            &stage,
                            i * slot_stride,
                            expert_blob_bytes,
                            promo_stream,
                        ) {
                            let _ = rt.blocking_sync_stream(promo_stream);
                            return Err(ModelError::Cuda(e));
                        }
                    }
                    if let Err(e) = ev.record(promo_stream) {
                        let _ = rt.blocking_sync_stream(promo_stream);
                        return Err(ModelError::Cuda(e));
                    }
                    ev.synchronize()?;
                    Ok(())
                })();
                if let Err(e) = res_chunk {
                    for op in chunk {
                        expert_cache.abort_promotion(&op);
                    }
                    return Err(e);
                }
                for (ci, op) in chunk.iter().enumerate() {
                    if let Err(e) = expert_cache.complete_promotion(op) {
                        for rem in &chunk[ci..] {
                            expert_cache.abort_promotion(rem);
                        }
                        return Err(ModelError::Kv(e));
                    }
                }
            }
        }
        Ok(())
    })();

    if let Err(e) = res {
        for op in batch_ops.drain(..) {
            expert_cache.abort_promotion(&op);
        }
        for op in disk_ops.drain(..) {
            expert_cache.abort_promotion(&op);
        }
        if let Some(op) = cur_op.take() {
            expert_cache.abort_promotion(&op);
        }
        for op in queued_iter {
            expert_cache.abort_promotion(&op);
        }
        return Err(e);
    }
    Ok(true)
}

pub fn select_prefill_cpu_cold_groups(
    chunk_len: usize,
    bell_bank_tasks: usize,
    hot_groups: &[(usize, Vec<u32>)],
    cold_groups: &mut Vec<(usize, Vec<u32>)>,
) -> Vec<(usize, Vec<u32>)> {
    if cold_groups.is_empty() {
        return Vec::new();
    }
    cold_groups.sort_unstable_by_key(|g| g.1.len());
    let total_cold = cold_groups.len();
    let mut cpu_groups: Vec<(usize, Vec<u32>)> = Vec::new();
    let mut pcie_cold = Vec::with_capacity(total_cold);
    let mut cpu_cost = 0.0f32;
    let mut cpu_tasks_total = 0usize;

    if chunk_len <= 4 {
        let mut pcie_cost = (total_cold as f32) * 1.05;
        for (eid, tasks) in cold_groups.drain(..) {
            let b = tasks.len();
            let exp_cpu_cost = 1.0 + (b.saturating_sub(1) as f32) * 0.30;
            let take_cpu = cpu_groups.len() < MAX_BELL_TASKS
                && cpu_tasks_total + b <= bell_bank_tasks
                && (total_cold == 1 || cpu_cost + exp_cpu_cost <= pcie_cost - 0.55);
            if take_cpu {
                cpu_tasks_total += b;
                cpu_groups.push((eid, tasks));
                cpu_cost += exp_cpu_cost;
                pcie_cost -= 1.05;
            } else {
                pcie_cold.push((eid, tasks));
            }
        }
    } else if chunk_len < 16 {
        let hot_tasks: usize = hot_groups.iter().map(|g| g.1.len()).sum();
        let hot_budget = (hot_groups.len() as f32) * 0.14 + (hot_tasks as f32) * 0.004;
        let mut pcie_cost = (total_cold as f32) * 1.10;
        let max_cpu_experts = (total_cold / 2).clamp(2, MAX_BELL_TASKS);
        for (eid, tasks) in cold_groups.drain(..) {
            let b = tasks.len();
            let exp_cpu_cost = 1.15 + (b.saturating_sub(1) as f32) * 0.40;
            let take_cpu = b <= 4
                && cpu_groups.len() < max_cpu_experts
                && cpu_tasks_total + b <= bell_bank_tasks
                && (total_cold <= 2 || cpu_cost + exp_cpu_cost <= pcie_cost + hot_budget - 1.10);
            if take_cpu {
                cpu_tasks_total += b;
                cpu_groups.push((eid, tasks));
                cpu_cost += exp_cpu_cost;
                pcie_cost -= 1.10;
            } else {
                pcie_cold.push((eid, tasks));
            }
        }
    } else {
        let hot_overlap = ((hot_groups.len() as f32) * 0.04).min(4.0);
        let mut pcie_remaining = total_cold as f32;
        for (eid, tasks) in cold_groups.drain(..) {
            let b = tasks.len();
            let exp_cpu_cost = 0.58 + (b.saturating_sub(1) as f32) * 0.16;
            let next_pcie_budget = (pcie_remaining - 1.0) * 0.94 + hot_overlap;
            let take_cpu = b <= 8
                && cpu_tasks_total + b <= bell_bank_tasks
                && cpu_cost + exp_cpu_cost <= next_pcie_budget;
            if take_cpu {
                cpu_tasks_total += b;
                cpu_groups.push((eid, tasks));
                cpu_cost += exp_cpu_cost;
                pcie_remaining -= 1.0;
            } else {
                pcie_cold.push((eid, tasks));
            }
        }
    }
    *cold_groups = pcie_cold;
    cpu_groups
}

pub fn adjust_vram_slot_weights_for_host_residency(
    base_weights: &[u32],
    store: &HostVmmExpertStore,
    inactive_layer: Option<usize>,
) -> Vec<u32> {
    let cpl = store.chunks_per_layer().max(1);
    let mut out = base_weights.to_vec();
    if let Some(idx) = inactive_layer
        && let Some(slot) = out.get_mut(idx)
    {
        *slot = 0;
    }
    let any_disk = (0..out.len()).any(|l| {
        inactive_layer != Some(l) && l < store.num_layers() && store.layer_mapped_chunks(l) < cpl
    });
    if !any_disk {
        return out;
    }
    for (l, w) in out.iter_mut().enumerate() {
        if *w == 0 || l >= store.num_layers() {
            continue;
        }
        let mapped = store.layer_mapped_chunks(l).min(cpl);
        let unmapped = cpl - mapped;
        if unmapped > 0 {
            let disk_frac = (unmapped as f64) / (cpl as f64);
            let scaled = ((*w as f64) * (1.0 + 4.0 * disk_frac)).round() as u32;
            *w = scaled.max(*w);
        }
    }
    out
}

pub fn side_stream_overlap_fork_join<F, G>(
    side_fj: &SideStreamForkJoin,
    compute_stream: CuStream,
    on_side: F,
    on_compute: G,
) -> Result<(), CudaError>
where
    F: FnOnce(CuStream) -> Result<(), CudaError>,
    G: FnOnce(CuStream) -> Result<(), CudaError>,
{
    side_fj.fork_join(compute_stream, |main, side| {
        on_side(side)?;
        on_compute(main)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn medium_prefill_caps_cpu_offload_to_prevent_gpu_stall() {
        let hot: Vec<(usize, Vec<u32>)> = (0..150).map(|i| (i, (0..10u32).collect())).collect();
        let mut cold: Vec<(usize, Vec<u32>)> = (0..200)
            .map(|i| (200 + i, (0..(1 + (i % 8)) as u32).collect()))
            .collect();
        let cpu = select_prefill_cpu_cold_groups(256, 3072, &hot, &mut cold);
        assert!(cpu.len() < 120);
        assert!(cpu.iter().all(|(_, tasks)| tasks.len() <= 8));
        assert_eq!(cpu.len() + cold.len(), 200);
    }

    #[test]
    fn small_decode_verify_keeps_cpu_offload_active() {
        let hot: Vec<(usize, Vec<u32>)> = Vec::new();
        let mut cold = vec![(10, vec![0]), (11, vec![1]), (12, vec![2, 3])];
        let cpu = select_prefill_cpu_cold_groups(2, 3072, &hot, &mut cold);
        assert!(!cpu.is_empty());
        assert_eq!(cpu.len() + cold.len(), 3);
    }

    #[test]
    fn host_residency_weights_boost_disk_layers_and_zero_inactive() {
        let Ok(rt) = caldera_cuda::CudaRuntime::new(0) else {
            return;
        };
        let store = HostVmmExpertStore::with_chunk_bytes(&rt, 4, 4, 32768, 65536).unwrap();
        let base = [100u32, 100, 100, 100];
        for c in 0..8 {
            store.ensure_chunk_mapped(c).unwrap();
        }
        assert_eq!(
            adjust_vram_slot_weights_for_host_residency(&base, &store, None),
            vec![100, 100, 100, 100]
        );
        assert_eq!(
            adjust_vram_slot_weights_for_host_residency(&base, &store, Some(3)),
            vec![100, 100, 100, 0]
        );
        store.shrink_unpinned(3 * 65536).unwrap();
        assert_eq!(
            adjust_vram_slot_weights_for_host_residency(&base, &store, None),
            vec![100, 100, 300, 500]
        );
        assert_eq!(
            adjust_vram_slot_weights_for_host_residency(&base, &store, Some(3)),
            vec![100, 100, 300, 0]
        );
    }
}
