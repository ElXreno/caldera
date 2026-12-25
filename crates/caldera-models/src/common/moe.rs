use crate::ModelError;
use caldera_cpu::{
    CpuError, ExpertWeightSource, ExpertWeights, MAX_BELL_TASKS, MappedBellRegion, MoeBell,
    mxfp4_permute_down_colmajor, mxfp4_sparse_down_fits,
};
use caldera_cuda::{
    CuDevicePtr, CuEvent, CuStream, CudaError, CudaRuntime, HostExpertDiskFallback,
    HostVmmExpertStore, MappedBellBuffer, SideStreamForkJoin,
};
use caldera_hal::HardwareCaps;
use caldera_kv::{AsyncPromotionOp, ExpertCacheBank, SeededSlot};
use std::ffi::c_void;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DownColmajorGeom {
    pub up_bytes: usize,
    pub n_embd: usize,
    pub n_ff: usize,
}

pub fn detect_mxfp4_down_colmajor(
    is_sm120: bool,
    expert_up_bytes: usize,
    n_embd: usize,
    n_ff: usize,
) -> Option<DownColmajorGeom> {
    if is_sm120
        && mxfp4_sparse_down_fits(n_embd, n_ff)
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
    pub pinned_chunks: Vec<usize>,
    pub event: CuEvent,
}

pub struct HostVmmBellSource {
    store_ptr: usize,
    fallback: Arc<dyn HostExpertDiskFallback>,
    blob_bytes: usize,
}

unsafe impl Send for HostVmmBellSource {}
unsafe impl Sync for HostVmmBellSource {}

impl HostVmmBellSource {
    pub fn new(
        expert_store: &HostVmmExpertStore<'_>,
        fallback: Arc<dyn HostExpertDiskFallback>,
        blob_bytes: usize,
    ) -> Self {
        Self {
            store_ptr: (expert_store as *const HostVmmExpertStore<'_>) as usize,
            fallback,
            blob_bytes,
        }
    }
}

impl ExpertWeightSource for HostVmmBellSource {
    fn acquire_expert(
        &self,
        layer: u32,
        expert_id: u32,
        fallback_buf: &mut Vec<u8>,
    ) -> Result<ExpertWeights<'_>, CpuError> {
        let store = unsafe { &*(self.store_ptr as *const HostVmmExpertStore<'static>) };
        match store.try_pin_expert(layer as usize, expert_id as usize) {
            Ok(Some(pinned)) => {
                let ptr = pinned.as_ptr();
                let len = pinned.len();
                let chunk_id = pinned.chunk_idx() as u32;
                std::mem::forget(pinned);
                let bytes = unsafe { std::slice::from_raw_parts(ptr, len) };
                Ok(ExpertWeights::PinnedChunk { bytes, chunk_id })
            }
            Ok(None) => {
                if fallback_buf.len() < self.blob_bytes {
                    fallback_buf.resize(self.blob_bytes, 0);
                }
                let n = self
                    .fallback
                    .read_expert(layer as usize, expert_id as usize, fallback_buf)
                    .map_err(|e| CpuError::InvalidDimensions(e.to_string()))?;
                Ok(ExpertWeights::DiskFallback { len: n })
            }
            Err(e) => Err(CpuError::InvalidDimensions(e.to_string())),
        }
    }

    fn unpin_chunk(&self, chunk_id: u32) {
        let store = unsafe { &*(self.store_ptr as *const HostVmmExpertStore<'static>) };
        store.unpin_chunk(chunk_id as usize);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn create_moe_bell_for_store<'a>(
    caps: &HardwareCaps,
    bell_ctrl: &MappedBellBuffer<'a>,
    bell_payload: &MappedBellBuffer<'a>,
    expert_store: &HostVmmExpertStore<'a>,
    disk_fallback: Arc<dyn HostExpertDiskFallback>,
    expert_blob_bytes: usize,
    worker_cores: Vec<usize>,
    down_colmajor: bool,
) -> Result<MoeBell, ModelError> {
    let bell_region = MappedBellRegion {
        ctrl_ptr: bell_ctrl.host_ptr(),
        ctrl_bytes: bell_ctrl.bytes(),
        payload_ptr: bell_payload.host_ptr(),
        payload_bytes: bell_payload.bytes(),
    };
    let bell_source: Arc<dyn ExpertWeightSource> = Arc::new(HostVmmBellSource::new(
        expert_store,
        disk_fallback,
        expert_blob_bytes,
    ));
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

pub fn seed_expert_cache_to_vram(
    rt: &CudaRuntime,
    expert_store: &HostVmmExpertStore<'_>,
    disk_fallback: &dyn HostExpertDiskFallback,
    seeded_slots: Vec<SeededSlot>,
    expert_blob_bytes: usize,
) -> Result<(), ModelError> {
    let mut tmp_expert: Vec<u8> = Vec::new();
    let mut init_pins = Vec::with_capacity(256);
    let mut init_dsts: Vec<CuDevicePtr> = Vec::with_capacity(256);
    let mut init_srcs: Vec<*const c_void> = Vec::with_capacity(256);
    let mut init_sizes: Vec<usize> = Vec::with_capacity(256);
    for slot_info in seeded_slots {
        if slot_info.dst_device_ptr == 0 {
            continue;
        }
        if let Some(pinned) = expert_store.try_pin_expert(slot_info.layer, slot_info.expert_id)? {
            init_dsts.push(slot_info.dst_device_ptr);
            init_srcs.push(pinned.as_ptr() as *const c_void);
            init_sizes.push(pinned.len());
            init_pins.push(pinned);
            if init_pins.len() >= 256 {
                rt.memcpy_htod_batch_async(&init_dsts, &init_srcs, &init_sizes, rt.copy_stream)?;
                rt.blocking_sync_copy()?;
                init_dsts.clear();
                init_srcs.clear();
                init_sizes.clear();
                init_pins.clear();
            }
        } else {
            if !init_pins.is_empty() {
                rt.memcpy_htod_batch_async(&init_dsts, &init_srcs, &init_sizes, rt.copy_stream)?;
                rt.blocking_sync_copy()?;
                init_dsts.clear();
                init_srcs.clear();
                init_sizes.clear();
                init_pins.clear();
            }
            if tmp_expert.len() < expert_blob_bytes {
                tmp_expert.resize(expert_blob_bytes, 0);
            }
            disk_fallback.read_expert(slot_info.layer, slot_info.expert_id, &mut tmp_expert)?;
            rt.copy_htod_async(slot_info.dst_device_ptr, &tmp_expert, rt.copy_stream)?;
            rt.blocking_sync_copy()?;
        }
    }
    if !init_pins.is_empty() {
        rt.memcpy_htod_batch_async(&init_dsts, &init_srcs, &init_sizes, rt.copy_stream)?;
        rt.blocking_sync_copy()?;
    }
    Ok(())
}

pub fn poll_and_sync_promotions_common(
    rt: &CudaRuntime,
    expert_store: &HostVmmExpertStore<'_>,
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
    while let Some(batch) = iter.next() {
        let ready = if sync_all {
            match rt.synchronize_event(batch.event) {
                Ok(()) => true,
                Err(e) => {
                    remaining.push(batch);
                    remaining.extend(iter);
                    *in_flight_promotions = remaining;
                    return Err(ModelError::Cuda(e));
                }
            }
        } else {
            match rt.event_is_ready(batch.event) {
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
            let _ = rt.destroy_event(batch.event);
            for cidx in batch.pinned_chunks {
                expert_store.unpin_chunk(cidx);
            }
            let mut ops_iter = batch.ops.into_iter();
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

struct PromoBatchPinGuard<'a> {
    rt: &'a CudaRuntime,
    stream: CuStream,
    store: &'a HostVmmExpertStore<'a>,
    pins: Vec<usize>,
    needs_sync: bool,
}

impl Drop for PromoBatchPinGuard<'_> {
    fn drop(&mut self) {
        if !self.pins.is_empty() {
            if self.needs_sync {
                let _ = self.rt.blocking_sync_stream(self.stream);
            }
            for cidx in self.pins.drain(..) {
                self.store.unpin_chunk(cidx);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn schedule_async_promotions_common(
    rt: &CudaRuntime,
    promo_stream: CuStream,
    promo_comp_ev: CuEvent,
    expert_store: &HostVmmExpertStore<'_>,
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
    let mut queued_iter = queued.into_iter();
    let mut batch_ops: Vec<AsyncPromotionOp> = Vec::with_capacity(PROMO_SUB_BATCH);
    let mut cur_op: Option<AsyncPromotionOp> = None;

    let res: Result<(), ModelError> = (|| {
        rt.record_event(promo_comp_ev, rt.compute_stream)?;
        rt.stream_wait_event(promo_stream, promo_comp_ev)?;

        let mut pin_guard = PromoBatchPinGuard {
            rt,
            stream: promo_stream,
            store: expert_store,
            pins: Vec::with_capacity(PROMO_SUB_BATCH),
            needs_sync: false,
        };
        let mut batch_dsts: Vec<CuDevicePtr> = Vec::with_capacity(PROMO_SUB_BATCH);
        let mut batch_srcs: Vec<*const c_void> = Vec::with_capacity(PROMO_SUB_BATCH);
        let mut batch_sizes: Vec<usize> = Vec::with_capacity(PROMO_SUB_BATCH);
        let mut fb_tmp: Vec<u8> = Vec::new();

        let flush_sub_batch = |batch_ops: &mut Vec<AsyncPromotionOp>,
                               pin_guard: &mut PromoBatchPinGuard<'_>,
                               batch_dsts: &mut Vec<CuDevicePtr>,
                               batch_srcs: &mut Vec<*const c_void>,
                               batch_sizes: &mut Vec<usize>,
                               in_flight: &mut Vec<InFlightPromotionBatch>|
         -> Result<(), ModelError> {
            if batch_ops.is_empty() {
                return Ok(());
            }
            pin_guard.needs_sync = true;
            rt.memcpy_htod_batch_async(batch_dsts, batch_srcs, batch_sizes, promo_stream)?;
            batch_dsts.clear();
            batch_srcs.clear();
            batch_sizes.clear();
            let ev = rt.create_blocking_event()?;
            if let Err(e) = rt.record_event(ev, promo_stream) {
                let _ = rt.destroy_event(ev);
                return Err(ModelError::Cuda(e));
            }
            let committed_pins = std::mem::take(&mut pin_guard.pins);
            pin_guard.needs_sync = false;
            in_flight.push(InFlightPromotionBatch {
                ops: std::mem::take(batch_ops),
                pinned_chunks: committed_pins,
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
            if let Some(pinned) = expert_store.try_pin_expert(op.layer, op.expert_id)? {
                batch_dsts.push(op.dst_device_ptr);
                batch_srcs.push(pinned.as_ptr() as *const c_void);
                batch_sizes.push(pinned.len());
                let cidx = pinned.chunk_idx();
                std::mem::forget(pinned);
                pin_guard.pins.push(cidx);
                batch_ops.push(op);
                cur_op = None;
                if batch_ops.len() >= PROMO_SUB_BATCH {
                    flush_sub_batch(
                        &mut batch_ops,
                        &mut pin_guard,
                        &mut batch_dsts,
                        &mut batch_srcs,
                        &mut batch_sizes,
                        in_flight_promotions,
                    )?;
                }
            } else {
                flush_sub_batch(
                    &mut batch_ops,
                    &mut pin_guard,
                    &mut batch_dsts,
                    &mut batch_srcs,
                    &mut batch_sizes,
                    in_flight_promotions,
                )?;
                if fb_tmp.len() < expert_blob_bytes {
                    fb_tmp.resize(expert_blob_bytes, 0);
                }
                disk_fallback.read_expert(op.layer, op.expert_id, &mut fb_tmp)?;
                let ev = rt.create_blocking_event()?;
                let copy_res = rt.copy_htod_async_raw(
                    op.dst_device_ptr,
                    fb_tmp.as_ptr() as *const c_void,
                    expert_blob_bytes,
                    promo_stream,
                );
                if let Err(e) = copy_res {
                    let _ = rt.blocking_sync_stream(promo_stream);
                    let _ = rt.destroy_event(ev);
                    return Err(ModelError::Cuda(e));
                }
                let rec_res = rt.record_event(ev, promo_stream);
                let sync_res = if rec_res.is_ok() {
                    rt.synchronize_event(ev)
                } else {
                    let _ = rt.blocking_sync_stream(promo_stream);
                    rec_res
                };
                let _ = rt.destroy_event(ev);
                sync_res?;
                expert_cache.complete_promotion(&op)?;
                cur_op = None;
            }
        }
        flush_sub_batch(
            &mut batch_ops,
            &mut pin_guard,
            &mut batch_dsts,
            &mut batch_srcs,
            &mut batch_sizes,
            in_flight_promotions,
        )?;
        Ok(())
    })();

    if let Err(e) = res {
        for op in batch_ops.drain(..) {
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

pub fn side_stream_overlap_fork_join<F, G>(
    side_fj: &SideStreamForkJoin<'_>,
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
}
