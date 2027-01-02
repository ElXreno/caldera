use crate::CpuError;
use crate::bell::{
    ACTIVE_WINDOW_FUTEX_TIMEOUT_NS, ActiveBellTask, ActiveBellWork, BELL_FLAG_ALLOW_MULTI_BATCH,
    BELL_FLAG_DOWN_COLMAJOR, BELL_FLAG_SHARED_EXPERT, BELL_STATUS_BYPASSED_GPU, BELL_STATUS_ERROR,
    BELL_STATUS_EXECUTED_CPU, BellControlSnapshot, BellDispatchSummary, BellExpertKind,
    BellExpertTask, BellStats, BellTimingStats, CachePadded, CoordinatorScratch, ExpertSync,
    MAX_BELL_TASKS, MappedBellRegion, OwnedBellRegion, Q8Sync, WAVE_CLOSED, part_row_tail,
    prefetch_down_until_ready, prepare_exl3_for_wave, prepare_q8_for_wave,
};
use crate::exl3::{
    Exl3ExpertLayoutDesc, exl3_cpu_tier, exl3_expert_gate_up_bands_ptr, exl3_mul1_gemv_bands_ptr,
    exl3_prepare_input_cpu,
};
use crate::kernels::{
    MXFP4_BLOCK_BYTES, MXFP4_BLOCK_ELEMS, mxfp4_matmul_rows_fast, mxfp4_matvec_rows_fast,
    mxfp4_sparse_down_colmajor_rows, mxfp4_sparse_down_fits, mxfp4_up_q8_rows_relu2_masks,
    quant_matmul_rows_fast, quant_matvec_rows_fast, quantize_q8_4_ptrs,
    swiglu_gate_up_matmul_rows_fast, swiglu_gate_up_rows_fast,
};
use crate::wait::{MAX_UMWAIT_US, WaitOutcome, wait_until_ne_umwait_futex};
#[cfg(target_arch = "x86_64")]
use crate::wait::{rdtsc, tsc_ticks_per_us};
use caldera_hal::{
    CpuTopology, allowed_cpu_set, futex_wait, futex_wait_timeout, futex_wake_all,
    intersect_cpu_list, pin_current_thread, select_worker_cores_from_allowed,
};
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

pub type BellSourceId = u64;

pub trait ExpertHostSource: Send + Sync {
    fn with_chunk_bytes(&self, chunk_idx: usize, f: &mut dyn FnMut(&[u8])) -> bool;

    fn pin_chunk_bytes(&self, chunk_idx: usize) -> Option<Box<dyn AsRef<[u8]> + Send + Sync>> {
        let _ = chunk_idx;
        None
    }

    fn read_expert_fallback(
        &self,
        _layer: usize,
        _expert_id: usize,
        _dst: &mut [u8],
    ) -> Result<usize, CpuError> {
        Err(CpuError::InvalidDimensions(
            "expert chunk unmapped and no disk fallback configured".into(),
        ))
    }

    fn read_experts_fallback_batch(
        &self,
        layer: usize,
        reqs: &mut [(usize, &mut [u8])],
    ) -> Result<usize, CpuError> {
        let mut total = 0usize;
        for (expert_id, dst) in reqs.iter_mut() {
            total = total.saturating_add(self.read_expert_fallback(layer, *expert_id, dst)?);
        }
        Ok(total)
    }
}

type BatchFallbackFn =
    Box<dyn Fn(usize, &mut [(usize, &mut [u8])]) -> Result<usize, CpuError> + Send + Sync>;

pub struct FallbackExpertHostSource<F> {
    primary: Arc<dyn ExpertHostSource>,
    fallback: F,
    batch_fallback: Option<BatchFallbackFn>,
}

impl<F> FallbackExpertHostSource<F>
where
    F: Fn(usize, usize, &mut [u8]) -> Result<usize, CpuError> + Send + Sync,
{
    pub fn new(primary: Arc<dyn ExpertHostSource>, fallback: F) -> Self {
        Self {
            primary,
            fallback,
            batch_fallback: None,
        }
    }

    pub fn with_batch<B>(primary: Arc<dyn ExpertHostSource>, fallback: F, batch_fallback: B) -> Self
    where
        B: Fn(usize, &mut [(usize, &mut [u8])]) -> Result<usize, CpuError> + Send + Sync + 'static,
    {
        Self {
            primary,
            fallback,
            batch_fallback: Some(Box::new(batch_fallback)),
        }
    }
}

impl<F> ExpertHostSource for FallbackExpertHostSource<F>
where
    F: Fn(usize, usize, &mut [u8]) -> Result<usize, CpuError> + Send + Sync,
{
    fn with_chunk_bytes(&self, chunk_idx: usize, f: &mut dyn FnMut(&[u8])) -> bool {
        self.primary.with_chunk_bytes(chunk_idx, f)
    }

    fn pin_chunk_bytes(&self, chunk_idx: usize) -> Option<Box<dyn AsRef<[u8]> + Send + Sync>> {
        self.primary.pin_chunk_bytes(chunk_idx)
    }

    fn read_expert_fallback(
        &self,
        layer: usize,
        expert_id: usize,
        dst: &mut [u8],
    ) -> Result<usize, CpuError> {
        (self.fallback)(layer, expert_id, dst)
    }

    fn read_experts_fallback_batch(
        &self,
        layer: usize,
        reqs: &mut [(usize, &mut [u8])],
    ) -> Result<usize, CpuError> {
        if let Some(ref batch_fn) = self.batch_fallback {
            batch_fn(layer, reqs)
        } else {
            let mut total = 0usize;
            for (expert_id, dst) in reqs.iter_mut() {
                total = total.saturating_add((self.fallback)(layer, *expert_id, dst)?);
            }
            Ok(total)
        }
    }
}

#[derive(Debug, Clone)]
pub struct BellSourceLayout {
    pub num_layers: usize,
    pub experts_per_layer: usize,
    pub expert_blob_bytes: usize,
    pub chunk_bytes: usize,
    pub down_colmajor: bool,
    pub expert_kind: BellExpertKind,
    pub region: Option<MappedBellRegion>,
    pub owned_payload_elems: usize,
}

impl BellSourceLayout {
    pub const fn new(
        num_layers: usize,
        experts_per_layer: usize,
        expert_blob_bytes: usize,
        chunk_bytes: usize,
    ) -> Self {
        Self {
            num_layers,
            experts_per_layer,
            expert_blob_bytes,
            chunk_bytes,
            down_colmajor: false,
            expert_kind: BellExpertKind::MxFp4Relu2,
            region: None,
            owned_payload_elems: 65_536,
        }
    }

    pub const fn with_region(mut self, region: MappedBellRegion) -> Self {
        self.region = Some(region);
        self
    }

    pub const fn with_down_colmajor(mut self, enabled: bool) -> Self {
        self.down_colmajor = enabled;
        self
    }

    pub fn with_expert_kind(mut self, expert_kind: BellExpertKind) -> Self {
        self.expert_kind = expert_kind;
        self
    }

    pub const fn with_payload_elems(mut self, elems: usize) -> Self {
        self.owned_payload_elems = elems;
        self
    }

    pub fn validate(&self) -> Result<(), CpuError> {
        if self.num_layers == 0
            || self.experts_per_layer == 0
            || self.expert_blob_bytes == 0
            || self.chunk_bytes == 0
        {
            return Err(CpuError::InvalidDimensions(
                "BellSourceLayout dimensions must be non-zero".into(),
            ));
        }
        if self.chunk_bytes < self.expert_blob_bytes {
            return Err(CpuError::InvalidDimensions(format!(
                "BellSourceLayout chunk_bytes {} smaller than expert_blob_bytes {}",
                self.chunk_bytes, self.expert_blob_bytes
            )));
        }
        match &self.expert_kind {
            BellExpertKind::SwigluQuant {
                up_offset,
                down_offset,
                ..
            } => {
                if (*up_offset != 0 || *down_offset != 0)
                    && (*up_offset == 0
                        || *down_offset <= *up_offset
                        || *down_offset >= self.expert_blob_bytes)
                {
                    return Err(CpuError::InvalidDimensions(format!(
                        "invalid SwiGLU offsets up_offset={up_offset} down_offset={down_offset} for expert_blob_bytes={}",
                        self.expert_blob_bytes
                    )));
                }
            }
            BellExpertKind::Exl3Swiglu {
                rate_classes,
                expert_buckets,
                experts_per_layer,
                ..
            } => {
                if rate_classes.is_empty() {
                    return Err(CpuError::InvalidDimensions(
                        "Exl3Swiglu requires at least one rate class".into(),
                    ));
                }
                if *experts_per_layer != self.experts_per_layer {
                    return Err(CpuError::InvalidDimensions(format!(
                        "Exl3Swiglu experts_per_layer {} does not match layout experts_per_layer {}",
                        experts_per_layer, self.experts_per_layer
                    )));
                }
                let total_experts = self
                    .num_layers
                    .checked_mul(self.experts_per_layer)
                    .ok_or_else(|| CpuError::InvalidDimensions("total experts overflow".into()))?;
                if expert_buckets.len() < total_experts {
                    return Err(CpuError::InvalidDimensions(format!(
                        "Exl3Swiglu expert_buckets len {} smaller than num_layers*experts_per_layer {}",
                        expert_buckets.len(),
                        total_experts
                    )));
                }
                for rc in rate_classes {
                    rc.validate()?;
                    if rc.bytes > self.expert_blob_bytes {
                        return Err(CpuError::InvalidDimensions(format!(
                            "Exl3RateClassBell bytes {} exceeds layout expert_blob_bytes {}",
                            rc.bytes, self.expert_blob_bytes
                        )));
                    }
                }
                for &b in &expert_buckets[..total_experts] {
                    if (b as usize) >= rate_classes.len() {
                        return Err(CpuError::InvalidDimensions(format!(
                            "Exl3Swiglu bucket index {b} out of range {}",
                            rate_classes.len()
                        )));
                    }
                }
            }
            BellExpertKind::MxFp4Relu2 => {}
        }
        if let Some(ref reg) = self.region {
            reg.validate()?;
        }
        Ok(())
    }

    pub fn locate(&self, layer: usize, expert_id: usize) -> Result<(usize, usize), CpuError> {
        if self.num_layers == 0
            || self.experts_per_layer == 0
            || self.expert_blob_bytes == 0
            || self.chunk_bytes < self.expert_blob_bytes
        {
            return Err(CpuError::InvalidDimensions(
                "invalid BellSourceLayout geometry".into(),
            ));
        }
        if layer >= self.num_layers || expert_id >= self.experts_per_layer {
            return Err(CpuError::InvalidDimensions(format!(
                "expert ({layer}, {expert_id}) out of bounds ({}, {})",
                self.num_layers, self.experts_per_layer
            )));
        }
        let experts_per_chunk = self.chunk_bytes / self.expert_blob_bytes;
        let chunks_per_layer = self.experts_per_layer.div_ceil(experts_per_chunk);
        let chunk_idx = layer
            .checked_mul(chunks_per_layer)
            .and_then(|base| base.checked_add(expert_id / experts_per_chunk))
            .ok_or_else(|| CpuError::InvalidDimensions("chunk index overflow".into()))?;
        let offset_in_chunk = (expert_id % experts_per_chunk)
            .checked_mul(self.expert_blob_bytes)
            .ok_or_else(|| CpuError::InvalidDimensions("offset_in_chunk overflow".into()))?;
        Ok((chunk_idx, offset_in_chunk))
    }
}

struct RegisteredSourceEntry {
    id: BellSourceId,
    source: Arc<dyn ExpertHostSource>,
    layout: BellSourceLayout,
    _owned_region: Option<OwnedBellRegion>,
    region: MappedBellRegion,
    down_colmajor: AtomicBool,
    seen_seq: AtomicU32,
    active: AtomicBool,
    host_tasks: Mutex<Option<Vec<BellExpertTask>>>,
    service_gate: Mutex<()>,
    layer_disk_fallbacks: Vec<AtomicU64>,
    layer_disk_fallback_ns: Vec<AtomicU64>,
    layer_cpu_tasks: Vec<AtomicU64>,
}

struct SharedBellPoolState {
    sources: Mutex<Vec<Arc<RegisteredSourceEntry>>>,
    sources_gen: AtomicU64,
    coordinator_gen_ack: AtomicU64,
    gen_ack_futex: AtomicU32,
    next_source_id: AtomicU64,
    umwait_budget_us: u64,
    umwait_max_tsc: Option<u32>,
    work_epoch: CachePadded<AtomicU32>,
    wave_state: CachePadded<AtomicU32>,
    wave_tasks_left: CachePadded<AtomicU32>,
    workers_sleeping: CachePadded<AtomicU32>,
    wave_waiter_sleeping: CachePadded<AtomicU32>,
    coordinator_sleeping: CachePadded<AtomicU32>,
    wake_state: CachePadded<AtomicU32>,
    active_window_refs: CachePadded<AtomicU32>,
    done_waiter_sleeping: CachePadded<AtomicU32>,
    next_task: CachePadded<AtomicUsize>,
    ready_count: AtomicU32,
    stop: AtomicBool,
    wave_aborted: AtomicBool,
    coordinator_exited: AtomicBool,
    panic_next_worker_task: AtomicBool,
    expert_sync: [ExpertSync; MAX_BELL_TASKS],
    q8_sync: [Q8Sync; MAX_BELL_TASKS],
    dispatches: AtomicU64,
    umwait_wakes: AtomicU64,
    futex_sleeps: AtomicU64,
    executed_cpu_tasks: AtomicU64,
    bypassed_gpu_tasks: AtomicU64,
    disk_fallbacks: AtomicU64,
    disk_fallback_ns: AtomicU64,
    timing_dispatches: AtomicU64,
    timing_tasks: AtomicU64,
    timing_bytes: AtomicU64,
    timing_busy_ns: AtomicU64,
    timing_acquire_ns: AtomicU64,
    timing_phase1_ns: AtomicU64,
    timing_pack_ns: AtomicU64,
    timing_phase2_ns: AtomicU64,
    coordinator_tid: AtomicI32,
    worker_tids: Vec<AtomicI32>,
    work: UnsafeCell<Option<ActiveBellWork>>,
}

unsafe impl Send for SharedBellPoolState {}
unsafe impl Sync for SharedBellPoolState {}

fn current_tid() -> i32 {
    unsafe { libc::syscall(libc::SYS_gettid) as i32 }
}

fn select_strict_worker_cores(requested: &[usize]) -> Result<Vec<usize>, CpuError> {
    let allowed = allowed_cpu_set();
    if allowed.is_empty() {
        return Err(CpuError::InvalidDimensions(
            "allowed_cpu_set returned empty mask".into(),
        ));
    }
    if !requested.is_empty() {
        let inter = intersect_cpu_list(requested, &allowed);
        if !inter.is_empty() {
            return Ok(inter);
        }
    }
    Ok(select_worker_cores_from_allowed(&allowed))
}

#[inline]
fn finish_shared_wave_task(st: &SharedBellPoolState) {
    if st.wave_tasks_left.0.fetch_sub(1, Ordering::AcqRel) == 1 {
        let prev = st.wave_state.0.fetch_or(WAVE_CLOSED, Ordering::SeqCst);
        if (prev & !WAVE_CLOSED) == 0 && st.wave_waiter_sleeping.0.load(Ordering::SeqCst) > 0 {
            futex_wake_all(&st.wave_state.0);
        }
    }
}

fn abort_shared_wave(st: &SharedBellPoolState) {
    st.wave_aborted.store(true, Ordering::SeqCst);
    st.next_task.0.store(usize::MAX / 2, Ordering::SeqCst);
    for qsync in &st.q8_sync {
        qsync.ready.0.store(2, Ordering::SeqCst);
        futex_wake_all(&qsync.ready.0);
    }
    for esync in &st.expert_sync {
        esync.ready.0.store(2, Ordering::SeqCst);
        futex_wake_all(&esync.ready.0);
    }
    st.wave_state.0.fetch_or(WAVE_CLOSED, Ordering::SeqCst);
    futex_wake_all(&st.wave_state.0);
}

struct SharedWorkerWaveGuard<'a> {
    st: &'a SharedBellPoolState,
    finished_cleanly: bool,
}

impl Drop for SharedWorkerWaveGuard<'_> {
    fn drop(&mut self) {
        if !self.finished_cleanly {
            abort_shared_wave(self.st);
        }
        let prev = self.st.wave_state.0.fetch_sub(1, Ordering::SeqCst);
        if (prev & !WAVE_CLOSED) == 1
            && ((prev & WAVE_CLOSED) != 0 || self.st.wave_aborted.load(Ordering::SeqCst))
        {
            self.st.wave_state.0.fetch_or(WAVE_CLOSED, Ordering::SeqCst);
            futex_wake_all(&self.st.wave_state.0);
        }
    }
}

struct SharedCoordinatorExitGuard<'a> {
    st: &'a SharedBellPoolState,
}

impl Drop for SharedCoordinatorExitGuard<'_> {
    fn drop(&mut self) {
        self.st.coordinator_exited.store(true, Ordering::SeqCst);
        self.st.gen_ack_futex.fetch_add(1, Ordering::SeqCst);
        futex_wake_all(&self.st.gen_ack_futex);
        self.st.stop.store(true, Ordering::SeqCst);
        self.st.work_epoch.0.fetch_add(1, Ordering::SeqCst);
        futex_wake_all(&self.st.work_epoch.0);
        let entries = self
            .st
            .sources
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        for entry in entries {
            let _svc = entry.service_gate.lock().unwrap_or_else(|e| e.into_inner());
            if !entry.active.load(Ordering::Acquire) {
                continue;
            }
            let ctrl = unsafe { entry.region.ctrl() };
            let db = ctrl.doorbell.load(Ordering::Acquire);
            let ds = ctrl.done_seq.load(Ordering::Acquire);
            if db != ds {
                ctrl.status.store(BELL_STATUS_ERROR, Ordering::Release);
                ctrl.done_seq.store(db, Ordering::SeqCst);
            }
            futex_wake_all(&ctrl.done_seq);
        }
    }
}

fn wait_for_shared_workers_exit(st: &SharedBellPoolState) {
    loop {
        let cur = st.wave_state.0.load(Ordering::Acquire);
        if (cur & !WAVE_CLOSED) == 0 && (cur & WAVE_CLOSED) != 0 {
            break;
        }
        wait_until_ne_umwait_futex(
            &st.wave_state.0,
            cur,
            Some(&st.wave_waiter_sleeping.0),
            st.umwait_budget_us,
            st.umwait_max_tsc,
        );
    }
}

fn run_shared_bell_worker_fused(st: &SharedBellPoolState, on_coordinator: bool) {
    #[cfg(test)]
    if on_coordinator && st.panic_next_worker_task.load(Ordering::Acquire) {
        return;
    }
    let work_opt = unsafe { &*st.work.get() };
    let Some(work) = work_opt.as_ref() else {
        return;
    };
    let n_experts = work.tasks.len();
    if n_experts == 0 {
        return;
    }
    let q8_total = work.q8_job_total;
    let up_parts = work.up_parts;
    let down_parts = work.down_parts;
    let Some(up_span) = n_experts.checked_mul(up_parts) else {
        abort_shared_wave(st);
        return;
    };
    let Some(up_end) = q8_total.checked_add(up_span) else {
        abort_shared_wave(st);
        return;
    };
    let total_tasks = work.total_tasks;
    let n_blocks = work.latent_dim / MXFP4_BLOCK_ELEMS;

    loop {
        if st.wave_aborted.load(Ordering::Acquire) {
            break;
        }
        let tid = st.next_task.0.fetch_add(1, Ordering::Relaxed);
        if tid >= total_tasks || st.wave_aborted.load(Ordering::Acquire) {
            break;
        }
        if !on_coordinator && st.panic_next_worker_task.swap(false, Ordering::SeqCst) {
            panic!("injected SharedMoeBell worker panic");
        }
        if tid < q8_total {
            let job = &work.q8_jobs[tid];
            let ptrs = unsafe {
                [
                    job.lat_ptr,
                    job.lat_ptr.add(work.latent_dim),
                    job.lat_ptr.add(work.latent_dim * 2),
                    job.lat_ptr.add(work.latent_dim * 3),
                ]
            };
            let finite = unsafe { quantize_q8_4_ptrs(ptrs, n_blocks, job.dst_m4) };
            let qsync = &st.q8_sync[tid];
            qsync
                .all_finite
                .0
                .store(u32::from(finite), Ordering::Relaxed);
            qsync.ready.0.store(1, Ordering::SeqCst);
            if qsync.waiters_sleeping.0.load(Ordering::SeqCst) > 0 {
                futex_wake_all(&qsync.ready.0);
            }
            finish_shared_wave_task(st);
            continue;
        }
        if tid < up_end {
            let u_idx = tid - q8_total;
            let e = u_idx / up_parts;
            let part = u_idx % up_parts;
            let up_tail = if e + 1 == n_experts { work.up_tail } else { 0 };
            let r0 = part_row_tail(part, up_parts, work.hidden_dim, work.up_gran, up_tail);
            let r1 = part_row_tail(part + 1, up_parts, work.hidden_dim, work.up_gran, up_tail);
            let task = &work.tasks[e];
            if r0 < r1 {
                match work.expert_kind {
                    BellExpertKind::MxFp4Relu2 => {
                        if task.use_colmajor {
                            let all_finite = if task.q8_m4_slot != usize::MAX {
                                let qsync = &st.q8_sync[task.q8_m4_slot];
                                while qsync.ready.0.load(Ordering::Acquire) == 0 {
                                    if st.wave_aborted.load(Ordering::Acquire) {
                                        break;
                                    }
                                    wait_until_ne_umwait_futex(
                                        &qsync.ready.0,
                                        0,
                                        Some(&qsync.waiters_sleeping.0),
                                        st.umwait_budget_us,
                                        st.umwait_max_tsc,
                                    );
                                }
                                if st.wave_aborted.load(Ordering::Acquire) {
                                    finish_shared_wave_task(st);
                                    break;
                                }
                                qsync.all_finite.0.load(Ordering::Acquire) != 0
                            } else {
                                task.all_finite
                            };
                            let bc = task.batch_count;
                            let q0 = task.q8_offset;
                            mxfp4_up_q8_rows_relu2_masks(
                                task.up_ptr,
                                work.up_row_bytes,
                                &work.q8_blk_ptrs[q0..q0 + bc],
                                task.q8_m4_ptr,
                                &work.x_fallback_ptrs[q0..q0 + bc],
                                all_finite,
                                task.hidden_ptr,
                                task.group_masks_ptr,
                                r0,
                                r1,
                                work.clamp,
                            );
                        } else if task.batch_count == 1 {
                            let lat = unsafe {
                                std::slice::from_raw_parts(task.lat_ptr, work.latent_dim)
                            };
                            mxfp4_matvec_rows_fast(
                                unsafe { task.up_ptr.add(r0 * work.up_row_bytes) },
                                work.up_row_bytes,
                                lat,
                                unsafe { task.hidden_ptr.add(r0) },
                                r1 - r0,
                                work.clamp,
                                1.0,
                                true,
                            );
                        } else {
                            mxfp4_matmul_rows_fast(
                                unsafe { task.up_ptr.add(r0 * work.up_row_bytes) },
                                work.up_row_bytes,
                                task.lat_ptr,
                                work.latent_dim,
                                unsafe { task.hidden_ptr.add(r0) },
                                work.hidden_dim,
                                task.batch_count,
                                r1 - r0,
                                work.clamp,
                                1.0,
                                true,
                            );
                        }
                    }
                    BellExpertKind::SwigluQuant { gate_up_format, .. } => {
                        if task.batch_count == 1 {
                            let lat = unsafe {
                                std::slice::from_raw_parts(task.lat_ptr, work.latent_dim)
                            };
                            swiglu_gate_up_rows_fast(
                                gate_up_format,
                                unsafe { task.gate_ptr.add(r0 * work.up_row_bytes) },
                                unsafe { task.up_ptr.add(r0 * work.up_row_bytes) },
                                work.up_row_bytes,
                                lat,
                                unsafe { task.hidden_ptr.add(r0) },
                                r1 - r0,
                            );
                        } else {
                            swiglu_gate_up_matmul_rows_fast(
                                gate_up_format,
                                unsafe { task.gate_ptr.add(r0 * work.up_row_bytes) },
                                unsafe { task.up_ptr.add(r0 * work.up_row_bytes) },
                                work.up_row_bytes,
                                task.lat_ptr,
                                work.latent_dim,
                                unsafe { task.hidden_ptr.add(r0) },
                                work.hidden_dim,
                                task.batch_count,
                                r1 - r0,
                            );
                        }
                    }
                    BellExpertKind::Exl3Swiglu { swiglu_limit, .. } => {
                        if let Some(ref layout) = task.exl3_layout {
                            let bc = task.batch_count;
                            let blob = unsafe {
                                std::slice::from_raw_parts(task.gate_ptr, task.exl3_blob_len)
                            };
                            let xh_g = unsafe {
                                std::slice::from_raw_parts(
                                    task.exl3_xh_gate_ptr,
                                    bc * work.latent_dim,
                                )
                            };
                            let xs_g =
                                unsafe { std::slice::from_raw_parts(task.exl3_xsums_gate_ptr, bc) };
                            let xh_u = unsafe {
                                std::slice::from_raw_parts(
                                    task.exl3_xh_up_ptr,
                                    bc * work.latent_dim,
                                )
                            };
                            let xs_u =
                                unsafe { std::slice::from_raw_parts(task.exl3_xsums_up_ptr, bc) };
                            unsafe {
                                exl3_expert_gate_up_bands_ptr(
                                    exl3_cpu_tier(),
                                    blob,
                                    layout,
                                    xh_g,
                                    xs_g,
                                    xh_u,
                                    xs_u,
                                    bc,
                                    r0,
                                    r1,
                                    task.hidden_ptr,
                                    swiglu_limit,
                                );
                            }
                        }
                    }
                }
            }
            let sync = &st.expert_sync[e];
            if sync.up_left.0.fetch_sub(1, Ordering::AcqRel) == 1 {
                if task.use_colmajor {
                    let n_groups = work.n_groups;
                    let mut n_active = 0usize;
                    unsafe {
                        for cg in 0..n_groups {
                            let m = *task.group_masks_ptr.add(cg);
                            if m != 0 {
                                *task.active_cgs_ptr.add(n_active) = cg as u16;
                                *task.active_masks_ptr.add(n_active) = m;
                                n_active += 1;
                            }
                        }
                    }
                    sync.active_len.0.store(n_active, Ordering::Relaxed);
                } else if let Some(ref layout) = task.exl3_layout {
                    let bc = task.batch_count;
                    let blob =
                        unsafe { std::slice::from_raw_parts(task.gate_ptr, task.exl3_blob_len) };
                    let hidden = unsafe {
                        std::slice::from_raw_parts(task.hidden_ptr, bc * work.hidden_dim)
                    };
                    let xh_d = unsafe {
                        std::slice::from_raw_parts_mut(task.exl3_xh_down_ptr, bc * work.hidden_dim)
                    };
                    let xs_d =
                        unsafe { std::slice::from_raw_parts_mut(task.exl3_xsums_down_ptr, bc) };
                    let suh_down = &blob
                        [layout.down.suh_offset..layout.down.suh_offset + layout.down.suh_bytes];
                    if exl3_prepare_input_cpu(suh_down, hidden, work.hidden_dim, bc, xh_d, xs_d)
                        .is_err()
                    {
                        abort_shared_wave(st);
                        finish_shared_wave_task(st);
                        break;
                    }
                }
                sync.ready.0.store(1, Ordering::SeqCst);
                if sync.waiters_sleeping.0.load(Ordering::SeqCst) > 0 {
                    futex_wake_all(&sync.ready.0);
                }
            }
            finish_shared_wave_task(st);
        } else {
            let d_idx = tid - up_end;
            let e = d_idx / down_parts;
            let part = d_idx % down_parts;
            let down_tail = if e + 1 == n_experts {
                work.down_tail
            } else {
                0
            };
            let r0 = part_row_tail(part, down_parts, work.latent_dim, work.down_gran, down_tail);
            let r1 = part_row_tail(
                part + 1,
                down_parts,
                work.latent_dim,
                work.down_gran,
                down_tail,
            );
            if r0 >= r1 {
                finish_shared_wave_task(st);
                continue;
            }
            let sync = &st.expert_sync[e];
            if sync.ready.0.load(Ordering::Acquire) == 0 && !st.wave_aborted.load(Ordering::Acquire)
            {
                prefetch_down_until_ready(work, &work.tasks[e], sync, &st.wave_aborted, r0, r1);
            }
            while sync.ready.0.load(Ordering::Acquire) == 0 {
                if st.wave_aborted.load(Ordering::Acquire) {
                    break;
                }
                wait_until_ne_umwait_futex(
                    &sync.ready.0,
                    0,
                    Some(&sync.waiters_sleeping.0),
                    st.umwait_budget_us,
                    st.umwait_max_tsc,
                );
            }
            if st.wave_aborted.load(Ordering::Acquire) {
                finish_shared_wave_task(st);
                break;
            }
            let task = &work.tasks[e];
            match work.expert_kind {
                BellExpertKind::MxFp4Relu2 => {
                    if task.use_colmajor {
                        let n_active = sync.active_len.0.load(Ordering::Acquire);
                        let active_cgs =
                            unsafe { std::slice::from_raw_parts(task.active_cgs_ptr, n_active) };
                        let active_masks =
                            unsafe { std::slice::from_raw_parts(task.active_masks_ptr, n_active) };
                        mxfp4_sparse_down_colmajor_rows(
                            task.down_ptr,
                            work.latent_dim,
                            active_cgs,
                            active_masks,
                            task.hidden_ptr,
                            task.batch_count,
                            task.out_ptr,
                            work.latent_dim,
                            r0,
                            r1,
                            task.weight,
                        );
                    } else if task.batch_count == 1 {
                        let hidden =
                            unsafe { std::slice::from_raw_parts(task.hidden_ptr, work.hidden_dim) };
                        mxfp4_matvec_rows_fast(
                            unsafe { task.down_ptr.add(r0 * work.down_row_bytes) },
                            work.down_row_bytes,
                            hidden,
                            unsafe { task.out_ptr.add(r0) },
                            r1 - r0,
                            0.0,
                            task.weight,
                            false,
                        );
                    } else {
                        mxfp4_matmul_rows_fast(
                            unsafe { task.down_ptr.add(r0 * work.down_row_bytes) },
                            work.down_row_bytes,
                            task.hidden_ptr,
                            work.hidden_dim,
                            unsafe { task.out_ptr.add(r0) },
                            work.latent_dim,
                            task.batch_count,
                            r1 - r0,
                            0.0,
                            task.weight,
                            false,
                        );
                    }
                }
                BellExpertKind::SwigluQuant { down_format, .. } => {
                    if task.batch_count == 1 {
                        let hidden =
                            unsafe { std::slice::from_raw_parts(task.hidden_ptr, work.hidden_dim) };
                        quant_matvec_rows_fast(
                            down_format,
                            unsafe { task.down_ptr.add(r0 * work.down_row_bytes) },
                            work.down_row_bytes,
                            hidden,
                            unsafe { task.out_ptr.add(r0) },
                            r1 - r0,
                            task.weight,
                        );
                    } else {
                        quant_matmul_rows_fast(
                            down_format,
                            unsafe { task.down_ptr.add(r0 * work.down_row_bytes) },
                            work.down_row_bytes,
                            task.hidden_ptr,
                            work.hidden_dim,
                            unsafe { task.out_ptr.add(r0) },
                            work.latent_dim,
                            task.batch_count,
                            r1 - r0,
                            task.weight,
                        );
                    }
                }
                BellExpertKind::Exl3Swiglu { .. } => {
                    if let Some(ref layout) = task.exl3_layout {
                        let bc = task.batch_count;
                        let blob = unsafe {
                            std::slice::from_raw_parts(task.gate_ptr, task.exl3_blob_len)
                        };
                        let xh_d = unsafe {
                            std::slice::from_raw_parts(task.exl3_xh_down_ptr, bc * work.hidden_dim)
                        };
                        let xs_d =
                            unsafe { std::slice::from_raw_parts(task.exl3_xsums_down_ptr, bc) };
                        unsafe {
                            exl3_mul1_gemv_bands_ptr(
                                exl3_cpu_tier(),
                                blob,
                                &layout.down,
                                xh_d,
                                xs_d,
                                bc,
                                r0,
                                r1,
                                task.out_ptr,
                                work.latent_dim,
                                task.weight,
                            );
                        }
                    }
                }
            }
            finish_shared_wave_task(st);
        }
    }
}

fn dispatch_shared_workers_fused(st: &SharedBellPoolState, n_spawned: usize, total_tasks: usize) {
    st.wave_aborted.store(false, Ordering::SeqCst);
    st.next_task.0.store(0, Ordering::Relaxed);
    if n_spawned == 0 || total_tasks == 0 {
        st.wave_tasks_left
            .0
            .store(total_tasks as u32, Ordering::Relaxed);
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run_shared_bell_worker_fused(st, true);
        }));
        if res.is_err() {
            abort_shared_wave(st);
        }
        st.wave_state.0.store(WAVE_CLOSED, Ordering::Release);
        return;
    }
    st.wave_tasks_left
        .0
        .store(total_tasks as u32, Ordering::Relaxed);
    st.wave_state.0.store(0, Ordering::Release);
    let prev = st.work_epoch.0.load(Ordering::Relaxed);
    let target = prev.wrapping_add(1);
    st.work_epoch.0.store(target, Ordering::SeqCst);
    if st.workers_sleeping.0.load(Ordering::SeqCst) > 0 {
        futex_wake_all(&st.work_epoch.0);
    }
    let coord_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        run_shared_bell_worker_fused(st, true);
    }));
    if coord_res.is_err() {
        abort_shared_wave(st);
    }
    wait_for_shared_workers_exit(st);
}

#[derive(Clone, Copy)]
struct ResolvedBlobLayout {
    up_row_bytes: usize,
    down_row_bytes: usize,
    up_offset: usize,
    down_offset: usize,
    need_blob_bytes: usize,
}

fn resolve_blob_layout(
    kind: &BellExpertKind,
    latent_dim: usize,
    hidden_dim: usize,
) -> Option<ResolvedBlobLayout> {
    if latent_dim == 0 || hidden_dim == 0 {
        return None;
    }
    match kind {
        BellExpertKind::MxFp4Relu2 => {
            if !latent_dim.is_multiple_of(MXFP4_BLOCK_ELEMS)
                || !hidden_dim.is_multiple_of(MXFP4_BLOCK_ELEMS)
            {
                return None;
            }
            let up_row_bytes = (latent_dim / MXFP4_BLOCK_ELEMS).checked_mul(MXFP4_BLOCK_BYTES)?;
            let down_row_bytes = (hidden_dim / MXFP4_BLOCK_ELEMS).checked_mul(MXFP4_BLOCK_BYTES)?;
            let up_bytes = hidden_dim.checked_mul(up_row_bytes)?;
            let down_bytes = latent_dim.checked_mul(down_row_bytes)?;
            let need_blob_bytes = up_bytes.checked_add(down_bytes)?;
            Some(ResolvedBlobLayout {
                up_row_bytes,
                down_row_bytes,
                up_offset: 0,
                down_offset: up_bytes,
                need_blob_bytes,
            })
        }
        BellExpertKind::SwigluQuant {
            gate_up_format,
            down_format,
            up_offset,
            down_offset,
        } => {
            let up_row_bytes = gate_up_format.checked_row_bytes(latent_dim)?;
            let down_row_bytes = down_format.checked_row_bytes(hidden_dim)?;
            let gate_bytes = hidden_dim.checked_mul(up_row_bytes)?;
            let down_bytes = latent_dim.checked_mul(down_row_bytes)?;
            let (resolved_up, resolved_down) = if *up_offset == 0 && *down_offset == 0 {
                (gate_bytes, gate_bytes.checked_add(gate_bytes)?)
            } else {
                let up_end = up_offset.checked_add(gate_bytes)?;
                if *up_offset < gate_bytes || *down_offset < up_end {
                    return None;
                }
                (*up_offset, *down_offset)
            };
            let need_blob_bytes = resolved_down.checked_add(down_bytes)?;
            Some(ResolvedBlobLayout {
                up_row_bytes,
                down_row_bytes,
                up_offset: resolved_up,
                down_offset: resolved_down,
                need_blob_bytes,
            })
        }
        BellExpertKind::Exl3Swiglu { rate_classes, .. } => {
            if !latent_dim.is_multiple_of(128)
                || !hidden_dim.is_multiple_of(128)
                || rate_classes.is_empty()
                || !rate_classes
                    .iter()
                    .all(|r| r.layout.n_embd == latent_dim && r.layout.n_ff == hidden_dim)
            {
                return None;
            }
            let max_bytes = kind.exl3_max_blob_bytes()?;
            Some(ResolvedBlobLayout {
                up_row_bytes: 0,
                down_row_bytes: 0,
                up_offset: 0,
                down_offset: 0,
                need_blob_bytes: max_bytes,
            })
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn execute_shared_wave(
    st: &SharedBellPoolState,
    expert_kind: &BellExpertKind,
    n_spawned: usize,
    n_total_threads: usize,
    latent_dim: usize,
    hidden_dim: usize,
    up_row_bytes: usize,
    down_row_bytes: usize,
    clamp: f32,
    scratch: &mut CoordinatorScratch,
    pack_ns: &mut u64,
    phase1_ns: &mut u64,
) {
    let n_experts = scratch.active_tasks.len();
    if n_experts == 0 {
        return;
    }
    let is_exl3 = matches!(expert_kind, BellExpertKind::Exl3Swiglu { .. });
    let any_colmajor = matches!(expert_kind, BellExpertKind::MxFp4Relu2)
        && scratch.active_tasks.iter().any(|t| t.use_colmajor);
    if is_exl3 {
        let t_pack = std::time::Instant::now();
        if prepare_exl3_for_wave(scratch, latent_dim).is_err() {
            abort_shared_wave(st);
            return;
        }
        *pack_ns += t_pack.elapsed().as_nanos() as u64;
        scratch.q8_jobs.clear();
        scratch.q8_blk_ptrs.clear();
        scratch.x_fallback_ptrs.clear();
    } else if any_colmajor {
        let t_pack = std::time::Instant::now();
        prepare_q8_for_wave(scratch, latent_dim, n_spawned > 0);
        *pack_ns += t_pack.elapsed().as_nanos() as u64;
    } else {
        scratch.q8_jobs.clear();
        scratch.q8_blk_ptrs.clear();
        scratch.x_fallback_ptrs.clear();
    }

    let n_groups = hidden_dim / 32;
    let (up_gran, up_parts) = match expert_kind {
        BellExpertKind::MxFp4Relu2 => {
            let p = if any_colmajor {
                let target = if n_experts == 1 {
                    (n_total_threads * 3).clamp(16, 64)
                } else if n_experts <= 3 {
                    (n_total_threads * 2 + 6).clamp(16, 48)
                } else {
                    24usize
                };
                target.min(n_groups).max(1)
            } else {
                let target = (n_total_threads * 4).div_ceil(n_experts).clamp(8, 48);
                target.min(n_groups).max(1)
            };
            (32usize, p)
        }
        BellExpertKind::SwigluQuant { .. } => {
            let gran = if hidden_dim.is_multiple_of(4) { 4 } else { 1 };
            let max_p = (hidden_dim / gran).max(1);
            let p = (n_total_threads * 4)
                .div_ceil(n_experts)
                .clamp(8, 48)
                .min(max_p);
            (gran, p)
        }
        BellExpertKind::Exl3Swiglu { .. } => {
            let max_p = (hidden_dim / 128).max(1);
            let p = (n_total_threads * 3)
                .div_ceil(n_experts)
                .clamp(1, 48)
                .min(max_p);
            (128usize, p)
        }
    };

    let (down_gran, down_parts) = if is_exl3 {
        let max_p = (latent_dim / 128).max(1);
        let p = (n_total_threads * 3)
            .div_ceil(n_experts)
            .clamp(1, 48)
            .min(max_p);
        (128usize, p)
    } else if any_colmajor {
        (64usize, (latent_dim / 64).max(1))
    } else {
        let gran = if latent_dim.is_multiple_of(4) { 4 } else { 1 };
        let max_p = (latent_dim / gran).max(1);
        let p = (n_total_threads * 4)
            .div_ceil(n_experts)
            .clamp(8, 48)
            .min(max_p);
        (gran, p)
    };
    let up_tail = if any_colmajor && n_experts > 3 {
        n_total_threads.min(up_parts / 3)
    } else {
        n_total_threads
    };
    let down_tail = n_total_threads;

    let q8_job_total = scratch.q8_jobs.len();
    for s in 0..q8_job_total {
        let qsync = &st.q8_sync[s];
        qsync.ready.0.store(0, Ordering::Relaxed);
        qsync.all_finite.0.store(1, Ordering::Relaxed);
    }
    for e in 0..n_experts {
        let sync = &st.expert_sync[e];
        sync.up_left.0.store(up_parts as u32, Ordering::Relaxed);
        sync.ready.0.store(0, Ordering::Relaxed);
        sync.active_len.0.store(0, Ordering::Relaxed);
    }

    let Some(total_tasks) = up_parts
        .checked_add(down_parts)
        .and_then(|p| n_experts.checked_mul(p))
        .and_then(|ep| q8_job_total.checked_add(ep))
    else {
        abort_shared_wave(st);
        return;
    };
    let tasks_moved = std::mem::take(&mut scratch.active_tasks);
    let q8_jobs_moved = std::mem::take(&mut scratch.q8_jobs);
    let q8_blk_moved = std::mem::take(&mut scratch.q8_blk_ptrs);
    let x_fb_moved = std::mem::take(&mut scratch.x_fallback_ptrs);
    unsafe {
        *st.work.get() = Some(ActiveBellWork {
            expert_kind: expert_kind.clone(),
            latent_dim,
            hidden_dim,
            up_row_bytes,
            down_row_bytes,
            n_groups,
            clamp,
            q8_job_total,
            up_parts,
            up_gran,
            up_tail,
            down_parts,
            down_gran,
            down_tail,
            total_tasks,
            q8_jobs: q8_jobs_moved,
            q8_blk_ptrs: q8_blk_moved,
            x_fallback_ptrs: x_fb_moved,
            tasks: tasks_moved,
        });
    }

    let t_p1 = std::time::Instant::now();
    dispatch_shared_workers_fused(st, n_spawned, total_tasks);
    *phase1_ns += t_p1.elapsed().as_nanos() as u64;

    let finished = unsafe { (*st.work.get()).take() };
    if let Some(mut work) = finished {
        work.q8_jobs.clear();
        work.q8_blk_ptrs.clear();
        work.x_fallback_ptrs.clear();
        scratch.q8_jobs = work.q8_jobs;
        scratch.q8_blk_ptrs = work.q8_blk_ptrs;
        scratch.x_fallback_ptrs = work.x_fallback_ptrs;
        scratch.active_tasks = work.tasks;
    }
}

fn with_pinned_unique_chunks<F>(
    source: &dyn ExpertHostSource,
    unique_chunks: &[usize],
    pinned: &mut Vec<(usize, *const u8, usize)>,
    leaf: &mut Option<F>,
) where
    F: FnOnce(&[(usize, *const u8, usize)]),
{
    let Some((&chunk_idx, rest)) = unique_chunks.split_first() else {
        if let Some(run_leaf) = leaf.take() {
            run_leaf(pinned.as_slice());
        }
        return;
    };
    let mut invoked = false;
    let ok = source.with_chunk_bytes(chunk_idx, &mut |bytes| {
        invoked = true;
        pinned.push((chunk_idx, bytes.as_ptr(), bytes.len()));
        with_pinned_unique_chunks(source, rest, pinned, leaf);
        pinned.pop();
    });
    if !ok && !invoked {
        with_pinned_unique_chunks(source, rest, pinned, leaf);
    }
}

struct PrevalidatedCandidate {
    task_idx: usize,
    expert_id: usize,
    chunk_idx: usize,
    offset_in_chunk: usize,
    batch_count: usize,
    lat_offset_elems: usize,
    out_offset_elems: usize,
    need_hidden: usize,
    need_blob_bytes: usize,
    exl3_layout: Option<Exl3ExpertLayoutDesc>,
    use_colmajor: bool,
    weight: f32,
}

#[allow(clippy::too_many_arguments)]
fn run_candidates_under_chunk_pins(
    st: &SharedBellPoolState,
    entry: &RegisteredSourceEntry,
    n_spawned: usize,
    n_total_threads: usize,
    layer: usize,
    latent_dim: usize,
    hidden_dim: usize,
    blob_layout: ResolvedBlobLayout,
    clamp: f32,
    candidates: &[PrevalidatedCandidate],
    write_ctrl_task_status: bool,
    scratch: &mut CoordinatorScratch,
    unique_chunks: &mut Vec<usize>,
    pinned_scratch: &mut Vec<(usize, *const u8, usize)>,
    acquire_ns: &mut u64,
    pack_ns: &mut u64,
    phase1_ns: &mut u64,
    disk_fallbacks: &mut u32,
    disk_fallback_ns: &mut u64,
    total_executed_cpu: &mut u32,
    any_error: &mut bool,
) {
    if candidates.is_empty() {
        return;
    }
    let need_blob_bytes = blob_layout.need_blob_bytes;
    let t_acq = std::time::Instant::now();
    unique_chunks.clear();
    for c in candidates {
        unique_chunks.push(c.chunk_idx);
    }
    unique_chunks.sort_unstable();
    unique_chunks.dedup();
    pinned_scratch.clear();

    let n_groups = hidden_dim / 32;
    let payload_f32 = entry.region.payload_ptr as *mut f32;
    let ctrl_mut_ptr = entry.region.ctrl_ptr;

    let mut leaf = Some(|pinned_slices: &[(usize, *const u8, usize)]| {
        scratch.active_tasks.clear();
        let default_fb_bytes = entry.layout.expert_blob_bytes.max(need_blob_bytes);
        let mut blob_ptrs: [Option<*const u8>; MAX_BELL_TASKS] = [None; MAX_BELL_TASKS];
        let mut missing_by_task: [Option<(usize, usize, usize, usize)>; MAX_BELL_TASKS] =
            [None; MAX_BELL_TASKS];
        let mut missing_count = 0usize;

        for (ci, cand) in candidates.iter().enumerate() {
            let idx = cand.task_idx;
            let cand_need = cand.need_blob_bytes;
            let cand_fb = if cand.exl3_layout.is_some() {
                cand_need
            } else {
                default_fb_bytes
            };
            let pinned_match = pinned_slices
                .binary_search_by_key(&cand.chunk_idx, |&(cid, _, _)| cid)
                .ok()
                .map(|pos| (pinned_slices[pos].1, pinned_slices[pos].2));

            if let Some((chunk_ptr, chunk_len)) = pinned_match {
                let Some(end_in_chunk) = cand.offset_in_chunk.checked_add(cand_need) else {
                    if write_ctrl_task_status {
                        let ctrl = unsafe { &mut *(ctrl_mut_ptr as *mut crate::BellControlBlock) };
                        ctrl.tasks[idx].status = BELL_STATUS_ERROR;
                    }
                    *any_error = true;
                    continue;
                };
                if end_in_chunk > chunk_len {
                    if write_ctrl_task_status {
                        let ctrl = unsafe { &mut *(ctrl_mut_ptr as *mut crate::BellControlBlock) };
                        ctrl.tasks[idx].status = BELL_STATUS_ERROR;
                    }
                    *any_error = true;
                    continue;
                }
                blob_ptrs[ci] = Some(unsafe { chunk_ptr.add(cand.offset_in_chunk) });
            } else {
                if scratch.fallback_bufs[idx].len() < cand_fb {
                    scratch.fallback_bufs[idx].resize(cand_fb, 0);
                }
                missing_by_task[idx] = Some((ci, cand.expert_id, cand_fb, cand_need));
                missing_count += 1;
            }
        }

        if missing_count > 0 {
            let t_fb = std::time::Instant::now();
            let mut batch_order: Vec<(usize, usize, usize, usize, usize)> =
                Vec::with_capacity(missing_count);
            let mut batch_reqs: Vec<(usize, &mut [u8])> = Vec::with_capacity(missing_count);
            let mut min_batch_total = 0usize;
            for (task_idx, buf) in scratch.fallback_bufs.iter_mut().enumerate() {
                if let Some((ci, expert_id, cand_fb, cand_need)) = missing_by_task[task_idx] {
                    batch_order.push((ci, task_idx, expert_id, cand_fb, cand_need));
                    batch_reqs.push((expert_id, &mut buf.as_mut_slice()[..cand_fb]));
                    min_batch_total = min_batch_total.saturating_add(cand_need);
                }
            }
            let batch_ok = match entry
                .source
                .read_experts_fallback_batch(layer, &mut batch_reqs)
            {
                Ok(got) => got >= min_batch_total,
                Err(e) => {
                    caldera_hal::log_warn(
                        "bell",
                        &format!(
                            "batch disk fallback failed layer={layer} count={missing_count}: {e}"
                        ),
                    );
                    false
                }
            };
            drop(batch_reqs);
            if batch_ok {
                *disk_fallbacks += missing_count as u32;
                for &(ci, task_idx, _, _, _) in &batch_order {
                    blob_ptrs[ci] = Some(scratch.fallback_bufs[task_idx].as_ptr());
                }
            } else {
                for &(ci, task_idx, expert_id, cand_fb, cand_need) in &batch_order {
                    match entry.source.read_expert_fallback(
                        layer,
                        expert_id,
                        &mut scratch.fallback_bufs[task_idx].as_mut_slice()[..cand_fb],
                    ) {
                        Ok(got) if got >= cand_need => {
                            *disk_fallbacks += 1;
                            blob_ptrs[ci] = Some(scratch.fallback_bufs[task_idx].as_ptr());
                        }
                        Ok(got) => {
                            caldera_hal::log_warn(
                                "bell",
                                &format!(
                                    "short disk fallback layer={layer} expert={expert_id} got={got} need={cand_need}"
                                ),
                            );
                            if write_ctrl_task_status {
                                let ctrl =
                                    unsafe { &mut *(ctrl_mut_ptr as *mut crate::BellControlBlock) };
                                ctrl.tasks[task_idx].status = BELL_STATUS_ERROR;
                            }
                            *any_error = true;
                        }
                        Err(e) => {
                            caldera_hal::log_warn(
                                "bell",
                                &format!(
                                    "disk fallback failed layer={layer} expert={expert_id}: {e}"
                                ),
                            );
                            if write_ctrl_task_status {
                                let ctrl =
                                    unsafe { &mut *(ctrl_mut_ptr as *mut crate::BellControlBlock) };
                                ctrl.tasks[task_idx].status = BELL_STATUS_ERROR;
                            }
                            *any_error = true;
                        }
                    }
                }
            }
            *disk_fallback_ns = disk_fallback_ns
                .saturating_add(u64::try_from(t_fb.elapsed().as_nanos()).unwrap_or(u64::MAX));
        }

        for (ci, cand) in candidates.iter().enumerate() {
            let Some(blob_ptr) = blob_ptrs[ci] else {
                continue;
            };
            let idx = cand.task_idx;

            if scratch.hidden_bufs[idx].len() < cand.need_hidden {
                scratch.hidden_bufs[idx].resize(cand.need_hidden, 0.0);
            }
            if cand.use_colmajor {
                if scratch.group_masks_bufs[idx].len() < n_groups {
                    scratch.group_masks_bufs[idx].resize(n_groups, 0);
                }
                if scratch.active_cgs_bufs[idx].len() < n_groups {
                    scratch.active_cgs_bufs[idx].resize(n_groups, 0);
                }
                if scratch.active_masks_bufs[idx].len() < n_groups {
                    scratch.active_masks_bufs[idx].resize(n_groups, 0);
                }
            }
            if cand.exl3_layout.is_some() {
                scratch.ensure_exl3_buffers(idx, cand.batch_count, latent_dim, hidden_dim);
            }

            let lat_ptr = unsafe { payload_f32.add(cand.lat_offset_elems) as *const f32 };
            let out_ptr = unsafe { payload_f32.add(cand.out_offset_elems) };
            let (gate_ptr, up_ptr, down_ptr) = match &entry.layout.expert_kind {
                BellExpertKind::MxFp4Relu2 => (std::ptr::null(), blob_ptr, unsafe {
                    blob_ptr.add(blob_layout.down_offset)
                }),
                BellExpertKind::SwigluQuant { .. } => (
                    blob_ptr,
                    unsafe { blob_ptr.add(blob_layout.up_offset) },
                    unsafe { blob_ptr.add(blob_layout.down_offset) },
                ),
                BellExpertKind::Exl3Swiglu { .. } => (blob_ptr, std::ptr::null(), std::ptr::null()),
            };
            scratch.active_tasks.push(ActiveBellTask {
                task_idx: idx,
                batch_count: cand.batch_count,
                gate_ptr,
                up_ptr,
                down_ptr,
                lat_ptr,
                out_ptr,
                hidden_ptr: scratch.hidden_bufs[idx].as_mut_ptr(),
                group_masks_ptr: scratch.group_masks_bufs[idx].as_mut_ptr(),
                active_cgs_ptr: scratch.active_cgs_bufs[idx].as_mut_ptr(),
                active_masks_ptr: scratch.active_masks_bufs[idx].as_mut_ptr(),
                q8_m4_ptr: std::ptr::null(),
                q8_offset: 0,
                q8_m4_slot: usize::MAX,
                all_finite: true,
                use_colmajor: cand.use_colmajor,
                weight: cand.weight,
                exl3_blob_len: cand.need_blob_bytes,
                exl3_layout: cand.exl3_layout,
                exl3_xh_gate_ptr: scratch.exl3_xh_gate_bufs[idx].as_mut_ptr(),
                exl3_xsums_gate_ptr: scratch.exl3_xsums_gate_bufs[idx].as_mut_ptr(),
                exl3_xh_up_ptr: scratch.exl3_xh_up_bufs[idx].as_mut_ptr(),
                exl3_xsums_up_ptr: scratch.exl3_xsums_up_bufs[idx].as_mut_ptr(),
                exl3_xh_down_ptr: scratch.exl3_xh_down_bufs[idx].as_mut_ptr(),
                exl3_xsums_down_ptr: scratch.exl3_xsums_down_bufs[idx].as_mut_ptr(),
            });
        }
        *acquire_ns += t_acq.elapsed().as_nanos() as u64;

        let candidate_exec = scratch.active_tasks.len() as u32;
        if candidate_exec > 0 {
            execute_shared_wave(
                st,
                &entry.layout.expert_kind,
                n_spawned,
                n_total_threads,
                latent_dim,
                hidden_dim,
                blob_layout.up_row_bytes,
                blob_layout.down_row_bytes,
                clamp,
                scratch,
                pack_ns,
                phase1_ns,
            );
            if st.wave_aborted.load(Ordering::Acquire) {
                *any_error = true;
                if write_ctrl_task_status {
                    let ctrl = unsafe { &mut *(ctrl_mut_ptr as *mut crate::BellControlBlock) };
                    for t in &scratch.active_tasks {
                        ctrl.tasks[t.task_idx].status = BELL_STATUS_ERROR;
                    }
                }
            } else {
                *total_executed_cpu += candidate_exec;
                if write_ctrl_task_status {
                    let ctrl = unsafe { &mut *(ctrl_mut_ptr as *mut crate::BellControlBlock) };
                    for t in &scratch.active_tasks {
                        ctrl.tasks[t.task_idx].status = BELL_STATUS_EXECUTED_CPU;
                    }
                }
            }
            scratch.active_tasks.clear();
        }
    });

    with_pinned_unique_chunks(
        entry.source.as_ref(),
        unique_chunks.as_slice(),
        pinned_scratch,
        &mut leaf,
    );
}

#[allow(clippy::too_many_arguments)]
fn service_registered_source(
    st: &SharedBellPoolState,
    entry: &RegisteredSourceEntry,
    seq: u32,
    n_spawned: usize,
    n_total_threads: usize,
    scratch: &mut CoordinatorScratch,
    candidates: &mut Vec<PrevalidatedCandidate>,
    unique_chunks: &mut Vec<usize>,
    pinned_scratch: &mut Vec<(usize, *const u8, usize)>,
) {
    let _gate = entry.service_gate.lock().unwrap_or_else(|e| e.into_inner());
    if !entry.active.load(Ordering::Acquire) {
        return;
    }

    let dispatch_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let ctrl = unsafe { entry.region.ctrl_mut() };
        let t_dispatch = std::time::Instant::now();
        let host_batch = entry.host_tasks.lock().ok().and_then(|mut g| g.take());
        let layer = ctrl.layer as usize;
        let latent_dim = ctrl.latent_dim as usize;
        let hidden_dim = ctrl.hidden_dim as usize;
        let clamp = ctrl.clamp;
        let payload_elems = entry.region.payload_elems();

        let Some(blob_layout) =
            resolve_blob_layout(&entry.layout.expert_kind, latent_dim, hidden_dim)
        else {
            if host_batch.is_none() {
                let num_tasks = (ctrl.num_tasks as usize).min(MAX_BELL_TASKS);
                for t in &mut ctrl.tasks[..num_tasks] {
                    t.status = BELL_STATUS_ERROR;
                }
            }
            ctrl.executed_cpu_count.store(0, Ordering::Release);
            ctrl.bypassed_gpu_count.store(0, Ordering::Release);
            ctrl.disk_fallback_count.store(0, Ordering::Release);
            ctrl.status.store(BELL_STATUS_ERROR, Ordering::Release);
            ctrl.done_seq.store(seq, Ordering::SeqCst);
            if st.done_waiter_sleeping.0.load(Ordering::SeqCst) > 0 {
                futex_wake_all(&ctrl.done_seq);
            }
            return;
        };

        let need_blob_bytes = blob_layout.need_blob_bytes;
        if need_blob_bytes > entry.layout.expert_blob_bytes {
            if host_batch.is_none() {
                let num_tasks = (ctrl.num_tasks as usize).min(MAX_BELL_TASKS);
                for t in &mut ctrl.tasks[..num_tasks] {
                    t.status = BELL_STATUS_ERROR;
                }
            }
            ctrl.executed_cpu_count.store(0, Ordering::Release);
            ctrl.bypassed_gpu_count.store(0, Ordering::Release);
            ctrl.disk_fallback_count.store(0, Ordering::Release);
            ctrl.status.store(BELL_STATUS_ERROR, Ordering::Release);
            ctrl.done_seq.store(seq, Ordering::SeqCst);
            if st.done_waiter_sleeping.0.load(Ordering::SeqCst) > 0 {
                futex_wake_all(&ctrl.done_seq);
            }
            return;
        }

        let bell_colmajor = entry.down_colmajor.load(Ordering::Acquire);
        let colmajor_fits = matches!(entry.layout.expert_kind, BellExpertKind::MxFp4Relu2)
            && mxfp4_sparse_down_fits(latent_dim, hidden_dim);

        let mut total_executed_cpu = 0u32;
        let mut bypassed_gpu = 0u32;
        let mut disk_fallbacks = 0u32;
        let mut disk_fallback_ns = 0u64;
        let mut any_error = false;
        let mut acquire_ns = 0u64;
        let mut pack_ns = 0u64;
        let mut phase1_ns = 0u64;

        if let Some(tasks_vec) = host_batch {
            for wave in tasks_vec.chunks(MAX_BELL_TASKS) {
                if any_error {
                    break;
                }
                candidates.clear();
                for (idx, task) in wave.iter().enumerate() {
                    let bc = task.batch_count as usize;
                    if bc == 0 {
                        continue;
                    }
                    let Some(batch_elems) = bc.checked_mul(latent_dim) else {
                        any_error = true;
                        continue;
                    };
                    let Some(lat_end) = (task.lat_offset_elems as usize).checked_add(batch_elems)
                    else {
                        any_error = true;
                        continue;
                    };
                    let Some(out_end) = (task.out_offset_elems as usize).checked_add(batch_elems)
                    else {
                        any_error = true;
                        continue;
                    };
                    let Some(need_hidden) = bc.checked_mul(hidden_dim) else {
                        any_error = true;
                        continue;
                    };
                    if lat_end > payload_elems || out_end > payload_elems {
                        any_error = true;
                        continue;
                    }
                    let Ok((chunk_idx, offset_in_chunk)) =
                        entry.layout.locate(layer, task.expert_id as usize)
                    else {
                        any_error = true;
                        continue;
                    };
                    let (cand_need_bytes, cand_exl3_layout) = match &entry.layout.expert_kind {
                        BellExpertKind::Exl3Swiglu { .. } => {
                            let Some(rc) = entry
                                .layout
                                .expert_kind
                                .exl3_rate_class(layer, task.expert_id as usize)
                            else {
                                any_error = true;
                                continue;
                            };
                            (rc.bytes, Some(rc.layout))
                        }
                        _ => (need_blob_bytes, None),
                    };
                    let use_colmajor = colmajor_fits
                        && (bell_colmajor || (task.flags & BELL_FLAG_DOWN_COLMAJOR) != 0);
                    candidates.push(PrevalidatedCandidate {
                        task_idx: idx,
                        expert_id: task.expert_id as usize,
                        chunk_idx,
                        offset_in_chunk,
                        batch_count: bc,
                        lat_offset_elems: task.lat_offset_elems as usize,
                        out_offset_elems: task.out_offset_elems as usize,
                        need_hidden,
                        need_blob_bytes: cand_need_bytes,
                        exl3_layout: cand_exl3_layout,
                        use_colmajor,
                        weight: task.weight,
                    });
                }

                run_candidates_under_chunk_pins(
                    st,
                    entry,
                    n_spawned,
                    n_total_threads,
                    layer,
                    latent_dim,
                    hidden_dim,
                    blob_layout,
                    clamp,
                    candidates.as_slice(),
                    false,
                    scratch,
                    unique_chunks,
                    pinned_scratch,
                    &mut acquire_ns,
                    &mut pack_ns,
                    &mut phase1_ns,
                    &mut disk_fallbacks,
                    &mut disk_fallback_ns,
                    &mut total_executed_cpu,
                    &mut any_error,
                );
            }
        } else {
            let num_tasks = (ctrl.num_tasks as usize).min(MAX_BELL_TASKS);
            let mut eid_counts = [(0u32, 0u32); MAX_BELL_TASKS];
            let mut eid_unique = 0usize;
            for t in &ctrl.tasks[..num_tasks] {
                if (t.flags & BELL_FLAG_SHARED_EXPERT) == 0 && t.batch_count > 0 {
                    let mut found = false;
                    for pair in &mut eid_counts[..eid_unique] {
                        if pair.0 == t.expert_id {
                            pair.1 = pair.1.saturating_add(t.batch_count);
                            found = true;
                            break;
                        }
                    }
                    if !found && eid_unique < MAX_BELL_TASKS {
                        eid_counts[eid_unique] = (t.expert_id, t.batch_count);
                        eid_unique += 1;
                    }
                }
            }

            candidates.clear();
            for idx in 0..num_tasks {
                let task = &mut ctrl.tasks[idx];
                let mut total_be = 0u32;
                for &(eid, cnt) in &eid_counts[..eid_unique] {
                    if eid == task.expert_id {
                        total_be = cnt;
                        break;
                    }
                }
                let is_shared = (task.flags & BELL_FLAG_SHARED_EXPERT) != 0;
                let allow_multi = (task.flags & BELL_FLAG_ALLOW_MULTI_BATCH) != 0;
                if is_shared
                    || task.batch_count == 0
                    || (!allow_multi && (task.batch_count != 1 || total_be >= 2))
                {
                    task.status = BELL_STATUS_BYPASSED_GPU;
                    bypassed_gpu += 1;
                    continue;
                }

                let bc = task.batch_count as usize;
                let Some(batch_elems) = bc.checked_mul(latent_dim) else {
                    task.status = BELL_STATUS_ERROR;
                    any_error = true;
                    continue;
                };
                let Some(lat_end) = (task.lat_offset_elems as usize).checked_add(batch_elems)
                else {
                    task.status = BELL_STATUS_ERROR;
                    any_error = true;
                    continue;
                };
                let Some(out_end) = (task.out_offset_elems as usize).checked_add(batch_elems)
                else {
                    task.status = BELL_STATUS_ERROR;
                    any_error = true;
                    continue;
                };
                let Some(need_hidden) = bc.checked_mul(hidden_dim) else {
                    task.status = BELL_STATUS_ERROR;
                    any_error = true;
                    continue;
                };
                if lat_end > payload_elems || out_end > payload_elems {
                    task.status = BELL_STATUS_ERROR;
                    any_error = true;
                    continue;
                }
                let Ok((chunk_idx, offset_in_chunk)) =
                    entry.layout.locate(layer, task.expert_id as usize)
                else {
                    task.status = BELL_STATUS_ERROR;
                    any_error = true;
                    continue;
                };
                let (cand_need_bytes, cand_exl3_layout) = match &entry.layout.expert_kind {
                    BellExpertKind::Exl3Swiglu { .. } => {
                        let Some(rc) = entry
                            .layout
                            .expert_kind
                            .exl3_rate_class(layer, task.expert_id as usize)
                        else {
                            task.status = BELL_STATUS_ERROR;
                            any_error = true;
                            continue;
                        };
                        (rc.bytes, Some(rc.layout))
                    }
                    _ => (need_blob_bytes, None),
                };
                let use_colmajor =
                    colmajor_fits && (bell_colmajor || (task.flags & BELL_FLAG_DOWN_COLMAJOR) != 0);
                candidates.push(PrevalidatedCandidate {
                    task_idx: idx,
                    expert_id: task.expert_id as usize,
                    chunk_idx,
                    offset_in_chunk,
                    batch_count: bc,
                    lat_offset_elems: task.lat_offset_elems as usize,
                    out_offset_elems: task.out_offset_elems as usize,
                    need_hidden,
                    need_blob_bytes: cand_need_bytes,
                    exl3_layout: cand_exl3_layout,
                    use_colmajor,
                    weight: task.weight,
                });
            }

            run_candidates_under_chunk_pins(
                st,
                entry,
                n_spawned,
                n_total_threads,
                layer,
                latent_dim,
                hidden_dim,
                blob_layout,
                clamp,
                candidates.as_slice(),
                true,
                scratch,
                unique_chunks,
                pinned_scratch,
                &mut acquire_ns,
                &mut pack_ns,
                &mut phase1_ns,
                &mut disk_fallbacks,
                &mut disk_fallback_ns,
                &mut total_executed_cpu,
                &mut any_error,
            );
        }

        if total_executed_cpu > 0 {
            let total_ns = t_dispatch.elapsed().as_nanos() as u64;
            let bytes = (total_executed_cpu as u64).saturating_mul(need_blob_bytes as u64);
            st.timing_dispatches.fetch_add(1, Ordering::Relaxed);
            st.timing_tasks
                .fetch_add(total_executed_cpu as u64, Ordering::Relaxed);
            st.timing_bytes.fetch_add(bytes, Ordering::Relaxed);
            st.timing_busy_ns.fetch_add(total_ns, Ordering::Relaxed);
            st.timing_acquire_ns
                .fetch_add(acquire_ns, Ordering::Relaxed);
            st.timing_pack_ns.fetch_add(pack_ns, Ordering::Relaxed);
            st.timing_phase1_ns.fetch_add(phase1_ns, Ordering::Relaxed);
        }

        let ctrl = unsafe { entry.region.ctrl_mut() };
        ctrl.executed_cpu_count
            .store(total_executed_cpu, Ordering::Release);
        ctrl.bypassed_gpu_count
            .store(bypassed_gpu, Ordering::Release);
        ctrl.disk_fallback_count
            .store(disk_fallbacks, Ordering::Release);
        ctrl.status.store(
            if any_error { BELL_STATUS_ERROR } else { 0 },
            Ordering::Release,
        );
        st.dispatches.fetch_add(1, Ordering::Relaxed);
        st.executed_cpu_tasks
            .fetch_add(total_executed_cpu as u64, Ordering::Relaxed);
        st.bypassed_gpu_tasks
            .fetch_add(bypassed_gpu as u64, Ordering::Relaxed);
        st.disk_fallbacks
            .fetch_add(disk_fallbacks as u64, Ordering::Relaxed);
        st.disk_fallback_ns
            .fetch_add(disk_fallback_ns, Ordering::Relaxed);
        if layer < entry.layer_cpu_tasks.len() {
            if total_executed_cpu > 0 {
                entry.layer_cpu_tasks[layer]
                    .fetch_add(total_executed_cpu as u64, Ordering::Relaxed);
            }
            if disk_fallbacks > 0 {
                entry.layer_disk_fallbacks[layer]
                    .fetch_add(disk_fallbacks as u64, Ordering::Relaxed);
                entry.layer_disk_fallback_ns[layer].fetch_add(disk_fallback_ns, Ordering::Relaxed);
            }
        }

        ctrl.done_seq.store(seq, Ordering::SeqCst);
        if st.done_waiter_sleeping.0.load(Ordering::SeqCst) > 0 {
            futex_wake_all(&ctrl.done_seq);
        }
    }));

    st.wave_aborted.store(false, Ordering::SeqCst);

    if dispatch_res.is_err() {
        abort_shared_wave(st);
        wait_for_shared_workers_exit(st);
        unsafe {
            let _ = (*st.work.get()).take();
        }
        st.wave_aborted.store(false, Ordering::SeqCst);
        let ctrl = unsafe { entry.region.ctrl_mut() };
        let num_tasks = (ctrl.num_tasks as usize).min(MAX_BELL_TASKS);
        for t in &mut ctrl.tasks[..num_tasks] {
            t.status = BELL_STATUS_ERROR;
        }
        ctrl.executed_cpu_count.store(0, Ordering::Release);
        ctrl.status.store(BELL_STATUS_ERROR, Ordering::Release);
        ctrl.done_seq.store(seq, Ordering::SeqCst);
        futex_wake_all(&ctrl.done_seq);
    }
}

fn find_ready_source_lockfree(
    st: &SharedBellPoolState,
    local_sources: &mut Vec<Arc<RegisteredSourceEntry>>,
    local_gen: &mut u64,
    rr_cursor: &mut usize,
) -> Option<(Arc<RegisteredSourceEntry>, u32)> {
    let cur_gen = st.sources_gen.load(Ordering::Acquire);
    if cur_gen != *local_gen {
        let fresh_gen = {
            let guard = st.sources.lock().unwrap_or_else(|e| e.into_inner());
            local_sources.clear();
            local_sources.extend(guard.iter().cloned());
            st.sources_gen.load(Ordering::Acquire)
        };
        *local_gen = fresh_gen;
        st.coordinator_gen_ack.store(fresh_gen, Ordering::SeqCst);
        st.gen_ack_futex.fetch_add(1, Ordering::SeqCst);
        futex_wake_all(&st.gen_ack_futex);
    }
    let len = local_sources.len();
    if len == 0 {
        return None;
    }
    for step in 0..len {
        let idx = (*rr_cursor + step) % len;
        let entry = &local_sources[idx];
        if !entry.active.load(Ordering::Acquire) {
            continue;
        }
        let ctrl = unsafe { entry.region.ctrl() };
        let db = ctrl.doorbell.load(Ordering::Acquire);
        let seen = entry.seen_seq.load(Ordering::Acquire);
        if db != seen {
            entry.seen_seq.store(db, Ordering::Release);
            *rr_cursor = (idx + 1) % len;
            return Some((Arc::clone(entry), db));
        }
    }
    None
}

fn run_shared_coordinator_loop(st: &SharedBellPoolState, coord_core: usize, n_spawned: usize) {
    let _ = pin_current_thread(&[coord_core]);
    #[cfg(target_os = "linux")]
    unsafe {
        libc::prctl(libc::PR_SET_TIMERSLACK, 1000, 0, 0, 0);
    }
    let tid = current_tid();
    st.coordinator_tid.store(tid, Ordering::Release);
    if let Some(slot0) = st.worker_tids.first() {
        slot0.store(tid, Ordering::Release);
    }

    let mut scratch = CoordinatorScratch::new();
    let mut candidates = Vec::with_capacity(MAX_BELL_TASKS);
    let mut unique_chunks = Vec::with_capacity(MAX_BELL_TASKS);
    let mut pinned_scratch = Vec::with_capacity(MAX_BELL_TASKS);
    let mut rr_cursor = 0usize;
    #[cfg(target_arch = "x86_64")]
    let spin_ticks = st.umwait_budget_us.saturating_mul(tsc_ticks_per_us());

    let n_total_threads = n_spawned + 1;
    if st.ready_count.fetch_add(1, Ordering::AcqRel) + 1 == n_total_threads as u32 {
        futex_wake_all(&st.ready_count);
    }
    let _exit_guard = SharedCoordinatorExitGuard { st };
    let mut local_sources: Vec<Arc<RegisteredSourceEntry>> = Vec::new();
    let mut local_gen = 0u64;

    loop {
        if st.stop.load(Ordering::Acquire) {
            local_sources.clear();
            st.work_epoch.0.fetch_add(1, Ordering::SeqCst);
            futex_wake_all(&st.work_epoch.0);
            break;
        }

        if let Some((entry, seq)) =
            find_ready_source_lockfree(st, &mut local_sources, &mut local_gen, &mut rr_cursor)
        {
            service_registered_source(
                st,
                &entry,
                seq,
                n_spawned,
                n_total_threads,
                &mut scratch,
                &mut candidates,
                &mut unique_chunks,
                &mut pinned_scratch,
            );
            continue;
        }

        #[cfg(target_arch = "x86_64")]
        {
            let spin_start = rdtsc();
            let mut found = None;
            while spin_ticks > 0 && rdtsc().wrapping_sub(spin_start) < spin_ticks {
                if st.stop.load(Ordering::Acquire) {
                    break;
                }
                if let Some(hit) = find_ready_source_lockfree(
                    st,
                    &mut local_sources,
                    &mut local_gen,
                    &mut rr_cursor,
                ) {
                    found = Some(hit);
                    break;
                }
                std::hint::spin_loop();
            }
            if let Some((entry, seq)) = found {
                st.umwait_wakes.fetch_add(1, Ordering::Relaxed);
                service_registered_source(
                    st,
                    &entry,
                    seq,
                    n_spawned,
                    n_total_threads,
                    &mut scratch,
                    &mut candidates,
                    &mut unique_chunks,
                    &mut pinned_scratch,
                );
                continue;
            }
            if st.stop.load(Ordering::Acquire) {
                continue;
            }
        }

        let seen_wake = st.wake_state.0.load(Ordering::SeqCst);
        st.coordinator_sleeping.0.store(1, Ordering::SeqCst);
        if st.stop.load(Ordering::Acquire) {
            st.coordinator_sleeping.0.store(0, Ordering::SeqCst);
            continue;
        }
        if let Some((entry, seq)) =
            find_ready_source_lockfree(st, &mut local_sources, &mut local_gen, &mut rr_cursor)
        {
            st.coordinator_sleeping.0.store(0, Ordering::SeqCst);
            service_registered_source(
                st,
                &entry,
                seq,
                n_spawned,
                n_total_threads,
                &mut scratch,
                &mut candidates,
                &mut unique_chunks,
                &mut pinned_scratch,
            );
            continue;
        }

        if st.wake_state.0.load(Ordering::Acquire) == seen_wake {
            st.futex_sleeps.fetch_add(1, Ordering::Relaxed);
            if st.active_window_refs.0.load(Ordering::Acquire) > 0 {
                futex_wait_timeout(&st.wake_state.0, seen_wake, ACTIVE_WINDOW_FUTEX_TIMEOUT_NS);
            } else {
                futex_wait(&st.wake_state.0, seen_wake);
            }
        }
        st.coordinator_sleeping.0.store(0, Ordering::SeqCst);
    }
}

pub struct SharedMoeBell {
    cores: Vec<usize>,
    state: Arc<SharedBellPoolState>,
    coordinator: Mutex<Option<JoinHandle<()>>>,
    workers: Mutex<Vec<JoinHandle<()>>>,
}

impl SharedMoeBell {
    pub fn from_topology(topo: &CpuTopology) -> Result<Arc<Self>, CpuError> {
        let allowed = allowed_cpu_set();
        if allowed.is_empty() {
            return Err(CpuError::InvalidDimensions(
                "allowed_cpu_set returned empty mask".into(),
            ));
        }
        let cores = select_worker_cores_from_allowed(&allowed);
        Self::with_cores(cores, MAX_UMWAIT_US, topo.umwait_max_time)
    }

    pub fn with_cores(
        cores: Vec<usize>,
        umwait_budget_us: u64,
        umwait_max_tsc: Option<u32>,
    ) -> Result<Arc<Self>, CpuError> {
        let worker_cores = select_strict_worker_cores(&cores)?;
        let n_workers = worker_cores.len();
        let mut worker_tids = Vec::with_capacity(n_workers);
        for _ in 0..n_workers {
            worker_tids.push(AtomicI32::new(0));
        }

        let state = Arc::new(SharedBellPoolState {
            sources: Mutex::new(Vec::new()),
            sources_gen: AtomicU64::new(0),
            coordinator_gen_ack: AtomicU64::new(0),
            gen_ack_futex: AtomicU32::new(0),
            next_source_id: AtomicU64::new(1),
            umwait_budget_us: umwait_budget_us.min(MAX_UMWAIT_US),
            umwait_max_tsc,
            work_epoch: CachePadded(AtomicU32::new(0)),
            wave_state: CachePadded(AtomicU32::new(WAVE_CLOSED)),
            wave_tasks_left: CachePadded(AtomicU32::new(0)),
            workers_sleeping: CachePadded(AtomicU32::new(0)),
            wave_waiter_sleeping: CachePadded(AtomicU32::new(0)),
            coordinator_sleeping: CachePadded(AtomicU32::new(0)),
            wake_state: CachePadded(AtomicU32::new(0)),
            active_window_refs: CachePadded(AtomicU32::new(0)),
            done_waiter_sleeping: CachePadded(AtomicU32::new(0)),
            next_task: CachePadded(AtomicUsize::new(0)),
            ready_count: AtomicU32::new(0),
            stop: AtomicBool::new(false),
            wave_aborted: AtomicBool::new(false),
            coordinator_exited: AtomicBool::new(false),
            panic_next_worker_task: AtomicBool::new(false),
            expert_sync: [const { ExpertSync::new() }; MAX_BELL_TASKS],
            q8_sync: [const { Q8Sync::new() }; MAX_BELL_TASKS],
            dispatches: AtomicU64::new(0),
            umwait_wakes: AtomicU64::new(0),
            futex_sleeps: AtomicU64::new(0),
            executed_cpu_tasks: AtomicU64::new(0),
            bypassed_gpu_tasks: AtomicU64::new(0),
            disk_fallbacks: AtomicU64::new(0),
            disk_fallback_ns: AtomicU64::new(0),
            timing_dispatches: AtomicU64::new(0),
            timing_tasks: AtomicU64::new(0),
            timing_bytes: AtomicU64::new(0),
            timing_busy_ns: AtomicU64::new(0),
            timing_acquire_ns: AtomicU64::new(0),
            timing_phase1_ns: AtomicU64::new(0),
            timing_pack_ns: AtomicU64::new(0),
            timing_phase2_ns: AtomicU64::new(0),
            coordinator_tid: AtomicI32::new(0),
            worker_tids,
            work: UnsafeCell::new(None),
        });

        let n_spawned = n_workers.saturating_sub(1);
        let mut workers = Vec::with_capacity(n_spawned);
        for (offset, &core_id) in worker_cores.iter().skip(1).enumerate() {
            let idx = offset + 1;
            let st = Arc::clone(&state);
            workers.push(thread::spawn(move || {
                let _ = pin_current_thread(&[core_id]);
                st.worker_tids[idx].store(current_tid(), Ordering::Release);
                if st.ready_count.fetch_add(1, Ordering::AcqRel) + 1 == n_workers as u32 {
                    futex_wake_all(&st.ready_count);
                }
                let mut seen = 0u32;
                loop {
                    let outcome = wait_until_ne_umwait_futex(
                        &st.work_epoch.0,
                        seen,
                        Some(&st.workers_sleeping.0),
                        st.umwait_budget_us,
                        st.umwait_max_tsc,
                    );
                    match outcome {
                        WaitOutcome::Umwait | WaitOutcome::Mwaitx => {
                            st.umwait_wakes.fetch_add(1, Ordering::Relaxed);
                        }
                        WaitOutcome::Futex => {
                            st.futex_sleeps.fetch_add(1, Ordering::Relaxed);
                        }
                        WaitOutcome::Immediate => {}
                    }
                    if st.stop.load(Ordering::Acquire) {
                        break;
                    }
                    seen = st.work_epoch.0.load(Ordering::Acquire);
                    let mut enrolled = false;
                    let mut cur = st.wave_state.0.load(Ordering::Acquire);
                    loop {
                        if (cur & WAVE_CLOSED) != 0 {
                            break;
                        }
                        match st.wave_state.0.compare_exchange_weak(
                            cur,
                            cur + 1,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        ) {
                            Ok(_) => {
                                enrolled = true;
                                break;
                            }
                            Err(next) => cur = next,
                        }
                    }
                    if enrolled {
                        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            let mut wave_guard = SharedWorkerWaveGuard {
                                st: &st,
                                finished_cleanly: false,
                            };
                            run_shared_bell_worker_fused(&st, false);
                            wave_guard.finished_cleanly = true;
                        }));
                    }
                }
            }));
        }

        let coord_core = worker_cores[0];
        let coord_st = Arc::clone(&state);
        let coordinator = thread::spawn(move || {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                run_shared_coordinator_loop(&coord_st, coord_core, n_spawned);
            }));
        });

        let expected_ready = n_workers as u32;
        loop {
            let ready = state.ready_count.load(Ordering::Acquire);
            if ready >= expected_ready {
                break;
            }
            futex_wait(&state.ready_count, ready);
        }

        Ok(Arc::new(Self {
            cores: worker_cores,
            state,
            coordinator: Mutex::new(Some(coordinator)),
            workers: Mutex::new(workers),
        }))
    }

    pub fn try_register_source(
        &self,
        source: Arc<dyn ExpertHostSource>,
        layout: BellSourceLayout,
    ) -> Result<BellSourceId, CpuError> {
        layout.validate()?;
        let (owned_region, region) = if let Some(reg) = layout.region {
            (None, reg)
        } else {
            let owned = OwnedBellRegion::allocate(layout.owned_payload_elems.max(1024))?;
            let mapped = owned.as_mapped();
            (Some(owned), mapped)
        };
        unsafe {
            region.ctrl_mut().reset();
        }
        let num_layers = layout.num_layers;
        let down_colmajor = layout.down_colmajor;
        let id = self.state.next_source_id.fetch_add(1, Ordering::Relaxed);
        let entry = Arc::new(RegisteredSourceEntry {
            id,
            source,
            layout,
            _owned_region: owned_region,
            region,
            down_colmajor: AtomicBool::new(down_colmajor),
            seen_seq: AtomicU32::new(0),
            active: AtomicBool::new(true),
            host_tasks: Mutex::new(None),
            service_gate: Mutex::new(()),
            layer_disk_fallbacks: (0..num_layers).map(|_| AtomicU64::new(0)).collect(),
            layer_disk_fallback_ns: (0..num_layers).map(|_| AtomicU64::new(0)).collect(),
            layer_cpu_tasks: (0..num_layers).map(|_| AtomicU64::new(0)).collect(),
        });
        {
            let mut guard = self.state.sources.lock().unwrap_or_else(|e| e.into_inner());
            guard.push(entry);
            self.state.sources_gen.fetch_add(1, Ordering::SeqCst);
        }
        self.wake_if_sleeping();
        Ok(id)
    }

    pub fn register_source(
        &self,
        source: Arc<dyn ExpertHostSource>,
        layout: BellSourceLayout,
    ) -> BellSourceId {
        self.try_register_source(source, layout)
            .expect("invalid BellSourceLayout passed to SharedMoeBell::register_source")
    }

    pub fn unregister_source(&self, id: BellSourceId) {
        let removed = {
            let mut guard = self.state.sources.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(pos) = guard.iter().position(|e| e.id == id) {
                let entry = guard.remove(pos);
                entry.active.store(false, Ordering::Release);
                let target_gen = self.state.sources_gen.fetch_add(1, Ordering::SeqCst) + 1;
                Some((entry, target_gen))
            } else {
                None
            }
        };
        self.wake_if_sleeping();
        if let Some((entry, target_gen)) = removed {
            while self.state.coordinator_gen_ack.load(Ordering::Acquire) < target_gen
                && !self.state.coordinator_exited.load(Ordering::Acquire)
            {
                let seen = self.state.gen_ack_futex.load(Ordering::Acquire);
                if self.state.coordinator_gen_ack.load(Ordering::Acquire) >= target_gen
                    || self.state.coordinator_exited.load(Ordering::Acquire)
                {
                    break;
                }
                self.wake_if_sleeping();
                futex_wait_timeout(&self.state.gen_ack_futex, seen, 50_000);
            }
            let _gate = entry.service_gate.lock().unwrap_or_else(|e| e.into_inner());
        }
    }

    pub fn active_source_count(&self) -> usize {
        self.state
            .sources
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len()
    }

    fn find_source(&self, id: BellSourceId) -> Result<Arc<RegisteredSourceEntry>, CpuError> {
        let guard = self.state.sources.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .iter()
            .find(|e| e.id == id && e.active.load(Ordering::Acquire))
            .cloned()
            .ok_or_else(|| {
                CpuError::InvalidDimensions(format!("BellSourceId {id} is not registered"))
            })
    }

    pub fn cores(&self) -> &[usize] {
        &self.cores
    }

    pub fn worker_tids(&self) -> Vec<i32> {
        self.state
            .worker_tids
            .iter()
            .map(|t| t.load(Ordering::Acquire))
            .collect()
    }

    pub fn coordinator_tid(&self) -> i32 {
        self.state.coordinator_tid.load(Ordering::Acquire)
    }

    pub fn is_coordinator_sleeping(&self) -> bool {
        self.state.coordinator_sleeping.0.load(Ordering::Acquire) > 0
    }

    pub fn wake_if_sleeping(&self) {
        self.state.wake_state.0.fetch_add(1, Ordering::SeqCst);
        if self.state.coordinator_sleeping.0.load(Ordering::SeqCst) > 0 {
            futex_wake_all(&self.state.wake_state.0);
        }
    }

    pub fn pre_wake(&self) {
        self.wake_if_sleeping();
        if self.state.workers_sleeping.0.load(Ordering::SeqCst) > 0 {
            futex_wake_all(&self.state.work_epoch.0);
        }
    }

    pub fn active_window_ref_count(&self) -> u32 {
        self.state.active_window_refs.0.load(Ordering::Acquire)
    }

    pub fn enter_active_window(&self) -> SharedBellActiveWindowGuard {
        let prev = self
            .state
            .active_window_refs
            .0
            .fetch_add(1, Ordering::SeqCst);
        if prev == 0 {
            self.wake_if_sleeping();
        }
        SharedBellActiveWindowGuard {
            state: Arc::clone(&self.state),
        }
    }

    pub fn inject_worker_panic_once(&self) {
        self.state
            .panic_next_worker_task
            .store(true, Ordering::SeqCst);
    }

    pub fn set_down_colmajor(&self, id: BellSourceId, enabled: bool) -> bool {
        if let Ok(entry) = self.find_source(id) {
            entry.down_colmajor.store(enabled, Ordering::Release);
            true
        } else {
            false
        }
    }

    pub fn is_down_colmajor(&self, id: BellSourceId) -> bool {
        self.find_source(id)
            .is_ok_and(|entry| entry.down_colmajor.load(Ordering::Acquire))
    }

    pub fn doorbell_seq(&self, id: BellSourceId) -> Option<u32> {
        let entry = self.find_source(id).ok()?;
        Some(unsafe { entry.region.ctrl() }.doorbell_seq())
    }

    pub fn done_seq(&self, id: BellSourceId) -> Option<u32> {
        let entry = self.find_source(id).ok()?;
        Some(unsafe { entry.region.ctrl() }.done_seq())
    }

    pub fn control_snapshot(&self, id: BellSourceId) -> Option<BellControlSnapshot> {
        let entry = self.find_source(id).ok()?;
        Some(unsafe { entry.region.ctrl() }.snapshot())
    }

    pub fn task_snapshot(&self, id: BellSourceId, task_idx: usize) -> Option<BellExpertTask> {
        let entry = self.find_source(id).ok()?;
        unsafe { entry.region.ctrl() }.task(task_idx)
    }

    pub fn task_status(&self, id: BellSourceId, task_idx: usize) -> Option<u32> {
        let entry = self.find_source(id).ok()?;
        unsafe { entry.region.ctrl() }.task_status(task_idx)
    }

    pub fn write_payload_f32(
        &self,
        id: BellSourceId,
        elem_offset: usize,
        src: &[f32],
    ) -> Result<(), CpuError> {
        let entry = self.find_source(id)?;
        let cap = entry.region.payload_elems();
        let end = elem_offset
            .checked_add(src.len())
            .ok_or_else(|| CpuError::InvalidDimensions("payload write offset overflow".into()))?;
        if end > cap {
            return Err(CpuError::InvalidDimensions(format!(
                "payload write end {end} exceeds capacity {cap}"
            )));
        }
        unsafe {
            let dst = (entry.region.payload_ptr as *mut f32).add(elem_offset);
            std::ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len());
        }
        Ok(())
    }

    pub fn read_payload_f32(
        &self,
        id: BellSourceId,
        elem_offset: usize,
        dst: &mut [f32],
    ) -> Result<(), CpuError> {
        let entry = self.find_source(id)?;
        let cap = entry.region.payload_elems();
        let end = elem_offset
            .checked_add(dst.len())
            .ok_or_else(|| CpuError::InvalidDimensions("payload read offset overflow".into()))?;
        if end > cap {
            return Err(CpuError::InvalidDimensions(format!(
                "payload read end {end} exceeds capacity {cap}"
            )));
        }
        unsafe {
            let src = (entry.region.payload_ptr as *const f32).add(elem_offset);
            std::ptr::copy_nonoverlapping(src, dst.as_mut_ptr(), dst.len());
        }
        Ok(())
    }

    pub fn ring(&self, id: BellSourceId, seq: u32) -> Result<(), CpuError> {
        let entry = self.find_source(id)?;
        let ctrl = unsafe { entry.region.ctrl() };
        ctrl.ring_doorbell(seq);
        self.wake_if_sleeping();
        Ok(())
    }

    fn caller_shares_worker_core(&self) -> bool {
        #[cfg(target_os = "linux")]
        {
            let cpu = unsafe { libc::sched_getcpu() };
            if cpu >= 0 {
                return self.cores.contains(&(cpu as usize));
            }
        }
        false
    }

    pub fn wait_done(&self, id: BellSourceId, target_seq: u32) -> Result<WaitOutcome, CpuError> {
        let entry = self.find_source(id)?;
        let ctrl = unsafe { entry.region.ctrl() };
        let mut last_outcome = WaitOutcome::Immediate;
        let budget_us = if self.caller_shares_worker_core() {
            0
        } else {
            self.state.umwait_budget_us
        };
        loop {
            let cur = ctrl.done_seq.load(Ordering::Acquire);
            if cur == target_seq {
                return Ok(last_outcome);
            }
            if !entry.active.load(Ordering::Acquire)
                || self.state.coordinator_exited.load(Ordering::Acquire)
            {
                ctrl.status.store(BELL_STATUS_ERROR, Ordering::Release);
                ctrl.done_seq.store(target_seq, Ordering::SeqCst);
                return Ok(last_outcome);
            }
            last_outcome = wait_until_ne_umwait_futex(
                &ctrl.done_seq,
                cur,
                Some(&self.state.done_waiter_sleeping.0),
                budget_us,
                self.state.umwait_max_tsc,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_host_async(
        &self,
        id: BellSourceId,
        layer: u32,
        latent_dim: u32,
        hidden_dim: u32,
        clamp: f32,
        tasks: Vec<BellExpertTask>,
        seq: u32,
    ) -> Result<(), CpuError> {
        let entry = self.find_source(id)?;
        unsafe {
            entry.region.ctrl_mut().set_header(
                layer,
                tasks.len().min(MAX_BELL_TASKS) as u32,
                latent_dim,
                hidden_dim,
                clamp,
            );
        }
        if let Ok(mut guard) = entry.host_tasks.lock() {
            *guard = Some(tasks);
        } else {
            return Err(CpuError::InvalidDimensions(
                "shared bell host_tasks mutex poisoned".into(),
            ));
        }
        self.ring(id, seq)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_async(
        &self,
        id: BellSourceId,
        layer: u32,
        latent_dim: u32,
        hidden_dim: u32,
        clamp: f32,
        tasks: &[BellExpertTask],
        seq: u32,
    ) -> Result<(), CpuError> {
        let entry = self.find_source(id)?;
        unsafe {
            let ctrl = entry.region.ctrl_mut();
            ctrl.set_header(layer, tasks.len() as u32, latent_dim, hidden_dim, clamp);
            ctrl.set_tasks(tasks)?;
        }
        self.ring(id, seq)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_and_wait(
        &self,
        id: BellSourceId,
        layer: u32,
        latent_dim: u32,
        hidden_dim: u32,
        clamp: f32,
        tasks: &[BellExpertTask],
        seq: u32,
    ) -> Result<BellDispatchSummary, CpuError> {
        self.dispatch_async(id, layer, latent_dim, hidden_dim, clamp, tasks, seq)?;
        self.wait_done(id, seq)?;
        let snap = self
            .control_snapshot(id)
            .ok_or_else(|| CpuError::InvalidDimensions("source unregistered during wait".into()))?;
        Ok(BellDispatchSummary {
            seq,
            executed_cpu: snap.executed_cpu_count,
            bypassed_gpu: snap.bypassed_gpu_count,
            disk_fallbacks: snap.disk_fallback_count,
            status: snap.status,
        })
    }

    pub fn client(self: &Arc<Self>, id: BellSourceId) -> SharedBellClient {
        SharedBellClient {
            bell: Arc::clone(self),
            source_id: id,
        }
    }

    pub fn stats(&self) -> BellStats {
        BellStats {
            dispatches: self.state.dispatches.load(Ordering::Relaxed),
            umwait_wakes: self.state.umwait_wakes.load(Ordering::Relaxed),
            futex_sleeps: self.state.futex_sleeps.load(Ordering::Relaxed),
            executed_cpu_tasks: self.state.executed_cpu_tasks.load(Ordering::Relaxed),
            bypassed_gpu_tasks: self.state.bypassed_gpu_tasks.load(Ordering::Relaxed),
            disk_fallbacks: self.state.disk_fallbacks.load(Ordering::Relaxed),
            disk_fallback_ns: self.state.disk_fallback_ns.load(Ordering::Relaxed),
        }
    }

    pub fn timing_stats(&self) -> BellTimingStats {
        BellTimingStats {
            dispatches: self.state.timing_dispatches.load(Ordering::Relaxed),
            executed_cpu_tasks: self.state.timing_tasks.load(Ordering::Relaxed),
            total_bytes_processed: self.state.timing_bytes.load(Ordering::Relaxed),
            total_busy_ns: self.state.timing_busy_ns.load(Ordering::Relaxed),
            acquire_ns: self.state.timing_acquire_ns.load(Ordering::Relaxed),
            phase1_ns: self.state.timing_phase1_ns.load(Ordering::Relaxed),
            pack_ns: self.state.timing_pack_ns.load(Ordering::Relaxed),
            phase2_ns: self.state.timing_phase2_ns.load(Ordering::Relaxed),
        }
    }

    pub fn reset_timing_stats(&self) {
        self.state.timing_dispatches.store(0, Ordering::Relaxed);
        self.state.timing_tasks.store(0, Ordering::Relaxed);
        self.state.timing_bytes.store(0, Ordering::Relaxed);
        self.state.timing_busy_ns.store(0, Ordering::Relaxed);
        self.state.timing_acquire_ns.store(0, Ordering::Relaxed);
        self.state.timing_phase1_ns.store(0, Ordering::Relaxed);
        self.state.timing_pack_ns.store(0, Ordering::Relaxed);
        self.state.timing_phase2_ns.store(0, Ordering::Relaxed);
    }

    pub fn layer_stats(&self, id: BellSourceId) -> Vec<crate::BellLayerStats> {
        let Ok(entry) = self.find_source(id) else {
            return Vec::new();
        };
        let n = entry.layer_cpu_tasks.len();
        let mut out = Vec::with_capacity(n);
        for l in 0..n {
            out.push(crate::BellLayerStats {
                disk_fallbacks: entry.layer_disk_fallbacks[l].load(Ordering::Relaxed),
                disk_fallback_ns: entry.layer_disk_fallback_ns[l].load(Ordering::Relaxed),
                cpu_tasks: entry.layer_cpu_tasks[l].load(Ordering::Relaxed),
            });
        }
        out
    }

    pub fn reset_layer_stats(&self, id: BellSourceId) {
        let Ok(entry) = self.find_source(id) else {
            return;
        };
        for l in 0..entry.layer_cpu_tasks.len() {
            entry.layer_disk_fallbacks[l].store(0, Ordering::Relaxed);
            entry.layer_disk_fallback_ns[l].store(0, Ordering::Relaxed);
            entry.layer_cpu_tasks[l].store(0, Ordering::Relaxed);
        }
    }
}

pub struct SharedBellActiveWindowGuard {
    state: Arc<SharedBellPoolState>,
}

impl Drop for SharedBellActiveWindowGuard {
    fn drop(&mut self) {
        let mut cur = self.state.active_window_refs.0.load(Ordering::Acquire);
        loop {
            if cur == 0 {
                break;
            }
            match self.state.active_window_refs.0.compare_exchange_weak(
                cur,
                cur - 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(next) => cur = next,
            }
        }
    }
}

#[derive(Clone)]
pub struct SharedBellClient {
    bell: Arc<SharedMoeBell>,
    source_id: BellSourceId,
}

impl SharedBellClient {
    pub fn source_id(&self) -> BellSourceId {
        self.source_id
    }

    pub fn shared_bell(&self) -> &Arc<SharedMoeBell> {
        &self.bell
    }

    pub fn cores(&self) -> &[usize] {
        self.bell.cores()
    }

    pub fn is_coordinator_sleeping(&self) -> bool {
        self.bell.is_coordinator_sleeping()
    }

    pub fn active_window_ref_count(&self) -> u32 {
        self.bell.active_window_ref_count()
    }

    pub fn set_down_colmajor(&self, enabled: bool) -> bool {
        self.bell.set_down_colmajor(self.source_id, enabled)
    }

    pub fn is_down_colmajor(&self) -> bool {
        self.bell.is_down_colmajor(self.source_id)
    }

    pub fn enter_active_window(&self) -> SharedBellActiveWindowGuard {
        self.bell.enter_active_window()
    }

    pub fn wake_if_sleeping(&self) {
        self.bell.wake_if_sleeping();
    }

    pub fn pre_wake(&self) {
        self.bell.pre_wake();
    }

    pub fn doorbell_seq(&self) -> u32 {
        self.bell.doorbell_seq(self.source_id).unwrap_or(0)
    }

    pub fn done_seq(&self) -> u32 {
        self.bell.done_seq(self.source_id).unwrap_or(0)
    }

    pub fn control_snapshot(&self) -> Option<BellControlSnapshot> {
        self.bell.control_snapshot(self.source_id)
    }

    pub fn task_snapshot(&self, task_idx: usize) -> Option<BellExpertTask> {
        self.bell.task_snapshot(self.source_id, task_idx)
    }

    pub fn task_status(&self, task_idx: usize) -> Option<u32> {
        self.bell.task_status(self.source_id, task_idx)
    }

    pub fn write_payload_f32(&self, elem_offset: usize, src: &[f32]) -> Result<(), CpuError> {
        self.bell
            .write_payload_f32(self.source_id, elem_offset, src)
    }

    pub fn read_payload_f32(&self, elem_offset: usize, dst: &mut [f32]) -> Result<(), CpuError> {
        self.bell.read_payload_f32(self.source_id, elem_offset, dst)
    }

    pub fn ring(&self, seq: u32) -> Result<(), CpuError> {
        self.bell.ring(self.source_id, seq)
    }

    pub fn wait_done(&self, target_seq: u32) -> Result<WaitOutcome, CpuError> {
        self.bell.wait_done(self.source_id, target_seq)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_host_async(
        &self,
        layer: u32,
        latent_dim: u32,
        hidden_dim: u32,
        clamp: f32,
        tasks: Vec<BellExpertTask>,
        seq: u32,
    ) -> Result<(), CpuError> {
        self.bell.dispatch_host_async(
            self.source_id,
            layer,
            latent_dim,
            hidden_dim,
            clamp,
            tasks,
            seq,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_async(
        &self,
        layer: u32,
        latent_dim: u32,
        hidden_dim: u32,
        clamp: f32,
        tasks: &[BellExpertTask],
        seq: u32,
    ) -> Result<(), CpuError> {
        self.bell.dispatch_async(
            self.source_id,
            layer,
            latent_dim,
            hidden_dim,
            clamp,
            tasks,
            seq,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_and_wait(
        &self,
        layer: u32,
        latent_dim: u32,
        hidden_dim: u32,
        clamp: f32,
        tasks: &[BellExpertTask],
        seq: u32,
    ) -> Result<BellDispatchSummary, CpuError> {
        self.bell.dispatch_and_wait(
            self.source_id,
            layer,
            latent_dim,
            hidden_dim,
            clamp,
            tasks,
            seq,
        )
    }

    pub fn stats(&self) -> BellStats {
        self.bell.stats()
    }

    pub fn timing_stats(&self) -> BellTimingStats {
        self.bell.timing_stats()
    }

    pub fn reset_timing_stats(&self) {
        self.bell.reset_timing_stats();
    }

    pub fn layer_stats(&self) -> Vec<crate::BellLayerStats> {
        self.bell.layer_stats(self.source_id)
    }

    pub fn reset_layer_stats(&self) {
        self.bell.reset_layer_stats(self.source_id);
    }
}

impl Drop for SharedMoeBell {
    fn drop(&mut self) {
        self.state.stop.store(true, Ordering::SeqCst);
        self.state.wake_state.0.fetch_add(1, Ordering::SeqCst);
        futex_wake_all(&self.state.wake_state.0);
        if let Some(coord) = self
            .coordinator
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            let _ = coord.join();
        }
        self.state.work_epoch.0.fetch_add(1, Ordering::SeqCst);
        futex_wake_all(&self.state.work_epoch.0);
        let mut workers = self.workers.lock().unwrap_or_else(|e| e.into_inner());
        for w in workers.drain(..) {
            let _ = w.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bell::BELL_STATUS_PENDING;
    use crate::kernels::mxfp4_moe_expert_f32;
    use caldera_hal::{HardwareCaps, ThreadAffinityGuard};

    fn make_mxfp4_matrix(rows: usize, cols: usize, seed: usize) -> Vec<u8> {
        let blocks_per_row = cols / MXFP4_BLOCK_ELEMS;
        let row_bytes = blocks_per_row * MXFP4_BLOCK_BYTES;
        let mut weights = vec![0u8; rows * row_bytes];
        for r in 0..rows {
            for b in 0..blocks_per_row {
                let base = r * row_bytes + b * MXFP4_BLOCK_BYTES;
                weights[base] = 123 + ((r * 3 + b + seed) % 7) as u8;
                for i in 0..16 {
                    let lo = ((r * 11 + b * 13 + i * 7 + seed) & 0x0f) as u8;
                    let hi = ((r * 5 + b * 17 + i * 3 + seed) & 0x0f) as u8;
                    weights[base + 1 + i] = lo | (hi << 4);
                }
            }
        }
        weights
    }

    struct MockChunkedHostSource {
        chunks: Vec<Option<Vec<u8>>>,
        active_pins: AtomicU32,
        max_observed_pins: AtomicU32,
        panic_on_chunk: Option<usize>,
    }

    impl MockChunkedHostSource {
        fn new(chunks: Vec<Option<Vec<u8>>>, panic_on_chunk: Option<usize>) -> Arc<Self> {
            Arc::new(Self {
                chunks,
                active_pins: AtomicU32::new(0),
                max_observed_pins: AtomicU32::new(0),
                panic_on_chunk,
            })
        }
    }

    impl ExpertHostSource for MockChunkedHostSource {
        fn with_chunk_bytes(&self, chunk_idx: usize, f: &mut dyn FnMut(&[u8])) -> bool {
            if self.panic_on_chunk == Some(chunk_idx) {
                panic!("injected MockChunkedHostSource panic on chunk {chunk_idx}");
            }
            let Some(Some(data)) = self.chunks.get(chunk_idx) else {
                return false;
            };
            struct PinGuard<'a>(&'a AtomicU32);
            impl Drop for PinGuard<'_> {
                fn drop(&mut self) {
                    self.0.fetch_sub(1, Ordering::AcqRel);
                }
            }
            let cur = self.active_pins.fetch_add(1, Ordering::AcqRel) + 1;
            let _guard = PinGuard(&self.active_pins);
            let mut prev_max = self.max_observed_pins.load(Ordering::Acquire);
            while cur > prev_max {
                match self.max_observed_pins.compare_exchange_weak(
                    prev_max,
                    cur,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => break,
                    Err(next) => prev_max = next,
                }
            }
            f(data.as_slice());
            true
        }
    }

    fn ref_expert_blob(
        blob: &[u8],
        x: &[f32],
        out: &mut [f32],
        lat: usize,
        hid: usize,
        clamp: f32,
    ) {
        let up_bytes = hid * (lat / MXFP4_BLOCK_ELEMS) * MXFP4_BLOCK_BYTES;
        let (up, down) = blob.split_at(up_bytes);
        mxfp4_moe_expert_f32(up, down, x, out, lat, hid, clamp).unwrap();
    }

    fn build_expert_blob(latent_dim: usize, hidden_dim: usize, seed: usize) -> Vec<u8> {
        let mut blob = make_mxfp4_matrix(hidden_dim, latent_dim, seed);
        blob.extend_from_slice(&make_mxfp4_matrix(latent_dim, hidden_dim, seed + 19));
        blob
    }

    #[test]
    fn shared_moe_bell_multi_source_pin_lease_fallback_and_unregister() {
        let caps = HardwareCaps::detect();
        let bell = SharedMoeBell::from_topology(&caps.cpu).unwrap();

        let lat_a = 64usize;
        let hid_a = 128usize;
        let blob_a0 = build_expert_blob(lat_a, hid_a, 10);
        let blob_a1 = build_expert_blob(lat_a, hid_a, 20);
        let blob_a2_disk = build_expert_blob(lat_a, hid_a, 30);
        let blob_bytes_a = blob_a0.len();

        let mut chunk0_a = Vec::with_capacity(blob_bytes_a * 2);
        chunk0_a.extend_from_slice(&blob_a0);
        chunk0_a.extend_from_slice(&blob_a1);
        let mock_a = MockChunkedHostSource::new(vec![Some(chunk0_a), None], None);
        let disk_blob_clone = blob_a2_disk.clone();
        let src_a: Arc<dyn ExpertHostSource> = Arc::new(FallbackExpertHostSource::new(
            mock_a.clone(),
            move |_layer, eid, dst| {
                assert_eq!(eid, 2);
                dst[..disk_blob_clone.len()].copy_from_slice(&disk_blob_clone);
                Ok(disk_blob_clone.len())
            },
        ));
        let layout_a =
            BellSourceLayout::new(1, 4, blob_bytes_a, blob_bytes_a * 2).with_payload_elems(4096);
        let id_a = bell.register_source(src_a, layout_a);

        let lat_b = 128usize;
        let hid_b = 256usize;
        let blob_b0 = build_expert_blob(lat_b, hid_b, 50);
        let blob_b1 = build_expert_blob(lat_b, hid_b, 60);
        let blob_bytes_b = blob_b0.len();
        let mock_b =
            MockChunkedHostSource::new(vec![Some(blob_b0.clone()), Some(blob_b1.clone())], None);
        let layout_b =
            BellSourceLayout::new(1, 2, blob_bytes_b, blob_bytes_b).with_payload_elems(8192);
        let id_b = bell.register_source(mock_b.clone(), layout_b);

        assert_eq!(bell.active_source_count(), 2);

        let x_a: Vec<f32> = (0..lat_a).map(|i| ((i as f32) - 16.0) * 0.05).collect();
        bell.write_payload_f32(id_a, 0, &x_a).unwrap();
        let tasks_a = [
            BellExpertTask {
                expert_id: 0,
                batch_count: 1,
                lat_offset_elems: 0,
                out_offset_elems: lat_a as u32,
                weight: 0.75,
                flags: 0,
                status: BELL_STATUS_PENDING,
                reserved: 0,
            },
            BellExpertTask {
                expert_id: 1,
                batch_count: 1,
                lat_offset_elems: 0,
                out_offset_elems: (2 * lat_a) as u32,
                weight: 0.5,
                flags: 0,
                status: BELL_STATUS_PENDING,
                reserved: 0,
            },
            BellExpertTask {
                expert_id: 2,
                batch_count: 1,
                lat_offset_elems: 0,
                out_offset_elems: (3 * lat_a) as u32,
                weight: 1.25,
                flags: 0,
                status: BELL_STATUS_PENDING,
                reserved: 0,
            },
        ];

        let x_b: Vec<f32> = (0..lat_b).map(|i| ((i as f32) - 32.0) * 0.03125).collect();
        bell.write_payload_f32(id_b, 0, &x_b).unwrap();
        let tasks_b = [
            BellExpertTask {
                expert_id: 0,
                batch_count: 1,
                lat_offset_elems: 0,
                out_offset_elems: lat_b as u32,
                weight: 1.0,
                flags: 0,
                status: BELL_STATUS_PENDING,
                reserved: 0,
            },
            BellExpertTask {
                expert_id: 1,
                batch_count: 1,
                lat_offset_elems: 0,
                out_offset_elems: (2 * lat_b) as u32,
                weight: 0.5,
                flags: 0,
                status: BELL_STATUS_PENDING,
                reserved: 0,
            },
        ];

        let _active = bell.enter_active_window();
        let sum_a = bell
            .dispatch_and_wait(id_a, 0, lat_a as u32, hid_a as u32, 16.0, &tasks_a, 1)
            .unwrap();
        assert_eq!(sum_a.status, 0);
        assert_eq!(sum_a.executed_cpu, 3);
        assert_eq!(sum_a.disk_fallbacks, 1);
        assert_eq!(mock_a.active_pins.load(Ordering::Acquire), 0);
        assert_eq!(mock_a.max_observed_pins.load(Ordering::Acquire), 1);

        let sum_b = bell
            .dispatch_and_wait(id_b, 0, lat_b as u32, hid_b as u32, 16.0, &tasks_b, 1)
            .unwrap();
        assert_eq!(sum_b.status, 0);
        assert_eq!(sum_b.executed_cpu, 2);
        assert_eq!(sum_b.disk_fallbacks, 0);
        assert_eq!(mock_b.active_pins.load(Ordering::Acquire), 0);
        assert_eq!(mock_b.max_observed_pins.load(Ordering::Acquire), 2);

        let mut got_a0 = vec![0.0f32; lat_a];
        let mut got_a2 = vec![0.0f32; lat_a];
        bell.read_payload_f32(id_a, lat_a, &mut got_a0).unwrap();
        bell.read_payload_f32(id_a, 3 * lat_a, &mut got_a2).unwrap();

        let mut ref_a0 = vec![0.0f32; lat_a];
        let mut ref_a2 = vec![0.0f32; lat_a];
        ref_expert_blob(&blob_a0, &x_a, &mut ref_a0, lat_a, hid_a, 16.0);
        ref_expert_blob(&blob_a2_disk, &x_a, &mut ref_a2, lat_a, hid_a, 16.0);
        for i in 0..lat_a {
            assert!((got_a0[i] - ref_a0[i] * 0.75).abs() < 1e-4);
            assert!((got_a2[i] - ref_a2[i] * 1.25).abs() < 1e-4);
        }

        let mut got_b1 = vec![0.0f32; lat_b];
        bell.read_payload_f32(id_b, 2 * lat_b, &mut got_b1).unwrap();
        let mut ref_b1 = vec![0.0f32; lat_b];
        ref_expert_blob(&blob_b1, &x_b, &mut ref_b1, lat_b, hid_b, 16.0);
        for i in 0..lat_b {
            assert!((got_b1[i] - ref_b1[i] * 0.5).abs() < 1e-4);
        }

        bell.unregister_source(id_a);
        assert_eq!(bell.active_source_count(), 1);
        assert!(bell.control_snapshot(id_a).is_none());

        let client_b = bell.client(id_b);
        let sum_b2 = client_b
            .dispatch_and_wait(0, lat_b as u32, hid_b as u32, 16.0, &tasks_b, 2)
            .unwrap();
        assert_eq!(sum_b2.status, 0);
        assert_eq!(sum_b2.executed_cpu, 2);
    }

    #[test]
    fn shared_moe_bell_strict_cpuset_affinity_and_worker_panic_recovery() {
        let initial_allowed = allowed_cpu_set();
        assert!(!initial_allowed.is_empty());
        let subset: Vec<usize> = initial_allowed.iter().copied().take(2).collect();

        let bell = {
            let _guard = ThreadAffinityGuard::pin(&subset);
            let restricted_allowed = allowed_cpu_set();
            assert_eq!(restricted_allowed, subset);

            let bogus_cores = vec![9999usize, subset[0], 8888usize];
            let b = SharedMoeBell::with_cores(bogus_cores, MAX_UMWAIT_US, None).unwrap();
            for &c in b.cores() {
                assert!(subset.contains(&c));
            }
            for tid in b.worker_tids() {
                assert!(tid > 0);
                let mut mask: libc::cpu_set_t = unsafe { std::mem::zeroed() };
                let rc = unsafe {
                    libc::CPU_ZERO(&mut mask);
                    libc::sched_getaffinity(tid, std::mem::size_of::<libc::cpu_set_t>(), &mut mask)
                };
                assert_eq!(rc, 0);
                for cpu_id in 0..(libc::CPU_SETSIZE as usize) {
                    if unsafe { libc::CPU_ISSET(cpu_id, &mask) } {
                        assert!(
                            subset.contains(&cpu_id),
                            "worker tid {tid} allowed disallowed cpu {cpu_id}"
                        );
                    }
                }
            }
            b
        };

        let full_bell = if initial_allowed.len() >= 2 {
            SharedMoeBell::with_cores(
                initial_allowed.iter().copied().take(3).collect(),
                MAX_UMWAIT_US,
                None,
            )
            .unwrap()
        } else {
            bell
        };

        let lat = 64usize;
        let hid = 128usize;
        let blob0 = build_expert_blob(lat, hid, 77);
        let blob_bytes = blob0.len();

        let src_ok = MockChunkedHostSource::new(
            vec![
                Some(blob0.clone()),
                Some(blob0.clone()),
                Some(blob0.clone()),
                Some(blob0.clone()),
            ],
            None,
        );
        let id_ok = full_bell.register_source(
            src_ok.clone(),
            BellSourceLayout::new(1, 4, blob_bytes, blob_bytes),
        );

        let src_panicking =
            MockChunkedHostSource::new(vec![Some(blob0.clone()), Some(blob0.clone())], Some(1));
        let id_bad = full_bell.register_source(
            src_panicking.clone(),
            BellSourceLayout::new(1, 2, blob_bytes, blob_bytes),
        );

        let x: Vec<f32> = (0..lat).map(|i| (i as f32) * 0.025).collect();
        full_bell.write_payload_f32(id_ok, 0, &x).unwrap();
        full_bell.write_payload_f32(id_bad, 0, &x).unwrap();

        let four_tasks: Vec<BellExpertTask> = (0..4u32)
            .map(|e| BellExpertTask {
                expert_id: e,
                batch_count: 1,
                lat_offset_elems: 0,
                out_offset_elems: ((1 + e as usize) * lat) as u32,
                weight: 1.0,
                flags: 0,
                status: BELL_STATUS_PENDING,
                reserved: 0,
            })
            .collect();

        if full_bell.cores().len() >= 2 {
            full_bell.inject_worker_panic_once();
            let panic_sum = full_bell
                .dispatch_and_wait(id_ok, 0, lat as u32, hid as u32, 16.0, &four_tasks, 1)
                .unwrap();
            assert_eq!(panic_sum.status, BELL_STATUS_ERROR);
            assert_eq!(src_ok.active_pins.load(Ordering::Acquire), 0);
        }

        let bad_tasks = [
            BellExpertTask {
                expert_id: 0,
                batch_count: 1,
                lat_offset_elems: 0,
                out_offset_elems: lat as u32,
                weight: 1.0,
                flags: 0,
                status: BELL_STATUS_PENDING,
                reserved: 0,
            },
            BellExpertTask {
                expert_id: 1,
                batch_count: 1,
                lat_offset_elems: 0,
                out_offset_elems: (2 * lat) as u32,
                weight: 1.0,
                flags: 0,
                status: BELL_STATUS_PENDING,
                reserved: 0,
            },
        ];
        let coord_panic_sum = full_bell
            .dispatch_and_wait(id_bad, 0, lat as u32, hid as u32, 16.0, &bad_tasks, 1)
            .unwrap();
        assert_eq!(coord_panic_sum.status, BELL_STATUS_ERROR);
        assert_eq!(src_panicking.active_pins.load(Ordering::Acquire), 0);

        let recovered_sum = full_bell
            .dispatch_and_wait(id_ok, 0, lat as u32, hid as u32, 16.0, &four_tasks, 2)
            .unwrap();
        assert_eq!(recovered_sum.status, 0);
        assert_eq!(recovered_sum.executed_cpu, 4);
        assert_eq!(src_ok.active_pins.load(Ordering::Acquire), 0);

        let mut got_after = vec![0.0f32; lat];
        full_bell
            .read_payload_f32(id_ok, lat, &mut got_after)
            .unwrap();
        let mut ref_after = vec![0.0f32; lat];
        ref_expert_blob(&blob0, &x, &mut ref_after, lat, hid, 16.0);
        for i in 0..lat {
            assert!((got_after[i] - ref_after[i]).abs() < 1e-4);
        }
    }

    fn pack_k4_scales_test(sc: [u8; 8], m: [u8; 8]) -> [u8; 12] {
        let mut out = [0u8; 12];
        for j in 0..4 {
            out[j] = (sc[j] & 63) | ((sc[j + 4] & 0x30) << 2);
            out[j + 4] = (m[j] & 63) | ((m[j + 4] & 0x30) << 2);
            out[j + 8] = (sc[j + 4] & 0x0f) | ((m[j + 4] & 0x0f) << 4);
        }
        out
    }

    fn make_quant_matrix(
        fmt: crate::CpuExpertFormat,
        rows: usize,
        cols: usize,
        seed: usize,
    ) -> Vec<u8> {
        use crate::kernels::{
            Q4_K_BLOCK_BYTES, Q4_K_BLOCK_ELEMS, Q5_K_BLOCK_BYTES, Q5_K_BLOCK_ELEMS,
            Q6_K_BLOCK_BYTES, Q6_K_BLOCK_ELEMS, Q8_0_BLOCK_BYTES, Q8_0_BLOCK_ELEMS, f32_to_bf16,
            f32_to_f16,
        };
        match fmt {
            crate::CpuExpertFormat::MxFp4 => {
                let nb = cols / MXFP4_BLOCK_ELEMS;
                let rb = nb * MXFP4_BLOCK_BYTES;
                let mut w = vec![0u8; rows * rb];
                for r in 0..rows {
                    for b in 0..nb {
                        let base = r * rb + b * MXFP4_BLOCK_BYTES;
                        w[base] = 119 + ((r * 3 + b + seed) % 6) as u8;
                        for i in 0..16 {
                            let lo = ((r * 11 + b * 13 + i * 7 + seed) & 0x0f) as u8;
                            let hi = ((r * 5 + b * 17 + i * 3 + seed) & 0x0f) as u8;
                            w[base + 1 + i] = lo | (hi << 4);
                        }
                    }
                }
                w
            }
            crate::CpuExpertFormat::Q8_0 => {
                let nb = cols / Q8_0_BLOCK_ELEMS;
                let rb = nb * Q8_0_BLOCK_BYTES;
                let mut w = vec![0u8; rows * rb];
                for r in 0..rows {
                    for b in 0..nb {
                        let base = r * rb + b * Q8_0_BLOCK_BYTES;
                        let sc = 0.008 * (1.0 + ((r + b + seed) % 7) as f32 * 0.2);
                        let d = f32_to_f16(sc).to_le_bytes();
                        w[base] = d[0];
                        w[base + 1] = d[1];
                        for i in 0..Q8_0_BLOCK_ELEMS {
                            let v = (((r * 19 + b * 29 + i * 13 + seed) % 121) as i32) - 60;
                            w[base + 2 + i] = (v as i8) as u8;
                        }
                    }
                }
                w
            }
            crate::CpuExpertFormat::Q4K => {
                let nb = cols / Q4_K_BLOCK_ELEMS;
                let rb = nb * Q4_K_BLOCK_BYTES;
                let mut w = vec![0u8; rows * rb];
                for r in 0..rows {
                    for b in 0..nb {
                        let base = r * rb + b * Q4_K_BLOCK_BYTES;
                        let d =
                            f32_to_f16(0.004 + ((r + b + seed) % 5) as f32 * 0.001).to_le_bytes();
                        let dm = f32_to_f16(0.003 + ((r * 2 + b + seed) % 4) as f32 * 0.001)
                            .to_le_bytes();
                        w[base] = d[0];
                        w[base + 1] = d[1];
                        w[base + 2] = dm[0];
                        w[base + 3] = dm[1];
                        let mut sc = [0u8; 8];
                        let mut m = [0u8; 8];
                        for j in 0..8 {
                            sc[j] = ((r * 7 + b * 11 + j * 13 + seed) % 31 + 1) as u8;
                            m[j] = ((r * 5 + b * 3 + j * 17 + seed) % 31) as u8;
                        }
                        w[base + 4..base + 16].copy_from_slice(&pack_k4_scales_test(sc, m));
                        for i in 0..128 {
                            let lo = ((r * 13 + b * 17 + i * 7 + seed) & 0x0f) as u8;
                            let hi = ((r * 9 + b * 23 + i * 5 + seed) & 0x0f) as u8;
                            w[base + 16 + i] = lo | (hi << 4);
                        }
                    }
                }
                w
            }
            crate::CpuExpertFormat::Q5K => {
                let nb = cols / Q5_K_BLOCK_ELEMS;
                let rb = nb * Q5_K_BLOCK_BYTES;
                let mut w = vec![0u8; rows * rb];
                for r in 0..rows {
                    for b in 0..nb {
                        let base = r * rb + b * Q5_K_BLOCK_BYTES;
                        let d =
                            f32_to_f16(0.003 + ((r + b + seed) % 5) as f32 * 0.001).to_le_bytes();
                        let dm = f32_to_f16(0.002 + ((r * 2 + b + seed) % 4) as f32 * 0.001)
                            .to_le_bytes();
                        w[base] = d[0];
                        w[base + 1] = d[1];
                        w[base + 2] = dm[0];
                        w[base + 3] = dm[1];
                        let mut sc = [0u8; 8];
                        let mut m = [0u8; 8];
                        for j in 0..8 {
                            sc[j] = ((r * 9 + b * 7 + j * 13 + seed) % 29 + 1) as u8;
                            m[j] = ((r * 5 + b * 11 + j * 19 + seed) % 29) as u8;
                        }
                        w[base + 4..base + 16].copy_from_slice(&pack_k4_scales_test(sc, m));
                        for i in 0..32 {
                            w[base + 16 + i] = ((r * 17 + b * 31 + i * 29 + seed) & 0xff) as u8;
                        }
                        for i in 0..128 {
                            let lo = ((r * 13 + b * 17 + i * 9 + seed) & 0x0f) as u8;
                            let hi = ((r * 7 + b * 29 + i * 5 + seed) & 0x0f) as u8;
                            w[base + 48 + i] = lo | (hi << 4);
                        }
                    }
                }
                w
            }
            crate::CpuExpertFormat::Q6K => {
                let nb = cols / Q6_K_BLOCK_ELEMS;
                let rb = nb * Q6_K_BLOCK_BYTES;
                let mut w = vec![0u8; rows * rb];
                for r in 0..rows {
                    for b in 0..nb {
                        let base = r * rb + b * Q6_K_BLOCK_BYTES;
                        for i in 0..128 {
                            let lo = ((r * 11 + b * 7 + i * 5 + seed) & 0x0f) as u8;
                            let hi = ((r * 3 + b * 13 + i * 17 + seed) & 0x0f) as u8;
                            w[base + i] = lo | (hi << 4);
                        }
                        for i in 0..64 {
                            w[base + 128 + i] = ((r * 23 + b * 19 + i * 31 + seed) & 0xff) as u8;
                        }
                        for i in 0..16 {
                            let sv = (((r * 7 + b * 11 + i * 13 + seed) % 41) as i32) - 20;
                            w[base + 192 + i] = (sv as i8) as u8;
                        }
                        let d =
                            f32_to_f16(0.004 + ((r + b + seed) % 6) as f32 * 0.001).to_le_bytes();
                        w[base + 208] = d[0];
                        w[base + 209] = d[1];
                    }
                }
                w
            }
            crate::CpuExpertFormat::Bf16 => {
                let mut w = vec![0u8; rows * cols * 2];
                for r in 0..rows {
                    for c in 0..cols {
                        let v = (((r * 7 + c * 11 + seed) % 41) as f32 - 20.0) * 0.015625;
                        let b = f32_to_bf16(v).to_le_bytes();
                        let idx = (r * cols + c) * 2;
                        w[idx] = b[0];
                        w[idx + 1] = b[1];
                    }
                }
                w
            }
            crate::CpuExpertFormat::F16 => {
                let mut w = vec![0u8; rows * cols * 2];
                for r in 0..rows {
                    for c in 0..cols {
                        let v = (((r * 5 + c * 13 + seed) % 37) as f32 - 18.0) * 0.015625;
                        let b = f32_to_f16(v).to_le_bytes();
                        let idx = (r * cols + c) * 2;
                        w[idx] = b[0];
                        w[idx + 1] = b[1];
                    }
                }
                w
            }
        }
    }

    fn dequant_row_f64(fmt: crate::CpuExpertFormat, row: &[u8], cols: usize) -> Vec<f64> {
        use crate::kernels::{
            bf16_to_f32, dequant_q4_k_row, dequant_q5_k_row, dequant_q6_k_row, dequant_q8_0_row,
            e8m0_to_f32, f16_to_f32,
        };
        let mut f32_buf = vec![0.0f32; cols];
        match fmt {
            crate::CpuExpertFormat::MxFp4 => {
                const E2M1: [f32; 16] = [
                    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0,
                    -4.0, -6.0,
                ];
                let nb = cols / MXFP4_BLOCK_ELEMS;
                for b in 0..nb {
                    let base = b * MXFP4_BLOCK_BYTES;
                    let sc = e8m0_to_f32(row[base]);
                    for i in 0..16 {
                        let byte = row[base + 1 + i];
                        f32_buf[b * 32 + i] = E2M1[(byte & 0x0f) as usize] * sc;
                        f32_buf[b * 32 + 16 + i] = E2M1[(byte >> 4) as usize] * sc;
                    }
                }
            }
            crate::CpuExpertFormat::Q8_0 => dequant_q8_0_row(row, &mut f32_buf).unwrap(),
            crate::CpuExpertFormat::Q4K => dequant_q4_k_row(row, &mut f32_buf).unwrap(),
            crate::CpuExpertFormat::Q5K => dequant_q5_k_row(row, &mut f32_buf).unwrap(),
            crate::CpuExpertFormat::Q6K => dequant_q6_k_row(row, &mut f32_buf).unwrap(),
            crate::CpuExpertFormat::Bf16 => {
                for i in 0..cols {
                    f32_buf[i] = bf16_to_f32(u16::from_le_bytes([row[i * 2], row[i * 2 + 1]]));
                }
            }
            crate::CpuExpertFormat::F16 => {
                for i in 0..cols {
                    f32_buf[i] = f16_to_f32(u16::from_le_bytes([row[i * 2], row[i * 2 + 1]]));
                }
            }
        }
        f32_buf.into_iter().map(f64::from).collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn swiglu_ref_f64(
        gate_up_fmt: crate::CpuExpertFormat,
        down_fmt: crate::CpuExpertFormat,
        gate: &[u8],
        up: &[u8],
        down: &[u8],
        x: &[f32],
        in_dim: usize,
        hidden_dim: usize,
        weight: f32,
    ) -> Vec<f32> {
        let up_rb = gate_up_fmt.checked_row_bytes(in_dim).unwrap();
        let down_rb = down_fmt.checked_row_bytes(hidden_dim).unwrap();
        let x64: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
        let mut h = vec![0.0f64; hidden_dim];
        for (r, h_slot) in h.iter_mut().enumerate() {
            let gw = dequant_row_f64(gate_up_fmt, &gate[r * up_rb..(r + 1) * up_rb], in_dim);
            let uw = dequant_row_f64(gate_up_fmt, &up[r * up_rb..(r + 1) * up_rb], in_dim);
            let g: f64 = gw.iter().zip(x64.iter()).map(|(a, b)| a * b).sum();
            let u: f64 = uw.iter().zip(x64.iter()).map(|(a, b)| a * b).sum();
            *h_slot = (g / (1.0 + (-g).exp())) * u;
        }
        let mut out = vec![0.0f32; in_dim];
        for (c, o_slot) in out.iter_mut().enumerate() {
            let dw = dequant_row_f64(down_fmt, &down[c * down_rb..(c + 1) * down_rb], hidden_dim);
            let s: f64 = dw.iter().zip(h.iter()).map(|(a, b)| a * b).sum();
            *o_slot = (s * f64::from(weight)) as f32;
        }
        out
    }

    fn assert_parity(got: &[f32], expected: &[f32], label: &str) {
        assert_eq!(got.len(), expected.len());
        let mut max_abs = 0.0f64;
        let mut max_ref = 0.0f64;
        let mut dot = 0.0f64;
        let mut ng = 0.0f64;
        let mut ne = 0.0f64;
        for (&g, &e) in got.iter().zip(expected.iter()) {
            assert!(g.is_finite(), "{label}: non-finite output {g}");
            let ef = f64::from(e);
            let gf = f64::from(g);
            let d = (gf - ef).abs();
            if d > max_abs {
                max_abs = d;
            }
            if ef.abs() > max_ref {
                max_ref = ef.abs();
            }
            dot += gf * ef;
            ng += gf * gf;
            ne += ef * ef;
        }
        let cos = dot / (ng.sqrt() * ne.sqrt()).max(1e-30);
        let abs_tol = 1e-3_f64.max(1e-5 * max_ref);
        assert!(
            max_abs <= abs_tol && cos > 0.99999,
            "{label}: parity failed max_abs={max_abs:.6e} abs_tol={abs_tol:.6e} cos={cos:.8}"
        );
    }

    #[test]
    fn shared_moe_bell_swiglu_all_seven_formats_decode_and_batch_parity() {
        let allowed = allowed_cpu_set();
        assert!(!allowed.is_empty());
        let caps = HardwareCaps::detect();
        let bell = SharedMoeBell::from_topology(&caps.cpu).unwrap();
        for &c in bell.cores() {
            assert!(
                allowed.contains(&c),
                "worker core {c} outside allowed_cpu_set {allowed:?}"
            );
        }

        let in_dim = 256usize;
        let hidden_dim = 256usize;
        let batch = 5usize;
        let xs: Vec<f32> = (0..(batch * in_dim))
            .map(|i| (((i * 19 + 7) % 29) as f32 - 14.0) * 0.03125)
            .collect();

        let _active = bell.enter_active_window();

        for (fmt_idx, fmt) in crate::CpuExpertFormat::ALL.into_iter().enumerate() {
            let gate0 = make_quant_matrix(fmt, hidden_dim, in_dim, 10 + fmt_idx * 7);
            let up0 = make_quant_matrix(fmt, hidden_dim, in_dim, 20 + fmt_idx * 7);
            let down0 = make_quant_matrix(fmt, in_dim, hidden_dim, 30 + fmt_idx * 7);
            let mut blob0 = Vec::with_capacity(gate0.len() + up0.len() + down0.len());
            blob0.extend_from_slice(&gate0);
            blob0.extend_from_slice(&up0);
            blob0.extend_from_slice(&down0);
            assert_eq!(
                Some(blob0.len()),
                fmt.checked_swiglu_blob_bytes(in_dim, hidden_dim)
            );

            let gate1 = make_quant_matrix(fmt, hidden_dim, in_dim, 40 + fmt_idx * 7);
            let up1 = make_quant_matrix(fmt, hidden_dim, in_dim, 50 + fmt_idx * 7);
            let down1 = make_quant_matrix(fmt, in_dim, hidden_dim, 60 + fmt_idx * 7);
            let mut blob1 = Vec::with_capacity(gate1.len() + up1.len() + down1.len());
            blob1.extend_from_slice(&gate1);
            blob1.extend_from_slice(&up1);
            blob1.extend_from_slice(&down1);

            let blob_bytes = blob0.len();
            let mock = MockChunkedHostSource::new(vec![Some(blob0.clone()), None], None);
            let fallback_blob = blob1.clone();
            let src: Arc<dyn ExpertHostSource> = Arc::new(FallbackExpertHostSource::new(
                mock.clone(),
                move |_layer, eid, dst| {
                    assert_eq!(eid, 1);
                    dst[..fallback_blob.len()].copy_from_slice(&fallback_blob);
                    Ok(fallback_blob.len())
                },
            ));
            let layout = BellSourceLayout::new(1, 2, blob_bytes, blob_bytes)
                .with_expert_kind(BellExpertKind::swiglu(fmt))
                .with_payload_elems(32_768);
            let sid = bell.register_source(src, layout);

            bell.write_payload_f32(sid, 0, &xs).unwrap();

            let out0_off = batch * in_dim;
            let out1_off = out0_off + in_dim;
            let decode_tasks = [
                BellExpertTask {
                    expert_id: 0,
                    batch_count: 1,
                    lat_offset_elems: 0,
                    out_offset_elems: out0_off as u32,
                    weight: 0.75,
                    flags: 0,
                    status: BELL_STATUS_PENDING,
                    reserved: 0,
                },
                BellExpertTask {
                    expert_id: 1,
                    batch_count: 1,
                    lat_offset_elems: 0,
                    out_offset_elems: out1_off as u32,
                    weight: 1.25,
                    flags: 0,
                    status: BELL_STATUS_PENDING,
                    reserved: 0,
                },
            ];
            let sum_dec = bell
                .dispatch_and_wait(
                    sid,
                    0,
                    in_dim as u32,
                    hidden_dim as u32,
                    0.0,
                    &decode_tasks,
                    1,
                )
                .unwrap();
            assert_eq!(sum_dec.status, 0, "{fmt:?} decode failed");
            assert_eq!(sum_dec.executed_cpu, 2);
            assert_eq!(sum_dec.disk_fallbacks, 1);
            assert_eq!(mock.active_pins.load(Ordering::Acquire), 0);

            let mut got0 = vec![0.0f32; in_dim];
            let mut got1 = vec![0.0f32; in_dim];
            bell.read_payload_f32(sid, out0_off, &mut got0).unwrap();
            bell.read_payload_f32(sid, out1_off, &mut got1).unwrap();
            let exp0 = swiglu_ref_f64(
                fmt,
                fmt,
                &gate0,
                &up0,
                &down0,
                &xs[..in_dim],
                in_dim,
                hidden_dim,
                0.75,
            );
            let exp1 = swiglu_ref_f64(
                fmt,
                fmt,
                &gate1,
                &up1,
                &down1,
                &xs[..in_dim],
                in_dim,
                hidden_dim,
                1.25,
            );
            assert_parity(&got0, &exp0, &format!("{fmt:?} decode e0"));
            assert_parity(&got1, &exp1, &format!("{fmt:?} decode e1 fallback"));

            let mut direct_out = vec![0.0f32; in_dim];
            crate::swiglu_moe_expert_f32(
                fmt,
                fmt,
                &gate0,
                &up0,
                &down0,
                &xs[..in_dim],
                &mut direct_out,
                in_dim,
                hidden_dim,
            )
            .unwrap();
            let exp_direct = swiglu_ref_f64(
                fmt,
                fmt,
                &gate0,
                &up0,
                &down0,
                &xs[..in_dim],
                in_dim,
                hidden_dim,
                1.0,
            );
            assert_parity(&direct_out, &exp_direct, &format!("{fmt:?} direct"));

            let batch_out0_off = out1_off + in_dim;
            let batch_out1_off = batch_out0_off + batch * in_dim;
            let batch_tasks = [
                BellExpertTask {
                    expert_id: 0,
                    batch_count: batch as u32,
                    lat_offset_elems: 0,
                    out_offset_elems: batch_out0_off as u32,
                    weight: 0.625,
                    flags: BELL_FLAG_ALLOW_MULTI_BATCH,
                    status: BELL_STATUS_PENDING,
                    reserved: 0,
                },
                BellExpertTask {
                    expert_id: 1,
                    batch_count: 3,
                    lat_offset_elems: in_dim as u32,
                    out_offset_elems: batch_out1_off as u32,
                    weight: 0.875,
                    flags: BELL_FLAG_ALLOW_MULTI_BATCH,
                    status: BELL_STATUS_PENDING,
                    reserved: 0,
                },
            ];
            let sum_bat = bell
                .dispatch_and_wait(
                    sid,
                    0,
                    in_dim as u32,
                    hidden_dim as u32,
                    0.0,
                    &batch_tasks,
                    2,
                )
                .unwrap();
            assert_eq!(sum_bat.status, 0, "{fmt:?} batch failed");
            assert_eq!(sum_bat.executed_cpu, 2);

            let mut got_b0 = vec![0.0f32; batch * in_dim];
            let mut got_b1 = vec![0.0f32; 3 * in_dim];
            bell.read_payload_f32(sid, batch_out0_off, &mut got_b0)
                .unwrap();
            bell.read_payload_f32(sid, batch_out1_off, &mut got_b1)
                .unwrap();
            for t in 0..batch {
                let exp_t = swiglu_ref_f64(
                    fmt,
                    fmt,
                    &gate0,
                    &up0,
                    &down0,
                    &xs[t * in_dim..(t + 1) * in_dim],
                    in_dim,
                    hidden_dim,
                    0.625,
                );
                assert_parity(
                    &got_b0[t * in_dim..(t + 1) * in_dim],
                    &exp_t,
                    &format!("{fmt:?} batch5 tok{t}"),
                );
            }
            for t in 0..3 {
                let exp_t = swiglu_ref_f64(
                    fmt,
                    fmt,
                    &gate1,
                    &up1,
                    &down1,
                    &xs[(t + 1) * in_dim..(t + 2) * in_dim],
                    in_dim,
                    hidden_dim,
                    0.875,
                );
                assert_parity(
                    &got_b1[t * in_dim..(t + 1) * in_dim],
                    &exp_t,
                    &format!("{fmt:?} batch3 tok{t}"),
                );
            }

            bell.unregister_source(sid);
        }
    }

    #[test]
    fn shared_moe_bell_swiglu_mixed_format_aligned_offsets_and_odd_dims() {
        let caps = HardwareCaps::detect();
        let bell = SharedMoeBell::from_topology(&caps.cpu).unwrap();

        let in_dim = 256usize;
        let hidden_dim = 512usize;
        let gate_q4 = make_quant_matrix(crate::CpuExpertFormat::Q4K, hidden_dim, in_dim, 101);
        let up_q4 = make_quant_matrix(crate::CpuExpertFormat::Q4K, hidden_dim, in_dim, 102);
        let down_q6 = make_quant_matrix(crate::CpuExpertFormat::Q6K, in_dim, hidden_dim, 103);

        let up_offset = (gate_q4.len() + 63) & !63;
        let down_offset = (up_offset + up_q4.len() + 63) & !63;
        let total_blob = down_offset + down_q6.len();
        let mut blob = vec![0u8; total_blob];
        blob[..gate_q4.len()].copy_from_slice(&gate_q4);
        blob[up_offset..up_offset + up_q4.len()].copy_from_slice(&up_q4);
        blob[down_offset..down_offset + down_q6.len()].copy_from_slice(&down_q6);

        let mock_mixed = MockChunkedHostSource::new(vec![Some(blob)], None);
        let layout_mixed = BellSourceLayout::new(1, 1, total_blob, total_blob)
            .with_expert_kind(BellExpertKind::swiglu_with_offsets(
                crate::CpuExpertFormat::Q4K,
                crate::CpuExpertFormat::Q6K,
                up_offset,
                down_offset,
            ))
            .with_payload_elems(4096);
        let sid_mixed = bell.register_source(mock_mixed, layout_mixed);

        let x: Vec<f32> = (0..in_dim)
            .map(|i| (((i * 11 + 3) % 23) as f32 - 11.0) * 0.05)
            .collect();
        bell.write_payload_f32(sid_mixed, 0, &x).unwrap();
        let task = [BellExpertTask {
            expert_id: 0,
            batch_count: 1,
            lat_offset_elems: 0,
            out_offset_elems: in_dim as u32,
            weight: 0.9,
            flags: 0,
            status: BELL_STATUS_PENDING,
            reserved: 0,
        }];
        let sum = bell
            .dispatch_and_wait(
                sid_mixed,
                0,
                in_dim as u32,
                hidden_dim as u32,
                0.0,
                &task,
                1,
            )
            .unwrap();
        assert_eq!(sum.status, 0);
        let mut got = vec![0.0f32; in_dim];
        bell.read_payload_f32(sid_mixed, in_dim, &mut got).unwrap();
        let exp = swiglu_ref_f64(
            crate::CpuExpertFormat::Q4K,
            crate::CpuExpertFormat::Q6K,
            &gate_q4,
            &up_q4,
            &down_q6,
            &x,
            in_dim,
            hidden_dim,
            0.9,
        );
        assert_parity(&got, &exp, "mixed Q4K+Q6K padded offsets");
        bell.unregister_source(sid_mixed);

        for fmt in [crate::CpuExpertFormat::Bf16, crate::CpuExpertFormat::F16] {
            let odd_in = 37usize;
            let odd_hid = 53usize;
            let g = make_quant_matrix(fmt, odd_hid, odd_in, 201);
            let u = make_quant_matrix(fmt, odd_hid, odd_in, 202);
            let d = make_quant_matrix(fmt, odd_in, odd_hid, 203);
            let mut ob = Vec::with_capacity(g.len() + u.len() + d.len());
            ob.extend_from_slice(&g);
            ob.extend_from_slice(&u);
            ob.extend_from_slice(&d);
            let mock_odd = MockChunkedHostSource::new(vec![Some(ob.clone())], None);
            let layout_odd = BellSourceLayout::new(1, 1, ob.len(), ob.len())
                .with_expert_kind(BellExpertKind::swiglu(fmt))
                .with_payload_elems(2048);
            let sid_odd = bell.register_source(mock_odd, layout_odd);
            let x_odd: Vec<f32> = (0..(2 * odd_in))
                .map(|i| (((i * 7 + 1) % 19) as f32 - 9.0) * 0.04)
                .collect();
            bell.write_payload_f32(sid_odd, 0, &x_odd).unwrap();
            let t_odd = [BellExpertTask {
                expert_id: 0,
                batch_count: 2,
                lat_offset_elems: 0,
                out_offset_elems: (2 * odd_in) as u32,
                weight: 1.0,
                flags: BELL_FLAG_ALLOW_MULTI_BATCH,
                status: BELL_STATUS_PENDING,
                reserved: 0,
            }];
            let sum_odd = bell
                .dispatch_and_wait(sid_odd, 0, odd_in as u32, odd_hid as u32, 0.0, &t_odd, 1)
                .unwrap();
            assert_eq!(sum_odd.status, 0);
            let mut got_odd = vec![0.0f32; 2 * odd_in];
            bell.read_payload_f32(sid_odd, 2 * odd_in, &mut got_odd)
                .unwrap();
            for ti in 0..2 {
                let exp_t = swiglu_ref_f64(
                    fmt,
                    fmt,
                    &g,
                    &u,
                    &d,
                    &x_odd[ti * odd_in..(ti + 1) * odd_in],
                    odd_in,
                    odd_hid,
                    1.0,
                );
                assert_parity(
                    &got_odd[ti * odd_in..(ti + 1) * odd_in],
                    &exp_t,
                    &format!("{fmt:?} odd dims tok{ti}"),
                );
            }
            bell.unregister_source(sid_odd);
        }
    }

    #[test]
    fn shared_bell_batches_disk_fallback_reads_in_single_wave_and_tracks_ns() {
        let caps = HardwareCaps::detect();
        let bell = SharedMoeBell::from_topology(&caps.cpu).unwrap();
        let latent_dim = 64usize;
        let hidden_dim = 64usize;
        let mut blobs = Vec::new();
        for e in 0..4usize {
            let up = make_mxfp4_matrix(hidden_dim, latent_dim, 50 + e * 3);
            let down = make_mxfp4_matrix(latent_dim, hidden_dim, 60 + e * 5);
            let mut b = Vec::with_capacity(up.len() + down.len());
            b.extend_from_slice(&up);
            b.extend_from_slice(&down);
            blobs.push(b);
        }
        let blob_bytes = blobs[0].len();
        let batch_calls = Arc::new(AtomicU64::new(0));
        let single_calls = Arc::new(AtomicU64::new(0));
        let blobs_single = Arc::new(blobs.clone());
        let blobs_batch = Arc::new(blobs.clone());
        let bc = Arc::clone(&batch_calls);
        let sc = Arc::clone(&single_calls);

        let primary = MockChunkedHostSource::new(vec![None; 4], None);
        let source: Arc<dyn ExpertHostSource> = Arc::new(FallbackExpertHostSource::with_batch(
            primary,
            move |_layer, eid, dst| {
                sc.fetch_add(1, Ordering::Relaxed);
                let src = blobs_single
                    .get(eid)
                    .ok_or_else(|| CpuError::InvalidDimensions("bad eid".into()))?;
                dst[..src.len()].copy_from_slice(src);
                Ok(src.len())
            },
            move |_layer, reqs| {
                bc.fetch_add(1, Ordering::Relaxed);
                let mut total = 0usize;
                for (eid, dst) in reqs.iter_mut() {
                    let src = blobs_batch
                        .get(*eid)
                        .ok_or_else(|| CpuError::InvalidDimensions("bad eid".into()))?;
                    dst[..src.len()].copy_from_slice(src);
                    total += src.len();
                }
                Ok(total)
            },
        ));

        let layout = BellSourceLayout::new(1, 4, blob_bytes, blob_bytes).with_payload_elems(4096);
        let sid = bell.register_source(source, layout);
        let x: Vec<f32> = (0..latent_dim).map(|i| (i as f32 + 1.0) * 0.01).collect();
        bell.write_payload_f32(sid, 0, &x).unwrap();

        let tasks: Vec<BellExpertTask> = (0..4usize)
            .map(|e| BellExpertTask {
                expert_id: e as u32,
                batch_count: 1,
                lat_offset_elems: 0,
                out_offset_elems: ((e + 1) * latent_dim) as u32,
                weight: 1.0,
                flags: 0,
                status: BELL_STATUS_PENDING,
                reserved: 0,
            })
            .collect();
        let sum = bell
            .dispatch_and_wait(sid, 0, latent_dim as u32, hidden_dim as u32, 0.0, &tasks, 1)
            .unwrap();
        assert_eq!(sum.status, 0);
        assert_eq!(sum.executed_cpu, 4);
        assert_eq!(sum.disk_fallbacks, 4);
        assert_eq!(batch_calls.load(Ordering::Relaxed), 1);
        assert_eq!(single_calls.load(Ordering::Relaxed), 0);
        let stats = bell.stats();
        assert_eq!(stats.disk_fallbacks, 4);
        assert!(stats.disk_fallback_ns > 0);
        bell.unregister_source(sid);
    }

    #[test]
    fn shared_bell_batch_short_read_falls_back_to_per_expert_reads() {
        let caps = HardwareCaps::detect();
        let bell = SharedMoeBell::from_topology(&caps.cpu).unwrap();
        let latent_dim = 64usize;
        let hidden_dim = 64usize;
        let mut blobs = Vec::new();
        for e in 0..3usize {
            let up = make_mxfp4_matrix(hidden_dim, latent_dim, 90 + e * 3);
            let down = make_mxfp4_matrix(latent_dim, hidden_dim, 110 + e * 5);
            let mut b = Vec::with_capacity(up.len() + down.len());
            b.extend_from_slice(&up);
            b.extend_from_slice(&down);
            blobs.push(b);
        }
        let need_bytes = blobs[0].len();
        let padded_fb_bytes = need_bytes + 64;
        let batch_calls = Arc::new(AtomicU64::new(0));
        let single_calls = Arc::new(AtomicU64::new(0));
        let blobs_single = Arc::new(blobs.clone());
        let blobs_batch = Arc::new(blobs.clone());
        let bc = Arc::clone(&batch_calls);
        let sc = Arc::clone(&single_calls);

        let primary = MockChunkedHostSource::new(vec![None; 3], None);
        let source: Arc<dyn ExpertHostSource> = Arc::new(FallbackExpertHostSource::with_batch(
            primary,
            move |_layer, eid, dst| {
                sc.fetch_add(1, Ordering::Relaxed);
                let src = blobs_single
                    .get(eid)
                    .ok_or_else(|| CpuError::InvalidDimensions("bad eid".into()))?;
                dst.fill(0);
                dst[..src.len()].copy_from_slice(src);
                Ok(dst.len())
            },
            move |_layer, reqs| {
                bc.fetch_add(1, Ordering::Relaxed);
                let n_reqs = reqs.len();
                let mut total = 0usize;
                for (idx, (eid, dst)) in reqs.iter_mut().enumerate() {
                    let src = blobs_batch
                        .get(*eid)
                        .ok_or_else(|| CpuError::InvalidDimensions("bad eid".into()))?;
                    if idx + 1 < n_reqs {
                        dst.fill(0);
                        dst[..src.len()].copy_from_slice(src);
                        total += dst.len();
                    } else {
                        dst.fill(0xff);
                        total += need_bytes / 2;
                    }
                }
                Ok(total)
            },
        ));

        let layout =
            BellSourceLayout::new(1, 3, padded_fb_bytes, padded_fb_bytes).with_payload_elems(4096);
        let sid = bell.register_source(source, layout);
        let x: Vec<f32> = (0..latent_dim).map(|i| (i as f32 + 1.0) * 0.015).collect();
        bell.write_payload_f32(sid, 0, &x).unwrap();

        let tasks: Vec<BellExpertTask> = (0..3usize)
            .map(|e| BellExpertTask {
                expert_id: e as u32,
                batch_count: 1,
                lat_offset_elems: 0,
                out_offset_elems: ((e + 1) * latent_dim) as u32,
                weight: 1.0,
                flags: 0,
                status: BELL_STATUS_PENDING,
                reserved: 0,
            })
            .collect();
        let sum = bell
            .dispatch_and_wait(sid, 0, latent_dim as u32, hidden_dim as u32, 0.0, &tasks, 1)
            .unwrap();
        assert_eq!(sum.status, 0);
        assert_eq!(sum.executed_cpu, 3);
        assert_eq!(sum.disk_fallbacks, 3);
        assert_eq!(batch_calls.load(Ordering::Relaxed), 1);
        assert_eq!(single_calls.load(Ordering::Relaxed), 3);

        let mut got2 = vec![0.0f32; latent_dim];
        bell.read_payload_f32(sid, 3 * latent_dim, &mut got2)
            .unwrap();
        let mut ref2 = vec![0.0f32; latent_dim];
        ref_expert_blob(&blobs[2], &x, &mut ref2, latent_dim, hidden_dim, 0.0);
        for i in 0..latent_dim {
            assert!((got2[i] - ref2[i]).abs() < 1e-4);
        }
        let lstats = bell.layer_stats(sid);
        assert_eq!(lstats.len(), 1);
        assert_eq!(lstats[0].disk_fallbacks, 3);
        assert_eq!(lstats[0].cpu_tasks, 3);
        bell.reset_layer_stats(sid);
        let lstats_after = bell.layer_stats(sid);
        assert_eq!(lstats_after[0].disk_fallbacks, 0);
        assert_eq!(lstats_after[0].cpu_tasks, 0);
        bell.unregister_source(sid);
    }

    fn fill_test_exl3_expert(layout: &crate::exl3::Exl3ExpertLayoutDesc, seed: u64) -> Vec<u8> {
        use crate::kernels::f32_to_f16;
        let mut blob = vec![0u8; layout.bytes];
        let mut s = seed ^ 0x517c_c1b7_2722_0a95;
        let mut next_u32 = || -> u32 {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 32) as u32
        };
        for mat in [&layout.gate, &layout.up, &layout.down] {
            for w in 0..(mat.trellis_bytes / 4) {
                let off = mat.trellis_offset + w * 4;
                blob[off..off + 4].copy_from_slice(&next_u32().to_le_bytes());
            }
            for i in 0..mat.k_dim {
                let v = if (next_u32() & 1) == 0 {
                    0.5_f32
                } else {
                    -0.5_f32
                };
                let off = mat.suh_offset + i * 2;
                blob[off..off + 2].copy_from_slice(&f32_to_f16(v).to_le_bytes());
            }
            for i in 0..mat.n_dim {
                let sign = if (next_u32() & 1) == 0 {
                    1.0_f32
                } else {
                    -1.0_f32
                };
                let mag = 0.012_f32 * (1.0 + ((next_u32() % 9) as f32) * 0.1);
                let off = mat.svh_offset + i * 2;
                blob[off..off + 2].copy_from_slice(&f32_to_f16(sign * mag).to_le_bytes());
            }
        }
        blob
    }

    #[test]
    fn shared_bell_exl3_swiglu_mixed_rates_chunks_and_fallback_parity() {
        use crate::bell::Exl3RateClassBell;
        use crate::exl3::{Exl3SimdTier, exl3_expert_swiglu_cpu_with_tier};

        let real_rc6 = Exl3RateClassBell::from_dims_k2(5120, 2304, [6, 6, 6]).unwrap();
        let real_rc5 = Exl3RateClassBell::from_dims_k2(5120, 2304, [5, 5, 5]).unwrap();
        assert_eq!(real_rc6.bytes, 13_315_584);
        assert_eq!(real_rc5.bytes, 11_103_744);
        let real_layout = BellSourceLayout::new(2, 4, real_rc6.bytes, 13_316_096).with_expert_kind(
            BellExpertKind::Exl3Swiglu {
                swiglu_limit: 7.0,
                rate_classes: vec![real_rc5, real_rc6],
                expert_buckets: Arc::from(vec![0u8, 1, 0, 1, 1, 0, 1, 0]),
                experts_per_layer: 4,
            },
        );
        real_layout.validate().unwrap();
        assert_eq!(real_layout.locate(0, 0).unwrap(), (0, 0));
        assert_eq!(real_layout.locate(0, 3).unwrap(), (3, 0));
        assert_eq!(real_layout.locate(1, 2).unwrap(), (6, 0));

        let latent_dim = 256usize;
        let hidden_dim = 256usize;
        let swiglu_limit = 7.0_f32;
        let rc5 = Exl3RateClassBell::from_dims_k2(latent_dim, hidden_dim, [5, 5, 5]).unwrap();
        let rc6 = Exl3RateClassBell::from_dims_k2(latent_dim, hidden_dim, [6, 6, 6]).unwrap();
        let max_blob_bytes = rc5.bytes.max(rc6.bytes);
        let chunk_bytes_1 = max_blob_bytes.next_multiple_of(4096);

        let blobs: Vec<Vec<u8>> = vec![
            fill_test_exl3_expert(&rc5.layout, 101),
            fill_test_exl3_expert(&rc6.layout, 202),
            fill_test_exl3_expert(&rc5.layout, 303),
            fill_test_exl3_expert(&rc6.layout, 404),
        ];
        let buckets: Arc<[u8]> = Arc::from(vec![0u8, 1, 0, 1]);

        let mut chunks_1: Vec<Option<Vec<u8>>> = Vec::new();
        for (eid, blob) in blobs.iter().enumerate() {
            if eid == 2 {
                chunks_1.push(None);
            } else {
                let mut c = vec![0u8; chunk_bytes_1];
                c[..blob.len()].copy_from_slice(blob);
                chunks_1.push(Some(c));
            }
        }

        struct OptionalChunkSource {
            chunks: Vec<Option<Vec<u8>>>,
            fallback_blobs: Vec<Vec<u8>>,
        }
        impl ExpertHostSource for OptionalChunkSource {
            fn with_chunk_bytes(&self, chunk_idx: usize, f: &mut dyn FnMut(&[u8])) -> bool {
                if let Some(Some(bytes)) = self.chunks.get(chunk_idx) {
                    f(bytes.as_slice());
                    true
                } else {
                    false
                }
            }
            fn read_expert_fallback(
                &self,
                _layer: usize,
                expert_id: usize,
                dst: &mut [u8],
            ) -> Result<usize, CpuError> {
                let src = &self.fallback_blobs[expert_id];
                assert_eq!(dst.len(), src.len());
                dst.copy_from_slice(src);
                Ok(src.len())
            }
        }

        let source_1 = Arc::new(OptionalChunkSource {
            chunks: chunks_1,
            fallback_blobs: blobs.clone(),
        });
        let kind = BellExpertKind::Exl3Swiglu {
            swiglu_limit,
            rate_classes: vec![rc5, rc6],
            expert_buckets: Arc::clone(&buckets),
            experts_per_layer: 4,
        };

        let bell = SharedMoeBell::with_cores(vec![0, 1], MAX_UMWAIT_US, None).unwrap();
        let layout_1 = BellSourceLayout::new(1, 4, max_blob_bytes, chunk_bytes_1)
            .with_expert_kind(kind.clone())
            .with_payload_elems(16_384);
        let sid_1 = bell.register_source(source_1, layout_1);

        let batch_count = 3usize;
        let x: Vec<f32> = (0..batch_count * latent_dim)
            .map(|i| (((i * 23 + 7) % 37) as f32 - 18.0) * 0.04)
            .collect();
        bell.write_payload_f32(sid_1, 0, &x).unwrap();

        let weights = [0.6_f32, 0.4, 0.85, 1.0];
        let tasks: Vec<BellExpertTask> = (0..4usize)
            .map(|e| BellExpertTask {
                expert_id: e as u32,
                batch_count: batch_count as u32,
                lat_offset_elems: 0,
                out_offset_elems: ((e + 1) * batch_count * latent_dim) as u32,
                weight: weights[e],
                flags: BELL_FLAG_ALLOW_MULTI_BATCH,
                status: BELL_STATUS_PENDING,
                reserved: 0,
            })
            .collect();
        let summary = bell
            .dispatch_and_wait(
                sid_1,
                0,
                latent_dim as u32,
                hidden_dim as u32,
                0.0,
                &tasks,
                1,
            )
            .unwrap();
        assert_eq!(summary.status, 0);
        assert_eq!(summary.executed_cpu, 4);
        assert_eq!(summary.disk_fallbacks, 1);

        for e in 0..4usize {
            let mut got = vec![0.0f32; batch_count * latent_dim];
            bell.read_payload_f32(sid_1, (e + 1) * batch_count * latent_dim, &mut got)
                .unwrap();
            let rc = if buckets[e] == 0 { &rc5 } else { &rc6 };
            let mut expected = vec![0.0f32; batch_count * latent_dim];
            exl3_expert_swiglu_cpu_with_tier(
                Exl3SimdTier::Scalar,
                &blobs[e],
                &rc.layout,
                &x,
                batch_count,
                &mut expected,
                swiglu_limit,
                weights[e],
            )
            .unwrap();
            for i in 0..expected.len() {
                assert!(
                    (got[i] - expected[i]).abs() < 1e-4,
                    "SharedMoeBell 1-per-chunk expert {e} elem {i}: got={} expected={}",
                    got[i],
                    expected[i]
                );
            }
        }
        bell.unregister_source(sid_1);

        let chunk_bytes_multi = max_blob_bytes * 2;
        let mut c0 = vec![0u8; chunk_bytes_multi];
        c0[..blobs[0].len()].copy_from_slice(&blobs[0]);
        c0[max_blob_bytes..max_blob_bytes + blobs[1].len()].copy_from_slice(&blobs[1]);
        let mut c1 = vec![0u8; chunk_bytes_multi];
        c1[..blobs[2].len()].copy_from_slice(&blobs[2]);
        c1[max_blob_bytes..max_blob_bytes + blobs[3].len()].copy_from_slice(&blobs[3]);
        let source_multi = Arc::new(OptionalChunkSource {
            chunks: vec![Some(c0), Some(c1)],
            fallback_blobs: blobs.clone(),
        });
        let layout_multi = BellSourceLayout::new(1, 4, max_blob_bytes, chunk_bytes_multi)
            .with_expert_kind(kind.clone())
            .with_payload_elems(16_384);
        let sid_multi = bell.register_source(source_multi, layout_multi);
        bell.write_payload_f32(sid_multi, 0, &x).unwrap();
        let sum_multi = bell
            .dispatch_and_wait(
                sid_multi,
                0,
                latent_dim as u32,
                hidden_dim as u32,
                0.0,
                &tasks,
                1,
            )
            .unwrap();
        assert_eq!(sum_multi.status, 0);
        assert_eq!(sum_multi.executed_cpu, 4);
        assert_eq!(sum_multi.disk_fallbacks, 0);
        for e in 0..4usize {
            let mut got = vec![0.0f32; batch_count * latent_dim];
            bell.read_payload_f32(sid_multi, (e + 1) * batch_count * latent_dim, &mut got)
                .unwrap();
            let rc = if buckets[e] == 0 { &rc5 } else { &rc6 };
            let mut expected = vec![0.0f32; batch_count * latent_dim];
            exl3_expert_swiglu_cpu_with_tier(
                Exl3SimdTier::Scalar,
                &blobs[e],
                &rc.layout,
                &x,
                batch_count,
                &mut expected,
                swiglu_limit,
                weights[e],
            )
            .unwrap();
            for i in 0..expected.len() {
                assert!(
                    (got[i] - expected[i]).abs() < 1e-4,
                    "SharedMoeBell multi-per-chunk expert {e} elem {i}: got={} expected={}",
                    got[i],
                    expected[i]
                );
            }
        }
        bell.unregister_source(sid_multi);
        drop(bell);

        let region = OwnedBellRegion::allocate(16_384).unwrap();
        let bell_ext = SharedMoeBell::with_cores(vec![0, 1], MAX_UMWAIT_US, None).unwrap();
        let mut chunks_ext: Vec<Option<Vec<u8>>> = Vec::new();
        for (eid, blob) in blobs.iter().enumerate() {
            if eid == 1 {
                chunks_ext.push(None);
            } else {
                let mut c = vec![0u8; chunk_bytes_1];
                c[..blob.len()].copy_from_slice(blob);
                chunks_ext.push(Some(c));
            }
        }
        let source_ext = Arc::new(OptionalChunkSource {
            chunks: chunks_ext,
            fallback_blobs: blobs.clone(),
        });
        let layout_ext = BellSourceLayout::new(1, 4, max_blob_bytes, chunk_bytes_1)
            .with_region(region.as_mapped())
            .with_expert_kind(kind);
        let sid_ext = bell_ext.register_source(source_ext, layout_ext);
        bell_ext.write_payload_f32(sid_ext, 0, &x).unwrap();
        let sum_ext = bell_ext
            .dispatch_and_wait(
                sid_ext,
                0,
                latent_dim as u32,
                hidden_dim as u32,
                0.0,
                &tasks,
                1,
            )
            .unwrap();
        assert_eq!(sum_ext.status, 0);
        assert_eq!(sum_ext.executed_cpu, 4);
        assert_eq!(sum_ext.disk_fallbacks, 1);
        for e in 0..4usize {
            let mut got = vec![0.0f32; batch_count * latent_dim];
            bell_ext
                .read_payload_f32(sid_ext, (e + 1) * batch_count * latent_dim, &mut got)
                .unwrap();
            let rc = if buckets[e] == 0 { &rc5 } else { &rc6 };
            let mut expected = vec![0.0f32; batch_count * latent_dim];
            exl3_expert_swiglu_cpu_with_tier(
                Exl3SimdTier::Scalar,
                &blobs[e],
                &rc.layout,
                &x,
                batch_count,
                &mut expected,
                swiglu_limit,
                weights[e],
            )
            .unwrap();
            for i in 0..expected.len() {
                assert!(
                    (got[i] - expected[i]).abs() < 1e-4,
                    "SharedMoeBell external-region expert {e} elem {i}: got={} expected={}",
                    got[i],
                    expected[i]
                );
            }
        }
        bell_ext.unregister_source(sid_ext);
        drop(bell_ext);
    }

    #[test]
    fn shared_bell_from_topology_hybrid_cores_and_lockfree_quiescence() {
        let caps = HardwareCaps::detect();
        let allowed = allowed_cpu_set();
        let expected_cores = select_worker_cores_from_allowed(&allowed);
        let bell = SharedMoeBell::from_topology(&caps.cpu).unwrap();
        assert_eq!(bell.cores(), expected_cores.as_slice());

        let lat = 64usize;
        let hid = 64usize;
        let blob = build_expert_blob(lat, hid, 123);
        let blob_bytes = blob.len();
        let x: Vec<f32> = (0..lat).map(|i| (i as f32 + 1.0) * 0.01).collect();

        for iter in 0..8usize {
            let src = MockChunkedHostSource::new(vec![Some(blob.clone())], None);
            let layout =
                BellSourceLayout::new(1, 1, blob_bytes, blob_bytes).with_payload_elems(1024);
            let sid = bell.register_source(src, layout);
            bell.write_payload_f32(sid, 0, &x).unwrap();
            let tasks = [BellExpertTask {
                expert_id: 0,
                batch_count: 1,
                lat_offset_elems: 0,
                out_offset_elems: lat as u32,
                weight: 1.0,
                flags: 0,
                status: BELL_STATUS_PENDING,
                reserved: 0,
            }];
            let sum = bell
                .dispatch_and_wait(
                    sid,
                    0,
                    lat as u32,
                    hid as u32,
                    0.0,
                    &tasks,
                    (iter + 1) as u32,
                )
                .unwrap();
            assert_eq!(sum.status, 0);
            assert_eq!(sum.executed_cpu, 1);
            bell.unregister_source(sid);
            assert_eq!(bell.active_source_count(), 0);
        }
    }

    #[test]
    fn shared_bell_tail_split_invariants_and_multi_expert_parity_m1_to_m8() {
        for &(rows, gran, parts, tail) in &[
            (4096usize, 32usize, 63usize, 21usize),
            (4096, 32, 48, 21),
            (4096, 32, 24, 8),
            (4096, 32, 16, 0),
            (128, 32, 4, 21),
            (128, 32, 8, 4),
            (768, 64, 12, 21),
            (5120, 128, 24, 21),
            (53, 1, 10, 5),
            (16384, 32, 32, 16),
        ] {
            assert_eq!(part_row_tail(0, parts, rows, gran, tail), 0);
            assert_eq!(part_row_tail(parts, parts, rows, gran, tail), rows);
            let mut prev = 0usize;
            for p in 1..=parts {
                let cur = part_row_tail(p, parts, rows, gran, tail);
                assert!(
                    cur >= prev && cur <= rows,
                    "monotonicity rows={rows} gran={gran} parts={parts} tail={tail} p={p}: {prev} -> {cur}"
                );
                if gran > 1 && rows.is_multiple_of(gran) {
                    assert!(
                        cur.is_multiple_of(gran),
                        "alignment rows={rows} gran={gran} parts={parts} tail={tail} p={p}: {cur}"
                    );
                }
                prev = cur;
            }
            if tail > 0 && parts >= 4 && rows / gran.max(1) > parts {
                let first_span = part_row_tail(1, parts, rows, gran, tail);
                let last_span = rows - part_row_tail(parts - 1, parts, rows, gran, tail);
                assert!(
                    last_span <= first_span,
                    "tail not finer rows={rows} gran={gran} parts={parts} tail={tail}: first={first_span} last={last_span}"
                );
            }
        }

        let caps = HardwareCaps::detect();
        let bell = SharedMoeBell::from_topology(&caps.cpu).unwrap();
        let _active = bell.enter_active_window();

        let latent_dim = 192usize;
        let hidden_dim = 512usize;
        let n_experts = 6usize;
        let mut blobs_rm = Vec::with_capacity(n_experts);
        let mut blobs_cm = Vec::with_capacity(n_experts);
        for e in 0..n_experts {
            let up = make_mxfp4_matrix(hidden_dim, latent_dim, 300 + e * 11);
            let down_rm = make_mxfp4_matrix(latent_dim, hidden_dim, 400 + e * 13);
            let mut down_cm = down_rm.clone();
            crate::mxfp4_permute_down_colmajor(&mut down_cm, latent_dim, hidden_dim);
            let mut b_rm = Vec::with_capacity(up.len() + down_rm.len());
            b_rm.extend_from_slice(&up);
            b_rm.extend_from_slice(&down_rm);
            let mut b_cm = Vec::with_capacity(up.len() + down_cm.len());
            b_cm.extend_from_slice(&up);
            b_cm.extend_from_slice(&down_cm);
            blobs_rm.push(b_rm);
            blobs_cm.push(b_cm);
        }
        let blob_bytes = blobs_rm[0].len();

        let src_cm = MockChunkedHostSource::new(blobs_cm.iter().cloned().map(Some).collect(), None);
        let sid_cm = bell.register_source(
            src_cm,
            BellSourceLayout::new(1, n_experts, blob_bytes, blob_bytes)
                .with_down_colmajor(true)
                .with_payload_elems(128 * latent_dim),
        );
        let src_rm = MockChunkedHostSource::new(blobs_rm.iter().cloned().map(Some).collect(), None);
        let sid_rm = bell.register_source(
            src_rm,
            BellSourceLayout::new(1, n_experts, blob_bytes, blob_bytes)
                .with_down_colmajor(false)
                .with_payload_elems(128 * latent_dim),
        );

        let mut seq_cm = 0u32;
        let mut seq_rm = 0u32;
        for &batch in &[1usize, 2, 3, 4, 5, 8] {
            let xs: Vec<f32> = (0..batch * latent_dim)
                .map(|i| (((i * 19 + batch * 7) % 29) as f32 - 11.0) * 0.0625)
                .collect();
            bell.write_payload_f32(sid_cm, 0, &xs).unwrap();
            bell.write_payload_f32(sid_rm, 0, &xs).unwrap();
            for &count in &[1usize, 3, 6] {
                let tasks: Vec<BellExpertTask> = (0..count)
                    .map(|e| BellExpertTask {
                        expert_id: e as u32,
                        batch_count: batch as u32,
                        lat_offset_elems: 0,
                        out_offset_elems: ((16 + e * batch) * latent_dim) as u32,
                        weight: 0.75,
                        flags: BELL_FLAG_ALLOW_MULTI_BATCH,
                        status: BELL_STATUS_PENDING,
                        reserved: 0,
                    })
                    .collect();
                seq_cm += 1;
                let s_cm = bell
                    .dispatch_and_wait(
                        sid_cm,
                        0,
                        latent_dim as u32,
                        hidden_dim as u32,
                        16.0,
                        &tasks,
                        seq_cm,
                    )
                    .unwrap();
                assert_eq!(s_cm.status, 0);
                assert_eq!(s_cm.executed_cpu as usize, count);

                seq_rm += 1;
                let s_rm = bell
                    .dispatch_and_wait(
                        sid_rm,
                        0,
                        latent_dim as u32,
                        hidden_dim as u32,
                        16.0,
                        &tasks,
                        seq_rm,
                    )
                    .unwrap();
                assert_eq!(s_rm.status, 0);
                assert_eq!(s_rm.executed_cpu as usize, count);

                for e in 0..count {
                    let mut got_cm = vec![0.0f32; batch * latent_dim];
                    let mut got_rm = vec![0.0f32; batch * latent_dim];
                    bell.read_payload_f32(sid_cm, (16 + e * batch) * latent_dim, &mut got_cm)
                        .unwrap();
                    bell.read_payload_f32(sid_rm, (16 + e * batch) * latent_dim, &mut got_rm)
                        .unwrap();
                    let up_bytes =
                        hidden_dim * (latent_dim / MXFP4_BLOCK_ELEMS) * MXFP4_BLOCK_BYTES;
                    let mut exp_cm_all = vec![0.0f32; batch * latent_dim];
                    crate::mxfp4_moe_expert_colmajor_batch_f32(
                        &blobs_cm[e][..up_bytes],
                        &blobs_cm[e][up_bytes..],
                        &xs,
                        &mut exp_cm_all,
                        batch,
                        latent_dim,
                        hidden_dim,
                        16.0,
                        0.75,
                    )
                    .unwrap();
                    let mut cm_max_abs = 0.0f64;
                    let mut cm_err_sq = 0.0f64;
                    let mut cm_ref_sq = 0.0f64;
                    for (&a, &b) in got_cm.iter().zip(exp_cm_all.iter()) {
                        let d = (f64::from(a) - f64::from(b)).abs();
                        if d > cm_max_abs {
                            cm_max_abs = d;
                        }
                        cm_err_sq += d * d;
                        cm_ref_sq += f64::from(b) * f64::from(b);
                    }
                    let cm_rel_l2 = if cm_ref_sq > 0.0 {
                        (cm_err_sq / cm_ref_sq).sqrt()
                    } else {
                        cm_err_sq.sqrt()
                    };
                    assert!(
                        cm_max_abs < 1e-5 && cm_rel_l2 < 1e-6,
                        "cm exact vs standalone b={batch} c={count} e={e}: max_abs={cm_max_abs:.6e} rel_l2={cm_rel_l2:.6e}"
                    );
                    for t in 0..batch {
                        let mut exp = vec![0.0f32; latent_dim];
                        ref_expert_blob(
                            &blobs_rm[e],
                            &xs[t * latent_dim..(t + 1) * latent_dim],
                            &mut exp,
                            latent_dim,
                            hidden_dim,
                            16.0,
                        );
                        for v in &mut exp {
                            *v *= 0.75;
                        }
                        let g_rm = &got_rm[t * latent_dim..(t + 1) * latent_dim];
                        let g_cm = &got_cm[t * latent_dim..(t + 1) * latent_dim];
                        assert_parity(g_rm, &exp, &format!("rm b={batch} c={count} e={e} t={t}"));
                        let mut dot = 0.0f64;
                        let mut ng = 0.0f64;
                        let mut ne = 0.0f64;
                        for (&a, &b) in g_cm.iter().zip(exp.iter()) {
                            assert!(a.is_finite());
                            dot += f64::from(a) * f64::from(b);
                            ng += f64::from(a) * f64::from(a);
                            ne += f64::from(b) * f64::from(b);
                        }
                        let cos = dot / (ng.sqrt() * ne.sqrt()).max(1e-30);
                        assert!(
                            cos > 0.9995,
                            "cm b={batch} c={count} e={e} t={t} cos={cos:.8}"
                        );
                    }
                }
            }
        }
        bell.unregister_source(sid_cm);
        bell.unregister_source(sid_rm);
    }

    #[test]
    #[ignore]
    fn shared_bell_hybrid_throughput_bench() {
        use crate::{
            MISTRAL5_EXPERT_BLOB_BYTES, MISTRAL5_EXPERT_UP_BYTES, MISTRAL5_MOE_CLAMP,
            MISTRAL5_MOE_HIDDEN_DIM, MISTRAL5_MOE_LATENT_DIM, mxfp4_dot_scalar,
            mxfp4_permute_down_colmajor, relu2_clamped,
        };
        let caps = HardwareCaps::detect();
        let bell = SharedMoeBell::from_topology(&caps.cpu).unwrap();
        let _active = bell.enter_active_window();

        let n_experts = 128usize;
        let blob_bytes = MISTRAL5_EXPERT_BLOB_BYTES;
        let up_rb = (MISTRAL5_MOE_LATENT_DIM / 32) * 17;
        let mut chunks_cm: Vec<Option<Vec<u8>>> = Vec::with_capacity(n_experts);
        let mut chunks_rm: Vec<Option<Vec<u8>>> = Vec::with_capacity(n_experts);
        for e in 0..n_experts {
            let mut up = vec![0u8; MISTRAL5_EXPERT_UP_BYTES];
            let mut st =
                ((e * 17 + 3) as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0xd1b5_4a32_d192_ed03;
            let mut next_u64 = || -> u64 {
                st = st
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                st ^ (st >> 29)
            };
            for r in 0..MISTRAL5_MOE_HIDDEN_DIM {
                let bucket = (r + e * 17 + 3) % 50;
                let mode = if bucket < 2 {
                    2u8
                } else if bucket < 8 {
                    1u8
                } else {
                    0u8
                };
                for b in 0..(MISTRAL5_MOE_LATENT_DIM / 32) {
                    let base = r * up_rb + b * 17;
                    up[base] = 123 + (next_u64() % 5) as u8;
                    for i in 0..16 {
                        let v = next_u64();
                        let m_lo = ((v & 7) as u8).max(1);
                        let m_hi = (((v >> 4) & 7) as u8).max(1);
                        let s_lo = match mode {
                            2 => {
                                if (v >> 8) & 3 == 0 {
                                    8
                                } else {
                                    0
                                }
                            }
                            1 => {
                                if (v >> 8) & 1 == 0 {
                                    0
                                } else {
                                    8
                                }
                            }
                            _ => {
                                if (v >> 8) & 3 == 0 {
                                    0
                                } else {
                                    8
                                }
                            }
                        };
                        let s_hi = match mode {
                            2 => {
                                if (v >> 10) & 3 == 0 {
                                    8
                                } else {
                                    0
                                }
                            }
                            1 => {
                                if (v >> 10) & 1 == 0 {
                                    0
                                } else {
                                    8
                                }
                            }
                            _ => {
                                if (v >> 10) & 3 == 0 {
                                    0
                                } else {
                                    8
                                }
                            }
                        };
                        up[base + 1 + i] = (m_lo | s_lo) | ((m_hi | s_hi) << 4);
                    }
                }
            }
            let down_rm =
                make_mxfp4_matrix(MISTRAL5_MOE_LATENT_DIM, MISTRAL5_MOE_HIDDEN_DIM, e * 31 + 7);
            let mut down_cm = down_rm.clone();
            mxfp4_permute_down_colmajor(
                &mut down_cm,
                MISTRAL5_MOE_LATENT_DIM,
                MISTRAL5_MOE_HIDDEN_DIM,
            );
            let mut b_cm = Vec::with_capacity(blob_bytes);
            b_cm.extend_from_slice(&up);
            b_cm.extend_from_slice(&down_cm);
            chunks_cm.push(Some(b_cm));
            let mut b_rm = Vec::with_capacity(blob_bytes);
            b_rm.extend_from_slice(&up);
            b_rm.extend_from_slice(&down_rm);
            chunks_rm.push(Some(b_rm));
        }

        let make_lat = |seed: usize| -> Vec<f32> {
            let mut st = (seed as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ 0x94d0_49bb_1331_11eb;
            (0..MISTRAL5_MOE_LATENT_DIM)
                .map(|_| {
                    st = st
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let u = ((st >> 32) as u32 as f32) * (1.0 / (u32::MAX as f32));
                    0.25 + (u - 0.5) * 0.6
                })
                .collect()
        };
        let lats_ref: Vec<Vec<f32>> = (0..4).map(|t| make_lat(42 + t)).collect();
        let mut nnz = [0usize; 5];
        let b0 = chunks_cm[0].as_ref().unwrap();
        for m in 1..=4 {
            for r in 0..MISTRAL5_MOE_HIDDEN_DIM {
                let row = &b0[r * up_rb..(r + 1) * up_rb];
                if lats_ref[..m]
                    .iter()
                    .any(|x| relu2_clamped(mxfp4_dot_scalar(row, x), MISTRAL5_MOE_CLAMP) > 0.0)
                {
                    nnz[m] += 1;
                }
            }
        }

        let sid_cm = bell.register_source(
            MockChunkedHostSource::new(chunks_cm, None),
            BellSourceLayout::new(1, n_experts, blob_bytes, blob_bytes)
                .with_down_colmajor(true)
                .with_payload_elems(128 * MISTRAL5_MOE_LATENT_DIM),
        );
        let sid_rm = bell.register_source(
            MockChunkedHostSource::new(chunks_rm, None),
            BellSourceLayout::new(1, n_experts, blob_bytes, blob_bytes)
                .with_down_colmajor(false)
                .with_payload_elems(128 * MISTRAL5_MOE_LATENT_DIM),
        );
        for slot in 0..32 {
            let x = make_lat(42 + slot);
            bell.write_payload_f32(sid_cm, slot * MISTRAL5_MOE_LATENT_DIM, &x)
                .unwrap();
            bell.write_payload_f32(sid_rm, slot * MISTRAL5_MOE_LATENT_DIM, &x)
                .unwrap();
        }

        eprintln!(
            "SharedMoeBell cores={:?} ({} workers)",
            bell.cores(),
            bell.cores().len()
        );
        let mut seq_cm = 0u32;
        for &m in &[1usize, 2, 3, 4] {
            for &n_cold in &[1usize, 3, 6] {
                let warmup = 12usize;
                let rounds = 80usize;
                let mut round_us = Vec::with_capacity(rounds);
                let mut tasks = Vec::with_capacity(n_cold);
                for r in 0..(warmup + rounds) {
                    if r == warmup {
                        bell.reset_timing_stats();
                    }
                    tasks.clear();
                    for s in 0..n_cold {
                        let eid = ((r * n_cold + s) % n_experts) as u32;
                        let lat_off = if m == 1 {
                            0
                        } else {
                            (s * m) * MISTRAL5_MOE_LATENT_DIM
                        };
                        tasks.push(BellExpertTask {
                            expert_id: eid,
                            batch_count: m as u32,
                            lat_offset_elems: lat_off as u32,
                            out_offset_elems: ((64 + s * m) * MISTRAL5_MOE_LATENT_DIM) as u32,
                            weight: 0.25,
                            flags: BELL_FLAG_ALLOW_MULTI_BATCH,
                            status: BELL_STATUS_PENDING,
                            reserved: 0,
                        });
                    }
                    seq_cm += 1;
                    let prev_ns = bell.timing_stats().total_busy_ns;
                    let sum = bell
                        .dispatch_and_wait(
                            sid_cm,
                            0,
                            MISTRAL5_MOE_LATENT_DIM as u32,
                            MISTRAL5_MOE_HIDDEN_DIM as u32,
                            MISTRAL5_MOE_CLAMP,
                            &tasks,
                            seq_cm,
                        )
                        .unwrap();
                    assert_eq!(sum.executed_cpu as usize, n_cold);
                    if r >= warmup {
                        let dt_ns = bell.timing_stats().total_busy_ns - prev_ns;
                        round_us.push((dt_ns as f64 / 1e3) / (n_cold as f64));
                    }
                }
                round_us.sort_by(|a, b| a.total_cmp(b));
                let p50 = round_us[round_us.len() / 2];
                let p95 = round_us[(round_us.len() * 95) / 100];
                let ts = bell.timing_stats();
                let mean = (ts.total_busy_ns as f64 / 1e3) / (ts.executed_cpu_tasks.max(1) as f64);
                let eff_bytes = (MISTRAL5_EXPERT_UP_BYTES
                    + (MISTRAL5_MOE_HIDDEN_DIM / 32) * MISTRAL5_MOE_LATENT_DIM
                    + nnz[m] * (MISTRAL5_MOE_LATENT_DIM / 2))
                    as f64;
                let eff_gbs = (eff_bytes / 1e9) / (p50 / 1e6);
                eprintln!(
                    "SharedBell CM M={m} cold={n_cold}: mean={mean:.2} p50={p50:.2} p95={p95:.2} us/exp eff_bw={eff_gbs:.1} GB/s"
                );
            }
        }

        let mut seq_rm = 0u32;
        for &n_cold in &[1usize, 3, 6] {
            let warmup = 10usize;
            let rounds = 60usize;
            let mut round_us = Vec::with_capacity(rounds);
            let mut tasks = Vec::with_capacity(n_cold);
            for r in 0..(warmup + rounds) {
                if r == warmup {
                    bell.reset_timing_stats();
                }
                tasks.clear();
                for s in 0..n_cold {
                    tasks.push(BellExpertTask {
                        expert_id: ((r * n_cold + s) % n_experts) as u32,
                        batch_count: 1,
                        lat_offset_elems: 0,
                        out_offset_elems: ((64 + s) * MISTRAL5_MOE_LATENT_DIM) as u32,
                        weight: 0.25,
                        flags: 0,
                        status: BELL_STATUS_PENDING,
                        reserved: 0,
                    });
                }
                seq_rm += 1;
                let prev_ns = bell.timing_stats().total_busy_ns;
                let sum = bell
                    .dispatch_and_wait(
                        sid_rm,
                        0,
                        MISTRAL5_MOE_LATENT_DIM as u32,
                        MISTRAL5_MOE_HIDDEN_DIM as u32,
                        MISTRAL5_MOE_CLAMP,
                        &tasks,
                        seq_rm,
                    )
                    .unwrap();
                assert_eq!(sum.executed_cpu as usize, n_cold);
                if r >= warmup {
                    let dt_ns = bell.timing_stats().total_busy_ns - prev_ns;
                    round_us.push((dt_ns as f64 / 1e3) / (n_cold as f64));
                }
            }
            round_us.sort_by(|a, b| a.total_cmp(b));
            let p50 = round_us[round_us.len() / 2];
            let p95 = round_us[(round_us.len() * 95) / 100];
            let ts = bell.timing_stats();
            let mean = (ts.total_busy_ns as f64 / 1e3) / (ts.executed_cpu_tasks.max(1) as f64);
            let gbs = (blob_bytes as f64 / 1e9) / (p50 / 1e6);
            eprintln!(
                "SharedBell RM M=1 cold={n_cold}: mean={mean:.2} p50={p50:.2} p95={p95:.2} us/exp bw={gbs:.1} GB/s"
            );
        }
        bell.unregister_source(sid_cm);
        bell.unregister_source(sid_rm);
    }
}
