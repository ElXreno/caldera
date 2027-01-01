use crate::CpuError;
use crate::exl3::{Exl3ExpertLayoutDesc, Exl3MatLayoutDesc, exl3_prepare_input_cpu};
use crate::kernels::{
    CpuExpertFormat, MXFP4_BLOCK_BYTES, MXFP4_BLOCK_ELEMS, Q8Batch4Buf, Q8Block, Q8Block4,
    Q8TokenBuf,
};
use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

pub const MAX_BELL_TASKS: usize = 80;

pub const BELL_STATUS_PENDING: u32 = 0;
pub const BELL_STATUS_EXECUTED_CPU: u32 = 1;
pub const BELL_STATUS_BYPASSED_GPU: u32 = 2;
pub const BELL_STATUS_ERROR: u32 = 3;

pub const BELL_FLAG_SHARED_EXPERT: u32 = 1 << 0;
pub const BELL_FLAG_ALLOW_MULTI_BATCH: u32 = 1 << 1;
pub const BELL_FLAG_DOWN_COLMAJOR: u32 = 1 << 2;

pub(crate) const WAVE_CLOSED: u32 = 1 << 31;
pub(crate) const ACTIVE_WINDOW_FUTEX_TIMEOUT_NS: u64 = 10_000;

#[repr(align(64))]
pub(crate) struct CachePadded<T>(pub(crate) T);

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct BellControlSnapshot {
    pub doorbell: u32,
    pub done_seq: u32,
    pub stop: u32,
    pub layer: u32,
    pub num_tasks: u32,
    pub latent_dim: u32,
    pub hidden_dim: u32,
    pub clamp: f32,
    pub status: u32,
    pub executed_cpu_count: u32,
    pub bypassed_gpu_count: u32,
    pub disk_fallback_count: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct BellExpertTask {
    pub expert_id: u32,
    pub batch_count: u32,
    pub lat_offset_elems: u32,
    pub out_offset_elems: u32,
    pub weight: f32,
    pub flags: u32,
    pub status: u32,
    pub reserved: u32,
}

#[repr(C, align(64))]
pub struct BellControlBlock {
    pub doorbell: AtomicU32,
    pub done_seq: AtomicU32,
    pub stop: AtomicU32,
    pub layer: u32,
    pub num_tasks: u32,
    pub latent_dim: u32,
    pub hidden_dim: u32,
    pub clamp: f32,
    pub status: AtomicU32,
    pub executed_cpu_count: AtomicU32,
    pub bypassed_gpu_count: AtomicU32,
    pub disk_fallback_count: AtomicU32,
    pub _pad: [u32; 4],
    pub tasks: [BellExpertTask; MAX_BELL_TASKS],
}

impl BellControlBlock {
    pub fn reset(&mut self) {
        self.doorbell.store(0, Ordering::SeqCst);
        self.done_seq.store(0, Ordering::SeqCst);
        self.stop.store(0, Ordering::SeqCst);
        self.layer = 0;
        self.num_tasks = 0;
        self.latent_dim = 0;
        self.hidden_dim = 0;
        self.clamp = 0.0;
        self.status.store(0, Ordering::SeqCst);
        self.executed_cpu_count.store(0, Ordering::SeqCst);
        self.bypassed_gpu_count.store(0, Ordering::SeqCst);
        self.disk_fallback_count.store(0, Ordering::SeqCst);
        for t in &mut self.tasks {
            *t = BellExpertTask::default();
        }
    }

    pub fn doorbell_seq(&self) -> u32 {
        self.doorbell.load(Ordering::Acquire)
    }

    pub fn ring_doorbell(&self, seq: u32) {
        self.doorbell.store(seq, Ordering::SeqCst);
    }

    pub fn done_seq(&self) -> u32 {
        self.done_seq.load(Ordering::Acquire)
    }

    pub fn set_done_seq(&self, seq: u32) {
        self.done_seq.store(seq, Ordering::SeqCst);
    }

    pub fn stop_flag(&self) -> u32 {
        self.stop.load(Ordering::Acquire)
    }

    pub fn set_stop_flag(&self, val: u32) {
        self.stop.store(val, Ordering::SeqCst);
    }

    pub fn status_code(&self) -> u32 {
        self.status.load(Ordering::Acquire)
    }

    pub fn set_status_code(&self, val: u32) {
        self.status.store(val, Ordering::Release);
    }

    pub fn executed_cpu_count(&self) -> u32 {
        self.executed_cpu_count.load(Ordering::Acquire)
    }

    pub fn bypassed_gpu_count(&self) -> u32 {
        self.bypassed_gpu_count.load(Ordering::Acquire)
    }

    pub fn disk_fallback_count(&self) -> u32 {
        self.disk_fallback_count.load(Ordering::Acquire)
    }

    pub fn task(&self, idx: usize) -> Option<BellExpertTask> {
        self.tasks.get(idx).copied()
    }

    pub fn task_status(&self, idx: usize) -> Option<u32> {
        self.tasks.get(idx).map(|t| t.status)
    }

    pub fn set_header(
        &mut self,
        layer: u32,
        num_tasks: u32,
        latent_dim: u32,
        hidden_dim: u32,
        clamp: f32,
    ) {
        self.layer = layer;
        self.num_tasks = num_tasks.min(MAX_BELL_TASKS as u32);
        self.latent_dim = latent_dim;
        self.hidden_dim = hidden_dim;
        self.clamp = clamp;
    }

    pub fn set_tasks(&mut self, tasks: &[BellExpertTask]) -> Result<(), CpuError> {
        if tasks.len() > MAX_BELL_TASKS {
            return Err(CpuError::InvalidDimensions(format!(
                "bell tasks {} exceeds MAX_BELL_TASKS {}",
                tasks.len(),
                MAX_BELL_TASKS
            )));
        }
        self.num_tasks = tasks.len() as u32;
        for (i, t) in tasks.iter().enumerate() {
            self.tasks[i] = *t;
            self.tasks[i].status = BELL_STATUS_PENDING;
        }
        Ok(())
    }

    pub fn snapshot(&self) -> BellControlSnapshot {
        BellControlSnapshot {
            doorbell: self.doorbell.load(Ordering::Acquire),
            done_seq: self.done_seq.load(Ordering::Acquire),
            stop: self.stop.load(Ordering::Acquire),
            layer: self.layer,
            num_tasks: self.num_tasks,
            latent_dim: self.latent_dim,
            hidden_dim: self.hidden_dim,
            clamp: self.clamp,
            status: self.status.load(Ordering::Acquire),
            executed_cpu_count: self.executed_cpu_count.load(Ordering::Acquire),
            bypassed_gpu_count: self.bypassed_gpu_count.load(Ordering::Acquire),
            disk_fallback_count: self.disk_fallback_count.load(Ordering::Acquire),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct MappedBellRegion {
    pub ctrl_ptr: *mut u8,
    pub ctrl_bytes: usize,
    pub payload_ptr: *mut u8,
    pub payload_bytes: usize,
}

unsafe impl Send for MappedBellRegion {}
unsafe impl Sync for MappedBellRegion {}

impl MappedBellRegion {
    pub fn validate(&self) -> Result<(), CpuError> {
        if self.ctrl_ptr.is_null() || self.payload_ptr.is_null() {
            return Err(CpuError::InvalidDimensions(
                "MappedBellRegion pointers must be non-null".into(),
            ));
        }
        let ctrl_align = std::mem::align_of::<BellControlBlock>();
        if !(self.ctrl_ptr as usize).is_multiple_of(ctrl_align) {
            return Err(CpuError::InvalidDimensions(format!(
                "ctrl_ptr {:p} must be {ctrl_align}-byte aligned",
                self.ctrl_ptr
            )));
        }
        let min_ctrl = std::mem::size_of::<BellControlBlock>();
        if self.ctrl_bytes < min_ctrl {
            return Err(CpuError::InvalidDimensions(format!(
                "ctrl_bytes {} smaller than BellControlBlock {}",
                self.ctrl_bytes, min_ctrl
            )));
        }
        if !(self.payload_ptr as usize).is_multiple_of(std::mem::align_of::<f32>()) {
            return Err(CpuError::InvalidDimensions(format!(
                "payload_ptr {:p} must be 4-byte aligned",
                self.payload_ptr
            )));
        }
        if self.payload_bytes < std::mem::size_of::<f32>() {
            return Err(CpuError::InvalidDimensions(
                "payload_bytes must be >= 4".into(),
            ));
        }
        Ok(())
    }

    #[allow(clippy::missing_safety_doc)]
    pub unsafe fn ctrl(&self) -> &BellControlBlock {
        unsafe { &*(self.ctrl_ptr as *const BellControlBlock) }
    }

    #[allow(clippy::missing_safety_doc, clippy::mut_from_ref)]
    pub unsafe fn ctrl_mut(&self) -> &mut BellControlBlock {
        unsafe { &mut *(self.ctrl_ptr as *mut BellControlBlock) }
    }

    pub fn payload_elems(&self) -> usize {
        self.payload_bytes / std::mem::size_of::<f32>()
    }
}

pub struct OwnedBellRegion {
    ctrl_ptr: *mut u8,
    ctrl_layout: Layout,
    payload_ptr: *mut u8,
    payload_layout: Layout,
}

unsafe impl Send for OwnedBellRegion {}
unsafe impl Sync for OwnedBellRegion {}

impl OwnedBellRegion {
    pub fn allocate(payload_elems: usize) -> Result<Self, CpuError> {
        let ctrl_layout = Layout::new::<BellControlBlock>();
        let payload_bytes = payload_elems
            .max(1)
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| CpuError::InvalidDimensions("payload_elems overflow".into()))?;
        let payload_layout = Layout::from_size_align(payload_bytes, 64)
            .map_err(|e| CpuError::InvalidDimensions(e.to_string()))?;
        let ctrl_ptr = unsafe { alloc_zeroed(ctrl_layout) };
        if ctrl_ptr.is_null() {
            return Err(CpuError::InvalidDimensions(
                "failed to allocate BellControlBlock".into(),
            ));
        }
        let payload_ptr = unsafe { alloc_zeroed(payload_layout) };
        if payload_ptr.is_null() {
            unsafe { dealloc(ctrl_ptr, ctrl_layout) };
            return Err(CpuError::InvalidDimensions(
                "failed to allocate bell payload buffer".into(),
            ));
        }
        Ok(Self {
            ctrl_ptr,
            ctrl_layout,
            payload_ptr,
            payload_layout,
        })
    }

    pub fn as_mapped(&self) -> MappedBellRegion {
        MappedBellRegion {
            ctrl_ptr: self.ctrl_ptr,
            ctrl_bytes: self.ctrl_layout.size(),
            payload_ptr: self.payload_ptr,
            payload_bytes: self.payload_layout.size(),
        }
    }

    pub fn control_block(&self) -> &BellControlBlock {
        unsafe { &*(self.ctrl_ptr as *const BellControlBlock) }
    }

    pub fn control_block_mut(&mut self) -> &mut BellControlBlock {
        unsafe { &mut *(self.ctrl_ptr as *mut BellControlBlock) }
    }

    pub fn payload_slice(&self) -> &[f32] {
        unsafe {
            std::slice::from_raw_parts(
                self.payload_ptr as *const f32,
                self.payload_layout.size() / std::mem::size_of::<f32>(),
            )
        }
    }

    pub fn payload_mut_slice(&mut self) -> &mut [f32] {
        unsafe {
            std::slice::from_raw_parts_mut(
                self.payload_ptr as *mut f32,
                self.payload_layout.size() / std::mem::size_of::<f32>(),
            )
        }
    }
}

impl Drop for OwnedBellRegion {
    fn drop(&mut self) {
        unsafe {
            dealloc(self.ctrl_ptr, self.ctrl_layout);
            dealloc(self.payload_ptr, self.payload_layout);
        }
    }
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BellTimingStats {
    pub dispatches: u64,
    pub executed_cpu_tasks: u64,
    pub total_bytes_processed: u64,
    pub total_busy_ns: u64,
    pub acquire_ns: u64,
    pub phase1_ns: u64,
    pub pack_ns: u64,
    pub phase2_ns: u64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BellLayerStats {
    pub disk_fallbacks: u64,
    pub disk_fallback_ns: u64,
    pub cpu_tasks: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BellStats {
    pub dispatches: u64,
    pub umwait_wakes: u64,
    pub futex_sleeps: u64,
    pub executed_cpu_tasks: u64,
    pub bypassed_gpu_tasks: u64,
    pub disk_fallbacks: u64,
    pub disk_fallback_ns: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BellDispatchSummary {
    pub seq: u32,
    pub executed_cpu: u32,
    pub bypassed_gpu: u32,
    pub disk_fallbacks: u32,
    pub status: u32,
}

pub(crate) struct ExpertSync {
    pub(crate) up_left: CachePadded<AtomicU32>,
    pub(crate) ready: CachePadded<AtomicU32>,
    pub(crate) waiters_sleeping: CachePadded<AtomicU32>,
    pub(crate) active_len: CachePadded<AtomicUsize>,
}

impl ExpertSync {
    pub(crate) const fn new() -> Self {
        Self {
            up_left: CachePadded(AtomicU32::new(0)),
            ready: CachePadded(AtomicU32::new(0)),
            waiters_sleeping: CachePadded(AtomicU32::new(0)),
            active_len: CachePadded(AtomicUsize::new(0)),
        }
    }
}

pub(crate) struct Q8Sync {
    pub(crate) ready: CachePadded<AtomicU32>,
    pub(crate) waiters_sleeping: CachePadded<AtomicU32>,
    pub(crate) all_finite: CachePadded<AtomicU32>,
}

impl Q8Sync {
    pub(crate) const fn new() -> Self {
        Self {
            ready: CachePadded(AtomicU32::new(0)),
            waiters_sleeping: CachePadded(AtomicU32::new(0)),
            all_finite: CachePadded(AtomicU32::new(1)),
        }
    }
}

pub(crate) struct Q8PackJob {
    pub(crate) lat_ptr: *const f32,
    pub(crate) dst_m4: *mut Q8Block4,
}

unsafe impl Send for Q8PackJob {}
unsafe impl Sync for Q8PackJob {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Exl3RateClassBell {
    pub k2: [u16; 3],
    pub layout: Exl3ExpertLayoutDesc,
    pub gate: Exl3MatLayoutDesc,
    pub up: Exl3MatLayoutDesc,
    pub down: Exl3MatLayoutDesc,
    pub up_offset: usize,
    pub down_offset: usize,
    pub bytes: usize,
}

impl Exl3RateClassBell {
    pub fn from_dims_k2(n_embd: usize, n_ff: usize, k2: [u16; 3]) -> Result<Self, CpuError> {
        let layout = Exl3ExpertLayoutDesc::from_dims_k2(n_embd, n_ff, k2[0], k2[1], k2[2])?;
        Self::from_layout(layout)
    }

    pub fn from_layout(layout: Exl3ExpertLayoutDesc) -> Result<Self, CpuError> {
        layout.validate()?;
        Ok(Self {
            k2: [layout.gate.k2, layout.up.k2, layout.down.k2],
            gate: layout.gate,
            up: layout.up,
            down: layout.down,
            up_offset: layout.up.trellis_offset,
            down_offset: layout.down.trellis_offset,
            bytes: layout.bytes,
            layout,
        })
    }

    pub fn validate(&self) -> Result<(), CpuError> {
        self.layout.validate()?;
        if self.k2 != [self.layout.gate.k2, self.layout.up.k2, self.layout.down.k2]
            || self.gate != self.layout.gate
            || self.up != self.layout.up
            || self.down != self.layout.down
            || self.up_offset != self.layout.up.trellis_offset
            || self.down_offset != self.layout.down.trellis_offset
            || self.bytes != self.layout.bytes
        {
            return Err(CpuError::InvalidDimensions(
                "Exl3RateClassBell fields inconsistent with layout".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Default)]
pub enum BellExpertKind {
    #[default]
    MxFp4Relu2,
    SwigluQuant {
        gate_up_format: CpuExpertFormat,
        down_format: CpuExpertFormat,
        up_offset: usize,
        down_offset: usize,
    },
    Exl3Swiglu {
        swiglu_limit: f32,
        rate_classes: Vec<Exl3RateClassBell>,
        expert_buckets: Arc<[u8]>,
        experts_per_layer: usize,
    },
}

impl BellExpertKind {
    pub const fn swiglu(format: CpuExpertFormat) -> Self {
        Self::SwigluQuant {
            gate_up_format: format,
            down_format: format,
            up_offset: 0,
            down_offset: 0,
        }
    }

    pub const fn swiglu_mixed(
        gate_up_format: CpuExpertFormat,
        down_format: CpuExpertFormat,
    ) -> Self {
        Self::SwigluQuant {
            gate_up_format,
            down_format,
            up_offset: 0,
            down_offset: 0,
        }
    }

    pub const fn swiglu_with_offsets(
        gate_up_format: CpuExpertFormat,
        down_format: CpuExpertFormat,
        up_offset: usize,
        down_offset: usize,
    ) -> Self {
        Self::SwigluQuant {
            gate_up_format,
            down_format,
            up_offset,
            down_offset,
        }
    }

    pub fn exl3_rate_class(&self, layer: usize, expert_id: usize) -> Option<&Exl3RateClassBell> {
        let BellExpertKind::Exl3Swiglu {
            rate_classes,
            expert_buckets,
            experts_per_layer,
            ..
        } = self
        else {
            return None;
        };
        if *experts_per_layer == 0 || expert_id >= *experts_per_layer {
            return None;
        }
        let flat = layer
            .checked_mul(*experts_per_layer)?
            .checked_add(expert_id)?;
        let bucket = *expert_buckets.get(flat)? as usize;
        rate_classes.get(bucket)
    }

    pub fn exl3_max_blob_bytes(&self) -> Option<usize> {
        let BellExpertKind::Exl3Swiglu { rate_classes, .. } = self else {
            return None;
        };
        rate_classes.iter().map(|r| r.bytes).max()
    }
}

pub(crate) struct ActiveBellTask {
    pub(crate) task_idx: usize,
    pub(crate) batch_count: usize,
    pub(crate) gate_ptr: *const u8,
    pub(crate) up_ptr: *const u8,
    pub(crate) down_ptr: *const u8,
    pub(crate) lat_ptr: *const f32,
    pub(crate) out_ptr: *mut f32,
    pub(crate) hidden_ptr: *mut f32,
    pub(crate) group_masks_ptr: *mut u32,
    pub(crate) active_cgs_ptr: *mut u16,
    pub(crate) active_masks_ptr: *mut u32,
    pub(crate) q8_m4_ptr: *const Q8Block4,
    pub(crate) q8_offset: usize,
    pub(crate) q8_m4_slot: usize,
    pub(crate) all_finite: bool,
    pub(crate) use_colmajor: bool,
    pub(crate) weight: f32,
    pub(crate) exl3_blob_len: usize,
    pub(crate) exl3_layout: Option<Exl3ExpertLayoutDesc>,
    pub(crate) exl3_xh_gate_ptr: *mut f32,
    pub(crate) exl3_xsums_gate_ptr: *mut f32,
    pub(crate) exl3_xh_up_ptr: *mut f32,
    pub(crate) exl3_xsums_up_ptr: *mut f32,
    pub(crate) exl3_xh_down_ptr: *mut f32,
    pub(crate) exl3_xsums_down_ptr: *mut f32,
}

unsafe impl Send for ActiveBellTask {}
unsafe impl Sync for ActiveBellTask {}

pub(crate) struct ActiveBellWork {
    pub(crate) expert_kind: BellExpertKind,
    pub(crate) latent_dim: usize,
    pub(crate) hidden_dim: usize,
    pub(crate) up_row_bytes: usize,
    pub(crate) down_row_bytes: usize,
    pub(crate) n_groups: usize,
    pub(crate) clamp: f32,
    pub(crate) q8_job_total: usize,
    pub(crate) up_parts: usize,
    pub(crate) up_gran: usize,
    pub(crate) up_tail: usize,
    pub(crate) down_parts: usize,
    pub(crate) down_gran: usize,
    pub(crate) down_tail: usize,
    pub(crate) total_tasks: usize,
    pub(crate) q8_jobs: Vec<Q8PackJob>,
    pub(crate) q8_blk_ptrs: Vec<*const Q8Block>,
    pub(crate) x_fallback_ptrs: Vec<*const f32>,
    pub(crate) tasks: Vec<ActiveBellTask>,
}

unsafe impl Send for ActiveBellWork {}
unsafe impl Sync for ActiveBellWork {}
#[inline]
pub(crate) fn part_row_tail(
    part: usize,
    parts: usize,
    rows: usize,
    gran: usize,
    tail: usize,
) -> usize {
    if parts == 0 || part == 0 {
        return 0;
    }
    if part >= parts {
        return rows;
    }
    if gran <= 1 || !rows.is_multiple_of(gran) {
        let small = tail.min(parts / 2);
        let big = parts - small;
        let denom = 4 * big + small;
        let units = 4 * part.min(big) + part.saturating_sub(big);
        return ((rows as u128 * units as u128) / denom as u128) as usize;
    }
    let nblk = rows / gran;
    if parts >= nblk {
        return part.min(nblk) * gran;
    }
    let small = tail.min(parts / 2);
    if small == 0 {
        return ((nblk * part) / parts) * gran;
    }
    let big = parts - small;
    let denom = 4 * big + small;
    if nblk >= denom {
        let units = 4 * part.min(big) + part.saturating_sub(big);
        return ((nblk * units) / denom) * gran;
    }
    let head_blks = nblk - small;
    if head_blks < big {
        return ((nblk * part) / parts) * gran;
    }
    if part <= big {
        ((head_blks * part) / big) * gran
    } else {
        (head_blks + (part - big)) * gran
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn prefetch_l2_bytes_until_ready(
    base: *const u8,
    bytes: usize,
    ready: &AtomicU32,
    aborted: &AtomicBool,
) {
    let capped = bytes.min(512 * 1024);
    let mut acc = 0u64;
    let mut off = 0usize;
    while off < capped {
        acc = acc.wrapping_add(unsafe { std::ptr::read_volatile(base.add(off)) } as u64);
        if (off & 4095) == 4032
            && (ready.load(Ordering::Relaxed) != 0 || aborted.load(Ordering::Relaxed))
        {
            break;
        }
        off += 64;
    }
    std::hint::black_box(acc);
}

#[inline]
pub(crate) fn prefetch_down_until_ready(
    work: &ActiveBellWork,
    task: &ActiveBellTask,
    sync: &ExpertSync,
    aborted: &AtomicBool,
    r0: usize,
    r1: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::{_MM_HINT_T1, _mm_prefetch};
        if r0 >= r1 {
            return;
        }
        match work.expert_kind {
            BellExpertKind::MxFp4Relu2 => {
                if task.down_ptr.is_null() {
                    return;
                }
                if task.use_colmajor {
                    let group_bytes = work.latent_dim * MXFP4_BLOCK_BYTES;
                    let mut r_base = r0;
                    while r_base < r1 {
                        for cg in 0..work.n_groups {
                            unsafe {
                                _mm_prefetch(
                                    task.down_ptr.add(cg * group_bytes + r_base) as *const i8,
                                    _MM_HINT_T1,
                                );
                            }
                            if (cg & 15) == 15
                                && (sync.ready.0.load(Ordering::Relaxed) != 0
                                    || aborted.load(Ordering::Relaxed))
                            {
                                return;
                            }
                        }
                        r_base += 64;
                    }
                } else {
                    let bytes = (r1 - r0).saturating_mul(work.down_row_bytes);
                    unsafe {
                        prefetch_l2_bytes_until_ready(
                            task.down_ptr.add(r0 * work.down_row_bytes),
                            bytes,
                            &sync.ready.0,
                            aborted,
                        );
                    }
                }
            }
            BellExpertKind::SwigluQuant { .. } => {
                if task.down_ptr.is_null() {
                    return;
                }
                let bytes = (r1 - r0).saturating_mul(work.down_row_bytes);
                unsafe {
                    prefetch_l2_bytes_until_ready(
                        task.down_ptr.add(r0 * work.down_row_bytes),
                        bytes,
                        &sync.ready.0,
                        aborted,
                    );
                }
            }
            BellExpertKind::Exl3Swiglu { .. } => {
                let Some(ref layout) = task.exl3_layout else {
                    return;
                };
                if task.gate_ptr.is_null() {
                    return;
                }
                let svh_bytes = (r1 - r0) * 2;
                unsafe {
                    prefetch_l2_bytes_until_ready(
                        task.gate_ptr.add(layout.down.svh_offset + r0 * 2),
                        svh_bytes,
                        &sync.ready.0,
                        aborted,
                    );
                }
                let w_bytes = (layout.down.k2 as usize) * 16;
                let row_bytes = (layout.down.n_dim / 16) * w_bytes;
                let band_bytes = 8 * w_bytes;
                let ks_end = layout.down.k_dim / 16;
                let trellis_base = unsafe { task.gate_ptr.add(layout.down.trellis_offset) };
                let mut prefetched = 0usize;
                let mut c0 = r0;
                while c0 < r1 {
                    let tc0 = c0 / 16;
                    for ks in 0..ks_end {
                        let ptr = unsafe { trellis_base.add(ks * row_bytes + tc0 * w_bytes) };
                        let mut off = 0usize;
                        while off < band_bytes {
                            unsafe {
                                _mm_prefetch(ptr.add(off) as *const i8, _MM_HINT_T1);
                            }
                            off += 64;
                            prefetched += 64;
                            if (prefetched & 4095) == 0
                                && (sync.ready.0.load(Ordering::Relaxed) != 0
                                    || aborted.load(Ordering::Relaxed))
                            {
                                return;
                            }
                            if prefetched >= 512 * 1024 {
                                return;
                            }
                        }
                    }
                    c0 += 128;
                }
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (work, task, sync, aborted, r0, r1);
}
const FALLBACK_BUF_ALIGN: usize = 4096;

pub(crate) struct AlignedFallbackBuf {
    ptr: *mut u8,
    len: usize,
    cap: usize,
}

unsafe impl Send for AlignedFallbackBuf {}
unsafe impl Sync for AlignedFallbackBuf {}

impl AlignedFallbackBuf {
    pub(crate) const fn new() -> Self {
        Self {
            ptr: std::ptr::null_mut(),
            len: 0,
            cap: 0,
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn as_ptr(&self) -> *const u8 {
        if self.ptr.is_null() {
            std::ptr::NonNull::<u8>::dangling().as_ptr()
        } else {
            self.ptr
        }
    }

    pub(crate) fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.len == 0 || self.ptr.is_null() {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
        }
    }

    pub(crate) fn resize(&mut self, new_len: usize, val: u8) {
        if new_len > self.cap {
            let new_cap = new_len
                .div_ceil(FALLBACK_BUF_ALIGN)
                .checked_mul(FALLBACK_BUF_ALIGN)
                .expect("AlignedFallbackBuf capacity overflow");
            let new_layout = std::alloc::Layout::from_size_align(new_cap, FALLBACK_BUF_ALIGN)
                .expect("invalid AlignedFallbackBuf layout");
            let new_ptr = unsafe { std::alloc::alloc(new_layout) };
            if new_ptr.is_null() {
                std::alloc::handle_alloc_error(new_layout);
            }
            if !self.ptr.is_null() {
                if self.len > 0 {
                    unsafe {
                        std::ptr::copy_nonoverlapping(self.ptr, new_ptr, self.len);
                    }
                }
                let old_layout = std::alloc::Layout::from_size_align(self.cap, FALLBACK_BUF_ALIGN)
                    .expect("invalid old AlignedFallbackBuf layout");
                unsafe {
                    std::alloc::dealloc(self.ptr, old_layout);
                }
            }
            self.ptr = new_ptr;
            self.cap = new_cap;
        }
        if new_len > self.len && !self.ptr.is_null() {
            unsafe {
                std::ptr::write_bytes(self.ptr.add(self.len), val, new_len - self.len);
            }
        }
        self.len = new_len;
    }
}

impl Drop for AlignedFallbackBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.cap > 0 {
            let layout = std::alloc::Layout::from_size_align(self.cap, FALLBACK_BUF_ALIGN)
                .expect("invalid AlignedFallbackBuf layout");
            unsafe {
                std::alloc::dealloc(self.ptr, layout);
            }
            self.ptr = std::ptr::null_mut();
            self.len = 0;
            self.cap = 0;
        }
    }
}

pub(crate) struct CoordinatorScratch {
    pub(crate) fallback_bufs: Vec<AlignedFallbackBuf>,
    pub(crate) hidden_bufs: Vec<Vec<f32>>,
    pub(crate) group_masks_bufs: Vec<Vec<u32>>,
    pub(crate) active_cgs_bufs: Vec<Vec<u16>>,
    pub(crate) active_masks_bufs: Vec<Vec<u32>>,
    pub(crate) exl3_xh_gate_bufs: Vec<Vec<f32>>,
    pub(crate) exl3_xsums_gate_bufs: Vec<Vec<f32>>,
    pub(crate) exl3_xh_up_bufs: Vec<Vec<f32>>,
    pub(crate) exl3_xsums_up_bufs: Vec<Vec<f32>>,
    pub(crate) exl3_xh_down_bufs: Vec<Vec<f32>>,
    pub(crate) exl3_xsums_down_bufs: Vec<Vec<f32>>,
    pub(crate) q8_pool: Vec<Q8TokenBuf>,
    pub(crate) q8_m4_pool: Vec<Q8Batch4Buf>,
    pub(crate) q8_m4_seen_ptrs: Vec<*const f32>,
    pub(crate) q8_jobs: Vec<Q8PackJob>,
    pub(crate) q8_seen_ptrs: Vec<*const f32>,
    pub(crate) q8_token_indices: Vec<usize>,
    pub(crate) q8_blk_ptrs: Vec<*const Q8Block>,
    pub(crate) x_fallback_ptrs: Vec<*const f32>,
    pub(crate) active_tasks: Vec<ActiveBellTask>,
}

impl CoordinatorScratch {
    pub(crate) fn new() -> Self {
        Self {
            fallback_bufs: (0..MAX_BELL_TASKS)
                .map(|_| AlignedFallbackBuf::new())
                .collect(),
            hidden_bufs: (0..MAX_BELL_TASKS).map(|_| Vec::new()).collect(),
            group_masks_bufs: (0..MAX_BELL_TASKS).map(|_| Vec::new()).collect(),
            active_cgs_bufs: (0..MAX_BELL_TASKS).map(|_| Vec::new()).collect(),
            active_masks_bufs: (0..MAX_BELL_TASKS).map(|_| Vec::new()).collect(),
            exl3_xh_gate_bufs: (0..MAX_BELL_TASKS).map(|_| Vec::new()).collect(),
            exl3_xsums_gate_bufs: (0..MAX_BELL_TASKS).map(|_| Vec::new()).collect(),
            exl3_xh_up_bufs: (0..MAX_BELL_TASKS).map(|_| Vec::new()).collect(),
            exl3_xsums_up_bufs: (0..MAX_BELL_TASKS).map(|_| Vec::new()).collect(),
            exl3_xh_down_bufs: (0..MAX_BELL_TASKS).map(|_| Vec::new()).collect(),
            exl3_xsums_down_bufs: (0..MAX_BELL_TASKS).map(|_| Vec::new()).collect(),
            q8_pool: Vec::with_capacity(64),
            q8_m4_pool: Vec::with_capacity(MAX_BELL_TASKS),
            q8_m4_seen_ptrs: Vec::with_capacity(MAX_BELL_TASKS),
            q8_jobs: Vec::with_capacity(MAX_BELL_TASKS),
            q8_seen_ptrs: Vec::with_capacity(64),
            q8_token_indices: Vec::with_capacity(128),
            q8_blk_ptrs: Vec::with_capacity(128),
            x_fallback_ptrs: Vec::with_capacity(128),
            active_tasks: Vec::with_capacity(MAX_BELL_TASKS),
        }
    }

    pub(crate) fn ensure_exl3_buffers(
        &mut self,
        idx: usize,
        bc: usize,
        latent_dim: usize,
        hidden_dim: usize,
    ) {
        let need_x = bc * latent_dim;
        let need_h = bc * hidden_dim;
        if self.exl3_xh_gate_bufs[idx].len() < need_x {
            self.exl3_xh_gate_bufs[idx].resize(need_x, 0.0);
        }
        if self.exl3_xsums_gate_bufs[idx].len() < bc {
            self.exl3_xsums_gate_bufs[idx].resize(bc, 0.0);
        }
        if self.exl3_xh_up_bufs[idx].len() < need_x {
            self.exl3_xh_up_bufs[idx].resize(need_x, 0.0);
        }
        if self.exl3_xsums_up_bufs[idx].len() < bc {
            self.exl3_xsums_up_bufs[idx].resize(bc, 0.0);
        }
        if self.exl3_xh_down_bufs[idx].len() < need_h {
            self.exl3_xh_down_bufs[idx].resize(need_h, 0.0);
        }
        if self.exl3_xsums_down_bufs[idx].len() < bc {
            self.exl3_xsums_down_bufs[idx].resize(bc, 0.0);
        }
    }
}

pub(crate) fn prepare_exl3_for_wave(
    scratch: &mut CoordinatorScratch,
    latent_dim: usize,
) -> Result<(), CpuError> {
    for task in &scratch.active_tasks {
        let Some(ref layout) = task.exl3_layout else {
            continue;
        };
        let bc = task.batch_count;
        let blob = unsafe { std::slice::from_raw_parts(task.gate_ptr, task.exl3_blob_len) };
        let x = unsafe { std::slice::from_raw_parts(task.lat_ptr, bc * latent_dim) };
        let xh_g =
            unsafe { std::slice::from_raw_parts_mut(task.exl3_xh_gate_ptr, bc * latent_dim) };
        let xs_g = unsafe { std::slice::from_raw_parts_mut(task.exl3_xsums_gate_ptr, bc) };
        let xh_u = unsafe { std::slice::from_raw_parts_mut(task.exl3_xh_up_ptr, bc * latent_dim) };
        let xs_u = unsafe { std::slice::from_raw_parts_mut(task.exl3_xsums_up_ptr, bc) };
        let suh_g = &blob[layout.gate.suh_offset..layout.gate.suh_offset + layout.gate.suh_bytes];
        let suh_u = &blob[layout.up.suh_offset..layout.up.suh_offset + layout.up.suh_bytes];
        exl3_prepare_input_cpu(suh_g, x, latent_dim, bc, xh_g, xs_g)?;
        exl3_prepare_input_cpu(suh_u, x, latent_dim, bc, xh_u, xs_u)?;
    }
    Ok(())
}

pub(crate) fn prepare_q8_for_wave(
    scratch: &mut CoordinatorScratch,
    latent_dim: usize,
    allow_parallel_m4: bool,
) {
    scratch.q8_seen_ptrs.clear();
    scratch.q8_m4_seen_ptrs.clear();
    scratch.q8_jobs.clear();
    scratch.q8_token_indices.clear();
    scratch.q8_blk_ptrs.clear();
    scratch.x_fallback_ptrs.clear();
    let n_blocks = latent_dim / MXFP4_BLOCK_ELEMS;
    let mut pool_used = 0usize;
    let mut m4_used = 0usize;
    for task in scratch.active_tasks.iter_mut() {
        task.q8_m4_slot = usize::MAX;
        if !task.use_colmajor {
            task.q8_m4_ptr = std::ptr::null();
            continue;
        }
        task.q8_offset = scratch.x_fallback_ptrs.len();
        if task.batch_count == 4 {
            let existing = scratch.q8_m4_seen_ptrs[..m4_used]
                .iter()
                .position(|&p| p == task.lat_ptr);
            let slot = if let Some(idx) = existing {
                idx
            } else {
                let idx = m4_used;
                if scratch.q8_m4_pool.len() <= idx {
                    scratch.q8_m4_pool.push(Q8Batch4Buf::default());
                }
                if scratch.q8_m4_pool[idx].blks.len() < n_blocks {
                    scratch.q8_m4_pool[idx]
                        .blks
                        .resize(n_blocks, Q8Block4::default());
                }
                scratch.q8_m4_pool[idx].n_blocks = n_blocks;
                scratch.q8_m4_seen_ptrs.push(task.lat_ptr);
                m4_used += 1;
                idx
            };
            task.q8_m4_slot = slot;
            task.q8_m4_ptr = std::ptr::null();
            for t in 0..4 {
                scratch.q8_token_indices.push(usize::MAX);
                scratch
                    .x_fallback_ptrs
                    .push(unsafe { task.lat_ptr.add(t * latent_dim) });
            }
            continue;
        }
        task.q8_m4_ptr = std::ptr::null();
        let mut all_finite = true;
        for t in 0..task.batch_count {
            let tp = unsafe { task.lat_ptr.add(t * latent_dim) };
            let existing = scratch.q8_seen_ptrs[..pool_used]
                .iter()
                .position(|&p| p == tp);
            let slot = if let Some(idx) = existing {
                idx
            } else {
                let idx = pool_used;
                if scratch.q8_pool.len() <= idx {
                    scratch.q8_pool.push(Q8TokenBuf::default());
                }
                let x_slice = unsafe { std::slice::from_raw_parts(tp, latent_dim) };
                scratch.q8_pool[idx].quantize_from(x_slice);
                scratch.q8_seen_ptrs.push(tp);
                pool_used += 1;
                idx
            };
            all_finite &= scratch.q8_pool[slot].all_finite;
            scratch.q8_token_indices.push(slot);
            scratch.x_fallback_ptrs.push(tp);
        }
        task.all_finite = all_finite;
    }
    let parallelize_m4 = allow_parallel_m4 && (2..=MAX_BELL_TASKS).contains(&m4_used);
    if parallelize_m4 {
        for slot in 0..m4_used {
            scratch.q8_jobs.push(Q8PackJob {
                lat_ptr: scratch.q8_m4_seen_ptrs[slot],
                dst_m4: scratch.q8_m4_pool[slot].blks.as_mut_ptr(),
            });
        }
    } else {
        for slot in 0..m4_used {
            let lp = scratch.q8_m4_seen_ptrs[slot];
            let ptrs = unsafe {
                [
                    lp,
                    lp.add(latent_dim),
                    lp.add(latent_dim * 2),
                    lp.add(latent_dim * 3),
                ]
            };
            scratch.q8_m4_pool[slot].quantize_from_ptrs(ptrs, n_blocks);
        }
    }
    for task in scratch.active_tasks.iter_mut() {
        if task.use_colmajor && task.batch_count == 4 {
            let slot = task.q8_m4_slot;
            task.q8_m4_ptr = scratch.q8_m4_pool[slot].blks.as_ptr();
            if !parallelize_m4 {
                task.all_finite = scratch.q8_m4_pool[slot].all_finite;
                task.q8_m4_slot = usize::MAX;
            }
        }
    }
    for &slot in &scratch.q8_token_indices {
        if slot == usize::MAX {
            scratch.q8_blk_ptrs.push(std::ptr::null());
        } else {
            scratch
                .q8_blk_ptrs
                .push(scratch.q8_pool[slot].blks.as_ptr());
        }
    }
}
