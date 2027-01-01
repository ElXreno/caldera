use crate::CpuError;
use crate::exl3::{
    Exl3ExpertLayoutDesc, Exl3MatLayoutDesc, exl3_cpu_tier, exl3_expert_gate_up_bands_ptr,
    exl3_mul1_gemv_bands_ptr, exl3_prepare_input_cpu,
};
use crate::kernels::{
    CpuExpertFormat, MXFP4_BLOCK_BYTES, MXFP4_BLOCK_ELEMS, Q8Batch4Buf, Q8Block, Q8Block4,
    Q8TokenBuf, mxfp4_matmul_rows_fast, mxfp4_matvec_rows_fast, mxfp4_sparse_down_colmajor_rows,
    mxfp4_sparse_down_fits, mxfp4_up_q8_rows_relu2_masks, quant_matmul_rows_fast,
    quant_matvec_rows_fast, quantize_q8_4_ptrs, swiglu_gate_up_matmul_rows_fast,
    swiglu_gate_up_rows_fast,
};
use crate::wait::{
    MAX_UMWAIT_US, WaitOutcome, wait_until_ne_umwait_futex, wait_until_ne_umwait_futex_active,
};
use caldera_hal::{CpuTopology, futex_wake_all, pin_current_thread};
use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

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

#[derive(Debug, Clone, Copy)]
pub struct PinnedChunkPtr {
    pub ptr: *const u8,
    pub len: usize,
    pub chunk_id: u32,
}

unsafe impl Send for PinnedChunkPtr {}
unsafe impl Sync for PinnedChunkPtr {}

pub enum ExpertWeights<'a> {
    PinnedChunk { bytes: &'a [u8], chunk_id: u32 },
    DiskFallback { len: usize },
}

pub trait ExpertWeightSource: Send + Sync {
    fn acquire_expert(
        &self,
        layer: u32,
        expert_id: u32,
        fallback_buf: &mut Vec<u8>,
    ) -> Result<ExpertWeights<'_>, CpuError>;

    fn unpin_chunk(&self, chunk_id: u32);

    fn supports_batch_fallback(&self) -> bool {
        false
    }

    fn try_pin_expert(&self, _layer: u32, _expert_id: u32) -> Option<PinnedChunkPtr> {
        None
    }

    fn read_experts_fallback_batch(
        &self,
        _layer: u32,
        _reqs: &mut [(u32, &mut [u8])],
    ) -> Result<usize, CpuError> {
        Err(CpuError::InvalidDimensions(
            "batch fallback not supported".into(),
        ))
    }
}

type BellBatchFallbackFn =
    Box<dyn Fn(u32, &mut [(u32, &mut [u8])]) -> Result<usize, CpuError> + Send + Sync>;

pub struct CallbackExpertSource<P, U, D> {
    try_pin: P,
    unpin: U,
    disk_fallback: D,
    batch_fallback: Option<BellBatchFallbackFn>,
}

impl<P, U, D> CallbackExpertSource<P, U, D> {
    pub fn new(try_pin: P, unpin: U, disk_fallback: D) -> Self {
        Self {
            try_pin,
            unpin,
            disk_fallback,
            batch_fallback: None,
        }
    }

    pub fn with_batch<B>(try_pin: P, unpin: U, disk_fallback: D, batch_fallback: B) -> Self
    where
        B: Fn(u32, &mut [(u32, &mut [u8])]) -> Result<usize, CpuError> + Send + Sync + 'static,
    {
        Self {
            try_pin,
            unpin,
            disk_fallback,
            batch_fallback: Some(Box::new(batch_fallback)),
        }
    }
}

impl<P, U, D> ExpertWeightSource for CallbackExpertSource<P, U, D>
where
    P: Fn(u32, u32) -> Option<PinnedChunkPtr> + Send + Sync,
    U: Fn(u32) + Send + Sync,
    D: Fn(u32, u32, &mut Vec<u8>) -> Result<usize, CpuError> + Send + Sync,
{
    fn acquire_expert(
        &self,
        layer: u32,
        expert_id: u32,
        fallback_buf: &mut Vec<u8>,
    ) -> Result<ExpertWeights<'_>, CpuError> {
        if let Some(pinned) = (self.try_pin)(layer, expert_id) {
            let bytes = unsafe { std::slice::from_raw_parts(pinned.ptr, pinned.len) };
            return Ok(ExpertWeights::PinnedChunk {
                bytes,
                chunk_id: pinned.chunk_id,
            });
        }
        let len = (self.disk_fallback)(layer, expert_id, fallback_buf)?;
        Ok(ExpertWeights::DiskFallback { len })
    }

    fn unpin_chunk(&self, chunk_id: u32) {
        (self.unpin)(chunk_id);
    }

    fn supports_batch_fallback(&self) -> bool {
        self.batch_fallback.is_some()
    }

    fn try_pin_expert(&self, layer: u32, expert_id: u32) -> Option<PinnedChunkPtr> {
        (self.try_pin)(layer, expert_id)
    }

    fn read_experts_fallback_batch(
        &self,
        layer: u32,
        reqs: &mut [(u32, &mut [u8])],
    ) -> Result<usize, CpuError> {
        let Some(ref batch_fn) = self.batch_fallback else {
            return Err(CpuError::InvalidDimensions(
                "batch fallback not supported".into(),
            ));
        };
        batch_fn(layer, reqs)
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

struct BellSharedState {
    region: MappedBellRegion,
    source: Arc<dyn ExpertWeightSource>,
    expert_kind: BellExpertKind,
    umwait_budget_us: u64,
    umwait_max_tsc: Option<u32>,
    down_colmajor: AtomicBool,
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
    fatal_error: AtomicBool,
    coordinator_exited: AtomicBool,
    #[cfg(test)]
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
    layer_disk_fallbacks: [AtomicU64; 64],
    layer_disk_fallback_ns: [AtomicU64; 64],
    layer_cpu_tasks: [AtomicU64; 64],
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
    host_tasks: Mutex<Option<Vec<BellExpertTask>>>,
}

unsafe impl Send for BellSharedState {}
unsafe impl Sync for BellSharedState {}

struct ChunkPinGuard<'a> {
    source: &'a dyn ExpertWeightSource,
    chunk_ids: &'a mut Vec<u32>,
}

impl Drop for ChunkPinGuard<'_> {
    fn drop(&mut self) {
        for &cid in self.chunk_ids.iter() {
            self.source.unpin_chunk(cid);
        }
        self.chunk_ids.clear();
    }
}

fn current_tid() -> i32 {
    unsafe { libc::syscall(libc::SYS_gettid) as i32 }
}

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

#[inline]
fn finish_wave_task(st: &BellSharedState) {
    if st.wave_tasks_left.0.fetch_sub(1, Ordering::AcqRel) == 1 {
        let prev = st.wave_state.0.fetch_or(WAVE_CLOSED, Ordering::SeqCst);
        if (prev & !WAVE_CLOSED) == 0 && st.wave_waiter_sleeping.0.load(Ordering::SeqCst) > 0 {
            futex_wake_all(&st.wave_state.0);
        }
    }
}

fn abort_active_wave(st: &BellSharedState) {
    st.wave_aborted.store(true, Ordering::SeqCst);
    st.fatal_error.store(true, Ordering::SeqCst);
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

struct WorkerWaveEnrollGuard<'a> {
    st: &'a BellSharedState,
    finished_cleanly: bool,
}

impl Drop for WorkerWaveEnrollGuard<'_> {
    fn drop(&mut self) {
        if !self.finished_cleanly {
            abort_active_wave(self.st);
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

struct CoordinatorExitGuard<'a> {
    st: &'a BellSharedState,
}

impl Drop for CoordinatorExitGuard<'_> {
    fn drop(&mut self) {
        self.st.coordinator_exited.store(true, Ordering::SeqCst);
        self.st.stop.store(true, Ordering::SeqCst);
        self.st.work_epoch.0.fetch_add(1, Ordering::SeqCst);
        futex_wake_all(&self.st.work_epoch.0);
        let ctrl = unsafe { self.st.region.ctrl() };
        let db = ctrl.doorbell.load(Ordering::Acquire);
        let ds = ctrl.done_seq.load(Ordering::Acquire);
        if db != ds {
            ctrl.status.store(BELL_STATUS_ERROR, Ordering::Release);
            ctrl.done_seq.store(db, Ordering::SeqCst);
        }
        futex_wake_all(&ctrl.done_seq);
    }
}

fn wait_for_enrolled_workers_exit(st: &BellSharedState) {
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

fn run_bell_worker_fused(st: &BellSharedState, on_coordinator: bool) {
    #[cfg(test)]
    if on_coordinator && st.panic_next_worker_task.load(Ordering::Acquire) {
        return;
    }
    #[cfg(not(test))]
    let _ = on_coordinator;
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
        abort_active_wave(st);
        return;
    };
    let Some(up_end) = q8_total.checked_add(up_span) else {
        abort_active_wave(st);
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
        #[cfg(test)]
        if !on_coordinator && st.panic_next_worker_task.swap(false, Ordering::SeqCst) {
            panic!("injected MoeBell worker panic");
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
            finish_wave_task(st);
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
                                    finish_wave_task(st);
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
                        abort_active_wave(st);
                        finish_wave_task(st);
                        break;
                    }
                }
                sync.ready.0.store(1, Ordering::SeqCst);
                if sync.waiters_sleeping.0.load(Ordering::SeqCst) > 0 {
                    futex_wake_all(&sync.ready.0);
                }
            }
            finish_wave_task(st);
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
                finish_wave_task(st);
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
                finish_wave_task(st);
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
            finish_wave_task(st);
        }
    }
}

fn dispatch_workers_fused(st: &BellSharedState, n_spawned: usize, total_tasks: usize) {
    if st.fatal_error.load(Ordering::Acquire) {
        st.wave_aborted.store(true, Ordering::SeqCst);
        st.wave_state.0.store(WAVE_CLOSED, Ordering::Release);
        return;
    }
    st.wave_aborted.store(false, Ordering::SeqCst);
    st.next_task.0.store(0, Ordering::Relaxed);
    if n_spawned == 0 || total_tasks == 0 {
        st.wave_tasks_left
            .0
            .store(total_tasks as u32, Ordering::Relaxed);
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run_bell_worker_fused(st, true);
        }));
        if res.is_err() {
            abort_active_wave(st);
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
        run_bell_worker_fused(st, true);
    }));
    if coord_res.is_err() {
        abort_active_wave(st);
    }
    wait_for_enrolled_workers_exit(st);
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
    pub(crate) legacy_fallback_bufs: Vec<Vec<u8>>,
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
            legacy_fallback_bufs: (0..MAX_BELL_TASKS).map(|_| Vec::new()).collect(),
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

#[allow(clippy::too_many_arguments)]
fn execute_wave(
    st: &BellSharedState,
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
    let is_exl3 = matches!(st.expert_kind, BellExpertKind::Exl3Swiglu { .. });
    let any_colmajor = matches!(st.expert_kind, BellExpertKind::MxFp4Relu2)
        && scratch.active_tasks.iter().any(|t| t.use_colmajor);
    if is_exl3 {
        let t_pack = std::time::Instant::now();
        if prepare_exl3_for_wave(scratch, latent_dim).is_err() {
            abort_active_wave(st);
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
    let (up_gran, up_parts) = match st.expert_kind {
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
        abort_active_wave(st);
        return;
    };
    let tasks_moved = std::mem::take(&mut scratch.active_tasks);
    let q8_jobs_moved = std::mem::take(&mut scratch.q8_jobs);
    let q8_blk_moved = std::mem::take(&mut scratch.q8_blk_ptrs);
    let x_fb_moved = std::mem::take(&mut scratch.x_fallback_ptrs);
    unsafe {
        *st.work.get() = Some(ActiveBellWork {
            expert_kind: st.expert_kind.clone(),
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
    dispatch_workers_fused(st, n_spawned, total_tasks);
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

fn run_coordinator_loop(st: &BellSharedState, coord_core: Option<usize>, n_spawned: usize) {
    if let Some(core) = coord_core {
        let _ = pin_current_thread(&[core]);
    }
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
    let mut chunk_ids_scratch: Vec<u32> = Vec::with_capacity(MAX_BELL_TASKS);
    let mut seen_seq = 0u32;

    let n_total_threads = n_spawned + 1;
    if st.ready_count.fetch_add(1, Ordering::AcqRel) + 1 == n_total_threads as u32 {
        futex_wake_all(&st.ready_count);
    }
    let _exit_guard = CoordinatorExitGuard { st };

    loop {
        let outcome = {
            let ctrl = unsafe { st.region.ctrl() };
            wait_until_ne_umwait_futex_active(
                &ctrl.doorbell,
                &ctrl.stop,
                seen_seq,
                Some(&st.coordinator_sleeping.0),
                st.umwait_budget_us,
                st.umwait_max_tsc,
                &st.wake_state.0,
                &st.active_window_refs.0,
                ACTIVE_WINDOW_FUTEX_TIMEOUT_NS,
            )
        };
        match outcome {
            WaitOutcome::Umwait | WaitOutcome::Mwaitx => {
                st.umwait_wakes.fetch_add(1, Ordering::Relaxed);
            }
            WaitOutcome::Futex => {
                st.futex_sleeps.fetch_add(1, Ordering::Relaxed);
            }
            WaitOutcome::Immediate => {}
        }

        let ctrl = unsafe { st.region.ctrl_mut() };
        if ctrl.stop.load(Ordering::Acquire) != 0 {
            st.stop.store(true, Ordering::SeqCst);
            st.work_epoch.0.fetch_add(1, Ordering::SeqCst);
            futex_wake_all(&st.work_epoch.0);
            break;
        }

        let seq = ctrl.doorbell.load(Ordering::Acquire);
        seen_seq = seq;

        let dispatch_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let ctrl = unsafe { st.region.ctrl_mut() };
            let t_dispatch = std::time::Instant::now();
            let host_batch = st.host_tasks.lock().ok().and_then(|mut g| g.take());
            let layer = ctrl.layer;
            let latent_dim = ctrl.latent_dim as usize;
            let hidden_dim = ctrl.hidden_dim as usize;
            let clamp = ctrl.clamp;
            let payload_elems = st.region.payload_elems();

            let dims_opt = match &st.expert_kind {
                BellExpertKind::MxFp4Relu2 => {
                    if latent_dim == 0
                        || hidden_dim == 0
                        || !latent_dim.is_multiple_of(MXFP4_BLOCK_ELEMS)
                        || !hidden_dim.is_multiple_of(MXFP4_BLOCK_ELEMS)
                    {
                        None
                    } else {
                        let up_row_bytes =
                            (latent_dim / MXFP4_BLOCK_ELEMS).checked_mul(MXFP4_BLOCK_BYTES);
                        let down_row_bytes =
                            (hidden_dim / MXFP4_BLOCK_ELEMS).checked_mul(MXFP4_BLOCK_BYTES);
                        let up_bytes = up_row_bytes.and_then(|r| hidden_dim.checked_mul(r));
                        let down_bytes = down_row_bytes.and_then(|r| latent_dim.checked_mul(r));
                        match (up_row_bytes, down_row_bytes, up_bytes, down_bytes) {
                            (Some(ur), Some(dr), Some(ub), Some(db)) => {
                                ub.checked_add(db).map(|nb| (ur, dr, 0usize, ub, nb))
                            }
                            _ => None,
                        }
                    }
                }
                BellExpertKind::SwigluQuant {
                    gate_up_format,
                    down_format,
                    up_offset,
                    down_offset,
                } => {
                    if latent_dim == 0 || hidden_dim == 0 {
                        None
                    } else {
                        let up_row_bytes = gate_up_format.checked_row_bytes(latent_dim);
                        let down_row_bytes = down_format.checked_row_bytes(hidden_dim);
                        match (up_row_bytes, down_row_bytes) {
                            (Some(ur), Some(dr)) => {
                                let gate_bytes = hidden_dim.checked_mul(ur);
                                let down_bytes = latent_dim.checked_mul(dr);
                                match (gate_bytes, down_bytes) {
                                    (Some(gb), Some(db)) => {
                                        let offsets = if *up_offset == 0 && *down_offset == 0 {
                                            gb.checked_add(gb).map(|d| (gb, d))
                                        } else if *up_offset >= gb
                                            && up_offset
                                                .checked_add(gb)
                                                .is_some_and(|u| *down_offset >= u)
                                        {
                                            Some((*up_offset, *down_offset))
                                        } else {
                                            None
                                        };
                                        offsets.and_then(|(uo, doff)| {
                                            doff.checked_add(db).map(|nb| (ur, dr, uo, doff, nb))
                                        })
                                    }
                                    _ => None,
                                }
                            }
                            _ => None,
                        }
                    }
                }
                BellExpertKind::Exl3Swiglu { rate_classes, .. } => {
                    if latent_dim == 0
                        || hidden_dim == 0
                        || !latent_dim.is_multiple_of(128)
                        || !hidden_dim.is_multiple_of(128)
                        || rate_classes.is_empty()
                        || !rate_classes
                            .iter()
                            .all(|r| r.layout.n_embd == latent_dim && r.layout.n_ff == hidden_dim)
                    {
                        None
                    } else {
                        st.expert_kind
                            .exl3_max_blob_bytes()
                            .map(|nb| (0usize, 0usize, 0usize, 0usize, nb))
                    }
                }
            };

            let Some((up_row_bytes, down_row_bytes, up_off, down_off, need_blob_bytes)) = dims_opt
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

            let n_groups = hidden_dim / 32;
            let bell_colmajor = st.down_colmajor.load(Ordering::Acquire);
            let colmajor_fits = matches!(st.expert_kind, BellExpertKind::MxFp4Relu2)
                && mxfp4_sparse_down_fits(latent_dim, hidden_dim);

            let mut total_executed_cpu = 0u32;
            let mut bypassed_gpu = 0u32;
            let mut disk_fallbacks = 0u32;
            let mut disk_fallback_ns = 0u64;
            let mut any_error = st.fatal_error.load(Ordering::Acquire);
            let mut acquire_ns = 0u64;
            let mut pack_ns = 0u64;
            let mut phase1_ns = 0u64;

            struct PendingBellCand {
                task_idx: usize,
                expert_id: u32,
                batch_count: usize,
                lat_offset_elems: usize,
                out_offset_elems: usize,
                need_hidden: usize,
                task_need_bytes: usize,
                exl3_layout: Option<Exl3ExpertLayoutDesc>,
                use_colmajor: bool,
                weight: f32,
            }

            #[allow(clippy::too_many_arguments)]
            fn acquire_candidates_into_active(
                st: &BellSharedState,
                layer: u32,
                latent_dim: usize,
                hidden_dim: usize,
                n_groups: usize,
                up_off: usize,
                down_off: usize,
                cands: &[PendingBellCand],
                ctrl_tasks_ptr: Option<*mut BellExpertTask>,
                pin_guard: &mut ChunkPinGuard<'_>,
                scratch: &mut CoordinatorScratch,
                disk_fallbacks: &mut u32,
                disk_fallback_ns: &mut u64,
                any_error: &mut bool,
            ) {
                if cands.is_empty() {
                    return;
                }
                let mut blob_ptrs: [Option<*const u8>; MAX_BELL_TASKS] = [None; MAX_BELL_TASKS];
                if st.source.supports_batch_fallback() {
                    let mut missing_by_task: [Option<(usize, u32, usize)>; MAX_BELL_TASKS] =
                        [None; MAX_BELL_TASKS];
                    let mut missing_count = 0usize;
                    for (ci, cand) in cands.iter().enumerate() {
                        let idx = cand.task_idx;
                        if let Some(pinned) = st.source.try_pin_expert(layer, cand.expert_id) {
                            pin_guard.chunk_ids.push(pinned.chunk_id);
                            if pinned.len < cand.task_need_bytes {
                                if let Some(tp) = ctrl_tasks_ptr {
                                    unsafe { (*tp.add(idx)).status = BELL_STATUS_ERROR };
                                }
                                *any_error = true;
                                continue;
                            }
                            blob_ptrs[ci] = Some(pinned.ptr);
                        } else {
                            if scratch.fallback_bufs[idx].len() < cand.task_need_bytes {
                                scratch.fallback_bufs[idx].resize(cand.task_need_bytes, 0);
                            }
                            missing_by_task[idx] = Some((ci, cand.expert_id, cand.task_need_bytes));
                            missing_count += 1;
                        }
                    }
                    if missing_count > 0 {
                        let t_fb = std::time::Instant::now();
                        let mut batch_order: Vec<(usize, usize, u32, usize)> =
                            Vec::with_capacity(missing_count);
                        let mut batch_reqs: Vec<(u32, &mut [u8])> =
                            Vec::with_capacity(missing_count);
                        let mut expected_total = 0usize;
                        for (task_idx, buf) in scratch.fallback_bufs.iter_mut().enumerate() {
                            if let Some((ci, eid, need)) = missing_by_task[task_idx] {
                                batch_order.push((ci, task_idx, eid, need));
                                batch_reqs.push((eid, &mut buf.as_mut_slice()[..need]));
                                expected_total = expected_total.saturating_add(need);
                            }
                        }
                        let batch_ok = match st
                            .source
                            .read_experts_fallback_batch(layer, &mut batch_reqs)
                        {
                            Ok(got) => got == expected_total,
                            Err(_) => false,
                        };
                        drop(batch_reqs);
                        if batch_ok {
                            *disk_fallbacks += missing_count as u32;
                            for &(ci, task_idx, _, _) in &batch_order {
                                blob_ptrs[ci] = Some(scratch.fallback_bufs[task_idx].as_ptr());
                            }
                        } else {
                            for &(ci, task_idx, eid, need) in &batch_order {
                                match st.source.acquire_expert(
                                    layer,
                                    eid,
                                    &mut scratch.legacy_fallback_bufs[task_idx],
                                ) {
                                    Ok(ExpertWeights::PinnedChunk { bytes, chunk_id }) => {
                                        pin_guard.chunk_ids.push(chunk_id);
                                        if bytes.len() >= need {
                                            blob_ptrs[ci] = Some(bytes.as_ptr());
                                        } else {
                                            if let Some(tp) = ctrl_tasks_ptr {
                                                unsafe {
                                                    (*tp.add(task_idx)).status = BELL_STATUS_ERROR
                                                };
                                            }
                                            *any_error = true;
                                        }
                                    }
                                    Ok(ExpertWeights::DiskFallback { len })
                                        if len >= need
                                            && scratch.legacy_fallback_bufs[task_idx].len()
                                                >= need =>
                                    {
                                        *disk_fallbacks += 1;
                                        blob_ptrs[ci] =
                                            Some(scratch.legacy_fallback_bufs[task_idx].as_ptr());
                                    }
                                    _ => {
                                        if let Some(tp) = ctrl_tasks_ptr {
                                            unsafe {
                                                (*tp.add(task_idx)).status = BELL_STATUS_ERROR
                                            };
                                        }
                                        *any_error = true;
                                    }
                                }
                            }
                        }
                        *disk_fallback_ns += t_fb.elapsed().as_nanos() as u64;
                    }
                } else {
                    for (ci, cand) in cands.iter().enumerate() {
                        let idx = cand.task_idx;
                        let t_fb = std::time::Instant::now();
                        match st.source.acquire_expert(
                            layer,
                            cand.expert_id,
                            &mut scratch.legacy_fallback_bufs[idx],
                        ) {
                            Ok(ExpertWeights::PinnedChunk { bytes, chunk_id }) => {
                                pin_guard.chunk_ids.push(chunk_id);
                                if bytes.len() < cand.task_need_bytes {
                                    if let Some(tp) = ctrl_tasks_ptr {
                                        unsafe { (*tp.add(idx)).status = BELL_STATUS_ERROR };
                                    }
                                    *any_error = true;
                                    continue;
                                }
                                blob_ptrs[ci] = Some(bytes.as_ptr());
                            }
                            Ok(ExpertWeights::DiskFallback { len }) => {
                                *disk_fallbacks += 1;
                                *disk_fallback_ns += t_fb.elapsed().as_nanos() as u64;
                                if len < cand.task_need_bytes
                                    || scratch.legacy_fallback_bufs[idx].len()
                                        < cand.task_need_bytes
                                {
                                    if let Some(tp) = ctrl_tasks_ptr {
                                        unsafe { (*tp.add(idx)).status = BELL_STATUS_ERROR };
                                    }
                                    *any_error = true;
                                    continue;
                                }
                                blob_ptrs[ci] = Some(scratch.legacy_fallback_bufs[idx].as_ptr());
                            }
                            Err(_) => {
                                if let Some(tp) = ctrl_tasks_ptr {
                                    unsafe { (*tp.add(idx)).status = BELL_STATUS_ERROR };
                                }
                                *any_error = true;
                            }
                        }
                    }
                }

                let payload_f32 = st.region.payload_ptr as *mut f32;
                for (ci, cand) in cands.iter().enumerate() {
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
                    let (gate_ptr, up_ptr, down_ptr) = match &st.expert_kind {
                        BellExpertKind::MxFp4Relu2 => (std::ptr::null(), blob_ptr, unsafe {
                            blob_ptr.add(down_off)
                        }),
                        BellExpertKind::SwigluQuant { .. } => {
                            (blob_ptr, unsafe { blob_ptr.add(up_off) }, unsafe {
                                blob_ptr.add(down_off)
                            })
                        }
                        BellExpertKind::Exl3Swiglu { .. } => {
                            (blob_ptr, std::ptr::null(), std::ptr::null())
                        }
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
                        exl3_blob_len: cand.task_need_bytes,
                        exl3_layout: cand.exl3_layout,
                        exl3_xh_gate_ptr: scratch.exl3_xh_gate_bufs[idx].as_mut_ptr(),
                        exl3_xsums_gate_ptr: scratch.exl3_xsums_gate_bufs[idx].as_mut_ptr(),
                        exl3_xh_up_ptr: scratch.exl3_xh_up_bufs[idx].as_mut_ptr(),
                        exl3_xsums_up_ptr: scratch.exl3_xsums_up_bufs[idx].as_mut_ptr(),
                        exl3_xh_down_ptr: scratch.exl3_xh_down_bufs[idx].as_mut_ptr(),
                        exl3_xsums_down_ptr: scratch.exl3_xsums_down_bufs[idx].as_mut_ptr(),
                    });
                }
            }

            if let Some(tasks_vec) = host_batch {
                let mut wave_cands: Vec<PendingBellCand> = Vec::with_capacity(MAX_BELL_TASKS);
                for wave in tasks_vec.chunks(MAX_BELL_TASKS) {
                    if any_error {
                        break;
                    }
                    let t_w_acq = std::time::Instant::now();
                    chunk_ids_scratch.clear();
                    scratch.active_tasks.clear();
                    wave_cands.clear();
                    let mut pin_guard = ChunkPinGuard {
                        source: st.source.as_ref(),
                        chunk_ids: &mut chunk_ids_scratch,
                    };
                    for (idx, task) in wave.iter().enumerate() {
                        let bc = task.batch_count as usize;
                        if bc == 0 {
                            continue;
                        }
                        let Some(batch_elems) = bc.checked_mul(latent_dim) else {
                            any_error = true;
                            continue;
                        };
                        let Some(lat_end) =
                            (task.lat_offset_elems as usize).checked_add(batch_elems)
                        else {
                            any_error = true;
                            continue;
                        };
                        let Some(out_end) =
                            (task.out_offset_elems as usize).checked_add(batch_elems)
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
                        let (task_need_bytes, exl3_layout) = match &st.expert_kind {
                            BellExpertKind::Exl3Swiglu { .. } => {
                                let Some(rc) = st
                                    .expert_kind
                                    .exl3_rate_class(layer as usize, task.expert_id as usize)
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
                        wave_cands.push(PendingBellCand {
                            task_idx: idx,
                            expert_id: task.expert_id,
                            batch_count: bc,
                            lat_offset_elems: task.lat_offset_elems as usize,
                            out_offset_elems: task.out_offset_elems as usize,
                            need_hidden,
                            task_need_bytes,
                            exl3_layout,
                            use_colmajor,
                            weight: task.weight,
                        });
                    }
                    acquire_candidates_into_active(
                        st,
                        layer,
                        latent_dim,
                        hidden_dim,
                        n_groups,
                        up_off,
                        down_off,
                        &wave_cands,
                        None,
                        &mut pin_guard,
                        &mut scratch,
                        &mut disk_fallbacks,
                        &mut disk_fallback_ns,
                        &mut any_error,
                    );
                    acquire_ns += t_w_acq.elapsed().as_nanos() as u64;
                    let wave_exec = scratch.active_tasks.len() as u32;
                    if wave_exec > 0 {
                        execute_wave(
                            st,
                            n_spawned,
                            n_total_threads,
                            latent_dim,
                            hidden_dim,
                            up_row_bytes,
                            down_row_bytes,
                            clamp,
                            &mut scratch,
                            &mut pack_ns,
                            &mut phase1_ns,
                        );
                        if st.wave_aborted.load(Ordering::Acquire)
                            || st.fatal_error.load(Ordering::Acquire)
                        {
                            any_error = true;
                        } else {
                            total_executed_cpu += wave_exec;
                        }
                        scratch.active_tasks.clear();
                    }
                    drop(pin_guard);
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

                let t_w_acq = std::time::Instant::now();
                chunk_ids_scratch.clear();
                scratch.active_tasks.clear();
                let mut wave_cands: Vec<PendingBellCand> = Vec::with_capacity(num_tasks);
                let mut pin_guard = ChunkPinGuard {
                    source: st.source.as_ref(),
                    chunk_ids: &mut chunk_ids_scratch,
                };

                for idx in 0..num_tasks {
                    let task = &mut ctrl.tasks[idx];
                    if any_error && st.fatal_error.load(Ordering::Acquire) {
                        task.status = BELL_STATUS_ERROR;
                        continue;
                    }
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

                    let (task_need_bytes, exl3_layout) = match &st.expert_kind {
                        BellExpertKind::Exl3Swiglu { .. } => {
                            let Some(rc) = st
                                .expert_kind
                                .exl3_rate_class(layer as usize, task.expert_id as usize)
                            else {
                                task.status = BELL_STATUS_ERROR;
                                any_error = true;
                                continue;
                            };
                            (rc.bytes, Some(rc.layout))
                        }
                        _ => (need_blob_bytes, None),
                    };
                    let use_colmajor = colmajor_fits
                        && (bell_colmajor || (task.flags & BELL_FLAG_DOWN_COLMAJOR) != 0);
                    wave_cands.push(PendingBellCand {
                        task_idx: idx,
                        expert_id: task.expert_id,
                        batch_count: bc,
                        lat_offset_elems: task.lat_offset_elems as usize,
                        out_offset_elems: task.out_offset_elems as usize,
                        need_hidden,
                        task_need_bytes,
                        exl3_layout,
                        use_colmajor,
                        weight: task.weight,
                    });
                }
                acquire_candidates_into_active(
                    st,
                    layer,
                    latent_dim,
                    hidden_dim,
                    n_groups,
                    up_off,
                    down_off,
                    &wave_cands,
                    Some(ctrl.tasks.as_mut_ptr()),
                    &mut pin_guard,
                    &mut scratch,
                    &mut disk_fallbacks,
                    &mut disk_fallback_ns,
                    &mut any_error,
                );
                acquire_ns = t_w_acq.elapsed().as_nanos() as u64;

                let candidate_exec = scratch.active_tasks.len() as u32;
                if !scratch.active_tasks.is_empty() {
                    execute_wave(
                        st,
                        n_spawned,
                        n_total_threads,
                        latent_dim,
                        hidden_dim,
                        up_row_bytes,
                        down_row_bytes,
                        clamp,
                        &mut scratch,
                        &mut pack_ns,
                        &mut phase1_ns,
                    );
                    if st.wave_aborted.load(Ordering::Acquire)
                        || st.fatal_error.load(Ordering::Acquire)
                    {
                        any_error = true;
                        for t in &scratch.active_tasks {
                            ctrl.tasks[t.task_idx].status = BELL_STATUS_ERROR;
                        }
                    } else {
                        total_executed_cpu = candidate_exec;
                        for t in &scratch.active_tasks {
                            ctrl.tasks[t.task_idx].status = BELL_STATUS_EXECUTED_CPU;
                        }
                    }
                    scratch.active_tasks.clear();
                }
                drop(pin_guard);
            }

            let executed_cpu = total_executed_cpu;
            if executed_cpu > 0 {
                let total_ns = t_dispatch.elapsed().as_nanos() as u64;
                let bytes = (executed_cpu as u64).saturating_mul(need_blob_bytes as u64);
                st.timing_dispatches.fetch_add(1, Ordering::Relaxed);
                st.timing_tasks
                    .fetch_add(executed_cpu as u64, Ordering::Relaxed);
                st.timing_bytes.fetch_add(bytes, Ordering::Relaxed);
                st.timing_busy_ns.fetch_add(total_ns, Ordering::Relaxed);
                st.timing_acquire_ns
                    .fetch_add(acquire_ns, Ordering::Relaxed);
                st.timing_pack_ns.fetch_add(pack_ns, Ordering::Relaxed);
                st.timing_phase1_ns.fetch_add(phase1_ns, Ordering::Relaxed);
            }

            ctrl.executed_cpu_count
                .store(executed_cpu, Ordering::Release);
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
                .fetch_add(executed_cpu as u64, Ordering::Relaxed);
            st.bypassed_gpu_tasks
                .fetch_add(bypassed_gpu as u64, Ordering::Relaxed);
            st.disk_fallbacks
                .fetch_add(disk_fallbacks as u64, Ordering::Relaxed);
            st.disk_fallback_ns
                .fetch_add(disk_fallback_ns, Ordering::Relaxed);
            let layer_idx = layer as usize;
            if layer_idx < 64 {
                if executed_cpu > 0 {
                    st.layer_cpu_tasks[layer_idx].fetch_add(executed_cpu as u64, Ordering::Relaxed);
                }
                if disk_fallbacks > 0 {
                    st.layer_disk_fallbacks[layer_idx]
                        .fetch_add(disk_fallbacks as u64, Ordering::Relaxed);
                    st.layer_disk_fallback_ns[layer_idx]
                        .fetch_add(disk_fallback_ns, Ordering::Relaxed);
                }
            }

            ctrl.done_seq.store(seq, Ordering::SeqCst);
            if st.done_waiter_sleeping.0.load(Ordering::SeqCst) > 0 {
                futex_wake_all(&ctrl.done_seq);
            }
        }));

        if dispatch_res.is_err() {
            abort_active_wave(st);
            wait_for_enrolled_workers_exit(st);
            unsafe {
                let _ = (*st.work.get()).take();
            }
            let ctrl = unsafe { st.region.ctrl_mut() };
            let num_tasks = (ctrl.num_tasks as usize).min(MAX_BELL_TASKS);
            for t in &mut ctrl.tasks[..num_tasks] {
                t.status = BELL_STATUS_ERROR;
            }
            ctrl.executed_cpu_count.store(0, Ordering::Release);
            ctrl.status.store(BELL_STATUS_ERROR, Ordering::Release);
            let prev_done = ctrl.done_seq.load(Ordering::Acquire);
            let next_done = if seq != prev_done {
                seq
            } else {
                prev_done.wrapping_add(1)
            };
            ctrl.done_seq.store(next_done, Ordering::SeqCst);
            futex_wake_all(&ctrl.done_seq);
        }
    }
}

pub struct MoeBell {
    cores: Vec<usize>,
    state: Arc<BellSharedState>,
    coordinator: Option<JoinHandle<()>>,
    workers: Vec<JoinHandle<()>>,
}

impl MoeBell {
    pub fn from_topology(
        topo: &CpuTopology,
        region: MappedBellRegion,
        source: Arc<dyn ExpertWeightSource>,
    ) -> Result<Self, CpuError> {
        Self::with_cores_and_kind(
            region,
            topo.moe_worker_cores(),
            MAX_UMWAIT_US,
            topo.umwait_max_time,
            source,
            BellExpertKind::MxFp4Relu2,
        )
    }

    pub fn from_topology_with_kind(
        topo: &CpuTopology,
        region: MappedBellRegion,
        source: Arc<dyn ExpertWeightSource>,
        expert_kind: BellExpertKind,
    ) -> Result<Self, CpuError> {
        Self::with_cores_and_kind(
            region,
            topo.moe_worker_cores(),
            MAX_UMWAIT_US,
            topo.umwait_max_time,
            source,
            expert_kind,
        )
    }

    pub fn with_cores(
        region: MappedBellRegion,
        cores: Vec<usize>,
        umwait_budget_us: u64,
        umwait_max_tsc: Option<u32>,
        source: Arc<dyn ExpertWeightSource>,
    ) -> Result<Self, CpuError> {
        Self::with_cores_and_kind(
            region,
            cores,
            umwait_budget_us,
            umwait_max_tsc,
            source,
            BellExpertKind::MxFp4Relu2,
        )
    }

    pub fn with_cores_and_kind(
        region: MappedBellRegion,
        cores: Vec<usize>,
        umwait_budget_us: u64,
        umwait_max_tsc: Option<u32>,
        source: Arc<dyn ExpertWeightSource>,
        expert_kind: BellExpertKind,
    ) -> Result<Self, CpuError> {
        region.validate()?;
        if let BellExpertKind::Exl3Swiglu {
            ref rate_classes,
            ref expert_buckets,
            experts_per_layer,
            ..
        } = expert_kind
        {
            if rate_classes.is_empty() || experts_per_layer == 0 {
                return Err(CpuError::InvalidDimensions(
                    "Exl3Swiglu requires non-empty rate_classes and experts_per_layer > 0".into(),
                ));
            }
            for rc in rate_classes {
                rc.validate()?;
            }
            for &b in expert_buckets.iter() {
                if (b as usize) >= rate_classes.len() {
                    return Err(CpuError::InvalidDimensions(format!(
                        "Exl3Swiglu bucket index {b} out of range {}",
                        rate_classes.len()
                    )));
                }
            }
        }
        unsafe {
            let ctrl = region.ctrl_mut();
            ctrl.doorbell.store(0, Ordering::SeqCst);
            ctrl.done_seq.store(0, Ordering::SeqCst);
            ctrl.stop.store(0, Ordering::SeqCst);
            ctrl.status.store(0, Ordering::SeqCst);
            ctrl.executed_cpu_count.store(0, Ordering::SeqCst);
            ctrl.bypassed_gpu_count.store(0, Ordering::SeqCst);
            ctrl.disk_fallback_count.store(0, Ordering::SeqCst);
        }

        let worker_cores = if cores.is_empty() {
            caldera_hal::allowed_cpu_set()
                .first()
                .copied()
                .map(|c| vec![c])
                .unwrap_or_else(|| vec![0])
        } else {
            cores
        };
        let n_workers = worker_cores.len();
        let mut worker_tids = Vec::with_capacity(n_workers);
        for _ in 0..n_workers {
            worker_tids.push(AtomicI32::new(0));
        }

        let state = Arc::new(BellSharedState {
            region,
            source,
            expert_kind,
            umwait_budget_us: umwait_budget_us.min(MAX_UMWAIT_US),
            umwait_max_tsc,
            down_colmajor: AtomicBool::new(false),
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
            fatal_error: AtomicBool::new(false),
            coordinator_exited: AtomicBool::new(false),
            #[cfg(test)]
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
            layer_disk_fallbacks: [const { AtomicU64::new(0) }; 64],
            layer_disk_fallback_ns: [const { AtomicU64::new(0) }; 64],
            layer_cpu_tasks: [const { AtomicU64::new(0) }; 64],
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
            host_tasks: Mutex::new(None),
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
                let loop_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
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
                            let mut wave_guard = WorkerWaveEnrollGuard {
                                st: &st,
                                finished_cleanly: false,
                            };
                            run_bell_worker_fused(&st, false);
                            wave_guard.finished_cleanly = true;
                        }
                    }
                }));
                if loop_res.is_err() {
                    abort_active_wave(&st);
                }
            }));
        }

        let coord_core = worker_cores.first().copied();
        let coord_st = Arc::clone(&state);
        let coordinator = thread::spawn(move || {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                run_coordinator_loop(&coord_st, coord_core, n_spawned);
            }));
        });

        let expected_ready = n_workers as u32;
        loop {
            let ready = state.ready_count.load(Ordering::Acquire);
            if ready >= expected_ready {
                break;
            }
            caldera_hal::futex_wait(&state.ready_count, ready);
        }

        Ok(Self {
            cores: worker_cores,
            state,
            coordinator: Some(coordinator),
            workers,
        })
    }

    pub fn set_down_colmajor(&self, enabled: bool) {
        self.state.down_colmajor.store(enabled, Ordering::Release);
    }

    pub fn is_down_colmajor(&self) -> bool {
        self.state.down_colmajor.load(Ordering::Acquire)
    }

    pub fn region(&self) -> MappedBellRegion {
        self.state.region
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

    pub fn doorbell_seq(&self) -> u32 {
        let ctrl = unsafe { self.state.region.ctrl() };
        ctrl.doorbell.load(Ordering::Acquire)
    }

    pub fn done_seq(&self) -> u32 {
        let ctrl = unsafe { self.state.region.ctrl() };
        ctrl.done_seq.load(Ordering::Acquire)
    }

    pub fn control_snapshot(&self) -> BellControlSnapshot {
        let ctrl = unsafe { self.state.region.ctrl() };
        ctrl.snapshot()
    }

    pub fn task_snapshot(&self, idx: usize) -> Option<BellExpertTask> {
        let ctrl = unsafe { self.state.region.ctrl() };
        ctrl.task(idx)
    }

    pub fn task_status(&self, idx: usize) -> Option<u32> {
        let ctrl = unsafe { self.state.region.ctrl() };
        ctrl.task_status(idx)
    }

    pub fn write_payload_f32(&self, elem_offset: usize, src: &[f32]) -> Result<(), CpuError> {
        let cap = self.state.region.payload_elems();
        let end = elem_offset
            .checked_add(src.len())
            .ok_or_else(|| CpuError::InvalidDimensions("payload write offset overflow".into()))?;
        if end > cap {
            return Err(CpuError::InvalidDimensions(format!(
                "payload write end {end} exceeds capacity {cap}"
            )));
        }
        unsafe {
            let dst = (self.state.region.payload_ptr as *mut f32).add(elem_offset);
            std::ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len());
        }
        Ok(())
    }

    pub fn read_payload_f32(&self, elem_offset: usize, dst: &mut [f32]) -> Result<(), CpuError> {
        let cap = self.state.region.payload_elems();
        let end = elem_offset
            .checked_add(dst.len())
            .ok_or_else(|| CpuError::InvalidDimensions("payload read offset overflow".into()))?;
        if end > cap {
            return Err(CpuError::InvalidDimensions(format!(
                "payload read end {end} exceeds capacity {cap}"
            )));
        }
        unsafe {
            let src = (self.state.region.payload_ptr as *const f32).add(elem_offset);
            std::ptr::copy_nonoverlapping(src, dst.as_mut_ptr(), dst.len());
        }
        Ok(())
    }

    pub fn wake_if_sleeping(&self) {
        self.state.wake_state.0.fetch_add(1, Ordering::SeqCst);
        if self.state.coordinator_sleeping.0.load(Ordering::SeqCst) > 0 {
            futex_wake_all(&self.state.wake_state.0);
            let ctrl = unsafe { self.state.region.ctrl() };
            futex_wake_all(&ctrl.doorbell);
        }
    }

    pub fn active_window_ref_count(&self) -> u32 {
        self.state.active_window_refs.0.load(Ordering::Acquire)
    }

    #[cfg(test)]
    pub(crate) fn inject_worker_panic_once(&self) {
        self.state
            .panic_next_worker_task
            .store(true, Ordering::SeqCst);
    }

    pub fn enter_active_window(&self) -> ActiveWindowGuard {
        let prev = self
            .state
            .active_window_refs
            .0
            .fetch_add(1, Ordering::SeqCst);
        if prev == 0 {
            self.state.wake_state.0.fetch_add(1, Ordering::SeqCst);
            if self.state.coordinator_sleeping.0.load(Ordering::SeqCst) > 0 {
                futex_wake_all(&self.state.wake_state.0);
                let ctrl = unsafe { self.state.region.ctrl() };
                futex_wake_all(&ctrl.doorbell);
            }
        }
        ActiveWindowGuard {
            state: Arc::clone(&self.state),
        }
    }

    pub fn pre_wake(&self) {
        self.state.wake_state.0.fetch_add(1, Ordering::SeqCst);
        if self.state.coordinator_sleeping.0.load(Ordering::SeqCst) > 0 {
            futex_wake_all(&self.state.wake_state.0);
            let ctrl = unsafe { self.state.region.ctrl() };
            futex_wake_all(&ctrl.doorbell);
        }
        if self.state.workers_sleeping.0.load(Ordering::SeqCst) > 0 {
            futex_wake_all(&self.state.work_epoch.0);
        }
    }

    pub fn ring(&self, seq: u32) {
        let ctrl = unsafe { self.state.region.ctrl() };
        ctrl.doorbell.store(seq, Ordering::SeqCst);
        self.state.wake_state.0.fetch_add(1, Ordering::SeqCst);
        if self.state.coordinator_sleeping.0.load(Ordering::SeqCst) > 0 {
            futex_wake_all(&self.state.wake_state.0);
            futex_wake_all(&ctrl.doorbell);
        }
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

    pub fn wait_done(&self, target_seq: u32) -> WaitOutcome {
        let ctrl = unsafe { self.state.region.ctrl() };
        let mut last_outcome = WaitOutcome::Immediate;
        let budget_us = if self.caller_shares_worker_core() {
            0
        } else {
            self.state.umwait_budget_us
        };
        loop {
            let cur = ctrl.done_seq.load(Ordering::Acquire);
            if cur == target_seq {
                return last_outcome;
            }
            if self.state.coordinator_exited.load(Ordering::Acquire) {
                ctrl.status.store(BELL_STATUS_ERROR, Ordering::Release);
                ctrl.done_seq.store(target_seq, Ordering::SeqCst);
                return last_outcome;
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

    pub fn dispatch_host_async(
        &self,
        layer: u32,
        latent_dim: u32,
        hidden_dim: u32,
        clamp: f32,
        tasks: Vec<BellExpertTask>,
        seq: u32,
    ) -> Result<(), CpuError> {
        unsafe {
            let ctrl = self.state.region.ctrl_mut();
            ctrl.layer = layer;
            ctrl.num_tasks = tasks.len().min(MAX_BELL_TASKS) as u32;
            ctrl.latent_dim = latent_dim;
            ctrl.hidden_dim = hidden_dim;
            ctrl.clamp = clamp;
        }
        if let Ok(mut guard) = self.state.host_tasks.lock() {
            *guard = Some(tasks);
        } else {
            return Err(CpuError::InvalidDimensions(
                "bell host_tasks mutex poisoned".into(),
            ));
        }
        self.ring(seq);
        Ok(())
    }

    pub fn dispatch_async(
        &self,
        layer: u32,
        latent_dim: u32,
        hidden_dim: u32,
        clamp: f32,
        tasks: &[BellExpertTask],
        seq: u32,
    ) -> Result<(), CpuError> {
        if tasks.len() > MAX_BELL_TASKS {
            return Err(CpuError::InvalidDimensions(format!(
                "bell tasks {} exceeds MAX_BELL_TASKS {}",
                tasks.len(),
                MAX_BELL_TASKS
            )));
        }
        unsafe {
            let ctrl = self.state.region.ctrl_mut();
            ctrl.layer = layer;
            ctrl.num_tasks = tasks.len() as u32;
            ctrl.latent_dim = latent_dim;
            ctrl.hidden_dim = hidden_dim;
            ctrl.clamp = clamp;
            for (i, t) in tasks.iter().enumerate() {
                ctrl.tasks[i] = *t;
                ctrl.tasks[i].status = BELL_STATUS_PENDING;
            }
        }
        self.ring(seq);
        Ok(())
    }

    pub fn dispatch_and_wait(
        &self,
        layer: u32,
        latent_dim: u32,
        hidden_dim: u32,
        clamp: f32,
        tasks: &[BellExpertTask],
        seq: u32,
    ) -> Result<BellDispatchSummary, CpuError> {
        self.dispatch_async(layer, latent_dim, hidden_dim, clamp, tasks, seq)?;
        self.wait_done(seq);
        let ctrl = unsafe { self.state.region.ctrl() };
        Ok(BellDispatchSummary {
            seq,
            executed_cpu: ctrl.executed_cpu_count.load(Ordering::Acquire),
            bypassed_gpu: ctrl.bypassed_gpu_count.load(Ordering::Acquire),
            disk_fallbacks: ctrl.disk_fallback_count.load(Ordering::Acquire),
            status: ctrl.status.load(Ordering::Acquire),
        })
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
        self.reset_layer_stats();
    }

    pub fn layer_stats(&self, num_layers: usize) -> Vec<BellLayerStats> {
        let mut out = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            if l < 64 {
                out.push(BellLayerStats {
                    disk_fallbacks: self.state.layer_disk_fallbacks[l].load(Ordering::Relaxed),
                    disk_fallback_ns: self.state.layer_disk_fallback_ns[l].load(Ordering::Relaxed),
                    cpu_tasks: self.state.layer_cpu_tasks[l].load(Ordering::Relaxed),
                });
            } else {
                out.push(BellLayerStats::default());
            }
        }
        out
    }

    pub fn reset_layer_stats(&self) {
        for l in 0..64 {
            self.state.layer_disk_fallbacks[l].store(0, Ordering::Relaxed);
            self.state.layer_disk_fallback_ns[l].store(0, Ordering::Relaxed);
            self.state.layer_cpu_tasks[l].store(0, Ordering::Relaxed);
        }
    }
}

pub struct ActiveWindowGuard {
    state: Arc<BellSharedState>,
}

impl Drop for ActiveWindowGuard {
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

impl Drop for MoeBell {
    fn drop(&mut self) {
        let ctrl = unsafe { self.state.region.ctrl() };
        ctrl.stop.store(1, Ordering::SeqCst);
        ctrl.doorbell.fetch_add(1, Ordering::SeqCst);
        self.state.wake_state.0.fetch_add(1, Ordering::SeqCst);
        futex_wake_all(&self.state.wake_state.0);
        futex_wake_all(&ctrl.doorbell);
        if let Some(coord) = self.coordinator.take() {
            let _ = coord.join();
        }
        self.state.stop.store(true, Ordering::SeqCst);
        self.state.work_epoch.0.fetch_add(1, Ordering::SeqCst);
        futex_wake_all(&self.state.work_epoch.0);
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}
