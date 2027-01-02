pub mod bell;
pub mod exl3;
pub mod gemm;
mod kernels;
pub mod pool;
pub mod shared_bell;
mod wait;

use caldera_hal::{CpuTopology, DType, futex_wake_all, pin_current_thread};
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use thiserror::Error;

pub use bell::{
    BELL_FLAG_ALLOW_MULTI_BATCH, BELL_FLAG_DOWN_COLMAJOR, BELL_FLAG_SHARED_EXPERT,
    BELL_STATUS_BYPASSED_GPU, BELL_STATUS_ERROR, BELL_STATUS_EXECUTED_CPU, BELL_STATUS_PENDING,
    BellControlBlock, BellControlSnapshot, BellDispatchSummary, BellExpertKind, BellExpertTask,
    BellLayerStats, BellStats, BellTimingStats, Exl3RateClassBell, MAX_BELL_TASKS,
    MappedBellRegion, OwnedBellRegion,
};
pub use exl3::{
    EXL3_HAD128_SCALE, EXL3_K_BIAS_F16, EXL3_K_INV_F16, EXL3_MAX_BATCH_N, EXL3_MUL1_MULT,
    Exl3ExpertLayoutDesc, Exl3MatLayoutDesc, Exl3SimdTier, exl3_align256, exl3_clamped_swiglu_f32,
    exl3_cpu_tier, exl3_expert_gate_up_bands_cpu, exl3_expert_gate_up_bands_with_tier,
    exl3_expert_swiglu_cpu, exl3_expert_swiglu_cpu_with_tier, exl3_expert_swiglu_scaled_cpu,
    exl3_k_inv, exl3_k_zero, exl3_mat_layout_desc, exl3_mul1_gemv_bands_cpu,
    exl3_mul1_gemv_bands_with_tier, exl3_mul1_gemv_cpu, exl3_mul1_gemv_cpu_with_tier,
    exl3_prepare_input_cpu, exl3_prepare_input_with_tier, exl3_tier_supported, exl3_tile_bytes_k2,
    exl3_trellis_bytes_k2, had128_scalar, is_valid_exl3_mul1_k2,
};
pub use gemm::{
    CpuGemmScratch, CpuWeightFormat, VarlenQuerySpec, cpu_add_inplace_f32,
    cpu_add_rmsnorm_batch_f32, cpu_gemm_batch_f32, cpu_gemm_batch_f32_with_scratch,
    cpu_gqa_attention_queries_f32, cpu_qknorm_rope_heads_f32, cpu_qknorm_rope_qkv_f32,
    cpu_rmsnorm_batch_f32, cpu_swiglu_gate_up_f32, cpu_swiglu_separate_f32, f32_axpy_simd,
    f32_bytes_dot, f32_bytes_dot_scalar, f32_dot_simd, iq4_nl_dot, iq4_nl_dot_scalar,
    precompute_rope_cos_sin_f32, rmsnorm_row_f32_simd,
};
pub use kernels::{
    CpuExpertFormat, MISTRAL5_EXPERT_BLOB_BYTES, MISTRAL5_EXPERT_DOWN_BYTES,
    MISTRAL5_EXPERT_UP_BYTES, MISTRAL5_MOE_CLAMP, MISTRAL5_MOE_HIDDEN_DIM, MISTRAL5_MOE_LATENT_DIM,
    MXFP4_BLOCK_BYTES, MXFP4_BLOCK_ELEMS, MXFP4_SPARSE_DOWN_MAX_DIM, Q4_K_BLOCK_BYTES,
    Q4_K_BLOCK_ELEMS, Q5_K_BLOCK_BYTES, Q5_K_BLOCK_ELEMS, Q6_K_BLOCK_BYTES, Q6_K_BLOCK_ELEMS,
    Q8_0_BLOCK_BYTES, Q8_0_BLOCK_ELEMS, bf16_dot, bf16_dot_avx2, bf16_dot_avx512, bf16_dot_scalar,
    bf16_to_f32, cpu_expert_dot, cpu_matvec_parallel, dequant_q4_k_row, dequant_q5_k_row,
    dequant_q6_k_row, dequant_q8_0_row, e8m0_to_f32, f16_dot, f16_dot_avx2, f16_dot_avx512,
    f16_dot_scalar, f16_to_f32, f32_to_bf16, f32_to_f16, has_avx512_bf16, has_avx512_vnni,
    has_avx512f, has_avxvnni, matvec_bf16_scalar, matvec_mxfp4_scalar, matvec_q8_0_scalar,
    mxfp4_dot, mxfp4_dot_avx2, mxfp4_dot_avx512, mxfp4_dot_avxvnni, mxfp4_dot_scalar,
    mxfp4_moe_expert_blob_colmajor_f32, mxfp4_moe_expert_blob_f32,
    mxfp4_moe_expert_colmajor_batch_f32, mxfp4_moe_expert_colmajor_f32, mxfp4_moe_expert_f32,
    mxfp4_moe_expert_f32_scalar, mxfp4_permute_down_colmajor, mxfp4_permute_down_colmajor_into,
    mxfp4_sparse_down_fits, mxfp4_unpermute_down_rowmajor, q4_k_dot, q4_k_dot_avx2,
    q4_k_dot_avx512, q4_k_dot_scalar, q5_k_dot, q5_k_dot_avx2, q5_k_dot_avx512, q5_k_dot_scalar,
    q6_k_dot, q6_k_dot_avx2, q6_k_dot_avx512, q6_k_dot_scalar, q8_0_dot, q8_0_dot_avx2,
    q8_0_dot_avx512, q8_0_dot_avxvnni, q8_0_dot_scalar, relu2_clamped, silu_f32,
    swiglu_moe_expert_f32, swiglu_moe_expert_f32_scalar,
};
pub use pool::CpuComputePool;
pub use shared_bell::{
    BellSourceId, BellSourceLayout, ExpertHostSource, FallbackExpertHostSource,
    SharedBellActiveWindowGuard, SharedBellClient, SharedMoeBell,
};
pub use wait::{
    MAX_UMWAIT_US, MWAITX_ECX_TIMER_ENABLE, UMWAIT_CTRL_C02, WaitOutcome, has_mwaitx, has_waitpkg,
    rdtsc, tsc_ticks_per_us, wait_until_ne_umwait_futex,
};

#[derive(Debug, Error)]
pub enum CpuError {
    #[error("invalid matvec dimensions: {0}")]
    InvalidDimensions(String),
}

pub struct MatvecJob<'a> {
    pub weights: &'a [u8],
    pub x: &'a [f32],
    pub out: &'a mut [f32],
    pub rows: usize,
    pub cols: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolStats {
    pub dispatches: u64,
    pub umwait_wakes: u64,
    pub futex_sleeps: u64,
    pub sleeping_workers: usize,
}

#[derive(Clone, Copy)]
enum KernelKind {
    MxFp4,
    Q8_0,
    Bf16,
}

#[derive(Clone, Copy)]
struct RawJob {
    weights_ptr: *const u8,
    x_ptr: *const f32,
    out_ptr: *mut f32,
    row_bytes: usize,
    rows: usize,
    cols: usize,
    row_offset: usize,
}

unsafe impl Send for RawJob {}
unsafe impl Sync for RawJob {}

struct ActiveBatch {
    kind: KernelKind,
    jobs: Vec<RawJob>,
    total_rows: usize,
    chunk_rows: usize,
}

unsafe impl Send for ActiveBatch {}
unsafe impl Sync for ActiveBatch {}

struct SharedPoolState {
    epoch: AtomicU32,
    done_epoch: AtomicU32,
    ready_workers: AtomicU32,
    pending_workers: AtomicU32,
    sleeping_workers: AtomicU32,
    caller_sleeping: AtomicU32,
    stop: AtomicBool,
    next_row: AtomicUsize,
    dispatches: AtomicU64,
    umwait_wakes: AtomicU64,
    futex_sleeps: AtomicU64,
    umwait_budget_us: u64,
    umwait_max_tsc: Option<u32>,
    worker_tids: Vec<AtomicI32>,
    task: UnsafeCell<Option<ActiveBatch>>,
}

unsafe impl Send for SharedPoolState {}
unsafe impl Sync for SharedPoolState {}

pub const fn should_run_on_cpu(batch_per_expert: usize, dtype: DType) -> bool {
    batch_per_expert == 1 && matches!(dtype, DType::MxFp4 | DType::Q8_0 | DType::Bf16)
}

fn current_tid() -> i32 {
    unsafe { libc::syscall(libc::SYS_gettid) as i32 }
}

fn run_batch_worker(st: &SharedPoolState) {
    let task_opt = unsafe { &*st.task.get() };
    let Some(batch) = task_opt.as_ref() else {
        return;
    };
    let total = batch.total_rows;
    let chunk = batch.chunk_rows;
    loop {
        let start = st.next_row.fetch_add(chunk, Ordering::Relaxed);
        if start >= total {
            break;
        }
        let end = (start + chunk).min(total);
        let mut job_idx = batch
            .jobs
            .partition_point(|j| j.row_offset + j.rows <= start);
        let mut g = start;
        while g < end && job_idx < batch.jobs.len() {
            let job = &batch.jobs[job_idx];
            let local_start = g - job.row_offset;
            let local_end = (end - job.row_offset).min(job.rows);
            let x = unsafe { std::slice::from_raw_parts(job.x_ptr, job.cols) };
            for r in local_start..local_end {
                let w = unsafe {
                    std::slice::from_raw_parts(
                        job.weights_ptr.add(r * job.row_bytes),
                        job.row_bytes,
                    )
                };
                let val = match batch.kind {
                    KernelKind::MxFp4 => mxfp4_dot(w, x),
                    KernelKind::Q8_0 => q8_0_dot(w, x),
                    KernelKind::Bf16 => bf16_dot(w, x),
                };
                unsafe {
                    *job.out_ptr.add(r) = val;
                }
            }
            g = job.row_offset + local_end;
            job_idx += 1;
        }
    }
}

pub struct CpuExpertPool {
    cores: Vec<usize>,
    state: Arc<SharedPoolState>,
    dispatch_lock: Mutex<()>,
    workers: Vec<JoinHandle<()>>,
}

impl CpuExpertPool {
    pub fn from_topology(topo: &CpuTopology) -> Self {
        let cores = topo.moe_worker_cores();
        Self::with_cores(cores, MAX_UMWAIT_US, topo.umwait_max_time)
    }

    pub fn with_cores(
        cores: Vec<usize>,
        umwait_budget_us: u64,
        umwait_max_tsc: Option<u32>,
    ) -> Self {
        let n = cores.len();
        let mut worker_tids = Vec::with_capacity(n);
        for _ in 0..n {
            worker_tids.push(AtomicI32::new(0));
        }
        let state = Arc::new(SharedPoolState {
            epoch: AtomicU32::new(0),
            done_epoch: AtomicU32::new(0),
            ready_workers: AtomicU32::new(0),
            pending_workers: AtomicU32::new(0),
            sleeping_workers: AtomicU32::new(0),
            caller_sleeping: AtomicU32::new(0),
            stop: AtomicBool::new(false),
            next_row: AtomicUsize::new(0),
            dispatches: AtomicU64::new(0),
            umwait_wakes: AtomicU64::new(0),
            futex_sleeps: AtomicU64::new(0),
            umwait_budget_us: umwait_budget_us.min(MAX_UMWAIT_US),
            umwait_max_tsc,
            worker_tids,
            task: UnsafeCell::new(None),
        });
        let mut workers = Vec::with_capacity(n);
        for (idx, &core_id) in cores.iter().enumerate() {
            let st = Arc::clone(&state);
            workers.push(thread::spawn(move || {
                struct PoolPendingGuard<'a> {
                    st: &'a SharedPoolState,
                    seen: u32,
                }
                impl Drop for PoolPendingGuard<'_> {
                    fn drop(&mut self) {
                        if self.st.pending_workers.fetch_sub(1, Ordering::AcqRel) == 1 {
                            self.st.done_epoch.store(self.seen, Ordering::SeqCst);
                            if self.st.caller_sleeping.load(Ordering::SeqCst) > 0 {
                                futex_wake_all(&self.st.done_epoch);
                            }
                        }
                    }
                }

                let _ = pin_current_thread(&[core_id]);
                st.worker_tids[idx].store(current_tid(), Ordering::Release);
                if st.ready_workers.fetch_add(1, Ordering::AcqRel) + 1 == n as u32 {
                    futex_wake_all(&st.ready_workers);
                }
                let mut seen = 0u32;
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    loop {
                        let outcome = wait_until_ne_umwait_futex(
                            &st.epoch,
                            seen,
                            Some(&st.sleeping_workers),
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
                        seen = st.epoch.load(Ordering::Acquire);
                        let _pending_guard = PoolPendingGuard { st: &st, seen };
                        run_batch_worker(&st);
                    }
                }));
            }));
        }
        loop {
            let ready = state.ready_workers.load(Ordering::Acquire);
            if ready >= n as u32 {
                break;
            }
            caldera_hal::futex_wait(&state.ready_workers, ready);
        }
        Self {
            cores,
            state,
            dispatch_lock: Mutex::new(()),
            workers,
        }
    }

    pub fn worker_count(&self) -> usize {
        self.cores.len()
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

    pub fn sleeping_workers(&self) -> usize {
        self.state.sleeping_workers.load(Ordering::Acquire) as usize
    }

    pub fn stats(&self) -> PoolStats {
        PoolStats {
            dispatches: self.state.dispatches.load(Ordering::Relaxed),
            umwait_wakes: self.state.umwait_wakes.load(Ordering::Relaxed),
            futex_sleeps: self.state.futex_sleeps.load(Ordering::Relaxed),
            sleeping_workers: self.sleeping_workers(),
        }
    }

    pub fn matvec_mxfp4(
        &self,
        weights: &[u8],
        x: &[f32],
        out: &mut [f32],
        rows: usize,
        cols: usize,
    ) -> Result<(), CpuError> {
        let mut jobs = [MatvecJob {
            weights,
            x,
            out,
            rows,
            cols,
        }];
        self.matvec_mxfp4_batch(&mut jobs)
    }

    pub fn matvec_q8_0(
        &self,
        weights: &[u8],
        x: &[f32],
        out: &mut [f32],
        rows: usize,
        cols: usize,
    ) -> Result<(), CpuError> {
        let mut jobs = [MatvecJob {
            weights,
            x,
            out,
            rows,
            cols,
        }];
        self.matvec_q8_0_batch(&mut jobs)
    }

    pub fn matvec_bf16(
        &self,
        weights: &[u8],
        x: &[f32],
        out: &mut [f32],
        rows: usize,
        cols: usize,
    ) -> Result<(), CpuError> {
        let mut jobs = [MatvecJob {
            weights,
            x,
            out,
            rows,
            cols,
        }];
        self.matvec_bf16_batch(&mut jobs)
    }

    pub fn matvec_mxfp4_batch(&self, jobs: &mut [MatvecJob<'_>]) -> Result<(), CpuError> {
        self.dispatch_batch(KernelKind::MxFp4, jobs)
    }

    pub fn matvec_q8_0_batch(&self, jobs: &mut [MatvecJob<'_>]) -> Result<(), CpuError> {
        self.dispatch_batch(KernelKind::Q8_0, jobs)
    }

    pub fn matvec_bf16_batch(&self, jobs: &mut [MatvecJob<'_>]) -> Result<(), CpuError> {
        self.dispatch_batch(KernelKind::Bf16, jobs)
    }

    fn dispatch_batch(&self, kind: KernelKind, jobs: &mut [MatvecJob<'_>]) -> Result<(), CpuError> {
        let mut raw_jobs = Vec::with_capacity(jobs.len());
        let mut total_rows = 0usize;
        for job in jobs.iter_mut() {
            let row_bytes = match kind {
                KernelKind::MxFp4 => {
                    if !job.cols.is_multiple_of(MXFP4_BLOCK_ELEMS) {
                        return Err(CpuError::InvalidDimensions(format!(
                            "mxfp4 cols {} must be a multiple of {}",
                            job.cols, MXFP4_BLOCK_ELEMS
                        )));
                    }
                    (job.cols / MXFP4_BLOCK_ELEMS) * MXFP4_BLOCK_BYTES
                }
                KernelKind::Q8_0 => {
                    if !job.cols.is_multiple_of(Q8_0_BLOCK_ELEMS) {
                        return Err(CpuError::InvalidDimensions(format!(
                            "q8_0 cols {} must be a multiple of {}",
                            job.cols, Q8_0_BLOCK_ELEMS
                        )));
                    }
                    (job.cols / Q8_0_BLOCK_ELEMS) * Q8_0_BLOCK_BYTES
                }
                KernelKind::Bf16 => job.cols.checked_mul(2).ok_or_else(|| {
                    CpuError::InvalidDimensions("bf16 row bytes overflow".to_string())
                })?,
            };
            let expected_weights = job.rows.checked_mul(row_bytes).ok_or_else(|| {
                CpuError::InvalidDimensions("weight matrix size overflow".to_string())
            })?;
            if job.x.len() != job.cols
                || job.out.len() != job.rows
                || job.weights.len() != expected_weights
            {
                return Err(CpuError::InvalidDimensions(format!(
                    "shape mismatch: rows={} cols={} weights={} (expected {}) x={} out={}",
                    job.rows,
                    job.cols,
                    job.weights.len(),
                    expected_weights,
                    job.x.len(),
                    job.out.len()
                )));
            }
            if job.rows > 0 {
                raw_jobs.push(RawJob {
                    weights_ptr: job.weights.as_ptr(),
                    x_ptr: job.x.as_ptr(),
                    out_ptr: job.out.as_mut_ptr(),
                    row_bytes,
                    rows: job.rows,
                    cols: job.cols,
                    row_offset: total_rows,
                });
                total_rows += job.rows;
            }
        }
        if total_rows == 0 {
            return Ok(());
        }

        let _guard = self.dispatch_lock.lock().unwrap();
        let n_workers = self.workers.len();
        if n_workers == 0 {
            let batch = ActiveBatch {
                kind,
                jobs: raw_jobs,
                total_rows,
                chunk_rows: total_rows,
            };
            unsafe {
                *self.state.task.get() = Some(batch);
            }
            self.state.next_row.store(0, Ordering::Relaxed);
            run_batch_worker(&self.state);
            unsafe {
                *self.state.task.get() = None;
            }
            self.state.dispatches.fetch_add(1, Ordering::Relaxed);
            return Ok(());
        }

        let chunk_rows = (total_rows / (n_workers * 4)).clamp(1, 32);
        let batch = ActiveBatch {
            kind,
            jobs: raw_jobs,
            total_rows,
            chunk_rows,
        };
        unsafe {
            *self.state.task.get() = Some(batch);
        }
        self.state.next_row.store(0, Ordering::Relaxed);
        self.state
            .pending_workers
            .store(n_workers as u32, Ordering::Release);
        let prev_epoch = self.state.epoch.load(Ordering::Relaxed);
        let target_epoch = prev_epoch.wrapping_add(1);
        self.state.epoch.store(target_epoch, Ordering::SeqCst);
        if self.state.sleeping_workers.load(Ordering::SeqCst) > 0 {
            futex_wake_all(&self.state.epoch);
        }

        while self.state.done_epoch.load(Ordering::Acquire) != target_epoch {
            wait_until_ne_umwait_futex(
                &self.state.done_epoch,
                prev_epoch,
                Some(&self.state.caller_sleeping),
                self.state.umwait_budget_us,
                self.state.umwait_max_tsc,
            );
        }

        unsafe {
            *self.state.task.get() = None;
        }
        self.state.dispatches.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

impl Drop for CpuExpertPool {
    fn drop(&mut self) {
        self.state.stop.store(true, Ordering::SeqCst);
        self.state.epoch.fetch_add(1, Ordering::SeqCst);
        futex_wake_all(&self.state.epoch);
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use caldera_hal::HardwareCaps;
    use std::fs;
    use std::time::Duration;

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

    fn make_q8_0_matrix(rows: usize, cols: usize, seed: usize) -> Vec<u8> {
        let blocks_per_row = cols / Q8_0_BLOCK_ELEMS;
        let row_bytes = blocks_per_row * Q8_0_BLOCK_BYTES;
        let mut weights = vec![0u8; rows * row_bytes];
        for r in 0..rows {
            for b in 0..blocks_per_row {
                let base = r * row_bytes + b * Q8_0_BLOCK_BYTES;
                let scale = 0.015 * (1.0 + ((r + b + seed) % 9) as f32 * 0.25);
                let d_bits = f32_to_f16(scale).to_le_bytes();
                weights[base] = d_bits[0];
                weights[base + 1] = d_bits[1];
                for i in 0..Q8_0_BLOCK_ELEMS {
                    let v = (((r * 19 + b * 29 + i * 13 + seed) % 251) as i32) - 125;
                    weights[base + 2 + i] = (v as i8) as u8;
                }
            }
        }
        weights
    }

    fn make_bf16_matrix(rows: usize, cols: usize, seed: usize) -> Vec<u8> {
        let mut weights = vec![0u8; rows * cols * 2];
        for r in 0..rows {
            for c in 0..cols {
                let v = (((r * 7 + c * 11 + seed) % 41) as f32 - 20.0) * 0.03125;
                let b = f32_to_bf16(v).to_le_bytes();
                let idx = (r * cols + c) * 2;
                weights[idx] = b[0];
                weights[idx + 1] = b[1];
            }
        }
        weights
    }

    fn make_input(cols: usize, seed: usize) -> Vec<f32> {
        (0..cols)
            .map(|i| (((i * 17 + seed) % 23) as f32 - 11.0) * 0.0625)
            .collect()
    }

    #[test]
    fn avx2_mxfp4_matches_scalar_reference() {
        let cols = 2048usize;
        let blocks = make_mxfp4_matrix(1, cols, 0);
        let x = make_input(cols, 1);
        let ref_val = mxfp4_dot_scalar(&blocks, &x);
        let fast_val = mxfp4_dot(&blocks, &x);
        assert!(
            (ref_val - fast_val).abs() < 1e-4,
            "mxfp4 ref={} fast={}",
            ref_val,
            fast_val
        );
    }

    #[test]
    fn avx2_q8_0_matches_scalar_reference() {
        let cols = 2048usize;
        let blocks = make_q8_0_matrix(1, cols, 3);
        let x = make_input(cols, 5);
        let ref_val = q8_0_dot_scalar(&blocks, &x);
        let fast_val = q8_0_dot(&blocks, &x);
        assert!(
            (ref_val - fast_val).abs() < 1e-4,
            "q8_0 ref={} fast={}",
            ref_val,
            fast_val
        );
    }

    #[test]
    fn avx2_bf16_matches_scalar_reference_including_tail() {
        for cols in [7usize, 15, 16, 31, 32, 1024, 1037] {
            let weights = make_bf16_matrix(1, cols, cols);
            let x = make_input(cols, cols + 1);
            let ref_val = bf16_dot_scalar(&weights, &x);
            let fast_val = bf16_dot(&weights, &x);
            assert!(
                (ref_val - fast_val).abs() < 1e-4,
                "bf16 cols={} ref={} fast={}",
                cols,
                ref_val,
                fast_val
            );
        }
    }

    #[test]
    fn f16_and_bf16_edge_values() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert!(f16_to_f32(0x8000).is_sign_negative());
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xbc00), -1.0);
        assert!((f16_to_f32(0x0001) - 2.0f32.powi(-24)).abs() < 1e-12);
        assert!(f16_to_f32(0x7c00).is_infinite());
        assert!(f16_to_f32(0x7e00).is_nan());
        assert_eq!(bf16_to_f32(f32_to_bf16(1.5)), 1.5);
        assert_eq!(bf16_to_f32(f32_to_bf16(-3.25)), -3.25);
    }

    #[test]
    fn pool_multithreaded_matvec_parity_and_futex_idle_sleep() {
        let caps = HardwareCaps::detect();
        let pool = CpuExpertPool::from_topology(&caps.cpu);
        assert_eq!(pool.cores(), caps.cpu.moe_worker_cores().as_slice());
        assert_eq!(pool.worker_count(), caps.cpu.moe_worker_cores().len());

        let rows_a = 128usize;
        let rows_b = 96usize;
        let cols = 512usize;
        let x_a = make_input(cols, 11);
        let x_b = make_input(cols, 23);

        let w_mx_a = make_mxfp4_matrix(rows_a, cols, 1);
        let w_mx_b = make_mxfp4_matrix(rows_b, cols, 2);
        let mut ref_mx_a = vec![0.0f32; rows_a];
        let mut ref_mx_b = vec![0.0f32; rows_b];
        matvec_mxfp4_scalar(&w_mx_a, &x_a, &mut ref_mx_a, rows_a, cols).unwrap();
        matvec_mxfp4_scalar(&w_mx_b, &x_b, &mut ref_mx_b, rows_b, cols).unwrap();
        let mut out_mx_a = vec![0.0f32; rows_a];
        let mut out_mx_b = vec![0.0f32; rows_b];
        pool.matvec_mxfp4_batch(&mut [
            MatvecJob {
                weights: &w_mx_a,
                x: &x_a,
                out: &mut out_mx_a,
                rows: rows_a,
                cols,
            },
            MatvecJob {
                weights: &w_mx_b,
                x: &x_b,
                out: &mut out_mx_b,
                rows: rows_b,
                cols,
            },
        ])
        .unwrap();
        for (a, b) in ref_mx_a.iter().zip(out_mx_a.iter()) {
            assert!((a - b).abs() < 1e-4, "mxfp4 batch A ref={a} got={b}");
        }
        for (a, b) in ref_mx_b.iter().zip(out_mx_b.iter()) {
            assert!((a - b).abs() < 1e-4, "mxfp4 batch B ref={a} got={b}");
        }

        let w_q8_a = make_q8_0_matrix(rows_a, cols, 5);
        let w_q8_b = make_q8_0_matrix(rows_b, cols, 6);
        let mut ref_q8_a = vec![0.0f32; rows_a];
        let mut ref_q8_b = vec![0.0f32; rows_b];
        matvec_q8_0_scalar(&w_q8_a, &x_a, &mut ref_q8_a, rows_a, cols).unwrap();
        matvec_q8_0_scalar(&w_q8_b, &x_b, &mut ref_q8_b, rows_b, cols).unwrap();
        let mut out_q8_a = vec![0.0f32; rows_a];
        let mut out_q8_b = vec![0.0f32; rows_b];
        pool.matvec_q8_0_batch(&mut [
            MatvecJob {
                weights: &w_q8_a,
                x: &x_a,
                out: &mut out_q8_a,
                rows: rows_a,
                cols,
            },
            MatvecJob {
                weights: &w_q8_b,
                x: &x_b,
                out: &mut out_q8_b,
                rows: rows_b,
                cols,
            },
        ])
        .unwrap();
        for (a, b) in ref_q8_a.iter().zip(out_q8_a.iter()) {
            assert!((a - b).abs() < 1e-4, "q8_0 batch A ref={a} got={b}");
        }
        for (a, b) in ref_q8_b.iter().zip(out_q8_b.iter()) {
            assert!((a - b).abs() < 1e-4, "q8_0 batch B ref={a} got={b}");
        }

        let bf_cols = 519usize;
        let x_bf_a = make_input(bf_cols, 31);
        let x_bf_b = make_input(bf_cols, 37);
        let w_bf_a = make_bf16_matrix(rows_a, bf_cols, 9);
        let w_bf_b = make_bf16_matrix(rows_b, bf_cols, 10);
        let mut ref_bf_a = vec![0.0f32; rows_a];
        let mut ref_bf_b = vec![0.0f32; rows_b];
        matvec_bf16_scalar(&w_bf_a, &x_bf_a, &mut ref_bf_a, rows_a, bf_cols).unwrap();
        matvec_bf16_scalar(&w_bf_b, &x_bf_b, &mut ref_bf_b, rows_b, bf_cols).unwrap();
        let mut out_bf_a = vec![0.0f32; rows_a];
        let mut out_bf_b = vec![0.0f32; rows_b];
        pool.matvec_bf16_batch(&mut [
            MatvecJob {
                weights: &w_bf_a,
                x: &x_bf_a,
                out: &mut out_bf_a,
                rows: rows_a,
                cols: bf_cols,
            },
            MatvecJob {
                weights: &w_bf_b,
                x: &x_bf_b,
                out: &mut out_bf_b,
                rows: rows_b,
                cols: bf_cols,
            },
        ])
        .unwrap();
        for (a, b) in ref_bf_a.iter().zip(out_bf_a.iter()) {
            assert!((a - b).abs() < 1e-4, "bf16 batch A ref={a} got={b}");
        }
        for (a, b) in ref_bf_b.iter().zip(out_bf_b.iter()) {
            assert!((a - b).abs() < 1e-4, "bf16 batch B ref={a} got={b}");
        }

        let deadline = std::time::Instant::now() + Duration::from_millis(250);
        while pool.sleeping_workers() < pool.worker_count() {
            assert!(
                std::time::Instant::now() < deadline,
                "workers failed to escalate to futex sleep: {}/{}",
                pool.sleeping_workers(),
                pool.worker_count()
            );
            thread::sleep(Duration::from_millis(2));
        }
        thread::sleep(Duration::from_millis(10));
        assert_eq!(pool.sleeping_workers(), pool.worker_count());

        for tid in pool.worker_tids() {
            assert!(tid > 0);
            let stat = fs::read_to_string(format!("/proc/self/task/{tid}/stat")).unwrap();
            let after = stat.rsplit_once(')').unwrap().1;
            let state = after.split_whitespace().next().unwrap();
            assert_eq!(state, "S", "worker tid {tid} expected sleeping state S");
            if let Ok(wchan) = fs::read_to_string(format!("/proc/self/task/{tid}/wchan")) {
                let w = wchan.trim();
                if !w.is_empty() && w != "0" {
                    assert!(
                        w.contains("futex"),
                        "worker tid {tid} expected futex wchan, got {w}"
                    );
                }
            }
        }

        let mut out_after_sleep = vec![0.0f32; rows_a];
        pool.matvec_mxfp4(&w_mx_a, &x_a, &mut out_after_sleep, rows_a, cols)
            .unwrap();
        for (a, b) in ref_mx_a.iter().zip(out_after_sleep.iter()) {
            assert!((a - b).abs() < 1e-4);
        }
        let stats = pool.stats();
        assert_eq!(stats.dispatches, 4);
        assert!(stats.futex_sleeps >= pool.worker_count() as u64);
    }

    #[test]
    fn umwait_fast_wake_and_futex_escalation() {
        assert!(tsc_ticks_per_us() >= 100);
        let atom = Arc::new(AtomicU32::new(0));
        let sleeping = Arc::new(AtomicU32::new(0));
        let a2 = Arc::clone(&atom);
        let s2 = Arc::clone(&sleeping);
        let waiter = thread::spawn(move || {
            wait_until_ne_umwait_futex(&a2, 0, Some(&s2), MAX_UMWAIT_US, None)
        });
        thread::sleep(Duration::from_millis(15));
        assert_eq!(sleeping.load(Ordering::Acquire), 1);
        atom.store(1, Ordering::SeqCst);
        futex_wake_all(&atom);
        assert_eq!(waiter.join().unwrap(), WaitOutcome::Futex);

        if has_waitpkg() {
            let fast_pool = CpuExpertPool::with_cores(vec![0, 1], MAX_UMWAIT_US, None);
            let cols = 64usize;
            let rows = 8usize;
            let w = make_mxfp4_matrix(rows, cols, 4);
            let x = make_input(cols, 4);
            let mut out = vec![0.0f32; rows];
            for _ in 0..32 {
                fast_pool
                    .matvec_mxfp4(&w, &x, &mut out, rows, cols)
                    .unwrap();
            }
            let st = fast_pool.stats();
            assert_eq!(st.dispatches, 32);
            assert!(st.umwait_wakes > 0 || st.futex_sleeps > 0);
        }
    }

    #[test]
    fn invalid_dimensions_empty_jobs_and_zero_worker_fallback() {
        let pool = CpuExpertPool::with_cores(vec![], MAX_UMWAIT_US, None);
        assert_eq!(pool.worker_count(), 0);

        let mut empty_out = Vec::new();
        assert!(pool.matvec_mxfp4(&[], &[], &mut empty_out, 0, 0).is_ok());
        assert!(pool.matvec_mxfp4_batch(&mut []).is_ok());

        let bad_x = vec![0.0f32; 30];
        let mut out = vec![0.0f32; 1];
        assert!(matches!(
            pool.matvec_mxfp4(&[0u8; 17], &bad_x, &mut out, 1, 30),
            Err(CpuError::InvalidDimensions(_))
        ));
        assert!(matches!(
            pool.matvec_q8_0(&[0u8; 34], &bad_x, &mut out, 1, 30),
            Err(CpuError::InvalidDimensions(_))
        ));
        assert!(matches!(
            pool.matvec_bf16(&[0u8; 4], &bad_x, &mut out, 1, 30),
            Err(CpuError::InvalidDimensions(_))
        ));

        let cols = 64usize;
        let rows = 16usize;
        let x = make_input(cols, 7);
        let w = make_q8_0_matrix(rows, cols, 9);
        let mut ref_out = vec![0.0f32; rows];
        let mut got_out = vec![0.0f32; rows];
        matvec_q8_0_scalar(&w, &x, &mut ref_out, rows, cols).unwrap();
        pool.matvec_q8_0(&w, &x, &mut got_out, rows, cols).unwrap();
        for (a, b) in ref_out.iter().zip(got_out.iter()) {
            assert!((a - b).abs() < 1e-4);
        }
    }

    #[test]
    fn e8m0_edges_and_should_run_on_cpu_policy() {
        assert_eq!(e8m0_to_f32(0), 2.0f32.powi(-127));
        assert_eq!(e8m0_to_f32(127), 1.0);
        assert!(e8m0_to_f32(255).is_nan());
        assert!(should_run_on_cpu(1, DType::MxFp4));
        assert!(should_run_on_cpu(1, DType::Q8_0));
        assert!(should_run_on_cpu(1, DType::Bf16));
        assert!(!should_run_on_cpu(2, DType::MxFp4));
        assert!(!should_run_on_cpu(1, DType::Fp8E4m3));
    }

    #[test]
    fn avx2_and_avxvnni_dot_and_fused_moe_match_scalar_under_1e4() {
        let cols = 2048usize;
        let mx = make_mxfp4_matrix(1, cols, 13);
        let q8 = make_q8_0_matrix(1, cols, 17);
        let x = make_input(cols, 19);

        let mx_ref = mxfp4_dot_scalar(&mx, &x);
        if let Some(v) = mxfp4_dot_avx2(&mx, &x) {
            assert!((mx_ref - v).abs() < 1e-4, "avx2 mx ref={mx_ref} got={v}");
        }
        if let Some(v) = mxfp4_dot_avxvnni(&mx, &x) {
            assert!((mx_ref - v).abs() < 1e-4, "avxvnni mx ref={mx_ref} got={v}");
        }

        let q8_ref = q8_0_dot_scalar(&q8, &x);
        if let Some(v) = q8_0_dot_avx2(&q8, &x) {
            assert!((q8_ref - v).abs() < 1e-4, "avx2 q8 ref={q8_ref} got={v}");
        }
        if let Some(v) = q8_0_dot_avxvnni(&q8, &x) {
            assert!((q8_ref - v).abs() < 1e-4, "avxvnni q8 ref={q8_ref} got={v}");
        }

        let lat = make_input(MISTRAL5_MOE_LATENT_DIM, 29);
        let up = make_mxfp4_matrix(MISTRAL5_MOE_HIDDEN_DIM, MISTRAL5_MOE_LATENT_DIM, 3);
        let down = make_mxfp4_matrix(MISTRAL5_MOE_LATENT_DIM, MISTRAL5_MOE_HIDDEN_DIM, 7);
        let mut blob = Vec::with_capacity(MISTRAL5_EXPERT_BLOB_BYTES);
        blob.extend_from_slice(&up);
        blob.extend_from_slice(&down);
        assert_eq!(blob.len(), MISTRAL5_EXPERT_BLOB_BYTES);

        let mut ref_out = vec![0.0f32; MISTRAL5_MOE_LATENT_DIM];
        let mut fast_out = vec![0.0f32; MISTRAL5_MOE_LATENT_DIM];
        mxfp4_moe_expert_f32_scalar(
            &up,
            &down,
            &lat,
            &mut ref_out,
            MISTRAL5_MOE_LATENT_DIM,
            MISTRAL5_MOE_HIDDEN_DIM,
            MISTRAL5_MOE_CLAMP,
        )
        .unwrap();
        mxfp4_moe_expert_blob_f32(&blob, &lat, &mut fast_out).unwrap();
        for (i, (a, b)) in ref_out.iter().zip(fast_out.iter()).enumerate() {
            let tol = 1e-4 * (1.0 + a.abs());
            assert!(
                (a - b).abs() < tol,
                "fused moe expert idx={i} ref={a} fast={b} tol={tol}"
            );
        }

        let mut unit_up = up;
        for b in 0..(MISTRAL5_MOE_HIDDEN_DIM * (MISTRAL5_MOE_LATENT_DIM / MXFP4_BLOCK_ELEMS)) {
            unit_up[b * MXFP4_BLOCK_BYTES] = 121 + (b % 4) as u8;
        }
        let mut unit_down = down;
        for b in 0..(MISTRAL5_MOE_LATENT_DIM * (MISTRAL5_MOE_HIDDEN_DIM / MXFP4_BLOCK_ELEMS)) {
            unit_down[b * MXFP4_BLOCK_BYTES] = 120 + (b % 4) as u8;
        }
        let mut unit_blob = Vec::with_capacity(MISTRAL5_EXPERT_BLOB_BYTES);
        unit_blob.extend_from_slice(&unit_up);
        unit_blob.extend_from_slice(&unit_down);
        let mut unit_ref = vec![0.0f32; MISTRAL5_MOE_LATENT_DIM];
        let mut unit_fast = vec![0.0f32; MISTRAL5_MOE_LATENT_DIM];
        mxfp4_moe_expert_f32_scalar(
            &unit_up,
            &unit_down,
            &lat,
            &mut unit_ref,
            MISTRAL5_MOE_LATENT_DIM,
            MISTRAL5_MOE_HIDDEN_DIM,
            MISTRAL5_MOE_CLAMP,
        )
        .unwrap();
        mxfp4_moe_expert_blob_f32(&unit_blob, &lat, &mut unit_fast).unwrap();
        for (i, (a, b)) in unit_ref.iter().zip(unit_fast.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-4,
                "unit fused moe expert idx={i} ref={a} fast={b}"
            );
        }
    }

    type TestChunkFn = Box<dyn Fn(usize, &mut dyn FnMut(&[u8])) -> bool + Send + Sync>;
    type TestFallbackFn =
        Box<dyn Fn(usize, usize, &mut [u8]) -> Result<usize, CpuError> + Send + Sync>;
    type TestBatchFallbackFn =
        Box<dyn Fn(usize, &mut [(usize, &mut [u8])]) -> Result<usize, CpuError> + Send + Sync>;

    struct TestBellHostSource {
        with_chunk: TestChunkFn,
        fallback: TestFallbackFn,
        batch_fallback: Option<TestBatchFallbackFn>,
    }

    impl TestBellHostSource {
        fn new<C, F>(with_chunk: C, fallback: F) -> Self
        where
            C: Fn(usize, &mut dyn FnMut(&[u8])) -> bool + Send + Sync + 'static,
            F: Fn(usize, usize, &mut [u8]) -> Result<usize, CpuError> + Send + Sync + 'static,
        {
            Self {
                with_chunk: Box::new(with_chunk),
                fallback: Box::new(fallback),
                batch_fallback: None,
            }
        }

        fn with_batch<C, F, B>(with_chunk: C, fallback: F, batch_fallback: B) -> Self
        where
            C: Fn(usize, &mut dyn FnMut(&[u8])) -> bool + Send + Sync + 'static,
            F: Fn(usize, usize, &mut [u8]) -> Result<usize, CpuError> + Send + Sync + 'static,
            B: Fn(usize, &mut [(usize, &mut [u8])]) -> Result<usize, CpuError>
                + Send
                + Sync
                + 'static,
        {
            Self {
                with_chunk: Box::new(with_chunk),
                fallback: Box::new(fallback),
                batch_fallback: Some(Box::new(batch_fallback)),
            }
        }
    }

    impl ExpertHostSource for TestBellHostSource {
        fn with_chunk_bytes(&self, chunk_idx: usize, f: &mut dyn FnMut(&[u8])) -> bool {
            (self.with_chunk)(chunk_idx, f)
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

    #[test]
    fn moebell_zero_copy_pin_disk_fallback_and_be_ge_2_bypass() {
        let caps = HardwareCaps::detect();
        let latent_dim = 128usize;
        let hidden_dim = 256usize;
        let up_bytes = hidden_dim * (latent_dim / MXFP4_BLOCK_ELEMS) * MXFP4_BLOCK_BYTES;
        let down_bytes = latent_dim * (hidden_dim / MXFP4_BLOCK_ELEMS) * MXFP4_BLOCK_BYTES;
        let blob_bytes = up_bytes + down_bytes;
        let experts_per_layer = 10usize;

        let make_blob = |seed: usize| -> Vec<u8> {
            let mut b = make_mxfp4_matrix(hidden_dim, latent_dim, seed);
            b.extend_from_slice(&make_mxfp4_matrix(latent_dim, hidden_dim, seed + 1));
            b
        };

        let blob0 = Arc::new(make_blob(10));
        let blob1_disk = Arc::new(make_blob(20));
        let blob2_unused = Arc::new(make_blob(30));

        let pin_count_chunk0 = Arc::new(AtomicU32::new(0));
        let max_pin_seen = Arc::new(AtomicU32::new(0));
        let disk_reads = Arc::new(AtomicU32::new(0));

        let b0 = Arc::clone(&blob0);
        let b1 = Arc::clone(&blob1_disk);
        let b2 = Arc::clone(&blob2_unused);
        let pc_pin = Arc::clone(&pin_count_chunk0);
        let pc_max = Arc::clone(&max_pin_seen);
        let dr = Arc::clone(&disk_reads);

        let source = Arc::new(TestBellHostSource::new(
            move |chunk_idx, f| {
                let layer = chunk_idx / experts_per_layer;
                let expert_id = chunk_idx % experts_per_layer;
                assert_eq!(layer, 3);
                if expert_id == 0 {
                    let prev = pc_pin.fetch_add(1, Ordering::AcqRel);
                    pc_max.fetch_max(prev + 1, Ordering::AcqRel);
                    f(b0.as_slice());
                    pc_pin.fetch_sub(1, Ordering::AcqRel);
                    true
                } else if expert_id == 2 {
                    f(b2.as_slice());
                    true
                } else {
                    false
                }
            },
            move |layer, expert_id, dst| {
                assert_eq!(layer, 3);
                assert_eq!(expert_id, 1);
                dr.fetch_add(1, Ordering::Relaxed);
                dst[..b1.len()].copy_from_slice(&b1);
                Ok(b1.len())
            },
        ));

        let owned = OwnedBellRegion::allocate(8 * latent_dim).unwrap();
        let region = owned.as_mapped();

        let bad_region = MappedBellRegion {
            ctrl_ptr: std::ptr::null_mut(),
            ctrl_bytes: region.ctrl_bytes,
            payload_ptr: region.payload_ptr,
            payload_bytes: region.payload_bytes,
        };
        assert!(bad_region.validate().is_err());

        let shared = SharedMoeBell::from_topology(&caps.cpu).unwrap();
        let layout =
            BellSourceLayout::new(4, experts_per_layer, blob_bytes, blob_bytes).with_region(region);
        let sid = shared.register_source(source, layout);
        let bell = shared.client(sid);
        assert_eq!(bell.cores(), caps.cpu.moe_worker_cores().as_slice());

        let lat0 = make_input(latent_dim, 41);
        let lat1 = make_input(latent_dim, 43);
        unsafe {
            let p = std::slice::from_raw_parts_mut(
                region.payload_ptr as *mut f32,
                region.payload_elems(),
            );
            p[0..latent_dim].copy_from_slice(&lat0);
            p[latent_dim..2 * latent_dim].copy_from_slice(&lat1);
            p[2 * latent_dim..8 * latent_dim].fill(999.0);
        }

        let tasks = [
            BellExpertTask {
                expert_id: 0,
                batch_count: 1,
                lat_offset_elems: 0,
                out_offset_elems: (2 * latent_dim) as u32,
                weight: 0.75,
                flags: 0,
                status: BELL_STATUS_PENDING,
                reserved: 0,
            },
            BellExpertTask {
                expert_id: 1,
                batch_count: 1,
                lat_offset_elems: latent_dim as u32,
                out_offset_elems: (3 * latent_dim) as u32,
                weight: 1.25,
                flags: 0,
                status: BELL_STATUS_PENDING,
                reserved: 0,
            },
            BellExpertTask {
                expert_id: 2,
                batch_count: 2,
                lat_offset_elems: 0,
                out_offset_elems: (4 * latent_dim) as u32,
                weight: 1.0,
                flags: 0,
                status: BELL_STATUS_PENDING,
                reserved: 0,
            },
            BellExpertTask {
                expert_id: 5,
                batch_count: 1,
                lat_offset_elems: 0,
                out_offset_elems: (5 * latent_dim) as u32,
                weight: 1.0,
                flags: 0,
                status: BELL_STATUS_PENDING,
                reserved: 0,
            },
            BellExpertTask {
                expert_id: 5,
                batch_count: 1,
                lat_offset_elems: latent_dim as u32,
                out_offset_elems: (6 * latent_dim) as u32,
                weight: 1.0,
                flags: 0,
                status: BELL_STATUS_PENDING,
                reserved: 0,
            },
            BellExpertTask {
                expert_id: 9,
                batch_count: 1,
                lat_offset_elems: 0,
                out_offset_elems: (7 * latent_dim) as u32,
                weight: 1.0,
                flags: BELL_FLAG_SHARED_EXPERT,
                status: BELL_STATUS_PENDING,
                reserved: 0,
            },
        ];

        let summary = bell
            .dispatch_and_wait(3, latent_dim as u32, hidden_dim as u32, 16.0, &tasks, 1)
            .unwrap();
        assert_eq!(summary.seq, 1);
        assert_eq!(summary.status, 0);
        assert_eq!(summary.executed_cpu, 2);
        assert_eq!(summary.bypassed_gpu, 4);
        assert_eq!(summary.disk_fallbacks, 1);
        assert_eq!(pin_count_chunk0.load(Ordering::Acquire), 0);
        assert_eq!(max_pin_seen.load(Ordering::Acquire), 1);
        assert_eq!(disk_reads.load(Ordering::Acquire), 1);

        let mut ref0 = vec![0.0f32; latent_dim];
        mxfp4_moe_expert_f32_scalar(
            &blob0[..up_bytes],
            &blob0[up_bytes..up_bytes + down_bytes],
            &lat0,
            &mut ref0,
            latent_dim,
            hidden_dim,
            16.0,
        )
        .unwrap();
        let mut ref1 = vec![0.0f32; latent_dim];
        mxfp4_moe_expert_f32_scalar(
            &blob1_disk[..up_bytes],
            &blob1_disk[up_bytes..up_bytes + down_bytes],
            &lat1,
            &mut ref1,
            latent_dim,
            hidden_dim,
            16.0,
        )
        .unwrap();

        unsafe {
            let p = std::slice::from_raw_parts(
                region.payload_ptr as *const f32,
                region.payload_elems(),
            );
            for i in 0..latent_dim {
                let exp = ref0[i] * 0.75;
                let got = p[2 * latent_dim + i];
                let tol = 1e-4 * (1.0 + exp.abs());
                assert!(
                    (exp - got).abs() < tol,
                    "bell task0 i={i} exp={exp} got={got} tol={tol}"
                );
                let exp1 = ref1[i] * 1.25;
                let got1 = p[3 * latent_dim + i];
                let tol1 = 1e-4 * (1.0 + exp1.abs());
                assert!(
                    (exp1 - got1).abs() < tol1,
                    "bell task1 i={i} exp={exp1} got={got1} tol={tol1}"
                );
                assert_eq!(p[4 * latent_dim + i], 999.0);
                assert_eq!(p[5 * latent_dim + i], 999.0);
                assert_eq!(p[6 * latent_dim + i], 999.0);
                assert_eq!(p[7 * latent_dim + i], 999.0);
            }
            let ctrl = region.ctrl();
            assert_eq!(ctrl.tasks[0].status, BELL_STATUS_EXECUTED_CPU);
            assert_eq!(ctrl.tasks[1].status, BELL_STATUS_EXECUTED_CPU);
            assert_eq!(ctrl.tasks[2].status, BELL_STATUS_BYPASSED_GPU);
            assert_eq!(ctrl.tasks[3].status, BELL_STATUS_BYPASSED_GPU);
            assert_eq!(ctrl.tasks[4].status, BELL_STATUS_BYPASSED_GPU);
            assert_eq!(ctrl.tasks[5].status, BELL_STATUS_BYPASSED_GPU);
        }

        let deadline = std::time::Instant::now() + Duration::from_millis(250);
        while !bell.is_coordinator_sleeping() {
            assert!(std::time::Instant::now() < deadline);
            thread::sleep(Duration::from_millis(2));
        }
        let s2 = bell
            .dispatch_and_wait(
                3,
                latent_dim as u32,
                hidden_dim as u32,
                16.0,
                &tasks[..2],
                2,
            )
            .unwrap();
        assert_eq!(s2.executed_cpu, 2);
        let st = bell.stats();
        assert_eq!(st.dispatches, 2);
        assert!(st.futex_sleeps >= 1);
        assert_eq!(st.executed_cpu_tasks, 4);
        assert_eq!(st.bypassed_gpu_tasks, 4);
        assert_eq!(st.disk_fallbacks, 2);
    }

    #[test]
    fn mxfp4_e254_scale_does_not_overflow_to_nan_across_scalar_avx2_avxvnni() {
        let mut blocks = vec![0u8; 2 * MXFP4_BLOCK_BYTES];
        blocks[0] = 254;
        for b in &mut blocks[1..17] {
            *b = 0x77;
        }
        blocks[MXFP4_BLOCK_BYTES] = 254;
        for (i, b) in blocks[MXFP4_BLOCK_BYTES + 1..2 * MXFP4_BLOCK_BYTES]
            .iter_mut()
            .enumerate()
        {
            *b = if i % 2 == 0 { 0x7f } else { 0xf7 };
        }

        let x_zero = vec![0.0f32; 64];
        let s0 = mxfp4_dot_scalar(&blocks, &x_zero);
        assert_eq!(s0, 0.0);
        assert!(!s0.is_nan());
        if let Some(a0) = mxfp4_dot_avx2(&blocks, &x_zero) {
            assert_eq!(a0, 0.0);
            assert!(!a0.is_nan());
        }
        if let Some(v0) = mxfp4_dot_avxvnni(&blocks, &x_zero) {
            assert_eq!(v0, 0.0);
            assert!(!v0.is_nan());
        }
        if let Some(z0) = mxfp4_dot_avx512(&blocks, &x_zero) {
            assert_eq!(z0, 0.0);
            assert!(!z0.is_nan());
        }

        let x_tiny: Vec<f32> = (0..64)
            .map(|i| if i % 3 == 0 { -1e-30 } else { 1e-30 })
            .collect();
        let s_tiny = mxfp4_dot_scalar(&blocks, &x_tiny);
        assert!(s_tiny.is_finite());
        if let Some(a_tiny) = mxfp4_dot_avx2(&blocks, &x_tiny) {
            assert!(a_tiny.is_finite());
            let tol = 1e-4 * (1.0 + s_tiny.abs());
            assert!(
                (s_tiny - a_tiny).abs() <= tol,
                "e254 avx2 scalar={s_tiny} avx2={a_tiny}"
            );
        }
        if let Some(v_tiny) = mxfp4_dot_avxvnni(&blocks, &x_tiny) {
            assert!(v_tiny.is_finite());
            let tol = 1e-4 * (1.0 + s_tiny.abs());
            assert!(
                (s_tiny - v_tiny).abs() <= tol,
                "e254 avxvnni scalar={s_tiny} avxvnni={v_tiny}"
            );
        }
        if let Some(z_tiny) = mxfp4_dot_avx512(&blocks, &x_tiny) {
            assert!(z_tiny.is_finite());
            let tol = 1e-4 * (1.0 + s_tiny.abs());
            assert!(
                (s_tiny - z_tiny).abs() <= tol,
                "e254 avx512 scalar={s_tiny} avx512={z_tiny}"
            );
        }
    }

    #[test]
    fn moebell_shared_expert_same_id_as_routed_does_not_collide() {
        let caps = HardwareCaps::detect();
        let latent_dim = 64usize;
        let hidden_dim = 128usize;
        let up_bytes = hidden_dim * (latent_dim / MXFP4_BLOCK_ELEMS) * MXFP4_BLOCK_BYTES;
        let down_bytes = latent_dim * (hidden_dim / MXFP4_BLOCK_ELEMS) * MXFP4_BLOCK_BYTES;

        let mut blob0 = make_mxfp4_matrix(hidden_dim, latent_dim, 51);
        blob0.extend_from_slice(&make_mxfp4_matrix(latent_dim, hidden_dim, 52));
        for b in 0..(hidden_dim * (latent_dim / MXFP4_BLOCK_ELEMS)) {
            blob0[b * MXFP4_BLOCK_BYTES] = 121;
        }
        for b in 0..(latent_dim * (hidden_dim / MXFP4_BLOCK_ELEMS)) {
            blob0[up_bytes + b * MXFP4_BLOCK_BYTES] = 121;
        }
        let blob0 = Arc::new(blob0);
        let b0 = Arc::clone(&blob0);

        let source = Arc::new(TestBellHostSource::new(
            move |chunk_idx, f| {
                assert_eq!(chunk_idx, 0);
                f(b0.as_slice());
                true
            },
            |_layer, _expert_id, _dst| {
                Err(CpuError::InvalidDimensions(
                    "unexpected disk fallback".into(),
                ))
            },
        ));

        let owned = OwnedBellRegion::allocate(4 * latent_dim).unwrap();
        let region = owned.as_mapped();
        let shared = SharedMoeBell::from_topology(&caps.cpu).unwrap();
        let layout = BellSourceLayout::new(1, 1, blob0.len(), blob0.len()).with_region(region);
        let sid = shared.register_source(source, layout);
        let bell = shared.client(sid);

        let lat0 = make_input(latent_dim, 61);
        unsafe {
            let p = std::slice::from_raw_parts_mut(
                region.payload_ptr as *mut f32,
                region.payload_elems(),
            );
            p[0..latent_dim].copy_from_slice(&lat0);
            p[latent_dim..4 * latent_dim].fill(777.0);
        }

        let tasks = [
            BellExpertTask {
                expert_id: 0,
                batch_count: 1,
                lat_offset_elems: 0,
                out_offset_elems: latent_dim as u32,
                weight: 1.0,
                flags: 0,
                status: BELL_STATUS_PENDING,
                reserved: 0,
            },
            BellExpertTask {
                expert_id: 0,
                batch_count: 1,
                lat_offset_elems: 0,
                out_offset_elems: (2 * latent_dim) as u32,
                weight: 1.0,
                flags: BELL_FLAG_SHARED_EXPERT,
                status: BELL_STATUS_PENDING,
                reserved: 0,
            },
        ];

        let summary = bell
            .dispatch_and_wait(0, latent_dim as u32, hidden_dim as u32, 16.0, &tasks, 1)
            .unwrap();
        assert_eq!(summary.executed_cpu, 1);
        assert_eq!(summary.bypassed_gpu, 1);

        let mut ref0 = vec![0.0f32; latent_dim];
        mxfp4_moe_expert_f32_scalar(
            &blob0[..up_bytes],
            &blob0[up_bytes..up_bytes + down_bytes],
            &lat0,
            &mut ref0,
            latent_dim,
            hidden_dim,
            16.0,
        )
        .unwrap();

        unsafe {
            let ctrl = region.ctrl();
            assert_eq!(ctrl.tasks[0].status, BELL_STATUS_EXECUTED_CPU);
            assert_eq!(ctrl.tasks[1].status, BELL_STATUS_BYPASSED_GPU);
            let p = std::slice::from_raw_parts(
                region.payload_ptr as *const f32,
                region.payload_elems(),
            );
            for i in 0..latent_dim {
                assert!((ref0[i] - p[latent_dim + i]).abs() < 1e-4);
                assert_eq!(p[2 * latent_dim + i], 777.0);
            }
        }
    }

    #[test]
    fn moebell_multi_batch_parity() {
        let latent_dim = 64usize;
        let hidden_dim = 128usize;
        let up_bytes = hidden_dim * (latent_dim / 32) * 17;
        let down_bytes = latent_dim * (hidden_dim / 32) * 17;
        let mut b0_vec = make_mxfp4_matrix(hidden_dim, latent_dim, 71);
        b0_vec.extend_from_slice(&make_mxfp4_matrix(latent_dim, hidden_dim, 72));
        let blob0 = Arc::new(b0_vec);
        let mut b1_vec = make_mxfp4_matrix(hidden_dim, latent_dim, 73);
        b1_vec.extend_from_slice(&make_mxfp4_matrix(latent_dim, hidden_dim, 74));
        let blob1 = Arc::new(b1_vec);
        let b0 = Arc::clone(&blob0);
        let b1 = Arc::clone(&blob1);
        let src = Arc::new(TestBellHostSource::new(
            move |chunk_idx, f| {
                let s = if chunk_idx == 0 { &b0 } else { &b1 };
                f(s.as_slice());
                true
            },
            |_l, _e, _dst| Err(CpuError::InvalidDimensions("unexpected fallback".into())),
        ));

        let owned = OwnedBellRegion::allocate(32 * latent_dim).unwrap();
        let region = owned.as_mapped();
        let shared = SharedMoeBell::with_cores(vec![0, 1], MAX_UMWAIT_US, None).unwrap();
        let layout = BellSourceLayout::new(1, 2, blob0.len(), blob0.len()).with_region(region);
        let sid = shared.register_source(src, layout);
        let bell = shared.client(sid);

        let batches = [1usize, 2, 3, 4, 5, 7];
        let mut lats = Vec::new();
        for (i, &bc) in batches.iter().enumerate() {
            for j in 0..bc {
                lats.push(make_input(latent_dim, 100 + i * 17 + j));
            }
        }
        let mut seq = 0u32;
        for (bi, &bc) in batches.iter().enumerate() {
            let mut base_lat_idx = 0usize;
            for &prev_bc in &batches[..bi] {
                base_lat_idx += prev_bc;
            }
            unsafe {
                let p = std::slice::from_raw_parts_mut(
                    region.payload_ptr as *mut f32,
                    region.payload_elems(),
                );
                for j in 0..bc {
                    p[j * latent_dim..(j + 1) * latent_dim]
                        .copy_from_slice(&lats[base_lat_idx + j]);
                }
                p[16 * latent_dim..(16 + bc) * latent_dim].fill(0.0);
            }
            seq += 1;
            let eid = (bi % 2) as u32;
            let tasks = [BellExpertTask {
                expert_id: eid,
                batch_count: bc as u32,
                lat_offset_elems: 0,
                out_offset_elems: (16 * latent_dim) as u32,
                weight: 1.0,
                flags: BELL_FLAG_ALLOW_MULTI_BATCH,
                status: BELL_STATUS_PENDING,
                reserved: 0,
            }];
            let summary = bell
                .dispatch_and_wait(0, latent_dim as u32, hidden_dim as u32, 16.0, &tasks, seq)
                .unwrap();
            assert_eq!(summary.executed_cpu, 1);
            assert_eq!(summary.bypassed_gpu, 0);
            let blob = if eid == 0 { &blob0 } else { &blob1 };
            for j in 0..bc {
                let mut ref_out = vec![0.0f32; latent_dim];
                mxfp4_moe_expert_f32_scalar(
                    &blob[..up_bytes],
                    &blob[up_bytes..up_bytes + down_bytes],
                    &lats[base_lat_idx + j],
                    &mut ref_out,
                    latent_dim,
                    hidden_dim,
                    16.0,
                )
                .unwrap();
                unsafe {
                    let p = std::slice::from_raw_parts(
                        region.payload_ptr as *const f32,
                        region.payload_elems(),
                    );
                    let got = &p[(16 + j) * latent_dim..(17 + j) * latent_dim];
                    let mut dot = 0.0f64;
                    let mut n_ref = 0.0f64;
                    let mut n_got = 0.0f64;
                    for c in 0..latent_dim {
                        let r = ref_out[c] as f64;
                        let g = got[c] as f64;
                        dot += r * g;
                        n_ref += r * r;
                        n_got += g * g;
                        let tol = ref_out[c].abs() * 1e-4 + 2e-3;
                        assert!(
                            (ref_out[c] - got[c]).abs() <= tol,
                            "bc={bc} j={j} c={c} ref={} got={}",
                            ref_out[c],
                            got[c]
                        );
                    }
                    let cos = dot / (n_ref.sqrt() * n_got.sqrt()).max(1e-12);
                    assert!(cos > 0.9999999, "bc={bc} j={j} cos={cos}");
                }
            }
        }
    }

    #[test]
    fn moebell_dispatch_host_async_multi_wave_parity() {
        let latent_dim = 64usize;
        let hidden_dim = 128usize;
        let up_bytes = hidden_dim * (latent_dim / 32) * 17;
        let down_bytes = latent_dim * (hidden_dim / 32) * 17;
        let mut b0_vec = make_mxfp4_matrix(hidden_dim, latent_dim, 81);
        b0_vec.extend_from_slice(&make_mxfp4_matrix(latent_dim, hidden_dim, 82));
        let blob0 = Arc::new(b0_vec);
        let b0 = Arc::clone(&blob0);
        let src = Arc::new(TestBellHostSource::new(
            move |_chunk_idx, f| {
                f(b0.as_slice());
                true
            },
            |_l, _e, _dst| Err(CpuError::InvalidDimensions("unexpected fallback".into())),
        ));

        let n_experts = 40usize;
        let total_slots = n_experts * 2;
        let owned = OwnedBellRegion::allocate(2 * total_slots * latent_dim).unwrap();
        let region = owned.as_mapped();
        let shared = SharedMoeBell::with_cores(vec![0, 1], MAX_UMWAIT_US, None).unwrap();
        let layout =
            BellSourceLayout::new(1, n_experts, blob0.len(), blob0.len()).with_region(region);
        let sid = shared.register_source(src, layout);
        let bell = shared.client(sid);

        let mut lats = Vec::with_capacity(total_slots);
        for s in 0..total_slots {
            lats.push(make_input(latent_dim, 200 + s));
        }
        unsafe {
            let p = std::slice::from_raw_parts_mut(
                region.payload_ptr as *mut f32,
                region.payload_elems(),
            );
            for (s, lat) in lats.iter().enumerate() {
                p[s * latent_dim..(s + 1) * latent_dim].copy_from_slice(lat);
            }
        }
        let mut tasks = Vec::with_capacity(n_experts);
        for e in 0..n_experts {
            let start = e * 2;
            tasks.push(BellExpertTask {
                expert_id: e as u32,
                batch_count: 2,
                lat_offset_elems: (start * latent_dim) as u32,
                out_offset_elems: ((total_slots + start) * latent_dim) as u32,
                weight: 1.0,
                flags: BELL_FLAG_ALLOW_MULTI_BATCH,
                status: BELL_STATUS_PENDING,
                reserved: 0,
            });
        }
        bell.dispatch_host_async(0, latent_dim as u32, hidden_dim as u32, 16.0, tasks, 1)
            .unwrap();
        bell.wait_done(1).unwrap();
        for (s, lat) in lats.iter().enumerate() {
            let mut ref_out = vec![0.0f32; latent_dim];
            mxfp4_moe_expert_f32_scalar(
                &blob0[..up_bytes],
                &blob0[up_bytes..up_bytes + down_bytes],
                lat,
                &mut ref_out,
                latent_dim,
                hidden_dim,
                16.0,
            )
            .unwrap();
            unsafe {
                let p = std::slice::from_raw_parts(
                    region.payload_ptr as *const f32,
                    region.payload_elems(),
                );
                let got = &p[(total_slots + s) * latent_dim..(total_slots + s + 1) * latent_dim];
                let mut dot = 0.0f64;
                let mut n_ref = 0.0f64;
                let mut n_got = 0.0f64;
                for c in 0..latent_dim {
                    dot += (ref_out[c] as f64) * (got[c] as f64);
                    n_ref += (ref_out[c] as f64).powi(2);
                    n_got += (got[c] as f64).powi(2);
                }
                let cos = dot / (n_ref.sqrt() * n_got.sqrt()).max(1e-12);
                assert!(cos > 0.9999999, "slot={s} cos={cos}");
            }
        }
    }

    #[test]
    fn moebell_ecore_bandwidth_mistral5_shape() {
        let caps = caldera_hal::HardwareCaps::detect();
        let n_experts = 64usize;
        let blob_bytes = MISTRAL5_EXPERT_BLOB_BYTES;
        let mut blobs = vec![0u8; n_experts * blob_bytes];
        for (i, b) in blobs.iter_mut().enumerate() {
            *b = if i % MXFP4_BLOCK_BYTES == 0 {
                124
            } else {
                ((i.wrapping_mul(37) ^ (i >> 3)) & 0xff) as u8
            };
        }
        let blobs = Arc::new(blobs);
        let b_ref = Arc::clone(&blobs);
        let source = Arc::new(TestBellHostSource::new(
            move |chunk_idx, f| {
                let off = (chunk_idx % n_experts) * blob_bytes;
                f(&b_ref[off..off + blob_bytes]);
                true
            },
            |_l, _e, _dst| Err(CpuError::InvalidDimensions("unexpected fallback".into())),
        ));
        let owned = OwnedBellRegion::allocate(64 * MISTRAL5_MOE_LATENT_DIM).unwrap();
        let region = owned.as_mapped();
        let shared = SharedMoeBell::from_topology(&caps.cpu).unwrap();
        let layout =
            BellSourceLayout::new(1, n_experts, blob_bytes, blob_bytes).with_region(region);
        let sid = shared.register_source(source, layout);
        let bell = shared.client(sid);
        let lat = make_input(MISTRAL5_MOE_LATENT_DIM, 13);
        unsafe {
            let p = std::slice::from_raw_parts_mut(
                region.payload_ptr as *mut f32,
                region.payload_elems(),
            );
            for slot in 0..8 {
                p[slot * MISTRAL5_MOE_LATENT_DIM..(slot + 1) * MISTRAL5_MOE_LATENT_DIM]
                    .copy_from_slice(&lat);
            }
        }
        let mut seq = 0u32;
        for round in 0..24usize {
            let mut tasks = [BellExpertTask::default(); 3];
            for (s, task) in tasks.iter_mut().enumerate() {
                let eid = ((round * 3 + s) % n_experts) as u32;
                *task = BellExpertTask {
                    expert_id: eid,
                    batch_count: 1,
                    lat_offset_elems: (s * MISTRAL5_MOE_LATENT_DIM) as u32,
                    out_offset_elems: ((32 + s) * MISTRAL5_MOE_LATENT_DIM) as u32,
                    weight: 0.25,
                    flags: 0,
                    status: BELL_STATUS_PENDING,
                    reserved: 0,
                };
            }
            seq += 1;
            let sum = bell
                .dispatch_and_wait(
                    0,
                    MISTRAL5_MOE_LATENT_DIM as u32,
                    MISTRAL5_MOE_HIDDEN_DIM as u32,
                    MISTRAL5_MOE_CLAMP,
                    &tasks,
                    seq,
                )
                .unwrap();
            assert_eq!(sum.executed_cpu, 3);
            if round == 3 {
                bell.reset_timing_stats();
            }
        }
        let ts = bell.timing_stats();
        let secs = ts.total_busy_ns as f64 / 1e9;
        let gbps = (ts.total_bytes_processed as f64 / 1e9) / secs;
        let us_per_exp = (ts.total_busy_ns as f64 / 1e3) / (ts.executed_cpu_tasks.max(1) as f64);
        eprintln!(
            "MoeBell E-core BW (3 cold/layer): {:.2} GB/s ({:.1} us/exp), p1={:.2}ms p2={:.2}ms acq={:.2}ms tasks={}",
            gbps,
            us_per_exp,
            ts.phase1_ns as f64 / 1e6,
            ts.phase2_ns as f64 / 1e6,
            ts.acquire_ns as f64 / 1e6,
            ts.executed_cpu_tasks
        );
        assert!(ts.executed_cpu_tasks == 60);
    }

    #[test]
    fn moebell_immediate_ring_and_drop_no_deadlock() {
        let lat_dim = 64usize;
        let hid_dim = 64usize;
        let up = make_mxfp4_matrix(hid_dim, lat_dim, 3);
        let down = make_mxfp4_matrix(lat_dim, hid_dim, 5);
        let mut blob = Vec::with_capacity(up.len() + down.len());
        blob.extend_from_slice(&up);
        blob.extend_from_slice(&down);
        let blob = Arc::new(blob);
        let lat = make_input(lat_dim, 11);

        for iter in 0..40usize {
            let b_ref = Arc::clone(&blob);
            let source = Arc::new(TestBellHostSource::new(
                move |_c, f| {
                    f(b_ref.as_slice());
                    true
                },
                |_l, _e, _dst| Err(CpuError::InvalidDimensions("unexpected fallback".into())),
            ));
            let owned = OwnedBellRegion::allocate(8 * lat_dim).unwrap();
            let region = owned.as_mapped();
            unsafe {
                let p = std::slice::from_raw_parts_mut(region.payload_ptr as *mut f32, 8 * lat_dim);
                p[..lat_dim].copy_from_slice(&lat);
            }
            let shared = SharedMoeBell::with_cores(vec![0, 1], 5, None).unwrap();
            let layout = BellSourceLayout::new(1, 1, blob.len(), blob.len()).with_region(region);
            let sid = shared.register_source(source, layout);
            let bell = shared.client(sid);
            if iter % 2 == 0 {
                let task = BellExpertTask {
                    expert_id: 0,
                    batch_count: 1,
                    lat_offset_elems: 0,
                    out_offset_elems: lat_dim as u32,
                    weight: 1.0,
                    flags: 0,
                    status: BELL_STATUS_PENDING,
                    reserved: 0,
                };
                let sum = bell
                    .dispatch_and_wait(0, lat_dim as u32, hid_dim as u32, 16.0, &[task], 1)
                    .unwrap();
                assert_eq!(sum.executed_cpu, 1);
            }
            drop(bell);
            shared.unregister_source(sid);
            drop(shared);
        }
    }

    fn cos_sim(a: &[f32], b: &[f32]) -> f64 {
        assert_eq!(a.len(), b.len());
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let xf = x as f64;
            let yf = y as f64;
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        if na == 0.0 && nb == 0.0 {
            return 1.0;
        }
        dot / (na.sqrt() * nb.sqrt()).max(1e-12)
    }

    fn make_sparse_up_matrix(
        hidden_dim: usize,
        latent_dim: usize,
        seed: usize,
        active_mod: usize,
    ) -> Vec<u8> {
        let blocks_per_row = latent_dim / MXFP4_BLOCK_ELEMS;
        let row_bytes = blocks_per_row * MXFP4_BLOCK_BYTES;
        let mut w = vec![0u8; hidden_dim * row_bytes];
        let mut state = (seed as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0xd1b5_4a32_d192_ed03;
        let next_u64 = |s: &mut u64| -> u64 {
            *s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *s ^ (*s >> 29)
        };
        for r in 0..hidden_dim {
            let want_pos = (r + seed).is_multiple_of(active_mod);
            for b in 0..blocks_per_row {
                let base = r * row_bytes + b * MXFP4_BLOCK_BYTES;
                w[base] = 123 + (next_u64(&mut state) % 5) as u8;
                for i in 0..16 {
                    let v = next_u64(&mut state);
                    let m_lo = ((v & 7) as u8).max(1);
                    let m_hi = (((v >> 4) & 7) as u8).max(1);
                    let s_lo = if want_pos {
                        if (v >> 8) & 3 == 0 { 8 } else { 0 }
                    } else if (v >> 8) & 3 == 0 {
                        0
                    } else {
                        8
                    };
                    let s_hi = if want_pos {
                        if (v >> 10) & 3 == 0 { 8 } else { 0 }
                    } else if (v >> 10) & 3 == 0 {
                        0
                    } else {
                        8
                    };
                    w[base + 1 + i] = (m_lo | s_lo) | ((m_hi | s_hi) << 4);
                }
            }
        }
        w
    }

    fn make_positive_biased_input(cols: usize, seed: usize) -> Vec<f32> {
        let mut state = (seed as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ 0x94d0_49bb_1331_11eb;
        (0..cols)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((state >> 32) as u32 as f32) * (1.0 / (u32::MAX as f32));
                0.25 + (u - 0.5) * 0.4
            })
            .collect()
    }

    #[test]
    fn permute_down_colmajor_exact_reference_and_roundtrip() {
        assert!(mxfp4_sparse_down_fits(
            MISTRAL5_MOE_LATENT_DIM,
            MISTRAL5_MOE_HIDDEN_DIM
        ));
        assert!(mxfp4_sparse_down_fits(64, 32));
        assert!(!mxfp4_sparse_down_fits(32, 64));
        assert!(!mxfp4_sparse_down_fits(64, 16));
        assert!(!mxfp4_sparse_down_fits(0, 64));

        for &(n_embd, n_ff) in &[(64usize, 64usize), (128, 256), (768, 512)] {
            let orig = make_mxfp4_matrix(n_embd, n_ff, 31 + n_embd);
            let n_groups = n_ff / 32;
            let n_chunks = n_embd / 64;
            let group_bytes = n_embd * MXFP4_BLOCK_BYTES;
            let col_stride = n_embd >> 1;
            let row_bytes = n_groups * MXFP4_BLOCK_BYTES;
            let mut expected = vec![0u8; orig.len()];
            for cg in 0..n_groups {
                let g_dst = &mut expected[cg * group_bytes..(cg + 1) * group_bytes];
                for r in 0..n_embd {
                    g_dst[r] = orig[r * row_bytes + cg * MXFP4_BLOCK_BYTES];
                }
                let cols = &mut g_dst[n_embd..];
                for ch in 0..n_chunks {
                    let r_lo_base = ch * 64;
                    let r_hi_base = r_lo_base + 32;
                    let ch_off = ch * 32;
                    for k in 0..32 {
                        let b_lo =
                            &orig[(r_lo_base + k) * row_bytes + cg * MXFP4_BLOCK_BYTES + 1..];
                        let b_hi =
                            &orig[(r_hi_base + k) * row_bytes + cg * MXFP4_BLOCK_BYTES + 1..];
                        for m in 0..16 {
                            let vlo = b_lo[m];
                            let vhi = b_hi[m];
                            cols[m * col_stride + ch_off + k] = (vlo & 0x0f) | ((vhi & 0x0f) << 4);
                            cols[(m + 16) * col_stride + ch_off + k] =
                                ((vlo >> 4) & 0x0f) | (vhi & 0xf0);
                        }
                    }
                }
            }

            let mut permuted = orig.clone();
            mxfp4_permute_down_colmajor(&mut permuted, n_embd, n_ff);
            assert_eq!(permuted, expected, "colmajor mismatch for {n_embd}x{n_ff}");

            let mut into_dst = vec![0u8; orig.len()];
            mxfp4_permute_down_colmajor_into(&orig, &mut into_dst, n_embd, n_ff).unwrap();
            assert_eq!(into_dst, expected);

            mxfp4_unpermute_down_rowmajor(&mut permuted, n_embd, n_ff);
            assert_eq!(permuted, orig, "roundtrip mismatch for {n_embd}x{n_ff}");
        }
    }

    #[test]
    fn sparse_colmajor_standalone_and_bell_parity_m1_to_m8() {
        let latent_dim = MISTRAL5_MOE_LATENT_DIM;
        let hidden_dim = 512usize;
        let up = make_sparse_up_matrix(hidden_dim, latent_dim, 11, 10);
        let down_rm = make_mxfp4_matrix(latent_dim, hidden_dim, 23);
        let mut down_cm = down_rm.clone();
        mxfp4_permute_down_colmajor(&mut down_cm, latent_dim, hidden_dim);

        let mut blob_cm = Vec::with_capacity(up.len() + down_cm.len());
        blob_cm.extend_from_slice(&up);
        blob_cm.extend_from_slice(&down_cm);
        let blob_cm = Arc::new(blob_cm);

        for &batch in &[1usize, 2, 3, 4, 5, 7, 8] {
            let mut lats = Vec::with_capacity(batch * latent_dim);
            let mut refs = Vec::with_capacity(batch * latent_dim);
            for t in 0..batch {
                let x = make_positive_biased_input(latent_dim, 100 + batch * 13 + t);
                let mut r_out = vec![0.0f32; latent_dim];
                mxfp4_moe_expert_f32_scalar(
                    &up,
                    &down_rm,
                    &x,
                    &mut r_out,
                    latent_dim,
                    hidden_dim,
                    MISTRAL5_MOE_CLAMP,
                )
                .unwrap();
                lats.extend_from_slice(&x);
                refs.extend_from_slice(&r_out);
            }
            let mut got = vec![0.0f32; batch * latent_dim];
            mxfp4_moe_expert_colmajor_batch_f32(
                &up,
                &down_cm,
                &lats,
                &mut got,
                batch,
                latent_dim,
                hidden_dim,
                MISTRAL5_MOE_CLAMP,
                0.75,
            )
            .unwrap();
            for t in 0..batch {
                let exp: Vec<f32> = refs[t * latent_dim..(t + 1) * latent_dim]
                    .iter()
                    .map(|v| v * 0.75)
                    .collect();
                let act = &got[t * latent_dim..(t + 1) * latent_dim];
                let c = cos_sim(&exp, act);
                assert!(c >= 0.9999, "standalone batch={batch} t={t} cos={c}");
            }
        }

        let b_ref = Arc::clone(&blob_cm);
        let src = Arc::new(TestBellHostSource::new(
            move |_chunk_idx, f| {
                f(b_ref.as_slice());
                true
            },
            |_l, _e, _dst| Err(CpuError::InvalidDimensions("unexpected fallback".into())),
        ));
        let owned = OwnedBellRegion::allocate(32 * latent_dim).unwrap();
        let region = owned.as_mapped();
        let shared = SharedMoeBell::with_cores(vec![0, 1, 2, 3], MAX_UMWAIT_US, None).unwrap();
        let layout = BellSourceLayout::new(1, 1, blob_cm.len(), blob_cm.len()).with_region(region);
        let sid = shared.register_source(src, layout);
        let bell = shared.client(sid);
        bell.set_down_colmajor(true);
        assert!(bell.is_down_colmajor());

        let mut seq = 0u32;
        for &batch in &[1usize, 2, 3, 4, 6] {
            let mut lats = Vec::with_capacity(batch);
            for t in 0..batch {
                lats.push(make_positive_biased_input(latent_dim, 300 + batch * 19 + t));
            }
            unsafe {
                let p = std::slice::from_raw_parts_mut(
                    region.payload_ptr as *mut f32,
                    region.payload_elems(),
                );
                for (t, x) in lats.iter().enumerate() {
                    p[t * latent_dim..(t + 1) * latent_dim].copy_from_slice(x);
                }
                p[16 * latent_dim..(16 + batch) * latent_dim].fill(-999.0);
            }
            seq += 1;
            let tasks = [BellExpertTask {
                expert_id: 0,
                batch_count: batch as u32,
                lat_offset_elems: 0,
                out_offset_elems: (16 * latent_dim) as u32,
                weight: 0.5,
                flags: BELL_FLAG_ALLOW_MULTI_BATCH,
                status: BELL_STATUS_PENDING,
                reserved: 0,
            }];
            let sum = bell
                .dispatch_and_wait(
                    0,
                    latent_dim as u32,
                    hidden_dim as u32,
                    MISTRAL5_MOE_CLAMP,
                    &tasks,
                    seq,
                )
                .unwrap();
            assert_eq!(sum.executed_cpu, 1);
            assert_eq!(sum.status, 0);
            unsafe {
                let p = std::slice::from_raw_parts(
                    region.payload_ptr as *const f32,
                    region.payload_elems(),
                );
                for (t, x) in lats.iter().enumerate() {
                    let mut ref_out = vec![0.0f32; latent_dim];
                    mxfp4_moe_expert_f32_scalar(
                        &up,
                        &down_rm,
                        x,
                        &mut ref_out,
                        latent_dim,
                        hidden_dim,
                        MISTRAL5_MOE_CLAMP,
                    )
                    .unwrap();
                    let exp: Vec<f32> = ref_out.iter().map(|v| v * 0.5).collect();
                    let act = &p[(16 + t) * latent_dim..(17 + t) * latent_dim];
                    let c = cos_sim(&exp, act);
                    assert!(c >= 0.9999, "bell colmajor batch={batch} t={t} cos={c}");
                }
            }
        }

        let multi_owned = OwnedBellRegion::allocate(64 * latent_dim).unwrap();
        let multi_region = multi_owned.as_mapped();
        let b_ref2 = Arc::clone(&blob_cm);
        let src2 = Arc::new(TestBellHostSource::new(
            move |_chunk_idx, f| {
                f(b_ref2.as_slice());
                true
            },
            |_l, _e, _dst| Err(CpuError::InvalidDimensions("unexpected fallback".into())),
        ));
        let multi_shared =
            SharedMoeBell::with_cores(vec![0, 1, 2, 3], MAX_UMWAIT_US, None).unwrap();
        let multi_layout =
            BellSourceLayout::new(1, 3, blob_cm.len(), blob_cm.len()).with_region(multi_region);
        let multi_sid = multi_shared.register_source(src2, multi_layout);
        let multi_bell = multi_shared.client(multi_sid);
        multi_bell.set_down_colmajor(true);
        let multi_lats: Vec<Vec<f32>> = (0..12)
            .map(|t| make_positive_biased_input(latent_dim, 600 + t * 7))
            .collect();
        unsafe {
            let p = std::slice::from_raw_parts_mut(
                multi_region.payload_ptr as *mut f32,
                multi_region.payload_elems(),
            );
            for (t, x) in multi_lats.iter().enumerate() {
                p[t * latent_dim..(t + 1) * latent_dim].copy_from_slice(x);
            }
        }
        let multi_tasks: Vec<BellExpertTask> = (0..3usize)
            .map(|e| BellExpertTask {
                expert_id: e as u32,
                batch_count: 4,
                lat_offset_elems: (e * 4 * latent_dim) as u32,
                out_offset_elems: ((32 + e * 4) * latent_dim) as u32,
                weight: 0.75,
                flags: BELL_FLAG_ALLOW_MULTI_BATCH,
                status: BELL_STATUS_PENDING,
                reserved: 0,
            })
            .collect();
        let msum = multi_bell
            .dispatch_and_wait(
                0,
                latent_dim as u32,
                hidden_dim as u32,
                MISTRAL5_MOE_CLAMP,
                &multi_tasks,
                1,
            )
            .unwrap();
        assert_eq!(msum.executed_cpu, 3);
        unsafe {
            let p = std::slice::from_raw_parts(
                multi_region.payload_ptr as *const f32,
                multi_region.payload_elems(),
            );
            for (t, x) in multi_lats.iter().enumerate() {
                let mut ref_out = vec![0.0f32; latent_dim];
                mxfp4_moe_expert_f32_scalar(
                    &up,
                    &down_rm,
                    x,
                    &mut ref_out,
                    latent_dim,
                    hidden_dim,
                    MISTRAL5_MOE_CLAMP,
                )
                .unwrap();
                let exp: Vec<f32> = ref_out.iter().map(|v| v * 0.75).collect();
                let act = &p[(32 + t) * latent_dim..(33 + t) * latent_dim];
                let c = cos_sim(&exp, act);
                assert!(c >= 0.9999, "bell parallel q8 m4 t={t} cos={c}");
            }
        }

        let full_up =
            make_realistic_sparse_up_matrix(MISTRAL5_MOE_HIDDEN_DIM, MISTRAL5_MOE_LATENT_DIM, 404);
        let full_down_rm = make_mxfp4_matrix(MISTRAL5_MOE_LATENT_DIM, MISTRAL5_MOE_HIDDEN_DIM, 405);
        let mut full_down_cm = full_down_rm.clone();
        mxfp4_permute_down_colmajor(
            &mut full_down_cm,
            MISTRAL5_MOE_LATENT_DIM,
            MISTRAL5_MOE_HIDDEN_DIM,
        );
        let mut full_blob = Vec::with_capacity(MISTRAL5_EXPERT_BLOB_BYTES);
        full_blob.extend_from_slice(&full_up);
        full_blob.extend_from_slice(&full_down_cm);
        let full_x = make_positive_biased_input(MISTRAL5_MOE_LATENT_DIM, 406);
        let mut full_ref = vec![0.0f32; MISTRAL5_MOE_LATENT_DIM];
        let mut full_got = vec![0.0f32; MISTRAL5_MOE_LATENT_DIM];
        mxfp4_moe_expert_f32_scalar(
            &full_up,
            &full_down_rm,
            &full_x,
            &mut full_ref,
            MISTRAL5_MOE_LATENT_DIM,
            MISTRAL5_MOE_HIDDEN_DIM,
            MISTRAL5_MOE_CLAMP,
        )
        .unwrap();
        mxfp4_moe_expert_blob_colmajor_f32(&full_blob, &full_x, &mut full_got).unwrap();
        let c_full = cos_sim(&full_ref, &full_got);
        assert!(c_full >= 0.9999, "mistral5 full shape blob cos={c_full}");

        let zero_x = vec![0.0f32; latent_dim];
        let mut zero_out = vec![123.0f32; latent_dim];
        mxfp4_moe_expert_colmajor_f32(
            &up,
            &down_cm,
            &zero_x,
            &mut zero_out,
            latent_dim,
            hidden_dim,
            MISTRAL5_MOE_CLAMP,
        )
        .unwrap();
        assert!(zero_out.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn sparse_colmajor_e8m0_subnormal_and_flag_mode() {
        let latent_dim = 128usize;
        let hidden_dim = 128usize;
        let mut up = make_sparse_up_matrix(hidden_dim, latent_dim, 77, 5);
        let mut down_rm = make_mxfp4_matrix(latent_dim, hidden_dim, 88);
        for b in 0..(latent_dim * (hidden_dim / 32)) {
            down_rm[b * MXFP4_BLOCK_BYTES] = match b % 6 {
                0 => 0,
                1 => 1,
                2 => 2,
                3 => 127,
                4 => 130,
                _ => 125,
            };
        }
        for b in 0..(hidden_dim * (latent_dim / 32)) {
            up[b * MXFP4_BLOCK_BYTES] = 124 + (b % 3) as u8;
        }
        let mut down_cm = down_rm.clone();
        mxfp4_permute_down_colmajor(&mut down_cm, latent_dim, hidden_dim);
        let x = make_positive_biased_input(latent_dim, 99);
        let mut ref_out = vec![0.0f32; latent_dim];
        let mut got_out = vec![0.0f32; latent_dim];
        mxfp4_moe_expert_f32_scalar(
            &up,
            &down_rm,
            &x,
            &mut ref_out,
            latent_dim,
            hidden_dim,
            16.0,
        )
        .unwrap();
        mxfp4_moe_expert_colmajor_f32(
            &up,
            &down_cm,
            &x,
            &mut got_out,
            latent_dim,
            hidden_dim,
            16.0,
        )
        .unwrap();
        let c = cos_sim(&ref_out, &got_out);
        assert!(c >= 0.9999, "e8m0 subnormal cos={c}");

        let mut blob_cm = Vec::with_capacity(up.len() + down_cm.len());
        blob_cm.extend_from_slice(&up);
        blob_cm.extend_from_slice(&down_cm);
        let blob_cm = Arc::new(blob_cm);
        let b_ref = Arc::clone(&blob_cm);
        let src = Arc::new(TestBellHostSource::new(
            move |_chunk_idx, f| {
                f(b_ref.as_slice());
                true
            },
            |_l, _e, _dst| Err(CpuError::InvalidDimensions("unexpected fallback".into())),
        ));
        let owned = OwnedBellRegion::allocate(8 * latent_dim).unwrap();
        let region = owned.as_mapped();
        let shared = SharedMoeBell::with_cores(vec![0, 1], MAX_UMWAIT_US, None).unwrap();
        let layout = BellSourceLayout::new(1, 1, blob_cm.len(), blob_cm.len()).with_region(region);
        let sid = shared.register_source(src, layout);
        let bell = shared.client(sid);
        assert!(!bell.is_down_colmajor());
        unsafe {
            let p = std::slice::from_raw_parts_mut(
                region.payload_ptr as *mut f32,
                region.payload_elems(),
            );
            p[..latent_dim].copy_from_slice(&x);
        }
        let task = BellExpertTask {
            expert_id: 0,
            batch_count: 1,
            lat_offset_elems: 0,
            out_offset_elems: latent_dim as u32,
            weight: 1.0,
            flags: BELL_FLAG_DOWN_COLMAJOR,
            status: BELL_STATUS_PENDING,
            reserved: 0,
        };
        let sum = bell
            .dispatch_and_wait(0, latent_dim as u32, hidden_dim as u32, 16.0, &[task], 1)
            .unwrap();
        assert_eq!(sum.executed_cpu, 1);
        unsafe {
            let p = std::slice::from_raw_parts(
                region.payload_ptr as *const f32,
                region.payload_elems(),
            );
            let c_flag = cos_sim(&ref_out, &p[latent_dim..2 * latent_dim]);
            assert!(c_flag >= 0.9999, "flag colmajor cos={c_flag}");
        }

        let small_lat = 32usize;
        let small_hid = 64usize;
        let small_up = make_mxfp4_matrix(small_hid, small_lat, 121);
        let small_down = make_mxfp4_matrix(small_lat, small_hid, 122);
        let mut small_blob = Vec::with_capacity(small_up.len() + small_down.len());
        small_blob.extend_from_slice(&small_up);
        small_blob.extend_from_slice(&small_down);
        let small_blob = Arc::new(small_blob);
        let sb_ref = Arc::clone(&small_blob);
        let small_src = Arc::new(TestBellHostSource::new(
            move |_chunk_idx, f| {
                f(sb_ref.as_slice());
                true
            },
            |_l, _e, _dst| Err(CpuError::InvalidDimensions("unexpected fallback".into())),
        ));
        let small_owned = OwnedBellRegion::allocate(8 * small_lat).unwrap();
        let small_region = small_owned.as_mapped();
        let small_shared = SharedMoeBell::with_cores(vec![0, 1], MAX_UMWAIT_US, None).unwrap();
        let small_layout = BellSourceLayout::new(1, 1, small_blob.len(), small_blob.len())
            .with_region(small_region);
        let small_sid = small_shared.register_source(small_src, small_layout);
        let small_bell = small_shared.client(small_sid);
        small_bell.set_down_colmajor(true);
        let sx = make_input(small_lat, 123);
        unsafe {
            let p = std::slice::from_raw_parts_mut(
                small_region.payload_ptr as *mut f32,
                small_region.payload_elems(),
            );
            p[..small_lat].copy_from_slice(&sx);
        }
        let stask = BellExpertTask {
            expert_id: 0,
            batch_count: 1,
            lat_offset_elems: 0,
            out_offset_elems: small_lat as u32,
            weight: 1.0,
            flags: BELL_FLAG_DOWN_COLMAJOR,
            status: BELL_STATUS_PENDING,
            reserved: 0,
        };
        let ssum = small_bell
            .dispatch_and_wait(0, small_lat as u32, small_hid as u32, 16.0, &[stask], 1)
            .unwrap();
        assert_eq!(ssum.executed_cpu, 1);
        let mut sref = vec![0.0f32; small_lat];
        mxfp4_moe_expert_f32_scalar(
            &small_up,
            &small_down,
            &sx,
            &mut sref,
            small_lat,
            small_hid,
            16.0,
        )
        .unwrap();
        unsafe {
            let p = std::slice::from_raw_parts(
                small_region.payload_ptr as *const f32,
                small_region.payload_elems(),
            );
            let c_small = cos_sim(&sref, &p[small_lat..2 * small_lat]);
            assert!(
                c_small >= 0.99999,
                "small dim rowmajor fallback cos={c_small}"
            );
        }

        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            let up_rb = (latent_dim / MXFP4_BLOCK_ELEMS) * MXFP4_BLOCK_BYTES;
            for &m in &[1usize, 2, 3, 4] {
                let mut lats = Vec::with_capacity(m * latent_dim);
                let mut q8s = vec![kernels::Q8TokenBuf::default(); m];
                for (t, q8) in q8s.iter_mut().enumerate().take(m) {
                    let xt = make_positive_biased_input(latent_dim, 900 + m * 17 + t);
                    q8.quantize_from(&xt);
                    lats.extend_from_slice(&xt);
                }
                let q8_blks: Vec<*const kernels::Q8Block> =
                    q8s.iter().map(|b| b.blks.as_ptr()).collect();
                let mut m4_buf = kernels::Q8Batch4Buf::default();
                let q8_m4_ptr = if m == 4 {
                    m4_buf.quantize_from_ptrs(
                        [
                            lats.as_ptr(),
                            unsafe { lats.as_ptr().add(latent_dim) },
                            unsafe { lats.as_ptr().add(latent_dim * 2) },
                            unsafe { lats.as_ptr().add(latent_dim * 3) },
                        ],
                        latent_dim / MXFP4_BLOCK_ELEMS,
                    );
                    m4_buf.blks.as_ptr()
                } else {
                    std::ptr::null()
                };
                let mut hid = vec![0.0f32; hidden_dim * m];
                let mut gmasks = vec![0u32; hidden_dim / 32];
                unsafe {
                    kernels::mxfp4_up_q8_rows_avx2(
                        up.as_ptr(),
                        up_rb,
                        &q8_blks,
                        q8_m4_ptr,
                        hid.as_mut_ptr(),
                        gmasks.as_mut_ptr(),
                        0,
                        hidden_dim,
                        16.0,
                    );
                }
                let mut acgs = Vec::new();
                let mut amasks = Vec::new();
                kernels::compact_group_masks(&gmasks, &mut acgs, &mut amasks);
                let mut out_avx2 = vec![0.0f32; latent_dim * m];
                kernels::mxfp4_sparse_down_colmajor_rows(
                    down_cm.as_ptr(),
                    latent_dim,
                    &acgs,
                    &amasks,
                    hid.as_ptr(),
                    m,
                    out_avx2.as_mut_ptr(),
                    latent_dim,
                    0,
                    latent_dim,
                    1.0,
                );
                for t in 0..m {
                    let mut r_t = vec![0.0f32; latent_dim];
                    mxfp4_moe_expert_f32_scalar(
                        &up,
                        &down_rm,
                        &lats[t * latent_dim..(t + 1) * latent_dim],
                        &mut r_t,
                        latent_dim,
                        hidden_dim,
                        16.0,
                    )
                    .unwrap();
                    let c_fb = cos_sim(&r_t, &out_avx2[t * latent_dim..(t + 1) * latent_dim]);
                    assert!(c_fb >= 0.9999, "avx2 fallback m={m} t={t} cos={c_fb}");
                }
            }
        }
    }

    fn make_realistic_sparse_up_matrix(
        hidden_dim: usize,
        latent_dim: usize,
        seed: usize,
    ) -> Vec<u8> {
        let blocks_per_row = latent_dim / MXFP4_BLOCK_ELEMS;
        let row_bytes = blocks_per_row * MXFP4_BLOCK_BYTES;
        let mut w = vec![0u8; hidden_dim * row_bytes];
        let mut state = (seed as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0xd1b5_4a32_d192_ed03;
        let next_u64 = |s: &mut u64| -> u64 {
            *s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *s ^ (*s >> 29)
        };
        for r in 0..hidden_dim {
            let bucket = (r + seed) % 50;
            let mode = if bucket < 2 {
                2u8
            } else if bucket < 8 {
                1u8
            } else {
                0u8
            };
            for b in 0..blocks_per_row {
                let base = r * row_bytes + b * MXFP4_BLOCK_BYTES;
                w[base] = 123 + (next_u64(&mut state) % 5) as u8;
                for i in 0..16 {
                    let v = next_u64(&mut state);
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
                    w[base + 1 + i] = (m_lo | s_lo) | ((m_hi | s_hi) << 4);
                }
            }
        }
        w
    }

    #[test]
    #[ignore]
    fn moebell_ecore_sparse_microbench() {
        let caps = HardwareCaps::detect();
        let cores = caps.cpu.moe_worker_cores();
        let n_experts_pool = 128usize;
        let blob_bytes = MISTRAL5_EXPERT_BLOB_BYTES;
        let mut blobs = vec![0u8; n_experts_pool * blob_bytes];

        let mut perm_ns = 0u64;
        for e in 0..n_experts_pool {
            let up = make_realistic_sparse_up_matrix(
                MISTRAL5_MOE_HIDDEN_DIM,
                MISTRAL5_MOE_LATENT_DIM,
                e * 17 + 3,
            );
            let mut down =
                make_mxfp4_matrix(MISTRAL5_MOE_LATENT_DIM, MISTRAL5_MOE_HIDDEN_DIM, e * 31 + 7);
            let tp = std::time::Instant::now();
            mxfp4_permute_down_colmajor(
                &mut down,
                MISTRAL5_MOE_LATENT_DIM,
                MISTRAL5_MOE_HIDDEN_DIM,
            );
            perm_ns += tp.elapsed().as_nanos() as u64;
            let dst = &mut blobs[e * blob_bytes..(e + 1) * blob_bytes];
            dst[..MISTRAL5_EXPERT_UP_BYTES].copy_from_slice(&up);
            dst[MISTRAL5_EXPERT_UP_BYTES..].copy_from_slice(&down);
        }

        let make_m4_lat_with_sparsity = |seed: usize| -> Vec<f32> {
            let mut state =
                (seed as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ 0x94d0_49bb_1331_11eb;
            (0..MISTRAL5_MOE_LATENT_DIM)
                .map(|_| {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let u = ((state >> 32) as u32 as f32) * (1.0 / (u32::MAX as f32));
                    0.25 + (u - 0.5) * 0.6
                })
                .collect()
        };

        let lat0 = make_m4_lat_with_sparsity(42);
        let mut nnz_t0 = 0usize;
        let mut nnz_union4 = 0usize;
        let lats_check: Vec<Vec<f32>> = (0..4).map(|t| make_m4_lat_with_sparsity(42 + t)).collect();
        let up_row_bytes = (MISTRAL5_MOE_LATENT_DIM / 32) * 17;
        for r in 0..MISTRAL5_MOE_HIDDEN_DIM {
            let row = &blobs[r * up_row_bytes..(r + 1) * up_row_bytes];
            let p0 = relu2_clamped(mxfp4_dot_scalar(row, &lat0), MISTRAL5_MOE_CLAMP) > 0.0;
            if p0 {
                nnz_t0 += 1;
            }
            if lats_check
                .iter()
                .any(|x| relu2_clamped(mxfp4_dot_scalar(row, x), MISTRAL5_MOE_CLAMP) > 0.0)
            {
                nnz_union4 += 1;
            }
        }
        let sparsity_t0 = 100.0 * (1.0 - (nnz_t0 as f64) / (MISTRAL5_MOE_HIDDEN_DIM as f64));
        let sparsity_u4 = 100.0 * (1.0 - (nnz_union4 as f64) / (MISTRAL5_MOE_HIDDEN_DIM as f64));
        eprintln!(
            "Setup: pool={} ({:.0} MB) cores={:?} ({} E-cores) avxvnni={} sparsity_m1={:.1}% ({}/{}) union_m4={:.1}% ({}/{}) permute={:.1} us/exp",
            n_experts_pool,
            (n_experts_pool * blob_bytes) as f64 / (1024.0 * 1024.0),
            cores,
            cores.len(),
            has_avxvnni(),
            sparsity_t0,
            nnz_t0,
            MISTRAL5_MOE_HIDDEN_DIM,
            sparsity_u4,
            nnz_union4,
            MISTRAL5_MOE_HIDDEN_DIM,
            (perm_ns as f64 / 1e3) / (n_experts_pool as f64)
        );

        let blobs = Arc::new(blobs);
        let b_ref = Arc::clone(&blobs);
        let source = Arc::new(TestBellHostSource::new(
            move |chunk_idx, f| {
                let off = (chunk_idx % n_experts_pool) * blob_bytes;
                f(&b_ref[off..off + blob_bytes]);
                true
            },
            |_l, _e, _dst| Err(CpuError::InvalidDimensions("unexpected fallback".into())),
        ));
        let owned = OwnedBellRegion::allocate(128 * MISTRAL5_MOE_LATENT_DIM).unwrap();
        let region = owned.as_mapped();
        let shared = SharedMoeBell::from_topology(&caps.cpu).unwrap();
        let layout =
            BellSourceLayout::new(1, n_experts_pool, blob_bytes, blob_bytes).with_region(region);
        let sid = shared.register_source(source, layout);
        let bell = shared.client(sid);
        bell.set_down_colmajor(true);

        unsafe {
            let p = std::slice::from_raw_parts_mut(
                region.payload_ptr as *mut f32,
                region.payload_elems(),
            );
            for slot in 0..32 {
                let lat = make_m4_lat_with_sparsity(42 + slot);
                p[slot * MISTRAL5_MOE_LATENT_DIM..(slot + 1) * MISTRAL5_MOE_LATENT_DIM]
                    .copy_from_slice(&lat);
            }
        }

        let mut seq = 0u32;
        for r in 0..30usize {
            let mut tasks = Vec::with_capacity(6);
            for s in 0..6 {
                tasks.push(BellExpertTask {
                    expert_id: ((r * 6 + s) % n_experts_pool) as u32,
                    batch_count: 1,
                    lat_offset_elems: 0,
                    out_offset_elems: ((64 + s) * MISTRAL5_MOE_LATENT_DIM) as u32,
                    weight: 0.25,
                    flags: BELL_FLAG_ALLOW_MULTI_BATCH,
                    status: BELL_STATUS_PENDING,
                    reserved: 0,
                });
            }
            seq += 1;
            let _ = bell
                .dispatch_and_wait(
                    0,
                    MISTRAL5_MOE_LATENT_DIM as u32,
                    MISTRAL5_MOE_HIDDEN_DIM as u32,
                    MISTRAL5_MOE_CLAMP,
                    &tasks,
                    seq,
                )
                .unwrap();
        }

        for &m in &[1usize, 4usize] {
            for &n_cold in &[1usize, 3usize, 6usize] {
                let warmup = 12usize;
                let rounds = 80usize;
                let mut tasks = Vec::with_capacity(n_cold);
                let mut round_us: Vec<f64> = Vec::with_capacity(rounds);
                for r in 0..(warmup + rounds) {
                    if r == warmup {
                        bell.reset_timing_stats();
                    }
                    tasks.clear();
                    for s in 0..n_cold {
                        let eid = ((r * n_cold + s) % n_experts_pool) as u32;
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
                    seq += 1;
                    let prev_ns = bell.timing_stats().total_busy_ns;
                    let sum = bell
                        .dispatch_and_wait(
                            0,
                            MISTRAL5_MOE_LATENT_DIM as u32,
                            MISTRAL5_MOE_HIDDEN_DIM as u32,
                            MISTRAL5_MOE_CLAMP,
                            &tasks,
                            seq,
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
                let total_us = ts.total_busy_ns as f64 / 1e3;
                let us_per_exp = total_us / (ts.executed_cpu_tasks.max(1) as f64);
                let us_per_tok_exp = us_per_exp / (m as f64);
                let pack_us = (ts.pack_ns as f64 / 1e3) / (ts.executed_cpu_tasks.max(1) as f64);
                let layer_us = total_us / (ts.dispatches.max(1) as f64);
                let active_cols = if m == 1 { nnz_t0 } else { nnz_union4 };
                let eff_bytes = (MISTRAL5_EXPERT_UP_BYTES
                    + (MISTRAL5_MOE_HIDDEN_DIM / 32) * MISTRAL5_MOE_LATENT_DIM
                    + active_cols * (MISTRAL5_MOE_LATENT_DIM / 2))
                    as f64;
                let eff_gbs = (eff_bytes / 1e9) / (p50 / 1e6);
                eprintln!(
                    "M={m} cold={n_cold}: mean={us_per_exp:.2} p50={p50:.2} p95={p95:.2} us/exp ({us_per_tok_exp:.2} us/tok-exp, layer={layer_us:.1} us, eff_bw={eff_gbs:.1} GB/s, pack={pack_us:.2} us/exp)"
                );
            }
        }

        for &m in &[1usize, 4usize] {
            let mut up_ns_sum = 0u64;
            let mut down_ns_sum = 0u64;
            let mut q8s = vec![kernels::Q8TokenBuf::default(); m];
            let mut lats = Vec::with_capacity(m * MISTRAL5_MOE_LATENT_DIM);
            for (t, q8) in q8s.iter_mut().enumerate().take(m) {
                let x = make_m4_lat_with_sparsity(42 + t);
                q8.quantize_from(&x);
                lats.extend_from_slice(&x);
            }
            let q8_blks: Vec<*const kernels::Q8Block> =
                q8s.iter().map(|b| b.blks.as_ptr()).collect();
            let x_ptrs: Vec<*const f32> = (0..m)
                .map(|t| unsafe { lats.as_ptr().add(t * MISTRAL5_MOE_LATENT_DIM) })
                .collect();
            let mut m4_buf = kernels::Q8Batch4Buf::default();
            let q8_m4_ptr = if m == 4 {
                m4_buf.quantize_from_ptrs(
                    [x_ptrs[0], x_ptrs[1], x_ptrs[2], x_ptrs[3]],
                    MISTRAL5_MOE_LATENT_DIM / 32,
                );
                m4_buf.blks.as_ptr()
            } else {
                std::ptr::null()
            };
            let mut hidden = vec![0.0f32; MISTRAL5_MOE_HIDDEN_DIM * m];
            let mut gmasks = vec![0u32; MISTRAL5_MOE_HIDDEN_DIM / 32];
            let mut acgs = Vec::with_capacity(128);
            let mut amasks = Vec::with_capacity(128);
            let mut out = vec![0.0f32; MISTRAL5_MOE_LATENT_DIM * m];
            let n_it = 32usize;
            for i in 0..n_it {
                let off = (i % n_experts_pool) * blob_bytes;
                let up_ptr = unsafe { blobs.as_ptr().add(off) };
                let down_ptr = unsafe { blobs.as_ptr().add(off + MISTRAL5_EXPERT_UP_BYTES) };
                let t0 = std::time::Instant::now();
                kernels::mxfp4_up_q8_rows_relu2_masks(
                    up_ptr,
                    (MISTRAL5_MOE_LATENT_DIM / 32) * 17,
                    &q8_blks,
                    q8_m4_ptr,
                    &x_ptrs,
                    true,
                    hidden.as_mut_ptr(),
                    gmasks.as_mut_ptr(),
                    0,
                    MISTRAL5_MOE_HIDDEN_DIM,
                    MISTRAL5_MOE_CLAMP,
                );
                let t1 = std::time::Instant::now();
                kernels::compact_group_masks(&gmasks, &mut acgs, &mut amasks);
                kernels::mxfp4_sparse_down_colmajor_rows(
                    down_ptr,
                    MISTRAL5_MOE_LATENT_DIM,
                    &acgs,
                    &amasks,
                    hidden.as_ptr(),
                    m,
                    out.as_mut_ptr(),
                    MISTRAL5_MOE_LATENT_DIM,
                    0,
                    MISTRAL5_MOE_LATENT_DIM,
                    0.25,
                );
                let t2 = std::time::Instant::now();
                if i >= 4 {
                    up_ns_sum += (t1 - t0).as_nanos() as u64;
                    down_ns_sum += (t2 - t1).as_nanos() as u64;
                }
            }
            let cnt = (n_it - 4) as f64;
            eprintln!(
                "1-Ecore M={m}: W_up={:.1} us/exp ({:.1} us/16), W_down={:.1} us/exp ({:.1} us/16)",
                (up_ns_sum as f64 / 1e3) / cnt,
                (up_ns_sum as f64 / 1e3) / cnt / 16.0,
                (down_ns_sum as f64 / 1e3) / cnt,
                (down_ns_sum as f64 / 1e3) / cnt / 16.0,
            );
        }
    }

    #[test]
    fn moebell_worker_and_coordinator_panics_nested_windows_and_bounds_safety() {
        let allowed = caldera_hal::allowed_cpu_set();
        let cores = if allowed.len() >= 2 {
            vec![allowed[0], allowed[1]]
        } else {
            vec![allowed.first().copied().unwrap_or(0); 2]
        };
        let latent_dim = 64usize;
        let hidden_dim = 128usize;
        let mut blob_vec = make_mxfp4_matrix(hidden_dim, latent_dim, 91);
        blob_vec.extend_from_slice(&make_mxfp4_matrix(latent_dim, hidden_dim, 92));
        let blob = Arc::new(blob_vec);

        struct AtomicPinGuard<'a>(&'a AtomicU32);
        impl Drop for AtomicPinGuard<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::AcqRel);
            }
        }

        let pins = Arc::new(AtomicU32::new(0));
        let pins_p = Arc::clone(&pins);
        let b_worker = Arc::clone(&blob);
        let src_worker = Arc::new(TestBellHostSource::new(
            move |_chunk_idx, f| {
                pins_p.fetch_add(1, Ordering::AcqRel);
                let _guard = AtomicPinGuard(&pins_p);
                f(b_worker.as_slice());
                true
            },
            |_l, _e, _dst| Err(CpuError::InvalidDimensions("no disk".into())),
        ));

        let owned = OwnedBellRegion::allocate(16 * latent_dim).unwrap();
        let region = owned.as_mapped();
        let shared = SharedMoeBell::with_cores(cores.clone(), MAX_UMWAIT_US, None).unwrap();
        let layout = BellSourceLayout::new(1, 4, blob.len(), blob.len()).with_region(region);
        let sid = shared.register_source(src_worker, layout);
        let bell = shared.client(sid);

        assert_eq!(bell.active_window_ref_count(), 0);
        let g_outer = bell.enter_active_window();
        assert_eq!(bell.active_window_ref_count(), 1);
        {
            let _g_inner = bell.enter_active_window();
            assert_eq!(bell.active_window_ref_count(), 2);
        }
        assert_eq!(bell.active_window_ref_count(), 1);
        drop(g_outer);
        assert_eq!(bell.active_window_ref_count(), 0);

        let overflow_task = [BellExpertTask {
            expert_id: 0,
            batch_count: u32::MAX,
            lat_offset_elems: u32::MAX - 4,
            out_offset_elems: 0,
            weight: 1.0,
            flags: BELL_FLAG_ALLOW_MULTI_BATCH,
            status: BELL_STATUS_PENDING,
            reserved: 0,
        }];
        let ov_summary = bell
            .dispatch_and_wait(
                0,
                latent_dim as u32,
                hidden_dim as u32,
                16.0,
                &overflow_task,
                1,
            )
            .unwrap();
        assert_eq!(ov_summary.status, BELL_STATUS_ERROR);
        assert_eq!(ov_summary.executed_cpu, 0);

        shared.inject_worker_panic_once();
        let mut wave_tasks = Vec::new();
        for e in 0..4u32 {
            wave_tasks.push(BellExpertTask {
                expert_id: e,
                batch_count: 1,
                lat_offset_elems: 0,
                out_offset_elems: ((4 + e as usize) * latent_dim) as u32,
                weight: 1.0,
                flags: 0,
                status: BELL_STATUS_PENDING,
                reserved: 0,
            });
        }
        let panic_summary = bell
            .dispatch_and_wait(
                0,
                latent_dim as u32,
                hidden_dim as u32,
                16.0,
                &wave_tasks,
                2,
            )
            .unwrap();
        assert_eq!(panic_summary.seq, 2);
        assert_eq!(panic_summary.status, BELL_STATUS_ERROR);
        assert_eq!(bell.done_seq(), 2);
        assert_eq!(pins.load(Ordering::Acquire), 0);
        drop(bell);
        shared.unregister_source(sid);
        drop(shared);

        let pins2 = Arc::new(AtomicU32::new(0));
        let p2_pin = Arc::clone(&pins2);
        let b_coord = Arc::clone(&blob);
        let src_coord_panic = Arc::new(TestBellHostSource::new(
            move |chunk_idx, f| {
                if chunk_idx == 1 {
                    panic!("injected with_chunk_bytes coordinator panic");
                }
                p2_pin.fetch_add(1, Ordering::AcqRel);
                let _guard = AtomicPinGuard(&p2_pin);
                f(b_coord.as_slice());
                true
            },
            |_l, _e, _dst| Err(CpuError::InvalidDimensions("no disk".into())),
        ));
        let owned2 = OwnedBellRegion::allocate(8 * latent_dim).unwrap();
        let shared2 = SharedMoeBell::with_cores(cores, MAX_UMWAIT_US, None).unwrap();
        let layout2 =
            BellSourceLayout::new(1, 2, blob.len(), blob.len()).with_region(owned2.as_mapped());
        let sid2 = shared2.register_source(src_coord_panic, layout2);
        let bell2 = shared2.client(sid2);
        let coord_tasks = [
            BellExpertTask {
                expert_id: 0,
                batch_count: 1,
                lat_offset_elems: 0,
                out_offset_elems: (2 * latent_dim) as u32,
                weight: 1.0,
                flags: 0,
                status: BELL_STATUS_PENDING,
                reserved: 0,
            },
            BellExpertTask {
                expert_id: 1,
                batch_count: 1,
                lat_offset_elems: 0,
                out_offset_elems: (3 * latent_dim) as u32,
                weight: 1.0,
                flags: 0,
                status: BELL_STATUS_PENDING,
                reserved: 0,
            },
        ];
        let coord_sum = bell2
            .dispatch_and_wait(
                0,
                latent_dim as u32,
                hidden_dim as u32,
                16.0,
                &coord_tasks,
                1,
            )
            .unwrap();
        assert_eq!(coord_sum.status, BELL_STATUS_ERROR);
        assert_eq!(bell2.done_seq(), 1);
        assert_eq!(pins2.load(Ordering::Acquire), 0);
        drop(bell2);
        shared2.unregister_source(sid2);
        drop(shared2);

        let w_dummy = vec![0u8; 64 * MXFP4_BLOCK_BYTES];
        let mut out_dummy = vec![0.0f32; 64];
        let bad_bounds = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            kernels::mxfp4_sparse_down_colmajor_rows(
                w_dummy.as_ptr(),
                64,
                &[],
                &[],
                std::ptr::null(),
                1,
                out_dummy.as_mut_ptr(),
                64,
                0,
                32,
                1.0,
            );
        }));
        assert!(bad_bounds.is_err());
    }

    fn make_f16_matrix(rows: usize, cols: usize, seed: usize) -> Vec<u8> {
        let mut weights = vec![0u8; rows * cols * 2];
        for r in 0..rows {
            for c in 0..cols {
                let v = (((r * 13 + c * 7 + seed) % 37) as f32 - 18.0) * 0.03125;
                let b = f32_to_f16(v).to_le_bytes();
                let idx = (r * cols + c) * 2;
                weights[idx] = b[0];
                weights[idx + 1] = b[1];
            }
        }
        weights
    }

    fn pack_k4_scales(sc: [u8; 8], m: [u8; 8]) -> [u8; 12] {
        let mut out = [0u8; 12];
        for j in 0..4 {
            out[j] = (sc[j] & 63) | ((sc[j + 4] & 0x30) << 2);
            out[j + 4] = (m[j] & 63) | ((m[j + 4] & 0x30) << 2);
            out[j + 8] = (sc[j + 4] & 0x0f) | ((m[j + 4] & 0x0f) << 4);
        }
        out
    }

    fn make_q4_k_matrix(rows: usize, cols: usize, seed: usize) -> Vec<u8> {
        let n_blocks = cols / Q4_K_BLOCK_ELEMS;
        let row_bytes = n_blocks * Q4_K_BLOCK_BYTES;
        let mut weights = vec![0u8; rows * row_bytes];
        for r in 0..rows {
            for b in 0..n_blocks {
                let base = r * row_bytes + b * Q4_K_BLOCK_BYTES;
                let d = f32_to_f16(0.02 + ((r + b + seed) % 5) as f32 * 0.005).to_le_bytes();
                let dm = f32_to_f16(0.01 + ((r * 3 + b + seed) % 4) as f32 * 0.004).to_le_bytes();
                weights[base] = d[0];
                weights[base + 1] = d[1];
                weights[base + 2] = dm[0];
                weights[base + 3] = dm[1];
                let mut sc = [0u8; 8];
                let mut m = [0u8; 8];
                for j in 0..8 {
                    sc[j] = ((r * 7 + b * 5 + j * 11 + seed) % 63 + 1) as u8;
                    m[j] = ((r * 13 + b * 3 + j * 17 + seed) % 63) as u8;
                }
                weights[base + 4..base + 16].copy_from_slice(&pack_k4_scales(sc, m));
                for i in 0..128 {
                    let lo = ((r * 11 + b * 19 + i * 7 + seed) & 0x0f) as u8;
                    let hi = ((r * 5 + b * 23 + i * 13 + seed) & 0x0f) as u8;
                    weights[base + 16 + i] = lo | (hi << 4);
                }
            }
        }
        weights
    }

    fn make_q5_k_matrix(rows: usize, cols: usize, seed: usize) -> Vec<u8> {
        let n_blocks = cols / Q5_K_BLOCK_ELEMS;
        let row_bytes = n_blocks * Q5_K_BLOCK_BYTES;
        let mut weights = vec![0u8; rows * row_bytes];
        for r in 0..rows {
            for b in 0..n_blocks {
                let base = r * row_bytes + b * Q5_K_BLOCK_BYTES;
                let d = f32_to_f16(0.015 + ((r + b + seed) % 5) as f32 * 0.004).to_le_bytes();
                let dm = f32_to_f16(0.008 + ((r * 2 + b + seed) % 4) as f32 * 0.003).to_le_bytes();
                weights[base] = d[0];
                weights[base + 1] = d[1];
                weights[base + 2] = dm[0];
                weights[base + 3] = dm[1];
                let mut sc = [0u8; 8];
                let mut m = [0u8; 8];
                for j in 0..8 {
                    sc[j] = ((r * 9 + b * 7 + j * 13 + seed) % 63 + 1) as u8;
                    m[j] = ((r * 5 + b * 11 + j * 19 + seed) % 63) as u8;
                }
                weights[base + 4..base + 16].copy_from_slice(&pack_k4_scales(sc, m));
                for i in 0..32 {
                    weights[base + 16 + i] = ((r * 17 + b * 31 + i * 29 + seed) & 0xff) as u8;
                }
                for i in 0..128 {
                    let lo = ((r * 13 + b * 17 + i * 9 + seed) & 0x0f) as u8;
                    let hi = ((r * 7 + b * 29 + i * 5 + seed) & 0x0f) as u8;
                    weights[base + 48 + i] = lo | (hi << 4);
                }
            }
        }
        weights
    }

    fn make_q6_k_matrix(rows: usize, cols: usize, seed: usize) -> Vec<u8> {
        let n_blocks = cols / Q6_K_BLOCK_ELEMS;
        let row_bytes = n_blocks * Q6_K_BLOCK_BYTES;
        let mut weights = vec![0u8; rows * row_bytes];
        for r in 0..rows {
            for b in 0..n_blocks {
                let base = r * row_bytes + b * Q6_K_BLOCK_BYTES;
                for i in 0..128 {
                    let lo = ((r * 11 + b * 7 + i * 5 + seed) & 0x0f) as u8;
                    let hi = ((r * 3 + b * 13 + i * 17 + seed) & 0x0f) as u8;
                    weights[base + i] = lo | (hi << 4);
                }
                for i in 0..64 {
                    weights[base + 128 + i] = ((r * 23 + b * 19 + i * 31 + seed) & 0xff) as u8;
                }
                for i in 0..16 {
                    let sv = (((r * 7 + b * 11 + i * 13 + seed) % 61) as i32) - 30;
                    weights[base + 192 + i] = (sv as i8) as u8;
                }
                let d = f32_to_f16(0.012 + ((r + b + seed) % 6) as f32 * 0.003).to_le_bytes();
                weights[base + 208] = d[0];
                weights[base + 209] = d[1];
            }
        }
        weights
    }

    #[test]
    fn k_quants_f16_bf16_q8_mxfp4_dispatch_dequant_and_mwaitx_checks() {
        let caps = HardwareCaps::detect();
        assert_eq!(has_mwaitx(), caps.cpu.has_mwaitx);
        assert_eq!(has_avx512f(), caps.cpu.has_avx512f);
        let _ = (has_avx512_vnni(), has_avx512_bf16());

        let atom_imm = AtomicU32::new(7);
        assert_eq!(
            wait_until_ne_umwait_futex(&atom_imm, 0, None, MAX_UMWAIT_US, None),
            WaitOutcome::Immediate
        );

        let atom_f = Arc::new(AtomicU32::new(0));
        let a_clone = Arc::clone(&atom_f);
        let th = thread::spawn(move || wait_until_ne_umwait_futex(&a_clone, 0, None, 1, Some(500)));
        thread::sleep(Duration::from_millis(5));
        atom_f.store(1, Ordering::SeqCst);
        futex_wake_all(&atom_f);
        assert!(matches!(
            th.join().unwrap(),
            WaitOutcome::Futex | WaitOutcome::Umwait | WaitOutcome::Mwaitx
        ));

        for cols in [13usize, 16, 31, 32, 64, 517] {
            let wf16 = make_f16_matrix(1, cols, 3);
            let wbf16 = make_bf16_matrix(1, cols, 5);
            let x = make_input(cols, 9);

            let f16_ref = f16_dot_scalar(&wf16, &x);
            assert!((f16_ref - f16_dot(&wf16, &x)).abs() < 1e-4);
            if let Some(v) = f16_dot_avx2(&wf16, &x) {
                assert!((f16_ref - v).abs() < 1e-4);
            }
            if let Some(v) = f16_dot_avx512(&wf16, &x) {
                assert!((f16_ref - v).abs() < 1e-4);
            }

            let bf16_ref = bf16_dot_scalar(&wbf16, &x);
            assert!((bf16_ref - bf16_dot(&wbf16, &x)).abs() < 1e-4);
            if let Some(v) = bf16_dot_avx2(&wbf16, &x) {
                assert!((bf16_ref - v).abs() < 1e-4);
            }
            if let Some(v) = bf16_dot_avx512(&wbf16, &x) {
                assert!((bf16_ref - v).abs() < 1e-4);
            }
        }

        let kcols = 1024usize;
        let xk = make_input(kcols, 21);

        let w_q8 = make_q8_0_matrix(1, kcols, 11);
        let q8_ref = q8_0_dot_scalar(&w_q8, &xk);
        assert!((q8_ref - q8_0_dot(&w_q8, &xk)).abs() < 1e-3);
        if let Some(v) = q8_0_dot_avx512(&w_q8, &xk) {
            assert!((q8_ref - v).abs() < 1e-3);
        }
        let mut deq_q8 = vec![0.0f32; kcols];
        dequant_q8_0_row(&w_q8, &mut deq_q8).unwrap();
        let q8_from_deq: f32 = deq_q8.iter().zip(xk.iter()).map(|(a, b)| a * b).sum();
        assert!((q8_ref - q8_from_deq).abs() < 1e-3);

        let w_mx = make_mxfp4_matrix(1, kcols, 15);
        let mx_ref = mxfp4_dot_scalar(&w_mx, &xk);
        assert!((mx_ref - mxfp4_dot(&w_mx, &xk)).abs() < 1e-3);
        if let Some(v) = mxfp4_dot_avx512(&w_mx, &xk) {
            assert!((mx_ref - v).abs() < 1e-3);
        }

        let w_q4k = make_q4_k_matrix(1, kcols, 17);
        let q4_ref = q4_k_dot_scalar(&w_q4k, &xk);
        assert!((q4_ref - q4_k_dot(&w_q4k, &xk)).abs() < 1e-3);
        if let Some(v) = q4_k_dot_avx2(&w_q4k, &xk) {
            assert!((q4_ref - v).abs() < 1e-3);
        }
        if let Some(v) = q4_k_dot_avx512(&w_q4k, &xk) {
            assert!((q4_ref - v).abs() < 1e-3);
        }
        let mut deq_q4 = vec![0.0f32; kcols];
        dequant_q4_k_row(&w_q4k, &mut deq_q4).unwrap();
        let q4_from_deq: f32 = deq_q4.iter().zip(xk.iter()).map(|(a, b)| a * b).sum();
        assert!((q4_ref - q4_from_deq).abs() < 1e-3);

        let w_q5k = make_q5_k_matrix(1, kcols, 23);
        let q5_ref = q5_k_dot_scalar(&w_q5k, &xk);
        assert!((q5_ref - q5_k_dot(&w_q5k, &xk)).abs() < 1e-3);
        if let Some(v) = q5_k_dot_avx2(&w_q5k, &xk) {
            assert!((q5_ref - v).abs() < 1e-3);
        }
        if let Some(v) = q5_k_dot_avx512(&w_q5k, &xk) {
            assert!((q5_ref - v).abs() < 1e-3);
        }
        let mut deq_q5 = vec![0.0f32; kcols];
        dequant_q5_k_row(&w_q5k, &mut deq_q5).unwrap();
        let q5_from_deq: f32 = deq_q5.iter().zip(xk.iter()).map(|(a, b)| a * b).sum();
        assert!((q5_ref - q5_from_deq).abs() < 1e-3);

        let w_q6k = make_q6_k_matrix(1, kcols, 29);
        let q6_ref = q6_k_dot_scalar(&w_q6k, &xk);
        assert!((q6_ref - q6_k_dot(&w_q6k, &xk)).abs() < 1e-3);
        if let Some(v) = q6_k_dot_avx2(&w_q6k, &xk) {
            assert!((q6_ref - v).abs() < 1e-3);
        }
        if let Some(v) = q6_k_dot_avx512(&w_q6k, &xk) {
            assert!((q6_ref - v).abs() < 1e-3);
        }
        let mut deq_q6 = vec![0.0f32; kcols];
        dequant_q6_k_row(&w_q6k, &mut deq_q6).unwrap();
        let q6_from_deq: f32 = deq_q6.iter().zip(xk.iter()).map(|(a, b)| a * b).sum();
        assert!((q6_ref - q6_from_deq).abs() < 1e-3);

        let rows_p = 96usize;
        let cols_p = 512usize;
        let row_bytes_q4 = (cols_p / Q4_K_BLOCK_ELEMS) * Q4_K_BLOCK_BYTES;
        let mat_q4 = make_q4_k_matrix(rows_p, cols_p, 41);
        let xp = make_input(cols_p, 43);
        let mut out_par = vec![0.0f32; rows_p];
        cpu_matvec_parallel(&mat_q4, row_bytes_q4, &xp, &mut out_par, rows_p, q4_k_dot).unwrap();
        for (r, &got) in out_par.iter().enumerate() {
            let exp = q4_k_dot_scalar(&mat_q4[r * row_bytes_q4..(r + 1) * row_bytes_q4], &xp);
            assert!((got - exp).abs() < 1e-3, "row {r}: got={got} exp={exp}");
        }
    }

    #[test]
    fn up_q8_and_sparse_down_tight_parity_m1_to_m8_edge_cases() {
        const E2M1_VALS: [f64; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        let ref_up_from_q8 = |weights: &[u8],
                              row_bytes: usize,
                              q8s: &[kernels::Q8TokenBuf],
                              rows: usize,
                              clamp: f32|
         -> (Vec<f32>, Vec<u32>) {
            let batch = q8s.len();
            let n_blocks = row_bytes / MXFP4_BLOCK_BYTES;
            let mut hidden = vec![0.0f32; rows * batch];
            let mut gmasks = vec![0u32; rows / 32];
            for (cg, gm_slot) in gmasks.iter_mut().enumerate().take(rows / 32) {
                let mut gm = 0u32;
                for j in 0..32 {
                    let r = cg * 32 + j;
                    let row = &weights[r * row_bytes..(r + 1) * row_bytes];
                    let mut any_pos = false;
                    for (t, q8) in q8s.iter().enumerate() {
                        let mut acc = 0.0f64;
                        for b in 0..n_blocks {
                            let base = b * MXFP4_BLOCK_BYTES;
                            let sc = f64::from(e8m0_to_f32(row[base]));
                            let blk = &q8.blks[b];
                            let d = f64::from(blk.scale);
                            let mut isum = 0.0f64;
                            for i in 0..16 {
                                let byte = row[base + 1 + i];
                                isum += E2M1_VALS[(byte & 0x0f) as usize] * f64::from(blk.q[i]);
                                isum += E2M1_VALS[(byte >> 4) as usize] * f64::from(blk.q[16 + i]);
                            }
                            acc += (sc * d) * isum;
                        }
                        let v = relu2_clamped(acc as f32, clamp);
                        hidden[r * batch + t] = v;
                        if v > 0.0 {
                            any_pos = true;
                        }
                    }
                    if any_pos {
                        gm |= 1u32 << j;
                    }
                }
                *gm_slot = gm;
            }
            (hidden, gmasks)
        };

        let check_tight = |got: &[f32], exp: &[f32], label: &str| {
            assert_eq!(got.len(), exp.len());
            let mut max_abs = 0.0f64;
            let mut max_ref = 1.0f64;
            let mut err_sq = 0.0f64;
            let mut ref_sq = 0.0f64;
            for (&g, &e) in got.iter().zip(exp.iter()) {
                assert!(g.is_finite(), "{label}: non-finite {g}");
                let ef = f64::from(e);
                if ef.abs() > max_ref {
                    max_ref = ef.abs();
                }
                let d = (f64::from(g) - ef).abs();
                if d > max_abs {
                    max_abs = d;
                }
                err_sq += d * d;
                ref_sq += ef * ef;
            }
            let rel_l2 = if ref_sq > 0.0 {
                (err_sq / ref_sq).sqrt()
            } else {
                err_sq.sqrt()
            };
            let abs_limit = 1e-5 * max_ref;
            assert!(
                max_abs < abs_limit && rel_l2 < 1e-6,
                "{label}: max_abs={max_abs:.6e} (limit={abs_limit:.6e}) rel_l2={rel_l2:.6e}"
            );
        };

        for &(latent_dim, hidden_dim, clamp) in &[
            (32usize, 32usize, 16.0f32),
            (96usize, 64usize, 16.0f32),
            (160usize, 96usize, 0.75f32),
            (768usize, 160usize, 16.0f32),
            (128usize, 64usize, 0.0f32),
        ] {
            let up = make_mxfp4_matrix(hidden_dim, latent_dim, 701 + latent_dim + hidden_dim);
            let row_bytes = (latent_dim / MXFP4_BLOCK_ELEMS) * MXFP4_BLOCK_BYTES;
            for &batch in &[1usize, 2, 3, 4, 5, 8] {
                let mut lats = Vec::with_capacity(batch * latent_dim);
                let mut q8s = vec![kernels::Q8TokenBuf::default(); batch];
                for (t, q8) in q8s.iter_mut().enumerate().take(batch) {
                    let xt: Vec<f32> = (0..latent_dim)
                        .map(|i| (((i * 23 + t * 17 + batch * 7) % 31) as f32 - 12.0) * 0.125)
                        .collect();
                    q8.quantize_from(&xt);
                    lats.extend_from_slice(&xt);
                }
                let q8_blks: Vec<*const kernels::Q8Block> =
                    q8s.iter().map(|b| b.blks.as_ptr()).collect();
                let x_ptrs: Vec<*const f32> = (0..batch)
                    .map(|t| unsafe { lats.as_ptr().add(t * latent_dim) })
                    .collect();
                let (exp_hid, exp_gm) = ref_up_from_q8(&up, row_bytes, &q8s, hidden_dim, clamp);

                let mut m4_buf = kernels::Q8Batch4Buf::default();
                let m4_variants: Vec<(*const kernels::Q8Block4, &str)> = if batch == 4 {
                    m4_buf.quantize_from_ptrs(
                        [x_ptrs[0], x_ptrs[1], x_ptrs[2], x_ptrs[3]],
                        latent_dim / MXFP4_BLOCK_ELEMS,
                    );
                    vec![(m4_buf.blks.as_ptr(), "m4"), (std::ptr::null(), "blks4")]
                } else {
                    vec![(std::ptr::null(), "blks")]
                };

                for (q8_m4_ptr, tag) in m4_variants {
                    let mut got_hid = vec![0.0f32; hidden_dim * batch];
                    let mut got_gm = vec![0u32; hidden_dim / 32];
                    kernels::mxfp4_up_q8_rows_relu2_masks(
                        up.as_ptr(),
                        row_bytes,
                        &q8_blks,
                        q8_m4_ptr,
                        &x_ptrs,
                        true,
                        got_hid.as_mut_ptr(),
                        got_gm.as_mut_ptr(),
                        0,
                        hidden_dim,
                        clamp,
                    );
                    assert_eq!(
                        got_gm, exp_gm,
                        "dispatch gmask mismatch lat={latent_dim} hid={hidden_dim} b={batch} {tag}"
                    );
                    check_tight(
                        &got_hid,
                        &exp_hid,
                        &format!("dispatch lat={latent_dim} hid={hidden_dim} b={batch} {tag}"),
                    );

                    #[cfg(target_arch = "x86_64")]
                    if std::arch::is_x86_feature_detected!("avx2")
                        && std::arch::is_x86_feature_detected!("fma")
                    {
                        let mut avx2_hid = vec![0.0f32; hidden_dim * batch];
                        let mut avx2_gm = vec![0u32; hidden_dim / 32];
                        unsafe {
                            kernels::mxfp4_up_q8_rows_avx2(
                                up.as_ptr(),
                                row_bytes,
                                &q8_blks,
                                q8_m4_ptr,
                                avx2_hid.as_mut_ptr(),
                                avx2_gm.as_mut_ptr(),
                                0,
                                hidden_dim,
                                clamp,
                            );
                        }
                        assert_eq!(
                            avx2_gm, exp_gm,
                            "avx2 gmask mismatch lat={latent_dim} hid={hidden_dim} b={batch} {tag}"
                        );
                        check_tight(
                            &avx2_hid,
                            &exp_hid,
                            &format!("avx2 lat={latent_dim} hid={hidden_dim} b={batch} {tag}"),
                        );
                    }
                }
            }
        }

        let latent_dim = 192usize;
        let hidden_dim = 128usize;
        let row_bytes = (latent_dim / MXFP4_BLOCK_ELEMS) * MXFP4_BLOCK_BYTES;
        let mut up_all_pos = vec![0u8; hidden_dim * row_bytes];
        let mut up_all_neg = vec![0u8; hidden_dim * row_bytes];
        for r in 0..hidden_dim {
            for b in 0..(latent_dim / MXFP4_BLOCK_ELEMS) {
                let base = r * row_bytes + b * MXFP4_BLOCK_BYTES;
                up_all_pos[base] = 129;
                up_all_neg[base] = 129;
                for i in 0..16 {
                    up_all_pos[base + 1 + i] = 0x77;
                    up_all_neg[base + 1 + i] = 0xff;
                }
            }
        }
        let down_rm = make_mxfp4_matrix(latent_dim, hidden_dim, 999);
        let mut down_cm = down_rm.clone();
        mxfp4_permute_down_colmajor(&mut down_cm, latent_dim, hidden_dim);

        for &batch in &[1usize, 2, 3, 4, 5, 8] {
            let lats = vec![1.0f32; batch * latent_dim];
            let mut q8s = vec![kernels::Q8TokenBuf::default(); batch];
            for (t, q8) in q8s.iter_mut().enumerate().take(batch) {
                q8.quantize_from(&lats[t * latent_dim..(t + 1) * latent_dim]);
            }
            let q8_blks: Vec<*const kernels::Q8Block> =
                q8s.iter().map(|b| b.blks.as_ptr()).collect();
            let x_ptrs: Vec<*const f32> = (0..batch)
                .map(|t| unsafe { lats.as_ptr().add(t * latent_dim) })
                .collect();
            let mut m4_buf = kernels::Q8Batch4Buf::default();
            let q8_m4_ptr = if batch == 4 {
                m4_buf.quantize_from_ptrs(
                    [x_ptrs[0], x_ptrs[1], x_ptrs[2], x_ptrs[3]],
                    latent_dim / MXFP4_BLOCK_ELEMS,
                );
                m4_buf.blks.as_ptr()
            } else {
                std::ptr::null()
            };

            let mut hid_zero = vec![0.0f32; hidden_dim * batch];
            let mut gm_zero = vec![u32::MAX; hidden_dim / 32];
            kernels::mxfp4_up_q8_rows_relu2_masks(
                up_all_neg.as_ptr(),
                row_bytes,
                &q8_blks,
                q8_m4_ptr,
                &x_ptrs,
                true,
                hid_zero.as_mut_ptr(),
                gm_zero.as_mut_ptr(),
                0,
                hidden_dim,
                4.0,
            );
            assert!(gm_zero.iter().all(|&m| m == 0), "all-neg batch={batch}");

            let mut hid_all = vec![0.0f32; hidden_dim * batch];
            let mut gm_all = vec![0u32; hidden_dim / 32];
            kernels::mxfp4_up_q8_rows_relu2_masks(
                up_all_pos.as_ptr(),
                row_bytes,
                &q8_blks,
                q8_m4_ptr,
                &x_ptrs,
                true,
                hid_all.as_mut_ptr(),
                gm_all.as_mut_ptr(),
                0,
                hidden_dim,
                4.0,
            );
            assert!(
                gm_all.iter().all(|&m| m == u32::MAX),
                "all-pos batch={batch}"
            );
            for &v in &hid_all {
                assert!((v - 16.0).abs() < 1e-4, "clamped sat got={v}");
            }

            let mut acgs = Vec::new();
            let mut amasks = Vec::new();
            kernels::compact_group_masks(&gm_all, &mut acgs, &mut amasks);
            let mut got_down = vec![0.0f32; batch * latent_dim];
            kernels::mxfp4_sparse_down_colmajor_rows(
                down_cm.as_ptr(),
                latent_dim,
                &acgs,
                &amasks,
                hid_all.as_ptr(),
                batch,
                got_down.as_mut_ptr(),
                latent_dim,
                0,
                latent_dim,
                0.5,
            );
            let down_rb = (hidden_dim / MXFP4_BLOCK_ELEMS) * MXFP4_BLOCK_BYTES;
            for t in 0..batch {
                let mut h_t = vec![0.0f32; hidden_dim];
                for r in 0..hidden_dim {
                    h_t[r] = hid_all[r * batch + t];
                }
                let mut exp_t = vec![0.0f32; latent_dim];
                for row in 0..latent_dim {
                    exp_t[row] =
                        mxfp4_dot_scalar(&down_rm[row * down_rb..(row + 1) * down_rb], &h_t) * 0.5;
                }
                check_tight(
                    &got_down[t * latent_dim..(t + 1) * latent_dim],
                    &exp_t,
                    &format!("sparse_down all-active batch={batch} t={t}"),
                );
            }
        }
    }

    #[test]
    fn moe_bell_batches_disk_fallbacks_with_page_aligned_buffers() {
        let latent_dim = 64usize;
        let hidden_dim = 64usize;
        let up_rb = (latent_dim / MXFP4_BLOCK_ELEMS) * MXFP4_BLOCK_BYTES;
        let down_rb = (hidden_dim / MXFP4_BLOCK_ELEMS) * MXFP4_BLOCK_BYTES;
        let blob_bytes = hidden_dim * up_rb + latent_dim * down_rb;

        let mut blobs: Vec<Vec<u8>> = Vec::new();
        for e in 0..4usize {
            let mut b = make_mxfp4_matrix(hidden_dim, latent_dim, 100 + e);
            b.extend_from_slice(&make_mxfp4_matrix(latent_dim, hidden_dim, 200 + e));
            assert_eq!(b.len(), blob_bytes);
            blobs.push(b);
        }
        let blobs_arc = Arc::new(blobs);
        let batch_calls = Arc::new(AtomicUsize::new(0));
        let single_calls = Arc::new(AtomicUsize::new(0));
        let all_aligned = Arc::new(AtomicBool::new(true));

        let b_single = Arc::clone(&blobs_arc);
        let b_batch = Arc::clone(&blobs_arc);
        let sc = Arc::clone(&single_calls);
        let bc = Arc::clone(&batch_calls);
        let al = Arc::clone(&all_aligned);

        let src = Arc::new(TestBellHostSource::with_batch(
            |_chunk_idx, _f| false,
            move |_layer, eid, dst| {
                sc.fetch_add(1, Ordering::Relaxed);
                let src_blob = &b_single[eid];
                dst[..src_blob.len()].copy_from_slice(src_blob);
                Ok(src_blob.len())
            },
            move |_layer, reqs| {
                bc.fetch_add(1, Ordering::Relaxed);
                let mut total = 0usize;
                for (eid, dst) in reqs.iter_mut() {
                    if !(dst.as_ptr() as usize).is_multiple_of(4096) {
                        al.store(false, Ordering::Relaxed);
                    }
                    let src_blob = &b_batch[*eid];
                    dst[..src_blob.len()].copy_from_slice(src_blob);
                    total += src_blob.len();
                }
                Ok(total)
            },
        ));

        let mut owned = OwnedBellRegion::allocate(16 * latent_dim).unwrap();
        let region = owned.as_mapped();
        let shared = SharedMoeBell::with_cores(Vec::new(), 0, None).unwrap();
        let layout = BellSourceLayout::new(1, 4, blob_bytes, blob_bytes).with_region(region);
        let sid = shared.register_source(src, layout);
        let bell = shared.client(sid);
        let x: Vec<f32> = (0..latent_dim)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.25)
            .collect();
        for t in 0..4usize {
            owned.payload_mut_slice()[t * latent_dim..(t + 1) * latent_dim].copy_from_slice(&x);
        }
        let tasks: Vec<BellExpertTask> = (0..4u32)
            .map(|e| BellExpertTask {
                expert_id: e,
                batch_count: 1,
                lat_offset_elems: e * latent_dim as u32,
                out_offset_elems: (4 + e) * latent_dim as u32,
                weight: 1.0,
                flags: 0,
                status: BELL_STATUS_PENDING,
                reserved: 0,
            })
            .collect();
        let summary = bell
            .dispatch_and_wait(0, latent_dim as u32, hidden_dim as u32, 16.0, &tasks, 1)
            .unwrap();
        assert_eq!(summary.status, 0);
        assert_eq!(summary.executed_cpu, 4);
        assert_eq!(summary.disk_fallbacks, 4);
        assert_eq!(batch_calls.load(Ordering::Relaxed), 1);
        assert_eq!(single_calls.load(Ordering::Relaxed), 0);
        assert!(all_aligned.load(Ordering::Relaxed));
        drop(bell);
        shared.unregister_source(sid);
        drop(shared);
    }

    #[test]
    fn mxfp4_matmul_rows_avx512_and_avx2_parity_across_batches_odd_rows_and_e8m0_edges() {
        let scalar_matmul_ref = |weights: &[u8],
                                 row_bytes: usize,
                                 x_buf: &[f32],
                                 x_stride: usize,
                                 cols: usize,
                                 batch: usize,
                                 n_rows: usize,
                                 clamp: f32,
                                 weight_scale: f32,
                                 apply_relu2: bool,
                                 out_stride: usize,
                                 sentinel: f32|
         -> Vec<f32> {
            let mut out = vec![sentinel; batch * out_stride];
            for t in 0..batch {
                let x = &x_buf[t * x_stride..t * x_stride + cols];
                for r in 0..n_rows {
                    let row = &weights[r * row_bytes..(r + 1) * row_bytes];
                    let d = mxfp4_dot_scalar(row, x);
                    out[t * out_stride + r] = if apply_relu2 {
                        relu2_clamped(d, clamp)
                    } else {
                        d * weight_scale
                    };
                }
            }
            out
        };

        let check_buf = |got: &[f32], exp: &[f32], label: &str| {
            assert_eq!(got.len(), exp.len());
            for (idx, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
                if e.is_nan() {
                    assert!(g.is_nan(), "{label} idx={idx}: expected NaN, got {g}");
                    continue;
                }
                assert!(g.is_finite(), "{label} idx={idx}: non-finite {g} (exp {e})");
                let tol = 1e-5 * e.abs().max(1.0) + 1e-35;
                assert!(
                    (g - e).abs() <= tol,
                    "{label} idx={idx}: got={g} exp={e} diff={} tol={tol}",
                    (g - e).abs()
                );
            }
        };

        let sentinel = -9123.5f32;
        for &cols in &[32usize, 96, 768] {
            let row_bytes = (cols / MXFP4_BLOCK_ELEMS) * MXFP4_BLOCK_BYTES;
            let x_stride = cols + 13;
            for &n_rows in &[1usize, 2, 3, 4, 5, 7, 13, 33] {
                let out_stride = n_rows + 5;
                let w = make_mxfp4_matrix(n_rows, cols, 31 + cols + n_rows * 7);
                for &batch in &[1usize, 2, 3, 4, 5, 7, 8] {
                    let mut x_buf = vec![777.0f32; batch * x_stride];
                    for t in 0..batch {
                        let xt = make_input(cols, 500 + batch * 19 + t * 11 + n_rows);
                        x_buf[t * x_stride..t * x_stride + cols].copy_from_slice(&xt);
                    }
                    for &(apply_relu2, clamp, weight_scale) in &[
                        (false, 0.0f32, 1.0f32),
                        (false, 0.0f32, -0.375f32),
                        (true, 16.0f32, 1.0f32),
                        (true, 0.75f32, 1.0f32),
                        (true, 0.0f32, 1.0f32),
                    ] {
                        let exp = scalar_matmul_ref(
                            &w,
                            row_bytes,
                            &x_buf,
                            x_stride,
                            cols,
                            batch,
                            n_rows,
                            clamp,
                            weight_scale,
                            apply_relu2,
                            out_stride,
                            sentinel,
                        );
                        let mut got_fast = vec![sentinel; batch * out_stride];
                        kernels::mxfp4_matmul_rows_fast(
                            w.as_ptr(),
                            row_bytes,
                            x_buf.as_ptr(),
                            x_stride,
                            got_fast.as_mut_ptr(),
                            out_stride,
                            batch,
                            n_rows,
                            clamp,
                            weight_scale,
                            apply_relu2,
                        );
                        check_buf(
                            &got_fast,
                            &exp,
                            &format!(
                                "fast cols={cols} rows={n_rows} m={batch} relu2={apply_relu2} c={clamp} ws={weight_scale}"
                            ),
                        );

                        #[cfg(target_arch = "x86_64")]
                        {
                            let mut got_avx2_opt: Option<Vec<f32>> = None;
                            if std::arch::is_x86_feature_detected!("avx2")
                                && std::arch::is_x86_feature_detected!("fma")
                            {
                                let mut got_avx2 = vec![sentinel; batch * out_stride];
                                unsafe {
                                    kernels::mxfp4_matmul_rows_avx2_inner(
                                        w.as_ptr(),
                                        row_bytes,
                                        x_buf.as_ptr(),
                                        x_stride,
                                        got_avx2.as_mut_ptr(),
                                        out_stride,
                                        batch,
                                        n_rows,
                                        clamp,
                                        weight_scale,
                                        apply_relu2,
                                    );
                                }
                                check_buf(
                                    &got_avx2,
                                    &exp,
                                    &format!(
                                        "avx2 cols={cols} rows={n_rows} m={batch} relu2={apply_relu2}"
                                    ),
                                );
                                got_avx2_opt = Some(got_avx2);
                            }
                            if kernels::has_avx512_base() {
                                let mut got_512 = vec![sentinel; batch * out_stride];
                                unsafe {
                                    kernels::mxfp4_matmul_rows_avx512_inner(
                                        w.as_ptr(),
                                        row_bytes,
                                        x_buf.as_ptr(),
                                        x_stride,
                                        got_512.as_mut_ptr(),
                                        out_stride,
                                        batch,
                                        n_rows,
                                        clamp,
                                        weight_scale,
                                        apply_relu2,
                                    );
                                }
                                check_buf(
                                    &got_512,
                                    &exp,
                                    &format!(
                                        "avx512 cols={cols} rows={n_rows} m={batch} relu2={apply_relu2}"
                                    ),
                                );
                                if let Some(ref got_avx2) = got_avx2_opt {
                                    check_buf(
                                        &got_512,
                                        got_avx2,
                                        &format!(
                                            "avx512-vs-avx2 cols={cols} rows={n_rows} m={batch} relu2={apply_relu2}"
                                        ),
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }

        let cols = 128usize;
        let n_blocks = cols / MXFP4_BLOCK_ELEMS;
        let row_bytes = n_blocks * MXFP4_BLOCK_BYTES;
        let n_rows = 7usize;
        let mut w_sub = make_mxfp4_matrix(n_rows, cols, 811);
        let edge_scales = [0u8, 1, 2, 127];
        for r in 0..n_rows {
            for b in 0..n_blocks {
                w_sub[r * row_bytes + b * MXFP4_BLOCK_BYTES] = edge_scales[(r + b) % 4];
            }
        }
        for &batch in &[1usize, 2, 3, 4, 5, 7, 8] {
            let mut x_huge = vec![0.0f32; batch * cols];
            for (i, slot) in x_huge.iter_mut().enumerate() {
                *slot = if i % 2 == 0 { 1.5e30 } else { -0.75e30 };
            }
            let mut w_only_sub = w_sub.clone();
            for r in 0..n_rows {
                for b in 0..n_blocks {
                    w_only_sub[r * row_bytes + b * MXFP4_BLOCK_BYTES] = ((r + b) % 2) as u8;
                }
            }
            let exp_sub = scalar_matmul_ref(
                &w_only_sub,
                row_bytes,
                &x_huge,
                cols,
                cols,
                batch,
                n_rows,
                16.0,
                0.5,
                false,
                n_rows,
                sentinel,
            );
            let mut got_sub_fast = vec![sentinel; batch * n_rows];
            kernels::mxfp4_matmul_rows_fast(
                w_only_sub.as_ptr(),
                row_bytes,
                x_huge.as_ptr(),
                cols,
                got_sub_fast.as_mut_ptr(),
                n_rows,
                batch,
                n_rows,
                16.0,
                0.5,
                false,
            );
            check_buf(&got_sub_fast, &exp_sub, &format!("sub01 fast m={batch}"));
            #[cfg(target_arch = "x86_64")]
            if kernels::has_avx512_base() {
                let mut got_sub_512 = vec![sentinel; batch * n_rows];
                unsafe {
                    kernels::mxfp4_matmul_rows_avx512_inner(
                        w_only_sub.as_ptr(),
                        row_bytes,
                        x_huge.as_ptr(),
                        cols,
                        got_sub_512.as_mut_ptr(),
                        n_rows,
                        batch,
                        n_rows,
                        16.0,
                        0.5,
                        false,
                    );
                }
                check_buf(&got_sub_512, &exp_sub, &format!("sub01 avx512 m={batch}"));
            }

            let mut w_254 = make_mxfp4_matrix(n_rows, cols, 919);
            for r in 0..n_rows {
                for b in 0..n_blocks {
                    let base = r * row_bytes + b * MXFP4_BLOCK_BYTES;
                    w_254[base] = 254;
                    for i in 0..16 {
                        w_254[base + 1 + i] = if (r + i) % 2 == 0 { 0x77 } else { 0xff };
                    }
                }
            }
            let x_zero = vec![0.0f32; batch * cols];
            let mut got_z = vec![sentinel; batch * n_rows];
            kernels::mxfp4_matmul_rows_fast(
                w_254.as_ptr(),
                row_bytes,
                x_zero.as_ptr(),
                cols,
                got_z.as_mut_ptr(),
                n_rows,
                batch,
                n_rows,
                16.0,
                1.0,
                false,
            );
            assert!(
                got_z.iter().all(|&v| v == 0.0 && !v.is_nan()),
                "e254 zero fast m={batch}"
            );

            let x_tiny: Vec<f32> = (0..batch * cols)
                .map(|i| if i % 3 == 0 { -1.25e-30 } else { 0.75e-30 })
                .collect();
            let exp_254 = scalar_matmul_ref(
                &w_254, row_bytes, &x_tiny, cols, cols, batch, n_rows, 16.0, 0.75, false, n_rows,
                sentinel,
            );
            let mut got_254 = vec![sentinel; batch * n_rows];
            kernels::mxfp4_matmul_rows_fast(
                w_254.as_ptr(),
                row_bytes,
                x_tiny.as_ptr(),
                cols,
                got_254.as_mut_ptr(),
                n_rows,
                batch,
                n_rows,
                16.0,
                0.75,
                false,
            );
            check_buf(&got_254, &exp_254, &format!("e254 tiny fast m={batch}"));
            #[cfg(target_arch = "x86_64")]
            if kernels::has_avx512_base() {
                let mut got_z512 = vec![sentinel; batch * n_rows];
                let mut got_t512 = vec![sentinel; batch * n_rows];
                unsafe {
                    kernels::mxfp4_matmul_rows_avx512_inner(
                        w_254.as_ptr(),
                        row_bytes,
                        x_zero.as_ptr(),
                        cols,
                        got_z512.as_mut_ptr(),
                        n_rows,
                        batch,
                        n_rows,
                        16.0,
                        1.0,
                        false,
                    );
                    kernels::mxfp4_matmul_rows_avx512_inner(
                        w_254.as_ptr(),
                        row_bytes,
                        x_tiny.as_ptr(),
                        cols,
                        got_t512.as_mut_ptr(),
                        n_rows,
                        batch,
                        n_rows,
                        16.0,
                        0.75,
                        false,
                    );
                }
                assert!(
                    got_z512.iter().all(|&v| v == 0.0 && !v.is_nan()),
                    "e254 zero avx512 m={batch}"
                );
                check_buf(&got_t512, &exp_254, &format!("e254 tiny avx512 m={batch}"));
            }

            let mut w_nan = make_mxfp4_matrix(n_rows, cols, 929);
            w_nan[2 * row_bytes] = 255;
            let x_norm = make_input(batch * cols, 937 + batch);
            let exp_nan = scalar_matmul_ref(
                &w_nan, row_bytes, &x_norm, cols, cols, batch, n_rows, 16.0, 1.0, false, n_rows,
                sentinel,
            );
            #[cfg(target_arch = "x86_64")]
            if kernels::has_avx512_base() {
                let mut got_nan512 = vec![sentinel; batch * n_rows];
                unsafe {
                    kernels::mxfp4_matmul_rows_avx512_inner(
                        w_nan.as_ptr(),
                        row_bytes,
                        x_norm.as_ptr(),
                        cols,
                        got_nan512.as_mut_ptr(),
                        n_rows,
                        batch,
                        n_rows,
                        16.0,
                        1.0,
                        false,
                    );
                }
                check_buf(&got_nan512, &exp_nan, &format!("e255 nan avx512 m={batch}"));
            }
        }
    }

    #[test]
    fn mxfp4_sparse_down_colmajor_avx512_and_avx2_parity_m1_to_m8_and_e8m0_edges() {
        let scalar_sparse_down_ref = |down_rm: &[u8],
                                      latent_dim: usize,
                                      hidden_dim: usize,
                                      active_cgs: &[u16],
                                      active_masks: &[u32],
                                      hidden_interleaved: &[f32],
                                      batch: usize,
                                      out_stride: usize,
                                      r0: usize,
                                      r1: usize,
                                      weight_scale: f32,
                                      sentinel: f32|
         -> Vec<f32> {
            assert!(r0 <= r1 && r1 <= latent_dim && latent_dim <= out_stride);
            let mut out = vec![sentinel; batch * out_stride];
            let down_rb = (hidden_dim / MXFP4_BLOCK_ELEMS) * MXFP4_BLOCK_BYTES;
            for t in 0..batch {
                let mut h_t = vec![0.0f32; hidden_dim];
                for (&cg_u16, &mask0) in active_cgs.iter().zip(active_masks.iter()) {
                    let cg = cg_u16 as usize;
                    let mut m = mask0;
                    while m != 0 {
                        let j = m.trailing_zeros() as usize;
                        m &= m - 1;
                        let col = cg * 32 + j;
                        h_t[col] = hidden_interleaved[col * batch + t];
                    }
                }
                for r in r0..r1 {
                    let d = if active_cgs.is_empty() {
                        0.0
                    } else {
                        mxfp4_dot_scalar(&down_rm[r * down_rb..(r + 1) * down_rb], &h_t)
                    };
                    out[t * out_stride + r] = if weight_scale == 1.0 {
                        d
                    } else {
                        d * weight_scale
                    };
                }
            }
            out
        };

        let check_down = |got: &[f32], exp: &[f32], label: &str| {
            assert_eq!(got.len(), exp.len());
            for (idx, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
                if e.is_nan() {
                    assert!(g.is_nan(), "{label} idx={idx}: expected NaN, got {g}");
                    continue;
                }
                assert!(g.is_finite(), "{label} idx={idx}: non-finite {g} (exp {e})");
                let tol = 1e-5 * e.abs().max(1.0) + 1e-35;
                assert!(
                    (g - e).abs() <= tol,
                    "{label} idx={idx}: got={g} exp={e} diff={} tol={tol}",
                    (g - e).abs()
                );
            }
        };

        let run_all_tiers = |down_cm: &[u8],
                             down_rm: &[u8],
                             latent_dim: usize,
                             hidden_dim: usize,
                             acgs: &[u16],
                             amasks: &[u32],
                             hid: &[f32],
                             batch: usize,
                             out_stride: usize,
                             r0: usize,
                             r1: usize,
                             weight_scale: f32,
                             tag: &str| {
            let sentinel = -4321.25f32;
            let exp = scalar_sparse_down_ref(
                down_rm,
                latent_dim,
                hidden_dim,
                acgs,
                amasks,
                hid,
                batch,
                out_stride,
                r0,
                r1,
                weight_scale,
                sentinel,
            );
            let hid_ptr = if acgs.is_empty() {
                std::ptr::null()
            } else {
                hid.as_ptr()
            };
            let mut got_disp = vec![sentinel; batch * out_stride];
            kernels::mxfp4_sparse_down_colmajor_rows(
                down_cm.as_ptr(),
                latent_dim,
                acgs,
                amasks,
                hid_ptr,
                batch,
                got_disp.as_mut_ptr(),
                out_stride,
                r0,
                r1,
                weight_scale,
            );
            check_down(&got_disp, &exp, &format!("disp {tag}"));

            #[cfg(target_arch = "x86_64")]
            {
                let mut avx2_opt: Option<Vec<f32>> = None;
                if std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma")
                {
                    let mut got_avx2 = vec![sentinel; batch * out_stride];
                    unsafe {
                        kernels::mxfp4_sparse_down_colmajor_avx2(
                            down_cm.as_ptr(),
                            latent_dim,
                            acgs,
                            amasks,
                            hid_ptr,
                            batch,
                            got_avx2.as_mut_ptr(),
                            out_stride,
                            r0,
                            r1,
                            weight_scale,
                        );
                    }
                    check_down(&got_avx2, &exp, &format!("avx2 {tag}"));
                    avx2_opt = Some(got_avx2);
                }
                if kernels::has_avx512_base() {
                    let mut got_512 = vec![sentinel; batch * out_stride];
                    unsafe {
                        kernels::mxfp4_sparse_down_colmajor_avx512(
                            down_cm.as_ptr(),
                            latent_dim,
                            acgs,
                            amasks,
                            hid_ptr,
                            batch,
                            got_512.as_mut_ptr(),
                            out_stride,
                            r0,
                            r1,
                            weight_scale,
                        );
                    }
                    check_down(&got_512, &exp, &format!("avx512 {tag}"));
                    if let Some(ref got_avx2) = avx2_opt {
                        check_down(&got_512, got_avx2, &format!("avx512-vs-avx2 {tag}"));
                    }
                }
            }
        };

        let latent_dim = 256usize;
        let hidden_dim = 512usize;
        let n_groups = hidden_dim / 32;
        let down_rm = make_mxfp4_matrix(latent_dim, hidden_dim, 1201);
        let mut down_cm = down_rm.clone();
        mxfp4_permute_down_colmajor(&mut down_cm, latent_dim, hidden_dim);
        let out_stride = latent_dim + 19;

        let mask_cases: Vec<(&str, Vec<u16>, Vec<u32>)> = vec![
            ("empty", vec![], vec![]),
            ("single_b0", vec![3], vec![1u32]),
            ("single_b31", vec![11], vec![1u32 << 31]),
            (
                "sparse6",
                vec![0, 2, 5, 8, 12, 15],
                vec![
                    0x0001_0001,
                    0x8000_0042,
                    0x0104_1020,
                    0x4000_0001,
                    0x00ff_0000,
                    0x9001_8003,
                ],
            ),
            (
                "full",
                (0..n_groups as u16).collect(),
                vec![u32::MAX; n_groups],
            ),
        ];

        for batch in 1usize..=8 {
            let hid: Vec<f32> = (0..hidden_dim * batch)
                .map(|i| (((i * 29 + batch * 13) % 47) as f32) * 0.0625)
                .collect();
            for (mtag, acgs, amasks) in &mask_cases {
                for &(r0, r1, ws) in &[
                    (0usize, latent_dim, 1.0f32),
                    (0usize, 64usize, 0.375f32),
                    (64usize, 192usize, -0.625f32),
                    (192usize, 256usize, 1.25f32),
                ] {
                    run_all_tiers(
                        &down_cm,
                        &down_rm,
                        latent_dim,
                        hidden_dim,
                        acgs,
                        amasks,
                        &hid,
                        batch,
                        out_stride,
                        r0,
                        r1,
                        ws,
                        &format!("m={batch} {mtag} r={r0}..{r1} ws={ws}"),
                    );
                }
            }
        }

        let lat_edge = 128usize;
        let hid_edge = 128usize;
        let down_rb = (hid_edge / MXFP4_BLOCK_ELEMS) * MXFP4_BLOCK_BYTES;
        let mut rm_sub = make_mxfp4_matrix(lat_edge, hid_edge, 1409);
        for r in 0..lat_edge {
            for cg in 0..4 {
                rm_sub[r * down_rb + cg * MXFP4_BLOCK_BYTES] = ((r + cg) % 2) as u8;
            }
        }
        let mut cm_sub = rm_sub.clone();
        mxfp4_permute_down_colmajor(&mut cm_sub, lat_edge, hid_edge);

        let mut rm_254_norm = make_mxfp4_matrix(lat_edge, hid_edge, 1423);
        let mut rm_254_mix = rm_254_norm.clone();
        for r in 0..lat_edge {
            for cg in 0..4 {
                let base = r * down_rb + cg * MXFP4_BLOCK_BYTES;
                rm_254_norm[base] = if (r + cg) % 3 == 0 { 254 } else { 127 };
                rm_254_mix[base] = match (r + cg) % 5 {
                    0 => 0,
                    1 => 1,
                    2 => 127,
                    3 => 254,
                    _ => 2,
                };
                for i in 0..16 {
                    let v = if (r + i) % 2 == 0 { 0x77 } else { 0xff };
                    rm_254_norm[base + 1 + i] = v;
                    rm_254_mix[base + 1 + i] = v;
                }
            }
        }
        let mut cm_254_norm = rm_254_norm.clone();
        mxfp4_permute_down_colmajor(&mut cm_254_norm, lat_edge, hid_edge);
        let mut cm_254_mix = rm_254_mix.clone();
        mxfp4_permute_down_colmajor(&mut cm_254_mix, lat_edge, hid_edge);

        let mut rm_nan = make_mxfp4_matrix(lat_edge, hid_edge, 1451);
        rm_nan[19 * down_rb + 2 * MXFP4_BLOCK_BYTES] = 255;
        let mut cm_nan = rm_nan.clone();
        mxfp4_permute_down_colmajor(&mut cm_nan, lat_edge, hid_edge);

        let acgs_edge = vec![0u16, 1, 2, 3];
        let amasks_edge = vec![0x8001_0101u32, 0x0010_0402, 0xffff_ffff, 0x1111_1111];
        for batch in 1usize..=8 {
            let hid_huge: Vec<f32> = (0..hid_edge * batch)
                .map(|i| if i % 2 == 0 { 1.25e30 } else { 0.5e30 })
                .collect();
            run_all_tiers(
                &cm_sub,
                &rm_sub,
                lat_edge,
                hid_edge,
                &acgs_edge,
                &amasks_edge,
                &hid_huge,
                batch,
                lat_edge + 7,
                0,
                lat_edge,
                0.75,
                &format!("edge_sub01 m={batch}"),
            );

            let hid_zero = vec![0.0f32; hid_edge * batch];
            let hid_tiny: Vec<f32> = (0..hid_edge * batch)
                .map(|i| ((i % 5) as f32 + 1.0) * 1e-30)
                .collect();
            for (etag, cm, rm) in [
                ("e254_norm", &cm_254_norm, &rm_254_norm),
                ("e254_mix", &cm_254_mix, &rm_254_mix),
            ] {
                run_all_tiers(
                    cm,
                    rm,
                    lat_edge,
                    hid_edge,
                    &acgs_edge,
                    &amasks_edge,
                    &hid_zero,
                    batch,
                    lat_edge,
                    0,
                    lat_edge,
                    0.5,
                    &format!("{etag}_zero m={batch}"),
                );
                run_all_tiers(
                    cm,
                    rm,
                    lat_edge,
                    hid_edge,
                    &acgs_edge,
                    &amasks_edge,
                    &hid_tiny,
                    batch,
                    lat_edge,
                    0,
                    lat_edge,
                    0.5,
                    &format!("{etag}_tiny m={batch}"),
                );
            }

            let hid_norm: Vec<f32> = (0..hid_edge * batch)
                .map(|i| ((i % 9) as f32 + 0.5) * 0.25)
                .collect();
            run_all_tiers(
                &cm_nan,
                &rm_nan,
                lat_edge,
                hid_edge,
                &acgs_edge,
                &amasks_edge,
                &hid_norm,
                batch,
                lat_edge,
                0,
                lat_edge,
                0.5,
                &format!("e255_nan m={batch}"),
            );
        }
    }
}
