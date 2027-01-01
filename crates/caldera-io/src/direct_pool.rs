use crate::{DIRECT_IO_ALIGN, DIRECT_STREAM_SQE_BYTES, DirectFile, HostMmapBuffer, IoError};
use caldera_hal::{HardwareCaps, allowed_cpu_set, intersect_cpu_list, pin_current_thread};
use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock, mpsc};
use std::thread::{self, JoinHandle};

pub const DEFAULT_DIRECT_POOL_WORKERS: usize = 16;
pub const MAX_DIRECT_POOL_WORKERS: usize = 32;
const MAX_CACHED_OPEN_FILES: usize = 64;
const MIN_SPLIT_SPAN_BYTES: usize = 1 << 20;
const SPLIT_RECORD_ALIGN_BYTES: u64 = 128 << 10;
const MAX_TARGET_TOTAL_PARTS: usize = 32;
const MAX_PREAD_CHUNK_BYTES: usize = 64 << 20;

pub type SpanPostCallback = Arc<dyn Fn(&mut [u8]) + Send + Sync>;

#[derive(Clone)]
pub struct DirectRawSpan {
    pub path: PathBuf,
    pub file_offset: u64,
    pub dst_ptr: *mut u8,
    pub dst_capacity: usize,
    pub len: usize,
}

unsafe impl Send for DirectRawSpan {}
unsafe impl Sync for DirectRawSpan {}

struct BatchCompletion {
    remaining: AtomicUsize,
    has_err: AtomicBool,
    first_err: Mutex<Option<IoError>>,
    done_mu: Mutex<bool>,
    done_cv: Condvar,
}

impl BatchCompletion {
    fn new(num_parts: usize) -> Self {
        Self {
            remaining: AtomicUsize::new(num_parts),
            has_err: AtomicBool::new(false),
            first_err: Mutex::new(None),
            done_mu: Mutex::new(false),
            done_cv: Condvar::new(),
        }
    }

    fn record_error(&self, err: IoError) {
        let mut guard = self.first_err.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            *guard = Some(err);
            self.has_err.store(true, Ordering::Release);
        }
    }

    fn finish_one(&self) {
        if self.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
            let mut done = self.done_mu.lock().unwrap_or_else(|e| e.into_inner());
            *done = true;
            self.done_cv.notify_all();
        }
    }
}

pub struct DirectReadHandle {
    completion: Option<Arc<BatchCompletion>>,
    total_bytes: usize,
}

impl DirectReadHandle {
    pub fn wait(mut self) -> Result<usize, IoError> {
        self.wait_inner()
    }

    fn wait_inner(&mut self) -> Result<usize, IoError> {
        if let Some(comp) = self.completion.take() {
            let mut done = comp.done_mu.lock().unwrap_or_else(|e| e.into_inner());
            while !*done {
                done = comp.done_cv.wait(done).unwrap_or_else(|e| e.into_inner());
            }
            drop(done);
            let mut err_guard = comp.first_err.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(err) = err_guard.take() {
                return Err(err);
            }
        }
        Ok(self.total_bytes)
    }
}

impl Drop for DirectReadHandle {
    fn drop(&mut self) {
        let _ = self.wait_inner();
    }
}

struct SpanPostState {
    remaining: AtomicUsize,
    dst_ptr: *mut u8,
    len: usize,
    post: SpanPostCallback,
}

unsafe impl Send for SpanPostState {}
unsafe impl Sync for SpanPostState {}

struct PartTask {
    df: Arc<DirectFile>,
    file_len: u64,
    file_offset: u64,
    dst_ptr: *mut u8,
    dst_capacity: usize,
    len: usize,
    completion: Arc<BatchCompletion>,
    span_post: Option<Arc<SpanPostState>>,
}

unsafe impl Send for PartTask {}

struct PartFinishGuard<'a> {
    completion: &'a BatchCompletion,
    armed: bool,
}

impl Drop for PartFinishGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.completion
                .record_error(IoError::InvalidArg("DirectReadPool worker panicked".into()));
            self.completion.finish_one();
        }
    }
}

struct WorkQueue {
    tasks: VecDeque<PartTask>,
    shutdown: bool,
}

struct PoolSharedState {
    queue_mu: Mutex<WorkQueue>,
    queue_cv: Condvar,
    file_cache: RwLock<HashMap<PathBuf, Arc<DirectFile>>>,
}

fn current_tid() -> i32 {
    unsafe { libc::syscall(libc::SYS_gettid) as i32 }
}

fn pick_direct_pool_cpus(num_workers: usize) -> Result<Vec<usize>, IoError> {
    let allowed = allowed_cpu_set();
    if allowed.is_empty() {
        return Err(IoError::InvalidArg(
            "allowed_cpu_set returned empty CPU affinity mask".into(),
        ));
    }
    let caps = HardwareCaps::detect();
    let e_allowed = intersect_cpu_list(&caps.cpu.e_cores, &allowed);
    let candidates = if !e_allowed.is_empty() {
        &e_allowed
    } else {
        &allowed
    };
    let n = num_workers.clamp(1, MAX_DIRECT_POOL_WORKERS);
    Ok((0..n).map(|i| candidates[i % candidates.len()]).collect())
}

fn pread_once(
    fd: i32,
    dst_ptr: *mut u8,
    read_len: usize,
    file_offset: u64,
) -> Result<usize, IoError> {
    let off = i64::try_from(file_offset)
        .map_err(|_| IoError::InvalidArg("file_offset overflows off_t".into()))?;
    loop {
        let rc = unsafe {
            libc::pread(
                fd,
                dst_ptr as *mut libc::c_void,
                read_len,
                off as libc::off_t,
            )
        };
        if rc < 0 {
            let err = std::io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            return Err(IoError::Os(err));
        }
        return Ok(rc as usize);
    }
}

fn execute_part(task: &PartTask, bounce_slot: &mut Option<HostMmapBuffer>) -> Result<(), IoError> {
    if task.len == 0 {
        return Ok(());
    }
    let mut cur_file = task.file_offset;
    let mut cur_dst = task.dst_ptr;
    let mut rem = task.len;

    let file_aligned = cur_file.is_multiple_of(DIRECT_IO_ALIGN as u64);
    let dst_aligned = (cur_dst as usize).is_multiple_of(DIRECT_IO_ALIGN);

    if file_aligned && dst_aligned {
        let aligned_up = rem
            .checked_add(DIRECT_IO_ALIGN - 1)
            .map(|v| v & !(DIRECT_IO_ALIGN - 1))
            .unwrap_or(0);
        let can_read_full_aligned_up = aligned_up >= rem
            && task.dst_capacity >= aligned_up
            && cur_file
                .checked_add(aligned_up as u64)
                .is_some_and(|end| end <= task.file_len);

        let zero_copy_req = if can_read_full_aligned_up {
            aligned_up
        } else {
            rem & !(DIRECT_IO_ALIGN - 1)
        };

        if zero_copy_req > 0 {
            let mut done = 0usize;
            while done < zero_copy_req {
                let step = (zero_copy_req - done).min(MAX_PREAD_CHUNK_BYTES);
                let got = pread_once(
                    task.df.fd(),
                    unsafe { cur_dst.add(done) },
                    step,
                    cur_file + done as u64,
                )?;
                if got == 0 {
                    if done >= rem {
                        break;
                    }
                    return Err(IoError::UnexpectedEof);
                }
                done += got;
                if task.df.is_direct() && !done.is_multiple_of(DIRECT_IO_ALIGN) {
                    break;
                }
            }
            if done >= rem {
                return Ok(());
            }
            cur_file += done as u64;
            cur_dst = unsafe { cur_dst.add(done) };
            rem -= done;
        }
    }

    if rem == 0 {
        return Ok(());
    }

    let bounce = match bounce_slot {
        Some(b) => b,
        None => {
            *bounce_slot = Some(HostMmapBuffer::alloc(DIRECT_STREAM_SQE_BYTES, 0)?);
            bounce_slot.as_mut().unwrap()
        }
    };

    while rem > 0 {
        let aligned_off = cur_file & !(DIRECT_IO_ALIGN as u64 - 1);
        let lead = (cur_file - aligned_off) as usize;
        let max_payload = bounce.len() - lead;
        let copy_len = rem.min(max_payload);
        let aligned_len = (lead + copy_len).div_ceil(DIRECT_IO_ALIGN) * DIRECT_IO_ALIGN;

        let mut win_got = 0usize;
        while win_got < lead + copy_len {
            let step_req = aligned_len - win_got;
            if task.df.is_direct()
                && (!win_got.is_multiple_of(DIRECT_IO_ALIGN)
                    || !step_req.is_multiple_of(DIRECT_IO_ALIGN))
            {
                break;
            }
            let got = pread_once(
                task.df.fd(),
                unsafe { bounce.as_mut_ptr().add(win_got) },
                step_req,
                aligned_off + win_got as u64,
            )?;
            if got == 0 {
                break;
            }
            win_got += got;
        }
        if win_got < lead + copy_len {
            return Err(IoError::UnexpectedEof);
        }
        unsafe {
            std::ptr::copy_nonoverlapping(bounce.as_ptr().add(lead), cur_dst, copy_len);
        }
        cur_file += copy_len as u64;
        cur_dst = unsafe { cur_dst.add(copy_len) };
        rem -= copy_len;
    }

    Ok(())
}

fn worker_loop(state: Arc<PoolSharedState>) {
    let mut bounce_slot: Option<HostMmapBuffer> = None;
    loop {
        let task = {
            let mut q = state.queue_mu.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(t) = q.tasks.pop_front() {
                    break Some(t);
                }
                if q.shutdown {
                    break None;
                }
                q = state.queue_cv.wait(q).unwrap_or_else(|e| e.into_inner());
            }
        };
        let Some(task) = task else {
            break;
        };
        let mut guard = PartFinishGuard {
            completion: &task.completion,
            armed: true,
        };
        if !task.completion.has_err.load(Ordering::Acquire) {
            match execute_part(&task, &mut bounce_slot) {
                Ok(()) => {
                    if let Some(ref sp) = task.span_post
                        && sp.remaining.fetch_sub(1, Ordering::AcqRel) == 1
                        && !task.completion.has_err.load(Ordering::Acquire)
                    {
                        let slice = unsafe { std::slice::from_raw_parts_mut(sp.dst_ptr, sp.len) };
                        (sp.post)(slice);
                    }
                }
                Err(e) => {
                    task.completion.record_error(e);
                }
            }
        }
        guard.armed = false;
        task.completion.finish_one();
    }
}

fn get_or_open_cached_file(
    cache: &RwLock<HashMap<PathBuf, Arc<DirectFile>>>,
    path: &Path,
) -> Result<Arc<DirectFile>, IoError> {
    {
        let guard = cache.read().unwrap_or_else(|e| e.into_inner());
        if let Some(df) = guard.get(path) {
            return Ok(Arc::clone(df));
        }
    }
    let mut guard = cache.write().unwrap_or_else(|e| e.into_inner());
    if let Some(df) = guard.get(path) {
        return Ok(Arc::clone(df));
    }
    let df = Arc::new(DirectFile::open_readonly(path)?);
    if guard.len() >= MAX_CACHED_OPEN_FILES {
        guard.clear();
    }
    guard.insert(path.to_path_buf(), Arc::clone(&df));
    Ok(df)
}

fn compute_span_part_counts(lengths: &[usize], target_total_parts: usize) -> Vec<usize> {
    let m = lengths.len();
    if m == 0 {
        return Vec::new();
    }
    let target = target_total_parts.clamp(1, MAX_TARGET_TOTAL_PARTS);
    let mut parts = vec![1usize; m];
    let max_parts: Vec<usize> = lengths
        .iter()
        .map(|&len| {
            if len >= MIN_SPLIT_SPAN_BYTES {
                (len / DIRECT_IO_ALIGN).clamp(1, MAX_TARGET_TOTAL_PARTS)
            } else {
                1
            }
        })
        .collect();

    let mut total_parts = m;
    while total_parts < target {
        let mut best_idx: Option<usize> = None;
        let mut best_part_bytes = 0usize;
        for i in 0..m {
            if parts[i] < max_parts[i] {
                let cur_part_bytes = lengths[i].div_ceil(parts[i]);
                if cur_part_bytes > best_part_bytes {
                    best_part_bytes = cur_part_bytes;
                    best_idx = Some(i);
                }
            }
        }
        let Some(idx) = best_idx else {
            break;
        };
        parts[idx] += 1;
        total_parts += 1;
    }
    parts
}

pub struct DirectReadPool {
    state: Arc<PoolSharedState>,
    workers: Vec<JoinHandle<()>>,
    pinned_cpus: Vec<usize>,
    worker_tids: Vec<i32>,
}

impl DirectReadPool {
    pub fn new() -> Result<Self, IoError> {
        Self::with_workers(DEFAULT_DIRECT_POOL_WORKERS)
    }

    pub fn new_arc() -> Result<Arc<Self>, IoError> {
        Ok(Arc::new(Self::new()?))
    }

    pub fn with_workers(num_workers: usize) -> Result<Self, IoError> {
        let cpus = pick_direct_pool_cpus(num_workers)?;
        let n = cpus.len();
        let state = Arc::new(PoolSharedState {
            queue_mu: Mutex::new(WorkQueue {
                tasks: VecDeque::with_capacity(MAX_TARGET_TOTAL_PARTS * 2),
                shutdown: false,
            }),
            queue_cv: Condvar::new(),
            file_cache: RwLock::new(HashMap::with_capacity(MAX_CACHED_OPEN_FILES)),
        });

        let mut workers = Vec::with_capacity(n);
        let mut worker_tids = Vec::with_capacity(n);
        let mut startup_err: Option<IoError> = None;

        for (idx, &target_cpu) in cpus.iter().enumerate() {
            let st = Arc::clone(&state);
            let (init_tx, init_rx) = mpsc::sync_channel::<Result<i32, IoError>>(1);
            let spawn_res = thread::Builder::new()
                .name(format!("caldera-direct-{idx}"))
                .spawn(move || {
                    if let Err(e) = pin_current_thread(&[target_cpu]) {
                        let _ = init_tx.send(Err(IoError::Hal(e)));
                        return;
                    }
                    let tid = current_tid();
                    if init_tx.send(Ok(tid)).is_err() {
                        return;
                    }
                    worker_loop(st);
                });

            match spawn_res {
                Ok(handle) => match init_rx.recv() {
                    Ok(Ok(tid)) => {
                        workers.push(handle);
                        worker_tids.push(tid);
                    }
                    Ok(Err(e)) => {
                        let _ = handle.join();
                        startup_err = Some(e);
                        break;
                    }
                    Err(_) => {
                        let _ = handle.join();
                        startup_err = Some(IoError::InvalidArg(
                            "DirectReadPool worker failed during startup".into(),
                        ));
                        break;
                    }
                },
                Err(e) => {
                    startup_err = Some(IoError::Os(e));
                    break;
                }
            }
        }

        if let Some(err) = startup_err {
            {
                let mut q = state.queue_mu.lock().unwrap_or_else(|e| e.into_inner());
                q.shutdown = true;
            }
            state.queue_cv.notify_all();
            for h in workers {
                let _ = h.join();
            }
            return Err(err);
        }

        Ok(Self {
            state,
            workers,
            pinned_cpus: cpus,
            worker_tids,
        })
    }

    pub fn with_workers_arc(num_workers: usize) -> Result<Arc<Self>, IoError> {
        Ok(Arc::new(Self::with_workers(num_workers)?))
    }

    pub fn num_workers(&self) -> usize {
        self.workers.len()
    }

    pub fn pinned_cpus(&self) -> &[usize] {
        &self.pinned_cpus
    }

    pub fn worker_tids(&self) -> &[i32] {
        &self.worker_tids
    }

    pub fn clear_file_cache(&self) {
        let mut guard = self
            .state
            .file_cache
            .write()
            .unwrap_or_else(|e| e.into_inner());
        guard.clear();
    }

    pub fn read_spans_parallel(
        &self,
        reqs: &mut [(&Path, u64, &mut [u8])],
        target_total_parts: usize,
    ) -> Result<usize, IoError> {
        self.read_spans_parallel_with_post(reqs, target_total_parts, None)
    }

    pub fn read_spans_parallel_with_post(
        &self,
        reqs: &mut [(&Path, u64, &mut [u8])],
        target_total_parts: usize,
        post_span: Option<SpanPostCallback>,
    ) -> Result<usize, IoError> {
        if reqs.is_empty() {
            return Ok(0);
        }
        let mut raw_spans = Vec::with_capacity(reqs.len());
        for (path, file_offset, dst) in reqs.iter_mut() {
            let len = dst.len();
            raw_spans.push(DirectRawSpan {
                path: path.to_path_buf(),
                file_offset: *file_offset,
                dst_ptr: dst.as_mut_ptr(),
                dst_capacity: len,
                len,
            });
        }
        let handle = unsafe {
            self.start_raw_spans_async_with_post(raw_spans, target_total_parts, post_span)?
        };
        handle.wait()
    }

    pub fn read_exact_into(
        &self,
        path: impl AsRef<Path>,
        file_offset: u64,
        dst: &mut [u8],
        target_total_parts: usize,
    ) -> Result<usize, IoError> {
        let mut reqs = [(path.as_ref(), file_offset, dst)];
        self.read_spans_parallel(&mut reqs, target_total_parts)
    }

    pub fn read_exact(
        &self,
        path: impl AsRef<Path>,
        file_offset: u64,
        len: usize,
        target_total_parts: usize,
    ) -> Result<Vec<u8>, IoError> {
        let mut out = vec![0u8; len];
        let got = self.read_exact_into(path, file_offset, &mut out, target_total_parts)?;
        if got != len {
            return Err(IoError::UnexpectedEof);
        }
        Ok(out)
    }

    #[allow(clippy::missing_safety_doc)]
    pub unsafe fn start_raw_spans_async(
        &self,
        spans: Vec<DirectRawSpan>,
        target_total_parts: usize,
    ) -> Result<DirectReadHandle, IoError> {
        unsafe { self.start_raw_spans_async_with_post(spans, target_total_parts, None) }
    }

    #[allow(clippy::missing_safety_doc)]
    pub unsafe fn start_raw_spans_async_with_post(
        &self,
        spans: Vec<DirectRawSpan>,
        target_total_parts: usize,
        post_span: Option<SpanPostCallback>,
    ) -> Result<DirectReadHandle, IoError> {
        if spans.is_empty() {
            return Ok(DirectReadHandle {
                completion: None,
                total_bytes: 0,
            });
        }

        struct ResolvedSpan {
            df: Arc<DirectFile>,
            file_len: u64,
            file_offset: u64,
            dst_ptr: *mut u8,
            dst_capacity: usize,
            len: usize,
        }

        let mut total_bytes = 0usize;
        let mut resolved = Vec::with_capacity(spans.len());
        let mut last_opened: Option<(PathBuf, Arc<DirectFile>, u64)> = None;

        for span in spans {
            if span.dst_capacity < span.len {
                return Err(IoError::BufferTooSmall {
                    required: span.len,
                    available: span.dst_capacity,
                });
            }
            let end_off = span
                .file_offset
                .checked_add(span.len as u64)
                .ok_or_else(|| IoError::InvalidArg("DirectRawSpan file_offset overflow".into()))?;
            total_bytes = total_bytes
                .checked_add(span.len)
                .ok_or_else(|| IoError::InvalidArg("DirectRawSpan byte length overflow".into()))?;

            if span.len == 0 {
                continue;
            }
            if span.dst_ptr.is_null() {
                return Err(IoError::InvalidArg(
                    "DirectRawSpan dst_ptr is null with non-zero len".into(),
                ));
            }
            (span.dst_ptr as usize)
                .checked_add(span.dst_capacity)
                .ok_or_else(|| IoError::InvalidArg("DirectRawSpan dst_ptr overflow".into()))?;

            let (df, file_len) = match last_opened {
                Some((ref prev_path, ref prev_df, prev_len)) if prev_path == &span.path => {
                    (Arc::clone(prev_df), prev_len)
                }
                _ => {
                    let opened = get_or_open_cached_file(&self.state.file_cache, &span.path)?;
                    let flen = opened.file_len()?;
                    last_opened = Some((span.path, Arc::clone(&opened), flen));
                    (opened, flen)
                }
            };

            if end_off > file_len {
                return Err(IoError::UnexpectedEof);
            }

            resolved.push(ResolvedSpan {
                df,
                file_len,
                file_offset: span.file_offset,
                dst_ptr: span.dst_ptr,
                dst_capacity: span.dst_capacity,
                len: span.len,
            });
        }

        if resolved.is_empty() {
            return Ok(DirectReadHandle {
                completion: None,
                total_bytes: 0,
            });
        }

        let lengths: Vec<usize> = resolved.iter().map(|s| s.len).collect();
        let part_counts = compute_span_part_counts(&lengths, target_total_parts);
        let mut planned_parts: Vec<(ResolvedSpan, Vec<(usize, usize)>)> =
            Vec::with_capacity(resolved.len());
        let mut num_parts = 0usize;
        for (s, &k) in resolved.into_iter().zip(part_counts.iter()) {
            let mut ranges = Vec::with_capacity(k.max(1));
            if k <= 1 {
                ranges.push((0usize, s.len));
            } else {
                let total_blocks = s.len.div_ceil(DIRECT_IO_ALIGN);
                let align_record = s.len >= MIN_SPLIT_SPAN_BYTES
                    && s.len / k >= SPLIT_RECORD_ALIGN_BYTES as usize
                    && s.file_offset.is_multiple_of(DIRECT_IO_ALIGN as u64);
                let mut prev = 0usize;
                for p in 0..k {
                    let raw_end = if p + 1 == k {
                        s.len
                    } else {
                        let b1 = ((p + 1) * total_blocks) / k;
                        let ideal = (b1 * DIRECT_IO_ALIGN).min(s.len);
                        if align_record {
                            let abs_ideal = s.file_offset + ideal as u64;
                            let abs_snapped = (abs_ideal + (SPLIT_RECORD_ALIGN_BYTES / 2))
                                & !(SPLIT_RECORD_ALIGN_BYTES - 1);
                            if abs_snapped > s.file_offset + prev as u64
                                && abs_snapped < s.file_offset + s.len as u64
                            {
                                (abs_snapped - s.file_offset) as usize
                            } else {
                                ideal
                            }
                        } else {
                            ideal
                        }
                    };
                    if raw_end > prev {
                        ranges.push((prev, raw_end));
                        prev = raw_end;
                    }
                }
                if prev < s.len {
                    ranges.push((prev, s.len));
                }
            }
            num_parts += ranges.len();
            planned_parts.push((s, ranges));
        }

        let completion = Arc::new(BatchCompletion::new(num_parts));
        let mut tasks = Vec::with_capacity(num_parts);
        for (s, ranges) in planned_parts {
            let span_post = post_span.as_ref().map(|cb| {
                Arc::new(SpanPostState {
                    remaining: AtomicUsize::new(ranges.len()),
                    dst_ptr: s.dst_ptr,
                    len: s.len,
                    post: Arc::clone(cb),
                })
            });
            let last_idx = ranges.len().saturating_sub(1);
            for (idx, (rel_start, rel_end)) in ranges.into_iter().enumerate() {
                let part_len = rel_end - rel_start;
                let part_cap = if idx == last_idx {
                    s.dst_capacity - rel_start
                } else {
                    part_len
                };
                tasks.push(PartTask {
                    df: Arc::clone(&s.df),
                    file_len: s.file_len,
                    file_offset: s.file_offset + rel_start as u64,
                    dst_ptr: unsafe { s.dst_ptr.add(rel_start) },
                    dst_capacity: part_cap,
                    len: part_len,
                    completion: Arc::clone(&completion),
                    span_post: span_post.clone(),
                });
            }
        }

        {
            let mut q = self
                .state
                .queue_mu
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if q.shutdown {
                return Err(IoError::InvalidArg("DirectReadPool is shut down".into()));
            }
            q.tasks.extend(tasks);
        }
        if num_parts >= self.workers.len() {
            self.state.queue_cv.notify_all();
        } else {
            for _ in 0..num_parts {
                self.state.queue_cv.notify_one();
            }
        }

        Ok(DirectReadHandle {
            completion: Some(completion),
            total_bytes,
        })
    }
}

impl Drop for DirectReadPool {
    fn drop(&mut self) {
        {
            let mut q = self
                .state
                .queue_mu
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            q.shutdown = true;
        }
        self.state.queue_cv.notify_all();
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn direct_pool_affinity_splitting_and_zero_copy_tail_modes() {
        assert_send_sync::<DirectReadPool>();
        assert_send_sync::<DirectReadHandle>();
        assert_send_sync::<DirectRawSpan>();

        let counts_small = compute_span_part_counts(&[512 * 1024, 256 * 1024], 16);
        assert_eq!(counts_small, vec![1, 1]);
        let counts_one_large = compute_span_part_counts(&[12_600_000], 16);
        assert_eq!(counts_one_large, vec![16]);
        let counts_mixed = compute_span_part_counts(&[128 * 1024, 4 << 20, 4 << 20], 17);
        assert_eq!(counts_mixed, vec![1, 8, 8]);

        let allowed = allowed_cpu_set();
        assert!(!allowed.is_empty());
        let pool = DirectReadPool::new().unwrap();
        assert_eq!(pool.num_workers(), DEFAULT_DIRECT_POOL_WORKERS);
        for (&cpu, &tid) in pool.pinned_cpus().iter().zip(pool.worker_tids().iter()) {
            assert!(allowed.contains(&cpu));
            let mut mask: libc::cpu_set_t = unsafe { std::mem::zeroed() };
            let rc = unsafe {
                libc::CPU_ZERO(&mut mask);
                libc::sched_getaffinity(tid, std::mem::size_of::<libc::cpu_set_t>(), &mut mask)
            };
            assert_eq!(rc, 0);
            let mut set_cpus = Vec::new();
            for c in 0..(libc::CPU_SETSIZE as usize) {
                if unsafe { libc::CPU_ISSET(c, &mask) } {
                    set_cpus.push(c);
                }
            }
            assert_eq!(set_cpus, vec![cpu]);
        }

        let path = std::env::temp_dir().join(format!(
            "caldera_direct_pool_modes_{}.bin",
            std::process::id()
        ));
        let file_len: usize = (5 << 20) + 2777;
        let data: Vec<u8> = (0..file_len as u32)
            .map(|i| ((i.wrapping_mul(173) ^ (i >> 5) ^ 0xa5) & 0xff) as u8)
            .collect();
        fs::write(&path, &data).unwrap();

        let mut mmap = HostMmapBuffer::alloc(8 << 20, 0).unwrap();

        mmap.as_mut_slice().fill(0xCC);
        let len_aligned = (3 << 20) + 8192;
        let got = unsafe {
            pool.start_raw_spans_async(
                vec![DirectRawSpan {
                    path: path.clone(),
                    file_offset: 4096,
                    dst_ptr: mmap.as_mut_ptr(),
                    dst_capacity: len_aligned,
                    len: len_aligned,
                }],
                16,
            )
            .unwrap()
            .wait()
            .unwrap()
        };
        assert_eq!(got, len_aligned);
        assert_eq!(
            &mmap.as_slice()[..len_aligned],
            &data[4096..4096 + len_aligned]
        );
        assert_eq!(mmap.as_slice()[len_aligned], 0xCC);

        mmap.as_mut_slice().fill(0xDD);
        let len_non4k_mid: usize = (2 << 20) + 1337;
        let cap_padded = len_non4k_mid.div_ceil(DIRECT_IO_ALIGN) * DIRECT_IO_ALIGN;
        let got_mid = unsafe {
            pool.start_raw_spans_async(
                vec![DirectRawSpan {
                    path: path.clone(),
                    file_offset: 8192,
                    dst_ptr: mmap.as_mut_ptr(),
                    dst_capacity: cap_padded,
                    len: len_non4k_mid,
                }],
                16,
            )
            .unwrap()
            .wait()
            .unwrap()
        };
        assert_eq!(got_mid, len_non4k_mid);
        assert_eq!(
            &mmap.as_slice()[..len_non4k_mid],
            &data[8192..8192 + len_non4k_mid]
        );
        assert_eq!(mmap.as_slice()[cap_padded], 0xDD);

        mmap.as_mut_slice().fill(0xEE);
        let eof_start = 4096usize * 512;
        let len_near_eof = file_len - eof_start;
        assert_ne!(len_near_eof % DIRECT_IO_ALIGN, 0);
        let cap_near_eof = len_near_eof.div_ceil(DIRECT_IO_ALIGN) * DIRECT_IO_ALIGN;
        let got_eof = unsafe {
            pool.start_raw_spans_async(
                vec![DirectRawSpan {
                    path: path.clone(),
                    file_offset: eof_start as u64,
                    dst_ptr: mmap.as_mut_ptr(),
                    dst_capacity: cap_near_eof,
                    len: len_near_eof,
                }],
                16,
            )
            .unwrap()
            .wait()
            .unwrap()
        };
        assert_eq!(got_eof, len_near_eof);
        assert_eq!(&mmap.as_slice()[..len_near_eof], &data[eof_start..file_len]);
        assert_eq!(mmap.as_slice()[len_near_eof], 0xEE);

        mmap.as_mut_slice().fill(0xBB);
        let unaligned_off = 313u64;
        let unaligned_len = (2 << 20) + 5555;
        let got_unoff = unsafe {
            pool.start_raw_spans_async(
                vec![DirectRawSpan {
                    path: path.clone(),
                    file_offset: unaligned_off,
                    dst_ptr: mmap.as_mut_ptr(),
                    dst_capacity: unaligned_len,
                    len: unaligned_len,
                }],
                12,
            )
            .unwrap()
            .wait()
            .unwrap()
        };
        assert_eq!(got_unoff, unaligned_len);
        assert_eq!(
            &mmap.as_slice()[..unaligned_len],
            &data[unaligned_off as usize..unaligned_off as usize + unaligned_len]
        );
        assert_eq!(mmap.as_slice()[unaligned_len], 0xBB);

        mmap.as_mut_slice().fill(0xAA);
        let dst_mis = 77usize;
        let got_undst = unsafe {
            pool.start_raw_spans_async(
                vec![DirectRawSpan {
                    path: path.clone(),
                    file_offset: 4096,
                    dst_ptr: mmap.as_mut_ptr().add(dst_mis),
                    dst_capacity: unaligned_len,
                    len: unaligned_len,
                }],
                12,
            )
            .unwrap()
            .wait()
            .unwrap()
        };
        assert_eq!(got_undst, unaligned_len);
        assert_eq!(mmap.as_slice()[dst_mis - 1], 0xAA);
        assert_eq!(
            &mmap.as_slice()[dst_mis..dst_mis + unaligned_len],
            &data[4096..4096 + unaligned_len]
        );
        assert_eq!(mmap.as_slice()[dst_mis + unaligned_len], 0xAA);

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn direct_pool_multi_span_parallel_eof_and_drop_without_wait_safety() {
        let path_a = std::env::temp_dir().join(format!(
            "caldera_direct_pool_batch_a_{}.bin",
            std::process::id()
        ));
        let path_b = std::env::temp_dir().join(format!(
            "caldera_direct_pool_batch_b_{}.bin",
            std::process::id()
        ));
        let len_a = (4 << 20) + 1999;
        let len_b = (3 << 20) + 777;
        let data_a: Vec<u8> = (0..len_a as u32)
            .map(|i| ((i.wrapping_mul(97) ^ (i >> 4)) & 0xff) as u8)
            .collect();
        let data_b: Vec<u8> = (0..len_b as u32)
            .map(|i| ((i.wrapping_mul(223) ^ (i >> 6) ^ 0x3c) & 0xff) as u8)
            .collect();
        fs::write(&path_a, &data_a).unwrap();
        fs::write(&path_b, &data_b).unwrap();

        let pool = DirectReadPool::with_workers_arc(8).unwrap();
        assert_eq!(pool.num_workers(), 8);

        let mut b0 = vec![0u8; (1 << 20) + 4096];
        let mut b1 = vec![0u8; (1 << 20) + 333];
        let mut b2 = vec![0u8; 65_536];
        let mut b3 = vec![0u8; len_b - 8192];
        let mut b4 = vec![0u8; 9999];
        let expected_sum = b0.len() + b1.len() + b2.len() + b3.len() + b4.len();
        {
            let mut reqs: [(&Path, u64, &mut [u8]); 5] = [
                (&path_a, 0, b0.as_mut_slice()),
                (&path_a, 12_288, b1.as_mut_slice()),
                (&path_b, 513, b2.as_mut_slice()),
                (&path_b, 8192, b3.as_mut_slice()),
                (&path_a, (len_a - 9999) as u64, b4.as_mut_slice()),
            ];
            let got = pool.read_spans_parallel(&mut reqs, 24).unwrap();
            assert_eq!(got, expected_sum);
        }
        assert_eq!(&b0[..], &data_a[0..b0.len()]);
        assert_eq!(&b1[..], &data_a[12_288..12_288 + b1.len()]);
        assert_eq!(&b2[..], &data_b[513..513 + b2.len()]);
        assert_eq!(&b3[..], &data_b[8192..len_b]);
        assert_eq!(&b4[..], &data_a[len_a - 9999..len_a]);

        for _ in 0..8 {
            let mut transient = HostMmapBuffer::alloc(4 << 20, 0).unwrap();
            transient.as_mut_slice().fill(0x11);
            let handle = unsafe {
                pool.start_raw_spans_async(
                    vec![DirectRawSpan {
                        path: path_a.clone(),
                        file_offset: 0,
                        dst_ptr: transient.as_mut_ptr(),
                        dst_capacity: 4 << 20,
                        len: 4 << 20,
                    }],
                    16,
                )
                .unwrap()
            };
            drop(handle);
            assert_eq!(&transient.as_slice()[..(4 << 20)], &data_a[..(4 << 20)]);
            drop(transient);
        }

        let mut eof_buf = vec![0u8; 4096];
        let eof_res = pool.read_exact_into(&path_a, (len_a - 1000) as u64, &mut eof_buf, 4);
        assert!(matches!(eof_res, Err(IoError::UnexpectedEof)));

        pool.clear_file_cache();
        drop(pool);
        let _ = fs::remove_file(&path_a);
        let _ = fs::remove_file(&path_b);
    }

    #[test]
    fn direct_pool_post_span_runs_once_per_span_after_all_parts() {
        let path = std::env::temp_dir().join(format!(
            "caldera_direct_pool_post_{}.bin",
            std::process::id()
        ));
        let blob = 3_342_336usize;
        let data: Vec<u8> = (0..(blob * 3) as u32)
            .map(|i| ((i.wrapping_mul(131) ^ (i >> 5)) & 0xff) as u8)
            .collect();
        fs::write(&path, &data).unwrap();

        let pool = DirectReadPool::with_workers_arc(8).unwrap();
        let mut m0 = HostMmapBuffer::alloc(blob, 0).unwrap();
        let mut m1 = HostMmapBuffer::alloc(blob, 0).unwrap();
        let mut m2 = HostMmapBuffer::alloc(blob, 0).unwrap();
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_c = Arc::clone(&calls);
        let post: SpanPostCallback = Arc::new(move |buf: &mut [u8]| {
            calls_c.fetch_add(1, Ordering::Relaxed);
            for b in buf.iter_mut() {
                *b ^= 0x5a;
            }
        });
        {
            let mut reqs: [(&Path, u64, &mut [u8]); 3] = [
                (&path, 0, &mut m0.as_mut_slice()[..blob]),
                (&path, blob as u64, &mut m1.as_mut_slice()[..blob]),
                (&path, (blob * 2) as u64, &mut m2.as_mut_slice()[..blob]),
            ];
            let got = pool
                .read_spans_parallel_with_post(&mut reqs, 16, Some(post))
                .unwrap();
            assert_eq!(got, blob * 3);
        }
        assert_eq!(calls.load(Ordering::Relaxed), 3);
        for (idx, m) in [&m0, &m1, &m2].iter().enumerate() {
            let expected: Vec<u8> = data[idx * blob..(idx + 1) * blob]
                .iter()
                .map(|&b| b ^ 0x5a)
                .collect();
            assert_eq!(&m.as_slice()[..blob], &expected[..]);
        }

        drop(pool);
        let _ = fs::remove_file(&path);
    }
}
