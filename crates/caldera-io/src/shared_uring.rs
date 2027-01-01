use crate::{
    DEFAULT_QUEUE_DEPTH, DIRECT_IO_ALIGN, DIRECT_STREAM_SQE_BYTES, DirectFile, DirectReadPool,
    DirectUringReader, IoError, ReadSpan, SpanPostCallback,
};
use caldera_hal::{HardwareCaps, allowed_cpu_set, intersect_cpu_list, pin_current_thread};
use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock, mpsc};
use std::thread::{self, JoinHandle};
use std::time::Duration;

pub const DEFAULT_SHARED_URING_STAGING_BYTES: usize = 16 << 20;
const DIRECT_POOL_THRESHOLD_BYTES: usize = 512 << 10;
const DIRECT_POOL_MULTI_THRESHOLD_BYTES: usize = 256 << 10;
const MAX_CACHED_OPEN_FILES: usize = 64;
const MAX_COALESCED_BATCH: usize = 32;
const IDLE_FILE_CACHE_DROP_MS: u64 = 30_000;

#[derive(Clone, Copy)]
struct SendMutPtr(*mut u8);

unsafe impl Send for SendMutPtr {}

#[derive(Clone, Copy)]
struct RawSliceSpan {
    file_offset: u64,
    dst_ptr: SendMutPtr,
    len: usize,
}

#[derive(Clone, Copy)]
struct StagedSubRead {
    file_offset: u64,
    aligned_off: u64,
    aligned_len: usize,
    lead: usize,
    copy_len: usize,
    dst_ptr: *mut u8,
    staging_offset: usize,
}

enum FallbackCmd {
    ReadSpansInto {
        path: PathBuf,
        spans: Vec<RawSliceSpan>,
        reply: mpsc::SyncSender<Result<usize, IoError>>,
    },
    ClearFileCache,
    Shutdown,
}

struct PendingSpanReq {
    path: PathBuf,
    spans: Vec<RawSliceSpan>,
    reply: mpsc::SyncSender<Result<usize, IoError>>,
}

fn pick_shared_uring_cpu() -> Result<usize, IoError> {
    let allowed = allowed_cpu_set();
    let caps = HardwareCaps::detect();
    let e_allowed = intersect_cpu_list(&caps.cpu.e_cores, &allowed);
    if let Some(&cpu) = e_allowed.last() {
        return Ok(cpu);
    }
    if let Some(&cpu) = allowed.last() {
        return Ok(cpu);
    }
    Err(IoError::InvalidArg(
        "allowed_cpu_set returned empty CPU affinity mask".into(),
    ))
}

fn current_tid() -> i32 {
    unsafe { libc::syscall(libc::SYS_gettid) as i32 }
}

fn get_or_open_direct<'a>(
    cache: &'a mut HashMap<PathBuf, DirectFile>,
    path: &Path,
) -> Result<&'a DirectFile, IoError> {
    if !cache.contains_key(path) {
        if cache.len() >= MAX_CACHED_OPEN_FILES {
            cache.clear();
        }
        let df = DirectFile::open_readonly(path)?;
        cache.insert(path.to_path_buf(), df);
    }
    Ok(cache.get(path).unwrap())
}

fn read_raw_spans(
    ring: &mut DirectUringReader,
    df: &DirectFile,
    raw_spans: &[RawSliceSpan],
    fallback_scratch: &mut Vec<u8>,
) -> Result<usize, IoError> {
    let mut total_expected = 0usize;
    for span in raw_spans {
        span.file_offset
            .checked_add(span.len as u64)
            .ok_or_else(|| IoError::InvalidArg("read_spans file offset overflow".into()))?;
        total_expected = total_expected
            .checked_add(span.len)
            .ok_or_else(|| IoError::InvalidArg("read_spans byte length overflow".into()))?;
    }
    if total_expected == 0 {
        return Ok(0);
    }

    if ring.fixed_buffers_registered() {
        let staging_bytes = ring.staging_bytes();
        let max_io_bytes = staging_bytes.min(DIRECT_STREAM_SQE_BYTES);
        let mut pending: VecDeque<StagedSubRead> = VecDeque::with_capacity(raw_spans.len());
        for span in raw_spans {
            if span.len == 0 {
                continue;
            }
            let mut cur_file = span.file_offset;
            let mut cur_dst = span.dst_ptr.0;
            let mut rem = span.len;
            while rem > 0 {
                let aligned_off = cur_file & !(DIRECT_IO_ALIGN as u64 - 1);
                let lead = (cur_file - aligned_off) as usize;
                let max_payload = max_io_bytes.saturating_sub(lead);
                if max_payload == 0 {
                    return Err(IoError::InvalidArg(
                        "staging buffer smaller than single page".into(),
                    ));
                }
                let copy_len = rem.min(max_payload);
                let aligned_len = (lead + copy_len).div_ceil(DIRECT_IO_ALIGN) * DIRECT_IO_ALIGN;
                pending.push_back(StagedSubRead {
                    file_offset: cur_file,
                    aligned_off,
                    aligned_len,
                    lead,
                    copy_len,
                    dst_ptr: cur_dst,
                    staging_offset: 0,
                });
                cur_file += copy_len as u64;
                cur_dst = unsafe { cur_dst.add(copy_len) };
                rem -= copy_len;
            }
        }

        let max_qd = ring.queue_depth().min(ring.sq_entries() as usize).max(1);
        let mut batch: Vec<StagedSubRead> = Vec::with_capacity(max_qd);
        let mut stage_spans: Vec<ReadSpan> = Vec::with_capacity(max_qd);
        let mut total_copied = 0usize;

        while !pending.is_empty() {
            batch.clear();
            stage_spans.clear();
            let mut staging_cursor = 0usize;
            let mut expected_aligned_total = 0usize;

            while batch.len() < max_qd {
                let Some(front) = pending.front() else {
                    break;
                };
                if staging_cursor + front.aligned_len > staging_bytes {
                    if batch.is_empty() {
                        return Err(IoError::InvalidArg(
                            "sub-read exceeds staging buffer size".into(),
                        ));
                    }
                    break;
                }
                let mut item = pending.pop_front().unwrap();
                item.staging_offset = staging_cursor;
                staging_cursor += item.aligned_len;
                expected_aligned_total += item.aligned_len;
                stage_spans.push(ReadSpan {
                    file_offset: item.aligned_off,
                    len: item.aligned_len,
                    dst_offset: item.staging_offset,
                });
                batch.push(item);
            }

            let got_aligned = ring.read_spans_into_staging(df, &stage_spans)?;
            if got_aligned < expected_aligned_total {
                let file_len = df.file_len()?;
                for item in &batch {
                    if item.file_offset.saturating_add(item.copy_len as u64) > file_len {
                        return Err(IoError::UnexpectedEof);
                    }
                }
            }

            let staging_base = ring.staging_ptr();
            for item in &batch {
                unsafe {
                    let src = staging_base.add(item.staging_offset + item.lead);
                    std::ptr::copy_nonoverlapping(src, item.dst_ptr, item.copy_len);
                }
                total_copied += item.copy_len;
            }
        }

        return Ok(total_copied);
    }

    if raw_spans.len() == 1 {
        let s = raw_spans[0];
        let dst = unsafe { std::slice::from_raw_parts_mut(s.dst_ptr.0, s.len) };
        let got = ring.read_fd_spans_into_buffer(
            df,
            &[ReadSpan {
                file_offset: s.file_offset,
                len: s.len,
                dst_offset: 0,
            }],
            dst,
        )?;
        if got != s.len {
            return Err(IoError::UnexpectedEof);
        }
        return Ok(got);
    }

    let wave_cap = ring.staging_bytes().max(DIRECT_IO_ALIGN);
    let mut wave_spans: Vec<ReadSpan> = Vec::with_capacity(raw_spans.len());
    let mut wave_dsts: Vec<(*mut u8, usize, usize)> = Vec::with_capacity(raw_spans.len());
    let mut total_copied = 0usize;
    let mut idx = 0usize;
    let mut part_off = 0usize;

    while idx < raw_spans.len() {
        wave_spans.clear();
        wave_dsts.clear();
        let mut wave_bytes = 0usize;

        while idx < raw_spans.len() {
            let s = raw_spans[idx];
            if s.len == 0 {
                idx += 1;
                part_off = 0;
                continue;
            }
            let rem = s.len - part_off;
            let space = wave_cap.saturating_sub(wave_bytes);
            if space == 0 {
                break;
            }
            let take = rem.min(space);
            wave_spans.push(ReadSpan {
                file_offset: s.file_offset + part_off as u64,
                len: take,
                dst_offset: wave_bytes,
            });
            wave_dsts.push((unsafe { s.dst_ptr.0.add(part_off) }, wave_bytes, take));
            wave_bytes += take;
            part_off += take;
            if part_off == s.len {
                idx += 1;
                part_off = 0;
            }
        }

        if wave_bytes == 0 {
            continue;
        }
        if fallback_scratch.len() < wave_bytes {
            fallback_scratch.resize(wave_bytes, 0);
        }
        let got =
            ring.read_fd_spans_into_buffer(df, &wave_spans, &mut fallback_scratch[..wave_bytes])?;
        if got != wave_bytes {
            return Err(IoError::UnexpectedEof);
        }
        for &(dst_ptr, src_off, len) in &wave_dsts {
            unsafe {
                std::ptr::copy_nonoverlapping(fallback_scratch.as_ptr().add(src_off), dst_ptr, len);
            }
            total_copied += len;
        }
    }

    Ok(total_copied)
}

fn service_batch(
    ring: &mut DirectUringReader,
    file_cache: &mut HashMap<PathBuf, DirectFile>,
    fallback_scratch: &mut Vec<u8>,
    mut batch: Vec<PendingSpanReq>,
) {
    let mut groups: HashMap<PathBuf, Vec<usize>> = HashMap::new();
    for (idx, req) in batch.iter().enumerate() {
        groups.entry(req.path.clone()).or_default().push(idx);
    }

    let mut results: Vec<Option<Result<usize, IoError>>> = (0..batch.len()).map(|_| None).collect();

    for (path, indices) in groups {
        let df = match get_or_open_direct(file_cache, &path) {
            Ok(f) => f,
            Err(e) => {
                let msg = e.to_string();
                let mut it = indices.into_iter();
                if let Some(first_idx) = it.next() {
                    results[first_idx] = Some(Err(e));
                }
                for idx in it {
                    results[idx] = Some(Err(IoError::InvalidArg(msg.clone())));
                }
                continue;
            }
        };

        if indices.len() == 1 {
            let idx = indices[0];
            results[idx] = Some(read_raw_spans(
                ring,
                df,
                &batch[idx].spans,
                fallback_scratch,
            ));
            continue;
        }

        let mut combined_spans: Vec<RawSliceSpan> = Vec::new();
        let mut per_req_bytes: Vec<(usize, usize)> = Vec::with_capacity(indices.len());
        let mut total_bytes = 0usize;
        let mut overflow_indices: Vec<usize> = Vec::new();

        for &idx in &indices {
            let req = &batch[idx];
            let mut req_bytes = 0usize;
            let mut bad = false;
            for span in &req.spans {
                if span.file_offset.checked_add(span.len as u64).is_none() {
                    bad = true;
                    break;
                }
                let Some(next_req) = req_bytes.checked_add(span.len) else {
                    bad = true;
                    break;
                };
                req_bytes = next_req;
            }
            if bad || total_bytes.checked_add(req_bytes).is_none() {
                overflow_indices.push(idx);
                continue;
            }
            combined_spans.extend_from_slice(&req.spans);
            total_bytes += req_bytes;
            per_req_bytes.push((idx, req_bytes));
        }

        for idx in overflow_indices {
            results[idx] = Some(Err(IoError::InvalidArg(
                "read_spans byte length overflow".into(),
            )));
        }

        if per_req_bytes.is_empty() {
            continue;
        }

        match read_raw_spans(ring, df, &combined_spans, fallback_scratch) {
            Ok(got) if got == total_bytes => {
                for (idx, req_bytes) in per_req_bytes {
                    results[idx] = Some(Ok(req_bytes));
                }
            }
            Ok(_) | Err(_) => {
                for (idx, _) in per_req_bytes {
                    results[idx] = Some(read_raw_spans(
                        ring,
                        df,
                        &batch[idx].spans,
                        fallback_scratch,
                    ));
                }
            }
        }
    }

    for (idx, res_opt) in results.into_iter().enumerate() {
        let res = res_opt.unwrap_or_else(|| Err(IoError::InvalidArg("missing batch reply".into())));
        let _ = batch[idx].reply.send(res);
    }
    batch.clear();
}

pub struct SharedUringDiskFallback {
    tx: Option<mpsc::Sender<FallbackCmd>>,
    worker: Option<JoinHandle<()>>,
    pinned_cpu: usize,
    worker_tid: i32,
    direct_pool: OnceLock<Result<Arc<DirectReadPool>, String>>,
}

impl SharedUringDiskFallback {
    pub fn new() -> Result<Self, IoError> {
        Self::with_config(
            DEFAULT_QUEUE_DEPTH as u32,
            DEFAULT_SHARED_URING_STAGING_BYTES,
        )
    }

    pub fn new_arc() -> Result<Arc<Self>, IoError> {
        Ok(Arc::new(Self::new()?))
    }

    pub fn with_config(entries: u32, staging_bytes: usize) -> Result<Self, IoError> {
        let target_cpu = pick_shared_uring_cpu()?;
        let (tx, rx) = mpsc::channel::<FallbackCmd>();
        let (init_tx, init_rx) = mpsc::sync_channel::<Result<(i32, usize), IoError>>(1);

        let worker = thread::Builder::new()
            .name("caldera-shared-uring".to_string())
            .spawn(move || {
                if let Err(e) = pin_current_thread(&[target_cpu]) {
                    let _ = init_tx.send(Err(IoError::Hal(e)));
                    return;
                }
                let mut ring = match DirectUringReader::new(entries, staging_bytes) {
                    Ok(r) => r,
                    Err(e) => {
                        let _ = init_tx.send(Err(e));
                        return;
                    }
                };
                let tid = current_tid();
                if init_tx.send(Ok((tid, target_cpu))).is_err() {
                    return;
                }

                let mut file_cache: HashMap<PathBuf, DirectFile> = HashMap::new();
                let mut fallback_scratch: Vec<u8> = Vec::new();
                let mut batch: Vec<PendingSpanReq> = Vec::with_capacity(MAX_COALESCED_BATCH);
                let idle_timeout = Duration::from_millis(IDLE_FILE_CACHE_DROP_MS);

                loop {
                    let first = if file_cache.is_empty() {
                        match rx.recv() {
                            Ok(cmd) => cmd,
                            Err(_) => break,
                        }
                    } else {
                        match rx.recv_timeout(idle_timeout) {
                            Ok(cmd) => cmd,
                            Err(mpsc::RecvTimeoutError::Timeout) => {
                                file_cache.clear();
                                continue;
                            }
                            Err(mpsc::RecvTimeoutError::Disconnected) => break,
                        }
                    };

                    let mut shutdown = false;
                    let mut clear_after_batch = false;
                    match first {
                        FallbackCmd::ReadSpansInto { path, spans, reply } => {
                            batch.push(PendingSpanReq { path, spans, reply });
                        }
                        FallbackCmd::ClearFileCache => {
                            file_cache.clear();
                            continue;
                        }
                        FallbackCmd::Shutdown => {
                            shutdown = true;
                        }
                    }

                    while !shutdown && batch.len() < MAX_COALESCED_BATCH {
                        match rx.try_recv() {
                            Ok(FallbackCmd::ReadSpansInto { path, spans, reply }) => {
                                batch.push(PendingSpanReq { path, spans, reply });
                            }
                            Ok(FallbackCmd::ClearFileCache) => {
                                clear_after_batch = true;
                                break;
                            }
                            Ok(FallbackCmd::Shutdown) => {
                                shutdown = true;
                                break;
                            }
                            Err(mpsc::TryRecvError::Empty) => break,
                            Err(mpsc::TryRecvError::Disconnected) => {
                                shutdown = true;
                                break;
                            }
                        }
                    }

                    if !batch.is_empty() {
                        let to_run =
                            std::mem::replace(&mut batch, Vec::with_capacity(MAX_COALESCED_BATCH));
                        service_batch(&mut ring, &mut file_cache, &mut fallback_scratch, to_run);
                    }

                    if clear_after_batch {
                        file_cache.clear();
                    }

                    if shutdown {
                        break;
                    }
                }
            })
            .map_err(IoError::Os)?;

        match init_rx.recv() {
            Ok(Ok((worker_tid, pinned_cpu))) => Ok(Self {
                tx: Some(tx),
                worker: Some(worker),
                pinned_cpu,
                worker_tid,
                direct_pool: OnceLock::new(),
            }),
            Ok(Err(e)) => {
                let _ = worker.join();
                Err(e)
            }
            Err(_) => {
                let _ = worker.join();
                Err(IoError::InvalidArg(
                    "shared io_uring worker failed during startup".into(),
                ))
            }
        }
    }

    pub fn pinned_cpu(&self) -> usize {
        self.pinned_cpu
    }

    pub fn worker_tid(&self) -> i32 {
        self.worker_tid
    }

    pub fn clear_file_cache(&self) {
        if let Some(ref tx) = self.tx {
            let _ = tx.send(FallbackCmd::ClearFileCache);
        }
        if let Some(Ok(pool)) = self.direct_pool.get() {
            pool.clear_file_cache();
        }
    }

    fn get_direct_pool(&self) -> Option<&Arc<DirectReadPool>> {
        self.direct_pool
            .get_or_init(|| DirectReadPool::new_arc().map_err(|e| e.to_string()))
            .as_ref()
            .ok()
    }

    pub fn read_spans_into_slices(
        &self,
        path: impl AsRef<Path>,
        spans: &mut [(u64, &mut [u8])],
    ) -> Result<usize, IoError> {
        self.read_spans_into_slices_with_post(path, spans, None)
    }

    pub fn read_spans_into_slices_with_post(
        &self,
        path: impl AsRef<Path>,
        spans: &mut [(u64, &mut [u8])],
        post_span: Option<SpanPostCallback>,
    ) -> Result<usize, IoError> {
        if spans.is_empty() {
            return Ok(0);
        }
        let Some(ref tx) = self.tx else {
            return Err(IoError::InvalidArg(
                "SharedUringDiskFallback already shut down".into(),
            ));
        };
        let mut total = 0usize;
        for (file_offset, slice) in spans.iter() {
            let len = slice.len();
            file_offset
                .checked_add(len as u64)
                .ok_or_else(|| IoError::InvalidArg("read_spans file offset overflow".into()))?;
            total = total
                .checked_add(len)
                .ok_or_else(|| IoError::InvalidArg("read_spans byte length overflow".into()))?;
        }
        let use_direct_pool = total >= DIRECT_POOL_THRESHOLD_BYTES
            || (spans.len() > 1 && total >= DIRECT_POOL_MULTI_THRESHOLD_BYTES);
        if use_direct_pool && let Some(pool) = self.get_direct_pool() {
            let p = path.as_ref();
            let mut reqs: Vec<(&Path, u64, &mut [u8])> = spans
                .iter_mut()
                .map(|(off, dst)| (p, *off, &mut **dst))
                .collect();
            reqs.sort_unstable_by_key(|r| r.1);
            let target_parts = (reqs.len() * 4).clamp(4, 32);
            let got = pool.read_spans_parallel_with_post(&mut reqs, target_parts, post_span)?;
            if got != total {
                return Err(IoError::UnexpectedEof);
            }
            return Ok(got);
        }
        let mut raw_spans = Vec::with_capacity(spans.len());
        for (file_offset, slice) in spans.iter_mut() {
            raw_spans.push(RawSliceSpan {
                file_offset: *file_offset,
                dst_ptr: SendMutPtr(slice.as_mut_ptr()),
                len: slice.len(),
            });
        }
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        tx.send(FallbackCmd::ReadSpansInto {
            path: path.as_ref().to_path_buf(),
            spans: raw_spans,
            reply: reply_tx,
        })
        .map_err(|_| {
            IoError::InvalidArg("SharedUringDiskFallback worker channel disconnected".into())
        })?;
        let got = reply_rx.recv().map_err(|_| {
            IoError::InvalidArg("SharedUringDiskFallback worker dropped reply".into())
        })??;
        if got != total {
            return Err(IoError::UnexpectedEof);
        }
        if let Some(ref post) = post_span {
            for (_, slice) in spans.iter_mut() {
                post(slice);
            }
        }
        Ok(got)
    }

    pub fn read_exact(
        &self,
        path: impl AsRef<Path>,
        file_offset: u64,
        len: usize,
    ) -> Result<Vec<u8>, IoError> {
        let mut out = vec![0u8; len];
        let got = self.read_exact_into(path, file_offset, &mut out)?;
        if got != len {
            return Err(IoError::UnexpectedEof);
        }
        Ok(out)
    }

    pub fn read_exact_into(
        &self,
        path: impl AsRef<Path>,
        file_offset: u64,
        dst: &mut [u8],
    ) -> Result<usize, IoError> {
        let mut spans = [(file_offset, dst)];
        self.read_spans_into_slices(path, &mut spans)
    }

    pub fn read_spans(
        &self,
        path: impl AsRef<Path>,
        spans: &[(u64, usize)],
    ) -> Result<Vec<Vec<u8>>, IoError> {
        if spans.is_empty() {
            return Ok(Vec::new());
        }
        let mut total = 0usize;
        for &(off, len) in spans {
            off.checked_add(len as u64)
                .ok_or_else(|| IoError::InvalidArg("read_spans file offset overflow".into()))?;
            total = total
                .checked_add(len)
                .ok_or_else(|| IoError::InvalidArg("read_spans byte length overflow".into()))?;
        }
        let _ = total;
        let mut bufs: Vec<Vec<u8>> = Vec::with_capacity(spans.len());
        for &(_, len) in spans {
            bufs.push(vec![0u8; len]);
        }
        let mut slice_reqs: Vec<(u64, &mut [u8])> = spans
            .iter()
            .zip(bufs.iter_mut())
            .map(|(&(off, _), buf)| (off, buf.as_mut_slice()))
            .collect();
        self.read_spans_into_slices(path, &mut slice_reqs)?;
        Ok(bufs)
    }
}

impl Drop for SharedUringDiskFallback {
    fn drop(&mut self) {
        if let Some(tx) = self.tx.take() {
            let _ = tx.send(FallbackCmd::Shutdown);
        }
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn shared_uring_strict_affinity_and_concurrent_multi_model_reads() {
        let allowed = allowed_cpu_set();
        assert!(!allowed.is_empty());

        let path_a = std::env::temp_dir().join(format!(
            "caldera_shared_uring_model_a_{}.bin",
            std::process::id()
        ));
        let path_b = std::env::temp_dir().join(format!(
            "caldera_shared_uring_model_b_{}.bin",
            std::process::id()
        ));
        let data_a: Vec<u8> = (0..(256 * 1024u32))
            .map(|i| ((i.wrapping_mul(73) ^ (i >> 5)) & 0xff) as u8)
            .collect();
        let data_b: Vec<u8> = (0..(256 * 1024u32))
            .map(|i| ((i.wrapping_mul(197) ^ (i >> 6)) & 0xff) as u8)
            .collect();
        fs::write(&path_a, &data_a).unwrap();
        fs::write(&path_b, &data_b).unwrap();

        let shared = SharedUringDiskFallback::new_arc().unwrap();
        assert!(allowed.contains(&shared.pinned_cpu()));

        let mut worker_mask: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        let rc = unsafe {
            libc::CPU_ZERO(&mut worker_mask);
            libc::sched_getaffinity(
                shared.worker_tid(),
                std::mem::size_of::<libc::cpu_set_t>(),
                &mut worker_mask,
            )
        };
        assert_eq!(rc, 0);
        let mut worker_cpus = Vec::new();
        for c in 0..(libc::CPU_SETSIZE as usize) {
            if unsafe { libc::CPU_ISSET(c, &worker_mask) } {
                worker_cpus.push(c);
            }
        }
        assert_eq!(worker_cpus, vec![shared.pinned_cpu()]);

        let mut handles = Vec::new();
        for t in 0..8usize {
            let fb = Arc::clone(&shared);
            let pa = path_a.clone();
            let pb = path_b.clone();
            let da = data_a.clone();
            let db = data_b.clone();
            handles.push(thread::spawn(move || {
                for iter in 0..16usize {
                    let use_b = ((t + iter) & 1) != 0;
                    let (p, expected_src) = if use_b { (&pb, &db) } else { (&pa, &da) };
                    let off0 = ((t * 4099 + iter * 7919) % (expected_src.len() - 9000)) as u64;
                    let len0 = 512 + ((t * 313 + iter * 97) % 8192);
                    let got = fb.read_exact(p, off0, len0).unwrap();
                    assert_eq!(&got[..], &expected_src[off0 as usize..off0 as usize + len0]);

                    let off1 = ((t * 8192) % (expected_src.len() - 8192)) as u64;
                    let off2 = ((iter * 4096 + 123) % (expected_src.len() - 5000)) as u64;
                    let spans = fb.read_spans(p, &[(off1, 4096), (off2, 2345)]).unwrap();
                    assert_eq!(spans.len(), 2);
                    assert_eq!(
                        &spans[0][..],
                        &expected_src[off1 as usize..off1 as usize + 4096]
                    );
                    assert_eq!(
                        &spans[1][..],
                        &expected_src[off2 as usize..off2 as usize + 2345]
                    );
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }

        drop(shared);
        let _ = fs::remove_file(&path_a);
        let _ = fs::remove_file(&path_b);
    }

    #[test]
    fn shared_uring_batched_slices_clear_cache_and_errors() {
        let path = std::env::temp_dir().join(format!(
            "caldera_shared_uring_batched_{}.bin",
            std::process::id()
        ));
        let file_len = 131_072 + 777;
        let data: Vec<u8> = (0..file_len as u32)
            .map(|i| ((i.wrapping_mul(131) ^ (i >> 3) ^ 0x5a) & 0xff) as u8)
            .collect();
        fs::write(&path, &data).unwrap();

        let shared = SharedUringDiskFallback::new_arc().unwrap();

        let specs: [(u64, usize); 8] = [
            (0, 4096),
            (4096, 8192),
            (13_500, 3333),
            (32_768, 4096),
            (45_057, 7777),
            (81_920, 12_288),
            (102_403, 5119),
            ((file_len - 1500) as u64, 1500),
        ];
        let mut bufs: Vec<Vec<u8>> = specs.iter().map(|&(_, len)| vec![0u8; len]).collect();
        let expected_total: usize = specs.iter().map(|&(_, len)| len).sum();
        {
            let mut reqs: Vec<(u64, &mut [u8])> = specs
                .iter()
                .zip(bufs.iter_mut())
                .map(|(&(off, _), b)| (off, b.as_mut_slice()))
                .collect();
            let got = shared.read_spans_into_slices(&path, &mut reqs).unwrap();
            assert_eq!(got, expected_total);
        }
        for (&(off, len), buf) in specs.iter().zip(bufs.iter()) {
            assert_eq!(buf.as_slice(), &data[off as usize..off as usize + len]);
        }

        let mut direct_dst = vec![0u8; 6000];
        let got_direct = shared
            .read_exact_into(&path, 9001, &mut direct_dst)
            .unwrap();
        assert_eq!(got_direct, 6000);
        assert_eq!(direct_dst.as_slice(), &data[9001..15_001]);

        let new_data: Vec<u8> = data.iter().map(|&b| b ^ 0xff).collect();
        fs::remove_file(&path).unwrap();
        fs::write(&path, &new_data).unwrap();

        let mut still_cached = vec![0u8; 4096];
        shared.read_exact_into(&path, 0, &mut still_cached).unwrap();
        assert_eq!(still_cached.as_slice(), &data[..4096]);

        shared.clear_file_cache();
        let mut after_clear = vec![0u8; 4096];
        shared.read_exact_into(&path, 0, &mut after_clear).unwrap();
        assert_eq!(after_clear.as_slice(), &new_data[..4096]);

        let mut eof_buf = vec![0u8; 2048];
        let mut eof_reqs = [((file_len - 1024) as u64, eof_buf.as_mut_slice())];
        let eof_err = shared.read_spans_into_slices(&path, &mut eof_reqs);
        assert!(matches!(eof_err, Err(IoError::UnexpectedEof)));

        let missing = std::env::temp_dir().join(format!(
            "caldera_shared_uring_missing_{}.bin",
            std::process::id()
        ));
        let _ = fs::remove_file(&missing);
        let mut miss_buf = vec![0u8; 64];
        let mut miss_reqs = [(0u64, miss_buf.as_mut_slice())];
        let miss_err = shared.read_spans_into_slices(&missing, &mut miss_reqs);
        assert!(matches!(miss_err, Err(IoError::Os(_))));

        drop(shared);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn shared_uring_large_multi_mib_spans_concurrent_subreads() {
        let path = std::env::temp_dir().join(format!(
            "caldera_shared_uring_large_spans_{}.bin",
            std::process::id()
        ));
        let file_len = (14 << 20) + 12_345;
        let data: Vec<u8> = (0..file_len as u32)
            .map(|i| ((i.wrapping_mul(149) ^ (i >> 7) ^ 0x6d) & 0xff) as u8)
            .collect();
        fs::write(&path, &data).unwrap();

        let shared = SharedUringDiskFallback::new_arc().unwrap();
        let len0 = 6 << 20;
        let off1 = (6 << 20) + 777;
        let len1 = (7 << 20) + 3333;
        let mut dst0 = vec![0u8; len0];
        let mut dst1 = vec![0u8; len1];
        {
            let mut reqs: [(u64, &mut [u8]); 2] = [
                (4096, dst0.as_mut_slice()),
                (off1 as u64, dst1.as_mut_slice()),
            ];
            let got = shared.read_spans_into_slices(&path, &mut reqs).unwrap();
            assert_eq!(got, len0 + len1);
        }
        assert_eq!(&dst0[..], &data[4096..4096 + len0]);
        assert_eq!(&dst1[..], &data[off1..off1 + len1]);

        drop(shared);
        let _ = fs::remove_file(&path);
    }
}
