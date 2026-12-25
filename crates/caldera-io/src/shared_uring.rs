use crate::{DEFAULT_QUEUE_DEPTH, DirectFile, DirectUringReader, IoError, ReadSpan};
use caldera_hal::{HardwareCaps, allowed_cpu_set, intersect_cpu_list, pin_current_thread};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, mpsc};
use std::thread::{self, JoinHandle};
use std::time::Duration;

pub const DEFAULT_SHARED_URING_STAGING_BYTES: usize = 16 << 20;
const MAX_CACHED_OPEN_FILES: usize = 64;
const MAX_COALESCED_BATCH: usize = 32;
const IDLE_FILE_CACHE_DROP_MS: u64 = 50;

enum FallbackCmd {
    ReadSpans {
        path: PathBuf,
        spans: Vec<(u64, usize)>,
        reply: mpsc::SyncSender<Result<Vec<Vec<u8>>, IoError>>,
    },
    Shutdown,
}

struct PendingSpanReq {
    path: PathBuf,
    spans: Vec<(u64, usize)>,
    reply: mpsc::SyncSender<Result<Vec<Vec<u8>>, IoError>>,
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

fn service_batch(
    ring: &mut DirectUringReader,
    file_cache: &mut HashMap<PathBuf, DirectFile>,
    mut batch: Vec<PendingSpanReq>,
) {
    let mut groups: HashMap<PathBuf, Vec<usize>> = HashMap::new();
    for (idx, req) in batch.iter().enumerate() {
        groups.entry(req.path.clone()).or_default().push(idx);
    }

    let mut results: Vec<Option<Result<Vec<Vec<u8>>, IoError>>> =
        (0..batch.len()).map(|_| None).collect();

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

        let mut combined_spans: Vec<ReadSpan> = Vec::new();
        let mut total_bytes = 0usize;
        let mut per_req_ranges: Vec<(usize, Vec<(usize, usize)>)> =
            Vec::with_capacity(indices.len());
        let mut overflow_indices: Vec<usize> = Vec::new();

        for &idx in &indices {
            let req = &batch[idx];
            let mut req_ranges = Vec::with_capacity(req.spans.len());
            let mut req_total = total_bytes;
            let mut bad = false;
            for &(_file_offset, len) in &req.spans {
                let Some(next_total) = req_total.checked_add(len) else {
                    bad = true;
                    break;
                };
                req_ranges.push((req_total, len));
                req_total = next_total;
            }
            if bad {
                overflow_indices.push(idx);
                continue;
            }
            for (&(file_offset, len), &(dst_offset, _)) in req.spans.iter().zip(req_ranges.iter()) {
                if len > 0 {
                    combined_spans.push(ReadSpan {
                        file_offset,
                        len,
                        dst_offset,
                    });
                }
            }
            total_bytes = req_total;
            per_req_ranges.push((idx, req_ranges));
        }

        for idx in overflow_indices {
            results[idx] = Some(Err(IoError::InvalidArg(
                "read_spans byte length overflow".into(),
            )));
        }

        if per_req_ranges.is_empty() {
            continue;
        }

        let mut combined_buf = vec![0u8; total_bytes];
        let batch_read_res = if combined_spans.is_empty() {
            Ok(0usize)
        } else {
            ring.read_fd_spans_into_buffer(df, &combined_spans, &mut combined_buf)
        };

        match batch_read_res {
            Ok(got) if got == total_bytes => {
                for (idx, ranges) in per_req_ranges {
                    let mut chunks = Vec::with_capacity(ranges.len());
                    for (off, len) in ranges {
                        chunks.push(combined_buf[off..off + len].to_vec());
                    }
                    results[idx] = Some(Ok(chunks));
                }
            }
            Ok(_) | Err(_) => {
                for (idx, _) in per_req_ranges {
                    let req = &batch[idx];
                    results[idx] = Some(execute_single_request(ring, df, &req.spans));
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

fn execute_single_request(
    ring: &mut DirectUringReader,
    df: &DirectFile,
    spans: &[(u64, usize)],
) -> Result<Vec<Vec<u8>>, IoError> {
    let mut total = 0usize;
    let mut u_spans = Vec::with_capacity(spans.len());
    for &(file_offset, len) in spans {
        let next = total
            .checked_add(len)
            .ok_or_else(|| IoError::InvalidArg("read_spans length overflow".into()))?;
        if len > 0 {
            u_spans.push(ReadSpan {
                file_offset,
                len,
                dst_offset: total,
            });
        }
        total = next;
    }
    let mut buf = vec![0u8; total];
    if !u_spans.is_empty() {
        let got = ring.read_fd_spans_into_buffer(df, &u_spans, &mut buf)?;
        if got != total {
            return Err(IoError::UnexpectedEof);
        }
    }
    let mut out = Vec::with_capacity(spans.len());
    let mut cursor = 0usize;
    for &(_, len) in spans {
        out.push(buf[cursor..cursor + len].to_vec());
        cursor += len;
    }
    Ok(out)
}

pub struct SharedUringDiskFallback {
    tx: Option<mpsc::Sender<FallbackCmd>>,
    worker: Option<JoinHandle<()>>,
    pinned_cpu: usize,
    worker_tid: i32,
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
                    match first {
                        FallbackCmd::ReadSpans { path, spans, reply } => {
                            batch.push(PendingSpanReq { path, spans, reply });
                        }
                        FallbackCmd::Shutdown => {
                            shutdown = true;
                        }
                    }

                    while !shutdown && batch.len() < MAX_COALESCED_BATCH {
                        match rx.try_recv() {
                            Ok(FallbackCmd::ReadSpans { path, spans, reply }) => {
                                batch.push(PendingSpanReq { path, spans, reply });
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
                        service_batch(&mut ring, &mut file_cache, to_run);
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

    pub fn read_exact(
        &self,
        path: impl AsRef<Path>,
        file_offset: u64,
        len: usize,
    ) -> Result<Vec<u8>, IoError> {
        let mut vecs = self.read_spans(path, &[(file_offset, len)])?;
        vecs.pop()
            .ok_or_else(|| IoError::InvalidArg("empty read_spans reply".into()))
    }

    pub fn read_exact_into(
        &self,
        path: impl AsRef<Path>,
        file_offset: u64,
        dst: &mut [u8],
    ) -> Result<usize, IoError> {
        let bytes = self.read_exact(path, file_offset, dst.len())?;
        if bytes.len() != dst.len() {
            return Err(IoError::UnexpectedEof);
        }
        dst.copy_from_slice(&bytes);
        Ok(bytes.len())
    }

    pub fn read_spans(
        &self,
        path: impl AsRef<Path>,
        spans: &[(u64, usize)],
    ) -> Result<Vec<Vec<u8>>, IoError> {
        if spans.is_empty() {
            return Ok(Vec::new());
        }
        let Some(ref tx) = self.tx else {
            return Err(IoError::InvalidArg(
                "SharedUringDiskFallback already shut down".into(),
            ));
        };
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        tx.send(FallbackCmd::ReadSpans {
            path: path.as_ref().to_path_buf(),
            spans: spans.to_vec(),
            reply: reply_tx,
        })
        .map_err(|_| {
            IoError::InvalidArg("SharedUringDiskFallback worker channel disconnected".into())
        })?;
        reply_rx.recv().map_err(|_| {
            IoError::InvalidArg("SharedUringDiskFallback worker dropped reply".into())
        })?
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
}
