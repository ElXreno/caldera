use crate::ModelError;
use crate::common::align_up;
use caldera_cpu::{bf16_to_f32, f16_to_f32};
use caldera_cuda::{CuDevicePtr, CudaRuntimeRef, HostMmapBuffer, OwnedCuEvent, PinnedHostMmap};
use caldera_formats::BasaltFile;
use caldera_hal::DType;
use caldera_io::{
    DEFAULT_QUEUE_DEPTH, DIRECT_IO_ALIGN, DirectFile, DirectUringReader, IoError, ReadSpan,
    SharedUringDiskFallback,
};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct DirectVramCopySpan {
    pub path: PathBuf,
    pub file_offset: u64,
    pub dst_ptr: CuDevicePtr,
    pub len: usize,
}

enum ReaderBackend {
    Owned(DirectUringReader),
    Shared(Arc<SharedUringDiskFallback>),
}

fn map_io_err(e: IoError) -> ModelError {
    match e {
        IoError::Os(io_err) => ModelError::Io(io_err),
        other => ModelError::InvalidConfig(other.to_string()),
    }
}

pub struct DirectWeightReader {
    backend: ReaderBackend,
    files: HashMap<PathBuf, DirectFile>,
}

impl DirectWeightReader {
    pub fn new(entries: u32, staging_bytes: usize) -> Result<Self, ModelError> {
        let ring = DirectUringReader::new(entries, staging_bytes).map_err(map_io_err)?;
        Ok(Self {
            backend: ReaderBackend::Owned(ring),
            files: HashMap::new(),
        })
    }

    pub fn default_ring() -> Result<Self, ModelError> {
        Self::new(DEFAULT_QUEUE_DEPTH as u32, 4 << 20)
    }

    pub fn from_shared_fallback(shared: Arc<SharedUringDiskFallback>) -> Self {
        Self {
            backend: ReaderBackend::Shared(shared),
            files: HashMap::new(),
        }
    }

    pub fn clear_cached_files(&mut self) {
        self.files.clear();
    }

    pub fn open_file(&mut self, path: impl AsRef<Path>) -> Result<&DirectFile, ModelError> {
        let key = path.as_ref().to_path_buf();
        if !self.files.contains_key(&key) {
            let df = DirectFile::open_readonly(&key).map_err(map_io_err)?;
            self.files.insert(key.clone(), df);
        }
        Ok(self.files.get(&key).expect("inserted above"))
    }

    pub fn read_exact_into_slice(
        &mut self,
        path: impl AsRef<Path>,
        file_offset: u64,
        dst: &mut [u8],
    ) -> Result<(), ModelError> {
        if dst.is_empty() {
            return Ok(());
        }
        let p = path.as_ref().to_path_buf();
        match &mut self.backend {
            ReaderBackend::Owned(ring) => {
                if !self.files.contains_key(&p) {
                    let df = DirectFile::open_readonly(&p).map_err(map_io_err)?;
                    self.files.insert(p.clone(), df);
                }
                let df = self.files.get(&p).expect("inserted above");
                let got = ring
                    .read_fd_spans_into_buffer(
                        df,
                        &[ReadSpan {
                            file_offset,
                            len: dst.len(),
                            dst_offset: 0,
                        }],
                        dst,
                    )
                    .map_err(map_io_err)?;
                if got != dst.len() {
                    return Err(ModelError::InvalidConfig(format!(
                        "short read from {}: got {got} expected {}",
                        p.display(),
                        dst.len()
                    )));
                }
                Ok(())
            }
            ReaderBackend::Shared(shared) => {
                let got = shared
                    .read_exact_into(&p, file_offset, dst)
                    .map_err(map_io_err)?;
                if got != dst.len() {
                    return Err(ModelError::InvalidConfig(format!(
                        "short shared read from {}: got {got} expected {}",
                        p.display(),
                        dst.len()
                    )));
                }
                Ok(())
            }
        }
    }

    pub fn read_exact_vec(
        &mut self,
        path: impl AsRef<Path>,
        file_offset: u64,
        len: usize,
    ) -> Result<Vec<u8>, ModelError> {
        let mut out = vec![0u8; len];
        self.read_exact_into_slice(path, file_offset, &mut out)?;
        Ok(out)
    }

    pub fn read_into_host_mmap(
        &mut self,
        path: impl AsRef<Path>,
        file_offset: u64,
        dst: &mut HostMmapBuffer,
        dst_offset: usize,
        len: usize,
    ) -> Result<(), ModelError> {
        if len == 0 {
            return Ok(());
        }
        let p = path.as_ref().to_path_buf();
        if !self.files.contains_key(&p) {
            let df = DirectFile::open_readonly(&p).map_err(map_io_err)?;
            self.files.insert(p.clone(), df);
        }
        let df = self.files.get(&p).expect("inserted above");
        match &mut self.backend {
            ReaderBackend::Owned(ring) => {
                let got = ring
                    .read_into_mmap(df, file_offset, dst, dst_offset, len)
                    .map_err(map_io_err)?;
                if got != len {
                    return Err(ModelError::InvalidConfig(format!(
                        "short mmap read from {}: got {got} expected {len}",
                        p.display()
                    )));
                }
                Ok(())
            }
            ReaderBackend::Shared(_) => df
                .read_exact_into_mmap(file_offset, dst, dst_offset, len)
                .map_err(map_io_err),
        }
    }

    pub fn alloc_and_read_host_mmap(
        &mut self,
        path: impl AsRef<Path>,
        file_offset: u64,
        len: usize,
        remaining_needed_bytes: usize,
    ) -> Result<HostMmapBuffer, ModelError> {
        let alloc_len = len.max(DIRECT_IO_ALIGN);
        let mut buf =
            HostMmapBuffer::alloc(alloc_len, remaining_needed_bytes).map_err(map_io_err)?;
        if len >= (8 << 20) {
            buf.prefault_write_parallel(4);
        }
        self.read_into_host_mmap(path, file_offset, &mut buf, 0, len)?;
        Ok(buf)
    }

    pub fn read_into_pinned_mmap(
        &mut self,
        path: impl AsRef<Path>,
        file_offset: u64,
        dst: &mut PinnedHostMmap,
        dst_offset: usize,
        len: usize,
    ) -> Result<(), ModelError> {
        if len == 0 {
            return Ok(());
        }
        let p = path.as_ref().to_path_buf();
        if !self.files.contains_key(&p) {
            let df = DirectFile::open_readonly(&p).map_err(map_io_err)?;
            self.files.insert(p.clone(), df);
        }
        let df = self.files.get(&p).expect("inserted above");
        match &mut self.backend {
            ReaderBackend::Owned(ring) => {
                let got = dst.read_from_uring(ring, df, file_offset, dst_offset, len)?;
                if got != len {
                    return Err(ModelError::InvalidConfig(format!(
                        "short pinned uring read from {}: got {got} expected {len}",
                        p.display()
                    )));
                }
                Ok(())
            }
            ReaderBackend::Shared(_) => {
                dst.read_from_direct_file(df, file_offset, dst_offset, len)?;
                Ok(())
            }
        }
    }

    pub fn alloc_and_read_pinned_mmap(
        &mut self,
        rt: impl CudaRuntimeRef,
        path: impl AsRef<Path>,
        file_offset: u64,
        len: usize,
        remaining_needed_bytes: usize,
        device_mapped: bool,
    ) -> Result<PinnedHostMmap, ModelError> {
        let rt = rt.into_runtime_arc();
        let host = self.alloc_and_read_host_mmap(path, file_offset, len, remaining_needed_bytes)?;
        let pinned = if device_mapped {
            PinnedHostMmap::register_existing_mapped(&rt, host)?
        } else {
            PinnedHostMmap::register_existing(&rt, host)?
        };
        Ok(pinned)
    }

    pub fn read_basalt_tensor_bytes(
        &mut self,
        basalt: &BasaltFile,
        name: &str,
    ) -> Result<Vec<u8>, ModelError> {
        let loc = basalt.tensor_disk_location(name)?;
        let len = usize::try_from(loc.byte_len)
            .map_err(|_| ModelError::InvalidConfig(format!("{name} byte_len overflow")))?;
        self.read_exact_vec(&loc.part_path, loc.file_offset, len)
    }

    pub fn read_basalt_f32_scalar(
        &mut self,
        basalt: &BasaltFile,
        name: &str,
    ) -> Result<f32, ModelError> {
        let raw = self.read_basalt_tensor_bytes(basalt, name)?;
        if raw.len() != 4 {
            return Err(ModelError::ShapeMismatch(format!(
                "{name} expected 4B F32 scalar, got {}",
                raw.len()
            )));
        }
        let v = f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
        if !v.is_finite() {
            return Err(ModelError::InvalidConfig(format!(
                "{name} scalar is non-finite"
            )));
        }
        Ok(v)
    }

    pub fn read_basalt_vec_f32(
        &mut self,
        basalt: &BasaltFile,
        name: &str,
        expected_elems: usize,
        centered: bool,
    ) -> Result<Vec<f32>, ModelError> {
        let loc = basalt.tensor_disk_location(name)?;
        let raw = self.read_basalt_tensor_bytes(basalt, name)?;
        let shift = if centered { 1.0f32 } else { 0.0f32 };
        match loc.dtype {
            DType::F32 => {
                if raw.len() != expected_elems * 4 {
                    return Err(ModelError::ShapeMismatch(format!(
                        "{name} expected {}B F32, got {}B",
                        expected_elems * 4,
                        raw.len()
                    )));
                }
                Ok(raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&c| f32::from_le_bytes(c) + shift)
                    .collect())
            }
            DType::Bf16 => {
                if raw.len() != expected_elems * 2 {
                    return Err(ModelError::ShapeMismatch(format!(
                        "{name} expected {}B BF16, got {}B",
                        expected_elems * 2,
                        raw.len()
                    )));
                }
                Ok(raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&c| bf16_to_f32(u16::from_le_bytes(c)) + shift)
                    .collect())
            }
            DType::F16 => {
                if raw.len() != expected_elems * 2 {
                    return Err(ModelError::ShapeMismatch(format!(
                        "{name} expected {}B F16, got {}B",
                        expected_elems * 2,
                        raw.len()
                    )));
                }
                Ok(raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&c| f16_to_f32(u16::from_le_bytes(c)) + shift)
                    .collect())
            }
            other => Err(ModelError::InvalidConfig(format!(
                "unsupported vector dtype {other:?} for {name}"
            ))),
        }
    }

    pub fn stream_spans_to_vram(
        &mut self,
        rt: impl CudaRuntimeRef,
        mut spans: Vec<DirectVramCopySpan>,
    ) -> Result<u64, ModelError> {
        let rt = rt.into_runtime_arc();
        spans.retain(|s| s.len > 0);
        if spans.is_empty() {
            return Ok(0);
        }
        spans.sort_by(|a, b| {
            a.path
                .cmp(&b.path)
                .then_with(|| a.file_offset.cmp(&b.file_offset))
        });
        let total_bytes: usize = spans.iter().map(|s| s.len).sum();
        let stage_bytes = if total_bytes >= (128 << 20) {
            64 << 20
        } else {
            align_up(total_bytes.clamp(64 << 10, 8 << 20), DIRECT_IO_ALIGN)
        };

        struct SubSlice {
            path: PathBuf,
            file_offset: u64,
            dst_ptr: CuDevicePtr,
            len: usize,
        }

        let mut subs = Vec::with_capacity(spans.len() + 32);
        for sp in spans {
            let mut off = 0usize;
            while off < sp.len {
                let cur_f = sp.file_offset + off as u64;
                let lead = (cur_f as usize) & (DIRECT_IO_ALIGN - 1);
                let max_take = stage_bytes.saturating_sub(lead).max(1);
                let take = (sp.len - off).min(max_take);
                subs.push(SubSlice {
                    path: sp.path.clone(),
                    file_offset: cur_f,
                    dst_ptr: sp.dst_ptr + off as u64,
                    len: take,
                });
                off += take;
            }
        }

        struct CoalescedWindow {
            path: PathBuf,
            win_offset: u64,
            raw_end: u64,
            slices: Vec<SubSlice>,
        }

        const MAX_GAP: u64 = 64 * 1024;
        let mut windows: Vec<CoalescedWindow> = Vec::new();
        for s in subs {
            let s_end = s.file_offset + s.len as u64;
            let can_merge = if let Some(w) = windows.last() {
                if w.path == s.path && s.file_offset >= w.win_offset {
                    let gap = s.file_offset.saturating_sub(w.raw_end);
                    let new_end = w.raw_end.max(s_end);
                    let need = align_up((new_end - w.win_offset) as usize, DIRECT_IO_ALIGN);
                    gap <= MAX_GAP && need <= stage_bytes
                } else {
                    false
                }
            } else {
                false
            };
            if can_merge {
                let w = windows.last_mut().expect("checked above");
                w.raw_end = w.raw_end.max(s_end);
                w.slices.push(s);
            } else {
                let win_offset = s.file_offset & !(DIRECT_IO_ALIGN as u64 - 1);
                windows.push(CoalescedWindow {
                    path: s.path.clone(),
                    win_offset,
                    raw_end: s_end,
                    slices: vec![s],
                });
            }
        }

        let mut stage_bufs = [
            PinnedHostMmap::alloc_and_register(&rt, stage_bytes, 2 * stage_bytes)?,
            PinnedHostMmap::alloc_and_register(&rt, stage_bytes, stage_bytes)?,
        ];
        let stage_evs = [
            OwnedCuEvent::new_blocking(&rt)?,
            OwnedCuEvent::new_blocking(&rt)?,
        ];
        let mut stage_busy = [false, false];

        let pipe_res = (|| -> Result<(), ModelError> {
            let mut slot = 0usize;
            for win in &windows {
                if stage_busy[slot] {
                    stage_evs[slot].synchronize()?;
                    stage_busy[slot] = false;
                }
                let read_len = (win.raw_end - win.win_offset) as usize;
                self.read_into_pinned_mmap(
                    &win.path,
                    win.win_offset,
                    &mut stage_bufs[slot],
                    0,
                    read_len,
                )?;
                for s in &win.slices {
                    let rel = (s.file_offset - win.win_offset) as usize;
                    rt.copy_htod_pinned_async(
                        s.dst_ptr,
                        &stage_bufs[slot],
                        rel,
                        s.len,
                        rt.copy_stream,
                    )?;
                }
                stage_evs[slot].record(rt.copy_stream)?;
                stage_busy[slot] = true;
                slot ^= 1;
            }
            Ok(())
        })();

        let sync_res = rt.blocking_sync_copy();
        pipe_res?;
        sync_res?;
        Ok(total_bytes as u64)
    }
}
