use crate::ModelError;
use crate::common::moe::{
    DownColmajorGeom, permute_expert_blob_down_colmajor, permute_expert_chunk_down_colmajor,
};
use crate::common::{
    COARSE_VRAM_SLAB_BYTES, MatrixWeightPtr, SUPERBLOCK_BYTES, TENSOR_ALIGN, align_up,
};
use caldera_cuda::{
    ArenaOwnerId, BrokeredVmmArena, CoarseVmmPool, CuDevicePtr, CudaError, CudaRuntime,
    CudaRuntimeRef, HostExpertDiskFallback, HostMmapBuffer, HostVmmExpertStore,
    MISTRAL5_HOST_CHUNK_BYTES, OwnedCuEvent, PinnedHostMmap, TwoSidedSuperblockArena, VramBroker,
};
use caldera_formats::{BasaltFile, BasaltTensorMeta};
use caldera_hal::{DType, RamBudgetController, log_warn, read_mem_snapshot};
use caldera_io::{DIRECT_IO_ALIGN, DirectFile, DirectUringReader, ReadSpan};
use caldera_kv::ExpertCacheBank;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::{self, File};
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MemAuditSnapshot {
    pub stage: String,
    pub vm_hwm_kib: u64,
    pub vm_rss_kib: u64,
    pub rss_anon_kib: u64,
    pub rss_file_kib: u64,
    pub rss_shmem_kib: u64,
    pub smaps_rss_kib: u64,
    pub smaps_pss_kib: u64,
    pub smaps_anon_kib: u64,
    pub smaps_private_dirty_kib: u64,
    pub smaps_shared_dirty_kib: u64,
    pub mem_avail_kib: u64,
    pub k_reclaimable_kib: u64,
    pub vram_used_mib: u64,
}

pub fn capture_mem_audit(stage: &str, rt: Option<&CudaRuntime>) -> MemAuditSnapshot {
    let mut snap = MemAuditSnapshot {
        stage: stage.to_string(),
        ..Default::default()
    };
    if let Ok(raw) = fs::read_to_string("/proc/self/status") {
        for line in raw.lines() {
            let mut it = line.split_whitespace();
            let Some(k) = it.next() else { continue };
            let Some(v) = it.next().and_then(|s| s.parse::<u64>().ok()) else {
                continue;
            };
            match k {
                "VmHWM:" => snap.vm_hwm_kib = v,
                "VmRSS:" => snap.vm_rss_kib = v,
                "RssAnon:" => snap.rss_anon_kib = v,
                "RssFile:" => snap.rss_file_kib = v,
                "RssShmem:" => snap.rss_shmem_kib = v,
                _ => {}
            }
        }
    }
    if let Ok(raw) = fs::read_to_string("/proc/self/smaps_rollup") {
        for line in raw.lines() {
            let mut it = line.split_whitespace();
            let Some(k) = it.next() else { continue };
            let Some(v) = it.next().and_then(|s| s.parse::<u64>().ok()) else {
                continue;
            };
            match k {
                "Rss:" => snap.smaps_rss_kib = v,
                "Pss:" => snap.smaps_pss_kib = v,
                "Anonymous:" => snap.smaps_anon_kib = v,
                "Private_Dirty:" => snap.smaps_private_dirty_kib = v,
                "Shared_Dirty:" => snap.smaps_shared_dirty_kib = v,
                _ => {}
            }
        }
    }
    if let Ok(raw) = fs::read_to_string("/proc/meminfo") {
        for line in raw.lines() {
            let mut it = line.split_whitespace();
            let Some(k) = it.next() else { continue };
            let Some(v) = it.next().and_then(|s| s.parse::<u64>().ok()) else {
                continue;
            };
            match k {
                "MemAvailable:" => snap.mem_avail_kib = v,
                "KReclaimable:" => snap.k_reclaimable_kib = v,
                _ => {}
            }
        }
    }
    if let Some(r) = rt
        && let Ok((free, total)) = r.free_vram()
    {
        snap.vram_used_mib = total.saturating_sub(free) as u64 / (1 << 20);
    }
    snap
}

pub fn usable_live_vmm_slabs(
    rt: &CudaRuntime,
    broker: &VramBroker,
    cap_slabs: usize,
) -> Result<usize, CudaError> {
    let slab_bytes = broker.slab_bytes().max(SUPERBLOCK_BYTES);
    let snap = broker.snapshot();
    let avail_slabs = broker
        .max_slabs()
        .saturating_sub(
            snap.total_leased_slabs()
                .saturating_add(snap.transient_slabs),
        )
        .max(1);
    let (free_driver_bytes, _) = rt.free_vram()?;
    let pooled_bytes = snap.free_physical_slabs.saturating_mul(slab_bytes);
    let usable_live_bytes = free_driver_bytes
        .saturating_sub(snap.headroom_bytes)
        .saturating_add(pooled_bytes);
    Ok((usable_live_bytes / slab_bytes)
        .max(1)
        .min(avail_slabs)
        .min(cap_slabs.max(1)))
}

pub struct PlannedDenseItem {
    pub name: String,
    pub offset: usize,
    pub is_vec_f32: bool,
    pub dtype: DType,
}

pub struct DensePlanner {
    pub cursor: usize,
    pub items: Vec<PlannedDenseItem>,
}

impl Default for DensePlanner {
    fn default() -> Self {
        Self::new()
    }
}

impl DensePlanner {
    pub fn new() -> Self {
        Self {
            cursor: 0,
            items: Vec::new(),
        }
    }

    pub fn plan_vec_f32(&mut self, basalt: &BasaltFile, name: &str) -> Result<usize, ModelError> {
        let meta = basalt
            .tensor(name)
            .ok_or_else(|| ModelError::MissingTensor(name.to_string()))?;
        let elems: usize = meta.shape.iter().product();
        let bytes = elems * 4;
        let off = align_up(self.cursor, TENSOR_ALIGN);
        self.cursor = off + bytes.max(TENSOR_ALIGN);
        self.items.push(PlannedDenseItem {
            name: name.to_string(),
            offset: off,
            is_vec_f32: true,
            dtype: meta.dtype,
        });
        Ok(off)
    }

    pub fn plan_matrix(
        &mut self,
        basalt: &BasaltFile,
        name: &str,
    ) -> Result<(usize, MatrixWeightPtr), ModelError> {
        let meta = basalt
            .tensor(name)
            .ok_or_else(|| ModelError::MissingTensor(name.to_string()))?;
        if meta.shape.len() != 2 {
            return Err(ModelError::ShapeMismatch(format!(
                "{name} expected rank 2, got {:?}",
                meta.shape
            )));
        }
        let bytes = usize::try_from(meta.bytes)
            .map_err(|_| ModelError::InvalidConfig(format!("{name} byte len overflow")))?;
        let off = align_up(self.cursor, TENSOR_ALIGN);
        self.cursor = off + bytes.max(TENSOR_ALIGN);
        self.items.push(PlannedDenseItem {
            name: name.to_string(),
            offset: off,
            is_vec_f32: false,
            dtype: meta.dtype,
        });
        Ok((
            off,
            MatrixWeightPtr {
                ptr: off as u64,
                dtype: meta.dtype,
                cols: meta.shape[0],
                rows: meta.shape[1],
                paired: false,
            },
        ))
    }
}

pub fn upload_dense_slab_from_basalt(
    rt: impl CudaRuntimeRef,
    basalt: &BasaltFile,
    planner: &DensePlanner,
    dense_slab: CuDevicePtr,
) -> Result<u64, ModelError> {
    struct DenseSlice {
        part: u8,
        file_offset: u64,
        dst_vram_offset: usize,
        len: usize,
        is_vec_f32: bool,
        dtype: DType,
    }
    struct DenseWindow {
        part: u8,
        win_file_offset: u64,
        raw_end: u64,
        slices: Vec<DenseSlice>,
    }

    let rt = rt.into_runtime_arc();
    let mut part_files: HashMap<u8, DirectFile> = HashMap::new();
    let mut raw_items = Vec::with_capacity(planner.items.len());
    let mut total_disk = 0usize;
    for item in &planner.items {
        let loc = basalt.tensor_disk_location(&item.name)?;
        let len = usize::try_from(loc.byte_len)
            .map_err(|_| ModelError::InvalidConfig("tensor size overflow".into()))?;
        if len == 0 {
            continue;
        }
        if let std::collections::hash_map::Entry::Vacant(e) = part_files.entry(loc.part) {
            let df = DirectFile::open_readonly(&loc.part_path)
                .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
            e.insert(df);
        }
        total_disk = total_disk.saturating_add(len);
        raw_items.push((
            loc.part,
            loc.file_offset,
            item.offset,
            len,
            item.is_vec_f32,
            item.dtype,
        ));
    }
    let dense_disk_bytes = total_disk as u64;
    if raw_items.is_empty() {
        return Ok(dense_disk_bytes);
    }

    let max_conv_len = raw_items
        .iter()
        .filter(|x| x.4 && x.5 != DType::F32)
        .map(|x| x.3)
        .max()
        .unwrap_or(0);
    let base_stage = if total_disk >= (64 << 20) {
        32 << 20
    } else {
        align_up(total_disk.clamp(64 << 10, 4 << 20), DIRECT_IO_ALIGN)
    };
    let stage_bytes = align_up(
        base_stage.max(max_conv_len.saturating_add(DIRECT_IO_ALIGN * 2)),
        DIRECT_IO_ALIGN,
    );

    let mut slices = Vec::with_capacity(raw_items.len() + 32);
    for (part, file_offset, dst_off, len, is_vec_f32, dtype) in raw_items {
        if is_vec_f32 && dtype != DType::F32 {
            slices.push(DenseSlice {
                part,
                file_offset,
                dst_vram_offset: dst_off,
                len,
                is_vec_f32,
                dtype,
            });
        } else {
            let mut off = 0usize;
            while off < len {
                let cur_file_off = file_offset + off as u64;
                let lead = (cur_file_off as usize) & (DIRECT_IO_ALIGN - 1);
                let max_take = stage_bytes.saturating_sub(lead);
                let take = (len - off).min(max_take);
                slices.push(DenseSlice {
                    part,
                    file_offset: cur_file_off,
                    dst_vram_offset: dst_off + off,
                    len: take,
                    is_vec_f32: false,
                    dtype,
                });
                off += take;
            }
        }
    }
    slices.sort_by_key(|s| (s.part, s.file_offset));

    const MAX_COALESCE_GAP: u64 = 64 * 1024;
    let mut windows: Vec<DenseWindow> = Vec::new();
    for s in slices {
        let s_end = s.file_offset + s.len as u64;
        let can_merge = if let Some(w) = windows.last() {
            if w.part == s.part && s.file_offset >= w.win_file_offset {
                let gap = s.file_offset.saturating_sub(w.raw_end);
                let new_end = w.raw_end.max(s_end);
                let need = align_up((new_end - w.win_file_offset) as usize, DIRECT_IO_ALIGN);
                gap <= MAX_COALESCE_GAP && need <= stage_bytes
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
            let win_file_offset = s.file_offset & !(DIRECT_IO_ALIGN as u64 - 1);
            windows.push(DenseWindow {
                part: s.part,
                win_file_offset,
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
    let mut ring = DirectUringReader::new(32, 64 << 10)
        .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;

    let pipe_res = (|| -> Result<(), ModelError> {
        let mut slot = 0usize;
        for win in &windows {
            if stage_busy[slot] {
                stage_evs[slot].synchronize()?;
                stage_busy[slot] = false;
            }
            let read_len = (win.raw_end - win.win_file_offset) as usize;
            let file = &part_files[&win.part];
            let got = stage_bufs[slot].read_from_uring(
                &mut ring,
                file,
                win.win_file_offset,
                0,
                read_len,
            )?;
            if got != read_len {
                return Err(ModelError::InvalidConfig(
                    "short read for dense tensor window".into(),
                ));
            }
            for s in &win.slices {
                let rel = (s.file_offset - win.win_file_offset) as usize;
                if s.is_vec_f32 && s.dtype != DType::F32 {
                    let buf_slice = stage_bufs[slot].as_bytes();
                    let f32_vals: Vec<f32> = match s.dtype {
                        DType::Bf16 => buf_slice[rel..rel + s.len]
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .map(|&c| caldera_cpu::bf16_to_f32(u16::from_le_bytes(c)))
                            .collect(),
                        DType::F16 => buf_slice[rel..rel + s.len]
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .map(|&c| caldera_cpu::f16_to_f32(u16::from_le_bytes(c)))
                            .collect(),
                        other => {
                            return Err(ModelError::InvalidConfig(format!(
                                "unsupported vec dtype {other:?}"
                            )));
                        }
                    };
                    rt.copy_htod_slice_async(
                        dense_slab + s.dst_vram_offset as u64,
                        &f32_vals,
                        rt.copy_stream,
                    )?;
                    rt.blocking_sync_copy()?;
                } else {
                    rt.copy_htod_pinned_async(
                        dense_slab + s.dst_vram_offset as u64,
                        &stage_bufs[slot],
                        rel,
                        s.len,
                        rt.copy_stream,
                    )?;
                }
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
    Ok(dense_disk_bytes)
}

enum IoFallbackMsg {
    ReadExpert {
        layer: usize,
        expert_id: usize,
        reply: mpsc::SyncSender<Result<Vec<u8>, CudaError>>,
    },
    ReadChunkVec {
        chunk_idx: usize,
        dst_len: usize,
        reply: mpsc::SyncSender<Result<Vec<u8>, CudaError>>,
    },
    ReadChunkMmap {
        chunk_idx: usize,
        buf: HostMmapBuffer,
        reply: mpsc::SyncSender<Result<(usize, HostMmapBuffer), CudaError>>,
    },
    Stop,
}

pub struct BasaltUringDiskFallback {
    tx: mpsc::SyncSender<IoFallbackMsg>,
    worker: Option<JoinHandle<()>>,
}

impl BasaltUringDiskFallback {
    pub fn start(
        basalt: &BasaltFile,
        io_core: Option<usize>,
        staging_bytes: usize,
        down_colmajor_geom: Option<DownColmajorGeom>,
    ) -> Result<Self, ModelError> {
        let part_paths = basalt.part_paths.clone();
        let exp_sec = basalt
            .section("experts")
            .ok_or_else(|| ModelError::InvalidConfig("basalt missing experts section".into()))?
            .clone();
        let layout = basalt
            .experts_layout
            .clone()
            .ok_or_else(|| ModelError::InvalidConfig("basalt missing experts.layout".into()))?;
        let experts_per_chunk =
            usize::try_from(caldera_formats::HOST_VMM_CHUNK_BYTES / layout.entries[0].blob_bytes)
                .unwrap_or(1)
                .max(1);
        let chunks_per_layer = layout.n_expert.div_ceil(experts_per_chunk);
        let max_blob = layout
            .entries
            .iter()
            .map(|e| e.blob_bytes as usize)
            .max()
            .unwrap_or(DIRECT_IO_ALIGN)
            .max(DIRECT_IO_ALIGN);

        let (tx, rx) = mpsc::sync_channel::<IoFallbackMsg>(64);
        let (init_tx, init_rx) = mpsc::sync_channel::<Result<(), String>>(1);

        let worker = thread::spawn(move || {
            if let Some(cpu) = io_core {
                let _ = caldera_hal::pin_current_thread(&[cpu]);
            }
            let mut ring = match DirectUringReader::new(32, staging_bytes) {
                Ok(r) => r,
                Err(e) => {
                    let _ = init_tx.send(Err(e.to_string()));
                    return;
                }
            };
            let mut stage_expert = match HostMmapBuffer::alloc(max_blob, 0) {
                Ok(b) => b,
                Err(e) => {
                    let _ = init_tx.send(Err(e.to_string()));
                    return;
                }
            };
            let mut files = Vec::with_capacity(part_paths.len());
            for p in &part_paths {
                match DirectFile::open_readonly(p) {
                    Ok(f) => files.push(f),
                    Err(e) => {
                        let _ = init_tx.send(Err(e.to_string()));
                        return;
                    }
                }
            }
            let _ = init_tx.send(Ok(()));

            let exp_file = &files[exp_sec.part as usize];
            while let Ok(msg) = rx.recv() {
                match msg {
                    IoFallbackMsg::Stop => break,
                    IoFallbackMsg::ReadExpert {
                        layer,
                        expert_id,
                        reply,
                    } => {
                        let res = (|| -> Result<Vec<u8>, CudaError> {
                            let entry = layout.entry(layer).ok_or_else(|| {
                                CudaError::InvalidArg(format!("invalid expert layer {layer}"))
                            })?;
                            if expert_id >= layout.n_expert {
                                return Err(CudaError::InvalidArg(format!(
                                    "invalid expert_id {expert_id}"
                                )));
                            }
                            let blob_bytes = entry.blob_bytes as usize;
                            let off = exp_sec.offset
                                + entry.offset
                                + (expert_id as u64) * entry.blob_bytes;
                            if stage_expert.len() < blob_bytes {
                                stage_expert =
                                    HostMmapBuffer::alloc(blob_bytes.max(DIRECT_IO_ALIGN), 0)?;
                            }
                            let got = ring
                                .read_into_mmap(exp_file, off, &mut stage_expert, 0, blob_bytes)
                                .map_err(|e| CudaError::InvalidArg(e.to_string()))?;
                            if got < blob_bytes {
                                return Err(CudaError::InvalidArg(format!(
                                    "short expert read: got {got} < {blob_bytes}"
                                )));
                            }
                            let mut out = stage_expert.as_slice()[..blob_bytes].to_vec();
                            if let Some(geom) = down_colmajor_geom {
                                permute_expert_blob_down_colmajor(&mut out, geom);
                            }
                            Ok(out)
                        })();
                        let _ = reply.send(res);
                    }
                    IoFallbackMsg::ReadChunkVec {
                        chunk_idx,
                        dst_len,
                        reply,
                    } => {
                        let res = (|| -> Result<Vec<u8>, CudaError> {
                            let layer = chunk_idx / chunks_per_layer;
                            let chunk_in_layer = chunk_idx % chunks_per_layer;
                            let entry = layout.entry(layer).ok_or_else(|| {
                                CudaError::InvalidArg(format!("invalid chunk layer {layer}"))
                            })?;
                            let e_start = chunk_in_layer * experts_per_chunk;
                            let e_end = (e_start + experts_per_chunk).min(layout.n_expert);
                            let count = e_end.saturating_sub(e_start);
                            let total_bytes = count * (entry.blob_bytes as usize);
                            if dst_len < total_bytes {
                                return Err(CudaError::InvalidArg(
                                    "chunk buffer smaller than chunk payload".into(),
                                ));
                            }
                            if total_bytes == 0 {
                                return Ok(Vec::new());
                            }
                            let off =
                                exp_sec.offset + entry.offset + (e_start as u64) * entry.blob_bytes;
                            let mut out = vec![0u8; total_bytes];
                            let got = ring
                                .read_fd_spans_into_buffer(
                                    exp_file,
                                    &[ReadSpan {
                                        file_offset: off,
                                        len: total_bytes,
                                        dst_offset: 0,
                                    }],
                                    &mut out,
                                )
                                .map_err(|e| CudaError::InvalidArg(e.to_string()))?;
                            if got < total_bytes {
                                return Err(CudaError::InvalidArg(format!(
                                    "short chunk read: got {got} < {total_bytes}"
                                )));
                            }
                            if let Some(geom) = down_colmajor_geom {
                                permute_expert_chunk_down_colmajor(
                                    &mut out,
                                    entry.blob_bytes as usize,
                                    count,
                                    geom,
                                );
                            }
                            Ok(out)
                        })();
                        let _ = reply.send(res);
                    }
                    IoFallbackMsg::ReadChunkMmap {
                        chunk_idx,
                        mut buf,
                        reply,
                    } => {
                        let res = (|| -> Result<(usize, HostMmapBuffer), CudaError> {
                            let layer = chunk_idx / chunks_per_layer;
                            let chunk_in_layer = chunk_idx % chunks_per_layer;
                            let entry = layout.entry(layer).ok_or_else(|| {
                                CudaError::InvalidArg(format!("invalid chunk layer {layer}"))
                            })?;
                            let e_start = chunk_in_layer * experts_per_chunk;
                            let e_end = (e_start + experts_per_chunk).min(layout.n_expert);
                            let count = e_end.saturating_sub(e_start);
                            let total_bytes = count * (entry.blob_bytes as usize);
                            if buf.len() < total_bytes {
                                return Err(CudaError::InvalidArg(
                                    "chunk mmap buffer smaller than chunk payload".into(),
                                ));
                            }
                            if total_bytes == 0 {
                                return Ok((0, buf));
                            }
                            let off =
                                exp_sec.offset + entry.offset + (e_start as u64) * entry.blob_bytes;
                            let got = ring
                                .read_into_mmap(exp_file, off, &mut buf, 0, total_bytes)
                                .map_err(|e| CudaError::InvalidArg(e.to_string()))?;
                            if got < total_bytes {
                                return Err(CudaError::InvalidArg(format!(
                                    "short chunk mmap read: got {got} < {total_bytes}"
                                )));
                            }
                            if let Some(geom) = down_colmajor_geom {
                                permute_expert_chunk_down_colmajor(
                                    &mut buf.as_mut_slice()[..total_bytes],
                                    entry.blob_bytes as usize,
                                    count,
                                    geom,
                                );
                            }
                            Ok((got, buf))
                        })();
                        let _ = reply.send(res);
                    }
                }
            }
        });

        match init_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                tx,
                worker: Some(worker),
            }),
            Ok(Err(e)) => {
                let _ = worker.join();
                Err(ModelError::InvalidConfig(format!(
                    "failed to init BasaltUringDiskFallback: {e}"
                )))
            }
            Err(_) => {
                let _ = worker.join();
                Err(ModelError::InvalidConfig(
                    "BasaltUringDiskFallback worker exited during init".into(),
                ))
            }
        }
    }

    pub fn read_chunk(&self, chunk_idx: usize, dst: &mut [u8]) -> Result<usize, CudaError> {
        let (reply, rx) = mpsc::sync_channel(1);
        self.tx
            .send(IoFallbackMsg::ReadChunkVec {
                chunk_idx,
                dst_len: dst.len(),
                reply,
            })
            .map_err(|_| CudaError::InvalidArg("io fallback worker stopped".into()))?;
        let data = rx
            .recv()
            .map_err(|_| CudaError::InvalidArg("io fallback worker dropped reply".into()))??;
        if dst.len() < data.len() {
            return Err(CudaError::InvalidArg(
                "chunk dst buffer smaller than read payload".into(),
            ));
        }
        dst[..data.len()].copy_from_slice(&data);
        Ok(data.len())
    }

    pub fn read_chunk_mmap(
        &self,
        chunk_idx: usize,
        buf: HostMmapBuffer,
    ) -> Result<(usize, HostMmapBuffer), CudaError> {
        let (reply, rx) = mpsc::sync_channel(1);
        self.tx
            .send(IoFallbackMsg::ReadChunkMmap {
                chunk_idx,
                buf,
                reply,
            })
            .map_err(|_| CudaError::InvalidArg("io fallback worker stopped".into()))?;
        rx.recv()
            .map_err(|_| CudaError::InvalidArg("io fallback worker dropped reply".into()))?
    }
}

impl HostExpertDiskFallback for BasaltUringDiskFallback {
    fn read_expert(
        &self,
        layer: usize,
        expert_id: usize,
        dst: &mut [u8],
    ) -> Result<usize, CudaError> {
        let (reply, rx) = mpsc::sync_channel(1);
        self.tx
            .send(IoFallbackMsg::ReadExpert {
                layer,
                expert_id,
                reply,
            })
            .map_err(|_| CudaError::InvalidArg("io fallback worker stopped".into()))?;
        let data = rx
            .recv()
            .map_err(|_| CudaError::InvalidArg("io fallback worker dropped reply".into()))??;
        if dst.len() < data.len() {
            return Err(CudaError::InvalidArg(
                "dst buffer smaller than expert blob".into(),
            ));
        }
        dst[..data.len()].copy_from_slice(&data);
        Ok(data.len())
    }
}

impl Drop for BasaltUringDiskFallback {
    fn drop(&mut self) {
        let _ = self.tx.send(IoFallbackMsg::Stop);
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

pub fn load_host_vmm_experts_from_basalt(
    rt: impl CudaRuntimeRef,
    basalt: &BasaltFile,
    expert_store: &HostVmmExpertStore,
    disk_fallback: &BasaltUringDiskFallback,
    initial_chunks: usize,
    down_colmajor_geom: Option<DownColmajorGeom>,
) -> Result<u64, ModelError> {
    load_host_vmm_experts_from_basalt_with_fallback(
        rt,
        basalt,
        expert_store,
        initial_chunks,
        down_colmajor_geom,
        |chunk_idx, slice| disk_fallback.read_chunk(chunk_idx, slice),
    )
}

pub fn load_host_vmm_experts_from_basalt_with_fallback<F>(
    rt: impl CudaRuntimeRef,
    basalt: &BasaltFile,
    expert_store: &HostVmmExpertStore,
    initial_chunks: usize,
    down_colmajor_geom: Option<DownColmajorGeom>,
    mut read_chunk_fallback: F,
) -> Result<u64, ModelError>
where
    F: FnMut(usize, &mut [u8]) -> Result<usize, CudaError>,
{
    let rt = rt.into_runtime_arc();
    if initial_chunks == 0 {
        return Ok(0);
    }
    let layout = basalt
        .experts_layout
        .as_ref()
        .ok_or_else(|| ModelError::InvalidConfig("basalt missing experts.layout".into()))?;
    let exp_sec = basalt
        .section("experts")
        .ok_or_else(|| ModelError::InvalidConfig("basalt missing experts section".into()))?;
    let exp_part_path = basalt
        .part_path(exp_sec.part)
        .ok_or_else(|| ModelError::InvalidConfig("missing experts part".into()))?;
    let expert_blob_bytes = layout.entries[0].blob_bytes as usize;
    let experts_per_chunk = expert_store.experts_per_chunk();
    let chunks_per_layer = expert_store.chunks_per_layer();
    let chunk_bytes = expert_store.chunk_bytes();

    let chunk_spec = |chunk_idx: usize| -> Result<(u64, usize), ModelError> {
        let layer = chunk_idx / chunks_per_layer;
        let chunk_in_layer = chunk_idx % chunks_per_layer;
        let entry = layout
            .entry(layer)
            .ok_or_else(|| ModelError::InvalidConfig(format!("invalid chunk layer {layer}")))?;
        let e_start = chunk_in_layer * experts_per_chunk;
        let e_end = (e_start + experts_per_chunk).min(layout.n_expert);
        let count = e_end.saturating_sub(e_start);
        let payload_bytes = count * (entry.blob_bytes as usize);
        let disk_off = exp_sec.offset + entry.offset + (e_start as u64) * entry.blob_bytes;
        Ok((disk_off, payload_bytes))
    };

    let mut experts_disk_bytes = 0u64;
    let load_ctrl = RamBudgetController::new(None);
    let start_snap = read_mem_snapshot();
    let baseline_swap_free = start_snap.swap_free_bytes;
    let load_reserve = load_ctrl.load_reserve_bytes(&start_snap);
    let stop_load = AtomicBool::new(false);
    let mut all_aligned = true;
    for cidx in 0..initial_chunks {
        let (disk_off, payload_bytes) = chunk_spec(cidx)?;
        let aligned_need = payload_bytes.div_ceil(DIRECT_IO_ALIGN) * DIRECT_IO_ALIGN;
        if !disk_off.is_multiple_of(DIRECT_IO_ALIGN as u64) || aligned_need > chunk_bytes {
            all_aligned = false;
        }
    }

    if all_aligned {
        let exp_file = DirectFile::open_readonly(exp_part_path)
            .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
        let mut ring = DirectUringReader::new(32, 64 << 10)
            .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
        let (reg_tx, reg_rx) = mpsc::sync_channel::<(usize, HostMmapBuffer)>(4);
        let n_prep = std::thread::available_parallelism()
            .map(|n| n.get().saturating_sub(2))
            .unwrap_or(4)
            .clamp(1, 6)
            .min(initial_chunks);
        let mut prep_txs = Vec::with_capacity(n_prep);
        let mut prep_rxs = Vec::with_capacity(n_prep);
        for _ in 0..n_prep {
            let (tx, rx) = mpsc::sync_channel::<Result<(usize, HostMmapBuffer), String>>(1);
            prep_txs.push(tx);
            prep_rxs.push(rx);
        }

        thread::scope(|scope| {
            let mut prep_handles = Vec::with_capacity(n_prep);
            for (w, tx) in prep_txs.into_iter().enumerate() {
                let stop_ref = &stop_load;
                prep_handles.push(scope.spawn(move || {
                    let mut cidx = w;
                    while cidx < initial_chunks {
                        if stop_ref.load(Ordering::Acquire) {
                            break;
                        }
                        let remaining_bytes = (initial_chunks - cidx).saturating_mul(chunk_bytes);
                        let res = HostMmapBuffer::alloc(chunk_bytes, remaining_bytes)
                            .map(|mut buf| {
                                buf.prefault_write();
                                (cidx, buf)
                            })
                            .map_err(|e| e.to_string());
                        let is_err = res.is_err();
                        if tx.send(res).is_err() || is_err {
                            break;
                        }
                        cidx += n_prep;
                    }
                }));
            }

            let (perm_tx, perm_rx) = mpsc::sync_channel::<(usize, usize, HostMmapBuffer)>(4);
            let rt_reg = Arc::clone(&rt);
            let reg_handle = scope.spawn(move || -> Result<(), CudaError> {
                rt_reg.bind_current_thread()?;
                while let Ok((cidx, buf)) = reg_rx.recv() {
                    expert_store.register_and_install_chunk(cidx, buf)?;
                }
                Ok(())
            });
            let n_perm = if down_colmajor_geom.is_some() {
                std::thread::available_parallelism()
                    .map(|n| n.get().saturating_sub(2))
                    .unwrap_or(4)
                    .clamp(2, 6)
                    .min(initial_chunks)
            } else {
                1
            };
            let perm_rx_shared = Arc::new(Mutex::new(perm_rx));
            let mut perm_handles = Vec::with_capacity(n_perm);
            for _ in 0..n_perm {
                let rx_c = Arc::clone(&perm_rx_shared);
                let tx_c = reg_tx.clone();
                perm_handles.push(scope.spawn(move || {
                    loop {
                        let item = {
                            let guard = rx_c.lock().unwrap_or_else(|e| e.into_inner());
                            guard.recv()
                        };
                        let Ok((cidx, payload_bytes, mut buf)) = item else {
                            break;
                        };
                        if let Some(geom) = down_colmajor_geom
                            && expert_blob_bytes > geom.up_bytes
                            && payload_bytes <= buf.len()
                        {
                            let count = payload_bytes / expert_blob_bytes;
                            let slice = &mut buf.as_mut_slice()[..payload_bytes];
                            permute_expert_chunk_down_colmajor(
                                slice,
                                expert_blob_bytes,
                                count,
                                geom,
                            );
                        }
                        if tx_c.send((cidx, buf)).is_err() {
                            break;
                        }
                    }
                }));
            }
            drop(reg_tx);

            let io_res = (|| -> Result<(), ModelError> {
                for cidx in 0..initial_chunks {
                    if cidx > 0
                        && cidx.is_multiple_of(8)
                        && let Some(reason) = load_ctrl.load_pressure_stop(
                            &read_mem_snapshot(),
                            baseline_swap_free,
                            load_reserve,
                        )
                    {
                        stop_load.store(true, Ordering::Release);
                        log_warn(
                            "ram",
                            &format!(
                                "stopped basalt host expert load early: reason={reason} loaded_chunks={cidx}/{initial_chunks}"
                            ),
                        );
                        break;
                    }
                    let (disk_off, payload_bytes) = chunk_spec(cidx)?;
                    let (got_idx, mut buf) = prep_rxs[cidx % n_prep]
                        .recv()
                        .map_err(|_| {
                            ModelError::InvalidConfig("chunk prep worker exited early".into())
                        })?
                        .map_err(ModelError::InvalidConfig)?;
                    if got_idx != cidx {
                        return Err(ModelError::InvalidConfig(format!(
                            "chunk prep out of order: got {got_idx} expected {cidx}"
                        )));
                    }
                    if payload_bytes > 0 {
                        let got = ring
                            .read_into_mmap(&exp_file, disk_off, &mut buf, 0, payload_bytes)
                            .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
                        if got != payload_bytes {
                            return Err(ModelError::InvalidConfig(format!(
                                "short chunk read on chunk {cidx}: got {got} expected {payload_bytes}"
                            )));
                        }
                        experts_disk_bytes =
                            experts_disk_bytes.saturating_add(payload_bytes as u64);
                    }
                    perm_tx.send((cidx, payload_bytes, buf)).map_err(|_| {
                        ModelError::InvalidConfig("expert permute worker terminated".into())
                    })?;
                }
                Ok(())
            })();

            stop_load.store(true, Ordering::Release);
            drop(prep_rxs);
            drop(perm_tx);
            for h in prep_handles {
                let _ = h.join();
            }
            for h in perm_handles {
                let _ = h.join();
            }
            let reg_res = reg_handle.join().map_err(|_| {
                ModelError::InvalidConfig("cuda host registration thread panicked".into())
            })?;
            reg_res?;
            io_res?;
            Ok::<(), ModelError>(())
        })?;
    } else {
        for cidx in 0..initial_chunks {
            let (_, payload_bytes) = chunk_spec(cidx)?;
            experts_disk_bytes = experts_disk_bytes.saturating_add(payload_bytes as u64);
        }
        let target_bytes = initial_chunks * MISTRAL5_HOST_CHUNK_BYTES;
        expert_store.regrow_chunks(target_bytes, |chunk_idx, slice| {
            read_chunk_fallback(chunk_idx, slice)?;
            Ok(())
        })?;
    }
    Ok(experts_disk_bytes)
}

#[derive(Debug, Clone, Copy)]
pub struct DirectExpertSpan {
    pub chunk_idx: usize,
    pub file_offset: u64,
    pub payload_bytes: usize,
}

pub fn load_host_vmm_direct_spans(
    rt: impl CudaRuntimeRef,
    file_path: &Path,
    expert_store: &HostVmmExpertStore,
    spans: &[DirectExpertSpan],
    ram_budget: &RamBudgetController,
    reserve_bytes: u64,
) -> Result<u64, ModelError> {
    if spans.is_empty() {
        return Ok(0);
    }
    let rt = rt.into_runtime_arc();
    let chunk_bytes = expert_store.chunk_bytes();
    let file_len = fs::metadata(file_path)
        .map_err(|e| ModelError::InvalidConfig(e.to_string()))?
        .len();
    let direct_file = DirectFile::open_readonly(file_path).ok();
    let buffered_file = File::open(file_path)?;
    let mut ring = direct_file
        .as_ref()
        .and_then(|_| DirectUringReader::new(32, 64 << 10).ok());

    let start_snap = read_mem_snapshot();
    let baseline_swap_free = start_snap.swap_free_bytes;
    let mut total_bytes = 0u64;
    let mut loaded_total = 0usize;
    let wave_size = 64usize;

    for wave_raw in spans.chunks(wave_size) {
        if let Some(reason) =
            ram_budget.load_pressure_stop(&read_mem_snapshot(), baseline_swap_free, reserve_bytes)
        {
            log_warn(
                "ram",
                &format!(
                    "stopped host expert load early: reason={reason} loaded_chunks={loaded_total}/{}",
                    spans.len()
                ),
            );
            break;
        }
        let mut wave: Vec<DirectExpertSpan> = wave_raw.to_vec();
        wave.sort_unstable_by_key(|s| s.file_offset);
        let wave_len = wave.len();
        let stop_wave = AtomicBool::new(false);
        let n_prep = std::thread::available_parallelism()
            .map(|n| n.get().saturating_sub(2))
            .unwrap_or(4)
            .clamp(1, 6)
            .min(wave_len);
        let mut prep_txs = Vec::with_capacity(n_prep);
        let mut prep_rxs = Vec::with_capacity(n_prep);
        for _ in 0..n_prep {
            let (tx, rx) = mpsc::sync_channel::<Result<(usize, HostMmapBuffer), String>>(1);
            prep_txs.push(tx);
            prep_rxs.push(rx);
        }
        let (reg_tx, reg_rx) = mpsc::sync_channel::<(usize, HostMmapBuffer)>(4);

        let wave_stopped = thread::scope(|scope| -> Result<bool, ModelError> {
            let mut prep_handles = Vec::with_capacity(n_prep);
            let remaining_after_wave = spans.len().saturating_sub(loaded_total);
            for (w, tx) in prep_txs.into_iter().enumerate() {
                let stop_ref = &stop_wave;
                prep_handles.push(scope.spawn(move || {
                    let mut idx = w;
                    while idx < wave_len {
                        if stop_ref.load(Ordering::Acquire) {
                            break;
                        }
                        let rem = remaining_after_wave
                            .saturating_sub(idx)
                            .saturating_mul(chunk_bytes);
                        let res = HostMmapBuffer::alloc(chunk_bytes, rem)
                            .map(|mut buf| {
                                buf.prefault_write();
                                (idx, buf)
                            })
                            .map_err(|e| e.to_string());
                        let is_err = res.is_err();
                        if tx.send(res).is_err() || is_err {
                            break;
                        }
                        idx += n_prep;
                    }
                }));
            }

            let rt_reg = Arc::clone(&rt);
            let reg_handle = scope.spawn(move || -> Result<(), CudaError> {
                rt_reg.bind_current_thread()?;
                while let Ok((cidx, buf)) = reg_rx.recv() {
                    expert_store.register_and_install_chunk(cidx, buf)?;
                }
                Ok(())
            });

            let mut stopped_mid_wave = false;
            let io_res = (|| -> Result<(), ModelError> {
                for (wi, span) in wave.iter().enumerate() {
                    if wi > 0
                        && wi.is_multiple_of(8)
                        && let Some(reason) = ram_budget.load_pressure_stop(
                            &read_mem_snapshot(),
                            baseline_swap_free,
                            reserve_bytes,
                        )
                    {
                        stop_wave.store(true, Ordering::Release);
                        stopped_mid_wave = true;
                        log_warn(
                            "ram",
                            &format!(
                                "stopped host expert load early: reason={reason} loaded_chunks={loaded_total}/{}",
                                spans.len()
                            ),
                        );
                        break;
                    }
                    let (got_idx, mut buf) = prep_rxs[wi % n_prep]
                        .recv()
                        .map_err(|_| {
                            ModelError::InvalidConfig("span prep worker exited early".into())
                        })?
                        .map_err(ModelError::InvalidConfig)?;
                    if got_idx != wi {
                        return Err(ModelError::InvalidConfig(format!(
                            "span prep out of order: got {got_idx} expected {wi}"
                        )));
                    }
                    let payload = span.payload_bytes;
                    if payload > buf.len() {
                        return Err(ModelError::InvalidConfig(format!(
                            "expert payload {payload} exceeds chunk {}",
                            buf.len()
                        )));
                    }
                    let aligned_len = align_up(payload, DIRECT_IO_ALIGN);
                    let can_direct = direct_file.is_some()
                        && ring.is_some()
                        && span.file_offset.is_multiple_of(DIRECT_IO_ALIGN as u64)
                        && aligned_len <= buf.len()
                        && span.file_offset.saturating_add(aligned_len as u64) <= file_len;
                    if can_direct {
                        let df = direct_file.as_ref().expect("checked");
                        let r = ring.as_mut().expect("checked");
                        let got = r
                            .read_into_mmap(df, span.file_offset, &mut buf, 0, aligned_len)
                            .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
                        if got < payload {
                            return Err(ModelError::InvalidConfig(format!(
                                "short direct span read: got {got} < {payload}"
                            )));
                        }
                    } else {
                        buffered_file
                            .read_exact_at(&mut buf.as_mut_slice()[..payload], span.file_offset)?;
                    }
                    if payload < buf.len() {
                        buf.as_mut_slice()[payload..].fill(0);
                    }
                    total_bytes = total_bytes.saturating_add(payload as u64);
                    loaded_total += 1;
                    reg_tx.send((span.chunk_idx, buf)).map_err(|_| {
                        ModelError::InvalidConfig("cuda host registration thread terminated".into())
                    })?;
                }
                Ok(())
            })();

            stop_wave.store(true, Ordering::Release);
            drop(prep_rxs);
            drop(reg_tx);
            for h in prep_handles {
                let _ = h.join();
            }
            let reg_res = reg_handle.join().map_err(|_| {
                ModelError::InvalidConfig("cuda host registration thread panicked".into())
            })?;
            reg_res?;
            io_res?;
            Ok(stopped_mid_wave)
        })?;

        if wave_stopped {
            break;
        }
    }

    Ok(total_bytes)
}

pub struct HostTokenEmbd {
    backing: PinnedHostMmap,
    row_bytes: usize,
    vocab_size: usize,
}

impl HostTokenEmbd {
    pub fn load_from_basalt(
        rt: impl CudaRuntimeRef,
        basalt: &BasaltFile,
        meta: &BasaltTensorMeta,
        vocab_size: usize,
        hidden_size: usize,
        remaining_needed_bytes: usize,
    ) -> Result<Self, ModelError> {
        if meta.dtype != DType::Bf16 {
            return Err(ModelError::InvalidConfig(format!(
                "expected BF16 token_embd, got {:?}",
                meta.dtype
            )));
        }
        let loc = basalt.tensor_disk_location("token_embd")?;
        Self::load_from_file_span(
            rt,
            &loc.part_path,
            loc.file_offset,
            vocab_size,
            hidden_size * 2,
            remaining_needed_bytes,
        )
    }

    pub fn load_from_file_span(
        rt: impl CudaRuntimeRef,
        path: &Path,
        file_offset: u64,
        vocab_size: usize,
        row_bytes: usize,
        remaining_needed_bytes: usize,
    ) -> Result<Self, ModelError> {
        let rt = rt.into_runtime_arc();
        let total_bytes = vocab_size * row_bytes;
        let mut backing =
            HostMmapBuffer::alloc(total_bytes.max(DIRECT_IO_ALIGN), remaining_needed_bytes)
                .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
        let file = DirectFile::open_readonly(path)
            .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
        if total_bytes >= (8 << 20) {
            let n_threads = std::thread::available_parallelism()
                .map(|n| n.get().saturating_sub(1))
                .unwrap_or(4)
                .clamp(1, 6);
            backing.prefault_write_parallel(n_threads);
        }
        let staging_cap = if file_offset.is_multiple_of(DIRECT_IO_ALIGN as u64) {
            64 << 10
        } else {
            4 << 20
        };
        let mut ring = DirectUringReader::new(32, staging_cap)
            .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
        let got = ring
            .read_into_mmap(&file, file_offset, &mut backing, 0, total_bytes)
            .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
        if got != total_bytes {
            return Err(ModelError::InvalidConfig(
                "short read loading token_embd".into(),
            ));
        }
        let backing = PinnedHostMmap::register_existing_mapped(rt, backing)?;
        Ok(Self {
            backing,
            row_bytes,
            vocab_size,
        })
    }

    pub fn dev_ptr(&self) -> Option<CuDevicePtr> {
        self.backing.dev_ptr()
    }

    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn host_bytes(&self) -> usize {
        self.backing.len()
    }

    pub fn as_bytes(&self) -> &[u8] {
        self.backing.as_bytes()
    }

    pub fn gather_rows_into(&self, tokens: &[u32], dst: &mut [u8]) {
        let bytes = self.backing.as_bytes();
        for (i, &tok) in tokens.iter().enumerate() {
            let out = &mut dst[i * self.row_bytes..(i + 1) * self.row_bytes];
            let t = tok as usize;
            if t < self.vocab_size {
                let start = t * self.row_bytes;
                out.copy_from_slice(&bytes[start..start + self.row_bytes]);
            } else {
                out.fill(0);
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct VramShortLease {
    pub start_hi: usize,
    pub base_ptr: CuDevicePtr,
    pub block_count: usize,
    pub shrunk_experts: bool,
}

pub trait VramQuotaReclaimable {
    fn enforce_vram_quota(&mut self, target_free_bytes: usize) -> Result<usize, ModelError>;
}

pub fn init_vram_arena(
    rt: impl CudaRuntimeRef,
    max_vram_arena_bytes: Option<usize>,
    total_cold_bytes: usize,
) -> Result<(CoarseVmmPool, TwoSidedSuperblockArena), ModelError> {
    let rt = rt.into_runtime_arc();
    let (free_vram, _) = rt.free_vram()?;
    let desired_arena_bytes = if let Some(b) = max_vram_arena_bytes {
        (b / COARSE_VRAM_SLAB_BYTES).max(1) * COARSE_VRAM_SLAB_BYTES
    } else if total_cold_bytes < (64 << 20) {
        COARSE_VRAM_SLAB_BYTES
    } else {
        let headroom = if free_vram > (4 << 30) {
            1536 << 20
        } else {
            256 << 20
        };
        let usable = free_vram.saturating_sub(headroom);
        (usable / COARSE_VRAM_SLAB_BYTES).max(1) * COARSE_VRAM_SLAB_BYTES
    };
    let mut vram_vmm = CoarseVmmPool::new_vram(&rt, desired_arena_bytes, COARSE_VRAM_SLAB_BYTES)?;
    for idx in 0..vram_vmm.slab_count() {
        vram_vmm.map_slab(idx)?;
    }
    let arena = TwoSidedSuperblockArena::new(
        vram_vmm.base_ptr(),
        vram_vmm.mapped_bytes(),
        SUPERBLOCK_BYTES,
    );
    Ok((vram_vmm, arena))
}

pub fn init_brokered_vram_arena(
    broker: &VramBroker,
    owner_id: ArenaOwnerId,
    max_vram_arena_bytes: Option<usize>,
    total_cold_bytes: usize,
) -> Result<(BrokeredVmmArena, TwoSidedSuperblockArena), ModelError> {
    let slab_bytes = broker.slab_bytes().max(SUPERBLOCK_BYTES);
    let snap = broker.snapshot();
    let avail_slabs = broker
        .max_slabs()
        .saturating_sub(snap.total_leased_slabs() + snap.transient_slabs)
        .max(1);
    let free_driver_bytes = broker
        .runtime()
        .free_vram()
        .map(|(free, _)| free)
        .unwrap_or(0);
    let pooled_bytes = snap.free_physical_slabs.saturating_mul(slab_bytes);
    let usable_live_bytes = free_driver_bytes
        .saturating_sub(snap.headroom_bytes)
        .saturating_add(pooled_bytes);
    let live_slabs = (usable_live_bytes / slab_bytes).max(1).min(avail_slabs);
    let desired_arena_bytes = if let Some(b) = max_vram_arena_bytes {
        (b / slab_bytes).max(1).min(live_slabs) * slab_bytes
    } else if total_cold_bytes < (64 << 20) {
        slab_bytes
    } else {
        live_slabs * slab_bytes
    };
    let mut vmm = broker.create_arena(owner_id, desired_arena_bytes)?;
    let mut mapped_slabs = 0usize;
    for idx in 0..vmm.slab_count() {
        match vmm.map_slab(idx) {
            Ok(_) => mapped_slabs += 1,
            Err(CudaError::OutOfArena) if mapped_slabs >= 1 => break,
            Err(e) => return Err(ModelError::Cuda(e)),
        }
    }
    let arena = TwoSidedSuperblockArena::new(vmm.base_ptr(), vmm.mapped_bytes(), SUPERBLOCK_BYTES);
    Ok((vmm, arena))
}

pub fn lend_free_sbs_to_experts(
    arena: &mut TwoSidedSuperblockArena,
    expert_cache: &mut ExpertCacheBank,
    kv_headroom_sbs: usize,
    allow_dynamic_lending: bool,
    slot_weights: &[u32],
) -> Result<usize, ModelError> {
    if !allow_dynamic_lending {
        return Ok(0);
    }
    let free = arena.free_blocks();
    if free <= kv_headroom_sbs + 4 {
        return Ok(0);
    }
    let to_lend = free - kv_headroom_sbs;
    Ok(expert_cache.grow_striped_slots_from_arena(arena, to_lend, slot_weights)?)
}

pub fn reclaim_expert_sbs(
    arena: &mut TwoSidedSuperblockArena,
    expert_cache: &mut ExpertCacheBank,
    blocks_to_free: usize,
) -> usize {
    expert_cache.shrink_top_superblocks(arena, blocks_to_free)
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KvSlabMapOutcome {
    pub mapped_any: bool,
    pub reclaimed_experts: bool,
}

pub fn two_sided_kv_sbs_need_mapping(
    vram_vmm: &BrokeredVmmArena,
    arena: &TwoSidedSuperblockArena,
    n_sbs: usize,
) -> bool {
    if n_sbs == 0 || arena.kv_lo == 0 || vram_vmm.mapped_bytes() == vram_vmm.reserved_bytes() {
        return false;
    }
    let sbs_per_slab = (vram_vmm.slab_bytes() / arena.superblock_bytes.max(1)).max(1);
    let start_sb = arena.kv_lo.saturating_sub(n_sbs);
    let end_sb = arena.kv_lo;
    let first_slab = start_sb / sbs_per_slab;
    let last_slab = (end_sb - 1) / sbs_per_slab;
    (first_slab..=last_slab).any(|s| !vram_vmm.is_slab_mapped(s))
}

pub fn ensure_two_sided_kv_sbs_mapped(
    rt: &CudaRuntime,
    vram_vmm: &mut BrokeredVmmArena,
    arena: &mut TwoSidedSuperblockArena,
    expert_cache: &mut ExpertCacheBank,
    n_sbs: usize,
    outcome: &mut KvSlabMapOutcome,
) -> Result<(), ModelError> {
    if n_sbs == 0 || arena.kv_lo == 0 || vram_vmm.mapped_bytes() == vram_vmm.reserved_bytes() {
        return Ok(());
    }
    let slab_bytes = vram_vmm.slab_bytes();
    let sbs_per_slab = (slab_bytes / arena.superblock_bytes.max(1)).max(1);
    let start_sb = arena.kv_lo.saturating_sub(n_sbs);
    let end_sb = arena.kv_lo;
    let first_slab = start_sb / sbs_per_slab;
    let last_slab = (end_sb - 1) / sbs_per_slab;
    for slab_idx in (first_slab..=last_slab).rev() {
        if vram_vmm.is_slab_mapped(slab_idx) {
            continue;
        }
        let addr = match vram_vmm.map_slab(slab_idx) {
            Ok(addr) => addr,
            Err(CudaError::OutOfArena) => {
                let Some(donor_slab) = (0..first_slab).rev().find(|&s| vram_vmm.is_slab_mapped(s))
                else {
                    return Err(ModelError::Cuda(CudaError::OutOfArena));
                };
                rt.bind_current_thread()?;
                rt.blocking_sync_compute()?;
                rt.blocking_sync_copy()?;
                rt.blocking_sync_side()?;
                let donor_sb_lo = donor_slab * sbs_per_slab;
                if arena.expert_hi > donor_sb_lo {
                    let need_reclaim = arena.expert_hi - donor_sb_lo;
                    let freed = reclaim_expert_sbs(arena, expert_cache, need_reclaim);
                    if freed > 0 {
                        outcome.reclaimed_experts = true;
                    }
                    if arena.expert_hi > donor_sb_lo {
                        return Err(ModelError::Cuda(CudaError::OutOfArena));
                    }
                }
                let remapped = vram_vmm.remap_slab(donor_slab, slab_idx)?;
                outcome.mapped_any = true;
                remapped
            }
            Err(e) => return Err(ModelError::Cuda(e)),
        };
        outcome.mapped_any = true;
        rt.memset_async(addr, 0, slab_bytes, rt.compute_stream)?;
        rt.blocking_sync_compute()?;
    }
    Ok(())
}

pub fn borrow_arena_short_lease(
    arena: &mut TwoSidedSuperblockArena,
    expert_cache: &mut ExpertCacheBank,
    needed_sbs: usize,
    allow_shrink: bool,
    max_shrink_sbs: usize,
) -> Result<Option<VramShortLease>, ModelError> {
    if needed_sbs == 0 {
        return Ok(None);
    }
    let shrink_need = needed_sbs.saturating_sub(arena.free_blocks());
    if shrink_need > 0 && (!allow_shrink || shrink_need > max_shrink_sbs) {
        return Ok(None);
    }
    let shrunk_experts = if shrink_need > 0 {
        expert_cache.shrink_top_superblocks(arena, shrink_need) > 0
    } else {
        false
    };
    if arena.free_blocks() < needed_sbs {
        return Ok(None);
    }
    let start_hi = arena.expert_hi;
    let mut base_ptr = 0u64;
    for i in 0..needed_sbs {
        let (_, ptr) = arena.alloc_expert_block()?;
        if i == 0 {
            base_ptr = ptr;
        }
    }
    Ok(Some(VramShortLease {
        start_hi,
        base_ptr,
        block_count: needed_sbs,
        shrunk_experts,
    }))
}

pub fn release_arena_short_lease(arena: &mut TwoSidedSuperblockArena, lease: VramShortLease) {
    arena.expert_hi = lease.start_hi;
}

pub fn vram_exceeds_quota(rt: &CudaRuntime, max_used_pct: usize) -> bool {
    let Ok((free, total)) = rt.free_vram() else {
        return false;
    };
    if total == 0 {
        return false;
    }
    let used = total.saturating_sub(free) as u128;
    used.saturating_mul(100) > (total as u128).saturating_mul(max_used_pct as u128)
}

#[cfg(test)]
mod tests {
    use super::*;
    use caldera_kv::K_VICTIM_HALF_LIFE;

    #[test]
    fn short_lease_borrows_free_blocks_without_evicting_experts() {
        let mut arena =
            TwoSidedSuperblockArena::new(0x1000_0000, 32 * SUPERBLOCK_BYTES, SUPERBLOCK_BYTES);
        let weights = [10u32; 2];
        let mut cache = ExpertCacheBank::with_layer_slots(16, &[8, 8], K_VICTIM_HALF_LIFE);
        cache
            .allocate_striped_slots_from_arena(&mut arena, 2 << 20, &weights)
            .unwrap();
        let hi_before = arena.expert_hi;
        let lease = borrow_arena_short_lease(&mut arena, &mut cache, 4, true, 0)
            .unwrap()
            .unwrap();
        assert!(!lease.shrunk_experts);
        assert_eq!(lease.start_hi, hi_before);
        assert_eq!(lease.block_count, 4);
        assert_eq!(arena.expert_hi, hi_before + 4);
        release_arena_short_lease(&mut arena, lease);
        assert_eq!(arena.expert_hi, hi_before);
    }

    #[test]
    fn short_lease_respects_max_shrink_cap() {
        let mut arena =
            TwoSidedSuperblockArena::new(0x1000_0000, 12 * SUPERBLOCK_BYTES, SUPERBLOCK_BYTES);
        let weights = [10u32; 2];
        let mut cache = ExpertCacheBank::with_layer_slots(64, &[40, 40], K_VICTIM_HALF_LIFE);
        cache
            .allocate_striped_slots_from_arena(&mut arena, 2 << 20, &weights)
            .unwrap();
        assert_eq!(arena.free_blocks(), 2);
        let denied = borrow_arena_short_lease(&mut arena, &mut cache, 6, true, 2).unwrap();
        assert!(denied.is_none());
        let granted = borrow_arena_short_lease(&mut arena, &mut cache, 6, true, 4)
            .unwrap()
            .unwrap();
        assert!(granted.shrunk_experts);
        assert_eq!(granted.block_count, 6);
        release_arena_short_lease(&mut arena, granted);
    }
}
