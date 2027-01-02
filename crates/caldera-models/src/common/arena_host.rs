use crate::ModelError;
use crate::common::moe::{
    DownColmajorGeom, permute_expert_blob_down_colmajor, permute_expert_chunk_down_colmajor,
};
use crate::common::{
    COARSE_VRAM_SLAB_BYTES, MatrixWeightPtr, SUPERBLOCK_BYTES, TENSOR_ALIGN, align_up,
};
use caldera_cuda::{
    ArenaOwnerId, BrokeredVmmArena, CoarseVmmPool, CuDevicePtr, CudaError, CudaRuntime,
    CudaRuntimeRef, HostExpertDiskFallback, HostMmapBuffer, HostVmmExpertStore, OwnedCuEvent,
    PinnedHostMmap, TwoSidedSuperblockArena, VramBroker,
};
use caldera_formats::{BasaltFile, BasaltTensorMeta, ExpertsLayout};
use caldera_hal::{DType, MemSnapshot, RamBudgetController, log_warn, read_mem_snapshot};
use caldera_io::{
    DIRECT_IO_ALIGN, DirectFile, DirectReadPool, DirectUringReader, SharedUringDiskFallback,
    SpanPostCallback,
};
use caldera_kv::ExpertCacheBank;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::{self, File};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;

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
        file_id: usize,
        file_offset: u64,
        dst_vram_offset: usize,
        len: usize,
        is_vec_f32: bool,
        dtype: DType,
    }
    struct DenseWindow {
        file_id: usize,
        win_file_offset: u64,
        raw_end: u64,
        slices: Vec<DenseSlice>,
    }

    let rt = rt.into_runtime_arc();
    let mut file_ids: HashMap<PathBuf, usize> = HashMap::new();
    let mut part_files: Vec<DirectFile> = Vec::new();
    let mut raw_items = Vec::with_capacity(planner.items.len());
    let mut total_disk = 0usize;
    for item in &planner.items {
        let loc = basalt.tensor_disk_location(&item.name)?;
        let len = usize::try_from(loc.byte_len)
            .map_err(|_| ModelError::InvalidConfig("tensor size overflow".into()))?;
        if len == 0 {
            continue;
        }
        let file_id = if let Some(&id) = file_ids.get(&loc.part_path) {
            id
        } else {
            let df = DirectFile::open_readonly(&loc.part_path)
                .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
            let id = part_files.len();
            part_files.push(df);
            file_ids.insert(loc.part_path.clone(), id);
            id
        };
        total_disk = total_disk.saturating_add(len);
        raw_items.push((
            file_id,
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
    for (file_id, file_offset, dst_off, len, is_vec_f32, dtype) in raw_items {
        if is_vec_f32 && dtype != DType::F32 {
            slices.push(DenseSlice {
                file_id,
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
                    file_id,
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
    slices.sort_by_key(|s| (s.file_id, s.file_offset));

    const MAX_COALESCE_GAP: u64 = 64 * 1024;
    let mut windows: Vec<DenseWindow> = Vec::new();
    for s in slices {
        let s_end = s.file_offset + s.len as u64;
        let can_merge = if let Some(w) = windows.last() {
            if w.file_id == s.file_id && s.file_offset >= w.win_file_offset {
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
                file_id: s.file_id,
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
            let file = &part_files[win.file_id];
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

pub struct BasaltDiskFallback {
    shared: Arc<SharedUringDiskFallback>,
    exp_part_path: PathBuf,
    exp_sec_offset: u64,
    layout: ExpertsLayout,
    experts_per_chunk: usize,
    chunks_per_layer: usize,
    post_permute: Option<SpanPostCallback>,
}

impl BasaltDiskFallback {
    pub fn new(
        shared: Arc<SharedUringDiskFallback>,
        exp_part_path: PathBuf,
        exp_sec_offset: u64,
        layout: ExpertsLayout,
        experts_per_chunk: usize,
        chunks_per_layer: usize,
        down_colmajor_geom: Option<DownColmajorGeom>,
    ) -> Self {
        let post_permute = down_colmajor_geom.map(|geom| {
            Arc::new(move |buf: &mut [u8]| {
                permute_expert_blob_down_colmajor(buf, geom);
            }) as SpanPostCallback
        });
        Self {
            shared,
            exp_part_path,
            exp_sec_offset,
            layout,
            experts_per_chunk,
            chunks_per_layer,
            post_permute,
        }
    }

    pub fn from_basalt(
        shared: Arc<SharedUringDiskFallback>,
        basalt: &BasaltFile,
        experts_per_chunk: usize,
        chunks_per_layer: usize,
        down_colmajor_geom: Option<DownColmajorGeom>,
    ) -> Result<Self, ModelError> {
        let exp_sec = basalt
            .section("experts")
            .ok_or_else(|| ModelError::InvalidConfig("basalt missing experts section".into()))?;
        let exp_part_path = basalt
            .part_path(exp_sec.part)
            .ok_or_else(|| ModelError::InvalidConfig("missing experts part".into()))?
            .to_path_buf();
        let layout = basalt
            .experts_layout
            .clone()
            .ok_or_else(|| ModelError::InvalidConfig("basalt missing experts.layout".into()))?;
        Ok(Self::new(
            shared,
            exp_part_path,
            exp_sec.offset,
            layout,
            experts_per_chunk,
            chunks_per_layer,
            down_colmajor_geom,
        ))
    }

    pub fn read_chunk(&self, chunk_idx: usize, dst: &mut [u8]) -> Result<usize, CudaError> {
        let layer = chunk_idx / self.chunks_per_layer;
        let chunk_in_layer = chunk_idx % self.chunks_per_layer;
        let entry = self
            .layout
            .entry(layer)
            .ok_or_else(|| CudaError::InvalidArg(format!("invalid chunk layer {layer}")))?;
        let e_start = chunk_in_layer * self.experts_per_chunk;
        let e_end = (e_start + self.experts_per_chunk).min(self.layout.n_expert);
        let count = e_end.saturating_sub(e_start);
        let blob_bytes = entry.blob_bytes as usize;
        let total_bytes = count * blob_bytes;
        if dst.len() < total_bytes {
            return Err(CudaError::InvalidArg(
                "chunk dst buffer smaller than chunk payload".into(),
            ));
        }
        if total_bytes == 0 {
            return Ok(0);
        }
        let base_off = self.exp_sec_offset + entry.offset + (e_start as u64) * entry.blob_bytes;
        let mut spans: Vec<(u64, &mut [u8])> = dst[..total_bytes]
            .chunks_exact_mut(blob_bytes)
            .enumerate()
            .map(|(i, slice)| (base_off + (i as u64) * entry.blob_bytes, slice))
            .collect();
        let got = self.shared.read_spans_into_slices_with_post(
            &self.exp_part_path,
            &mut spans,
            self.post_permute.clone(),
        )?;
        if got < total_bytes {
            return Err(CudaError::InvalidArg(format!(
                "short shared chunk read: got {got} < {total_bytes}"
            )));
        }
        Ok(total_bytes)
    }
}

impl HostExpertDiskFallback for BasaltDiskFallback {
    fn read_expert(
        &self,
        layer: usize,
        expert_id: usize,
        dst: &mut [u8],
    ) -> Result<usize, CudaError> {
        let entry = self
            .layout
            .entry(layer)
            .ok_or_else(|| CudaError::InvalidArg(format!("invalid expert layer {layer}")))?;
        if expert_id >= self.layout.n_expert {
            return Err(CudaError::InvalidArg(format!(
                "invalid expert_id {expert_id}"
            )));
        }
        let blob_bytes = entry.blob_bytes as usize;
        if dst.len() < blob_bytes {
            return Err(CudaError::InvalidArg(
                "dst buffer smaller than expert blob".into(),
            ));
        }
        let off = self.exp_sec_offset + entry.offset + (expert_id as u64) * entry.blob_bytes;
        let mut spans = [(off, &mut dst[..blob_bytes])];
        let got = self.shared.read_spans_into_slices_with_post(
            &self.exp_part_path,
            &mut spans,
            self.post_permute.clone(),
        )?;
        if got < blob_bytes {
            return Err(CudaError::InvalidArg(format!(
                "short shared expert read: got {got} < {blob_bytes}"
            )));
        }
        Ok(blob_bytes)
    }

    fn read_experts_batch(
        &self,
        layer: usize,
        reqs: &mut [(usize, &mut [u8])],
    ) -> Result<usize, CudaError> {
        if reqs.is_empty() {
            return Ok(0);
        }
        let entry = self
            .layout
            .entry(layer)
            .ok_or_else(|| CudaError::InvalidArg(format!("invalid expert layer {layer}")))?;
        let blob_bytes = entry.blob_bytes as usize;
        let expected = reqs
            .len()
            .checked_mul(blob_bytes)
            .ok_or_else(|| CudaError::InvalidArg("expert batch byte count overflow".into()))?;
        let mut spans: Vec<(u64, &mut [u8])> = Vec::with_capacity(reqs.len());
        for (expert_id, dst) in reqs.iter_mut() {
            if *expert_id >= self.layout.n_expert {
                return Err(CudaError::InvalidArg(format!(
                    "invalid expert_id {expert_id}"
                )));
            }
            if dst.len() < blob_bytes {
                return Err(CudaError::InvalidArg(
                    "dst buffer smaller than expert blob".into(),
                ));
            }
            let off = self.exp_sec_offset + entry.offset + (*expert_id as u64) * entry.blob_bytes;
            spans.push((off, &mut dst[..blob_bytes]));
        }
        let got = self.shared.read_spans_into_slices_with_post(
            &self.exp_part_path,
            &mut spans,
            self.post_permute.clone(),
        )?;
        if got < expected {
            return Err(CudaError::InvalidArg(format!(
                "short shared expert batch read: got {got} < {expected}"
            )));
        }
        Ok(expected)
    }

    fn read_experts_multi_layer(
        &self,
        reqs: &mut [(usize, usize, &mut [u8])],
    ) -> Result<usize, CudaError> {
        if reqs.is_empty() {
            return Ok(0);
        }
        let mut spans: Vec<(u64, &mut [u8])> = Vec::with_capacity(reqs.len());
        let mut expected = 0usize;
        for (layer, expert_id, dst) in reqs.iter_mut() {
            let entry = self
                .layout
                .entry(*layer)
                .ok_or_else(|| CudaError::InvalidArg(format!("invalid expert layer {layer}")))?;
            if *expert_id >= self.layout.n_expert {
                return Err(CudaError::InvalidArg(format!(
                    "invalid expert_id {expert_id}"
                )));
            }
            let blob_bytes = entry.blob_bytes as usize;
            if dst.len() < blob_bytes {
                return Err(CudaError::InvalidArg(
                    "dst buffer smaller than expert blob".into(),
                ));
            }
            let off = self.exp_sec_offset + entry.offset + (*expert_id as u64) * entry.blob_bytes;
            spans.push((off, &mut dst[..blob_bytes]));
            expected = expected.saturating_add(blob_bytes);
        }
        let got = self.shared.read_spans_into_slices_with_post(
            &self.exp_part_path,
            &mut spans,
            self.post_permute.clone(),
        )?;
        if got < expected {
            return Err(CudaError::InvalidArg(format!(
                "short shared multi-layer expert read: got {got} < {expected}"
            )));
        }
        Ok(expected)
    }
}

pub fn load_host_vmm_experts_from_basalt(
    rt: impl CudaRuntimeRef,
    basalt: &BasaltFile,
    expert_store: &HostVmmExpertStore,
    disk_fallback: &BasaltDiskFallback,
    initial_chunks: usize,
    down_colmajor_geom: Option<DownColmajorGeom>,
) -> Result<u64, ModelError> {
    load_host_vmm_experts_from_basalt_with_fallback(
        rt,
        basalt,
        expert_store,
        initial_chunks,
        0,
        None,
        down_colmajor_geom,
        |chunk_idx, slice| disk_fallback.read_chunk(chunk_idx, slice),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn load_host_vmm_experts_from_basalt_with_fallback<F>(
    rt: impl CudaRuntimeRef,
    basalt: &BasaltFile,
    expert_store: &HostVmmExpertStore,
    initial_chunks: usize,
    min_reserve_bytes: u64,
    skip_layer: Option<usize>,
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
    let target_chunks: Vec<usize> = (0..expert_store.total_chunks())
        .filter(|&cidx| skip_layer.is_none_or(|skip| cidx / chunks_per_layer != skip))
        .take(initial_chunks)
        .collect();
    if target_chunks.is_empty() {
        return Ok(0);
    }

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
    let load_reserve = load_ctrl
        .load_reserve_bytes(&start_snap)
        .max(min_reserve_bytes);
    let stop_load = AtomicBool::new(false);
    let mut all_aligned = true;
    for &cidx in &target_chunks {
        let (disk_off, payload_bytes) = chunk_spec(cidx)?;
        let aligned_need = payload_bytes.div_ceil(DIRECT_IO_ALIGN) * DIRECT_IO_ALIGN;
        if !disk_off.is_multiple_of(DIRECT_IO_ALIGN as u64)
            || aligned_need > expert_store.chunk_alloc_bytes(cidx)
        {
            all_aligned = false;
        }
    }

    if all_aligned {
        let exp_file = DirectFile::open_readonly(exp_part_path)
            .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
        let mut ring = DirectUringReader::new(32, 64 << 10)
            .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
        let (reg_tx, reg_rx) = mpsc::sync_channel::<(usize, HostMmapBuffer)>(4);
        let total_target = target_chunks.len();
        let n_prep = std::thread::available_parallelism()
            .map(|n| n.get().saturating_sub(2))
            .unwrap_or(4)
            .clamp(1, 6)
            .min(total_target);
        let mut prep_txs = Vec::with_capacity(n_prep);
        let mut prep_rxs = Vec::with_capacity(n_prep);
        for _ in 0..n_prep {
            let (tx, rx) = mpsc::sync_channel::<Result<(usize, HostMmapBuffer), String>>(1);
            prep_txs.push(tx);
            prep_rxs.push(rx);
        }
        let mut suffix_bytes = vec![0usize; total_target + 1];
        for i in (0..total_target).rev() {
            suffix_bytes[i] = suffix_bytes[i + 1]
                .saturating_add(expert_store.chunk_alloc_bytes(target_chunks[i]));
        }

        thread::scope(|scope| {
            let mut prep_handles = Vec::with_capacity(n_prep);
            let target_ref = &target_chunks;
            let suffix_ref = &suffix_bytes;
            for (w, tx) in prep_txs.into_iter().enumerate() {
                let stop_ref = &stop_load;
                prep_handles.push(scope.spawn(move || {
                    let mut pos = w;
                    while pos < total_target {
                        if stop_ref.load(Ordering::Acquire) {
                            break;
                        }
                        let cidx = target_ref[pos];
                        let alloc_bytes = expert_store.chunk_alloc_bytes(cidx);
                        let remaining_bytes = suffix_ref[pos];
                        let res = HostMmapBuffer::alloc(alloc_bytes, remaining_bytes)
                            .map(|mut buf| {
                                buf.prefault_write();
                                (pos, buf)
                            })
                            .map_err(|e| e.to_string());
                        let is_err = res.is_err();
                        if tx.send(res).is_err() || is_err {
                            break;
                        }
                        pos += n_prep;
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
                    .min(total_target)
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
                for (pos, &cidx) in target_chunks.iter().enumerate() {
                    if pos > 0
                        && pos.is_multiple_of(8)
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
                                "stopped basalt host expert load early: reason={reason} loaded_chunks={pos}/{total_target}"
                            ),
                        );
                        break;
                    }
                    let (disk_off, payload_bytes) = chunk_spec(cidx)?;
                    let (got_pos, mut buf) = prep_rxs[pos % n_prep]
                        .recv()
                        .map_err(|_| {
                            ModelError::InvalidConfig("chunk prep worker exited early".into())
                        })?
                        .map_err(ModelError::InvalidConfig)?;
                    if got_pos != pos {
                        return Err(ModelError::InvalidConfig(format!(
                            "chunk prep out of order: got {got_pos} expected {pos}"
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
        let mut rem_bytes: usize = target_chunks
            .iter()
            .map(|&cidx| expert_store.chunk_alloc_bytes(cidx))
            .sum();
        for (pos, &cidx) in target_chunks.iter().enumerate() {
            if pos > 0
                && pos.is_multiple_of(8)
                && let Some(reason) = load_ctrl.load_pressure_stop(
                    &read_mem_snapshot(),
                    baseline_swap_free,
                    load_reserve,
                )
            {
                log_warn(
                    "ram",
                    &format!(
                        "stopped basalt host expert load early: reason={reason} loaded_chunks={pos}/{}",
                        target_chunks.len()
                    ),
                );
                break;
            }
            let alloc_bytes = expert_store.chunk_alloc_bytes(cidx);
            let (_, payload_bytes) = chunk_spec(cidx)?;
            let mut buf = HostMmapBuffer::alloc(alloc_bytes, rem_bytes)
                .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
            if alloc_bytes >= (8 << 20) {
                buf.prefault_write_parallel(4);
            }
            read_chunk_fallback(cidx, buf.as_mut_slice())?;
            expert_store.register_and_install_chunk(cidx, buf)?;
            experts_disk_bytes = experts_disk_bytes.saturating_add(payload_bytes as u64);
            rem_bytes = rem_bytes.saturating_sub(alloc_bytes);
        }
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
            let wave_ref = &wave;
            for (w, tx) in prep_txs.into_iter().enumerate() {
                let stop_ref = &stop_wave;
                prep_handles.push(scope.spawn(move || {
                    let mut idx = w;
                    while idx < wave_len {
                        if stop_ref.load(Ordering::Acquire) {
                            break;
                        }
                        let alloc_bytes = expert_store.chunk_alloc_bytes(wave_ref[idx].chunk_idx);
                        let rem = remaining_after_wave
                            .saturating_sub(idx)
                            .saturating_mul(chunk_bytes);
                        let res = HostMmapBuffer::alloc(alloc_bytes, rem)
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostLoadTightness {
    pub vision_on_demand: bool,
    pub embd_demand_lru: bool,
}

pub fn decide_host_load_tightness_with_snap(
    snap: &MemSnapshot,
    max_ram_bytes: Option<u64>,
    already_allocated_bytes: u64,
    remaining_cold_bytes: u64,
    embd_bytes: u64,
    vision_host_est: u64,
) -> HostLoadTightness {
    let budget = RamBudgetController::new(max_ram_bytes);
    let base_load_reserve = budget
        .load_reserve_bytes(snap)
        .max(budget.soft_free_bytes.saturating_add(512 << 20));
    let need_with_vision = remaining_cold_bytes
        .saturating_add(embd_bytes)
        .saturating_add(vision_host_est)
        .saturating_add(base_load_reserve);
    let cap_need_with_vision = already_allocated_bytes
        .saturating_add(remaining_cold_bytes)
        .saturating_add(embd_bytes)
        .saturating_add(vision_host_est);
    let vision_on_demand = vision_host_est >= (256 << 20)
        && ((snap.mem_total_bytes > 0 && snap.effective_available_bytes() < need_with_vision)
            || max_ram_bytes.is_some_and(|cap| cap < cap_need_with_vision));
    let vision_eager_est = if vision_on_demand { 0 } else { vision_host_est };
    let need_with_pinned_embd = remaining_cold_bytes
        .saturating_add(embd_bytes)
        .saturating_add(vision_eager_est)
        .saturating_add(base_load_reserve);
    let cap_need_with_pinned_embd = already_allocated_bytes
        .saturating_add(remaining_cold_bytes)
        .saturating_add(embd_bytes)
        .saturating_add(vision_eager_est);
    let embd_demand_lru = embd_bytes >= (256 << 20)
        && ((snap.mem_total_bytes > 0 && snap.effective_available_bytes() < need_with_pinned_embd)
            || max_ram_bytes.is_some_and(|cap| cap < cap_need_with_pinned_embd));
    HostLoadTightness {
        vision_on_demand,
        embd_demand_lru,
    }
}

pub fn decide_host_load_tightness(
    max_ram_bytes: Option<u64>,
    already_allocated_bytes: u64,
    remaining_cold_bytes: u64,
    embd_bytes: u64,
    vision_host_est: u64,
) -> HostLoadTightness {
    let snap = read_mem_snapshot();
    decide_host_load_tightness_with_snap(
        &snap,
        max_ram_bytes,
        already_allocated_bytes,
        remaining_cold_bytes,
        embd_bytes,
        vision_host_est,
    )
}

pub const DEFAULT_DEMAND_EMBD_CACHE_ROWS: usize = 4096;

const DEMAND_EMBD_COALESCE_GAP_BYTES: u64 = 64 << 10;
const DEMAND_EMBD_MAX_EXTENT_BYTES: u64 = 1 << 20;
const DEMAND_EMBD_MIN_SCRATCH_BYTES: usize = 1 << 20;

#[derive(Clone, Copy)]
struct CoalescedEmbdExtent {
    file_offset: u64,
    byte_len: usize,
    buf_stride: usize,
}

struct DemandEmbdLru {
    path: PathBuf,
    file_offset: u64,
    file_len: u64,
    row_bytes: usize,
    vocab_size: usize,
    cap_rows: usize,
    storage: Vec<u8>,
    token_to_slot: HashMap<u32, usize>,
    slot_to_token: Vec<u32>,
    ref_bits: Vec<bool>,
    clock_hand: usize,
    direct_pool: Arc<DirectReadPool>,
    scratch: Option<HostMmapBuffer>,
}

impl DemandEmbdLru {
    fn open(
        path: &Path,
        file_offset: u64,
        vocab_size: usize,
        row_bytes: usize,
        cache_rows: usize,
    ) -> Result<Self, ModelError> {
        let workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(2, 8);
        let direct_pool = DirectReadPool::with_workers_arc(workers)
            .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
        Self::open_with_pool(
            path,
            file_offset,
            vocab_size,
            row_bytes,
            cache_rows,
            direct_pool,
        )
    }

    fn open_with_pool(
        path: &Path,
        file_offset: u64,
        vocab_size: usize,
        row_bytes: usize,
        cache_rows: usize,
        direct_pool: Arc<DirectReadPool>,
    ) -> Result<Self, ModelError> {
        if row_bytes == 0 {
            return Err(ModelError::InvalidConfig(
                "token_embd row_bytes must be non-zero".into(),
            ));
        }
        let total_bytes = (vocab_size as u64)
            .checked_mul(row_bytes as u64)
            .ok_or_else(|| ModelError::InvalidConfig("token_embd byte size overflow".into()))?;
        let end_off = file_offset
            .checked_add(total_bytes)
            .ok_or_else(|| ModelError::InvalidConfig("token_embd offset overflow".into()))?;
        let file_len = fs::metadata(path)
            .map_err(|e| ModelError::InvalidConfig(e.to_string()))?
            .len();
        if end_off > file_len {
            return Err(ModelError::InvalidConfig(format!(
                "token_embd span {file_offset}..{end_off} exceeds file length {file_len}"
            )));
        }
        let cap_rows = cache_rows.clamp(1, vocab_size.max(1));
        let storage_bytes = cap_rows.checked_mul(row_bytes).ok_or_else(|| {
            ModelError::InvalidConfig("token_embd LRU cache size overflow".into())
        })?;
        Ok(Self {
            path: path.to_path_buf(),
            file_offset,
            file_len,
            row_bytes,
            vocab_size,
            cap_rows,
            storage: vec![0u8; storage_bytes],
            token_to_slot: HashMap::with_capacity(cap_rows),
            slot_to_token: vec![0u32; cap_rows],
            ref_bits: vec![false; cap_rows],
            clock_hand: 0,
            direct_pool,
            scratch: None,
        })
    }

    fn insert(&mut self, tok: u32, row: &[u8]) {
        if self.cap_rows == 0 {
            return;
        }
        if let Some(&slot) = self.token_to_slot.get(&tok) {
            self.ref_bits[slot] = true;
            return;
        }
        let slot = if self.token_to_slot.len() < self.cap_rows {
            let s = self.token_to_slot.len();
            self.slot_to_token[s] = tok;
            self.ref_bits[s] = true;
            self.token_to_slot.insert(tok, s);
            s
        } else {
            loop {
                let s = self.clock_hand;
                self.clock_hand = (self.clock_hand + 1) % self.cap_rows;
                if self.ref_bits[s] {
                    self.ref_bits[s] = false;
                } else {
                    let old_tok = self.slot_to_token[s];
                    self.token_to_slot.remove(&old_tok);
                    self.slot_to_token[s] = tok;
                    self.ref_bits[s] = true;
                    self.token_to_slot.insert(tok, s);
                    break s;
                }
            }
        };
        let off = slot * self.row_bytes;
        self.storage[off..off + self.row_bytes].copy_from_slice(row);
    }

    fn gather_rows_into(&mut self, tokens: &[u32], dst: &mut [u8]) -> Result<(), ModelError> {
        let row_bytes = self.row_bytes;
        let needed = tokens.len().checked_mul(row_bytes).ok_or_else(|| {
            ModelError::InvalidConfig("token_embd gather byte count overflow".into())
        })?;
        if dst.len() < needed {
            return Err(ModelError::ShapeMismatch(format!(
                "token_embd gather dst len {} < needed {needed}",
                dst.len()
            )));
        }
        let mut misses: Vec<(usize, u32)> = Vec::new();
        let mut unique_toks: Vec<u32> = Vec::new();
        for (i, &tok) in tokens.iter().enumerate() {
            let out = &mut dst[i * row_bytes..(i + 1) * row_bytes];
            if (tok as usize) >= self.vocab_size {
                out.fill(0);
                continue;
            }
            if let Some(&slot) = self.token_to_slot.get(&tok) {
                self.ref_bits[slot] = true;
                let off = slot * row_bytes;
                out.copy_from_slice(&self.storage[off..off + row_bytes]);
            } else {
                misses.push((i, tok));
                unique_toks.push(tok);
            }
        }
        if unique_toks.is_empty() {
            return Ok(());
        }
        unique_toks.sort_unstable();
        unique_toks.dedup();

        let base_off = self.file_offset;
        let row_u64 = row_bytes as u64;
        let align_u64 = DIRECT_IO_ALIGN as u64;
        let tensor_end = base_off + (self.vocab_size as u64) * row_u64;
        let max_file_end = tensor_end
            .div_ceil(align_u64)
            .saturating_mul(align_u64)
            .min(self.file_len);

        let mut extents: Vec<CoalescedEmbdExtent> = Vec::new();
        let mut tok_buf_offs = vec![0usize; unique_toks.len()];
        let mut total_buf_bytes = 0usize;
        let mut expected_read_bytes = 0usize;

        let mut i0 = 0usize;
        while i0 < unique_toks.len() {
            let first_raw_start = base_off + (unique_toks[i0] as u64) * row_u64;
            let ext_start = first_raw_start & !(align_u64 - 1);
            let mut cur_raw_end = (first_raw_start + row_u64).min(tensor_end);
            let mut cur_ext_end = cur_raw_end
                .div_ceil(align_u64)
                .saturating_mul(align_u64)
                .min(max_file_end)
                .max(cur_raw_end);
            let mut i1 = i0;
            while i1 + 1 < unique_toks.len() {
                let next_raw_start = base_off + (unique_toks[i1 + 1] as u64) * row_u64;
                let next_raw_end = (next_raw_start + row_u64).min(tensor_end);
                let next_ext_end = next_raw_end
                    .div_ceil(align_u64)
                    .saturating_mul(align_u64)
                    .min(max_file_end)
                    .max(next_raw_end);
                let gap = next_raw_start.saturating_sub(cur_raw_end);
                if gap <= DEMAND_EMBD_COALESCE_GAP_BYTES
                    && next_ext_end.saturating_sub(ext_start) <= DEMAND_EMBD_MAX_EXTENT_BYTES
                {
                    cur_raw_end = next_raw_end;
                    cur_ext_end = next_ext_end;
                    i1 += 1;
                } else {
                    break;
                }
            }
            let byte_len_u64 = cur_ext_end.saturating_sub(ext_start);
            let byte_len = usize::try_from(byte_len_u64).map_err(|_| {
                ModelError::InvalidConfig("token_embd coalesced extent size overflow".into())
            })?;
            let buf_stride = byte_len
                .div_ceil(DIRECT_IO_ALIGN)
                .checked_mul(DIRECT_IO_ALIGN)
                .ok_or_else(|| {
                    ModelError::InvalidConfig("token_embd scratch stride overflow".into())
                })?;
            let buf_off = total_buf_bytes;
            total_buf_bytes = total_buf_bytes.checked_add(buf_stride).ok_or_else(|| {
                ModelError::InvalidConfig("token_embd scratch buffer byte count overflow".into())
            })?;
            expected_read_bytes = expected_read_bytes.checked_add(byte_len).ok_or_else(|| {
                ModelError::InvalidConfig("token_embd expected read byte count overflow".into())
            })?;
            for (pos, &tok) in unique_toks.iter().enumerate().take(i1 + 1).skip(i0) {
                let raw_start = base_off + (tok as u64) * row_u64;
                tok_buf_offs[pos] = buf_off + (raw_start - ext_start) as usize;
            }
            extents.push(CoalescedEmbdExtent {
                file_offset: ext_start,
                byte_len,
                buf_stride,
            });
            i0 = i1 + 1;
        }

        let mut scratch_buf = match self.scratch.take() {
            Some(b) if b.len() >= total_buf_bytes => b,
            _ => {
                let alloc_len = total_buf_bytes.max(DEMAND_EMBD_MIN_SCRATCH_BYTES);
                HostMmapBuffer::alloc(alloc_len, 0).map_err(|e| {
                    ModelError::InvalidConfig(format!(
                        "demand-LRU token_embd scratch alloc failed: {e}"
                    ))
                })?
            }
        };

        let read_res = {
            let path = self.path.as_path();
            let mut rem_slice = &mut scratch_buf.as_mut_slice()[..total_buf_bytes];
            let mut spans: Vec<(&Path, u64, &mut [u8])> = Vec::with_capacity(extents.len());
            for ext in &extents {
                let (chunk, rest) = rem_slice.split_at_mut(ext.buf_stride);
                rem_slice = rest;
                spans.push((path, ext.file_offset, &mut chunk[..ext.byte_len]));
            }
            let target_parts = spans.len().clamp(1, 32);
            self.direct_pool
                .read_spans_parallel(&mut spans, target_parts)
        };
        let got = match read_res {
            Ok(n) => n,
            Err(e) => {
                self.scratch = Some(scratch_buf);
                log_warn("ram", &format!("demand-LRU token_embd read failed: {e}"));
                return Err(ModelError::InvalidConfig(format!(
                    "demand-LRU token_embd read failed: {e}"
                )));
            }
        };
        if got != expected_read_bytes {
            self.scratch = Some(scratch_buf);
            let msg = format!(
                "short demand-LRU token_embd read: got {got} expected {expected_read_bytes}"
            );
            log_warn("ram", &msg);
            return Err(ModelError::InvalidConfig(msg));
        }

        let scratch_bytes = scratch_buf.as_slice();
        for (dst_idx, tok) in misses {
            let pos = unique_toks
                .binary_search(&tok)
                .expect("missed token present in unique_toks");
            let off = tok_buf_offs[pos];
            let row = &scratch_bytes[off..off + row_bytes];
            dst[dst_idx * row_bytes..(dst_idx + 1) * row_bytes].copy_from_slice(row);
        }
        let insert_start = unique_toks.len().saturating_sub(self.cap_rows);
        for (pos, &tok) in unique_toks.iter().enumerate().skip(insert_start) {
            let off = tok_buf_offs[pos];
            let row = &scratch_bytes[off..off + row_bytes];
            self.insert(tok, row);
        }
        self.scratch = Some(scratch_buf);
        Ok(())
    }
}

enum TokenEmbdBacking {
    Pinned(PinnedHostMmap),
    DemandLru(Mutex<DemandEmbdLru>),
}

pub struct HostTokenEmbd {
    backing: TokenEmbdBacking,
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

    pub fn open_demand_lru_from_basalt(
        basalt: &BasaltFile,
        meta: &BasaltTensorMeta,
        vocab_size: usize,
        hidden_size: usize,
        cache_rows: usize,
    ) -> Result<Self, ModelError> {
        if meta.dtype != DType::Bf16 {
            return Err(ModelError::InvalidConfig(format!(
                "expected BF16 token_embd, got {:?}",
                meta.dtype
            )));
        }
        let loc = basalt.tensor_disk_location("token_embd")?;
        Self::open_demand_lru_from_file_span(
            &loc.part_path,
            loc.file_offset,
            vocab_size,
            hidden_size * 2,
            cache_rows,
        )
    }

    pub fn open_demand_lru_from_file_span(
        path: &Path,
        file_offset: u64,
        vocab_size: usize,
        row_bytes: usize,
        cache_rows: usize,
    ) -> Result<Self, ModelError> {
        let lru = DemandEmbdLru::open(path, file_offset, vocab_size, row_bytes, cache_rows)?;
        Ok(Self {
            backing: TokenEmbdBacking::DemandLru(Mutex::new(lru)),
            row_bytes,
            vocab_size,
        })
    }

    pub fn open_demand_lru_from_file_span_with_pool(
        path: &Path,
        file_offset: u64,
        vocab_size: usize,
        row_bytes: usize,
        cache_rows: usize,
        direct_pool: Arc<DirectReadPool>,
    ) -> Result<Self, ModelError> {
        let lru = DemandEmbdLru::open_with_pool(
            path,
            file_offset,
            vocab_size,
            row_bytes,
            cache_rows,
            direct_pool,
        )?;
        Ok(Self {
            backing: TokenEmbdBacking::DemandLru(Mutex::new(lru)),
            row_bytes,
            vocab_size,
        })
    }

    pub fn load_from_file_span(
        rt: impl CudaRuntimeRef,
        path: &Path,
        file_offset: u64,
        vocab_size: usize,
        row_bytes: usize,
        remaining_needed_bytes: usize,
    ) -> Result<Self, ModelError> {
        if row_bytes == 0 {
            return Err(ModelError::InvalidConfig(
                "token_embd row_bytes must be non-zero".into(),
            ));
        }
        let rt = rt.into_runtime_arc();
        let total_bytes = vocab_size
            .checked_mul(row_bytes)
            .ok_or_else(|| ModelError::InvalidConfig("token_embd byte size overflow".into()))?;
        let mut backing =
            HostMmapBuffer::alloc(total_bytes.max(DIRECT_IO_ALIGN), remaining_needed_bytes)
                .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
        if total_bytes > 0 {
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
        }
        let backing = PinnedHostMmap::register_existing_mapped(rt, backing)?;
        Ok(Self {
            backing: TokenEmbdBacking::Pinned(backing),
            row_bytes,
            vocab_size,
        })
    }

    pub fn load_from_file_span_with_pool(
        rt: impl CudaRuntimeRef,
        path: &Path,
        file_offset: u64,
        vocab_size: usize,
        row_bytes: usize,
        remaining_needed_bytes: usize,
        direct_pool: &DirectReadPool,
    ) -> Result<Self, ModelError> {
        if row_bytes == 0 {
            return Err(ModelError::InvalidConfig(
                "token_embd row_bytes must be non-zero".into(),
            ));
        }
        let rt = rt.into_runtime_arc();
        let total_bytes = vocab_size
            .checked_mul(row_bytes)
            .ok_or_else(|| ModelError::InvalidConfig("token_embd byte size overflow".into()))?;
        let mut backing =
            HostMmapBuffer::alloc(total_bytes.max(DIRECT_IO_ALIGN), remaining_needed_bytes)
                .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
        if total_bytes > 0 {
            if total_bytes >= (8 << 20) {
                let n_threads = std::thread::available_parallelism()
                    .map(|n| n.get().saturating_sub(1))
                    .unwrap_or(4)
                    .clamp(1, 6);
                backing.prefault_write_parallel(n_threads);
            }
            let got = direct_pool
                .read_spans_parallel(
                    &mut [(
                        path,
                        file_offset,
                        &mut backing.as_mut_slice()[..total_bytes],
                    )],
                    16,
                )
                .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
            if got != total_bytes {
                return Err(ModelError::InvalidConfig(format!(
                    "short token_embd read from {}: got {got} expected {total_bytes}",
                    path.display()
                )));
            }
        }
        let backing = PinnedHostMmap::register_existing_mapped(rt, backing)?;
        Ok(Self {
            backing: TokenEmbdBacking::Pinned(backing),
            row_bytes,
            vocab_size,
        })
    }

    pub fn dev_ptr(&self) -> Option<CuDevicePtr> {
        match &self.backing {
            TokenEmbdBacking::Pinned(b) => b.dev_ptr(),
            TokenEmbdBacking::DemandLru(_) => None,
        }
    }

    pub fn is_demand_paged(&self) -> bool {
        matches!(self.backing, TokenEmbdBacking::DemandLru(_))
    }

    pub fn loaded_disk_bytes(&self) -> u64 {
        match &self.backing {
            TokenEmbdBacking::Pinned(_) => (self.vocab_size as u64) * (self.row_bytes as u64),
            TokenEmbdBacking::DemandLru(_) => 0,
        }
    }

    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn host_bytes(&self) -> usize {
        match &self.backing {
            TokenEmbdBacking::Pinned(b) => b.len(),
            TokenEmbdBacking::DemandLru(m) => {
                let guard = m.lock().unwrap_or_else(|e| e.into_inner());
                guard.storage.len()
            }
        }
    }

    pub fn as_bytes(&self) -> Option<&[u8]> {
        match &self.backing {
            TokenEmbdBacking::Pinned(b) => Some(b.as_bytes()),
            TokenEmbdBacking::DemandLru(_) => None,
        }
    }

    pub fn gather_rows_into(&self, tokens: &[u32], dst: &mut [u8]) -> Result<(), ModelError> {
        let needed = tokens.len().checked_mul(self.row_bytes).ok_or_else(|| {
            ModelError::InvalidConfig("token_embd gather byte count overflow".into())
        })?;
        if dst.len() < needed {
            return Err(ModelError::ShapeMismatch(format!(
                "token_embd gather dst len {} < needed {needed}",
                dst.len()
            )));
        }
        match &self.backing {
            TokenEmbdBacking::Pinned(b) => {
                let bytes = b.as_bytes();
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
                Ok(())
            }
            TokenEmbdBacking::DemandLru(m) => {
                let mut guard = m.lock().unwrap_or_else(|e| e.into_inner());
                guard.gather_rows_into(tokens, dst)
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

    #[test]
    fn host_token_embd_demand_lru_matches_file_across_hits_misses_and_evictions() {
        let vocab_size = 16usize;
        let row_bytes = 512usize;
        let header_pad = 128u64;
        let mut file_bytes = vec![0xeeu8; header_pad as usize + vocab_size * row_bytes];
        for tok in 0..vocab_size {
            let start = header_pad as usize + tok * row_bytes;
            for b in 0..row_bytes {
                file_bytes[start + b] = ((tok * 31 + b * 7 + 5) & 0xff) as u8;
            }
        }
        let path = std::env::temp_dir().join(format!(
            "caldera_demand_embd_test_{}.bin",
            std::process::id()
        ));
        fs::write(&path, &file_bytes).unwrap();

        let embd = HostTokenEmbd::open_demand_lru_from_file_span(
            &path, header_pad, vocab_size, row_bytes, 4,
        )
        .unwrap();
        assert!(embd.is_demand_paged());
        assert!(embd.dev_ptr().is_none());
        assert!(embd.as_bytes().is_none());
        assert_eq!(embd.loaded_disk_bytes(), 0);
        assert_eq!(embd.host_bytes(), 4 * row_bytes);

        let check_batch = |toks: &[u32]| {
            let mut got = vec![0xaau8; toks.len() * row_bytes];
            embd.gather_rows_into(toks, &mut got).unwrap();
            for (i, &tok) in toks.iter().enumerate() {
                let got_row = &got[i * row_bytes..(i + 1) * row_bytes];
                if (tok as usize) < vocab_size {
                    let start = header_pad as usize + (tok as usize) * row_bytes;
                    assert_eq!(got_row, &file_bytes[start..start + row_bytes]);
                } else {
                    assert!(got_row.iter().all(|&v| v == 0));
                }
            }
        };

        check_batch(&[3, 1, 3, 15, 99]);
        check_batch(&[1, 3, 2, 0, 4, 5, 6, 7, 8, 9, 10, 11]);
        check_batch(&[11, 10, 0, 3, 15, 16, 11]);

        let mut short_dst = vec![0u8; row_bytes - 1];
        assert!(matches!(
            embd.gather_rows_into(&[0], &mut short_dst),
            Err(ModelError::ShapeMismatch(_))
        ));

        assert!(
            HostTokenEmbd::open_demand_lru_from_file_span(&path, header_pad, vocab_size, 0, 4)
                .is_err()
        );

        let truncated_path = std::env::temp_dir().join(format!(
            "caldera_demand_embd_trunc_{}.bin",
            std::process::id()
        ));
        fs::write(&truncated_path, &file_bytes).unwrap();
        let embd_trunc = HostTokenEmbd::open_demand_lru_from_file_span(
            &truncated_path,
            header_pad,
            vocab_size,
            row_bytes,
            4,
        )
        .unwrap();
        fs::write(&truncated_path, &file_bytes[..header_pad as usize]).unwrap();
        let mut trunc_dst = vec![0x77u8; row_bytes];
        assert!(embd_trunc.gather_rows_into(&[2], &mut trunc_dst).is_err());

        let _ = fs::remove_file(&truncated_path);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn host_token_embd_demand_lru_coalesced_6k_rows_sparse_adjacent_and_over_1mib() {
        let vocab_size = 360usize;
        let row_bytes = 6144usize;
        let header_pad = 384u64;
        let trailer_pad = 777usize;
        let total_len = header_pad as usize + vocab_size * row_bytes + trailer_pad;
        let mut file_bytes = vec![0xd5u8; total_len];
        for tok in 0..vocab_size {
            let start = header_pad as usize + tok * row_bytes;
            for b in 0..row_bytes {
                file_bytes[start + b] = (((tok.wrapping_mul(131))
                    .wrapping_add(b.wrapping_mul(17))
                    .wrapping_add(29))
                    & 0xff) as u8;
            }
        }
        let path = std::env::temp_dir().join(format!(
            "caldera_demand_embd_coalesce_{}.bin",
            std::process::id()
        ));
        fs::write(&path, &file_bytes).unwrap();

        let embd = HostTokenEmbd::open_demand_lru_from_file_span(
            &path, header_pad, vocab_size, row_bytes, 16,
        )
        .unwrap();

        let verify = |toks: &[u32]| {
            let mut got = vec![0x5au8; toks.len() * row_bytes];
            embd.gather_rows_into(toks, &mut got).unwrap();
            for (i, &tok) in toks.iter().enumerate() {
                let got_row = &got[i * row_bytes..(i + 1) * row_bytes];
                if (tok as usize) < vocab_size {
                    let start = header_pad as usize + (tok as usize) * row_bytes;
                    assert_eq!(
                        got_row,
                        &file_bytes[start..start + row_bytes],
                        "mismatch at batch pos {i} tok {tok}"
                    );
                } else {
                    assert!(got_row.iter().all(|&v| v == 0));
                }
            }
        };

        verify(&[
            0, 1, 2, 3, 0, 10, 20, 45, 46, 80, 120, 120, 180, 250, 358, 359, 360, 9999,
        ]);

        let large_span: Vec<u32> = (40u32..270u32).rev().collect();
        verify(&large_span);

        verify(&[269, 268, 255, 0, 1, 15, 16, 17, 359, 41, 200, 359]);

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn host_load_tightness_selects_eager_when_ample_and_demand_when_tight() {
        let ample_snap = MemSnapshot {
            mem_total_bytes: 96 << 30,
            mem_available_bytes: 84 << 30,
            ..Default::default()
        };
        let ample = decide_host_load_tightness_with_snap(
            &ample_snap,
            None,
            0,
            58 << 30,
            1500 << 20,
            928 << 20,
        );
        assert!(!ample.vision_on_demand);
        assert!(!ample.embd_demand_lru);

        let cold = 40u64 << 30;
        let embd = 1500u64 << 20;
        let vision = 2u64 << 30;
        let probe_snap = MemSnapshot {
            mem_total_bytes: 64 << 30,
            mem_available_bytes: 55 << 30,
            ..Default::default()
        };
        let ctrl = RamBudgetController::new(None);
        let base_reserve = ctrl
            .load_reserve_bytes(&probe_snap)
            .max(ctrl.soft_free_bytes.saturating_add(512 << 20));
        let exact_both_eager = cold + embd + vision + base_reserve;
        let boundary_both_eager = decide_host_load_tightness_with_snap(
            &MemSnapshot {
                mem_total_bytes: 64 << 30,
                mem_available_bytes: exact_both_eager,
                ..Default::default()
            },
            None,
            0,
            cold,
            embd,
            vision,
        );
        assert!(!boundary_both_eager.vision_on_demand);
        assert!(!boundary_both_eager.embd_demand_lru);

        let boundary_vision_only = decide_host_load_tightness_with_snap(
            &MemSnapshot {
                mem_total_bytes: 64 << 30,
                mem_available_bytes: exact_both_eager - 1,
                ..Default::default()
            },
            None,
            0,
            cold,
            embd,
            vision,
        );
        assert!(boundary_vision_only.vision_on_demand);
        assert!(!boundary_vision_only.embd_demand_lru);

        let boundary_both_demand = decide_host_load_tightness_with_snap(
            &MemSnapshot {
                mem_total_bytes: 64 << 30,
                mem_available_bytes: cold + embd + base_reserve - 1,
                ..Default::default()
            },
            None,
            0,
            cold,
            embd,
            vision,
        );
        assert!(boundary_both_demand.vision_on_demand);
        assert!(boundary_both_demand.embd_demand_lru);

        let tight_snap = MemSnapshot {
            mem_total_bytes: 32 << 30,
            mem_available_bytes: 24 << 30,
            ..Default::default()
        };
        let tight = decide_host_load_tightness_with_snap(
            &tight_snap,
            None,
            0,
            58 << 30,
            1500 << 20,
            928 << 20,
        );
        assert!(tight.vision_on_demand);
        assert!(tight.embd_demand_lru);

        let capped = decide_host_load_tightness_with_snap(
            &ample_snap,
            Some(40 << 30),
            0,
            39 << 30,
            1500 << 20,
            928 << 20,
        );
        assert!(capped.vision_on_demand);
        assert!(capped.embd_demand_lru);

        let small_fixture = decide_host_load_tightness_with_snap(
            &tight_snap,
            Some(1 << 20),
            0,
            4 << 20,
            1 << 20,
            1 << 20,
        );
        assert!(!small_fixture.vision_on_demand);
        assert!(!small_fixture.embd_demand_lru);
    }
}
