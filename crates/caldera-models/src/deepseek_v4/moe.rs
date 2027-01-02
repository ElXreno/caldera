use crate::ModelError;
use crate::common::moe::{poll_and_sync_promotions_common, schedule_async_promotions_common};
use crate::common::{TENSOR_ALIGN, align_up};
use crate::deepseek_v4::loader::{
    Ds41DecodeScratchSlice, Ds41GpuLoraSet, Ds41HybridExperts, Ds41LayerDenseGpu, Ds41MatrixDType,
    apply_lora_if_present, launch_dense_linear_with_q8_1, quantize_decode_x_q8_1, write_f32_le,
};
use caldera_cpu::{BELL_FLAG_ALLOW_MULTI_BATCH, BellExpertTask};
use caldera_cuda::deepseek_v4::Ds41AddInplaceParams;
use caldera_cuda::{
    ChunkPinLease, CuDevicePtr, CuStream, CudaError, CudaRuntime, DeepSeekV4Kernels,
    Ds41ClampedSwigluParams, Ds41DSparkBuildGroupsParams, Ds41Exl3GroupedDownParams,
    Ds41Exl3GroupedGuSwigluParams, Ds41GemvGateUpSwigluQ81Params, GpuBuffer, NvrtcGemmBackend,
    OwnedCuEvent, PinnedDirectSpan, PinnedHostMmap, Sm89Kernels, ds41_dspark_moe_scratch_bytes,
    ds41_q8_1_scratch_offsets,
};
use caldera_formats::{DeepSeek41GgufMeta, DenseLoraTarget};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

fn is_cancelled(cancel: Option<&AtomicBool>) -> bool {
    cancel.is_some_and(|c| c.load(Ordering::Relaxed))
}

fn drain_staging_banks(staging_banks: &mut [Ds41MoeStagingBank; 2]) {
    for bank in staging_banks.iter_mut() {
        if bank.in_use {
            let _ = bank.compute_done_ev.synchronize();
            bank.in_use = false;
        }
        bank.leases.clear();
    }
}

fn drain_fileg_dma(fileg_dma_ev: &[OwnedCuEvent; 2], fileg_in_use: &mut [bool; 2]) {
    for idx in 0..2 {
        if fileg_in_use[idx] {
            let _ = fileg_dma_ev[idx].synchronize();
            fileg_in_use[idx] = false;
        }
    }
}

pub const DS41_STAGE_SLOTS_PER_BANK: usize = 6;
pub const DS41_FILEG_SLOTS_PER_BANK: usize = 12;

pub struct Ds41MoeStagingBank {
    pub blobs_gpu: GpuBuffer,
    pub meta_gpu: GpuBuffer,
    pub meta_host: PinnedHostMmap,
    pub copy_ready_ev: OwnedCuEvent,
    pub compute_done_ev: OwnedCuEvent,
    pub in_use: bool,
    pub leases: Vec<ChunkPinLease>,
}

pub struct Ds41MoeRuntimeScratch {
    pub max_tokens: usize,
    pub top_k: usize,
    pub hidden_size: usize,
    pub moe_ff: usize,
    pub shared_ff: usize,
    pub max_blob_bytes: usize,
    pub blob_stride: usize,
    pub next_bank: usize,
    pub group_scratch_gpu: GpuBuffer,
    pub pair_sum_gpu: GpuBuffer,
    pub pair_weights_gpu: GpuBuffer,
    pub shexp_gate_gpu: GpuBuffer,
    pub shexp_up_gpu: GpuBuffer,
    pub shexp_inter_gpu: GpuBuffer,
    pub readback_host: PinnedHostMmap,
    pub cold_out_host: PinnedHostMmap,
    pub readback_ev: OwnedCuEvent,
    pub cold_upload_ev: OwnedCuEvent,
    pub cold_upload_in_flight: bool,
    pub staging_banks: [Ds41MoeStagingBank; 2],
    pub fileg_host: [PinnedHostMmap; 2],
    pub fileg_dma_ev: [OwnedCuEvent; 2],
    pub fileg_in_use: [bool; 2],
    decode_routed_eids: Vec<usize>,
    decode_cold_groups: Vec<(usize, Vec<(usize, f32)>)>,
    decode_entry_pool: Vec<Vec<(usize, f32)>>,
    decode_ram_misses: Vec<RamMiss>,
    decode_fileg_misses: Vec<FilegMiss>,
    decode_cpu_vec: Vec<(usize, Vec<(usize, f32)>)>,
    decode_host_x: Vec<f32>,
    decode_cold_out: Vec<f32>,
    decode_bell_tmp: Vec<f32>,
}

impl Ds41MoeRuntimeScratch {
    pub fn alloc(
        rt: &Arc<CudaRuntime>,
        meta: &DeepSeek41GgufMeta,
        max_tokens: usize,
        max_blob_bytes: usize,
    ) -> Result<Self, ModelError> {
        let d = meta.hidden_size;
        let top_k = meta.num_experts_per_tok;
        let ne = meta.num_experts;
        let moe_ff = meta.moe_intermediate_size;
        let shared_ff = meta.num_shared_experts.max(1) * meta.moe_intermediate_size;
        let max_entries = max_tokens * top_k;
        let max_groups = max_entries.min(ne).max(1);
        let blob_stride = align_up(max_blob_bytes.max(1), 4096);

        let grp_bytes = ds41_dspark_moe_scratch_bytes(max_entries, max_groups, moe_ff);
        let group_scratch_gpu = GpuBuffer::alloc(rt, grp_bytes.max(256))?;
        let pair_sum_gpu = GpuBuffer::alloc(rt, (2 * 8 * d * 4).max(256))?;
        let pair_weights_gpu = GpuBuffer::alloc(rt, 256)?;
        let mut pw_raw = [0u8; 8];
        pw_raw[0..4].copy_from_slice(&1.0f32.to_le_bytes());
        pw_raw[4..8].copy_from_slice(&1.0f32.to_le_bytes());
        pair_weights_gpu.copy_from_slice_sync(0, &pw_raw)?;
        let shexp_gate_gpu = GpuBuffer::alloc(rt, (max_tokens * shared_ff * 4).max(256))?;
        let shexp_up_gpu = GpuBuffer::alloc(rt, (max_tokens * shared_ff * 4).max(256))?;
        let shexp_inter_gpu = GpuBuffer::alloc(rt, (max_tokens * shared_ff * 4).max(256))?;

        let rb_fn_bytes = align_up(8 * d * 4, TENSOR_ALIGN);
        let rb_ids_bytes = align_up(max_entries * 4, TENSOR_ALIGN);
        let rb_wts_bytes = align_up(max_entries * 4, TENSOR_ALIGN);
        let readback_host = PinnedHostMmap::alloc_and_register(
            rt,
            (rb_fn_bytes + rb_ids_bytes + rb_wts_bytes).max(4096),
            0,
        )?;
        let cold_out_host = PinnedHostMmap::alloc_and_register(rt, (8 * d * 4).max(4096), 0)?;
        let readback_ev = OwnedCuEvent::new_blocking(rt)?;
        let cold_upload_ev = OwnedCuEvent::new_blocking(rt)?;

        let meta_bytes = compute_staging_meta_bytes(DS41_STAGE_SLOTS_PER_BANK, max_entries);
        let stage_blob_total = (DS41_STAGE_SLOTS_PER_BANK * max_blob_bytes).max(4096);
        let make_bank = || -> Result<Ds41MoeStagingBank, ModelError> {
            Ok(Ds41MoeStagingBank {
                blobs_gpu: GpuBuffer::alloc(rt, stage_blob_total)?,
                meta_gpu: GpuBuffer::alloc(rt, meta_bytes)?,
                meta_host: PinnedHostMmap::alloc_and_register(rt, meta_bytes.max(4096), 0)?,
                copy_ready_ev: OwnedCuEvent::new_blocking(rt)?,
                compute_done_ev: OwnedCuEvent::new_blocking(rt)?,
                in_use: false,
                leases: Vec::new(),
            })
        };
        let staging_banks = [make_bank()?, make_bank()?];

        let fileg_bank_bytes = (DS41_FILEG_SLOTS_PER_BANK * blob_stride).max(4096);
        let fileg_host = [
            PinnedHostMmap::alloc_and_register(rt, fileg_bank_bytes, 0)?,
            PinnedHostMmap::alloc_and_register(rt, fileg_bank_bytes, 0)?,
        ];
        let fileg_dma_ev = [
            OwnedCuEvent::new_blocking(rt)?,
            OwnedCuEvent::new_blocking(rt)?,
        ];

        Ok(Self {
            max_tokens,
            top_k,
            hidden_size: d,
            moe_ff,
            shared_ff,
            max_blob_bytes,
            blob_stride,
            next_bank: 0,
            group_scratch_gpu,
            pair_sum_gpu,
            pair_weights_gpu,
            shexp_gate_gpu,
            shexp_up_gpu,
            shexp_inter_gpu,
            readback_host,
            cold_out_host,
            readback_ev,
            cold_upload_ev,
            cold_upload_in_flight: false,
            staging_banks,
            fileg_host,
            fileg_dma_ev,
            fileg_in_use: [false, false],
            decode_routed_eids: Vec::with_capacity(8 * top_k),
            decode_cold_groups: Vec::with_capacity(8 * top_k),
            decode_entry_pool: (0..8 * top_k).map(|_| Vec::with_capacity(8)).collect(),
            decode_ram_misses: Vec::with_capacity(8 * top_k),
            decode_fileg_misses: Vec::with_capacity(8 * top_k),
            decode_cpu_vec: Vec::with_capacity(8 * top_k),
            decode_host_x: vec![0.0f32; 8 * d],
            decode_cold_out: vec![0.0f32; 8 * d],
            decode_bell_tmp: vec![0.0f32; d],
        })
    }

    pub fn vram_bytes(&self) -> usize {
        self.group_scratch_gpu.len()
            + self.pair_sum_gpu.len()
            + self.pair_weights_gpu.len()
            + self.shexp_gate_gpu.len()
            + self.shexp_up_gpu.len()
            + self.shexp_inter_gpu.len()
            + self.staging_banks[0].blobs_gpu.len()
            + self.staging_banks[0].meta_gpu.len()
            + self.staging_banks[1].blobs_gpu.len()
            + self.staging_banks[1].meta_gpu.len()
    }

    pub fn pinned_host_bytes(&self) -> usize {
        self.readback_host.len()
            + self.cold_out_host.len()
            + self.staging_banks[0].meta_host.len()
            + self.staging_banks[1].meta_host.len()
            + self.fileg_host[0].len()
            + self.fileg_host[1].len()
    }

    pub fn drain_staging(&mut self) {
        if self.cold_upload_in_flight {
            let _ = self.cold_upload_ev.synchronize();
            self.cold_upload_in_flight = false;
        }
        for bank in &mut self.staging_banks {
            if bank.in_use {
                let _ = bank.compute_done_ev.synchronize();
                bank.in_use = false;
            }
            bank.leases.clear();
        }
        for idx in 0..2 {
            if self.fileg_in_use[idx] {
                let _ = self.fileg_dma_ev[idx].synchronize();
                self.fileg_in_use[idx] = false;
            }
        }
    }
}

impl Drop for Ds41MoeRuntimeScratch {
    fn drop(&mut self) {
        self.drain_staging();
    }
}

fn compute_staging_meta_bytes(max_groups: usize, max_entries: usize) -> usize {
    let mut cur = 0usize;
    cur += align_up(max_groups * 8, TENSOR_ALIGN);
    cur += align_up(max_groups * 4, TENSOR_ALIGN);
    cur += align_up(max_groups, TENSOR_ALIGN);
    cur += align_up((max_groups + 1) * 4, TENSOR_ALIGN);
    cur += TENSOR_ALIGN;
    cur += align_up(max_entries * 4, TENSOR_ALIGN);
    cur += align_up(max_entries * 4, TENSOR_ALIGN);
    cur.max(4096)
}

#[derive(Debug, Clone, Copy)]
struct GroupScratchPtrs {
    grp_ptr: CuDevicePtr,
    grp_eid: CuDevicePtr,
    grp_bkt: CuDevicePtr,
    grp_start: CuDevicePtr,
    n_groups: CuDevicePtr,
    ent_tok: CuDevicePtr,
    ent_wts: CuDevicePtr,
    inter: CuDevicePtr,
}

fn carve_group_scratch(
    base: CuDevicePtr,
    max_groups: usize,
    max_entries: usize,
) -> GroupScratchPtrs {
    let mut cur = base;
    let grp_ptr = cur;
    cur += align_up(max_groups * 8, TENSOR_ALIGN) as u64;
    let grp_eid = cur;
    cur += align_up(max_groups * 4, TENSOR_ALIGN) as u64;
    let grp_bkt = cur;
    cur += align_up(max_groups, TENSOR_ALIGN) as u64;
    let grp_start = cur;
    cur += align_up((max_groups + 1) * 4, TENSOR_ALIGN) as u64;
    let n_groups = cur;
    cur += TENSOR_ALIGN as u64;
    let ent_tok = cur;
    cur += align_up(max_entries * 4, TENSOR_ALIGN) as u64;
    let ent_wts = cur;
    cur += align_up(max_entries * 4, TENSOR_ALIGN) as u64;
    let inter = cur;
    GroupScratchPtrs {
        grp_ptr,
        grp_eid,
        grp_bkt,
        grp_start,
        n_groups,
        ent_tok,
        ent_wts,
        inter,
    }
}

struct RamMiss {
    eid: usize,
    entries: Vec<(usize, f32)>,
    score: usize,
}

struct FilegMiss {
    eid: usize,
    entries: Vec<(usize, f32)>,
    path: PathBuf,
    file_offset: u64,
    entry_bytes: usize,
}

fn make_fileg_spans(wave: &[FilegMiss], blob_stride: usize) -> Vec<PinnedDirectSpan> {
    wave.iter()
        .enumerate()
        .map(|(i, m)| PinnedDirectSpan {
            path: m.path.clone(),
            file_offset: m.file_offset,
            dst_offset: i * blob_stride,
            len: m.entry_bytes,
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn launch_staged_bank_compute(
    rt: &Arc<CudaRuntime>,
    ds41: &DeepSeekV4Kernels,
    experts: &Ds41HybridExperts,
    bank: &mut Ds41MoeStagingBank,
    fn_in_ptr: CuDevicePtr,
    inter_ptr: CuDevicePtr,
    delta_out_ptr: CuDevicePtr,
    max_entries: usize,
    meta_total_bytes: usize,
    d: usize,
    moe_ff: usize,
    ne: usize,
    exl3_limit: f32,
    ng: usize,
    max_ent_in_grp: usize,
    use_tc_gemm: bool,
) -> Result<(), ModelError> {
    rt.copy_htod_pinned_async(
        bank.meta_gpu.dev_ptr(),
        &bank.meta_host,
        0,
        meta_total_bytes,
        rt.copy_stream,
    )?;
    bank.copy_ready_ev.record(rt.copy_stream)?;
    bank.copy_ready_ev.stream_wait(rt.compute_stream)?;

    let dev_meta = carve_group_scratch(
        bank.meta_gpu.dev_ptr(),
        DS41_STAGE_SLOTS_PER_BANK,
        max_entries,
    );
    let gu_params = Ds41Exl3GroupedGuSwigluParams {
        rate_descs: experts.rate_descs_gpu.dev_ptr(),
        expert_ptrs: None,
        rate_buckets: None,
        grp_ptr: Some(dev_meta.grp_ptr),
        grp_eid: Some(dev_meta.grp_eid),
        grp_bucket: Some(dev_meta.grp_bkt),
        grp_start: dev_meta.grp_start,
        n_groups_ptr: Some(dev_meta.n_groups),
        ent_tok: Some(dev_meta.ent_tok),
        ent_dst: None,
        x: fn_in_ptr,
        inter_out: inter_ptr,
        n_embd: d as u32,
        n_ff: moe_ff as u32,
        num_experts: ne as u32,
        num_rate_descs: experts.rate_descs_host.len() as u32,
        max_groups: ng as u32,
        max_entries_per_group: max_ent_in_grp as u32,
        swiglu_limit: exl3_limit,
    };
    let down_params = Ds41Exl3GroupedDownParams {
        rate_descs: experts.rate_descs_gpu.dev_ptr(),
        expert_ptrs: None,
        rate_buckets: None,
        grp_ptr: Some(dev_meta.grp_ptr),
        grp_eid: Some(dev_meta.grp_eid),
        grp_bucket: Some(dev_meta.grp_bkt),
        grp_start: dev_meta.grp_start,
        n_groups_ptr: Some(dev_meta.n_groups),
        ent_src: None,
        ent_tok: Some(dev_meta.ent_tok),
        ent_weights: Some(dev_meta.ent_wts),
        inter_in: inter_ptr,
        out: delta_out_ptr,
        n_embd: d as u32,
        n_ff: moe_ff as u32,
        num_experts: ne as u32,
        num_rate_descs: experts.rate_descs_host.len() as u32,
        max_groups: ng as u32,
        max_entries_per_group: max_ent_in_grp as u32,
        atomic_accum: true,
    };
    if use_tc_gemm {
        ds41.launch_exl3_grouped_tc_gu_swiglu_gemm(rt.compute_stream, gu_params)?;
        ds41.launch_exl3_grouped_tc_down_gemm(rt.compute_stream, down_params)?;
    } else {
        ds41.launch_exl3_grouped_gu_swiglu_gemv(rt.compute_stream, gu_params)?;
        ds41.launch_exl3_grouped_down_accum_gemv(rt.compute_stream, down_params)?;
    }
    bank.compute_done_ev.record(rt.compute_stream)?;
    bank.in_use = true;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn stream_ram_misses_to_gpu(
    rt: &Arc<CudaRuntime>,
    ds41: &DeepSeekV4Kernels,
    experts: &Ds41HybridExperts,
    staging_banks: &mut [Ds41MoeStagingBank; 2],
    next_bank: &mut usize,
    layer_idx: usize,
    fn_in_ptr: CuDevicePtr,
    inter_ptr: CuDevicePtr,
    delta_out_ptr: CuDevicePtr,
    max_entries: usize,
    max_blob: usize,
    d: usize,
    moe_ff: usize,
    ne: usize,
    exl3_limit: f32,
    ram_list: &[RamMiss],
    evicted_to_disk: &mut Vec<FilegMiss>,
    use_tc_gemm: bool,
    cancel: Option<&AtomicBool>,
) -> Result<(), ModelError> {
    if ram_list.is_empty() {
        return Ok(());
    }
    struct PinnedItem<'a> {
        eid: usize,
        bkt: u8,
        entry_bytes: usize,
        offset_in_chunk: usize,
        lease: ChunkPinLease,
        entries: &'a [(usize, f32)],
    }

    let meta_layout = carve_group_scratch(0, DS41_STAGE_SLOTS_PER_BANK, max_entries);
    let meta_total_bytes = compute_staging_meta_bytes(DS41_STAGE_SLOTS_PER_BANK, max_entries);
    let mut batch: Vec<PinnedItem<'_>> = Vec::with_capacity(DS41_STAGE_SLOTS_PER_BANK);

    let flush_pinned = |batch: &mut Vec<PinnedItem<'_>>,
                        staging_banks: &mut [Ds41MoeStagingBank; 2],
                        next_bank: &mut usize|
     -> Result<(), ModelError> {
        if batch.is_empty() {
            return Ok(());
        }
        let bank_slot = *next_bank;
        *next_bank ^= 1;
        let bank = &mut staging_banks[bank_slot];
        if bank.in_use {
            bank.compute_done_ev.synchronize()?;
            bank.in_use = false;
        }
        bank.leases.clear();

        let ng = batch.len();
        let mut dsts: Vec<CuDevicePtr> = Vec::with_capacity(ng);
        let mut srcs: Vec<*const c_void> = Vec::with_capacity(ng);
        let mut sizes: Vec<usize> = Vec::with_capacity(ng);

        let meta_buf = &mut bank.meta_host.as_bytes_mut()[..meta_total_bytes];
        meta_buf.fill(0);
        let mut ent_cursor = 0usize;
        let mut max_ent_in_grp = 1usize;

        for (gi, item) in batch.drain(..).enumerate() {
            let slot_dev_ptr = bank.blobs_gpu.dev_ptr() + (gi * max_blob) as u64;
            let slice = item.lease.as_slice();
            let end = item.offset_in_chunk + item.entry_bytes;
            if end > slice.len() {
                bank.leases.clear();
                return Err(ModelError::Cuda(CudaError::OutOfArena));
            }
            dsts.push(slot_dev_ptr);
            srcs.push(slice[item.offset_in_chunk..end].as_ptr() as *const c_void);
            sizes.push(item.entry_bytes);
            bank.leases.push(item.lease);

            let gp_off = meta_layout.grp_ptr as usize + gi * 8;
            meta_buf[gp_off..gp_off + 8].copy_from_slice(&slot_dev_ptr.to_le_bytes());
            let ge_off = meta_layout.grp_eid as usize + gi * 4;
            meta_buf[ge_off..ge_off + 4].copy_from_slice(&(item.eid as i32).to_le_bytes());
            let gb_off = meta_layout.grp_bkt as usize + gi;
            meta_buf[gb_off] = item.bkt;
            let gs_off = meta_layout.grp_start as usize + gi * 4;
            meta_buf[gs_off..gs_off + 4].copy_from_slice(&(ent_cursor as i32).to_le_bytes());

            max_ent_in_grp = max_ent_in_grp.max(item.entries.len());
            for &(tok, wt) in item.entries {
                let et_off = meta_layout.ent_tok as usize + ent_cursor * 4;
                let ew_off = meta_layout.ent_wts as usize + ent_cursor * 4;
                meta_buf[et_off..et_off + 4].copy_from_slice(&(tok as i32).to_le_bytes());
                meta_buf[ew_off..ew_off + 4].copy_from_slice(&wt.to_le_bytes());
                ent_cursor += 1;
            }
        }
        let gs_end_off = meta_layout.grp_start as usize + ng * 4;
        meta_buf[gs_end_off..gs_end_off + 4].copy_from_slice(&(ent_cursor as i32).to_le_bytes());
        let ng_off = meta_layout.n_groups as usize;
        meta_buf[ng_off..ng_off + 4].copy_from_slice(&(ng as i32).to_le_bytes());

        let submit_res: Result<(), ModelError> = (|| {
            rt.memcpy_htod_batch_async(&dsts, &srcs, &sizes, rt.copy_stream)?;
            launch_staged_bank_compute(
                rt,
                ds41,
                experts,
                bank,
                fn_in_ptr,
                inter_ptr,
                delta_out_ptr,
                max_entries,
                meta_total_bytes,
                d,
                moe_ff,
                ne,
                exl3_limit,
                ng,
                max_ent_in_grp,
                use_tc_gemm,
            )
        })();
        if let Err(e) = submit_res {
            let _ = rt.blocking_sync_copy();
            let _ = rt.blocking_sync_compute();
            bank.in_use = false;
            bank.leases.clear();
            return Err(e);
        }
        Ok(())
    };

    for m in ram_list {
        if is_cancelled(cancel) {
            batch.clear();
            drain_staging_banks(staging_banks);
            return Err(ModelError::Cancelled);
        }
        let bkt = experts.rate_buckets_host[layer_idx * ne + m.eid];
        let entry_bytes = experts.rate_descs_host[bkt as usize].total_bytes as usize;
        let coord = experts.expert_store.locate(layer_idx, m.eid)?;
        if let Ok(lease) = experts.expert_store.pin_chunk_lease(coord.chunk_idx) {
            batch.push(PinnedItem {
                eid: m.eid,
                bkt,
                entry_bytes,
                offset_in_chunk: coord.offset_in_chunk,
                lease,
                entries: &m.entries,
            });
            if batch.len() >= DS41_STAGE_SLOTS_PER_BANK {
                flush_pinned(&mut batch, staging_banks, next_bank)?;
            }
        } else {
            let (path, file_offset, span_bytes) =
                experts.disk_fallback.resolve_path_span(layer_idx, m.eid)?;
            evicted_to_disk.push(FilegMiss {
                eid: m.eid,
                entries: m.entries.clone(),
                path,
                file_offset,
                entry_bytes: span_bytes,
            });
        }
    }
    flush_pinned(&mut batch, staging_banks, next_bank)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn stream_fileg_wave_to_gpu(
    rt: &Arc<CudaRuntime>,
    ds41: &DeepSeekV4Kernels,
    experts: &Ds41HybridExperts,
    staging_banks: &mut [Ds41MoeStagingBank; 2],
    next_bank: &mut usize,
    fg_bank: &PinnedHostMmap,
    fileg_dma_ev: &OwnedCuEvent,
    fileg_in_use: &mut bool,
    layer_idx: usize,
    fn_in_ptr: CuDevicePtr,
    inter_ptr: CuDevicePtr,
    delta_out_ptr: CuDevicePtr,
    max_entries: usize,
    max_blob: usize,
    blob_stride: usize,
    d: usize,
    moe_ff: usize,
    ne: usize,
    exl3_limit: f32,
    wave: &[FilegMiss],
    use_tc_gemm: bool,
) -> Result<(), ModelError> {
    if wave.is_empty() {
        return Ok(());
    }
    let meta_layout = carve_group_scratch(0, DS41_STAGE_SLOTS_PER_BANK, max_entries);
    let meta_total_bytes = compute_staging_meta_bytes(DS41_STAGE_SLOTS_PER_BANK, max_entries);

    let wave_res: Result<(), ModelError> = (|| {
        let mut sub_start = 0usize;
        while sub_start < wave.len() {
            let sub_end = (sub_start + DS41_STAGE_SLOTS_PER_BANK).min(wave.len());
            let sub = &wave[sub_start..sub_end];
            let ng = sub.len();

            let bank_slot = *next_bank;
            *next_bank ^= 1;
            let bank = &mut staging_banks[bank_slot];
            if bank.in_use {
                bank.compute_done_ev.synchronize()?;
                bank.in_use = false;
            }
            bank.leases.clear();

            let meta_buf = &mut bank.meta_host.as_bytes_mut()[..meta_total_bytes];
            meta_buf.fill(0);
            let mut ent_cursor = 0usize;
            let mut max_ent_in_grp = 1usize;

            for (gi, item) in sub.iter().enumerate() {
                let slot_dev_ptr = bank.blobs_gpu.dev_ptr() + (gi * max_blob) as u64;
                let bkt = experts.rate_buckets_host[layer_idx * ne + item.eid];
                let fg_off = (sub_start + gi) * blob_stride;
                rt.copy_htod_pinned_async(
                    slot_dev_ptr,
                    fg_bank,
                    fg_off,
                    item.entry_bytes,
                    rt.copy_stream,
                )?;

                let gp_off = meta_layout.grp_ptr as usize + gi * 8;
                meta_buf[gp_off..gp_off + 8].copy_from_slice(&slot_dev_ptr.to_le_bytes());
                let ge_off = meta_layout.grp_eid as usize + gi * 4;
                meta_buf[ge_off..ge_off + 4].copy_from_slice(&(item.eid as i32).to_le_bytes());
                let gb_off = meta_layout.grp_bkt as usize + gi;
                meta_buf[gb_off] = bkt;
                let gs_off = meta_layout.grp_start as usize + gi * 4;
                meta_buf[gs_off..gs_off + 4].copy_from_slice(&(ent_cursor as i32).to_le_bytes());

                max_ent_in_grp = max_ent_in_grp.max(item.entries.len());
                for &(tok, wt) in &item.entries {
                    let et_off = meta_layout.ent_tok as usize + ent_cursor * 4;
                    let ew_off = meta_layout.ent_wts as usize + ent_cursor * 4;
                    meta_buf[et_off..et_off + 4].copy_from_slice(&(tok as i32).to_le_bytes());
                    meta_buf[ew_off..ew_off + 4].copy_from_slice(&wt.to_le_bytes());
                    ent_cursor += 1;
                }
            }
            let gs_end_off = meta_layout.grp_start as usize + ng * 4;
            meta_buf[gs_end_off..gs_end_off + 4]
                .copy_from_slice(&(ent_cursor as i32).to_le_bytes());
            let ng_off = meta_layout.n_groups as usize;
            meta_buf[ng_off..ng_off + 4].copy_from_slice(&(ng as i32).to_le_bytes());

            launch_staged_bank_compute(
                rt,
                ds41,
                experts,
                bank,
                fn_in_ptr,
                inter_ptr,
                delta_out_ptr,
                max_entries,
                meta_total_bytes,
                d,
                moe_ff,
                ne,
                exl3_limit,
                ng,
                max_ent_in_grp,
                use_tc_gemm,
            )?;
            sub_start = sub_end;
        }
        fileg_dma_ev.record(rt.copy_stream)?;
        *fileg_in_use = true;
        Ok(())
    })();

    if let Err(e) = wave_res {
        let _ = rt.blocking_sync_copy();
        let _ = rt.blocking_sync_compute();
        *fileg_in_use = false;
        for bank in staging_banks.iter_mut() {
            bank.in_use = false;
            bank.leases.clear();
        }
        return Err(e);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn drain_fileg_waves(
    rt: &Arc<CudaRuntime>,
    ds41: &DeepSeekV4Kernels,
    experts: &Ds41HybridExperts,
    staging_banks: &mut [Ds41MoeStagingBank; 2],
    next_bank: &mut usize,
    fg0: &mut PinnedHostMmap,
    fg1: &mut PinnedHostMmap,
    fileg_dma_ev: &[OwnedCuEvent; 2],
    fileg_in_use: &mut [bool; 2],
    wave0_loaded_end: Option<usize>,
    layer_idx: usize,
    fn_in_ptr: CuDevicePtr,
    inter_ptr: CuDevicePtr,
    delta_out_ptr: CuDevicePtr,
    max_entries: usize,
    max_blob: usize,
    blob_stride: usize,
    d: usize,
    moe_ff: usize,
    ne: usize,
    exl3_limit: f32,
    fileg_misses: &[FilegMiss],
    target_parts: usize,
    use_tc_gemm: bool,
    cancel: Option<&AtomicBool>,
) -> Result<(), ModelError> {
    if fileg_misses.is_empty() {
        return Ok(());
    }
    if is_cancelled(cancel) {
        drain_staging_banks(staging_banks);
        drain_fileg_dma(fileg_dma_ev, fileg_in_use);
        return Err(ModelError::Cancelled);
    }
    let pool = experts.disk_fallback.direct_pool();
    let mut wave_ready_on_0 = match wave0_loaded_end {
        Some(w0_end) => (0usize, w0_end),
        None => {
            let w0_end = fileg_misses.len().min(DS41_FILEG_SLOTS_PER_BANK);
            if fileg_in_use[0] {
                fileg_dma_ev[0].synchronize()?;
                fileg_in_use[0] = false;
            }
            let spans = make_fileg_spans(&fileg_misses[..w0_end], blob_stride);
            let t_rd = Instant::now();
            let _ = fg0.read_spans_direct_sync(pool, &spans, target_parts)?;
            experts
                .disk_fallback
                .record_disk_reads(w0_end as u64, t_rd.elapsed().as_nanos() as u64);
            (0usize, w0_end)
        }
    };

    loop {
        if is_cancelled(cancel) {
            drain_staging_banks(staging_banks);
            drain_fileg_dma(fileg_dma_ev, fileg_in_use);
            return Err(ModelError::Cancelled);
        }
        let (cur_start, cur_end) = wave_ready_on_0;
        let next_start = cur_end;
        let next_end = (next_start + DS41_FILEG_SLOTS_PER_BANK).min(fileg_misses.len());
        if next_start < next_end {
            if fileg_in_use[1] {
                fileg_dma_ev[1].synchronize()?;
                fileg_in_use[1] = false;
            }
            let spans = make_fileg_spans(&fileg_misses[next_start..next_end], blob_stride);
            let t_rd1 = Instant::now();
            let g1 = fg1.read_spans_direct_async(pool, &spans, target_parts)?;
            let w_res = stream_fileg_wave_to_gpu(
                rt,
                ds41,
                experts,
                staging_banks,
                next_bank,
                fg0,
                &fileg_dma_ev[0],
                &mut fileg_in_use[0],
                layer_idx,
                fn_in_ptr,
                inter_ptr,
                delta_out_ptr,
                max_entries,
                max_blob,
                blob_stride,
                d,
                moe_ff,
                ne,
                exl3_limit,
                &fileg_misses[cur_start..cur_end],
                use_tc_gemm,
            );
            let g1_res = g1.wait();
            w_res?;
            let _ = g1_res?;
            experts.disk_fallback.record_disk_reads(
                (next_end - next_start) as u64,
                t_rd1.elapsed().as_nanos() as u64,
            );
        } else {
            stream_fileg_wave_to_gpu(
                rt,
                ds41,
                experts,
                staging_banks,
                next_bank,
                fg0,
                &fileg_dma_ev[0],
                &mut fileg_in_use[0],
                layer_idx,
                fn_in_ptr,
                inter_ptr,
                delta_out_ptr,
                max_entries,
                max_blob,
                blob_stride,
                d,
                moe_ff,
                ne,
                exl3_limit,
                &fileg_misses[cur_start..cur_end],
                use_tc_gemm,
            )?;
            break;
        }

        if is_cancelled(cancel) {
            drain_staging_banks(staging_banks);
            drain_fileg_dma(fileg_dma_ev, fileg_in_use);
            return Err(ModelError::Cancelled);
        }

        let next2_start = next_end;
        let next2_end = (next2_start + DS41_FILEG_SLOTS_PER_BANK).min(fileg_misses.len());
        if next2_start < next2_end {
            if fileg_in_use[0] {
                fileg_dma_ev[0].synchronize()?;
                fileg_in_use[0] = false;
            }
            let spans = make_fileg_spans(&fileg_misses[next2_start..next2_end], blob_stride);
            let t_rd0 = Instant::now();
            let g0 = fg0.read_spans_direct_async(pool, &spans, target_parts)?;
            let w_res = stream_fileg_wave_to_gpu(
                rt,
                ds41,
                experts,
                staging_banks,
                next_bank,
                fg1,
                &fileg_dma_ev[1],
                &mut fileg_in_use[1],
                layer_idx,
                fn_in_ptr,
                inter_ptr,
                delta_out_ptr,
                max_entries,
                max_blob,
                blob_stride,
                d,
                moe_ff,
                ne,
                exl3_limit,
                &fileg_misses[next_start..next_end],
                use_tc_gemm,
            );
            let g0_res = g0.wait();
            w_res?;
            let _ = g0_res?;
            experts.disk_fallback.record_disk_reads(
                (next2_end - next2_start) as u64,
                t_rd0.elapsed().as_nanos() as u64,
            );
            wave_ready_on_0 = (next2_start, next2_end);
        } else {
            stream_fileg_wave_to_gpu(
                rt,
                ds41,
                experts,
                staging_banks,
                next_bank,
                fg1,
                &fileg_dma_ev[1],
                &mut fileg_in_use[1],
                layer_idx,
                fn_in_ptr,
                inter_ptr,
                delta_out_ptr,
                max_entries,
                max_blob,
                blob_stride,
                d,
                moe_ff,
                ne,
                exl3_limit,
                &fileg_misses[next_start..next_end],
                use_tc_gemm,
            )?;
            break;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn enqueue_decode_moe_readback_dtoh(
    rt: &CudaRuntime,
    scr: &mut Ds41MoeRuntimeScratch,
    stream: CuStream,
    fn_in_ptr: CuDevicePtr,
    top_ids_ptr: CuDevicePtr,
    top_weights_ptr: CuDevicePtr,
    num_tokens: usize,
    hidden_size: usize,
    top_k: usize,
) -> Result<(), ModelError> {
    if num_tokens == 0 {
        return Ok(());
    }
    let n_entries = num_tokens * top_k;
    let rb_fn_off = 0usize;
    let rb_ids_off = align_up(8 * hidden_size * 4, TENSOR_ALIGN);
    let rb_wts_off = rb_ids_off + align_up(scr.max_tokens * top_k * 4, TENSOR_ALIGN);

    rt.copy_dtoh_pinned_async(
        &mut scr.readback_host,
        rb_fn_off,
        fn_in_ptr,
        num_tokens * hidden_size * 4,
        stream,
    )?;
    rt.copy_dtoh_pinned_async(
        &mut scr.readback_host,
        rb_ids_off,
        top_ids_ptr,
        n_entries * 4,
        stream,
    )?;
    rt.copy_dtoh_pinned_async(
        &mut scr.readback_host,
        rb_wts_off,
        top_weights_ptr,
        n_entries * 4,
        stream,
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn enqueue_decode_shared_and_hit_moe_gpu(
    ds41: &DeepSeekV4Kernels,
    sm89: &Sm89Kernels,
    gemm: &NvrtcGemmBackend,
    meta: &DeepSeek41GgufMeta,
    layer_idx: usize,
    layer_dense: &Ds41LayerDenseGpu,
    lora: &Ds41GpuLoraSet,
    experts: &Ds41HybridExperts,
    scr: &Ds41MoeRuntimeScratch,
    stream: CuStream,
    fn_in_ptr: CuDevicePtr,
    top_ids_ptr: CuDevicePtr,
    top_weights_ptr: CuDevicePtr,
    delta_out_ptr: CuDevicePtr,
    num_tokens: usize,
    xn_already_q8_1: bool,
    decode_scr_xn: Option<Ds41DecodeScratchSlice>,
    decode_scr_aux: Option<Ds41DecodeScratchSlice>,
    stamp_cfg: Option<(CuDevicePtr, u32)>,
) -> Result<(), ModelError> {
    if num_tokens == 0 {
        return Ok(());
    }
    let d = meta.hidden_size;
    let ne = meta.num_experts;
    let top_k = meta.num_experts_per_tok;
    let moe_ff = meta.moe_intermediate_size;
    let shared_ff = scr.shared_ff;
    let exl3_limit = experts.pack.header.swiglu_limit;
    let shexp_limit = meta.swiglu_limit as f32;
    let n_entries = num_tokens * top_k;
    let max_groups = n_entries.min(ne).max(1);
    let layer_expert_ptrs = experts.expert_ptrs_gpu.dev_ptr() + (layer_idx * ne * 8) as u64;
    let layer_rate_buckets = experts.rate_buckets_gpu.dev_ptr() + (layer_idx * ne) as u64;

    launch_shared_expert_on_stream(
        stream,
        ds41,
        sm89,
        gemm,
        layer_idx,
        layer_dense,
        lora,
        scr,
        fn_in_ptr,
        delta_out_ptr,
        num_tokens,
        shared_ff,
        shexp_limit,
        xn_already_q8_1,
        decode_scr_xn,
        decode_scr_aux,
    )?;
    if let Some((st_dst, st_base)) = stamp_cfg {
        ds41.launch_record_globaltimer_u64(stream, st_dst, st_base + 5)?;
    }

    let gp = carve_group_scratch(scr.group_scratch_gpu.dev_ptr(), max_groups, n_entries);
    ds41.launch_dspark_build_groups(
        stream,
        Ds41DSparkBuildGroupsParams {
            top_ids: top_ids_ptr,
            top_weights: Some(top_weights_ptr),
            expert_ptrs: Some(layer_expert_ptrs),
            rate_buckets: Some(layer_rate_buckets),
            grp_ptr_out: gp.grp_ptr,
            grp_eid_out: Some(gp.grp_eid),
            grp_bucket_out: Some(gp.grp_bkt),
            grp_start_out: gp.grp_start,
            n_groups_out: gp.n_groups,
            ent_tok_out: gp.ent_tok,
            ent_weights_out: Some(gp.ent_wts),
            out_to_zero: None,
            num_tokens: num_tokens as u32,
            top_k: top_k as u32,
            num_experts: ne as u32,
            out_zero_floats: 0,
        },
    )?;
    if let Some((st_dst, st_base)) = stamp_cfg {
        ds41.launch_record_globaltimer_u64(stream, st_dst, st_base + 6)?;
    }
    ds41.launch_exl3_grouped_gu_swiglu_gemv(
        stream,
        Ds41Exl3GroupedGuSwigluParams {
            rate_descs: experts.rate_descs_gpu.dev_ptr(),
            expert_ptrs: Some(layer_expert_ptrs),
            rate_buckets: Some(layer_rate_buckets),
            grp_ptr: Some(gp.grp_ptr),
            grp_eid: Some(gp.grp_eid),
            grp_bucket: Some(gp.grp_bkt),
            grp_start: gp.grp_start,
            n_groups_ptr: Some(gp.n_groups),
            ent_tok: Some(gp.ent_tok),
            ent_dst: None,
            x: fn_in_ptr,
            inter_out: gp.inter,
            n_embd: d as u32,
            n_ff: moe_ff as u32,
            num_experts: ne as u32,
            num_rate_descs: experts.rate_descs_host.len() as u32,
            max_groups: max_groups as u32,
            max_entries_per_group: num_tokens as u32,
            swiglu_limit: exl3_limit,
        },
    )?;
    ds41.launch_exl3_grouped_down_accum_gemv(
        stream,
        Ds41Exl3GroupedDownParams {
            rate_descs: experts.rate_descs_gpu.dev_ptr(),
            expert_ptrs: Some(layer_expert_ptrs),
            rate_buckets: Some(layer_rate_buckets),
            grp_ptr: Some(gp.grp_ptr),
            grp_eid: Some(gp.grp_eid),
            grp_bucket: Some(gp.grp_bkt),
            grp_start: gp.grp_start,
            n_groups_ptr: Some(gp.n_groups),
            ent_src: None,
            ent_tok: Some(gp.ent_tok),
            ent_weights: Some(gp.ent_wts),
            inter_in: gp.inter,
            out: delta_out_ptr,
            n_embd: d as u32,
            n_ff: moe_ff as u32,
            num_experts: ne as u32,
            num_rate_descs: experts.rate_descs_host.len() as u32,
            max_groups: max_groups as u32,
            max_entries_per_group: num_tokens as u32,
            atomic_accum: true,
        },
    )?;
    if let Some((st_dst, st_base)) = stamp_cfg {
        ds41.launch_record_globaltimer_u64(stream, st_dst, st_base + 7)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn finish_decode_moe_after_readback(
    rt: &Arc<CudaRuntime>,
    ds41: &DeepSeekV4Kernels,
    meta: &DeepSeek41GgufMeta,
    layer_idx: usize,
    experts: &mut Ds41HybridExperts,
    scr: &mut Ds41MoeRuntimeScratch,
    fn_in_ptr: CuDevicePtr,
    delta_out_ptr: CuDevicePtr,
    num_tokens: usize,
    stamp_cfg: Option<(CuDevicePtr, u32)>,
    cancel: Option<&AtomicBool>,
) -> Result<u64, ModelError> {
    if num_tokens == 0 {
        return Ok(0);
    }
    let d = meta.hidden_size;
    let ne = meta.num_experts;
    let top_k = meta.num_experts_per_tok;
    let moe_ff = meta.moe_intermediate_size;
    let exl3_limit = experts.pack.header.swiglu_limit;
    let n_entries = num_tokens * top_k;
    let max_groups = n_entries.min(ne).max(1);
    let max_entries = scr.max_tokens * scr.top_k;
    let max_blob = scr.max_blob_bytes;
    let blob_stride = scr.blob_stride;
    let gp = carve_group_scratch(scr.group_scratch_gpu.dev_ptr(), max_groups, n_entries);

    let rb_fn_off = 0usize;
    let rb_ids_off = align_up(8 * d * 4, TENSOR_ALIGN);
    let rb_wts_off = rb_ids_off + align_up(scr.max_tokens * top_k * 4, TENSOR_ALIGN);

    let t_rb = Instant::now();
    scr.readback_ev.synchronize()?;
    experts.decode_readback_ns = experts
        .decode_readback_ns
        .saturating_add(t_rb.elapsed().as_nanos() as u64);

    let recycle_vec = |pool: &mut Vec<Vec<(usize, f32)>>, mut v: Vec<(usize, f32)>| {
        if pool.len() < 128 {
            v.clear();
            pool.push(v);
        }
    };
    while let Some((_, v)) = scr.decode_cold_groups.pop() {
        recycle_vec(&mut scr.decode_entry_pool, v);
    }
    while let Some(m) = scr.decode_ram_misses.pop() {
        recycle_vec(&mut scr.decode_entry_pool, m.entries);
    }
    while let Some(m) = scr.decode_fileg_misses.pop() {
        recycle_vec(&mut scr.decode_entry_pool, m.entries);
    }
    while let Some((_, v)) = scr.decode_cpu_vec.pop() {
        recycle_vec(&mut scr.decode_entry_pool, v);
    }
    scr.decode_routed_eids.clear();

    let mut hit_eids = [0usize; 128];
    let mut n_hit_unique = 0usize;
    let mut layer_hit_lookups = 0u64;
    let mut layer_miss_lookups = 0u64;
    {
        let rb_bytes = scr.readback_host.as_bytes();
        for idx in 0..n_entries {
            let tok = idx / top_k;
            let id_b = &rb_bytes[rb_ids_off + idx * 4..rb_ids_off + (idx + 1) * 4];
            let wt_b = &rb_bytes[rb_wts_off + idx * 4..rb_wts_off + (idx + 1) * 4];
            let eid_i32 = i32::from_le_bytes([id_b[0], id_b[1], id_b[2], id_b[3]]);
            let wt = f32::from_le_bytes([wt_b[0], wt_b[1], wt_b[2], wt_b[3]]);
            if eid_i32 < 0 || (eid_i32 as usize) >= ne {
                continue;
            }
            let eid = eid_i32 as usize;
            scr.decode_routed_eids.push(eid);
            let is_res = experts.expert_ptrs_shadow[layer_idx * ne + eid] != 0;
            if is_res {
                experts.total_hits += 1;
                experts.decode_hits += 1;
                layer_hit_lookups += 1;
                if n_hit_unique < hit_eids.len() && !hit_eids[..n_hit_unique].contains(&eid) {
                    hit_eids[n_hit_unique] = eid;
                    n_hit_unique += 1;
                }
            } else {
                experts.total_misses += 1;
                experts.decode_misses += 1;
                layer_miss_lookups += 1;
                if let Some((_, existing)) = scr
                    .decode_cold_groups
                    .iter_mut()
                    .find(|(ceid, _)| *ceid == eid)
                {
                    existing.push((tok, wt));
                } else {
                    let mut v = scr
                        .decode_entry_pool
                        .pop()
                        .unwrap_or_else(|| Vec::with_capacity(8));
                    v.push((tok, wt));
                    scr.decode_cold_groups.push((eid, v));
                }
            }
        }
    }
    experts.decode_hit_experts = experts
        .decode_hit_experts
        .saturating_add(n_hit_unique as u64);
    if let Some(c) = experts.layer_decode_vram_hits.get_mut(layer_idx) {
        *c = c.saturating_add(layer_hit_lookups);
    }
    if let Some(c) = experts.layer_total_vram_hits.get_mut(layer_idx) {
        *c = c.saturating_add(layer_hit_lookups);
    }
    let mut hit_exl3_bytes = 0u64;
    for &eid in &hit_eids[..n_hit_unique] {
        let bkt = experts.rate_buckets_host[layer_idx * ne + eid] as usize;
        hit_exl3_bytes =
            hit_exl3_bytes.saturating_add(u64::from(experts.rate_descs_host[bkt].total_bytes));
    }

    if !scr.decode_cold_groups.is_empty() {
        if is_cancelled(cancel) {
            scr.drain_staging();
            return Err(ModelError::Cancelled);
        }
        scr.decode_cold_groups.sort_unstable_by_key(|&(eid, _)| eid);
        experts.layer_calls[layer_idx] = experts.layer_calls[layer_idx].saturating_add(1);
        let lc = experts.layer_calls[layer_idx];

        while let Some((eid, entries)) = scr.decode_cold_groups.pop() {
            let flat = layer_idx * ne + eid;
            let recurring = experts.last_miss_step[flat] > 0
                && lc.saturating_sub(experts.last_miss_step[flat]) <= 4;
            experts.last_miss_step[flat] = lc;
            let coord = experts.expert_store.locate(layer_idx, eid)?;
            if experts.expert_store.is_chunk_mapped(coord.chunk_idx) {
                let score = entries.len() * 2 + usize::from(recurring);
                scr.decode_ram_misses.push(RamMiss {
                    eid,
                    entries,
                    score,
                });
            } else {
                let (path, file_offset, entry_bytes) =
                    experts.disk_fallback.resolve_path_span(layer_idx, eid)?;
                scr.decode_fileg_misses.push(FilegMiss {
                    eid,
                    entries,
                    path,
                    file_offset,
                    entry_bytes,
                });
            }
        }

        scr.decode_ram_misses
            .sort_unstable_by(|a, b| b.score.cmp(&a.score).then_with(|| a.eid.cmp(&b.eid)));
        let n_ram = scr.decode_ram_misses.len();
        let n_pcie = if n_ram == 0 {
            0
        } else if n_ram == 1 {
            usize::from(num_tokens > 1 || scr.decode_fileg_misses.is_empty())
        } else {
            ((n_ram * 62) + 50) / 100
        };
        while scr.decode_ram_misses.len() > n_pcie {
            if let Some(m) = scr.decode_ram_misses.pop() {
                scr.decode_cpu_vec.push((m.eid, m.entries));
            }
        }
        scr.decode_cpu_vec.reverse();

        scr.decode_fileg_misses.sort_unstable_by(|a, b| {
            a.path
                .cmp(&b.path)
                .then_with(|| a.file_offset.cmp(&b.file_offset))
                .then_with(|| a.eid.cmp(&b.eid))
        });

        let n_floats = num_tokens * d;
        if !scr.decode_cpu_vec.is_empty() {
            if scr.decode_host_x.len() < n_floats {
                scr.decode_host_x.resize(n_floats, 0.0);
            }
            let rb_bytes = scr.readback_host.as_bytes();
            for (i, &c) in rb_bytes[rb_fn_off..rb_fn_off + n_floats * 4]
                .as_chunks::<4>()
                .0
                .iter()
                .enumerate()
            {
                scr.decode_host_x[i] = f32::from_le_bytes(c);
            }
        }

        let [fg0, fg1] = &mut scr.fileg_host;
        let fileg_dma_ev = &scr.fileg_dma_ev;
        let fileg_in_use = &mut scr.fileg_in_use;
        let staging_banks = &mut scr.staging_banks;
        let next_bank = &mut scr.next_bank;
        let cold_out_host = &mut scr.cold_out_host;
        let cold_upload_ev = &scr.cold_upload_ev;
        let cold_upload_in_flight = &mut scr.cold_upload_in_flight;
        let pair_sum_gpu = &scr.pair_sum_gpu;
        let pcie_list = &scr.decode_ram_misses;
        let fileg_misses = &mut scr.decode_fileg_misses;
        let cpu_vec = &scr.decode_cpu_vec;
        let host_x = &scr.decode_host_x;
        let cold_out = &mut scr.decode_cold_out;
        let bell_tmp = &mut scr.decode_bell_tmp;

        let first_pcie_len = pcie_list.len().min(2 * DS41_STAGE_SLOTS_PER_BANK);
        let (pcie_first, pcie_rest) = pcie_list.split_at(first_pcie_len);
        let n_cpu_experts = cpu_vec.len() as u64;
        let mut pcie_evicted_to_disk = 0usize;
        let mut pcie_ns_accum = 0u64;
        let mut cpu_ns_accum = 0u64;
        let mut fileg_ns_accum = 0u64;
        let direct_pool = Arc::clone(experts.disk_fallback.direct_pool());

        let wave0_loaded_end = {
            let initial_g0 = if !fileg_misses.is_empty() {
                let t_fg0_sub = Instant::now();
                let w0_end = fileg_misses.len().min(DS41_FILEG_SLOTS_PER_BANK);
                if fileg_in_use[0] {
                    fileg_dma_ev[0].synchronize()?;
                    fileg_in_use[0] = false;
                }
                let spans = make_fileg_spans(&fileg_misses[..w0_end], blob_stride);
                let guard = fg0.read_spans_direct_async(&direct_pool, &spans, 16)?;
                fileg_ns_accum =
                    fileg_ns_accum.saturating_add(t_fg0_sub.elapsed().as_nanos() as u64);
                Some((guard, w0_end, t_fg0_sub))
            } else {
                None
            };

            if !pcie_first.is_empty() {
                let t_p0 = Instant::now();
                let fg_before = fileg_misses.len();
                let r0 = stream_ram_misses_to_gpu(
                    rt,
                    ds41,
                    experts,
                    staging_banks,
                    next_bank,
                    layer_idx,
                    fn_in_ptr,
                    gp.inter,
                    delta_out_ptr,
                    max_entries,
                    max_blob,
                    d,
                    moe_ff,
                    ne,
                    exl3_limit,
                    pcie_first,
                    fileg_misses,
                    false,
                    cancel,
                );
                if let Err(e) = r0 {
                    if let Some((guard, _, _)) = initial_g0 {
                        let _ = guard.wait();
                    }
                    return Err(e);
                }
                pcie_evicted_to_disk += fileg_misses.len().saturating_sub(fg_before);
                pcie_ns_accum = pcie_ns_accum.saturating_add(t_p0.elapsed().as_nanos() as u64);
            }

            if !cpu_vec.is_empty() {
                if is_cancelled(cancel) {
                    if let Some((guard, _, _)) = initial_g0 {
                        let _ = guard.wait();
                    }
                    drain_staging_banks(staging_banks);
                    drain_fileg_dma(fileg_dma_ev, fileg_in_use);
                    return Err(ModelError::Cancelled);
                }
                let t_cpu = Instant::now();
                if *cold_upload_in_flight {
                    if !cold_upload_ev.query_ready()? {
                        cold_upload_ev.synchronize()?;
                    }
                    *cold_upload_in_flight = false;
                }
                if cold_out.len() < n_floats {
                    cold_out.resize(n_floats, 0.0);
                }
                cold_out[..n_floats].fill(0.0);
                if bell_tmp.len() < d {
                    bell_tmp.resize(d, 0.0);
                }
                dispatch_cold_experts_bell_with_tmp(
                    experts,
                    layer_idx,
                    d,
                    moe_ff,
                    exl3_limit,
                    &host_x[..n_floats],
                    cpu_vec,
                    &mut cold_out[..n_floats],
                    &mut bell_tmp[..d],
                )?;
                write_f32_le(
                    &cold_out[..n_floats],
                    &mut cold_out_host.as_bytes_mut()[..n_floats * 4],
                );
                rt.copy_htod_pinned_async(
                    pair_sum_gpu.dev_ptr(),
                    cold_out_host,
                    0,
                    n_floats * 4,
                    rt.compute_stream,
                )?;
                cold_upload_ev.record(rt.compute_stream)?;
                *cold_upload_in_flight = true;

                ds41.launch_add_inplace_f32(
                    rt.compute_stream,
                    Ds41AddInplaceParams {
                        dst: delta_out_ptr,
                        delta: pair_sum_gpu.dev_ptr(),
                        n: n_floats as u32,
                    },
                )?;
                cpu_ns_accum = cpu_ns_accum.saturating_add(t_cpu.elapsed().as_nanos() as u64);
            }

            if !pcie_rest.is_empty() {
                let t_p1 = Instant::now();
                let fg_before = fileg_misses.len();
                let r1 = stream_ram_misses_to_gpu(
                    rt,
                    ds41,
                    experts,
                    staging_banks,
                    next_bank,
                    layer_idx,
                    fn_in_ptr,
                    gp.inter,
                    delta_out_ptr,
                    max_entries,
                    max_blob,
                    d,
                    moe_ff,
                    ne,
                    exl3_limit,
                    pcie_rest,
                    fileg_misses,
                    false,
                    cancel,
                );
                if let Err(e) = r1 {
                    if let Some((guard, _, _)) = initial_g0 {
                        let _ = guard.wait();
                    }
                    return Err(e);
                }
                pcie_evicted_to_disk += fileg_misses.len().saturating_sub(fg_before);
                pcie_ns_accum = pcie_ns_accum.saturating_add(t_p1.elapsed().as_nanos() as u64);
            }

            if let Some((guard, w0_end, t_fg0_sub)) = initial_g0 {
                let t_wait = Instant::now();
                let _ = guard.wait()?;
                fileg_ns_accum = fileg_ns_accum.saturating_add(t_wait.elapsed().as_nanos() as u64);
                experts
                    .disk_fallback
                    .record_disk_reads(w0_end as u64, t_fg0_sub.elapsed().as_nanos() as u64);
                Some(w0_end)
            } else {
                None
            }
        };

        if !fileg_misses.is_empty() {
            let t_fg = Instant::now();
            drain_fileg_waves(
                rt,
                ds41,
                experts,
                staging_banks,
                next_bank,
                fg0,
                fg1,
                fileg_dma_ev,
                fileg_in_use,
                wave0_loaded_end,
                layer_idx,
                fn_in_ptr,
                gp.inter,
                delta_out_ptr,
                max_entries,
                max_blob,
                blob_stride,
                d,
                moe_ff,
                ne,
                exl3_limit,
                fileg_misses,
                16,
                false,
                cancel,
            )?;
            fileg_ns_accum = fileg_ns_accum.saturating_add(t_fg.elapsed().as_nanos() as u64);
        }

        let disk_lookups: u64 = fileg_misses.iter().map(|m| m.entries.len() as u64).sum();
        let ram_lookups = layer_miss_lookups.saturating_sub(disk_lookups);
        if let Some(c) = experts.layer_decode_ram_hits.get_mut(layer_idx) {
            *c = c.saturating_add(ram_lookups);
        }
        if let Some(c) = experts.layer_decode_disk_misses.get_mut(layer_idx) {
            *c = c.saturating_add(disk_lookups);
        }
        if let Some(c) = experts.layer_total_ram_hits.get_mut(layer_idx) {
            *c = c.saturating_add(ram_lookups);
        }
        if let Some(c) = experts.layer_total_disk_misses.get_mut(layer_idx) {
            *c = c.saturating_add(disk_lookups);
        }
        if let Some(c) = experts.layer_disk_fallback_ns.get_mut(layer_idx) {
            *c = c.saturating_add(fileg_ns_accum);
        }
        experts.decode_pcie_experts = experts
            .decode_pcie_experts
            .saturating_add(pcie_list.len().saturating_sub(pcie_evicted_to_disk) as u64);
        experts.decode_cpu_experts = experts.decode_cpu_experts.saturating_add(n_cpu_experts);
        experts.decode_fileg_experts = experts
            .decode_fileg_experts
            .saturating_add(fileg_misses.len() as u64);
        experts.decode_pcie_ns = experts.decode_pcie_ns.saturating_add(pcie_ns_accum);
        experts.decode_cpu_ns = experts.decode_cpu_ns.saturating_add(cpu_ns_accum);
        experts.decode_fileg_ns = experts.decode_fileg_ns.saturating_add(fileg_ns_accum);
    }

    maybe_promote_hot_misses(rt, experts, layer_idx, &scr.decode_routed_eids)?;
    if let Some((st_dst, st_base)) = stamp_cfg {
        ds41.launch_record_globaltimer_u64(rt.compute_stream, st_dst, st_base + 8)?;
    }
    Ok(hit_exl3_bytes)
}

#[allow(clippy::too_many_arguments)]
pub fn execute_layer_shared_and_hybrid_moe(
    rt: &Arc<CudaRuntime>,
    ds41: &DeepSeekV4Kernels,
    sm89: &Sm89Kernels,
    gemm: &NvrtcGemmBackend,
    meta: &DeepSeek41GgufMeta,
    layer_idx: usize,
    layer_dense: &Ds41LayerDenseGpu,
    lora: &Ds41GpuLoraSet,
    experts: &mut Ds41HybridExperts,
    scr: &mut Ds41MoeRuntimeScratch,
    fn_in_ptr: CuDevicePtr,
    top_ids_ptr: CuDevicePtr,
    top_weights_ptr: CuDevicePtr,
    delta_out_ptr: CuDevicePtr,
    num_tokens: usize,
    is_decode: bool,
    xn_already_q8_1: bool,
    decode_scr_xn: Option<Ds41DecodeScratchSlice>,
    decode_scr_aux: Option<Ds41DecodeScratchSlice>,
    stamp_cfg: Option<(CuDevicePtr, u32)>,
    cancel: Option<&AtomicBool>,
) -> Result<u64, ModelError> {
    if num_tokens == 0 {
        return Ok(0);
    }
    let d = meta.hidden_size;
    let ne = meta.num_experts;
    let top_k = meta.num_experts_per_tok;
    let moe_ff = meta.moe_intermediate_size;
    let shared_ff = scr.shared_ff;
    let exl3_limit = experts.pack.header.swiglu_limit;
    let shexp_limit = meta.swiglu_limit as f32;
    let n_entries = num_tokens * top_k;
    let max_groups = n_entries.min(ne).max(1);

    let layer_expert_ptrs = experts.expert_ptrs_gpu.dev_ptr() + (layer_idx * ne * 8) as u64;
    let layer_rate_buckets = experts.rate_buckets_gpu.dev_ptr() + (layer_idx * ne) as u64;

    if is_decode && num_tokens <= 8 {
        let s = rt.compute_stream;
        enqueue_decode_moe_readback_dtoh(
            rt,
            scr,
            s,
            fn_in_ptr,
            top_ids_ptr,
            top_weights_ptr,
            num_tokens,
            d,
            top_k,
        )?;
        scr.readback_ev.record(s)?;
        enqueue_decode_shared_and_hit_moe_gpu(
            ds41,
            sm89,
            gemm,
            meta,
            layer_idx,
            layer_dense,
            lora,
            experts,
            scr,
            s,
            fn_in_ptr,
            top_ids_ptr,
            top_weights_ptr,
            delta_out_ptr,
            num_tokens,
            xn_already_q8_1,
            decode_scr_xn,
            decode_scr_aux,
            stamp_cfg,
        )?;
        return finish_decode_moe_after_readback(
            rt,
            ds41,
            meta,
            layer_idx,
            experts,
            scr,
            fn_in_ptr,
            delta_out_ptr,
            num_tokens,
            stamp_cfg,
            cancel,
        );
    }

    let rb_ids_off = 0usize;
    let rb_wts_off = align_up(n_entries * 4, TENSOR_ALIGN);
    rt.copy_dtoh_pinned_async(
        &mut scr.readback_host,
        rb_ids_off,
        top_ids_ptr,
        n_entries * 4,
        rt.compute_stream,
    )?;
    rt.copy_dtoh_pinned_async(
        &mut scr.readback_host,
        rb_wts_off,
        top_weights_ptr,
        n_entries * 4,
        rt.compute_stream,
    )?;
    scr.readback_ev.record(rt.compute_stream)?;

    launch_shared_expert_on_stream(
        rt.compute_stream,
        ds41,
        sm89,
        gemm,
        layer_idx,
        layer_dense,
        lora,
        scr,
        fn_in_ptr,
        delta_out_ptr,
        num_tokens,
        shared_ff,
        shexp_limit,
        false,
        None,
        None,
    )?;

    let gp = carve_group_scratch(scr.group_scratch_gpu.dev_ptr(), max_groups, n_entries);
    ds41.launch_dspark_build_groups(
        rt.compute_stream,
        Ds41DSparkBuildGroupsParams {
            top_ids: top_ids_ptr,
            top_weights: Some(top_weights_ptr),
            expert_ptrs: Some(layer_expert_ptrs),
            rate_buckets: Some(layer_rate_buckets),
            grp_ptr_out: gp.grp_ptr,
            grp_eid_out: Some(gp.grp_eid),
            grp_bucket_out: Some(gp.grp_bkt),
            grp_start_out: gp.grp_start,
            n_groups_out: gp.n_groups,
            ent_tok_out: gp.ent_tok,
            ent_weights_out: Some(gp.ent_wts),
            out_to_zero: None,
            num_tokens: num_tokens as u32,
            top_k: top_k as u32,
            num_experts: ne as u32,
            out_zero_floats: 0,
        },
    )?;
    ds41.launch_exl3_grouped_tc_gu_swiglu_gemm(
        rt.compute_stream,
        Ds41Exl3GroupedGuSwigluParams {
            rate_descs: experts.rate_descs_gpu.dev_ptr(),
            expert_ptrs: Some(layer_expert_ptrs),
            rate_buckets: Some(layer_rate_buckets),
            grp_ptr: Some(gp.grp_ptr),
            grp_eid: Some(gp.grp_eid),
            grp_bucket: Some(gp.grp_bkt),
            grp_start: gp.grp_start,
            n_groups_ptr: Some(gp.n_groups),
            ent_tok: Some(gp.ent_tok),
            ent_dst: None,
            x: fn_in_ptr,
            inter_out: gp.inter,
            n_embd: d as u32,
            n_ff: moe_ff as u32,
            num_experts: ne as u32,
            num_rate_descs: experts.rate_descs_host.len() as u32,
            max_groups: max_groups as u32,
            max_entries_per_group: num_tokens as u32,
            swiglu_limit: exl3_limit,
        },
    )?;
    ds41.launch_exl3_grouped_tc_down_gemm(
        rt.compute_stream,
        Ds41Exl3GroupedDownParams {
            rate_descs: experts.rate_descs_gpu.dev_ptr(),
            expert_ptrs: Some(layer_expert_ptrs),
            rate_buckets: Some(layer_rate_buckets),
            grp_ptr: Some(gp.grp_ptr),
            grp_eid: Some(gp.grp_eid),
            grp_bucket: Some(gp.grp_bkt),
            grp_start: gp.grp_start,
            n_groups_ptr: Some(gp.n_groups),
            ent_src: None,
            ent_tok: Some(gp.ent_tok),
            ent_weights: Some(gp.ent_wts),
            inter_in: gp.inter,
            out: delta_out_ptr,
            n_embd: d as u32,
            n_ff: moe_ff as u32,
            num_experts: ne as u32,
            num_rate_descs: experts.rate_descs_host.len() as u32,
            max_groups: max_groups as u32,
            max_entries_per_group: num_tokens as u32,
            atomic_accum: true,
        },
    )?;

    scr.readback_ev.synchronize()?;
    let mut cold_groups: BTreeMap<usize, Vec<(usize, f32)>> = BTreeMap::new();
    let mut pf_hit_lookups = 0u64;
    let mut pf_miss_lookups = 0u64;
    {
        let rb_bytes = scr.readback_host.as_bytes();
        for idx in 0..n_entries {
            let tok = idx / top_k;
            let id_b = &rb_bytes[rb_ids_off + idx * 4..rb_ids_off + (idx + 1) * 4];
            let wt_b = &rb_bytes[rb_wts_off + idx * 4..rb_wts_off + (idx + 1) * 4];
            let eid_i32 = i32::from_le_bytes([id_b[0], id_b[1], id_b[2], id_b[3]]);
            let wt = f32::from_le_bytes([wt_b[0], wt_b[1], wt_b[2], wt_b[3]]);
            if eid_i32 < 0 || (eid_i32 as usize) >= ne {
                continue;
            }
            let eid = eid_i32 as usize;
            let is_res = experts.expert_ptrs_shadow[layer_idx * ne + eid] != 0;
            if is_res {
                experts.total_hits += 1;
                pf_hit_lookups += 1;
            } else {
                experts.total_misses += 1;
                pf_miss_lookups += 1;
                cold_groups.entry(eid).or_default().push((tok, wt));
            }
        }
    }
    if let Some(c) = experts.layer_total_vram_hits.get_mut(layer_idx) {
        *c = c.saturating_add(pf_hit_lookups);
    }

    if !cold_groups.is_empty() {
        if is_cancelled(cancel) {
            scr.drain_staging();
            return Err(ModelError::Cancelled);
        }
        let (pf_disk_lookups, pf_disk_ns) = execute_prefill_cold_experts_double_buffered(
            rt,
            ds41,
            experts,
            scr,
            layer_idx,
            fn_in_ptr,
            gp.inter,
            delta_out_ptr,
            d,
            moe_ff,
            ne,
            exl3_limit,
            cold_groups,
            cancel,
        )?;
        let pf_ram_lookups = pf_miss_lookups.saturating_sub(pf_disk_lookups);
        if let Some(c) = experts.layer_total_ram_hits.get_mut(layer_idx) {
            *c = c.saturating_add(pf_ram_lookups);
        }
        if let Some(c) = experts.layer_total_disk_misses.get_mut(layer_idx) {
            *c = c.saturating_add(pf_disk_lookups);
        }
        if let Some(c) = experts.layer_disk_fallback_ns.get_mut(layer_idx) {
            *c = c.saturating_add(pf_disk_ns);
        }
    }

    Ok(0)
}

#[allow(clippy::too_many_arguments)]
fn execute_prefill_cold_experts_double_buffered(
    rt: &Arc<CudaRuntime>,
    ds41: &DeepSeekV4Kernels,
    experts: &Ds41HybridExperts,
    scr: &mut Ds41MoeRuntimeScratch,
    layer_idx: usize,
    fn_in_ptr: CuDevicePtr,
    inter_ptr: CuDevicePtr,
    delta_out_ptr: CuDevicePtr,
    d: usize,
    moe_ff: usize,
    ne: usize,
    exl3_limit: f32,
    cold_groups: BTreeMap<usize, Vec<(usize, f32)>>,
    cancel: Option<&AtomicBool>,
) -> Result<(u64, u64), ModelError> {
    let max_entries = scr.max_tokens * scr.top_k;
    let max_blob = scr.max_blob_bytes;
    let blob_stride = scr.blob_stride;

    let mut ram_cold: Vec<RamMiss> = Vec::new();
    let mut disk_cold: Vec<FilegMiss> = Vec::new();
    for (eid, entries) in cold_groups {
        let coord = experts.expert_store.locate(layer_idx, eid)?;
        if experts.expert_store.is_chunk_mapped(coord.chunk_idx) {
            let score = entries.len();
            ram_cold.push(RamMiss {
                eid,
                entries,
                score,
            });
        } else {
            let (path, file_offset, entry_bytes) =
                experts.disk_fallback.resolve_path_span(layer_idx, eid)?;
            disk_cold.push(FilegMiss {
                eid,
                entries,
                path,
                file_offset,
                entry_bytes,
            });
        }
    }

    disk_cold.sort_unstable_by(|a, b| {
        a.path
            .cmp(&b.path)
            .then_with(|| a.file_offset.cmp(&b.file_offset))
            .then_with(|| a.eid.cmp(&b.eid))
    });

    let [fg0, fg1] = &mut scr.fileg_host;
    let fileg_dma_ev = &scr.fileg_dma_ev;
    let fileg_in_use = &mut scr.fileg_in_use;
    let staging_banks = &mut scr.staging_banks;
    let next_bank = &mut scr.next_bank;

    let wave0_loaded_end = {
        let initial_g0 = if !disk_cold.is_empty() {
            let w0_end = disk_cold.len().min(DS41_FILEG_SLOTS_PER_BANK);
            if fileg_in_use[0] {
                fileg_dma_ev[0].synchronize()?;
                fileg_in_use[0] = false;
            }
            let spans = make_fileg_spans(&disk_cold[..w0_end], blob_stride);
            let t_rd = Instant::now();
            let guard =
                fg0.read_spans_direct_async(experts.disk_fallback.direct_pool(), &spans, 24)?;
            Some((guard, w0_end, t_rd))
        } else {
            None
        };

        let ram_res = if !ram_cold.is_empty() {
            stream_ram_misses_to_gpu(
                rt,
                ds41,
                experts,
                staging_banks,
                next_bank,
                layer_idx,
                fn_in_ptr,
                inter_ptr,
                delta_out_ptr,
                max_entries,
                max_blob,
                d,
                moe_ff,
                ne,
                exl3_limit,
                &ram_cold,
                &mut disk_cold,
                true,
                cancel,
            )
        } else {
            Ok(())
        };

        if let Some((guard, w0_end, t_rd)) = initial_g0 {
            let g0_res = guard.wait();
            let ns0 = t_rd.elapsed().as_nanos() as u64;
            if ram_res.is_ok() {
                let _ = g0_res?;
                experts.disk_fallback.record_disk_reads(w0_end as u64, ns0);
            }
            ram_res?;
            Some((w0_end, ns0))
        } else {
            ram_res?;
            None
        }
    };

    let mut total_disk_ns = wave0_loaded_end.map_or(0, |(_, ns)| ns);
    if !disk_cold.is_empty() {
        let t_drain = Instant::now();
        drain_fileg_waves(
            rt,
            ds41,
            experts,
            staging_banks,
            next_bank,
            fg0,
            fg1,
            fileg_dma_ev,
            fileg_in_use,
            wave0_loaded_end.map(|(e, _)| e),
            layer_idx,
            fn_in_ptr,
            inter_ptr,
            delta_out_ptr,
            max_entries,
            max_blob,
            blob_stride,
            d,
            moe_ff,
            ne,
            exl3_limit,
            &disk_cold,
            24,
            true,
            cancel,
        )?;
        total_disk_ns = total_disk_ns.saturating_add(t_drain.elapsed().as_nanos() as u64);
    }
    let disk_lookups: u64 = disk_cold.iter().map(|m| m.entries.len() as u64).sum();
    Ok((disk_lookups, total_disk_ns))
}

#[allow(clippy::too_many_arguments)]
fn launch_shared_expert_on_stream(
    s: CuStream,
    ds41: &DeepSeekV4Kernels,
    sm89: &Sm89Kernels,
    gemm: &NvrtcGemmBackend,
    layer_idx: usize,
    layer_dense: &Ds41LayerDenseGpu,
    lora: &Ds41GpuLoraSet,
    scr: &Ds41MoeRuntimeScratch,
    fn_in_ptr: CuDevicePtr,
    shexp_dst_ptr: CuDevicePtr,
    num_tokens: usize,
    shared_ff: usize,
    shexp_limit: f32,
    xn_already_q8_1: bool,
    decode_scr_xn: Option<Ds41DecodeScratchSlice>,
    decode_scr_aux: Option<Ds41DecodeScratchSlice>,
) -> Result<(), ModelError> {
    let has_gu_lora = lora.get(layer_idx, DenseLoraTarget::ShexpGate).is_some()
        || lora.get(layer_idx, DenseLoraTarget::ShexpUp).is_some();
    let gw = layer_dense.ffn_gate_shexp;
    let uw = layer_dense.ffn_up_shexp;
    let mut fused_gu_done = false;

    if num_tokens <= 8
        && !has_gu_lora
        && gw.in_dim == uw.in_dim
        && gw.out_dim == shared_ff
        && uw.out_dim == shared_ff
        && gw.dtype == uw.dtype
        && let Some(dscr) = decode_scr_xn
        && ds41_q8_1_scratch_offsets(num_tokens, gw.in_dim).1 <= dscr.q8_bytes
    {
        match gw.dtype {
            Ds41MatrixDType::Q6K if gw.in_dim.is_multiple_of(256) => {
                if !xn_already_q8_1 {
                    quantize_decode_x_q8_1(s, ds41, fn_in_ptr, num_tokens, gw.in_dim, false, dscr)?;
                }
                ds41.launch_gemv_gate_up_clamped_swiglu_q6_k_q8_1(
                    s,
                    Ds41GemvGateUpSwigluQ81Params {
                        q8_scratch: dscr.q8_ptr,
                        q8_scratch_bytes: dscr.q8_bytes,
                        w_gate: gw.ptr,
                        w_up: uw.ptr,
                        inter_out: scr.shexp_inter_gpu.dev_ptr(),
                        m: num_tokens as u32,
                        n: shared_ff as u32,
                        k: gw.in_dim as u32,
                        limit: shexp_limit,
                    },
                )?;
                fused_gu_done = true;
            }
            Ds41MatrixDType::Q8_0 if gw.in_dim.is_multiple_of(32) => {
                if !xn_already_q8_1 {
                    quantize_decode_x_q8_1(s, ds41, fn_in_ptr, num_tokens, gw.in_dim, false, dscr)?;
                }
                ds41.launch_gemv_gate_up_clamped_swiglu_q8_0_q8_1(
                    s,
                    Ds41GemvGateUpSwigluQ81Params {
                        q8_scratch: dscr.q8_ptr,
                        q8_scratch_bytes: dscr.q8_bytes,
                        w_gate: gw.ptr,
                        w_up: uw.ptr,
                        inter_out: scr.shexp_inter_gpu.dev_ptr(),
                        m: num_tokens as u32,
                        n: shared_ff as u32,
                        k: gw.in_dim as u32,
                        limit: shexp_limit,
                    },
                )?;
                fused_gu_done = true;
            }
            _ => {}
        }
    }

    if !fused_gu_done {
        let mut q8_ready = xn_already_q8_1;
        if !q8_ready
            && num_tokens <= 8
            && matches!(gw.dtype, Ds41MatrixDType::Q6K | Ds41MatrixDType::Q8_0)
            && gw.in_dim.is_multiple_of(32)
            && let Some(dscr) = decode_scr_xn
            && ds41_q8_1_scratch_offsets(num_tokens, gw.in_dim).1 <= dscr.q8_bytes
        {
            quantize_decode_x_q8_1(s, ds41, fn_in_ptr, num_tokens, gw.in_dim, false, dscr)?;
            q8_ready = true;
        }
        launch_dense_linear_with_q8_1(
            s,
            ds41,
            sm89,
            gemm,
            q8_ready,
            fn_in_ptr,
            gw,
            scr.shexp_gate_gpu.dev_ptr(),
            num_tokens,
            decode_scr_xn,
            None,
        )?;
        apply_lora_if_present(
            s,
            ds41,
            lora,
            layer_idx,
            DenseLoraTarget::ShexpGate,
            fn_in_ptr,
            scr.shexp_gate_gpu.dev_ptr(),
            num_tokens,
        )?;

        launch_dense_linear_with_q8_1(
            s,
            ds41,
            sm89,
            gemm,
            q8_ready,
            fn_in_ptr,
            uw,
            scr.shexp_up_gpu.dev_ptr(),
            num_tokens,
            decode_scr_xn,
            None,
        )?;
        apply_lora_if_present(
            s,
            ds41,
            lora,
            layer_idx,
            DenseLoraTarget::ShexpUp,
            fn_in_ptr,
            scr.shexp_up_gpu.dev_ptr(),
            num_tokens,
        )?;

        ds41.launch_clamped_swiglu_f32(
            s,
            Ds41ClampedSwigluParams {
                gate: scr.shexp_gate_gpu.dev_ptr(),
                up: scr.shexp_up_gpu.dev_ptr(),
                out: scr.shexp_inter_gpu.dev_ptr(),
                n: (num_tokens * shared_ff) as u32,
                limit: shexp_limit,
            },
        )?;
    }

    launch_dense_linear_with_q8_1(
        s,
        ds41,
        sm89,
        gemm,
        false,
        scr.shexp_inter_gpu.dev_ptr(),
        layer_dense.ffn_down_shexp,
        shexp_dst_ptr,
        num_tokens,
        decode_scr_aux,
        None,
    )?;
    apply_lora_if_present(
        s,
        ds41,
        lora,
        layer_idx,
        DenseLoraTarget::ShexpDown,
        scr.shexp_inter_gpu.dev_ptr(),
        shexp_dst_ptr,
        num_tokens,
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn dispatch_cold_experts_bell_with_tmp(
    experts: &mut Ds41HybridExperts,
    layer_idx: usize,
    hidden_size: usize,
    moe_ff: usize,
    swiglu_limit: f32,
    host_x: &[f32],
    cold_groups: &[(usize, Vec<(usize, f32)>)],
    cold_out: &mut [f32],
    tmp: &mut [f32],
) -> Result<(), ModelError> {
    let max_rows_per_wave = (experts.bell.payload_elems() / (2 * hidden_size)).max(1);
    let input_half_elems = max_rows_per_wave * hidden_size;

    let mut g_idx = 0usize;
    while g_idx < cold_groups.len() {
        let mut tasks: Vec<BellExpertTask> = Vec::new();
        let mut wave_map: Vec<(usize, Vec<(usize, f32)>)> = Vec::new();
        let mut row_cursor = 0usize;

        while g_idx < cold_groups.len() {
            let (eid, ref entries) = cold_groups[g_idx];
            if entries.len() > max_rows_per_wave {
                if row_cursor > 0 {
                    break;
                }
                let mut sub_off = 0usize;
                while sub_off < entries.len() {
                    let take = (entries.len() - sub_off).min(max_rows_per_wave);
                    let slice = &entries[sub_off..sub_off + take];
                    for (bi, &(tok, _)) in slice.iter().enumerate() {
                        experts.bell.write_payload_f32(
                            bi * hidden_size,
                            &host_x[tok * hidden_size..(tok + 1) * hidden_size],
                        )?;
                    }
                    let single_task = vec![BellExpertTask {
                        expert_id: eid as u32,
                        batch_count: take as u32,
                        lat_offset_elems: 0,
                        out_offset_elems: input_half_elems as u32,
                        weight: 1.0,
                        flags: BELL_FLAG_ALLOW_MULTI_BATCH,
                        status: 0,
                        reserved: 0,
                    }];
                    experts.bell.dispatch_and_wait_host(
                        layer_idx as u32,
                        hidden_size as u32,
                        moe_ff as u32,
                        swiglu_limit,
                        single_task,
                    )?;
                    for (bi, &(tok, wt)) in slice.iter().enumerate() {
                        experts
                            .bell
                            .read_payload_f32(input_half_elems + bi * hidden_size, tmp)?;
                        let dst = &mut cold_out[tok * hidden_size..(tok + 1) * hidden_size];
                        for d in 0..hidden_size {
                            dst[d] += wt * tmp[d];
                        }
                    }
                    sub_off += take;
                }
                g_idx += 1;
                continue;
            }

            if row_cursor + entries.len() > max_rows_per_wave {
                break;
            }
            let lat_off = row_cursor * hidden_size;
            let out_off = input_half_elems + row_cursor * hidden_size;
            for (bi, &(tok, _)) in entries.iter().enumerate() {
                experts.bell.write_payload_f32(
                    lat_off + bi * hidden_size,
                    &host_x[tok * hidden_size..(tok + 1) * hidden_size],
                )?;
            }
            tasks.push(BellExpertTask {
                expert_id: eid as u32,
                batch_count: entries.len() as u32,
                lat_offset_elems: lat_off as u32,
                out_offset_elems: out_off as u32,
                weight: 1.0,
                flags: BELL_FLAG_ALLOW_MULTI_BATCH,
                status: 0,
                reserved: 0,
            });
            wave_map.push((out_off, entries.clone()));
            row_cursor += entries.len();
            g_idx += 1;
        }

        if !tasks.is_empty() {
            experts.bell.dispatch_and_wait_host(
                layer_idx as u32,
                hidden_size as u32,
                moe_ff as u32,
                swiglu_limit,
                tasks,
            )?;
            for (out_base, mapped) in wave_map {
                for (bi, (tok, wt)) in mapped.into_iter().enumerate() {
                    experts
                        .bell
                        .read_payload_f32(out_base + bi * hidden_size, tmp)?;
                    let dst = &mut cold_out[tok * hidden_size..(tok + 1) * hidden_size];
                    for d in 0..hidden_size {
                        dst[d] += wt * tmp[d];
                    }
                }
            }
        }
    }
    Ok(())
}

fn maybe_promote_hot_misses(
    rt: &Arc<CudaRuntime>,
    experts: &mut Ds41HybridExperts,
    layer_idx: usize,
    routed_eids: &[usize],
) -> Result<(), ModelError> {
    let completed = poll_and_sync_promotions_common(
        rt,
        &experts.expert_store,
        &mut experts.expert_cache,
        &mut experts.in_flight_promotions,
        false,
    )?;
    let queued = if !routed_eids.is_empty()
        && experts.expert_cache.layer_slots(layer_idx).unwrap_or(0) > 0
    {
        let _ = experts
            .expert_cache
            .record_decode_layer_async_capped(layer_idx, routed_eids, 2)?;
        experts.expert_cache.drain_pending_promotions()
    } else {
        Vec::new()
    };
    if completed || !queued.is_empty() {
        experts.sync_expert_ptrs_to_gpu_async(rt, rt.compute_stream)?;
    }
    if !queued.is_empty() {
        for op in &queued {
            if op.evicted_expert_id.is_some()
                && let Some(c) = experts.layer_evictions.get_mut(op.layer)
            {
                *c = c.saturating_add(1);
            }
        }
        let _ = schedule_async_promotions_common(
            rt,
            rt.side_stream,
            &experts.promo_comp_ev,
            &experts.expert_store,
            experts.disk_fallback.as_ref(),
            &mut experts.expert_cache,
            &mut experts.in_flight_promotions,
            experts.max_blob_bytes,
            queued,
        )?;
    }
    Ok(())
}
