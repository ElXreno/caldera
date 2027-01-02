use super::{
    ActivationScratch, BlockWeightPtrs, CachedVisionEmbedding, ForwardOutputs, ImagePlan,
    MAX_BATCH, MAX_GRAPH_TOKENS, MAX_LOGITS_BATCH, MAX_PROMPT_CHUNK, MAX_VERIFY_REPLAY,
    Mistral5Model, VisionEncodeStats, VisionMediaCache, WidePrefillLoan, decode_image_bytes,
    plan_image, preprocess_mistral5,
};
use crate::backend::EncodedMediaSpan;
use crate::common::moe::select_prefill_cpu_cold_groups;
use crate::common::vision::borrow_vision_transient_workspace;
use crate::common::{SUPERBLOCK_BYTES, TENSOR_ALIGN, align_up};
use crate::{CapturedLayerOutput, CapturedTrace, Mistral5ForwardOutput, ModelError};
use caldera_cpu::{
    BELL_FLAG_ALLOW_MULTI_BATCH, BELL_FLAG_DOWN_COLMAJOR, BELL_STATUS_PENDING, BellExpertTask,
    MAX_BELL_TASKS, mxfp4_sparse_down_fits,
};
use caldera_cuda::{
    Abl4FullRxrRowsParams, CU_STREAM_WAIT_VALUE_EQ, CuDevicePtr, CuEvent, CuStream, CudaError,
    EagerDebugTap, HostExpertDiskFallback, HostMmapBuffer, MXFP4_QUANT3_BLOCK_BYTES,
    MxFp4MoePrefillGroupedGemmParams, MxFp4MoePrefillGroupedGemmPrequantParams, MxFp4MoeW4A8Params,
    MxFp4QuantizeXParams, MxFp4W4A8PlanBlocksParams, MxFp8DensePlanesParams, MxFp8DenseRelu2Params,
    MxFp8QuantizePlanesParams, MxVheadWithPmaxParams, Relu2Q81Params, SDSA_KEY_PANEL_BYTES,
    SDSA_KEY_PANEL_KEYS, SDSA_QUERY_PANEL_ROW_BYTES, SDSA_TOPK_RUNNING_SAMPLED_MAX_TOP_K,
    TapRequest, WideResidualStepAbl4Params, WideResidualStepParams, mxfp4_w4a8_block_tokens,
    mxfp8_planes_bytes, mxfp8_planes_scale_offset,
};
use caldera_formats::DenseLoraTarget;
use caldera_hal::{DType, log_warn};
use caldera_kv::{CachePhase, ExpertCacheBank};
use std::ffi::c_void;
use std::sync::Arc;
use std::time::Instant;

pub type MultimodalPrefillOutput = (Option<Mistral5ForwardOutput>, Option<(u32, f32)>);

#[derive(Clone, Copy)]
pub(super) struct VisionSplicePlan<'b> {
    pub(super) out_dev_ptr: CuDevicePtr,
    pub(super) done_ev: CuEvent,
    pub(super) pairs: &'b [(usize, usize)],
}

pub(super) struct PreparedMoePrefill {
    hot_meta: Option<(usize, usize, usize)>,
    cold_groups: Vec<(usize, Vec<u32>)>,
    chunk_metas: Vec<(usize, usize, usize)>,
    base_bank: usize,
    bank_cap: usize,
    active_cpu: Option<(u32, usize, usize)>,
}

pub fn find_mistral_image_blocks(
    tokens: &[u32],
    img_tok: u32,
    img_break: u32,
    img_end: u32,
) -> Vec<Vec<usize>> {
    let mut blocks = Vec::new();
    let mut i = 0usize;
    while i < tokens.len() {
        if tokens[i] == img_tok {
            let mut positions = Vec::new();
            while i < tokens.len() {
                if tokens[i] == img_tok {
                    positions.push(i);
                    i += 1;
                } else if tokens[i] == img_break {
                    i += 1;
                } else if tokens[i] == img_end {
                    i += 1;
                    break;
                } else {
                    break;
                }
            }
            if !positions.is_empty() {
                blocks.push(positions);
            }
        } else {
            i += 1;
        }
    }
    blocks
}

impl Mistral5Model {
    pub(super) fn pack_and_upload_prefill_meta(
        &mut self,
        meta_slot: usize,
        groups: &[(usize, Vec<u32>)],
        upload_stream: CuStream,
    ) -> Result<(usize, usize, usize), ModelError> {
        let prefill_max_groups = self.expert_count.max(1);
        let eids_bytes = align_up(prefill_max_groups * 4, 64);
        let offs_bytes = align_up((prefill_max_groups + 1) * 4, 64);
        let offs_u32 = eids_bytes / 4;
        let tids_u32 = (eids_bytes + offs_bytes) / 4;

        let mut total_tasks = 0usize;
        let mut max_glen = 0usize;
        {
            let meta_u32 = self.prefill_meta_host[meta_slot].as_u32_mut();
            meta_u32[offs_u32] = 0;
            for (gi, (eid, tasks)) in groups.iter().enumerate() {
                meta_u32[gi] = *eid as u32;
                meta_u32[tids_u32 + total_tasks..tids_u32 + total_tasks + tasks.len()]
                    .copy_from_slice(tasks);
                total_tasks += tasks.len();
                meta_u32[offs_u32 + gi + 1] = total_tasks as u32;
                max_glen = max_glen.max(tasks.len());
            }
        }

        self.rt.copy_htod_pinned_async(
            self.scratch.prefill_group_eids[meta_slot],
            &self.prefill_meta_host[meta_slot],
            0,
            groups.len() * 4,
            upload_stream,
        )?;
        self.rt.copy_htod_pinned_async(
            self.scratch.prefill_group_offs[meta_slot],
            &self.prefill_meta_host[meta_slot],
            eids_bytes,
            (groups.len() + 1) * 4,
            upload_stream,
        )?;
        self.rt.copy_htod_pinned_async(
            self.scratch.prefill_sorted_tids[meta_slot],
            &self.prefill_meta_host[meta_slot],
            eids_bytes + offs_bytes,
            total_tasks * 4,
            upload_stream,
        )?;
        Ok((groups.len(), max_glen, total_tasks))
    }

    pub(super) fn enqueue_cold_bank(
        &mut self,
        bank_idx: usize,
        moe_idx: usize,
        cold_chunk: &[(usize, Vec<u32>)],
        is_decode: bool,
    ) -> Result<(usize, usize, usize), ModelError> {
        let t_h2d = Instant::now();
        let bank_cap = (self.staging_slots.len() / 2).max(1);
        if self.prefill_bank_in_use[bank_idx] {
            self.prefill_bank_copy_ev[bank_idx].synchronize()?;
            self.prefill_bank_leases[bank_idx].clear();
            if self.prefill_bank_comp_in_use[bank_idx] {
                self.prefill_bank_comp_ev[bank_idx].stream_wait(self.rt.copy_stream)?;
            }
            self.prefill_bank_in_use[bank_idx] = false;
        }

        let tab_bytes = self.expert_count * 8;
        {
            let tab_u64 =
                &mut self.prefill_tab_host[bank_idx].as_mut_slice::<u64>()[..self.expert_count];
            if let Some(hot_row) = self.expert_cache.layer_vram_table(moe_idx) {
                let copy_len = hot_row.len().min(self.expert_count);
                tab_u64[..copy_len].copy_from_slice(&hot_row[..copy_len]);
                if copy_len < self.expert_count {
                    tab_u64[copy_len..].fill(0);
                }
            } else {
                tab_u64.fill(0);
            }
        }

        let stage_res = (|| -> Result<_, ModelError> {
            let mut batch_dsts: Vec<CuDevicePtr> = Vec::with_capacity(cold_chunk.len());
            let mut batch_srcs: Vec<*const c_void> = Vec::with_capacity(cold_chunk.len());
            let mut batch_sizes: Vec<usize> = Vec::with_capacity(cold_chunk.len());
            let mut disk_missing: Vec<(CuDevicePtr, usize)> = Vec::new();
            for (slot_i, (eid, _)) in cold_chunk.iter().enumerate() {
                let dst = self.staging_slots[bank_idx * bank_cap + slot_i];
                self.prefill_tab_host[bank_idx].as_mut_slice::<u64>()[*eid] = dst;
                let coord = self.expert_store.locate(moe_idx, *eid)?;
                if let Ok(lease) = self.expert_store.pin_chunk_lease(coord.chunk_idx) {
                    let end = coord
                        .offset_in_chunk
                        .checked_add(self.expert_blob_bytes)
                        .ok_or_else(|| {
                            ModelError::InvalidConfig("expert slice offset overflow".into())
                        })?;
                    let chunk_slice = lease.as_slice();
                    if end > chunk_slice.len() {
                        drop(lease);
                        return Err(ModelError::Cuda(CudaError::OutOfArena));
                    }
                    let exp_slice = &chunk_slice[coord.offset_in_chunk..end];
                    batch_dsts.push(dst);
                    batch_srcs.push(exp_slice.as_ptr() as *const c_void);
                    batch_sizes.push(self.expert_blob_bytes);
                    self.prefill_bank_leases[bank_idx].push(lease);
                } else {
                    disk_missing.push((dst, *eid));
                }
                self.phase_profile.prefill_cold_experts_staged += 1;
            }
            if !batch_dsts.is_empty() {
                self.rt.memcpy_htod_batch_async(
                    &batch_dsts,
                    &batch_srcs,
                    &batch_sizes,
                    self.rt.copy_stream,
                )?;
            }
            if !disk_missing.is_empty() {
                let slot_stride = align_up(self.expert_blob_bytes.max(1), 4096);
                let mut disk_stage = HostMmapBuffer::alloc(disk_missing.len() * slot_stride, 0)
                    .map_err(CudaError::from)?;
                {
                    let stage_bytes =
                        &mut disk_stage.as_mut_slice()[..disk_missing.len() * slot_stride];
                    let mut reqs: Vec<(usize, &mut [u8])> = disk_missing
                        .iter()
                        .zip(stage_bytes.chunks_exact_mut(slot_stride))
                        .map(|(&(_, eid), slice)| (eid, &mut slice[..self.expert_blob_bytes]))
                        .collect();
                    let _ = self.disk_fallback.read_experts_batch(moe_idx, &mut reqs)?;
                }
                let disk_vec = if is_decode {
                    &mut self.decode_staging_layer_disk_misses
                } else {
                    &mut self.prefill_layer_disk_misses
                };
                if let Some(cnt) = disk_vec.get_mut(moe_idx) {
                    *cnt += disk_missing.len() as u64;
                }
                let stage_ro = disk_stage.as_slice();
                for (i, &(dst, _)) in disk_missing.iter().enumerate() {
                    let off = i * slot_stride;
                    self.rt.copy_htod_slice_async(
                        dst,
                        &stage_ro[off..off + self.expert_blob_bytes],
                        self.rt.copy_stream,
                    )?;
                }
                self.rt.blocking_sync_copy()?;
                self.phase_profile.prefill_h2d_syncs += 1;
            }

            self.rt.copy_htod_pinned_async(
                self.scratch.prefill_exp_tab[bank_idx],
                &self.prefill_tab_host[bank_idx],
                0,
                tab_bytes,
                self.rt.copy_stream,
            )?;
            let meta =
                self.pack_and_upload_prefill_meta(1 + bank_idx, cold_chunk, self.rt.copy_stream)?;
            self.prefill_bank_copy_ev[bank_idx].record(self.rt.copy_stream)?;
            Ok(meta)
        })();

        match stage_res {
            Ok(meta) => {
                self.prefill_bank_in_use[bank_idx] = true;
                self.phase_profile.prefill_moe_h2d_ns += t_h2d.elapsed().as_nanos() as u64;
                Ok(meta)
            }
            Err(e) => {
                let _ = self.rt.blocking_sync_copy();
                self.prefill_bank_leases[bank_idx].clear();
                Err(e)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_prefill_moe_grouped(
        &self,
        stream: CuStream,
        exp_tab: CuDevicePtr,
        meta_slot: usize,
        num_groups: usize,
        max_glen: usize,
        sub_tasks: usize,
        total_tasks: usize,
        qx_lat_opt: Option<(CuDevicePtr, CuDevicePtr)>,
        w4a8_lat_opt: Option<(CuDevicePtr, CuDevicePtr)>,
        atomic_lat_sum: bool,
        zero_missing: bool,
        enable_pdl: bool,
    ) -> Result<(), ModelError> {
        let exp_ff = self.m5_config.expert_feed_forward_length;
        let exp_lat = self.m5_config.expert_latent_length;
        let clamp = self.m5_config.activation_clamp as f32;
        if let Some((a_codes, a_scales)) = w4a8_lat_opt {
            if num_groups == 0 || sub_tasks == 0 {
                return Ok(());
            }
            let bt = mxfp4_w4a8_block_tokens(sub_tasks as u32, num_groups as u32);
            self.kernels.mxfp4_w4a8_plan_blocks(
                stream,
                MxFp4W4A8PlanBlocksParams {
                    group_offsets: self.scratch.prefill_group_offs[meta_slot],
                    blk_off: self.scratch.prefill_w4a8_blk_off,
                    num_groups: num_groups as u32,
                    block_tokens: bt,
                    enable_pdl,
                },
            )?;
            let mid_sc_off = mxfp8_planes_scale_offset(sub_tasks as u32, exp_ff as u32);
            let mid_codes = self.scratch.moe_exp_h;
            let mid_scales = self.scratch.moe_exp_h + mid_sc_off as u64;
            self.kernels.mxfp4_moe_w4a8_gemm(
                stream,
                MxFp4MoeW4A8Params {
                    a_codes,
                    a_scales,
                    expert_table: exp_tab,
                    blob_offset_bytes: 0,
                    group_expert_ids: self.scratch.prefill_group_eids[meta_slot],
                    group_offsets: self.scratch.prefill_group_offs[meta_slot],
                    blk_off: self.scratch.prefill_w4a8_blk_off,
                    sorted_task_ids: self.scratch.prefill_sorted_tids[meta_slot],
                    task_token_ids: self.scratch.prefill_tok_ids,
                    scatter_tok_ids: 0,
                    task_weights: 0,
                    dst: 0,
                    relu2_codes: mid_codes,
                    relu2_scales: mid_scales,
                    ld_dst: 0,
                    relu2_clamp: clamp,
                    total_tasks: sub_tasks as u32,
                    num_groups: num_groups as u32,
                    num_experts: self.expert_count as u32,
                    n: exp_ff as u32,
                    k: exp_lat as u32,
                    block_tokens: bt,
                    in_sorted_order: false,
                    out_in_sorted_order: true,
                    out_dtype: DType::F32,
                    colmajor_w4: false,
                    zero_missing,
                    enable_pdl,
                },
            )?;
            self.kernels.mxfp4_moe_w4a8_gemm(
                stream,
                MxFp4MoeW4A8Params {
                    a_codes: mid_codes,
                    a_scales: mid_scales,
                    expert_table: exp_tab,
                    blob_offset_bytes: self.expert_up_bytes as u64,
                    group_expert_ids: self.scratch.prefill_group_eids[meta_slot],
                    group_offsets: self.scratch.prefill_group_offs[meta_slot],
                    blk_off: self.scratch.prefill_w4a8_blk_off,
                    sorted_task_ids: self.scratch.prefill_sorted_tids[meta_slot],
                    task_token_ids: 0,
                    scatter_tok_ids: if atomic_lat_sum {
                        self.scratch.prefill_tok_ids
                    } else {
                        0
                    },
                    task_weights: self.scratch.moe_expert_weights,
                    dst: if atomic_lat_sum {
                        self.scratch.moe_lat_sum
                    } else {
                        self.scratch.moe_gpu_out
                    },
                    relu2_codes: 0,
                    relu2_scales: 0,
                    ld_dst: exp_lat as u64,
                    relu2_clamp: 0.0,
                    total_tasks: sub_tasks as u32,
                    num_groups: num_groups as u32,
                    num_experts: self.expert_count as u32,
                    n: exp_lat as u32,
                    k: exp_ff as u32,
                    block_tokens: bt,
                    in_sorted_order: true,
                    out_in_sorted_order: false,
                    out_dtype: DType::F32,
                    colmajor_w4: self.down_colmajor,
                    zero_missing,
                    enable_pdl,
                },
            )?;
            return Ok(());
        }
        if let Some((qx_lat, qx_exp_h)) = qx_lat_opt {
            self.kernels.mxfp4_moe_prefill_grouped_gemm_prequant(
                stream,
                MxFp4MoePrefillGroupedGemmPrequantParams {
                    qx: qx_lat,
                    expert_table: exp_tab,
                    task_expert_ids: self.scratch.moe_expert_ids,
                    task_token_ids: self.scratch.prefill_tok_ids,
                    task_weights: 0,
                    group_expert_ids: self.scratch.prefill_group_eids[meta_slot],
                    group_offsets: self.scratch.prefill_group_offs[meta_slot],
                    sorted_task_ids: self.scratch.prefill_sorted_tids[meta_slot],
                    y: self.scratch.moe_exp_h,
                    blob_offset_bytes: 0,
                    num_groups: num_groups as u32,
                    max_group_len: max_glen as u32,
                    num_tasks: total_tasks as u32,
                    num_experts: self.expert_count as u32,
                    n: exp_ff as u32,
                    k: exp_lat as u32,
                    relu2_clamp: clamp,
                    zero_missing,
                    enable_pdl,
                },
            )?;
            if self.down_colmajor
                && mxfp4_sparse_down_fits(exp_lat, exp_ff)
                && self.expert_up_bytes.is_multiple_of(16)
            {
                let ng = exp_ff / 32;
                let q8_bytes = align_up(sub_tasks * ng * 36, 256);
                let mask_ptr = qx_exp_h + q8_bytes as u64;
                self.aux.relu2_q8_1_mask(
                    stream,
                    self.scratch.moe_exp_h,
                    qx_exp_h,
                    mask_ptr,
                    self.scratch.prefill_sorted_tids[meta_slot],
                    sub_tasks as u32,
                    exp_ff as u32,
                    enable_pdl,
                )?;
                self.aux.mxfp4_moe_down_colmajor_sparse(
                    stream,
                    qx_exp_h,
                    mask_ptr,
                    exp_tab,
                    self.scratch.moe_expert_ids,
                    self.scratch.moe_expert_weights,
                    self.scratch.prefill_group_eids[meta_slot],
                    self.scratch.prefill_group_offs[meta_slot],
                    self.scratch.prefill_sorted_tids[meta_slot],
                    self.scratch.moe_gpu_out,
                    self.expert_up_bytes as u64,
                    num_groups as u32,
                    total_tasks as u32,
                    self.expert_count as u32,
                    exp_lat as u32,
                    exp_ff as u32,
                    true,
                    zero_missing,
                    enable_pdl,
                )?;
                return Ok(());
            }
            self.aux.mxfp4_quantize_x_3term_indexed(
                stream,
                self.scratch.moe_exp_h,
                qx_exp_h,
                self.scratch.prefill_sorted_tids[meta_slot],
                sub_tasks as u32,
                exp_ff as u32,
                enable_pdl,
            )?;
            let use_smem_down = max_glen <= 8
                && self.rt.caps().mxfp_block_tc
                && exp_ff >= 2048
                && exp_ff.is_multiple_of(256)
                && self.expert_up_bytes.is_multiple_of(4)
                && self.expert_blob_bytes.is_multiple_of(4);
            if use_smem_down {
                self.aux.mxfp4_moe_smem_splitk_prequant(
                    stream,
                    qx_exp_h,
                    exp_tab,
                    self.scratch.moe_expert_ids,
                    0,
                    self.scratch.moe_expert_weights,
                    self.scratch.prefill_group_eids[meta_slot],
                    self.scratch.prefill_group_offs[meta_slot],
                    self.scratch.prefill_sorted_tids[meta_slot],
                    self.scratch.moe_gpu_out,
                    self.expert_up_bytes as u64,
                    num_groups as u32,
                    total_tasks as u32,
                    self.expert_count as u32,
                    exp_lat as u32,
                    exp_ff as u32,
                    0.0,
                    zero_missing,
                    enable_pdl,
                )?;
            } else {
                self.kernels.mxfp4_moe_prefill_grouped_gemm_prequant(
                    stream,
                    MxFp4MoePrefillGroupedGemmPrequantParams {
                        qx: qx_exp_h,
                        expert_table: exp_tab,
                        task_expert_ids: self.scratch.moe_expert_ids,
                        task_token_ids: 0,
                        task_weights: self.scratch.moe_expert_weights,
                        group_expert_ids: self.scratch.prefill_group_eids[meta_slot],
                        group_offsets: self.scratch.prefill_group_offs[meta_slot],
                        sorted_task_ids: self.scratch.prefill_sorted_tids[meta_slot],
                        y: self.scratch.moe_gpu_out,
                        blob_offset_bytes: self.expert_up_bytes as u64,
                        num_groups: num_groups as u32,
                        max_group_len: max_glen as u32,
                        num_tasks: total_tasks as u32,
                        num_experts: self.expert_count as u32,
                        n: exp_lat as u32,
                        k: exp_ff as u32,
                        relu2_clamp: 0.0,
                        zero_missing,
                        enable_pdl,
                    },
                )?;
            }
            return Ok(());
        }
        self.kernels.mxfp4_moe_prefill_grouped_gemm(
            stream,
            MxFp4MoePrefillGroupedGemmParams {
                x: self.scratch.moe_lat,
                expert_table: exp_tab,
                task_expert_ids: self.scratch.moe_expert_ids,
                task_token_ids: self.scratch.prefill_tok_ids,
                task_weights: 0,
                group_expert_ids: self.scratch.prefill_group_eids[meta_slot],
                group_offsets: self.scratch.prefill_group_offs[meta_slot],
                sorted_task_ids: self.scratch.prefill_sorted_tids[meta_slot],
                y: self.scratch.moe_exp_h,
                blob_offset_bytes: 0,
                num_groups: num_groups as u32,
                max_group_len: max_glen as u32,
                num_tasks: total_tasks as u32,
                num_experts: self.expert_count as u32,
                n: exp_ff as u32,
                k: exp_lat as u32,
                relu2_clamp: clamp,
                zero_missing,
                enable_pdl,
            },
        )?;
        if self.down_colmajor
            && mxfp4_sparse_down_fits(exp_lat, exp_ff)
            && self.expert_up_bytes.is_multiple_of(16)
        {
            let ng = exp_ff / 32;
            let q8_bytes = align_up(sub_tasks * ng * 36, 256);
            let mask_bytes = align_up(sub_tasks * ng * 4, 256);
            if q8_bytes + mask_bytes > self.scratch.mxfp8_scratch_bytes {
                return Err(ModelError::InvalidConfig(format!(
                    "mxfp8_scratch {} < needed {} for prefill sparse down",
                    self.scratch.mxfp8_scratch_bytes,
                    q8_bytes + mask_bytes
                )));
            }
            let q8_ptr = self.scratch.mxfp8_scratch;
            let mask_ptr = q8_ptr + q8_bytes as u64;
            self.aux.relu2_q8_1_mask(
                stream,
                self.scratch.moe_exp_h,
                q8_ptr,
                mask_ptr,
                self.scratch.prefill_sorted_tids[meta_slot],
                sub_tasks as u32,
                exp_ff as u32,
                enable_pdl,
            )?;
            self.aux.mxfp4_moe_down_colmajor_sparse(
                stream,
                q8_ptr,
                mask_ptr,
                exp_tab,
                self.scratch.moe_expert_ids,
                self.scratch.moe_expert_weights,
                self.scratch.prefill_group_eids[meta_slot],
                self.scratch.prefill_group_offs[meta_slot],
                self.scratch.prefill_sorted_tids[meta_slot],
                self.scratch.moe_gpu_out,
                self.expert_up_bytes as u64,
                num_groups as u32,
                total_tasks as u32,
                self.expert_count as u32,
                exp_lat as u32,
                exp_ff as u32,
                true,
                zero_missing,
                enable_pdl,
            )?;
            return Ok(());
        }
        self.kernels.mxfp4_moe_prefill_grouped_gemm(
            stream,
            MxFp4MoePrefillGroupedGemmParams {
                x: self.scratch.moe_exp_h,
                expert_table: exp_tab,
                task_expert_ids: self.scratch.moe_expert_ids,
                task_token_ids: 0,
                task_weights: self.scratch.moe_expert_weights,
                group_expert_ids: self.scratch.prefill_group_eids[meta_slot],
                group_offsets: self.scratch.prefill_group_offs[meta_slot],
                sorted_task_ids: self.scratch.prefill_sorted_tids[meta_slot],
                y: self.scratch.moe_gpu_out,
                blob_offset_bytes: self.expert_up_bytes as u64,
                num_groups: num_groups as u32,
                max_group_len: max_glen as u32,
                num_tasks: total_tasks as u32,
                num_experts: self.expert_count as u32,
                n: exp_lat as u32,
                k: exp_ff as u32,
                relu2_clamp: 0.0,
                zero_missing,
                enable_pdl,
            },
        )?;
        Ok(())
    }

    pub(super) fn record_prefill_layer_eids(
        &self,
        eids_slice: &[u32],
        chunk_len: usize,
        dedup_subwindows: bool,
        layer_eids_out: &mut Vec<usize>,
    ) {
        let top_k = self.m5_config.expert_used_count;
        layer_eids_out.clear();
        if !dedup_subwindows {
            let start = if chunk_len > 256 {
                (chunk_len - 256) * top_k
            } else {
                0
            };
            let tail = &eids_slice[start.min(eids_slice.len())..];
            if chunk_len <= 4 {
                layer_eids_out.reserve(tail.len());
                for &eid in tail {
                    layer_eids_out.push(eid as usize);
                }
                return;
            }
            let mut counts = vec![0u32; self.expert_count];
            for &eid_u32 in tail {
                let eid = eid_u32 as usize;
                if eid < self.expert_count {
                    counts[eid] = counts[eid].saturating_add(1);
                }
            }
            let mut ranked: Vec<(u32, usize)> = counts
                .iter()
                .enumerate()
                .filter_map(|(eid, &c)| (c > 0).then_some((c, eid)))
                .collect();
            ranked.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            layer_eids_out.reserve(tail.len());
            for (cnt, eid) in ranked {
                for _ in 0..cnt {
                    layer_eids_out.push(eid);
                }
            }
            return;
        }
        let mut seen = vec![0u32; self.expert_count];
        let mut stamp = 0u32;
        let win_size = if chunk_len <= 16 { 16 } else { 512 };
        for win_start in (0..chunk_len).step_by(win_size) {
            stamp += 1;
            let win_end = (win_start + win_size).min(chunk_len);
            let lo = win_start * top_k;
            let hi = (win_end * top_k).min(eids_slice.len());
            for &eid_u32 in &eids_slice[lo..hi] {
                let eid = eid_u32 as usize;
                if eid < self.expert_count && seen[eid] != stamp {
                    seen[eid] = stamp;
                    layer_eids_out.push(eid);
                }
            }
        }
    }

    pub(super) fn dispatch_cpu_cold_batch(
        &mut self,
        moe_idx: usize,
        groups: &[(usize, Vec<u32>)],
        tok_to_compact: Option<&[u32]>,
    ) -> Result<(u32, usize, usize), ModelError> {
        let bank = self.bell_next_bank;
        self.bell_next_bank ^= 1;
        if self.bell_scatter_in_use[bank] {
            self.bell_scatter_ev[bank].synchronize()?;
            self.bell_scatter_in_use[bank] = false;
        }
        let exp_ff = self.m5_config.expert_feed_forward_length;
        let exp_lat = self.m5_config.expert_latent_length;
        let top_k = self.m5_config.expert_used_count;
        let clamp = self.m5_config.activation_clamp as f32;
        let cur_seq = self.bell_seq;
        if let Some(ref bell) = self.bell
            && bell.done_seq() != cur_seq
        {
            bell.wait_done_checked(cur_seq)?;
        }
        let bank_elems = 2 * self.bell_bank_tasks * exp_lat;
        let lat_base = bank * bank_elems;
        let out_base = lat_base + self.bell_bank_tasks * exp_lat;
        let down_colmajor = self.down_colmajor;
        let mut bell_tasks = Vec::with_capacity(groups.len());
        let mut slot = 0usize;
        {
            let lat_src = self.prefill_lat_host.as_f32_slice();
            let payload_dst = self.bell_payload.as_f32_mut();
            let tids_dst = self.prefill_scatter_tids_host[bank].as_u32_mut();
            for (eid, tasks) in groups {
                let start_slot = slot;
                for &t_idx in tasks {
                    let tok = (t_idx as usize) / top_k;
                    let src_row = match tok_to_compact {
                        Some(map) => map[tok] as usize,
                        None => tok,
                    };
                    tids_dst[slot] = t_idx;
                    let src_off = src_row * exp_lat;
                    let dst_off = lat_base + slot * exp_lat;
                    payload_dst[dst_off..dst_off + exp_lat]
                        .copy_from_slice(&lat_src[src_off..src_off + exp_lat]);
                    slot += 1;
                }
                bell_tasks.push(BellExpertTask {
                    expert_id: *eid as u32,
                    batch_count: tasks.len() as u32,
                    lat_offset_elems: (lat_base + start_slot * exp_lat) as u32,
                    out_offset_elems: (out_base + start_slot * exp_lat) as u32,
                    weight: 1.0,
                    flags: BELL_FLAG_ALLOW_MULTI_BATCH
                        | if down_colmajor {
                            BELL_FLAG_DOWN_COLMAJOR
                        } else {
                            0
                        },
                    status: BELL_STATUS_PENDING,
                    reserved: 0,
                });
            }
        }
        self.bell_seq = self.bell_seq.wrapping_add(1);
        let next_seq = self.bell_seq;
        if let Some(ref bell) = self.bell {
            let res = if bell_tasks.len() > MAX_BELL_TASKS {
                bell.dispatch_host_async(
                    moe_idx as u32,
                    exp_lat as u32,
                    exp_ff as u32,
                    clamp,
                    bell_tasks,
                    next_seq,
                )
            } else {
                bell.dispatch_async(
                    moe_idx as u32,
                    exp_lat as u32,
                    exp_ff as u32,
                    clamp,
                    &bell_tasks,
                    next_seq,
                )
            };
            res.map_err(|e| ModelError::InvalidConfig(format!("bell dispatch failed: {e}")))?;
        }
        Ok((next_seq, bank, slot))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn enqueue_scatter_cpu_batch(
        &mut self,
        stream: CuStream,
        seq: u32,
        bank: usize,
        n_tasks: usize,
        wait_gpu: bool,
        atomic_lat_sum: bool,
        enable_pdl: bool,
    ) -> Result<(), ModelError> {
        let exp_lat = self.m5_config.expert_latent_length;
        let top_k = self.m5_config.expert_used_count;
        self.rt.copy_htod_pinned_async(
            self.scratch.prefill_scatter_tids[bank],
            &self.prefill_scatter_tids_host[bank],
            0,
            n_tasks * 4,
            stream,
        )?;
        if wait_gpu {
            let bell_done_seq_dev = self.bell_ctrl.dev_ptr() + 4;
            self.rt
                .stream_wait_value32(stream, bell_done_seq_dev, seq, CU_STREAM_WAIT_VALUE_EQ)?;
        }
        let bank_elems = 2 * self.bell_bank_tasks * exp_lat;
        let out_ptr = self.bell_payload.dev_ptr()
            + ((bank * bank_elems + self.bell_bank_tasks * exp_lat) * 4) as u64;
        let (dst_ptr, top_k_atomic) = if atomic_lat_sum {
            (self.scratch.moe_lat_sum, top_k as u32)
        } else {
            (self.scratch.moe_gpu_out, 0u32)
        };
        self.aux.scatter_bell_weighted_f32(
            stream,
            out_ptr,
            self.scratch.moe_expert_weights,
            self.scratch.prefill_scatter_tids[bank],
            dst_ptr,
            n_tasks as u32,
            exp_lat as u32,
            top_k_atomic,
            enable_pdl,
        )?;
        self.bell_scatter_ev[bank].record(stream)?;
        self.bell_scatter_in_use[bank] = true;
        Ok(())
    }

    pub(super) fn prepare_moe_prefill_after_meta(
        &mut self,
        moe_idx: usize,
        chunk_len: usize,
        dedup_subwindows: bool,
        can_host_bell: bool,
        lat_preloaded: bool,
        layer_eids_out: &mut Vec<usize>,
    ) -> Result<PreparedMoePrefill, ModelError> {
        let top_k = self.m5_config.expert_used_count;
        let num_tasks = chunk_len * top_k;
        let exp_lat = self.m5_config.expert_latent_length;

        let t_ms = Instant::now();
        self.meta_ev.synchronize()?;
        self.phase_profile.prefill_meta_sync_ns += t_ms.elapsed().as_nanos() as u64;

        let mut eid_to_group = vec![u32::MAX; self.expert_count];
        let mut hot_groups: Vec<(usize, Vec<u32>)> = Vec::new();
        let mut cold_groups: Vec<(usize, Vec<u32>)> = Vec::new();

        {
            let eids_slice = &self.prefill_eids_host.as_u32_slice()[..num_tasks];
            self.record_prefill_layer_eids(eids_slice, chunk_len, dedup_subwindows, layer_eids_out);

            for (t_idx, &eid_u32) in eids_slice.iter().enumerate() {
                let eid = eid_u32 as usize;
                if eid >= self.expert_count {
                    continue;
                }
                let tag = eid_to_group[eid];
                if tag == u32::MAX {
                    if self.expert_cache.vram_slot_ptr(moe_idx, eid) != 0 {
                        let gi = hot_groups.len() as u32;
                        eid_to_group[eid] = gi;
                        hot_groups.push((eid, vec![t_idx as u32]));
                    } else {
                        let gi = cold_groups.len() as u32;
                        eid_to_group[eid] = 0x8000_0000 | gi;
                        cold_groups.push((eid, vec![t_idx as u32]));
                    }
                } else if (tag & 0x8000_0000) == 0 {
                    hot_groups[tag as usize].1.push(t_idx as u32);
                } else {
                    cold_groups[(tag & 0x7fff_ffff) as usize]
                        .1
                        .push(t_idx as u32);
                }
            }
        }

        let cpu_groups = if can_host_bell && !cold_groups.is_empty() && self.bell.is_some() {
            select_prefill_cpu_cold_groups(
                chunk_len,
                self.bell_bank_tasks,
                &hot_groups,
                &mut cold_groups,
            )
        } else {
            Vec::new()
        };

        let hot_meta = if !hot_groups.is_empty() {
            if self.prefill_hot_meta_in_use {
                self.prefill_hot_meta_ev.synchronize()?;
                self.prefill_hot_meta_in_use = false;
            }
            let meta = self.pack_and_upload_prefill_meta(0, &hot_groups, self.rt.copy_stream)?;
            self.prefill_hot_meta_ev.record(self.rt.copy_stream)?;
            self.prefill_hot_meta_in_use = true;
            Some(meta)
        } else {
            None
        };

        let bank_cap = (self.staging_slots.len() / 2).max(1);
        let n_chunks = cold_groups.len().div_ceil(bank_cap);
        let base_bank = self.prefill_next_bank;
        self.prefill_next_bank ^= n_chunks & 1;

        let mut chunk_metas = vec![(0usize, 0usize, 0usize); n_chunks];
        for (ci, slot) in chunk_metas.iter_mut().enumerate().take(n_chunks.min(2)) {
            let lo = ci * bank_cap;
            let hi = (lo + bank_cap).min(cold_groups.len());
            *slot =
                self.enqueue_cold_bank((base_bank + ci) & 1, moe_idx, &cold_groups[lo..hi], false)?;
        }

        let active_cpu = if !cpu_groups.is_empty() {
            if lat_preloaded {
                Some(self.dispatch_cpu_cold_batch(moe_idx, &cpu_groups, None)?)
            } else {
                let mut tok_to_compact = vec![u32::MAX; chunk_len];
                let mut unique_toks: Vec<u32> = Vec::new();
                for (_, tasks) in &cpu_groups {
                    for &t_idx in tasks {
                        let tok = (t_idx as usize) / top_k;
                        if tok < chunk_len && tok_to_compact[tok] == u32::MAX {
                            tok_to_compact[tok] = unique_toks.len() as u32;
                            unique_toks.push(tok as u32);
                        }
                    }
                }
                let side_stream = self.rt.side_stream;
                let use_direct = unique_toks.len() == chunk_len
                    && chunk_len * exp_lat * 4 <= self.prefill_lat_host.bytes();
                if use_direct {
                    let rt = Arc::clone(&self.rt);
                    let moe_lat = self.scratch.moe_lat;
                    rt.copy_dtoh_slice_async(
                        &mut self.prefill_lat_host.as_f32_mut()[..chunk_len * exp_lat],
                        moe_lat,
                        side_stream,
                    )?;
                    self.cpu_lat_ev.record(side_stream)?;
                    self.cpu_lat_ev.synchronize()?;
                    Some(self.dispatch_cpu_cold_batch(moe_idx, &cpu_groups, None)?)
                } else {
                    self.cpu_lat_tids_host.as_u32_mut()[..unique_toks.len()]
                        .copy_from_slice(&unique_toks);
                    self.aux.gather_rows_f32(
                        side_stream,
                        self.scratch.moe_lat,
                        self.cpu_lat_tids_host.dev_ptr(),
                        self.prefill_lat_host.dev_ptr(),
                        unique_toks.len() as u32,
                        exp_lat as u32,
                        false,
                    )?;
                    self.cpu_lat_ev.record(side_stream)?;
                    self.cpu_lat_ev.synchronize()?;
                    Some(self.dispatch_cpu_cold_batch(
                        moe_idx,
                        &cpu_groups,
                        Some(&tok_to_compact),
                    )?)
                }
            }
        } else {
            None
        };

        Ok(PreparedMoePrefill {
            hot_meta,
            cold_groups,
            chunk_metas,
            base_bank,
            bank_cap,
            active_cpu,
        })
    }

    pub(super) fn finish_moe_prefill_prepared(
        &mut self,
        stream: CuStream,
        moe_idx: usize,
        chunk_len: usize,
        enable_pdl: bool,
        mut prep: PreparedMoePrefill,
    ) -> Result<(bool, bool), ModelError> {
        let top_k = self.m5_config.expert_used_count;
        let num_tasks = chunk_len * top_k;
        let exp_ff = self.m5_config.expert_feed_forward_length;
        let exp_lat = self.m5_config.expert_latent_length;
        let exp_tab = self.step_params.expert_tables + (moe_idx * self.expert_count * 8) as u64;
        let n_chunks = prep.chunk_metas.len();

        let can_w4a8 = chunk_len > 8
            && (self.rt.caps().mxfp_block_tc || self.rt.caps().tc_sm80)
            && exp_lat.is_multiple_of(128)
            && exp_ff.is_multiple_of(128)
            && self.expert_count <= 512
            && mxfp8_planes_bytes(chunk_len as u32, exp_lat as u32)
                <= self.scratch.mxfp8_scratch_bytes;
        if can_w4a8 {
            self.rt
                .memset_async(self.scratch.moe_lat_sum, 0, chunk_len * exp_lat * 4, stream)?;
        }
        let w4a8_lat = if can_w4a8 && (prep.hot_meta.is_some() || n_chunks > 0) {
            let sc_off = mxfp8_planes_scale_offset(chunk_len as u32, exp_lat as u32);
            let a_codes = self.scratch.mxfp8_scratch;
            let a_scales = self.scratch.mxfp8_scratch + sc_off as u64;
            self.kernels.mxfp8_quantize_planes(
                stream,
                MxFp8QuantizePlanesParams {
                    x: self.scratch.moe_lat,
                    row_ids: 0,
                    x_dtype: DType::F32,
                    out_codes: a_codes,
                    out_scales: a_scales,
                    rows: chunk_len as u32,
                    cols: exp_lat as u32,
                    enable_pdl,
                },
            )?;
            Some((a_codes, a_scales))
        } else {
            None
        };
        let q_lat_bytes = align_up(chunk_len * (exp_lat / 32) * MXFP4_QUANT3_BLOCK_BYTES, 256);
        let q_exp_bytes = num_tasks * (exp_ff / 32) * MXFP4_QUANT3_BLOCK_BYTES;
        let qx_pair = if !can_w4a8
            && self.rt.caps().mxfp_block_tc
            && exp_lat.is_multiple_of(32)
            && exp_ff.is_multiple_of(32)
            && q_lat_bytes + q_exp_bytes <= self.scratch.mxfp8_scratch_bytes
            && (prep.hot_meta.is_some() || n_chunks > 0)
        {
            let qx_lat = self.scratch.mxfp8_scratch;
            let qx_exp_h = self.scratch.mxfp8_scratch + q_lat_bytes as u64;
            self.kernels.mxfp4_quantize_x_3term(
                stream,
                MxFp4QuantizeXParams {
                    x: self.scratch.moe_lat,
                    out_q: qx_lat,
                    rows: chunk_len as u32,
                    k: exp_lat as u32,
                    enable_pdl,
                },
            )?;
            Some((qx_lat, qx_exp_h))
        } else {
            None
        };

        if let Some((ng, max_glen, sub_tasks)) = prep.hot_meta {
            let t_hot = Instant::now();
            self.prefill_hot_meta_ev.stream_wait(stream)?;
            self.launch_prefill_moe_grouped(
                stream, exp_tab, 0, ng, max_glen, sub_tasks, num_tasks, qx_pair, w4a8_lat,
                can_w4a8, true, enable_pdl,
            )?;
            if self.profile_gpu_phases {
                self.rt.blocking_sync_compute()?;
            }
            self.phase_profile.prefill_moe_hot_gemm_ns += t_hot.elapsed().as_nanos() as u64;
        }

        for ci in 0..n_chunks {
            let bank_idx = (prep.base_bank + ci) & 1;
            let (ng, max_glen, sub_tasks) = prep.chunk_metas[ci];
            let t_cold = Instant::now();
            self.prefill_bank_copy_ev[bank_idx].stream_wait(stream)?;
            self.launch_prefill_moe_grouped(
                stream,
                self.scratch.prefill_exp_tab[bank_idx],
                1 + bank_idx,
                ng,
                max_glen,
                sub_tasks,
                num_tasks,
                qx_pair,
                w4a8_lat,
                can_w4a8,
                false,
                enable_pdl,
            )?;
            self.prefill_bank_comp_ev[bank_idx].record(stream)?;
            self.prefill_bank_comp_in_use[bank_idx] = true;
            if self.profile_gpu_phases {
                self.rt.blocking_sync_compute()?;
            }
            self.phase_profile.prefill_moe_cold_gemm_ns += t_cold.elapsed().as_nanos() as u64;
            if ci + 2 < n_chunks {
                let next_ci = ci + 2;
                let lo = next_ci * prep.bank_cap;
                let hi = (lo + prep.bank_cap).min(prep.cold_groups.len());
                prep.chunk_metas[next_ci] =
                    self.enqueue_cold_bank(bank_idx, moe_idx, &prep.cold_groups[lo..hi], false)?;
            }
        }

        if let Some((expected_seq, bank, n_tasks)) = prep.active_cpu {
            let t_cold = Instant::now();
            self.enqueue_scatter_cpu_batch(
                stream,
                expected_seq,
                bank,
                n_tasks,
                true,
                can_w4a8,
                enable_pdl,
            )?;
            if self.profile_gpu_phases {
                self.rt.blocking_sync_compute()?;
            }
            self.phase_profile.prefill_moe_cold_gemm_ns += t_cold.elapsed().as_nanos() as u64;
            return Ok((true, can_w4a8));
        }
        Ok((false, can_w4a8))
    }

    pub(super) fn run_hybrid_verify_cold_after_meta(
        &mut self,
        stream: CuStream,
        moe_idx: usize,
        total_t: usize,
        enable_pdl: bool,
    ) -> Result<bool, ModelError> {
        let top_k = self.m5_config.expert_used_count;
        let num_tasks = total_t * top_k;

        let mut cold_groups: Vec<(usize, Vec<u32>)> = Vec::new();
        {
            let eids_slice = &self.prefill_eids_host.as_u32_slice()[..num_tasks];
            for (t_idx, &eid_u32) in eids_slice.iter().enumerate() {
                let eid = eid_u32 as usize;
                if eid >= self.expert_count || self.expert_cache.vram_slot_ptr(moe_idx, eid) != 0 {
                    continue;
                }
                if let Some(entry) = cold_groups.iter_mut().find(|(e, _)| *e == eid) {
                    entry.1.push(t_idx as u32);
                } else {
                    cold_groups.push((eid, vec![t_idx as u32]));
                }
            }
        }
        if cold_groups.is_empty() {
            return Ok(false);
        }

        cold_groups.sort_unstable_by_key(|g| g.1.len());
        let total_cold = cold_groups.len();
        let mut cpu_groups: Vec<(usize, Vec<u32>)> = Vec::with_capacity(total_cold);
        let mut pcie_cold: Vec<(usize, Vec<u32>)> = Vec::with_capacity(total_cold);
        let mut cpu_cost = 0.0f32;
        let mut pcie_cost = total_cold as f32;
        let mut cpu_tasks_total = 0usize;
        for (eid, tasks) in cold_groups {
            let b = tasks.len();
            let exp_cpu_cost = 1.15 + (b.saturating_sub(1) as f32) * 0.35;
            let take_cpu = cpu_groups.len() < MAX_BELL_TASKS
                && cpu_tasks_total + b <= self.bell_bank_tasks
                && if b == 1 {
                    total_cold == 1 || cpu_cost + exp_cpu_cost <= pcie_cost - 0.15
                } else if b == 2 {
                    cpu_cost + exp_cpu_cost <= pcie_cost - 0.90
                } else {
                    false
                };
            if take_cpu {
                cpu_tasks_total += b;
                cpu_groups.push((eid, tasks));
                cpu_cost += exp_cpu_cost;
                pcie_cost -= 1.0;
            } else {
                pcie_cold.push((eid, tasks));
            }
        }

        let active_cpu = if !cpu_groups.is_empty() {
            Some(self.dispatch_cpu_cold_batch(moe_idx, &cpu_groups, None)?)
        } else {
            None
        };

        if !pcie_cold.is_empty() {
            let exp_ff = self.m5_config.expert_feed_forward_length;
            let exp_lat = self.m5_config.expert_latent_length;
            let q_lat_bytes = align_up(total_t * (exp_lat / 32) * MXFP4_QUANT3_BLOCK_BYTES, 256);
            let q_exp_bytes = num_tasks * (exp_ff / 32) * MXFP4_QUANT3_BLOCK_BYTES;
            let qx_pair = if (2..=MAX_GRAPH_TOKENS).contains(&total_t)
                && num_tasks <= 80
                && self.rt.caps().mxfp_block_tc
                && exp_lat.is_multiple_of(32)
                && exp_ff.is_multiple_of(32)
                && q_lat_bytes + q_exp_bytes <= self.scratch.decode_moe_q_scratch_bytes
            {
                Some((
                    self.scratch.decode_moe_q_scratch,
                    self.scratch.decode_moe_q_scratch + q_lat_bytes as u64,
                ))
            } else {
                None
            };

            let bank_cap = (self.staging_slots.len() / 2).max(1);
            let n_chunks = pcie_cold.len().div_ceil(bank_cap);
            let base_bank = self.prefill_next_bank;
            self.prefill_next_bank ^= n_chunks & 1;

            let mut chunk_metas = vec![(0usize, 0usize, 0usize); n_chunks];
            for (ci, slot) in chunk_metas.iter_mut().enumerate().take(n_chunks.min(2)) {
                let lo = ci * bank_cap;
                let hi = (lo + bank_cap).min(pcie_cold.len());
                *slot = self.enqueue_cold_bank(
                    (base_bank + ci) & 1,
                    moe_idx,
                    &pcie_cold[lo..hi],
                    true,
                )?;
            }

            for ci in 0..n_chunks {
                let bank_idx = (base_bank + ci) & 1;
                let (ng, max_glen, sub_tasks) = chunk_metas[ci];
                self.prefill_bank_copy_ev[bank_idx].stream_wait(stream)?;
                let w4a8_lat = if total_t > 8
                    && (self.rt.caps().mxfp_block_tc || self.rt.caps().tc_sm80)
                    && exp_lat.is_multiple_of(128)
                    && exp_ff.is_multiple_of(128)
                    && self.expert_count <= 512
                    && mxfp8_planes_bytes(total_t as u32, exp_lat as u32)
                        <= self.scratch.mxfp8_scratch_bytes
                {
                    let sc_off = mxfp8_planes_scale_offset(total_t as u32, exp_lat as u32);
                    let a_codes = self.scratch.mxfp8_scratch;
                    let a_scales = self.scratch.mxfp8_scratch + sc_off as u64;
                    self.kernels.mxfp8_quantize_planes(
                        stream,
                        MxFp8QuantizePlanesParams {
                            x: self.scratch.moe_lat,
                            row_ids: 0,
                            x_dtype: DType::F32,
                            out_codes: a_codes,
                            out_scales: a_scales,
                            rows: total_t as u32,
                            cols: exp_lat as u32,
                            enable_pdl,
                        },
                    )?;
                    Some((a_codes, a_scales))
                } else {
                    None
                };
                self.launch_prefill_moe_grouped(
                    stream,
                    self.scratch.prefill_exp_tab[bank_idx],
                    1 + bank_idx,
                    ng,
                    max_glen,
                    sub_tasks,
                    num_tasks,
                    if w4a8_lat.is_some() { None } else { qx_pair },
                    w4a8_lat,
                    false,
                    false,
                    enable_pdl,
                )?;
                self.prefill_bank_comp_ev[bank_idx].record(stream)?;
                self.prefill_bank_comp_in_use[bank_idx] = true;
                if ci + 2 < n_chunks {
                    let next_ci = ci + 2;
                    let lo = next_ci * bank_cap;
                    let hi = (lo + bank_cap).min(pcie_cold.len());
                    chunk_metas[next_ci] =
                        self.enqueue_cold_bank(bank_idx, moe_idx, &pcie_cold[lo..hi], true)?;
                }
            }
        }

        if let Some((expected_seq, bank, n_tasks)) = active_cpu {
            self.enqueue_scatter_cpu_batch(
                stream,
                expected_seq,
                bank,
                n_tasks,
                true,
                false,
                enable_pdl,
            )?;
            return Ok(true);
        }
        Ok(false)
    }

    pub fn prefill_seq(
        &mut self,
        seq_slot: usize,
        tokens: &[u32],
        tap: &mut EagerDebugTap,
    ) -> Result<Mistral5ForwardOutput, ModelError> {
        let (mut outs, _) = self.run_seq_tokens(seq_slot, tokens, false, false, false, tap)?;
        Ok(outs.pop().unwrap())
    }

    pub fn prefill_seq_with_mtp(
        &mut self,
        seq_slot: usize,
        tokens: &[u32],
        tap: &mut EagerDebugTap,
    ) -> Result<Mistral5ForwardOutput, ModelError> {
        let (mut outs, _) = self.run_seq_tokens(seq_slot, tokens, false, false, true, tap)?;
        Ok(outs.pop().unwrap())
    }

    pub fn prefill_seq_greedy(
        &mut self,
        seq_slot: usize,
        tokens: &[u32],
    ) -> Result<(u32, f32), ModelError> {
        let mut no_tap = EagerDebugTap::disabled();
        let (_, mut greedy) =
            self.run_seq_tokens(seq_slot, tokens, false, true, false, &mut no_tap)?;
        Ok(greedy.pop().unwrap())
    }

    pub fn prefill_seq_greedy_with_mtp(
        &mut self,
        seq_slot: usize,
        tokens: &[u32],
    ) -> Result<(u32, f32), ModelError> {
        let mut no_tap = EagerDebugTap::disabled();
        let (_, mut greedy) =
            self.run_seq_tokens(seq_slot, tokens, false, true, true, &mut no_tap)?;
        Ok(greedy.pop().unwrap())
    }

    fn restore_vision_shrunk_sbs(&mut self, shrunk_n: usize) -> Result<(), ModelError> {
        if shrunk_n == 0 {
            return Ok(());
        }
        let _ = self.expert_cache.grow_striped_slots_from_arena(
            &mut self.arena,
            shrunk_n,
            &self.expert_slot_weights,
        )?;
        let _ = self.refill_empty_expert_slots(usize::MAX)?;
        self.invalidate_captured_graphs();
        self.rt.blocking_sync_compute()?;
        Ok(())
    }

    pub fn run_with_borrowed_arena<T, F>(&mut self, f: F) -> Result<T, ModelError>
    where
        F: FnOnce(
            &mut caldera_cuda::TwoSidedSuperblockArena,
            &mut ExpertCacheBank,
            usize,
            &[u32],
        ) -> Result<T, ModelError>,
    {
        self.ensure_not_demoted()?;
        self.rt.bind_current_thread()?;
        self.flush_pending_verify_routing()?;
        self.poll_and_sync_promotions(true)?;
        let _ = self.expert_cache.drain_pending_promotions();
        self.rt.blocking_sync_compute()?;
        self.rt.blocking_sync_copy()?;
        let mapped_free = self.mapped_free_expert_sbs();
        let saved_kv_lo = self.arena.kv_lo;
        let saved_expert_hi = self.arena.expert_hi;
        self.arena.kv_lo = saved_expert_hi.saturating_add(mapped_free).min(saved_kv_lo);
        let max_shrink = saved_expert_hi;
        let res = f(
            &mut self.arena,
            &mut self.expert_cache,
            max_shrink,
            &self.expert_slot_weights,
        );
        let _ = self.rt.blocking_sync_compute();
        let _ = self.rt.blocking_sync_copy();
        self.arena.kv_lo = saved_kv_lo;
        let shrunk_n = saved_expert_hi.saturating_sub(self.arena.expert_hi);
        let restore_res = if shrunk_n > 0 {
            self.restore_vision_shrunk_sbs(shrunk_n)
        } else {
            Ok(())
        };
        let out = res?;
        restore_res?;
        Ok(out)
    }

    pub fn encode_image_borrowed_f32(
        &mut self,
        raw_bytes: &[u8],
    ) -> Result<(ImagePlan, Vec<f32>, VisionEncodeStats), ModelError> {
        self.ensure_not_demoted()?;
        self.rt.bind_current_thread()?;
        self.poll_and_sync_promotions(true)?;
        let _ = self.expert_cache.drain_pending_promotions();
        self.rt.blocking_sync_compute()?;
        let (free_before, _) = self.rt.free_vram()?;

        let t0 = Instant::now();
        let hash = VisionMediaCache::hash_bytes(raw_bytes);
        let (v_cfg, cached) = {
            let vst = self
                .vision
                .as_mut()
                .ok_or_else(|| ModelError::InvalidConfig("model has no vision encoder".into()))?;
            (*vst.encoder.config(), vst.cache.get(&hash))
        };
        if let Some(hit) = cached {
            let (free_after, _) = self.rt.free_vram()?;
            let vram_delta_bytes = (free_before as i64) - (free_after as i64);
            return Ok((
                hit.plan,
                hit.rows_f32.clone(),
                VisionEncodeStats {
                    plan: hit.plan,
                    encode_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    cache_hit: true,
                    borrowed_sbs: 0,
                    shrunk_expert_sbs: 0,
                    vram_delta_bytes,
                },
            ));
        }

        let decoded = decode_image_bytes(raw_bytes)?;
        let plan = plan_image(
            decoded.width,
            decoded.height,
            v_cfg.image_size,
            v_cfg.patch_size,
            v_cfg.merge_size,
        )?;
        let planar = preprocess_mistral5(&decoded, plan);
        let (out_bytes, work_bytes) = {
            let vst = self.vision.as_ref().unwrap();
            (
                vst.encoder.output_bytes_for_plan(plan),
                vst.encoder.workspace_bytes_for_patches(plan.patch_count()),
            )
        };

        let aligned_out = align_up(out_bytes, TENSOR_ALIGN);
        let aligned_work = align_up(work_bytes, TENSOR_ALIGN);
        if self.is_shared_vram_broker
            && let Ok(lease) =
                borrow_vision_transient_workspace(&self.vram_broker, aligned_out + aligned_work)
        {
            let out_base = lease.dev_ptr();
            let work_base = out_base + aligned_out as u64;
            let work_cap = lease.byte_len().saturating_sub(aligned_out);
            let encode_res: Result<Vec<f32>, ModelError> = (|| {
                let vst = self.vision.as_mut().unwrap();
                let done_ev = vst.encoder.encode_planar_into_borrowed_arena(
                    &self.gemm, work_base, work_cap, &planar, plan, out_base,
                )?;
                self.rt.synchronize_event(done_ev)?;
                let mut rows_f32 = vec![0.0f32; plan.merged_count() * v_cfg.text_hidden_size];
                self.rt.copy_dtoh_sync(&mut rows_f32, out_base)?;
                vst.cache.insert(Arc::new(CachedVisionEmbedding {
                    hash,
                    plan,
                    hidden_size: v_cfg.text_hidden_size,
                    rows_f32: rows_f32.clone(),
                }));
                Ok(rows_f32)
            })();
            let _ = self.rt.blocking_sync_compute();
            drop(lease);
            let rows_f32 = encode_res?;
            let (free_after, _) = self.rt.free_vram()?;
            let vram_delta_bytes = (free_before as i64) - (free_after as i64);
            return Ok((
                plan,
                rows_f32,
                VisionEncodeStats {
                    plan,
                    encode_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    cache_hit: false,
                    borrowed_sbs: 0,
                    shrunk_expert_sbs: 0,
                    vram_delta_bytes,
                },
            ));
        }

        let out_sbs = out_bytes.div_ceil(SUPERBLOCK_BYTES).max(1);
        let work_sbs = work_bytes.div_ceil(SUPERBLOCK_BYTES).max(1);
        let need_sbs = out_sbs + work_sbs;

        let mapped_free = self.mapped_free_expert_sbs();
        let shrink_n = need_sbs.saturating_sub(mapped_free);
        let shrunk_n = if shrink_n > 0 {
            self.migrate_and_shrink_expert_sbs(shrink_n)?
        } else {
            0
        };
        let mapped_free_after = self.mapped_free_expert_sbs();
        if mapped_free_after < need_sbs {
            let _ = self.restore_vision_shrunk_sbs(shrunk_n);
            return Err(ModelError::InvalidConfig(format!(
                "insufficient mapped VRAM arena for vision encode: need {need_sbs} SBs, free {mapped_free_after}"
            )));
        }

        let start_hi = self.arena.expert_hi;
        let mut out_base = 0u64;
        for i in 0..out_sbs {
            let (_, ptr) = self.arena.alloc_expert_block()?;
            if i == 0 {
                out_base = ptr;
            }
        }
        let mut work_base = 0u64;
        for i in 0..work_sbs {
            let (_, ptr) = self.arena.alloc_expert_block()?;
            if i == 0 {
                work_base = ptr;
            }
        }

        let encode_res: Result<Vec<f32>, ModelError> = (|| {
            let vst = self.vision.as_mut().unwrap();
            let done_ev = vst.encoder.encode_planar_into_borrowed_arena(
                &self.gemm,
                work_base,
                work_sbs * SUPERBLOCK_BYTES,
                &planar,
                plan,
                out_base,
            )?;
            self.rt.synchronize_event(done_ev)?;
            let mut rows_f32 = vec![0.0f32; plan.merged_count() * v_cfg.text_hidden_size];
            self.rt.copy_dtoh_sync(&mut rows_f32, out_base)?;
            vst.cache.insert(Arc::new(CachedVisionEmbedding {
                hash,
                plan,
                hidden_size: v_cfg.text_hidden_size,
                rows_f32: rows_f32.clone(),
            }));
            Ok(rows_f32)
        })();

        let _ = self.rt.blocking_sync_compute();
        self.arena.expert_hi = start_hi;
        let restore_res = self.restore_vision_shrunk_sbs(shrunk_n);
        let rows_f32 = encode_res?;
        restore_res?;

        let (free_after, _) = self.rt.free_vram()?;
        let vram_delta_bytes = (free_before as i64) - (free_after as i64);
        Ok((
            plan,
            rows_f32,
            VisionEncodeStats {
                plan,
                encode_ms: t0.elapsed().as_secs_f64() * 1000.0,
                cache_hit: false,
                borrowed_sbs: need_sbs,
                shrunk_expert_sbs: shrunk_n,
                vram_delta_bytes,
            },
        ))
    }

    pub fn prefill_seq_multimodal(
        &mut self,
        seq_slot: usize,
        tokens: &[u32],
        images: &[&[u8]],
        tap: &mut EagerDebugTap,
    ) -> Result<Mistral5ForwardOutput, ModelError> {
        let (out, _) = self.prefill_seq_multimodal_window(
            seq_slot,
            tokens,
            0,
            tokens.len(),
            images,
            false,
            false,
            tap,
        )?;
        Ok(out.unwrap())
    }

    pub fn prefill_seq_with_mtp_multimodal(
        &mut self,
        seq_slot: usize,
        tokens: &[u32],
        images: &[&[u8]],
        tap: &mut EagerDebugTap,
    ) -> Result<Mistral5ForwardOutput, ModelError> {
        let (out, _) = self.prefill_seq_multimodal_window(
            seq_slot,
            tokens,
            0,
            tokens.len(),
            images,
            false,
            true,
            tap,
        )?;
        Ok(out.unwrap())
    }

    pub fn prefill_seq_greedy_multimodal(
        &mut self,
        seq_slot: usize,
        tokens: &[u32],
        images: &[&[u8]],
    ) -> Result<(u32, f32), ModelError> {
        let mut no_tap = EagerDebugTap::disabled();
        let (_, greedy) = self.prefill_seq_multimodal_window(
            seq_slot,
            tokens,
            0,
            tokens.len(),
            images,
            true,
            false,
            &mut no_tap,
        )?;
        Ok(greedy.unwrap())
    }

    pub fn prefill_seq_greedy_with_mtp_multimodal(
        &mut self,
        seq_slot: usize,
        tokens: &[u32],
        images: &[&[u8]],
    ) -> Result<(u32, f32), ModelError> {
        let mut no_tap = EagerDebugTap::disabled();
        let (_, greedy) = self.prefill_seq_multimodal_window(
            seq_slot,
            tokens,
            0,
            tokens.len(),
            images,
            true,
            true,
            &mut no_tap,
        )?;
        Ok(greedy.unwrap())
    }

    fn mapped_free_expert_sbs(&self) -> usize {
        let sbs_per_slab = (self.vram_vmm.slab_bytes() / self.arena.superblock_bytes).max(1);
        let mut mapped_hi = self.arena.expert_hi;
        while mapped_hi < self.arena.kv_lo && self.vram_vmm.is_slab_mapped(mapped_hi / sbs_per_slab)
        {
            mapped_hi += 1;
        }
        mapped_hi.saturating_sub(self.arena.expert_hi)
    }

    pub fn prefill_chunk_with_media_spans(
        &mut self,
        seq_slot: usize,
        tokens: &[u32],
        media: &[EncodedMediaSpan],
        greedy_only: bool,
        populate_mtp: bool,
        tap: &mut EagerDebugTap,
    ) -> Result<ForwardOutputs, ModelError> {
        self.ensure_not_demoted()?;
        if seq_slot >= MAX_BATCH {
            return Err(ModelError::InvalidConfig(format!(
                "seq_slot {seq_slot} >= {MAX_BATCH}"
            )));
        }
        if media.is_empty() {
            return self.run_seq_tokens(seq_slot, tokens, false, greedy_only, populate_mtp, tap);
        }
        let v_cfg = *self
            .vision
            .as_ref()
            .ok_or_else(|| ModelError::InvalidConfig("model has no vision encoder".into()))?
            .encoder
            .config();
        let h = self.m5_config.hidden_size;
        let mut pairs: Vec<(usize, usize)> = Vec::new();
        let mut total_rows = 0usize;
        for span in media {
            if span.token_start >= span.token_end || span.token_end > tokens.len() {
                return Err(ModelError::InvalidConfig(format!(
                    "invalid EncodedMediaSpan [{}..{}) for chunk len {}",
                    span.token_start,
                    span.token_end,
                    tokens.len()
                )));
            }
            if span.media.hidden_size != h {
                return Err(ModelError::ShapeMismatch(format!(
                    "EncodedMedia hidden_size {} != model hidden_size {h}",
                    span.media.hidden_size
                )));
            }
            if span.media.embeddings_f32.len() != span.media.token_count * h {
                return Err(ModelError::ShapeMismatch(format!(
                    "EncodedMedia embeddings len {} != token_count {} * {h}",
                    span.media.embeddings_f32.len(),
                    span.media.token_count
                )));
            }
            let mut positions: Vec<usize> = (span.token_start..span.token_end)
                .filter(|&idx| tokens[idx] == v_cfg.image_token_id)
                .collect();
            if positions.is_empty() && span.token_end - span.token_start == span.media.token_count {
                positions.extend(span.token_start..span.token_end);
            }
            if positions.len() != span.media.token_count {
                return Err(ModelError::ShapeMismatch(format!(
                    "EncodedMediaSpan [{}..{}) has {} image positions != media token_count {}",
                    span.token_start,
                    span.token_end,
                    positions.len(),
                    span.media.token_count
                )));
            }
            for (r, tok_idx) in positions.into_iter().enumerate() {
                pairs.push((tok_idx, total_rows + r));
            }
            total_rows += span.media.token_count;
        }
        pairs.sort_unstable_by_key(|&(t, _)| t);
        let mut flat_f32 = Vec::with_capacity(total_rows * h);
        for span in media {
            flat_f32.extend_from_slice(&span.media.embeddings_f32);
        }

        self.rt.bind_current_thread()?;
        self.poll_and_sync_promotions(true)?;
        let _ = self.expert_cache.drain_pending_promotions();
        self.rt.blocking_sync_compute()?;

        let start_pos = self.seq_states[seq_slot].pos;
        self.ensure_seq_pages(seq_slot, start_pos + tokens.len())?;
        if populate_mtp && self.mtp_weights.is_some() {
            let mtp_start = self.seq_states[seq_slot].mtp_pos;
            self.ensure_mtp_pages(seq_slot, mtp_start + tokens.len())?;
        }

        let media_bytes = align_up((flat_f32.len() * 4).max(TENSOR_ALIGN), TENSOR_ALIGN);
        if self.is_shared_vram_broker
            && let Ok(lease) = borrow_vision_transient_workspace(&self.vram_broker, media_bytes)
        {
            let out_base = lease.dev_ptr();
            let done_ev = self.vision.as_ref().unwrap().encoder.done_event();
            let copy_res: Result<(), ModelError> = (|| {
                if !flat_f32.is_empty() {
                    self.rt.copy_htod_sync(out_base, &flat_f32)?;
                }
                self.rt.record_event(done_ev, self.rt.compute_stream)?;
                Ok(())
            })();
            let run_res = match copy_res {
                Ok(()) => {
                    let splice = VisionSplicePlan {
                        out_dev_ptr: out_base,
                        done_ev,
                        pairs: &pairs,
                    };
                    self.run_seq_tokens_with_vision(
                        seq_slot,
                        tokens,
                        false,
                        greedy_only,
                        populate_mtp,
                        tap,
                        Some(splice),
                    )
                }
                Err(e) => Err(e),
            };
            if let Some(ref mut vst) = self.vision
                && vst.splice_in_use
            {
                if let Err(e) = vst.splice_ev.synchronize() {
                    log_warn("vision", &format!("splice event sync failed: {e}"));
                }
                vst.splice_in_use = false;
            }
            if let Err(e) = self.rt.blocking_sync_compute() {
                log_warn(
                    "vision",
                    &format!("compute sync after media prefill failed: {e}"),
                );
            }
            drop(lease);
            return run_res;
        }

        let need_sbs = media_bytes.div_ceil(SUPERBLOCK_BYTES).max(1);
        let mapped_free = self.mapped_free_expert_sbs();
        let shrink_n = need_sbs.saturating_sub(mapped_free);
        let shrunk_n = if shrink_n > 0 {
            self.migrate_and_shrink_expert_sbs(shrink_n)?
        } else {
            0
        };
        let mapped_free_after = self.mapped_free_expert_sbs();
        if mapped_free_after < need_sbs {
            if let Err(e) = self.restore_vision_shrunk_sbs(shrunk_n) {
                log_warn(
                    "vision",
                    &format!("restore shrunk sbs after media alloc OOM failed: {e}"),
                );
            }
            return Err(ModelError::InvalidConfig(format!(
                "insufficient mapped VRAM arena for media prefill: need {need_sbs} SBs, free {mapped_free_after}"
            )));
        }

        let out_start_hi = self.arena.expert_hi;
        let mut out_base = 0u64;
        for i in 0..need_sbs {
            let (_, ptr) = self.arena.alloc_expert_block()?;
            if i == 0 {
                out_base = ptr;
            }
        }

        let done_ev = self.vision.as_ref().unwrap().encoder.done_event();
        let copy_res: Result<(), ModelError> = (|| {
            if !flat_f32.is_empty() {
                self.rt.copy_htod_sync(out_base, &flat_f32)?;
            }
            self.rt.record_event(done_ev, self.rt.compute_stream)?;
            Ok(())
        })();
        let saved_defer = self.defer_wide_prefill_refill;
        self.defer_wide_prefill_refill = true;
        let run_res = match copy_res {
            Ok(()) => {
                let splice = VisionSplicePlan {
                    out_dev_ptr: out_base,
                    done_ev,
                    pairs: &pairs,
                };
                self.run_seq_tokens_with_vision(
                    seq_slot,
                    tokens,
                    false,
                    greedy_only,
                    populate_mtp,
                    tap,
                    Some(splice),
                )
            }
            Err(e) => Err(e),
        };
        if let Some(ref mut vst) = self.vision
            && vst.splice_in_use
        {
            if let Err(e) = vst.splice_ev.synchronize() {
                log_warn("vision", &format!("splice event sync failed: {e}"));
            }
            vst.splice_in_use = false;
        }
        if let Err(e) = self.rt.blocking_sync_compute() {
            log_warn(
                "vision",
                &format!("compute sync after media prefill failed: {e}"),
            );
        }
        self.arena.expert_hi = out_start_hi;
        let restore_res = self.restore_vision_shrunk_sbs(shrunk_n);
        self.defer_wide_prefill_refill = saved_defer;
        let refill_res = if !saved_defer && self.prefill_loan_needs_refill {
            self.finish_deferred_prefill_refill()
        } else {
            Ok(())
        };
        let outs = run_res?;
        restore_res?;
        refill_res?;
        Ok(outs)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prefill_seq_multimodal_window(
        &mut self,
        seq_slot: usize,
        full_prompt: &[u32],
        start_idx: usize,
        end_idx: usize,
        images: &[&[u8]],
        greedy_only: bool,
        populate_mtp: bool,
        tap: &mut EagerDebugTap,
    ) -> Result<MultimodalPrefillOutput, ModelError> {
        self.ensure_not_demoted()?;
        if start_idx >= end_idx || end_idx > full_prompt.len() {
            return Err(ModelError::InvalidConfig(
                "invalid multimodal prefill window".into(),
            ));
        }
        let slice = &full_prompt[start_idx..end_idx];
        if images.is_empty() {
            let (mut outs, mut greedy) =
                self.run_seq_tokens(seq_slot, slice, false, greedy_only, populate_mtp, tap)?;
            return Ok((outs.pop(), greedy.pop()));
        }

        let v_cfg = *self
            .vision
            .as_ref()
            .ok_or_else(|| ModelError::InvalidConfig("model has no vision encoder".into()))?
            .encoder
            .config();
        let blocks = find_mistral_image_blocks(
            full_prompt,
            v_cfg.image_token_id,
            v_cfg.image_break_token_id,
            v_cfg.image_end_token_id,
        );
        if blocks.len() != images.len() {
            return Err(ModelError::ShapeMismatch(format!(
                "prompt has {} [IMG] blocks but {} images were supplied",
                blocks.len(),
                images.len()
            )));
        }

        let mut active_imgs: Vec<usize> = Vec::new();
        let mut raw_triples: Vec<(usize, usize, usize)> = Vec::new();
        for (img_idx, positions) in blocks.iter().enumerate() {
            let mut any_in_win = false;
            for (row_idx, &tok_pos) in positions.iter().enumerate() {
                if tok_pos >= start_idx && tok_pos < end_idx {
                    raw_triples.push((tok_pos - start_idx, img_idx, row_idx));
                    any_in_win = true;
                }
            }
            if any_in_win {
                active_imgs.push(img_idx);
            }
        }
        if raw_triples.is_empty() {
            let (mut outs, mut greedy) =
                self.run_seq_tokens(seq_slot, slice, false, greedy_only, populate_mtp, tap)?;
            return Ok((outs.pop(), greedy.pop()));
        }
        raw_triples.sort_unstable_by_key(|&(t, _, _)| t);

        self.rt.bind_current_thread()?;
        self.poll_and_sync_promotions(true)?;
        let _ = self.expert_cache.drain_pending_promotions();
        self.rt.blocking_sync_compute()?;

        let start_pos = self.seq_states[seq_slot].pos;
        self.ensure_seq_pages(seq_slot, start_pos + slice.len())?;
        if populate_mtp && self.mtp_weights.is_some() {
            let mtp_start = self.seq_states[seq_slot].mtp_pos;
            self.ensure_mtp_pages(seq_slot, mtp_start + slice.len())?;
        }

        enum PreparedImage {
            Cached(Arc<CachedVisionEmbedding>),
            Encode {
                hash: [u8; 32],
                plan: ImagePlan,
                planar: Vec<f32>,
            },
        }

        let mut prepared: Vec<(usize, usize, PreparedImage)> =
            Vec::with_capacity(active_imgs.len());
        let mut total_out_rows = 0usize;
        let mut max_work_bytes = 0usize;
        let h = self.m5_config.hidden_size;

        for &img_idx in &active_imgs {
            let raw_bytes = images[img_idx];
            let expected_rows = blocks[img_idx].len();
            let hash = VisionMediaCache::hash_bytes(raw_bytes);
            let cached_opt = self.vision.as_mut().unwrap().cache.get(&hash);
            if let Some(hit) = cached_opt {
                if hit.plan.merged_count() != expected_rows {
                    return Err(ModelError::ShapeMismatch(format!(
                        "cached image {img_idx} merged rows {} != prompt [IMG] count {expected_rows}",
                        hit.plan.merged_count()
                    )));
                }
                let row_off = total_out_rows;
                total_out_rows += expected_rows;
                prepared.push((img_idx, row_off, PreparedImage::Cached(hit)));
            } else {
                let decoded = decode_image_bytes(raw_bytes)?;
                let plan = plan_image(
                    decoded.width,
                    decoded.height,
                    v_cfg.image_size,
                    v_cfg.patch_size,
                    v_cfg.merge_size,
                )?;
                if plan.merged_count() != expected_rows {
                    return Err(ModelError::ShapeMismatch(format!(
                        "image {img_idx} merged rows {} != prompt [IMG] count {expected_rows}",
                        plan.merged_count()
                    )));
                }
                let planar = preprocess_mistral5(&decoded, plan);
                let wb = self
                    .vision
                    .as_ref()
                    .unwrap()
                    .encoder
                    .workspace_bytes_for_patches(plan.patch_count());
                max_work_bytes = max_work_bytes.max(wb);
                let row_off = total_out_rows;
                total_out_rows += expected_rows;
                prepared.push((
                    img_idx,
                    row_off,
                    PreparedImage::Encode { hash, plan, planar },
                ));
            }
        }

        let mut img_row_base = vec![0usize; images.len()];
        for &(img_idx, row_off, _) in &prepared {
            img_row_base[img_idx] = row_off;
        }
        let pairs: Vec<(usize, usize)> = raw_triples
            .iter()
            .map(|&(local_tok, img_idx, img_row)| (local_tok, img_row_base[img_idx] + img_row))
            .collect();

        let out_sbs = align_up(total_out_rows * h * 4, TENSOR_ALIGN)
            .div_ceil(SUPERBLOCK_BYTES)
            .max(1);
        let work_sbs = if max_work_bytes > 0 {
            max_work_bytes.div_ceil(SUPERBLOCK_BYTES).max(1)
        } else {
            0
        };
        let need_sbs = out_sbs + work_sbs;

        let mapped_free = self.mapped_free_expert_sbs();
        let shrink_n = need_sbs.saturating_sub(mapped_free);
        let shrunk_n = if shrink_n > 0 {
            self.migrate_and_shrink_expert_sbs(shrink_n)?
        } else {
            0
        };
        let mapped_free_after = self.mapped_free_expert_sbs();
        if mapped_free_after < need_sbs {
            let _ = self.restore_vision_shrunk_sbs(shrunk_n);
            return Err(ModelError::InvalidConfig(format!(
                "insufficient mapped VRAM arena for multimodal prefill: need {need_sbs} SBs, free {mapped_free_after}"
            )));
        }

        let out_start_hi = self.arena.expert_hi;
        let mut out_base = 0u64;
        for i in 0..out_sbs {
            let (_, ptr) = self.arena.alloc_expert_block()?;
            if i == 0 {
                out_base = ptr;
            }
        }
        let work_start_hi = self.arena.expert_hi;
        let mut work_base = 0u64;
        for i in 0..work_sbs {
            let (_, ptr) = self.arena.alloc_expert_block()?;
            if i == 0 {
                work_base = ptr;
            }
        }

        let encode_res: Result<CuEvent, ModelError> = (|| {
            let done_ev = self.vision.as_ref().unwrap().encoder.done_event();
            for &(_, row_off, ref item) in &prepared {
                let dst_ptr = out_base + (row_off * h * 4) as u64;
                match item {
                    PreparedImage::Cached(hit) => {
                        self.rt.copy_htod_sync(dst_ptr, &hit.rows_f32)?;
                        self.rt.record_event(done_ev, self.rt.compute_stream)?;
                    }
                    PreparedImage::Encode { hash, plan, planar } => {
                        let vst = self.vision.as_mut().unwrap();
                        let ev = vst.encoder.encode_planar_into_borrowed_arena(
                            &self.gemm,
                            work_base,
                            work_sbs * SUPERBLOCK_BYTES,
                            planar,
                            *plan,
                            dst_ptr,
                        )?;
                        self.rt.synchronize_event(ev)?;
                        let mut rows_f32 = vec![0.0f32; plan.merged_count() * h];
                        self.rt.copy_dtoh_sync(&mut rows_f32, dst_ptr)?;
                        vst.cache.insert(Arc::new(CachedVisionEmbedding {
                            hash: *hash,
                            plan: *plan,
                            hidden_size: h,
                            rows_f32,
                        }));
                    }
                }
            }
            Ok(done_ev)
        })();

        self.arena.expert_hi = work_start_hi;

        let saved_defer = self.defer_wide_prefill_refill;
        self.defer_wide_prefill_refill = true;
        let run_res = match encode_res {
            Ok(done_ev) => {
                let splice = VisionSplicePlan {
                    out_dev_ptr: out_base,
                    done_ev,
                    pairs: &pairs,
                };
                self.run_seq_tokens_with_vision(
                    seq_slot,
                    slice,
                    false,
                    greedy_only,
                    populate_mtp,
                    tap,
                    Some(splice),
                )
            }
            Err(e) => Err(e),
        };

        if let Some(ref mut vst) = self.vision
            && vst.splice_in_use
        {
            if let Err(e) = vst.splice_ev.synchronize() {
                log_warn("vision", &format!("splice event sync failed: {e}"));
            }
            vst.splice_in_use = false;
        }
        if let Err(e) = self.rt.blocking_sync_compute() {
            log_warn(
                "vision",
                &format!("compute sync after multimodal prefill failed: {e}"),
            );
        }
        self.arena.expert_hi = out_start_hi;
        let restore_res = self.restore_vision_shrunk_sbs(shrunk_n);
        self.defer_wide_prefill_refill = saved_defer;
        let refill_res = if !saved_defer && self.prefill_loan_needs_refill {
            self.finish_deferred_prefill_refill()
        } else {
            Ok(())
        };
        let (mut outs, mut greedy) = run_res?;
        restore_res?;
        refill_res?;
        Ok((outs.pop(), greedy.pop()))
    }

    pub fn verify_seq_tokens(
        &mut self,
        seq_slot: usize,
        tokens: &[u32],
        tap: &mut EagerDebugTap,
    ) -> Result<Vec<Mistral5ForwardOutput>, ModelError> {
        if !tap.is_enabled()
            && !self.profile_gpu_phases
            && tokens.len() <= MAX_GRAPH_TOKENS
            && self.can_verify_greedy_in_place(seq_slot, tokens.len())
        {
            let (outs, _) = self.decode_verify_batch_inner(
                &[(seq_slot, tokens)],
                tap,
                super::decode::FullLogitsMode::Owned,
                true,
                None,
            )?;
            return Ok(outs);
        }
        let (outs, _) = self.run_seq_tokens(seq_slot, tokens, true, false, false, tap)?;
        Ok(outs)
    }

    pub fn verify_seq_tokens_into(
        &mut self,
        seq_slot: usize,
        tokens: &[u32],
        logits_out: &mut Vec<f32>,
        h_finals_out: &mut Vec<f32>,
    ) -> Result<(), ModelError> {
        let mut no_tap = EagerDebugTap::disabled();
        if !self.profile_gpu_phases
            && tokens.len() <= MAX_GRAPH_TOKENS
            && self.can_verify_greedy_in_place(seq_slot, tokens.len())
        {
            let _ = self.decode_verify_batch_inner(
                &[(seq_slot, tokens)],
                &mut no_tap,
                super::decode::FullLogitsMode::IntoBufs {
                    logits: logits_out,
                    h_finals: Some(h_finals_out),
                },
                true,
                None,
            )?;
            return Ok(());
        }
        let (outs, _) = self.run_seq_tokens(seq_slot, tokens, true, false, false, &mut no_tap)?;
        let vocab = self.m5_config.vocab_size;
        let h = self.m5_config.hidden_size;
        logits_out.clear();
        logits_out.reserve(outs.len() * vocab);
        h_finals_out.clear();
        h_finals_out.reserve(outs.len() * h);
        for o in &outs {
            logits_out.extend_from_slice(&o.logits);
            h_finals_out.extend_from_slice(&o.h_final);
        }
        Ok(())
    }

    pub fn verify_seq_tokens_greedy(
        &mut self,
        seq_slot: usize,
        tokens: &[u32],
    ) -> Result<Vec<(u32, f32)>, ModelError> {
        let mut no_tap = EagerDebugTap::disabled();
        if tokens.len() <= MAX_GRAPH_TOKENS
            && self.can_verify_greedy_in_place(seq_slot, tokens.len())
        {
            let (_, greedy) = self.decode_verify_batch_inner(
                &[(seq_slot, tokens)],
                &mut no_tap,
                super::decode::FullLogitsMode::None,
                true,
                None,
            )?;
            return Ok(greedy);
        }
        let (_, greedy) = self.run_seq_tokens(seq_slot, tokens, true, true, false, &mut no_tap)?;
        Ok(greedy)
    }

    pub fn verify_seq_tokens_sampled(
        &mut self,
        seq_slot: usize,
        tokens: &[u32],
        sample: super::GpuSampleSpec,
    ) -> Result<Vec<(u32, f32)>, ModelError> {
        let mut no_tap = EagerDebugTap::disabled();
        if tokens.len() <= MAX_GRAPH_TOKENS
            && self.can_verify_greedy_in_place(seq_slot, tokens.len())
            && self.supports_gpu_sampling()
        {
            let (_, sampled) = self.decode_verify_batch_inner(
                &[(seq_slot, tokens)],
                &mut no_tap,
                super::decode::FullLogitsMode::None,
                true,
                Some(sample),
            )?;
            return Ok(sampled);
        }
        Err(ModelError::InvalidConfig(format!(
            "verify_seq_tokens_sampled requires in-place SM120 verify <= {MAX_GRAPH_TOKENS} tokens"
        )))
    }

    pub(super) fn build_wide_scratch(
        &self,
        loan_base: CuDevicePtr,
        chunk_cap: usize,
    ) -> (ActivationScratch, usize) {
        let e = self.m5_config.hidden_size;
        let s_cnt = self.m5_config.residual_stream_count;
        let ff = self.m5_config.feed_forward_length;
        let exp_ff = self.m5_config.expert_feed_forward_length;
        let exp_lat = self.m5_config.expert_latent_length;
        let top_k = self.m5_config.expert_used_count;
        let gdp_h = self.m5_config.gdp_head_count;
        let gdp_k = self.m5_config.gdp_key_dim;
        let gdp_v = self.m5_config.gdp_value_dim;
        let gdp_hh = self.m5_config.gdp_householder_count;
        let conv_cols = self.m5_config.gdp_conv_cols();
        let z_dim = self.m5_config.gdp_z_dim();
        let attn_q_dim = self.m5_config.attn_head_count * self.m5_config.attn_head_dim;
        let attn_kv_dim = self.m5_config.attn_head_count_kv * self.m5_config.attn_head_dim;
        let idx_h = self.m5_config.idx_head_count;
        let idx_d = self.m5_config.idx_head_dim;

        let can_w4a8 = (self.rt.caps().mxfp_block_tc || self.rt.caps().tc_sm80)
            && exp_lat.is_multiple_of(128)
            && exp_ff.is_multiple_of(128)
            && self.expert_count <= 512;
        let mxfp8_scratch_bytes = if can_w4a8 {
            let max_in_k = (2 * e).max(attn_q_dim).max(z_dim).max(exp_ff).max(exp_lat);
            let need_planes = mxfp8_planes_bytes(chunk_cap as u32, max_in_k as u32);
            let min_floor = if self.rt.caps().mxfp_block_tc {
                4 << 20
            } else {
                48 << 20
            };
            min_floor.max(align_up(need_planes, 1 << 20))
        } else if self.rt.caps().mxfp_block_tc {
            let q_lat = align_up(
                chunk_cap * (exp_lat / 32).max(1) * MXFP4_QUANT3_BLOCK_BYTES,
                256,
            );
            let q_exp = chunk_cap * top_k * (exp_ff / 32).max(1) * MXFP4_QUANT3_BLOCK_BYTES;
            (64 << 20).max(align_up(q_lat + q_exp, 1 << 20))
        } else {
            let q8_mask = if self.down_colmajor {
                align_up(chunk_cap * top_k * (exp_ff / 32).max(1) * 36, 256)
                    + align_up(chunk_cap * top_k * (exp_ff / 32).max(1) * 4, 256)
            } else {
                0
            };
            (16 << 20).max(align_up(q8_mask, 1 << 20))
        };

        let mut s_off = 0usize;
        let mut s_res = |bytes: usize| -> usize {
            let off = align_up(s_off, TENSOR_ALIGN);
            s_off = off + bytes.max(TENSOR_ALIGN);
            off
        };
        let off_streams = s_res(chunk_cap * s_cnt * e * 4);
        let off_x_attn = s_res(chunk_cap * e * 4);
        let off_x_routed = s_res(chunk_cap * e * 4);
        let off_x_ffn = off_x_attn;
        let off_w_upd = s_res(chunk_cap * e * 4);
        let off_sh_out = s_res(chunk_cap * e * 4);
        let off_moe_expert_ids = s_res(chunk_cap * top_k * 4);
        let off_moe_expert_weights = s_res(chunk_cap * top_k * 4);
        let off_moe_lat = s_res(chunk_cap * exp_lat * 4);
        let off_moe_lat_sum = s_res(chunk_cap * exp_lat * 4);
        let off_moe_lat_normed = off_moe_lat;
        let off_bf16_x_tmp = s_res((chunk_cap * self.max_bf16_cols).max(1) * 2);
        let off_mxfp8_scratch = s_res(mxfp8_scratch_bytes);

        let union_base = align_up(s_off, TENSOR_ALIGN);
        let mut u_cur = union_base;
        let u_res = |cur: &mut usize, bytes: usize| -> usize {
            let off = align_up(*cur, TENSOR_ALIGN);
            *cur = off + bytes.max(TENSOR_ALIGN);
            off
        };
        let moe_exp_h_bytes = if can_w4a8 {
            mxfp8_planes_bytes((chunk_cap * top_k) as u32, exp_ff as u32)
        } else {
            chunk_cap * top_k * exp_ff * 4
        };
        let off_moe_exp_h = u_res(&mut u_cur, moe_exp_h_bytes);
        let off_moe_gpu_out = if can_w4a8 {
            None
        } else {
            Some(u_res(&mut u_cur, chunk_cap * top_k * exp_lat * 4))
        };
        let mut union_end = u_cur;

        u_cur = union_base;
        let off_embd_bf16 = u_res(&mut u_cur, chunk_cap * e * 2);
        union_end = union_end.max(u_cur);

        u_cur = union_base;
        let off_moe_router_logits = u_res(&mut u_cur, chunk_cap * self.expert_count * 4);
        union_end = union_end.max(u_cur);

        u_cur = union_base;
        let off_gdp_proj = u_res(&mut u_cur, chunk_cap * (conv_cols + z_dim) * 4);
        let off_gdp_ab = u_res(&mut u_cur, chunk_cap * gdp_h * (1 + gdp_hh) * 4);
        let off_gdp_conv_y = u_res(&mut u_cur, chunk_cap * conv_cols * 4);
        let off_gdp_o = u_res(&mut u_cur, chunk_cap * z_dim * 4);
        let off_gdp_gn = if conv_cols >= z_dim {
            off_gdp_conv_y
        } else {
            u_res(&mut u_cur, chunk_cap * z_dim * 4)
        };
        let gdp_chunks = chunk_cap.div_ceil(16);
        let use_tf32_gdp = self.rt.caps().tc_sm80 && gdp_k == 128 && gdp_v == 64 && gdp_hh == 3;
        let gdp_qkv_elem_bytes = if use_tf32_gdp { 2 } else { 4 };
        let off_gdp_qn = u_res(&mut u_cur, chunk_cap * gdp_h * gdp_k * gdp_qkv_elem_bytes);
        let off_gdp_kn = u_res(
            &mut u_cur,
            chunk_cap * gdp_h * gdp_hh * gdp_k * gdp_qkv_elem_bytes,
        );
        let off_gdp_vn = u_res(
            &mut u_cur,
            chunk_cap * gdp_h * gdp_hh * gdp_v * gdp_qkv_elem_bytes,
        );
        let off_gdp_dec = if use_tf32_gdp {
            None
        } else {
            Some(u_res(&mut u_cur, chunk_cap * gdp_h * 4))
        };
        let off_gdp_beta = if use_tf32_gdp {
            None
        } else {
            Some(u_res(&mut u_cur, chunk_cap * gdp_h * gdp_hh * 4))
        };
        let gkk_bytes = if use_tf32_gdp {
            gdp_h * gdp_chunks * 4880
        } else {
            gdp_h * gdp_chunks * 48 * 48 * 4
        };
        let off_gdp_gkk = u_res(&mut u_cur, gkk_bytes);
        let off_gdp_gkq = if use_tf32_gdp {
            None
        } else {
            Some(u_res(&mut u_cur, gdp_h * gdp_chunks * 48 * 16 * 4))
        };
        union_end = union_end.max(u_cur);

        u_cur = union_base;
        let off_sdsa_qkv = u_res(&mut u_cur, chunk_cap * (attn_q_dim + 2 * attn_kv_dim) * 4);
        let off_sdsa_qf = u_res(&mut u_cur, chunk_cap * idx_h * idx_d * 4);
        let off_sdsa_qw = u_res(&mut u_cur, chunk_cap * idx_h * 4);
        let off_sdsa_sel_indices = u_res(&mut u_cur, chunk_cap * self.m5_config.idx_top_k * 4);
        let off_sdsa_sel_counts = u_res(&mut u_cur, chunk_cap * 4);
        let off_sdsa_topk_scratch = u_res(&mut u_cur, self.scratch.sdsa_topk_scratch_bytes);
        let sdsa_phase_base = align_up(u_cur, TENSOR_ALIGN);

        u_cur = sdsa_phase_base;
        let off_sdsa_ln_q = u_res(&mut u_cur, chunk_cap * e * 4);
        let off_sdsa_idx_q = u_res(&mut u_cur, chunk_cap * idx_h * idx_d * 4);
        let off_sdsa_idx_kw = u_res(&mut u_cur, chunk_cap * self.idx_kw_rows * 4);
        let mut sdsa_phase_end = u_cur;

        u_cur = sdsa_phase_base;
        let wide_sdsa_scores_elems = (16 * 1_048_576usize).max(self.scratch.sdsa_scores_cap_elems);
        let off_sdsa_scores = u_res(&mut u_cur, wide_sdsa_scores_elems * 4);
        let can_wide_kslice = self.rt.caps().fp8_tc
            && idx_h == 4
            && idx_d == 128
            && self.m5_config.idx_top_k <= SDSA_TOPK_RUNNING_SAMPLED_MAX_TOP_K;
        let (
            wide_k_panels_cap_keys,
            off_sdsa_k_panels,
            off_sdsa_q_panels,
            off_sdsa_running_cand,
            off_sdsa_running_min,
            off_sdsa_running_cnt,
        ) = if can_wide_kslice {
            let k_cap = self
                .m5_config
                .context_length
                .min(65_536)
                .next_multiple_of(SDSA_KEY_PANEL_KEYS);
            let kp_bytes = (k_cap / SDSA_KEY_PANEL_KEYS) * SDSA_KEY_PANEL_BYTES;
            let qp_bytes = chunk_cap.next_multiple_of(32) * SDSA_QUERY_PANEL_ROW_BYTES;
            let o_kp = u_res(&mut u_cur, kp_bytes);
            let o_qp = u_res(&mut u_cur, qp_bytes);
            let o_rc = u_res(&mut u_cur, chunk_cap * self.m5_config.idx_top_k * 8);
            let o_rm = u_res(&mut u_cur, chunk_cap * 4);
            let o_rn = u_res(&mut u_cur, chunk_cap * 4);
            (
                k_cap,
                Some(o_kp),
                Some(o_qp),
                Some(o_rc),
                Some(o_rm),
                Some(o_rn),
            )
        } else {
            (0, None, None, None, None, None)
        };
        sdsa_phase_end = sdsa_phase_end.max(u_cur);

        u_cur = sdsa_phase_base;
        let off_sdsa_attn_cat = u_res(&mut u_cur, chunk_cap * attn_q_dim * 4);
        sdsa_phase_end = sdsa_phase_end.max(u_cur);
        union_end = union_end.max(sdsa_phase_end);

        u_cur = union_base;
        let off_shexp_h = u_res(&mut u_cur, chunk_cap * exp_ff * 4);
        union_end = union_end.max(u_cur);

        u_cur = union_base;
        let off_ffn_h = u_res(&mut u_cur, chunk_cap * ff * 4);
        union_end = union_end.max(u_cur);

        let total_bytes = align_up(union_end, TENSOR_ALIGN);
        let mut s = self.scratch;
        s.slab_ptr = 0;
        s.chunk_cap = chunk_cap;
        s.embd_bf16 = loan_base + off_embd_bf16 as u64;
        s.streams = loan_base + off_streams as u64;
        s.x_attn = loan_base + off_x_attn as u64;
        s.x_routed = loan_base + off_x_routed as u64;
        s.routed_out = loan_base + off_x_routed as u64;
        s.x_ffn = loan_base + off_x_ffn as u64;
        s.w_upd = loan_base + off_w_upd as u64;
        s.sh_out = loan_base + off_sh_out as u64;
        s.gdp_proj = loan_base + off_gdp_proj as u64;
        s.gdp_ab = loan_base + off_gdp_ab as u64;
        s.gdp_conv_y = loan_base + off_gdp_conv_y as u64;
        s.gdp_o = loan_base + off_gdp_o as u64;
        s.gdp_gn = loan_base + off_gdp_gn as u64;
        s.gdp_qn = loan_base + off_gdp_qn as u64;
        s.gdp_kn = loan_base + off_gdp_kn as u64;
        s.gdp_vn = loan_base + off_gdp_vn as u64;
        s.gdp_dec = off_gdp_dec.map_or(0, |o| loan_base + o as u64);
        s.gdp_beta = off_gdp_beta.map_or(0, |o| loan_base + o as u64);
        s.gdp_gkk = loan_base + off_gdp_gkk as u64;
        s.gdp_gkq = off_gdp_gkq.map_or(0, |o| loan_base + o as u64);
        s.sdsa_qkv = loan_base + off_sdsa_qkv as u64;
        s.sdsa_ln_q = loan_base + off_sdsa_ln_q as u64;
        s.sdsa_idx_q = loan_base + off_sdsa_idx_q as u64;
        s.sdsa_idx_kw = loan_base + off_sdsa_idx_kw as u64;
        s.sdsa_qf = loan_base + off_sdsa_qf as u64;
        s.sdsa_qw = loan_base + off_sdsa_qw as u64;
        s.sdsa_attn_cat = loan_base + off_sdsa_attn_cat as u64;
        s.sdsa_sel_indices = loan_base + off_sdsa_sel_indices as u64;
        s.sdsa_sel_counts = loan_base + off_sdsa_sel_counts as u64;
        s.sdsa_scores = loan_base + off_sdsa_scores as u64;
        s.sdsa_scores_cap_elems = wide_sdsa_scores_elems;
        s.sdsa_topk_scratch = loan_base + off_sdsa_topk_scratch as u64;
        s.sdsa_k_panels = off_sdsa_k_panels.map_or(0, |o| loan_base + o as u64);
        s.sdsa_k_panels_cap_keys = wide_k_panels_cap_keys;
        s.sdsa_q_panels = off_sdsa_q_panels.map_or(0, |o| loan_base + o as u64);
        s.sdsa_running_cand = off_sdsa_running_cand.map_or(0, |o| loan_base + o as u64);
        s.sdsa_running_min = off_sdsa_running_min.map_or(0, |o| loan_base + o as u64);
        s.sdsa_running_cnt = off_sdsa_running_cnt.map_or(0, |o| loan_base + o as u64);
        s.moe_router_logits = loan_base + off_moe_router_logits as u64;
        s.moe_expert_ids = loan_base + off_moe_expert_ids as u64;
        s.moe_expert_weights = loan_base + off_moe_expert_weights as u64;
        s.moe_lat = loan_base + off_moe_lat as u64;
        s.moe_exp_h = loan_base + off_moe_exp_h as u64;
        s.moe_gpu_out = off_moe_gpu_out.map_or(self.scratch.moe_gpu_out, |o| loan_base + o as u64);
        s.moe_lat_sum = loan_base + off_moe_lat_sum as u64;
        s.moe_lat_normed = loan_base + off_moe_lat_normed as u64;
        s.shexp_h = loan_base + off_shexp_h as u64;
        s.ffn_h = loan_base + off_ffn_h as u64;
        s.bf16_x_tmp = loan_base + off_bf16_x_tmp as u64;
        s.mxfp8_scratch = loan_base + off_mxfp8_scratch as u64;
        s.mxfp8_scratch_bytes = mxfp8_scratch_bytes;
        (s, total_bytes)
    }

    pub fn set_defer_wide_prefill_refill(&mut self, defer: bool) {
        self.defer_wide_prefill_refill = defer;
    }

    pub fn finish_deferred_prefill_refill(&mut self) -> Result<(), ModelError> {
        self.defer_wide_prefill_refill = false;
        if !self.prefill_loan_needs_refill {
            return Ok(());
        }
        self.prefill_loan_needs_refill = false;
        if self.all_on_card
            || !self.allow_dynamic_lending
            || self.is_demoted.load(std::sync::atomic::Ordering::Acquire)
        {
            return Ok(());
        }
        self.rt.bind_current_thread()?;
        let added = self.maybe_lend_free_sbs_to_experts()?;
        let refilled = self.refill_empty_expert_slots(usize::MAX)?;
        if added > 0 && refilled == 0 {
            self.refresh_all_on_card();
            self.refresh_expert_slot_profile();
            self.upload_vram_table_async(self.rt.compute_stream)?;
            self.mtp_tab_dirty = true;
        }
        Ok(())
    }

    pub(super) fn acquire_wide_prefill_loan(
        &mut self,
        seq_slot: usize,
        total_tokens: usize,
        populate_mtp: bool,
        allow_shrink: bool,
    ) -> Result<Option<WidePrefillLoan>, ModelError> {
        if self.m5_config.hidden_size < 1024 {
            return Ok(None);
        }
        let need_wide_scratch = total_tokens > self.scratch.chunk_cap;
        let want_medium_staging =
            !need_wide_scratch && !self.all_on_card && self.n_moe > 0 && total_tokens >= 64;
        if !need_wide_scratch && !want_medium_staging {
            return Ok(None);
        }
        let start_pos = self.seq_states[seq_slot].pos;
        self.ensure_seq_pages(seq_slot, start_pos + total_tokens)?;
        if populate_mtp && self.mtp_weights.is_some() {
            let mtp_start = self.seq_states[seq_slot].mtp_pos;
            self.ensure_mtp_pages(seq_slot, mtp_start + total_tokens)?;
        }

        let sbs_per_slab = (self.vram_vmm.slab_bytes() / self.arena.superblock_bytes).max(1);
        let mut mapped_hi = self.arena.expert_hi;
        while mapped_hi < self.arena.kv_lo && self.vram_vmm.is_slab_mapped(mapped_hi / sbs_per_slab)
        {
            mapped_hi += 1;
        }
        let mapped_free_sbs = mapped_hi.saturating_sub(self.arena.expert_hi);

        let can_shrink = allow_shrink && !self.all_on_card && self.allow_dynamic_lending;
        let slots_per_sb = (SUPERBLOCK_BYTES / self.expert_blob_bytes.max(1)).max(1);

        if want_medium_staging {
            let base_slots = self.staging_slots.len();
            let desired_bank = (total_tokens / 4).clamp(48, 96).min(self.expert_count);
            let desired_extra_slots = (2 * desired_bank).saturating_sub(base_slots);
            let needed_sbs = desired_extra_slots.div_ceil(slots_per_sb);
            let free_sbs = mapped_free_sbs;
            let loan_sbs = needed_sbs.min(free_sbs);
            if loan_sbs == 0 {
                return Ok(None);
            }
            let loan_start_hi = self.arena.expert_hi;
            let mut wide_slots = self.staging_slots.clone();
            wide_slots.reserve(loan_sbs * slots_per_sb);
            for _ in 0..loan_sbs {
                let (_, ptr) = self.arena.alloc_expert_block()?;
                for s in 0..slots_per_sb {
                    wide_slots.push(ptr + (s * self.expert_blob_bytes) as u64);
                }
            }
            let even_len = (wide_slots.len() / 2) * 2;
            wide_slots.truncate(even_len);
            if wide_slots.len() <= self.staging_slots.len() {
                self.arena.expert_hi = loan_start_hi;
                return Ok(None);
            }
            let saved_staging_slots = std::mem::replace(&mut self.staging_slots, wide_slots);
            return Ok(Some(WidePrefillLoan {
                saved_scratch: None,
                saved_staging_slots,
                loan_start_hi,
                shrunk_experts: false,
                full_layer_staging: false,
            }));
        }

        self.poll_and_sync_promotions(true)?;
        let _ = self.expert_cache.drain_pending_promotions();
        self.rt.blocking_sync_compute()?;

        let avail_sbs = mapped_free_sbs + if can_shrink { self.arena.expert_hi } else { 0 };

        let mut chosen: Option<(usize, usize, usize, bool)> = None;
        let mut w = total_tokens.min(self.max_prompt_chunk);
        while w > self.scratch.chunk_cap {
            let (_, scratch_bytes) = self.build_wide_scratch(0, w);
            let scratch_sbs = scratch_bytes.div_ceil(SUPERBLOCK_BYTES);
            if !self.all_on_card && self.n_moe > 0 && w >= 2048 {
                let cur_max_cold = (0..self.n_moe)
                    .map(|l| {
                        (0..self.expert_count)
                            .filter(|&eid| self.expert_cache.vram_slot_ptr(l, eid) == 0)
                            .count()
                    })
                    .max()
                    .unwrap_or(0);
                let mut b_slots = cur_max_cold.max(16);
                for _ in 0..4 {
                    let stg_sbs = (2 * b_slots * self.expert_blob_bytes).div_ceil(SUPERBLOCK_BYTES);
                    let tot_sbs = scratch_sbs + stg_sbs;
                    let shrink = tot_sbs.saturating_sub(mapped_free_sbs);
                    let rem_hi = self.arena.expert_hi.saturating_sub(shrink);
                    let rem_slots = rem_hi * slots_per_sb;
                    let alloc_after = caldera_kv::allocate_weighted_slots(
                        rem_slots,
                        self.expert_count,
                        &self.expert_slot_weights,
                    );
                    let min_res = alloc_after
                        .iter()
                        .take(self.n_moe)
                        .copied()
                        .min()
                        .unwrap_or(0);
                    let est_cold = self
                        .expert_count
                        .saturating_sub(min_res)
                        .max(cur_max_cold)
                        .saturating_add(8)
                        .min(self.expert_count);
                    b_slots = est_cold.max(16);
                }
                let stg_sbs = (2 * b_slots * self.expert_blob_bytes).div_ceil(SUPERBLOCK_BYTES);
                let tot_sbs = scratch_sbs + stg_sbs;
                if tot_sbs <= avail_sbs {
                    chosen = Some((w, b_slots, tot_sbs, true));
                    break;
                }
            }
            if scratch_sbs <= avail_sbs {
                let extra_sbs = avail_sbs.saturating_sub(scratch_sbs);
                let extra_b_slots = if !self.all_on_card && self.n_moe > 0 && extra_sbs >= 7 {
                    let tight_vram = avail_sbs < 160;
                    let cap_b = if tight_vram || w < 1024 { 64 } else { 96 };
                    let free_after_scratch = mapped_free_sbs.saturating_sub(scratch_sbs);
                    let usable_stg_sbs = if tight_vram && extra_sbs > 20 {
                        extra_sbs.saturating_sub(24).max(20).max(free_after_scratch)
                    } else {
                        extra_sbs
                    };
                    let max_b = ((usable_stg_sbs * SUPERBLOCK_BYTES)
                        / (2 * self.expert_blob_bytes.max(1)))
                    .min(self.expert_count)
                    .min(cap_b);
                    if max_b > (self.staging_slots.len() / 2) {
                        max_b
                    } else {
                        0
                    }
                } else {
                    0
                };
                let stg_sbs = if extra_b_slots > 0 {
                    (2 * extra_b_slots * self.expert_blob_bytes).div_ceil(SUPERBLOCK_BYTES)
                } else {
                    0
                };
                chosen = Some((w, extra_b_slots, scratch_sbs + stg_sbs, false));
                break;
            }
            w /= 2;
        }

        let Some((chosen_w, chosen_bank_slots, loan_sbs, want_full_layer)) = chosen else {
            return Ok(None);
        };

        let shrink_n = loan_sbs.saturating_sub(mapped_free_sbs);
        let shrunk_experts = if shrink_n > 0 {
            self.migrate_and_shrink_expert_sbs(shrink_n)? > 0
        } else {
            false
        };
        if shrunk_experts {
            self.prefill_loan_needs_refill = true;
        }
        let mapped_free_after = mapped_hi.saturating_sub(self.arena.expert_hi);
        if mapped_free_after < loan_sbs {
            if shrunk_experts {
                self.prefill_loan_needs_refill = false;
                let _ = self.maybe_lend_free_sbs_to_experts()?;
                let _ = self.refill_empty_expert_slots(usize::MAX)?;
                self.rt.blocking_sync_compute()?;
            }
            return Ok(None);
        }

        let loan_start_hi = self.arena.expert_hi;
        let mut loan_base = 0u64;
        for i in 0..loan_sbs {
            let (_, ptr) = self.arena.alloc_expert_block()?;
            if i == 0 {
                loan_base = ptr;
            }
        }
        let (wide_scratch, scratch_bytes) = self.build_wide_scratch(loan_base, chosen_w);
        let staging_base =
            loan_base + (scratch_bytes.div_ceil(SUPERBLOCK_BYTES) * SUPERBLOCK_BYTES) as u64;
        let saved_scratch = self.scratch;
        self.scratch = wide_scratch;

        let saved_staging_slots = if chosen_bank_slots > 0 {
            let wide_slots: Vec<CuDevicePtr> = (0..(2 * chosen_bank_slots))
                .map(|i| staging_base + (i * self.expert_blob_bytes) as u64)
                .collect();
            std::mem::replace(&mut self.staging_slots, wide_slots)
        } else {
            Vec::new()
        };

        let actual_max_cold = (0..self.n_moe)
            .map(|l| {
                (0..self.expert_count)
                    .filter(|&eid| self.expert_cache.vram_slot_ptr(l, eid) == 0)
                    .count()
            })
            .max()
            .unwrap_or(0);
        let full_layer_staging =
            want_full_layer && chosen_bank_slots > 0 && chosen_bank_slots >= actual_max_cold;

        Ok(Some(WidePrefillLoan {
            saved_scratch: Some(saved_scratch),
            saved_staging_slots,
            loan_start_hi,
            shrunk_experts,
            full_layer_staging,
        }))
    }

    pub(super) fn release_wide_prefill_loan(
        &mut self,
        loan: WidePrefillLoan,
    ) -> Result<(), ModelError> {
        if let Some(saved_scratch) = loan.saved_scratch
            && !self.verify_logits_exact
        {
            let h = self.m5_config.hidden_size;
            self.rt.copy_dtod_async(
                saved_scratch.x_attn,
                self.scratch.x_attn,
                h * 4,
                self.rt.compute_stream,
            )?;
        }
        self.drain_prefill_banks()?;
        self.rt.blocking_sync_compute()?;
        if let Some(saved_scratch) = loan.saved_scratch {
            self.scratch = saved_scratch;
        }
        if !loan.saved_staging_slots.is_empty() {
            self.staging_slots = loan.saved_staging_slots;
        }
        self.arena.expert_hi = loan.loan_start_hi;
        if (loan.shrunk_experts || self.prefill_loan_needs_refill)
            && !self.defer_wide_prefill_refill
        {
            self.prefill_loan_needs_refill = false;
            let _ = self.maybe_lend_free_sbs_to_experts()?;
            let refilled = self.refill_empty_expert_slots(usize::MAX)?;
            if refilled == 0 {
                self.refresh_all_on_card();
                self.refresh_expert_slot_profile();
                self.upload_vram_table_async(self.rt.compute_stream)?;
                self.mtp_tab_dirty = true;
            }
        }
        Ok(())
    }

    pub(super) fn issue_full_layer_cold_bank(
        &mut self,
        bank_idx: usize,
        moe_idx: usize,
        cold_eids: &[usize],
    ) -> Result<(), ModelError> {
        let t_h2d = Instant::now();
        let bank_cap = (self.staging_slots.len() / 2).max(1);
        if self.prefill_bank_comp_in_use[bank_idx] {
            self.prefill_bank_comp_ev[bank_idx].stream_wait(self.rt.copy_stream)?;
        }

        let tab_bytes = self.expert_count * 8;
        let tab_slot = moe_idx.min(self._n_expert_layers.saturating_sub(1));
        let tab_u64_off = tab_slot * self.expert_count;
        {
            let tab_u64 = &mut self.prefill_tab_host[bank_idx].as_mut_slice::<u64>()
                [tab_u64_off..tab_u64_off + self.expert_count];
            if let Some(hot_row) = self.expert_cache.layer_vram_table(moe_idx) {
                let copy_len = hot_row.len().min(self.expert_count);
                tab_u64[..copy_len].copy_from_slice(&hot_row[..copy_len]);
                if copy_len < self.expert_count {
                    tab_u64[copy_len..].fill(0);
                }
            } else {
                tab_u64.fill(0);
            }
        }

        let stage_res: Result<(), ModelError> = (|| {
            let mut batch_dsts: Vec<CuDevicePtr> = Vec::with_capacity(cold_eids.len());
            let mut batch_srcs: Vec<*const c_void> = Vec::with_capacity(cold_eids.len());
            let mut batch_sizes: Vec<usize> = Vec::with_capacity(cold_eids.len());
            let mut disk_missing: Vec<(CuDevicePtr, usize)> = Vec::new();
            for (slot_i, &eid) in cold_eids.iter().enumerate() {
                let dst = self.staging_slots[bank_idx * bank_cap + slot_i];
                self.prefill_tab_host[bank_idx].as_mut_slice::<u64>()[tab_u64_off + eid] = dst;
                let coord = self.expert_store.locate(moe_idx, eid)?;
                if let Ok(lease) = self.expert_store.pin_chunk_lease(coord.chunk_idx) {
                    let end = coord
                        .offset_in_chunk
                        .checked_add(self.expert_blob_bytes)
                        .ok_or_else(|| {
                            ModelError::InvalidConfig("expert slice offset overflow".into())
                        })?;
                    let chunk_slice = lease.as_slice();
                    if end > chunk_slice.len() {
                        drop(lease);
                        return Err(ModelError::Cuda(CudaError::OutOfArena));
                    }
                    let exp_slice = &chunk_slice[coord.offset_in_chunk..end];
                    batch_dsts.push(dst);
                    batch_srcs.push(exp_slice.as_ptr() as *const c_void);
                    batch_sizes.push(self.expert_blob_bytes);
                    self.prefill_bank_leases[bank_idx].push(lease);
                } else {
                    disk_missing.push((dst, eid));
                }
                self.phase_profile.prefill_cold_experts_staged += 1;
            }
            if !batch_dsts.is_empty() {
                self.rt.memcpy_htod_batch_async(
                    &batch_dsts,
                    &batch_srcs,
                    &batch_sizes,
                    self.rt.copy_stream,
                )?;
            }
            if !disk_missing.is_empty() {
                let slot_stride = align_up(self.expert_blob_bytes.max(1), 4096);
                let mut disk_stage = HostMmapBuffer::alloc(disk_missing.len() * slot_stride, 0)
                    .map_err(CudaError::from)?;
                {
                    let stage_bytes =
                        &mut disk_stage.as_mut_slice()[..disk_missing.len() * slot_stride];
                    let mut reqs: Vec<(usize, &mut [u8])> = disk_missing
                        .iter()
                        .zip(stage_bytes.chunks_exact_mut(slot_stride))
                        .map(|(&(_, eid), slice)| (eid, &mut slice[..self.expert_blob_bytes]))
                        .collect();
                    let _ = self.disk_fallback.read_experts_batch(moe_idx, &mut reqs)?;
                }
                if let Some(cnt) = self.prefill_layer_disk_misses.get_mut(moe_idx) {
                    *cnt += disk_missing.len() as u64;
                }
                let stage_ro = disk_stage.as_slice();
                for (i, &(dst, _)) in disk_missing.iter().enumerate() {
                    let off = i * slot_stride;
                    self.rt.copy_htod_slice_async(
                        dst,
                        &stage_ro[off..off + self.expert_blob_bytes],
                        self.rt.copy_stream,
                    )?;
                }
                self.rt.blocking_sync_copy()?;
                self.phase_profile.prefill_h2d_syncs += 1;
            }

            self.rt.copy_htod_pinned_async(
                self.scratch.prefill_exp_tab[bank_idx],
                &self.prefill_tab_host[bank_idx],
                tab_slot * tab_bytes,
                tab_bytes,
                self.rt.copy_stream,
            )?;
            self.prefill_bank_copy_ev[bank_idx].record(self.rt.copy_stream)?;
            Ok(())
        })();

        match stage_res {
            Ok(()) => {
                self.prefill_bank_in_use[bank_idx] = true;
                self.phase_profile.prefill_moe_h2d_ns += t_h2d.elapsed().as_nanos() as u64;
                Ok(())
            }
            Err(e) => {
                let _ = self.rt.blocking_sync_copy();
                self.prefill_bank_leases[bank_idx].clear();
                Err(e)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_moe_prefill_full_layer_staged(
        &mut self,
        stream: CuStream,
        moe_idx: usize,
        chunk_len: usize,
        dedup_subwindows: bool,
        enable_pdl: bool,
        layer_cold_lists: &[Vec<usize>],
        layer_eids_out: &mut Vec<usize>,
    ) -> Result<bool, ModelError> {
        let top_k = self.m5_config.expert_used_count;
        let num_tasks = chunk_len * top_k;
        let exp_ff = self.m5_config.expert_feed_forward_length;
        let exp_lat = self.m5_config.expert_latent_length;
        let clamp = self.m5_config.activation_clamp as f32;
        let bank_idx = moe_idx & 1;

        let can_w4a8 = (self.rt.caps().mxfp_block_tc || self.rt.caps().tc_sm80)
            && exp_lat.is_multiple_of(128)
            && exp_ff.is_multiple_of(128)
            && self.expert_count <= 512
            && mxfp8_planes_bytes(chunk_len as u32, exp_lat as u32)
                <= self.scratch.mxfp8_scratch_bytes;
        if can_w4a8 {
            let t_hot = Instant::now();
            self.aux.moe_sort_512(
                stream,
                self.scratch.moe_expert_ids,
                self.scratch.prefill_group_offs[0],
                self.scratch.prefill_sorted_tids[0],
                num_tasks as u32,
                self.expert_count as u32,
                enable_pdl,
            )?;
            let bt = mxfp4_w4a8_block_tokens(num_tasks as u32, self.expert_count as u32);
            self.kernels.mxfp4_w4a8_plan_blocks(
                stream,
                MxFp4W4A8PlanBlocksParams {
                    group_offsets: self.scratch.prefill_group_offs[0],
                    blk_off: self.scratch.prefill_w4a8_blk_off,
                    num_groups: self.expert_count as u32,
                    block_tokens: bt,
                    enable_pdl,
                },
            )?;
            let lat_sc_off = mxfp8_planes_scale_offset(chunk_len as u32, exp_lat as u32);
            let a_codes = self.scratch.mxfp8_scratch;
            let a_scales = self.scratch.mxfp8_scratch + lat_sc_off as u64;
            self.kernels.mxfp8_quantize_planes(
                stream,
                MxFp8QuantizePlanesParams {
                    x: self.scratch.moe_lat,
                    row_ids: 0,
                    x_dtype: DType::F32,
                    out_codes: a_codes,
                    out_scales: a_scales,
                    rows: chunk_len as u32,
                    cols: exp_lat as u32,
                    enable_pdl,
                },
            )?;
            self.prefill_bank_copy_ev[bank_idx].stream_wait(stream)?;
            let mid_sc_off = mxfp8_planes_scale_offset(num_tasks as u32, exp_ff as u32);
            let mid_codes = self.scratch.moe_exp_h;
            let mid_scales = self.scratch.moe_exp_h + mid_sc_off as u64;
            self.kernels.mxfp4_moe_w4a8_gemm(
                stream,
                MxFp4MoeW4A8Params {
                    a_codes,
                    a_scales,
                    expert_table: self.scratch.prefill_exp_tab[bank_idx],
                    blob_offset_bytes: 0,
                    group_expert_ids: 0,
                    group_offsets: self.scratch.prefill_group_offs[0],
                    blk_off: self.scratch.prefill_w4a8_blk_off,
                    sorted_task_ids: self.scratch.prefill_sorted_tids[0],
                    task_token_ids: self.scratch.prefill_tok_ids,
                    scatter_tok_ids: 0,
                    task_weights: 0,
                    dst: 0,
                    relu2_codes: mid_codes,
                    relu2_scales: mid_scales,
                    ld_dst: 0,
                    relu2_clamp: clamp,
                    total_tasks: num_tasks as u32,
                    num_groups: self.expert_count as u32,
                    num_experts: self.expert_count as u32,
                    n: exp_ff as u32,
                    k: exp_lat as u32,
                    block_tokens: bt,
                    in_sorted_order: false,
                    out_in_sorted_order: true,
                    out_dtype: DType::F32,
                    colmajor_w4: false,
                    zero_missing: true,
                    enable_pdl,
                },
            )?;
            self.rt
                .memset_async(self.scratch.moe_lat_sum, 0, chunk_len * exp_lat * 4, stream)?;
            self.kernels.mxfp4_moe_w4a8_gemm(
                stream,
                MxFp4MoeW4A8Params {
                    a_codes: mid_codes,
                    a_scales: mid_scales,
                    expert_table: self.scratch.prefill_exp_tab[bank_idx],
                    blob_offset_bytes: self.expert_up_bytes as u64,
                    group_expert_ids: 0,
                    group_offsets: self.scratch.prefill_group_offs[0],
                    blk_off: self.scratch.prefill_w4a8_blk_off,
                    sorted_task_ids: self.scratch.prefill_sorted_tids[0],
                    task_token_ids: 0,
                    scatter_tok_ids: self.scratch.prefill_tok_ids,
                    task_weights: self.scratch.moe_expert_weights,
                    dst: self.scratch.moe_lat_sum,
                    relu2_codes: 0,
                    relu2_scales: 0,
                    ld_dst: exp_lat as u64,
                    relu2_clamp: 0.0,
                    total_tasks: num_tasks as u32,
                    num_groups: self.expert_count as u32,
                    num_experts: self.expert_count as u32,
                    n: exp_lat as u32,
                    k: exp_ff as u32,
                    block_tokens: bt,
                    in_sorted_order: true,
                    out_in_sorted_order: false,
                    out_dtype: DType::F32,
                    colmajor_w4: self.down_colmajor,
                    zero_missing: true,
                    enable_pdl,
                },
            )?;
            self.prefill_bank_comp_ev[bank_idx].record(stream)?;
            self.prefill_bank_comp_in_use[bank_idx] = true;
            if self.profile_gpu_phases {
                self.rt.blocking_sync_compute()?;
            }
            self.phase_profile.prefill_moe_hot_gemm_ns += t_hot.elapsed().as_nanos() as u64;
            if moe_idx + 2 < layer_cold_lists.len() {
                self.issue_full_layer_cold_bank(
                    bank_idx,
                    moe_idx + 2,
                    &layer_cold_lists[moe_idx + 2],
                )?;
            }
            return Ok(true);
        }

        let exp_tab = self.step_params.expert_tables + (moe_idx * self.expert_count * 8) as u64;
        let t_ms = Instant::now();
        self.meta_ev.synchronize()?;
        self.phase_profile.prefill_meta_sync_ns += t_ms.elapsed().as_nanos() as u64;

        let mut eid_to_group = vec![u32::MAX; self.expert_count];
        let mut hot_groups: Vec<(usize, Vec<u32>)> = Vec::new();
        let mut cold_groups: Vec<(usize, Vec<u32>)> = Vec::new();

        {
            let eids_slice = &self.prefill_eids_host.as_u32_slice()[..num_tasks];
            self.record_prefill_layer_eids(eids_slice, chunk_len, dedup_subwindows, layer_eids_out);

            for (t_idx, &eid_u32) in eids_slice.iter().enumerate() {
                let eid = eid_u32 as usize;
                if eid >= self.expert_count {
                    continue;
                }
                let tag = eid_to_group[eid];
                if tag == u32::MAX {
                    if self.expert_cache.vram_slot_ptr(moe_idx, eid) != 0 {
                        let gi = hot_groups.len() as u32;
                        eid_to_group[eid] = gi;
                        hot_groups.push((eid, vec![t_idx as u32]));
                    } else {
                        let gi = cold_groups.len() as u32;
                        eid_to_group[eid] = 0x8000_0000 | gi;
                        cold_groups.push((eid, vec![t_idx as u32]));
                    }
                } else if (tag & 0x8000_0000) == 0 {
                    hot_groups[tag as usize].1.push(t_idx as u32);
                } else {
                    cold_groups[(tag & 0x7fff_ffff) as usize]
                        .1
                        .push(t_idx as u32);
                }
            }
        }

        let q_lat_bytes = align_up(chunk_len * (exp_lat / 32) * MXFP4_QUANT3_BLOCK_BYTES, 256);
        let q_exp_bytes = num_tasks * (exp_ff / 32) * MXFP4_QUANT3_BLOCK_BYTES;
        let qx_pair = if self.rt.caps().mxfp_block_tc
            && exp_lat.is_multiple_of(32)
            && exp_ff.is_multiple_of(32)
            && q_lat_bytes + q_exp_bytes <= self.scratch.mxfp8_scratch_bytes
            && (!hot_groups.is_empty() || !cold_groups.is_empty())
        {
            let qx_lat = self.scratch.mxfp8_scratch;
            let qx_exp_h = self.scratch.mxfp8_scratch + q_lat_bytes as u64;
            self.kernels.mxfp4_quantize_x_3term(
                stream,
                MxFp4QuantizeXParams {
                    x: self.scratch.moe_lat,
                    out_q: qx_lat,
                    rows: chunk_len as u32,
                    k: exp_lat as u32,
                    enable_pdl,
                },
            )?;
            Some((qx_lat, qx_exp_h))
        } else {
            None
        };

        if !hot_groups.is_empty() {
            let t_hot = Instant::now();
            if self.prefill_hot_meta_in_use {
                self.prefill_hot_meta_ev.synchronize()?;
                self.prefill_hot_meta_in_use = false;
            }
            let (ng, max_glen, sub_tasks) =
                self.pack_and_upload_prefill_meta(0, &hot_groups, stream)?;
            self.prefill_hot_meta_ev.record(stream)?;
            self.prefill_hot_meta_in_use = true;
            self.launch_prefill_moe_grouped(
                stream, exp_tab, 0, ng, max_glen, sub_tasks, num_tasks, qx_pair, None, false, true,
                enable_pdl,
            )?;
            if self.profile_gpu_phases {
                self.rt.blocking_sync_compute()?;
            }
            self.phase_profile.prefill_moe_hot_gemm_ns += t_hot.elapsed().as_nanos() as u64;
        }

        if !cold_groups.is_empty() {
            let t_cold = Instant::now();
            if self.prefill_bank_comp_in_use[bank_idx] {
                self.prefill_bank_comp_ev[bank_idx].synchronize()?;
                self.prefill_bank_comp_in_use[bank_idx] = false;
            }
            let (ng, max_glen, sub_tasks) =
                self.pack_and_upload_prefill_meta(1 + bank_idx, &cold_groups, stream)?;
            self.prefill_bank_copy_ev[bank_idx].stream_wait(stream)?;
            self.launch_prefill_moe_grouped(
                stream,
                self.scratch.prefill_exp_tab[bank_idx],
                1 + bank_idx,
                ng,
                max_glen,
                sub_tasks,
                num_tasks,
                qx_pair,
                None,
                false,
                false,
                enable_pdl,
            )?;
            if self.profile_gpu_phases {
                self.rt.blocking_sync_compute()?;
            }
            self.phase_profile.prefill_moe_cold_gemm_ns += t_cold.elapsed().as_nanos() as u64;
        }

        self.prefill_bank_comp_ev[bank_idx].record(stream)?;
        self.prefill_bank_comp_in_use[bank_idx] = true;

        if moe_idx + 2 < layer_cold_lists.len() {
            self.issue_full_layer_cold_bank(bank_idx, moe_idx + 2, &layer_cold_lists[moe_idx + 2])?;
        }
        Ok(false)
    }

    pub(super) fn run_seq_tokens(
        &mut self,
        seq_slot: usize,
        tokens: &[u32],
        return_all_tokens: bool,
        greedy_only: bool,
        populate_mtp: bool,
        tap: &mut EagerDebugTap,
    ) -> Result<ForwardOutputs, ModelError> {
        self.run_seq_tokens_with_vision(
            seq_slot,
            tokens,
            return_all_tokens,
            greedy_only,
            populate_mtp,
            tap,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_seq_tokens_with_vision(
        &mut self,
        seq_slot: usize,
        tokens: &[u32],
        return_all_tokens: bool,
        greedy_only: bool,
        populate_mtp: bool,
        tap: &mut EagerDebugTap,
        vision_splice: Option<VisionSplicePlan<'_>>,
    ) -> Result<ForwardOutputs, ModelError> {
        self.ensure_not_demoted()?;
        if tokens.is_empty() {
            return Err(ModelError::InvalidConfig(
                "prefill_seq requires at least 1 token".into(),
            ));
        }
        if seq_slot >= MAX_BATCH {
            return Err(ModelError::InvalidConfig(format!(
                "seq_slot {seq_slot} >= {MAX_BATCH}"
            )));
        }
        self.verify_gdp_replay_lens = [0; MAX_BATCH];
        self.verify_logits_rows = 0;
        let start_pos = self.seq_states[seq_slot].pos;
        let end_pos = start_pos + tokens.len();
        let page_toks = self.kv_layout.tokens_per_page;
        let last_boundary = (end_pos / page_toks) * page_toks;
        let crosses_boundary = last_boundary > start_pos && last_boundary < end_pos;
        if crosses_boundary && (tokens.len() <= MAX_VERIFY_REPLAY || tap.is_enabled()) {
            let split_idx = last_boundary - start_pos;
            let pairs1: Vec<(usize, usize)>;
            let pairs2: Vec<(usize, usize)>;
            let (vs1, vs2) = if let Some(vs) = vision_splice {
                pairs1 = vs
                    .pairs
                    .iter()
                    .copied()
                    .filter(|&(t, _)| t < split_idx)
                    .collect();
                pairs2 = vs
                    .pairs
                    .iter()
                    .copied()
                    .filter(|&(t, _)| t >= split_idx)
                    .map(|(t, sr)| (t - split_idx, sr))
                    .collect();
                (
                    Some(VisionSplicePlan {
                        out_dev_ptr: vs.out_dev_ptr,
                        done_ev: vs.done_ev,
                        pairs: &pairs1,
                    }),
                    Some(VisionSplicePlan {
                        out_dev_ptr: vs.out_dev_ptr,
                        done_ev: vs.done_ev,
                        pairs: &pairs2,
                    }),
                )
            } else {
                (None, None)
            };
            let mut deferred_experts: Vec<Vec<usize>> =
                (0..self.n_moe).map(|_| Vec::new()).collect();
            let (mut first_outs, mut first_greedy) = if return_all_tokens {
                self.run_seq_tokens_inner(
                    seq_slot,
                    &tokens[..split_idx],
                    true,
                    greedy_only,
                    false,
                    false,
                    tap,
                    Some(&mut deferred_experts),
                    None,
                    None,
                    vs1,
                )?
            } else {
                let mut no_tap = EagerDebugTap::disabled();
                let _ = self.run_seq_tokens_inner(
                    seq_slot,
                    &tokens[..split_idx],
                    false,
                    true,
                    false,
                    populate_mtp,
                    &mut no_tap,
                    Some(&mut deferred_experts),
                    None,
                    None,
                    vs1,
                )?;
                (Vec::new(), Vec::new())
            };
            let deferred_in = if split_idx > self.scratch.chunk_cap && self.n_moe > 0 {
                Some((split_idx, deferred_experts.as_slice()))
            } else {
                None
            };
            let (mut second_outs, mut second_greedy) = self.run_seq_tokens_inner(
                seq_slot,
                &tokens[split_idx..],
                return_all_tokens,
                greedy_only,
                false,
                populate_mtp,
                tap,
                None,
                deferred_in,
                None,
                vs2,
            )?;
            self.verify_gdp_replay_lens = [0; MAX_BATCH];
            self.verify_logits_rows = 0;
            if return_all_tokens {
                first_outs.append(&mut second_outs);
                first_greedy.append(&mut second_greedy);
                return Ok((first_outs, first_greedy));
            }
            return Ok((second_outs, second_greedy));
        }
        let inline_aligned_ckpt_pos = if crosses_boundary {
            Some(last_boundary)
        } else {
            None
        };
        let allow_gdp_replay =
            return_all_tokens && tokens.len() <= MAX_VERIFY_REPLAY && !tap.is_enabled();
        self.run_seq_tokens_inner(
            seq_slot,
            tokens,
            return_all_tokens,
            greedy_only,
            allow_gdp_replay,
            populate_mtp,
            tap,
            None,
            None,
            inline_aligned_ckpt_pos,
            vision_splice,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_seq_tokens_inner(
        &mut self,
        seq_slot: usize,
        tokens: &[u32],
        return_all_tokens: bool,
        greedy_only: bool,
        allow_gdp_replay: bool,
        populate_mtp: bool,
        tap: &mut EagerDebugTap,
        mut defer_promo_out: Option<&mut Vec<Vec<usize>>>,
        deferred_promo_in: Option<(usize, &[Vec<usize>])>,
        inline_aligned_ckpt_pos: Option<usize>,
        vision_splice: Option<VisionSplicePlan<'_>>,
    ) -> Result<ForwardOutputs, ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::InvalidConfig(
                "prefill_seq requires at least 1 token".into(),
            ));
        }
        if seq_slot >= MAX_BATCH {
            return Err(ModelError::InvalidConfig(format!(
                "seq_slot {seq_slot} >= {MAX_BATCH}"
            )));
        }
        if tokens.len() == 1
            && !tap.is_enabled()
            && !allow_gdp_replay
            && deferred_promo_in.is_none()
            && vision_splice.is_none()
            && !(populate_mtp && self.mtp_weights.is_some() && self.seq_states[seq_slot].pos > 0)
        {
            let out = self.decode_verify_batch_inner(
                &[(seq_slot, &tokens[..1])],
                tap,
                if greedy_only {
                    super::decode::FullLogitsMode::None
                } else {
                    super::decode::FullLogitsMode::Owned
                },
                false,
                None,
            )?;
            if !self.defer_wide_prefill_refill && self.prefill_loan_needs_refill {
                self.finish_deferred_prefill_refill()?;
            }
            return Ok(out);
        }
        if tap.is_enabled() {
            tap.clear();
        }
        self.rt.bind_current_thread()?;
        self.verify_logits_rows = 0;
        self.poll_and_sync_promotions(false)?;
        self.flush_pending_verify_routing()?;
        self.draft_vocab.observe_tokens(tokens);
        self.phase_profile.prefill_calls += 1;
        self.phase_profile.prefill_tokens += tokens.len() as u64;
        let prefill_bell_before = self
            .bell
            .as_ref()
            .map(|b| b.layer_stats())
            .unwrap_or_default();
        let sync_phases = self.profile_gpu_phases;

        let stream = self.rt.compute_stream;
        let enable_pdl = self.rt.caps().pdl;
        let h = self.m5_config.hidden_size;
        let s_cnt = self.m5_config.residual_stream_count;
        let top_k = self.m5_config.expert_used_count;
        let max_forget = self.m5_config.residual_max_forget as f32;
        let eps = self.m5_config.rms_eps as f32;
        let ff = self.m5_config.feed_forward_length;
        let clamp = self.m5_config.activation_clamp as f32;
        let stride = self.step_params.block_table_stride;

        let total_tokens = tokens.len();
        let vocab = self.m5_config.vocab_size;
        let wide_loan = self.acquire_wide_prefill_loan(
            seq_slot,
            total_tokens,
            populate_mtp,
            vision_splice.is_none(),
        )?;
        let has_wide_loan = wide_loan.is_some();
        let mut full_layer_staging = wide_loan.as_ref().is_some_and(|l| l.full_layer_staging);
        let shrunk_for_loan = wide_loan.as_ref().is_some_and(|l| l.shrunk_experts);
        let bank_cap = self.staging_slots.len() / 2;
        let mut layer_cold_lists: Vec<Vec<usize>> = if full_layer_staging {
            (0..self.n_moe)
                .map(|l| {
                    (0..self.expert_count)
                        .filter(|&eid| self.expert_cache.vram_slot_ptr(l, eid) == 0)
                        .collect()
                })
                .collect()
        } else {
            Vec::new()
        };
        if full_layer_staging && layer_cold_lists.iter().any(|c| c.len() > bank_cap) {
            full_layer_staging = false;
            layer_cold_lists.clear();
        }

        let mut captured_layers = Vec::new();
        let mut all_outputs = if !greedy_only {
            Vec::with_capacity(if return_all_tokens { total_tokens } else { 1 })
        } else {
            Vec::new()
        };
        let mut all_greedy = if greedy_only {
            Vec::with_capacity(if return_all_tokens { total_tokens } else { 1 })
        } else {
            Vec::new()
        };
        let mut offset = 0usize;
        let record_gdp_replay = allow_gdp_replay
            && total_tokens <= MAX_VERIFY_REPLAY
            && total_tokens <= MAX_PROMPT_CHUNK;
        let mut chunk_layer_experts: Vec<Vec<usize>> =
            (0..self.n_moe).map(|_| Vec::new()).collect();
        let full_layer_w4a8 = full_layer_staging
            && (self.rt.caps().mxfp_block_tc || self.rt.caps().tc_sm80)
            && self.m5_config.expert_latent_length.is_multiple_of(128)
            && self
                .m5_config
                .expert_feed_forward_length
                .is_multiple_of(128)
            && self.expert_count <= 512;
        let can_host_bell = !full_layer_staging
            && !self.all_on_card
            && self.bell.is_some()
            && self.rt.can_stream_mem_ops();
        let mut used_host_bell = false;
        let mut last_chunk_len = 0usize;

        let t_prefill_wall = Instant::now();
        let mut last_prefill_log = t_prefill_wall;
        let body_res: Result<(), ModelError> = (|| {
            while offset < total_tokens {
                self.phase_profile.prefill_chunks += 1;
                let t_embd = Instant::now();
                let max_chunk = self.scratch.chunk_cap.max(1);
                let chunk_len = (total_tokens - offset).min(max_chunk);
                last_chunk_len = chunk_len;
                let dedup_subwindows = !return_all_tokens && chunk_len <= 16;
                let is_last_chunk = offset + chunk_len == total_tokens;
                let chunk = &tokens[offset..offset + chunk_len];
                let start_pos = self.seq_states[seq_slot].pos;
                let new_kv_len = start_pos + chunk_len;
                let inline_ckpt_for_chunk = inline_aligned_ckpt_pos.and_then(|target_pos| {
                    if target_pos > start_pos && target_pos < new_kv_len && self.ckpt_bytes > 0 {
                        Some((
                            target_pos - start_pos,
                            self.seq_states[seq_slot].s_state_buf,
                            self.verify_backup_s_state[seq_slot],
                        ))
                    } else {
                        None
                    }
                });
                if !has_wide_loan {
                    self.ensure_seq_pages(seq_slot, new_kv_len)?;
                }
                self.wait_host_pinned_idle()?;
                {
                    let gather_slice =
                        &mut self.embd_gather_host.as_bytes_mut()[..chunk_len * h * 2];
                    self.host_embd.gather_rows_into(chunk, gather_slice)?;
                }
                self.rt.copy_htod_pinned_async(
                    self.scratch.embd_bf16,
                    &self.embd_gather_host,
                    0,
                    chunk_len * h * 2,
                    stream,
                )?;
                self.aux.replicate_embd_to_streams(
                    stream,
                    self.scratch.embd_bf16,
                    self.scratch.streams,
                    chunk_len as u32,
                    h as u32,
                    enable_pdl,
                )?;
                if let Some(vs) = vision_splice {
                    let chunk_end = offset + chunk_len;
                    let lo = vs.pairs.partition_point(|&(t, _)| t < offset);
                    let hi = vs.pairs.partition_point(|&(t, _)| t < chunk_end);
                    let count = hi - lo;
                    if count > 0 {
                        let vst = self.vision.as_mut().ok_or_else(|| {
                            ModelError::InvalidConfig("missing vision encoder for splice".into())
                        })?;
                        if vst.splice_in_use {
                            vst.splice_ev.synchronize()?;
                            vst.splice_in_use = false;
                        }
                        {
                            let src_u32 = vst.splice_src_host.as_u32_mut();
                            let dst_u32 = vst.splice_dst_host.as_u32_mut();
                            for (i, &(tok_idx, src_row)) in vs.pairs[lo..hi].iter().enumerate() {
                                src_u32[i] = src_row as u32;
                                dst_u32[i] = (tok_idx - offset) as u32;
                            }
                        }
                        self.rt.stream_wait_event(stream, vs.done_ev)?;
                        vst.encoder.kernels().launch_splice_streams_f32(
                            stream,
                            vs.out_dev_ptr,
                            vst.splice_src_host.dev_ptr(),
                            vst.splice_dst_host.dev_ptr(),
                            self.scratch.streams,
                            count as u32,
                            h as u32,
                        )?;
                        vst.splice_ev.record(stream)?;
                        vst.splice_in_use = true;
                    }
                }

                {
                    let scalars = self.step_scalars_host.as_u32_mut();
                    for i in 0..chunk_len {
                        scalars[64 + i] = (start_pos + i) as u32;
                    }
                    scalars[16] = new_kv_len as u32;
                }
                self.rt.copy_htod_pinned_async(
                    self.step_params.prefill_positions,
                    &self.step_scalars_host,
                    64 * 4,
                    chunk_len * 4,
                    stream,
                )?;
                self.rt.copy_htod_pinned_async(
                    self.step_params.kv_lens,
                    &self.step_scalars_host,
                    16 * 4,
                    4,
                    stream,
                )?;

                let page_cnt = if self.n_sdsa > 0 {
                    self.seq_states[seq_slot].block_tables[0].len()
                } else {
                    0
                };
                let bt_key = (1usize, [seq_slot, 0], [page_cnt, 0]);
                if self.last_bt_state != Some(bt_key) {
                    for l in 0..self.n_sdsa {
                        let bt = &self.seq_states[seq_slot].block_tables[l];
                        if !bt.is_empty() {
                            let dst =
                                self.step_params.block_tables + (l * MAX_BATCH * stride * 4) as u64;
                            self.rt.copy_htod_async(dst, bt, stream)?;
                        }
                    }
                    self.last_bt_state = Some(bt_key);
                }

                let s_key = (1usize, [seq_slot, 0]);
                if self.n_gdp > 0 && self.last_s_ptrs_state != Some(s_key) {
                    let n_u64 = self.n_gdp * MAX_BATCH;
                    let layer_stride = self.s_state_layer_bytes + self.conv_state_layer_bytes;
                    let seq_s_base = self.seq_states[seq_slot].s_state_buf;
                    let s_layer_bytes = self.s_state_layer_bytes as u64;
                    {
                        let ptrs_u64 = &mut self.s_ptrs_host.as_mut_slice::<u64>()[..n_u64 * 2];
                        ptrs_u64.fill(0);
                        for g in 0..self.n_gdp {
                            let base = seq_s_base + (g * layer_stride) as u64;
                            ptrs_u64[g * MAX_BATCH] = base;
                            ptrs_u64[n_u64 + g * MAX_BATCH] = base + s_layer_bytes;
                        }
                    }
                    self.rt.copy_htod_pinned_async(
                        self.step_params.s_state_ptrs,
                        &self.s_ptrs_host,
                        0,
                        n_u64 * 8,
                        stream,
                    )?;
                    self.rt.copy_htod_pinned_async(
                        self.step_params.conv_state_ptrs,
                        &self.s_ptrs_host,
                        n_u64 * 8,
                        n_u64 * 8,
                        stream,
                    )?;
                    self.last_s_ptrs_state = Some(s_key);
                }
                self.host_pinned_ev.record(stream)?;
                self.host_pinned_in_use = true;
                if sync_phases {
                    self.rt.blocking_sync_compute()?;
                }
                self.phase_profile.prefill_embd_ns += t_embd.elapsed().as_nanos() as u64;
                if full_layer_staging && !layer_cold_lists.is_empty() {
                    self.issue_full_layer_cold_bank(0, 0, &layer_cold_lists[0])?;
                    if layer_cold_lists.len() > 1 {
                        self.issue_full_layer_cold_bank(1, 1, &layer_cold_lists[1])?;
                    }
                }

                let n_blocks = self.blocks.len();
                let defer_prefill = !tap.is_enabled();
                let abl_prefill_slot = if self.adapters.abl4_active {
                    self.adapters.abl4_slot
                } else {
                    0
                };
                let mut pend: (
                    CuDevicePtr,
                    CuDevicePtr,
                    CuDevicePtr,
                    CuDevicePtr,
                    CuDevicePtr,
                    u32,
                    u32,
                ) = (0, 0, 0, 0, 0, 0, 0);
                for b_idx in 0..n_blocks {
                    let block = self.blocks[b_idx];
                    let pfx_fused = self.emit_prefill_block_prefix_with_write(
                        stream,
                        &block,
                        chunk_len,
                        new_kv_len,
                        pend,
                        defer_prefill,
                        enable_pdl,
                    )?;
                    pend = (0, 0, 0, 0, 0, 0, 0);

                    let mut tap_rl: Option<Vec<f32>> = None;
                    let mut tap_tk: Option<Vec<u32>> = None;

                    match block {
                        BlockWeightPtrs::Gdp {
                            spec,
                            gdp_idx,
                            attn_write,
                            attn_retain,
                            gdp_in,
                            gdp_ab,
                            gdp_conv,
                            gdp_a_log,
                            gdp_dt_bias,
                            gdp_norm,
                            gdp_out,
                            moe,
                            ..
                        } => {
                            if let Some(m) = moe {
                                let t_r = Instant::now();
                                self.emit_moe_router_and_lat_down_opt(
                                    stream,
                                    spec.layer_idx,
                                    &m,
                                    chunk_len,
                                    true,
                                    pfx_fused.routed_bf16_prequant,
                                    enable_pdl,
                                )?;
                                if sync_phases {
                                    self.rt.blocking_sync_compute()?;
                                }
                                self.phase_profile.prefill_moe_router_ns +=
                                    t_r.elapsed().as_nanos() as u64;
                                if is_last_chunk && tap.is_enabled() {
                                    let mut rl = vec![0.0f32; self.expert_count];
                                    self.rt.copy_dtoh_sync(
                                        &mut rl,
                                        self.scratch.moe_router_logits
                                            + ((chunk_len - 1) * self.expert_count * 4) as u64,
                                    )?;
                                    let mut tk = vec![0u32; top_k];
                                    self.rt.copy_dtoh_sync(
                                        &mut tk,
                                        self.scratch.moe_expert_ids
                                            + ((chunk_len - 1) * top_k * 4) as u64,
                                    )?;
                                    tap_rl = Some(rl);
                                    tap_tk = Some(tk);
                                }
                                let num_tasks = chunk_len * top_k;
                                let exp_lat = self.m5_config.expert_latent_length;
                                let lat_preloaded = !full_layer_staging
                                    && can_host_bell
                                    && self.bell.is_some()
                                    && chunk_len * exp_lat * 4 <= self.prefill_lat_host.bytes();
                                if full_layer_w4a8 {
                                    let tail_len = chunk_len.min(256);
                                    let tail_start = chunk_len - tail_len;
                                    let rt = Arc::clone(&self.rt);
                                    rt.copy_dtoh_pinned_async(
                                        &mut self.prefill_tail_eids_host,
                                        m.moe_idx * 256 * top_k * 4,
                                        self.scratch.moe_expert_ids
                                            + (tail_start * top_k * 4) as u64,
                                        tail_len * top_k * 4,
                                        stream,
                                    )?;
                                } else {
                                    let rt = Arc::clone(&self.rt);
                                    rt.copy_dtoh_pinned_async(
                                        &mut self.prefill_eids_host,
                                        0,
                                        self.scratch.moe_expert_ids,
                                        num_tasks * 4,
                                        stream,
                                    )?;
                                    if lat_preloaded {
                                        let moe_lat = self.scratch.moe_lat;
                                        rt.copy_dtoh_slice_async(
                                            &mut self.prefill_lat_host.as_f32_mut()
                                                [..chunk_len * exp_lat],
                                            moe_lat,
                                            stream,
                                        )?;
                                    }
                                    self.meta_ev.record(stream)?;
                                }
                                let mut early_moe_prep = if !full_layer_staging && sync_phases {
                                    Some(self.prepare_moe_prefill_after_meta(
                                        m.moe_idx,
                                        chunk_len,
                                        dedup_subwindows,
                                        can_host_bell,
                                        lat_preloaded,
                                        &mut chunk_layer_experts[m.moe_idx],
                                    )?)
                                } else {
                                    None
                                };
                                let t_gdp = Instant::now();
                                self.emit_gdp_compute_opt(
                                    stream,
                                    spec.layer_idx,
                                    gdp_idx,
                                    1,
                                    chunk_len,
                                    gdp_in,
                                    gdp_ab,
                                    gdp_conv,
                                    gdp_a_log,
                                    gdp_dt_bias,
                                    gdp_norm,
                                    gdp_out,
                                    record_gdp_replay,
                                    inline_ckpt_for_chunk,
                                    pfx_fused.attn_mx_prequant,
                                    pfx_fused.attn_bf16_ptr,
                                    None,
                                    enable_pdl,
                                )?;
                                let shexp_mx_prequant = if defer_prefill {
                                    self.emit_prefill_pre_shexp_read(
                                        stream,
                                        self.scratch.w_upd,
                                        attn_write,
                                        attn_retain,
                                        &m,
                                        abl_prefill_slot,
                                        spec.mixer_block as u32,
                                        0,
                                        chunk_len,
                                        true,
                                        enable_pdl,
                                    )?
                                } else {
                                    if self.adapters.abl4_active {
                                        self.kernels.abl4_full_rxr_rows(
                                            stream,
                                            Abl4FullRxrRowsParams {
                                                y: self.scratch.w_upd,
                                                abl_slot: self.adapters.abl4_slot,
                                                layer_index: spec.mixer_block as u32,
                                                site: 0,
                                                rows: chunk_len as u32,
                                                hidden_size: h as u32,
                                                scale_override: 1.0,
                                                enable_pdl,
                                            },
                                        )?;
                                    }
                                    self.kernels.wide_residual_step(
                                        stream,
                                        WideResidualStepParams {
                                            streams: self.scratch.streams,
                                            update: self.scratch.w_upd,
                                            update2: 0,
                                            write_logits: attn_write,
                                            retain_logits: attn_retain,
                                            read1_logits: m.ffn_read,
                                            norm1: m.ffn_norm,
                                            out1: self.scratch.x_ffn,
                                            read2_logits: 0,
                                            norm2: 0,
                                            out2: 0,
                                            rows: chunk_len as u32,
                                            hidden_size: h as u32,
                                            max_forget,
                                            eps,
                                            enable_pdl,
                                        },
                                    )?;
                                    false
                                };
                                if sync_phases {
                                    self.rt.blocking_sync_compute()?;
                                }
                                self.phase_profile.prefill_gdp_ns +=
                                    t_gdp.elapsed().as_nanos() as u64;
                                let t_shexp = Instant::now();
                                self.emit_shared_expert_opt(
                                    stream,
                                    spec.layer_idx,
                                    chunk_len,
                                    if shexp_mx_prequant {
                                        0
                                    } else {
                                        self.scratch.x_ffn
                                    },
                                    m.shexp_up,
                                    m.shexp_down,
                                    self.scratch.sh_out,
                                    true,
                                    shexp_mx_prequant,
                                    enable_pdl,
                                )?;
                                if sync_phases {
                                    self.rt.blocking_sync_compute()?;
                                }
                                self.phase_profile.prefill_moe_finish_ns +=
                                    t_shexp.elapsed().as_nanos() as u64;
                                let skip_merge = if full_layer_staging {
                                    self.run_moe_prefill_full_layer_staged(
                                        stream,
                                        m.moe_idx,
                                        chunk_len,
                                        dedup_subwindows,
                                        enable_pdl,
                                        &layer_cold_lists,
                                        &mut chunk_layer_experts[m.moe_idx],
                                    )?
                                } else {
                                    let prep = match early_moe_prep.take() {
                                        Some(p) => p,
                                        None => self.prepare_moe_prefill_after_meta(
                                            m.moe_idx,
                                            chunk_len,
                                            dedup_subwindows,
                                            can_host_bell,
                                            lat_preloaded,
                                            &mut chunk_layer_experts[m.moe_idx],
                                        )?,
                                    };
                                    let (used_cpu, w4a8_merged) = self
                                        .finish_moe_prefill_prepared(
                                            stream, m.moe_idx, chunk_len, enable_pdl, prep,
                                        )?;
                                    if used_cpu {
                                        used_host_bell = true;
                                    }
                                    w4a8_merged
                                };
                                let t_fin = Instant::now();
                                if defer_prefill {
                                    self.emit_moe_finish_lat_and_write_prefill(
                                        stream, spec, &m, chunk_len, skip_merge, enable_pdl,
                                    )?;
                                    pend = (
                                        self.scratch.sh_out,
                                        self.scratch.routed_out,
                                        m.ffn_write,
                                        m.ffn_retain,
                                        abl_prefill_slot,
                                        spec.mixer_block as u32,
                                        1,
                                    );
                                } else {
                                    self.emit_moe_finish_lat_and_write(
                                        stream, spec, &m, chunk_len, false, false, skip_merge,
                                        enable_pdl,
                                    )?;
                                }
                                if sync_phases {
                                    self.rt.blocking_sync_compute()?;
                                }
                                self.phase_profile.prefill_moe_finish_ns +=
                                    t_fin.elapsed().as_nanos() as u64;
                                if is_last_chunk && tap.is_enabled() {
                                    tap.tap_if_enabled(
                                        &self.rt,
                                        stream,
                                        TapRequest {
                                            layer: b_idx,
                                            label: "w_upd",
                                            dtype: DType::F32,
                                            shape: &[chunk_len, h],
                                            ptr: self.scratch.w_upd,
                                            byte_len: chunk_len * h * 4,
                                        },
                                    )?;
                                    tap.tap_if_enabled(
                                        &self.rt,
                                        stream,
                                        TapRequest {
                                            layer: b_idx,
                                            label: "sh_out",
                                            dtype: DType::F32,
                                            shape: &[chunk_len, h],
                                            ptr: self.scratch.sh_out,
                                            byte_len: chunk_len * h * 4,
                                        },
                                    )?;
                                    tap.tap_if_enabled(
                                        &self.rt,
                                        stream,
                                        TapRequest {
                                            layer: b_idx,
                                            label: "moe_lat_sum",
                                            dtype: DType::F32,
                                            shape: &[
                                                chunk_len,
                                                self.m5_config.expert_latent_length,
                                            ],
                                            ptr: self.scratch.moe_lat_sum,
                                            byte_len: chunk_len
                                                * self.m5_config.expert_latent_length
                                                * 4,
                                        },
                                    )?;
                                    tap.tap_if_enabled(
                                        &self.rt,
                                        stream,
                                        TapRequest {
                                            layer: b_idx,
                                            label: "routed_out",
                                            dtype: DType::F32,
                                            shape: &[chunk_len, h],
                                            ptr: self.scratch.routed_out,
                                            byte_len: chunk_len * h * 4,
                                        },
                                    )?;
                                }
                            } else {
                                let t_gdp = Instant::now();
                                self.emit_gdp_compute_opt(
                                    stream,
                                    spec.layer_idx,
                                    gdp_idx,
                                    1,
                                    chunk_len,
                                    gdp_in,
                                    gdp_ab,
                                    gdp_conv,
                                    gdp_a_log,
                                    gdp_dt_bias,
                                    gdp_norm,
                                    gdp_out,
                                    record_gdp_replay,
                                    inline_ckpt_for_chunk,
                                    pfx_fused.attn_mx_prequant,
                                    pfx_fused.attn_bf16_ptr,
                                    None,
                                    enable_pdl,
                                )?;
                                if defer_prefill {
                                    pend = (
                                        self.scratch.w_upd,
                                        0,
                                        attn_write,
                                        attn_retain,
                                        abl_prefill_slot,
                                        spec.mixer_block as u32,
                                        0,
                                    );
                                } else {
                                    if self.adapters.abl4_active {
                                        self.kernels.abl4_full_rxr_rows(
                                            stream,
                                            Abl4FullRxrRowsParams {
                                                y: self.scratch.w_upd,
                                                abl_slot: self.adapters.abl4_slot,
                                                layer_index: spec.mixer_block as u32,
                                                site: 0,
                                                rows: chunk_len as u32,
                                                hidden_size: h as u32,
                                                scale_override: 1.0,
                                                enable_pdl,
                                            },
                                        )?;
                                    }
                                    self.kernels.wide_residual_step(
                                        stream,
                                        WideResidualStepParams {
                                            streams: self.scratch.streams,
                                            update: self.scratch.w_upd,
                                            update2: 0,
                                            write_logits: attn_write,
                                            retain_logits: attn_retain,
                                            read1_logits: 0,
                                            norm1: 0,
                                            out1: 0,
                                            read2_logits: 0,
                                            norm2: 0,
                                            out2: 0,
                                            rows: chunk_len as u32,
                                            hidden_size: h as u32,
                                            max_forget,
                                            eps,
                                            enable_pdl,
                                        },
                                    )?;
                                }
                                if sync_phases {
                                    self.rt.blocking_sync_compute()?;
                                }
                                self.phase_profile.prefill_gdp_ns +=
                                    t_gdp.elapsed().as_nanos() as u64;
                            }
                        }
                        BlockWeightPtrs::Sdsa {
                            spec,
                            sdsa_idx,
                            attn_write,
                            attn_retain,
                            attn_qkv,
                            attn_out,
                            idx_q,
                            idx_kw,
                            idx_q_norm,
                            idx_q_norm_b,
                            idx_k_norm,
                            idx_k_norm_b,
                            moe,
                            ..
                        } => {
                            let bt_off = (sdsa_idx * MAX_BATCH * stride * 4) as u64;
                            if let Some(m) = moe {
                                let t_r = Instant::now();
                                self.emit_moe_router_and_lat_down_opt(
                                    stream,
                                    spec.layer_idx,
                                    &m,
                                    chunk_len,
                                    true,
                                    pfx_fused.routed_bf16_prequant,
                                    enable_pdl,
                                )?;
                                if sync_phases {
                                    self.rt.blocking_sync_compute()?;
                                }
                                self.phase_profile.prefill_moe_router_ns +=
                                    t_r.elapsed().as_nanos() as u64;
                                if is_last_chunk && tap.is_enabled() {
                                    let mut rl = vec![0.0f32; self.expert_count];
                                    self.rt.copy_dtoh_sync(
                                        &mut rl,
                                        self.scratch.moe_router_logits
                                            + ((chunk_len - 1) * self.expert_count * 4) as u64,
                                    )?;
                                    let mut tk = vec![0u32; top_k];
                                    self.rt.copy_dtoh_sync(
                                        &mut tk,
                                        self.scratch.moe_expert_ids
                                            + ((chunk_len - 1) * top_k * 4) as u64,
                                    )?;
                                    tap_rl = Some(rl);
                                    tap_tk = Some(tk);
                                }
                                let num_tasks = chunk_len * top_k;
                                let exp_lat = self.m5_config.expert_latent_length;
                                let lat_preloaded = !full_layer_staging
                                    && can_host_bell
                                    && self.bell.is_some()
                                    && chunk_len * exp_lat * 4 <= self.prefill_lat_host.bytes();
                                if full_layer_w4a8 {
                                    let tail_len = chunk_len.min(256);
                                    let tail_start = chunk_len - tail_len;
                                    let rt = Arc::clone(&self.rt);
                                    rt.copy_dtoh_pinned_async(
                                        &mut self.prefill_tail_eids_host,
                                        m.moe_idx * 256 * top_k * 4,
                                        self.scratch.moe_expert_ids
                                            + (tail_start * top_k * 4) as u64,
                                        tail_len * top_k * 4,
                                        stream,
                                    )?;
                                } else {
                                    let rt = Arc::clone(&self.rt);
                                    rt.copy_dtoh_pinned_async(
                                        &mut self.prefill_eids_host,
                                        0,
                                        self.scratch.moe_expert_ids,
                                        num_tasks * 4,
                                        stream,
                                    )?;
                                    if lat_preloaded {
                                        let moe_lat = self.scratch.moe_lat;
                                        rt.copy_dtoh_slice_async(
                                            &mut self.prefill_lat_host.as_f32_mut()
                                                [..chunk_len * exp_lat],
                                            moe_lat,
                                            stream,
                                        )?;
                                    }
                                    self.meta_ev.record(stream)?;
                                }
                                let mut early_moe_prep = if !full_layer_staging && sync_phases {
                                    Some(self.prepare_moe_prefill_after_meta(
                                        m.moe_idx,
                                        chunk_len,
                                        dedup_subwindows,
                                        can_host_bell,
                                        lat_preloaded,
                                        &mut chunk_layer_experts[m.moe_idx],
                                    )?)
                                } else {
                                    None
                                };
                                let t_sdsa = Instant::now();
                                self.emit_sdsa_compute_opt(
                                    stream,
                                    spec.layer_idx,
                                    sdsa_idx,
                                    chunk_len,
                                    new_kv_len,
                                    if pfx_fused.attn_f32_elided {
                                        0
                                    } else {
                                        self.scratch.x_attn
                                    },
                                    attn_qkv,
                                    attn_out,
                                    idx_q,
                                    idx_kw,
                                    idx_q_norm,
                                    idx_q_norm_b,
                                    idx_k_norm,
                                    idx_k_norm_b,
                                    self.step_params.block_tables + bt_off,
                                    stride,
                                    self.step_params.prefill_positions,
                                    self.step_params.kv_lens,
                                    0,
                                    self.scratch.w_upd,
                                    true,
                                    pfx_fused.attn_mx_prequant,
                                    pfx_fused.attn_bf16_ptr,
                                    enable_pdl,
                                )?;
                                let shexp_mx_prequant = if defer_prefill {
                                    self.emit_prefill_pre_shexp_read(
                                        stream,
                                        self.scratch.w_upd,
                                        attn_write,
                                        attn_retain,
                                        &m,
                                        abl_prefill_slot,
                                        spec.mixer_block as u32,
                                        0,
                                        chunk_len,
                                        true,
                                        enable_pdl,
                                    )?
                                } else {
                                    if self.adapters.abl4_active {
                                        self.kernels.abl4_full_rxr_rows(
                                            stream,
                                            Abl4FullRxrRowsParams {
                                                y: self.scratch.w_upd,
                                                abl_slot: self.adapters.abl4_slot,
                                                layer_index: spec.mixer_block as u32,
                                                site: 0,
                                                rows: chunk_len as u32,
                                                hidden_size: h as u32,
                                                scale_override: 1.0,
                                                enable_pdl,
                                            },
                                        )?;
                                    }
                                    self.kernels.wide_residual_step(
                                        stream,
                                        WideResidualStepParams {
                                            streams: self.scratch.streams,
                                            update: self.scratch.w_upd,
                                            update2: 0,
                                            write_logits: attn_write,
                                            retain_logits: attn_retain,
                                            read1_logits: m.ffn_read,
                                            norm1: m.ffn_norm,
                                            out1: self.scratch.x_ffn,
                                            read2_logits: 0,
                                            norm2: 0,
                                            out2: 0,
                                            rows: chunk_len as u32,
                                            hidden_size: h as u32,
                                            max_forget,
                                            eps,
                                            enable_pdl,
                                        },
                                    )?;
                                    false
                                };
                                if sync_phases {
                                    self.rt.blocking_sync_compute()?;
                                }
                                self.phase_profile.prefill_sdsa_ns +=
                                    t_sdsa.elapsed().as_nanos() as u64;
                                let t_shexp = Instant::now();
                                self.emit_shared_expert_opt(
                                    stream,
                                    spec.layer_idx,
                                    chunk_len,
                                    if shexp_mx_prequant {
                                        0
                                    } else {
                                        self.scratch.x_ffn
                                    },
                                    m.shexp_up,
                                    m.shexp_down,
                                    self.scratch.sh_out,
                                    true,
                                    shexp_mx_prequant,
                                    enable_pdl,
                                )?;
                                if sync_phases {
                                    self.rt.blocking_sync_compute()?;
                                }
                                self.phase_profile.prefill_moe_finish_ns +=
                                    t_shexp.elapsed().as_nanos() as u64;
                                let skip_merge = if full_layer_staging {
                                    self.run_moe_prefill_full_layer_staged(
                                        stream,
                                        m.moe_idx,
                                        chunk_len,
                                        dedup_subwindows,
                                        enable_pdl,
                                        &layer_cold_lists,
                                        &mut chunk_layer_experts[m.moe_idx],
                                    )?
                                } else {
                                    let prep = match early_moe_prep.take() {
                                        Some(p) => p,
                                        None => self.prepare_moe_prefill_after_meta(
                                            m.moe_idx,
                                            chunk_len,
                                            dedup_subwindows,
                                            can_host_bell,
                                            lat_preloaded,
                                            &mut chunk_layer_experts[m.moe_idx],
                                        )?,
                                    };
                                    let (used_cpu, w4a8_merged) = self
                                        .finish_moe_prefill_prepared(
                                            stream, m.moe_idx, chunk_len, enable_pdl, prep,
                                        )?;
                                    if used_cpu {
                                        used_host_bell = true;
                                    }
                                    w4a8_merged
                                };
                                let t_fin = Instant::now();
                                if defer_prefill {
                                    self.emit_moe_finish_lat_and_write_prefill(
                                        stream, spec, &m, chunk_len, skip_merge, enable_pdl,
                                    )?;
                                    pend = (
                                        self.scratch.sh_out,
                                        self.scratch.routed_out,
                                        m.ffn_write,
                                        m.ffn_retain,
                                        abl_prefill_slot,
                                        spec.mixer_block as u32,
                                        1,
                                    );
                                } else {
                                    self.emit_moe_finish_lat_and_write(
                                        stream, spec, &m, chunk_len, false, false, skip_merge,
                                        enable_pdl,
                                    )?;
                                }
                                if sync_phases {
                                    self.rt.blocking_sync_compute()?;
                                }
                                self.phase_profile.prefill_moe_finish_ns +=
                                    t_fin.elapsed().as_nanos() as u64;
                                if is_last_chunk && tap.is_enabled() {
                                    tap.tap_if_enabled(
                                        &self.rt,
                                        stream,
                                        TapRequest {
                                            layer: b_idx,
                                            label: "w_upd",
                                            dtype: DType::F32,
                                            shape: &[chunk_len, h],
                                            ptr: self.scratch.w_upd,
                                            byte_len: chunk_len * h * 4,
                                        },
                                    )?;
                                    tap.tap_if_enabled(
                                        &self.rt,
                                        stream,
                                        TapRequest {
                                            layer: b_idx,
                                            label: "sh_out",
                                            dtype: DType::F32,
                                            shape: &[chunk_len, h],
                                            ptr: self.scratch.sh_out,
                                            byte_len: chunk_len * h * 4,
                                        },
                                    )?;
                                    tap.tap_if_enabled(
                                        &self.rt,
                                        stream,
                                        TapRequest {
                                            layer: b_idx,
                                            label: "moe_lat_sum",
                                            dtype: DType::F32,
                                            shape: &[
                                                chunk_len,
                                                self.m5_config.expert_latent_length,
                                            ],
                                            ptr: self.scratch.moe_lat_sum,
                                            byte_len: chunk_len
                                                * self.m5_config.expert_latent_length
                                                * 4,
                                        },
                                    )?;
                                    tap.tap_if_enabled(
                                        &self.rt,
                                        stream,
                                        TapRequest {
                                            layer: b_idx,
                                            label: "routed_out",
                                            dtype: DType::F32,
                                            shape: &[chunk_len, h],
                                            ptr: self.scratch.routed_out,
                                            byte_len: chunk_len * h * 4,
                                        },
                                    )?;
                                }
                            } else {
                                let t_sdsa = Instant::now();
                                self.emit_sdsa_compute_opt(
                                    stream,
                                    spec.layer_idx,
                                    sdsa_idx,
                                    chunk_len,
                                    new_kv_len,
                                    if pfx_fused.attn_f32_elided {
                                        0
                                    } else {
                                        self.scratch.x_attn
                                    },
                                    attn_qkv,
                                    attn_out,
                                    idx_q,
                                    idx_kw,
                                    idx_q_norm,
                                    idx_q_norm_b,
                                    idx_k_norm,
                                    idx_k_norm_b,
                                    self.step_params.block_tables + bt_off,
                                    stride,
                                    self.step_params.prefill_positions,
                                    self.step_params.kv_lens,
                                    0,
                                    self.scratch.w_upd,
                                    true,
                                    pfx_fused.attn_mx_prequant,
                                    pfx_fused.attn_bf16_ptr,
                                    enable_pdl,
                                )?;
                                if defer_prefill {
                                    pend = (
                                        self.scratch.w_upd,
                                        0,
                                        attn_write,
                                        attn_retain,
                                        abl_prefill_slot,
                                        spec.mixer_block as u32,
                                        0,
                                    );
                                } else {
                                    if self.adapters.abl4_active {
                                        self.kernels.abl4_full_rxr_rows(
                                            stream,
                                            Abl4FullRxrRowsParams {
                                                y: self.scratch.w_upd,
                                                abl_slot: self.adapters.abl4_slot,
                                                layer_index: spec.mixer_block as u32,
                                                site: 0,
                                                rows: chunk_len as u32,
                                                hidden_size: h as u32,
                                                scale_override: 1.0,
                                                enable_pdl,
                                            },
                                        )?;
                                    }
                                    self.kernels.wide_residual_step(
                                        stream,
                                        WideResidualStepParams {
                                            streams: self.scratch.streams,
                                            update: self.scratch.w_upd,
                                            update2: 0,
                                            write_logits: attn_write,
                                            retain_logits: attn_retain,
                                            read1_logits: 0,
                                            norm1: 0,
                                            out1: 0,
                                            read2_logits: 0,
                                            norm2: 0,
                                            out2: 0,
                                            rows: chunk_len as u32,
                                            hidden_size: h as u32,
                                            max_forget,
                                            eps,
                                            enable_pdl,
                                        },
                                    )?;
                                }
                                if sync_phases {
                                    self.rt.blocking_sync_compute()?;
                                }
                                self.phase_profile.prefill_sdsa_ns +=
                                    t_sdsa.elapsed().as_nanos() as u64;
                            }
                        }
                        BlockWeightPtrs::Mlp {
                            spec,
                            ffn_write,
                            ffn_retain,
                            ffn_up,
                            ffn_down,
                            ..
                        } => {
                            let t_mlp = Instant::now();
                            let use_fused_mlp = chunk_len > 8
                                && self.rt.caps().mxfp_block_tc
                                && !self.adapters.lora_active
                                && !self.adapters.force_adapter_nodes
                                && ffn_up.dtype == DType::MxFp8
                                && ffn_down.dtype == DType::MxFp8
                                && ffn_up.cols.is_multiple_of(128)
                                && ff.is_multiple_of(128)
                                && clamp > 0.0
                                && mxfp8_planes_bytes(chunk_len as u32, ffn_up.cols as u32)
                                    <= self.scratch.mxfp8_scratch_bytes;
                            if use_fused_mlp {
                                let in_sc_off =
                                    mxfp8_planes_scale_offset(chunk_len as u32, ffn_up.cols as u32);
                                let a_codes = self.scratch.mxfp8_scratch;
                                let a_scales = self.scratch.mxfp8_scratch + in_sc_off as u64;
                                let mid_sc_off =
                                    mxfp8_planes_scale_offset(chunk_len as u32, ff as u32);
                                let mid_codes = self.scratch.ffn_h;
                                let mid_scales = self.scratch.ffn_h + mid_sc_off as u64;
                                if !pfx_fused.ffn_mx_prequant {
                                    self.kernels.mxfp8_quantize_planes(
                                        stream,
                                        MxFp8QuantizePlanesParams {
                                            x: self.scratch.x_ffn,
                                            row_ids: 0,
                                            x_dtype: DType::F32,
                                            out_codes: a_codes,
                                            out_scales: a_scales,
                                            rows: chunk_len as u32,
                                            cols: ffn_up.cols as u32,
                                            enable_pdl,
                                        },
                                    )?;
                                }
                                self.kernels.mxfp8_dense_planes_relu2(
                                    stream,
                                    MxFp8DenseRelu2Params {
                                        a_codes,
                                        a_scales,
                                        w: ffn_up.ptr,
                                        out_codes: mid_codes,
                                        out_scales: mid_scales,
                                        relu2_cap: clamp,
                                        m: chunk_len as u32,
                                        n: ff as u32,
                                        k: ffn_up.cols as u32,
                                        enable_pdl,
                                    },
                                )?;
                                let dense_params = MxFp8DensePlanesParams {
                                    a_codes: mid_codes,
                                    a_scales: mid_scales,
                                    w: ffn_down.ptr,
                                    y: self.scratch.w_upd,
                                    y_dtype: DType::F32,
                                    ld_y: ffn_down.rows as u64,
                                    m: chunk_len as u32,
                                    n: ffn_down.rows as u32,
                                    k: ff as u32,
                                    enable_pdl,
                                };
                                if ffn_down.paired {
                                    self.kernels
                                        .mxfp8_dense_planes_paired(stream, dense_params)?;
                                } else {
                                    self.kernels.mxfp8_dense_planes(stream, dense_params)?;
                                }
                            } else {
                                self.linear_matrix(
                                    stream,
                                    self.scratch.x_ffn,
                                    ffn_up,
                                    self.scratch.ffn_h,
                                    chunk_len,
                                    spec.layer_idx,
                                    Some(DenseLoraTarget::FfnUp),
                                    enable_pdl,
                                )?;
                                self.kernels.relu2_q8_1(
                                    stream,
                                    Relu2Q81Params {
                                        x: self.scratch.ffn_h,
                                        out_q8_1: 0,
                                        out_f32: self.scratch.ffn_h,
                                        rows: chunk_len as u32,
                                        cols: ff as u32,
                                        clamp,
                                        enable_pdl,
                                    },
                                )?;
                                self.linear_matrix(
                                    stream,
                                    self.scratch.ffn_h,
                                    ffn_down,
                                    self.scratch.w_upd,
                                    chunk_len,
                                    spec.layer_idx,
                                    Some(DenseLoraTarget::FfnDown),
                                    enable_pdl,
                                )?;
                            }
                            if defer_prefill {
                                pend = (
                                    self.scratch.w_upd,
                                    0,
                                    ffn_write,
                                    ffn_retain,
                                    abl_prefill_slot,
                                    spec.mixer_block as u32,
                                    1,
                                );
                            } else {
                                if self.adapters.abl4_active {
                                    self.kernels.abl4_full_rxr_rows(
                                        stream,
                                        Abl4FullRxrRowsParams {
                                            y: self.scratch.w_upd,
                                            abl_slot: self.adapters.abl4_slot,
                                            layer_index: spec.mixer_block as u32,
                                            site: 1,
                                            rows: chunk_len as u32,
                                            hidden_size: h as u32,
                                            scale_override: 1.0,
                                            enable_pdl,
                                        },
                                    )?;
                                }
                                self.kernels.wide_residual_step(
                                    stream,
                                    WideResidualStepParams {
                                        streams: self.scratch.streams,
                                        update: self.scratch.w_upd,
                                        update2: 0,
                                        write_logits: ffn_write,
                                        retain_logits: ffn_retain,
                                        read1_logits: 0,
                                        norm1: 0,
                                        out1: 0,
                                        read2_logits: 0,
                                        norm2: 0,
                                        out2: 0,
                                        rows: chunk_len as u32,
                                        hidden_size: h as u32,
                                        max_forget,
                                        eps,
                                        enable_pdl,
                                    },
                                )?;
                            }
                            if sync_phases {
                                self.rt.blocking_sync_compute()?;
                            }
                            self.phase_profile.prefill_mlp_ns += t_mlp.elapsed().as_nanos() as u64;
                        }
                    }

                    if is_last_chunk && tap.is_enabled() {
                        let last_stream_ptr =
                            self.scratch.streams + ((chunk_len - 1) * s_cnt * h * 4) as u64;
                        tap.tap_if_enabled(
                            &self.rt,
                            stream,
                            TapRequest {
                                layer: b_idx,
                                label: "streams",
                                dtype: DType::F32,
                                shape: &[s_cnt, h],
                                ptr: last_stream_ptr,
                                byte_len: s_cnt * h * 4,
                            },
                        )?;
                        let mut hs = vec![0.0f32; s_cnt * h];
                        self.rt.copy_dtoh_sync(&mut hs, last_stream_ptr)?;
                        captured_layers.push(CapturedLayerOutput {
                            layer_idx: b_idx as u32,
                            hidden_state: hs,
                            router_logits: tap_rl,
                            topk_ids: tap_tk,
                        });
                    }
                }

                self.seq_states[seq_slot].pos = new_kv_len;

                if return_all_tokens {
                    let t_lm = Instant::now();
                    let (pu1, pu2, pwr, prt, pabl, play, psite) = pend;
                    self.emit_wide_residual_maybe_abl4(
                        stream,
                        pu1,
                        pu2,
                        pwr,
                        prt,
                        self.readout_weights,
                        self.output_norm,
                        self.scratch.x_attn,
                        0,
                        0,
                        0,
                        pabl,
                        play,
                        psite,
                        chunk_len as u32,
                        enable_pdl,
                    )?;
                    if record_gdp_replay {
                        self.rt.copy_dtod_async(
                            self.scratch.verify_h_finals,
                            self.scratch.x_attn,
                            chunk_len * h * 4,
                            stream,
                        )?;
                        self.verify_gdp_replay_slots[0] = seq_slot;
                        self.verify_gdp_replay_lens = [chunk_len, 0];
                    }
                    if is_last_chunk {
                        let src_last = self.scratch.x_attn + ((chunk_len - 1) * h * 4) as u64;
                        self.rt.copy_dtod_async(
                            self.seq_states[seq_slot].last_h_final,
                            src_last,
                            h * 4,
                            stream,
                        )?;
                        self.seq_states[seq_slot].has_last_h = true;
                    }

                    let rb_val_off = align_up(MAX_LOGITS_BATCH * 4, 64);

                    if greedy_only {
                        for t_off in (0..chunk_len).step_by(MAX_LOGITS_BATCH) {
                            let b = (chunk_len - t_off).min(MAX_LOGITS_BATCH);
                            self.linear_mxfp8(
                                stream,
                                self.scratch.x_attn + (t_off * h * 4) as u64,
                                self.output_weight,
                                self.scratch.logits_f32,
                                b,
                                enable_pdl,
                            )?;
                            self.aux.argmax_pmax_f32(
                                stream,
                                self.scratch.logits_f32,
                                self.scratch.argmax_idx,
                                self.scratch.argmax_val,
                                b as u32,
                                vocab as u32,
                                enable_pdl,
                            )?;
                            {
                                let rt = Arc::clone(&self.rt);
                                rt.copy_dtoh_pinned_async(
                                    &mut self.decode_readback_host,
                                    0,
                                    self.scratch.argmax_idx,
                                    b * 4,
                                    stream,
                                )?;
                                rt.copy_dtoh_pinned_async(
                                    &mut self.decode_readback_host,
                                    rb_val_off,
                                    self.scratch.argmax_val,
                                    b * 4,
                                    stream,
                                )?;
                            }
                            self.decode_done_ev.record(stream)?;
                            self.decode_done_ev.synchronize()?;
                            self.host_pinned_in_use = false;
                            let idx_slice = self.decode_readback_host.as_u32_slice();
                            let val_slice = self.decode_readback_host.as_f32_slice();
                            let val_f32_off = rb_val_off / 4;
                            for i in 0..b {
                                all_greedy.push((idx_slice[i], val_slice[val_f32_off + i]));
                            }
                        }
                        if offset == 0 && is_last_chunk && chunk_len <= MAX_LOGITS_BATCH {
                            self.verify_logits_rows = chunk_len;
                        }
                        self.verify_logits_exact = true;
                    } else {
                        let mut h_chunk = vec![0.0f32; chunk_len * h];
                        self.rt.copy_dtoh_sync(&mut h_chunk, self.scratch.x_attn)?;
                        for t_off in (0..chunk_len).step_by(MAX_LOGITS_BATCH) {
                            let b = (chunk_len - t_off).min(MAX_LOGITS_BATCH);
                            self.linear_mxfp8(
                                stream,
                                self.scratch.x_attn + (t_off * h * 4) as u64,
                                self.output_weight,
                                self.scratch.logits_f32,
                                b,
                                enable_pdl,
                            )?;
                            let mut logits_b = vec![0.0f32; b * vocab];
                            self.rt
                                .copy_dtoh_sync(&mut logits_b, self.scratch.logits_f32)?;
                            for i in 0..b {
                                let tok_idx = t_off + i;
                                let is_final_tok = is_last_chunk && tok_idx + 1 == chunk_len;
                                let layers = if is_final_tok {
                                    std::mem::take(&mut captured_layers)
                                } else {
                                    Vec::new()
                                };
                                all_outputs.push(Mistral5ForwardOutput {
                                    logits: logits_b[i * vocab..(i + 1) * vocab].to_vec(),
                                    h_final: h_chunk[tok_idx * h..(tok_idx + 1) * h].to_vec(),
                                    layers,
                                });
                            }
                        }
                    }
                    self.phase_profile.prefill_lm_head_ns += t_lm.elapsed().as_nanos() as u64;
                } else {
                    let do_mtp = populate_mtp && self.mtp_weights.is_some();
                    if do_mtp {
                        let (mut pu1, mut pu2, mut pwr, mut prt, mut pabl, play, psite) = pend;
                        if pu1 == self.scratch.w_upd {
                            self.emit_wide_residual_maybe_abl4(
                                stream,
                                pu1,
                                pu2,
                                pwr,
                                prt,
                                0,
                                0,
                                0,
                                0,
                                0,
                                0,
                                pabl,
                                play,
                                psite,
                                chunk_len as u32,
                                enable_pdl,
                            )?;
                            pu1 = 0;
                            pu2 = 0;
                            pwr = 0;
                            prt = 0;
                            pabl = 0;
                        }
                        self.emit_wide_residual_maybe_abl4(
                            stream,
                            pu1,
                            pu2,
                            pwr,
                            prt,
                            self.readout_weights,
                            self.output_norm,
                            self.scratch.w_upd,
                            0,
                            0,
                            0,
                            pabl,
                            play,
                            psite,
                            chunk_len as u32,
                            enable_pdl,
                        )?;
                        let bridge_ok = start_pos > 0
                            && self.seq_states[seq_slot].has_last_h
                            && self.seq_states[seq_slot].mtp_pos + 1 == start_pos;
                        if bridge_ok {
                            self.write_mtp_cache_batch_gpu(
                                seq_slot,
                                &chunk[..1],
                                self.seq_states[seq_slot].last_h_final,
                            )?;
                        }
                        if chunk_len > 1
                            && (start_pos == 0 || self.seq_states[seq_slot].mtp_pos == start_pos)
                        {
                            self.write_mtp_cache_batch_gpu(
                                seq_slot,
                                &chunk[1..chunk_len],
                                self.scratch.w_upd,
                            )?;
                        }
                        let src_last = self.scratch.w_upd + ((chunk_len - 1) * h * 4) as u64;
                        self.rt.copy_dtod_async(
                            self.seq_states[seq_slot].last_h_final,
                            src_last,
                            h * 4,
                            stream,
                        )?;
                        self.seq_states[seq_slot].has_last_h = true;
                    }
                    if is_last_chunk {
                        let t_lm = Instant::now();
                        if do_mtp {
                            self.rt.copy_dtod_async(
                                self.scratch.x_attn,
                                self.seq_states[seq_slot].last_h_final,
                                h * 4,
                                stream,
                            )?;
                        } else {
                            let row_off = ((chunk_len - 1) * h * 4) as u64;
                            let last_stream_ptr =
                                self.scratch.streams + ((chunk_len - 1) * s_cnt * h * 4) as u64;
                            let (pu1, pu2, pwr, prt, pabl, play, psite) = pend;
                            let u1_last = if pu1 != 0 { pu1 + row_off } else { 0 };
                            let u2_last = if pu2 != 0 { pu2 + row_off } else { 0 };
                            if pabl != 0 && u1_last != 0 {
                                self.kernels.wide_residual_step_abl4(
                                    stream,
                                    WideResidualStepAbl4Params {
                                        streams: last_stream_ptr,
                                        update: u1_last,
                                        update2: u2_last,
                                        write_logits: pwr,
                                        retain_logits: prt,
                                        read1_logits: self.readout_weights,
                                        norm1: self.output_norm,
                                        out1: self.scratch.x_attn,
                                        read2_logits: 0,
                                        norm2: 0,
                                        out2: 0,
                                        abl_slot: pabl,
                                        abl_layer: play,
                                        abl_site: psite,
                                        abl_scale_override: 1.0,
                                        rows: 1,
                                        hidden_size: h as u32,
                                        max_forget,
                                        eps,
                                        enable_pdl,
                                    },
                                )?;
                            } else {
                                self.kernels.wide_residual_step(
                                    stream,
                                    WideResidualStepParams {
                                        streams: last_stream_ptr,
                                        update: u1_last,
                                        update2: u2_last,
                                        write_logits: pwr,
                                        retain_logits: prt,
                                        read1_logits: self.readout_weights,
                                        norm1: self.output_norm,
                                        out1: self.scratch.x_attn,
                                        read2_logits: 0,
                                        norm2: 0,
                                        out2: 0,
                                        rows: 1,
                                        hidden_size: h as u32,
                                        max_forget,
                                        eps,
                                        enable_pdl,
                                    },
                                )?;
                            }
                            self.rt.copy_dtod_async(
                                self.seq_states[seq_slot].last_h_final,
                                self.scratch.x_attn,
                                h * 4,
                                stream,
                            )?;
                            self.seq_states[seq_slot].has_last_h = true;
                        }
                        if greedy_only {
                            let rb_val_off = align_up(MAX_LOGITS_BATCH * 4, 64);
                            if self.head_proxy != 0 {
                                self.kernels.mx_vhead_with_pmax(
                                    stream,
                                    MxVheadWithPmaxParams {
                                        w_mxfp8: self.output_weight.ptr,
                                        proxy_buf: self.head_proxy,
                                        x: self.scratch.x_attn,
                                        y: self.scratch.logits_f32,
                                        ld_y: vocab as u64,
                                        scratch: self.scratch.head_proxy_scratch,
                                        scratch_bytes: self.scratch.head_proxy_scratch_bytes,
                                        out_token_ids: self.scratch.argmax_idx,
                                        out_pmax: self.scratch.argmax_val,
                                        m: 1,
                                        vocab: vocab as u32,
                                        k: h as u32,
                                        enable_pdl,
                                    },
                                )?;
                                self.verify_logits_exact = false;
                            } else {
                                self.linear_mxfp8(
                                    stream,
                                    self.scratch.x_attn,
                                    self.output_weight,
                                    self.scratch.logits_f32,
                                    1,
                                    enable_pdl,
                                )?;
                                self.aux.argmax_pmax_f32(
                                    stream,
                                    self.scratch.logits_f32,
                                    self.scratch.argmax_idx,
                                    self.scratch.argmax_val,
                                    1,
                                    vocab as u32,
                                    enable_pdl,
                                )?;
                                self.verify_logits_exact = true;
                            }
                            {
                                let rt = Arc::clone(&self.rt);
                                rt.copy_dtoh_pinned_async(
                                    &mut self.decode_readback_host,
                                    0,
                                    self.scratch.argmax_idx,
                                    4,
                                    stream,
                                )?;
                                rt.copy_dtoh_pinned_async(
                                    &mut self.decode_readback_host,
                                    rb_val_off,
                                    self.scratch.argmax_val,
                                    4,
                                    stream,
                                )?;
                            }
                            self.decode_done_ev.record(stream)?;
                            self.decode_done_ev.synchronize()?;
                            self.host_pinned_in_use = false;
                            let tok = self.decode_readback_host.as_u32_slice()[0];
                            let pmax = self.decode_readback_host.as_f32_slice()[rb_val_off / 4];
                            all_greedy.push((tok, pmax));
                        } else {
                            self.linear_mxfp8(
                                stream,
                                self.scratch.x_attn,
                                self.output_weight,
                                self.scratch.logits_f32,
                                1,
                                enable_pdl,
                            )?;
                            self.verify_logits_exact = true;
                            self.decode_done_ev.record(stream)?;
                            self.decode_done_ev.synchronize()?;
                            self.host_pinned_in_use = false;
                            let mut h_final = vec![0.0f32; h];
                            let mut logits = vec![0.0f32; vocab];
                            self.rt.copy_dtoh_sync(&mut h_final, self.scratch.x_attn)?;
                            self.rt
                                .copy_dtoh_sync(&mut logits, self.scratch.logits_f32)?;
                            all_outputs.push(Mistral5ForwardOutput {
                                logits,
                                h_final,
                                layers: std::mem::take(&mut captured_layers),
                            });
                        }
                        self.phase_profile.prefill_lm_head_ns += t_lm.elapsed().as_nanos() as u64;
                    }
                }

                if full_layer_staging {
                    self.drain_prefill_banks()?;
                    if full_layer_w4a8 && self.n_moe > 0 {
                        let tail_len = chunk_len.min(256);
                        let tail_u32 = self.prefill_tail_eids_host.as_u32_slice();
                        for (m_idx, layer_eids) in
                            chunk_layer_experts.iter_mut().enumerate().take(self.n_moe)
                        {
                            let base = m_idx * 256 * top_k;
                            let eids_slice = &tail_u32[base..base + tail_len * top_k];
                            self.record_prefill_layer_eids(
                                eids_slice,
                                tail_len,
                                dedup_subwindows,
                                layer_eids,
                            );
                        }
                    }
                }
                if let Some((_, _, ckpt_dev)) = inline_ckpt_for_chunk
                    && let Some(target_pos) = inline_aligned_ckpt_pos
                {
                    self.rt.blocking_sync_compute()?;
                    let mut buf = vec![0u8; self.ckpt_bytes];
                    self.rt.copy_dtoh_sync(&mut buf, ckpt_dev)?;
                    self.seq_states[seq_slot].record_aligned_ckpt(target_pos, buf);
                } else if inline_aligned_ckpt_pos == Some(new_kv_len)
                    || (new_kv_len.is_multiple_of(self.kv_layout.tokens_per_page)
                        && self.seq_states[seq_slot]
                            .aligned_ckpt
                            .as_ref()
                            .is_none_or(|(p, _)| new_kv_len.saturating_sub(*p) >= 2048))
                {
                    self.rt.blocking_sync_compute()?;
                    self.capture_aligned_ckpt_if_boundary(seq_slot)?;
                }

                if self.n_moe > 0 && !has_wide_loan && defer_promo_out.is_none() {
                    let t_promo = Instant::now();
                    let inflight_ops: usize =
                        self.in_flight_promotions.iter().map(|b| b.ops.len()).sum();
                    let phase = if return_all_tokens && total_tokens <= 8 {
                        CachePhase::Decode
                    } else {
                        CachePhase::Prefill
                    };
                    let cap = if chunk_len <= 4 {
                        ExpertCacheBank::default_decode_promo_cap(chunk_len)
                    } else if is_last_chunk {
                        512usize
                    } else {
                        448usize
                    };
                    let promo_budget = cap.saturating_sub(inflight_ops);
                    let _ = self.expert_cache.record_step_async_tokens_with_phase(
                        &chunk_layer_experts,
                        chunk_len,
                        promo_budget,
                        phase,
                    );
                    let queued = self.expert_cache.drain_pending_promotions();
                    self.schedule_async_promotions(queued)?;
                    self.poll_and_sync_promotions(false)?;
                    self.phase_profile.prefill_moe_promo_ns += t_promo.elapsed().as_nanos() as u64;
                }

                offset += chunk_len;
                if offset < total_tokens
                    && last_prefill_log.elapsed() >= std::time::Duration::from_millis(1500)
                {
                    let secs = t_prefill_wall.elapsed().as_secs_f64().max(1e-6);
                    caldera_hal::log_info(
                        "prefill",
                        &format!(
                            "done={offset}/{total_tokens} tok_s={:.1} elapsed_s={secs:.2}",
                            offset as f64 / secs
                        ),
                    );
                    last_prefill_log = Instant::now();
                }
            }
            Ok(())
        })();

        if let Some(loan) = wide_loan {
            let rel_res = self.release_wide_prefill_loan(loan);
            if body_res.is_ok() {
                rel_res?;
            }
        } else if body_res.is_ok()
            && !self.defer_wide_prefill_refill
            && self.prefill_loan_needs_refill
        {
            self.finish_deferred_prefill_refill()?;
        }
        if used_host_bell && body_res.is_err() {
            let _ = self.wait_host_pinned_idle();
            self.step_scalars_host.as_u32_mut()[48] = self.bell_seq;
            if self
                .rt
                .copy_htod_pinned_async(
                    self.step_params.seq_counter,
                    &self.step_scalars_host,
                    48 * 4,
                    4,
                    stream,
                )
                .is_ok()
                && self.host_pinned_ev.record(stream).is_ok()
            {
                self.host_pinned_in_use = true;
            }
        }
        body_res?;

        if self.n_moe > 0 {
            if let Some(out_eids) = defer_promo_out.as_mut() {
                **out_eids = std::mem::take(&mut chunk_layer_experts);
            } else if !self.defer_wide_prefill_refill
                && (has_wide_loan || deferred_promo_in.is_some())
            {
                let t_promo = Instant::now();
                if let Some((def_toks, def_layers)) = deferred_promo_in {
                    for (dst, src) in chunk_layer_experts.iter_mut().zip(def_layers.iter()) {
                        dst.extend_from_slice(src);
                    }
                    let inflight_ops: usize =
                        self.in_flight_promotions.iter().map(|b| b.ops.len()).sum();
                    let cap = 768usize;
                    let promo_budget = cap.saturating_sub(inflight_ops);
                    let _ = self.expert_cache.record_step_async_tokens_with_phase(
                        &chunk_layer_experts,
                        def_toks.saturating_add(last_chunk_len),
                        promo_budget,
                        CachePhase::Prefill,
                    );
                } else {
                    let inflight_ops: usize =
                        self.in_flight_promotions.iter().map(|b| b.ops.len()).sum();
                    let cap = if shrunk_for_loan { 768usize } else { 512usize };
                    let promo_budget = cap.saturating_sub(inflight_ops);
                    let _ = self.expert_cache.record_step_async_tokens_with_phase(
                        &chunk_layer_experts,
                        last_chunk_len,
                        promo_budget,
                        CachePhase::Prefill,
                    );
                }
                let queued = self.expert_cache.drain_pending_promotions();
                self.schedule_async_promotions(queued)?;
                self.poll_and_sync_promotions(false)?;
                self.phase_profile.prefill_moe_promo_ns += t_promo.elapsed().as_nanos() as u64;
            }
        }

        for &(tok, _) in &all_greedy {
            self.draft_vocab.observe_token(tok);
        }

        if used_host_bell {
            let prefill_bell_after = self
                .bell
                .as_ref()
                .map(|b| b.layer_stats())
                .unwrap_or_default();
            for (l, dst) in self.prefill_bell_layer_disk_misses.iter_mut().enumerate() {
                let b = prefill_bell_before.get(l).map_or(0, |s| s.disk_fallbacks);
                let a = prefill_bell_after.get(l).map_or(0, |s| s.disk_fallbacks);
                *dst = dst.saturating_add(a.saturating_sub(b));
            }
            self.wait_host_pinned_idle()?;
            self.step_scalars_host.as_u32_mut()[48] = self.bell_seq;
            self.rt.copy_htod_pinned_async(
                self.step_params.seq_counter,
                &self.step_scalars_host,
                48 * 4,
                4,
                stream,
            )?;
            self.host_pinned_ev.record(stream)?;
            self.host_pinned_in_use = true;
        }

        self.capture_aligned_ckpt_if_boundary(seq_slot)?;
        Ok((all_outputs, all_greedy))
    }

    pub fn forward_tokens(
        &mut self,
        tokens: &[u32],
        tap: &mut EagerDebugTap,
    ) -> Result<Mistral5ForwardOutput, ModelError> {
        self.reset_seq(0)?;
        self.prefill_seq(0, tokens, tap)
    }

    pub fn capture_trace(&mut self, tokens: &[u32]) -> Result<CapturedTrace, ModelError> {
        let mut tap = EagerDebugTap::enabled(None);
        let out = self.forward_tokens(tokens, &mut tap)?;
        Ok(CapturedTrace {
            model_id: self.m5_config.name.clone(),
            prompt_tokens: tokens.to_vec(),
            hidden_size: (self.m5_config.residual_stream_count * self.m5_config.hidden_size) as u32,
            vocab_size: self.m5_config.vocab_size as u32,
            layers: out.layers,
            final_logits: out.logits,
        })
    }
}
