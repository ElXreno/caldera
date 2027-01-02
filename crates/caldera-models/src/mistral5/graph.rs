use super::{
    BlockWeightPtrs, CapturedMistral5Graph, DraftChainGraphKey, GraphKey, MAX_BATCH,
    MAX_GRAPH_TOKENS, MAX_LOGITS_BATCH, MAX_VERIFY_REPLAY, Mistral5Model, MoeWeightPtrs,
    SegmentKind,
};
use crate::{Mistral5BlockSpec, ModelError};
use caldera_cuda::{
    CuDevicePtr, CudaError, EmbedGatherDevParams, KernelLibrary, LatentCombineParams,
    MoeMergeParams, MoeRingParams, MoeRouterEarlyBf16Params, MoeRouterLatentTop10Params,
    MoeRouterSigmoidTop10Params, MxFp8SubsetLmHeadArgmaxParams, MxScreenTop1Params,
    MxScreenTop1SubsetParams, RmsNormParams, SegmentedCudaGraph,
};
use caldera_formats::DenseLoraTarget;
use caldera_hal::DType;

impl Mistral5Model {
    pub(super) fn capture_decode_graph(&mut self, key: GraphKey) -> Result<(), ModelError> {
        self.rt.blocking_sync_compute()?;
        self.rt.blocking_sync_side()?;
        self.host_pinned_in_use = false;
        self.mtp_k0_pinned_in_use = false;
        self.adapters.force_adapter_nodes = key.has_adapter;
        let res = self.capture_decode_graph_inner(key);
        self.adapters.force_adapter_nodes = false;
        res
    }

    pub(super) fn capture_decode_graph_inner(&mut self, key: GraphKey) -> Result<(), ModelError> {
        if self.graphs.len() >= 12 {
            let stale: Vec<GraphKey> = self
                .graphs
                .keys()
                .copied()
                .filter(|k| {
                    k.batch_size == key.batch_size
                        && k.tokens_per_seq == key.tokens_per_seq
                        && k.record_gdp_replay == key.record_gdp_replay
                        && k.hybrid_cold_split == key.hybrid_cold_split
                        && k.single_graph_bell == key.single_graph_bell
                        && k.use_vhead == key.use_vhead
                        && k.profile_timestamps == key.profile_timestamps
                        && k.has_adapter == key.has_adapter
                        && k.kv_bucket != key.kv_bucket
                })
                .collect();
            for k in stale {
                self.graphs.remove(&k);
            }
        }

        let batch = key.batch_size;
        let tokens_per_seq = key.tokens_per_seq;
        let total_t = batch * tokens_per_seq;
        let kv_bucket = key.kv_bucket;
        let all_on_card = key.all_on_card;
        let record_gdp_replay = key.record_gdp_replay;
        let single_graph_bell = key.single_graph_bell;
        let use_vhead = key.use_vhead;
        let prof_ts = key.profile_timestamps;
        let enable_pdl = self.rt.caps().pdl;
        let h = self.m5_config.hidden_size;
        let top_k = self.m5_config.expert_used_count;
        let exp_lat = self.m5_config.expert_latent_length;
        let exp_ff = self.m5_config.expert_feed_forward_length;
        let clamp = self.m5_config.activation_clamp as f32;

        let mut seg_graph = SegmentedCudaGraph::new();
        let mut seg_kinds: Vec<SegmentKind> = Vec::new();

        let use_single_bell = !all_on_card && single_graph_bell;
        if all_on_card || single_graph_bell {
            seg_graph.capture_segment(&self.rt, self.rt.compute_stream, |stream| {
                self.aux
                    .replicate_embd_to_streams(
                        stream,
                        self.scratch.embd_bf16,
                        self.scratch.streams,
                        total_t as u32,
                        h as u32,
                        enable_pdl,
                    )
                    .map_err(|e| CudaError::InvalidArg(e.to_string()))?;

                let mut pend: (
                    CuDevicePtr,
                    CuDevicePtr,
                    CuDevicePtr,
                    CuDevicePtr,
                    CuDevicePtr,
                    u32,
                    u32,
                ) = (0, 0, 0, 0, 0, 0, 0);
                for (b_idx, block) in self.blocks.iter().enumerate() {
                    let base = b_idx * 12;
                    let stamp_base = prof_ts.then_some(base);
                    self.emit_decode_stamp(stream, prof_ts, base, enable_pdl)?;
                    let reuse_x_qx = self
                        .emit_block_prefix_with_write_opt(
                            stream, block, total_t, pend, true, enable_pdl,
                        )
                        .map_err(|e| CudaError::InvalidArg(e.to_string()))?;
                    match block {
                        BlockWeightPtrs::Gdp { spec, moe, .. }
                        | BlockWeightPtrs::Sdsa { spec, moe, .. } => {
                            if let Some(m) = moe {
                                let is_sdsa = matches!(block, BlockWeightPtrs::Sdsa { .. });
                                self.emit_moe_router_and_lat_down(
                                    stream,
                                    spec.layer_idx,
                                    m,
                                    total_t,
                                    true,
                                    enable_pdl,
                                )
                                .map_err(|e| CudaError::InvalidArg(e.to_string()))?;
                                let layer_seq_ptr =
                                    self.step_params.layer_seq + (m.moe_idx * 4) as u64;
                                if use_single_bell {
                                    let exp_tab = self.step_params.expert_tables
                                        + (m.moe_idx * self.expert_count * 8) as u64;
                                    self.aux.moe_ring_single_graph(
                                        stream,
                                        self.scratch.moe_lat,
                                        self.scratch.moe_expert_ids,
                                        exp_tab,
                                        self.bell_ctrl.dev_ptr(),
                                        self.bell_payload.dev_ptr(),
                                        self.scratch.moe_task_cpu_slot,
                                        self.step_params.seq_counter,
                                        layer_seq_ptr,
                                        total_t as u32,
                                        top_k as u32,
                                        m.moe_idx as u32,
                                        exp_lat as u32,
                                        exp_ff as u32,
                                        clamp,
                                        false,
                                        total_t > 1,
                                        self.down_colmajor,
                                        enable_pdl,
                                    )?;
                                }
                                let dst_tk = self.step_params.step_topk_ids
                                    + (m.moe_idx * MAX_GRAPH_TOKENS * top_k * 4) as u64;
                                self.rt.copy_dtod_async(
                                    dst_tk,
                                    self.scratch.moe_expert_ids,
                                    total_t * top_k * 4,
                                    stream,
                                )?;
                                self.emit_decode_stamp(stream, prof_ts, base + 1, enable_pdl)?;
                                let fuse_lat_norm = exp_lat <= 1024;
                                let merge_norm_w = if fuse_lat_norm { m.moe_lat_norm } else { 0 };
                                let merge_out = if fuse_lat_norm {
                                    self.scratch.moe_lat_normed
                                } else {
                                    self.scratch.moe_lat_sum
                                };
                                let eps = self.m5_config.rms_eps as f32;
                                let side = self.side_fj.fork(stream)?;
                                self.emit_decode_stamp(side, prof_ts, base + 9, enable_pdl)?;
                                self.emit_moe_vram_grouped_gemv(
                                    side, m.moe_idx, total_t, enable_pdl,
                                )
                                .map_err(|e| CudaError::InvalidArg(e.to_string()))?;
                                self.emit_decode_stamp(side, prof_ts, base + 10, enable_pdl)?;
                                if use_single_bell && is_sdsa {
                                    let (warm_ptr, warm_bytes) =
                                        self.next_block_prefetch_target(b_idx);
                                    self.aux.moe_merge_wait_prefetch(
                                        side,
                                        self.scratch.moe_gpu_out,
                                        self.bell_ctrl.dev_ptr(),
                                        self.bell_payload.dev_ptr(),
                                        self.scratch.moe_task_cpu_slot,
                                        self.scratch.moe_expert_weights,
                                        layer_seq_ptr,
                                        merge_norm_w,
                                        merge_out,
                                        total_t as u32,
                                        top_k as u32,
                                        exp_lat as u32,
                                        eps,
                                        warm_ptr,
                                        warm_bytes / 4,
                                        enable_pdl,
                                    )?;
                                    self.emit_decode_stamp(side, prof_ts, base + 11, enable_pdl)?;
                                }
                                let _ = self
                                    .emit_mixer_and_optional_shexp_opt(
                                        stream,
                                        block,
                                        batch,
                                        tokens_per_seq,
                                        kv_bucket,
                                        record_gdp_replay,
                                        true,
                                        true,
                                        reuse_x_qx,
                                        stamp_base,
                                        enable_pdl,
                                    )
                                    .map_err(|e| CudaError::InvalidArg(e.to_string()))?;
                                self.emit_decode_stamp(stream, prof_ts, base + 5, enable_pdl)?;
                                self.side_fj.join(stream)?;
                                self.emit_decode_stamp(stream, prof_ts, base + 6, enable_pdl)?;
                                if use_single_bell {
                                    if !is_sdsa {
                                        let (warm_ptr, warm_bytes) =
                                            self.next_block_prefetch_target(b_idx);
                                        self.aux.moe_merge_wait_prefetch(
                                            stream,
                                            self.scratch.moe_gpu_out,
                                            self.bell_ctrl.dev_ptr(),
                                            self.bell_payload.dev_ptr(),
                                            self.scratch.moe_task_cpu_slot,
                                            self.scratch.moe_expert_weights,
                                            layer_seq_ptr,
                                            merge_norm_w,
                                            merge_out,
                                            total_t as u32,
                                            top_k as u32,
                                            exp_lat as u32,
                                            eps,
                                            warm_ptr,
                                            warm_bytes,
                                            enable_pdl,
                                        )?;
                                        self.emit_decode_stamp(
                                            stream,
                                            prof_ts,
                                            base + 7,
                                            enable_pdl,
                                        )?;
                                    }
                                    self.emit_moe_finish_lat_and_write_opt(
                                        stream,
                                        *spec,
                                        m,
                                        total_t,
                                        false,
                                        true,
                                        true,
                                        fuse_lat_norm,
                                        true,
                                        true,
                                        enable_pdl,
                                    )
                                    .map_err(|e| CudaError::InvalidArg(e.to_string()))?;
                                } else {
                                    self.emit_moe_finish_lat_and_write_opt(
                                        stream, *spec, m, total_t, false, true, false, false, true,
                                        true, enable_pdl,
                                    )
                                    .map_err(|e| CudaError::InvalidArg(e.to_string()))?;
                                }
                                self.emit_decode_stamp(stream, prof_ts, base + 8, enable_pdl)?;
                                pend = (
                                    self.scratch.sh_out,
                                    self.scratch.routed_out,
                                    m.ffn_write,
                                    m.ffn_retain,
                                    self.adapters.abl4_slot,
                                    spec.mixer_block as u32,
                                    1,
                                );
                            } else {
                                pend = self
                                    .emit_mixer_and_optional_shexp_opt(
                                        stream,
                                        block,
                                        batch,
                                        tokens_per_seq,
                                        kv_bucket,
                                        record_gdp_replay,
                                        true,
                                        true,
                                        reuse_x_qx,
                                        stamp_base,
                                        enable_pdl,
                                    )
                                    .map_err(|e| CudaError::InvalidArg(e.to_string()))?;
                                self.emit_decode_stamp(stream, prof_ts, base + 8, enable_pdl)?;
                            }
                        }
                        BlockWeightPtrs::Mlp { .. } => {
                            pend = self
                                .emit_mixer_and_optional_shexp_opt(
                                    stream,
                                    block,
                                    batch,
                                    tokens_per_seq,
                                    kv_bucket,
                                    record_gdp_replay,
                                    true,
                                    true,
                                    reuse_x_qx,
                                    stamp_base,
                                    enable_pdl,
                                )
                                .map_err(|e| CudaError::InvalidArg(e.to_string()))?;
                            self.emit_decode_stamp(stream, prof_ts, base + 8, enable_pdl)?;
                        }
                    }
                }
                let tail = self.blocks.len() * 12;
                self.emit_decode_stamp(stream, prof_ts, tail, enable_pdl)?;
                self.emit_readout_and_logits_with_write(
                    stream,
                    total_t,
                    self.scratch.x_attn,
                    self.scratch.logits_f32,
                    pend,
                    use_vhead,
                    true,
                    enable_pdl,
                )
                .map_err(|e| CudaError::InvalidArg(e.to_string()))?;
                self.emit_decode_stamp(stream, prof_ts, tail + 1, enable_pdl)?;
                if record_gdp_replay {
                    for bi in 0..batch {
                        let dst_h =
                            self.scratch.verify_h_finals + (bi * MAX_VERIFY_REPLAY * h * 4) as u64;
                        let src_h = self.scratch.x_attn + (bi * tokens_per_seq * h * 4) as u64;
                        self.rt
                            .copy_dtod_async(dst_h, src_h, tokens_per_seq * h * 4, stream)?;
                    }
                }
                Ok(())
            })?;
            seg_kinds.push(SegmentKind::Normal);
        } else {
            let mut next_block_idx = 0usize;
            let n_blocks = self.blocks.len();

            while next_block_idx < n_blocks {
                let mut found_moe: Option<(usize, Mistral5BlockSpec, MoeWeightPtrs)> = None;
                for (i, block) in self
                    .blocks
                    .iter()
                    .enumerate()
                    .take(n_blocks)
                    .skip(next_block_idx)
                {
                    match block {
                        BlockWeightPtrs::Gdp {
                            spec, moe: Some(m), ..
                        }
                        | BlockWeightPtrs::Sdsa {
                            spec, moe: Some(m), ..
                        } => {
                            found_moe = Some((i, *spec, *m));
                            break;
                        }
                        _ => {}
                    }
                }

                if let Some((moe_b_idx, spec, m)) = found_moe {
                    let start_idx = next_block_idx;
                    seg_graph.capture_segment(&self.rt, self.rt.compute_stream, |stream| {
                        if start_idx == 0 {
                            self.aux
                                .replicate_embd_to_streams(
                                    stream,
                                    self.scratch.embd_bf16,
                                    self.scratch.streams,
                                    total_t as u32,
                                    h as u32,
                                    enable_pdl,
                                )
                                .map_err(|e| CudaError::InvalidArg(e.to_string()))?;
                        }
                        for i in start_idx..moe_b_idx {
                            let base_i = i * 12;
                            self.emit_decode_stamp(stream, prof_ts, base_i, enable_pdl)?;
                            self.emit_block_prefix_and_mixer_reads(
                                stream,
                                &self.blocks[i],
                                total_t,
                                enable_pdl,
                            )
                            .map_err(|e| CudaError::InvalidArg(e.to_string()))?;
                            let _ = self
                                .emit_mixer_and_optional_shexp_opt(
                                    stream,
                                    &self.blocks[i],
                                    batch,
                                    tokens_per_seq,
                                    kv_bucket,
                                    record_gdp_replay,
                                    false,
                                    false,
                                    false,
                                    prof_ts.then_some(base_i),
                                    enable_pdl,
                                )
                                .map_err(|e| CudaError::InvalidArg(e.to_string()))?;
                            self.emit_decode_stamp(stream, prof_ts, base_i + 8, enable_pdl)?;
                        }
                        let moe_base = moe_b_idx * 12;
                        self.emit_decode_stamp(stream, prof_ts, moe_base, enable_pdl)?;
                        self.emit_block_prefix_and_mixer_reads(
                            stream,
                            &self.blocks[moe_b_idx],
                            total_t,
                            enable_pdl,
                        )
                        .map_err(|e| CudaError::InvalidArg(e.to_string()))?;
                        self.emit_moe_router_and_lat_down(
                            stream,
                            spec.layer_idx,
                            &m,
                            total_t,
                            true,
                            enable_pdl,
                        )
                        .map_err(|e| CudaError::InvalidArg(e.to_string()))?;
                        let dst_tk = self.step_params.step_topk_ids
                            + (m.moe_idx * MAX_GRAPH_TOKENS * top_k * 4) as u64;
                        self.rt.copy_dtod_async(
                            dst_tk,
                            self.scratch.moe_expert_ids,
                            total_t * top_k * 4,
                            stream,
                        )?;
                        if !key.hybrid_cold_split {
                            let exp_tab = self.step_params.expert_tables
                                + (m.moe_idx * self.expert_count * 8) as u64;
                            self.kernels.moe_ring(
                                stream,
                                MoeRingParams {
                                    lat: self.scratch.moe_lat,
                                    expert_ids: self.scratch.moe_expert_ids,
                                    weights: self.scratch.moe_expert_weights,
                                    expert_table: exp_tab,
                                    ctrl_dev: self.bell_ctrl.dev_ptr(),
                                    payload_dev: self.bell_payload.dev_ptr(),
                                    task_cpu_slot: self.scratch.moe_task_cpu_slot,
                                    seq_counter_dev: self.step_params.seq_counter,
                                    batch: total_t as u32,
                                    top_k: top_k as u32,
                                    layer: m.moe_idx as u32,
                                    latent_dim: exp_lat as u32,
                                    hidden_dim: exp_ff as u32,
                                    clamp,
                                    ring_even_if_empty: true,
                                    allow_multi_batch: total_t > 1,
                                    dedup_cold: total_t >= 2,
                                    enable_pdl,
                                },
                            )?;
                        }
                        self.emit_decode_stamp(stream, prof_ts, moe_base + 1, enable_pdl)
                    })?;
                    seg_kinds.push(if key.hybrid_cold_split {
                        SegmentKind::MoEHybridMetaEnd { moe_idx: m.moe_idx }
                    } else {
                        SegmentKind::MoERingEnd
                    });

                    seg_graph.capture_segment(&self.rt, self.rt.compute_stream, |stream| {
                        let moe_base = moe_b_idx * 12;
                        let side = self.side_fj.fork(stream)?;
                        self.emit_decode_stamp(side, prof_ts, moe_base + 9, enable_pdl)?;
                        self.emit_moe_vram_grouped_gemv(side, m.moe_idx, total_t, enable_pdl)
                            .map_err(|e| CudaError::InvalidArg(e.to_string()))?;
                        self.emit_decode_stamp(side, prof_ts, moe_base + 10, enable_pdl)?;
                        let _ = self
                            .emit_mixer_and_optional_shexp_opt(
                                stream,
                                &self.blocks[moe_b_idx],
                                batch,
                                tokens_per_seq,
                                kv_bucket,
                                record_gdp_replay,
                                false,
                                false,
                                false,
                                prof_ts.then_some(moe_base),
                                enable_pdl,
                            )
                            .map_err(|e| CudaError::InvalidArg(e.to_string()))?;
                        self.emit_decode_stamp(stream, prof_ts, moe_base + 5, enable_pdl)?;
                        self.side_fj.join(stream)?;
                        self.emit_decode_stamp(stream, prof_ts, moe_base + 6, enable_pdl)?;
                        Ok(())
                    })?;
                    seg_kinds.push(if key.hybrid_cold_split {
                        SegmentKind::MoEHybridOverlapEnd
                    } else {
                        SegmentKind::MoEOverlapEnd
                    });

                    seg_graph.capture_segment(&self.rt, self.rt.compute_stream, |stream| {
                        let moe_base = moe_b_idx * 12;
                        self.emit_decode_stamp(stream, prof_ts, moe_base + 7, enable_pdl)?;
                        self.emit_moe_finish_lat_and_write(
                            stream,
                            spec,
                            &m,
                            total_t,
                            !key.hybrid_cold_split,
                            true,
                            false,
                            enable_pdl,
                        )
                        .map_err(|e| CudaError::InvalidArg(e.to_string()))?;
                        self.emit_decode_stamp(stream, prof_ts, moe_base + 8, enable_pdl)?;
                        Ok(())
                    })?;
                    seg_kinds.push(SegmentKind::Normal);

                    next_block_idx = moe_b_idx + 1;
                } else {
                    let start_idx = next_block_idx;
                    seg_graph.capture_segment(&self.rt, self.rt.compute_stream, |stream| {
                        if start_idx == 0 {
                            self.aux
                                .replicate_embd_to_streams(
                                    stream,
                                    self.scratch.embd_bf16,
                                    self.scratch.streams,
                                    total_t as u32,
                                    h as u32,
                                    enable_pdl,
                                )
                                .map_err(|e| CudaError::InvalidArg(e.to_string()))?;
                        }
                        for i in start_idx..n_blocks {
                            let base_i = i * 12;
                            self.emit_decode_stamp(stream, prof_ts, base_i, enable_pdl)?;
                            self.emit_block_prefix_and_mixer_reads(
                                stream,
                                &self.blocks[i],
                                total_t,
                                enable_pdl,
                            )
                            .map_err(|e| CudaError::InvalidArg(e.to_string()))?;
                            let _ = self
                                .emit_mixer_and_optional_shexp_opt(
                                    stream,
                                    &self.blocks[i],
                                    batch,
                                    tokens_per_seq,
                                    kv_bucket,
                                    record_gdp_replay,
                                    false,
                                    false,
                                    false,
                                    prof_ts.then_some(base_i),
                                    enable_pdl,
                                )
                                .map_err(|e| CudaError::InvalidArg(e.to_string()))?;
                            self.emit_decode_stamp(stream, prof_ts, base_i + 8, enable_pdl)?;
                        }
                        let tail = n_blocks * 12;
                        self.emit_decode_stamp(stream, prof_ts, tail, enable_pdl)?;
                        self.emit_readout_and_logits_opt(
                            stream,
                            total_t,
                            self.scratch.x_attn,
                            self.scratch.logits_f32,
                            use_vhead,
                            true,
                            enable_pdl,
                        )
                        .map_err(|e| CudaError::InvalidArg(e.to_string()))?;
                        self.emit_decode_stamp(stream, prof_ts, tail + 1, enable_pdl)?;
                        if record_gdp_replay {
                            for bi in 0..batch {
                                let dst_h = self.scratch.verify_h_finals
                                    + (bi * MAX_VERIFY_REPLAY * h * 4) as u64;
                                let src_h =
                                    self.scratch.x_attn + (bi * tokens_per_seq * h * 4) as u64;
                                self.rt.copy_dtod_async(
                                    dst_h,
                                    src_h,
                                    tokens_per_seq * h * 4,
                                    stream,
                                )?;
                            }
                        }
                        Ok(())
                    })?;
                    seg_kinds.push(SegmentKind::Normal);
                    next_block_idx = n_blocks;
                }
            }
        }

        self.graphs.insert(
            key,
            CapturedMistral5Graph {
                graph: seg_graph,
                seg_kinds,
            },
        );
        self.graph_capture_count += 1;
        Ok(())
    }

    pub(super) fn capture_draft_chain_graph(
        &mut self,
        key: DraftChainGraphKey,
    ) -> Result<(), ModelError> {
        self.rt.blocking_sync_compute()?;
        self.rt.blocking_sync_side()?;
        self.host_pinned_in_use = false;
        self.mtp_k0_pinned_in_use = false;
        self.adapters.force_adapter_nodes = key.has_adapter;
        let res = self.capture_draft_chain_graph_inner(key);
        self.adapters.force_adapter_nodes = false;
        res
    }

    pub(super) fn capture_draft_chain_graph_inner(
        &mut self,
        key: DraftChainGraphKey,
    ) -> Result<(), ModelError> {
        let DraftChainGraphKey {
            batch,
            depth,
            kv_bucket,
            record_eids,
            use_mtp_bell,
            profile_timestamps,
            has_adapter,
            embed_from_scratch,
        } = key;
        if embed_from_scratch && depth != 1 {
            return Err(ModelError::InvalidConfig(format!(
                "draft_chain embed_from_scratch requires depth == 1, got {depth}"
            )));
        }
        let mtp = self
            .mtp_weights
            .ok_or_else(|| ModelError::InvalidConfig("model has no mtp weights".into()))?;
        let embd_dev = if embed_from_scratch {
            0
        } else {
            self.host_embd.dev_ptr().ok_or_else(|| {
                ModelError::InvalidConfig("host_embd missing device mapping for draft_chain".into())
            })?
        };
        if self.draft_chain_graphs.len() >= 8 {
            let stale: Vec<DraftChainGraphKey> = self
                .draft_chain_graphs
                .keys()
                .copied()
                .filter(|k| {
                    k.batch == batch
                        && k.depth == depth
                        && k.profile_timestamps == profile_timestamps
                        && k.has_adapter == has_adapter
                        && k.embed_from_scratch == embed_from_scratch
                        && k.kv_bucket != kv_bucket
                })
                .collect();
            for k in stale {
                self.draft_chain_graphs.remove(&k);
            }
        }
        let enable_pdl = self.rt.caps().pdl;
        let e = self.m5_config.hidden_size;
        let eps = self.m5_config.rms_eps as f32;
        let exp_lat = self.m5_config.expert_latent_length;
        let exp_ff = self.m5_config.expert_feed_forward_length;
        let top_k = self.m5_config.expert_used_count;
        let clamp = self.m5_config.activation_clamp as f32;
        let mtp_expert_layer = self.m5_config.expert_layer_count;
        let mtp_seq_ptr = self.step_params.layer_seq + (mtp_expert_layer * 4) as u64;
        let proxy_scratch_ok = batch <= MAX_LOGITS_BATCH
            && self.scratch.head_proxy_scratch_bytes
                >= KernelLibrary::mx_screen_top1_scratch_bytes(batch as u32, e as u32);
        let use_proxy_screen_subset = self.draft_head_proxy != 0 && proxy_scratch_ok;
        let use_proxy_screen = !use_proxy_screen_subset && self.head_proxy != 0 && proxy_scratch_ok;
        let use_subset_lm = !use_proxy_screen_subset
            && !use_proxy_screen
            && self.rt.caps().mxfp_block_tc
            && self.output_weight.dtype == DType::MxFp8
            && self.output_weight.cols.is_multiple_of(128)
            && batch <= 8
            && self.scratch.subset_lm_head_scratch_bytes
                >= KernelLibrary::mxfp8_subset_lm_head_argmax_scratch_bytes(batch as u32, e as u32);

        let mut seg_graph = SegmentedCudaGraph::new();
        seg_graph.capture_segment(&self.rt, self.rt.compute_stream, |stream| {
            for step in 0..depth {
                let d_base = step * 8;
                self.emit_draft_stamp(stream, profile_timestamps, d_base, enable_pdl)?;
                let step_pos = self.step_params.draft_chain_pos + (step * MAX_BATCH * 4) as u64;
                let step_kv_len =
                    self.step_params.draft_chain_kv_len + (step * MAX_BATCH * 4) as u64;
                let step_out_toks =
                    self.step_params.draft_chain_tokens + ((step + 1) * batch * 4) as u64;
                let step_out_probs = self.step_params.draft_chain_probs + (step * batch * 4) as u64;
                if embed_from_scratch {
                    self.aux.bf16_to_f32_vec(
                        stream,
                        self.scratch.embd_bf16,
                        self.scratch.x_attn,
                        (batch * e) as u64,
                        enable_pdl,
                    )?;
                } else {
                    self.kernels.embed_gather_dev(
                        stream,
                        EmbedGatherDevParams {
                            table: embd_dev,
                            token_ids: self.step_params.draft_chain_tokens,
                            out: self.scratch.x_attn,
                            token_offset: (step * batch) as u32,
                            num_tokens: batch as u32,
                            hidden_size: e as u32,
                            vocab_size: self.m5_config.vocab_size as u32,
                            table_dtype: DType::Bf16,
                            out_dtype: DType::F32,
                            enable_pdl,
                        },
                    )?;
                }
                self.aux
                    .mtp_concat_rmsnorm(
                        stream,
                        self.scratch.x_attn,
                        self.scratch.mtp_hn,
                        mtp.enorm,
                        mtp.hnorm,
                        self.scratch.mtp_cat,
                        batch as u32,
                        e as u32,
                        eps,
                        enable_pdl,
                    )
                    .map_err(|e| CudaError::InvalidArg(e.to_string()))?;
                self.linear_matrix(
                    stream,
                    self.scratch.mtp_cat,
                    mtp.eh_proj,
                    self.scratch.mtp_x,
                    batch,
                    0,
                    Some(DenseLoraTarget::MtpEhProj),
                    enable_pdl,
                )
                .map_err(|e| CudaError::InvalidArg(e.to_string()))?;
                self.kernels.rmsnorm(
                    stream,
                    RmsNormParams {
                        x: self.scratch.mtp_x,
                        weight: mtp.moe_norm,
                        out: self.scratch.x_routed,
                        residual_in: 0,
                        residual_out: 0,
                        abl_u: 0,
                        abl_scales: 0,
                        rows: batch as u32,
                        hidden_size: e as u32,
                        abl_rank: 0,
                        eps,
                        dtype: DType::F32,
                        enable_pdl,
                    },
                )?;
                if batch <= 8
                    && mtp.moe_router.dtype == DType::Bf16
                    && mtp.moe_lat_down.dtype == DType::Bf16
                    && top_k == 10
                    && (10..=1024).contains(&self.expert_count)
                {
                    self.kernels.moe_router_early_bf16(
                        stream,
                        MoeRouterEarlyBf16Params {
                            x: self.scratch.x_routed,
                            w_bf16: mtp.moe_router.ptr,
                            logits: self.scratch.moe_router_logits,
                            m: batch as u32,
                            num_experts: self.expert_count as u32,
                            hidden_size: e as u32,
                            enable_pdl,
                        },
                    )?;
                    self.kernels.moe_router_latent_top10(
                        stream,
                        MoeRouterLatentTop10Params {
                            logits: self.scratch.moe_router_logits,
                            bias: mtp.moe_router_bias,
                            x: self.scratch.x_routed,
                            w_lat_bf16: mtp.moe_lat_down.ptr,
                            out_ids: self.scratch.moe_expert_ids,
                            out_weights: self.scratch.moe_expert_weights,
                            out_lat: self.scratch.moe_lat,
                            m: batch as u32,
                            num_experts: self.expert_count as u32,
                            top_k: top_k as u32,
                            hidden_size: e as u32,
                            latent_dim: exp_lat as u32,
                            routed_scale: self.m5_config.expert_weights_scale as f32,
                            enable_pdl,
                        },
                    )?;
                } else if batch <= 8
                    && mtp.moe_router.dtype == DType::Bf16
                    && mtp.moe_lat_down.dtype == DType::Bf16
                {
                    let r_side = self.side_fj.fork(stream)?;
                    self.linear_matrix(
                        r_side,
                        self.scratch.x_routed,
                        mtp.moe_lat_down,
                        self.scratch.moe_lat,
                        batch,
                        0,
                        None,
                        enable_pdl,
                    )
                    .map_err(|e| CudaError::InvalidArg(e.to_string()))?;
                    self.linear_matrix(
                        stream,
                        self.scratch.x_routed,
                        mtp.moe_router,
                        self.scratch.moe_router_logits,
                        batch,
                        0,
                        None,
                        enable_pdl,
                    )
                    .map_err(|e| CudaError::InvalidArg(e.to_string()))?;
                    self.kernels.moe_router_sigmoid_top10(
                        stream,
                        MoeRouterSigmoidTop10Params {
                            logits: self.scratch.moe_router_logits,
                            bias: mtp.moe_router_bias,
                            out_ids: self.scratch.moe_expert_ids,
                            out_weights: self.scratch.moe_expert_weights,
                            num_tokens: batch as u32,
                            num_experts: self.expert_count as u32,
                            top_k: top_k as u32,
                            routed_scale: self.m5_config.expert_weights_scale as f32,
                            enable_pdl,
                        },
                    )?;
                    self.side_fj.join(stream)?;
                } else {
                    self.linear_matrix(
                        stream,
                        self.scratch.x_routed,
                        mtp.moe_router,
                        self.scratch.moe_router_logits,
                        batch,
                        0,
                        None,
                        enable_pdl,
                    )
                    .map_err(|e| CudaError::InvalidArg(e.to_string()))?;
                    self.kernels.moe_router_sigmoid_top10(
                        stream,
                        MoeRouterSigmoidTop10Params {
                            logits: self.scratch.moe_router_logits,
                            bias: mtp.moe_router_bias,
                            out_ids: self.scratch.moe_expert_ids,
                            out_weights: self.scratch.moe_expert_weights,
                            num_tokens: batch as u32,
                            num_experts: self.expert_count as u32,
                            top_k: top_k as u32,
                            routed_scale: self.m5_config.expert_weights_scale as f32,
                            enable_pdl,
                        },
                    )?;
                    let reuse_mtp_qx = mtp.moe_router.dtype == DType::MxFp8
                        && mtp.moe_lat_down.dtype == DType::MxFp8
                        && mtp.moe_router.cols == mtp.moe_lat_down.cols
                        && self.can_use_mxfp8_q8_1_decode(batch, mtp.moe_router)
                            == self.can_use_mxfp8_q8_1_decode(batch, mtp.moe_lat_down);
                    self.linear_matrix_opt_reuse(
                        stream,
                        self.scratch.x_routed,
                        mtp.moe_lat_down,
                        self.scratch.moe_lat,
                        batch,
                        0,
                        None,
                        reuse_mtp_qx,
                        enable_pdl,
                    )
                    .map_err(|e| CudaError::InvalidArg(e.to_string()))?;
                }
                if use_mtp_bell {
                    let exp_tab = self.step_params.expert_tables
                        + (mtp_expert_layer * self.expert_count * 8) as u64;
                    self.aux.moe_ring_single_graph(
                        stream,
                        self.scratch.moe_lat,
                        self.scratch.moe_expert_ids,
                        exp_tab,
                        self.bell_ctrl.dev_ptr(),
                        self.bell_payload.dev_ptr(),
                        self.scratch.moe_task_cpu_slot,
                        self.step_params.seq_counter,
                        mtp_seq_ptr,
                        batch as u32,
                        top_k as u32,
                        mtp_expert_layer as u32,
                        exp_lat as u32,
                        exp_ff as u32,
                        clamp,
                        false,
                        batch > 1,
                        self.down_colmajor,
                        enable_pdl,
                    )?;
                }
                self.emit_draft_stamp(stream, profile_timestamps, d_base + 1, enable_pdl)?;
                let side = self.side_fj.fork(stream)?;
                self.emit_draft_stamp(side, profile_timestamps, d_base + 2, enable_pdl)?;
                if !use_mtp_bell {
                    self.rt.memset_async(
                        self.scratch.moe_gpu_out,
                        0,
                        batch * top_k * exp_lat * 4,
                        side,
                    )?;
                }
                self.emit_moe_vram_grouped_gemv(side, mtp_expert_layer, batch, enable_pdl)
                    .map_err(|e| CudaError::InvalidArg(e.to_string()))?;
                self.emit_draft_stamp(side, profile_timestamps, d_base + 3, enable_pdl)?;
                let fuse_mtp_norm = use_mtp_bell && exp_lat <= 1024;
                if use_mtp_bell {
                    self.aux.moe_merge_wait_prefetch(
                        side,
                        self.scratch.moe_gpu_out,
                        self.bell_ctrl.dev_ptr(),
                        self.bell_payload.dev_ptr(),
                        self.scratch.moe_task_cpu_slot,
                        self.scratch.moe_expert_weights,
                        mtp_seq_ptr,
                        if fuse_mtp_norm { mtp.moe_lat_norm } else { 0 },
                        if fuse_mtp_norm {
                            self.scratch.moe_lat_normed
                        } else {
                            self.scratch.moe_lat_sum
                        },
                        batch as u32,
                        top_k as u32,
                        exp_lat as u32,
                        eps,
                        0,
                        0,
                        enable_pdl,
                    )?;
                    self.emit_draft_stamp(side, profile_timestamps, d_base + 4, enable_pdl)?;
                }
                self.kernels.rmsnorm(
                    stream,
                    RmsNormParams {
                        x: self.scratch.mtp_x,
                        weight: mtp.attn_norm,
                        out: self.scratch.x_attn,
                        residual_in: 0,
                        residual_out: 0,
                        abl_u: 0,
                        abl_scales: 0,
                        rows: batch as u32,
                        hidden_size: e as u32,
                        abl_rank: 0,
                        eps,
                        dtype: DType::F32,
                        enable_pdl,
                    },
                )?;
                self.emit_sdsa_compute(
                    stream,
                    0,
                    0,
                    batch,
                    kv_bucket,
                    self.scratch.x_attn,
                    mtp.attn_qkv,
                    mtp.attn_out,
                    mtp.idx_q,
                    mtp.idx_kw,
                    mtp.idx_q_norm,
                    mtp.idx_q_norm_b,
                    mtp.idx_k_norm,
                    mtp.idx_k_norm_b,
                    self.step_params.mtp_block_table,
                    self.step_params.mtp_block_table_stride,
                    step_pos,
                    step_kv_len,
                    if batch > 1 {
                        self.step_params.seq_ids
                    } else {
                        0
                    },
                    self.scratch.w_upd,
                    false,
                    enable_pdl,
                )
                .map_err(|e| CudaError::InvalidArg(e.to_string()))?;
                self.aux
                    .add_rmsnorm(
                        stream,
                        self.scratch.mtp_x,
                        self.scratch.w_upd,
                        mtp.ffn_norm,
                        self.scratch.mtp_res,
                        self.scratch.x_ffn,
                        batch as u32,
                        e as u32,
                        eps,
                        enable_pdl,
                    )
                    .map_err(|e| CudaError::InvalidArg(e.to_string()))?;
                self.emit_shared_expert(
                    stream,
                    0,
                    batch,
                    self.scratch.x_ffn,
                    mtp.shexp_up,
                    mtp.shexp_down,
                    self.scratch.sh_out,
                    false,
                    enable_pdl,
                )
                .map_err(|e| CudaError::InvalidArg(e.to_string()))?;
                self.emit_draft_stamp(stream, profile_timestamps, d_base + 5, enable_pdl)?;
                self.side_fj.join(stream)?;
                if record_eids {
                    let dst_eids =
                        self.step_params.draft_chain_eids + (step * batch * top_k * 4) as u64;
                    self.rt.copy_dtod_async(
                        dst_eids,
                        self.scratch.moe_expert_ids,
                        batch * top_k * 4,
                        stream,
                    )?;
                }
                if !use_mtp_bell {
                    self.kernels.moe_merge(
                        stream,
                        MoeMergeParams {
                            gpu_out: self.scratch.moe_gpu_out,
                            ctrl_dev: self.bell_ctrl.dev_ptr(),
                            payload_dev: self.bell_payload.dev_ptr(),
                            task_cpu_slot: 0,
                            task_weights: 0,
                            lat_sum_out: self.scratch.moe_lat_sum,
                            batch: batch as u32,
                            top_k: top_k as u32,
                            latent_dim: exp_lat as u32,
                            enable_pdl,
                        },
                    )?;
                }
                if !fuse_mtp_norm {
                    self.kernels.latent_combine(
                        stream,
                        LatentCombineParams {
                            inputs: self.scratch.moe_lat_sum,
                            weights: 0,
                            norm_weight: mtp.moe_lat_norm,
                            out: self.scratch.moe_lat_normed,
                            out_bf16: 0,
                            rows: batch as u32,
                            num_items: 1,
                            cols: exp_lat as u32,
                            eps,
                            enable_pdl,
                        },
                    )?;
                }
                self.linear_matrix(
                    stream,
                    self.scratch.moe_lat_normed,
                    mtp.moe_lat_up,
                    self.scratch.routed_out,
                    batch,
                    0,
                    None,
                    enable_pdl,
                )
                .map_err(|e| CudaError::InvalidArg(e.to_string()))?;
                self.aux
                    .add3_rmsnorm(
                        stream,
                        self.scratch.mtp_res,
                        self.scratch.sh_out,
                        self.scratch.routed_out,
                        mtp.norm,
                        self.scratch.mtp_hn,
                        batch as u32,
                        e as u32,
                        eps,
                        enable_pdl,
                    )
                    .map_err(|e| CudaError::InvalidArg(e.to_string()))?;
                self.emit_draft_stamp(stream, profile_timestamps, d_base + 6, enable_pdl)?;
                if use_proxy_screen_subset {
                    self.kernels.mx_screen_top1_subset(
                        stream,
                        MxScreenTop1SubsetParams {
                            w_mxfp8: self.output_weight.ptr,
                            proxy_buf: self.draft_head_proxy,
                            vocab_ids: self.step_params.draft_vocab_ids,
                            x: self.scratch.mtp_hn,
                            scratch: self.scratch.head_proxy_scratch,
                            scratch_bytes: self.scratch.head_proxy_scratch_bytes,
                            out_token_ids: step_out_toks,
                            out_values: 0,
                            out_probs: step_out_probs,
                            m: batch as u32,
                            vocab: self.draft_vocab.v_sub() as u32,
                            full_vocab: self.m5_config.vocab_size as u32,
                            k: e as u32,
                            enable_pdl,
                        },
                    )?;
                } else if use_proxy_screen {
                    self.kernels.mx_screen_top1(
                        stream,
                        MxScreenTop1Params {
                            w_mxfp8: self.output_weight.ptr,
                            proxy_buf: self.head_proxy,
                            x: self.scratch.mtp_hn,
                            scratch: self.scratch.head_proxy_scratch,
                            scratch_bytes: self.scratch.head_proxy_scratch_bytes,
                            out_token_ids: step_out_toks,
                            out_values: 0,
                            out_probs: step_out_probs,
                            m: batch as u32,
                            vocab: self.m5_config.vocab_size as u32,
                            k: e as u32,
                            enable_pdl,
                        },
                    )?;
                } else if use_subset_lm {
                    self.kernels.mxfp8_subset_lm_head_argmax(
                        stream,
                        MxFp8SubsetLmHeadArgmaxParams {
                            x: self.scratch.mtp_hn,
                            w: self.output_weight.ptr,
                            vocab_ids: self.step_params.draft_vocab_ids,
                            out_token_ids: step_out_toks,
                            out_values: 0,
                            scratch: self.scratch.subset_lm_head_scratch,
                            scratch_bytes: self.scratch.subset_lm_head_scratch_bytes,
                            m: batch as u32,
                            v_sub: self.draft_vocab.v_sub() as u32,
                            full_vocab: self.m5_config.vocab_size as u32,
                            k: e as u32,
                            enable_pdl,
                        },
                    )?;
                } else {
                    self.linear_mxfp8(
                        stream,
                        self.scratch.mtp_hn,
                        self.output_weight,
                        self.scratch.logits_f32,
                        batch,
                        enable_pdl,
                    )
                    .map_err(|e| CudaError::InvalidArg(e.to_string()))?;
                    self.aux
                        .argmax_pmax_f32(
                            stream,
                            self.scratch.logits_f32,
                            step_out_toks,
                            step_out_probs,
                            batch as u32,
                            self.m5_config.vocab_size as u32,
                            enable_pdl,
                        )
                        .map_err(|e| CudaError::InvalidArg(e.to_string()))?;
                }
                self.emit_draft_stamp(stream, profile_timestamps, d_base + 7, enable_pdl)?;
            }
            Ok(())
        })?;
        self.draft_chain_graphs.insert(key, seg_graph);
        self.graph_capture_count += 1;
        Ok(())
    }
}
