use super::{
    DraftChainGraphKey, MAX_BATCH, MAX_DRAFT_CHAIN_DEPTH, MAX_LOGITS_BATCH, MAX_VERIFY_REPLAY,
    Mistral5Model,
};
use crate::common::MatrixWeightPtr;
use crate::common::spec::SpeculativeDrafter;
use crate::{Mistral5MtpOutput, ModelError};
use caldera_cuda::{
    CU_STREAM_WAIT_VALUE_EQ, CuDevicePtr, EmbedGatherDevParams, KernelLibrary, LatentCombineParams,
    MoeMergeParams, MoeRingParams, MoeRouterEarlyBf16Params, MoeRouterLatentTop10Params,
    MoeRouterSigmoidTop10Params, MxHeadProxyPackSubsetParams, MxScreenTop1Params,
    MxScreenTop1SubsetParams, RmsNormParams, SdsaIdxPrepareParams, SdsaKvStoreParams,
};
use caldera_formats::DenseLoraTarget;
use caldera_hal::DType;
use std::sync::Arc;
use std::time::Instant;

pub type AdaptiveMtpDraftResult = (Vec<(u32, f32)>, Option<f64>);

pub struct MtpDrafter<'m> {
    model: &'m mut Mistral5Model,
}

impl<'m> MtpDrafter<'m> {
    pub fn new(model: &'m mut Mistral5Model) -> Self {
        Self { model }
    }
}

impl SpeculativeDrafter for MtpDrafter<'_> {
    fn max_draft_depth(&self) -> usize {
        MAX_DRAFT_CHAIN_DEPTH
    }

    fn draft_greedy_with_conf(
        &mut self,
        seq_slot: usize,
        start_token: u32,
        depth: usize,
    ) -> Result<Vec<(u32, f32)>, ModelError> {
        self.model
            .draft_mtp_greedy_with_conf(seq_slot, start_token, depth)
    }

    fn commit_accepted(&mut self, seq_slot: usize, target_draft_len: usize) {
        self.model.commit_mtp(seq_slot, target_draft_len);
    }

    fn observe_tokens(&mut self, tokens: &[u32]) {
        self.model.observe_draft_vocab_tokens(tokens);
    }
}

impl Mistral5Model {
    pub fn commit_mtp_k0_gpu(
        &mut self,
        seq_slot: usize,
        target_mtp_len: usize,
        token: u32,
    ) -> Result<(), ModelError> {
        self.ensure_not_demoted()?;
        let t_c = Instant::now();
        self.phase_profile.mtp_commit_calls += 1;
        if seq_slot >= MAX_BATCH {
            return Err(ModelError::InvalidConfig("invalid seq_slot".into()));
        }
        self.rt.bind_current_thread()?;
        self.flush_pending_verify_routing()?;
        let cur_mtp_pos = self.seq_states[seq_slot].mtp_pos;
        if target_mtp_len <= cur_mtp_pos {
            self.commit_mtp(seq_slot, target_mtp_len);
            self.phase_profile.mtp_commit_ns += t_c.elapsed().as_nanos() as u64;
            return Ok(());
        }
        let h = self.m5_config.hidden_size;
        let h_dev = self.scratch.verify_h_finals + (seq_slot * MAX_VERIFY_REPLAY * h * 4) as u64;
        self.write_mtp_cache_batch_gpu(seq_slot, &[token], h_dev)?;
        self.phase_profile.mtp_commit_ns += t_c.elapsed().as_nanos() as u64;
        Ok(())
    }

    pub fn commit_mtp_tok0_from_last_h(
        &mut self,
        seq_slot: usize,
        target_mtp_len: usize,
        token: u32,
    ) -> Result<bool, ModelError> {
        self.ensure_not_demoted()?;
        let t_c = Instant::now();
        self.phase_profile.mtp_commit_calls += 1;
        if seq_slot >= MAX_BATCH {
            return Err(ModelError::InvalidConfig("invalid seq_slot".into()));
        }
        self.rt.bind_current_thread()?;
        self.flush_pending_verify_routing()?;
        let cur_mtp_pos = self.seq_states[seq_slot].mtp_pos;
        if target_mtp_len <= cur_mtp_pos {
            self.commit_mtp(seq_slot, target_mtp_len);
            self.phase_profile.mtp_commit_ns += t_c.elapsed().as_nanos() as u64;
            return Ok(true);
        }
        if target_mtp_len != cur_mtp_pos + 1 || !self.seq_states[seq_slot].has_last_h {
            return Ok(false);
        }
        let h_dev = self.seq_states[seq_slot].last_h_final;
        self.write_mtp_cache_batch_gpu(seq_slot, &[token], h_dev)?;
        self.phase_profile.mtp_commit_ns += t_c.elapsed().as_nanos() as u64;
        Ok(true)
    }

    pub fn draft_mtp(
        &mut self,
        seq_slot: usize,
        start_tok: u32,
        depth: usize,
    ) -> Result<Mistral5MtpOutput, ModelError> {
        let (mut outs, _) =
            self.draft_mtp_batch_inner(&[(seq_slot, start_tok)], depth, true, false, false, None)?;
        Ok(outs.remove(0))
    }

    pub fn draft_mtp_greedy(
        &mut self,
        seq_slot: usize,
        start_tok: u32,
        depth: usize,
    ) -> Result<Vec<u32>, ModelError> {
        let (mut outs, _) =
            self.draft_mtp_batch_inner(&[(seq_slot, start_tok)], depth, false, false, false, None)?;
        Ok(outs.remove(0).draft_tokens)
    }

    pub fn draft_mtp_greedy_with_conf(
        &mut self,
        seq_slot: usize,
        start_tok: u32,
        depth: usize,
    ) -> Result<Vec<(u32, f32)>, ModelError> {
        let (mut outs, mut probs) =
            self.draft_mtp_batch_inner(&[(seq_slot, start_tok)], depth, false, false, false, None)?;
        let toks = outs.remove(0).draft_tokens;
        let ps = probs.remove(0);
        Ok(toks.into_iter().zip(ps).collect())
    }

    pub fn draft_mtp_continue_greedy_with_conf(
        &mut self,
        seq_slot: usize,
        prev_tok: u32,
    ) -> Result<(u32, f32), ModelError> {
        let (mut outs, mut probs) =
            self.draft_mtp_batch_inner(&[(seq_slot, prev_tok)], 1, false, true, false, None)?;
        let tok = outs.remove(0).draft_tokens[0];
        let p = probs.remove(0)[0];
        Ok((tok, p))
    }

    pub fn draft_mtp_adaptive_greedy_with_conf<F>(
        &mut self,
        seq_slot: usize,
        start_tok: u32,
        initial_depth: usize,
        max_k: usize,
        mut should_extend: F,
    ) -> Result<AdaptiveMtpDraftResult, ModelError>
    where
        F: FnMut(&[(u32, f32)]) -> bool,
    {
        self.ensure_not_demoted()?;
        let init_d = initial_depth.clamp(1, max_k.max(1));
        if max_k == 0 {
            return Ok((Vec::new(), None));
        }
        let mtp_expert_layer = self.m5_config.expert_layer_count;
        let mut bell_window =
            if !(self.all_on_card || self.expert_cache.is_layer_all_resident(mtp_expert_layer)) {
                self.bell.as_ref().map(|b| b.enter_active_window())
            } else {
                None
            };
        let top_k = self.m5_config.expert_used_count;
        let mut deferred_eids = Vec::with_capacity(max_k * top_k);

        let t_init = Instant::now();
        let (mut outs, mut probs) = self.draft_mtp_batch_inner(
            &[(seq_slot, start_tok)],
            init_d,
            false,
            false,
            bell_window.is_some(),
            Some(&mut deferred_eids),
        )?;
        let init_elapsed_ms = t_init.elapsed().as_secs_f64() * 1000.0;
        let mut pairs: Vec<(u32, f32)> = outs
            .remove(0)
            .draft_tokens
            .into_iter()
            .zip(probs.remove(0))
            .collect();

        let mut cont_ms_sum = 0.0f64;
        let mut cont_cnt = 0u32;
        while pairs.len() < max_k && should_extend(&pairs) {
            if bell_window.is_none()
                && !(self.all_on_card || self.expert_cache.is_layer_all_resident(mtp_expert_layer))
            {
                bell_window = self.bell.as_ref().map(|b| b.enter_active_window());
            }
            let prev_tok = pairs.last().unwrap().0;
            let t_c = Instant::now();
            match self.draft_mtp_batch_inner(
                &[(seq_slot, prev_tok)],
                1,
                false,
                true,
                bell_window.is_some(),
                Some(&mut deferred_eids),
            ) {
                Ok((mut c_outs, mut c_probs)) => {
                    cont_ms_sum += t_c.elapsed().as_secs_f64() * 1000.0;
                    cont_cnt += 1;
                    let tok = c_outs.remove(0).draft_tokens[0];
                    let p = c_probs.remove(0)[0];
                    pairs.push((tok, p));
                }
                Err(_) => break,
            }
        }
        drop(bell_window);

        let mtp_all_on_card_now =
            self.all_on_card || self.expert_cache.is_layer_all_resident(mtp_expert_layer);
        if !mtp_all_on_card_now && !deferred_eids.is_empty() {
            let inflight_promo_ops: usize =
                self.in_flight_promotions.iter().map(|b| b.ops.len()).sum();
            if mtp_expert_layer < self.expert_cache.num_layers() && inflight_promo_ops < 48 {
                let t_h2d = Instant::now();
                let budget = 16usize.min(48usize.saturating_sub(inflight_promo_ops));
                let _ = self.expert_cache.record_decode_layer_async_capped(
                    mtp_expert_layer,
                    &deferred_eids,
                    budget,
                )?;
                let queued = self.expert_cache.drain_pending_promotions();
                self.schedule_async_promotions(queued)?;
                self.phase_profile.mtp_draft_h2d_ns += t_h2d.elapsed().as_nanos() as u64;
            }
        }

        let step_ms = if cont_cnt > 0 {
            Some(cont_ms_sum / (cont_cnt as f64))
        } else if init_d >= 2 {
            Some(init_elapsed_ms / (init_d as f64))
        } else {
            None
        };
        Ok((pairs, step_ms))
    }

    pub fn draft_mtp_batch_greedy(
        &mut self,
        items: &[(usize, u32)],
        depth: usize,
    ) -> Result<Vec<Vec<u32>>, ModelError> {
        let (outs, _) = self.draft_mtp_batch_inner(items, depth, false, false, false, None)?;
        Ok(outs.into_iter().map(|o| o.draft_tokens).collect())
    }

    pub fn draft_mtp_batch_greedy_with_conf(
        &mut self,
        items: &[(usize, u32)],
        depth: usize,
    ) -> Result<Vec<Vec<(u32, f32)>>, ModelError> {
        let (outs, probs) = self.draft_mtp_batch_inner(items, depth, false, false, false, None)?;
        Ok(outs
            .into_iter()
            .zip(probs)
            .map(|(o, ps)| o.draft_tokens.into_iter().zip(ps).collect())
            .collect())
    }

    pub(super) fn draft_mtp_batch_inner(
        &mut self,
        items: &[(usize, u32)],
        depth: usize,
        collect_outputs: bool,
        continue_chain: bool,
        external_bell_window: bool,
        defer_promo_eids: Option<&mut Vec<usize>>,
    ) -> Result<(Vec<Mistral5MtpOutput>, Vec<Vec<f32>>), ModelError> {
        self.ensure_not_demoted()?;
        let mtp = self
            .mtp_weights
            .ok_or_else(|| ModelError::InvalidConfig("model has no mtp weights".into()))?;
        if items.is_empty() || items.len() > MAX_BATCH {
            return Err(ModelError::InvalidConfig(format!(
                "draft_mtp requires 1..={MAX_BATCH} items, got {}",
                items.len()
            )));
        }
        if items.len() == 2 && items[0].0 == items[1].0 {
            return Err(ModelError::InvalidConfig(
                "draft_mtp_batch items must reference distinct seq slots".into(),
            ));
        }
        for &(seq_slot, _) in items {
            if seq_slot >= MAX_BATCH || !self.seq_states[seq_slot].has_last_h {
                return Err(ModelError::InvalidConfig(
                    "draft_mtp requires a sequence with valid last_h_final".into(),
                ));
            }
        }
        if !continue_chain {
            self.rt.bind_current_thread()?;
            self.poll_and_sync_promotions(false)?;
            self.flush_pending_verify_routing()?;
            for &(_, start_tok) in items {
                self.draft_vocab.observe_token(start_tok);
            }
            for b in 0..2 {
                if self.bell_scatter_in_use[b] {
                    self.bell_scatter_ev[b].synchronize()?;
                    self.bell_scatter_in_use[b] = false;
                }
            }
        } else if !external_bell_window {
            self.rt.bind_current_thread()?;
        }
        self.verify_logits_rows = 0;
        self.phase_profile.mtp_draft_calls += 1;

        let batch = items.len();
        if depth == 0 {
            return Ok((
                (0..batch)
                    .map(|_| Mistral5MtpOutput {
                        draft_tokens: Vec::new(),
                        logits_per_step: Vec::new(),
                        h_final_per_step: Vec::new(),
                    })
                    .collect(),
                (0..batch).map(|_| Vec::new()).collect(),
            ));
        }
        let stream = self.rt.compute_stream;
        let enable_pdl = self.rt.caps().pdl;
        let e = self.m5_config.hidden_size;
        let eps = self.m5_config.rms_eps as f32;
        let exp_lat = self.m5_config.expert_latent_length;
        let exp_ff = self.m5_config.expert_feed_forward_length;
        let top_k = self.m5_config.expert_used_count;
        let clamp = self.m5_config.activation_clamp as f32;
        let mtp_expert_layer = self.m5_config.expert_layer_count;

        if self.mtp_promo_in_use {
            self.mtp_promo_ev.stream_wait(stream)?;
        }
        if self.mtp_tab_dirty {
            if let Some(row) = self.expert_cache.layer_vram_table(mtp_expert_layer) {
                let bytes = row.len() * 8;
                self.mtp_tab_host.as_mut_slice::<u64>()[..row.len()].copy_from_slice(row);
                let exp_tab = self.step_params.expert_tables
                    + (mtp_expert_layer * self.expert_count * 8) as u64;
                self.rt
                    .copy_htod_pinned_async(exp_tab, &self.mtp_tab_host, 0, bytes, stream)?;
            }
            self.mtp_tab_dirty = false;
        }

        let mut cur_toks = [0u32; MAX_BATCH];
        let mut seq_slots = [0usize; MAX_BATCH];
        for (bi, &(seq_slot, start_tok)) in items.iter().enumerate() {
            cur_toks[bi] = start_tok;
            seq_slots[bi] = seq_slot;
            if !continue_chain {
                self.rt.copy_dtod_async(
                    self.scratch.mtp_hn + (bi * e * 4) as u64,
                    self.seq_states[seq_slot].last_h_final,
                    e * 4,
                    stream,
                )?;
            }
        }

        let mut draft_tokens: Vec<Vec<u32>> =
            (0..batch).map(|_| Vec::with_capacity(depth)).collect();
        let mut draft_probs: Vec<Vec<f32>> =
            (0..batch).map(|_| Vec::with_capacity(depth)).collect();
        let mut logits_per_step: Vec<Vec<Vec<f32>>> = (0..batch)
            .map(|_| Vec::with_capacity(if collect_outputs { depth } else { 0 }))
            .collect();
        let mut h_final_per_step: Vec<Vec<Vec<f32>>> = (0..batch)
            .map(|_| Vec::with_capacity(if collect_outputs { depth } else { 0 }))
            .collect();
        let mut all_draft_eids = Vec::with_capacity(depth * batch * top_k);

        let (rb_val_off, _, rb_mtp_eids_off, _, _, rb_draft_stamps_off, _) =
            Self::readback_layout_offsets(self.blocks.len(), self.n_moe, top_k);
        let exp_tab =
            self.step_params.expert_tables + (mtp_expert_layer * self.expert_count * 8) as u64;
        let gpu_only_mtp = !collect_outputs;
        let use_draft_chain =
            gpu_only_mtp && !self.profile_gpu_phases && self.host_embd.dev_ptr().is_some();
        let use_demand_draft_graph =
            gpu_only_mtp && !self.profile_gpu_phases && self.host_embd.dev_ptr().is_none();
        let bell_done_seq_dev = self.bell_ctrl.dev_ptr() + 4;

        if batch > 1 && self.last_seq_ids_shape != Some((batch, 1)) {
            {
                let scalars = self.mtp_draft_scalars_host.as_u32_mut();
                for bi in 0..batch {
                    scalars[40 + bi] = bi as u32;
                }
            }
            self.rt.copy_htod_pinned_async(
                self.step_params.seq_ids,
                &self.mtp_draft_scalars_host,
                40 * 4,
                batch * 4,
                stream,
            )?;
            self.last_seq_ids_shape = Some((batch, 1));
        }

        if self.draft_vocab.dirty_dyn && self.draft_vocab.dyn_cap > 0 {
            let dyn_ids = self.draft_vocab.dyn_slice();
            let bytes = dyn_ids.len() * 4;
            self.draft_vocab_dyn_host.as_u32_mut()[..dyn_ids.len()].copy_from_slice(dyn_ids);
            let dst = self.step_params.draft_vocab_ids + (self.draft_vocab.base_len * 4) as u64;
            self.rt
                .copy_htod_pinned_async(dst, &self.draft_vocab_dyn_host, 0, bytes, stream)?;
            if self.draft_head_proxy != 0 {
                let row_offset = self.draft_vocab.base_len & !15usize;
                let row_count = self.draft_vocab.v_sub().saturating_sub(row_offset);
                if row_count > 0 {
                    self.kernels.mx_head_proxy_pack_subset(
                        stream,
                        MxHeadProxyPackSubsetParams {
                            head_mxfp8: self.output_weight.ptr,
                            vocab_ids: self.step_params.draft_vocab_ids,
                            proxy_buf: self.draft_head_proxy,
                            row_offset: row_offset as u32,
                            row_count: row_count as u32,
                            total_rows: self.draft_vocab.v_sub() as u32,
                            full_vocab: self.m5_config.vocab_size as u32,
                            k: e as u32,
                            enable_pdl,
                        },
                    )?;
                }
            }
            self.draft_vocab.dirty_dyn = false;
        }

        if use_draft_chain {
            let mut done = 0usize;
            while done < depth {
                let step_depth = (depth - done).min(MAX_DRAFT_CHAIN_DEPTH);
                self.phase_profile.mtp_draft_steps += step_depth as u64;
                let t_mtp_step = Instant::now();
                let mut page_counts = [0usize; MAX_BATCH];
                let mut max_end_kv = 0usize;
                for bi in 0..batch {
                    let seq_slot = seq_slots[bi];
                    let start_mtp_pos = self.seq_states[seq_slot].mtp_pos;
                    let end_kv_len = start_mtp_pos + step_depth;
                    self.ensure_mtp_pages(seq_slot, end_kv_len)?;
                    page_counts[bi] = self.seq_states[seq_slot].mtp_block_table.len();
                    let scalars = self.mtp_draft_scalars_host.as_u32_mut();
                    for s in 0..step_depth {
                        scalars[s * MAX_BATCH + bi] = (start_mtp_pos + s) as u32;
                        scalars[16 + s * MAX_BATCH + bi] = (start_mtp_pos + s + 1) as u32;
                    }
                    scalars[32 + bi] = cur_toks[bi];
                    max_end_kv = max_end_kv.max(end_kv_len);
                }
                let mtp_all_on_card =
                    self.all_on_card || self.expert_cache.is_layer_all_resident(mtp_expert_layer);
                let record_eids = !mtp_all_on_card;
                let use_mtp_bell = !mtp_all_on_card && self.bell.is_some();
                self.rt.copy_htod_pinned_async(
                    self.step_params.draft_chain_pos,
                    &self.mtp_draft_scalars_host,
                    0,
                    step_depth * MAX_BATCH * 4,
                    stream,
                )?;
                self.rt.copy_htod_pinned_async(
                    self.step_params.draft_chain_kv_len,
                    &self.mtp_draft_scalars_host,
                    16 * 4,
                    step_depth * MAX_BATCH * 4,
                    stream,
                )?;
                self.rt.copy_htod_pinned_async(
                    self.step_params.draft_chain_tokens,
                    &self.mtp_draft_scalars_host,
                    32 * 4,
                    batch * 4,
                    stream,
                )?;
                let mtp_bt_key = (batch, seq_slots, page_counts);
                if self.last_mtp_bt_state != Some(mtp_bt_key) {
                    let stride = self.step_params.mtp_block_table_stride;
                    for (bi, &seq_slot) in seq_slots.iter().enumerate().take(batch) {
                        let mtp_bt = &self.seq_states[seq_slot].mtp_block_table;
                        if !mtp_bt.is_empty() {
                            let u32_off = (MAX_BATCH + bi) * stride;
                            self.mtp_bt_host.as_u32_mut()[u32_off..u32_off + mtp_bt.len()]
                                .copy_from_slice(mtp_bt);
                            let dst = self.step_params.mtp_block_table + (bi * stride * 4) as u64;
                            self.rt.copy_htod_pinned_async(
                                dst,
                                &self.mtp_bt_host,
                                u32_off * 4,
                                mtp_bt.len() * 4,
                                stream,
                            )?;
                        }
                    }
                    self.last_mtp_bt_state = Some(mtp_bt_key);
                }
                let max_ctx = self.m5_config.context_length.max(256);
                let min_kv_bucket = self.m5_config.idx_top_k.min(max_ctx).max(256);
                let kv_bucket = super::decode::sdsa_kv_bucket(max_end_kv, min_kv_bucket, max_ctx);
                let prof_ts = self.profile_timestamps;
                let has_adapter = self.adapters.lora_active;
                let gkey = DraftChainGraphKey {
                    batch,
                    depth: step_depth,
                    kv_bucket,
                    record_eids,
                    use_mtp_bell,
                    profile_timestamps: prof_ts,
                    has_adapter,
                    embed_from_scratch: false,
                };
                if !self.draft_chain_graphs.contains_key(&gkey) {
                    self.capture_draft_chain_graph(gkey)?;
                }
                if use_mtp_bell {
                    self.mtp_draft_scalars_host.as_u32_mut()[48] = self.bell_seq;
                    self.rt.copy_htod_pinned_async(
                        self.step_params.seq_counter,
                        &self.mtp_draft_scalars_host,
                        48 * 4,
                        4,
                        stream,
                    )?;
                }
                let _mtp_bell_window = if use_mtp_bell && !external_bell_window {
                    self.bell.as_ref().map(|b| b.enter_active_window())
                } else {
                    None
                };
                let proxy_scratch_ok = batch <= MAX_LOGITS_BATCH
                    && self.scratch.head_proxy_scratch_bytes
                        >= KernelLibrary::mx_screen_top1_scratch_bytes(batch as u32, e as u32);
                let use_proxy_screen_subset = self.draft_head_proxy != 0 && proxy_scratch_ok;
                let use_proxy_screen_head =
                    !use_proxy_screen_subset && self.head_proxy != 0 && proxy_scratch_ok;
                let use_subset_lm_head = !use_proxy_screen_subset
                    && !use_proxy_screen_head
                    && self.rt.caps().mxfp_block_tc
                    && self.output_weight.dtype == DType::MxFp8
                    && self.output_weight.cols.is_multiple_of(128)
                    && batch <= 8
                    && self.scratch.subset_lm_head_scratch_bytes
                        >= KernelLibrary::mxfp8_subset_lm_head_argmax_scratch_bytes(
                            batch as u32,
                            e as u32,
                        );
                let draft_head_mode = if use_proxy_screen_subset {
                    "mx_screen_top1_subset"
                } else if use_proxy_screen_head {
                    "mx_screen_top1"
                } else if use_subset_lm_head {
                    "subset_mxfp8"
                } else {
                    "full_mxfp8"
                };
                let has_chain_probs =
                    use_proxy_screen_subset || use_proxy_screen_head || !use_subset_lm_head;
                self.draft_chain_graphs[&gkey].launch_segment(0, stream)?;
                let rt = Arc::clone(&self.rt);
                rt.copy_dtoh_pinned_async(
                    &mut self.decode_readback_host,
                    0,
                    self.step_params.draft_chain_tokens + (batch * 4) as u64,
                    step_depth * batch * 4,
                    stream,
                )?;
                if has_chain_probs {
                    rt.copy_dtoh_pinned_async(
                        &mut self.decode_readback_host,
                        rb_val_off,
                        self.step_params.draft_chain_probs,
                        step_depth * batch * 4,
                        stream,
                    )?;
                }
                if record_eids {
                    rt.copy_dtoh_pinned_async(
                        &mut self.decode_readback_host,
                        rb_mtp_eids_off,
                        self.step_params.draft_chain_eids,
                        step_depth * batch * top_k * 4,
                        stream,
                    )?;
                }
                if prof_ts {
                    rt.copy_dtoh_pinned_async(
                        &mut self.decode_readback_host,
                        rb_draft_stamps_off,
                        self.step_params.draft_stamps_dev,
                        step_depth * 8 * 8,
                        stream,
                    )?;
                }
                self.decode_done_ev.record(stream)?;
                self.decode_done_ev.synchronize()?;
                drop(_mtp_bell_window);
                if use_mtp_bell && let Some(ref bell) = self.bell {
                    self.bell_seq = bell.doorbell_seq();
                }
                self.host_pinned_in_use = false;
                self.mtp_k0_pinned_in_use = false;
                self.phase_profile.mtp_draft_compute_ns += t_mtp_step.elapsed().as_nanos() as u64;
                if prof_ts {
                    let stamps_u64_off = rb_draft_stamps_off / 8;
                    let stamps_copy: Vec<u64> = self.decode_readback_host.as_slice::<u64>()
                        [stamps_u64_off..stamps_u64_off + step_depth * 8]
                        .to_vec();
                    self.record_draft_timestamps(step_depth, &stamps_copy, draft_head_mode);
                }

                if record_eids {
                    let eids_u32_off = rb_mtp_eids_off / 4;
                    let eids_slice = &self.decode_readback_host.as_u32_slice()
                        [eids_u32_off..eids_u32_off + step_depth * batch * top_k];
                    for &eid in eids_slice {
                        all_draft_eids.push(eid as usize);
                    }
                }
                let rb_u32 = self.decode_readback_host.as_u32_slice();
                let rb_f32 = self.decode_readback_host.as_f32_slice();
                let val_f32_off = rb_val_off / 4;
                for s in 0..step_depth {
                    for bi in 0..batch {
                        let best_id = rb_u32[s * batch + bi];
                        let prob = if has_chain_probs {
                            rb_f32[val_f32_off + s * batch + bi]
                        } else {
                            1.0
                        };
                        draft_tokens[bi].push(best_id);
                        draft_probs[bi].push(prob);
                        cur_toks[bi] = best_id;
                    }
                }
                for &seq_slot in seq_slots.iter().take(batch) {
                    self.seq_states[seq_slot].mtp_pos += step_depth;
                }
                done += step_depth;
            }
        } else if use_demand_draft_graph {
            let mut mtp_bell_window = None;
            let max_ctx = self.m5_config.context_length.max(256);
            let min_kv_bucket = self.m5_config.idx_top_k.min(max_ctx).max(256);
            let prof_ts = self.profile_timestamps;
            let has_adapter = self.adapters.lora_active;
            let proxy_scratch_ok = batch <= MAX_LOGITS_BATCH
                && self.scratch.head_proxy_scratch_bytes
                    >= KernelLibrary::mx_screen_top1_scratch_bytes(batch as u32, e as u32);
            let use_proxy_screen_subset = self.draft_head_proxy != 0 && proxy_scratch_ok;
            let use_proxy_screen_head =
                !use_proxy_screen_subset && self.head_proxy != 0 && proxy_scratch_ok;
            let use_subset_lm_head = !use_proxy_screen_subset
                && !use_proxy_screen_head
                && self.rt.caps().mxfp_block_tc
                && self.output_weight.dtype == DType::MxFp8
                && self.output_weight.cols.is_multiple_of(128)
                && batch <= 8
                && self.scratch.subset_lm_head_scratch_bytes
                    >= KernelLibrary::mxfp8_subset_lm_head_argmax_scratch_bytes(
                        batch as u32,
                        e as u32,
                    );
            let draft_head_mode = if use_proxy_screen_subset {
                "mx_screen_top1_subset"
            } else if use_proxy_screen_head {
                "mx_screen_top1"
            } else if use_subset_lm_head {
                "subset_mxfp8"
            } else {
                "full_mxfp8"
            };
            let has_chain_probs =
                use_proxy_screen_subset || use_proxy_screen_head || !use_subset_lm_head;

            for _ in 0..depth {
                self.phase_profile.mtp_draft_steps += 1;
                let t_mtp_step = Instant::now();
                if self.mtp_k0_pinned_in_use || self.host_pinned_in_use {
                    self.wait_host_pinned_idle()?;
                }
                let mut page_counts = [0usize; MAX_BATCH];
                let mut max_end_kv = 0usize;
                for bi in 0..batch {
                    let seq_slot = seq_slots[bi];
                    let start_mtp_pos = self.seq_states[seq_slot].mtp_pos;
                    let end_kv_len = start_mtp_pos + 1;
                    self.ensure_mtp_pages(seq_slot, end_kv_len)?;
                    page_counts[bi] = self.seq_states[seq_slot].mtp_block_table.len();
                    let scalars = self.mtp_draft_scalars_host.as_u32_mut();
                    scalars[bi] = start_mtp_pos as u32;
                    scalars[16 + bi] = end_kv_len as u32;
                    max_end_kv = max_end_kv.max(end_kv_len);
                }
                let mtp_all_on_card =
                    self.all_on_card || self.expert_cache.is_layer_all_resident(mtp_expert_layer);
                let record_eids = !mtp_all_on_card;
                let use_mtp_bell = !mtp_all_on_card && self.bell.is_some();
                {
                    let gather_slice = &mut self.embd_gather_host.as_bytes_mut()[..batch * e * 2];
                    self.host_embd
                        .gather_rows_into(&cur_toks[..batch], gather_slice)?;
                }
                self.rt.copy_htod_pinned_async(
                    self.scratch.embd_bf16,
                    &self.embd_gather_host,
                    0,
                    batch * e * 2,
                    stream,
                )?;
                self.rt.copy_htod_pinned_async(
                    self.step_params.draft_chain_pos,
                    &self.mtp_draft_scalars_host,
                    0,
                    MAX_BATCH * 4,
                    stream,
                )?;
                self.rt.copy_htod_pinned_async(
                    self.step_params.draft_chain_kv_len,
                    &self.mtp_draft_scalars_host,
                    16 * 4,
                    MAX_BATCH * 4,
                    stream,
                )?;
                if use_mtp_bell {
                    self.mtp_draft_scalars_host.as_u32_mut()[48] = self.bell_seq;
                    self.rt.copy_htod_pinned_async(
                        self.step_params.seq_counter,
                        &self.mtp_draft_scalars_host,
                        48 * 4,
                        4,
                        stream,
                    )?;
                }
                let mtp_bt_key = (batch, seq_slots, page_counts);
                if self.last_mtp_bt_state != Some(mtp_bt_key) {
                    let stride = self.step_params.mtp_block_table_stride;
                    for (bi, &seq_slot) in seq_slots.iter().enumerate().take(batch) {
                        let mtp_bt = &self.seq_states[seq_slot].mtp_block_table;
                        if !mtp_bt.is_empty() {
                            let u32_off = (MAX_BATCH + bi) * stride;
                            self.mtp_bt_host.as_u32_mut()[u32_off..u32_off + mtp_bt.len()]
                                .copy_from_slice(mtp_bt);
                            let dst = self.step_params.mtp_block_table + (bi * stride * 4) as u64;
                            self.rt.copy_htod_pinned_async(
                                dst,
                                &self.mtp_bt_host,
                                u32_off * 4,
                                mtp_bt.len() * 4,
                                stream,
                            )?;
                        }
                    }
                    self.last_mtp_bt_state = Some(mtp_bt_key);
                }
                self.host_pinned_ev.record(stream)?;
                self.host_pinned_in_use = true;

                let kv_bucket = super::decode::sdsa_kv_bucket(max_end_kv, min_kv_bucket, max_ctx);
                let gkey = DraftChainGraphKey {
                    batch,
                    depth: 1,
                    kv_bucket,
                    record_eids,
                    use_mtp_bell,
                    profile_timestamps: prof_ts,
                    has_adapter,
                    embed_from_scratch: true,
                };
                if !self.draft_chain_graphs.contains_key(&gkey) {
                    self.capture_draft_chain_graph(gkey)?;
                }
                if use_mtp_bell && !external_bell_window && mtp_bell_window.is_none() {
                    mtp_bell_window = self.bell.as_ref().map(|b| b.enter_active_window());
                }
                self.draft_chain_graphs[&gkey].launch_segment(0, stream)?;
                self.draft_chain_scratch_launches += 1;
                let rt = Arc::clone(&self.rt);
                rt.copy_dtoh_pinned_async(
                    &mut self.decode_readback_host,
                    0,
                    self.step_params.draft_chain_tokens + (batch * 4) as u64,
                    batch * 4,
                    stream,
                )?;
                if has_chain_probs {
                    rt.copy_dtoh_pinned_async(
                        &mut self.decode_readback_host,
                        rb_val_off,
                        self.step_params.draft_chain_probs,
                        batch * 4,
                        stream,
                    )?;
                }
                if record_eids {
                    rt.copy_dtoh_pinned_async(
                        &mut self.decode_readback_host,
                        rb_mtp_eids_off,
                        self.step_params.draft_chain_eids,
                        batch * top_k * 4,
                        stream,
                    )?;
                }
                if prof_ts {
                    rt.copy_dtoh_pinned_async(
                        &mut self.decode_readback_host,
                        rb_draft_stamps_off,
                        self.step_params.draft_stamps_dev,
                        8 * 8,
                        stream,
                    )?;
                }
                self.decode_done_ev.record(stream)?;
                self.decode_done_ev.synchronize()?;
                if use_mtp_bell && let Some(ref bell) = self.bell {
                    self.bell_seq = bell.doorbell_seq();
                }
                self.host_pinned_in_use = false;
                self.mtp_k0_pinned_in_use = false;
                self.phase_profile.mtp_draft_compute_ns += t_mtp_step.elapsed().as_nanos() as u64;
                if prof_ts {
                    let stamps_u64_off = rb_draft_stamps_off / 8;
                    let stamps_copy: Vec<u64> = self.decode_readback_host.as_slice::<u64>()
                        [stamps_u64_off..stamps_u64_off + 8]
                        .to_vec();
                    self.record_draft_timestamps(1, &stamps_copy, draft_head_mode);
                }
                if record_eids {
                    let eids_u32_off = rb_mtp_eids_off / 4;
                    let eids_slice = &self.decode_readback_host.as_u32_slice()
                        [eids_u32_off..eids_u32_off + batch * top_k];
                    for &eid in eids_slice {
                        all_draft_eids.push(eid as usize);
                    }
                }
                let best_ids_and_probs: [(u32, f32); MAX_BATCH] = {
                    let rb_u32 = self.decode_readback_host.as_u32_slice();
                    let rb_f32 = self.decode_readback_host.as_f32_slice();
                    let val_f32_off = rb_val_off / 4;
                    let mut arr = [(0u32, 1.0f32); MAX_BATCH];
                    for (bi, slot) in arr.iter_mut().enumerate().take(batch) {
                        let best_id = rb_u32[bi];
                        let prob = if has_chain_probs {
                            rb_f32[val_f32_off + bi]
                        } else {
                            1.0
                        };
                        *slot = (best_id, prob);
                    }
                    arr
                };
                for bi in 0..batch {
                    let (best_id, prob) = best_ids_and_probs[bi];
                    draft_tokens[bi].push(best_id);
                    draft_probs[bi].push(prob);
                    cur_toks[bi] = best_id;
                    self.seq_states[seq_slots[bi]].mtp_pos += 1;
                }
            }
            drop(mtp_bell_window);
        } else {
            let mtp_all_on_card =
                self.all_on_card || self.expert_cache.is_layer_all_resident(mtp_expert_layer);
            let use_bell = !mtp_all_on_card && self.bell.is_some();
            let use_stream_wait = use_bell && self.rt.can_stream_mem_ops();
            let _mtp_bell_window = if use_bell && !external_bell_window {
                self.bell.as_ref().map(|b| b.enter_active_window())
            } else {
                None
            };
            for _ in 0..depth {
                self.phase_profile.mtp_draft_steps += 1;
                let t_mtp_step = Instant::now();
                let mut page_counts = [0usize; MAX_BATCH];
                let mut max_new_kv = 0usize;
                if self.mtp_k0_pinned_in_use || self.host_pinned_in_use {
                    self.wait_host_pinned_idle()?;
                }
                for bi in 0..batch {
                    let seq_slot = seq_slots[bi];
                    let mtp_pos = self.seq_states[seq_slot].mtp_pos;
                    let new_kv_len = mtp_pos + 1;
                    self.ensure_mtp_pages(seq_slot, new_kv_len)?;
                    page_counts[bi] = self.seq_states[seq_slot].mtp_block_table.len();
                    let scalars = self.mtp_draft_scalars_host.as_u32_mut();
                    scalars[bi] = mtp_pos as u32;
                    scalars[8 + bi] = new_kv_len as u32;
                    max_new_kv = max_new_kv.max(new_kv_len);
                }

                {
                    let gather_slice =
                        &mut self.mtp_draft_embd_host.as_bytes_mut()[..batch * e * 2];
                    self.host_embd
                        .gather_rows_into(&cur_toks[..batch], gather_slice)?;
                }
                self.rt.copy_htod_pinned_async(
                    self.scratch.embd_bf16,
                    &self.mtp_draft_embd_host,
                    0,
                    batch * e * 2,
                    stream,
                )?;
                self.rt.copy_htod_pinned_async(
                    self.step_params.mtp_pos,
                    &self.mtp_draft_scalars_host,
                    0,
                    batch * 4,
                    stream,
                )?;
                self.rt.copy_htod_pinned_async(
                    self.step_params.mtp_kv_len,
                    &self.mtp_draft_scalars_host,
                    8 * 4,
                    batch * 4,
                    stream,
                )?;
                if use_bell {
                    self.mtp_draft_scalars_host.as_u32_mut()[48] = self.bell_seq;
                    self.rt.copy_htod_pinned_async(
                        self.step_params.seq_counter,
                        &self.mtp_draft_scalars_host,
                        48 * 4,
                        4,
                        stream,
                    )?;
                }
                let mtp_bt_key = (batch, seq_slots, page_counts);
                if self.last_mtp_bt_state != Some(mtp_bt_key) {
                    let stride = self.step_params.mtp_block_table_stride;
                    for (bi, &seq_slot) in seq_slots.iter().enumerate().take(batch) {
                        let mtp_bt = &self.seq_states[seq_slot].mtp_block_table;
                        if !mtp_bt.is_empty() {
                            let u32_off = (MAX_BATCH + bi) * stride;
                            self.mtp_bt_host.as_u32_mut()[u32_off..u32_off + mtp_bt.len()]
                                .copy_from_slice(mtp_bt);
                            let dst = self.step_params.mtp_block_table + (bi * stride * 4) as u64;
                            self.rt.copy_htod_pinned_async(
                                dst,
                                &self.mtp_bt_host,
                                u32_off * 4,
                                mtp_bt.len() * 4,
                                stream,
                            )?;
                        }
                    }
                    self.last_mtp_bt_state = Some(mtp_bt_key);
                }

                let mut expected_seq = 0u32;
                self.aux.bf16_to_f32_vec(
                    stream,
                    self.scratch.embd_bf16,
                    self.scratch.x_attn,
                    (batch * e) as u64,
                    enable_pdl,
                )?;

                self.kernels.rmsnorm(
                    stream,
                    RmsNormParams {
                        x: self.scratch.x_attn,
                        weight: mtp.enorm,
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
                self.kernels.rmsnorm(
                    stream,
                    RmsNormParams {
                        x: self.scratch.mtp_hn,
                        weight: mtp.hnorm,
                        out: self.scratch.x_ffn,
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
                self.aux.concat_two_f32(
                    stream,
                    self.scratch.x_routed,
                    self.scratch.x_ffn,
                    self.scratch.mtp_cat,
                    batch as u32,
                    e as u32,
                    e as u32,
                    enable_pdl,
                )?;
                self.linear_matrix(
                    stream,
                    self.scratch.mtp_cat,
                    mtp.eh_proj,
                    self.scratch.mtp_x,
                    batch,
                    0,
                    Some(DenseLoraTarget::MtpEhProj),
                    enable_pdl,
                )?;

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
                    )?;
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
                    self.linear_matrix(
                        stream,
                        self.scratch.x_routed,
                        mtp.moe_lat_down,
                        self.scratch.moe_lat,
                        batch,
                        0,
                        None,
                        enable_pdl,
                    )?;
                }

                if !mtp_all_on_card {
                    let rt = Arc::clone(&self.rt);
                    rt.copy_dtoh_pinned_async(
                        &mut self.decode_readback_host,
                        rb_mtp_eids_off,
                        self.scratch.moe_expert_ids,
                        batch * top_k * 4,
                        stream,
                    )?;
                }

                if use_bell {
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
                            batch: batch as u32,
                            top_k: top_k as u32,
                            layer: mtp_expert_layer as u32,
                            latent_dim: exp_lat as u32,
                            hidden_dim: exp_ff as u32,
                            clamp,
                            ring_even_if_empty: true,
                            allow_multi_batch: batch > 1,
                            dedup_cold: batch > 1,
                            enable_pdl,
                        },
                    )?;
                    self.ring_ev.record(stream)?;
                    self.bell_seq = self.bell_seq.wrapping_add(1);
                    expected_seq = self.bell_seq;
                }

                if !use_bell && !mtp_all_on_card {
                    self.rt.memset_async(
                        self.scratch.moe_gpu_out,
                        0,
                        batch * top_k * exp_lat * 4,
                        stream,
                    )?;
                }
                self.emit_moe_vram_grouped_gemv(stream, mtp_expert_layer, batch, enable_pdl)?;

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
                    max_new_kv,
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
                    self.step_params.mtp_pos,
                    self.step_params.mtp_kv_len,
                    if batch > 1 {
                        self.step_params.seq_ids
                    } else {
                        0
                    },
                    self.scratch.w_upd,
                    false,
                    enable_pdl,
                )?;
                self.aux.vec_add_f32(
                    stream,
                    self.scratch.mtp_x,
                    self.scratch.w_upd,
                    self.scratch.mtp_res,
                    (batch * e) as u64,
                    enable_pdl,
                )?;
                self.kernels.rmsnorm(
                    stream,
                    RmsNormParams {
                        x: self.scratch.mtp_res,
                        weight: mtp.ffn_norm,
                        out: self.scratch.x_ffn,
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
                )?;

                if use_bell {
                    if use_stream_wait {
                        if let Some(ref bell) = self.bell {
                            let db = bell.doorbell_seq();
                            if (db.wrapping_sub(expected_seq) as i32) < 0 {
                                self.ring_ev.synchronize()?;
                            }
                            let dn = bell.done_seq();
                            if (dn.wrapping_sub(expected_seq) as i32) < 0 {
                                bell.wake_if_sleeping();
                            }
                        }
                        self.rt.stream_wait_value32(
                            stream,
                            bell_done_seq_dev,
                            expected_seq,
                            CU_STREAM_WAIT_VALUE_EQ,
                        )?;
                    } else {
                        self.ring_ev.synchronize()?;
                        if let Some(ref bell) = self.bell {
                            bell.wake_if_sleeping();
                            bell.wait_done_checked(expected_seq)?;
                        }
                    }
                }

                self.kernels.moe_merge(
                    stream,
                    MoeMergeParams {
                        gpu_out: self.scratch.moe_gpu_out,
                        ctrl_dev: self.bell_ctrl.dev_ptr(),
                        payload_dev: self.bell_payload.dev_ptr(),
                        task_cpu_slot: if use_bell {
                            self.scratch.moe_task_cpu_slot
                        } else {
                            0
                        },
                        task_weights: if use_bell && batch > 1 {
                            self.scratch.moe_expert_weights
                        } else {
                            0
                        },
                        lat_sum_out: self.scratch.moe_lat_sum,
                        batch: batch as u32,
                        top_k: top_k as u32,
                        latent_dim: exp_lat as u32,
                        enable_pdl,
                    },
                )?;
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
                self.linear_matrix(
                    stream,
                    self.scratch.moe_lat_normed,
                    mtp.moe_lat_up,
                    self.scratch.routed_out,
                    batch,
                    0,
                    None,
                    enable_pdl,
                )?;
                self.aux.vec_add3_f32(
                    stream,
                    self.scratch.mtp_res,
                    self.scratch.sh_out,
                    self.scratch.routed_out,
                    self.scratch.mtp_pre_norm,
                    (batch * e) as u64,
                    enable_pdl,
                )?;
                self.kernels.rmsnorm(
                    stream,
                    RmsNormParams {
                        x: self.scratch.mtp_pre_norm,
                        weight: mtp.norm,
                        out: self.scratch.mtp_hn,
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
                let eager_proxy_ok = !collect_outputs
                    && batch <= MAX_LOGITS_BATCH
                    && self.scratch.head_proxy_scratch_bytes
                        >= KernelLibrary::mx_screen_top1_scratch_bytes(batch as u32, e as u32);
                if eager_proxy_ok && self.draft_head_proxy != 0 {
                    self.kernels.mx_screen_top1_subset(
                        stream,
                        MxScreenTop1SubsetParams {
                            w_mxfp8: self.output_weight.ptr,
                            proxy_buf: self.draft_head_proxy,
                            vocab_ids: self.step_params.draft_vocab_ids,
                            x: self.scratch.mtp_hn,
                            scratch: self.scratch.head_proxy_scratch,
                            scratch_bytes: self.scratch.head_proxy_scratch_bytes,
                            out_token_ids: self.scratch.argmax_idx,
                            out_values: 0,
                            out_probs: 0,
                            m: batch as u32,
                            vocab: self.draft_vocab.v_sub() as u32,
                            full_vocab: self.m5_config.vocab_size as u32,
                            k: e as u32,
                            enable_pdl,
                        },
                    )?;
                } else if eager_proxy_ok && self.head_proxy != 0 {
                    self.kernels.mx_screen_top1(
                        stream,
                        MxScreenTop1Params {
                            w_mxfp8: self.output_weight.ptr,
                            proxy_buf: self.head_proxy,
                            x: self.scratch.mtp_hn,
                            scratch: self.scratch.head_proxy_scratch,
                            scratch_bytes: self.scratch.head_proxy_scratch_bytes,
                            out_token_ids: self.scratch.argmax_idx,
                            out_values: 0,
                            out_probs: 0,
                            m: batch as u32,
                            vocab: self.m5_config.vocab_size as u32,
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
                    )?;
                    self.aux.argmax_pmax_f32(
                        stream,
                        self.scratch.logits_f32,
                        self.scratch.argmax_idx,
                        0,
                        batch as u32,
                        self.m5_config.vocab_size as u32,
                        enable_pdl,
                    )?;
                }
                {
                    let rt = Arc::clone(&self.rt);
                    rt.copy_dtoh_pinned_async(
                        &mut self.decode_readback_host,
                        0,
                        self.scratch.argmax_idx,
                        batch * 4,
                        stream,
                    )?;
                }
                self.decode_done_ev.record(stream)?;
                self.decode_done_ev.synchronize()?;
                self.host_pinned_in_use = false;
                self.phase_profile.mtp_draft_compute_ns += t_mtp_step.elapsed().as_nanos() as u64;

                if !mtp_all_on_card {
                    let eids_u32_off = rb_mtp_eids_off / 4;
                    let eids_slice = &self.decode_readback_host.as_u32_slice()
                        [eids_u32_off..eids_u32_off + batch * top_k];
                    for &eid in eids_slice {
                        all_draft_eids.push(eid as usize);
                    }
                }

                let best_ids: [u32; MAX_BATCH] = {
                    let rb_u32 = self.decode_readback_host.as_u32_slice();
                    let mut arr = [0u32; MAX_BATCH];
                    arr[..batch].copy_from_slice(&rb_u32[..batch]);
                    arr
                };
                for bi in 0..batch {
                    let best_id = best_ids[bi];
                    if collect_outputs {
                        let t_mtp_copy = Instant::now();
                        let mut step_logits = vec![0.0f32; self.m5_config.vocab_size];
                        let mut step_h = vec![0.0f32; e];
                        self.rt.copy_dtoh_sync(
                            &mut step_logits,
                            self.scratch.logits_f32 + (bi * self.m5_config.vocab_size * 4) as u64,
                        )?;
                        self.rt.copy_dtoh_sync(
                            &mut step_h,
                            self.scratch.mtp_hn + (bi * e * 4) as u64,
                        )?;
                        self.phase_profile.mtp_draft_dtoh_ns +=
                            t_mtp_copy.elapsed().as_nanos() as u64;
                        logits_per_step[bi].push(step_logits);
                        h_final_per_step[bi].push(step_h);
                    }
                    self.seq_states[seq_slots[bi]].mtp_pos += 1;
                    cur_toks[bi] = best_id;
                    draft_tokens[bi].push(best_id);
                    draft_probs[bi].push(1.0);
                }
            }
        }

        if let Some(out_eids) = defer_promo_eids {
            out_eids.extend_from_slice(&all_draft_eids);
        } else if !all_draft_eids.is_empty()
            && !(self.all_on_card || self.expert_cache.is_layer_all_resident(mtp_expert_layer))
        {
            let inflight_promo_ops: usize =
                self.in_flight_promotions.iter().map(|b| b.ops.len()).sum();
            if mtp_expert_layer < self.expert_cache.num_layers() && inflight_promo_ops < 48 {
                let t_h2d = Instant::now();
                let budget = 16usize.min(48usize.saturating_sub(inflight_promo_ops));
                let _ = self.expert_cache.record_decode_layer_async_capped(
                    mtp_expert_layer,
                    &all_draft_eids,
                    budget,
                )?;
                let queued = self.expert_cache.drain_pending_promotions();
                self.schedule_async_promotions(queued)?;
                self.phase_profile.mtp_draft_h2d_ns += t_h2d.elapsed().as_nanos() as u64;
            }
        }

        let outs = (0..batch)
            .map(|bi| Mistral5MtpOutput {
                draft_tokens: std::mem::take(&mut draft_tokens[bi]),
                logits_per_step: std::mem::take(&mut logits_per_step[bi]),
                h_final_per_step: std::mem::take(&mut h_final_per_step[bi]),
            })
            .collect();
        Ok((outs, draft_probs))
    }

    pub(super) fn write_mtp_cache_step_inner(
        &mut self,
        seq_slot: usize,
        tok: u32,
        h_prev_host: Option<&[f32]>,
        h_prev_dev: Option<CuDevicePtr>,
        pinned_slot: usize,
    ) -> Result<(), ModelError> {
        let mtp = self
            .mtp_weights
            .ok_or_else(|| ModelError::InvalidConfig("model has no mtp weights".into()))?;
        if seq_slot >= MAX_BATCH {
            return Err(ModelError::InvalidConfig("invalid seq_slot".into()));
        }
        let e = self.m5_config.hidden_size;
        let stream = self.rt.compute_stream;
        let enable_pdl = self.rt.caps().pdl;
        let eps = self.m5_config.rms_eps as f32;
        let n_heads = self.m5_config.attn_head_count;
        let hd = self.m5_config.attn_head_dim;
        let q_dim = n_heads * hd;
        let kv_dim = self.m5_config.attn_head_count_kv * hd;
        let qkv_stride = q_dim + 2 * kv_dim;
        let idx_d = self.m5_config.idx_head_dim;
        let idx_eps = self.m5_config.idx_layer_norm_eps as f32;
        let kw_stride = mtp.idx_kw.rows;

        let mtp_pos = self.seq_states[seq_slot].mtp_pos;
        let new_kv_len = mtp_pos + 1;
        self.ensure_mtp_pages(seq_slot, new_kv_len)?;
        if pinned_slot == 0 {
            self.wait_host_pinned_idle()?;
        }

        if let Some(dev_ptr) = h_prev_dev {
            self.rt
                .copy_dtod_async(self.scratch.mtp_hn, dev_ptr, e * 4, stream)?;
        } else if let Some(h_prev) = h_prev_host {
            if h_prev.len() != e {
                return Err(ModelError::ShapeMismatch(format!(
                    "h_prev len {} != {e}",
                    h_prev.len()
                )));
            }
            self.rt
                .copy_htod_async(self.scratch.mtp_hn, h_prev, stream)?;
        }
        let embd_off = pinned_slot * e * 2;
        {
            let gather_slice =
                &mut self.embd_gather_host.as_bytes_mut()[embd_off..embd_off + e * 2];
            self.host_embd.gather_rows_into(&[tok], gather_slice)?;
        }
        self.rt.copy_htod_pinned_async(
            self.scratch.embd_bf16,
            &self.embd_gather_host,
            embd_off,
            e * 2,
            stream,
        )?;
        let scalar_idx = 34 + pinned_slot * 2;
        {
            let scalars = self.step_scalars_host.as_u32_mut();
            scalars[scalar_idx] = mtp_pos as u32;
            scalars[scalar_idx + 1] = new_kv_len as u32;
        }
        self.rt.copy_htod_pinned_async(
            self.step_params.mtp_pos,
            &self.step_scalars_host,
            scalar_idx * 4,
            4,
            stream,
        )?;
        self.rt.copy_htod_pinned_async(
            self.step_params.mtp_kv_len,
            &self.step_scalars_host,
            (scalar_idx + 1) * 4,
            4,
            stream,
        )?;
        self.host_pinned_ev.record(stream)?;
        self.host_pinned_in_use = true;
        self.aux.bf16_to_f32_vec(
            stream,
            self.scratch.embd_bf16,
            self.scratch.x_attn,
            e as u64,
            enable_pdl,
        )?;
        self.kernels.rmsnorm(
            stream,
            RmsNormParams {
                x: self.scratch.x_attn,
                weight: mtp.enorm,
                out: self.scratch.x_routed,
                residual_in: 0,
                residual_out: 0,
                abl_u: 0,
                abl_scales: 0,
                rows: 1,
                hidden_size: e as u32,
                abl_rank: 0,
                eps,
                dtype: DType::F32,
                enable_pdl,
            },
        )?;
        self.kernels.rmsnorm(
            stream,
            RmsNormParams {
                x: self.scratch.mtp_hn,
                weight: mtp.hnorm,
                out: self.scratch.x_ffn,
                residual_in: 0,
                residual_out: 0,
                abl_u: 0,
                abl_scales: 0,
                rows: 1,
                hidden_size: e as u32,
                abl_rank: 0,
                eps,
                dtype: DType::F32,
                enable_pdl,
            },
        )?;
        self.aux.concat_two_f32(
            stream,
            self.scratch.x_routed,
            self.scratch.x_ffn,
            self.scratch.mtp_cat,
            1,
            e as u32,
            e as u32,
            enable_pdl,
        )?;
        self.linear_matrix(
            stream,
            self.scratch.mtp_cat,
            mtp.eh_proj,
            self.scratch.mtp_x,
            1,
            0,
            Some(DenseLoraTarget::MtpEhProj),
            enable_pdl,
        )?;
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
                rows: 1,
                hidden_size: e as u32,
                abl_rank: 0,
                eps,
                dtype: DType::F32,
                enable_pdl,
            },
        )?;

        let mtp_bt = &self.seq_states[seq_slot].mtp_block_table;
        let mtp_bt_key = (1usize, [seq_slot, 0], [mtp_bt.len(), 0]);
        if self.last_mtp_bt_state != Some(mtp_bt_key) {
            if !mtp_bt.is_empty() {
                let stride = self.step_params.mtp_block_table_stride;
                let u32_off = seq_slot * stride;
                self.mtp_bt_host.as_u32_mut()[u32_off..u32_off + mtp_bt.len()]
                    .copy_from_slice(mtp_bt);
                self.rt.copy_htod_pinned_async(
                    self.step_params.mtp_block_table,
                    &self.mtp_bt_host,
                    u32_off * 4,
                    mtp_bt.len() * 4,
                    stream,
                )?;
                self.host_pinned_ev.record(stream)?;
                self.host_pinned_in_use = true;
            }
            self.last_mtp_bt_state = Some(mtp_bt_key);
        }

        let kv_only_qkv = mtp.attn_qkv.dtype == DType::MxFp8
            && !mtp.attn_qkv.paired
            && mtp.attn_qkv.rows == q_dim + 2 * kv_dim
            && mtp.attn_qkv.cols.is_multiple_of(128);
        let qkv_mat = if kv_only_qkv {
            let row_bytes = (mtp.attn_qkv.cols / 128) * 132;
            MatrixWeightPtr {
                ptr: mtp.attn_qkv.ptr + (q_dim * row_bytes) as u64,
                dtype: DType::MxFp8,
                cols: mtp.attn_qkv.cols,
                rows: 2 * kv_dim,
                paired: false,
            }
        } else {
            mtp.attn_qkv
        };
        let reuse_kw = qkv_mat.dtype == DType::MxFp8
            && mtp.idx_kw.dtype == DType::MxFp8
            && self.rt.caps().mxfp_block_tc
            && qkv_mat.cols == mtp.idx_kw.cols
            && qkv_mat.cols.is_multiple_of(128)
            && self.can_use_mxfp8_q8_1_decode(1, qkv_mat)
                == self.can_use_mxfp8_q8_1_decode(1, mtp.idx_kw);
        self.linear_matrix(
            stream,
            self.scratch.x_attn,
            qkv_mat,
            self.scratch.sdsa_qkv,
            1,
            0,
            None,
            enable_pdl,
        )?;
        self.linear_matrix_opt_reuse(
            stream,
            self.scratch.x_attn,
            mtp.idx_kw,
            self.scratch.sdsa_idx_kw,
            1,
            0,
            None,
            reuse_kw,
            enable_pdl,
        )?;
        let (k_in, v_in, kv_stride) = if kv_only_qkv {
            (
                self.scratch.sdsa_qkv,
                self.scratch.sdsa_qkv + (kv_dim * 4) as u64,
                2 * kv_dim,
            )
        } else {
            (
                self.scratch.sdsa_qkv + (q_dim * 4) as u64,
                self.scratch.sdsa_qkv + ((q_dim + kv_dim) * 4) as u64,
                qkv_stride,
            )
        };
        self.kernels.sdsa_kv_store(
            stream,
            SdsaKvStoreParams {
                k_in,
                v_in,
                kv_pages: self.arena.base_ptr,
                block_tables: self.step_params.mtp_block_table,
                positions: self.step_params.mtp_pos,
                seq_ids: 0,
                num_tokens: 1,
                k_stride: kv_stride as u32,
                v_stride: kv_stride as u32,
                head_dim: hd as u32,
                page_bytes: self.kv_layout.page_bytes as u32,
                tokens_per_page: self.kv_layout.tokens_per_page as u32,
                kv_offset_in_page: self.kv_layout.kv_region_offset as u32,
                block_table_stride: self.step_params.mtp_block_table_stride as u32,
                is_bf16_kv: false,
                enable_pdl,
            },
        )?;
        self.kernels.sdsa_idx_prepare(
            stream,
            SdsaIdxPrepareParams {
                q_idx_raw: 0,
                k_idx_raw: self.scratch.sdsa_idx_kw,
                w_raw: self.scratch.sdsa_idx_kw + (idx_d * 4) as u64,
                idx_k_norm: mtp.idx_k_norm,
                idx_k_norm_b: mtp.idx_k_norm_b,
                kv_pages: self.arena.base_ptr,
                block_tables: self.step_params.mtp_block_table,
                positions: self.step_params.mtp_pos,
                seq_ids: 0,
                qf_out: 0,
                qw_out: 0,
                num_tokens: 1,
                idx_heads: 0,
                idx_dim: idx_d as u32,
                k_stride: kw_stride as u32,
                w_stride: kw_stride as u32,
                page_bytes: self.kv_layout.page_bytes as u32,
                tokens_per_page: self.kv_layout.tokens_per_page as u32,
                idx_offset_in_page: self.kv_layout.indexer_region_offset as u32,
                block_table_stride: self.step_params.mtp_block_table_stride as u32,
                eps: idx_eps,
                enable_pdl,
            },
        )?;
        if h_prev_host.is_some() {
            self.rt.blocking_sync_compute()?;
            self.host_pinned_in_use = false;
        }
        self.seq_states[seq_slot].mtp_pos = new_kv_len;
        Ok(())
    }

    pub(super) fn write_mtp_cache_batch_gpu(
        &mut self,
        seq_slot: usize,
        tokens: &[u32],
        h_prevs_dev: CuDevicePtr,
    ) -> Result<(), ModelError> {
        let mtp = self
            .mtp_weights
            .ok_or_else(|| ModelError::InvalidConfig("model has no mtp weights".into()))?;
        if seq_slot >= MAX_BATCH {
            return Err(ModelError::InvalidConfig("invalid seq_slot".into()));
        }
        if tokens.is_empty() {
            return Ok(());
        }
        let e = self.m5_config.hidden_size;
        let stream = self.rt.compute_stream;
        let enable_pdl = self.rt.caps().pdl;
        let eps = self.m5_config.rms_eps as f32;
        let n_heads = self.m5_config.attn_head_count;
        let hd = self.m5_config.attn_head_dim;
        let q_dim = n_heads * hd;
        let kv_dim = self.m5_config.attn_head_count_kv * hd;
        let qkv_stride = q_dim + 2 * kv_dim;
        let idx_d = self.m5_config.idx_head_dim;
        let idx_eps = self.m5_config.idx_layer_norm_eps as f32;
        let kw_stride = mtp.idx_kw.rows;
        let max_chunk = self.scratch.chunk_cap.max(1);
        let conv_cols = self.m5_config.gdp_conv_cols();
        let z_dim = self.m5_config.gdp_z_dim();
        let max_batch = if conv_cols + z_dim >= 2 * e {
            max_chunk
        } else {
            1
        };

        let mut off = 0usize;
        while off < tokens.len() {
            let b = (tokens.len() - off).min(max_batch);
            let mtp_pos = self.seq_states[seq_slot].mtp_pos;
            let new_kv_len = mtp_pos + b;
            self.ensure_mtp_pages(seq_slot, new_kv_len)?;
            let use_mtp_buf = b <= MAX_VERIFY_REPLAY.max(MAX_BATCH);
            let use_dev_gather = self.host_embd.dev_ptr().is_some() && !use_mtp_buf;
            if self.mtp_k0_pinned_in_use || self.host_pinned_in_use {
                self.wait_host_pinned_idle()?;
            }
            if use_dev_gather {
                let embd_dev = self.host_embd.dev_ptr().unwrap();
                self.embd_gather_host.as_u32_mut()[..b].copy_from_slice(&tokens[off..off + b]);
                self.rt.copy_htod_pinned_async(
                    self.scratch.embd_bf16,
                    &self.embd_gather_host,
                    0,
                    b * 4,
                    stream,
                )?;
                self.kernels.embed_gather_dev(
                    stream,
                    EmbedGatherDevParams {
                        table: embd_dev,
                        token_ids: self.scratch.embd_bf16,
                        out: self.scratch.x_attn,
                        token_offset: 0,
                        num_tokens: b as u32,
                        hidden_size: e as u32,
                        vocab_size: self.m5_config.vocab_size as u32,
                        table_dtype: DType::Bf16,
                        out_dtype: DType::F32,
                        enable_pdl,
                    },
                )?;
            } else if use_mtp_buf {
                {
                    let gather_slice = &mut self.mtp_draft_embd_host.as_bytes_mut()[..b * e * 2];
                    self.host_embd
                        .gather_rows_into(&tokens[off..off + b], gather_slice)?;
                }
                self.rt.copy_htod_pinned_async(
                    self.scratch.embd_bf16,
                    &self.mtp_draft_embd_host,
                    0,
                    b * e * 2,
                    stream,
                )?;
            } else {
                {
                    let gather_slice = &mut self.embd_gather_host.as_bytes_mut()[..b * e * 2];
                    self.host_embd
                        .gather_rows_into(&tokens[off..off + b], gather_slice)?;
                }
                self.rt.copy_htod_pinned_async(
                    self.scratch.embd_bf16,
                    &self.embd_gather_host,
                    0,
                    b * e * 2,
                    stream,
                )?;
            }
            {
                let scalars = self.step_scalars_host.as_u32_mut();
                for i in 0..b {
                    scalars[64 + i] = (mtp_pos + i) as u32;
                }
            }
            self.rt.copy_htod_pinned_async(
                self.step_params.prefill_positions,
                &self.step_scalars_host,
                64 * 4,
                b * 4,
                stream,
            )?;
            let mtp_bt = &self.seq_states[seq_slot].mtp_block_table;
            let mtp_bt_key = (1usize, [seq_slot, 0], [mtp_bt.len(), 0]);
            if self.last_mtp_bt_state != Some(mtp_bt_key) {
                if !mtp_bt.is_empty() {
                    let stride = self.step_params.mtp_block_table_stride;
                    let u32_off = seq_slot * stride;
                    self.mtp_bt_host.as_u32_mut()[u32_off..u32_off + mtp_bt.len()]
                        .copy_from_slice(mtp_bt);
                    self.rt.copy_htod_pinned_async(
                        self.step_params.mtp_block_table,
                        &self.mtp_bt_host,
                        u32_off * 4,
                        mtp_bt.len() * 4,
                        stream,
                    )?;
                }
                self.last_mtp_bt_state = Some(mtp_bt_key);
            }
            self.host_pinned_ev.record(stream)?;
            if use_mtp_buf {
                self.mtp_k0_pinned_in_use = true;
            } else {
                self.host_pinned_in_use = true;
            }

            if !use_dev_gather {
                self.aux.bf16_to_f32_vec(
                    stream,
                    self.scratch.embd_bf16,
                    self.scratch.x_attn,
                    (b * e) as u64,
                    enable_pdl,
                )?;
            }
            let cat_dst = if b == 1 {
                self.scratch.mtp_cat
            } else {
                self.scratch.gdp_proj
            };
            self.aux.mtp_concat_rmsnorm(
                stream,
                self.scratch.x_attn,
                h_prevs_dev + (off * e * 4) as u64,
                mtp.enorm,
                mtp.hnorm,
                cat_dst,
                b as u32,
                e as u32,
                eps,
                enable_pdl,
            )?;
            self.linear_matrix(
                stream,
                cat_dst,
                mtp.eh_proj,
                self.scratch.routed_out,
                b,
                0,
                Some(DenseLoraTarget::MtpEhProj),
                enable_pdl,
            )?;
            self.kernels.rmsnorm(
                stream,
                RmsNormParams {
                    x: self.scratch.routed_out,
                    weight: mtp.attn_norm,
                    out: self.scratch.x_attn,
                    residual_in: 0,
                    residual_out: 0,
                    abl_u: 0,
                    abl_scales: 0,
                    rows: b as u32,
                    hidden_size: e as u32,
                    abl_rank: 0,
                    eps,
                    dtype: DType::F32,
                    enable_pdl,
                },
            )?;
            let kv_only_qkv = mtp.attn_qkv.dtype == DType::MxFp8
                && !mtp.attn_qkv.paired
                && mtp.attn_qkv.rows == q_dim + 2 * kv_dim
                && mtp.attn_qkv.cols.is_multiple_of(128);
            let qkv_mat = if kv_only_qkv {
                let row_bytes = (mtp.attn_qkv.cols / 128) * 132;
                MatrixWeightPtr {
                    ptr: mtp.attn_qkv.ptr + (q_dim * row_bytes) as u64,
                    dtype: DType::MxFp8,
                    cols: mtp.attn_qkv.cols,
                    rows: 2 * kv_dim,
                    paired: false,
                }
            } else {
                mtp.attn_qkv
            };
            let reuse_kw = qkv_mat.dtype == DType::MxFp8
                && mtp.idx_kw.dtype == DType::MxFp8
                && self.rt.caps().mxfp_block_tc
                && qkv_mat.cols == mtp.idx_kw.cols
                && qkv_mat.cols.is_multiple_of(128)
                && self.can_use_mxfp8_q8_1_decode(b, qkv_mat)
                    == self.can_use_mxfp8_q8_1_decode(b, mtp.idx_kw);
            self.linear_matrix(
                stream,
                self.scratch.x_attn,
                qkv_mat,
                self.scratch.sdsa_qkv,
                b,
                0,
                None,
                enable_pdl,
            )?;
            self.linear_matrix_opt_reuse(
                stream,
                self.scratch.x_attn,
                mtp.idx_kw,
                self.scratch.sdsa_idx_kw,
                b,
                0,
                None,
                reuse_kw,
                enable_pdl,
            )?;
            let (k_in, v_in, kv_stride) = if kv_only_qkv {
                (
                    self.scratch.sdsa_qkv,
                    self.scratch.sdsa_qkv + (kv_dim * 4) as u64,
                    2 * kv_dim,
                )
            } else {
                (
                    self.scratch.sdsa_qkv + (q_dim * 4) as u64,
                    self.scratch.sdsa_qkv + ((q_dim + kv_dim) * 4) as u64,
                    qkv_stride,
                )
            };
            self.kernels.sdsa_kv_store(
                stream,
                SdsaKvStoreParams {
                    k_in,
                    v_in,
                    kv_pages: self.arena.base_ptr,
                    block_tables: self.step_params.mtp_block_table,
                    positions: self.step_params.prefill_positions,
                    seq_ids: 0,
                    num_tokens: b as u32,
                    k_stride: kv_stride as u32,
                    v_stride: kv_stride as u32,
                    head_dim: hd as u32,
                    page_bytes: self.kv_layout.page_bytes as u32,
                    tokens_per_page: self.kv_layout.tokens_per_page as u32,
                    kv_offset_in_page: self.kv_layout.kv_region_offset as u32,
                    block_table_stride: self.step_params.mtp_block_table_stride as u32,
                    is_bf16_kv: false,
                    enable_pdl,
                },
            )?;
            self.kernels.sdsa_idx_prepare(
                stream,
                SdsaIdxPrepareParams {
                    q_idx_raw: 0,
                    k_idx_raw: self.scratch.sdsa_idx_kw,
                    w_raw: self.scratch.sdsa_idx_kw + (idx_d * 4) as u64,
                    idx_k_norm: mtp.idx_k_norm,
                    idx_k_norm_b: mtp.idx_k_norm_b,
                    kv_pages: self.arena.base_ptr,
                    block_tables: self.step_params.mtp_block_table,
                    positions: self.step_params.prefill_positions,
                    seq_ids: 0,
                    qf_out: 0,
                    qw_out: 0,
                    num_tokens: b as u32,
                    idx_heads: 0,
                    idx_dim: idx_d as u32,
                    k_stride: kw_stride as u32,
                    w_stride: kw_stride as u32,
                    page_bytes: self.kv_layout.page_bytes as u32,
                    tokens_per_page: self.kv_layout.tokens_per_page as u32,
                    idx_offset_in_page: self.kv_layout.indexer_region_offset as u32,
                    block_table_stride: self.step_params.mtp_block_table_stride as u32,
                    eps: idx_eps,
                    enable_pdl,
                },
            )?;
            self.seq_states[seq_slot].mtp_pos = new_kv_len;
            off += b;
        }
        Ok(())
    }

    pub fn commit_mtp_from_verify_gpu(
        &mut self,
        seq_slot: usize,
        target_mtp_len: usize,
        mtp_pos_before: usize,
        verify_tokens: &[u32],
    ) -> Result<bool, ModelError> {
        self.ensure_not_demoted()?;
        let t_c = Instant::now();
        self.phase_profile.mtp_commit_calls += 1;
        if seq_slot >= MAX_BATCH {
            return Err(ModelError::InvalidConfig("invalid seq_slot".into()));
        }
        self.rt.bind_current_thread()?;
        let accepted_len = target_mtp_len.saturating_sub(mtp_pos_before).max(1);
        self.resolve_pending_verify_slot(seq_slot, accepted_len)?;
        let cur_mtp_pos = self.seq_states[seq_slot].mtp_pos;
        if target_mtp_len <= mtp_pos_before + 1 {
            self.commit_mtp(seq_slot, target_mtp_len);
            self.phase_profile.mtp_commit_ns += t_c.elapsed().as_nanos() as u64;
            return Ok(true);
        }
        let Some((bi, replay_len)) = self.verify_replay_bi(seq_slot) else {
            if target_mtp_len <= cur_mtp_pos {
                self.commit_mtp(seq_slot, target_mtp_len);
                self.phase_profile.mtp_commit_ns += t_c.elapsed().as_nanos() as u64;
                return Ok(true);
            }
            return Ok(false);
        };
        let h = self.m5_config.hidden_size;
        let rewrite_start = (mtp_pos_before + 1).min(cur_mtp_pos);
        let rel_start = rewrite_start.saturating_sub(mtp_pos_before);
        let count = target_mtp_len.saturating_sub(rewrite_start);
        if rel_start == 0
            || count == 0
            || rel_start + count > verify_tokens.len()
            || (rel_start - 1) + count > replay_len
        {
            self.commit_mtp(seq_slot, target_mtp_len.min(cur_mtp_pos));
            self.phase_profile.mtp_commit_ns += t_c.elapsed().as_nanos() as u64;
            return Ok(true);
        }
        self.commit_mtp(seq_slot, rewrite_start);
        let h_dev = self.scratch.verify_h_finals
            + ((bi * MAX_VERIFY_REPLAY + (rel_start - 1)) * h * 4) as u64;
        self.write_mtp_cache_batch_gpu(
            seq_slot,
            &verify_tokens[rel_start..rel_start + count],
            h_dev,
        )?;
        self.phase_profile.mtp_commit_ns += t_c.elapsed().as_nanos() as u64;
        Ok(true)
    }

    pub fn commit_mtp_synced(
        &mut self,
        seq_slot: usize,
        target_mtp_len: usize,
        tail_pairs: &[(u32, &[f32])],
    ) -> Result<(), ModelError> {
        self.ensure_not_demoted()?;
        let t_c = Instant::now();
        self.phase_profile.mtp_commit_calls += 1;
        if seq_slot >= MAX_BATCH {
            return Err(ModelError::InvalidConfig("invalid seq_slot".into()));
        }
        self.rt.bind_current_thread()?;
        self.flush_pending_verify_routing()?;
        let cur_mtp_pos = self.seq_states[seq_slot].mtp_pos;
        if target_mtp_len <= cur_mtp_pos {
            self.commit_mtp(seq_slot, target_mtp_len);
            self.phase_profile.mtp_commit_ns += t_c.elapsed().as_nanos() as u64;
            return Ok(());
        }
        let missing = target_mtp_len - cur_mtp_pos;
        if tail_pairs.len() < missing {
            return Err(ModelError::InvalidConfig(format!(
                "commit_mtp_synced requires {missing} tail pairs to reach {target_mtp_len} from {cur_mtp_pos}, got {}",
                tail_pairs.len()
            )));
        }
        for &(tok, h_prev) in &tail_pairs[..missing] {
            self.write_mtp_cache_step_inner(seq_slot, tok, Some(h_prev), None, 0)?;
        }
        self.phase_profile.mtp_commit_ns += t_c.elapsed().as_nanos() as u64;
        Ok(())
    }

    pub fn commit_mtp(&mut self, seq_slot: usize, target_mtp_len: usize) {
        let mut freed_any = false;
        if let Some(seq) = self.seq_states.get_mut(seq_slot) {
            let clamped = target_mtp_len.min(seq.mtp_pos);
            seq.mtp_pos = clamped;
            let needed_pages = clamped.div_ceil(self.kv_layout.tokens_per_page);
            while seq.mtp_page_handles.len() > needed_pages {
                if let Some(h) = seq.mtp_page_handles.pop() {
                    let _ = self.kv_allocator.free_page(h);
                    freed_any = true;
                }
                seq.mtp_block_table.pop();
            }
            if freed_any {
                self.kv_allocator.reclaim_empty_superblocks(&mut self.arena);
                self.last_mtp_bt_state = None;
            }
        }
        if freed_any {
            let _ = self.maybe_lend_free_sbs_to_experts();
        }
    }
}
