use super::{
    BlockWeightPtrs, ForwardOutputs, GpuSampleSpec, GraphKey, MAX_BATCH, MAX_GRAPH_TOKENS,
    MAX_LOGITS_BATCH, MAX_PROMPT_CHUNK, MAX_VERIFY_REPLAY, Mistral5Model, SegmentKind,
};
use crate::common::spec::PendingVerifyRouting;
use crate::{CapturedLayerOutput, Mistral5ForwardOutput, ModelError};
use caldera_cpu::MAX_BELL_TASKS;
use caldera_cuda::{
    CU_STREAM_WAIT_VALUE_EQ, CuDevicePtr, EagerDebugTap, GdpCommit2dParams, GdpConvPrepParams,
    GdpScanParams, KernelLibrary, MoeRingParams, MxSampleLogitsTop64Params, SegmentedCudaGraph,
    TapRequest, VHEAD_SCRATCH_RESCORED_CNT_OFFSET, VHEAD_SCRATCH_UNCERTAIN_MASK_OFFSET,
};

const _: () =
    assert!(VHEAD_SCRATCH_UNCERTAIN_MASK_OFFSET - VHEAD_SCRATCH_RESCORED_CNT_OFFSET == 32);
use caldera_hal::DType;
use caldera_kv::{CachePhase, ExpertCacheBank};
use std::time::Instant;

pub(super) enum FullLogitsMode<'b> {
    None,
    Owned,
    IntoBufs {
        logits: &'b mut Vec<f32>,
        h_finals: Option<&'b mut Vec<f32>>,
    },
}

impl FullLogitsMode<'_> {
    fn wants_full(&self) -> bool {
        !matches!(self, Self::None)
    }
}

pub(super) fn sdsa_kv_bucket(kv_len: usize, min_kv_bucket: usize, max_ctx: usize) -> usize {
    if kv_len <= min_kv_bucket {
        min_kv_bucket
    } else {
        let padded = kv_len.saturating_add(512);
        if padded <= 16_384 {
            padded.div_ceil(2048) * 2048
        } else if padded <= 65_536 {
            padded.next_power_of_two()
        } else {
            padded.div_ceil(65_536) * 65_536
        }
        .min(max_ctx)
    }
}

impl Mistral5Model {
    pub fn set_seq_last_h_final(
        &mut self,
        seq_slot: usize,
        h_final: &[f32],
    ) -> Result<(), ModelError> {
        self.ensure_not_demoted()?;
        if seq_slot >= MAX_BATCH {
            return Err(ModelError::InvalidConfig("invalid seq_slot".into()));
        }
        let h = self.m5_config.hidden_size;
        if h_final.len() != h {
            return Err(ModelError::ShapeMismatch(format!(
                "h_final len {} != {h}",
                h_final.len()
            )));
        }
        self.rt.bind_current_thread()?;
        self.rt
            .copy_htod_sync(self.seq_states[seq_slot].last_h_final, h_final)?;
        self.seq_states[seq_slot].has_last_h = true;
        Ok(())
    }

    pub fn save_seq_last_h_for_k0(&self, seq_slot: usize) -> Result<bool, ModelError> {
        self.ensure_not_demoted()?;
        let seq = self
            .seq_states
            .get(seq_slot)
            .ok_or_else(|| ModelError::InvalidConfig("invalid seq_slot".into()))?;
        if !seq.has_last_h {
            return Ok(false);
        }
        self.rt.bind_current_thread()?;
        let h = self.m5_config.hidden_size;
        let dst = self.scratch.verify_h_finals + (seq_slot * MAX_VERIFY_REPLAY * h * 4) as u64;
        self.rt
            .copy_dtod_async(dst, seq.last_h_final, h * 4, self.rt.compute_stream)?;
        Ok(true)
    }

    pub fn read_seq_last_h_final(&self, seq_slot: usize) -> Result<Option<Vec<f32>>, ModelError> {
        self.ensure_not_demoted()?;
        let seq = self
            .seq_states
            .get(seq_slot)
            .ok_or_else(|| ModelError::InvalidConfig("invalid seq_slot".into()))?;
        if !seq.has_last_h {
            return Ok(None);
        }
        self.rt.bind_current_thread()?;
        let mut out = vec![0.0f32; self.m5_config.hidden_size];
        self.rt.copy_dtoh_sync(&mut out, seq.last_h_final)?;
        Ok(Some(out))
    }

    pub(super) fn capture_aligned_ckpt_if_boundary(
        &mut self,
        seq_slot: usize,
    ) -> Result<(), ModelError> {
        let pos = self.seq_states[seq_slot].pos;
        let page_toks = self.kv_layout.tokens_per_page;
        if pos > 0 && pos.is_multiple_of(page_toks) && self.ckpt_bytes > 0 {
            let mut buf = vec![0u8; self.ckpt_bytes];
            self.rt
                .copy_dtoh_sync(&mut buf, self.seq_states[seq_slot].s_state_buf)?;
            self.seq_states[seq_slot].record_aligned_ckpt(pos, buf);
        }
        Ok(())
    }

    pub fn decode_batch(
        &mut self,
        items: &[(usize, u32)],
        tap: &mut EagerDebugTap,
    ) -> Result<Vec<Mistral5ForwardOutput>, ModelError> {
        let slices: Vec<(usize, [u32; 1])> = items.iter().map(|&(s, t)| (s, [t])).collect();
        let refs: Vec<(usize, &[u32])> = slices.iter().map(|(s, t)| (*s, t.as_slice())).collect();
        let (outs, _) =
            self.decode_verify_batch_inner(&refs, tap, FullLogitsMode::Owned, false, None)?;
        Ok(outs)
    }

    pub fn decode_single_into(
        &mut self,
        seq_slot: usize,
        token: u32,
        logits_out: &mut Vec<f32>,
    ) -> Result<(), ModelError> {
        let mut no_tap = EagerDebugTap::disabled();
        let tok = [token];
        let _ = self.decode_verify_batch_inner(
            &[(seq_slot, tok.as_slice())],
            &mut no_tap,
            FullLogitsMode::IntoBufs {
                logits: logits_out,
                h_finals: None,
            },
            false,
            None,
        )?;
        Ok(())
    }

    pub fn decode_batch_greedy(
        &mut self,
        items: &[(usize, u32)],
    ) -> Result<Vec<(u32, f32)>, ModelError> {
        let mut no_tap = EagerDebugTap::disabled();
        let slices: Vec<(usize, [u32; 1])> = items.iter().map(|&(s, t)| (s, [t])).collect();
        let refs: Vec<(usize, &[u32])> = slices.iter().map(|(s, t)| (*s, t.as_slice())).collect();
        let (_, greedy) =
            self.decode_verify_batch_inner(&refs, &mut no_tap, FullLogitsMode::None, false, None)?;
        Ok(greedy)
    }

    pub fn decode_batch_sampled(
        &mut self,
        items: &[(usize, u32)],
        sample: GpuSampleSpec,
    ) -> Result<Vec<(u32, f32)>, ModelError> {
        let mut no_tap = EagerDebugTap::disabled();
        let slices: Vec<(usize, [u32; 1])> = items.iter().map(|&(s, t)| (s, [t])).collect();
        let refs: Vec<(usize, &[u32])> = slices.iter().map(|(s, t)| (*s, t.as_slice())).collect();
        let (_, sampled) = self.decode_verify_batch_inner(
            &refs,
            &mut no_tap,
            FullLogitsMode::None,
            false,
            Some(sample),
        )?;
        Ok(sampled)
    }

    pub fn verify_batch_greedy(
        &mut self,
        items: &[(usize, &[u32])],
    ) -> Result<Vec<Vec<(u32, f32)>>, ModelError> {
        self.ensure_not_demoted()?;
        if items.is_empty() || items.len() > MAX_BATCH {
            return Err(ModelError::InvalidConfig(format!(
                "verify_batch_greedy requires 1..={MAX_BATCH} items, got {}",
                items.len()
            )));
        }
        let tokens_per_seq = items[0].1.len();
        let mut no_tap = EagerDebugTap::disabled();
        let (_, greedy) =
            self.decode_verify_batch_inner(items, &mut no_tap, FullLogitsMode::None, true, None)?;
        let mut out = Vec::with_capacity(items.len());
        for bi in 0..items.len() {
            out.push(greedy[bi * tokens_per_seq..(bi + 1) * tokens_per_seq].to_vec());
        }
        Ok(out)
    }

    pub(super) fn decode_verify_batch_inner(
        &mut self,
        items: &[(usize, &[u32])],
        tap: &mut EagerDebugTap,
        full_mode: FullLogitsMode<'_>,
        record_gdp_replay: bool,
        sample_spec: Option<GpuSampleSpec>,
    ) -> Result<ForwardOutputs, ModelError> {
        self.ensure_not_demoted()?;
        if items.is_empty() || items.len() > MAX_BATCH {
            return Err(ModelError::InvalidConfig(format!(
                "decode_batch requires 1..={MAX_BATCH} items, got {}",
                items.len()
            )));
        }
        if items.len() == 2 && items[0].0 == items[1].0 {
            return Err(ModelError::InvalidConfig(
                "decode_batch items must reference distinct seq slots".into(),
            ));
        }
        let batch = items.len();
        let tokens_per_seq = items[0].1.len();
        let total_t = batch * tokens_per_seq;
        if tokens_per_seq == 0
            || tokens_per_seq > MAX_VERIFY_REPLAY
            || total_t > MAX_GRAPH_TOKENS
            || items.iter().any(|(_, t)| t.len() != tokens_per_seq)
        {
            return Err(ModelError::InvalidConfig(format!(
                "decode_verify_batch requires uniform tokens with total_t <= {MAX_GRAPH_TOKENS}, got batch={batch} tokens_per_seq={tokens_per_seq}"
            )));
        }
        self.rt.bind_current_thread()?;
        let t_step_wall = Instant::now();
        self.verify_gdp_replay_lens = [0; MAX_BATCH];
        self.phase_profile.decode_calls += 1;
        let t_setup = Instant::now();
        self.poll_and_sync_promotions(false)?;
        self.flush_pending_verify_routing()?;
        for &(_, toks) in items {
            self.draft_vocab.observe_tokens(toks);
        }
        for b in 0..2 {
            if self.bell_scatter_in_use[b] {
                self.bell_scatter_ev[b].synchronize()?;
                self.bell_scatter_in_use[b] = false;
            }
        }

        let h = self.m5_config.hidden_size;
        let top_k = self.m5_config.expert_used_count;
        let vocab = self.m5_config.vocab_size;
        let enable_pdl = self.rt.info.is_sm120();

        let mut flat_tokens = [0u32; MAX_GRAPH_TOKENS];
        let mut seq_slots = [0usize; MAX_BATCH];
        let mut seq_pos_before = [0usize; MAX_BATCH];
        let mut page_counts = [0usize; MAX_BATCH];
        let mut max_kv_len = 0usize;

        self.verify_logits_rows = 0;
        self.wait_host_pinned_idle()?;
        for (bi, &(seq_slot, toks)) in items.iter().enumerate() {
            if seq_slot >= MAX_BATCH {
                return Err(ModelError::InvalidConfig(format!(
                    "seq_slot {seq_slot} >= {MAX_BATCH}"
                )));
            }
            let pos = self.seq_states[seq_slot].pos;
            seq_pos_before[bi] = pos;
            self.ensure_seq_pages(seq_slot, pos + tokens_per_seq)?;
            seq_slots[bi] = seq_slot;
            page_counts[bi] = if self.n_sdsa > 0 {
                self.seq_states[seq_slot].block_tables[0].len()
            } else {
                0
            };
            let scalars = self.step_scalars_host.as_u32_mut();
            for (ti, &tok) in toks.iter().enumerate() {
                let g_idx = bi * tokens_per_seq + ti;
                flat_tokens[g_idx] = tok;
                scalars[g_idx] = (pos + ti) as u32;
                scalars[24 + g_idx] = bi as u32;
            }
            scalars[16 + bi] = (pos + tokens_per_seq) as u32;
            max_kv_len = max_kv_len.max(pos + tokens_per_seq);
        }

        {
            let gather_slice = &mut self.embd_gather_host.as_bytes_mut()[..total_t * h * 2];
            self.host_embd
                .gather_rows_into(&flat_tokens[..total_t], gather_slice);
        }
        self.rt.copy_htod_pinned_async(
            self.scratch.embd_bf16,
            &self.embd_gather_host,
            0,
            total_t * h * 2,
            self.rt.compute_stream,
        )?;
        self.rt.copy_htod_pinned_async(
            self.step_params.pos,
            &self.step_scalars_host,
            0,
            total_t * 4,
            self.rt.compute_stream,
        )?;
        self.rt.copy_htod_pinned_async(
            self.step_params.kv_lens,
            &self.step_scalars_host,
            16 * 4,
            batch * 4,
            self.rt.compute_stream,
        )?;
        if self.last_seq_ids_shape != Some((batch, tokens_per_seq)) {
            self.rt.copy_htod_pinned_async(
                self.step_params.seq_ids,
                &self.step_scalars_host,
                24 * 4,
                total_t * 4,
                self.rt.compute_stream,
            )?;
            self.last_seq_ids_shape = Some((batch, tokens_per_seq));
        }

        let bt_key = (batch, seq_slots, page_counts);
        if self.last_bt_state != Some(bt_key) {
            let stride = self.step_params.block_table_stride;
            for l in 0..self.n_sdsa {
                for (bi, &(seq_slot, _)) in items.iter().enumerate() {
                    let bt = &self.seq_states[seq_slot].block_tables[l];
                    if !bt.is_empty() {
                        let dst = self.step_params.block_tables
                            + ((l * MAX_BATCH + bi) * stride * 4) as u64;
                        self.rt.copy_htod_async(dst, bt, self.rt.compute_stream)?;
                    }
                }
            }
            self.last_bt_state = Some(bt_key);
        }

        let s_key = (batch, seq_slots);
        if self.n_gdp > 0 && self.last_s_ptrs_state != Some(s_key) {
            let n_u64 = self.n_gdp * MAX_BATCH;
            let layer_stride = self.s_state_layer_bytes + self.conv_state_layer_bytes;
            let s_layer_bytes = self.s_state_layer_bytes as u64;
            let s_bases = [
                self.seq_states[0].s_state_buf,
                self.seq_states[1].s_state_buf,
            ];
            {
                let ptrs = self.s_ptrs_host.as_mut_slice::<u64>();
                ptrs[..n_u64 * 2].fill(0);
                for g in 0..self.n_gdp {
                    for (bi, &(seq_slot, _)) in items.iter().enumerate() {
                        let base = s_bases[seq_slot] + (g * layer_stride) as u64;
                        ptrs[g * MAX_BATCH + bi] = base;
                        ptrs[n_u64 + g * MAX_BATCH + bi] = base + s_layer_bytes;
                    }
                }
            }
            self.rt.copy_htod_pinned_async(
                self.step_params.s_state_ptrs,
                &self.s_ptrs_host,
                0,
                n_u64 * 8,
                self.rt.compute_stream,
            )?;
            self.rt.copy_htod_pinned_async(
                self.step_params.conv_state_ptrs,
                &self.s_ptrs_host,
                n_u64 * 8,
                n_u64 * 8,
                self.rt.compute_stream,
            )?;
            self.last_s_ptrs_state = Some(s_key);
        }

        if !self.all_on_card && self.bell.is_some() {
            self.step_scalars_host.as_u32_mut()[48] = self.bell_seq;
            self.rt.copy_htod_pinned_async(
                self.step_params.seq_counter,
                &self.step_scalars_host,
                48 * 4,
                4,
                self.rt.compute_stream,
            )?;
        }
        self.host_pinned_ev.record(self.rt.compute_stream)?;
        self.host_pinned_in_use = true;

        let max_ctx = self.m5_config.context_length.max(256);
        let min_kv_bucket = self.m5_config.idx_top_k.min(max_ctx).max(256);
        let kv_bucket = sdsa_kv_bucket(max_kv_len, min_kv_bucket, max_ctx);
        self.phase_profile.decode_setup_ns += t_setup.elapsed().as_nanos() as u64;

        let mut captured_layers: Vec<CapturedLayerOutput> = Vec::new();
        let mut used_host_bell = false;
        let use_single_graph_bell = !self.all_on_card
            && self.bell.is_some()
            && total_t <= MAX_GRAPH_TOKENS
            && total_t * top_k <= MAX_BELL_TASKS
            && self.rt.info.is_sm120();
        let use_stream_wait = total_t <= MAX_GRAPH_TOKENS
            && !self.all_on_card
            && self.rt.can_stream_mem_ops()
            && self.bell.is_some();
        let use_hybrid_split =
            !use_single_graph_bell && total_t >= 2 && total_t * top_k <= 80 && use_stream_wait;
        let need_full_logits = full_mode.wants_full();
        let use_vhead = !need_full_logits && self.head_proxy != 0 && total_t <= MAX_LOGITS_BATCH;
        let ran_eager = tap.is_enabled() || self.profile_gpu_phases;

        let _bell_active_guard = if use_single_graph_bell && !ran_eager {
            self.bell.as_ref().map(|b| b.enter_active_window())
        } else {
            None
        };
        if ran_eager {
            if tap.is_enabled() {
                tap.clear();
            }
            captured_layers =
                self.run_decode_eager(batch, tokens_per_seq, kv_bucket, record_gdp_replay, tap)?;
            self.verify_logits_exact = true;
        } else {
            let prof_ts = self.profile_timestamps;
            let key = GraphKey {
                batch_size: batch,
                tokens_per_seq,
                kv_bucket,
                all_on_card: self.all_on_card,
                record_gdp_replay,
                hybrid_cold_split: use_hybrid_split,
                single_graph_bell: use_single_graph_bell,
                use_vhead,
                profile_timestamps: prof_ts,
                has_adapter: self.adapters.lora_active
                    || (!self.all_on_card && !use_single_graph_bell && self.adapters.abl4_active),
            };
            if !self.graphs.contains_key(&key) {
                self.capture_decode_graph(key)?;
            }
            self.verify_logits_exact = !use_vhead;
            let num_segs = self.graphs[&key].graph.len();
            let mut seg_idx = 0usize;
            let mut moe_i = 0usize;
            let bell_done_seq_dev = self.bell_ctrl.dev_ptr() + 4;
            let exp_lat = self.m5_config.expert_latent_length;
            let num_tasks = total_t * top_k;
            while seg_idx < num_segs {
                let kind = self.graphs[&key].seg_kinds[seg_idx];
                let t_gl = Instant::now();
                self.graphs[&key]
                    .graph
                    .launch_segment(seg_idx, self.rt.compute_stream)?;
                self.phase_profile.decode_graph_launch_ns += t_gl.elapsed().as_nanos() as u64;
                match kind {
                    SegmentKind::Normal => {
                        seg_idx += 1;
                    }
                    SegmentKind::MoEHybridMetaEnd { moe_idx } => {
                        let t_gl2 = Instant::now();
                        let compute_stream = self.rt.compute_stream;
                        let eids_dev = self.scratch.moe_expert_ids;
                        let lat_dev = self.scratch.moe_lat;
                        let rt = std::sync::Arc::clone(&self.rt);
                        rt.copy_dtoh_pinned_async(
                            &mut self.prefill_eids_host,
                            0,
                            eids_dev,
                            num_tasks * 4,
                            compute_stream,
                        )?;
                        rt.copy_dtoh_slice_async(
                            &mut self.prefill_lat_host.as_f32_mut()[..total_t * exp_lat],
                            lat_dev,
                            compute_stream,
                        )?;
                        self.meta_ev.record(compute_stream)?;

                        seg_idx += 1;
                        self.graphs[&key]
                            .graph
                            .launch_segment(seg_idx, compute_stream)?;
                        self.phase_profile.decode_graph_launch_ns +=
                            t_gl2.elapsed().as_nanos() as u64;

                        let t_rs = Instant::now();
                        self.meta_ev.synchronize()?;
                        self.phase_profile.decode_ring_sync_ns += t_rs.elapsed().as_nanos() as u64;

                        if self.run_hybrid_verify_cold_after_meta(
                            compute_stream,
                            moe_idx,
                            total_t,
                            enable_pdl,
                        )? {
                            used_host_bell = true;
                        }

                        seg_idx += 1;
                        let t_gl3 = Instant::now();
                        self.graphs[&key]
                            .graph
                            .launch_segment(seg_idx, compute_stream)?;
                        self.phase_profile.decode_graph_launch_ns +=
                            t_gl3.elapsed().as_nanos() as u64;
                        seg_idx += 1;
                    }
                    SegmentKind::MoEHybridOverlapEnd => {
                        seg_idx += 1;
                    }
                    SegmentKind::MoERingEnd => {
                        let t_gl2 = Instant::now();
                        self.bell_seq = self.bell_seq.wrapping_add(1);
                        let expected_seq = self.bell_seq;
                        if use_stream_wait {
                            let ev_idx = moe_i.min(self.ring_evs.len() - 1);
                            self.ring_evs[ev_idx].record(self.rt.compute_stream)?;
                            moe_i += 1;

                            seg_idx += 1;
                            self.graphs[&key]
                                .graph
                                .launch_segment(seg_idx, self.rt.compute_stream)?;
                            self.phase_profile.decode_graph_launch_ns +=
                                t_gl2.elapsed().as_nanos() as u64;

                            if let Some(ref bell) = self.bell {
                                let db = bell.doorbell_seq();
                                if (db.wrapping_sub(expected_seq) as i32) < 0 {
                                    let t_rs = Instant::now();
                                    self.ring_evs[ev_idx].synchronize()?;
                                    self.phase_profile.decode_ring_sync_ns +=
                                        t_rs.elapsed().as_nanos() as u64;
                                }
                                let dn = bell.done_seq();
                                if (dn.wrapping_sub(expected_seq) as i32) < 0 {
                                    bell.wake_if_sleeping();
                                }
                            }

                            let t_gl3 = Instant::now();
                            self.rt.stream_wait_value32(
                                self.rt.compute_stream,
                                bell_done_seq_dev,
                                expected_seq,
                                CU_STREAM_WAIT_VALUE_EQ,
                            )?;

                            seg_idx += 1;
                            self.graphs[&key]
                                .graph
                                .launch_segment(seg_idx, self.rt.compute_stream)?;
                            self.phase_profile.decode_graph_launch_ns +=
                                t_gl3.elapsed().as_nanos() as u64;
                            seg_idx += 1;
                        } else {
                            self.ring_ev.record(self.rt.compute_stream)?;
                            seg_idx += 1;
                            self.graphs[&key]
                                .graph
                                .launch_segment(seg_idx, self.rt.compute_stream)?;
                            self.phase_profile.decode_graph_launch_ns +=
                                t_gl2.elapsed().as_nanos() as u64;

                            let t_rs = Instant::now();
                            self.ring_ev.synchronize()?;
                            self.phase_profile.decode_ring_sync_ns +=
                                t_rs.elapsed().as_nanos() as u64;
                            let t_bw = Instant::now();
                            if let Some(ref bell) = self.bell {
                                bell.wake_if_sleeping();
                                bell.wait_done(expected_seq);
                            }
                            self.phase_profile.decode_bell_wait_ns +=
                                t_bw.elapsed().as_nanos() as u64;

                            seg_idx += 1;
                            let t_gl3 = Instant::now();
                            self.graphs[&key]
                                .graph
                                .launch_segment(seg_idx, self.rt.compute_stream)?;
                            self.phase_profile.decode_graph_launch_ns +=
                                t_gl3.elapsed().as_nanos() as u64;
                            seg_idx += 1;
                        }
                    }
                    SegmentKind::MoEOverlapEnd => {
                        seg_idx += 1;
                    }
                }
            }
        }

        let t_dtoh = Instant::now();
        let prof_ts_active = self.profile_timestamps && !ran_eager;
        let tail_stamp_base = self.blocks.len() * 12;
        if let Some(spec) = sample_spec {
            self.emit_decode_stamp(
                self.rt.compute_stream,
                prof_ts_active,
                tail_stamp_base + 2,
                enable_pdl,
            )?;
            let vs_ptr = if !self.verify_logits_exact {
                self.scratch.head_proxy_scratch
                    + KernelLibrary::mx_vhead_vs_offset(total_t as u32, h as u32) as u64
            } else {
                0
            };
            self.kernels.mx_sample_logits_top64_f32(
                self.rt.compute_stream,
                MxSampleLogitsTop64Params {
                    y: self.scratch.logits_f32,
                    vhead_vs_ptr: vs_ptr,
                    out_token_ids: self.scratch.argmax_idx,
                    out_pmax: self.scratch.argmax_val,
                    vocab: vocab as u32,
                    m: total_t as u32,
                    ld_y: vocab as u64,
                    temperature: spec.temperature,
                    top_p: spec.top_p,
                    top_k: spec.top_k,
                    min_p: spec.min_p,
                    seed: spec.seed,
                    base_step: spec.base_step,
                    enable_pdl,
                },
            )?;
            self.emit_decode_stamp(
                self.rt.compute_stream,
                prof_ts_active,
                tail_stamp_base + 3,
                enable_pdl,
            )?;
        } else if ran_eager {
            self.aux.argmax_pmax_f32(
                self.rt.compute_stream,
                self.scratch.logits_f32,
                self.scratch.argmax_idx,
                self.scratch.argmax_val,
                total_t as u32,
                vocab as u32,
                enable_pdl,
            )?;
        }
        for (bi, &(seq_slot, _)) in items.iter().enumerate() {
            let last_tok_idx = (bi + 1) * tokens_per_seq - 1;
            let src_h = self.scratch.x_attn + (last_tok_idx * h * 4) as u64;
            self.rt.copy_dtod_async(
                self.seq_states[seq_slot].last_h_final,
                src_h,
                h * 4,
                self.rt.compute_stream,
            )?;
            self.seq_states[seq_slot].has_last_h = true;
            self.seq_states[seq_slot].pos += tokens_per_seq;
            if record_gdp_replay {
                self.verify_gdp_replay_slots[bi] = seq_slot;
                self.verify_gdp_replay_lens[bi] = tokens_per_seq;
            }
        }
        if record_gdp_replay {
            self.verify_logits_rows = total_t;
        }

        let (rb_val_off, rb_topk_off, _, rb_vhead_off, rb_decode_stamps_off, _, _) =
            Self::readback_layout_offsets(self.blocks.len(), self.n_moe, top_k);
        let decode_stamp_count = Self::decode_stamp_count_for_blocks(self.blocks.len());
        let read_vhead_scratch = !self.verify_logits_exact && self.scratch.head_proxy_scratch != 0;
        let compute_stream = self.rt.compute_stream;
        let argmax_idx_dev = self.scratch.argmax_idx;
        let argmax_val_dev = self.scratch.argmax_val;
        let step_topk_dev = self.step_params.step_topk_ids;
        let decode_stamps_dev = self.step_params.decode_stamps_dev;
        let vhead_readback_dev = if read_vhead_scratch {
            self.scratch.head_proxy_scratch
                + (KernelLibrary::mx_vhead_vs_offset(total_t as u32, h as u32)
                    + VHEAD_SCRATCH_RESCORED_CNT_OFFSET) as u64
        } else {
            0
        };
        let x_attn_dev = self.scratch.x_attn;
        let logits_dev = self.scratch.logits_f32;
        let rt = std::sync::Arc::clone(&self.rt);
        rt.copy_dtoh_pinned_async(
            &mut self.decode_readback_host,
            0,
            argmax_idx_dev,
            total_t * 4,
            compute_stream,
        )?;
        rt.copy_dtoh_pinned_async(
            &mut self.decode_readback_host,
            rb_val_off,
            argmax_val_dev,
            total_t * 4,
            compute_stream,
        )?;
        if self.n_moe > 0 {
            rt.copy_dtoh_pinned_async(
                &mut self.decode_readback_host,
                rb_topk_off,
                step_topk_dev,
                self.n_moe * MAX_GRAPH_TOKENS * top_k * 4,
                compute_stream,
            )?;
        }
        if read_vhead_scratch {
            rt.copy_dtoh_pinned_async(
                &mut self.decode_readback_host,
                rb_vhead_off,
                vhead_readback_dev,
                36,
                compute_stream,
            )?;
        }
        if prof_ts_active {
            rt.copy_dtoh_pinned_async(
                &mut self.decode_readback_host,
                rb_decode_stamps_off,
                decode_stamps_dev,
                decode_stamp_count * 8,
                compute_stream,
            )?;
        }
        if used_host_bell {
            self.step_scalars_host.as_u32_mut()[48] = self.bell_seq;
            rt.copy_htod_pinned_async(
                self.step_params.seq_counter,
                &self.step_scalars_host,
                48 * 4,
                4,
                compute_stream,
            )?;
        }
        let want_h_finals = matches!(
            full_mode,
            FullLogitsMode::Owned
                | FullLogitsMode::IntoBufs {
                    h_finals: Some(_),
                    ..
                }
        );
        if need_full_logits {
            if want_h_finals {
                rt.copy_dtoh_pinned_async(
                    &mut self.h_finals_readback_host,
                    0,
                    x_attn_dev,
                    total_t * h * 4,
                    compute_stream,
                )?;
            }
            rt.copy_dtoh_pinned_async(
                &mut self.logits_readback_host,
                0,
                logits_dev,
                total_t * vocab * 4,
                compute_stream,
            )?;
        }
        self.decode_done_ev.record(compute_stream)?;

        let t_wait = Instant::now();
        self.decode_done_ev.synchronize()?;
        self.host_pinned_in_use = false;
        self.mtp_k0_pinned_in_use = false;
        drop(_bell_active_guard);
        self.phase_profile.decode_bell_wait_ns += t_wait.elapsed().as_nanos() as u64;
        if use_single_graph_bell
            && !ran_eager
            && let Some(ref bell) = self.bell
        {
            self.bell_seq = bell.doorbell_seq();
        }
        if use_hybrid_split {
            self.drain_prefill_banks()?;
            self.prefill_hot_meta_in_use = false;
        }

        let mut greedy_out = Vec::with_capacity(total_t);
        {
            let rb_u32 = self.decode_readback_host.as_u32_slice();
            let rb_f32 = self.decode_readback_host.as_f32_slice();
            let val_u32_off = rb_val_off / 4;
            for ti in 0..total_t {
                let tok = rb_u32[ti];
                let val = rb_f32[val_u32_off + ti];
                greedy_out.push((tok, val));
            }
        }
        for &(tok, _) in &greedy_out {
            if (tok as usize) < vocab {
                self.draft_vocab.observe_token(tok);
            }
        }

        let mut outputs = Vec::new();
        match full_mode {
            FullLogitsMode::None => {}
            FullLogitsMode::Owned => {
                let all_logits = &self.logits_readback_host.as_f32_slice()[..total_t * vocab];
                let h_finals = &self.h_finals_readback_host.as_f32_slice()[..total_t * h];
                outputs.reserve(total_t);
                for ti in 0..total_t {
                    let layers = if ti + 1 == total_t {
                        std::mem::take(&mut captured_layers)
                    } else {
                        Vec::new()
                    };
                    outputs.push(Mistral5ForwardOutput {
                        logits: all_logits[ti * vocab..(ti + 1) * vocab].to_vec(),
                        h_final: h_finals[ti * h..(ti + 1) * h].to_vec(),
                        layers,
                    });
                }
            }
            FullLogitsMode::IntoBufs { logits, h_finals } => {
                let total_logits = total_t * vocab;
                logits.resize(total_logits, 0.0);
                logits.copy_from_slice(&self.logits_readback_host.as_f32_slice()[..total_logits]);
                if let Some(hf) = h_finals {
                    let total_h = total_t * h;
                    hf.resize(total_h, 0.0);
                    hf.copy_from_slice(&self.h_finals_readback_host.as_f32_slice()[..total_h]);
                }
            }
        }

        for &(seq_slot, _) in items {
            self.capture_aligned_ckpt_if_boundary(seq_slot)?;
        }
        self.phase_profile.decode_post_dtoh_ns += t_dtoh.elapsed().as_nanos() as u64;

        let mut unique_rescored_lb = 0u64;
        let mut vhead_uncertain = false;
        if read_vhead_scratch {
            let vh_u32_off = rb_vhead_off / 4;
            let vh_slice = &self.decode_readback_host.as_u32_slice()[vh_u32_off..vh_u32_off + 9];
            let col_mask = if total_t >= 32 {
                u32::MAX
            } else {
                (1u32 << total_t) - 1
            };
            let masked_uncertain = vh_slice[8] & col_mask;
            self.vhead_stats.vhead_steps += 1;
            self.vhead_stats.vhead_cols += total_t as u64;
            if masked_uncertain != 0 {
                self.vhead_stats.vhead_fallback_steps += 1;
                self.vhead_stats.vhead_fallback_cols += masked_uncertain.count_ones() as u64;
                vhead_uncertain = true;
            }
            let mut max_rc = 0u32;
            let mut sum_rc = 0u64;
            for &rc in &vh_slice[..total_t.min(8)] {
                sum_rc = sum_rc.saturating_add(rc as u64);
                max_rc = max_rc.max(rc);
            }
            self.vhead_stats.vhead_rescored_rows_total = self
                .vhead_stats
                .vhead_rescored_rows_total
                .saturating_add(sum_rc);
            unique_rescored_lb = (max_rc as usize).min(vocab) as u64;
        }

        if prof_ts_active {
            let stamps_u64_off = rb_decode_stamps_off / 8;
            let stamps_copy: Vec<u64> = self.decode_readback_host.as_slice::<u64>()
                [stamps_u64_off..stamps_u64_off + decode_stamp_count]
                .to_vec();
            let segmented_bell = !self.all_on_card && !use_single_graph_bell;
            self.record_decode_timestamps(
                tokens_per_seq,
                &stamps_copy,
                !self.all_on_card && use_single_graph_bell,
                segmented_bell,
                use_hybrid_split,
                sample_spec.is_some(),
                !self.verify_logits_exact,
            );
        }

        let mut unique_vram_experts = 0u64;
        if self.n_moe > 0 {
            let topk_u32_off = rb_topk_off / 4;
            let topk_len = self.n_moe * MAX_GRAPH_TOKENS * top_k;
            let raw_topk =
                &self.decode_readback_host.as_u32_slice()[topk_u32_off..topk_u32_off + topk_len];
            let step_tok_topk = total_t * top_k;
            let mut seen = [0u32; MAX_GRAPH_TOKENS * 16];
            for m in 0..self.n_moe {
                let base = m * MAX_GRAPH_TOKENS * top_k;
                let mut seen_len = 0usize;
                for &eid_u32 in &raw_topk[base..base + step_tok_topk] {
                    let eid = eid_u32 as usize;
                    if eid >= self.expert_count {
                        continue;
                    }
                    if seen[..seen_len].contains(&eid_u32) {
                        continue;
                    }
                    if seen_len < seen.len() {
                        seen[seen_len] = eid_u32;
                        seen_len += 1;
                    }
                    if self.expert_cache.vram_slot_ptr(m, eid) != 0 {
                        unique_vram_experts += 1;
                    }
                }
            }
        }

        let dense_step_bytes = self
            .decode_dense_read_bytes
            .saturating_add((total_t * h * 2) as u64);
        let lm_row_bytes = self
            .output_weight
            .dtype
            .bytes_for_elements(self.output_weight.cols) as u64;
        let output_weight_bytes = (self.output_weight.rows as u64).saturating_mul(lm_row_bytes);
        let lm_step_bytes = if self.verify_logits_exact {
            output_weight_bytes
        } else {
            (self.head_proxy_bytes as u64)
                .saturating_add(unique_rescored_lb.saturating_mul(lm_row_bytes))
                .saturating_add(if vhead_uncertain {
                    output_weight_bytes
                } else {
                    0
                })
        };
        let moe_vram_bytes = unique_vram_experts.saturating_mul(self.expert_blob_bytes as u64);
        let idx_key_bytes = self.kv_layout.indexer_row_bytes as u64;
        let kv_tok_bytes = self.kv_layout.kv_row_bytes as u64;
        let idx_top_k = self.m5_config.idx_top_k as u64;
        let mut sdsa_kv_bytes = 0u64;
        for &pos0 in seq_pos_before.iter().take(batch) {
            for ti in 0..tokens_per_seq {
                let kv_i = (pos0 + ti + 1) as u64;
                let per_layer = kv_i
                    .saturating_mul(idx_key_bytes)
                    .saturating_add(kv_i.min(idx_top_k).saturating_mul(kv_tok_bytes));
                sdsa_kv_bytes =
                    sdsa_kv_bytes.saturating_add((self.n_sdsa as u64).saturating_mul(per_layer));
            }
        }
        let gdp_state_bytes = (self.n_gdp as u64)
            .saturating_mul(batch as u64)
            .saturating_mul(2)
            .saturating_mul((self.s_state_layer_bytes + self.conv_state_layer_bytes) as u64);
        let step_gpu_bytes = dense_step_bytes
            .saturating_add(lm_step_bytes)
            .saturating_add(moe_vram_bytes)
            .saturating_add(sdsa_kv_bytes)
            .saturating_add(gdp_state_bytes);
        self.decode_gpu_bytes_total = self.decode_gpu_bytes_total.saturating_add(step_gpu_bytes);
        if prof_ts_active {
            self.decode_ts_gpu_bytes_total = self
                .decode_ts_gpu_bytes_total
                .saturating_add(step_gpu_bytes);
        }
        self.decode_byte_steps += 1;

        let t_promo = Instant::now();
        if self.n_moe > 0 {
            let topk_u32_off = rb_topk_off / 4;
            let topk_len = self.n_moe * MAX_GRAPH_TOKENS * top_k;
            let raw_topk =
                &self.decode_readback_host.as_u32_slice()[topk_u32_off..topk_u32_off + topk_len];
            let mut layer_experts = Vec::with_capacity(self.n_moe);
            for m in 0..self.n_moe {
                let base = m * MAX_GRAPH_TOKENS * top_k;
                let mut v = Vec::with_capacity(total_t * top_k);
                for &id in &raw_topk[base..base + total_t * top_k] {
                    v.push(id as usize);
                }
                layer_experts.push(v);
            }
            if record_gdp_replay && tokens_per_seq > 1 {
                self.pending_verify_routing = Some(PendingVerifyRouting::new(
                    layer_experts,
                    batch,
                    tokens_per_seq,
                    seq_slots,
                ));
            } else {
                let inflight_ops: usize =
                    self.in_flight_promotions.iter().map(|b| b.ops.len()).sum();
                let cap = ExpertCacheBank::default_decode_promo_cap(total_t);
                let promo_budget = cap.saturating_sub(inflight_ops);
                let _ = self.expert_cache.record_step_async_tokens_with_phase(
                    &layer_experts,
                    total_t,
                    promo_budget,
                    CachePhase::Decode,
                );
                let queued = self.expert_cache.drain_pending_promotions();
                self.schedule_async_promotions(queued)?;
            }
        }
        self.phase_profile.decode_promo_ns += t_promo.elapsed().as_nanos() as u64;
        self.decode_wall_ns = self
            .decode_wall_ns
            .saturating_add(t_step_wall.elapsed().as_nanos() as u64);

        Ok((outputs, greedy_out))
    }

    pub(super) fn run_decode_eager(
        &mut self,
        batch: usize,
        tokens_per_seq: usize,
        kv_bucket: usize,
        record_gdp_replay: bool,
        tap: &mut EagerDebugTap,
    ) -> Result<Vec<CapturedLayerOutput>, ModelError> {
        let total_t = batch * tokens_per_seq;
        let stream = self.rt.compute_stream;
        let enable_pdl = self.rt.info.is_sm120();
        let h = self.m5_config.hidden_size;
        let s_cnt = self.m5_config.residual_stream_count;
        let top_k = self.m5_config.expert_used_count;
        let exp_lat = self.m5_config.expert_latent_length;
        let exp_ff = self.m5_config.expert_feed_forward_length;
        let clamp = self.m5_config.activation_clamp as f32;

        self.aux.replicate_embd_to_streams(
            stream,
            self.scratch.embd_bf16,
            self.scratch.streams,
            total_t as u32,
            h as u32,
            enable_pdl,
        )?;

        let sync_phases = self.profile_gpu_phases;
        let mut captured_layers = Vec::with_capacity(self.blocks.len());
        let n_blocks = self.blocks.len();
        for b_idx in 0..n_blocks {
            let block = self.blocks[b_idx];
            self.emit_block_prefix_and_mixer_reads(stream, &block, total_t, enable_pdl)?;
            let mut tap_rl: Option<Vec<f32>> = None;
            let mut tap_tk: Option<Vec<u32>> = None;

            match block {
                BlockWeightPtrs::Gdp { spec, moe, .. }
                | BlockWeightPtrs::Sdsa { spec, moe, .. } => {
                    let is_sdsa = matches!(block, BlockWeightPtrs::Sdsa { .. });
                    if let Some(m) = moe {
                        let t_r = Instant::now();
                        self.emit_moe_router_and_lat_down(
                            stream,
                            spec.layer_idx,
                            &m,
                            total_t,
                            true,
                            enable_pdl,
                        )?;
                        let dst_tk = self.step_params.step_topk_ids
                            + (m.moe_idx * MAX_GRAPH_TOKENS * top_k * 4) as u64;
                        self.rt.copy_dtod_async(
                            dst_tk,
                            self.scratch.moe_expert_ids,
                            total_t * top_k * 4,
                            stream,
                        )?;
                        if sync_phases {
                            self.rt.blocking_sync_compute()?;
                            self.phase_profile.decode_gpu_moe_router_ns +=
                                t_r.elapsed().as_nanos() as u64;
                        }
                        if tap.is_enabled() {
                            let mut rl = vec![0.0f32; self.expert_count];
                            self.rt.copy_dtoh_sync(
                                &mut rl,
                                self.scratch.moe_router_logits
                                    + ((total_t - 1) * self.expert_count * 4) as u64,
                            )?;
                            let mut tk = vec![0u32; top_k];
                            self.rt.copy_dtoh_sync(
                                &mut tk,
                                self.scratch.moe_expert_ids + ((total_t - 1) * top_k * 4) as u64,
                            )?;
                            tap_rl = Some(rl);
                            tap_tk = Some(tk);
                        }

                        if self.all_on_card {
                            let t_mg = Instant::now();
                            self.emit_moe_vram_grouped_gemv(
                                stream, m.moe_idx, total_t, enable_pdl,
                            )?;
                            if sync_phases {
                                self.rt.blocking_sync_compute()?;
                                self.phase_profile.decode_gpu_moe_gpu_ns +=
                                    t_mg.elapsed().as_nanos() as u64;
                            }
                            let t_mx = Instant::now();
                            self.emit_mixer_and_optional_shexp(
                                stream,
                                &block,
                                batch,
                                tokens_per_seq,
                                kv_bucket,
                                record_gdp_replay,
                                enable_pdl,
                            )?;
                            if sync_phases {
                                self.rt.blocking_sync_compute()?;
                                let d = t_mx.elapsed().as_nanos() as u64;
                                if is_sdsa {
                                    self.phase_profile.decode_gpu_sdsa_ns += d;
                                } else {
                                    self.phase_profile.decode_gpu_gdp_ns += d;
                                }
                            }
                            let t_fin = Instant::now();
                            self.emit_moe_finish_lat_and_write(
                                stream, spec, &m, total_t, false, true, false, enable_pdl,
                            )?;
                            if sync_phases {
                                self.rt.blocking_sync_compute()?;
                                self.phase_profile.decode_gpu_moe_finish_ns +=
                                    t_fin.elapsed().as_nanos() as u64;
                            }
                        } else {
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
                            self.ring_ev.record(stream)?;
                            self.bell_seq = self.bell_seq.wrapping_add(1);
                            let expected_seq = self.bell_seq;

                            let t_mg = Instant::now();
                            self.emit_moe_vram_grouped_gemv(
                                stream, m.moe_idx, total_t, enable_pdl,
                            )?;
                            if sync_phases {
                                self.rt.blocking_sync_compute()?;
                                self.phase_profile.decode_gpu_moe_gpu_ns +=
                                    t_mg.elapsed().as_nanos() as u64;
                            }
                            let t_mx = Instant::now();
                            self.emit_mixer_and_optional_shexp(
                                stream,
                                &block,
                                batch,
                                tokens_per_seq,
                                kv_bucket,
                                record_gdp_replay,
                                enable_pdl,
                            )?;
                            if sync_phases {
                                self.rt.blocking_sync_compute()?;
                                let d = t_mx.elapsed().as_nanos() as u64;
                                if is_sdsa {
                                    self.phase_profile.decode_gpu_sdsa_ns += d;
                                } else {
                                    self.phase_profile.decode_gpu_gdp_ns += d;
                                }
                            }

                            let t_rs = Instant::now();
                            self.ring_ev.synchronize()?;
                            self.phase_profile.decode_ring_sync_ns +=
                                t_rs.elapsed().as_nanos() as u64;
                            let t_bw = Instant::now();
                            if let Some(ref bell) = self.bell {
                                bell.wake_if_sleeping();
                                bell.wait_done(expected_seq);
                            }
                            self.phase_profile.decode_bell_wait_ns +=
                                t_bw.elapsed().as_nanos() as u64;

                            let t_fin = Instant::now();
                            self.emit_moe_finish_lat_and_write(
                                stream, spec, &m, total_t, true, true, false, enable_pdl,
                            )?;
                            if sync_phases {
                                self.rt.blocking_sync_compute()?;
                                self.phase_profile.decode_gpu_moe_finish_ns +=
                                    t_fin.elapsed().as_nanos() as u64;
                            }
                        }
                        if tap.is_enabled() {
                            tap.tap_if_enabled(
                                &self.rt,
                                stream,
                                TapRequest {
                                    layer: b_idx,
                                    label: "w_upd",
                                    dtype: DType::F32,
                                    shape: &[total_t, h],
                                    ptr: self.scratch.w_upd,
                                    byte_len: total_t * h * 4,
                                },
                            )?;
                            tap.tap_if_enabled(
                                &self.rt,
                                stream,
                                TapRequest {
                                    layer: b_idx,
                                    label: "sh_out",
                                    dtype: DType::F32,
                                    shape: &[total_t, h],
                                    ptr: self.scratch.sh_out,
                                    byte_len: total_t * h * 4,
                                },
                            )?;
                            tap.tap_if_enabled(
                                &self.rt,
                                stream,
                                TapRequest {
                                    layer: b_idx,
                                    label: "moe_lat_sum",
                                    dtype: DType::F32,
                                    shape: &[total_t, exp_lat],
                                    ptr: self.scratch.moe_lat_sum,
                                    byte_len: total_t * exp_lat * 4,
                                },
                            )?;
                            tap.tap_if_enabled(
                                &self.rt,
                                stream,
                                TapRequest {
                                    layer: b_idx,
                                    label: "routed_out",
                                    dtype: DType::F32,
                                    shape: &[total_t, h],
                                    ptr: self.scratch.routed_out,
                                    byte_len: total_t * h * 4,
                                },
                            )?;
                        }
                    } else {
                        let t_mx = Instant::now();
                        self.emit_mixer_and_optional_shexp(
                            stream,
                            &block,
                            batch,
                            tokens_per_seq,
                            kv_bucket,
                            record_gdp_replay,
                            enable_pdl,
                        )?;
                        if sync_phases {
                            self.rt.blocking_sync_compute()?;
                            let d = t_mx.elapsed().as_nanos() as u64;
                            if is_sdsa {
                                self.phase_profile.decode_gpu_sdsa_ns += d;
                            } else {
                                self.phase_profile.decode_gpu_gdp_ns += d;
                            }
                        }
                    }
                }
                BlockWeightPtrs::Mlp { .. } => {
                    let t_mlp = Instant::now();
                    self.emit_mixer_and_optional_shexp(
                        stream,
                        &block,
                        batch,
                        tokens_per_seq,
                        kv_bucket,
                        record_gdp_replay,
                        enable_pdl,
                    )?;
                    if sync_phases {
                        self.rt.blocking_sync_compute()?;
                        self.phase_profile.decode_gpu_mlp_ns += t_mlp.elapsed().as_nanos() as u64;
                    }
                }
            }

            if tap.is_enabled() {
                let last_stream_ptr = self.scratch.streams + ((total_t - 1) * s_cnt * h * 4) as u64;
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

        let t_lm = Instant::now();
        self.emit_readout_and_logits(
            stream,
            total_t,
            self.scratch.x_attn,
            self.scratch.logits_f32,
            enable_pdl,
        )?;
        if record_gdp_replay {
            for bi in 0..batch {
                let dst_h = self.scratch.verify_h_finals + (bi * MAX_VERIFY_REPLAY * h * 4) as u64;
                let src_h = self.scratch.x_attn + (bi * tokens_per_seq * h * 4) as u64;
                self.rt
                    .copy_dtod_async(dst_h, src_h, tokens_per_seq * h * 4, stream)?;
            }
        }
        if sync_phases {
            self.rt.blocking_sync_compute()?;
            self.phase_profile.decode_gpu_lm_head_ns += t_lm.elapsed().as_nanos() as u64;
        }
        Ok(captured_layers)
    }

    pub fn can_verify_greedy_in_place(&self, seq_slot: usize, token_count: usize) -> bool {
        if seq_slot >= MAX_BATCH || token_count == 0 || token_count > MAX_LOGITS_BATCH {
            return false;
        }
        let max_chunk = if self.m5_config.hidden_size >= 1024 {
            MAX_PROMPT_CHUNK
        } else {
            16
        };
        if token_count > max_chunk {
            return false;
        }
        let start_pos = self.seq_states[seq_slot].pos;
        let end_pos = start_pos + token_count;
        let page_toks = self.kv_layout.tokens_per_page;
        let last_boundary = (end_pos / page_toks) * page_toks;
        !(last_boundary > start_pos && last_boundary < end_pos)
    }

    pub fn read_logits_row(&self, row: usize) -> Result<Vec<f32>, ModelError> {
        self.ensure_not_demoted()?;
        if row >= MAX_LOGITS_BATCH {
            return Err(ModelError::InvalidConfig(format!(
                "logits row {row} exceeds max batch {MAX_LOGITS_BATCH}"
            )));
        }
        self.rt.bind_current_thread()?;
        let vocab = self.m5_config.vocab_size;
        let h = self.m5_config.hidden_size;
        let src = self.scratch.logits_f32 + (row * vocab * 4) as u64;
        if !self.verify_logits_exact {
            self.linear_mxfp8(
                self.rt.compute_stream,
                self.scratch.x_attn + (row * h * 4) as u64,
                self.output_weight,
                src,
                1,
                self.rt.info.is_sm120(),
            )?;
        }
        let mut out = vec![0.0f32; vocab];
        self.rt.copy_dtoh_sync(&mut out, src)?;
        Ok(out)
    }

    pub fn try_read_verify_logits_row(&self, row: usize) -> Result<Option<Vec<f32>>, ModelError> {
        if row >= self.verify_logits_rows || row >= MAX_LOGITS_BATCH {
            return Ok(None);
        }
        self.read_logits_row(row).map(Some)
    }

    pub fn read_verify_logits_row(&self, row: usize) -> Result<Vec<f32>, ModelError> {
        if row >= self.verify_logits_rows || row >= MAX_LOGITS_BATCH {
            return Err(ModelError::InvalidConfig(format!(
                "verify logits row {row} out of valid range {}",
                self.verify_logits_rows
            )));
        }
        self.read_logits_row(row)
    }

    pub(super) fn verify_replay_bi(&self, seq_slot: usize) -> Option<(usize, usize)> {
        if seq_slot >= MAX_BATCH {
            return None;
        }
        for bi in 0..MAX_BATCH {
            if self.verify_gdp_replay_lens[bi] > 0 && self.verify_gdp_replay_slots[bi] == seq_slot {
                return Some((bi, self.verify_gdp_replay_lens[bi]));
            }
        }
        None
    }

    pub fn set_seq_last_h_from_verify(
        &mut self,
        seq_slot: usize,
        idx: usize,
    ) -> Result<bool, ModelError> {
        self.ensure_not_demoted()?;
        let Some((bi, replay_len)) = self.verify_replay_bi(seq_slot) else {
            return Ok(false);
        };
        if idx >= replay_len {
            return Ok(false);
        }
        self.rt.bind_current_thread()?;
        let h = self.m5_config.hidden_size;
        let src = self.scratch.verify_h_finals + ((bi * MAX_VERIFY_REPLAY + idx) * h * 4) as u64;
        self.rt.copy_dtod_async(
            self.seq_states[seq_slot].last_h_final,
            src,
            h * 4,
            self.rt.compute_stream,
        )?;
        self.seq_states[seq_slot].has_last_h = true;
        Ok(true)
    }

    pub fn replay_gdp_only(
        &mut self,
        seq_slot: usize,
        src_gdp_buf: CuDevicePtr,
        snap_pos: usize,
        accepted_count: usize,
    ) -> Result<bool, ModelError> {
        self.replay_gdp_only_inner(seq_slot, src_gdp_buf, snap_pos, accepted_count, false)
    }

    pub(super) fn replay_gdp_only_on_side(
        &mut self,
        seq_slot: usize,
        src_gdp_buf: CuDevicePtr,
        snap_pos: usize,
        accepted_count: usize,
    ) -> Result<bool, ModelError> {
        self.replay_gdp_only_inner(seq_slot, src_gdp_buf, snap_pos, accepted_count, true)
    }

    fn replay_gdp_only_inner(
        &mut self,
        seq_slot: usize,
        src_gdp_buf: CuDevicePtr,
        snap_pos: usize,
        accepted_count: usize,
        use_side_stream: bool,
    ) -> Result<bool, ModelError> {
        self.ensure_not_demoted()?;
        let Some((bi, replay_len)) = self.verify_replay_bi(seq_slot) else {
            return Ok(false);
        };
        if accepted_count == 0 || accepted_count > replay_len || accepted_count > MAX_VERIFY_REPLAY
        {
            return Ok(false);
        }
        let qk_dim = self.m5_config.gdp_key_dim;
        let v_dim = self.m5_config.gdp_value_dim;
        let num_hh = self.m5_config.gdp_householder_count;
        let can_2d = self.n_gdp == 0
            || (self.gdp_commit_weights_dev != 0
                && qk_dim <= 128
                && v_dim <= 64
                && num_hh <= 4
                && num_hh * v_dim <= 256);
        if use_side_stream && !can_2d {
            return Ok(false);
        }
        self.rt.bind_current_thread()?;
        let stream = if use_side_stream {
            self.side_fj.fork(self.rt.compute_stream)?
        } else {
            self.rt.compute_stream
        };
        let enable_pdl = self.rt.info.is_sm120();

        if self.ckpt_bytes > 0 {
            self.rt.copy_dtod_async(
                self.seq_states[seq_slot].s_state_buf,
                src_gdp_buf,
                self.ckpt_bytes,
                stream,
            )?;
        }

        let target_pos = snap_pos + accepted_count;
        let seq = &mut self.seq_states[seq_slot];
        seq.pos = target_pos;
        seq.truncate_ckpts_above(target_pos);
        let needed_pages = target_pos.div_ceil(self.kv_layout.tokens_per_page);
        let mut freed_any = false;
        for l in 0..self.n_sdsa {
            while seq.page_handles[l].len() > needed_pages {
                if let Some(h) = seq.page_handles[l].pop() {
                    let _ = self.kv_allocator.free_page(h);
                    freed_any = true;
                }
                seq.block_tables[l].pop();
            }
        }
        if freed_any {
            self.kv_allocator.reclaim_empty_superblocks(&mut self.arena);
            let _ = self.maybe_lend_free_sbs_to_experts();
            self.last_bt_state = None;
        }

        if self.n_gdp > 0 {
            let layer_stride = self.s_state_layer_bytes + self.conv_state_layer_bytes;
            let s_base = self.seq_states[seq_slot].s_state_buf;
            let conv_cols = self.m5_config.gdp_conv_cols();
            let z_dim = self.m5_config.gdp_z_dim();
            let proj_stride = conv_cols + z_dim;
            let ab_stride = self.m5_config.gdp_head_count * (1 + num_hh);
            if can_2d {
                let saved_proj_base =
                    self.scratch.verify_gdp_proj + (bi * replay_len * proj_stride * 4) as u64;
                let saved_ab_base =
                    self.scratch.verify_gdp_ab + (bi * replay_len * ab_stride * 4) as u64;
                self.kernels.gdp_commit_2d(
                    stream,
                    GdpCommit2dParams {
                        saved_proj_base,
                        saved_ab_base,
                        proj_layer_stride_elems: (MAX_BATCH * MAX_VERIFY_REPLAY * proj_stride)
                            as u64,
                        ab_layer_stride_elems: (MAX_BATCH * MAX_VERIFY_REPLAY * ab_stride) as u64,
                        proj_batch_stride_elems: 0,
                        ab_batch_stride_elems: 0,
                        s_state_base: s_base,
                        s_state_layer_stride_bytes: layer_stride as u64,
                        conv_state_offset_bytes: self.s_state_layer_bytes as u64,
                        s_state_batch_stride_bytes: 0,
                        s_state_ptrs: 0,
                        conv_state_ptrs: 0,
                        ptr_layer_stride: 0,
                        layer_weights_dev: self.gdp_commit_weights_dev,
                        layers: &[],
                        n_gdp: self.n_gdp as u32,
                        batch: 1,
                        accepted_tokens: accepted_count as u32,
                        n_heads: self.m5_config.gdp_head_count as u32,
                        qk_dim: qk_dim as u32,
                        v_dim: v_dim as u32,
                        num_householder: num_hh as u32,
                        conv_cols: conv_cols as u32,
                        proj_stride: proj_stride as u32,
                        ab_stride: ab_stride as u32,
                        enable_pdl,
                    },
                )?;
            } else {
                let rkey = (seq_slot, bi, replay_len, accepted_count);
                if !self.replay_graphs.contains_key(&rkey) {
                    self.rt.blocking_sync_compute()?;
                    let mut seg_graph = SegmentedCudaGraph::new();
                    seg_graph.capture_segment(&self.rt, stream, |cap_stream| {
                        for block in &self.blocks {
                            if let BlockWeightPtrs::Gdp {
                                gdp_idx,
                                gdp_conv,
                                gdp_a_log,
                                gdp_dt_bias,
                                ..
                            } = *block
                            {
                                let s_ptr = s_base + (gdp_idx * layer_stride) as u64;
                                let conv_ptr = s_ptr + self.s_state_layer_bytes as u64;
                                let saved_proj = self.scratch.verify_gdp_proj
                                    + ((gdp_idx * MAX_BATCH * MAX_VERIFY_REPLAY + bi * replay_len)
                                        * proj_stride
                                        * 4) as u64;
                                let saved_ab = self.scratch.verify_gdp_ab
                                    + ((gdp_idx * MAX_BATCH * MAX_VERIFY_REPLAY + bi * replay_len)
                                        * ab_stride
                                        * 4) as u64;
                                self.kernels.gdp_conv_prep(
                                    cap_stream,
                                    GdpConvPrepParams {
                                        proj: saved_proj,
                                        conv_w: gdp_conv,
                                        conv_state: conv_ptr,
                                        conv_state_ptrs: 0,
                                        y_out: self.scratch.gdp_conv_y,
                                        batch: 1,
                                        tokens_per_seq: accepted_count as u32,
                                        conv_cols: conv_cols as u32,
                                        proj_stride: proj_stride as u32,
                                        enable_pdl,
                                    },
                                )?;
                                self.kernels.gdp_scan(
                                    cap_stream,
                                    GdpScanParams {
                                        conv_y: self.scratch.gdp_conv_y,
                                        ab: saved_ab,
                                        a_log: gdp_a_log,
                                        dt_bias: gdp_dt_bias,
                                        s_state: s_ptr,
                                        s_state_ptrs: 0,
                                        out: self.scratch.gdp_o,
                                        batch: 1,
                                        tokens_per_seq: accepted_count as u32,
                                        n_heads: self.m5_config.gdp_head_count as u32,
                                        qk_dim: qk_dim as u32,
                                        v_dim: v_dim as u32,
                                        num_householder: num_hh as u32,
                                        conv_cols: conv_cols as u32,
                                        ab_stride: ab_stride as u32,
                                        enable_pdl,
                                    },
                                )?;
                            }
                        }
                        Ok(())
                    })?;
                    self.replay_graphs.insert(rkey, seg_graph);
                }
                self.replay_graphs[&rkey].launch_segment(0, stream)?;
            }
        }

        let h = self.m5_config.hidden_size;
        let src_h = self.scratch.verify_h_finals
            + ((bi * MAX_VERIFY_REPLAY + (accepted_count - 1)) * h * 4) as u64;
        self.rt
            .copy_dtod_async(self.seq_states[seq_slot].last_h_final, src_h, h * 4, stream)?;
        self.seq_states[seq_slot].has_last_h = true;
        if !use_side_stream {
            self.capture_aligned_ckpt_if_boundary(seq_slot)?;
            self.resolve_pending_verify_slot(seq_slot, accepted_count)?;
        }
        Ok(true)
    }

    pub fn verify_backup_ptr(&self) -> CuDevicePtr {
        self.verify_backup_s_state[0]
    }

    pub fn verify_backup_ptr_for(&self, seq_slot: usize) -> CuDevicePtr {
        self.verify_backup_s_state[seq_slot.min(MAX_BATCH - 1)]
    }
}
