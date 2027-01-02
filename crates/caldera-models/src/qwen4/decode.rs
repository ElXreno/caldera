use crate::ModelError;
use crate::backend::VerifyOutcome;
use crate::common::dflash2::greedy_accept_chain;
use crate::common::{TENSOR_ALIGN, align_up};
use crate::qwen4::cpu_ref::Qwen4Config;
use crate::qwen4::dflash2::Qwen4DFlash2Engine;
use crate::qwen4::loader::{QWEN4_MAX_DECODE_TOKENS, QWEN4_MAX_SLOTS, Qwen4LoadedStorage};
use crate::qwen4::prefill::{
    Qwen4ForwardPassArgs, emit_qwen4_head_logits, emit_qwen4_layers, run_qwen4_bf16_linear,
    run_qwen4_i8_linear,
};
use caldera_cuda::{
    CU_STREAM_CAPTURE_MODE_THREAD_LOCAL, CapturedGraph, CuDevicePtr, CuStream,
    DFlash2WindowGatherParams, KernelLibrary, OwnedCuStream, Qwen4EmbedQ80Params,
    Qwen4GdnAlphaBetaParams, Qwen4GdnConvPrepParams, Qwen4GdnScanParams, Qwen4HcReadParams,
    Qwen4HcWriteAblParams, Qwen4I8DecodeGemvParams, Qwen4LogprobTopkParams,
    Qwen4MoeCombineAblParams, Qwen4MoeRouterTop8Params, Qwen4PleGateConvParams,
    Qwen4PleNgramGatherParams, Qwen4QsaIndexedAttnParams, Qwen4QsaIndexerPrepParams,
    Qwen4QsaIndexerSelectParams, Qwen4QsaPrepKvAppendParams, Qwen4StqMoeDecodeParams,
};
use caldera_hal::DType;
use std::sync::Arc;
use std::time::Instant;

fn estimate_qwen4_decode_bytes(
    st: &Qwen4LoadedStorage,
    cfg: &Qwen4Config,
    m_total: usize,
    slot_lens: &[usize],
) -> u64 {
    let dense = st.weights_vram_bytes as u64;
    let active_exp_per_layer = (m_total.saturating_mul(cfg.top_k)).min(cfg.num_experts);
    let expert_bytes = (cfg.num_layers as u64)
        .saturating_mul(active_exp_per_layer as u64)
        .saturating_mul(cfg.expert_blob_bytes() as u64);
    let n_qsa = cfg.num_qsa_layers();
    let cell_bytes = st.slots[0].qsa_kv.first().map_or(0, |q| q.kv_cell_bytes);
    let qsa_cap = if cfg.qsa_idx_top_k > 0 {
        cfg.qsa_idx_top_k
            .saturating_add(cfg.qsa_block_size.saturating_sub(1))
    } else {
        0
    };
    let n_gdn = cfg.num_gdn_layers();
    let gdn_state_bytes =
        n_gdn.saturating_mul(2 * cfg.gdn_v_heads * cfg.gdn_head_dim * cfg.gdn_head_dim * 4);
    let mut kv_state_bytes = 0u64;
    for &slen in slot_lens {
        let qsa_toks = if qsa_cap > 0 { slen.min(qsa_cap) } else { slen };
        kv_state_bytes = kv_state_bytes
            .saturating_add((n_qsa * qsa_toks * 2 * cell_bytes + gdn_state_bytes) as u64);
    }
    dense
        .saturating_add(expert_bytes)
        .saturating_add(kv_state_bytes)
}

fn record_qwen4_decode_step(
    st: &mut Qwen4LoadedStorage,
    cfg: &Qwen4Config,
    is_verify: bool,
    m_total: usize,
    slot_lens: &[usize],
    elapsed_ns: u64,
) {
    let bytes = estimate_qwen4_decode_bytes(st, cfg, m_total, slot_lens);
    st.profile.decode_ns = st.profile.decode_ns.saturating_add(elapsed_ns);
    if is_verify {
        st.profile.verify_steps = st.profile.verify_steps.saturating_add(1);
    } else {
        st.profile.decode_k1_steps = st.profile.decode_k1_steps.saturating_add(1);
    }
    st.profile.decode_routed_tokens = st
        .profile
        .decode_routed_tokens
        .saturating_add(m_total as u64);
    st.profile.decode_gpu_bytes_total = st.profile.decode_gpu_bytes_total.saturating_add(bytes);
}

fn next_unit_f32(state: &mut u64) -> f32 {
    let mut x = if *state == 0 {
        0x9e37_79b9_7f4a_7c15
    } else {
        *state
    };
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    let v = x.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 40;
    ((v as f32) + 0.5) / 16_777_216.0
}

fn sample_logits_row(
    row: &mut [f32],
    temperature: f32,
    top_p: f32,
    banned_tokens: &[u32],
    rng_state: &mut u64,
) -> (u32, f32) {
    if row.is_empty() {
        return (0, 0.0);
    }
    for &b in banned_tokens {
        if let Some(slot) = row.get_mut(b as usize) {
            *slot = f32::NEG_INFINITY;
        }
    }
    let mut max_val = f32::NEG_INFINITY;
    let (chunks, rem) = row.as_chunks::<8>();
    for c in chunks {
        let m0 = if c[0] > c[1] { c[0] } else { c[1] };
        let m1 = if c[2] > c[3] { c[2] } else { c[3] };
        let m2 = if c[4] > c[5] { c[4] } else { c[5] };
        let m3 = if c[6] > c[7] { c[6] } else { c[7] };
        let m01 = if m0 > m1 { m0 } else { m1 };
        let m23 = if m2 > m3 { m2 } else { m3 };
        let mc = if m01 > m23 { m01 } else { m23 };
        if mc > max_val && mc.is_finite() {
            max_val = mc;
        }
    }
    for &v in rem {
        if v > max_val && v.is_finite() {
            max_val = v;
        }
    }
    if !max_val.is_finite() {
        max_val = f32::NEG_INFINITY;
        for &v in row.iter() {
            if v.is_finite() && v > max_val {
                max_val = v;
            }
        }
    }
    if !max_val.is_finite() {
        return (0, 0.0);
    }
    let argmax = row.iter().position(|&v| v == max_val).unwrap_or(0) as u32;
    let raw_cutoff = max_val - 20.0;
    if temperature <= 0.0 || !temperature.is_finite() {
        let mut raw_sum = 0.0f64;
        for &v in row.iter() {
            if v >= raw_cutoff && v.is_finite() {
                raw_sum += ((v - max_val) as f64).exp();
            }
        }
        let raw_pmax = if raw_sum > 0.0 {
            (1.0 / raw_sum) as f32
        } else {
            1.0
        };
        return (argmax, raw_pmax);
    }
    let inv_t = 1.0f32 / temperature;
    let t_cutoff = max_val - 20.0 * temperature;
    let scan_cutoff = t_cutoff.min(raw_cutoff);
    let mut probs: Vec<(u32, f32)> = Vec::with_capacity(128);
    let mut sum_p = 0.0f64;
    let mut raw_sum = 0.0f64;
    for (idx, &v) in row.iter().enumerate() {
        if v < scan_cutoff || !v.is_finite() {
            continue;
        }
        if v >= raw_cutoff {
            raw_sum += ((v - max_val) as f64).exp();
        }
        if v >= t_cutoff {
            let w = ((v - max_val) * inv_t).exp();
            if w > 0.0 && w.is_finite() {
                probs.push((idx as u32, w));
                sum_p += w as f64;
            }
        }
    }
    let raw_pmax = if raw_sum > 0.0 && raw_sum.is_finite() {
        (1.0 / raw_sum) as f32
    } else {
        1.0
    };
    if probs.is_empty() || sum_p <= 0.0 || !sum_p.is_finite() {
        return (argmax, raw_pmax);
    }
    let inv_sum = (1.0 / sum_p) as f32;
    for (_, w) in &mut probs {
        *w *= inv_sum;
    }
    if top_p > 0.0 && top_p < 1.0 && probs.len() > 1 {
        probs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        let mut cum = 0.0f64;
        let mut keep = 0usize;
        for &(_, w) in &probs {
            cum += w as f64;
            keep += 1;
            if cum >= top_p as f64 {
                break;
            }
        }
        probs.truncate(keep.max(1));
        let norm: f64 = probs.iter().map(|&(_, w)| w as f64).sum();
        if norm > 0.0 {
            let inv_n = (1.0 / norm) as f32;
            for (_, w) in &mut probs {
                *w *= inv_n;
            }
        }
    }
    let u = next_unit_f32(rng_state);
    let mut acc = 0.0f32;
    for &(tok, w) in &probs {
        acc += w;
        if u <= acc {
            return (tok, raw_pmax);
        }
    }
    (probs.last().map_or(argmax, |&(t, _)| t), raw_pmax)
}

fn parse_lp_greedy_row(row_bytes: &[u8]) -> (u32, f32) {
    let mut ib = [0u8; 4];
    let mut lb = [0u8; 4];
    ib.copy_from_slice(&row_bytes[8..12]);
    lb.copy_from_slice(&row_bytes[12..16]);
    let id = u32::from_le_bytes(ib);
    let logp = f32::from_le_bytes(lb);
    let pmax = if logp.is_finite() {
        logp.exp().clamp(0.0, 1.0)
    } else {
        0.0
    };
    (id, pmax)
}

#[derive(Debug, Clone)]
pub struct Qwen4SpecStepResult {
    pub accepted_draft_count: usize,
    pub drafted_count: usize,
    pub emitted_tokens: Vec<u32>,
    pub emitted_pmax: Vec<f32>,
    pub next_anchor: u32,
}

pub struct Qwen4DecodeEngine {
    t1_graphs: [Option<(u64, CapturedGraph)>; QWEN4_MAX_SLOTS],
    verify_graphs: [Option<(u64, usize, CapturedGraph)>; QWEN4_MAX_SLOTS],
    b2_graph: Option<(u64, u64, CapturedGraph)>,
    b2_verify_graph: Option<(u64, u64, usize, usize, CapturedGraph)>,
}

impl Default for Qwen4DecodeEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl Qwen4DecodeEngine {
    pub fn new() -> Self {
        Self {
            t1_graphs: [None, None],
            verify_graphs: [None, None],
            b2_graph: None,
            b2_verify_graph: None,
        }
    }

    pub fn invalidate_graphs(&mut self) {
        self.t1_graphs = [None, None];
        self.verify_graphs = [None, None];
        self.b2_graph = None;
        self.b2_verify_graph = None;
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_single_slot_step(
        kl: &KernelLibrary,
        st: &Qwen4LoadedStorage,
        cfg: &Qwen4Config,
        slot_idx: usize,
        m: usize,
        mrope_ptr: CuDevicePtr,
        record_verify_stash: bool,
        stream: CuStream,
    ) -> Result<(), ModelError> {
        let h = cfg.hidden_size;
        let hc = cfg.hc_count;
        let r_streams = st.slots[slot_idx].r_streams;

        kl.qwen4_embed_q8_0(
            stream,
            Qwen4EmbedQ80Params {
                table_q8_0: st.token_embd_dev,
                token_ids: st.scratch.token_ids_dev,
                out_emb: 0,
                out_r_streams: r_streams,
                token_offset: 0,
                num_tokens: m as u32,
                hidden_size: h as u32,
                vocab_size: cfg.vocab_size as u32,
                hc_count: hc as u32,
                enable_pdl: true,
            },
        )?;

        if !cfg.ple_layers.is_empty()
            && st.ple_table_host.is_some()
            && let Some(ple_l) = cfg.ple_layers.first().copied()
            && let Some(ref ple) = st.layers[ple_l].ple
        {
            kl.qwen4_ple_ngram_gather(
                stream,
                Qwen4PleNgramGatherParams {
                    ple_table: ple.table_dev_ptr,
                    token_ids: st.scratch.token_ids_dev,
                    prev_tokens: st.slots[slot_idx].ple_prev,
                    multipliers: ple.multipliers_dev,
                    head_vocab_sizes: ple.head_vocab_dev,
                    head_offsets: ple.head_offsets_dev,
                    out_ple_emb: st.scratch.ple_emb_f32,
                    token_offset: 0,
                    num_tokens: m as u32,
                    ple_head_dim: cfg.ple_head_dim as u32,
                    ple_num_heads: cfg.ple_num_heads() as u32,
                    ple_eos_id: cfg.ple_eos_token_id as i32,
                    advance_prev: true,
                    enable_pdl: true,
                },
            )?;
        }

        let record_taps = cfg.dflash2.is_some() && st.dflash2.is_some();
        emit_qwen4_layers(
            kl,
            None,
            st,
            cfg,
            &Qwen4ForwardPassArgs {
                slot_idx,
                r_streams,
                m,
                pos0: 0,
                positions_dev: st.scratch.positions_dev,
                mrope_pos3_dev: mrope_ptr,
                record_taps,
                taps_row_start: 0,
                record_verify_stash,
            },
            stream,
        )?;

        emit_qwen4_head_logits(kl, st, cfg, r_streams, m, record_taps, stream)?;
        kl.qwen4_logprob_topk16(
            stream,
            Qwen4LogprobTopkParams {
                logits: st.scratch.logits_dev,
                lp_rows_out: st.scratch.lp_greedy_dev,
                scratch: st.scratch.i8_scratch,
                scratch_bytes: st.scratch.i8_scratch_bytes,
                num_rows: m as u32,
                vocab_size: cfg.vocab_size as u32,
                top_k: 1,
                lp_stride: 4,
                enable_pdl: true,
            },
        )?;
        Ok(())
    }

    fn stage_slot_inputs(
        st: &mut Qwen4LoadedStorage,
        cfg: &Qwen4Config,
        slot_idx: usize,
        tokens: &[u32],
    ) -> Result<(usize, CuDevicePtr), ModelError> {
        st.ensure_not_demoted()?;
        let m = tokens.len();
        if m == 0 || m > QWEN4_MAX_DECODE_TOKENS {
            return Err(ModelError::InvalidConfig(format!(
                "invalid decode batch tokens={m}"
            )));
        }
        let pos0 = st.slots[slot_idx].seq_len;
        st.ensure_slot_kv_capacity(slot_idx, cfg, pos0 + m)?;
        st.ensure_slot_qsa_graph_cap(slot_idx, pos0 + m);

        let stream = st.rt.compute_stream;
        let mut tok_bytes = [0u8; QWEN4_MAX_DECODE_TOKENS * 4];
        let mut pos_bytes = [0u8; QWEN4_MAX_DECODE_TOKENS * 4];
        for (i, &tk) in tokens.iter().enumerate() {
            tok_bytes[i * 4..(i + 1) * 4].copy_from_slice(&tk.to_le_bytes());
            let p = (pos0 + i) as u32;
            pos_bytes[i * 4..(i + 1) * 4].copy_from_slice(&p.to_le_bytes());
        }
        st.rt
            .copy_htod_async(st.scratch.token_ids_dev, &tok_bytes[..m * 4], stream)?;
        st.rt
            .copy_htod_async(st.scratch.positions_dev, &pos_bytes[..m * 4], stream)?;

        Ok((pos0, st.slots[slot_idx].mrope_pos3_dev))
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_t1_or_verify_graph(
        &mut self,
        kl: &KernelLibrary,
        st: &Qwen4LoadedStorage,
        cfg: &Qwen4Config,
        slot_idx: usize,
        m: usize,
        mrope_ptr: CuDevicePtr,
        record_verify_stash: bool,
    ) -> Result<(), ModelError> {
        let generation = st.slots[slot_idx].graph_generation;
        if m == 1 && !record_verify_stash {
            let needs_cap = match self.t1_graphs[slot_idx] {
                Some((g, _)) => g != generation,
                None => true,
            };
            if needs_cap {
                let cap_stream = OwnedCuStream::new_non_blocking(&st.rt)?;
                let res = CapturedGraph::capture(
                    &st.rt,
                    cap_stream.raw(),
                    CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                    |s| {
                        Self::emit_single_slot_step(kl, st, cfg, slot_idx, 1, mrope_ptr, false, s)
                            .map_err(|e| match e {
                                ModelError::Cuda(ce) => ce,
                                other => caldera_cuda::CudaError::InvalidArg(other.to_string()),
                            })
                    },
                )?;
                self.t1_graphs[slot_idx] = Some((generation, res));
            }
            self.t1_graphs[slot_idx]
                .as_ref()
                .unwrap()
                .1
                .launch(st.rt.compute_stream)?;
            return Ok(());
        }

        if record_verify_stash {
            let needs_cap = match self.verify_graphs[slot_idx] {
                Some((g, gm, _)) => g != generation || gm != m,
                None => true,
            };
            if needs_cap {
                let cap_stream = OwnedCuStream::new_non_blocking(&st.rt)?;
                let res = CapturedGraph::capture(
                    &st.rt,
                    cap_stream.raw(),
                    CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                    |s| {
                        Self::emit_single_slot_step(kl, st, cfg, slot_idx, m, mrope_ptr, true, s)
                            .map_err(|e| match e {
                                ModelError::Cuda(ce) => ce,
                                other => caldera_cuda::CudaError::InvalidArg(other.to_string()),
                            })
                    },
                )?;
                self.verify_graphs[slot_idx] = Some((generation, m, res));
            }
            self.verify_graphs[slot_idx]
                .as_ref()
                .unwrap()
                .2
                .launch(st.rt.compute_stream)?;
            return Ok(());
        }

        Self::emit_single_slot_step(
            kl,
            st,
            cfg,
            slot_idx,
            m,
            mrope_ptr,
            false,
            st.rt.compute_stream,
        )
    }

    pub fn decode_one_greedy_with_pmax(
        &mut self,
        kl: &KernelLibrary,
        df: &Qwen4DFlash2Engine,
        st: &mut Qwen4LoadedStorage,
        cfg: &Qwen4Config,
        slot_idx: usize,
        token: u32,
    ) -> Result<(u32, f32), ModelError> {
        st.ensure_not_demoted()?;
        st.rt.bind_current_thread()?;
        let t0 = Instant::now();
        let (pos0, mrope_ptr) = Self::stage_slot_inputs(st, cfg, slot_idx, &[token])?;
        self.launch_t1_or_verify_graph(kl, st, cfg, slot_idx, 1, mrope_ptr, false)?;

        let stream = st.rt.compute_stream;
        if cfg.dflash2.is_some() && st.dflash2.is_some() {
            df.commit_taps(
                kl,
                st,
                cfg,
                slot_idx,
                st.scratch.dflash2_taps_dev,
                1,
                pos0,
                stream,
            )?;
        }
        st.advance_slot_prev_tokens(slot_idx, &[token]);
        st.slots[slot_idx].seq_len = pos0 + 1;

        let rt = Arc::clone(&st.rt);
        rt.copy_dtoh_pinned_async(
            &mut st.scratch.pinned_host_buf,
            0,
            st.scratch.lp_greedy_dev,
            16,
            stream,
        )?;
        rt.blocking_sync_compute()?;
        record_qwen4_decode_step(
            st,
            cfg,
            false,
            1,
            &[pos0 + 1],
            t0.elapsed().as_nanos() as u64,
        );
        Ok(parse_lp_greedy_row(
            &st.scratch.pinned_host_buf.as_bytes()[..16],
        ))
    }

    pub fn decode_one_greedy(
        &mut self,
        kl: &KernelLibrary,
        df: &Qwen4DFlash2Engine,
        st: &mut Qwen4LoadedStorage,
        cfg: &Qwen4Config,
        slot_idx: usize,
        token: u32,
    ) -> Result<u32, ModelError> {
        Ok(self
            .decode_one_greedy_with_pmax(kl, df, st, cfg, slot_idx, token)?
            .0)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn decode_one_logits_into(
        &mut self,
        kl: &KernelLibrary,
        df: &Qwen4DFlash2Engine,
        st: &mut Qwen4LoadedStorage,
        cfg: &Qwen4Config,
        slot_idx: usize,
        token: u32,
        out: &mut [f32],
    ) -> Result<(), ModelError> {
        if out.len() != cfg.vocab_size {
            return Err(ModelError::ShapeMismatch(format!(
                "decode_one_logits_into out len {} != vocab {}",
                out.len(),
                cfg.vocab_size
            )));
        }
        st.ensure_not_demoted()?;
        st.rt.bind_current_thread()?;
        let t0 = Instant::now();
        let (pos0, mrope_ptr) = Self::stage_slot_inputs(st, cfg, slot_idx, &[token])?;
        self.launch_t1_or_verify_graph(kl, st, cfg, slot_idx, 1, mrope_ptr, false)?;

        let stream = st.rt.compute_stream;
        if cfg.dflash2.is_some() && st.dflash2.is_some() {
            df.commit_taps(
                kl,
                st,
                cfg,
                slot_idx,
                st.scratch.dflash2_taps_dev,
                1,
                pos0,
                stream,
            )?;
        }
        st.advance_slot_prev_tokens(slot_idx, &[token]);
        st.slots[slot_idx].seq_len = pos0 + 1;

        let rt = Arc::clone(&st.rt);
        rt.copy_dtoh_pinned_async(
            &mut st.scratch.pinned_logits_buf,
            0,
            st.scratch.logits_dev,
            cfg.vocab_size * 4,
            stream,
        )?;
        rt.blocking_sync_compute()?;
        record_qwen4_decode_step(
            st,
            cfg,
            false,
            1,
            &[pos0 + 1],
            t0.elapsed().as_nanos() as u64,
        );
        out.copy_from_slice(&st.scratch.pinned_logits_buf.as_f32_slice()[..cfg.vocab_size]);
        Ok(())
    }

    pub fn decode_one_logits(
        &mut self,
        kl: &KernelLibrary,
        df: &Qwen4DFlash2Engine,
        st: &mut Qwen4LoadedStorage,
        cfg: &Qwen4Config,
        slot_idx: usize,
        token: u32,
    ) -> Result<Vec<f32>, ModelError> {
        let mut logits = vec![0.0f32; cfg.vocab_size];
        self.decode_one_logits_into(kl, df, st, cfg, slot_idx, token, &mut logits)?;
        Ok(logits)
    }

    #[allow(clippy::too_many_arguments)]
    fn commit_partial_verify(
        kl: &KernelLibrary,
        st: &mut Qwen4LoadedStorage,
        cfg: &Qwen4Config,
        slot_idx: usize,
        pos0: usize,
        mrope_ptr: CuDevicePtr,
        stash_row_offset: usize,
        kept_tokens: &[u32],
    ) -> Result<(), ModelError> {
        let n_keep = kept_tokens.len();
        let stream = st.rt.compute_stream;
        st.rt.copy_dtod_async(
            st.slots[slot_idx].recurrent_blob,
            st.slots[slot_idx].recurrent_snap_blob,
            st.slots[slot_idx].recurrent_bytes,
            stream,
        )?;

        st.advance_slot_prev_tokens(slot_idx, kept_tokens);
        let prev = st.slots[slot_idx].host_prev_tokens;
        let mut prev_bytes = [0u8; 8];
        prev_bytes[0..4].copy_from_slice(&prev[0].to_le_bytes());
        prev_bytes[4..8].copy_from_slice(&prev[1].to_le_bytes());
        st.rt
            .copy_htod_async(st.slots[slot_idx].ple_prev, &prev_bytes, stream)?;

        let h = cfg.hidden_size;
        let hc = cfg.hc_count;
        let hc_dim = cfg.hc_dim();
        let eps = cfg.rms_eps as f32;
        let conv_ch = cfg.gdn_conv_channels();
        let inner = cfg.gdn_inner_size();
        let q_interleaved = cfg.qsa_q_heads * 2 * cfg.qsa_head_dim;
        let kv_dim = cfg.qsa_kv_heads * cfg.qsa_head_dim;
        let idx_q_dim = cfg.qsa_idx_heads * cfg.qsa_idx_dim;

        let temp_conv_out = st.scratch.attn_work;
        let _ = inner;

        let mut qsa_ord = 0usize;
        for l in 0..cfg.num_layers {
            let lw = &st.layers[l];
            if let Some(ref ple) = lw.ple
                && st.ple_table_host.is_some()
            {
                kl.qwen4_ple_gate_conv(
                    stream,
                    Qwen4PleGateConvParams {
                        ple_key_proj: st.scratch.ple_stash_key[l]
                            + (stash_row_offset * hc_dim * 4) as u64,
                        ple_val_proj: st.scratch.ple_stash_val[l]
                            + (stash_row_offset * h * 4) as u64,
                        norm_key_w: ple.norm_key,
                        norm_query_w: ple.norm_query,
                        norm_conv_w: ple.norm_conv,
                        conv1d_f16: ple.conv1d_f16,
                        ple_hist: st.slots[slot_idx].ple_hist[l],
                        r_streams: st.scratch.ple_stash_r[l]
                            + (stash_row_offset * hc_dim * 4) as u64,
                        norm_seq_scratch: st.scratch.ple_norm_seq_f32,
                        num_tokens: n_keep as u32,
                        hidden_size: h as u32,
                        hc_count: hc as u32,
                        eps,
                        enable_pdl: true,
                    },
                )?;
            }
            if let Some(ref gdn) = lw.gdn {
                kl.qwen4_gdn_conv_prep(
                    stream,
                    Qwen4GdnConvPrepParams {
                        qkv_in: st.scratch.gdn_stash_in[l]
                            + (stash_row_offset * (gdn.in_stack.out_dim as usize) * 4) as u64,
                        qkv_stride: gdn.in_stack.out_dim,
                        conv_w: gdn.conv_w,
                        conv_hist: st.slots[slot_idx].gdn_conv_hist[l],
                        conv_out: temp_conv_out,
                        num_tokens: n_keep as u32,
                        conv_channels: conv_ch as u32,
                        qk_heads_total: (2 * cfg.gdn_qk_heads) as u32,
                        eps,
                        enable_pdl: true,
                    },
                )?;
                kl.qwen4_gdn_scan(
                    stream,
                    Qwen4GdnScanParams {
                        conv_qkv: temp_conv_out,
                        z_in: 0,
                        z_offset: conv_ch as u32,
                        z_stride: gdn.in_stack.out_dim,
                        gate_in: st.scratch.gdn_stash_gate[l]
                            + (stash_row_offset * cfg.gdn_v_heads * 4) as u64,
                        beta_in: st.scratch.gdn_stash_beta[l]
                            + (stash_row_offset * cfg.gdn_v_heads * 4) as u64,
                        ssm_norm_w: gdn.ssm_norm,
                        s_state: st.slots[slot_idx].gdn_s_state[l],
                        y_out: 0,
                        num_tokens: n_keep as u32,
                        num_k_heads: cfg.gdn_qk_heads as u32,
                        num_v_heads: cfg.gdn_v_heads as u32,
                        eps,
                        enable_pdl: true,
                    },
                )?;
            } else if let Some(ref qsa) = lw.qsa {
                let idx_pooled = st.slots[slot_idx].qsa_kv[qsa_ord].idx_pooled_vram;
                kl.qwen4_qsa_indexer_prep(
                    stream,
                    Qwen4QsaIndexerPrepParams {
                        qkv_in: st.scratch.qsa_stash_in[l]
                            + (stash_row_offset * (qsa.in_stack.out_dim as usize) * 4) as u64,
                        idx_q_offset: (q_interleaved + 2 * kv_dim) as u32,
                        idx_k_offset: (q_interleaved + 2 * kv_dim + idx_q_dim) as u32,
                        row_stride: qsa.in_stack.out_dim,
                        idx_q_norm_w: qsa.idx_q_norm,
                        idx_k_norm_w: qsa.idx_k_norm,
                        positions_dev: st.scratch.positions_dev + (stash_row_offset * 4) as u64,
                        mrope_pos3_dev: mrope_ptr,
                        idx_tail_raw: st.slots[slot_idx].qsa_idx_tail[l],
                        idx_pooled_k: idx_pooled,
                        idx_q_rot_out: temp_conv_out,
                        num_tokens: n_keep as u32,
                        idx_heads: cfg.qsa_idx_heads as u32,
                        start_pos: pos0 as u32,
                        eps,
                        rope_theta: cfg.rope_theta as f32,
                        enable_pdl: true,
                    },
                )?;
                qsa_ord += 1;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn verify_chain(
        &mut self,
        kl: &KernelLibrary,
        df: &Qwen4DFlash2Engine,
        st: &mut Qwen4LoadedStorage,
        cfg: &Qwen4Config,
        slot_idx: usize,
        anchor: u32,
        draft_ids: &[u32],
        temperature: f32,
        top_p: f32,
        banned_tokens: &[u32],
        rng_state: &mut u64,
    ) -> Result<VerifyOutcome, ModelError> {
        st.ensure_not_demoted()?;
        st.rt.bind_current_thread()?;
        let max_draft = QWEN4_MAX_DECODE_TOKENS - 1;
        let drafts = if draft_ids.len() > max_draft {
            &draft_ids[..max_draft]
        } else {
            draft_ids
        };
        let d_len = drafts.len();
        if d_len == 0 {
            if temperature <= 0.0 && banned_tokens.is_empty() {
                let (bonus, pmax) =
                    self.decode_one_greedy_with_pmax(kl, df, st, cfg, slot_idx, anchor)?;
                return Ok(VerifyOutcome {
                    accepted_tokens: Vec::new(),
                    bonus_token: bonus,
                    p_max_values: vec![pmax],
                    expert_hits: 0,
                    expert_misses: 0,
                });
            }
            let mut logits = self.decode_one_logits(kl, df, st, cfg, slot_idx, anchor)?;
            let (bonus, pmax) =
                sample_logits_row(&mut logits, temperature, top_p, banned_tokens, rng_state);
            return Ok(VerifyOutcome {
                accepted_tokens: Vec::new(),
                bonus_token: bonus,
                p_max_values: vec![pmax],
                expert_hits: 0,
                expert_misses: 0,
            });
        }

        let m = 1 + d_len;
        let mut verify_in = Vec::with_capacity(m);
        verify_in.push(anchor);
        verify_in.extend_from_slice(drafts);

        let t0 = Instant::now();
        let pos0 = st.slots[slot_idx].seq_len;
        let stream = st.rt.compute_stream;
        st.rt.copy_dtod_async(
            st.slots[slot_idx].recurrent_snap_blob,
            st.slots[slot_idx].recurrent_blob,
            st.slots[slot_idx].recurrent_bytes,
            stream,
        )?;
        let (_, mrope_ptr) = Self::stage_slot_inputs(st, cfg, slot_idx, &verify_in)?;
        self.launch_t1_or_verify_graph(kl, st, cfg, slot_idx, m, mrope_ptr, true)?;

        let (accepted_tokens, bonus_token, p_max_values) =
            if temperature <= 0.0 && banned_tokens.is_empty() {
                let rt = Arc::clone(&st.rt);
                rt.copy_dtoh_pinned_async(
                    &mut st.scratch.pinned_host_buf,
                    0,
                    st.scratch.lp_greedy_dev,
                    m * 16,
                    stream,
                )?;
                rt.blocking_sync_compute()?;
                let raw = st.scratch.pinned_host_buf.as_bytes();
                let mut target_picks = vec![0u32; m];
                let mut target_pmax = vec![0.0f32; m];
                for i in 0..m {
                    let (id, pm) = parse_lp_greedy_row(&raw[i * 16..(i + 1) * 16]);
                    target_picks[i] = id;
                    target_pmax[i] = pm;
                }
                let acc = greedy_accept_chain(drafts, &target_picks, &target_pmax)?;
                (acc.accepted_tokens, acc.bonus_token, acc.p_max_values)
            } else {
                let v = cfg.vocab_size;
                let rt = Arc::clone(&st.rt);
                rt.copy_dtoh_pinned_async(
                    &mut st.scratch.pinned_logits_buf,
                    0,
                    st.scratch.logits_dev,
                    m * v * 4,
                    stream,
                )?;
                rt.blocking_sync_compute()?;
                let all_logits = &mut st.scratch.pinned_logits_buf.as_f32_mut()[..m * v];
                let mut accepted = Vec::with_capacity(d_len);
                let mut p_maxs = Vec::with_capacity(m);
                let mut bonus = 0u32;
                let mut diverged = false;
                for (k, &draft_tok) in drafts.iter().enumerate() {
                    let row = &mut all_logits[k * v..(k + 1) * v];
                    let (pick, pm) =
                        sample_logits_row(row, temperature, top_p, banned_tokens, rng_state);
                    p_maxs.push(pm);
                    if pick == draft_tok {
                        accepted.push(draft_tok);
                    } else {
                        bonus = pick;
                        diverged = true;
                        break;
                    }
                }
                if !diverged {
                    let row = &mut all_logits[d_len * v..(d_len + 1) * v];
                    let (pick, pm) =
                        sample_logits_row(row, temperature, top_p, banned_tokens, rng_state);
                    bonus = pick;
                    p_maxs.push(pm);
                }
                (accepted, bonus, p_maxs)
            };

        let n_keep = 1 + accepted_tokens.len();
        if n_keep == m {
            st.advance_slot_prev_tokens(slot_idx, &verify_in);
        } else {
            Self::commit_partial_verify(
                kl,
                st,
                cfg,
                slot_idx,
                pos0,
                mrope_ptr,
                0,
                &verify_in[..n_keep],
            )?;
        }
        df.commit_taps(
            kl,
            st,
            cfg,
            slot_idx,
            st.scratch.dflash2_taps_dev,
            n_keep,
            pos0,
            stream,
        )?;
        st.slots[slot_idx].seq_len = pos0 + n_keep;
        record_qwen4_decode_step(
            st,
            cfg,
            true,
            m,
            &[pos0 + m],
            t0.elapsed().as_nanos() as u64,
        );

        Ok(VerifyOutcome {
            accepted_tokens,
            bonus_token,
            p_max_values,
            expert_hits: 0,
            expert_misses: 0,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn speculative_step_greedy(
        &mut self,
        kl: &KernelLibrary,
        df: &mut Qwen4DFlash2Engine,
        st: &mut Qwen4LoadedStorage,
        cfg: &Qwen4Config,
        slot_idx: usize,
        anchor: u32,
        max_new_tokens: usize,
        stop_tokens: &[u32],
    ) -> Result<Qwen4SpecStepResult, ModelError> {
        st.ensure_not_demoted()?;
        if max_new_tokens <= 1 || cfg.dflash2.is_none() || st.dflash2.is_none() {
            let (next, pmax) =
                self.decode_one_greedy_with_pmax(kl, df, st, cfg, slot_idx, anchor)?;
            return Ok(Qwen4SpecStepResult {
                accepted_draft_count: 0,
                drafted_count: 0,
                emitted_tokens: vec![next],
                emitted_pmax: vec![pmax],
                next_anchor: next,
            });
        }

        st.rt.bind_current_thread()?;
        let pos0 = st.slots[slot_idx].seq_len;
        let (mut draft_ids, _draft_conf) = df.draft(kl, st, cfg, slot_idx, anchor, pos0)?;
        let max_draft = QWEN4_MAX_DECODE_TOKENS - 1;
        if draft_ids.len() > max_draft {
            draft_ids.truncate(max_draft);
        }
        let d_len = draft_ids.len();
        if d_len == 0 {
            let (next, pmax) =
                self.decode_one_greedy_with_pmax(kl, df, st, cfg, slot_idx, anchor)?;
            return Ok(Qwen4SpecStepResult {
                accepted_draft_count: 0,
                drafted_count: 0,
                emitted_tokens: vec![next],
                emitted_pmax: vec![pmax],
                next_anchor: next,
            });
        }

        let m = 1 + d_len;
        let mut verify_in = Vec::with_capacity(m);
        verify_in.push(anchor);
        verify_in.extend_from_slice(&draft_ids);

        let t_ver = Instant::now();
        let stream = st.rt.compute_stream;
        st.rt.copy_dtod_async(
            st.slots[slot_idx].recurrent_snap_blob,
            st.slots[slot_idx].recurrent_blob,
            st.slots[slot_idx].recurrent_bytes,
            stream,
        )?;
        let (_, mrope_ptr) = Self::stage_slot_inputs(st, cfg, slot_idx, &verify_in)?;
        self.launch_t1_or_verify_graph(kl, st, cfg, slot_idx, m, mrope_ptr, true)?;

        let rt = Arc::clone(&st.rt);
        rt.copy_dtoh_pinned_async(
            &mut st.scratch.pinned_host_buf,
            0,
            st.scratch.lp_greedy_dev,
            m * 16,
            stream,
        )?;
        rt.blocking_sync_compute()?;
        record_qwen4_decode_step(
            st,
            cfg,
            true,
            m,
            &[pos0 + m],
            t_ver.elapsed().as_nanos() as u64,
        );

        let raw = st.scratch.pinned_host_buf.as_bytes();
        let mut target_picks = vec![0u32; m];
        let mut target_pmax = vec![0.0f32; m];
        for i in 0..m {
            let (id, pm) = parse_lp_greedy_row(&raw[i * 16..(i + 1) * 16]);
            target_picks[i] = id;
            target_pmax[i] = pm;
        }

        let mut accepted = 0usize;
        let mut emitted = Vec::with_capacity(m);
        let mut emitted_pmax = Vec::with_capacity(m);
        let cap = max_new_tokens.min(m);
        for k in 0..d_len {
            let pick = target_picks[k];
            emitted.push(pick);
            emitted_pmax.push(target_pmax[k]);
            if emitted.len() >= cap || stop_tokens.contains(&pick) {
                if pick == draft_ids[k] {
                    accepted += 1;
                }
                break;
            }
            if pick == draft_ids[k] {
                accepted += 1;
            } else {
                break;
            }
        }
        if accepted == d_len && emitted.len() < cap {
            let last_emitted = emitted.last().copied();
            let stopped = last_emitted.is_some_and(|t| stop_tokens.contains(&t));
            if !stopped {
                emitted.push(target_picks[d_len]);
                emitted_pmax.push(target_pmax[d_len]);
            }
        }

        let n_keep = emitted.len();
        if n_keep == m {
            st.advance_slot_prev_tokens(slot_idx, &verify_in);
        } else {
            Self::commit_partial_verify(
                kl,
                st,
                cfg,
                slot_idx,
                pos0,
                mrope_ptr,
                0,
                &verify_in[..n_keep],
            )?;
        }
        df.commit_taps(
            kl,
            st,
            cfg,
            slot_idx,
            st.scratch.dflash2_taps_dev,
            n_keep,
            pos0,
            stream,
        )?;
        st.slots[slot_idx].seq_len = pos0 + n_keep;

        let next_anchor = *emitted.last().unwrap();
        Ok(Qwen4SpecStepResult {
            accepted_draft_count: accepted,
            drafted_count: d_len,
            emitted_tokens: emitted,
            emitted_pmax,
            next_anchor,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn speculative_step_with_sampler<F>(
        &mut self,
        kl: &KernelLibrary,
        df: &mut Qwen4DFlash2Engine,
        st: &mut Qwen4LoadedStorage,
        cfg: &Qwen4Config,
        slot_idx: usize,
        anchor: u32,
        max_new_tokens: usize,
        stop_tokens: &[u32],
        mut sample_row: F,
    ) -> Result<Qwen4SpecStepResult, ModelError>
    where
        F: FnMut(usize, &mut [f32], Option<u32>) -> (u32, f32, bool),
    {
        st.ensure_not_demoted()?;
        if max_new_tokens <= 1 || cfg.dflash2.is_none() || st.dflash2.is_none() {
            let mut logits = self.decode_one_logits(kl, df, st, cfg, slot_idx, anchor)?;
            let (next, pmax, _) = sample_row(0, &mut logits, None);
            return Ok(Qwen4SpecStepResult {
                accepted_draft_count: 0,
                drafted_count: 0,
                emitted_tokens: vec![next],
                emitted_pmax: vec![pmax],
                next_anchor: next,
            });
        }

        st.rt.bind_current_thread()?;
        let pos0 = st.slots[slot_idx].seq_len;
        let (mut draft_ids, _draft_conf) = df.draft(kl, st, cfg, slot_idx, anchor, pos0)?;
        let max_draft = QWEN4_MAX_DECODE_TOKENS - 1;
        if draft_ids.len() > max_draft {
            draft_ids.truncate(max_draft);
        }
        let d_len = draft_ids.len();
        if d_len == 0 {
            let mut logits = self.decode_one_logits(kl, df, st, cfg, slot_idx, anchor)?;
            let (next, pmax, _) = sample_row(0, &mut logits, None);
            return Ok(Qwen4SpecStepResult {
                accepted_draft_count: 0,
                drafted_count: 0,
                emitted_tokens: vec![next],
                emitted_pmax: vec![pmax],
                next_anchor: next,
            });
        }

        let m = 1 + d_len;
        let mut verify_in = Vec::with_capacity(m);
        verify_in.push(anchor);
        verify_in.extend_from_slice(&draft_ids);

        let t_ver = Instant::now();
        let stream = st.rt.compute_stream;
        st.rt.copy_dtod_async(
            st.slots[slot_idx].recurrent_snap_blob,
            st.slots[slot_idx].recurrent_blob,
            st.slots[slot_idx].recurrent_bytes,
            stream,
        )?;
        let (_, mrope_ptr) = Self::stage_slot_inputs(st, cfg, slot_idx, &verify_in)?;
        self.launch_t1_or_verify_graph(kl, st, cfg, slot_idx, m, mrope_ptr, true)?;

        let v = cfg.vocab_size;
        let rt = Arc::clone(&st.rt);
        rt.copy_dtoh_pinned_async(
            &mut st.scratch.pinned_logits_buf,
            0,
            st.scratch.logits_dev,
            m * v * 4,
            stream,
        )?;
        rt.blocking_sync_compute()?;
        record_qwen4_decode_step(
            st,
            cfg,
            true,
            m,
            &[pos0 + m],
            t_ver.elapsed().as_nanos() as u64,
        );

        let all_logits = &mut st.scratch.pinned_logits_buf.as_f32_mut()[..m * v];

        let mut accepted = 0usize;
        let mut emitted = Vec::with_capacity(m);
        let mut emitted_pmax = Vec::with_capacity(m);
        let cap = max_new_tokens.min(m);
        for k in 0..d_len {
            let row_slice = &mut all_logits[k * v..(k + 1) * v];
            let (picked, pmax, accepted_draft) = sample_row(k, row_slice, Some(draft_ids[k]));
            emitted.push(picked);
            emitted_pmax.push(pmax);
            if accepted_draft {
                accepted += 1;
            }
            if !accepted_draft || emitted.len() >= cap || stop_tokens.contains(&picked) {
                break;
            }
        }
        if accepted == d_len && emitted.len() < cap {
            let stopped = emitted.last().is_some_and(|t| stop_tokens.contains(t));
            if !stopped {
                let row_slice = &mut all_logits[d_len * v..(d_len + 1) * v];
                let (bonus, pmax, _) = sample_row(d_len, row_slice, None);
                emitted.push(bonus);
                emitted_pmax.push(pmax);
            }
        }

        let n_keep = emitted.len();
        if n_keep == m {
            st.advance_slot_prev_tokens(slot_idx, &verify_in);
        } else {
            Self::commit_partial_verify(
                kl,
                st,
                cfg,
                slot_idx,
                pos0,
                mrope_ptr,
                0,
                &verify_in[..n_keep],
            )?;
        }
        df.commit_taps(
            kl,
            st,
            cfg,
            slot_idx,
            st.scratch.dflash2_taps_dev,
            n_keep,
            pos0,
            stream,
        )?;
        st.slots[slot_idx].seq_len = pos0 + n_keep;

        let next_anchor = *emitted.last().unwrap();
        Ok(Qwen4SpecStepResult {
            accepted_draft_count: accepted,
            drafted_count: d_len,
            emitted_tokens: emitted,
            emitted_pmax,
            next_anchor,
        })
    }

    fn emit_b2_step(
        kl: &KernelLibrary,
        st: &Qwen4LoadedStorage,
        cfg: &Qwen4Config,
        m0: usize,
        m1: usize,
        record_verify_stash: bool,
        stream: CuStream,
    ) -> Result<(), ModelError> {
        let m_tot = m0 + m1;
        let slot_offs = [0usize, m0];
        let slot_lens = [m0, m1];
        let h = cfg.hidden_size;
        let hc = cfg.hc_count;
        let hc_dim = cfg.hc_dim();
        let eps = cfg.rms_eps as f32;
        let abl_slot = if st.adapters.abl4_active {
            st.adapters.abl4_slot
        } else {
            0
        };
        let expert_blob_bytes = cfg.expert_blob_bytes() as u64;
        let r_streams = st.scratch.r_streams_b2;
        let record_taps = cfg.dflash2.is_some() && st.dflash2.is_some();
        let tap_cols = cfg
            .dflash2
            .as_ref()
            .map(|d| d.target_layers.len() * h)
            .unwrap_or(0);

        kl.qwen4_embed_q8_0(
            stream,
            Qwen4EmbedQ80Params {
                table_q8_0: st.token_embd_dev,
                token_ids: st.scratch.token_ids_dev,
                out_emb: 0,
                out_r_streams: r_streams,
                token_offset: 0,
                num_tokens: m_tot as u32,
                hidden_size: h as u32,
                vocab_size: cfg.vocab_size as u32,
                hc_count: hc as u32,
                enable_pdl: true,
            },
        )?;

        if !cfg.ple_layers.is_empty()
            && st.ple_table_host.is_some()
            && let Some(ple_l) = cfg.ple_layers.first().copied()
            && let Some(ref ple) = st.layers[ple_l].ple
        {
            let ple_d = cfg.ple_total_dim();
            for s in 0..2usize {
                kl.qwen4_ple_ngram_gather(
                    stream,
                    Qwen4PleNgramGatherParams {
                        ple_table: ple.table_dev_ptr,
                        token_ids: st.scratch.token_ids_dev,
                        prev_tokens: st.slots[s].ple_prev,
                        multipliers: ple.multipliers_dev,
                        head_vocab_sizes: ple.head_vocab_dev,
                        head_offsets: ple.head_offsets_dev,
                        out_ple_emb: st.scratch.ple_emb_f32 + (slot_offs[s] * ple_d * 4) as u64,
                        token_offset: slot_offs[s] as u32,
                        num_tokens: slot_lens[s] as u32,
                        ple_head_dim: cfg.ple_head_dim as u32,
                        ple_num_heads: cfg.ple_num_heads() as u32,
                        ple_eos_id: cfg.ple_eos_token_id as i32,
                        advance_prev: true,
                        enable_pdl: true,
                    },
                )?;
            }
        }

        let mut qsa_ord = 0usize;
        for l in 0..cfg.num_layers {
            let lw = &st.layers[l];
            if let Some(ref ple) = lw.ple
                && st.ple_table_host.is_some()
            {
                let key_dst = if record_verify_stash {
                    st.scratch.ple_stash_key[l]
                } else {
                    st.scratch.ple_key_f32
                };
                let val_dst = if record_verify_stash {
                    st.scratch.ple_stash_val[l]
                } else {
                    st.scratch.ple_val_f32
                };
                if let Some(ki8) = ple.key_i8 {
                    run_qwen4_i8_linear(
                        kl,
                        st,
                        ki8,
                        st.scratch.ple_emb_f32,
                        DType::F32,
                        key_dst,
                        DType::F32,
                        m_tot,
                        stream,
                    )?;
                } else {
                    run_qwen4_bf16_linear(
                        kl,
                        None,
                        st.scratch.ple_emb_f32,
                        st.scratch.ple_emb_bf16,
                        ple.key_bf16,
                        key_dst,
                        m_tot,
                        hc_dim,
                        cfg.ple_total_dim(),
                        stream,
                    )?;
                }
                if let Some(vi8) = ple.val_i8 {
                    run_qwen4_i8_linear(
                        kl,
                        st,
                        vi8,
                        st.scratch.ple_emb_f32,
                        DType::F32,
                        val_dst,
                        DType::F32,
                        m_tot,
                        stream,
                    )?;
                } else {
                    run_qwen4_bf16_linear(
                        kl,
                        None,
                        st.scratch.ple_emb_f32,
                        st.scratch.ple_emb_bf16,
                        ple.val_bf16,
                        val_dst,
                        m_tot,
                        h,
                        cfg.ple_total_dim(),
                        stream,
                    )?;
                }
                if record_verify_stash {
                    st.rt.copy_dtod_async(
                        st.scratch.ple_stash_r[l],
                        r_streams,
                        m_tot * hc_dim * 4,
                        stream,
                    )?;
                }
                for s in 0..2usize {
                    kl.qwen4_ple_gate_conv(
                        stream,
                        Qwen4PleGateConvParams {
                            ple_key_proj: key_dst + (slot_offs[s] * hc_dim * 4) as u64,
                            ple_val_proj: val_dst + (slot_offs[s] * h * 4) as u64,
                            norm_key_w: ple.norm_key,
                            norm_query_w: ple.norm_query,
                            norm_conv_w: ple.norm_conv,
                            conv1d_f16: ple.conv1d_f16,
                            ple_hist: st.slots[s].ple_hist[l],
                            r_streams: r_streams + (slot_offs[s] * hc_dim * 4) as u64,
                            norm_seq_scratch: st.scratch.ple_norm_seq_f32,
                            num_tokens: slot_lens[s] as u32,
                            hidden_size: h as u32,
                            hc_count: hc as u32,
                            eps,
                            enable_pdl: true,
                        },
                    )?;
                }
            }

            kl.qwen4_hc_read(
                stream,
                Qwen4HcReadParams {
                    r_streams,
                    w_norm: lw.hc_attn.w_norm,
                    down_codes: lw.hc_attn.down_codes,
                    down_scales: lw.hc_attn.down_scales,
                    up_codes: lw.hc_attn.up_codes,
                    up_scales: lw.hc_attn.up_scales,
                    inject_bf16: lw.hc_attn.inject_bf16,
                    mixed_out: st.scratch.mixed_f32,
                    inject_scale_out: st.scratch.inject_scale_f32,
                    scratch: st.scratch.hc_scratch,
                    scratch_bytes: st.scratch.hc_scratch_bytes,
                    num_tokens: m_tot as u32,
                    hidden_size: h as u32,
                    hc_lr: cfg.hc_lr as u32,
                    hc_count: hc as u32,
                    eps,
                    enable_pdl: true,
                },
            )?;

            if record_taps
                && let Some(ref df_cfg) = cfg.dflash2
                && let Some(tap_slot) = df_cfg.target_layers.iter().position(|&tl| tl + 1 == l)
            {
                kl.dflash2_window_gather(
                    stream,
                    DFlash2WindowGatherParams {
                        src: st.scratch.mixed_f32,
                        src_dtype: DType::F32,
                        row_indices: 0,
                        norm_weight: 0,
                        dst: st.scratch.dflash2_taps_dev,
                        dst_dtype: DType::F32,
                        num_rows: m_tot as u32,
                        hidden_size: h as u32,
                        src_row_offset: 0,
                        src_stride: h as u32,
                        dst_col_offset: (tap_slot * h) as u32,
                        dst_stride: tap_cols as u32,
                        eps: 1e-6,
                        apply_norm: false,
                        accumulate: false,
                        enable_pdl: true,
                    },
                )?;
            }

            if let Some(ref gdn) = lw.gdn {
                let conv_ch = cfg.gdn_conv_channels();
                let inner = cfg.gdn_inner_size();
                let in_rows = gdn.in_stack.out_dim as usize;
                let mut cur = st.scratch.attn_work;
                let take = |cur: &mut CuDevicePtr, bytes: usize| -> CuDevicePtr {
                    let p = *cur;
                    *cur += align_up(bytes, TENSOR_ALIGN) as u64;
                    p
                };
                let in_proj = if record_verify_stash {
                    st.scratch.gdn_stash_in[l]
                } else {
                    take(&mut cur, m_tot * in_rows * 4)
                };
                let conv_out = take(&mut cur, m_tot * conv_ch * 4);
                let gate_buf = if record_verify_stash {
                    st.scratch.gdn_stash_gate[l]
                } else {
                    take(&mut cur, m_tot * cfg.gdn_v_heads * 4)
                };
                let beta_buf = if record_verify_stash {
                    st.scratch.gdn_stash_beta[l]
                } else {
                    take(&mut cur, m_tot * cfg.gdn_v_heads * 4)
                };
                let y_ssm = take(&mut cur, m_tot * inner * 4);

                run_qwen4_i8_linear(
                    kl,
                    st,
                    gdn.in_stack,
                    st.scratch.mixed_f32,
                    DType::F32,
                    in_proj,
                    DType::F32,
                    m_tot,
                    stream,
                )?;
                kl.qwen4_gdn_alpha_beta(
                    stream,
                    Qwen4GdnAlphaBetaParams {
                        x: st.scratch.mixed_f32,
                        x_dtype: DType::F32,
                        w_alpha: gdn.w_alpha,
                        w_beta: gdn.w_beta,
                        dt_bias: gdn.dt_bias,
                        ssm_a: gdn.ssm_a,
                        gate_out: gate_buf,
                        beta_out: beta_buf,
                        num_tokens: m_tot as u32,
                        hidden_size: h as u32,
                        num_v_heads: cfg.gdn_v_heads as u32,
                        enable_pdl: true,
                    },
                )?;
                for s in 0..2usize {
                    let off = slot_offs[s];
                    let ms = slot_lens[s];
                    kl.qwen4_gdn_conv_prep(
                        stream,
                        Qwen4GdnConvPrepParams {
                            qkv_in: in_proj + (off * in_rows * 4) as u64,
                            qkv_stride: gdn.in_stack.out_dim,
                            conv_w: gdn.conv_w,
                            conv_hist: st.slots[s].gdn_conv_hist[l],
                            conv_out: conv_out + (off * conv_ch * 4) as u64,
                            num_tokens: ms as u32,
                            conv_channels: conv_ch as u32,
                            qk_heads_total: (2 * cfg.gdn_qk_heads) as u32,
                            eps,
                            enable_pdl: true,
                        },
                    )?;
                    kl.qwen4_gdn_scan(
                        stream,
                        Qwen4GdnScanParams {
                            conv_qkv: conv_out + (off * conv_ch * 4) as u64,
                            z_in: in_proj + (off * in_rows * 4) as u64,
                            z_offset: conv_ch as u32,
                            z_stride: gdn.in_stack.out_dim,
                            gate_in: gate_buf + (off * cfg.gdn_v_heads * 4) as u64,
                            beta_in: beta_buf + (off * cfg.gdn_v_heads * 4) as u64,
                            ssm_norm_w: gdn.ssm_norm,
                            s_state: st.slots[s].gdn_s_state[l],
                            y_out: y_ssm + (off * inner * 4) as u64,
                            num_tokens: ms as u32,
                            num_k_heads: cfg.gdn_qk_heads as u32,
                            num_v_heads: cfg.gdn_v_heads as u32,
                            eps,
                            enable_pdl: true,
                        },
                    )?;
                }
                run_qwen4_i8_linear(
                    kl,
                    st,
                    gdn.ssm_out,
                    y_ssm,
                    DType::F32,
                    st.scratch.block_out_f32,
                    DType::F32,
                    m_tot,
                    stream,
                )?;
            } else if let Some(ref qsa) = lw.qsa {
                let q_interleaved = cfg.qsa_q_heads * 2 * cfg.qsa_head_dim;
                let kv_dim = cfg.qsa_kv_heads * cfg.qsa_head_dim;
                let idx_q_dim = cfg.qsa_idx_heads * cfg.qsa_idx_dim;
                let q_out_dim = cfg.qsa_q_heads * cfg.qsa_head_dim;
                let in_rows = qsa.in_stack.out_dim as usize;
                let max_cap = st.slots[0]
                    .qsa_graph_cap_cells
                    .max(st.slots[1].qsa_graph_cap_cells)
                    .max(256);
                let max_blocks_stride = (max_cap / 4 + 4) as u32;
                let sel_stride = (cfg.qsa_idx_top_k + 8) as u32;
                let scale = 1.0f32 / (cfg.qsa_head_dim as f32).sqrt();

                let mut cur = st.scratch.attn_work;
                let take = |cur: &mut CuDevicePtr, bytes: usize| -> CuDevicePtr {
                    let p = *cur;
                    *cur += align_up(bytes, TENSOR_ALIGN) as u64;
                    p
                };
                let in_proj = if record_verify_stash {
                    st.scratch.qsa_stash_in[l]
                } else {
                    take(&mut cur, m_tot * in_rows * 4)
                };
                let q_rot_bf16 = take(&mut cur, m_tot * q_out_dim * 2);
                let q_gate_bf16 = take(&mut cur, m_tot * q_out_dim * 2);
                let idx_q_rot = take(&mut cur, m_tot * idx_q_dim * 4);
                let block_scores = take(&mut cur, m_tot.max(4) * (max_blocks_stride as usize) * 4);
                let sel_cells = take(&mut cur, m_tot * (sel_stride as usize) * 4);
                let sel_counts = take(&mut cur, m_tot * 4);
                let attn_y = take(&mut cur, m_tot * q_out_dim * 4);

                run_qwen4_i8_linear(
                    kl,
                    st,
                    qsa.in_stack,
                    st.scratch.mixed_f32,
                    DType::F32,
                    in_proj,
                    DType::F32,
                    m_tot,
                    stream,
                )?;
                for s in 0..2usize {
                    let off = slot_offs[s];
                    let ms = slot_lens[s];
                    let (k_cache, v_cache) = st.active_qsa_kv_ptrs(s, qsa_ord);
                    let kv_cell_stride = st.slots[s].qsa_kv[qsa_ord].kv_cell_bytes as u64;
                    let idx_pooled = st.slots[s].qsa_kv[qsa_ord].idx_pooled_vram;
                    let pos_ptr = st.scratch.positions_dev + (off * 4) as u64;
                    let in_row = in_proj + (off * in_rows * 4) as u64;
                    let q_rot_s = q_rot_bf16 + (off * q_out_dim * 2) as u64;
                    let q_gate_s = q_gate_bf16 + (off * q_out_dim * 2) as u64;
                    let idx_q_s = idx_q_rot + (off * idx_q_dim * 4) as u64;
                    let sel_cells_s = sel_cells + (off * (sel_stride as usize) * 4) as u64;
                    let sel_counts_s = sel_counts + (off * 4) as u64;
                    let attn_y_s = attn_y + (off * q_out_dim * 4) as u64;

                    kl.qwen4_qsa_prep_kv_append(
                        stream,
                        Qwen4QsaPrepKvAppendParams {
                            qkv_in: in_row,
                            q_offset: 0,
                            k_offset: q_interleaved as u32,
                            v_offset: (q_interleaved + kv_dim) as u32,
                            row_stride: qsa.in_stack.out_dim,
                            q_norm_w: qsa.q_norm,
                            k_norm_w: qsa.k_norm,
                            positions_dev: pos_ptr,
                            mrope_pos3_dev: st.slots[s].mrope_pos3_dev,
                            q_rot_bf16: q_rot_s,
                            q_gate_bf16: q_gate_s,
                            k_cache,
                            v_cache,
                            num_tokens: ms as u32,
                            num_q_heads: cfg.qsa_q_heads as u32,
                            num_kv_heads: cfg.qsa_kv_heads as u32,
                            start_pos: 0,
                            kv_cell_stride,
                            eps,
                            rope_theta: cfg.rope_theta as f32,
                            enable_pdl: true,
                        },
                    )?;
                    kl.qwen4_qsa_indexer_prep(
                        stream,
                        Qwen4QsaIndexerPrepParams {
                            qkv_in: in_row,
                            idx_q_offset: (q_interleaved + 2 * kv_dim) as u32,
                            idx_k_offset: (q_interleaved + 2 * kv_dim + idx_q_dim) as u32,
                            row_stride: qsa.in_stack.out_dim,
                            idx_q_norm_w: qsa.idx_q_norm,
                            idx_k_norm_w: qsa.idx_k_norm,
                            positions_dev: pos_ptr,
                            mrope_pos3_dev: st.slots[s].mrope_pos3_dev,
                            idx_tail_raw: st.slots[s].qsa_idx_tail[l],
                            idx_pooled_k: idx_pooled,
                            idx_q_rot_out: idx_q_s,
                            num_tokens: ms as u32,
                            idx_heads: cfg.qsa_idx_heads as u32,
                            start_pos: 0,
                            eps,
                            rope_theta: cfg.rope_theta as f32,
                            enable_pdl: true,
                        },
                    )?;
                    kl.qwen4_qsa_indexer_select(
                        stream,
                        Qwen4QsaIndexerSelectParams {
                            idx_q_rot: idx_q_s,
                            idx_pooled_k: idx_pooled,
                            positions_dev: pos_ptr,
                            block_scores_scratch: block_scores,
                            sel_cells_out: sel_cells_s,
                            sel_counts_out: sel_counts_s,
                            num_queries: ms as u32,
                            idx_heads: cfg.qsa_idx_heads as u32,
                            start_pos: 0,
                            max_blocks_stride,
                            top_k_cells: cfg.qsa_idx_top_k as u32,
                            sel_stride,
                            enable_pdl: true,
                        },
                    )?;
                    kl.qwen4_qsa_indexed_attn(
                        stream,
                        Qwen4QsaIndexedAttnParams {
                            q_bf16: q_rot_s,
                            gate_bf16: q_gate_s,
                            k_cache,
                            v_cache,
                            sel_cells: sel_cells_s,
                            sel_counts: sel_counts_s,
                            out: attn_y_s,
                            out_dtype: DType::F32,
                            num_queries: ms as u32,
                            num_q_heads: cfg.qsa_q_heads as u32,
                            num_kv_heads: cfg.qsa_kv_heads as u32,
                            kv_cell_stride,
                            sel_stride,
                            scale,
                            enable_pdl: true,
                        },
                    )?;
                }
                run_qwen4_i8_linear(
                    kl,
                    st,
                    qsa.attn_out,
                    attn_y,
                    DType::F32,
                    st.scratch.block_out_f32,
                    DType::F32,
                    m_tot,
                    stream,
                )?;
                qsa_ord += 1;
            }

            kl.qwen4_hc_write_abl(
                stream,
                Qwen4HcWriteAblParams {
                    block_in: st.scratch.block_out_f32,
                    in_dtype: DType::F32,
                    abl_slot,
                    abl_layer: l as u32,
                    abl_site: 0,
                    abl_scale_override: 1.0,
                    inject_scale: st.scratch.inject_scale_f32,
                    r_streams,
                    num_tokens: m_tot as u32,
                    hidden_size: h as u32,
                    hc_count: hc as u32,
                    enable_pdl: true,
                },
            )?;

            kl.qwen4_hc_read(
                stream,
                Qwen4HcReadParams {
                    r_streams,
                    w_norm: lw.hc_ffn.w_norm,
                    down_codes: lw.hc_ffn.down_codes,
                    down_scales: lw.hc_ffn.down_scales,
                    up_codes: lw.hc_ffn.up_codes,
                    up_scales: lw.hc_ffn.up_scales,
                    inject_bf16: lw.hc_ffn.inject_bf16,
                    mixed_out: st.scratch.mixed_f32,
                    inject_scale_out: st.scratch.inject_scale_f32,
                    scratch: st.scratch.hc_scratch,
                    scratch_bytes: st.scratch.hc_scratch_bytes,
                    num_tokens: m_tot as u32,
                    hidden_size: h as u32,
                    hc_lr: cfg.hc_lr as u32,
                    hc_count: hc as u32,
                    eps,
                    enable_pdl: true,
                },
            )?;

            kl.qwen4_moe_router_top8(
                stream,
                Qwen4MoeRouterTop8Params {
                    x: st.scratch.mixed_f32,
                    x_dtype: DType::F32,
                    router_w: lw.router_w,
                    shexp_gate_w: lw.shexp_gate_w,
                    out_ids: st.scratch.router_ids_u32,
                    out_weights: st.scratch.router_weights_f32,
                    out_shexp_scale: st.scratch.shexp_scale_f32,
                    scratch: st.scratch.hc_scratch,
                    scratch_bytes: st.scratch.hc_scratch_bytes,
                    num_tokens: m_tot as u32,
                    hidden_size: h as u32,
                    num_experts: cfg.num_experts as u32,
                    top_k: cfg.top_k as u32,
                    renorm: cfg.expert_weights_norm,
                    enable_pdl: true,
                },
            )?;

            run_qwen4_i8_linear(
                kl,
                st,
                lw.shexp_gu,
                st.scratch.mixed_f32,
                DType::F32,
                st.scratch.shexp_gu_f32,
                DType::F32,
                m_tot,
                stream,
            )?;
            kl.qwen4_i8_swiglu_decode_gemv(
                stream,
                Qwen4I8DecodeGemvParams {
                    x: st.scratch.shexp_gu_f32,
                    x_dtype: DType::F32,
                    qx: 0,
                    a_scale: 0,
                    a_scale_stride: 0,
                    w_codes: lw.shexp_down.codes,
                    w_scale: lw.shexp_down.scales,
                    y: st.scratch.shexp_out_f32,
                    y_dtype: DType::F32,
                    scratch: st.scratch.i8_scratch,
                    scratch_bytes: st.scratch.i8_scratch_bytes,
                    m: m_tot as u32,
                    n: lw.shexp_down.out_dim,
                    k: lw.shexp_down.in_dim,
                    enable_pdl: true,
                },
                cfg.shared_ff_size as u32,
            )?;

            kl.qwen4_stq_moe_decode(
                stream,
                Qwen4StqMoeDecodeParams {
                    x: st.scratch.mixed_f32,
                    x_dtype: DType::F32,
                    experts_base: lw.experts_base,
                    expert_ids: st.scratch.router_ids_u32,
                    scratch: st.scratch.moe_decode_scratch,
                    scratch_bytes: st.scratch.moe_decode_scratch_bytes,
                    parts_out: st.scratch.moe_decode_parts,
                    num_tokens: m_tot as u32,
                    num_experts: cfg.num_experts as u32,
                    top_k: cfg.top_k as u32,
                    hidden_size: h as u32,
                    ff_size: cfg.expert_ff_size as u32,
                    expert_blob_bytes,
                    enable_pdl: true,
                },
            )?;

            kl.qwen4_moe_combine_abl(
                stream,
                Qwen4MoeCombineAblParams {
                    parts: st.scratch.moe_decode_parts,
                    router_weights: st.scratch.router_weights_f32,
                    shared_raw: st.scratch.shexp_out_f32,
                    shexp_scale: st.scratch.shexp_scale_f32,
                    abl_slot,
                    abl_layer: l as u32,
                    abl_site: 1,
                    abl_scale_override: 1.0,
                    inject_scale: st.scratch.inject_scale_f32,
                    r_streams,
                    block_out: st.scratch.block_out_f32,
                    num_tokens: m_tot as u32,
                    hidden_size: h as u32,
                    top_k: cfg.top_k as u32,
                    hc_count: hc as u32,
                    enable_pdl: true,
                },
            )?;
        }

        emit_qwen4_head_logits(kl, st, cfg, r_streams, m_tot, record_taps, stream)?;
        kl.qwen4_logprob_topk16(
            stream,
            Qwen4LogprobTopkParams {
                logits: st.scratch.logits_dev,
                lp_rows_out: st.scratch.lp_greedy_dev,
                scratch: st.scratch.i8_scratch,
                scratch_bytes: st.scratch.i8_scratch_bytes,
                num_rows: m_tot as u32,
                vocab_size: cfg.vocab_size as u32,
                top_k: 1,
                lp_stride: 4,
                enable_pdl: true,
            },
        )?;
        Ok(())
    }

    fn emit_b2_t1_step(
        kl: &KernelLibrary,
        st: &Qwen4LoadedStorage,
        cfg: &Qwen4Config,
        stream: CuStream,
    ) -> Result<(), ModelError> {
        Self::emit_b2_step(kl, st, cfg, 1, 1, false, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn speculative_pair_b2_greedy(
        &mut self,
        kl: &KernelLibrary,
        df: &mut Qwen4DFlash2Engine,
        st: &mut Qwen4LoadedStorage,
        cfg: &Qwen4Config,
        tok0: u32,
        tok1: u32,
        max_new0: usize,
        max_new1: usize,
    ) -> Result<(Qwen4SpecStepResult, Qwen4SpecStepResult), ModelError> {
        self.speculative_pair_b2_greedy_with_stops(
            kl,
            df,
            st,
            cfg,
            tok0,
            tok1,
            max_new0,
            max_new1,
            &[],
            &[],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn speculative_pair_b2_greedy_with_stops(
        &mut self,
        kl: &KernelLibrary,
        df: &mut Qwen4DFlash2Engine,
        st: &mut Qwen4LoadedStorage,
        cfg: &Qwen4Config,
        tok0: u32,
        tok1: u32,
        max_new0: usize,
        max_new1: usize,
        stop_tokens0: &[u32],
        stop_tokens1: &[u32],
    ) -> Result<(Qwen4SpecStepResult, Qwen4SpecStepResult), ModelError> {
        st.ensure_not_demoted()?;
        if max_new0 <= 1 || max_new1 <= 1 || cfg.dflash2.is_none() || st.dflash2.is_none() {
            let r0 =
                self.speculative_step_greedy(kl, df, st, cfg, 0, tok0, max_new0, stop_tokens0)?;
            let r1 =
                self.speculative_step_greedy(kl, df, st, cfg, 1, tok1, max_new1, stop_tokens1)?;
            return Ok((r0, r1));
        }

        st.rt.bind_current_thread()?;
        let pos0 = st.slots[0].seq_len;
        let pos1 = st.slots[1].seq_len;
        let ((mut d0, _), (mut d1, _)) = df.draft_pair(kl, st, cfg, tok0, pos0, tok1, pos1)?;
        let max_each = ((QWEN4_MAX_DECODE_TOKENS / 2).saturating_sub(1)).min(5);
        if d0.len() > max_each {
            d0.truncate(max_each);
        }
        if d1.len() > max_each {
            d1.truncate(max_each);
        }
        if d0.is_empty() || d1.is_empty() {
            let r0 =
                self.speculative_step_greedy(kl, df, st, cfg, 0, tok0, max_new0, stop_tokens0)?;
            let r1 =
                self.speculative_step_greedy(kl, df, st, cfg, 1, tok1, max_new1, stop_tokens1)?;
            return Ok((r0, r1));
        }

        let m0 = 1 + d0.len();
        let m1 = 1 + d1.len();
        let m_tot = m0 + m1;
        let mut ver0 = Vec::with_capacity(m0);
        ver0.push(tok0);
        ver0.extend_from_slice(&d0);
        let mut ver1 = Vec::with_capacity(m1);
        ver1.push(tok1);
        ver1.extend_from_slice(&d1);

        st.ensure_slot_kv_capacity(0, cfg, pos0 + m0)?;
        st.ensure_slot_kv_capacity(1, cfg, pos1 + m1)?;
        st.ensure_slot_qsa_graph_cap(0, pos0 + m0);
        st.ensure_slot_qsa_graph_cap(1, pos1 + m1);

        let t_ver = Instant::now();
        let stream = st.rt.compute_stream;
        for s in 0..2usize {
            st.rt.copy_dtod_async(
                st.slots[s].recurrent_snap_blob,
                st.slots[s].recurrent_blob,
                st.slots[s].recurrent_bytes,
                stream,
            )?;
        }

        let mut tok_bytes = [0u8; QWEN4_MAX_DECODE_TOKENS * 4];
        let mut pos_bytes = [0u8; QWEN4_MAX_DECODE_TOKENS * 4];
        for (i, &tk) in ver0.iter().enumerate() {
            tok_bytes[i * 4..(i + 1) * 4].copy_from_slice(&tk.to_le_bytes());
            let p = (pos0 + i) as u32;
            pos_bytes[i * 4..(i + 1) * 4].copy_from_slice(&p.to_le_bytes());
        }
        for (i, &tk) in ver1.iter().enumerate() {
            let idx = m0 + i;
            tok_bytes[idx * 4..(idx + 1) * 4].copy_from_slice(&tk.to_le_bytes());
            let p = (pos1 + i) as u32;
            pos_bytes[idx * 4..(idx + 1) * 4].copy_from_slice(&p.to_le_bytes());
        }
        st.rt
            .copy_htod_async(st.scratch.token_ids_dev, &tok_bytes[..m_tot * 4], stream)?;
        st.rt
            .copy_htod_async(st.scratch.positions_dev, &pos_bytes[..m_tot * 4], stream)?;

        let g0 = st.slots[0].graph_generation;
        let g1 = st.slots[1].graph_generation;
        let needs_cap = match self.b2_verify_graph {
            Some((cg0, cg1, cm0, cm1, _)) => cg0 != g0 || cg1 != g1 || cm0 != m0 || cm1 != m1,
            None => true,
        };
        if needs_cap {
            let cap_stream = OwnedCuStream::new_non_blocking(&st.rt)?;
            let res = CapturedGraph::capture(
                &st.rt,
                cap_stream.raw(),
                CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                |s| {
                    Self::emit_b2_step(kl, st, cfg, m0, m1, true, s).map_err(|e| match e {
                        ModelError::Cuda(ce) => ce,
                        other => caldera_cuda::CudaError::InvalidArg(other.to_string()),
                    })
                },
            )?;
            self.b2_verify_graph = Some((g0, g1, m0, m1, res));
        }
        self.b2_verify_graph.as_ref().unwrap().4.launch(stream)?;

        let rt = Arc::clone(&st.rt);
        rt.copy_dtoh_pinned_async(
            &mut st.scratch.pinned_host_buf,
            0,
            st.scratch.lp_greedy_dev,
            m_tot * 16,
            stream,
        )?;
        rt.blocking_sync_compute()?;
        record_qwen4_decode_step(
            st,
            cfg,
            true,
            m_tot,
            &[pos0 + m0, pos1 + m1],
            t_ver.elapsed().as_nanos() as u64,
        );

        let raw = st.scratch.pinned_host_buf.as_bytes();
        let mut target_picks = vec![0u32; m_tot];
        let mut target_pmax = vec![0.0f32; m_tot];
        for i in 0..m_tot {
            let (id, pm) = parse_lp_greedy_row(&raw[i * 16..(i + 1) * 16]);
            target_picks[i] = id;
            target_pmax[i] = pm;
        }

        let accept_slot = |picks: &[u32],
                           pmaxs: &[f32],
                           drafts: &[u32],
                           max_new: usize,
                           stops: &[u32]|
         -> (usize, Vec<u32>, Vec<f32>) {
            let d_len = drafts.len();
            let cap = max_new.min(1 + d_len);
            let mut accepted = 0usize;
            let mut emitted = Vec::with_capacity(1 + d_len);
            let mut emitted_pmax = Vec::with_capacity(1 + d_len);
            for k in 0..d_len {
                let pick = picks[k];
                emitted.push(pick);
                emitted_pmax.push(pmaxs[k]);
                if emitted.len() >= cap || stops.contains(&pick) {
                    if pick == drafts[k] {
                        accepted += 1;
                    }
                    break;
                }
                if pick == drafts[k] {
                    accepted += 1;
                } else {
                    break;
                }
            }
            if accepted == d_len && emitted.len() < cap {
                let stopped = emitted.last().is_some_and(|t| stops.contains(t));
                if !stopped {
                    emitted.push(picks[d_len]);
                    emitted_pmax.push(pmaxs[d_len]);
                }
            }
            (accepted, emitted, emitted_pmax)
        };

        let (acc0, emitted0, pmax0) = accept_slot(
            &target_picks[..m0],
            &target_pmax[..m0],
            &d0,
            max_new0,
            stop_tokens0,
        );
        let (acc1, emitted1, pmax1) = accept_slot(
            &target_picks[m0..m_tot],
            &target_pmax[m0..m_tot],
            &d1,
            max_new1,
            stop_tokens1,
        );

        let n_keep0 = emitted0.len();
        if n_keep0 == m0 {
            st.advance_slot_prev_tokens(0, &ver0);
        } else {
            let mrope0 = st.slots[0].mrope_pos3_dev;
            Self::commit_partial_verify(kl, st, cfg, 0, pos0, mrope0, 0, &ver0[..n_keep0])?;
        }

        let n_keep1 = emitted1.len();
        if n_keep1 == m1 {
            st.advance_slot_prev_tokens(1, &ver1);
        } else {
            let mrope1 = st.slots[1].mrope_pos3_dev;
            Self::commit_partial_verify(kl, st, cfg, 1, pos1, mrope1, m0, &ver1[..n_keep1])?;
        }

        let tap_row_bytes = cfg
            .dflash2
            .as_ref()
            .map(|d| (d.target_layers.len() * cfg.hidden_size * 4) as u64)
            .unwrap_or(0);
        df.commit_taps(
            kl,
            st,
            cfg,
            0,
            st.scratch.dflash2_taps_dev,
            n_keep0,
            pos0,
            stream,
        )?;
        df.commit_taps(
            kl,
            st,
            cfg,
            1,
            st.scratch.dflash2_taps_dev + (m0 as u64) * tap_row_bytes,
            n_keep1,
            pos1,
            stream,
        )?;
        st.slots[0].seq_len = pos0 + n_keep0;
        st.slots[1].seq_len = pos1 + n_keep1;

        let next0 = *emitted0.last().unwrap();
        let next1 = *emitted1.last().unwrap();
        Ok((
            Qwen4SpecStepResult {
                accepted_draft_count: acc0,
                drafted_count: d0.len(),
                emitted_tokens: emitted0,
                emitted_pmax: pmax0,
                next_anchor: next0,
            },
            Qwen4SpecStepResult {
                accepted_draft_count: acc1,
                drafted_count: d1.len(),
                emitted_tokens: emitted1,
                emitted_pmax: pmax1,
                next_anchor: next1,
            },
        ))
    }

    fn launch_b2_t1_step(
        &mut self,
        kl: &KernelLibrary,
        df: &Qwen4DFlash2Engine,
        st: &mut Qwen4LoadedStorage,
        cfg: &Qwen4Config,
        tok0: u32,
        tok1: u32,
    ) -> Result<(), ModelError> {
        st.ensure_not_demoted()?;
        st.rt.bind_current_thread()?;
        let pos0 = st.slots[0].seq_len;
        let pos1 = st.slots[1].seq_len;
        st.ensure_slot_kv_capacity(0, cfg, pos0 + 1)?;
        st.ensure_slot_kv_capacity(1, cfg, pos1 + 1)?;
        st.ensure_slot_qsa_graph_cap(0, pos0 + 1);
        st.ensure_slot_qsa_graph_cap(1, pos1 + 1);

        let stream = st.rt.compute_stream;
        let mut tok_bytes = [0u8; 8];
        tok_bytes[0..4].copy_from_slice(&tok0.to_le_bytes());
        tok_bytes[4..8].copy_from_slice(&tok1.to_le_bytes());
        let mut pos_bytes = [0u8; 8];
        pos_bytes[0..4].copy_from_slice(&(pos0 as u32).to_le_bytes());
        pos_bytes[4..8].copy_from_slice(&(pos1 as u32).to_le_bytes());
        st.rt
            .copy_htod_async(st.scratch.token_ids_dev, &tok_bytes, stream)?;
        st.rt
            .copy_htod_async(st.scratch.positions_dev, &pos_bytes, stream)?;

        let g0 = st.slots[0].graph_generation;
        let g1 = st.slots[1].graph_generation;
        let needs_cap = match self.b2_graph {
            Some((cg0, cg1, _)) => cg0 != g0 || cg1 != g1,
            None => true,
        };
        if needs_cap {
            let cap_stream = OwnedCuStream::new_non_blocking(&st.rt)?;
            let res = CapturedGraph::capture(
                &st.rt,
                cap_stream.raw(),
                CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                |s| {
                    Self::emit_b2_t1_step(kl, st, cfg, s).map_err(|e| match e {
                        ModelError::Cuda(ce) => ce,
                        other => caldera_cuda::CudaError::InvalidArg(other.to_string()),
                    })
                },
            )?;
            self.b2_graph = Some((g0, g1, res));
        }
        self.b2_graph.as_ref().unwrap().2.launch(stream)?;

        if let Some(ref df_cfg) = cfg.dflash2
            && st.dflash2.is_some()
        {
            let tap_row_bytes = (df_cfg.target_layers.len() * cfg.hidden_size * 4) as u64;
            df.commit_taps(kl, st, cfg, 0, st.scratch.dflash2_taps_dev, 1, pos0, stream)?;
            df.commit_taps(
                kl,
                st,
                cfg,
                1,
                st.scratch.dflash2_taps_dev + tap_row_bytes,
                1,
                pos1,
                stream,
            )?;
        }
        st.advance_slot_prev_tokens(0, &[tok0]);
        st.advance_slot_prev_tokens(1, &[tok1]);
        st.slots[0].seq_len = pos0 + 1;
        st.slots[1].seq_len = pos1 + 1;
        Ok(())
    }

    #[allow(clippy::type_complexity)]
    pub fn decode_pair_b2_greedy_with_pmax(
        &mut self,
        kl: &KernelLibrary,
        df: &Qwen4DFlash2Engine,
        st: &mut Qwen4LoadedStorage,
        cfg: &Qwen4Config,
        tok0: u32,
        tok1: u32,
    ) -> Result<((u32, f32), (u32, f32)), ModelError> {
        let t0 = Instant::now();
        self.launch_b2_t1_step(kl, df, st, cfg, tok0, tok1)?;
        let rt = Arc::clone(&st.rt);
        rt.copy_dtoh_pinned_async(
            &mut st.scratch.pinned_host_buf,
            0,
            st.scratch.lp_greedy_dev,
            32,
            rt.compute_stream,
        )?;
        rt.blocking_sync_compute()?;
        let s0 = st.slots[0].seq_len;
        let s1 = st.slots[1].seq_len;
        record_qwen4_decode_step(st, cfg, false, 2, &[s0, s1], t0.elapsed().as_nanos() as u64);
        let raw = st.scratch.pinned_host_buf.as_bytes();
        Ok((
            parse_lp_greedy_row(&raw[0..16]),
            parse_lp_greedy_row(&raw[16..32]),
        ))
    }

    pub fn decode_pair_b2_greedy(
        &mut self,
        kl: &KernelLibrary,
        df: &Qwen4DFlash2Engine,
        st: &mut Qwen4LoadedStorage,
        cfg: &Qwen4Config,
        tok0: u32,
        tok1: u32,
    ) -> Result<(u32, u32), ModelError> {
        let ((n0, _), (n1, _)) =
            self.decode_pair_b2_greedy_with_pmax(kl, df, st, cfg, tok0, tok1)?;
        Ok((n0, n1))
    }

    pub fn decode_pair_b2_logits(
        &mut self,
        kl: &KernelLibrary,
        df: &Qwen4DFlash2Engine,
        st: &mut Qwen4LoadedStorage,
        cfg: &Qwen4Config,
        tok0: u32,
        tok1: u32,
    ) -> Result<(Vec<f32>, Vec<f32>), ModelError> {
        let t0 = Instant::now();
        self.launch_b2_t1_step(kl, df, st, cfg, tok0, tok1)?;
        let v = cfg.vocab_size;
        let rt = Arc::clone(&st.rt);
        rt.copy_dtoh_pinned_async(
            &mut st.scratch.pinned_logits_buf,
            0,
            st.scratch.logits_dev,
            2 * v * 4,
            rt.compute_stream,
        )?;
        rt.blocking_sync_compute()?;
        let s0 = st.slots[0].seq_len;
        let s1 = st.slots[1].seq_len;
        record_qwen4_decode_step(st, cfg, false, 2, &[s0, s1], t0.elapsed().as_nanos() as u64);
        let src = st.scratch.pinned_logits_buf.as_f32_slice();
        Ok((src[..v].to_vec(), src[v..2 * v].to_vec()))
    }
}
