use crate::common::vision::CachedVisionEmbedding;
use crate::muse_glimmer::loader::{GlimmerHostIoPage, MuseGlimmerModel};
use crate::muse_glimmer::{GLIMMER_MAX_BATCH, GLIMMER_PREFILL_CHUNK};
use crate::{CapturedLayerOutput, CapturedTrace, ModelError};
use caldera_cuda::{
    Abl4FullRxrRowsParams, EagerDebugTap, HYBRID_ATTN_PASS_FINALIZE, HYBRID_ATTN_PASS_INIT,
    HYBRID_ATTN_PASS_SINGLE, HybridKvAppendParams, HybridKvFormat, HybridPromptAttnParams,
    NvFp4DecodeGemvParams, NvFp4Epilogue, NvFp4PrefillGemmParams,
};
use caldera_hal::DType;
use std::ffi::c_void;
use std::sync::Arc;
use std::time::Instant;

pub struct PrefillOutput {
    pub greedy_token: u32,
    pub greedy_pmax: f32,
    pub logits: Option<Vec<f32>>,
    pub trace: Option<CapturedTrace>,
}

pub fn find_glimmer_patch_runs(tokens: &[u32], patch_token_id: u32) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    let mut i = 0usize;
    while i < tokens.len() {
        if tokens[i] == patch_token_id {
            let start = i;
            while i < tokens.len() && tokens[i] == patch_token_id {
                i += 1;
            }
            runs.push((start, i));
        } else {
            i += 1;
        }
    }
    runs
}

impl<'a> MuseGlimmerModel<'a> {
    pub fn prefill_tokens(
        &mut self,
        slot: usize,
        tokens: &[u32],
        image_bytes: &[&[u8]],
        banned_tokens: &[u32],
        want_logits: bool,
        tap: &EagerDebugTap,
    ) -> Result<PrefillOutput, ModelError> {
        if slot >= GLIMMER_MAX_BATCH {
            return Err(ModelError::InvalidConfig(format!("invalid slot {slot}")));
        }
        if tokens.is_empty() {
            return Err(ModelError::InvalidConfig(
                "prefill_tokens requires non-empty token slice".to_string(),
            ));
        }
        let t0 = Instant::now();
        self.rt.bind_current_thread()?;
        self.clear_spec_state(slot);
        let start_seq_len = self.seqs[slot].seq_len;
        if self.seqs[slot].token_history.len() != start_seq_len {
            self.seqs[slot].token_history.clear();
        }

        let mut vision_spans: Vec<(usize, usize, Arc<CachedVisionEmbedding>)> = Vec::new();
        if !image_bytes.is_empty() {
            let runs = find_glimmer_patch_runs(tokens, self.cfg.patch_token_id);
            if runs.len() != image_bytes.len() {
                return Err(ModelError::InvalidConfig(format!(
                    "prompt has {} <|patch|> spans for {} image(s)",
                    runs.len(),
                    image_bytes.len()
                )));
            }
            let encoded = self.encode_images_cached(image_bytes)?;
            let e = self.cfg.hidden_size;
            for (&(start, end), emb) in runs.iter().zip(encoded) {
                let count = end - start;
                if emb.rows_f32.len() != count * e {
                    return Err(ModelError::ShapeMismatch(format!(
                        "encoded image produced {} rows, prompt <|patch|> span expects {count}",
                        emb.rows_f32.len() / e
                    )));
                }
                vision_spans.push((start, end, emb));
            }
        }

        let e = self.cfg.hidden_size;
        let f = self.cfg.feed_forward_length;
        let qd = self.cfg.q_dim();
        let kd = self.cfg.kv_dim();
        let qg = self.cfg.qgkv_rows();
        let rms_eps = self.cfg.rms_eps as f32;
        let post_eps = self.cfg.post_rms_eps as f32;
        let attn_scale = self.cfg.attn_scale();
        let st = self.rt.compute_stream;

        let mut captured_layers: Vec<Vec<f32>> = if tap.is_enabled() {
            vec![Vec::new(); self.cfg.block_count]
        } else {
            Vec::new()
        };

        let mut c0 = 0usize;
        let mut last_chunk_rows = 0usize;
        let chunk_cap = GLIMMER_PREFILL_CHUNK.min(self.near_kv_cells.max(1));
        while c0 < tokens.len() {
            let rows = (tokens.len() - c0).min(chunk_cap);
            last_chunk_rows = rows;
            self.ensure_near_kv_room(slot, rows)?;
            let pos0 = self.seqs[slot].seq_len;

            let c1 = c0 + rows;
            let mut any_vision = false;
            {
                let io = self.scratch.io_page_mut();
                for i in 0..rows {
                    let g_idx = c0 + i;
                    io.tokens[i] = tokens[g_idx];
                    io.positions[i] = (pos0 + i) as u32;
                    io.skip_mask[i] = 0;
                }
                for &(s_start, s_end, _) in &vision_spans {
                    let ov0 = s_start.max(c0);
                    let ov1 = s_end.min(c1);
                    if ov0 < ov1 {
                        io.skip_mask[(ov0 - c0)..(ov1 - c0)].fill(1);
                        any_vision = true;
                    }
                }
            }

            unsafe {
                let io_ptr: *const GlimmerHostIoPage = self.scratch.io_page();
                self.rt.copy_htod_async_raw(
                    self.scratch.d_tokens,
                    (&(*io_ptr).tokens[0]) as *const u32 as *const c_void,
                    rows * 4,
                    st,
                )?;
                self.rt.copy_htod_async_raw(
                    self.scratch.d_positions,
                    (&(*io_ptr).positions[0]) as *const u32 as *const c_void,
                    rows * 4,
                    st,
                )?;
                if any_vision {
                    self.rt.copy_htod_async_raw(
                        self.scratch.d_skip_mask,
                        (&(*io_ptr).skip_mask[0]) as *const u8 as *const c_void,
                        rows,
                        st,
                    )?;
                }
            }

            if any_vision {
                let mut stage_byte_off = 0usize;
                for &(s_start, s_end, ref emb) in &vision_spans {
                    let ov0 = s_start.max(c0);
                    let ov1 = s_end.min(c1);
                    if ov0 < ov1 {
                        let span_rows = ov1 - ov0;
                        let src_row0 = ov0 - s_start;
                        let span_bytes = span_rows * e * 4;
                        let src_f32 = &emb.rows_f32[src_row0 * e..(src_row0 + span_rows) * e];
                        unsafe {
                            let dst_ptr = self.scratch.host_logits.as_mut_ptr().add(stage_byte_off);
                            std::ptr::copy_nonoverlapping(
                                src_f32.as_ptr() as *const u8,
                                dst_ptr,
                                span_bytes,
                            );
                            self.rt.copy_htod_raw_async(
                                self.scratch.d_x + ((ov0 - c0) * e * 4) as u64,
                                dst_ptr as *const u8,
                                span_bytes,
                                st,
                            )?;
                        }
                        stage_byte_off += span_bytes;
                    }
                }
            }

            self.gl_kernels.launch_embed_lookup(
                st,
                self.embed_dev_ptr,
                self.embed_scale,
                self.scratch.d_tokens,
                if any_vision {
                    self.scratch.d_skip_mask
                } else {
                    0
                },
                self.scratch.d_x,
                rows as u32,
                self.cfg.vocab_rows as u32,
                e as u32,
                rms_eps,
            )?;

            self.gl_kernels.launch_rms_norm(
                st,
                self.scratch.d_x,
                self.layers[0].attn_norm,
                self.scratch.d_act,
                rows as u32,
                e as u32,
                rms_eps,
                false,
            )?;

            let tap_ids: Vec<usize> = self
                .dflash
                .as_ref()
                .map(|d| d.cfg.target_layer_ids.clone())
                .unwrap_or_default();

            #[allow(clippy::needless_range_loop)]
            for l in 0..self.layers.len() {
                let lw = self.layers[l];
                self.kernels.nvfp4_prefill_gemm(
                    st,
                    NvFp4PrefillGemmParams {
                        x: self.scratch.d_act,
                        x_dtype: DType::F32,
                        ld_x: e as u32,
                        w: lw.qgkv.w_ptr,
                        w_scale_ptr: 0,
                        w_scale: lw.qgkv.scale,
                        residual: 0,
                        residual_dtype: DType::F32,
                        add_residual: false,
                        y: self.scratch.d_qgkv,
                        y_dtype: DType::F32,
                        ld_y: qg as u64,
                        scratch: self.scratch.d_gemm_scratch,
                        scratch_bytes: self.scratch.gemm_scratch_bytes,
                        m: rows as u32,
                        n: qg as u32,
                        k: e as u32,
                        single_term_fast: false,
                        enable_pdl: true,
                    },
                )?;
                self.gl_kernels.launch_qk_prep(
                    st,
                    self.scratch.d_qgkv,
                    self.scratch.d_positions,
                    self.scratch.d_q,
                    self.scratch.d_k,
                    self.scratch.d_v,
                    rows as u32,
                    self.cfg.num_q_heads as u32,
                    self.cfg.num_kv_heads as u32,
                    qg as u32,
                    self.cfg.layer_rotary_dim(l) as u32,
                    rms_eps,
                    self.cfg.layer_rope_theta(l),
                )?;

                let gate_ptr = self.scratch.d_qgkv + (qd * 4) as u64;
                let end_pos = (pos0 + rows) as u32;

                if lw.is_swa {
                    let sidx = lw.swa_kv_idx.unwrap();
                    let k_cache = self.seqs[slot].swa_k[sidx];
                    let v_cache = self.seqs[slot].swa_v[sidx];
                    self.kernels.hybrid_kv_append(
                        st,
                        HybridKvAppendParams {
                            k_in: self.scratch.d_k,
                            v_in: self.scratch.d_v,
                            in_dtype: DType::F32,
                            k_cache,
                            v_cache,
                            positions: self.scratch.d_positions,
                            num_tokens: rows as u32,
                            num_kv_heads: self.cfg.num_kv_heads as u32,
                            head_dim: self.cfg.head_dim as u32,
                            k_in_stride: kd as u32,
                            v_in_stride: kd as u32,
                            k_cell_stride: self.swa_cell_bytes as u64,
                            v_cell_stride: self.swa_cell_bytes as u64,
                            start_pos: pos0 as u32,
                            kv_base_pos: 0,
                            ring_cells: self.swa_ring_cells,
                            kv_format: HybridKvFormat::Fp16,
                            enable_pdl: true,
                        },
                    )?;

                    let win = self.cfg.sliding_window as u32;
                    let key_lo = (pos0 as u32 + 1).saturating_sub(win);
                    self.kernels.hybrid_prompt_attn(
                        st,
                        HybridPromptAttnParams {
                            q: self.scratch.d_q,
                            q_dtype: DType::F32,
                            k_cache,
                            v_cache,
                            positions: self.scratch.d_positions,
                            acc_o: 0,
                            acc_ml: 0,
                            gate: gate_ptr,
                            gate_dtype: DType::F32,
                            out: self.scratch.d_attn_out,
                            out_dtype: DType::F32,
                            num_queries: rows as u32,
                            num_q_heads: self.cfg.num_q_heads as u32,
                            num_kv_heads: self.cfg.num_kv_heads as u32,
                            head_dim: self.cfg.head_dim as u32,
                            q_stride: qd as u32,
                            gate_stride: qg as u32,
                            k_cell_stride: self.swa_cell_bytes as u64,
                            v_cell_stride: self.swa_cell_bytes as u64,
                            pos0: pos0 as u32,
                            kv_base_pos: 0,
                            ring_cells: self.swa_ring_cells,
                            window: win,
                            key_lo,
                            key_hi: end_pos,
                            scale: attn_scale,
                            kv_format: HybridKvFormat::Fp16,
                            pass_flags: HYBRID_ATTN_PASS_SINGLE,
                            causal: true,
                            enable_pdl: true,
                        },
                    )?;
                } else {
                    let gidx = lw.global_kv_idx.unwrap();
                    let k_cache = self.seqs[slot].global_near_k[gidx];
                    let v_cache = self.seqs[slot].global_near_v[gidx];
                    let near_base = self.seqs[slot].global_near_base_pos as u32;
                    self.kernels.hybrid_kv_append(
                        st,
                        HybridKvAppendParams {
                            k_in: self.scratch.d_k,
                            v_in: self.scratch.d_v,
                            in_dtype: DType::F32,
                            k_cache,
                            v_cache,
                            positions: self.scratch.d_positions,
                            num_tokens: rows as u32,
                            num_kv_heads: self.cfg.num_kv_heads as u32,
                            head_dim: self.cfg.head_dim as u32,
                            k_in_stride: kd as u32,
                            v_in_stride: kd as u32,
                            k_cell_stride: self.global_cell_bytes as u64,
                            v_cell_stride: self.global_cell_bytes as u64,
                            start_pos: pos0 as u32,
                            kv_base_pos: near_base,
                            ring_cells: 0,
                            kv_format: self.global_kv_format,
                            enable_pdl: true,
                        },
                    )?;

                    if self.seqs[slot].far_chunks.is_empty() {
                        self.kernels.hybrid_prompt_attn(
                            st,
                            HybridPromptAttnParams {
                                q: self.scratch.d_q,
                                q_dtype: DType::F32,
                                k_cache,
                                v_cache,
                                positions: self.scratch.d_positions,
                                acc_o: 0,
                                acc_ml: 0,
                                gate: gate_ptr,
                                gate_dtype: DType::F32,
                                out: self.scratch.d_attn_out,
                                out_dtype: DType::F32,
                                num_queries: rows as u32,
                                num_q_heads: self.cfg.num_q_heads as u32,
                                num_kv_heads: self.cfg.num_kv_heads as u32,
                                head_dim: self.cfg.head_dim as u32,
                                q_stride: qd as u32,
                                gate_stride: qg as u32,
                                k_cell_stride: self.global_cell_bytes as u64,
                                v_cell_stride: self.global_cell_bytes as u64,
                                pos0: pos0 as u32,
                                kv_base_pos: near_base,
                                ring_cells: 0,
                                window: 0,
                                key_lo: near_base,
                                key_hi: end_pos,
                                scale: attn_scale,
                                kv_format: self.global_kv_format,
                                pass_flags: HYBRID_ATTN_PASS_SINGLE,
                                causal: true,
                                enable_pdl: true,
                            },
                        )?;
                    } else {
                        let n_far = self.seqs[slot].far_chunks.len();
                        for ci in 0..n_far {
                            let span = self.seqs[slot].far_chunks[ci]
                                .layer_span(gidx, self.global_cell_bytes);
                            let nbytes = (span.num_cells as usize) * span.cell_bytes;
                            self.rt.copy_htod_async_raw(
                                self.scratch.stage_k[0],
                                span.k_host as *const c_void,
                                nbytes,
                                st,
                            )?;
                            self.rt.copy_htod_async_raw(
                                self.scratch.stage_v[0],
                                span.v_host as *const c_void,
                                nbytes,
                                st,
                            )?;
                            let flags = if ci == 0 { HYBRID_ATTN_PASS_INIT } else { 0 };
                            self.kernels.hybrid_prompt_attn(
                                st,
                                HybridPromptAttnParams {
                                    q: self.scratch.d_q,
                                    q_dtype: DType::F32,
                                    k_cache: self.scratch.stage_k[0],
                                    v_cache: self.scratch.stage_v[0],
                                    positions: self.scratch.d_positions,
                                    acc_o: self.scratch.d_acc_o,
                                    acc_ml: self.scratch.d_acc_ml,
                                    gate: gate_ptr,
                                    gate_dtype: DType::F32,
                                    out: self.scratch.d_attn_out,
                                    out_dtype: DType::F32,
                                    num_queries: rows as u32,
                                    num_q_heads: self.cfg.num_q_heads as u32,
                                    num_kv_heads: self.cfg.num_kv_heads as u32,
                                    head_dim: self.cfg.head_dim as u32,
                                    q_stride: qd as u32,
                                    gate_stride: qg as u32,
                                    k_cell_stride: self.global_cell_bytes as u64,
                                    v_cell_stride: self.global_cell_bytes as u64,
                                    pos0: pos0 as u32,
                                    kv_base_pos: span.kv_base_pos,
                                    ring_cells: 0,
                                    window: 0,
                                    key_lo: span.kv_base_pos,
                                    key_hi: span.kv_base_pos + span.num_cells,
                                    scale: attn_scale,
                                    kv_format: self.global_kv_format,
                                    pass_flags: flags,
                                    causal: true,
                                    enable_pdl: false,
                                },
                            )?;
                        }
                        self.kernels.hybrid_prompt_attn(
                            st,
                            HybridPromptAttnParams {
                                q: self.scratch.d_q,
                                q_dtype: DType::F32,
                                k_cache,
                                v_cache,
                                positions: self.scratch.d_positions,
                                acc_o: self.scratch.d_acc_o,
                                acc_ml: self.scratch.d_acc_ml,
                                gate: gate_ptr,
                                gate_dtype: DType::F32,
                                out: self.scratch.d_attn_out,
                                out_dtype: DType::F32,
                                num_queries: rows as u32,
                                num_q_heads: self.cfg.num_q_heads as u32,
                                num_kv_heads: self.cfg.num_kv_heads as u32,
                                head_dim: self.cfg.head_dim as u32,
                                q_stride: qd as u32,
                                gate_stride: qg as u32,
                                k_cell_stride: self.global_cell_bytes as u64,
                                v_cell_stride: self.global_cell_bytes as u64,
                                pos0: pos0 as u32,
                                kv_base_pos: near_base,
                                ring_cells: 0,
                                window: 0,
                                key_lo: near_base,
                                key_hi: end_pos,
                                scale: attn_scale,
                                kv_format: self.global_kv_format,
                                pass_flags: HYBRID_ATTN_PASS_FINALIZE,
                                causal: true,
                                enable_pdl: false,
                            },
                        )?;
                    }
                }

                self.kernels.nvfp4_prefill_gemm(
                    st,
                    NvFp4PrefillGemmParams {
                        x: self.scratch.d_attn_out,
                        x_dtype: DType::F32,
                        ld_x: qd as u32,
                        w: lw.attn_output.w_ptr,
                        w_scale_ptr: 0,
                        w_scale: lw.attn_output.scale,
                        residual: 0,
                        residual_dtype: DType::F32,
                        add_residual: false,
                        y: self.scratch.d_tmp,
                        y_dtype: DType::F32,
                        ld_y: e as u64,
                        scratch: self.scratch.d_gemm_scratch,
                        scratch_bytes: self.scratch.gemm_scratch_bytes,
                        m: rows as u32,
                        n: e as u32,
                        k: qd as u32,
                        single_term_fast: false,
                        enable_pdl: true,
                    },
                )?;
                if self.abl4_active {
                    self.kernels.abl4_full_rxr_rows(
                        st,
                        Abl4FullRxrRowsParams {
                            y: self.scratch.d_tmp,
                            abl_slot: self.abl4_slot,
                            layer_index: l as u32,
                            site: 0,
                            rows: rows as u32,
                            hidden_size: e as u32,
                            scale_override: 1.0,
                            enable_pdl: true,
                        },
                    )?;
                }

                self.gl_kernels.launch_post_norm_add_next(
                    st,
                    self.scratch.d_x,
                    self.scratch.d_tmp,
                    lw.post_attn_norm,
                    lw.ffn_norm,
                    self.scratch.d_act,
                    rows as u32,
                    e as u32,
                    post_eps,
                    rms_eps,
                    false,
                )?;

                self.kernels.nvfp4_prefill_gemm(
                    st,
                    NvFp4PrefillGemmParams {
                        x: self.scratch.d_act,
                        x_dtype: DType::F32,
                        ld_x: e as u32,
                        w: lw.ffn_gate.w_ptr,
                        w_scale_ptr: 0,
                        w_scale: lw.ffn_gate.scale,
                        residual: 0,
                        residual_dtype: DType::F32,
                        add_residual: false,
                        y: self.scratch.d_ffn_gate,
                        y_dtype: DType::F32,
                        ld_y: f as u64,
                        scratch: self.scratch.d_gemm_scratch,
                        scratch_bytes: self.scratch.gemm_scratch_bytes,
                        m: rows as u32,
                        n: f as u32,
                        k: e as u32,
                        single_term_fast: false,
                        enable_pdl: true,
                    },
                )?;
                self.kernels.nvfp4_prefill_gemm(
                    st,
                    NvFp4PrefillGemmParams {
                        x: self.scratch.d_act,
                        x_dtype: DType::F32,
                        ld_x: e as u32,
                        w: lw.ffn_up.w_ptr,
                        w_scale_ptr: 0,
                        w_scale: lw.ffn_up.scale,
                        residual: 0,
                        residual_dtype: DType::F32,
                        add_residual: false,
                        y: self.scratch.d_ffn_up,
                        y_dtype: DType::F32,
                        ld_y: f as u64,
                        scratch: self.scratch.d_gemm_scratch,
                        scratch_bytes: self.scratch.gemm_scratch_bytes,
                        m: rows as u32,
                        n: f as u32,
                        k: e as u32,
                        single_term_fast: false,
                        enable_pdl: true,
                    },
                )?;
                self.gl_kernels.launch_swiglu_f32(
                    st,
                    self.scratch.d_ffn_gate,
                    self.scratch.d_ffn_up,
                    self.scratch.d_ffn_act,
                    (rows * f) as u64,
                )?;
                self.kernels.nvfp4_prefill_gemm(
                    st,
                    NvFp4PrefillGemmParams {
                        x: self.scratch.d_ffn_act,
                        x_dtype: DType::F32,
                        ld_x: f as u32,
                        w: lw.ffn_down.w_ptr,
                        w_scale_ptr: 0,
                        w_scale: lw.ffn_down.scale,
                        residual: 0,
                        residual_dtype: DType::F32,
                        add_residual: false,
                        y: self.scratch.d_mlp,
                        y_dtype: DType::F32,
                        ld_y: e as u64,
                        scratch: self.scratch.d_gemm_scratch,
                        scratch_bytes: self.scratch.gemm_scratch_bytes,
                        m: rows as u32,
                        n: e as u32,
                        k: f as u32,
                        single_term_fast: false,
                        enable_pdl: true,
                    },
                )?;
                if self.abl4_active {
                    self.kernels.abl4_full_rxr_rows(
                        st,
                        Abl4FullRxrRowsParams {
                            y: self.scratch.d_mlp,
                            abl_slot: self.abl4_slot,
                            layer_index: l as u32,
                            site: 1,
                            rows: rows as u32,
                            hidden_size: e as u32,
                            scale_override: 1.0,
                            enable_pdl: true,
                        },
                    )?;
                }

                let (next_w, next_out) = if l + 1 < self.layers.len() {
                    (self.layers[l + 1].attn_norm, self.scratch.d_act)
                } else {
                    (0, 0)
                };
                self.gl_kernels.launch_post_norm_add_next(
                    st,
                    self.scratch.d_x,
                    self.scratch.d_mlp,
                    lw.post_ffw_norm,
                    next_w,
                    next_out,
                    rows as u32,
                    e as u32,
                    post_eps,
                    rms_eps,
                    false,
                )?;

                if let Some(ref df) = self.dflash {
                    for (j, &tap_l) in tap_ids.iter().enumerate() {
                        if tap_l == l {
                            let dst = if j == 0 {
                                self.scratch.d_dacc
                            } else {
                                self.scratch.d_dtmp
                            };
                            self.kernels.nvfp4_prefill_gemm(
                                st,
                                NvFp4PrefillGemmParams {
                                    x: self.scratch.d_x,
                                    x_dtype: DType::F32,
                                    ld_x: e as u32,
                                    w: df.fc[j].w_ptr,
                                    w_scale_ptr: 0,
                                    w_scale: df.fc[j].scale,
                                    residual: 0,
                                    residual_dtype: DType::F32,
                                    add_residual: false,
                                    y: dst,
                                    y_dtype: DType::F32,
                                    ld_y: e as u64,
                                    scratch: self.scratch.d_gemm_scratch,
                                    scratch_bytes: self.scratch.gemm_scratch_bytes,
                                    m: rows as u32,
                                    n: e as u32,
                                    k: e as u32,
                                    single_term_fast: false,
                                    enable_pdl: true,
                                },
                            )?;
                            if j > 0 {
                                self.gl_kernels.launch_add_f32(
                                    st,
                                    self.scratch.d_dacc,
                                    self.scratch.d_dtmp,
                                    (rows * e) as u64,
                                )?;
                            }
                        }
                    }
                }

                if tap.is_enabled() {
                    let mut h_buf = vec![0.0f32; rows * e];
                    self.rt.copy_dtoh_async_raw(
                        h_buf.as_mut_ptr() as *mut c_void,
                        self.scratch.d_x,
                        h_buf.len() * 4,
                        st,
                    )?;
                    self.rt.blocking_sync_compute()?;
                    captured_layers[l].extend_from_slice(&h_buf);
                }
            }

            if self.dflash.is_some() {
                self.commit_dflash_context_rows(
                    slot,
                    self.scratch.d_dacc,
                    self.scratch.d_positions,
                    pos0,
                    rows,
                )?;
            }
            self.rt.blocking_sync_compute()?;
            self.seqs[slot].seq_len = pos0 + rows;
            self.seqs[slot].swa_max_written = self.seqs[slot].swa_max_written.max(pos0 + rows);
            c0 += rows;
        }
        if self.seqs[slot].token_history.len() == start_seq_len {
            self.seqs[slot].token_history.extend_from_slice(tokens);
        }

        let last_x = self.scratch.d_x + ((last_chunk_rows - 1) * e * 4) as u64;
        self.gl_kernels.launch_rms_norm(
            st,
            last_x,
            self.output_norm,
            self.scratch.d_act,
            1,
            e as u32,
            rms_eps,
            true,
        )?;
        self.gl_kernels.nvfp4_decode_gemv(
            self.kernels,
            st,
            NvFp4DecodeGemvParams {
                x: self.scratch.d_act,
                x_dtype: DType::Bf16,
                w: self.output.w_ptr,
                w_scale_ptr: 0,
                w_scale: self.output.scale,
                y: self.scratch.d_hraw,
                y_dtype: DType::F32,
                scratch: self.scratch.d_gemm_scratch,
                scratch_bytes: self.scratch.gemm_scratch_bytes,
                m: 1,
                n: self.cfg.vocab_rows as u32,
                k: e as u32,
                epilogue: NvFp4Epilogue::Plain,
                enable_pdl: true,
            },
        )?;

        let num_banned = banned_tokens.len().min(16);
        if num_banned > 0 {
            {
                let io = self.scratch.io_page_mut();
                for (bi, &bt) in banned_tokens.iter().take(num_banned).enumerate() {
                    io.banned[bi] = bt;
                }
            }
            unsafe {
                let io_ptr: *const GlimmerHostIoPage = self.scratch.io_page();
                self.rt.copy_htod_async_raw(
                    self.scratch.d_banned,
                    (&(*io_ptr).banned[0]) as *const u32 as *const c_void,
                    num_banned * 4,
                    st,
                )?;
            }
        }

        self.gl_kernels.launch_greedy_rows(
            st,
            self.scratch.d_hraw,
            self.scratch.d_banned,
            num_banned as u32,
            self.scratch.d_greedy_part_max,
            self.scratch.d_greedy_part_sum,
            self.scratch.d_greedy_part_id,
            self.scratch.d_greedy_ids,
            self.scratch.d_greedy_pmax,
            1,
            self.cfg.vocab_size as u32,
            self.cfg.vocab_rows as u32,
            self.cfg.logit_multiplier,
            self.cfg.final_logit_softcapping,
        )?;
        unsafe {
            let io_mut: *mut GlimmerHostIoPage = self.scratch.io_page_mut();
            self.rt.copy_dtoh_async_raw(
                (&mut (*io_mut).greedy_ids[0]) as *mut u32 as *mut c_void,
                self.scratch.d_greedy_ids,
                4,
                st,
            )?;
            self.rt.copy_dtoh_async_raw(
                (&mut (*io_mut).greedy_pmax[0]) as *mut f32 as *mut c_void,
                self.scratch.d_greedy_pmax,
                4,
                st,
            )?;
        }

        let need_logits = want_logits || tap.is_enabled();
        let vs = self.cfg.vocab_size;
        if need_logits {
            self.gl_kernels.launch_softcap_rows(
                st,
                self.scratch.d_hraw,
                self.scratch.d_logits,
                1,
                vs as u32,
                self.cfg.vocab_rows as u32,
                self.cfg.logit_multiplier,
                self.cfg.final_logit_softcapping,
            )?;
            self.rt.copy_dtoh_async_raw(
                self.scratch.host_logits.as_mut_ptr() as *mut c_void,
                self.scratch.d_logits,
                vs * 4,
                st,
            )?;
        }

        self.rt.blocking_sync_compute()?;
        let host_logits = if need_logits {
            let slice = unsafe {
                std::slice::from_raw_parts(self.scratch.host_logits.as_ptr() as *const f32, vs)
            };
            Some(slice.to_vec())
        } else {
            None
        };
        let (greedy_token, greedy_pmax) = {
            let io = self.scratch.io_page();
            (io.greedy_ids[0], io.greedy_pmax[0])
        };

        let trace = if tap.is_enabled() {
            let layers_out = captured_layers
                .into_iter()
                .enumerate()
                .filter(|(_, h)| !h.is_empty())
                .map(|(idx, hidden_state)| CapturedLayerOutput {
                    layer_idx: idx as u32,
                    hidden_state,
                    router_logits: None,
                    topk_ids: None,
                })
                .collect();
            Some(CapturedTrace {
                model_id: self.cfg.model_id.clone(),
                prompt_tokens: tokens.to_vec(),
                hidden_size: e as u32,
                vocab_size: self.cfg.vocab_size as u32,
                layers: layers_out,
                final_logits: host_logits.clone().unwrap_or_default(),
            })
        } else {
            None
        };

        self.profile.prefill_ns = self
            .profile
            .prefill_ns
            .saturating_add(t0.elapsed().as_nanos() as u64);

        Ok(PrefillOutput {
            greedy_token,
            greedy_pmax,
            logits: if want_logits { host_logits } else { None },
            trace,
        })
    }
}
