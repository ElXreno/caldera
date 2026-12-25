use crate::ModelError;
use crate::common::check_cu;
use crate::muse_glimmer::loader::{
    GlimmerHostIoPage, MuseGlimmerModel, PendingDraftTree, PendingTreeCommit, TargetDecodeGraphKey,
    VerifiedLookahead,
};
use crate::muse_glimmer::tree_kernels::GlimmerTreeAttnParams;
use crate::muse_glimmer::{GLIMMER_MAX_BATCH, GLIMMER_MAX_VERIFY_ROWS};
use caldera_cuda::{
    CU_STREAM_CAPTURE_MODE_RELAXED, CapturedGraph, CuStream, CudaError, HYBRID_ATTN_PASS_SINGLE,
    HybridKvFormat, NvFp4DecodeGemvParams, NvFp4Epilogue,
};
use caldera_hal::DType;
use std::ffi::c_void;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct DecodeSegmentResult {
    pub greedy_tokens: Vec<u32>,
    pub greedy_pmax: Vec<f32>,
    pub full_logits: Option<Vec<f32>>,
}

#[inline]
fn bucket_key_hi(pos_end: usize, cap: usize) -> u32 {
    let eff_cap = cap.max(64);
    let floor_b = 512usize.min(eff_cap);
    let min_b = pos_end.max(floor_b).next_power_of_two();
    min_b.min(eff_cap) as u32
}

#[derive(Clone, Copy)]
struct SegPassDesc {
    slot: usize,
    seg_rows: usize,
    bucket_hi: u32,
    is_tree: bool,
    seg_idx: usize,
}

enum SegPlan {
    Linear {
        slot: usize,
        rows: usize,
    },
    PureLookahead {
        slot: usize,
        prefix_tokens: Vec<u32>,
        picks: Vec<(u32, f32)>,
        banned_snap: Vec<u32>,
    },
    Tree {
        slot: usize,
        prefix_tokens: Vec<u32>,
        prefix_picks: Vec<(u32, f32)>,
        tree: Box<PendingDraftTree>,
        n_ver: usize,
        rem_toks: Vec<u32>,
        banned_snap: Vec<u32>,
    },
}

impl<'a> MuseGlimmerModel<'a> {
    fn record_target_decode_pass(
        &self,
        stream: CuStream,
        segs: &[SegPassDesc],
        total_rows: usize,
        num_banned0: u32,
        num_banned1: u32,
        use_far_kv: bool,
    ) -> Result<(), CudaError> {
        let e = self.cfg.hidden_size;
        let f = self.cfg.feed_forward_length;
        let qd = self.cfg.q_dim();
        let kd = self.cfg.kv_dim();
        let qg = self.cfg.qgkv_rows();
        let rms_eps = self.cfg.rms_eps as f32;
        let post_eps = self.cfg.post_rms_eps as f32;
        let attn_scale = self.cfg.attn_scale();

        self.gl_kernels.launch_embed_lookup(
            stream,
            self.embed_dev_ptr,
            self.embed_scale,
            self.scratch.d_tokens,
            0,
            self.scratch.d_x,
            total_rows as u32,
            self.cfg.vocab_rows as u32,
            e as u32,
            rms_eps,
        )?;

        self.gl_kernels.launch_rms_norm(
            stream,
            self.scratch.d_x,
            self.layers[0].attn_norm,
            self.scratch.d_act,
            total_rows as u32,
            e as u32,
            rms_eps,
            true,
        )?;

        let tap_ids: &[usize] = self
            .dflash
            .as_ref()
            .map(|d| d.cfg.target_layer_ids.as_slice())
            .unwrap_or(&[]);

        for (l, lw) in self.layers.iter().enumerate() {
            self.gl_kernels.nvfp4_decode_gemv(
                self.kernels,
                stream,
                NvFp4DecodeGemvParams {
                    x: self.scratch.d_act,
                    x_dtype: DType::Bf16,
                    w: lw.qgkv.w_ptr,
                    w_scale_ptr: 0,
                    w_scale: lw.qgkv.scale,
                    y: self.scratch.d_qgkv,
                    y_dtype: DType::F32,
                    scratch: self.scratch.d_gemm_scratch,
                    scratch_bytes: self.scratch.gemm_scratch_bytes,
                    m: total_rows as u32,
                    n: qg as u32,
                    k: e as u32,
                    epilogue: NvFp4Epilogue::Plain,
                    enable_pdl: true,
                },
            )?;

            self.gl_kernels.launch_qk_prep(
                stream,
                self.scratch.d_qgkv,
                self.scratch.d_positions,
                self.scratch.d_q,
                self.scratch.d_k,
                self.scratch.d_v,
                total_rows as u32,
                self.cfg.num_q_heads as u32,
                self.cfg.num_kv_heads as u32,
                qg as u32,
                self.cfg.layer_rotary_dim(l) as u32,
                rms_eps,
                self.cfg.layer_rope_theta(l),
            )?;

            let mut row_off = 0usize;
            for seg in segs {
                let slot = seg.slot;
                let seg_rows = seg.seg_rows;
                let seg_bucket_hi = seg.bucket_hi;
                let pos_ptr = self.scratch.d_positions + (row_off * 4) as u64;
                let q_ptr = self.scratch.d_q + (row_off * qd * 4) as u64;
                let k_ptr = self.scratch.d_k + (row_off * kd * 4) as u64;
                let v_ptr = self.scratch.d_v + (row_off * kd * 4) as u64;
                let gate_ptr = self.scratch.d_qgkv + ((row_off * qg + qd) * 4) as u64;
                let out_ptr = self.scratch.d_attn_out + (row_off * qd * 2) as u64;
                let (tree_anc_ptr, tree_w0_ptr) = if seg.is_tree {
                    (
                        self.scratch.d_tree_anc
                            + (seg.seg_idx * GLIMMER_MAX_VERIFY_ROWS * 16) as u64,
                        self.scratch.d_tree_w0 + (seg.seg_idx * 4) as u64,
                    )
                } else {
                    (0, 0)
                };

                if lw.is_swa {
                    let sidx = lw.swa_kv_idx.unwrap();
                    let k_cache = self.seqs[slot].swa_k[sidx];
                    let v_cache = self.seqs[slot].swa_v[sidx];
                    self.gl_kernels.tree.launch_tree_kv_append(
                        self.rt,
                        stream,
                        k_ptr,
                        v_ptr,
                        k_cache,
                        v_cache,
                        pos_ptr,
                        tree_w0_ptr,
                        seg.is_tree,
                        seg_rows as u32,
                        self.cfg.num_kv_heads as u32,
                        self.cfg.head_dim as u32,
                        kd as u32,
                        kd as u32,
                        self.swa_cell_bytes as u64,
                        self.swa_cell_bytes as u64,
                        0,
                        self.swa_ring_cells,
                        HybridKvFormat::Fp16,
                        true,
                    )?;
                    self.gl_kernels.tree.launch_tree_decode_attn(
                        self.rt,
                        stream,
                        GlimmerTreeAttnParams {
                            q: q_ptr,
                            k_cache,
                            v_cache,
                            positions: pos_ptr,
                            tree_anc: tree_anc_ptr,
                            tree_w0_dev: tree_w0_ptr,
                            acc_o: 0,
                            acc_ml: 0,
                            gate: gate_ptr,
                            out: out_ptr,
                            out_dtype: DType::Bf16,
                            scratch: self.scratch.d_attn_scratch,
                            scratch_bytes: self.scratch.attn_scratch_bytes,
                            num_queries: seg_rows as u32,
                            num_q_heads: self.cfg.num_q_heads as u32,
                            num_kv_heads: self.cfg.num_kv_heads as u32,
                            head_dim: self.cfg.head_dim as u32,
                            q_stride: qd as u32,
                            gate_stride: qg as u32,
                            k_cell_stride: self.swa_cell_bytes as u64,
                            v_cell_stride: self.swa_cell_bytes as u64,
                            kv_base_pos: 0,
                            ring_cells: self.swa_ring_cells,
                            window: self.cfg.sliding_window as u32,
                            key_lo: 0,
                            key_hi: seg_bucket_hi,
                            scale: attn_scale,
                            kv_format: HybridKvFormat::Fp16,
                            pass_flags: HYBRID_ATTN_PASS_SINGLE,
                            enable_pdl: true,
                        },
                    )?;
                } else {
                    let gidx = lw.global_kv_idx.unwrap();
                    let k_cache = self.seqs[slot].global_near_k[gidx];
                    let v_cache = self.seqs[slot].global_near_v[gidx];
                    let near_base = self.seqs[slot].global_near_base_pos as u32;
                    self.gl_kernels.tree.launch_tree_kv_append(
                        self.rt,
                        stream,
                        k_ptr,
                        v_ptr,
                        k_cache,
                        v_cache,
                        pos_ptr,
                        tree_w0_ptr,
                        seg.is_tree,
                        seg_rows as u32,
                        self.cfg.num_kv_heads as u32,
                        self.cfg.head_dim as u32,
                        kd as u32,
                        kd as u32,
                        self.global_cell_bytes as u64,
                        self.global_cell_bytes as u64,
                        near_base,
                        0,
                        self.global_kv_format,
                        true,
                    )?;

                    if use_far_kv && !self.seqs[slot].far_chunks.is_empty() {
                        let spans: Vec<_> = self.seqs[slot]
                            .far_chunks
                            .iter()
                            .map(|c| c.layer_span(gidx, self.global_cell_bytes))
                            .collect();
                        let base_params = GlimmerTreeAttnParams {
                            q: q_ptr,
                            k_cache,
                            v_cache,
                            positions: pos_ptr,
                            tree_anc: tree_anc_ptr,
                            tree_w0_dev: tree_w0_ptr,
                            acc_o: self.scratch.d_acc_o,
                            acc_ml: self.scratch.d_acc_ml,
                            gate: gate_ptr,
                            out: out_ptr,
                            out_dtype: DType::Bf16,
                            scratch: self.scratch.d_attn_scratch,
                            scratch_bytes: self.scratch.attn_scratch_bytes,
                            num_queries: seg_rows as u32,
                            num_q_heads: self.cfg.num_q_heads as u32,
                            num_kv_heads: self.cfg.num_kv_heads as u32,
                            head_dim: self.cfg.head_dim as u32,
                            q_stride: qd as u32,
                            gate_stride: qg as u32,
                            k_cell_stride: self.global_cell_bytes as u64,
                            v_cell_stride: self.global_cell_bytes as u64,
                            kv_base_pos: near_base,
                            ring_cells: 0,
                            window: 0,
                            key_lo: near_base,
                            key_hi: seg_bucket_hi,
                            scale: attn_scale,
                            kv_format: self.global_kv_format,
                            pass_flags: HYBRID_ATTN_PASS_SINGLE,
                            enable_pdl: false,
                        };
                        self.gl_kernels.tree.launch_farkv_staged_tree_decode_attn(
                            self.rt,
                            base_params,
                            self.scratch.stage_k,
                            self.scratch.stage_v,
                            self.scratch.stage_cap_bytes,
                            &spans,
                            self.gl_kernels.farkv_copy_done,
                            self.gl_kernels.farkv_stage_free,
                        )?;
                    } else {
                        self.gl_kernels.tree.launch_tree_decode_attn(
                            self.rt,
                            stream,
                            GlimmerTreeAttnParams {
                                q: q_ptr,
                                k_cache,
                                v_cache,
                                positions: pos_ptr,
                                tree_anc: tree_anc_ptr,
                                tree_w0_dev: tree_w0_ptr,
                                acc_o: 0,
                                acc_ml: 0,
                                gate: gate_ptr,
                                out: out_ptr,
                                out_dtype: DType::Bf16,
                                scratch: self.scratch.d_attn_scratch,
                                scratch_bytes: self.scratch.attn_scratch_bytes,
                                num_queries: seg_rows as u32,
                                num_q_heads: self.cfg.num_q_heads as u32,
                                num_kv_heads: self.cfg.num_kv_heads as u32,
                                head_dim: self.cfg.head_dim as u32,
                                q_stride: qd as u32,
                                gate_stride: qg as u32,
                                k_cell_stride: self.global_cell_bytes as u64,
                                v_cell_stride: self.global_cell_bytes as u64,
                                kv_base_pos: near_base,
                                ring_cells: 0,
                                window: 0,
                                key_lo: near_base,
                                key_hi: seg_bucket_hi,
                                scale: attn_scale,
                                kv_format: self.global_kv_format,
                                pass_flags: HYBRID_ATTN_PASS_SINGLE,
                                enable_pdl: true,
                            },
                        )?;
                    }
                }
                row_off += seg_rows;
            }

            let fuse_abl4_norm = self.abl4_active && e <= 8192;
            let active_abl_slot = if self.abl4_active { self.abl4_slot } else { 0 };
            let o_epi = if self.abl4_active && !fuse_abl4_norm {
                NvFp4Epilogue::Abl4 {
                    abl_slot: self.abl4_slot,
                    layer_index: l as u32,
                    site: 0,
                    scale_override: 1.0,
                    residual: 0,
                    residual_dtype: DType::F32,
                }
            } else {
                NvFp4Epilogue::Plain
            };
            self.gl_kernels.nvfp4_decode_gemv(
                self.kernels,
                stream,
                NvFp4DecodeGemvParams {
                    x: self.scratch.d_attn_out,
                    x_dtype: DType::Bf16,
                    w: lw.attn_output.w_ptr,
                    w_scale_ptr: 0,
                    w_scale: lw.attn_output.scale,
                    y: self.scratch.d_tmp,
                    y_dtype: DType::F32,
                    scratch: self.scratch.d_gemm_scratch,
                    scratch_bytes: self.scratch.gemm_scratch_bytes,
                    m: total_rows as u32,
                    n: e as u32,
                    k: qd as u32,
                    epilogue: o_epi,
                    enable_pdl: true,
                },
            )?;

            if fuse_abl4_norm {
                self.gl_kernels.tree.launch_abl4_post_norm_add_next(
                    self.rt,
                    stream,
                    self.scratch.d_x,
                    self.scratch.d_tmp,
                    active_abl_slot,
                    lw.post_attn_norm,
                    lw.ffn_norm,
                    self.scratch.d_act,
                    0,
                    l as u32,
                    0,
                    total_rows as u32,
                    e as u32,
                    post_eps,
                    rms_eps,
                    true,
                    true,
                )?;
            } else {
                self.gl_kernels.launch_post_norm_add_next(
                    stream,
                    self.scratch.d_x,
                    self.scratch.d_tmp,
                    lw.post_attn_norm,
                    lw.ffn_norm,
                    self.scratch.d_act,
                    total_rows as u32,
                    e as u32,
                    post_eps,
                    rms_eps,
                    true,
                )?;
            }

            self.gl_kernels.nvfp4_decode_gemv(
                self.kernels,
                stream,
                NvFp4DecodeGemvParams {
                    x: self.scratch.d_act,
                    x_dtype: DType::Bf16,
                    w: lw.ffn_gate.w_ptr,
                    w_scale_ptr: 0,
                    w_scale: lw.ffn_gate.scale,
                    y: self.scratch.d_ffn_act,
                    y_dtype: DType::Bf16,
                    scratch: self.scratch.d_gemm_scratch,
                    scratch_bytes: self.scratch.gemm_scratch_bytes,
                    m: total_rows as u32,
                    n: f as u32,
                    k: e as u32,
                    epilogue: NvFp4Epilogue::SwiGlu {
                        w_up: lw.ffn_up.w_ptr,
                        w_up_scale_ptr: 0,
                        w_up_scale: lw.ffn_up.scale,
                    },
                    enable_pdl: true,
                },
            )?;

            let mlp_epi = if self.abl4_active && !fuse_abl4_norm {
                NvFp4Epilogue::Abl4 {
                    abl_slot: self.abl4_slot,
                    layer_index: l as u32,
                    site: 1,
                    scale_override: 1.0,
                    residual: 0,
                    residual_dtype: DType::F32,
                }
            } else {
                NvFp4Epilogue::Plain
            };
            self.gl_kernels.nvfp4_decode_gemv(
                self.kernels,
                stream,
                NvFp4DecodeGemvParams {
                    x: self.scratch.d_ffn_act,
                    x_dtype: DType::Bf16,
                    w: lw.ffn_down.w_ptr,
                    w_scale_ptr: 0,
                    w_scale: lw.ffn_down.scale,
                    y: self.scratch.d_mlp,
                    y_dtype: DType::F32,
                    scratch: self.scratch.d_gemm_scratch,
                    scratch_bytes: self.scratch.gemm_scratch_bytes,
                    m: total_rows as u32,
                    n: e as u32,
                    k: f as u32,
                    epilogue: mlp_epi,
                    enable_pdl: true,
                },
            )?;

            let (next_w, next_out) = if l + 1 < self.layers.len() {
                (self.layers[l + 1].attn_norm, self.scratch.d_act)
            } else {
                (self.output_norm, self.scratch.d_act)
            };
            let is_tap_layer = self.dflash.is_some() && tap_ids.contains(&l);
            let tap_bf16_ptr = if fuse_abl4_norm && is_tap_layer {
                self.scratch.df_xn_bf16
            } else {
                0
            };
            if fuse_abl4_norm {
                self.gl_kernels.tree.launch_abl4_post_norm_add_next(
                    self.rt,
                    stream,
                    self.scratch.d_x,
                    self.scratch.d_mlp,
                    active_abl_slot,
                    lw.post_ffw_norm,
                    next_w,
                    next_out,
                    tap_bf16_ptr,
                    l as u32,
                    1,
                    total_rows as u32,
                    e as u32,
                    post_eps,
                    rms_eps,
                    true,
                    true,
                )?;
            } else {
                self.gl_kernels.launch_post_norm_add_next(
                    stream,
                    self.scratch.d_x,
                    self.scratch.d_mlp,
                    lw.post_ffw_norm,
                    next_w,
                    next_out,
                    total_rows as u32,
                    e as u32,
                    post_eps,
                    rms_eps,
                    true,
                )?;
            }

            if let Some(ref df) = self.dflash {
                for (j, &tap_l) in tap_ids.iter().enumerate() {
                    if tap_l == l {
                        let dst = if j == 0 {
                            self.scratch.d_dacc
                        } else {
                            self.scratch.d_dtmp
                        };
                        let (tap_x, tap_dt) = if tap_bf16_ptr != 0 {
                            (tap_bf16_ptr, DType::Bf16)
                        } else {
                            (self.scratch.d_x, DType::F32)
                        };
                        self.gl_kernels.nvfp4_decode_gemv(
                            self.kernels,
                            stream,
                            NvFp4DecodeGemvParams {
                                x: tap_x,
                                x_dtype: tap_dt,
                                w: df.fc[j].w_ptr,
                                w_scale_ptr: 0,
                                w_scale: df.fc[j].scale,
                                y: dst,
                                y_dtype: DType::F32,
                                scratch: self.scratch.d_gemm_scratch,
                                scratch_bytes: self.scratch.gemm_scratch_bytes,
                                m: total_rows as u32,
                                n: e as u32,
                                k: e as u32,
                                epilogue: NvFp4Epilogue::Plain,
                                enable_pdl: true,
                            },
                        )?;
                        if j > 0 {
                            self.gl_kernels.launch_add_f32(
                                stream,
                                self.scratch.d_dacc,
                                self.scratch.d_dtmp,
                                (total_rows * e) as u64,
                            )?;
                        }
                    }
                }
            }
        }

        self.gl_kernels.nvfp4_decode_gemv(
            self.kernels,
            stream,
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
                m: total_rows as u32,
                n: self.cfg.vocab_rows as u32,
                k: e as u32,
                epilogue: NvFp4Epilogue::Plain,
                enable_pdl: true,
            },
        )?;

        let seg0_rows = segs
            .first()
            .map(|s| s.seg_rows as u32)
            .unwrap_or(total_rows as u32);
        self.gl_kernels.launch_greedy_rows_per_seg(
            stream,
            self.scratch.d_hraw,
            self.scratch.d_banned,
            num_banned0,
            num_banned1,
            seg0_rows,
            self.scratch.d_greedy_part_max,
            self.scratch.d_greedy_part_sum,
            self.scratch.d_greedy_part_id,
            self.scratch.d_greedy_ids,
            self.scratch.d_greedy_pmax,
            total_rows as u32,
            self.cfg.vocab_size as u32,
            self.cfg.vocab_rows as u32,
            self.cfg.logit_multiplier,
            self.cfg.final_logit_softcapping,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_linear_tail_extension(
        &mut self,
        slot: usize,
        start_pos: usize,
        tail_toks: &[u32],
        slot_banned: &[u32],
        saved_total_rows: usize,
        head_src_row_off: usize,
        head_rows: usize,
        dst_full_row_off: usize,
    ) -> Result<Vec<(u32, f32)>, ModelError> {
        let tail_len = tail_toks.len();
        if tail_len == 0 {
            return Ok(Vec::new());
        }
        let e = self.cfg.hidden_size;
        let st = self.rt.compute_stream;
        let save_ptr = self.scratch.d_ffn_up;
        let save_bytes = saved_total_rows * e * 4;
        let tail_bytes = tail_len * e * 4;
        let pos_save_ptr = save_ptr + (save_bytes + tail_bytes) as u64;
        if save_bytes > 0 && self.dflash.is_some() {
            unsafe {
                check_cu((self.rt.api.cu_memcpy_dtod_async)(
                    save_ptr,
                    self.scratch.d_dacc,
                    save_bytes,
                    st,
                ))?;
            }
        }
        if saved_total_rows > 0 {
            unsafe {
                check_cu((self.rt.api.cu_memcpy_dtod_async)(
                    pos_save_ptr,
                    self.scratch.d_positions,
                    saved_total_rows * 4,
                    st,
                ))?;
            }
        }
        let num_banned = slot_banned.len().min(16);
        let io_off = saved_total_rows;
        {
            let io = self.scratch.io_page_mut();
            for (i, &t) in tail_toks.iter().enumerate() {
                io.tokens[io_off + i] = t;
                io.positions[io_off + i] = (start_pos + i) as u32;
            }
            for (bi, &bt) in slot_banned.iter().take(num_banned).enumerate() {
                io.banned[bi] = bt;
            }
        }
        unsafe {
            let io_ptr: *const GlimmerHostIoPage = self.scratch.io_page();
            self.rt.copy_htod_async_raw(
                self.scratch.d_tokens,
                (&(*io_ptr).tokens[io_off]) as *const u32 as *const c_void,
                tail_len * 4,
                st,
            )?;
            self.rt.copy_htod_async_raw(
                self.scratch.d_positions,
                (&(*io_ptr).positions[io_off]) as *const u32 as *const c_void,
                tail_len * 4,
                st,
            )?;
            if num_banned > 0 {
                self.rt.copy_htod_async_raw(
                    self.scratch.d_banned,
                    (&(*io_ptr).banned[0]) as *const u32 as *const c_void,
                    num_banned * 4,
                    st,
                )?;
            }
        }
        let near_base = self.seqs[slot].global_near_base_pos;
        let has_far = !self.seqs[slot].far_chunks.is_empty();
        let bucket = bucket_key_hi(start_pos + tail_len, near_base + self.near_kv_cells);
        let desc = [SegPassDesc {
            slot,
            seg_rows: tail_len,
            bucket_hi: bucket,
            is_tree: false,
            seg_idx: 0,
        }];
        self.seqs[slot].swa_max_written = self.seqs[slot].swa_max_written.max(start_pos + tail_len);
        self.record_target_decode_pass(st, &desc, tail_len, num_banned as u32, 0, has_far)?;

        if saved_total_rows > 0 {
            unsafe {
                check_cu((self.rt.api.cu_memcpy_dtod_async)(
                    self.scratch.d_positions,
                    pos_save_ptr,
                    saved_total_rows * 4,
                    st,
                ))?;
            }
        }
        if self.dflash.is_some() {
            let head_bytes = head_rows * e * 4;
            let tail_stage = save_ptr + save_bytes as u64;
            unsafe {
                check_cu((self.rt.api.cu_memcpy_dtod_async)(
                    tail_stage,
                    self.scratch.d_dacc,
                    tail_bytes,
                    st,
                ))?;
                if save_bytes > 0 {
                    check_cu((self.rt.api.cu_memcpy_dtod_async)(
                        self.scratch.d_dacc,
                        save_ptr,
                        save_bytes,
                        st,
                    ))?;
                }
                if head_bytes > 0 && dst_full_row_off != head_src_row_off {
                    check_cu((self.rt.api.cu_memcpy_dtod_async)(
                        self.scratch.d_dacc + (dst_full_row_off * e * 4) as u64,
                        save_ptr + (head_src_row_off * e * 4) as u64,
                        head_bytes,
                        st,
                    ))?;
                }
                check_cu((self.rt.api.cu_memcpy_dtod_async)(
                    self.scratch.d_dacc + ((dst_full_row_off + head_rows) * e * 4) as u64,
                    tail_stage,
                    tail_bytes,
                    st,
                ))?;
            }
        }
        unsafe {
            let io_mut: *mut GlimmerHostIoPage = self.scratch.io_page_mut();
            self.rt.copy_dtoh_async_raw(
                (&mut (*io_mut).greedy_ids[0]) as *mut u32 as *mut c_void,
                self.scratch.d_greedy_ids,
                tail_len * 4,
                st,
            )?;
            self.rt.copy_dtoh_async_raw(
                (&mut (*io_mut).greedy_pmax[0]) as *mut f32 as *mut c_void,
                self.scratch.d_greedy_pmax,
                tail_len * 4,
                st,
            )?;
        }
        self.rt.blocking_sync_compute()?;
        let io = self.scratch.io_page();
        let mut out = Vec::with_capacity(tail_len);
        for i in 0..tail_len {
            out.push((io.greedy_ids[i], io.greedy_pmax[i]));
        }
        Ok(out)
    }

    pub fn forward_decode_segments(
        &mut self,
        segments: &[(usize, &[u32])],
        banned_tokens: &[u32],
        want_full_logits: bool,
        auto_commit_all: bool,
    ) -> Result<Vec<DecodeSegmentResult>, ModelError> {
        self.forward_decode_segments_per_slot(
            segments,
            [banned_tokens, banned_tokens],
            want_full_logits,
            auto_commit_all,
        )
    }

    pub fn forward_decode_segments_per_slot(
        &mut self,
        segments: &[(usize, &[u32])],
        banned_per_slot: [&[u32]; GLIMMER_MAX_BATCH],
        want_full_logits: bool,
        auto_commit_all: bool,
    ) -> Result<Vec<DecodeSegmentResult>, ModelError> {
        self.forward_decode_segments_per_slot_inner(
            segments,
            banned_per_slot,
            want_full_logits,
            auto_commit_all,
            want_full_logits,
        )
    }

    pub fn forward_decode_single_pinned_logits(
        &mut self,
        slot: usize,
        tokens: &[u32],
    ) -> Result<&mut [f32], ModelError> {
        let _ = self.forward_decode_segments_per_slot_inner(
            &[(slot, tokens)],
            [&[], &[]],
            true,
            false,
            false,
        )?;
        let len = tokens.len() * self.cfg.vocab_size;
        Ok(unsafe {
            std::slice::from_raw_parts_mut(self.scratch.host_logits.as_mut_ptr() as *mut f32, len)
        })
    }

    fn forward_decode_segments_per_slot_inner(
        &mut self,
        segments: &[(usize, &[u32])],
        banned_per_slot: [&[u32]; GLIMMER_MAX_BATCH],
        want_full_logits: bool,
        auto_commit_all: bool,
        copy_logits_to_vec: bool,
    ) -> Result<Vec<DecodeSegmentResult>, ModelError> {
        if segments.is_empty() || segments.len() > GLIMMER_MAX_BATCH {
            return Err(ModelError::InvalidConfig(
                "forward_decode_segments expects 1 or 2 segments".to_string(),
            ));
        }
        let mut caller_total_rows = 0usize;
        for &(slot, toks) in segments {
            if slot >= GLIMMER_MAX_BATCH || toks.is_empty() {
                return Err(ModelError::InvalidConfig(
                    "invalid slot or empty segment tokens".to_string(),
                ));
            }
            caller_total_rows += toks.len();
        }
        if caller_total_rows > GLIMMER_MAX_VERIFY_ROWS {
            return Err(ModelError::InvalidConfig(format!(
                "total decode rows {caller_total_rows} > {}",
                GLIMMER_MAX_VERIFY_ROWS
            )));
        }
        if segments.len() == 2 && segments[0].0 == segments[1].0 {
            return Err(ModelError::InvalidConfig(
                "duplicate slot in forward_decode_segments".to_string(),
            ));
        }

        let t0 = Instant::now();
        self.rt.bind_current_thread()?;

        let slot_banned = [
            &banned_per_slot[0][..banned_per_slot[0].len().min(16)],
            &banned_per_slot[1][..banned_per_slot[1].len().min(16)],
        ];
        let max_tree_rows_per_seg = if segments.len() == 1 {
            GLIMMER_MAX_VERIFY_ROWS
        } else {
            12
        };

        let mut plans: Vec<SegPlan> = Vec::with_capacity(segments.len());
        for &(slot, toks) in segments.iter() {
            self.seqs[slot].pending_commit = None;
            let seq_len = self.seqs[slot].seq_len;
            let banned_slice = slot_banned[slot];
            let can_use_lookahead = !want_full_logits && banned_per_slot[slot].len() <= 16;
            let can_spec = !auto_commit_all && can_use_lookahead;
            let mut chosen: Option<SegPlan> = None;

            if can_use_lookahead {
                if let Some(la) = self.seqs[slot].lookahead.clone() {
                    let m_extra = la.tokens.len();
                    if la.base_pos == seq_len
                        && m_extra > 0
                        && la.banned_snapshot.as_slice() == banned_slice
                    {
                        if toks.len() <= m_extra && toks == &la.tokens[..toks.len()] {
                            self.seqs[slot].pending_tree = None;
                            chosen = Some(SegPlan::PureLookahead {
                                slot,
                                prefix_tokens: la.tokens[..toks.len()].to_vec(),
                                picks: la.picks[..toks.len()].to_vec(),
                                banned_snap: la.banned_snapshot,
                            });
                        } else if can_spec
                            && toks.len() > m_extra
                            && &toks[..m_extra] == la.tokens.as_slice()
                            && let Some(tree) = self.seqs[slot].pending_tree.take()
                        {
                            let rem_toks = &toks[m_extra..];
                            let n_ver = tree
                                .n_nodes
                                .min(max_tree_rows_per_seg)
                                .min(self.near_kv_cells.max(1));
                            let eff_prim = tree.prim_len.min(n_ver.saturating_sub(1));
                            if tree.base_pos == la.kv_end_pos
                                && rem_toks.len() > eff_prim
                                && rem_toks[..=eff_prim] == tree.tokens[..=eff_prim]
                            {
                                chosen = Some(SegPlan::Tree {
                                    slot,
                                    prefix_tokens: la.tokens,
                                    prefix_picks: la.picks,
                                    tree: Box::new(tree),
                                    n_ver,
                                    rem_toks: rem_toks.to_vec(),
                                    banned_snap: la.banned_snapshot,
                                });
                            }
                        }
                    }
                } else if can_spec && let Some(tree) = self.seqs[slot].pending_tree.take() {
                    let n_ver = tree
                        .n_nodes
                        .min(max_tree_rows_per_seg)
                        .min(self.near_kv_cells.max(1));
                    let eff_prim = tree.prim_len.min(n_ver.saturating_sub(1));
                    if tree.base_pos == seq_len
                        && toks.len() > eff_prim
                        && toks[..=eff_prim] == tree.tokens[..=eff_prim]
                    {
                        chosen = Some(SegPlan::Tree {
                            slot,
                            prefix_tokens: Vec::new(),
                            prefix_picks: Vec::new(),
                            tree: Box::new(tree),
                            n_ver,
                            rem_toks: toks.to_vec(),
                            banned_snap: banned_slice.to_vec(),
                        });
                    }
                }
            }

            if let Some(plan) = chosen {
                plans.push(plan);
            } else {
                self.clear_spec_state(slot);
                plans.push(SegPlan::Linear {
                    slot,
                    rows: toks.len(),
                });
            }
        }

        for plan in &plans {
            match plan {
                SegPlan::Linear { slot, rows } => {
                    self.ensure_near_kv_room(*slot, *rows)?;
                }
                SegPlan::PureLookahead { .. } => {}
                SegPlan::Tree {
                    slot,
                    n_ver,
                    rem_toks,
                    ..
                } => {
                    let need_cells = (*n_ver).max(rem_toks.len());
                    self.ensure_near_kv_room(*slot, need_cells)?;
                }
            }
        }

        let st = self.rt.compute_stream;
        let mut seg_descs: Vec<SegPassDesc> = Vec::with_capacity(plans.len());
        let mut has_far_kv = false;
        let mut has_nonzero_base = false;
        let mut any_tree = false;
        let mut total_rows = 0usize;
        let mut plan_row_offs = [0usize; GLIMMER_MAX_BATCH];
        let exec_order: Vec<usize> = if plans.len() == 2 && segments[0].0 > segments[1].0 {
            vec![1, 0]
        } else {
            (0..plans.len()).collect()
        };

        {
            for &pi in &exec_order {
                plan_row_offs[pi] = total_rows;
                match &plans[pi] {
                    SegPlan::Linear { slot, rows } => {
                        let toks = segments[pi].1;
                        let pos0 = self.seqs[*slot].seq_len;
                        let near_base = self.seqs[*slot].global_near_base_pos;
                        self.seqs[*slot].last_linear_row_off = total_rows;
                        self.seqs[*slot].last_linear_tokens.clear();
                        self.seqs[*slot].last_linear_tokens.extend_from_slice(toks);
                        self.seqs[*slot].swa_max_written =
                            self.seqs[*slot].swa_max_written.max(pos0 + *rows);
                        if !self.seqs[*slot].far_chunks.is_empty() {
                            has_far_kv = true;
                        }
                        if near_base != 0 {
                            has_nonzero_base = true;
                        }
                        let bucket = bucket_key_hi(pos0 + *rows, near_base + self.near_kv_cells);
                        let di = seg_descs.len();
                        seg_descs.push(SegPassDesc {
                            slot: *slot,
                            seg_rows: *rows,
                            bucket_hi: bucket,
                            is_tree: false,
                            seg_idx: di,
                        });
                        let io = self.scratch.io_page_mut();
                        for (ti, &tok) in toks.iter().enumerate() {
                            io.tokens[total_rows + ti] = tok;
                            io.positions[total_rows + ti] = (pos0 + ti) as u32;
                        }
                        total_rows += *rows;
                    }
                    SegPlan::PureLookahead { .. } => {}
                    SegPlan::Tree {
                        slot, tree, n_ver, ..
                    } => {
                        let w0 = tree.base_pos;
                        let near_base = self.seqs[*slot].global_near_base_pos;
                        self.seqs[*slot].swa_max_written =
                            self.seqs[*slot].swa_max_written.max(w0 + *n_ver);
                        if !self.seqs[*slot].far_chunks.is_empty() {
                            has_far_kv = true;
                        }
                        if near_base != 0 {
                            has_nonzero_base = true;
                        }
                        any_tree = true;
                        let bucket = bucket_key_hi(w0 + *n_ver, near_base + self.near_kv_cells);
                        let di = seg_descs.len();
                        seg_descs.push(SegPassDesc {
                            slot: *slot,
                            seg_rows: *n_ver,
                            bucket_hi: bucket,
                            is_tree: true,
                            seg_idx: di,
                        });
                        let io = self.scratch.io_page_mut();
                        for ti in 0..*n_ver {
                            io.tokens[total_rows + ti] = tree.tokens[ti];
                            io.positions[total_rows + ti] = (w0 + (tree.depth[ti] as usize)) as u32;
                        }
                        let anc_dst_off = di * GLIMMER_MAX_VERIFY_ROWS * 16;
                        io.tree_anc[anc_dst_off..anc_dst_off + (*n_ver * 16)]
                            .copy_from_slice(&tree.anc_off[..(*n_ver * 16)]);
                        io.tree_w0[di] = w0 as u32;
                        total_rows += *n_ver;
                    }
                }
            }
        }
        let nb0 = seg_descs
            .first()
            .map(|d| slot_banned[d.slot].len())
            .unwrap_or(0);
        let nb1 = seg_descs
            .get(1)
            .map(|d| slot_banned[d.slot].len())
            .unwrap_or(0);
        {
            let io = self.scratch.io_page_mut();
            if let Some(d0) = seg_descs.first() {
                for (bi, &bt) in slot_banned[d0.slot].iter().enumerate() {
                    io.banned[bi] = bt;
                }
            }
            if let Some(d1) = seg_descs.get(1) {
                for (bi, &bt) in slot_banned[d1.slot].iter().enumerate() {
                    io.banned[16 + bi] = bt;
                }
            }
        }

        let mut have_pinned_logits = false;
        if total_rows > 0 {
            unsafe {
                let io_ptr: *const GlimmerHostIoPage = self.scratch.io_page();
                self.rt.copy_htod_async_raw(
                    self.scratch.d_tokens,
                    (&(*io_ptr).tokens[0]) as *const u32 as *const c_void,
                    total_rows * 4,
                    st,
                )?;
                self.rt.copy_htod_async_raw(
                    self.scratch.d_positions,
                    (&(*io_ptr).positions[0]) as *const u32 as *const c_void,
                    total_rows * 4,
                    st,
                )?;
                if nb0 > 0 || nb1 > 0 {
                    let ban_copy_words = if nb1 > 0 { 16 + nb1 } else { nb0 };
                    self.rt.copy_htod_async_raw(
                        self.scratch.d_banned,
                        (&(*io_ptr).banned[0]) as *const u32 as *const c_void,
                        ban_copy_words * 4,
                        st,
                    )?;
                }
                if any_tree {
                    self.rt.copy_htod_async_raw(
                        self.scratch.d_tree_anc,
                        (&(*io_ptr).tree_anc[0]) as *const u8 as *const c_void,
                        GLIMMER_MAX_BATCH * GLIMMER_MAX_VERIFY_ROWS * 16,
                        st,
                    )?;
                    self.rt.copy_htod_async_raw(
                        self.scratch.d_tree_w0,
                        (&(*io_ptr).tree_w0[0]) as *const u32 as *const c_void,
                        GLIMMER_MAX_BATCH * 4,
                        st,
                    )?;
                }
            }

            let mut tree_flags = 0u8;
            for (di, d) in seg_descs.iter().enumerate() {
                if d.is_tree {
                    tree_flags |= 1u8 << (di as u8);
                }
                if d.seg_idx != di && d.is_tree {
                    tree_flags |= 0x80;
                }
            }

            if !has_far_kv && !has_nonzero_base && (tree_flags & 0x80) == 0 {
                let (s1, r1, b1) = if seg_descs.len() == 2 {
                    (
                        seg_descs[1].slot as u8,
                        seg_descs[1].seg_rows as u8,
                        seg_descs[1].bucket_hi,
                    )
                } else {
                    (u8::MAX, 0, 0)
                };
                let key = TargetDecodeGraphKey {
                    slot0: seg_descs[0].slot as u8,
                    rows0: seg_descs[0].seg_rows as u8,
                    bucket0: seg_descs[0].bucket_hi,
                    slot1: s1,
                    rows1: r1,
                    bucket1: b1,
                    abl_active: self.abl4_active,
                    num_banned0: nb0 as u8,
                    num_banned1: nb1 as u8,
                    tree_flags,
                };
                let is_canonical = seg_descs.iter().all(|d| {
                    (d.is_tree
                        && (d.seg_rows == 8
                            || d.seg_rows == 12
                            || d.seg_rows == 16
                            || d.seg_rows == 24))
                        || (!d.is_tree && (d.seg_rows == 1 || d.seg_rows == 8 || d.seg_rows == 16))
                });
                if let Some(graph) = self.decode_graphs.get(&key) {
                    graph.launch(st)?;
                } else if !is_canonical && self.seen_decode_keys.insert(key) {
                    self.record_target_decode_pass(
                        st, &seg_descs, total_rows, nb0 as u32, nb1 as u32, false,
                    )?;
                } else {
                    let graph = CapturedGraph::capture(
                        self.rt,
                        st,
                        CU_STREAM_CAPTURE_MODE_RELAXED,
                        |cap_st| {
                            self.record_target_decode_pass(
                                cap_st, &seg_descs, total_rows, nb0 as u32, nb1 as u32, false,
                            )
                        },
                    )?;
                    graph.launch(st)?;
                    self.decode_graphs.insert(key, graph);
                }
            } else {
                self.record_target_decode_pass(
                    st, &seg_descs, total_rows, nb0 as u32, nb1 as u32, has_far_kv,
                )?;
            }

            if !(want_full_logits && !copy_logits_to_vec) {
                unsafe {
                    let io_mut: *mut GlimmerHostIoPage = self.scratch.io_page_mut();
                    self.rt.copy_dtoh_async_raw(
                        (&mut (*io_mut).greedy_ids[0]) as *mut u32 as *mut c_void,
                        self.scratch.d_greedy_ids,
                        total_rows * 4,
                        st,
                    )?;
                    self.rt.copy_dtoh_async_raw(
                        (&mut (*io_mut).greedy_pmax[0]) as *mut f32 as *mut c_void,
                        self.scratch.d_greedy_pmax,
                        total_rows * 4,
                        st,
                    )?;
                }
            }

            if want_full_logits {
                let vs = self.cfg.vocab_size;
                self.gl_kernels.launch_softcap_rows(
                    st,
                    self.scratch.d_hraw,
                    self.scratch.d_logits,
                    total_rows as u32,
                    vs as u32,
                    self.cfg.vocab_rows as u32,
                    self.cfg.logit_multiplier,
                    self.cfg.final_logit_softcapping,
                )?;
                let copy_bytes = total_rows * vs * 4;
                self.rt.copy_dtoh_async_raw(
                    self.scratch.host_logits.as_mut_ptr() as *mut c_void,
                    self.scratch.d_logits,
                    copy_bytes,
                    st,
                )?;
                have_pinned_logits = true;
            }

            self.rt.blocking_sync_compute()?;
        }

        let gpu_greedy: Vec<(u32, f32)> = {
            let io = self.scratch.io_page();
            (0..total_rows)
                .map(|i| (io.greedy_ids[i], io.greedy_pmax[i]))
                .collect()
        };

        let mut results = Vec::with_capacity(segments.len());
        let vs = self.cfg.vocab_size;
        let mut extra_dacc_cursor = total_rows;

        for (pi, plan) in plans.into_iter().enumerate() {
            let row_off = plan_row_offs[pi];
            match plan {
                SegPlan::Linear { slot, rows } => {
                    let g_ids: Vec<u32> = gpu_greedy[row_off..row_off + rows]
                        .iter()
                        .map(|&(id, _)| id)
                        .collect();
                    let g_pmax: Vec<f32> = gpu_greedy[row_off..row_off + rows]
                        .iter()
                        .map(|&(_, p)| p)
                        .collect();
                    let seg_logits = if have_pinned_logits && copy_logits_to_vec {
                        let base_f32 = unsafe {
                            std::slice::from_raw_parts(
                                self.scratch.host_logits.as_ptr() as *const f32,
                                total_rows * vs,
                            )
                        };
                        Some(base_f32[row_off * vs..(row_off + rows) * vs].to_vec())
                    } else {
                        None
                    };
                    results.push(DecodeSegmentResult {
                        greedy_tokens: g_ids,
                        greedy_pmax: g_pmax,
                        full_logits: seg_logits,
                    });
                    if auto_commit_all {
                        self.commit_verified_segment(slot, row_off, rows)?;
                    }
                }
                SegPlan::PureLookahead {
                    slot,
                    prefix_tokens,
                    picks,
                    banned_snap,
                } => {
                    let rlen = picks.len();
                    let g_ids: Vec<u32> = picks.iter().map(|&(id, _)| id).collect();
                    let g_pmax: Vec<f32> = picks.iter().map(|&(_, p)| p).collect();
                    self.seqs[slot].pending_commit = Some(PendingTreeCommit {
                        prefix_committed: rlen,
                        prefix_tokens,
                        fresh_base_pos: self.seqs[slot].seq_len + rlen,
                        dacc_row_offset: 0,
                        prim_accepted: rlen.saturating_sub(1),
                        fresh_compacted_len: 0,
                        fresh_path_tokens: Vec::new(),
                        fresh_path_picks: Vec::new(),
                        banned_snapshot: banned_snap,
                    });
                    results.push(DecodeSegmentResult {
                        greedy_tokens: g_ids,
                        greedy_pmax: g_pmax,
                        full_logits: None,
                    });
                    if auto_commit_all {
                        self.commit_verified_segment(slot, 0, rlen)?;
                    }
                }
                SegPlan::Tree {
                    slot,
                    prefix_tokens,
                    prefix_picks,
                    tree,
                    n_ver,
                    rem_toks,
                    banned_snap,
                } => {
                    let banned_slice = slot_banned[slot];
                    let node_picks = &gpu_greedy[row_off..row_off + n_ver];
                    let valid_ver = tree.valid_nodes.min(n_ver).max(1);
                    let mut path: Vec<u8> = Vec::with_capacity(16);
                    path.push(0);
                    let mut cur = 0usize;
                    loop {
                        let want_tok = node_picks[cur].0;
                        if banned_slice.contains(&want_tok) {
                            break;
                        }
                        let mut matched_child = None;
                        for c in (cur + 1)..valid_ver {
                            if tree.parent[c] == (cur as i32) && tree.tokens[c] == want_tok {
                                matched_child = Some(c);
                                break;
                            }
                        }
                        if let Some(c) = matched_child {
                            path.push(c as u8);
                            cur = c;
                        } else {
                            break;
                        }
                    }

                    let mut k_prim = 0usize;
                    while k_prim + 1 < path.len()
                        && k_prim + 1 < rem_toks.len()
                        && tree.tokens[path[k_prim + 1] as usize] == rem_toks[k_prim + 1]
                    {
                        k_prim += 1;
                    }

                    let w0 = tree.base_pos;
                    let near_base = self.seqs[slot].global_near_base_pos;
                    self.gl_kernels.tree.launch_tree_compact_all(
                        self.rt,
                        self.rt.compute_stream,
                        self.scratch.d_kv_ptrs,
                        self.scratch.d_layer_is_swa,
                        if self.dflash.is_some() {
                            self.scratch.d_dacc
                        } else {
                            0
                        },
                        slot as u32,
                        self.layers.len() as u32,
                        self.cfg.hidden_size as u32,
                        w0 as u32,
                        near_base as u32,
                        self.swa_ring_cells,
                        self.swa_cell_bytes as u64,
                        self.global_cell_bytes as u64,
                        row_off as u32,
                        &path,
                    )?;

                    let mut fresh_path_tokens: Vec<u32> =
                        path.iter().map(|&idx| tree.tokens[idx as usize]).collect();
                    let mut fresh_path_picks: Vec<(u32, f32)> =
                        path.iter().map(|&idx| node_picks[idx as usize]).collect();

                    let mut seg_dacc_row_off = row_off;
                    let last_path_node = *path.last().unwrap_or(&0) as usize;
                    if k_prim + 1 == path.len()
                        && 1 + k_prim < rem_toks.len()
                        && node_picks[last_path_node].0 == rem_toks[k_prim + 1]
                        && !banned_slice.contains(&node_picks[last_path_node].0)
                    {
                        let tail_slice = &rem_toks[k_prim + 1..];
                        let head_rows = k_prim + 1;
                        let dst_full = extra_dacc_cursor;
                        let tail_picks = self.exec_linear_tail_extension(
                            slot,
                            w0 + head_rows,
                            tail_slice,
                            banned_slice,
                            extra_dacc_cursor,
                            row_off,
                            head_rows,
                            dst_full,
                        )?;
                        extra_dacc_cursor += head_rows + tail_slice.len();
                        seg_dacc_row_off = dst_full;
                        k_prim += 1;
                        fresh_path_tokens.push(tail_slice[0]);
                        fresh_path_picks.push(tail_picks[0]);
                        for ti in 0..(tail_slice.len().saturating_sub(1)) {
                            if tail_picks[ti].0 == tail_slice[ti + 1]
                                && !banned_slice.contains(&tail_picks[ti].0)
                            {
                                k_prim += 1;
                                fresh_path_tokens.push(tail_slice[ti + 1]);
                                fresh_path_picks.push(tail_picks[ti + 1]);
                            } else {
                                break;
                            }
                        }
                    }

                    let m_extra = prefix_picks.len();
                    let caller_len = segments[pi].1.len();
                    let mut g_ids = Vec::with_capacity(caller_len);
                    let mut g_pmax = Vec::with_capacity(caller_len);
                    for &(tid, tp) in &prefix_picks {
                        g_ids.push(tid);
                        g_pmax.push(tp);
                    }
                    for &(tid, tp) in fresh_path_picks.iter().take(1 + k_prim) {
                        g_ids.push(tid);
                        g_pmax.push(tp);
                    }
                    let pad_pair = *fresh_path_picks.last().unwrap_or(&(0, 0.0));
                    while g_ids.len() < caller_len {
                        g_ids.push(pad_pair.0);
                        g_pmax.push(pad_pair.1);
                    }

                    let fresh_compacted_len = fresh_path_tokens.len();
                    self.seqs[slot].pending_commit = Some(PendingTreeCommit {
                        prefix_committed: m_extra,
                        prefix_tokens,
                        fresh_base_pos: w0,
                        dacc_row_offset: seg_dacc_row_off,
                        prim_accepted: m_extra + k_prim,
                        fresh_compacted_len,
                        fresh_path_tokens,
                        fresh_path_picks,
                        banned_snapshot: banned_snap,
                    });

                    results.push(DecodeSegmentResult {
                        greedy_tokens: g_ids,
                        greedy_pmax: g_pmax,
                        full_logits: None,
                    });
                }
            }
        }

        self.profile.decode_ns = self
            .profile
            .decode_ns
            .saturating_add(t0.elapsed().as_nanos() as u64);
        Ok(results)
    }

    pub fn commit_verified_segment(
        &mut self,
        slot: usize,
        row_offset_in_pass: usize,
        kept_rows: usize,
    ) -> Result<(), ModelError> {
        if slot >= GLIMMER_MAX_BATCH || kept_rows == 0 {
            return Ok(());
        }
        let pos0 = self.seqs[slot].seq_len;
        let e = self.cfg.hidden_size;
        let prev_la = self.seqs[slot].lookahead.take();
        self.seqs[slot].pending_tree = None;

        if let Some(pc) = self.seqs[slot].pending_commit.take() {
            if kept_rows <= pc.prefix_committed {
                if self.seqs[slot].token_history.len() == pos0
                    && pc.prefix_tokens.len() >= kept_rows
                {
                    self.seqs[slot]
                        .token_history
                        .extend_from_slice(&pc.prefix_tokens[..kept_rows]);
                } else {
                    self.seqs[slot].token_history.clear();
                }
                let new_seq_len = pos0 + kept_rows;
                self.seqs[slot].seq_len = new_seq_len;
                if pc.fresh_compacted_len == 0
                    && let Some(la) = prev_la
                    && la.base_pos == pos0
                    && kept_rows < la.tokens.len()
                {
                    self.seqs[slot].lookahead = Some(VerifiedLookahead {
                        base_pos: new_seq_len,
                        kv_end_pos: la.kv_end_pos,
                        tokens: la.tokens[kept_rows..].to_vec(),
                        picks: la.picks[kept_rows..].to_vec(),
                        banned_snapshot: la.banned_snapshot,
                    });
                } else {
                    self.seqs[slot].df_end_pos =
                        self.seqs[slot].df_end_pos.min(self.seqs[slot].seq_len);
                    self.seqs[slot].df_min_pos =
                        self.seqs[slot].df_min_pos.min(self.seqs[slot].df_end_pos);
                }
                return Ok(());
            }

            let fresh_kept = kept_rows - pc.prefix_committed;
            if self.seqs[slot].token_history.len() == pos0
                && pc.prefix_tokens.len() == pc.prefix_committed
                && pc.fresh_path_tokens.len() >= fresh_kept
            {
                self.seqs[slot]
                    .token_history
                    .extend_from_slice(&pc.prefix_tokens);
                self.seqs[slot]
                    .token_history
                    .extend_from_slice(&pc.fresh_path_tokens[..fresh_kept]);
            } else {
                self.seqs[slot].token_history.clear();
            }
            if kept_rows == 1 + pc.prim_accepted && pc.fresh_compacted_len >= fresh_kept {
                if self.dflash.is_some() && pc.fresh_compacted_len > 0 {
                    let dacc_ptr = self.scratch.d_dacc + (pc.dacc_row_offset * e * 4) as u64;
                    self.commit_dflash_context_rows(
                        slot,
                        dacc_ptr,
                        0,
                        pc.fresh_base_pos,
                        pc.fresh_compacted_len,
                    )?;
                }
                let new_seq_len = pos0 + kept_rows;
                self.seqs[slot].seq_len = new_seq_len;
                if pc.fresh_compacted_len > fresh_kept {
                    self.seqs[slot].lookahead = Some(VerifiedLookahead {
                        base_pos: new_seq_len,
                        kv_end_pos: pc.fresh_base_pos + pc.fresh_compacted_len,
                        tokens: pc.fresh_path_tokens[fresh_kept..].to_vec(),
                        picks: pc.fresh_path_picks[fresh_kept..].to_vec(),
                        banned_snapshot: pc.banned_snapshot,
                    });
                }
                return Ok(());
            }

            let to_commit = fresh_kept.min(pc.fresh_compacted_len);
            if self.dflash.is_some() && to_commit > 0 {
                let dacc_ptr = self.scratch.d_dacc + (pc.dacc_row_offset * e * 4) as u64;
                self.commit_dflash_context_rows(slot, dacc_ptr, 0, pc.fresh_base_pos, to_commit)?;
            }
            self.seqs[slot].seq_len = pos0 + kept_rows;
            self.seqs[slot].df_end_pos = self.seqs[slot].df_end_pos.min(self.seqs[slot].seq_len);
            self.seqs[slot].df_min_pos = self.seqs[slot].df_min_pos.min(self.seqs[slot].df_end_pos);
            return Ok(());
        }

        let _ = row_offset_in_pass;
        let eff_row_off = self.seqs[slot].last_linear_row_off;
        if self.seqs[slot].token_history.len() == pos0 {
            if self.seqs[slot].last_linear_tokens.len() >= kept_rows {
                let saved = self.seqs[slot].last_linear_tokens[..kept_rows].to_vec();
                self.seqs[slot].token_history.extend_from_slice(&saved);
            } else if eff_row_off + kept_rows <= crate::muse_glimmer::GLIMMER_PREFILL_CHUNK {
                let io_toks =
                    self.scratch.io_page().tokens[eff_row_off..eff_row_off + kept_rows].to_vec();
                self.seqs[slot].token_history.extend_from_slice(&io_toks);
            } else {
                self.seqs[slot].token_history.clear();
            }
        } else {
            self.seqs[slot].token_history.clear();
        }
        if self.dflash.is_some() {
            let dacc_ptr = self.scratch.d_dacc + (eff_row_off * e * 4) as u64;
            self.commit_dflash_context_rows(slot, dacc_ptr, 0, pos0, kept_rows)?;
        }
        self.seqs[slot].seq_len = pos0 + kept_rows;
        self.seqs[slot].swa_max_written = self.seqs[slot].swa_max_written.max(pos0 + kept_rows);
        Ok(())
    }

    pub fn decode_one_greedy(
        &mut self,
        slot: usize,
        token: u32,
        banned_tokens: &[u32],
    ) -> Result<(u32, f32), ModelError> {
        let mut res =
            self.forward_decode_segments(&[(slot, &[token])], banned_tokens, false, true)?;
        let seg = res.pop().unwrap();
        Ok((seg.greedy_tokens[0], seg.greedy_pmax[0]))
    }

    pub fn decode_one_logits(&mut self, slot: usize, token: u32) -> Result<Vec<f32>, ModelError> {
        let mut out = Vec::new();
        self.decode_one_logits_into(slot, token, &mut out)?;
        Ok(out)
    }

    pub fn decode_one_logits_into(
        &mut self,
        slot: usize,
        token: u32,
        dst: &mut Vec<f32>,
    ) -> Result<(), ModelError> {
        let _ = self.forward_decode_segments_per_slot_inner(
            &[(slot, &[token])],
            [&[], &[]],
            true,
            true,
            false,
        )?;
        let vs = self.cfg.vocab_size;
        let pinned = unsafe {
            std::slice::from_raw_parts(self.scratch.host_logits.as_ptr() as *const f32, vs)
        };
        dst.clear();
        dst.extend_from_slice(pinned);
        Ok(())
    }
}
