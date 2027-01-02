use crate::ModelError;
use crate::muse_glimmer::loader::{DFlashDraftGraphKey, MuseGlimmerModel, PendingDraftTree};
use crate::muse_glimmer::tree_kernels::{
    GLIMMER_TREE_MAX_NODES, GlDraftTreeOutHost, WgemmMatrixSpec,
};
use crate::muse_glimmer::{GLIMMER_DFLASH_TOP_K_CAP, GLIMMER_MAX_BATCH, GLIMMER_MAX_VERIFY_ROWS};
use caldera_cuda::{
    CU_STREAM_CAPTURE_MODE_RELAXED, CapturedGraph, CuDevicePtr, CuStream, CudaError,
    DFlash2BlockAttnParams, DFlash2DynConv2Params, DFlash2EmbedFormat,
    DFlash2GatherDraftRowsParams, DFlash2MaskMode, DFlash2PrepareBlockInputsParams,
    DFlash2QkPrepParams, GemmExOp, NvFp4DecodeGemvParams, NvFp4Epilogue, NvFp4PrefillGemmParams,
};
use caldera_hal::DType;
use std::time::Instant;

pub(crate) fn build_single_root_tree(base_pos: usize, anchor_token: u32) -> PendingDraftTree {
    let mut tokens = [0u32; GLIMMER_MAX_VERIFY_ROWS];
    let mut parent = [-1i32; GLIMMER_MAX_VERIFY_ROWS];
    let depth = [0u32; GLIMMER_MAX_VERIFY_ROWS];
    let anc_off = [0u8; GLIMMER_MAX_VERIFY_ROWS * 16];
    tokens[0] = anchor_token;
    parent[0] = -1;
    PendingDraftTree {
        base_pos,
        n_nodes: 1,
        valid_nodes: 1,
        prim_len: 0,
        tokens,
        parent,
        depth,
        anc_off,
    }
}

pub(crate) fn build_pending_tree_from_explicit(
    base_pos: usize,
    tree_tokens: &[u32],
    tree_parents: &[i32],
    tree_depths: &[u32],
    pad_nodes: usize,
) -> Result<PendingDraftTree, ModelError> {
    let n = tree_tokens.len().min(GLIMMER_MAX_VERIFY_ROWS);
    if n == 0 || tree_parents.len() < n || tree_depths.len() < n {
        return Err(ModelError::InvalidConfig(
            "invalid explicit draft tree lengths".to_string(),
        ));
    }
    let mut tokens = [0u32; GLIMMER_MAX_VERIFY_ROWS];
    let mut parent = [-1i32; GLIMMER_MAX_VERIFY_ROWS];
    let mut depth = [0u32; GLIMMER_MAX_VERIFY_ROWS];
    let mut anc_off = [0u8; GLIMMER_MAX_VERIFY_ROWS * 16];
    tokens[..n].copy_from_slice(&tree_tokens[..n]);
    parent[..n].copy_from_slice(&tree_parents[..n]);
    depth[..n].copy_from_slice(&tree_depths[..n]);

    let mut prim_len = 0usize;
    while prim_len + 1 < n
        && parent[prim_len + 1] == (prim_len as i32)
        && depth[prim_len + 1] == (prim_len + 1) as u32
    {
        prim_len += 1;
    }

    for t in 0..n {
        let mut cur = t as i32;
        let mut steps = 0usize;
        while cur >= 0 {
            let cu = cur as usize;
            if cu >= n || steps > n {
                return Err(ModelError::InvalidConfig(
                    "cyclic or out-of-range explicit draft tree parent".to_string(),
                ));
            }
            let d = depth[cu] as usize;
            if d < 16 {
                anc_off[t * 16 + d] = cu as u8;
            }
            cur = parent[cu];
            steps += 1;
        }
    }

    let valid_nodes = n;
    let mut n_nodes = n;
    let target_pad = pad_nodes.clamp(valid_nodes, GLIMMER_MAX_VERIFY_ROWS);
    let anchor_token = tokens[0];
    while n_nodes < target_pad {
        tokens[n_nodes] = anchor_token;
        parent[n_nodes] = -1;
        depth[n_nodes] = 0;
        anc_off[n_nodes * 16] = n_nodes as u8;
        n_nodes += 1;
    }

    Ok(PendingDraftTree {
        base_pos,
        n_nodes,
        valid_nodes,
        prim_len,
        tokens,
        parent,
        depth,
        anc_off,
    })
}

pub(crate) fn find_suffix_graft_tokens(
    history: &[u32],
    anchor_token: u32,
    max_cont: usize,
) -> Vec<u32> {
    if history.len() < 3 || max_cont == 0 {
        return Vec::new();
    }
    let scan_start = history.len().saturating_sub(4096);
    let win = &history[scan_start..];
    if win.len() < 3 {
        return Vec::new();
    }
    let p1 = win[win.len() - 1];
    let p2 = win[win.len() - 2];

    if win.len() >= 4 {
        let p3 = win[win.len() - 3];
        let mut idx = win.len() - 1;
        while idx >= 3 {
            if win[idx] == anchor_token
                && win[idx - 1] == p1
                && win[idx - 2] == p2
                && win[idx - 3] == p3
                && idx + 1 < win.len()
            {
                let end = (idx + 1 + max_cont).min(win.len());
                return win[idx + 1..end].to_vec();
            }
            idx -= 1;
        }
    }

    let mut idx = win.len() - 1;
    while idx >= 2 {
        if win[idx] == anchor_token
            && win[idx - 1] == p1
            && win[idx - 2] == p2
            && idx + 1 < win.len()
        {
            let end = (idx + 1 + max_cont).min(win.len());
            return win[idx + 1..end].to_vec();
        }
        idx -= 1;
    }

    let short_start = win.len().saturating_sub(1024);
    let sw = &win[short_start..];
    if sw.len() >= 2 {
        let mut sidx = sw.len() - 1;
        while sidx >= 1 {
            if sw[sidx] == anchor_token && sw[sidx - 1] == p1 && sidx + 1 < sw.len() {
                let end = (sidx + 1 + max_cont.min(2)).min(sw.len());
                return sw[sidx + 1..end].to_vec();
            }
            sidx -= 1;
        }
    }
    Vec::new()
}

pub(crate) fn build_pending_draft_tree(
    base_pos: usize,
    anchor_token: u32,
    walk_ids: &[u32],
    raw: &GlDraftTreeOutHost,
    max_nodes: usize,
    pad_nodes: usize,
    suffix_cont: &[u32],
) -> PendingDraftTree {
    let cap_nodes = max_nodes.clamp(1, GLIMMER_MAX_VERIFY_ROWS);
    let eff_depth = walk_ids.len();
    if eff_depth == 0 || cap_nodes == 1 {
        return build_single_root_tree(base_pos, anchor_token);
    }

    let raw_n = (raw.n_nodes as usize).min(GLIMMER_TREE_MAX_NODES);
    let p_tree = 1usize.min(eff_depth).min(cap_nodes.saturating_sub(1));

    let mut tokens = [0u32; GLIMMER_MAX_VERIFY_ROWS];
    let mut parent = [-1i32; GLIMMER_MAX_VERIFY_ROWS];
    let mut depth = [0u32; GLIMMER_MAX_VERIFY_ROWS];
    let mut anc_off = [0u8; GLIMMER_MAX_VERIFY_ROWS * 16];

    tokens[0] = anchor_token;
    parent[0] = -1;
    depth[0] = 0;
    for k in 1..=p_tree {
        tokens[k] = walk_ids[k - 1];
        parent[k] = (k - 1) as i32;
        depth[k] = k as u32;
    }
    let mut n_nodes = 1 + p_tree;

    let graft_reserve = if cap_nodes >= 16 && !suffix_cont.is_empty() {
        suffix_cont
            .len()
            .min(3)
            .min(cap_nodes.saturating_sub(n_nodes))
    } else {
        0
    };
    let first_pass_cap = cap_nodes - graft_reserve;

    let mut raw_to_tree: [Option<usize>; GLIMMER_TREE_MAX_NODES] = [None; GLIMMER_TREE_MAX_NODES];
    raw_to_tree[0] = Some(0);
    for r in 1..raw_n {
        if !raw.score[r].is_finite()
            || raw.parent[r] < 0
            || (raw.parent[r] as usize) >= r
            || raw.depth[r] == 0
            || (raw.depth[r] as usize) > eff_depth
        {
            continue;
        }
        let Some(tp) = raw_to_tree[raw.parent[r] as usize] else {
            continue;
        };
        let mut existing = None;
        for c in 1..n_nodes {
            if parent[c] == (tp as i32) && tokens[c] == raw.tokens[r] {
                existing = Some(c);
                break;
            }
        }
        if let Some(c) = existing {
            raw_to_tree[r] = Some(c);
        } else if n_nodes < first_pass_cap && (depth[tp] as usize) < eff_depth {
            let nc = n_nodes;
            tokens[nc] = raw.tokens[r];
            parent[nc] = tp as i32;
            depth[nc] = depth[tp] + 1;
            raw_to_tree[r] = Some(nc);
            n_nodes += 1;
        }
    }

    if graft_reserve > 0 {
        let mut cur_tp = 0usize;
        for &ctok in suffix_cont.iter().take(3) {
            if (depth[cur_tp] as usize) >= eff_depth {
                break;
            }
            let mut existing = None;
            for c in 1..n_nodes {
                if parent[c] == (cur_tp as i32) && tokens[c] == ctok {
                    existing = Some(c);
                    break;
                }
            }
            if let Some(c) = existing {
                cur_tp = c;
            } else if n_nodes < cap_nodes {
                let nc = n_nodes;
                tokens[nc] = ctok;
                parent[nc] = cur_tp as i32;
                depth[nc] = depth[cur_tp] + 1;
                cur_tp = nc;
                n_nodes += 1;
            } else {
                break;
            }
        }

        if n_nodes < cap_nodes {
            for r in 1..raw_n {
                if n_nodes >= cap_nodes {
                    break;
                }
                if raw_to_tree[r].is_some()
                    || !raw.score[r].is_finite()
                    || raw.parent[r] < 0
                    || (raw.parent[r] as usize) >= r
                    || raw.depth[r] == 0
                    || (raw.depth[r] as usize) > eff_depth
                {
                    continue;
                }
                let Some(tp) = raw_to_tree[raw.parent[r] as usize] else {
                    continue;
                };
                let mut existing = None;
                for c in 1..n_nodes {
                    if parent[c] == (tp as i32) && tokens[c] == raw.tokens[r] {
                        existing = Some(c);
                        break;
                    }
                }
                if let Some(c) = existing {
                    raw_to_tree[r] = Some(c);
                } else if (depth[tp] as usize) < eff_depth {
                    let nc = n_nodes;
                    tokens[nc] = raw.tokens[r];
                    parent[nc] = tp as i32;
                    depth[nc] = depth[tp] + 1;
                    raw_to_tree[r] = Some(nc);
                    n_nodes += 1;
                }
            }
        }
    }

    for t in 0..n_nodes {
        let mut cur = t as i32;
        while cur >= 0 {
            let cu = cur as usize;
            let d = depth[cu] as usize;
            if d < 16 {
                anc_off[t * 16 + d] = cu as u8;
            }
            cur = parent[cu];
        }
    }

    let valid_nodes = n_nodes;
    let target_pad = pad_nodes.clamp(valid_nodes, GLIMMER_MAX_VERIFY_ROWS);
    while n_nodes < target_pad {
        tokens[n_nodes] = anchor_token;
        parent[n_nodes] = -1;
        depth[n_nodes] = 0;
        anc_off[n_nodes * 16] = n_nodes as u8;
        n_nodes += 1;
    }

    PendingDraftTree {
        base_pos,
        n_nodes,
        valid_nodes,
        prim_len: p_tree,
        tokens,
        parent,
        depth,
        anc_off,
    }
}

impl MuseGlimmerModel {
    pub(crate) fn commit_dflash_context_rows(
        &mut self,
        slot: usize,
        dacc_ptr: CuDevicePtr,
        positions_ptr: CuDevicePtr,
        pos0: usize,
        rows: usize,
    ) -> Result<(), ModelError> {
        if slot >= GLIMMER_MAX_BATCH || rows == 0 {
            return Ok(());
        }
        let Some(df) = self.dflash.clone() else {
            return Ok(());
        };
        let e = self.cfg.hidden_size;
        let df_kd = df.cfg.head_count_kv * df.cfg.head_dim;
        let st = self.rt.compute_stream;
        let use_wgemm = rows <= GLIMMER_MAX_VERIFY_ROWS;

        if use_wgemm {
            self.gl_kernels.launch_rms_norm(
                st,
                dacc_ptr,
                df.hidden_norm,
                self.scratch.df_xn_bf16,
                rows as u32,
                e as u32,
                df.cfg.rms_eps as f32,
                true,
            )?;
        } else {
            self.gl_kernels.launch_rms_norm(
                st,
                dacc_ptr,
                df.hidden_norm,
                self.scratch.df_xn,
                rows as u32,
                e as u32,
                df.cfg.rms_eps as f32,
                false,
            )?;
        }

        for (dl, layer) in df.layers.iter().enumerate() {
            if use_wgemm {
                let kv_mats = [
                    WgemmMatrixSpec {
                        w_ptr: layer.attn_k.w_ptr,
                        scale_ptr: 0,
                        scale_val: layer.attn_k.scale,
                        rows: df_kd as u32,
                        y_ptr: self.scratch.df_bk,
                        ld_y: df_kd as u32,
                        residual_ptr: 0,
                    },
                    WgemmMatrixSpec {
                        w_ptr: layer.attn_v.w_ptr,
                        scale_ptr: 0,
                        scale_val: layer.attn_v.scale,
                        rows: df_kd as u32,
                        y_ptr: self.scratch.df_bv,
                        ld_y: df_kd as u32,
                        residual_ptr: 0,
                    },
                ];
                self.gl_kernels.nvfp4_wgemm_multi(
                    st,
                    self.scratch.df_xn_bf16,
                    DType::Bf16,
                    &kv_mats,
                    rows as u32,
                    e as u32,
                    DType::F32,
                    self.scratch.d_gemm_scratch,
                    self.scratch.gemm_scratch_bytes,
                    true,
                )?;
            } else {
                self.kernels.nvfp4_prefill_gemm(
                    st,
                    NvFp4PrefillGemmParams {
                        x: self.scratch.df_xn,
                        x_dtype: DType::F32,
                        ld_x: e as u32,
                        w: layer.attn_k.w_ptr,
                        w_scale_ptr: 0,
                        w_scale: layer.attn_k.scale,
                        residual: 0,
                        residual_dtype: DType::F32,
                        add_residual: false,
                        y: self.scratch.df_bk,
                        y_dtype: DType::F32,
                        ld_y: df_kd as u64,
                        scratch: self.scratch.d_gemm_scratch,
                        scratch_bytes: self.scratch.gemm_scratch_bytes,
                        m: rows as u32,
                        n: df_kd as u32,
                        k: e as u32,
                        single_term_fast: false,
                        enable_pdl: true,
                    },
                )?;
                self.kernels.nvfp4_prefill_gemm(
                    st,
                    NvFp4PrefillGemmParams {
                        x: self.scratch.df_xn,
                        x_dtype: DType::F32,
                        ld_x: e as u32,
                        w: layer.attn_v.w_ptr,
                        w_scale_ptr: 0,
                        w_scale: layer.attn_v.scale,
                        residual: 0,
                        residual_dtype: DType::F32,
                        add_residual: false,
                        y: self.scratch.df_bv,
                        y_dtype: DType::F32,
                        ld_y: df_kd as u64,
                        scratch: self.scratch.d_gemm_scratch,
                        scratch_bytes: self.scratch.gemm_scratch_bytes,
                        m: rows as u32,
                        n: df_kd as u32,
                        k: e as u32,
                        single_term_fast: false,
                        enable_pdl: true,
                    },
                )?;
            }

            self.kernels.dflash2_qk_prep(
                st,
                DFlash2QkPrepParams {
                    q_in: 0,
                    q_in_dtype: DType::F32,
                    k_in: self.scratch.df_bk,
                    v_in: self.scratch.df_bv,
                    kv_in_dtype: DType::F32,
                    k_add: 0,
                    v_add: 0,
                    kv_add_dtype: DType::F32,
                    q_norm: 0,
                    k_norm: layer.k_norm,
                    inv_freq: 0,
                    pos0_dev: 0,
                    positions: positions_ptr,
                    q_out: 0,
                    q_out_dtype: DType::F32,
                    k_cache: self.seqs[slot].df_k[dl],
                    v_cache: self.seqs[slot].df_v[dl],
                    num_segments: 1,
                    block_len: rows as u32,
                    num_q_heads: 0,
                    num_kv_heads: df.cfg.head_count_kv as u32,
                    head_dim: df.cfg.head_dim as u32,
                    rotary_dim: df.cfg.head_dim as u32,
                    q_in_stride: 0,
                    k_in_stride: df_kd as u32,
                    v_in_stride: df_kd as u32,
                    ring_cap: self.df_ring_cap,
                    seg_kv_cell_stride: self.df_ring_cap as u64,
                    default_pos0: pos0 as u32,
                    eps: df.cfg.rms_eps as f32,
                    rope_theta: df.cfg.rope_theta as f32,
                    mscale: 1.0,
                    enable_pdl: true,
                },
            )?;
        }

        let new_end = pos0 + rows;
        let cap = self.df_ring_cap as usize;
        let s = &mut self.seqs[slot];
        if pos0 == 0 || pos0 > s.df_end_pos || pos0 < s.df_min_pos {
            s.df_min_pos = pos0;
        }
        s.df_end_pos = new_end;
        s.df_max_written = s.df_max_written.max(new_end);
        if cap > 0 && new_end > cap {
            s.df_min_pos = s.df_min_pos.max(new_end - cap);
        }
        Ok(())
    }

    fn record_dflash2_single_slot(
        &self,
        stream: CuStream,
        slot: usize,
        depth: usize,
    ) -> Result<(), CudaError> {
        let df = self
            .dflash
            .as_ref()
            .ok_or_else(|| CudaError::InvalidArg("missing dflash weights".to_string()))?;
        let e = self.cfg.hidden_size;
        let b_len = df.cfg.block_size;
        let n_drafts = b_len.saturating_sub(1);
        let eff_depth = depth.min(n_drafts);
        let df_qd = df.cfg.head_count * df.cfg.head_dim;
        let df_kd = df.cfg.head_count_kv * df.cfg.head_dim;
        let df_f = df.cfg.feed_forward_length;
        let groups = e / df.cfg.conv_group_size;
        let dyn_dim = 4 * groups;
        let df_eps = df.cfg.rms_eps as f32;
        let attn_scale = 1.0f32 / (df.cfg.head_dim as f32).sqrt();

        self.kernels.dflash2_prepare_block_inputs(
            stream,
            DFlash2PrepareBlockInputsParams {
                embed_table: self.embed_dev_ptr,
                embed_format: DFlash2EmbedFormat::NvFp4Planes,
                embed_scale_ptr: 0,
                embed_scale: self.embed_scale,
                mask_embed: df.mask_embed,
                mask_dtype: DType::F32,
                anchor_tokens_dev: self.scratch.df_anchors_dev,
                pos0_dev: self.scratch.df_pos0_dev,
                anchor_norm_weight: 0,
                out_x: self.scratch.df_x,
                out_dtype: DType::F32,
                out_positions: self.scratch.df_positions_dev,
                num_segments: 1,
                block_len: b_len as u32,
                hidden_size: e as u32,
                vocab_size: self.cfg.vocab_rows as u32,
                default_anchor_token: 0,
                default_pos0: 0,
                eps: df_eps,
                enable_pdl: true,
            },
        )?;

        for (dl, layer) in df.layers.iter().enumerate() {
            self.gl_kernels.launch_rms_norm_dual(
                stream,
                self.scratch.df_x,
                layer.attn_norm,
                self.scratch.df_xn,
                self.scratch.df_xn_bf16,
                b_len as u32,
                e as u32,
                df_eps,
            )?;
            if b_len <= 16 && e.is_multiple_of(64) {
                self.gl_kernels.tree.launch_bf16_small_nt(
                    stream,
                    self.scratch.df_xn_bf16,
                    layer.conv_a,
                    self.scratch.df_dyn,
                    b_len as u32,
                    dyn_dim as u32,
                    e as u32,
                    true,
                )?;
            } else {
                self.gemm.matmul_ex(
                    stream,
                    GemmExOp {
                        m: b_len,
                        n: dyn_dim,
                        k: e,
                        a: self.scratch.df_xn_bf16,
                        b: layer.conv_a,
                        c: self.scratch.df_dyn,
                        d: self.scratch.df_dyn,
                        a_dtype: DType::Bf16,
                        b_dtype: DType::Bf16,
                        c_dtype: DType::F32,
                        d_dtype: DType::F32,
                        trans_a: false,
                        trans_b: true,
                        alpha: 1.0,
                        beta: 0.0,
                        a_scale: None,
                        b_scale: None,
                        d_scale: None,
                    },
                )?;
            }
            self.kernels.dflash2_dyn_conv2(
                stream,
                DFlash2DynConv2Params {
                    x: self.scratch.df_xn,
                    x_dtype: DType::F32,
                    prev_x: 0,
                    base: layer.base_a,
                    dyn_w: self.scratch.df_dyn,
                    dyn_dtype: DType::F32,
                    residual: 0,
                    residual_dtype: DType::F32,
                    out: self.scratch.df_bh,
                    out_dtype: DType::Bf16,
                    total_rows: b_len as u32,
                    block_len: b_len as u32,
                    hidden_size: e as u32,
                    conv_group: df.cfg.conv_group_size as u32,
                    ld_x: e as u32,
                    ld_dyn: dyn_dim as u32,
                    ld_res: e as u32,
                    ld_out: e as u32,
                    base_offset: 0,
                    dyn_col_offset: 0,
                    add_residual: false,
                    enable_pdl: true,
                },
            )?;

            let qkv_mats = [
                WgemmMatrixSpec {
                    w_ptr: layer.attn_q.w_ptr,
                    scale_ptr: 0,
                    scale_val: layer.attn_q.scale,
                    rows: df_qd as u32,
                    y_ptr: self.scratch.df_bq,
                    ld_y: df_qd as u32,
                    residual_ptr: 0,
                },
                WgemmMatrixSpec {
                    w_ptr: layer.attn_k.w_ptr,
                    scale_ptr: 0,
                    scale_val: layer.attn_k.scale,
                    rows: df_kd as u32,
                    y_ptr: self.scratch.df_bk,
                    ld_y: df_kd as u32,
                    residual_ptr: 0,
                },
                WgemmMatrixSpec {
                    w_ptr: layer.attn_v.w_ptr,
                    scale_ptr: 0,
                    scale_val: layer.attn_v.scale,
                    rows: df_kd as u32,
                    y_ptr: self.scratch.df_bv,
                    ld_y: df_kd as u32,
                    residual_ptr: 0,
                },
            ];
            self.gl_kernels.nvfp4_wgemm_multi(
                stream,
                self.scratch.df_bh,
                DType::Bf16,
                &qkv_mats,
                b_len as u32,
                e as u32,
                DType::F32,
                self.scratch.d_gemm_scratch,
                self.scratch.gemm_scratch_bytes,
                true,
            )?;

            self.kernels.dflash2_qk_prep(
                stream,
                DFlash2QkPrepParams {
                    q_in: self.scratch.df_bq,
                    q_in_dtype: DType::F32,
                    k_in: self.scratch.df_bk,
                    v_in: self.scratch.df_bv,
                    kv_in_dtype: DType::F32,
                    k_add: 0,
                    v_add: 0,
                    kv_add_dtype: DType::F32,
                    q_norm: layer.q_norm,
                    k_norm: layer.k_norm,
                    inv_freq: 0,
                    pos0_dev: self.scratch.df_pos0_dev,
                    positions: self.scratch.df_positions_dev,
                    q_out: self.scratch.df_bq_prep,
                    q_out_dtype: DType::F32,
                    k_cache: self.seqs[slot].df_k[dl],
                    v_cache: self.seqs[slot].df_v[dl],
                    num_segments: 1,
                    block_len: b_len as u32,
                    num_q_heads: df.cfg.head_count as u32,
                    num_kv_heads: df.cfg.head_count_kv as u32,
                    head_dim: df.cfg.head_dim as u32,
                    rotary_dim: df.cfg.head_dim as u32,
                    q_in_stride: df_qd as u32,
                    k_in_stride: df_kd as u32,
                    v_in_stride: df_kd as u32,
                    ring_cap: self.df_ring_cap,
                    seg_kv_cell_stride: self.df_ring_cap as u64,
                    default_pos0: 0,
                    eps: df_eps,
                    rope_theta: df.cfg.rope_theta as f32,
                    mscale: 1.0,
                    enable_pdl: true,
                },
            )?;

            self.kernels.dflash2_block_attn(
                stream,
                DFlash2BlockAttnParams {
                    q: self.scratch.df_bq_prep,
                    q_dtype: DType::F32,
                    k_cache: self.seqs[slot].df_k[dl],
                    v_cache: self.seqs[slot].df_v[dl],
                    pos0_dev: self.scratch.df_pos0_dev,
                    min_pos_dev: self.scratch.df_min_pos_dev,
                    intra_mask_dev: 0,
                    gate: 0,
                    gate_dtype: DType::F32,
                    out: self.scratch.df_battn,
                    out_dtype: DType::Bf16,
                    num_segments: 1,
                    block_len: b_len as u32,
                    num_q_heads: df.cfg.head_count as u32,
                    num_kv_heads: df.cfg.head_count_kv as u32,
                    head_dim: df.cfg.head_dim as u32,
                    q_stride: df_qd as u32,
                    gate_stride: 0,
                    ring_cap: self.df_ring_cap,
                    seg_kv_cell_stride: self.df_ring_cap as u64,
                    window: df.cfg.sliding_window as u32,
                    default_pos0: 0,
                    default_min_pos: 0,
                    scale: attn_scale,
                    mask_mode: DFlash2MaskMode::BlockBidirectional,
                    mask_per_segment: false,
                    shared_block_window: true,
                    enable_pdl: true,
                },
            )?;

            self.gl_kernels.nvfp4_decode_gemv(
                &self.kernels,
                stream,
                NvFp4DecodeGemvParams {
                    x: self.scratch.df_battn,
                    x_dtype: DType::Bf16,
                    w: layer.attn_output.w_ptr,
                    w_scale_ptr: 0,
                    w_scale: layer.attn_output.scale,
                    y: self.scratch.df_tmp,
                    y_dtype: DType::F32,
                    scratch: self.scratch.d_gemm_scratch,
                    scratch_bytes: self.scratch.gemm_scratch_bytes,
                    m: b_len as u32,
                    n: e as u32,
                    k: df_qd as u32,
                    epilogue: NvFp4Epilogue::Plain,
                    enable_pdl: true,
                },
            )?;

            self.kernels.dflash2_dyn_conv2(
                stream,
                DFlash2DynConv2Params {
                    x: self.scratch.df_tmp,
                    x_dtype: DType::F32,
                    prev_x: 0,
                    base: layer.base_a,
                    dyn_w: self.scratch.df_dyn,
                    dyn_dtype: DType::F32,
                    residual: self.scratch.df_x,
                    residual_dtype: DType::F32,
                    out: self.scratch.df_x,
                    out_dtype: DType::F32,
                    total_rows: b_len as u32,
                    block_len: b_len as u32,
                    hidden_size: e as u32,
                    conv_group: df.cfg.conv_group_size as u32,
                    ld_x: e as u32,
                    ld_dyn: dyn_dim as u32,
                    ld_res: e as u32,
                    ld_out: e as u32,
                    base_offset: (2 * e) as u32,
                    dyn_col_offset: (2 * groups) as u32,
                    add_residual: true,
                    enable_pdl: true,
                },
            )?;

            self.gl_kernels.launch_rms_norm_dual(
                stream,
                self.scratch.df_x,
                layer.ffn_norm,
                self.scratch.df_xn,
                self.scratch.df_xn_bf16,
                b_len as u32,
                e as u32,
                df_eps,
            )?;
            if b_len <= 16 && e.is_multiple_of(64) {
                self.gl_kernels.tree.launch_bf16_small_nt(
                    stream,
                    self.scratch.df_xn_bf16,
                    layer.conv_f,
                    self.scratch.df_dyn,
                    b_len as u32,
                    dyn_dim as u32,
                    e as u32,
                    true,
                )?;
            } else {
                self.gemm.matmul_ex(
                    stream,
                    GemmExOp {
                        m: b_len,
                        n: dyn_dim,
                        k: e,
                        a: self.scratch.df_xn_bf16,
                        b: layer.conv_f,
                        c: self.scratch.df_dyn,
                        d: self.scratch.df_dyn,
                        a_dtype: DType::Bf16,
                        b_dtype: DType::Bf16,
                        c_dtype: DType::F32,
                        d_dtype: DType::F32,
                        trans_a: false,
                        trans_b: true,
                        alpha: 1.0,
                        beta: 0.0,
                        a_scale: None,
                        b_scale: None,
                        d_scale: None,
                    },
                )?;
            }
            self.kernels.dflash2_dyn_conv2(
                stream,
                DFlash2DynConv2Params {
                    x: self.scratch.df_xn,
                    x_dtype: DType::F32,
                    prev_x: 0,
                    base: layer.base_f,
                    dyn_w: self.scratch.df_dyn,
                    dyn_dtype: DType::F32,
                    residual: 0,
                    residual_dtype: DType::F32,
                    out: self.scratch.df_bh,
                    out_dtype: DType::Bf16,
                    total_rows: b_len as u32,
                    block_len: b_len as u32,
                    hidden_size: e as u32,
                    conv_group: df.cfg.conv_group_size as u32,
                    ld_x: e as u32,
                    ld_dyn: dyn_dim as u32,
                    ld_res: e as u32,
                    ld_out: e as u32,
                    base_offset: 0,
                    dyn_col_offset: 0,
                    add_residual: false,
                    enable_pdl: true,
                },
            )?;

            self.gl_kernels.nvfp4_decode_gemv(
                &self.kernels,
                stream,
                NvFp4DecodeGemvParams {
                    x: self.scratch.df_bh,
                    x_dtype: DType::Bf16,
                    w: layer.ffn_gate.w_ptr,
                    w_scale_ptr: 0,
                    w_scale: layer.ffn_gate.scale,
                    y: self.scratch.df_ffn_act,
                    y_dtype: DType::Bf16,
                    scratch: self.scratch.d_gemm_scratch,
                    scratch_bytes: self.scratch.gemm_scratch_bytes,
                    m: b_len as u32,
                    n: df_f as u32,
                    k: e as u32,
                    epilogue: NvFp4Epilogue::SwiGlu {
                        w_up: layer.ffn_up.w_ptr,
                        w_up_scale_ptr: 0,
                        w_up_scale: layer.ffn_up.scale,
                    },
                    enable_pdl: true,
                },
            )?;
            self.gl_kernels.nvfp4_decode_gemv(
                &self.kernels,
                stream,
                NvFp4DecodeGemvParams {
                    x: self.scratch.df_ffn_act,
                    x_dtype: DType::Bf16,
                    w: layer.ffn_down.w_ptr,
                    w_scale_ptr: 0,
                    w_scale: layer.ffn_down.scale,
                    y: self.scratch.df_tmp,
                    y_dtype: DType::F32,
                    scratch: self.scratch.d_gemm_scratch,
                    scratch_bytes: self.scratch.gemm_scratch_bytes,
                    m: b_len as u32,
                    n: e as u32,
                    k: df_f as u32,
                    epilogue: NvFp4Epilogue::Plain,
                    enable_pdl: true,
                },
            )?;

            self.kernels.dflash2_dyn_conv2(
                stream,
                DFlash2DynConv2Params {
                    x: self.scratch.df_tmp,
                    x_dtype: DType::F32,
                    prev_x: 0,
                    base: layer.base_f,
                    dyn_w: self.scratch.df_dyn,
                    dyn_dtype: DType::F32,
                    residual: self.scratch.df_x,
                    residual_dtype: DType::F32,
                    out: self.scratch.df_x,
                    out_dtype: DType::F32,
                    total_rows: b_len as u32,
                    block_len: b_len as u32,
                    hidden_size: e as u32,
                    conv_group: df.cfg.conv_group_size as u32,
                    ld_x: e as u32,
                    ld_dyn: dyn_dim as u32,
                    ld_res: e as u32,
                    ld_out: e as u32,
                    base_offset: (2 * e) as u32,
                    dyn_col_offset: (2 * groups) as u32,
                    add_residual: true,
                    enable_pdl: true,
                },
            )?;
        }

        self.kernels.dflash2_gather_draft_rows(
            stream,
            DFlash2GatherDraftRowsParams {
                block_hidden: self.scratch.df_x,
                in_dtype: DType::F32,
                norm_weight: df.norm,
                out_draft: self.scratch.df_draft_norm_bf16,
                out_dtype: DType::Bf16,
                num_segments: 1,
                block_len: b_len as u32,
                skip_anchor: 1,
                hidden_size: e as u32,
                eps: df_eps,
                enable_pdl: true,
            },
        )?;

        self.gl_kernels.nvfp4_decode_gemv(
            &self.kernels,
            stream,
            NvFp4DecodeGemvParams {
                x: self.scratch.df_draft_norm_bf16,
                x_dtype: DType::Bf16,
                w: self.output.w_ptr,
                w_scale_ptr: 0,
                w_scale: self.output.scale,
                y: self.scratch.d_hraw,
                y_dtype: DType::F32,
                scratch: self.scratch.d_gemm_scratch,
                scratch_bytes: self.scratch.gemm_scratch_bytes,
                m: eff_depth as u32,
                n: self.cfg.vocab_rows as u32,
                k: e as u32,
                epilogue: NvFp4Epilogue::Plain,
                enable_pdl: true,
            },
        )?;

        if eff_depth <= 16 && e.is_multiple_of(64) {
            self.gl_kernels.tree.launch_bf16_small_nt(
                stream,
                self.scratch.df_draft_norm_bf16,
                df.sel_h,
                self.scratch.df_sel_h,
                eff_depth as u32,
                df.cfg.selector_rank as u32,
                e as u32,
                true,
            )?;
        } else {
            self.gemm.matmul_ex(
                stream,
                GemmExOp {
                    m: eff_depth,
                    n: df.cfg.selector_rank,
                    k: e,
                    a: self.scratch.df_draft_norm_bf16,
                    b: df.sel_h,
                    c: self.scratch.df_sel_h,
                    d: self.scratch.df_sel_h,
                    a_dtype: DType::Bf16,
                    b_dtype: DType::Bf16,
                    c_dtype: DType::F32,
                    d_dtype: DType::F32,
                    trans_a: false,
                    trans_b: true,
                    alpha: 1.0,
                    beta: 0.0,
                    a_scale: None,
                    b_scale: None,
                    d_scale: None,
                },
            )?;
        }

        let top_k = df.cfg.selector_top_k.min(GLIMMER_DFLASH_TOP_K_CAP) as u32;
        self.gl_kernels.launch_dflash_top16(
            stream,
            self.scratch.d_hraw,
            self.scratch.df_top_part_max,
            self.scratch.df_top_part_sum,
            self.scratch.df_top_part_ids,
            self.scratch.df_top_part_vals,
            self.scratch.df_top_ids,
            self.scratch.df_top_lps,
            eff_depth as u32,
            self.cfg.vocab_size as u32,
            self.cfg.vocab_rows as u32,
            top_k,
        )?;

        self.gl_kernels.launch_dflash_selector_walk(
            stream,
            self.scratch.df_top_ids,
            self.scratch.df_top_lps,
            self.scratch.df_sel_h,
            df.pred,
            df.succ,
            self.scratch.df_anchors_dev,
            self.scratch.df_pos0_dev,
            self.scratch.df_out_ids,
            self.scratch.df_out_confs,
            0,
            0,
            1,
            eff_depth as u32,
            eff_depth as u32,
            top_k,
            df.cfg.selector_rank as u32,
            self.cfg.vocab_size as u32,
        )?;

        self.gl_kernels.tree.launch_dflash_candidate_tree(
            stream,
            self.scratch.df_top_ids,
            self.scratch.df_top_lps,
            self.scratch.df_sel_h,
            df.pred,
            df.succ,
            self.scratch.df_anchors_dev,
            self.scratch.d_df_tree_pairs,
            self.scratch.d_df_tree_out,
            eff_depth as u32,
            GLIMMER_TREE_MAX_NODES as u32,
            top_k,
            df.cfg.selector_rank as u32,
            self.cfg.vocab_size as u32,
            0.6,
            0.6,
        )
    }

    fn exec_dflash2_at(
        &mut self,
        slot: usize,
        pos0: usize,
        anchor_token: u32,
        eff_depth: usize,
    ) -> Result<(Vec<(u32, f32)>, PendingDraftTree), ModelError> {
        let st = self.rt.compute_stream;
        let min_pos = self.seqs[slot].df_min_pos.min(pos0) as u32;
        self.scratch.df_anchors_mut()[0] = anchor_token;
        self.scratch.df_pos0_mut()[0] = pos0 as u32;
        self.scratch.df_min_pos_mut()[0] = min_pos;
        self.scratch.copy_df_inputs_htod(&self.rt, st)?;

        let graph_depth = self
            .dflash
            .as_ref()
            .map(|d| d.cfg.block_size.saturating_sub(1))
            .unwrap_or(eff_depth)
            .max(eff_depth);
        let key = DFlashDraftGraphKey {
            slot0: slot as u8,
            slot1: None,
            depth: graph_depth as u8,
        };
        if !self.dflash_graphs.contains_key(&key) {
            let graph =
                CapturedGraph::capture(&self.rt, st, CU_STREAM_CAPTURE_MODE_RELAXED, |cap_st| {
                    self.record_dflash2_single_slot(cap_st, slot, graph_depth)
                })?;
            self.dflash_graphs.insert(key, graph);
        }
        self.dflash_graphs.get(&key).unwrap().launch(st)?;

        self.scratch.copy_df_outputs_dtoh(&self.rt, eff_depth, st)?;
        self.rt.blocking_sync_compute()?;

        let desired_nodes = 16usize;
        let room = self
            .max_ctx_cells
            .saturating_sub(pos0)
            .min(self.near_kv_cells.max(1));
        let max_nodes = desired_nodes.min(GLIMMER_MAX_VERIFY_ROWS).min(room.max(1));
        let pad_nodes = if room >= 16 && max_nodes >= 16 {
            16
        } else if room >= 8 && max_nodes >= 8 {
            8
        } else {
            max_nodes
        };
        let suffix_cont = if self.seqs[slot].token_history.len() == pos0 {
            find_suffix_graft_tokens(&self.seqs[slot].token_history, anchor_token, 3)
        } else if let Some(ref la) = self.seqs[slot].lookahead
            && self.seqs[slot].token_history.len() == la.base_pos
            && la.base_pos + la.tokens.len() == pos0
        {
            let mut ext = self.seqs[slot].token_history.clone();
            ext.extend_from_slice(&la.tokens);
            find_suffix_graft_tokens(&ext, anchor_token, 3)
        } else {
            Vec::new()
        };
        let (out, tree) = {
            let draft_ids = self.scratch.df_draft_ids_slice();
            let draft_confs = self.scratch.df_draft_confs_slice();
            let raw_tree = self.scratch.read_df_tree_out();
            let mut pairs = Vec::with_capacity(eff_depth);
            let mut walk_ids = Vec::with_capacity(eff_depth);
            for i in 0..eff_depth {
                walk_ids.push(draft_ids[i]);
                pairs.push((draft_ids[i], draft_confs[i]));
            }
            let tree = build_pending_draft_tree(
                pos0,
                anchor_token,
                &walk_ids,
                &raw_tree,
                max_nodes,
                pad_nodes,
                &suffix_cont,
            );
            (pairs, tree)
        };
        Ok((out, tree))
    }

    pub fn draft_dflash2_slot(
        &mut self,
        slot: usize,
        anchor_token: u32,
        depth: usize,
    ) -> Result<Vec<(u32, f32)>, ModelError> {
        self.ensure_not_demoted()?;
        if slot >= GLIMMER_MAX_BATCH {
            return Err(ModelError::InvalidConfig(format!("invalid slot {slot}")));
        }
        let Some(ref df) = self.dflash else {
            return Ok(Vec::new());
        };
        let b_len = df.cfg.block_size;
        let max_d = b_len.saturating_sub(1);
        self.seqs[slot].pending_tree = None;
        self.seqs[slot].pending_commit = None;

        if depth == 0 || max_d == 0 {
            self.clear_spec_state(slot);
            return Ok(Vec::new());
        }

        let seq_len = self.seqs[slot].seq_len;
        if let Some(la) = self.seqs[slot].lookahead.clone() {
            if la.base_pos == seq_len && !la.tokens.is_empty() && la.tokens[0] == anchor_token {
                let m_extra = la.tokens.len();
                let kv_end = la.kv_end_pos;
                let leaf_bonus = la.picks[m_extra - 1].0;
                if depth < m_extra {
                    return Ok(la.picks[..depth].to_vec());
                }
                if depth == m_extra
                    || kv_end + b_len > self.max_ctx_cells
                    || self.seqs[slot].df_end_pos < kv_end
                {
                    self.seqs[slot].pending_tree = Some(build_single_root_tree(kv_end, leaf_bonus));
                    return Ok(la.picks);
                }
                let rem_depth = (depth - m_extra).min(max_d);
                let t0 = Instant::now();
                self.rt.bind_current_thread()?;
                let (fresh_pairs, fresh_tree) =
                    self.exec_dflash2_at(slot, kv_end, leaf_bonus, rem_depth)?;
                self.seqs[slot].pending_tree = Some(fresh_tree);
                let mut combined = Vec::with_capacity(m_extra + fresh_pairs.len());
                combined.extend_from_slice(&la.picks);
                combined.extend_from_slice(&fresh_pairs);
                self.profile.dflash_draft_ns = self
                    .profile
                    .dflash_draft_ns
                    .saturating_add(t0.elapsed().as_nanos() as u64);
                self.profile.draft_steps = self.profile.draft_steps.saturating_add(1);
                return Ok(combined);
            } else {
                self.clear_spec_state(slot);
            }
        }

        let pos0 = self.seqs[slot].seq_len;
        if pos0 == 0 || self.seqs[slot].df_end_pos < pos0 || pos0 + b_len > self.max_ctx_cells {
            return Ok(Vec::new());
        }
        let eff_depth = depth.min(max_d);
        let t0 = Instant::now();
        self.rt.bind_current_thread()?;
        let (out, tree) = self.exec_dflash2_at(slot, pos0, anchor_token, eff_depth)?;
        self.seqs[slot].pending_tree = Some(tree);
        self.profile.dflash_draft_ns = self
            .profile
            .dflash_draft_ns
            .saturating_add(t0.elapsed().as_nanos() as u64);
        self.profile.draft_steps = self.profile.draft_steps.saturating_add(1);
        Ok(out)
    }

    pub fn commit_dflash_context_host(
        &mut self,
        slot: usize,
        pos0: usize,
        dacc_host: &[f32],
    ) -> Result<(), ModelError> {
        self.ensure_not_demoted()?;
        let e = self.cfg.hidden_size;
        if slot >= GLIMMER_MAX_BATCH || dacc_host.is_empty() || !dacc_host.len().is_multiple_of(e) {
            return Err(ModelError::InvalidConfig(
                "invalid commit_dflash_context_host arguments".to_string(),
            ));
        }
        self.rt.bind_current_thread()?;
        self.clear_spec_state(slot);
        self.seqs[slot].token_history.clear();
        let total_rows = dacc_host.len() / e;
        let st = self.rt.compute_stream;
        let mut c0 = 0usize;
        while c0 < total_rows {
            let rows = (total_rows - c0).min(crate::muse_glimmer::GLIMMER_PREFILL_CHUNK);
            let slice = &dacc_host[c0 * e..(c0 + rows) * e];
            self.rt
                .copy_htod_slice_async(self.scratch.d_dacc, slice, st)?;
            {
                let pos_mut = self.scratch.positions_mut();
                for (r, p) in pos_mut.iter_mut().enumerate().take(rows) {
                    *p = (pos0 + c0 + r) as u32;
                }
            }
            self.scratch.copy_positions_htod(&self.rt, 0, rows, st)?;
            self.commit_dflash_context_rows(
                slot,
                self.scratch.d_dacc,
                self.scratch.d_positions,
                pos0 + c0,
                rows,
            )?;
            self.rt.blocking_sync_compute()?;
            c0 += rows;
        }
        self.seqs[slot].seq_len = pos0 + total_rows;
        Ok(())
    }

    pub fn copy_last_dflash_raw_logits(&self, rows: usize) -> Result<Vec<f32>, ModelError> {
        self.ensure_not_demoted()?;
        let max_rows = self
            .dflash
            .as_ref()
            .map(|d| d.cfg.block_size.saturating_sub(1))
            .unwrap_or(0);
        let eff_rows = rows.min(max_rows);
        let vs = self.cfg.vocab_size;
        let v_rows = self.cfg.vocab_rows;
        if eff_rows == 0 || vs == 0 {
            return Ok(Vec::new());
        }
        self.rt.bind_current_thread()?;
        let mut raw_padded = vec![0.0f32; eff_rows * v_rows];
        self.rt.copy_dtoh_slice_async(
            &mut raw_padded,
            self.scratch.d_hraw,
            self.rt.compute_stream,
        )?;
        self.rt.blocking_sync_compute()?;
        let mut out = Vec::with_capacity(eff_rows * vs);
        for r in 0..eff_rows {
            out.extend_from_slice(&raw_padded[r * v_rows..r * v_rows + vs]);
        }
        Ok(out)
    }
}
