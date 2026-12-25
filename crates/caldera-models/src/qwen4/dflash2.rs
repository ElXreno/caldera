use crate::ModelError;
use crate::common::{TENSOR_ALIGN, align_up};
use crate::qwen4::cpu_ref::Qwen4Config;
use crate::qwen4::loader::{QWEN4_MAX_SLOTS, Qwen4LoadedStorage};
use caldera_cuda::{
    CU_STREAM_CAPTURE_MODE_THREAD_LOCAL, CapturedGraph, CuDevicePtr, CuStream,
    DFlash2BlockAttnParams, DFlash2DynConv2Params, DFlash2GatherDraftRowsParams, DFlash2MaskMode,
    DFlash2QkPrepParams, DFlash2WindowGatherParams, KernelLibrary, Qwen4Bf16GemvParams,
    Qwen4DFlash2CandidatePathParams, Qwen4EmbedQ80Params, Qwen4I8DecodeGemvParams,
    Qwen4LogprobTopkParams, Qwen4Q80GemvParams, SwigluParams,
};
use caldera_hal::DType;

pub struct Qwen4DFlash2Engine<'a> {
    mask_x_ready: bool,
    mask_x_dev: CuDevicePtr,
    draft_graphs: [Option<CapturedGraph<'a>>; QWEN4_MAX_SLOTS],
    draft_pair_graph: Option<CapturedGraph<'a>>,
}

unsafe impl Send for Qwen4DFlash2Engine<'_> {}
unsafe impl Sync for Qwen4DFlash2Engine<'_> {}

impl<'a> Qwen4DFlash2Engine<'a> {
    pub fn new(st: &Qwen4LoadedStorage<'a>, cfg: &Qwen4Config) -> Result<Self, ModelError> {
        let mask_x_dev = if let Some(ref df) = cfg.dflash2 {
            let b_bytes = align_up(df.block * cfg.hidden_size * 4, TENSOR_ALIGN);
            let ptr = st.rt.alloc_bytes(b_bytes)?;
            if let Err(e) = st.rt.memset_async(ptr, 0, b_bytes, st.rt.compute_stream) {
                let _ = st.rt.free_bytes(ptr);
                return Err(ModelError::Cuda(e));
            }
            ptr
        } else {
            0
        };
        Ok(Self {
            mask_x_ready: false,
            mask_x_dev,
            draft_graphs: [None, None],
            draft_pair_graph: None,
        })
    }

    pub fn invalidate_graphs(&mut self) {
        self.draft_graphs = [None, None];
        self.draft_pair_graph = None;
    }

    fn ensure_mask_rows(
        &mut self,
        kl: &KernelLibrary<'a>,
        st: &mut Qwen4LoadedStorage<'a>,
        cfg: &Qwen4Config,
    ) -> Result<(), ModelError> {
        if self.mask_x_ready {
            return Ok(());
        }
        let Some(ref df) = cfg.dflash2 else {
            return Ok(());
        };
        let d1 = df.block.saturating_sub(1);
        if d1 == 0 {
            self.mask_x_ready = true;
            return Ok(());
        }
        let masks = vec![df.mask_token_id; d1];
        let mut mask_bytes = Vec::with_capacity(d1 * 4);
        for m in masks {
            mask_bytes.extend_from_slice(&m.to_le_bytes());
        }
        st.rt.copy_htod_async(
            st.scratch.pos_meta_dev + 64,
            &mask_bytes,
            st.rt.compute_stream,
        )?;
        kl.qwen4_embed_q8_0(
            st.rt.compute_stream,
            Qwen4EmbedQ80Params {
                table_q8_0: st.token_embd_dev,
                token_ids: st.scratch.pos_meta_dev + 64,
                out_emb: self.mask_x_dev + (cfg.hidden_size * 4) as u64,
                out_r_streams: 0,
                token_offset: 0,
                num_tokens: d1 as u32,
                hidden_size: cfg.hidden_size as u32,
                vocab_size: cfg.vocab_size as u32,
                hc_count: 0,
                enable_pdl: true,
            },
        )?;
        self.mask_x_ready = true;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn commit_taps(
        &self,
        kl: &KernelLibrary<'a>,
        st: &mut Qwen4LoadedStorage<'a>,
        cfg: &Qwen4Config,
        slot_idx: usize,
        taps_dev: CuDevicePtr,
        num_rows: usize,
        pos0: usize,
        stream: CuStream,
    ) -> Result<(), ModelError> {
        if num_rows == 0 {
            return Ok(());
        }
        let (Some(df_cfg), Some(df_w)) = (&cfg.dflash2, &st.dflash2) else {
            return Ok(());
        };
        let h = cfg.hidden_size;
        let tap_cols = df_cfg.target_layers.len() * h;
        let kv_dim = df_cfg.kv_heads * df_cfg.head_dim;

        let mut cur = st.scratch.dflash2_work;
        let take = |cur: &mut CuDevicePtr, bytes: usize| -> CuDevicePtr {
            let p = *cur;
            *cur += align_up(bytes, TENSOR_ALIGN) as u64;
            p
        };
        let ctx_raw = take(&mut cur, num_rows * h * 4);
        let ctx_norm = take(&mut cur, num_rows * h * 4);
        let kb = take(&mut cur, num_rows * kv_dim * 4);
        let vb = take(&mut cur, num_rows * kv_dim * 4);

        kl.qwen4_q8_0_gemv(
            stream,
            Qwen4Q80GemvParams {
                x: taps_dev,
                x_dtype: DType::F32,
                w_q8_0: df_w.fc_q8,
                y: ctx_raw,
                y_dtype: DType::F32,
                m: num_rows as u32,
                n: h as u32,
                k: tap_cols as u32,
                enable_pdl: true,
            },
        )?;
        kl.dflash2_window_gather(
            stream,
            DFlash2WindowGatherParams {
                src: ctx_raw,
                src_dtype: DType::F32,
                row_indices: 0,
                norm_weight: df_w.hidden_norm_bf16,
                dst: ctx_norm,
                dst_dtype: DType::F32,
                num_rows: num_rows as u32,
                hidden_size: h as u32,
                src_row_offset: 0,
                src_stride: h as u32,
                dst_col_offset: 0,
                dst_stride: h as u32,
                eps: df_cfg.eps as f32,
                apply_norm: true,
                accumulate: false,
                enable_pdl: true,
            },
        )?;

        let ring_cap = st.slots[slot_idx].dflash2_ring_cap;
        for dl in 0..df_cfg.layers {
            let lw = &df_w.layers[dl];
            let k_ring = st.slots[slot_idx].dflash2_k_rings[dl];
            let v_ring = st.slots[slot_idx].dflash2_v_rings[dl];
            kl.qwen4_q8_0_gemv(
                stream,
                Qwen4Q80GemvParams {
                    x: ctx_norm,
                    x_dtype: DType::F32,
                    w_q8_0: lw.k_proj_q8,
                    y: kb,
                    y_dtype: DType::F32,
                    m: num_rows as u32,
                    n: kv_dim as u32,
                    k: h as u32,
                    enable_pdl: true,
                },
            )?;
            kl.qwen4_q8_0_gemv(
                stream,
                Qwen4Q80GemvParams {
                    x: ctx_norm,
                    x_dtype: DType::F32,
                    w_q8_0: lw.v_proj_q8,
                    y: vb,
                    y_dtype: DType::F32,
                    m: num_rows as u32,
                    n: kv_dim as u32,
                    k: h as u32,
                    enable_pdl: true,
                },
            )?;
            kl.dflash2_qk_prep(
                stream,
                DFlash2QkPrepParams {
                    q_in: 0,
                    q_in_dtype: DType::F32,
                    k_in: kb,
                    v_in: vb,
                    kv_in_dtype: DType::F32,
                    k_add: 0,
                    v_add: 0,
                    kv_add_dtype: DType::F32,
                    q_norm: 0,
                    k_norm: lw.k_norm_bf16,
                    inv_freq: 0,
                    pos0_dev: 0,
                    positions: 0,
                    q_out: 0,
                    q_out_dtype: DType::F32,
                    k_cache: k_ring,
                    v_cache: v_ring,
                    num_segments: 1,
                    block_len: num_rows as u32,
                    num_q_heads: 0,
                    num_kv_heads: df_cfg.kv_heads as u32,
                    head_dim: df_cfg.head_dim as u32,
                    rotary_dim: df_cfg.head_dim as u32,
                    q_in_stride: 0,
                    k_in_stride: kv_dim as u32,
                    v_in_stride: kv_dim as u32,
                    ring_cap,
                    seg_kv_cell_stride: ring_cap as u64,
                    default_pos0: pos0 as u32,
                    eps: df_cfg.eps as f32,
                    rope_theta: df_cfg.rope_theta as f32,
                    mscale: 1.0,
                    enable_pdl: true,
                },
            )?;
        }
        if st.slots[slot_idx].seq_len == 0 {
            st.slots[slot_idx].dflash2_min_pos = pos0;
        } else {
            st.slots[slot_idx].dflash2_min_pos = st.slots[slot_idx].dflash2_min_pos.min(pos0);
        }
        Ok(())
    }

    fn emit_draft_step(
        &self,
        kl: &KernelLibrary<'a>,
        st: &Qwen4LoadedStorage<'a>,
        cfg: &Qwen4Config,
        slot_idx: usize,
        stream: CuStream,
    ) -> Result<(), ModelError> {
        let df_cfg = cfg.dflash2.as_ref().unwrap();
        let df_w = st.dflash2.as_ref().unwrap();
        let b = df_cfg.block;
        let d1 = b - 1;
        let h = cfg.hidden_size;
        let q_dim = df_cfg.heads * df_cfg.head_dim;
        let kv_dim = df_cfg.kv_heads * df_cfg.head_dim;
        let ff = df_cfg.ff_size;
        let groups = h / df_cfg.conv_group;
        let eps = df_cfg.eps as f32;

        let anchor_dev = st.scratch.pos_meta_dev;
        let pos0_dev = st.scratch.pos_meta_dev + 4;
        let min_pos_dev = st.scratch.pos_meta_dev + 8;

        let mut cur = st.scratch.dflash2_work;
        let take = |cur: &mut CuDevicePtr, bytes: usize| -> CuDevicePtr {
            let p = *cur;
            *cur += align_up(bytes, TENSOR_ALIGN) as u64;
            p
        };
        let x_buf = take(&mut cur, b * h * 4);
        let xn_buf = take(&mut cur, b * h * 4);
        let act_buf = take(&mut cur, b * h.max(ff) * 4);
        let tmp_buf = take(&mut cur, b * h * 4);
        let dyn_buf = take(&mut cur, b * 4 * groups * 4);
        let q_buf = take(&mut cur, b * q_dim * 4);
        let qo_buf = take(&mut cur, b * q_dim * 4);
        let kb_buf = take(&mut cur, b * kv_dim * 4);
        let vb_buf = take(&mut cur, b * kv_dim * 4);
        let g_buf = take(&mut cur, b * ff * 4);
        let u_buf = take(&mut cur, b * ff * 4);
        let draft_norm_buf = take(&mut cur, d1 * h * 4);
        let logits_buf = take(&mut cur, d1 * cfg.vocab_size * 4);
        let lp_stride = (2 + 2 * df_cfg.top_k) as u32;
        let lp_buf = take(&mut cur, d1 * (lp_stride as usize) * 4);
        let sel_h_buf = take(&mut cur, d1 * df_cfg.rank * 4);

        st.rt.copy_dtod_async(
            x_buf + (h * 4) as u64,
            self.mask_x_dev + (h * 4) as u64,
            d1 * h * 4,
            stream,
        )?;
        kl.qwen4_embed_q8_0(
            stream,
            Qwen4EmbedQ80Params {
                table_q8_0: st.token_embd_dev,
                token_ids: anchor_dev,
                out_emb: x_buf,
                out_r_streams: 0,
                token_offset: 0,
                num_tokens: 1,
                hidden_size: h as u32,
                vocab_size: cfg.vocab_size as u32,
                hc_count: 0,
                enable_pdl: true,
            },
        )?;

        let ring_cap = st.slots[slot_idx].dflash2_ring_cap;
        let mask_mode = if df_cfg.causal {
            DFlash2MaskMode::Causal
        } else {
            DFlash2MaskMode::BlockBidirectional
        };

        for dl in 0..df_cfg.layers {
            let lw = &df_w.layers[dl];
            let k_ring = st.slots[slot_idx].dflash2_k_rings[dl];
            let v_ring = st.slots[slot_idx].dflash2_v_rings[dl];

            kl.dflash2_window_gather(
                stream,
                DFlash2WindowGatherParams {
                    src: x_buf,
                    src_dtype: DType::F32,
                    row_indices: 0,
                    norm_weight: lw.attn_norm_bf16,
                    dst: xn_buf,
                    dst_dtype: DType::F32,
                    num_rows: b as u32,
                    hidden_size: h as u32,
                    src_row_offset: 0,
                    src_stride: h as u32,
                    dst_col_offset: 0,
                    dst_stride: h as u32,
                    eps,
                    apply_norm: true,
                    accumulate: false,
                    enable_pdl: true,
                },
            )?;
            kl.qwen4_bf16_gemv(
                stream,
                Qwen4Bf16GemvParams {
                    x: xn_buf,
                    x_dtype: DType::F32,
                    w_bf16: lw.attn_conv_proj_bf16,
                    y: dyn_buf,
                    y_dtype: DType::F32,
                    m: b as u32,
                    n: (4 * groups) as u32,
                    k: h as u32,
                    enable_pdl: true,
                },
            )?;
            kl.dflash2_dyn_conv2(
                stream,
                DFlash2DynConv2Params {
                    x: xn_buf,
                    x_dtype: DType::F32,
                    prev_x: 0,
                    base: lw.attn_conv_base_bf16,
                    dyn_w: dyn_buf,
                    dyn_dtype: DType::F32,
                    residual: 0,
                    residual_dtype: DType::F32,
                    out: act_buf,
                    out_dtype: DType::F32,
                    total_rows: b as u32,
                    block_len: b as u32,
                    hidden_size: h as u32,
                    conv_group: df_cfg.conv_group as u32,
                    ld_x: h as u32,
                    ld_dyn: (4 * groups) as u32,
                    ld_res: h as u32,
                    ld_out: h as u32,
                    base_offset: 0,
                    dyn_col_offset: 0,
                    add_residual: false,
                    enable_pdl: true,
                },
            )?;
            kl.qwen4_q8_0_gemv(
                stream,
                Qwen4Q80GemvParams {
                    x: act_buf,
                    x_dtype: DType::F32,
                    w_q8_0: lw.q_proj_q8,
                    y: q_buf,
                    y_dtype: DType::F32,
                    m: b as u32,
                    n: q_dim as u32,
                    k: h as u32,
                    enable_pdl: true,
                },
            )?;
            kl.qwen4_q8_0_gemv(
                stream,
                Qwen4Q80GemvParams {
                    x: act_buf,
                    x_dtype: DType::F32,
                    w_q8_0: lw.k_proj_q8,
                    y: kb_buf,
                    y_dtype: DType::F32,
                    m: b as u32,
                    n: kv_dim as u32,
                    k: h as u32,
                    enable_pdl: true,
                },
            )?;
            kl.qwen4_q8_0_gemv(
                stream,
                Qwen4Q80GemvParams {
                    x: act_buf,
                    x_dtype: DType::F32,
                    w_q8_0: lw.v_proj_q8,
                    y: vb_buf,
                    y_dtype: DType::F32,
                    m: b as u32,
                    n: kv_dim as u32,
                    k: h as u32,
                    enable_pdl: true,
                },
            )?;
            kl.dflash2_qk_prep(
                stream,
                DFlash2QkPrepParams {
                    q_in: q_buf,
                    q_in_dtype: DType::F32,
                    k_in: kb_buf,
                    v_in: vb_buf,
                    kv_in_dtype: DType::F32,
                    k_add: 0,
                    v_add: 0,
                    kv_add_dtype: DType::F32,
                    q_norm: lw.q_norm_bf16,
                    k_norm: lw.k_norm_bf16,
                    inv_freq: 0,
                    pos0_dev,
                    positions: 0,
                    q_out: qo_buf,
                    q_out_dtype: DType::F32,
                    k_cache: k_ring,
                    v_cache: v_ring,
                    num_segments: 1,
                    block_len: b as u32,
                    num_q_heads: df_cfg.heads as u32,
                    num_kv_heads: df_cfg.kv_heads as u32,
                    head_dim: df_cfg.head_dim as u32,
                    rotary_dim: df_cfg.head_dim as u32,
                    q_in_stride: q_dim as u32,
                    k_in_stride: kv_dim as u32,
                    v_in_stride: kv_dim as u32,
                    ring_cap,
                    seg_kv_cell_stride: ring_cap as u64,
                    default_pos0: 0,
                    eps,
                    rope_theta: df_cfg.rope_theta as f32,
                    mscale: 1.0,
                    enable_pdl: true,
                },
            )?;
            kl.dflash2_block_attn(
                stream,
                DFlash2BlockAttnParams {
                    q: qo_buf,
                    q_dtype: DType::F32,
                    k_cache: k_ring,
                    v_cache: v_ring,
                    pos0_dev,
                    min_pos_dev,
                    intra_mask_dev: 0,
                    gate: 0,
                    gate_dtype: DType::F32,
                    out: act_buf,
                    out_dtype: DType::F32,
                    num_segments: 1,
                    block_len: b as u32,
                    num_q_heads: df_cfg.heads as u32,
                    num_kv_heads: df_cfg.kv_heads as u32,
                    head_dim: df_cfg.head_dim as u32,
                    q_stride: q_dim as u32,
                    gate_stride: 0,
                    ring_cap,
                    seg_kv_cell_stride: ring_cap as u64,
                    window: df_cfg.window as u32,
                    default_pos0: 0,
                    default_min_pos: 0,
                    scale: 1.0 / (df_cfg.head_dim as f32).sqrt(),
                    mask_mode,
                    mask_per_segment: false,
                    shared_block_window: true,
                    enable_pdl: true,
                },
            )?;
            kl.qwen4_q8_0_gemv(
                stream,
                Qwen4Q80GemvParams {
                    x: act_buf,
                    x_dtype: DType::F32,
                    w_q8_0: lw.o_proj_q8,
                    y: tmp_buf,
                    y_dtype: DType::F32,
                    m: b as u32,
                    n: h as u32,
                    k: q_dim as u32,
                    enable_pdl: true,
                },
            )?;
            kl.dflash2_dyn_conv2(
                stream,
                DFlash2DynConv2Params {
                    x: tmp_buf,
                    x_dtype: DType::F32,
                    prev_x: 0,
                    base: lw.attn_conv_base_bf16,
                    dyn_w: dyn_buf,
                    dyn_dtype: DType::F32,
                    residual: x_buf,
                    residual_dtype: DType::F32,
                    out: x_buf,
                    out_dtype: DType::F32,
                    total_rows: b as u32,
                    block_len: b as u32,
                    hidden_size: h as u32,
                    conv_group: df_cfg.conv_group as u32,
                    ld_x: h as u32,
                    ld_dyn: (4 * groups) as u32,
                    ld_res: h as u32,
                    ld_out: h as u32,
                    base_offset: (2 * h) as u32,
                    dyn_col_offset: (2 * groups) as u32,
                    add_residual: true,
                    enable_pdl: true,
                },
            )?;

            kl.dflash2_window_gather(
                stream,
                DFlash2WindowGatherParams {
                    src: x_buf,
                    src_dtype: DType::F32,
                    row_indices: 0,
                    norm_weight: lw.post_norm_bf16,
                    dst: xn_buf,
                    dst_dtype: DType::F32,
                    num_rows: b as u32,
                    hidden_size: h as u32,
                    src_row_offset: 0,
                    src_stride: h as u32,
                    dst_col_offset: 0,
                    dst_stride: h as u32,
                    eps,
                    apply_norm: true,
                    accumulate: false,
                    enable_pdl: true,
                },
            )?;
            kl.qwen4_bf16_gemv(
                stream,
                Qwen4Bf16GemvParams {
                    x: xn_buf,
                    x_dtype: DType::F32,
                    w_bf16: lw.mlp_conv_proj_bf16,
                    y: dyn_buf,
                    y_dtype: DType::F32,
                    m: b as u32,
                    n: (4 * groups) as u32,
                    k: h as u32,
                    enable_pdl: true,
                },
            )?;
            kl.dflash2_dyn_conv2(
                stream,
                DFlash2DynConv2Params {
                    x: xn_buf,
                    x_dtype: DType::F32,
                    prev_x: 0,
                    base: lw.mlp_conv_base_bf16,
                    dyn_w: dyn_buf,
                    dyn_dtype: DType::F32,
                    residual: 0,
                    residual_dtype: DType::F32,
                    out: act_buf,
                    out_dtype: DType::F32,
                    total_rows: b as u32,
                    block_len: b as u32,
                    hidden_size: h as u32,
                    conv_group: df_cfg.conv_group as u32,
                    ld_x: h as u32,
                    ld_dyn: (4 * groups) as u32,
                    ld_res: h as u32,
                    ld_out: h as u32,
                    base_offset: 0,
                    dyn_col_offset: 0,
                    add_residual: false,
                    enable_pdl: true,
                },
            )?;
            kl.qwen4_q8_0_gemv(
                stream,
                Qwen4Q80GemvParams {
                    x: act_buf,
                    x_dtype: DType::F32,
                    w_q8_0: lw.gate_proj_q8,
                    y: g_buf,
                    y_dtype: DType::F32,
                    m: b as u32,
                    n: ff as u32,
                    k: h as u32,
                    enable_pdl: true,
                },
            )?;
            kl.qwen4_q8_0_gemv(
                stream,
                Qwen4Q80GemvParams {
                    x: act_buf,
                    x_dtype: DType::F32,
                    w_q8_0: lw.up_proj_q8,
                    y: u_buf,
                    y_dtype: DType::F32,
                    m: b as u32,
                    n: ff as u32,
                    k: h as u32,
                    enable_pdl: true,
                },
            )?;
            kl.swiglu(
                stream,
                SwigluParams {
                    gate: g_buf,
                    up: u_buf,
                    out: act_buf,
                    n: (b * ff) as u32,
                    dtype: DType::F32,
                    enable_pdl: true,
                },
            )?;
            kl.qwen4_q8_0_gemv(
                stream,
                Qwen4Q80GemvParams {
                    x: act_buf,
                    x_dtype: DType::F32,
                    w_q8_0: lw.down_proj_q8,
                    y: tmp_buf,
                    y_dtype: DType::F32,
                    m: b as u32,
                    n: h as u32,
                    k: ff as u32,
                    enable_pdl: true,
                },
            )?;
            kl.dflash2_dyn_conv2(
                stream,
                DFlash2DynConv2Params {
                    x: tmp_buf,
                    x_dtype: DType::F32,
                    prev_x: 0,
                    base: lw.mlp_conv_base_bf16,
                    dyn_w: dyn_buf,
                    dyn_dtype: DType::F32,
                    residual: x_buf,
                    residual_dtype: DType::F32,
                    out: x_buf,
                    out_dtype: DType::F32,
                    total_rows: b as u32,
                    block_len: b as u32,
                    hidden_size: h as u32,
                    conv_group: df_cfg.conv_group as u32,
                    ld_x: h as u32,
                    ld_dyn: (4 * groups) as u32,
                    ld_res: h as u32,
                    ld_out: h as u32,
                    base_offset: (2 * h) as u32,
                    dyn_col_offset: (2 * groups) as u32,
                    add_residual: true,
                    enable_pdl: true,
                },
            )?;
        }

        kl.dflash2_gather_draft_rows(
            stream,
            DFlash2GatherDraftRowsParams {
                block_hidden: x_buf,
                in_dtype: DType::F32,
                norm_weight: df_w.final_norm_bf16,
                out_draft: draft_norm_buf,
                out_dtype: DType::F32,
                num_segments: 1,
                block_len: b as u32,
                skip_anchor: 1,
                hidden_size: h as u32,
                eps,
                enable_pdl: true,
            },
        )?;
        kl.qwen4_i8_decode_gemv(
            stream,
            Qwen4I8DecodeGemvParams {
                x: draft_norm_buf,
                x_dtype: DType::F32,
                qx: 0,
                a_scale: 0,
                a_scale_stride: 0,
                w_codes: st.head_i8.codes,
                w_scale: st.head_i8.scales,
                y: logits_buf,
                y_dtype: DType::F32,
                scratch: st.scratch.i8_scratch,
                scratch_bytes: st.scratch.i8_scratch_bytes,
                m: d1 as u32,
                n: st.head_i8.out_dim,
                k: st.head_i8.in_dim,
                enable_pdl: true,
            },
        )?;
        kl.qwen4_logprob_topk16(
            stream,
            Qwen4LogprobTopkParams {
                logits: logits_buf,
                lp_rows_out: lp_buf,
                scratch: st.scratch.i8_scratch,
                scratch_bytes: st.scratch.i8_scratch_bytes,
                num_rows: d1 as u32,
                vocab_size: cfg.vocab_size as u32,
                top_k: df_cfg.top_k as u32,
                lp_stride,
                enable_pdl: true,
            },
        )?;
        kl.qwen4_bf16_gemv(
            stream,
            Qwen4Bf16GemvParams {
                x: draft_norm_buf,
                x_dtype: DType::F32,
                w_bf16: df_w.sel_proj_bf16,
                y: sel_h_buf,
                y_dtype: DType::F32,
                m: d1 as u32,
                n: df_cfg.rank as u32,
                k: h as u32,
                enable_pdl: true,
            },
        )?;
        kl.qwen4_dflash2_candidate_path(
            stream,
            Qwen4DFlash2CandidatePathParams {
                lp_rows: lp_buf,
                lp_stride,
                top_k: df_cfg.top_k as u32,
                h_proj: sel_h_buf,
                pred_codebook: df_w.pred_codebook_dev,
                succ_codebook: df_w.succ_codebook_dev,
                rank: df_cfg.rank as u32,
                anchor_dev,
                default_anchor: 0,
                num_draft: d1 as u32,
                out_ids: st.scratch.dflash2_draft_ids_dev,
                out_conf: st.scratch.dflash2_draft_conf_dev,
                enable_pdl: true,
            },
        )?;
        Ok(())
    }

    pub fn draft(
        &mut self,
        kl: &KernelLibrary<'a>,
        st: &mut Qwen4LoadedStorage<'a>,
        cfg: &Qwen4Config,
        slot_idx: usize,
        anchor: u32,
        pos0: usize,
    ) -> Result<(Vec<u32>, Vec<f32>), ModelError> {
        let Some(ref df_cfg) = cfg.dflash2 else {
            return Ok((Vec::new(), Vec::new()));
        };
        let d1 = df_cfg.block.saturating_sub(1);
        if d1 == 0 || st.dflash2.is_none() {
            return Ok((Vec::new(), Vec::new()));
        }
        self.ensure_mask_rows(kl, st, cfg)?;

        let min_pos = st.slots[slot_idx].dflash2_min_pos.min(pos0) as u32;
        let meta_words = [anchor, pos0 as u32, min_pos];
        let mut meta_bytes = [0u8; 12];
        for (i, w) in meta_words.iter().enumerate() {
            meta_bytes[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        st.rt
            .copy_htod_async(st.scratch.pos_meta_dev, &meta_bytes, st.rt.compute_stream)?;

        if self.draft_graphs[slot_idx].is_none() {
            let cap_stream = st.rt.create_stream()?;
            let res = CapturedGraph::capture(
                st.rt,
                cap_stream,
                CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                |s| {
                    self.emit_draft_step(kl, st, cfg, slot_idx, s)
                        .map_err(|e| match e {
                            ModelError::Cuda(ce) => ce,
                            other => caldera_cuda::CudaError::InvalidArg(other.to_string()),
                        })
                },
            );
            let _ = st.rt.destroy_stream(cap_stream);
            self.draft_graphs[slot_idx] = Some(res?);
        }
        self.draft_graphs[slot_idx]
            .as_ref()
            .unwrap()
            .launch(st.rt.compute_stream)?;

        let out_ptr = st.scratch.pinned_host_ptr;
        unsafe {
            st.rt.copy_dtoh_raw_async(
                out_ptr,
                st.scratch.dflash2_draft_ids_dev,
                d1 * 4,
                st.rt.compute_stream,
            )?;
            st.rt.copy_dtoh_raw_async(
                out_ptr.add(d1 * 4),
                st.scratch.dflash2_draft_conf_dev,
                d1 * 4,
                st.rt.compute_stream,
            )?;
        }
        st.rt.blocking_sync_compute()?;

        let mut ids = Vec::with_capacity(d1);
        let mut conf = Vec::with_capacity(d1);
        unsafe {
            for i in 0..d1 {
                let mut b = [0u8; 4];
                std::ptr::copy_nonoverlapping(out_ptr.add(i * 4), b.as_mut_ptr(), 4);
                ids.push(u32::from_le_bytes(b));
                std::ptr::copy_nonoverlapping(out_ptr.add((d1 + i) * 4), b.as_mut_ptr(), 4);
                conf.push(f32::from_le_bytes(b));
            }
        }
        Ok((ids, conf))
    }

    fn emit_draft_pair_step(
        &self,
        kl: &KernelLibrary<'a>,
        st: &Qwen4LoadedStorage<'a>,
        cfg: &Qwen4Config,
        stream: CuStream,
    ) -> Result<(), ModelError> {
        let df_cfg = cfg.dflash2.as_ref().unwrap();
        let df_w = st.dflash2.as_ref().unwrap();
        let b = df_cfg.block;
        let b2 = 2 * b;
        let d1 = b - 1;
        let d2 = 2 * d1;
        let h = cfg.hidden_size;
        let q_dim = df_cfg.heads * df_cfg.head_dim;
        let kv_dim = df_cfg.kv_heads * df_cfg.head_dim;
        let ff = df_cfg.ff_size;
        let groups = h / df_cfg.conv_group;
        let eps = df_cfg.eps as f32;

        let anchor_devs = [st.scratch.pos_meta_dev, st.scratch.pos_meta_dev + 12];
        let pos0_devs = [st.scratch.pos_meta_dev + 4, st.scratch.pos_meta_dev + 16];
        let min_pos_devs = [st.scratch.pos_meta_dev + 8, st.scratch.pos_meta_dev + 20];

        let mut cur = st.scratch.dflash2_work;
        let take = |cur: &mut CuDevicePtr, bytes: usize| -> CuDevicePtr {
            let p = *cur;
            *cur += align_up(bytes, TENSOR_ALIGN) as u64;
            p
        };
        let x_buf = take(&mut cur, b2 * h * 4);
        let xn_buf = take(&mut cur, b2 * h * 4);
        let act_buf = take(&mut cur, b2 * h.max(ff) * 4);
        let tmp_buf = take(&mut cur, b2 * h * 4);
        let dyn_buf = take(&mut cur, b2 * 4 * groups * 4);
        let q_buf = take(&mut cur, b2 * q_dim * 4);
        let qo_buf = take(&mut cur, b2 * q_dim * 4);
        let kb_buf = take(&mut cur, b2 * kv_dim * 4);
        let vb_buf = take(&mut cur, b2 * kv_dim * 4);
        let g_buf = take(&mut cur, b2 * ff * 4);
        let u_buf = take(&mut cur, b2 * ff * 4);
        let draft_norm_buf = take(&mut cur, d2 * h * 4);
        let logits_buf = take(&mut cur, d2 * cfg.vocab_size * 4);
        let lp_stride = (2 + 2 * df_cfg.top_k) as u32;
        let lp_buf = take(&mut cur, d2 * (lp_stride as usize) * 4);
        let sel_h_buf = take(&mut cur, d2 * df_cfg.rank * 4);

        for (s, &anchor_dev) in anchor_devs.iter().enumerate() {
            let seg_x = x_buf + (s * b * h * 4) as u64;
            st.rt.copy_dtod_async(
                seg_x + (h * 4) as u64,
                self.mask_x_dev + (h * 4) as u64,
                d1 * h * 4,
                stream,
            )?;
            kl.qwen4_embed_q8_0(
                stream,
                Qwen4EmbedQ80Params {
                    table_q8_0: st.token_embd_dev,
                    token_ids: anchor_dev,
                    out_emb: seg_x,
                    out_r_streams: 0,
                    token_offset: 0,
                    num_tokens: 1,
                    hidden_size: h as u32,
                    vocab_size: cfg.vocab_size as u32,
                    hc_count: 0,
                    enable_pdl: true,
                },
            )?;
        }

        let mask_mode = if df_cfg.causal {
            DFlash2MaskMode::Causal
        } else {
            DFlash2MaskMode::BlockBidirectional
        };

        for dl in 0..df_cfg.layers {
            let lw = &df_w.layers[dl];
            kl.dflash2_window_gather(
                stream,
                DFlash2WindowGatherParams {
                    src: x_buf,
                    src_dtype: DType::F32,
                    row_indices: 0,
                    norm_weight: lw.attn_norm_bf16,
                    dst: xn_buf,
                    dst_dtype: DType::F32,
                    num_rows: b2 as u32,
                    hidden_size: h as u32,
                    src_row_offset: 0,
                    src_stride: h as u32,
                    dst_col_offset: 0,
                    dst_stride: h as u32,
                    eps,
                    apply_norm: true,
                    accumulate: false,
                    enable_pdl: true,
                },
            )?;
            kl.qwen4_bf16_gemv(
                stream,
                Qwen4Bf16GemvParams {
                    x: xn_buf,
                    x_dtype: DType::F32,
                    w_bf16: lw.attn_conv_proj_bf16,
                    y: dyn_buf,
                    y_dtype: DType::F32,
                    m: b2 as u32,
                    n: (4 * groups) as u32,
                    k: h as u32,
                    enable_pdl: true,
                },
            )?;
            kl.dflash2_dyn_conv2(
                stream,
                DFlash2DynConv2Params {
                    x: xn_buf,
                    x_dtype: DType::F32,
                    prev_x: 0,
                    base: lw.attn_conv_base_bf16,
                    dyn_w: dyn_buf,
                    dyn_dtype: DType::F32,
                    residual: 0,
                    residual_dtype: DType::F32,
                    out: act_buf,
                    out_dtype: DType::F32,
                    total_rows: b2 as u32,
                    block_len: b as u32,
                    hidden_size: h as u32,
                    conv_group: df_cfg.conv_group as u32,
                    ld_x: h as u32,
                    ld_dyn: (4 * groups) as u32,
                    ld_res: h as u32,
                    ld_out: h as u32,
                    base_offset: 0,
                    dyn_col_offset: 0,
                    add_residual: false,
                    enable_pdl: true,
                },
            )?;
            kl.qwen4_q8_0_gemv(
                stream,
                Qwen4Q80GemvParams {
                    x: act_buf,
                    x_dtype: DType::F32,
                    w_q8_0: lw.q_proj_q8,
                    y: q_buf,
                    y_dtype: DType::F32,
                    m: b2 as u32,
                    n: q_dim as u32,
                    k: h as u32,
                    enable_pdl: true,
                },
            )?;
            kl.qwen4_q8_0_gemv(
                stream,
                Qwen4Q80GemvParams {
                    x: act_buf,
                    x_dtype: DType::F32,
                    w_q8_0: lw.k_proj_q8,
                    y: kb_buf,
                    y_dtype: DType::F32,
                    m: b2 as u32,
                    n: kv_dim as u32,
                    k: h as u32,
                    enable_pdl: true,
                },
            )?;
            kl.qwen4_q8_0_gemv(
                stream,
                Qwen4Q80GemvParams {
                    x: act_buf,
                    x_dtype: DType::F32,
                    w_q8_0: lw.v_proj_q8,
                    y: vb_buf,
                    y_dtype: DType::F32,
                    m: b2 as u32,
                    n: kv_dim as u32,
                    k: h as u32,
                    enable_pdl: true,
                },
            )?;
            for s in 0..2usize {
                let ring_cap = st.slots[s].dflash2_ring_cap;
                let k_ring = st.slots[s].dflash2_k_rings[dl];
                let v_ring = st.slots[s].dflash2_v_rings[dl];
                let q_off = (s * b * q_dim * 4) as u64;
                let kv_off = (s * b * kv_dim * 4) as u64;
                kl.dflash2_qk_prep(
                    stream,
                    DFlash2QkPrepParams {
                        q_in: q_buf + q_off,
                        q_in_dtype: DType::F32,
                        k_in: kb_buf + kv_off,
                        v_in: vb_buf + kv_off,
                        kv_in_dtype: DType::F32,
                        k_add: 0,
                        v_add: 0,
                        kv_add_dtype: DType::F32,
                        q_norm: lw.q_norm_bf16,
                        k_norm: lw.k_norm_bf16,
                        inv_freq: 0,
                        pos0_dev: pos0_devs[s],
                        positions: 0,
                        q_out: qo_buf + q_off,
                        q_out_dtype: DType::F32,
                        k_cache: k_ring,
                        v_cache: v_ring,
                        num_segments: 1,
                        block_len: b as u32,
                        num_q_heads: df_cfg.heads as u32,
                        num_kv_heads: df_cfg.kv_heads as u32,
                        head_dim: df_cfg.head_dim as u32,
                        rotary_dim: df_cfg.head_dim as u32,
                        q_in_stride: q_dim as u32,
                        k_in_stride: kv_dim as u32,
                        v_in_stride: kv_dim as u32,
                        ring_cap,
                        seg_kv_cell_stride: ring_cap as u64,
                        default_pos0: 0,
                        eps,
                        rope_theta: df_cfg.rope_theta as f32,
                        mscale: 1.0,
                        enable_pdl: true,
                    },
                )?;
                kl.dflash2_block_attn(
                    stream,
                    DFlash2BlockAttnParams {
                        q: qo_buf + q_off,
                        q_dtype: DType::F32,
                        k_cache: k_ring,
                        v_cache: v_ring,
                        pos0_dev: pos0_devs[s],
                        min_pos_dev: min_pos_devs[s],
                        intra_mask_dev: 0,
                        gate: 0,
                        gate_dtype: DType::F32,
                        out: act_buf + q_off,
                        out_dtype: DType::F32,
                        num_segments: 1,
                        block_len: b as u32,
                        num_q_heads: df_cfg.heads as u32,
                        num_kv_heads: df_cfg.kv_heads as u32,
                        head_dim: df_cfg.head_dim as u32,
                        q_stride: q_dim as u32,
                        gate_stride: 0,
                        ring_cap,
                        seg_kv_cell_stride: ring_cap as u64,
                        window: df_cfg.window as u32,
                        default_pos0: 0,
                        default_min_pos: 0,
                        scale: 1.0 / (df_cfg.head_dim as f32).sqrt(),
                        mask_mode,
                        mask_per_segment: false,
                        shared_block_window: true,
                        enable_pdl: true,
                    },
                )?;
            }
            kl.qwen4_q8_0_gemv(
                stream,
                Qwen4Q80GemvParams {
                    x: act_buf,
                    x_dtype: DType::F32,
                    w_q8_0: lw.o_proj_q8,
                    y: tmp_buf,
                    y_dtype: DType::F32,
                    m: b2 as u32,
                    n: h as u32,
                    k: q_dim as u32,
                    enable_pdl: true,
                },
            )?;
            kl.dflash2_dyn_conv2(
                stream,
                DFlash2DynConv2Params {
                    x: tmp_buf,
                    x_dtype: DType::F32,
                    prev_x: 0,
                    base: lw.attn_conv_base_bf16,
                    dyn_w: dyn_buf,
                    dyn_dtype: DType::F32,
                    residual: x_buf,
                    residual_dtype: DType::F32,
                    out: x_buf,
                    out_dtype: DType::F32,
                    total_rows: b2 as u32,
                    block_len: b as u32,
                    hidden_size: h as u32,
                    conv_group: df_cfg.conv_group as u32,
                    ld_x: h as u32,
                    ld_dyn: (4 * groups) as u32,
                    ld_res: h as u32,
                    ld_out: h as u32,
                    base_offset: (2 * h) as u32,
                    dyn_col_offset: (2 * groups) as u32,
                    add_residual: true,
                    enable_pdl: true,
                },
            )?;

            kl.dflash2_window_gather(
                stream,
                DFlash2WindowGatherParams {
                    src: x_buf,
                    src_dtype: DType::F32,
                    row_indices: 0,
                    norm_weight: lw.post_norm_bf16,
                    dst: xn_buf,
                    dst_dtype: DType::F32,
                    num_rows: b2 as u32,
                    hidden_size: h as u32,
                    src_row_offset: 0,
                    src_stride: h as u32,
                    dst_col_offset: 0,
                    dst_stride: h as u32,
                    eps,
                    apply_norm: true,
                    accumulate: false,
                    enable_pdl: true,
                },
            )?;
            kl.qwen4_bf16_gemv(
                stream,
                Qwen4Bf16GemvParams {
                    x: xn_buf,
                    x_dtype: DType::F32,
                    w_bf16: lw.mlp_conv_proj_bf16,
                    y: dyn_buf,
                    y_dtype: DType::F32,
                    m: b2 as u32,
                    n: (4 * groups) as u32,
                    k: h as u32,
                    enable_pdl: true,
                },
            )?;
            kl.dflash2_dyn_conv2(
                stream,
                DFlash2DynConv2Params {
                    x: xn_buf,
                    x_dtype: DType::F32,
                    prev_x: 0,
                    base: lw.mlp_conv_base_bf16,
                    dyn_w: dyn_buf,
                    dyn_dtype: DType::F32,
                    residual: 0,
                    residual_dtype: DType::F32,
                    out: act_buf,
                    out_dtype: DType::F32,
                    total_rows: b2 as u32,
                    block_len: b as u32,
                    hidden_size: h as u32,
                    conv_group: df_cfg.conv_group as u32,
                    ld_x: h as u32,
                    ld_dyn: (4 * groups) as u32,
                    ld_res: h as u32,
                    ld_out: h as u32,
                    base_offset: 0,
                    dyn_col_offset: 0,
                    add_residual: false,
                    enable_pdl: true,
                },
            )?;
            kl.qwen4_q8_0_gemv(
                stream,
                Qwen4Q80GemvParams {
                    x: act_buf,
                    x_dtype: DType::F32,
                    w_q8_0: lw.gate_proj_q8,
                    y: g_buf,
                    y_dtype: DType::F32,
                    m: b2 as u32,
                    n: ff as u32,
                    k: h as u32,
                    enable_pdl: true,
                },
            )?;
            kl.qwen4_q8_0_gemv(
                stream,
                Qwen4Q80GemvParams {
                    x: act_buf,
                    x_dtype: DType::F32,
                    w_q8_0: lw.up_proj_q8,
                    y: u_buf,
                    y_dtype: DType::F32,
                    m: b2 as u32,
                    n: ff as u32,
                    k: h as u32,
                    enable_pdl: true,
                },
            )?;
            kl.swiglu(
                stream,
                SwigluParams {
                    gate: g_buf,
                    up: u_buf,
                    out: act_buf,
                    n: (b2 * ff) as u32,
                    dtype: DType::F32,
                    enable_pdl: true,
                },
            )?;
            kl.qwen4_q8_0_gemv(
                stream,
                Qwen4Q80GemvParams {
                    x: act_buf,
                    x_dtype: DType::F32,
                    w_q8_0: lw.down_proj_q8,
                    y: tmp_buf,
                    y_dtype: DType::F32,
                    m: b2 as u32,
                    n: h as u32,
                    k: ff as u32,
                    enable_pdl: true,
                },
            )?;
            kl.dflash2_dyn_conv2(
                stream,
                DFlash2DynConv2Params {
                    x: tmp_buf,
                    x_dtype: DType::F32,
                    prev_x: 0,
                    base: lw.mlp_conv_base_bf16,
                    dyn_w: dyn_buf,
                    dyn_dtype: DType::F32,
                    residual: x_buf,
                    residual_dtype: DType::F32,
                    out: x_buf,
                    out_dtype: DType::F32,
                    total_rows: b2 as u32,
                    block_len: b as u32,
                    hidden_size: h as u32,
                    conv_group: df_cfg.conv_group as u32,
                    ld_x: h as u32,
                    ld_dyn: (4 * groups) as u32,
                    ld_res: h as u32,
                    ld_out: h as u32,
                    base_offset: (2 * h) as u32,
                    dyn_col_offset: (2 * groups) as u32,
                    add_residual: true,
                    enable_pdl: true,
                },
            )?;
        }

        kl.dflash2_gather_draft_rows(
            stream,
            DFlash2GatherDraftRowsParams {
                block_hidden: x_buf,
                in_dtype: DType::F32,
                norm_weight: df_w.final_norm_bf16,
                out_draft: draft_norm_buf,
                out_dtype: DType::F32,
                num_segments: 2,
                block_len: b as u32,
                skip_anchor: 1,
                hidden_size: h as u32,
                eps,
                enable_pdl: true,
            },
        )?;
        kl.qwen4_i8_decode_gemv(
            stream,
            Qwen4I8DecodeGemvParams {
                x: draft_norm_buf,
                x_dtype: DType::F32,
                qx: 0,
                a_scale: 0,
                a_scale_stride: 0,
                w_codes: st.head_i8.codes,
                w_scale: st.head_i8.scales,
                y: logits_buf,
                y_dtype: DType::F32,
                scratch: st.scratch.i8_scratch,
                scratch_bytes: st.scratch.i8_scratch_bytes,
                m: d2 as u32,
                n: st.head_i8.out_dim,
                k: st.head_i8.in_dim,
                enable_pdl: true,
            },
        )?;
        kl.qwen4_logprob_topk16(
            stream,
            Qwen4LogprobTopkParams {
                logits: logits_buf,
                lp_rows_out: lp_buf,
                scratch: st.scratch.i8_scratch,
                scratch_bytes: st.scratch.i8_scratch_bytes,
                num_rows: d2 as u32,
                vocab_size: cfg.vocab_size as u32,
                top_k: df_cfg.top_k as u32,
                lp_stride,
                enable_pdl: true,
            },
        )?;
        kl.qwen4_bf16_gemv(
            stream,
            Qwen4Bf16GemvParams {
                x: draft_norm_buf,
                x_dtype: DType::F32,
                w_bf16: df_w.sel_proj_bf16,
                y: sel_h_buf,
                y_dtype: DType::F32,
                m: d2 as u32,
                n: df_cfg.rank as u32,
                k: h as u32,
                enable_pdl: true,
            },
        )?;
        for (s, &anchor_dev) in anchor_devs.iter().enumerate() {
            kl.qwen4_dflash2_candidate_path(
                stream,
                Qwen4DFlash2CandidatePathParams {
                    lp_rows: lp_buf + (s * d1 * (lp_stride as usize) * 4) as u64,
                    lp_stride,
                    top_k: df_cfg.top_k as u32,
                    h_proj: sel_h_buf + (s * d1 * df_cfg.rank * 4) as u64,
                    pred_codebook: df_w.pred_codebook_dev,
                    succ_codebook: df_w.succ_codebook_dev,
                    rank: df_cfg.rank as u32,
                    anchor_dev,
                    default_anchor: 0,
                    num_draft: d1 as u32,
                    out_ids: st.scratch.dflash2_draft_ids_dev + (s * d1 * 4) as u64,
                    out_conf: st.scratch.dflash2_draft_conf_dev + (s * d1 * 4) as u64,
                    enable_pdl: true,
                },
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn draft_pair(
        &mut self,
        kl: &KernelLibrary<'a>,
        st: &mut Qwen4LoadedStorage<'a>,
        cfg: &Qwen4Config,
        anchor0: u32,
        pos0: usize,
        anchor1: u32,
        pos1: usize,
    ) -> Result<((Vec<u32>, Vec<f32>), (Vec<u32>, Vec<f32>)), ModelError> {
        let Some(ref df_cfg) = cfg.dflash2 else {
            return Ok(((Vec::new(), Vec::new()), (Vec::new(), Vec::new())));
        };
        let d1 = df_cfg.block.saturating_sub(1);
        if d1 == 0 || st.dflash2.is_none() {
            return Ok(((Vec::new(), Vec::new()), (Vec::new(), Vec::new())));
        }
        let d2 = 2 * d1;
        if d2 > 32 {
            let r0 = self.draft(kl, st, cfg, 0, anchor0, pos0)?;
            let r1 = self.draft(kl, st, cfg, 1, anchor1, pos1)?;
            return Ok((r0, r1));
        }
        self.ensure_mask_rows(kl, st, cfg)?;

        let min_pos0 = st.slots[0].dflash2_min_pos.min(pos0) as u32;
        let min_pos1 = st.slots[1].dflash2_min_pos.min(pos1) as u32;
        let meta_words = [
            anchor0,
            pos0 as u32,
            min_pos0,
            anchor1,
            pos1 as u32,
            min_pos1,
        ];
        let mut meta_bytes = [0u8; 24];
        for (i, w) in meta_words.iter().enumerate() {
            meta_bytes[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        st.rt
            .copy_htod_async(st.scratch.pos_meta_dev, &meta_bytes, st.rt.compute_stream)?;

        if self.draft_pair_graph.is_none() {
            let cap_stream = st.rt.create_stream()?;
            let res = CapturedGraph::capture(
                st.rt,
                cap_stream,
                CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                |s| {
                    self.emit_draft_pair_step(kl, st, cfg, s)
                        .map_err(|e| match e {
                            ModelError::Cuda(ce) => ce,
                            other => caldera_cuda::CudaError::InvalidArg(other.to_string()),
                        })
                },
            );
            let _ = st.rt.destroy_stream(cap_stream);
            self.draft_pair_graph = Some(res?);
        }
        self.draft_pair_graph
            .as_ref()
            .unwrap()
            .launch(st.rt.compute_stream)?;

        let out_ptr = st.scratch.pinned_host_ptr;
        unsafe {
            st.rt.copy_dtoh_raw_async(
                out_ptr,
                st.scratch.dflash2_draft_ids_dev,
                d2 * 4,
                st.rt.compute_stream,
            )?;
            st.rt.copy_dtoh_raw_async(
                out_ptr.add(d2 * 4),
                st.scratch.dflash2_draft_conf_dev,
                d2 * 4,
                st.rt.compute_stream,
            )?;
        }
        st.rt.blocking_sync_compute()?;

        let mut ids0 = Vec::with_capacity(d1);
        let mut conf0 = Vec::with_capacity(d1);
        let mut ids1 = Vec::with_capacity(d1);
        let mut conf1 = Vec::with_capacity(d1);
        unsafe {
            for i in 0..d1 {
                let mut b = [0u8; 4];
                std::ptr::copy_nonoverlapping(out_ptr.add(i * 4), b.as_mut_ptr(), 4);
                ids0.push(u32::from_le_bytes(b));
                std::ptr::copy_nonoverlapping(out_ptr.add((d2 + i) * 4), b.as_mut_ptr(), 4);
                conf0.push(f32::from_le_bytes(b));
            }
            for i in 0..d1 {
                let mut b = [0u8; 4];
                std::ptr::copy_nonoverlapping(out_ptr.add((d1 + i) * 4), b.as_mut_ptr(), 4);
                ids1.push(u32::from_le_bytes(b));
                std::ptr::copy_nonoverlapping(out_ptr.add((d2 + d1 + i) * 4), b.as_mut_ptr(), 4);
                conf1.push(f32::from_le_bytes(b));
            }
        }
        Ok(((ids0, conf0), (ids1, conf1)))
    }
}

pub fn drop_dflash2_engine<'a>(eng: &mut Qwen4DFlash2Engine<'a>, st: &Qwen4LoadedStorage<'a>) {
    eng.draft_graphs = [None, None];
    eng.draft_pair_graph = None;
    if eng.mask_x_dev != 0 {
        let _ = st.rt.free_bytes(eng.mask_x_dev);
        eng.mask_x_dev = 0;
    }
}
