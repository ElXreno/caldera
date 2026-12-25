use crate::common::{TENSOR_ALIGN, align_up};
use crate::qwen4::cpu_ref::Qwen4Config;
use crate::qwen4::dflash2::Qwen4DFlash2Engine;
use crate::qwen4::loader::{
    QWEN4_MAX_ELASTIC_KV_CAP, QWEN4_PREFILL_CHUNK, Qwen4I8MatPtr, Qwen4LoadedStorage,
};
use crate::{CapturedLayerOutput, ModelError};
use caldera_cuda::{
    CuDevicePtr, CuStream, DFlash2WindowGatherParams, HYBRID_ATTN_PASS_SINGLE, HybridKvFormat,
    HybridPromptAttnParams, KernelLibrary, NvrtcGemmBackend, Qwen4Bf16GemvParams,
    Qwen4EmbedQ80Params, Qwen4GdnAlphaBetaParams, Qwen4GdnConvPrepParams, Qwen4GdnScanParams,
    Qwen4HcReadParams, Qwen4HcWriteAblParams, Qwen4I8DecodeGemvParams, Qwen4I8PrefillGemmParams,
    Qwen4MoeCombineAblParams, Qwen4MoeRouterTop8Params, Qwen4PleGateConvParams,
    Qwen4PleNgramGatherParams, Qwen4QsaIndexedAttnParams, Qwen4QsaIndexerPrepParams,
    Qwen4QsaIndexerSelectParams, Qwen4QsaPrepKvAppendParams, Qwen4StqMoeDecodeParams,
    Qwen4StqMoePrefillParams, Qwen4SwigluQuantizeI8Params,
};
use caldera_hal::DType;

#[derive(Debug, Clone)]
pub struct Qwen4ImageEmbedSpan {
    pub token_start: usize,
    pub cols: usize,
    pub rows: usize,
    pub embeddings_f32: Vec<f32>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_qwen4_i8_linear<'a>(
    kl: &KernelLibrary<'a>,
    st: &Qwen4LoadedStorage<'a>,
    mat: Qwen4I8MatPtr,
    x: CuDevicePtr,
    x_dtype: DType,
    y: CuDevicePtr,
    y_dtype: DType,
    m: usize,
    stream: CuStream,
) -> Result<(), ModelError> {
    if m <= 16 {
        kl.qwen4_i8_decode_gemv(
            stream,
            Qwen4I8DecodeGemvParams {
                x,
                x_dtype,
                qx: 0,
                a_scale: 0,
                a_scale_stride: 0,
                w_codes: mat.codes,
                w_scale: mat.scales,
                y,
                y_dtype,
                scratch: st.scratch.i8_scratch,
                scratch_bytes: st.scratch.i8_scratch_bytes,
                m: m as u32,
                n: mat.out_dim,
                k: mat.in_dim,
                enable_pdl: true,
            },
        )?;
    } else {
        kl.qwen4_i8_prefill_gemm(
            stream,
            Qwen4I8PrefillGemmParams {
                x,
                x_dtype,
                qx: 0,
                a_scale: 0,
                a_scale_stride: 0,
                w_codes: mat.codes,
                w_scale: mat.scales,
                y,
                y_dtype,
                scratch: st.scratch.i8_scratch,
                scratch_bytes: st.scratch.i8_scratch_bytes,
                m: m as u32,
                n: mat.out_dim,
                k: mat.in_dim,
                force_fallback: false,
                enable_pdl: true,
            },
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_qwen4_bf16_linear<'a>(
    kl: &KernelLibrary<'a>,
    _gemm: Option<&NvrtcGemmBackend<'a>>,
    x_f32: CuDevicePtr,
    _x_bf16_scratch: CuDevicePtr,
    w_bf16: CuDevicePtr,
    y_f32: CuDevicePtr,
    m: usize,
    n: usize,
    k: usize,
    stream: CuStream,
) -> Result<(), ModelError> {
    kl.qwen4_bf16_gemv(
        stream,
        Qwen4Bf16GemvParams {
            x: x_f32,
            x_dtype: DType::F32,
            w_bf16,
            y: y_f32,
            y_dtype: DType::F32,
            m: m as u32,
            n: n as u32,
            k: k as u32,
            enable_pdl: true,
        },
    )?;
    Ok(())
}

pub(crate) struct Qwen4ForwardPassArgs {
    pub slot_idx: usize,
    pub r_streams: CuDevicePtr,
    pub m: usize,
    pub pos0: usize,
    pub positions_dev: CuDevicePtr,
    pub mrope_pos3_dev: CuDevicePtr,
    pub record_taps: bool,
    pub taps_row_start: usize,
    pub record_verify_stash: bool,
}

pub(crate) fn emit_qwen4_layers<'a>(
    kl: &KernelLibrary<'a>,
    gemm: Option<&NvrtcGemmBackend<'a>>,
    st: &Qwen4LoadedStorage<'a>,
    cfg: &Qwen4Config,
    args: &Qwen4ForwardPassArgs,
    stream: CuStream,
) -> Result<(), ModelError> {
    emit_qwen4_layers_traced(kl, gemm, st, cfg, args, stream, None)
}

pub(crate) fn emit_qwen4_layers_traced<'a>(
    kl: &KernelLibrary<'a>,
    gemm: Option<&NvrtcGemmBackend<'a>>,
    st: &Qwen4LoadedStorage<'a>,
    cfg: &Qwen4Config,
    args: &Qwen4ForwardPassArgs,
    stream: CuStream,
    mut trace_out: Option<&mut Vec<CapturedLayerOutput>>,
) -> Result<(), ModelError> {
    let m = args.m;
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
    let tap_cols = cfg
        .dflash2
        .as_ref()
        .map(|d| d.target_layers.len() * h)
        .unwrap_or(0);

    let mut qsa_ord = 0usize;
    for l in 0..cfg.num_layers {
        let lw = &st.layers[l];

        if let Some(ref ple) = lw.ple
            && st.ple_table_host.is_some()
        {
            let key_dst = if args.record_verify_stash {
                st.scratch.ple_stash_key[l]
            } else {
                st.scratch.ple_key_f32
            };
            let val_dst = if args.record_verify_stash {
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
                    m,
                    stream,
                )?;
            } else {
                run_qwen4_bf16_linear(
                    kl,
                    gemm,
                    st.scratch.ple_emb_f32,
                    st.scratch.ple_emb_bf16,
                    ple.key_bf16,
                    key_dst,
                    m,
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
                    m,
                    stream,
                )?;
            } else {
                run_qwen4_bf16_linear(
                    kl,
                    gemm,
                    st.scratch.ple_emb_f32,
                    st.scratch.ple_emb_bf16,
                    ple.val_bf16,
                    val_dst,
                    m,
                    h,
                    cfg.ple_total_dim(),
                    stream,
                )?;
            }
            if args.record_verify_stash {
                st.rt.copy_dtod_async(
                    st.scratch.ple_stash_r[l],
                    args.r_streams,
                    m * hc_dim * 4,
                    stream,
                )?;
            }
            kl.qwen4_ple_gate_conv(
                stream,
                Qwen4PleGateConvParams {
                    ple_key_proj: key_dst,
                    ple_val_proj: val_dst,
                    norm_key_w: ple.norm_key,
                    norm_query_w: ple.norm_query,
                    norm_conv_w: ple.norm_conv,
                    conv1d_f16: ple.conv1d_f16,
                    ple_hist: st.slots[args.slot_idx].ple_hist[l],
                    r_streams: args.r_streams,
                    norm_seq_scratch: st.scratch.ple_norm_seq_f32,
                    num_tokens: m as u32,
                    hidden_size: h as u32,
                    hc_count: hc as u32,
                    eps,
                    enable_pdl: true,
                },
            )?;
        }

        kl.qwen4_hc_read(
            stream,
            Qwen4HcReadParams {
                r_streams: args.r_streams,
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
                num_tokens: m as u32,
                hidden_size: h as u32,
                hc_lr: cfg.hc_lr as u32,
                hc_count: hc as u32,
                eps,
                enable_pdl: true,
            },
        )?;

        if args.record_taps
            && let Some(ref df_cfg) = cfg.dflash2
            && let Some(tap_slot) = df_cfg.target_layers.iter().position(|&tl| tl + 1 == l)
        {
            let tap_rows = m.saturating_sub(args.taps_row_start);
            if tap_rows > 0 {
                kl.dflash2_window_gather(
                    stream,
                    DFlash2WindowGatherParams {
                        src: st.scratch.mixed_f32,
                        src_dtype: DType::F32,
                        row_indices: 0,
                        norm_weight: 0,
                        dst: st.scratch.dflash2_taps_dev,
                        dst_dtype: DType::F32,
                        num_rows: tap_rows as u32,
                        hidden_size: h as u32,
                        src_row_offset: args.taps_row_start as u32,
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
        }

        if let Some(ref gdn) = lw.gdn {
            let conv_ch = cfg.gdn_conv_channels();
            let inner = cfg.gdn_inner_size();
            let mut cur = st.scratch.attn_work;
            let take = |cur: &mut CuDevicePtr, bytes: usize| -> CuDevicePtr {
                let p = *cur;
                *cur += align_up(bytes, TENSOR_ALIGN) as u64;
                p
            };
            let in_proj = if args.record_verify_stash {
                st.scratch.gdn_stash_in[l]
            } else {
                take(&mut cur, m * (gdn.in_stack.out_dim as usize) * 4)
            };
            let conv_out = take(&mut cur, m * conv_ch * 4);
            let gate_buf = if args.record_verify_stash {
                st.scratch.gdn_stash_gate[l]
            } else {
                take(&mut cur, m * cfg.gdn_v_heads * 4)
            };
            let beta_buf = if args.record_verify_stash {
                st.scratch.gdn_stash_beta[l]
            } else {
                take(&mut cur, m * cfg.gdn_v_heads * 4)
            };
            let y_ssm = take(&mut cur, m * inner * 4);

            run_qwen4_i8_linear(
                kl,
                st,
                gdn.in_stack,
                st.scratch.mixed_f32,
                DType::F32,
                in_proj,
                DType::F32,
                m,
                stream,
            )?;
            kl.qwen4_gdn_conv_prep(
                stream,
                Qwen4GdnConvPrepParams {
                    qkv_in: in_proj,
                    qkv_stride: gdn.in_stack.out_dim,
                    conv_w: gdn.conv_w,
                    conv_hist: st.slots[args.slot_idx].gdn_conv_hist[l],
                    conv_out,
                    num_tokens: m as u32,
                    conv_channels: conv_ch as u32,
                    qk_heads_total: (2 * cfg.gdn_qk_heads) as u32,
                    eps,
                    enable_pdl: true,
                },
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
                    num_tokens: m as u32,
                    hidden_size: h as u32,
                    num_v_heads: cfg.gdn_v_heads as u32,
                    enable_pdl: true,
                },
            )?;
            kl.qwen4_gdn_scan(
                stream,
                Qwen4GdnScanParams {
                    conv_qkv: conv_out,
                    z_in: in_proj,
                    z_offset: conv_ch as u32,
                    z_stride: gdn.in_stack.out_dim,
                    gate_in: gate_buf,
                    beta_in: beta_buf,
                    ssm_norm_w: gdn.ssm_norm,
                    s_state: st.slots[args.slot_idx].gdn_s_state[l],
                    y_out: y_ssm,
                    num_tokens: m as u32,
                    num_k_heads: cfg.gdn_qk_heads as u32,
                    num_v_heads: cfg.gdn_v_heads as u32,
                    eps,
                    enable_pdl: true,
                },
            )?;
            run_qwen4_i8_linear(
                kl,
                st,
                gdn.ssm_out,
                y_ssm,
                DType::F32,
                st.scratch.block_out_f32,
                DType::F32,
                m,
                stream,
            )?;
        } else if let Some(ref qsa) = lw.qsa {
            let q_interleaved = cfg.qsa_q_heads * 2 * cfg.qsa_head_dim;
            let kv_dim = cfg.qsa_kv_heads * cfg.qsa_head_dim;
            let idx_q_dim = cfg.qsa_idx_heads * cfg.qsa_idx_dim;
            let q_out_dim = cfg.qsa_q_heads * cfg.qsa_head_dim;
            let max_blocks_stride = if args.positions_dev == 0 {
                ((args.pos0 + m) / 4 + 4) as u32
            } else {
                (st.slots[args.slot_idx].qsa_graph_cap_cells.max(256) / 4 + 4) as u32
            };
            let sel_stride = (cfg.qsa_idx_top_k + 8) as u32;

            let max_bs_cap = QWEN4_MAX_ELASTIC_KV_CAP / 4 + 4;
            let qsa_sub_cap =
                ((64 * max_bs_cap) / (max_blocks_stride as usize).max(1)).clamp(64, m.max(64));

            let mut cur = st.scratch.attn_work;
            let take = |cur: &mut CuDevicePtr, bytes: usize| -> CuDevicePtr {
                let p = *cur;
                *cur += align_up(bytes, TENSOR_ALIGN) as u64;
                p
            };
            let in_proj = if args.record_verify_stash {
                st.scratch.qsa_stash_in[l]
            } else {
                take(&mut cur, m * (qsa.in_stack.out_dim as usize) * 4)
            };
            let q_rot_bf16 = take(&mut cur, m * q_out_dim * 2);
            let q_gate_bf16 = take(&mut cur, m * q_out_dim * 2);
            let idx_q_rot = take(&mut cur, m * idx_q_dim * 4);
            let block_scores = take(&mut cur, qsa_sub_cap * (max_blocks_stride as usize) * 4);
            let sel_cells = take(&mut cur, m * (sel_stride as usize) * 4);
            let sel_counts = take(&mut cur, m * 4);
            let attn_y = take(&mut cur, m * q_out_dim * 4);

            let (k_cache, v_cache) = st.active_qsa_kv_ptrs(args.slot_idx, qsa_ord);
            let kv_cell_stride = st.slots[args.slot_idx].qsa_kv[qsa_ord].kv_cell_bytes as u64;
            let idx_pooled = st.slots[args.slot_idx].qsa_kv[qsa_ord].idx_pooled_vram;

            run_qwen4_i8_linear(
                kl,
                st,
                qsa.in_stack,
                st.scratch.mixed_f32,
                DType::F32,
                in_proj,
                DType::F32,
                m,
                stream,
            )?;
            kl.qwen4_qsa_prep_kv_append(
                stream,
                Qwen4QsaPrepKvAppendParams {
                    qkv_in: in_proj,
                    q_offset: 0,
                    k_offset: q_interleaved as u32,
                    v_offset: (q_interleaved + kv_dim) as u32,
                    row_stride: qsa.in_stack.out_dim,
                    q_norm_w: qsa.q_norm,
                    k_norm_w: qsa.k_norm,
                    positions_dev: args.positions_dev,
                    mrope_pos3_dev: args.mrope_pos3_dev,
                    q_rot_bf16,
                    q_gate_bf16,
                    k_cache,
                    v_cache,
                    num_tokens: m as u32,
                    num_q_heads: cfg.qsa_q_heads as u32,
                    num_kv_heads: cfg.qsa_kv_heads as u32,
                    start_pos: args.pos0 as u32,
                    kv_cell_stride,
                    eps,
                    rope_theta: cfg.rope_theta as f32,
                    enable_pdl: true,
                },
            )?;
            kl.qwen4_qsa_indexer_prep(
                stream,
                Qwen4QsaIndexerPrepParams {
                    qkv_in: in_proj,
                    idx_q_offset: (q_interleaved + 2 * kv_dim) as u32,
                    idx_k_offset: (q_interleaved + 2 * kv_dim + idx_q_dim) as u32,
                    row_stride: qsa.in_stack.out_dim,
                    idx_q_norm_w: qsa.idx_q_norm,
                    idx_k_norm_w: qsa.idx_k_norm,
                    positions_dev: args.positions_dev,
                    mrope_pos3_dev: args.mrope_pos3_dev,
                    idx_tail_raw: st.slots[args.slot_idx].qsa_idx_tail[l],
                    idx_pooled_k: idx_pooled,
                    idx_q_rot_out: idx_q_rot,
                    num_tokens: m as u32,
                    idx_heads: cfg.qsa_idx_heads as u32,
                    start_pos: args.pos0 as u32,
                    eps,
                    rope_theta: cfg.rope_theta as f32,
                    enable_pdl: true,
                },
            )?;

            let scale = 1.0f32 / (cfg.qsa_head_dim as f32).sqrt();
            if args.positions_dev == 0 && args.pos0 + m <= cfg.qsa_idx_top_k + 3 && m >= 16 {
                kl.hybrid_prompt_attn(
                    stream,
                    HybridPromptAttnParams {
                        q: q_rot_bf16,
                        q_dtype: DType::Bf16,
                        k_cache,
                        v_cache,
                        positions: 0,
                        acc_o: 0,
                        acc_ml: 0,
                        gate: q_gate_bf16,
                        gate_dtype: DType::Bf16,
                        out: attn_y,
                        out_dtype: DType::F32,
                        num_queries: m as u32,
                        num_q_heads: cfg.qsa_q_heads as u32,
                        num_kv_heads: cfg.qsa_kv_heads as u32,
                        head_dim: cfg.qsa_head_dim as u32,
                        q_stride: q_out_dim as u32,
                        gate_stride: q_out_dim as u32,
                        k_cell_stride: kv_cell_stride,
                        v_cell_stride: kv_cell_stride,
                        pos0: args.pos0 as u32,
                        kv_base_pos: 0,
                        ring_cells: 0,
                        window: 0,
                        key_lo: 0,
                        key_hi: (args.pos0 + m) as u32,
                        scale,
                        kv_format: HybridKvFormat::Int8,
                        pass_flags: HYBRID_ATTN_PASS_SINGLE,
                        causal: true,
                        enable_pdl: true,
                    },
                )?;
            } else {
                let mut q0 = 0usize;
                while q0 < m {
                    let sub_m = (m - q0).min(qsa_sub_cap);
                    let pos_sub = if args.positions_dev != 0 {
                        args.positions_dev + (q0 * 4) as u64
                    } else {
                        0
                    };
                    kl.qwen4_qsa_indexer_select(
                        stream,
                        Qwen4QsaIndexerSelectParams {
                            idx_q_rot: idx_q_rot + (q0 * idx_q_dim * 4) as u64,
                            idx_pooled_k: idx_pooled,
                            positions_dev: pos_sub,
                            block_scores_scratch: block_scores,
                            sel_cells_out: sel_cells + (q0 * (sel_stride as usize) * 4) as u64,
                            sel_counts_out: sel_counts + (q0 * 4) as u64,
                            num_queries: sub_m as u32,
                            idx_heads: cfg.qsa_idx_heads as u32,
                            start_pos: (args.pos0 + q0) as u32,
                            max_blocks_stride,
                            top_k_cells: cfg.qsa_idx_top_k as u32,
                            sel_stride,
                            enable_pdl: true,
                        },
                    )?;
                    q0 += sub_m;
                }
                kl.qwen4_qsa_indexed_attn(
                    stream,
                    Qwen4QsaIndexedAttnParams {
                        q_bf16: q_rot_bf16,
                        gate_bf16: q_gate_bf16,
                        k_cache,
                        v_cache,
                        sel_cells,
                        sel_counts,
                        out: attn_y,
                        out_dtype: DType::F32,
                        num_queries: m as u32,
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
                m,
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
                r_streams: args.r_streams,
                num_tokens: m as u32,
                hidden_size: h as u32,
                hc_count: hc as u32,
                enable_pdl: true,
            },
        )?;

        kl.qwen4_hc_read(
            stream,
            Qwen4HcReadParams {
                r_streams: args.r_streams,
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
                num_tokens: m as u32,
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
                num_tokens: m as u32,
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
            m,
            stream,
        )?;
        if m <= 16 {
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
                    m: m as u32,
                    n: lw.shexp_down.out_dim,
                    k: lw.shexp_down.in_dim,
                    enable_pdl: true,
                },
                cfg.shared_ff_size as u32,
            )?;
        } else {
            let m_pad = m.div_ceil(128) * 128;
            let q_act = st.scratch.i8_scratch;
            let a_scale =
                st.scratch.i8_scratch + align_up(m_pad * cfg.shared_ff_size, TENSOR_ALIGN) as u64;
            kl.qwen4_swiglu_quantize_i8(
                stream,
                Qwen4SwigluQuantizeI8Params {
                    gate_up: st.scratch.shexp_gu_f32,
                    in_dtype: DType::F32,
                    up_offset: cfg.shared_ff_size as u32,
                    in_stride: (2 * cfg.shared_ff_size) as u32,
                    out_q: q_act,
                    out_scale: a_scale,
                    m_rows: m as u32,
                    m_padded: m_pad as u32,
                    k_cols: cfg.shared_ff_size as u32,
                    enable_pdl: true,
                },
            )?;
            kl.qwen4_i8_prefill_gemm(
                stream,
                Qwen4I8PrefillGemmParams {
                    x: 0,
                    x_dtype: DType::F32,
                    qx: q_act,
                    a_scale,
                    a_scale_stride: m_pad as u32,
                    w_codes: lw.shexp_down.codes,
                    w_scale: lw.shexp_down.scales,
                    y: st.scratch.shexp_out_f32,
                    y_dtype: DType::F32,
                    scratch: 0,
                    scratch_bytes: 0,
                    m: m as u32,
                    n: lw.shexp_down.out_dim,
                    k: lw.shexp_down.in_dim,
                    force_fallback: false,
                    enable_pdl: true,
                },
            )?;
        }

        let parts_ptr = if m <= 16 {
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
                    num_tokens: m as u32,
                    num_experts: cfg.num_experts as u32,
                    top_k: cfg.top_k as u32,
                    hidden_size: h as u32,
                    ff_size: cfg.expert_ff_size as u32,
                    expert_blob_bytes,
                    enable_pdl: true,
                },
            )?;
            st.scratch.moe_decode_parts
        } else {
            kl.qwen4_stq_moe_prefill(
                stream,
                Qwen4StqMoePrefillParams {
                    x: st.scratch.mixed_f32,
                    x_dtype: DType::F32,
                    experts_base: lw.experts_base,
                    expert_ids: st.scratch.router_ids_u32,
                    scratch: st.scratch.moe_prefill_scratch,
                    scratch_bytes: st.scratch.moe_prefill_scratch_bytes,
                    parts_out: st.scratch.moe_prefill_parts,
                    num_tokens: m as u32,
                    num_experts: cfg.num_experts as u32,
                    top_k: cfg.top_k as u32,
                    hidden_size: h as u32,
                    ff_size: cfg.expert_ff_size as u32,
                    expert_blob_bytes,
                    enable_pdl: true,
                },
            )?;
            st.scratch.moe_prefill_parts
        };

        kl.qwen4_moe_combine_abl(
            stream,
            Qwen4MoeCombineAblParams {
                parts: parts_ptr,
                router_weights: st.scratch.router_weights_f32,
                shared_raw: st.scratch.shexp_out_f32,
                shexp_scale: st.scratch.shexp_scale_f32,
                abl_slot,
                abl_layer: l as u32,
                abl_site: 1,
                abl_scale_override: 1.0,
                inject_scale: st.scratch.inject_scale_f32,
                r_streams: args.r_streams,
                block_out: st.scratch.block_out_f32,
                num_tokens: m as u32,
                hidden_size: h as u32,
                top_k: cfg.top_k as u32,
                hc_count: hc as u32,
                enable_pdl: true,
            },
        )?;
        if let Some(ref mut traced) = trace_out {
            let last_t = m - 1;
            let mut r_raw = vec![0u8; hc_dim * 4];
            let mut id_raw = vec![0u8; cfg.top_k * 4];
            st.rt.copy_dtoh_async(
                &mut r_raw,
                args.r_streams + (last_t * hc_dim * 4) as u64,
                stream,
            )?;
            st.rt.copy_dtoh_async(
                &mut id_raw,
                st.scratch.router_ids_u32 + (last_t * cfg.top_k * 4) as u64,
                stream,
            )?;
            st.rt.blocking_sync_compute()?;
            let r_f32: Vec<f32> = r_raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            let topk_ids: Vec<u32> = id_raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| u32::from_le_bytes(*b))
                .collect();
            let mut tap_hidden = vec![0.0f32; h];
            for d in 0..h {
                let mut s = 0.0f32;
                for c in 0..hc {
                    s += r_f32[c * h + d];
                }
                tap_hidden[d] = s / (hc as f32);
            }
            traced.push(CapturedLayerOutput {
                layer_idx: l as u32,
                hidden_state: tap_hidden,
                router_logits: None,
                topk_ids: Some(topk_ids),
            });
        }
    }
    Ok(())
}

pub(crate) fn emit_qwen4_head_logits<'a>(
    kl: &KernelLibrary<'a>,
    st: &Qwen4LoadedStorage<'a>,
    cfg: &Qwen4Config,
    r_streams_row0: CuDevicePtr,
    num_rows: usize,
    record_taps: bool,
    stream: CuStream,
) -> Result<(), ModelError> {
    kl.qwen4_hc_read(
        stream,
        Qwen4HcReadParams {
            r_streams: r_streams_row0,
            w_norm: st.output_hc.w_norm,
            down_codes: st.output_hc.down_codes,
            down_scales: st.output_hc.down_scales,
            up_codes: st.output_hc.up_codes,
            up_scales: st.output_hc.up_scales,
            inject_bf16: 0,
            mixed_out: st.scratch.mixed_f32,
            inject_scale_out: 0,
            scratch: st.scratch.hc_scratch,
            scratch_bytes: st.scratch.hc_scratch_bytes,
            num_tokens: num_rows as u32,
            hidden_size: cfg.hidden_size as u32,
            hc_lr: cfg.hc_lr as u32,
            hc_count: cfg.hc_count as u32,
            eps: cfg.rms_eps as f32,
            enable_pdl: true,
        },
    )?;
    if record_taps
        && num_rows > 0
        && let Some(ref df_cfg) = cfg.dflash2
        && let Some(tap_slot) = df_cfg
            .target_layers
            .iter()
            .position(|&tl| tl + 1 == cfg.num_layers)
    {
        let h = cfg.hidden_size;
        let tap_cols = df_cfg.target_layers.len() * h;
        kl.dflash2_window_gather(
            stream,
            DFlash2WindowGatherParams {
                src: st.scratch.mixed_f32,
                src_dtype: DType::F32,
                row_indices: 0,
                norm_weight: 0,
                dst: st.scratch.dflash2_taps_dev,
                dst_dtype: DType::F32,
                num_rows: num_rows as u32,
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
    run_qwen4_i8_linear(
        kl,
        st,
        st.head_i8,
        st.scratch.mixed_f32,
        DType::F32,
        st.scratch.logits_dev,
        DType::F32,
        num_rows,
        stream,
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn prefill_qwen4<'a>(
    kl: &KernelLibrary<'a>,
    gemm: Option<&NvrtcGemmBackend<'a>>,
    df: &Qwen4DFlash2Engine<'a>,
    st: &mut Qwen4LoadedStorage<'a>,
    cfg: &Qwen4Config,
    slot_idx: usize,
    prompt_tokens: &[u32],
    images: &[Qwen4ImageEmbedSpan],
) -> Result<Vec<f32>, ModelError> {
    prefill_qwen4_traced(kl, gemm, df, st, cfg, slot_idx, prompt_tokens, images, None)
}

#[allow(clippy::too_many_arguments)]
pub fn prefill_qwen4_traced<'a>(
    kl: &KernelLibrary<'a>,
    gemm: Option<&NvrtcGemmBackend<'a>>,
    df: &Qwen4DFlash2Engine<'a>,
    st: &mut Qwen4LoadedStorage<'a>,
    cfg: &Qwen4Config,
    slot_idx: usize,
    prompt_tokens: &[u32],
    images: &[Qwen4ImageEmbedSpan],
    mut trace_out: Option<&mut Vec<CapturedLayerOutput>>,
) -> Result<Vec<f32>, ModelError> {
    if prompt_tokens.is_empty() {
        return Err(ModelError::InvalidConfig(
            "prefill_qwen4 requires at least 1 token".into(),
        ));
    }
    st.rt.bind_current_thread()?;
    let pos_base = st.slots[slot_idx].seq_len;
    let total_end = pos_base + prompt_tokens.len();
    st.ensure_slot_kv_capacity(slot_idx, cfg, total_end)?;

    let mut sorted_images: Vec<&Qwen4ImageEmbedSpan> = images.iter().collect();
    sorted_images.sort_by_key(|im| im.token_start);
    let mut prev_span_end = 0usize;
    for im in &sorted_images {
        if im.cols == 0 || im.rows == 0 {
            return Err(ModelError::InvalidConfig(
                "image span cols and rows must be > 0".into(),
            ));
        }
        let n = im
            .cols
            .checked_mul(im.rows)
            .ok_or_else(|| ModelError::InvalidConfig("image span token count overflow".into()))?;
        let end = im
            .token_start
            .checked_add(n)
            .ok_or_else(|| ModelError::InvalidConfig("image span end overflow".into()))?;
        if end > prompt_tokens.len() {
            return Err(ModelError::InvalidConfig(format!(
                "image span [{}..{end}) exceeds prompt_tokens len {}",
                im.token_start,
                prompt_tokens.len()
            )));
        }
        if im.token_start < prev_span_end {
            return Err(ModelError::InvalidConfig(
                "overlapping image spans in prefill_qwen4".into(),
            ));
        }
        if im.embeddings_f32.len() != n * cfg.hidden_size {
            return Err(ModelError::ShapeMismatch(format!(
                "image span embeddings len {} != {} * {}",
                im.embeddings_f32.len(),
                n,
                cfg.hidden_size
            )));
        }
        prev_span_end = end;
    }

    if !sorted_images.is_empty() {
        st.ensure_slot_mrope_capacity(slot_idx, total_end)?;
        let old_filled = st.slots[slot_idx].mrope_filled_cells;
        let old_delta = st.slots[slot_idx].rope_delta;
        let fill_start = old_filled.min(pos_base);
        let gap_cells = pos_base - fill_start;
        let total_cells = gap_cells + prompt_tokens.len();
        let mut pos3 = vec![0i32; total_cells * 3];
        for c in 0..gap_cells {
            let p = ((fill_start + c) as i32) + old_delta;
            pos3[c * 3] = p;
            pos3[c * 3 + 1] = p;
            pos3[c * 3 + 2] = p;
        }
        let mut delta = old_delta;
        let mut img_idx = 0usize;
        let mut t = 0usize;
        while t < prompt_tokens.len() {
            if img_idx < sorted_images.len() && t == sorted_images[img_idx].token_start {
                let im = sorted_images[img_idx];
                let n = im.cols * im.rows;
                let p0 = (pos_base + im.token_start) as i32 + delta;
                for j in 0..n {
                    let base = (gap_cells + im.token_start + j) * 3;
                    pos3[base] = p0;
                    pos3[base + 1] = p0 + (j / im.cols) as i32;
                    pos3[base + 2] = p0 + (j % im.cols) as i32;
                }
                delta += (im.cols.max(im.rows) as i32) - (n as i32);
                t += n;
                img_idx += 1;
            } else {
                let p = (pos_base + t) as i32 + delta;
                let base = (gap_cells + t) * 3;
                pos3[base] = p;
                pos3[base + 1] = p;
                pos3[base + 2] = p;
                t += 1;
            }
        }
        st.slots[slot_idx].rope_delta = delta;
        st.slots[slot_idx].mrope_filled_cells = total_end;
        let mut raw = Vec::with_capacity(pos3.len() * 4);
        for v in pos3 {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let slot_mrope = st.slots[slot_idx].mrope_pos3_dev;
        st.rt.copy_htod_async(
            slot_mrope + 16 + (fill_start * 12) as u64,
            &raw,
            st.rt.compute_stream,
        )?;
        let hdr_words = [total_end as i32, delta, 0i32, 0i32];
        let mut hdr_bytes = [0u8; 16];
        for (i, w) in hdr_words.iter().enumerate() {
            hdr_bytes[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        st.rt
            .copy_htod_async(slot_mrope, &hdr_bytes, st.rt.compute_stream)?;
    }
    let mrope_ptr = st.slots[slot_idx].mrope_pos3_dev;

    let df_tail_start_rel = if let Some(ref df_cfg) = cfg.dflash2 {
        prompt_tokens.len().saturating_sub(df_cfg.window)
    } else {
        prompt_tokens.len()
    };
    if df_tail_start_rel > 0 {
        st.slots[slot_idx].dflash2_min_pos = pos_base + df_tail_start_rel;
    }

    let h = cfg.hidden_size;
    let hc = cfg.hc_count;
    let hc_dim = cfg.hc_dim();
    let stream = st.rt.compute_stream;

    let mut c0 = 0usize;
    while c0 < prompt_tokens.len() {
        let c1 = (c0 + QWEN4_PREFILL_CHUNK).min(prompt_tokens.len());
        let m = c1 - c0;
        let pos0 = pos_base + c0;

        let mut tok_bytes = Vec::with_capacity(m * 4);
        for &tok in &prompt_tokens[c0..c1] {
            tok_bytes.extend_from_slice(&tok.to_le_bytes());
        }
        st.rt
            .copy_htod_async(st.scratch.token_ids_dev, &tok_bytes, stream)?;

        kl.qwen4_embed_q8_0(
            stream,
            Qwen4EmbedQ80Params {
                table_q8_0: st.token_embd_dev,
                token_ids: st.scratch.token_ids_dev,
                out_emb: 0,
                out_r_streams: st.scratch.r_streams_chunk,
                token_offset: 0,
                num_tokens: m as u32,
                hidden_size: h as u32,
                vocab_size: cfg.vocab_size as u32,
                hc_count: hc as u32,
                enable_pdl: true,
            },
        )?;

        for im in &sorted_images {
            let im_len = im.cols * im.rows;
            let im_end = im.token_start + im_len;
            let ov0 = c0.max(im.token_start);
            let ov1 = c1.min(im_end);
            if ov0 < ov1 {
                let rows = ov1 - ov0;
                let mut r_host = Vec::with_capacity(rows * hc_dim * 4);
                for tok_abs in ov0..ov1 {
                    let src_row = tok_abs - im.token_start;
                    let emb = &im.embeddings_f32[src_row * h..(src_row + 1) * h];
                    for _ in 0..hc {
                        for &fv in emb {
                            r_host.extend_from_slice(&fv.to_le_bytes());
                        }
                    }
                }
                let dst_off = ((ov0 - c0) * hc_dim * 4) as u64;
                st.rt
                    .copy_htod_async(st.scratch.r_streams_chunk + dst_off, &r_host, stream)?;
            }
        }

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
        st.advance_slot_prev_tokens(slot_idx, &prompt_tokens[c0..c1]);

        let record_taps = cfg.dflash2.is_some() && st.dflash2.is_some() && c1 > df_tail_start_rel;
        let taps_row_start = df_tail_start_rel.saturating_sub(c0);

        let is_final_chunk = c1 == prompt_tokens.len();
        emit_qwen4_layers_traced(
            kl,
            gemm,
            st,
            cfg,
            &Qwen4ForwardPassArgs {
                slot_idx,
                r_streams: st.scratch.r_streams_chunk,
                m,
                pos0,
                positions_dev: 0,
                mrope_pos3_dev: mrope_ptr,
                record_taps,
                taps_row_start,
                record_verify_stash: false,
            },
            stream,
            if is_final_chunk {
                trace_out.as_deref_mut()
            } else {
                None
            },
        )?;

        if record_taps {
            let tap_rows = m - taps_row_start;
            if tap_rows > 0
                && let Some(ref df_cfg) = cfg.dflash2
                && let Some(tap_slot) = df_cfg
                    .target_layers
                    .iter()
                    .position(|&tl| tl + 1 == cfg.num_layers)
            {
                let h = cfg.hidden_size;
                let tap_cols = df_cfg.target_layers.len() * h;
                kl.qwen4_hc_read(
                    stream,
                    Qwen4HcReadParams {
                        r_streams: st.scratch.r_streams_chunk
                            + (taps_row_start * hc_dim * 4) as u64,
                        w_norm: st.output_hc.w_norm,
                        down_codes: st.output_hc.down_codes,
                        down_scales: st.output_hc.down_scales,
                        up_codes: st.output_hc.up_codes,
                        up_scales: st.output_hc.up_scales,
                        inject_bf16: 0,
                        mixed_out: st.scratch.mixed_f32,
                        inject_scale_out: 0,
                        scratch: st.scratch.hc_scratch,
                        scratch_bytes: st.scratch.hc_scratch_bytes,
                        num_tokens: tap_rows as u32,
                        hidden_size: h as u32,
                        hc_lr: cfg.hc_lr as u32,
                        hc_count: cfg.hc_count as u32,
                        eps: cfg.rms_eps as f32,
                        enable_pdl: true,
                    },
                )?;
                kl.dflash2_window_gather(
                    stream,
                    DFlash2WindowGatherParams {
                        src: st.scratch.mixed_f32,
                        src_dtype: DType::F32,
                        row_indices: 0,
                        norm_weight: 0,
                        dst: st.scratch.dflash2_taps_dev,
                        dst_dtype: DType::F32,
                        num_rows: tap_rows as u32,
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
            df.commit_taps(
                kl,
                st,
                cfg,
                slot_idx,
                st.scratch.dflash2_taps_dev,
                tap_rows,
                pos0 + taps_row_start,
                stream,
            )?;
        }
        st.slots[slot_idx].seq_len = pos0 + m;

        if c1 == prompt_tokens.len() {
            let last_r = st.scratch.r_streams_chunk + ((m - 1) * hc_dim * 4) as u64;
            emit_qwen4_head_logits(kl, st, cfg, last_r, 1, false, stream)?;
        }
        c0 = c1;
    }

    let mut logits = vec![0.0f32; cfg.vocab_size];
    let byte_len = cfg.vocab_size * 4;
    unsafe {
        st.rt.copy_dtoh_raw_async(
            st.scratch.pinned_logits_buf.as_mut_ptr(),
            st.scratch.logits_dev,
            byte_len,
            stream,
        )?;
    }
    st.rt.blocking_sync_compute()?;
    unsafe {
        std::ptr::copy_nonoverlapping(
            st.scratch.pinned_logits_buf.as_ptr() as *const f32,
            logits.as_mut_ptr(),
            cfg.vocab_size,
        );
    }
    Ok(logits)
}
