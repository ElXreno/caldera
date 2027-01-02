use super::{
    BlockWeightPtrs, MAX_BATCH, MAX_GRAPH_TOKENS, MAX_LOGITS_BATCH, MAX_VERIFY_REPLAY,
    Mistral5Model, MoeWeightPtrs,
};
use crate::common::adapters::lora_slot_index;
use crate::common::{MatrixWeightPtr, align_up};
use crate::{Mistral5BlockSpec, ModelError};
use caldera_cpu::mxfp4_sparse_down_fits;
use caldera_cuda::{
    Abl4FullRxrRowsParams, CuDevicePtr, CuStream, GdpConvPrepParams, GdpGateNormParams,
    GdpGramParams, GdpScanParams, GdpScanPromptParams, GemmExOp, LatentCombineParams,
    LayerNormParams, LoraApplyGemvParams, MXFP4_QUANT3_BLOCK_BYTES, MXFP8_QUANT2_BLOCK_BYTES,
    MoeGroupHotSmallParams, MoeMergeParams, MoeRouterEarlyBf16Params, MoeRouterLatentTop10Params,
    MoeRouterSigmoidTop10Params, MxFp4MoeGroupedGemvParams, MxFp4MoeGroupedGemvPrequantParams,
    MxFp4MoePrefillGroupedGemmPrequantParams, MxFp4QuantizeXParams, MxFp8DecodeGemvParams,
    MxFp8DecodeGemvPrequantParams, MxFp8DecodeGemvQ81Params, MxFp8DecodeGemvRelu2Q81Params,
    MxFp8DensePlanesParams, MxFp8DenseRelu2Params, MxFp8PairDownQ81Params, MxFp8PrefillGemmParams,
    MxFp8QuantizePlanesParams, MxFp8QuantizeXParams, MxVheadWithPmaxParams, Relu2Q81Params,
    SDSA_KEY_PANEL_KEYS, SDSA_QUERY_PANEL_ROW_BYTES, SDSA_TOPK_RUNNING_SAMPLED_MAX_TOP_K,
    SdsaAttendParams, SdsaIdxKeyPanelsSliceParams, SdsaIdxPanelScoresParams, SdsaIdxPrepareParams,
    SdsaIdxQueryPanelsParams, SdsaIdxScoresParams, SdsaIdxTopkParams,
    SdsaIdxTopkRunningSampledParams, SdsaKvStoreParams, WideResidualStepAbl4Params,
    WideResidualStepParams, WideResidualStepPrefillFusedParams, mxfp8_planes_bytes,
    mxfp8_planes_scale_offset, mxfp8_q8_1_bytes,
};
use caldera_formats::DenseLoraTarget;
use caldera_hal::DType;
use std::sync::atomic::Ordering;
use std::time::Instant;

#[derive(Clone, Copy, Default)]
pub(super) struct PrefillBlockPrefixFused {
    pub(super) attn_f32_elided: bool,
    pub(super) attn_mx_prequant: bool,
    pub(super) attn_bf16_ptr: CuDevicePtr,
    pub(super) routed_bf16_prequant: bool,
    pub(super) ffn_mx_prequant: bool,
}

impl Mistral5Model {
    pub(super) fn linear_mxfp8(
        &self,
        stream: CuStream,
        x: CuDevicePtr,
        w: MatrixWeightPtr,
        y: CuDevicePtr,
        m: usize,
        enable_pdl: bool,
    ) -> Result<(), ModelError> {
        self.linear_mxfp8_inner(stream, x, w, y, m, false, enable_pdl)
    }

    pub(super) fn can_use_fused_pair_decode(
        &self,
        num_tokens: usize,
        up: MatrixWeightPtr,
        down: MatrixWeightPtr,
        mid_dim: usize,
        clamp: f32,
        apply_lora: bool,
    ) -> bool {
        let lora_blocked =
            apply_lora && (self.adapters.lora_active || self.adapters.force_adapter_nodes);
        let x_q8_bytes = align_up(mxfp8_q8_1_bytes(num_tokens as u32, up.cols as u32), 256);
        let mid_q8_bytes = align_up(mxfp8_q8_1_bytes(num_tokens as u32, mid_dim as u32), 256);
        num_tokens <= 8
            && self.rt.caps().fp8_tc
            && !lora_blocked
            && up.dtype == DType::MxFp8
            && down.dtype == DType::MxFp8
            && down.paired
            && up.cols.is_multiple_of(128)
            && up.rows == mid_dim
            && mid_dim.is_multiple_of(512)
            && down.cols == mid_dim
            && down.rows.is_multiple_of(16)
            && clamp > 0.0
            && self.scratch.mxfp8_scratch_bytes >= x_q8_bytes + mid_q8_bytes
    }

    pub(super) fn can_use_mxfp8_q8_1_decode(&self, m: usize, w: MatrixWeightPtr) -> bool {
        w.paired
            && m <= 8
            && self.rt.caps().fp8_tc
            && w.dtype == DType::MxFp8
            && w.ptr != self.output_weight.ptr
            && w.cols.is_multiple_of(128)
            && w.rows.is_multiple_of(16)
            && self.scratch.mxfp8_scratch_bytes >= mxfp8_q8_1_bytes(m as u32, w.cols as u32)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn linear_mxfp8_inner(
        &self,
        stream: CuStream,
        x: CuDevicePtr,
        w: MatrixWeightPtr,
        y: CuDevicePtr,
        m: usize,
        reuse_qx: bool,
        enable_pdl: bool,
    ) -> Result<(), ModelError> {
        if self.can_use_mxfp8_q8_1_decode(m, w) {
            self.kernels.mxfp8_decode_gemv_q8_1(
                stream,
                MxFp8DecodeGemvQ81Params {
                    x_f32: if reuse_qx { 0 } else { x },
                    x_q8_1: if reuse_qx {
                        self.scratch.mxfp8_scratch
                    } else {
                        0
                    },
                    q8_scratch: if reuse_qx {
                        0
                    } else {
                        self.scratch.mxfp8_scratch
                    },
                    w: w.ptr,
                    y,
                    ld_y: w.rows as u64,
                    m: m as u32,
                    n: w.rows as u32,
                    k: w.cols as u32,
                    paired_weights: w.paired,
                    early_pdl_trigger: false,
                    enable_pdl,
                },
            )?;
            return Ok(());
        }
        let q_bytes = m * (w.cols / 32) * MXFP8_QUANT2_BLOCK_BYTES;
        if m <= 8
            && !w.paired
            && self.rt.caps().mxfp_block_tc
            && w.cols.is_multiple_of(128)
            && self.scratch.mxfp8_scratch_bytes >= q_bytes
        {
            if !reuse_qx {
                self.kernels.mxfp8_quantize_x_2term(
                    stream,
                    MxFp8QuantizeXParams {
                        x,
                        x_dtype: DType::F32,
                        out_q: self.scratch.mxfp8_scratch,
                        rows: m as u32,
                        k: w.cols as u32,
                        enable_pdl,
                    },
                )?;
            }
            self.kernels.mxfp8_decode_gemv_prequant(
                stream,
                MxFp8DecodeGemvPrequantParams {
                    qx: self.scratch.mxfp8_scratch,
                    w: w.ptr,
                    y,
                    m: m as u32,
                    n: w.rows as u32,
                    k: w.cols as u32,
                    enable_pdl,
                },
            )?;
        } else if (m <= 4 || (!self.rt.caps().mxfp_block_tc && m <= 8))
            && w.cols.is_multiple_of(128)
        {
            if w.paired {
                self.kernels.mxfp8_pair_decode_gemv_f32(
                    stream,
                    x,
                    w.ptr,
                    y,
                    w.rows as u64,
                    m as u32,
                    w.rows as u32,
                    w.cols as u32,
                    enable_pdl,
                )?;
            } else {
                self.kernels.mxfp8_decode_gemv(
                    stream,
                    MxFp8DecodeGemvParams {
                        x,
                        w: w.ptr,
                        y,
                        m: m as u32,
                        n: w.rows as u32,
                        k: w.cols as u32,
                        enable_pdl,
                    },
                )?;
            }
        } else {
            let can_planes = self.rt.caps().mxfp_block_tc
                && w.cols.is_multiple_of(128)
                && mxfp8_planes_bytes(m as u32, w.cols as u32) <= self.scratch.mxfp8_scratch_bytes;
            if can_planes {
                let sc_off = mxfp8_planes_scale_offset(m as u32, w.cols as u32);
                let a_codes = self.scratch.mxfp8_scratch;
                let a_scales = self.scratch.mxfp8_scratch + sc_off as u64;
                if !reuse_qx {
                    self.kernels.mxfp8_quantize_planes(
                        stream,
                        MxFp8QuantizePlanesParams {
                            x,
                            row_ids: 0,
                            x_dtype: DType::F32,
                            out_codes: a_codes,
                            out_scales: a_scales,
                            rows: m as u32,
                            cols: w.cols as u32,
                            enable_pdl,
                        },
                    )?;
                }
                let dense_params = MxFp8DensePlanesParams {
                    a_codes,
                    a_scales,
                    w: w.ptr,
                    y,
                    y_dtype: DType::F32,
                    ld_y: w.rows as u64,
                    m: m as u32,
                    n: w.rows as u32,
                    k: w.cols as u32,
                    enable_pdl,
                };
                if w.paired {
                    self.kernels
                        .mxfp8_dense_planes_paired(stream, dense_params)?;
                } else {
                    self.kernels.mxfp8_dense_planes(stream, dense_params)?;
                }
            } else {
                let prefill_params = MxFp8PrefillGemmParams {
                    x,
                    x_dtype: DType::F32,
                    w: w.ptr,
                    y,
                    y_dtype: DType::F32,
                    scratch: self.scratch.mxfp8_scratch,
                    scratch_bytes: self.scratch.mxfp8_scratch_bytes,
                    m: m as u32,
                    n: w.rows as u32,
                    k: w.cols as u32,
                    tile_n: 4096,
                    enable_pdl,
                };
                if w.paired {
                    self.kernels.mxfp8_prefill_gemm_paired_with_fallback(
                        stream,
                        &self.gemm,
                        prefill_params,
                    )?;
                } else {
                    self.kernels.mxfp8_prefill_gemm_with_fallback(
                        stream,
                        &self.gemm,
                        prefill_params,
                    )?;
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn linear_bf16_inner(
        &self,
        stream: CuStream,
        x: CuDevicePtr,
        w: MatrixWeightPtr,
        y: CuDevicePtr,
        m: usize,
        reuse_x: bool,
        enable_pdl: bool,
    ) -> Result<(), ModelError> {
        if m <= 8 {
            self.aux.gemv_f32_bf16_f32(
                stream,
                x,
                w.ptr,
                y,
                m as u32,
                w.rows as u32,
                w.cols as u32,
                enable_pdl,
            )?;
        } else {
            if !reuse_x {
                self.aux.f32_to_bf16_vec(
                    stream,
                    x,
                    self.scratch.bf16_x_tmp,
                    (m * w.cols) as u64,
                    enable_pdl,
                )?;
            }
            self.gemm.matmul_ex(
                stream,
                GemmExOp {
                    m,
                    n: w.rows,
                    k: w.cols,
                    a: self.scratch.bf16_x_tmp,
                    b: w.ptr,
                    c: y,
                    d: y,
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
        Ok(())
    }

    pub(super) fn linear_bf16_from_ptr(
        &self,
        stream: CuStream,
        x_bf16: CuDevicePtr,
        w: MatrixWeightPtr,
        y: CuDevicePtr,
        m: usize,
    ) -> Result<(), ModelError> {
        self.gemm.matmul_ex(
            stream,
            GemmExOp {
                m,
                n: w.rows,
                k: w.cols,
                a: x_bf16,
                b: w.ptr,
                c: y,
                d: y,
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
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn linear_matrix(
        &self,
        stream: CuStream,
        x: CuDevicePtr,
        w: MatrixWeightPtr,
        y: CuDevicePtr,
        m: usize,
        lora_layer_idx: usize,
        lora_target: Option<DenseLoraTarget>,
        enable_pdl: bool,
    ) -> Result<(), ModelError> {
        self.linear_matrix_opt_reuse(
            stream,
            x,
            w,
            y,
            m,
            lora_layer_idx,
            lora_target,
            false,
            enable_pdl,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn linear_matrix_opt_reuse(
        &self,
        stream: CuStream,
        x: CuDevicePtr,
        w: MatrixWeightPtr,
        y: CuDevicePtr,
        m: usize,
        lora_layer_idx: usize,
        lora_target: Option<DenseLoraTarget>,
        reuse_qx: bool,
        enable_pdl: bool,
    ) -> Result<(), ModelError> {
        match w.dtype {
            DType::MxFp8 => self.linear_mxfp8_inner(stream, x, w, y, m, reuse_qx, enable_pdl)?,
            DType::Bf16 => self.linear_bf16_inner(stream, x, w, y, m, reuse_qx, enable_pdl)?,
            other => {
                return Err(ModelError::InvalidConfig(format!(
                    "unsupported dense matrix dtype {other:?}"
                )));
            }
        }
        if (self.adapters.lora_active || self.adapters.force_adapter_nodes)
            && let Some(target) = lora_target
            && let Some(slot_idx) =
                lora_slot_index(self.m5_config.block_count, lora_layer_idx, target)
        {
            self.kernels.lora_apply_gemv(
                stream,
                LoraApplyGemvParams {
                    x,
                    y,
                    descs: self.adapters.lora_descs_slot,
                    slot_idx,
                    rows: m as u32,
                    in_features: w.cols as u32,
                    out_features: w.rows as u32,
                    extra_scale: 1.0,
                    enable_pdl,
                },
            )?;
        }
        Ok(())
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    pub(super) fn emit_gdp_compute(
        &self,
        stream: CuStream,
        layer_idx: usize,
        gdp_idx: usize,
        batch: usize,
        tokens_per_seq: usize,
        gdp_in: MatrixWeightPtr,
        gdp_ab: MatrixWeightPtr,
        gdp_conv: CuDevicePtr,
        gdp_a_log: CuDevicePtr,
        gdp_dt_bias: CuDevicePtr,
        gdp_norm: CuDevicePtr,
        gdp_out: MatrixWeightPtr,
        record_gdp_replay: bool,
        aligned_ckpt: Option<(usize, CuDevicePtr, CuDevicePtr)>,
        enable_pdl: bool,
    ) -> Result<(), ModelError> {
        self.emit_gdp_compute_opt(
            stream,
            layer_idx,
            gdp_idx,
            batch,
            tokens_per_seq,
            gdp_in,
            gdp_ab,
            gdp_conv,
            gdp_a_log,
            gdp_dt_bias,
            gdp_norm,
            gdp_out,
            record_gdp_replay,
            aligned_ckpt,
            false,
            0,
            None,
            enable_pdl,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_gdp_compute_opt(
        &self,
        stream: CuStream,
        layer_idx: usize,
        gdp_idx: usize,
        batch: usize,
        tokens_per_seq: usize,
        gdp_in: MatrixWeightPtr,
        gdp_ab: MatrixWeightPtr,
        gdp_conv: CuDevicePtr,
        gdp_a_log: CuDevicePtr,
        gdp_dt_bias: CuDevicePtr,
        gdp_norm: CuDevicePtr,
        gdp_out: MatrixWeightPtr,
        record_gdp_replay: bool,
        aligned_ckpt: Option<(usize, CuDevicePtr, CuDevicePtr)>,
        reuse_x_qx: bool,
        pre_x_bf16: CuDevicePtr,
        stamp_base: Option<usize>,
        enable_pdl: bool,
    ) -> Result<(), ModelError> {
        let total_t = batch * tokens_per_seq;
        let conv_cols = self.m5_config.gdp_conv_cols();
        let z_dim = self.m5_config.gdp_z_dim();
        let proj_stride = conv_cols + z_dim;
        let ab_stride = self.m5_config.gdp_head_count * (1 + self.m5_config.gdp_householder_count);

        let direct_verify_save =
            record_gdp_replay && batch <= MAX_BATCH && tokens_per_seq <= MAX_VERIFY_REPLAY;
        let proj_buf = if direct_verify_save {
            self.scratch.verify_gdp_proj
                + (gdp_idx * MAX_BATCH * MAX_VERIFY_REPLAY * proj_stride * 4) as u64
        } else {
            self.scratch.gdp_proj
        };
        let ab_buf = if direct_verify_save {
            self.scratch.verify_gdp_ab
                + (gdp_idx * MAX_BATCH * MAX_VERIFY_REPLAY * ab_stride * 4) as u64
        } else {
            self.scratch.gdp_ab
        };

        let sync_sub = self.profile_gpu_phases && tokens_per_seq > 4;
        let t_lin0 = if sync_sub { Some(Instant::now()) } else { None };
        let x_gdp_in = if reuse_x_qx && pre_x_bf16 != 0 {
            0
        } else {
            self.scratch.x_attn
        };
        self.linear_matrix_opt_reuse(
            stream,
            x_gdp_in,
            gdp_in,
            proj_buf,
            total_t,
            layer_idx,
            Some(DenseLoraTarget::GdpIn),
            reuse_x_qx,
            enable_pdl,
        )?;
        if pre_x_bf16 != 0 && gdp_ab.dtype == DType::Bf16 && total_t > 8 {
            self.linear_bf16_from_ptr(stream, pre_x_bf16, gdp_ab, ab_buf, total_t)?;
        } else {
            let reuse_gdp_qx = gdp_in.dtype == DType::MxFp8
                && gdp_ab.dtype == DType::MxFp8
                && gdp_in.cols == gdp_ab.cols
                && self.can_use_mxfp8_q8_1_decode(total_t, gdp_in)
                    == self.can_use_mxfp8_q8_1_decode(total_t, gdp_ab);
            self.linear_matrix_opt_reuse(
                stream,
                self.scratch.x_attn,
                gdp_ab,
                ab_buf,
                total_t,
                layer_idx,
                Some(DenseLoraTarget::GdpAb),
                reuse_gdp_qx,
                enable_pdl,
            )?;
        }

        let ptr_off = (gdp_idx * MAX_BATCH * 8) as u64;
        let layer_stride = self.s_state_layer_bytes + self.conv_state_layer_bytes;
        if let Some((split_t, seq_s_base, ckpt_dst_dev)) = aligned_ckpt
            && batch == 1
            && split_t > 0
            && split_t < tokens_per_seq
        {
            let tail_t = tokens_per_seq - split_t;
            let src_s_layer = seq_s_base + (gdp_idx * layer_stride) as u64;
            let dst_s_layer = ckpt_dst_dev + (gdp_idx * layer_stride) as u64;
            let src_conv_layer = src_s_layer + self.s_state_layer_bytes as u64;
            let dst_conv_layer = dst_s_layer + self.s_state_layer_bytes as u64;
            self.kernels.gdp_conv_prep(
                stream,
                GdpConvPrepParams {
                    proj: proj_buf,
                    conv_w: gdp_conv,
                    conv_state: 0,
                    conv_state_ptrs: self.step_params.conv_state_ptrs + ptr_off,
                    y_out: self.scratch.gdp_conv_y,
                    batch: 1,
                    tokens_per_seq: split_t as u32,
                    conv_cols: conv_cols as u32,
                    proj_stride: proj_stride as u32,
                    enable_pdl,
                },
            )?;
            self.rt.copy_dtod_async(
                dst_conv_layer,
                src_conv_layer,
                self.conv_state_layer_bytes,
                stream,
            )?;
            self.kernels.gdp_conv_prep(
                stream,
                GdpConvPrepParams {
                    proj: proj_buf + (split_t * proj_stride * 4) as u64,
                    conv_w: gdp_conv,
                    conv_state: 0,
                    conv_state_ptrs: self.step_params.conv_state_ptrs + ptr_off,
                    y_out: self.scratch.gdp_conv_y + (split_t * conv_cols * 4) as u64,
                    batch: 1,
                    tokens_per_seq: tail_t as u32,
                    conv_cols: conv_cols as u32,
                    proj_stride: proj_stride as u32,
                    enable_pdl,
                },
            )?;
        } else {
            self.kernels.gdp_conv_prep(
                stream,
                GdpConvPrepParams {
                    proj: proj_buf,
                    conv_w: gdp_conv,
                    conv_state: 0,
                    conv_state_ptrs: self.step_params.conv_state_ptrs + ptr_off,
                    y_out: self.scratch.gdp_conv_y,
                    batch: batch as u32,
                    tokens_per_seq: tokens_per_seq as u32,
                    conv_cols: conv_cols as u32,
                    proj_stride: proj_stride as u32,
                    enable_pdl,
                },
            )?;
        }
        if let Some(base) = stamp_base {
            self.emit_decode_stamp(stream, true, base + 2, enable_pdl)?;
        }
        if let Some(t0) = t_lin0 {
            self.rt.blocking_sync_compute()?;
            self.sub_timers
                .gdp_linear_ns
                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }

        let run_scan_range =
            |tok_off: usize, seg_t: usize, seg_batch: usize| -> Result<(), ModelError> {
                let cy = self.scratch.gdp_conv_y + (tok_off * conv_cols * 4) as u64;
                let ab = ab_buf + (tok_off * ab_stride * 4) as u64;
                let out = self.scratch.gdp_o + (tok_off * z_dim * 4) as u64;
                if seg_t <= 4 || self.m5_config.gdp_householder_count != 3 {
                    self.kernels.gdp_scan(
                        stream,
                        GdpScanParams {
                            conv_y: cy,
                            ab,
                            a_log: gdp_a_log,
                            dt_bias: gdp_dt_bias,
                            s_state: 0,
                            s_state_ptrs: self.step_params.s_state_ptrs + ptr_off,
                            out,
                            batch: seg_batch as u32,
                            tokens_per_seq: seg_t as u32,
                            n_heads: self.m5_config.gdp_head_count as u32,
                            qk_dim: self.m5_config.gdp_key_dim as u32,
                            v_dim: self.m5_config.gdp_value_dim as u32,
                            num_householder: self.m5_config.gdp_householder_count as u32,
                            conv_cols: conv_cols as u32,
                            ab_stride: ab_stride as u32,
                            enable_pdl,
                        },
                    )?;
                } else {
                    let use_tf32_gdp = self.rt.caps().tc_sm80
                        && self.m5_config.gdp_key_dim == 128
                        && self.m5_config.gdp_value_dim == 64;
                    let t_gr = if sync_sub { Some(Instant::now()) } else { None };
                    let gram_params = GdpGramParams {
                        conv_y: cy,
                        ab,
                        a_log: gdp_a_log,
                        dt_bias: gdp_dt_bias,
                        q_normed: self.scratch.gdp_qn,
                        k_normed: self.scratch.gdp_kn,
                        v_out: self.scratch.gdp_vn,
                        decay_out: self.scratch.gdp_dec,
                        beta_out: self.scratch.gdp_beta,
                        gram_kk: self.scratch.gdp_gkk,
                        gram_kq: self.scratch.gdp_gkq,
                        batch: seg_batch as u32,
                        tokens_per_seq: seg_t as u32,
                        n_heads: self.m5_config.gdp_head_count as u32,
                        qk_dim: self.m5_config.gdp_key_dim as u32,
                        v_dim: self.m5_config.gdp_value_dim as u32,
                        conv_cols: conv_cols as u32,
                        ab_stride: ab_stride as u32,
                        enable_pdl,
                    };
                    if use_tf32_gdp {
                        self.kernels.gdp_gram_tf32(stream, gram_params)?;
                    } else {
                        self.kernels.gdp_gram(stream, gram_params)?;
                    }
                    if let Some(t0) = t_gr {
                        self.rt.blocking_sync_compute()?;
                        self.sub_timers
                            .gdp_gram_ns
                            .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }
                    let t_sc = if sync_sub { Some(Instant::now()) } else { None };
                    let scan_params = GdpScanPromptParams {
                        q_normed: self.scratch.gdp_qn,
                        k_normed: self.scratch.gdp_kn,
                        v_in: self.scratch.gdp_vn,
                        decay_in: self.scratch.gdp_dec,
                        beta_in: self.scratch.gdp_beta,
                        gram_kk: self.scratch.gdp_gkk,
                        gram_kq: self.scratch.gdp_gkq,
                        s_state: 0,
                        s_state_ptrs: self.step_params.s_state_ptrs + ptr_off,
                        out,
                        batch: seg_batch as u32,
                        tokens_per_seq: seg_t as u32,
                        n_heads: self.m5_config.gdp_head_count as u32,
                        qk_dim: self.m5_config.gdp_key_dim as u32,
                        v_dim: self.m5_config.gdp_value_dim as u32,
                        enable_pdl,
                    };
                    if use_tf32_gdp {
                        self.kernels.gdp_scan_prompt_tf32(stream, scan_params)?;
                    } else {
                        self.kernels.gdp_scan_prompt(stream, scan_params)?;
                    }
                    if let Some(t0) = t_sc {
                        self.rt.blocking_sync_compute()?;
                        self.sub_timers
                            .gdp_scan_ns
                            .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }
                }
                Ok(())
            };

        if let Some((split_t, seq_s_base, ckpt_dst_dev)) = aligned_ckpt
            && batch == 1
            && split_t > 0
            && split_t < tokens_per_seq
        {
            let tail_t = tokens_per_seq - split_t;
            let src_s_layer = seq_s_base + (gdp_idx * layer_stride) as u64;
            let dst_s_layer = ckpt_dst_dev + (gdp_idx * layer_stride) as u64;
            run_scan_range(0, split_t, 1)?;
            self.rt
                .copy_dtod_async(dst_s_layer, src_s_layer, self.s_state_layer_bytes, stream)?;
            run_scan_range(split_t, tail_t, 1)?;
        } else {
            run_scan_range(0, tokens_per_seq, batch)?;
        }
        if let Some(base) = stamp_base {
            self.emit_decode_stamp(stream, true, base + 3, enable_pdl)?;
        }

        let t_lin1 = if sync_sub { Some(Instant::now()) } else { None };
        let fuse_gn_q2 = total_t <= 8
            && self.rt.caps().mxfp_block_tc
            && gdp_out.dtype == DType::MxFp8
            && !self.can_use_mxfp8_q8_1_decode(total_t, gdp_out)
            && self.m5_config.gdp_value_dim == 64
            && gdp_out.cols == self.m5_config.gdp_head_count * 64
            && gdp_out.cols.is_multiple_of(128)
            && self.scratch.mxfp8_scratch_bytes
                >= total_t * (gdp_out.cols / 32) * MXFP8_QUANT2_BLOCK_BYTES;
        if fuse_gn_q2 {
            let gn_f32_out = if self.adapters.lora_active || self.adapters.force_adapter_nodes {
                self.scratch.gdp_gn
            } else {
                0
            };
            self.kernels.gdp_gate_norm_q2term(
                stream,
                GdpGateNormParams {
                    o: self.scratch.gdp_o,
                    z: proj_buf + (conv_cols * 4) as u64,
                    norm_weight: gdp_norm,
                    out: self.scratch.mxfp8_scratch,
                    num_tokens: total_t as u32,
                    n_heads: self.m5_config.gdp_head_count as u32,
                    head_dim: self.m5_config.gdp_value_dim as u32,
                    z_stride: proj_stride as u32,
                    eps: self.m5_config.rms_eps as f32,
                    enable_pdl,
                },
                gn_f32_out,
            )?;
            self.linear_matrix_opt_reuse(
                stream,
                self.scratch.gdp_gn,
                gdp_out,
                self.scratch.w_upd,
                total_t,
                layer_idx,
                Some(DenseLoraTarget::GdpOut),
                true,
                enable_pdl,
            )?;
        } else if total_t > 8
            && self.rt.caps().mxfp_block_tc
            && gdp_out.dtype == DType::MxFp8
            && self.m5_config.gdp_value_dim == 64
            && self.m5_config.gdp_head_count.is_multiple_of(2)
            && gdp_out.cols == self.m5_config.gdp_head_count * 64
            && gdp_out.cols.is_multiple_of(128)
            && mxfp8_planes_bytes(total_t as u32, gdp_out.cols as u32)
                <= self.scratch.mxfp8_scratch_bytes
        {
            let sc_off = mxfp8_planes_scale_offset(total_t as u32, gdp_out.cols as u32);
            let a_codes = self.scratch.mxfp8_scratch;
            let a_scales = self.scratch.mxfp8_scratch + sc_off as u64;
            let gn_f32_out = if self.adapters.lora_active || self.adapters.force_adapter_nodes {
                self.scratch.gdp_gn
            } else {
                0
            };
            self.kernels.gdp_gate_norm_planes(
                stream,
                GdpGateNormParams {
                    o: self.scratch.gdp_o,
                    z: proj_buf + (conv_cols * 4) as u64,
                    norm_weight: gdp_norm,
                    out: 0,
                    num_tokens: total_t as u32,
                    n_heads: self.m5_config.gdp_head_count as u32,
                    head_dim: self.m5_config.gdp_value_dim as u32,
                    z_stride: proj_stride as u32,
                    eps: self.m5_config.rms_eps as f32,
                    enable_pdl,
                },
                a_codes,
                a_scales,
                gn_f32_out,
            )?;
            self.linear_matrix_opt_reuse(
                stream,
                self.scratch.gdp_gn,
                gdp_out,
                self.scratch.w_upd,
                total_t,
                layer_idx,
                Some(DenseLoraTarget::GdpOut),
                true,
                enable_pdl,
            )?;
        } else {
            self.kernels.gdp_gate_norm(
                stream,
                GdpGateNormParams {
                    o: self.scratch.gdp_o,
                    z: proj_buf + (conv_cols * 4) as u64,
                    norm_weight: gdp_norm,
                    out: self.scratch.gdp_gn,
                    num_tokens: total_t as u32,
                    n_heads: self.m5_config.gdp_head_count as u32,
                    head_dim: self.m5_config.gdp_value_dim as u32,
                    z_stride: proj_stride as u32,
                    eps: self.m5_config.rms_eps as f32,
                    enable_pdl,
                },
            )?;

            self.linear_matrix(
                stream,
                self.scratch.gdp_gn,
                gdp_out,
                self.scratch.w_upd,
                total_t,
                layer_idx,
                Some(DenseLoraTarget::GdpOut),
                enable_pdl,
            )?;
        }
        if let Some(t0) = t_lin1 {
            self.rt.blocking_sync_compute()?;
            self.sub_timers
                .gdp_linear_ns
                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_sdsa_compute(
        &self,
        stream: CuStream,
        layer_idx: usize,
        sdsa_idx: usize,
        num_tokens: usize,
        kv_bucket: usize,
        x_attn: CuDevicePtr,
        attn_qkv: MatrixWeightPtr,
        attn_out: MatrixWeightPtr,
        idx_q: MatrixWeightPtr,
        idx_kw: MatrixWeightPtr,
        idx_q_norm: CuDevicePtr,
        idx_q_norm_b: CuDevicePtr,
        idx_k_norm: CuDevicePtr,
        idx_k_norm_b: CuDevicePtr,
        block_tables_ptr: CuDevicePtr,
        block_table_stride: usize,
        positions_ptr: CuDevicePtr,
        kv_lens_ptr: CuDevicePtr,
        seq_ids_ptr: CuDevicePtr,
        out_upd: CuDevicePtr,
        apply_lora: bool,
        enable_pdl: bool,
    ) -> Result<(), ModelError> {
        self.emit_sdsa_compute_opt(
            stream,
            layer_idx,
            sdsa_idx,
            num_tokens,
            kv_bucket,
            x_attn,
            attn_qkv,
            attn_out,
            idx_q,
            idx_kw,
            idx_q_norm,
            idx_q_norm_b,
            idx_k_norm,
            idx_k_norm_b,
            block_tables_ptr,
            block_table_stride,
            positions_ptr,
            kv_lens_ptr,
            seq_ids_ptr,
            out_upd,
            apply_lora,
            false,
            0,
            enable_pdl,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_sdsa_compute_opt(
        &self,
        stream: CuStream,
        layer_idx: usize,
        sdsa_idx: usize,
        num_tokens: usize,
        kv_bucket: usize,
        x_attn: CuDevicePtr,
        attn_qkv: MatrixWeightPtr,
        attn_out: MatrixWeightPtr,
        idx_q: MatrixWeightPtr,
        idx_kw: MatrixWeightPtr,
        idx_q_norm: CuDevicePtr,
        idx_q_norm_b: CuDevicePtr,
        idx_k_norm: CuDevicePtr,
        idx_k_norm_b: CuDevicePtr,
        block_tables_ptr: CuDevicePtr,
        block_table_stride: usize,
        positions_ptr: CuDevicePtr,
        kv_lens_ptr: CuDevicePtr,
        seq_ids_ptr: CuDevicePtr,
        out_upd: CuDevicePtr,
        apply_lora: bool,
        reuse_x_qx: bool,
        pre_x_bf16: CuDevicePtr,
        enable_pdl: bool,
    ) -> Result<(), ModelError> {
        let _ = sdsa_idx;
        let n_heads = self.m5_config.attn_head_count;
        let hd = self.m5_config.attn_head_dim;
        let q_dim = n_heads * hd;
        let kv_dim = self.m5_config.attn_head_count_kv * hd;
        let qkv_stride = q_dim + 2 * kv_dim;
        let idx_h = self.m5_config.idx_head_count;
        let idx_d = self.m5_config.idx_head_dim;
        let idx_eps = self.m5_config.idx_layer_norm_eps as f32;
        let e = self.m5_config.hidden_size;

        let sync_sub = self.profile_gpu_phases && num_tokens > 4;
        let t_sl0 = if sync_sub { Some(Instant::now()) } else { None };
        self.linear_matrix_opt_reuse(
            stream,
            x_attn,
            attn_qkv,
            self.scratch.sdsa_qkv,
            num_tokens,
            layer_idx,
            if apply_lora {
                Some(DenseLoraTarget::AttnQkv)
            } else {
                None
            },
            reuse_x_qx,
            enable_pdl,
        )?;

        self.kernels.sdsa_kv_store(
            stream,
            SdsaKvStoreParams {
                k_in: self.scratch.sdsa_qkv + (q_dim * 4) as u64,
                v_in: self.scratch.sdsa_qkv + ((q_dim + kv_dim) * 4) as u64,
                kv_pages: self.arena.base_ptr,
                block_tables: block_tables_ptr,
                positions: positions_ptr,
                seq_ids: seq_ids_ptr,
                num_tokens: num_tokens as u32,
                k_stride: qkv_stride as u32,
                v_stride: qkv_stride as u32,
                head_dim: hd as u32,
                page_bytes: self.kv_layout.page_bytes as u32,
                tokens_per_page: self.kv_layout.tokens_per_page as u32,
                kv_offset_in_page: self.kv_layout.kv_region_offset as u32,
                block_table_stride: block_table_stride as u32,
                is_bf16_kv: false,
                enable_pdl,
            },
        )?;

        let skip_idx_q = kv_bucket <= self.m5_config.idx_top_k;
        if pre_x_bf16 != 0 && idx_kw.dtype == DType::Bf16 && num_tokens > 8 {
            self.linear_bf16_from_ptr(
                stream,
                pre_x_bf16,
                idx_kw,
                self.scratch.sdsa_idx_kw,
                num_tokens,
            )?;
        } else {
            let reuse_sdsa_qx = attn_qkv.dtype == DType::MxFp8
                && idx_kw.dtype == DType::MxFp8
                && attn_qkv.cols == idx_kw.cols
                && self.can_use_mxfp8_q8_1_decode(num_tokens, attn_qkv)
                    == self.can_use_mxfp8_q8_1_decode(num_tokens, idx_kw);
            self.linear_matrix_opt_reuse(
                stream,
                x_attn,
                idx_kw,
                self.scratch.sdsa_idx_kw,
                num_tokens,
                layer_idx,
                if apply_lora {
                    Some(DenseLoraTarget::IdxKw)
                } else {
                    None
                },
                reuse_sdsa_qx,
                enable_pdl,
            )?;
        }
        if !skip_idx_q {
            self.kernels.layernorm_f32(
                stream,
                LayerNormParams {
                    x: x_attn,
                    weight: idx_q_norm,
                    bias: idx_q_norm_b,
                    out: self.scratch.sdsa_ln_q,
                    rows: num_tokens as u32,
                    cols: e as u32,
                    eps: idx_eps,
                    enable_pdl,
                },
            )?;
            self.linear_matrix(
                stream,
                self.scratch.sdsa_ln_q,
                idx_q,
                self.scratch.sdsa_idx_q,
                num_tokens,
                layer_idx,
                if apply_lora {
                    Some(DenseLoraTarget::IdxQ)
                } else {
                    None
                },
                enable_pdl,
            )?;
        }

        let kw_stride = idx_kw.rows;
        self.kernels.sdsa_idx_prepare(
            stream,
            SdsaIdxPrepareParams {
                q_idx_raw: if skip_idx_q {
                    0
                } else {
                    self.scratch.sdsa_idx_q
                },
                k_idx_raw: self.scratch.sdsa_idx_kw,
                w_raw: self.scratch.sdsa_idx_kw + (idx_d * 4) as u64,
                idx_k_norm,
                idx_k_norm_b,
                kv_pages: self.arena.base_ptr,
                block_tables: block_tables_ptr,
                positions: positions_ptr,
                seq_ids: seq_ids_ptr,
                qf_out: if skip_idx_q { 0 } else { self.scratch.sdsa_qf },
                qw_out: if skip_idx_q { 0 } else { self.scratch.sdsa_qw },
                num_tokens: num_tokens as u32,
                idx_heads: idx_h as u32,
                idx_dim: idx_d as u32,
                k_stride: kw_stride as u32,
                w_stride: kw_stride as u32,
                page_bytes: self.kv_layout.page_bytes as u32,
                tokens_per_page: self.kv_layout.tokens_per_page as u32,
                idx_offset_in_page: self.kv_layout.indexer_region_offset as u32,
                block_table_stride: block_table_stride as u32,
                eps: idx_eps,
                enable_pdl,
            },
        )?;
        if let Some(t0) = t_sl0 {
            self.rt.blocking_sync_compute()?;
            self.sub_timers
                .sdsa_linear_ns
                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }

        let k_slice_cap = self.scratch.sdsa_k_panels_cap_keys;
        let k_slice = if k_slice_cap >= SDSA_KEY_PANEL_KEYS {
            kv_bucket
                .min(k_slice_cap)
                .next_multiple_of(SDSA_KEY_PANEL_KEYS)
                .min(k_slice_cap)
        } else {
            0
        };
        let max_q_fit = self
            .scratch
            .sdsa_scores_cap_elems
            .checked_div(k_slice)
            .unwrap_or(0);
        let can_kslice_panel = !skip_idx_q
            && seq_ids_ptr == 0
            && self.rt.caps().fp8_tc
            && num_tokens >= 16
            && idx_h == 4
            && idx_d == 128
            && self.m5_config.idx_top_k <= SDSA_TOPK_RUNNING_SAMPLED_MAX_TOP_K
            && k_slice >= SDSA_KEY_PANEL_KEYS
            && max_q_fit >= 32
            && self.scratch.sdsa_k_panels != 0
            && self.scratch.sdsa_q_panels != 0
            && self.scratch.sdsa_running_cand != 0
            && self.scratch.sdsa_running_min != 0
            && self.scratch.sdsa_running_cnt != 0
            && self.kernels.has_sdsa_kslice_panel();

        if can_kslice_panel {
            let l2_target_q = (8_388_608usize / k_slice.max(1)).max(32);
            let q_sub_cap = ((max_q_fit.min(l2_target_q) / 32) * 32).clamp(32, 256);

            let t_qp = if sync_sub { Some(Instant::now()) } else { None };
            self.kernels.sdsa_idx_query_panels(
                stream,
                SdsaIdxQueryPanelsParams {
                    qf: self.scratch.sdsa_qf,
                    q_panels_out: self.scratch.sdsa_q_panels,
                    num_queries: num_tokens as u32,
                    enable_pdl,
                },
            )?;
            if let Some(t0) = t_qp {
                self.rt.blocking_sync_compute()?;
                self.sub_timers
                    .sdsa_scores_ns
                    .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }

            let mut k_end = kv_bucket;
            while k_end > 0 {
                let k_start = k_end.saturating_sub(k_slice);
                let k_count = k_end - k_start;
                let scores_stride = k_count.next_multiple_of(4);
                let is_first_slice = k_end == kv_bucket;
                let is_last_slice = k_start == 0;

                let t_kp = if sync_sub { Some(Instant::now()) } else { None };
                self.kernels.sdsa_idx_key_panels_slice(
                    stream,
                    SdsaIdxKeyPanelsSliceParams {
                        kv_pages: self.arena.base_ptr,
                        block_tables: block_tables_ptr,
                        kv_lens: kv_lens_ptr,
                        panels_out: self.scratch.sdsa_k_panels,
                        seq_id: 0,
                        k_start: k_start as u32,
                        k_count: k_count as u32,
                        page_bytes: self.kv_layout.page_bytes as u32,
                        tokens_per_page: self.kv_layout.tokens_per_page as u32,
                        idx_offset_in_page: self.kv_layout.indexer_region_offset as u32,
                        block_table_stride: block_table_stride as u32,
                        enable_pdl,
                    },
                )?;
                if let Some(t0) = t_kp {
                    self.rt.blocking_sync_compute()?;
                    self.sub_timers
                        .sdsa_scores_ns
                        .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }

                let mut q_off = 0usize;
                while q_off < num_tokens {
                    let sub_q = (num_tokens - q_off).min(q_sub_cap);
                    let q_panels_sub =
                        self.scratch.sdsa_q_panels + (q_off * SDSA_QUERY_PANEL_ROW_BYTES) as u64;
                    let qw_sub = self.scratch.sdsa_qw + (q_off * idx_h * 4) as u64;
                    let pos_sub = if positions_ptr != 0 {
                        positions_ptr + (q_off * 4) as u64
                    } else {
                        0
                    };
                    let run_cand_sub = self.scratch.sdsa_running_cand
                        + (q_off * self.m5_config.idx_top_k * 8) as u64;
                    let run_min_sub = self.scratch.sdsa_running_min + (q_off * 4) as u64;
                    let run_cnt_sub = self.scratch.sdsa_running_cnt + (q_off * 4) as u64;
                    let sel_idx_sub = self.scratch.sdsa_sel_indices
                        + (q_off * self.m5_config.idx_top_k * 4) as u64;
                    let sel_cnt_sub = self.scratch.sdsa_sel_counts + (q_off * 4) as u64;

                    let t_sc = if sync_sub { Some(Instant::now()) } else { None };
                    self.kernels.sdsa_idx_panel_scores(
                        stream,
                        SdsaIdxPanelScoresParams {
                            q_panels: q_panels_sub,
                            qw: qw_sub,
                            kv_lens: kv_lens_ptr,
                            q_positions: pos_sub,
                            seq_ids: 0,
                            k_panels: self.scratch.sdsa_k_panels,
                            scores_out: self.scratch.sdsa_scores,
                            sub_q: sub_q as u32,
                            k_start: k_start as u32,
                            k_count: k_count as u32,
                            scores_stride: scores_stride as u32,
                            top_k: self.m5_config.idx_top_k as u32,
                            causal: true,
                            stream_stores: false,
                            enable_pdl,
                        },
                    )?;
                    if let Some(t0) = t_sc {
                        self.rt.blocking_sync_compute()?;
                        self.sub_timers
                            .sdsa_scores_ns
                            .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }

                    let t_tk = if sync_sub { Some(Instant::now()) } else { None };
                    self.kernels.sdsa_idx_topk_running_sampled(
                        stream,
                        SdsaIdxTopkRunningSampledParams {
                            scores: self.scratch.sdsa_scores,
                            kv_lens: kv_lens_ptr,
                            q_positions: pos_sub,
                            seq_ids: 0,
                            running_cand: run_cand_sub,
                            running_min: run_min_sub,
                            running_cnt: run_cnt_sub,
                            out_indices: sel_idx_sub,
                            out_counts: sel_cnt_sub,
                            sub_q: sub_q as u32,
                            k_start: k_start as u32,
                            k_count: k_count as u32,
                            scores_stride: scores_stride as u32,
                            top_k: self.m5_config.idx_top_k as u32,
                            causal: true,
                            is_first_slice,
                            is_last_slice,
                            reverse_slices: true,
                            enable_pdl,
                        },
                    )?;
                    if let Some(t0) = t_tk {
                        self.rt.blocking_sync_compute()?;
                        self.sub_timers
                            .sdsa_topk_ns
                            .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }
                    q_off += sub_q;
                }
                k_end = k_start;
            }
        } else {
            let scores_stride = kv_bucket.max(1);
            let max_q_per_sub = (self.scratch.sdsa_scores_cap_elems / scores_stride).max(1);
            let mut q_off = 0usize;
            while q_off < num_tokens {
                let sub_q = (num_tokens - q_off).min(max_q_per_sub);
                let qf_sub = self.scratch.sdsa_qf + (q_off * idx_h * idx_d * 4) as u64;
                let qw_sub = self.scratch.sdsa_qw + (q_off * idx_h * 4) as u64;
                let pos_sub = if positions_ptr != 0 {
                    positions_ptr + (q_off * 4) as u64
                } else {
                    0
                };
                let seq_sub = if seq_ids_ptr != 0 {
                    seq_ids_ptr + (q_off * 4) as u64
                } else {
                    0
                };
                let sel_idx_sub =
                    self.scratch.sdsa_sel_indices + (q_off * self.m5_config.idx_top_k * 4) as u64;
                let sel_cnt_sub = self.scratch.sdsa_sel_counts + (q_off * 4) as u64;

                if !skip_idx_q {
                    let t_sc = if sync_sub { Some(Instant::now()) } else { None };
                    self.kernels.sdsa_idx_scores(
                        stream,
                        SdsaIdxScoresParams {
                            qf: qf_sub,
                            qw: qw_sub,
                            kv_pages: self.arena.base_ptr,
                            block_tables: block_tables_ptr,
                            kv_lens: kv_lens_ptr,
                            q_positions: pos_sub,
                            seq_ids: seq_sub,
                            scores_out: self.scratch.sdsa_scores,
                            num_queries: sub_q as u32,
                            max_kv_len: kv_bucket as u32,
                            scores_stride: scores_stride as u32,
                            idx_heads: idx_h as u32,
                            idx_dim: idx_d as u32,
                            page_bytes: self.kv_layout.page_bytes as u32,
                            tokens_per_page: self.kv_layout.tokens_per_page as u32,
                            idx_offset_in_page: self.kv_layout.indexer_region_offset as u32,
                            block_table_stride: block_table_stride as u32,
                            causal: true,
                            enable_pdl,
                        },
                    )?;
                    if let Some(t0) = t_sc {
                        self.rt.blocking_sync_compute()?;
                        self.sub_timers
                            .sdsa_scores_ns
                            .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }
                }

                let t_tk = if sync_sub { Some(Instant::now()) } else { None };
                self.kernels.sdsa_idx_topk(
                    stream,
                    SdsaIdxTopkParams {
                        scores: self.scratch.sdsa_scores,
                        kv_lens: kv_lens_ptr,
                        q_positions: pos_sub,
                        seq_ids: seq_sub,
                        out_indices: sel_idx_sub,
                        out_counts: sel_cnt_sub,
                        num_queries: sub_q as u32,
                        scores_stride: scores_stride as u32,
                        top_k: self.m5_config.idx_top_k as u32,
                        causal: true,
                        enable_pdl,
                        scratch: self.scratch.sdsa_topk_scratch,
                        scratch_bytes: self.scratch.sdsa_topk_scratch_bytes,
                    },
                )?;
                if let Some(t0) = t_tk {
                    self.rt.blocking_sync_compute()?;
                    self.sub_timers
                        .sdsa_topk_ns
                        .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
                q_off += sub_q;
            }
        }

        let t_at = if sync_sub { Some(Instant::now()) } else { None };
        self.kernels.sdsa_attend_with_scratch(
            stream,
            SdsaAttendParams {
                q: self.scratch.sdsa_qkv,
                kv_pages: self.arena.base_ptr,
                block_tables: block_tables_ptr,
                sel_indices: self.scratch.sdsa_sel_indices,
                sel_counts: self.scratch.sdsa_sel_counts,
                seq_ids: seq_ids_ptr,
                out: self.scratch.sdsa_attn_cat,
                num_queries: num_tokens as u32,
                q_stride: qkv_stride as u32,
                top_k_stride: self.m5_config.idx_top_k as u32,
                num_q_heads: n_heads as u32,
                head_dim: hd as u32,
                page_bytes: self.kv_layout.page_bytes as u32,
                tokens_per_page: self.kv_layout.tokens_per_page as u32,
                kv_offset_in_page: self.kv_layout.kv_region_offset as u32,
                block_table_stride: block_table_stride as u32,
                scale: 1.0f32 / (hd as f32).sqrt(),
                is_bf16_kv: false,
                enable_pdl,
            },
            self.scratch.sdsa_topk_scratch,
            self.scratch.sdsa_topk_scratch_bytes,
            kv_bucket.min(self.m5_config.idx_top_k) as u32,
        )?;
        if let Some(t0) = t_at {
            self.rt.blocking_sync_compute()?;
            self.sub_timers
                .sdsa_attend_ns
                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }

        let t_sl1 = if sync_sub { Some(Instant::now()) } else { None };
        self.linear_matrix(
            stream,
            self.scratch.sdsa_attn_cat,
            attn_out,
            out_upd,
            num_tokens,
            layer_idx,
            if apply_lora {
                Some(DenseLoraTarget::AttnOut)
            } else {
                None
            },
            enable_pdl,
        )?;
        if let Some(t0) = t_sl1 {
            self.rt.blocking_sync_compute()?;
            self.sub_timers
                .sdsa_linear_ns
                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_shared_expert(
        &self,
        stream: CuStream,
        layer_idx: usize,
        num_tokens: usize,
        x_ffn: CuDevicePtr,
        shexp_up: MatrixWeightPtr,
        shexp_down: MatrixWeightPtr,
        out: CuDevicePtr,
        apply_lora: bool,
        enable_pdl: bool,
    ) -> Result<(), ModelError> {
        self.emit_shared_expert_opt(
            stream, layer_idx, num_tokens, x_ffn, shexp_up, shexp_down, out, apply_lora, false,
            enable_pdl,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_shared_expert_opt(
        &self,
        stream: CuStream,
        layer_idx: usize,
        num_tokens: usize,
        x_ffn: CuDevicePtr,
        shexp_up: MatrixWeightPtr,
        shexp_down: MatrixWeightPtr,
        out: CuDevicePtr,
        apply_lora: bool,
        reuse_x_qx: bool,
        enable_pdl: bool,
    ) -> Result<(), ModelError> {
        let exp_ff = self.m5_config.expert_feed_forward_length;
        let clamp = self.m5_config.activation_clamp as f32;
        let use_fused = num_tokens > 8
            && self.rt.caps().mxfp_block_tc
            && !self.adapters.lora_active
            && !self.adapters.force_adapter_nodes
            && shexp_up.dtype == DType::MxFp8
            && shexp_down.dtype == DType::MxFp8
            && shexp_up.cols.is_multiple_of(128)
            && exp_ff.is_multiple_of(128)
            && clamp > 0.0
            && mxfp8_planes_bytes(num_tokens as u32, shexp_up.cols as u32)
                <= self.scratch.mxfp8_scratch_bytes;
        if use_fused {
            let in_sc_off = mxfp8_planes_scale_offset(num_tokens as u32, shexp_up.cols as u32);
            let a_codes = self.scratch.mxfp8_scratch;
            let a_scales = self.scratch.mxfp8_scratch + in_sc_off as u64;
            let mid_sc_off = mxfp8_planes_scale_offset(num_tokens as u32, exp_ff as u32);
            let mid_codes = self.scratch.shexp_h;
            let mid_scales = self.scratch.shexp_h + mid_sc_off as u64;
            if !reuse_x_qx {
                self.kernels.mxfp8_quantize_planes(
                    stream,
                    MxFp8QuantizePlanesParams {
                        x: x_ffn,
                        row_ids: 0,
                        x_dtype: DType::F32,
                        out_codes: a_codes,
                        out_scales: a_scales,
                        rows: num_tokens as u32,
                        cols: shexp_up.cols as u32,
                        enable_pdl,
                    },
                )?;
            }
            self.kernels.mxfp8_dense_planes_relu2(
                stream,
                MxFp8DenseRelu2Params {
                    a_codes,
                    a_scales,
                    w: shexp_up.ptr,
                    out_codes: mid_codes,
                    out_scales: mid_scales,
                    relu2_cap: clamp,
                    m: num_tokens as u32,
                    n: exp_ff as u32,
                    k: shexp_up.cols as u32,
                    enable_pdl,
                },
            )?;
            let dense_params = MxFp8DensePlanesParams {
                a_codes: mid_codes,
                a_scales: mid_scales,
                w: shexp_down.ptr,
                y: out,
                y_dtype: DType::F32,
                ld_y: shexp_down.rows as u64,
                m: num_tokens as u32,
                n: shexp_down.rows as u32,
                k: exp_ff as u32,
                enable_pdl,
            };
            if shexp_down.paired {
                self.kernels
                    .mxfp8_dense_planes_paired(stream, dense_params)?;
            } else {
                self.kernels.mxfp8_dense_planes(stream, dense_params)?;
            }
            return Ok(());
        }
        let x_q8_bytes = align_up(
            mxfp8_q8_1_bytes(num_tokens as u32, shexp_up.cols as u32),
            256,
        );
        let use_fused_pair_decode = self
            .can_use_fused_pair_decode(num_tokens, shexp_up, shexp_down, exp_ff, clamp, apply_lora);
        if use_fused_pair_decode {
            let x_q8_ptr = self.scratch.mxfp8_scratch;
            let mid_q8_ptr = x_q8_ptr + x_q8_bytes as u64;
            self.kernels.mxfp8_decode_gemv_q8_1_relu2_q8_1(
                stream,
                MxFp8DecodeGemvRelu2Q81Params {
                    x_f32: x_ffn,
                    x_q8_1: 0,
                    q8_scratch: x_q8_ptr,
                    w: shexp_up.ptr,
                    out_q8_1: mid_q8_ptr,
                    out_f32: 0,
                    m: num_tokens as u32,
                    n: exp_ff as u32,
                    k: shexp_up.cols as u32,
                    clamp,
                    enable_pdl,
                },
            )?;
            self.kernels.mxfp8_pair_down_q8_1(
                stream,
                MxFp8PairDownQ81Params {
                    w_paired: shexp_down.ptr,
                    x_q8_1: mid_q8_ptr,
                    y: out,
                    ld_y: shexp_down.rows as u64,
                    m: num_tokens as u32,
                    n: shexp_down.rows as u32,
                    k: exp_ff as u32,
                    discard_x_q8: true,
                    enable_pdl,
                },
            )?;
            return Ok(());
        }
        self.linear_matrix_opt_reuse(
            stream,
            x_ffn,
            shexp_up,
            self.scratch.shexp_h,
            num_tokens,
            layer_idx,
            if apply_lora {
                Some(DenseLoraTarget::ShexpUp)
            } else {
                None
            },
            reuse_x_qx,
            enable_pdl,
        )?;
        let q_bytes = num_tokens * (exp_ff / 32) * MXFP8_QUANT2_BLOCK_BYTES;
        let can_fused_relu2_q = num_tokens <= 8
            && self.rt.caps().mxfp_block_tc
            && shexp_down.dtype == DType::MxFp8
            && !self.can_use_mxfp8_q8_1_decode(num_tokens, shexp_down)
            && shexp_down.cols == exp_ff
            && exp_ff.is_multiple_of(128)
            && self.scratch.mxfp8_scratch_bytes >= q_bytes;
        if can_fused_relu2_q {
            self.kernels.mxfp8_quantize_x_2term_relu2(
                stream,
                self.scratch.shexp_h,
                self.scratch.mxfp8_scratch,
                num_tokens as u32,
                exp_ff as u32,
                clamp,
                apply_lora && (self.adapters.lora_active || self.adapters.force_adapter_nodes),
                enable_pdl,
            )?;
            self.linear_matrix_opt_reuse(
                stream,
                self.scratch.shexp_h,
                shexp_down,
                out,
                num_tokens,
                layer_idx,
                if apply_lora {
                    Some(DenseLoraTarget::ShexpDown)
                } else {
                    None
                },
                true,
                enable_pdl,
            )?;
        } else {
            self.kernels.relu2_q8_1(
                stream,
                Relu2Q81Params {
                    x: self.scratch.shexp_h,
                    out_q8_1: 0,
                    out_f32: self.scratch.shexp_h,
                    rows: num_tokens as u32,
                    cols: exp_ff as u32,
                    clamp,
                    enable_pdl,
                },
            )?;
            self.linear_matrix(
                stream,
                self.scratch.shexp_h,
                shexp_down,
                out,
                num_tokens,
                layer_idx,
                if apply_lora {
                    Some(DenseLoraTarget::ShexpDown)
                } else {
                    None
                },
                enable_pdl,
            )?;
        }
        Ok(())
    }

    pub(super) fn emit_moe_router_and_lat_down(
        &self,
        stream: CuStream,
        layer_idx: usize,
        moe: &MoeWeightPtrs,
        num_tokens: usize,
        apply_lora: bool,
        enable_pdl: bool,
    ) -> Result<(), ModelError> {
        self.emit_moe_router_and_lat_down_opt(
            stream, layer_idx, moe, num_tokens, apply_lora, false, enable_pdl,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_moe_router_and_lat_down_opt(
        &self,
        stream: CuStream,
        layer_idx: usize,
        moe: &MoeWeightPtrs,
        num_tokens: usize,
        apply_lora: bool,
        preconverted_bf16: bool,
        enable_pdl: bool,
    ) -> Result<(), ModelError> {
        let lora_blocked =
            apply_lora && (self.adapters.lora_active || self.adapters.force_adapter_nodes);
        if num_tokens <= 8
            && moe.moe_router.dtype == DType::Bf16
            && moe.moe_lat_down.dtype == DType::Bf16
            && self.m5_config.expert_used_count == 10
            && (10..=1024).contains(&self.expert_count)
            && !lora_blocked
        {
            self.kernels.moe_router_early_bf16(
                stream,
                MoeRouterEarlyBf16Params {
                    x: self.scratch.x_routed,
                    w_bf16: moe.moe_router.ptr,
                    logits: self.scratch.moe_router_logits,
                    m: num_tokens as u32,
                    num_experts: self.expert_count as u32,
                    hidden_size: self.m5_config.hidden_size as u32,
                    enable_pdl,
                },
            )?;
            self.kernels.moe_router_latent_top10(
                stream,
                MoeRouterLatentTop10Params {
                    logits: self.scratch.moe_router_logits,
                    bias: moe.moe_router_bias,
                    x: self.scratch.x_routed,
                    w_lat_bf16: moe.moe_lat_down.ptr,
                    out_ids: self.scratch.moe_expert_ids,
                    out_weights: self.scratch.moe_expert_weights,
                    out_lat: self.scratch.moe_lat,
                    m: num_tokens as u32,
                    num_experts: self.expert_count as u32,
                    top_k: self.m5_config.expert_used_count as u32,
                    hidden_size: self.m5_config.hidden_size as u32,
                    latent_dim: self.m5_config.expert_latent_length as u32,
                    routed_scale: self.m5_config.expert_weights_scale as f32,
                    enable_pdl,
                },
            )?;
            return Ok(());
        }
        let parallel_bf16 = num_tokens <= 8
            && moe.moe_router.dtype == DType::Bf16
            && moe.moe_lat_down.dtype == DType::Bf16;
        if parallel_bf16 {
            let side = self.side_fj.fork(stream)?;
            self.linear_matrix(
                side,
                self.scratch.x_routed,
                moe.moe_lat_down,
                self.scratch.moe_lat,
                num_tokens,
                layer_idx,
                if apply_lora {
                    Some(DenseLoraTarget::MoeLatDown)
                } else {
                    None
                },
                enable_pdl,
            )?;
            self.linear_matrix(
                stream,
                self.scratch.x_routed,
                moe.moe_router,
                self.scratch.moe_router_logits,
                num_tokens,
                layer_idx,
                None,
                enable_pdl,
            )?;
            self.kernels.moe_router_sigmoid_top10(
                stream,
                MoeRouterSigmoidTop10Params {
                    logits: self.scratch.moe_router_logits,
                    bias: moe.moe_router_bias,
                    out_ids: self.scratch.moe_expert_ids,
                    out_weights: self.scratch.moe_expert_weights,
                    num_tokens: num_tokens as u32,
                    num_experts: self.expert_count as u32,
                    top_k: self.m5_config.expert_used_count as u32,
                    routed_scale: self.m5_config.expert_weights_scale as f32,
                    enable_pdl,
                },
            )?;
            self.side_fj.join(stream)?;
            return Ok(());
        }
        let x_in = if preconverted_bf16 {
            0
        } else {
            self.scratch.x_routed
        };
        self.linear_matrix_opt_reuse(
            stream,
            x_in,
            moe.moe_router,
            self.scratch.moe_router_logits,
            num_tokens,
            layer_idx,
            None,
            preconverted_bf16,
            enable_pdl,
        )?;
        self.kernels.moe_router_sigmoid_top10(
            stream,
            MoeRouterSigmoidTop10Params {
                logits: self.scratch.moe_router_logits,
                bias: moe.moe_router_bias,
                out_ids: self.scratch.moe_expert_ids,
                out_weights: self.scratch.moe_expert_weights,
                num_tokens: num_tokens as u32,
                num_experts: self.expert_count as u32,
                top_k: self.m5_config.expert_used_count as u32,
                routed_scale: self.m5_config.expert_weights_scale as f32,
                enable_pdl,
            },
        )?;
        let reuse_moe_qx = preconverted_bf16
            || (moe.moe_router.dtype == moe.moe_lat_down.dtype
                && matches!(moe.moe_router.dtype, DType::MxFp8 | DType::Bf16)
                && moe.moe_router.cols == moe.moe_lat_down.cols
                && (moe.moe_router.dtype != DType::MxFp8
                    || self.can_use_mxfp8_q8_1_decode(num_tokens, moe.moe_router)
                        == self.can_use_mxfp8_q8_1_decode(num_tokens, moe.moe_lat_down)));
        self.linear_matrix_opt_reuse(
            stream,
            x_in,
            moe.moe_lat_down,
            self.scratch.moe_lat,
            num_tokens,
            layer_idx,
            if apply_lora {
                Some(DenseLoraTarget::MoeLatDown)
            } else {
                None
            },
            reuse_moe_qx,
            enable_pdl,
        )?;
        Ok(())
    }

    pub(super) fn emit_moe_vram_grouped_gemv(
        &self,
        stream: CuStream,
        moe_idx: usize,
        batch: usize,
        enable_pdl: bool,
    ) -> Result<(), ModelError> {
        let top_k = self.m5_config.expert_used_count;
        let num_tasks = batch * top_k;
        let exp_ff = self.m5_config.expert_feed_forward_length;
        let exp_lat = self.m5_config.expert_latent_length;
        let clamp = self.m5_config.activation_clamp as f32;
        let exp_tab = self.step_params.expert_tables + (moe_idx * self.expert_count * 8) as u64;
        let task_tok_ids = if batch == 1 {
            self.step_params.task_tok_ids_b1
        } else if batch == 2 {
            self.step_params.task_tok_ids_b2
        } else {
            self.scratch.prefill_tok_ids
        };

        let q_lat_bytes = align_up(batch * (exp_lat / 32) * MXFP4_QUANT3_BLOCK_BYTES, 256);
        let q_exp_bytes = num_tasks * (exp_ff / 32) * MXFP4_QUANT3_BLOCK_BYTES;
        let can_smem_down = self.rt.caps().mxfp_block_tc
            && exp_ff >= 2048
            && exp_ff.is_multiple_of(256)
            && self.expert_up_bytes.is_multiple_of(4)
            && self.expert_blob_bytes.is_multiple_of(4);
        if (2..=MAX_GRAPH_TOKENS).contains(&batch)
            && num_tasks <= 80
            && (self.all_on_card || self.bell.is_some())
            && self.rt.caps().mxfp_block_tc
            && exp_lat.is_multiple_of(32)
            && exp_ff.is_multiple_of(32)
            && q_lat_bytes + q_exp_bytes <= self.scratch.decode_moe_q_scratch_bytes
        {
            let qx_lat = self.scratch.decode_moe_q_scratch;
            let qx_exp_h = self.scratch.decode_moe_q_scratch + q_lat_bytes as u64;
            self.kernels.moe_group_hot_small(
                stream,
                MoeGroupHotSmallParams {
                    expert_ids: self.scratch.moe_expert_ids,
                    expert_table: exp_tab,
                    group_eids: self.scratch.prefill_group_eids[0],
                    group_offs: self.scratch.prefill_group_offs[0],
                    sorted_tids: self.scratch.prefill_sorted_tids[0],
                    total_tasks: num_tasks as u32,
                    num_experts: self.expert_count as u32,
                    max_groups: num_tasks as u32,
                    enable_pdl,
                },
            )?;
            self.kernels.mxfp4_quantize_x_3term(
                stream,
                MxFp4QuantizeXParams {
                    x: self.scratch.moe_lat,
                    out_q: qx_lat,
                    rows: batch as u32,
                    k: exp_lat as u32,
                    enable_pdl,
                },
            )?;
            self.kernels.mxfp4_moe_prefill_grouped_gemm_prequant(
                stream,
                MxFp4MoePrefillGroupedGemmPrequantParams {
                    qx: qx_lat,
                    expert_table: exp_tab,
                    task_expert_ids: self.scratch.moe_expert_ids,
                    task_token_ids: self.scratch.prefill_tok_ids,
                    task_weights: 0,
                    group_expert_ids: self.scratch.prefill_group_eids[0],
                    group_offsets: self.scratch.prefill_group_offs[0],
                    sorted_task_ids: self.scratch.prefill_sorted_tids[0],
                    y: self.scratch.decode_moe_exp_h,
                    blob_offset_bytes: 0,
                    num_groups: num_tasks as u32,
                    max_group_len: batch as u32,
                    num_tasks: num_tasks as u32,
                    num_experts: self.expert_count as u32,
                    n: exp_ff as u32,
                    k: exp_lat as u32,
                    relu2_clamp: clamp,
                    zero_missing: false,
                    enable_pdl,
                },
            )?;
            if self.down_colmajor
                && mxfp4_sparse_down_fits(exp_lat, exp_ff)
                && self.expert_up_bytes.is_multiple_of(16)
            {
                let ng = exp_ff / 32;
                let q8_bytes = align_up(num_tasks * ng * 36, 256);
                let mask_ptr = qx_exp_h + q8_bytes as u64;
                self.aux.relu2_q8_1_mask(
                    stream,
                    self.scratch.decode_moe_exp_h,
                    qx_exp_h,
                    mask_ptr,
                    self.scratch.prefill_sorted_tids[0],
                    num_tasks as u32,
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
                    0,
                    0,
                    self.scratch.prefill_sorted_tids[0],
                    self.scratch.moe_gpu_out,
                    self.expert_up_bytes as u64,
                    num_tasks as u32,
                    num_tasks as u32,
                    self.expert_count as u32,
                    exp_lat as u32,
                    exp_ff as u32,
                    true,
                    false,
                    enable_pdl,
                )?;
            } else if can_smem_down {
                self.aux.mxfp4_quantize_x_3term_indexed(
                    stream,
                    self.scratch.decode_moe_exp_h,
                    qx_exp_h,
                    self.scratch.prefill_sorted_tids[0],
                    num_tasks as u32,
                    exp_ff as u32,
                    enable_pdl,
                )?;
                self.aux.mxfp4_moe_smem_splitk_prequant(
                    stream,
                    qx_exp_h,
                    exp_tab,
                    self.scratch.moe_expert_ids,
                    0,
                    self.scratch.moe_expert_weights,
                    self.scratch.prefill_group_eids[0],
                    self.scratch.prefill_group_offs[0],
                    self.scratch.prefill_sorted_tids[0],
                    self.scratch.moe_gpu_out,
                    self.expert_up_bytes as u64,
                    num_tasks as u32,
                    num_tasks as u32,
                    self.expert_count as u32,
                    exp_lat as u32,
                    exp_ff as u32,
                    0.0,
                    false,
                    enable_pdl,
                )?;
            } else {
                self.aux.mxfp4_quantize_x_3term_indexed(
                    stream,
                    self.scratch.decode_moe_exp_h,
                    qx_exp_h,
                    self.scratch.prefill_sorted_tids[0],
                    num_tasks as u32,
                    exp_ff as u32,
                    enable_pdl,
                )?;
                self.kernels.mxfp4_moe_prefill_grouped_gemm_prequant(
                    stream,
                    MxFp4MoePrefillGroupedGemmPrequantParams {
                        qx: qx_exp_h,
                        expert_table: exp_tab,
                        task_expert_ids: self.scratch.moe_expert_ids,
                        task_token_ids: 0,
                        task_weights: self.scratch.moe_expert_weights,
                        group_expert_ids: self.scratch.prefill_group_eids[0],
                        group_offsets: self.scratch.prefill_group_offs[0],
                        sorted_task_ids: self.scratch.prefill_sorted_tids[0],
                        y: self.scratch.moe_gpu_out,
                        blob_offset_bytes: self.expert_up_bytes as u64,
                        num_groups: num_tasks as u32,
                        max_group_len: batch as u32,
                        num_tasks: num_tasks as u32,
                        num_experts: self.expert_count as u32,
                        n: exp_lat as u32,
                        k: exp_ff as u32,
                        relu2_clamp: 0.0,
                        zero_missing: false,
                        enable_pdl,
                    },
                )?;
            }
        } else if !self.rt.caps().mxfp_block_tc
            && (2..=MAX_GRAPH_TOKENS).contains(&batch)
            && num_tasks <= 80
            && (self.all_on_card || self.bell.is_some())
            && exp_lat.is_multiple_of(32)
            && exp_ff.is_multiple_of(32)
        {
            self.kernels.moe_group_hot_small(
                stream,
                MoeGroupHotSmallParams {
                    expert_ids: self.scratch.moe_expert_ids,
                    expert_table: exp_tab,
                    group_eids: self.scratch.prefill_group_eids[0],
                    group_offs: self.scratch.prefill_group_offs[0],
                    sorted_tids: self.scratch.prefill_sorted_tids[0],
                    total_tasks: num_tasks as u32,
                    num_experts: self.expert_count as u32,
                    max_groups: num_tasks as u32,
                    enable_pdl,
                },
            )?;
            self.kernels.mxfp4_moe_prefill_grouped_gemm(
                stream,
                caldera_cuda::MxFp4MoePrefillGroupedGemmParams {
                    x: self.scratch.moe_lat,
                    expert_table: exp_tab,
                    task_expert_ids: self.scratch.moe_expert_ids,
                    task_token_ids: task_tok_ids,
                    task_weights: 0,
                    group_expert_ids: self.scratch.prefill_group_eids[0],
                    group_offsets: self.scratch.prefill_group_offs[0],
                    sorted_task_ids: self.scratch.prefill_sorted_tids[0],
                    y: self.scratch.decode_moe_exp_h,
                    blob_offset_bytes: 0,
                    num_groups: num_tasks as u32,
                    max_group_len: batch as u32,
                    num_tasks: num_tasks as u32,
                    num_experts: self.expert_count as u32,
                    n: exp_ff as u32,
                    k: exp_lat as u32,
                    relu2_clamp: clamp,
                    zero_missing: false,
                    enable_pdl,
                },
            )?;
            if self.down_colmajor
                && mxfp4_sparse_down_fits(exp_lat, exp_ff)
                && self.expert_up_bytes.is_multiple_of(16)
            {
                let ng = exp_ff / 32;
                let q8_bytes = align_up(num_tasks * ng * 36, 256);
                let mask_bytes = align_up(num_tasks * ng * 4, 256);
                if q8_bytes + mask_bytes > self.scratch.decode_moe_q_scratch_bytes {
                    return Err(ModelError::InvalidConfig(format!(
                        "decode_moe_q_scratch {} < needed {} for sparse down",
                        self.scratch.decode_moe_q_scratch_bytes,
                        q8_bytes + mask_bytes
                    )));
                }
                let q8_ptr = self.scratch.decode_moe_q_scratch;
                let mask_ptr = q8_ptr + q8_bytes as u64;
                self.aux.relu2_q8_1_mask(
                    stream,
                    self.scratch.decode_moe_exp_h,
                    q8_ptr,
                    mask_ptr,
                    self.scratch.prefill_sorted_tids[0],
                    num_tasks as u32,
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
                    0,
                    0,
                    self.scratch.prefill_sorted_tids[0],
                    self.scratch.moe_gpu_out,
                    self.expert_up_bytes as u64,
                    num_tasks as u32,
                    num_tasks as u32,
                    self.expert_count as u32,
                    exp_lat as u32,
                    exp_ff as u32,
                    true,
                    false,
                    enable_pdl,
                )?;
            } else {
                self.kernels.mxfp4_moe_prefill_grouped_gemm(
                    stream,
                    caldera_cuda::MxFp4MoePrefillGroupedGemmParams {
                        x: self.scratch.decode_moe_exp_h,
                        expert_table: exp_tab,
                        task_expert_ids: self.scratch.moe_expert_ids,
                        task_token_ids: 0,
                        task_weights: self.scratch.moe_expert_weights,
                        group_expert_ids: self.scratch.prefill_group_eids[0],
                        group_offsets: self.scratch.prefill_group_offs[0],
                        sorted_task_ids: self.scratch.prefill_sorted_tids[0],
                        y: self.scratch.moe_gpu_out,
                        blob_offset_bytes: self.expert_up_bytes as u64,
                        num_groups: num_tasks as u32,
                        max_group_len: batch as u32,
                        num_tasks: num_tasks as u32,
                        num_experts: self.expert_count as u32,
                        n: exp_lat as u32,
                        k: exp_ff as u32,
                        relu2_clamp: 0.0,
                        zero_missing: false,
                        enable_pdl,
                    },
                )?;
            }
        } else if self.rt.caps().mxfp_block_tc
            && exp_lat.is_multiple_of(32)
            && exp_ff.is_multiple_of(32)
            && self.scratch.decode_moe_q_scratch_bytes >= q_lat_bytes.max(q_exp_bytes)
        {
            self.kernels.mxfp4_quantize_x_3term(
                stream,
                MxFp4QuantizeXParams {
                    x: self.scratch.moe_lat,
                    out_q: self.scratch.decode_moe_q_scratch,
                    rows: batch as u32,
                    k: exp_lat as u32,
                    enable_pdl,
                },
            )?;
            self.kernels.mxfp4_moe_grouped_gemv_prequant(
                stream,
                MxFp4MoeGroupedGemvPrequantParams {
                    qx: self.scratch.decode_moe_q_scratch,
                    expert_table: exp_tab,
                    task_expert_ids: self.scratch.moe_expert_ids,
                    task_token_ids: task_tok_ids,
                    task_weights: 0,
                    y: self.scratch.decode_moe_exp_h,
                    blob_offset_bytes: 0,
                    num_tasks: num_tasks as u32,
                    num_experts: self.expert_count as u32,
                    n: exp_ff as u32,
                    k: exp_lat as u32,
                    relu2_clamp: clamp,
                    zero_missing: true,
                    enable_pdl,
                },
            )?;
            if self.down_colmajor
                && mxfp4_sparse_down_fits(exp_lat, exp_ff)
                && self.expert_up_bytes.is_multiple_of(16)
            {
                let ng = exp_ff / 32;
                let q8_bytes = align_up(num_tasks * ng * 36, 256);
                let q8_ptr = self.scratch.decode_moe_q_scratch;
                let mask_ptr = q8_ptr + q8_bytes as u64;
                self.aux.relu2_q8_1_mask(
                    stream,
                    self.scratch.decode_moe_exp_h,
                    q8_ptr,
                    mask_ptr,
                    0,
                    num_tasks as u32,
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
                    0,
                    0,
                    0,
                    self.scratch.moe_gpu_out,
                    self.expert_up_bytes as u64,
                    num_tasks as u32,
                    num_tasks as u32,
                    self.expert_count as u32,
                    exp_lat as u32,
                    exp_ff as u32,
                    false,
                    true,
                    enable_pdl,
                )?;
            } else {
                self.kernels.mxfp4_quantize_x_3term(
                    stream,
                    MxFp4QuantizeXParams {
                        x: self.scratch.decode_moe_exp_h,
                        out_q: self.scratch.decode_moe_q_scratch,
                        rows: num_tasks as u32,
                        k: exp_ff as u32,
                        enable_pdl,
                    },
                )?;
                self.kernels.mxfp4_moe_grouped_gemv_prequant(
                    stream,
                    MxFp4MoeGroupedGemvPrequantParams {
                        qx: self.scratch.decode_moe_q_scratch,
                        expert_table: exp_tab,
                        task_expert_ids: self.scratch.moe_expert_ids,
                        task_token_ids: 0,
                        task_weights: self.scratch.moe_expert_weights,
                        y: self.scratch.moe_gpu_out,
                        blob_offset_bytes: self.expert_up_bytes as u64,
                        num_tasks: num_tasks as u32,
                        num_experts: self.expert_count as u32,
                        n: exp_lat as u32,
                        k: exp_ff as u32,
                        relu2_clamp: 0.0,
                        zero_missing: true,
                        enable_pdl,
                    },
                )?;
            }
        } else {
            self.kernels.mxfp4_moe_grouped_gemv(
                stream,
                MxFp4MoeGroupedGemvParams {
                    x: self.scratch.moe_lat,
                    expert_table: exp_tab,
                    task_expert_ids: self.scratch.moe_expert_ids,
                    task_token_ids: task_tok_ids,
                    task_weights: 0,
                    y: self.scratch.decode_moe_exp_h,
                    blob_offset_bytes: 0,
                    num_tasks: num_tasks as u32,
                    num_experts: self.expert_count as u32,
                    n: exp_ff as u32,
                    k: exp_lat as u32,
                    relu2_clamp: clamp,
                    zero_missing: true,
                    enable_pdl,
                },
            )?;

            if self.down_colmajor
                && mxfp4_sparse_down_fits(exp_lat, exp_ff)
                && self.expert_up_bytes.is_multiple_of(16)
            {
                let ng = exp_ff / 32;
                let q8_bytes = align_up(num_tasks * ng * 36, 256);
                let mask_bytes = align_up(num_tasks * ng * 4, 256);
                if q8_bytes + mask_bytes > self.scratch.decode_moe_q_scratch_bytes {
                    return Err(ModelError::InvalidConfig(format!(
                        "decode_moe_q_scratch {} < needed {} for sparse down",
                        self.scratch.decode_moe_q_scratch_bytes,
                        q8_bytes + mask_bytes
                    )));
                }
                let q8_ptr = self.scratch.decode_moe_q_scratch;
                let mask_ptr = q8_ptr + q8_bytes as u64;
                self.aux.relu2_q8_1_mask(
                    stream,
                    self.scratch.decode_moe_exp_h,
                    q8_ptr,
                    mask_ptr,
                    0,
                    num_tasks as u32,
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
                    0,
                    0,
                    0,
                    self.scratch.moe_gpu_out,
                    self.expert_up_bytes as u64,
                    num_tasks as u32,
                    num_tasks as u32,
                    self.expert_count as u32,
                    exp_lat as u32,
                    exp_ff as u32,
                    false,
                    true,
                    enable_pdl,
                )?;
            } else {
                self.kernels.mxfp4_moe_grouped_gemv(
                    stream,
                    MxFp4MoeGroupedGemvParams {
                        x: self.scratch.decode_moe_exp_h,
                        expert_table: exp_tab,
                        task_expert_ids: self.scratch.moe_expert_ids,
                        task_token_ids: 0,
                        task_weights: self.scratch.moe_expert_weights,
                        y: self.scratch.moe_gpu_out,
                        blob_offset_bytes: self.expert_up_bytes as u64,
                        num_tasks: num_tasks as u32,
                        num_experts: self.expert_count as u32,
                        n: exp_lat as u32,
                        k: exp_ff as u32,
                        relu2_clamp: 0.0,
                        zero_missing: true,
                        enable_pdl,
                    },
                )?;
            }
        }
        Ok(())
    }

    pub(super) fn next_block_prefetch_target(&self, b_idx: usize) -> (CuDevicePtr, u64) {
        let cap_bytes = 4u64 << 20;
        let mat = if let Some(next_blk) = self.blocks.get(b_idx + 1) {
            match next_blk {
                BlockWeightPtrs::Gdp { gdp_in, .. } => *gdp_in,
                BlockWeightPtrs::Sdsa { attn_qkv, .. } => *attn_qkv,
                BlockWeightPtrs::Mlp { ffn_up, .. } => *ffn_up,
            }
        } else {
            self.output_weight
        };
        if mat.dtype == DType::MxFp8 && mat.cols.is_multiple_of(128) {
            let bytes = ((mat.rows as u64) * ((mat.cols as u64) / 128) * 132).min(cap_bytes);
            (mat.ptr, bytes)
        } else {
            (0, 0)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_moe_finish_lat_and_write(
        &self,
        stream: CuStream,
        spec: Mistral5BlockSpec,
        moe: &MoeWeightPtrs,
        num_tokens: usize,
        use_bell_merge: bool,
        sh_abl4_done: bool,
        skip_merge: bool,
        enable_pdl: bool,
    ) -> Result<(), ModelError> {
        self.emit_moe_finish_lat_and_write_opt(
            stream,
            spec,
            moe,
            num_tokens,
            use_bell_merge,
            sh_abl4_done,
            skip_merge,
            false,
            false,
            false,
            enable_pdl,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_moe_finish_lat_and_write_opt(
        &self,
        stream: CuStream,
        spec: Mistral5BlockSpec,
        moe: &MoeWeightPtrs,
        num_tokens: usize,
        use_bell_merge: bool,
        sh_abl4_done: bool,
        skip_merge: bool,
        skip_combine: bool,
        skip_write: bool,
        skip_abl4: bool,
        enable_pdl: bool,
    ) -> Result<(), ModelError> {
        self.emit_moe_finish_lat_and_write_inner(
            stream,
            spec,
            moe,
            num_tokens,
            use_bell_merge,
            sh_abl4_done,
            skip_merge,
            skip_combine,
            skip_write,
            skip_abl4,
            false,
            enable_pdl,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_moe_finish_lat_and_write_prefill(
        &self,
        stream: CuStream,
        spec: Mistral5BlockSpec,
        moe: &MoeWeightPtrs,
        num_tokens: usize,
        skip_merge: bool,
        enable_pdl: bool,
    ) -> Result<(), ModelError> {
        self.emit_moe_finish_lat_and_write_inner(
            stream, spec, moe, num_tokens, false, true, skip_merge, false, true, true, true,
            enable_pdl,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_moe_finish_lat_and_write_inner(
        &self,
        stream: CuStream,
        spec: Mistral5BlockSpec,
        moe: &MoeWeightPtrs,
        num_tokens: usize,
        use_bell_merge: bool,
        sh_abl4_done: bool,
        skip_merge: bool,
        skip_combine: bool,
        skip_write: bool,
        skip_abl4: bool,
        allow_bf16_epilogue: bool,
        enable_pdl: bool,
    ) -> Result<(), ModelError> {
        let exp_lat = self.m5_config.expert_latent_length;
        let top_k = self.m5_config.expert_used_count;
        let eps = self.m5_config.rms_eps as f32;

        if !skip_merge {
            self.kernels.moe_merge(
                stream,
                MoeMergeParams {
                    gpu_out: self.scratch.moe_gpu_out,
                    ctrl_dev: self.bell_ctrl.dev_ptr(),
                    payload_dev: self.bell_payload.dev_ptr(),
                    task_cpu_slot: if use_bell_merge {
                        self.scratch.moe_task_cpu_slot
                    } else {
                        0
                    },
                    task_weights: if use_bell_merge && num_tokens >= 2 {
                        self.scratch.moe_expert_weights
                    } else {
                        0
                    },
                    lat_sum_out: self.scratch.moe_lat_sum,
                    batch: num_tokens as u32,
                    top_k: top_k as u32,
                    latent_dim: exp_lat as u32,
                    enable_pdl,
                },
            )?;
        }

        let lora_active = self.adapters.lora_active || self.adapters.force_adapter_nodes;
        let fuse_lat_bf16 = allow_bf16_epilogue
            && !skip_combine
            && num_tokens > 8
            && !lora_active
            && moe.moe_lat_up.dtype == DType::Bf16
            && moe.moe_lat_up.cols == exp_lat
            && exp_lat <= self.max_bf16_cols;

        if !skip_combine {
            self.kernels.latent_combine(
                stream,
                LatentCombineParams {
                    inputs: self.scratch.moe_lat_sum,
                    weights: 0,
                    norm_weight: moe.moe_lat_norm,
                    out: if fuse_lat_bf16 {
                        0
                    } else {
                        self.scratch.moe_lat_normed
                    },
                    out_bf16: if fuse_lat_bf16 {
                        self.scratch.bf16_x_tmp
                    } else {
                        0
                    },
                    rows: num_tokens as u32,
                    num_items: 1,
                    cols: exp_lat as u32,
                    eps,
                    enable_pdl,
                },
            )?;
        }

        self.linear_matrix_opt_reuse(
            stream,
            if fuse_lat_bf16 {
                0
            } else {
                self.scratch.moe_lat_normed
            },
            moe.moe_lat_up,
            self.scratch.routed_out,
            num_tokens,
            spec.layer_idx,
            Some(DenseLoraTarget::MoeLatUp),
            fuse_lat_bf16,
            enable_pdl,
        )?;

        if !skip_abl4 && (self.adapters.abl4_active || self.adapters.force_adapter_nodes) {
            if !sh_abl4_done {
                self.kernels.abl4_full_rxr_rows(
                    stream,
                    Abl4FullRxrRowsParams {
                        y: self.scratch.sh_out,
                        abl_slot: self.adapters.abl4_slot,
                        layer_index: spec.mixer_block as u32,
                        site: 1,
                        rows: num_tokens as u32,
                        hidden_size: self.m5_config.hidden_size as u32,
                        scale_override: 1.0,
                        enable_pdl,
                    },
                )?;
            }
            self.kernels.abl4_full_rxr_rows(
                stream,
                Abl4FullRxrRowsParams {
                    y: self.scratch.routed_out,
                    abl_slot: self.adapters.abl4_slot,
                    layer_index: spec.mixer_block as u32,
                    site: 1,
                    rows: num_tokens as u32,
                    hidden_size: self.m5_config.hidden_size as u32,
                    scale_override: 1.0,
                    enable_pdl,
                },
            )?;
        }

        if !skip_write {
            self.kernels.wide_residual_step(
                stream,
                WideResidualStepParams {
                    streams: self.scratch.streams,
                    update: self.scratch.sh_out,
                    update2: self.scratch.routed_out,
                    write_logits: moe.ffn_write,
                    retain_logits: moe.ffn_retain,
                    read1_logits: 0,
                    norm1: 0,
                    out1: 0,
                    read2_logits: 0,
                    norm2: 0,
                    out2: 0,
                    rows: num_tokens as u32,
                    hidden_size: self.m5_config.hidden_size as u32,
                    max_forget: self.m5_config.residual_max_forget as f32,
                    eps,
                    enable_pdl,
                },
            )?;
        }
        Ok(())
    }

    pub(super) fn emit_block_prefix_and_mixer_reads(
        &self,
        stream: CuStream,
        block: &BlockWeightPtrs,
        batch: usize,
        enable_pdl: bool,
    ) -> Result<(), ModelError> {
        self.emit_block_prefix_with_write(stream, block, batch, (0, 0, 0, 0, 0, 0, 0), enable_pdl)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_wide_residual_maybe_abl4(
        &self,
        stream: CuStream,
        update: CuDevicePtr,
        update2: CuDevicePtr,
        write_logits: CuDevicePtr,
        retain_logits: CuDevicePtr,
        read1_logits: CuDevicePtr,
        norm1: CuDevicePtr,
        out1: CuDevicePtr,
        read2_logits: CuDevicePtr,
        norm2: CuDevicePtr,
        out2: CuDevicePtr,
        abl_slot: CuDevicePtr,
        abl_layer: u32,
        abl_site: u32,
        rows: u32,
        enable_pdl: bool,
    ) -> Result<(), ModelError> {
        let h = self.m5_config.hidden_size as u32;
        let max_forget = self.m5_config.residual_max_forget as f32;
        let eps = self.m5_config.rms_eps as f32;
        if abl_slot != 0 && update != 0 {
            self.kernels.wide_residual_step_abl4(
                stream,
                WideResidualStepAbl4Params {
                    streams: self.scratch.streams,
                    update,
                    update2,
                    write_logits,
                    retain_logits,
                    read1_logits,
                    norm1,
                    out1,
                    read2_logits,
                    norm2,
                    out2,
                    abl_slot,
                    abl_layer,
                    abl_site,
                    abl_scale_override: 1.0,
                    rows,
                    hidden_size: h,
                    max_forget,
                    eps,
                    enable_pdl,
                },
            )?;
        } else {
            self.kernels.wide_residual_step(
                stream,
                WideResidualStepParams {
                    streams: self.scratch.streams,
                    update,
                    update2,
                    write_logits,
                    retain_logits,
                    read1_logits,
                    norm1,
                    out1,
                    read2_logits,
                    norm2,
                    out2,
                    rows,
                    hidden_size: h,
                    max_forget,
                    eps,
                    enable_pdl,
                },
            )?;
        }
        Ok(())
    }

    pub(super) fn can_fuse_wide_res_q2term(&self, batch: usize, w: MatrixWeightPtr) -> bool {
        let h = self.m5_config.hidden_size;
        batch <= 8
            && self.rt.caps().mxfp_block_tc
            && h <= 4096
            && h.is_multiple_of(128)
            && w.dtype == DType::MxFp8
            && w.cols == h
            && !self.can_use_mxfp8_q8_1_decode(batch, w)
            && self.scratch.mxfp8_scratch_bytes >= batch * (h / 32) * MXFP8_QUANT2_BLOCK_BYTES
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_wide_residual_maybe_abl4_q2term(
        &self,
        stream: CuStream,
        update: CuDevicePtr,
        update2: CuDevicePtr,
        write_logits: CuDevicePtr,
        retain_logits: CuDevicePtr,
        read1_logits: CuDevicePtr,
        norm1: CuDevicePtr,
        out1: CuDevicePtr,
        out1_q: CuDevicePtr,
        read2_logits: CuDevicePtr,
        norm2: CuDevicePtr,
        out2: CuDevicePtr,
        abl_slot: CuDevicePtr,
        abl_layer: u32,
        abl_site: u32,
        rows: u32,
        enable_pdl: bool,
    ) -> Result<(), ModelError> {
        if out1_q != 0 {
            let h = self.m5_config.hidden_size as u32;
            let max_forget = self.m5_config.residual_max_forget as f32;
            let eps = self.m5_config.rms_eps as f32;
            self.kernels.wide_residual_step_abl4_q2term(
                stream,
                WideResidualStepAbl4Params {
                    streams: self.scratch.streams,
                    update,
                    update2,
                    write_logits,
                    retain_logits,
                    read1_logits,
                    norm1,
                    out1,
                    read2_logits,
                    norm2,
                    out2,
                    abl_slot,
                    abl_layer,
                    abl_site,
                    abl_scale_override: 1.0,
                    rows,
                    hidden_size: h,
                    max_forget,
                    eps,
                    enable_pdl,
                },
                out1_q,
            )?;
            return Ok(());
        }
        self.emit_wide_residual_maybe_abl4(
            stream,
            update,
            update2,
            write_logits,
            retain_logits,
            read1_logits,
            norm1,
            out1,
            read2_logits,
            norm2,
            out2,
            abl_slot,
            abl_layer,
            abl_site,
            rows,
            enable_pdl,
        )
    }

    pub(super) fn emit_block_prefix_with_write(
        &self,
        stream: CuStream,
        block: &BlockWeightPtrs,
        batch: usize,
        pend: (
            CuDevicePtr,
            CuDevicePtr,
            CuDevicePtr,
            CuDevicePtr,
            CuDevicePtr,
            u32,
            u32,
        ),
        enable_pdl: bool,
    ) -> Result<(), ModelError> {
        let _ =
            self.emit_block_prefix_with_write_opt(stream, block, batch, pend, false, enable_pdl)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_prefill_block_prefix_with_write(
        &self,
        stream: CuStream,
        block: &BlockWeightPtrs,
        chunk_len: usize,
        new_kv_len: usize,
        pend: (
            CuDevicePtr,
            CuDevicePtr,
            CuDevicePtr,
            CuDevicePtr,
            CuDevicePtr,
            u32,
            u32,
        ),
        allow_fused: bool,
        enable_pdl: bool,
    ) -> Result<PrefillBlockPrefixFused, ModelError> {
        let h = self.m5_config.hidden_size;
        let lora_active = self.adapters.lora_active || self.adapters.force_adapter_nodes;
        let can_fuse_any =
            allow_fused && chunk_len > 8 && !lora_active && h <= 4096 && h.is_multiple_of(128);
        if !can_fuse_any {
            self.emit_block_prefix_with_write(stream, block, chunk_len, pend, enable_pdl)?;
            return Ok(PrefillBlockPrefixFused::default());
        }
        let (u1, u2, wr, rt, abl_slot, abl_layer, abl_site) = pend;
        let max_forget = self.m5_config.residual_max_forget as f32;
        let eps = self.m5_config.rms_eps as f32;
        let planes_fit =
            mxfp8_planes_bytes(chunk_len as u32, h as u32) <= self.scratch.mxfp8_scratch_bytes;

        match block {
            BlockWeightPtrs::Gdp {
                attn_read,
                attn_norm,
                gdp_in,
                gdp_ab,
                moe,
                ..
            } => {
                let routed_bf16_prequant = moe.as_ref().is_some_and(|m| {
                    m.moe_router.dtype == DType::Bf16
                        && m.moe_lat_down.dtype == DType::Bf16
                        && m.moe_router.cols == h
                        && m.moe_lat_down.cols == h
                        && h <= self.max_bf16_cols
                });
                let moe_leaves_mxfp8_free = moe.as_ref().is_none_or(|m| {
                    m.moe_router.dtype != DType::MxFp8 && m.moe_lat_down.dtype != DType::MxFp8
                });
                let attn_mx_prequant = self.rt.caps().mxfp_block_tc
                    && moe_leaves_mxfp8_free
                    && gdp_in.dtype == DType::MxFp8
                    && gdp_in.cols == h
                    && planes_fit;
                if !attn_mx_prequant && !routed_bf16_prequant {
                    self.emit_block_prefix_with_write(stream, block, chunk_len, pend, enable_pdl)?;
                    return Ok(PrefillBlockPrefixFused::default());
                }
                let (out1, out1_bf16, attn_f32_elided) =
                    if attn_mx_prequant && gdp_ab.dtype == DType::Bf16 && gdp_ab.cols == h {
                        (0, self.scratch.x_attn, true)
                    } else if attn_mx_prequant && gdp_ab.dtype == DType::MxFp8 && gdp_ab.cols == h {
                        (0, 0, true)
                    } else {
                        (self.scratch.x_attn, 0, false)
                    };
                let (out1_codes, out1_scales) = if attn_mx_prequant {
                    let sc_off = mxfp8_planes_scale_offset(chunk_len as u32, h as u32);
                    (
                        self.scratch.mxfp8_scratch,
                        self.scratch.mxfp8_scratch + sc_off as u64,
                    )
                } else {
                    (0, 0)
                };
                let (read2_logits, norm2, out2, out2_bf16) = if let Some(m) = moe {
                    if routed_bf16_prequant {
                        (m.moe_read, m.moe_norm, 0, self.scratch.bf16_x_tmp)
                    } else {
                        (m.moe_read, m.moe_norm, self.scratch.x_routed, 0)
                    }
                } else {
                    (0, 0, 0, 0)
                };
                self.kernels.wide_residual_step_prefill_fused(
                    stream,
                    WideResidualStepPrefillFusedParams {
                        streams: self.scratch.streams,
                        update: u1,
                        update2: u2,
                        write_logits: wr,
                        retain_logits: rt,
                        read1_logits: *attn_read,
                        norm1: *attn_norm,
                        out1,
                        out1_bf16,
                        out1_codes,
                        out1_scales,
                        read2_logits,
                        norm2,
                        out2,
                        out2_bf16,
                        abl_slot,
                        abl_layer,
                        abl_site,
                        abl_scale_override: 1.0,
                        rows: chunk_len as u32,
                        hidden_size: h as u32,
                        max_forget,
                        eps,
                        enable_pdl,
                    },
                )?;
                Ok(PrefillBlockPrefixFused {
                    attn_f32_elided,
                    attn_mx_prequant,
                    attn_bf16_ptr: out1_bf16,
                    routed_bf16_prequant,
                    ffn_mx_prequant: false,
                })
            }
            BlockWeightPtrs::Sdsa {
                attn_read,
                attn_norm,
                attn_qkv,
                idx_kw,
                moe,
                ..
            } => {
                let routed_bf16_prequant = moe.as_ref().is_some_and(|m| {
                    m.moe_router.dtype == DType::Bf16
                        && m.moe_lat_down.dtype == DType::Bf16
                        && m.moe_router.cols == h
                        && m.moe_lat_down.cols == h
                        && h <= self.max_bf16_cols
                });
                let moe_leaves_mxfp8_free = moe.as_ref().is_none_or(|m| {
                    m.moe_router.dtype != DType::MxFp8 && m.moe_lat_down.dtype != DType::MxFp8
                });
                let attn_mx_prequant = self.rt.caps().mxfp_block_tc
                    && moe_leaves_mxfp8_free
                    && attn_qkv.dtype == DType::MxFp8
                    && attn_qkv.cols == h
                    && planes_fit;
                if !attn_mx_prequant && !routed_bf16_prequant {
                    self.emit_block_prefix_with_write(stream, block, chunk_len, pend, enable_pdl)?;
                    return Ok(PrefillBlockPrefixFused::default());
                }
                let skip_idx_q = new_kv_len <= self.m5_config.idx_top_k;
                let (out1, out1_bf16, attn_f32_elided) = if attn_mx_prequant && skip_idx_q {
                    if idx_kw.dtype == DType::Bf16 && idx_kw.cols == h {
                        (0, self.scratch.x_attn, true)
                    } else if idx_kw.dtype == DType::MxFp8 && idx_kw.cols == h {
                        (0, 0, true)
                    } else {
                        (self.scratch.x_attn, 0, false)
                    }
                } else if attn_mx_prequant
                    && !routed_bf16_prequant
                    && moe.is_none()
                    && idx_kw.dtype == DType::Bf16
                    && idx_kw.cols == h
                    && h <= self.max_bf16_cols
                {
                    (self.scratch.x_attn, self.scratch.bf16_x_tmp, false)
                } else {
                    (self.scratch.x_attn, 0, false)
                };
                let (out1_codes, out1_scales) = if attn_mx_prequant {
                    let sc_off = mxfp8_planes_scale_offset(chunk_len as u32, h as u32);
                    (
                        self.scratch.mxfp8_scratch,
                        self.scratch.mxfp8_scratch + sc_off as u64,
                    )
                } else {
                    (0, 0)
                };
                let (read2_logits, norm2, out2, out2_bf16) = if let Some(m) = moe {
                    if routed_bf16_prequant {
                        (m.moe_read, m.moe_norm, 0, self.scratch.bf16_x_tmp)
                    } else {
                        (m.moe_read, m.moe_norm, self.scratch.x_routed, 0)
                    }
                } else {
                    (0, 0, 0, 0)
                };
                self.kernels.wide_residual_step_prefill_fused(
                    stream,
                    WideResidualStepPrefillFusedParams {
                        streams: self.scratch.streams,
                        update: u1,
                        update2: u2,
                        write_logits: wr,
                        retain_logits: rt,
                        read1_logits: *attn_read,
                        norm1: *attn_norm,
                        out1,
                        out1_bf16,
                        out1_codes,
                        out1_scales,
                        read2_logits,
                        norm2,
                        out2,
                        out2_bf16,
                        abl_slot,
                        abl_layer,
                        abl_site,
                        abl_scale_override: 1.0,
                        rows: chunk_len as u32,
                        hidden_size: h as u32,
                        max_forget,
                        eps,
                        enable_pdl,
                    },
                )?;
                Ok(PrefillBlockPrefixFused {
                    attn_f32_elided,
                    attn_mx_prequant,
                    attn_bf16_ptr: out1_bf16,
                    routed_bf16_prequant,
                    ffn_mx_prequant: false,
                })
            }
            BlockWeightPtrs::Mlp {
                ffn_read,
                ffn_norm,
                ffn_up,
                ffn_down,
                ..
            } => {
                let ff = self.m5_config.feed_forward_length;
                let clamp = self.m5_config.activation_clamp as f32;
                let ffn_mx_prequant = self.rt.caps().mxfp_block_tc
                    && ffn_up.dtype == DType::MxFp8
                    && ffn_down.dtype == DType::MxFp8
                    && ffn_up.cols == h
                    && ff.is_multiple_of(128)
                    && clamp > 0.0
                    && planes_fit;
                if !ffn_mx_prequant {
                    self.emit_block_prefix_with_write(stream, block, chunk_len, pend, enable_pdl)?;
                    return Ok(PrefillBlockPrefixFused::default());
                }
                let sc_off = mxfp8_planes_scale_offset(chunk_len as u32, h as u32);
                self.kernels.wide_residual_step_prefill_fused(
                    stream,
                    WideResidualStepPrefillFusedParams {
                        streams: self.scratch.streams,
                        update: u1,
                        update2: u2,
                        write_logits: wr,
                        retain_logits: rt,
                        read1_logits: *ffn_read,
                        norm1: *ffn_norm,
                        out1: 0,
                        out1_bf16: 0,
                        out1_codes: self.scratch.mxfp8_scratch,
                        out1_scales: self.scratch.mxfp8_scratch + sc_off as u64,
                        read2_logits: 0,
                        norm2: 0,
                        out2: 0,
                        out2_bf16: 0,
                        abl_slot,
                        abl_layer,
                        abl_site,
                        abl_scale_override: 1.0,
                        rows: chunk_len as u32,
                        hidden_size: h as u32,
                        max_forget,
                        eps,
                        enable_pdl,
                    },
                )?;
                Ok(PrefillBlockPrefixFused {
                    attn_f32_elided: false,
                    attn_mx_prequant: false,
                    attn_bf16_ptr: 0,
                    routed_bf16_prequant: false,
                    ffn_mx_prequant: true,
                })
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_prefill_pre_shexp_read(
        &self,
        stream: CuStream,
        update: CuDevicePtr,
        write_logits: CuDevicePtr,
        retain_logits: CuDevicePtr,
        moe: &MoeWeightPtrs,
        abl_slot: CuDevicePtr,
        abl_layer: u32,
        abl_site: u32,
        chunk_len: usize,
        allow_fused: bool,
        enable_pdl: bool,
    ) -> Result<bool, ModelError> {
        let h = self.m5_config.hidden_size;
        let exp_ff = self.m5_config.expert_feed_forward_length;
        let clamp = self.m5_config.activation_clamp as f32;
        let lora_active = self.adapters.lora_active || self.adapters.force_adapter_nodes;
        let fuse_mx = allow_fused
            && chunk_len > 8
            && self.rt.caps().mxfp_block_tc
            && !lora_active
            && h <= 4096
            && h.is_multiple_of(128)
            && moe.shexp_up.dtype == DType::MxFp8
            && moe.shexp_down.dtype == DType::MxFp8
            && moe.shexp_up.cols == h
            && exp_ff.is_multiple_of(128)
            && clamp > 0.0
            && mxfp8_planes_bytes(chunk_len as u32, h as u32) <= self.scratch.mxfp8_scratch_bytes;
        if fuse_mx {
            let sc_off = mxfp8_planes_scale_offset(chunk_len as u32, h as u32);
            self.kernels.wide_residual_step_prefill_fused(
                stream,
                WideResidualStepPrefillFusedParams {
                    streams: self.scratch.streams,
                    update,
                    update2: 0,
                    write_logits,
                    retain_logits,
                    read1_logits: moe.ffn_read,
                    norm1: moe.ffn_norm,
                    out1: 0,
                    out1_bf16: 0,
                    out1_codes: self.scratch.mxfp8_scratch,
                    out1_scales: self.scratch.mxfp8_scratch + sc_off as u64,
                    read2_logits: 0,
                    norm2: 0,
                    out2: 0,
                    out2_bf16: 0,
                    abl_slot,
                    abl_layer,
                    abl_site,
                    abl_scale_override: 1.0,
                    rows: chunk_len as u32,
                    hidden_size: h as u32,
                    max_forget: self.m5_config.residual_max_forget as f32,
                    eps: self.m5_config.rms_eps as f32,
                    enable_pdl,
                },
            )?;
            return Ok(true);
        }
        self.emit_wide_residual_maybe_abl4(
            stream,
            update,
            0,
            write_logits,
            retain_logits,
            moe.ffn_read,
            moe.ffn_norm,
            self.scratch.x_ffn,
            0,
            0,
            0,
            abl_slot,
            abl_layer,
            abl_site,
            chunk_len as u32,
            enable_pdl,
        )?;
        Ok(false)
    }

    pub(super) fn emit_block_prefix_with_write_opt(
        &self,
        stream: CuStream,
        block: &BlockWeightPtrs,
        batch: usize,
        pend: (
            CuDevicePtr,
            CuDevicePtr,
            CuDevicePtr,
            CuDevicePtr,
            CuDevicePtr,
            u32,
            u32,
        ),
        want_out1_q: bool,
        enable_pdl: bool,
    ) -> Result<bool, ModelError> {
        let (u1, u2, wr, rt, abl_slot, abl_layer, abl_site) = pend;
        match block {
            BlockWeightPtrs::Gdp {
                attn_read,
                attn_norm,
                gdp_in,
                moe,
                ..
            } => {
                let fuse_q = want_out1_q
                    && self.can_fuse_wide_res_q2term(batch, *gdp_in)
                    && moe.as_ref().is_none_or(|m| {
                        m.moe_router.dtype != DType::MxFp8 && m.moe_lat_down.dtype != DType::MxFp8
                    });
                let out1_q = if fuse_q {
                    self.scratch.mxfp8_scratch
                } else {
                    0
                };
                if let Some(m) = moe {
                    self.emit_wide_residual_maybe_abl4_q2term(
                        stream,
                        u1,
                        u2,
                        wr,
                        rt,
                        *attn_read,
                        *attn_norm,
                        self.scratch.x_attn,
                        out1_q,
                        m.moe_read,
                        m.moe_norm,
                        self.scratch.x_routed,
                        abl_slot,
                        abl_layer,
                        abl_site,
                        batch as u32,
                        enable_pdl,
                    )?;
                } else {
                    self.emit_wide_residual_maybe_abl4_q2term(
                        stream,
                        u1,
                        u2,
                        wr,
                        rt,
                        *attn_read,
                        *attn_norm,
                        self.scratch.x_attn,
                        out1_q,
                        0,
                        0,
                        0,
                        abl_slot,
                        abl_layer,
                        abl_site,
                        batch as u32,
                        enable_pdl,
                    )?;
                }
                Ok(fuse_q)
            }
            BlockWeightPtrs::Sdsa {
                attn_read,
                attn_norm,
                attn_qkv,
                moe,
                ..
            } => {
                let fuse_q = want_out1_q
                    && self.can_fuse_wide_res_q2term(batch, *attn_qkv)
                    && moe.as_ref().is_none_or(|m| {
                        m.moe_router.dtype != DType::MxFp8 && m.moe_lat_down.dtype != DType::MxFp8
                    });
                let out1_q = if fuse_q {
                    self.scratch.mxfp8_scratch
                } else {
                    0
                };
                if let Some(m) = moe {
                    self.emit_wide_residual_maybe_abl4_q2term(
                        stream,
                        u1,
                        u2,
                        wr,
                        rt,
                        *attn_read,
                        *attn_norm,
                        self.scratch.x_attn,
                        out1_q,
                        m.moe_read,
                        m.moe_norm,
                        self.scratch.x_routed,
                        abl_slot,
                        abl_layer,
                        abl_site,
                        batch as u32,
                        enable_pdl,
                    )?;
                } else {
                    self.emit_wide_residual_maybe_abl4_q2term(
                        stream,
                        u1,
                        u2,
                        wr,
                        rt,
                        *attn_read,
                        *attn_norm,
                        self.scratch.x_attn,
                        out1_q,
                        0,
                        0,
                        0,
                        abl_slot,
                        abl_layer,
                        abl_site,
                        batch as u32,
                        enable_pdl,
                    )?;
                }
                Ok(fuse_q)
            }
            BlockWeightPtrs::Mlp {
                ffn_read,
                ffn_norm,
                ffn_up,
                ffn_down,
                ..
            } => {
                let ff = self.m5_config.feed_forward_length;
                let clamp = self.m5_config.activation_clamp as f32;
                let fuse_q = want_out1_q
                    && self.can_fuse_wide_res_q2term(batch, *ffn_up)
                    && !self.can_use_fused_pair_decode(batch, *ffn_up, *ffn_down, ff, clamp, true);
                let out1_q = if fuse_q {
                    self.scratch.mxfp8_scratch
                } else {
                    0
                };
                self.emit_wide_residual_maybe_abl4_q2term(
                    stream,
                    u1,
                    u2,
                    wr,
                    rt,
                    *ffn_read,
                    *ffn_norm,
                    self.scratch.x_ffn,
                    out1_q,
                    0,
                    0,
                    0,
                    abl_slot,
                    abl_layer,
                    abl_site,
                    batch as u32,
                    enable_pdl,
                )?;
                Ok(fuse_q)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_mixer_and_optional_shexp(
        &self,
        stream: CuStream,
        block: &BlockWeightPtrs,
        batch: usize,
        tokens_per_seq: usize,
        kv_bucket: usize,
        record_gdp_replay: bool,
        enable_pdl: bool,
    ) -> Result<(), ModelError> {
        let _ = self.emit_mixer_and_optional_shexp_opt(
            stream,
            block,
            batch,
            tokens_per_seq,
            kv_bucket,
            record_gdp_replay,
            false,
            false,
            false,
            None,
            enable_pdl,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(super) fn emit_mixer_and_optional_shexp_opt(
        &self,
        stream: CuStream,
        block: &BlockWeightPtrs,
        batch: usize,
        tokens_per_seq: usize,
        kv_bucket: usize,
        record_gdp_replay: bool,
        defer_final_write: bool,
        fuse_abl4: bool,
        reuse_x_qx: bool,
        stamp_base: Option<usize>,
        enable_pdl: bool,
    ) -> Result<
        (
            CuDevicePtr,
            CuDevicePtr,
            CuDevicePtr,
            CuDevicePtr,
            CuDevicePtr,
            u32,
            u32,
        ),
        ModelError,
    > {
        let total_t = batch * tokens_per_seq;
        let h = self.m5_config.hidden_size as u32;
        let abl_fused_slot = if fuse_abl4 {
            self.adapters.abl4_slot
        } else {
            0
        };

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
                self.emit_gdp_compute_opt(
                    stream,
                    spec.layer_idx,
                    *gdp_idx,
                    batch,
                    tokens_per_seq,
                    *gdp_in,
                    *gdp_ab,
                    *gdp_conv,
                    *gdp_a_log,
                    *gdp_dt_bias,
                    *gdp_norm,
                    *gdp_out,
                    record_gdp_replay,
                    None,
                    reuse_x_qx,
                    0,
                    stamp_base,
                    enable_pdl,
                )?;
                if !fuse_abl4 {
                    self.kernels.abl4_full_rxr_rows(
                        stream,
                        Abl4FullRxrRowsParams {
                            y: self.scratch.w_upd,
                            abl_slot: self.adapters.abl4_slot,
                            layer_index: spec.mixer_block as u32,
                            site: 0,
                            rows: total_t as u32,
                            hidden_size: h,
                            scale_override: 1.0,
                            enable_pdl,
                        },
                    )?;
                }
                if let Some(base) = stamp_base {
                    self.emit_decode_stamp(stream, true, base + 4, enable_pdl)?;
                }
                if let Some(m) = moe {
                    let exp_ff = self.m5_config.expert_feed_forward_length;
                    let clamp = self.m5_config.activation_clamp as f32;
                    let fuse_shexp_q = self.can_fuse_wide_res_q2term(total_t, m.shexp_up)
                        && !self.can_use_fused_pair_decode(
                            total_t,
                            m.shexp_up,
                            m.shexp_down,
                            exp_ff,
                            clamp,
                            true,
                        );
                    self.emit_wide_residual_maybe_abl4_q2term(
                        stream,
                        self.scratch.w_upd,
                        0,
                        *attn_write,
                        *attn_retain,
                        m.ffn_read,
                        m.ffn_norm,
                        self.scratch.x_ffn,
                        if fuse_shexp_q {
                            self.scratch.mxfp8_scratch
                        } else {
                            0
                        },
                        0,
                        0,
                        0,
                        abl_fused_slot,
                        spec.mixer_block as u32,
                        0,
                        total_t as u32,
                        enable_pdl,
                    )?;
                    self.emit_shared_expert_opt(
                        stream,
                        spec.layer_idx,
                        total_t,
                        self.scratch.x_ffn,
                        m.shexp_up,
                        m.shexp_down,
                        self.scratch.sh_out,
                        true,
                        fuse_shexp_q,
                        enable_pdl,
                    )?;
                    if !fuse_abl4
                        && (self.adapters.abl4_active || self.adapters.force_adapter_nodes)
                    {
                        self.kernels.abl4_full_rxr_rows(
                            stream,
                            Abl4FullRxrRowsParams {
                                y: self.scratch.sh_out,
                                abl_slot: self.adapters.abl4_slot,
                                layer_index: spec.mixer_block as u32,
                                site: 1,
                                rows: total_t as u32,
                                hidden_size: h,
                                scale_override: 1.0,
                                enable_pdl,
                            },
                        )?;
                    }
                    Ok((0, 0, 0, 0, 0, 0, 0))
                } else if defer_final_write {
                    Ok((
                        self.scratch.w_upd,
                        0,
                        *attn_write,
                        *attn_retain,
                        abl_fused_slot,
                        spec.mixer_block as u32,
                        0,
                    ))
                } else {
                    self.emit_wide_residual_maybe_abl4(
                        stream,
                        self.scratch.w_upd,
                        0,
                        *attn_write,
                        *attn_retain,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        abl_fused_slot,
                        spec.mixer_block as u32,
                        0,
                        total_t as u32,
                        enable_pdl,
                    )?;
                    Ok((0, 0, 0, 0, 0, 0, 0))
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
                let bt_off =
                    (*sdsa_idx * MAX_BATCH * self.step_params.block_table_stride * 4) as u64;
                self.emit_sdsa_compute_opt(
                    stream,
                    spec.layer_idx,
                    *sdsa_idx,
                    total_t,
                    kv_bucket,
                    self.scratch.x_attn,
                    *attn_qkv,
                    *attn_out,
                    *idx_q,
                    *idx_kw,
                    *idx_q_norm,
                    *idx_q_norm_b,
                    *idx_k_norm,
                    *idx_k_norm_b,
                    self.step_params.block_tables + bt_off,
                    self.step_params.block_table_stride,
                    self.step_params.pos,
                    self.step_params.kv_lens,
                    self.step_params.seq_ids,
                    self.scratch.w_upd,
                    true,
                    reuse_x_qx,
                    0,
                    enable_pdl,
                )?;
                if !fuse_abl4 {
                    self.kernels.abl4_full_rxr_rows(
                        stream,
                        Abl4FullRxrRowsParams {
                            y: self.scratch.w_upd,
                            abl_slot: self.adapters.abl4_slot,
                            layer_index: spec.mixer_block as u32,
                            site: 0,
                            rows: total_t as u32,
                            hidden_size: h,
                            scale_override: 1.0,
                            enable_pdl,
                        },
                    )?;
                }
                if let Some(base) = stamp_base {
                    self.emit_decode_stamp(stream, true, base + 4, enable_pdl)?;
                }
                if let Some(m) = moe {
                    let exp_ff = self.m5_config.expert_feed_forward_length;
                    let clamp = self.m5_config.activation_clamp as f32;
                    let fuse_shexp_q = self.can_fuse_wide_res_q2term(total_t, m.shexp_up)
                        && !self.can_use_fused_pair_decode(
                            total_t,
                            m.shexp_up,
                            m.shexp_down,
                            exp_ff,
                            clamp,
                            true,
                        );
                    self.emit_wide_residual_maybe_abl4_q2term(
                        stream,
                        self.scratch.w_upd,
                        0,
                        *attn_write,
                        *attn_retain,
                        m.ffn_read,
                        m.ffn_norm,
                        self.scratch.x_ffn,
                        if fuse_shexp_q {
                            self.scratch.mxfp8_scratch
                        } else {
                            0
                        },
                        0,
                        0,
                        0,
                        abl_fused_slot,
                        spec.mixer_block as u32,
                        0,
                        total_t as u32,
                        enable_pdl,
                    )?;
                    self.emit_shared_expert_opt(
                        stream,
                        spec.layer_idx,
                        total_t,
                        self.scratch.x_ffn,
                        m.shexp_up,
                        m.shexp_down,
                        self.scratch.sh_out,
                        true,
                        fuse_shexp_q,
                        enable_pdl,
                    )?;
                    if !fuse_abl4
                        && (self.adapters.abl4_active || self.adapters.force_adapter_nodes)
                    {
                        self.kernels.abl4_full_rxr_rows(
                            stream,
                            Abl4FullRxrRowsParams {
                                y: self.scratch.sh_out,
                                abl_slot: self.adapters.abl4_slot,
                                layer_index: spec.mixer_block as u32,
                                site: 1,
                                rows: total_t as u32,
                                hidden_size: h,
                                scale_override: 1.0,
                                enable_pdl,
                            },
                        )?;
                    }
                    Ok((0, 0, 0, 0, 0, 0, 0))
                } else if defer_final_write {
                    Ok((
                        self.scratch.w_upd,
                        0,
                        *attn_write,
                        *attn_retain,
                        abl_fused_slot,
                        spec.mixer_block as u32,
                        0,
                    ))
                } else {
                    self.emit_wide_residual_maybe_abl4(
                        stream,
                        self.scratch.w_upd,
                        0,
                        *attn_write,
                        *attn_retain,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        abl_fused_slot,
                        spec.mixer_block as u32,
                        0,
                        total_t as u32,
                        enable_pdl,
                    )?;
                    Ok((0, 0, 0, 0, 0, 0, 0))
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
                let ff = self.m5_config.feed_forward_length;
                let clamp = self.m5_config.activation_clamp as f32;
                let x_q8_bytes =
                    align_up(mxfp8_q8_1_bytes(total_t as u32, ffn_up.cols as u32), 256);
                let use_fused_pair_decode =
                    self.can_use_fused_pair_decode(total_t, *ffn_up, *ffn_down, ff, clamp, true);
                if use_fused_pair_decode {
                    let x_q8_ptr = self.scratch.mxfp8_scratch;
                    let mid_q8_ptr = x_q8_ptr + x_q8_bytes as u64;
                    self.kernels.mxfp8_decode_gemv_q8_1_relu2_q8_1(
                        stream,
                        MxFp8DecodeGemvRelu2Q81Params {
                            x_f32: self.scratch.x_ffn,
                            x_q8_1: 0,
                            q8_scratch: x_q8_ptr,
                            w: ffn_up.ptr,
                            out_q8_1: mid_q8_ptr,
                            out_f32: 0,
                            m: total_t as u32,
                            n: ff as u32,
                            k: ffn_up.cols as u32,
                            clamp,
                            enable_pdl,
                        },
                    )?;
                    self.kernels.mxfp8_pair_down_q8_1(
                        stream,
                        MxFp8PairDownQ81Params {
                            w_paired: ffn_down.ptr,
                            x_q8_1: mid_q8_ptr,
                            y: self.scratch.w_upd,
                            ld_y: ffn_down.rows as u64,
                            m: total_t as u32,
                            n: ffn_down.rows as u32,
                            k: ff as u32,
                            discard_x_q8: true,
                            enable_pdl,
                        },
                    )?;
                } else {
                    self.linear_matrix_opt_reuse(
                        stream,
                        self.scratch.x_ffn,
                        *ffn_up,
                        self.scratch.ffn_h,
                        total_t,
                        spec.layer_idx,
                        Some(DenseLoraTarget::FfnUp),
                        reuse_x_qx,
                        enable_pdl,
                    )?;
                    let q_bytes = total_t * (ff / 32) * MXFP8_QUANT2_BLOCK_BYTES;
                    let can_fused_relu2_q = total_t <= 8
                        && self.rt.caps().mxfp_block_tc
                        && ffn_down.dtype == DType::MxFp8
                        && !self.can_use_mxfp8_q8_1_decode(total_t, *ffn_down)
                        && ffn_down.cols == ff
                        && ff.is_multiple_of(128)
                        && self.scratch.mxfp8_scratch_bytes >= q_bytes;
                    if can_fused_relu2_q {
                        self.kernels.mxfp8_quantize_x_2term_relu2(
                            stream,
                            self.scratch.ffn_h,
                            self.scratch.mxfp8_scratch,
                            total_t as u32,
                            ff as u32,
                            clamp,
                            self.adapters.lora_active || self.adapters.force_adapter_nodes,
                            enable_pdl,
                        )?;
                        self.linear_matrix_opt_reuse(
                            stream,
                            self.scratch.ffn_h,
                            *ffn_down,
                            self.scratch.w_upd,
                            total_t,
                            spec.layer_idx,
                            Some(DenseLoraTarget::FfnDown),
                            true,
                            enable_pdl,
                        )?;
                    } else {
                        self.kernels.relu2_q8_1(
                            stream,
                            Relu2Q81Params {
                                x: self.scratch.ffn_h,
                                out_q8_1: 0,
                                out_f32: self.scratch.ffn_h,
                                rows: total_t as u32,
                                cols: ff as u32,
                                clamp,
                                enable_pdl,
                            },
                        )?;
                        self.linear_matrix(
                            stream,
                            self.scratch.ffn_h,
                            *ffn_down,
                            self.scratch.w_upd,
                            total_t,
                            spec.layer_idx,
                            Some(DenseLoraTarget::FfnDown),
                            enable_pdl,
                        )?;
                    }
                }
                if !fuse_abl4 {
                    self.kernels.abl4_full_rxr_rows(
                        stream,
                        Abl4FullRxrRowsParams {
                            y: self.scratch.w_upd,
                            abl_slot: self.adapters.abl4_slot,
                            layer_index: spec.mixer_block as u32,
                            site: 1,
                            rows: total_t as u32,
                            hidden_size: h,
                            scale_override: 1.0,
                            enable_pdl,
                        },
                    )?;
                }
                if defer_final_write {
                    Ok((
                        self.scratch.w_upd,
                        0,
                        *ffn_write,
                        *ffn_retain,
                        abl_fused_slot,
                        spec.mixer_block as u32,
                        1,
                    ))
                } else {
                    self.emit_wide_residual_maybe_abl4(
                        stream,
                        self.scratch.w_upd,
                        0,
                        *ffn_write,
                        *ffn_retain,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        abl_fused_slot,
                        spec.mixer_block as u32,
                        1,
                        total_t as u32,
                        enable_pdl,
                    )?;
                    Ok((0, 0, 0, 0, 0, 0, 0))
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_readout_and_logits_opt(
        &self,
        stream: CuStream,
        batch: usize,
        h_final_dst: CuDevicePtr,
        logits_dst: CuDevicePtr,
        use_vhead: bool,
        with_argmax: bool,
        enable_pdl: bool,
    ) -> Result<(), ModelError> {
        self.emit_readout_and_logits_with_write(
            stream,
            batch,
            h_final_dst,
            logits_dst,
            (0, 0, 0, 0, 0, 0, 0),
            use_vhead,
            with_argmax,
            enable_pdl,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_readout_and_logits_with_write(
        &self,
        stream: CuStream,
        batch: usize,
        h_final_dst: CuDevicePtr,
        logits_dst: CuDevicePtr,
        pend: (
            CuDevicePtr,
            CuDevicePtr,
            CuDevicePtr,
            CuDevicePtr,
            CuDevicePtr,
            u32,
            u32,
        ),
        use_vhead: bool,
        with_argmax: bool,
        enable_pdl: bool,
    ) -> Result<(), ModelError> {
        let (u1, u2, wr, rt, abl_slot, abl_layer, abl_site) = pend;
        let h = self.m5_config.hidden_size;
        let vocab = self.m5_config.vocab_size;
        let do_vhead = use_vhead && self.head_proxy != 0 && batch <= MAX_LOGITS_BATCH;
        let fuse_out_q = !do_vhead && self.can_fuse_wide_res_q2term(batch, self.output_weight);
        self.emit_wide_residual_maybe_abl4_q2term(
            stream,
            u1,
            u2,
            wr,
            rt,
            self.readout_weights,
            self.output_norm,
            h_final_dst,
            if fuse_out_q {
                self.scratch.mxfp8_scratch
            } else {
                0
            },
            0,
            0,
            0,
            abl_slot,
            abl_layer,
            abl_site,
            batch as u32,
            enable_pdl,
        )?;
        if do_vhead {
            self.kernels.mx_vhead_with_pmax(
                stream,
                MxVheadWithPmaxParams {
                    w_mxfp8: self.output_weight.ptr,
                    proxy_buf: self.head_proxy,
                    x: h_final_dst,
                    y: logits_dst,
                    ld_y: vocab as u64,
                    scratch: self.scratch.head_proxy_scratch,
                    scratch_bytes: self.scratch.head_proxy_scratch_bytes,
                    out_token_ids: self.scratch.argmax_idx,
                    out_pmax: if with_argmax {
                        self.scratch.argmax_val
                    } else {
                        0
                    },
                    m: batch as u32,
                    vocab: vocab as u32,
                    k: h as u32,
                    enable_pdl,
                },
            )?;
        } else {
            self.linear_mxfp8_inner(
                stream,
                h_final_dst,
                self.output_weight,
                logits_dst,
                batch,
                fuse_out_q,
                enable_pdl,
            )?;
            if with_argmax {
                self.aux.argmax_pmax_f32(
                    stream,
                    logits_dst,
                    self.scratch.argmax_idx,
                    self.scratch.argmax_val,
                    batch as u32,
                    vocab as u32,
                    enable_pdl,
                )?;
            }
        }
        Ok(())
    }

    pub(super) fn emit_readout_and_logits(
        &self,
        stream: CuStream,
        batch: usize,
        h_final_dst: CuDevicePtr,
        logits_dst: CuDevicePtr,
        enable_pdl: bool,
    ) -> Result<(), ModelError> {
        self.emit_readout_and_logits_opt(
            stream,
            batch,
            h_final_dst,
            logits_dst,
            false,
            false,
            enable_pdl,
        )
    }
}
