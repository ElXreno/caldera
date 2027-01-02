use crate::ModelError;
use crate::common::arena_host::HostTokenEmbd;
use crate::common::graph::ModelGraphCache;
use crate::common::{TENSOR_ALIGN, align_up};
use crate::deepseek_v4::kv::{DS41_DSPARK_STAGES, DS41_DSPARK_SWA_WIN, DS41_SWA_SLACK};
use crate::deepseek_v4::loader::{
    Ds41DecodeScratchSlice, Ds41GpuLoraSet, Ds41GpuMatrix, Ds41GpuVecF32, Ds41MatrixDType,
    apply_lora_if_present, decode_ds41_token_embd_rows, dequant_dense_row_to_f32,
    launch_dense_linear_with_q8_1, launch_grouped_wo_a_decode, quantize_decode_x_q8_1,
    rate_desc_from_layout, serialize_rate_descs_le, write_f32_le,
};
use caldera_cuda::deepseek_v4::Ds41AddInplaceParams;
use caldera_cuda::{
    CU_STREAM_CAPTURE_MODE_THREAD_LOCAL, CuDevicePtr, CudaError, CudaRuntime,
    DS41_CUR_KV_POS0_FROM_QPOS, DeepSeekV4Kernels, Ds41ClampedSwigluParams,
    Ds41CsaFlashAttnD512MixedParams, Ds41DSparkExl3MoeFusedParams, Ds41DSparkMarkovConfStepParams,
    Ds41DenseWeightFormat, Ds41Exl3RateDesc, Ds41FakeQuantFp8Pow2Params,
    Ds41GemvGateUpSwigluQ81Params, Ds41HcMixSinkhornParams, Ds41HcPostParams, Ds41HcPreParams,
    Ds41RmsNormParams, Ds41RopeTail64Params, Ds41RouterTopkParams, Ds41SwaRingWriteBf16Params,
    Ds41YarnConfig, GpuBuffer, HostMmapBuffer, NvrtcGemmBackend, OwnedCuStream, PinnedHostMmap,
    Sm89Kernels, ds41_cpu_dequantize_q8_0_row, ds41_cpu_quantize_q6_k_row,
    ds41_csa_splitk_scratch_bytes, ds41_dense_splitk_scratch_bytes,
    ds41_dspark_markov_scratch_bytes, ds41_dspark_moe_scratch_bytes, ds41_q8_1_scratch_offsets,
};
use caldera_formats::{
    DSPARK_MARKOV_DIM, DSparkExl3File, DSparkGgufMeta, DeepSeek41GgufMeta, DenseLoraTarget,
    GgufFile, exl3_expert_layout,
};
use caldera_hal::DType;
use caldera_io::{DIRECT_IO_ALIGN, DirectReadPool};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread;

pub const DSPARK_DRAFT_BLOCK_SIZE: usize = 5;
pub const DSPARK_DEFAULT_CONF_THRESHOLD: f32 = 0.40;
pub const DSPARK_DEFAULT_CUM_THRESHOLD: f32 = 0.18;
pub const DSPARK_DEFAULT_NOISE_TOKEN_ID: u32 = 128_799;

#[derive(Debug, Clone)]
struct DSparkStageGpu {
    hc_attn_fn: Ds41GpuMatrix,
    hc_attn_base: Ds41GpuVecF32,
    hc_attn_scale: Ds41GpuVecF32,
    hc_ffn_fn: Ds41GpuMatrix,
    hc_ffn_base: Ds41GpuVecF32,
    hc_ffn_scale: Ds41GpuVecF32,
    attn_norm: Ds41GpuVecF32,
    ffn_norm: Ds41GpuVecF32,
    wq_a: Ds41GpuMatrix,
    q_norm: Ds41GpuVecF32,
    wq_b: Ds41GpuMatrix,
    wkv: Ds41GpuMatrix,
    kv_norm: Ds41GpuVecF32,
    attn_sink: Ds41GpuVecF32,
    wo_a: Ds41GpuMatrix,
    wo_a_format: Ds41DenseWeightFormat,
    wo_b: Ds41GpuMatrix,
    gate_weight: Ds41GpuMatrix,
    gate_bias: Ds41GpuVecF32,
    shexp_w1: Ds41GpuMatrix,
    shexp_w2: Ds41GpuMatrix,
    shexp_w3: Ds41GpuMatrix,
    rate_descs_off: usize,
    num_rate_descs: usize,
    rate_buckets_off: usize,
    expert_blob_offs: Vec<usize>,
    expert_ptrs_off: usize,
}

struct DSparkSlotRing {
    swa_buf: GpuBuffer,
    ring_offs: [usize; DS41_DSPARK_STAGES],
    pos_offs: [usize; DS41_DSPARK_STAGES],
    pos_shadow: [Vec<i32>; DS41_DSPARK_STAGES],
    last_target_hidden_gpu: GpuBuffer,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct DSparkDraftGraphKey {
    seq_slot: usize,
    weights_base: u64,
    scratch_base: u64,
    ring_base: u64,
    trunk_out_ptr: u64,
    trunk_out_dtype: u8,
    record_timestamps: bool,
}

#[derive(Debug, Clone, Copy)]
struct DraftStageLayout {
    init_x_off: usize,
    init_pre_off: usize,
    q_pos_off: usize,
    last_tok_off: usize,
    htod_bytes: usize,
    tok_out_off: usize,
    conf_out_off: usize,
    stamps_off: usize,
    dtoh_no_ts_bytes: usize,
    dtoh_with_ts_bytes: usize,
    total_bytes: usize,
}

impl DraftStageLayout {
    fn compute(bs: usize, hc: usize, d: usize) -> Self {
        let init_x_off = 0usize;
        let init_pre_off = align_up(init_x_off + bs * hc * d * 4, TENSOR_ALIGN);
        let q_pos_off = align_up(init_pre_off + bs * hc * 4, TENSOR_ALIGN);
        let last_tok_off = align_up(q_pos_off + bs * 4, TENSOR_ALIGN);
        let htod_bytes = last_tok_off + 4;
        let tok_out_off = align_up(htod_bytes, TENSOR_ALIGN);
        let conf_out_off = tok_out_off + bs * 4;
        let dtoh_no_ts_bytes = (conf_out_off - tok_out_off) + bs * 4;
        let stamps_off = align_up(conf_out_off + bs * 4, 8);
        let dtoh_with_ts_bytes = (stamps_off - tok_out_off) + 24;
        let total_bytes = align_up(stamps_off + 32, 4096).max(4096);
        Self {
            init_x_off,
            init_pre_off,
            q_pos_off,
            last_tok_off,
            htod_bytes,
            tok_out_off,
            conf_out_off,
            stamps_off,
            dtoh_no_ts_bytes,
            dtoh_with_ts_bytes,
            total_bytes,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct DSparkScratchCarve {
    htod_dev_base: CuDevicePtr,
    x_state: CuDevicePtr,
    pre_state: CuDevicePtr,
    q_pos_buf: CuDevicePtr,
    last_tok_buf: CuDevicePtr,
    h_state: CuDevicePtr,
    hc_pre_buf: CuDevicePtr,
    hc_post_buf: CuDevicePtr,
    hc_comb_buf: CuDevicePtr,
    hc_flat_norm: CuDevicePtr,
    hc_mixes: CuDevicePtr,
    xin_buf: CuDevicePtr,
    xn_buf: CuDevicePtr,
    qa_buf: CuDevicePtr,
    q_buf: CuDevicePtr,
    kvb_buf: CuDevicePtr,
    attn_o_buf: CuDevicePtr,
    oa_buf: CuDevicePtr,
    attn_out_buf: CuDevicePtr,
    rl_buf: CuDevicePtr,
    top_ids_buf: CuDevicePtr,
    top_wts_buf: CuDevicePtr,
    moe_scr_buf: CuDevicePtr,
    moe_scr_bytes: usize,
    routed_buf: CuDevicePtr,
    sh_g_buf: CuDevicePtr,
    sh_u_buf: CuDevicePtr,
    sh_i_buf: CuDevicePtr,
    sh_o_buf: CuDevicePtr,
    logits_buf: CuDevicePtr,
    markov_scr_buf: CuDevicePtr,
    markov_scr_bytes: usize,
    csa_splitk_buf: CuDevicePtr,
    csa_splitk_bytes: usize,
    q8_xn_buf: CuDevicePtr,
    q8_xn_bytes: usize,
    q8_aux_buf: CuDevicePtr,
    q8_aux_bytes: usize,
    dense_splitk_buf: CuDevicePtr,
    dense_splitk_bytes: usize,
    feed_mx_raw: CuDevicePtr,
    feed_mx_norm: CuDevicePtr,
    feed_kv_raw: CuDevicePtr,
    feed_kv_rot: CuDevicePtr,
    dtoh_dev_base: CuDevicePtr,
    out_toks_buf: CuDevicePtr,
    out_confs_buf: CuDevicePtr,
    draft_stamps_buf: CuDevicePtr,
    total_bytes: usize,
}

impl DSparkScratchCarve {
    fn compute(
        base: CuDevicePtr,
        max_feed_tokens: usize,
        meta: &DSparkGgufMeta,
        ly: DraftStageLayout,
    ) -> Self {
        let d = meta.hidden_size;
        let hc = meta.hc_count;
        let mix = (2 + hc) * hc;
        let nh = meta.num_attention_heads;
        let dh = meta.head_dim;
        let rq = meta.q_lora_rank;
        let og = meta.o_groups.max(1);
        let ol = meta.o_lora_rank;
        let ogd = (nh * dh) / og;
        let ff = meta.moe_intermediate_size;
        let ne = meta.expert_count;
        let nu = meta.expert_used_count;
        let vocab = meta.vocab_size;
        let bs = DSPARK_DRAFT_BLOCK_SIZE;
        let k_max = max_feed_tokens.max(bs);

        let carve = |cursor: &mut usize, bytes: usize| -> CuDevicePtr {
            let p = base + *cursor as u64;
            *cursor = align_up(*cursor + bytes.max(TENSOR_ALIGN), TENSOR_ALIGN);
            p
        };
        let mut off = 0usize;

        let htod_dev_base = carve(&mut off, ly.tok_out_off);
        let x_state = htod_dev_base + ly.init_x_off as u64;
        let pre_state = htod_dev_base + ly.init_pre_off as u64;
        let q_pos_buf = htod_dev_base + ly.q_pos_off as u64;
        let last_tok_buf = htod_dev_base + ly.last_tok_off as u64;

        let h_state = carve(&mut off, bs * hc * d * 4);
        let hc_pre_buf = carve(&mut off, bs * hc * 4);
        let hc_post_buf = carve(&mut off, bs * hc * 4);
        let hc_comb_buf = carve(&mut off, bs * hc * hc * 4);
        let hc_flat_norm = carve(&mut off, bs * hc * d * 4);
        let hc_mixes = carve(&mut off, bs * mix * 4);
        let xin_buf = carve(&mut off, bs * d * 4);
        let xn_buf = carve(&mut off, bs * d * 4);
        let qa_buf = carve(&mut off, bs * rq * 4);
        let q_buf = carve(&mut off, bs * nh * dh * 4);
        let kvb_buf = carve(&mut off, bs * dh * 4);
        let attn_o_buf = carve(&mut off, bs * nh * dh * 4);
        let oa_buf = carve(&mut off, bs * og * ol * 4);
        let attn_out_buf = carve(&mut off, bs * d * 4);
        let rl_buf = carve(&mut off, bs * ne * 4);
        let top_ids_buf = carve(&mut off, bs * nu * 4);
        let top_wts_buf = carve(&mut off, bs * nu * 4);
        let moe_scr_bytes = ds41_dspark_moe_scratch_bytes(bs * nu, (bs * nu).min(ne), ff);
        let moe_scr_buf = carve(&mut off, moe_scr_bytes);
        let routed_buf = carve(&mut off, bs * d * 4);
        let sh_g_buf = carve(&mut off, bs * ff * 4);
        let sh_u_buf = carve(&mut off, bs * ff * 4);
        let sh_i_buf = carve(&mut off, bs * ff * 4);
        let sh_o_buf = carve(&mut off, bs * d * 4);
        let logits_buf = carve(&mut off, bs * vocab * 4);
        let markov_scr_bytes = ds41_dspark_markov_scratch_bytes();
        let markov_scr_buf = carve(&mut off, markov_scr_bytes);
        let csa_splitk_bytes = ds41_csa_splitk_scratch_bytes(bs, nh, 4);
        let csa_splitk_buf = carve(&mut off, csa_splitk_bytes);
        let dtoh_dev_base = carve(&mut off, ly.dtoh_with_ts_bytes + 32);
        let out_toks_buf = dtoh_dev_base;
        let out_confs_buf = dtoh_dev_base + (ly.conf_out_off - ly.tok_out_off) as u64;
        let draft_stamps_buf = dtoh_dev_base + (ly.stamps_off - ly.tok_out_off) as u64;

        let mut feed_off = 0usize;
        let feed_mx_raw = carve(&mut feed_off, k_max * d * 4);
        let feed_mx_norm = carve(&mut feed_off, k_max * d * 4);
        let feed_kv_raw = carve(&mut feed_off, k_max * dh * 4);
        let feed_kv_rot = carve(&mut feed_off, k_max * dh * 4);

        off = off.max(feed_off);
        let q8_xn_bytes = ds41_q8_1_scratch_offsets(8, 3 * d).1;
        let q8_xn_buf = carve(&mut off, q8_xn_bytes);
        let aux_max_k = ogd.max(rq).max(ff).max(og * ol).max(d);
        let q8_aux_bytes = ds41_q8_1_scratch_offsets(8 * og, aux_max_k).1;
        let q8_aux_buf = carve(&mut off, q8_aux_bytes);
        let dense_splitk_bytes = ds41_dense_splitk_scratch_bytes(8, 2048);
        let dense_splitk_buf = carve(&mut off, dense_splitk_bytes);

        let total_bytes = off;
        Self {
            htod_dev_base,
            x_state,
            pre_state,
            q_pos_buf,
            last_tok_buf,
            h_state,
            hc_pre_buf,
            hc_post_buf,
            hc_comb_buf,
            hc_flat_norm,
            hc_mixes,
            xin_buf,
            xn_buf,
            qa_buf,
            q_buf,
            kvb_buf,
            attn_o_buf,
            oa_buf,
            attn_out_buf,
            rl_buf,
            top_ids_buf,
            top_wts_buf,
            moe_scr_buf,
            moe_scr_bytes,
            routed_buf,
            sh_g_buf,
            sh_u_buf,
            sh_i_buf,
            sh_o_buf,
            logits_buf,
            markov_scr_buf,
            markov_scr_bytes,
            csa_splitk_buf,
            csa_splitk_bytes,
            q8_xn_buf,
            q8_xn_bytes,
            q8_aux_buf,
            q8_aux_bytes,
            dense_splitk_buf,
            dense_splitk_bytes,
            feed_mx_raw,
            feed_mx_norm,
            feed_kv_raw,
            feed_kv_rot,
            dtoh_dev_base,
            out_toks_buf,
            out_confs_buf,
            draft_stamps_buf,
            total_bytes,
        }
    }
}

struct DSparkDirectJob {
    path: PathBuf,
    file_off: u64,
    byte_len: usize,
    dst_off: usize,
}

enum DSparkTransformKind {
    RequantQ8ToQ6 {
        in_dim: usize,
        out_dim: usize,
        dst_bytes: usize,
    },
    DequantMatrixToF32 {
        dtype: Ds41MatrixDType,
        in_dim: usize,
        out_dim: usize,
    },
    VecToF32 {
        dtype: Ds41MatrixDType,
        elems: usize,
    },
}

struct DSparkTransformJob {
    path: PathBuf,
    file_off: u64,
    src_bytes: usize,
    dst_off: usize,
    kind: DSparkTransformKind,
}

struct DSparkStashPlanner {
    host_stash: Vec<u8>,
    direct_jobs: Vec<DSparkDirectJob>,
    transform_jobs: Vec<DSparkTransformJob>,
}

impl DSparkStashPlanner {
    fn new() -> Self {
        Self {
            host_stash: Vec::new(),
            direct_jobs: Vec::new(),
            transform_jobs: Vec::new(),
        }
    }

    fn reserve(&mut self, byte_len: usize) -> usize {
        let off = align_up(self.host_stash.len(), TENSOR_ALIGN);
        self.host_stash
            .resize(align_up(off + byte_len.max(4), TENSOR_ALIGN), 0);
        off
    }

    fn push_bytes(&mut self, raw: &[u8]) -> usize {
        let off = self.reserve(raw.len());
        self.host_stash[off..off + raw.len()].copy_from_slice(raw);
        off
    }

    fn push_f32(&mut self, vals: &[f32]) -> Ds41GpuVecF32 {
        let mut raw = vec![0u8; vals.len() * 4];
        write_f32_le(vals, &mut raw);
        let off = self.push_bytes(&raw);
        Ds41GpuVecF32 {
            ptr: off as u64,
            offset: off,
            len: vals.len(),
        }
    }

    fn plan_vec(
        &mut self,
        gguf: &GgufFile,
        meta: &DSparkGgufMeta,
        canonical: &str,
        expected: usize,
    ) -> Result<Ds41GpuVecF32, ModelError> {
        let bind = meta
            .binding_for_canonical(canonical)
            .ok_or_else(|| ModelError::MissingTensor(canonical.to_string()))?;
        let info = gguf
            .tensor_meta(&bind.source)
            .ok_or_else(|| ModelError::MissingTensor(bind.source.clone()))?;
        let elems: usize = info
            .shape
            .iter()
            .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
            .ok_or_else(|| ModelError::InvalidConfig(format!("{} shape overflow", info.name)))?;
        if elems != expected {
            return Err(ModelError::ShapeMismatch(format!(
                "{} expected {expected} elements, got {elems} ({:?})",
                info.name, info.shape
            )));
        }
        let dt = Ds41MatrixDType::from_gguf_type(info.ggml_type)?;
        let src_bytes = dt.row_bytes(elems)?;
        let (shard_path, file_off, _) = gguf.tensor_file_location(&info.name)?;
        let off = self.reserve(expected * 4);
        if dt == Ds41MatrixDType::F32 {
            self.direct_jobs.push(DSparkDirectJob {
                path: shard_path.to_path_buf(),
                file_off,
                byte_len: src_bytes,
                dst_off: off,
            });
        } else {
            self.transform_jobs.push(DSparkTransformJob {
                path: shard_path.to_path_buf(),
                file_off,
                src_bytes,
                dst_off: off,
                kind: DSparkTransformKind::VecToF32 { dtype: dt, elems },
            });
        }
        Ok(Ds41GpuVecF32 {
            ptr: off as u64,
            offset: off,
            len: expected,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn plan_mat(
        &mut self,
        gguf: &GgufFile,
        meta: &DSparkGgufMeta,
        canonical: &str,
        in_dim: usize,
        out_dim: usize,
        allow_requant_q6k: bool,
        force_ds41_fmt: bool,
    ) -> Result<(Ds41GpuMatrix, Ds41DenseWeightFormat), ModelError> {
        let bind = meta
            .binding_for_canonical(canonical)
            .ok_or_else(|| ModelError::MissingTensor(canonical.to_string()))?;
        let info = gguf
            .tensor_meta(&bind.source)
            .ok_or_else(|| ModelError::MissingTensor(bind.source.clone()))?;
        let (got_in, got_out) = match info.shape.as_slice() {
            [ne0, ne1] => (*ne0, *ne1),
            [ne0, ne1, ne2] => (*ne0, (*ne1) * (*ne2)),
            [ne0] if out_dim == 1 => (*ne0, 1usize),
            other => {
                return Err(ModelError::ShapeMismatch(format!(
                    "{} unexpected shape {:?}",
                    info.name, other
                )));
            }
        };
        if got_in != in_dim || got_out != out_dim {
            return Err(ModelError::ShapeMismatch(format!(
                "{} expected [{in_dim}, {out_dim}], got [{got_in}, {got_out}]",
                info.name
            )));
        }
        let dt = Ds41MatrixDType::from_gguf_type(info.ggml_type)?;
        let row_b = dt.row_bytes(in_dim)?;
        let src_bytes = row_b.checked_mul(out_dim).ok_or_else(|| {
            ModelError::InvalidConfig(format!("{} byte size overflow", info.name))
        })?;
        let (shard_path, file_off, _) = gguf.tensor_file_location(&info.name)?;
        let do_requant =
            allow_requant_q6k && dt == Ds41MatrixDType::Q8_0 && in_dim.is_multiple_of(256);

        if do_requant {
            let q6_row = (in_dim / 256) * 210;
            let dst_bytes = out_dim.checked_mul(q6_row).ok_or_else(|| {
                ModelError::InvalidConfig(format!("{} Q6_K size overflow", info.name))
            })?;
            let off = self.reserve(dst_bytes);
            self.transform_jobs.push(DSparkTransformJob {
                path: shard_path.to_path_buf(),
                file_off,
                src_bytes,
                dst_off: off,
                kind: DSparkTransformKind::RequantQ8ToQ6 {
                    in_dim,
                    out_dim,
                    dst_bytes,
                },
            });
            Ok((
                Ds41GpuMatrix {
                    ptr: off as u64,
                    offset: off,
                    byte_len: dst_bytes,
                    dtype: Ds41MatrixDType::Q6K,
                    in_dim,
                    out_dim,
                },
                Ds41DenseWeightFormat::Q6K,
            ))
        } else if let Some(fmt) = dt.as_ds41_dense_format() {
            let off = self.reserve(src_bytes);
            self.direct_jobs.push(DSparkDirectJob {
                path: shard_path.to_path_buf(),
                file_off,
                byte_len: src_bytes,
                dst_off: off,
            });
            Ok((
                Ds41GpuMatrix {
                    ptr: off as u64,
                    offset: off,
                    byte_len: src_bytes,
                    dtype: dt,
                    in_dim,
                    out_dim,
                },
                fmt,
            ))
        } else if force_ds41_fmt {
            let dst_bytes = in_dim * out_dim * 4;
            let off = self.reserve(dst_bytes);
            self.transform_jobs.push(DSparkTransformJob {
                path: shard_path.to_path_buf(),
                file_off,
                src_bytes,
                dst_off: off,
                kind: DSparkTransformKind::DequantMatrixToF32 {
                    dtype: dt,
                    in_dim,
                    out_dim,
                },
            });
            Ok((
                Ds41GpuMatrix {
                    ptr: off as u64,
                    offset: off,
                    byte_len: dst_bytes,
                    dtype: Ds41MatrixDType::F32,
                    in_dim,
                    out_dim,
                },
                Ds41DenseWeightFormat::F32,
            ))
        } else {
            let off = self.reserve(src_bytes);
            self.direct_jobs.push(DSparkDirectJob {
                path: shard_path.to_path_buf(),
                file_off,
                byte_len: src_bytes,
                dst_off: off,
            });
            Ok((
                Ds41GpuMatrix {
                    ptr: off as u64,
                    offset: off,
                    byte_len: src_bytes,
                    dtype: dt,
                    in_dim,
                    out_dim,
                },
                Ds41DenseWeightFormat::F32,
            ))
        }
    }

    fn execute_dense_reads(&mut self, direct_pool: &DirectReadPool) -> Result<(), ModelError> {
        if !self.direct_jobs.is_empty() {
            self.direct_jobs.sort_unstable_by_key(|j| j.dst_off);
            let mut reqs: Vec<(&Path, u64, &mut [u8])> = Vec::with_capacity(self.direct_jobs.len());
            let mut rest = self.host_stash.as_mut_slice();
            let mut base = 0usize;
            let mut expected = 0usize;
            for job in &self.direct_jobs {
                if job.byte_len == 0 {
                    continue;
                }
                let skip = job.dst_off - base;
                let (_, after_skip) = rest.split_at_mut(skip);
                let (dst_slice, tail) = after_skip.split_at_mut(job.byte_len);
                rest = tail;
                base = job.dst_off + job.byte_len;
                expected += job.byte_len;
                reqs.push((job.path.as_path(), job.file_off, dst_slice));
            }
            reqs.sort_unstable_by(|a, b| a.0.cmp(b.0).then_with(|| a.1.cmp(&b.1)));
            let got = direct_pool
                .read_spans_parallel(&mut reqs, 16)
                .map_err(CudaError::from)?;
            if got != expected {
                return Err(ModelError::InvalidConfig(format!(
                    "short DSpark direct GGUF read: got {got} expected {expected}"
                )));
            }
        }

        if !self.transform_jobs.is_empty() {
            self.transform_jobs.sort_unstable_by(|a, b| {
                a.path
                    .cmp(&b.path)
                    .then_with(|| a.file_off.cmp(&b.file_off))
            });
            let mut total_src = 0usize;
            let mut ranges = Vec::with_capacity(self.transform_jobs.len());
            for job in &self.transform_jobs {
                ranges.push((total_src, job.src_bytes));
                total_src += job.src_bytes;
            }
            let mut raw_buf = vec![0u8; total_src];
            {
                let mut reqs: Vec<(&Path, u64, &mut [u8])> =
                    Vec::with_capacity(self.transform_jobs.len());
                let mut rest = raw_buf.as_mut_slice();
                for (job, &(_, len)) in self.transform_jobs.iter().zip(ranges.iter()) {
                    let (dst_slice, tail) = rest.split_at_mut(len);
                    rest = tail;
                    if len > 0 {
                        reqs.push((job.path.as_path(), job.file_off, dst_slice));
                    }
                }
                let got = direct_pool
                    .read_spans_parallel(&mut reqs, 16)
                    .map_err(CudaError::from)?;
                if got != total_src {
                    return Err(ModelError::InvalidConfig(format!(
                        "short DSpark transform GGUF read: got {got} expected {total_src}"
                    )));
                }
            }

            let mut outputs: Vec<(usize, Vec<u8>)> = Vec::with_capacity(self.transform_jobs.len());
            for job in &self.transform_jobs {
                let out_len = match job.kind {
                    DSparkTransformKind::RequantQ8ToQ6 { dst_bytes, .. } => dst_bytes,
                    DSparkTransformKind::DequantMatrixToF32 {
                        in_dim, out_dim, ..
                    } => in_dim * out_dim * 4,
                    DSparkTransformKind::VecToF32 { elems, .. } => elems * 4,
                };
                outputs.push((job.dst_off, vec![0u8; out_len]));
            }

            struct RequantChunk<'a> {
                src: &'a [u8],
                dst: &'a mut [u8],
                in_dim: usize,
                q8_row: usize,
                q6_row: usize,
            }
            let mut requant_chunks: Vec<RequantChunk<'_>> = Vec::new();
            for ((job, &(start, len)), (_, out_vec)) in self
                .transform_jobs
                .iter()
                .zip(ranges.iter())
                .zip(outputs.iter_mut())
            {
                let raw = &raw_buf[start..start + len];
                match job.kind {
                    DSparkTransformKind::RequantQ8ToQ6 {
                        in_dim, out_dim, ..
                    } => {
                        let q8_row = (in_dim / 32) * 34;
                        let q6_row = (in_dim / 256) * 210;
                        let chunk_rows = 64usize.min(out_dim.max(1));
                        let mut r0 = 0usize;
                        for dst_chunk in out_vec.chunks_mut(chunk_rows * q6_row) {
                            let count = dst_chunk.len() / q6_row;
                            let src_chunk = &raw[r0 * q8_row..(r0 + count) * q8_row];
                            requant_chunks.push(RequantChunk {
                                src: src_chunk,
                                dst: dst_chunk,
                                in_dim,
                                q8_row,
                                q6_row,
                            });
                            r0 += count;
                        }
                    }
                    DSparkTransformKind::DequantMatrixToF32 {
                        dtype,
                        in_dim,
                        out_dim,
                    } => {
                        let row_b = dtype.row_bytes(in_dim)?;
                        let mut row_f32 = vec![0.0f32; in_dim];
                        for r in 0..out_dim {
                            dequant_dense_row_to_f32(
                                &raw[r * row_b..(r + 1) * row_b],
                                dtype,
                                in_dim,
                                &mut row_f32,
                            )?;
                            write_f32_le(
                                &row_f32,
                                &mut out_vec[r * in_dim * 4..(r + 1) * in_dim * 4],
                            );
                        }
                    }
                    DSparkTransformKind::VecToF32 { dtype, elems } => {
                        let mut vals = vec![0.0f32; elems];
                        dequant_dense_row_to_f32(raw, dtype, elems, &mut vals)?;
                        write_f32_le(&vals, out_vec);
                    }
                }
            }

            if !requant_chunks.is_empty() {
                let n_threads = thread::available_parallelism()
                    .map(|n| n.get().clamp(1, 16))
                    .unwrap_or(4)
                    .min(requant_chunks.len());
                if n_threads <= 1 {
                    for ch in requant_chunks {
                        let count = ch.dst.len() / ch.q6_row;
                        for i in 0..count {
                            let f32_row = ds41_cpu_dequantize_q8_0_row(
                                &ch.src[i * ch.q8_row..(i + 1) * ch.q8_row],
                                ch.in_dim,
                            );
                            let q6 = ds41_cpu_quantize_q6_k_row(&f32_row);
                            ch.dst[i * ch.q6_row..(i + 1) * ch.q6_row].copy_from_slice(&q6);
                        }
                    }
                } else {
                    let per_worker = requant_chunks.len().div_ceil(n_threads);
                    let mut rest = requant_chunks.as_mut_slice();
                    thread::scope(|scope| {
                        while !rest.is_empty() {
                            let take = rest.len().min(per_worker);
                            let (bucket, tail) = rest.split_at_mut(take);
                            rest = tail;
                            scope.spawn(move || {
                                for ch in bucket {
                                    let count = ch.dst.len() / ch.q6_row;
                                    for i in 0..count {
                                        let f32_row = ds41_cpu_dequantize_q8_0_row(
                                            &ch.src[i * ch.q8_row..(i + 1) * ch.q8_row],
                                            ch.in_dim,
                                        );
                                        let q6 = ds41_cpu_quantize_q6_k_row(&f32_row);
                                        ch.dst[i * ch.q6_row..(i + 1) * ch.q6_row]
                                            .copy_from_slice(&q6);
                                    }
                                }
                            });
                        }
                    });
                }
            }

            for (dst_off, bytes) in outputs {
                self.host_stash[dst_off..dst_off + bytes.len()].copy_from_slice(&bytes);
            }
        }
        Ok(())
    }
}

pub struct Ds41DSparkDrafter {
    pub meta: DSparkGgufMeta,
    pub target_layers: [usize; 3],
    pub mask_token_id: u32,
    pub exl3_swiglu_limit: f32,
    pub conf_threshold: f32,
    pub cum_threshold: f32,
    pub raw_cap: usize,
    host_stash: Vec<u8>,
    weights_gpu: Option<GpuBuffer>,
    scratch_gpu: Option<GpuBuffer>,
    draft_stage_layout: DraftStageLayout,
    draft_stage_host: PinnedHostMmap,
    cap_stream: OwnedCuStream,
    draft_graphs: ModelGraphCache<DSparkDraftGraphKey>,
    main_proj: Ds41GpuMatrix,
    main_norm: Ds41GpuVecF32,
    out_norm: Ds41GpuVecF32,
    markov_w1: Ds41GpuMatrix,
    markov_w1_format: Ds41DenseWeightFormat,
    markov_w2: Ds41GpuMatrix,
    markov_w2_format: Ds41DenseWeightFormat,
    conf_proj: Ds41GpuVecF32,
    stages: Vec<DSparkStageGpu>,
    slots: Vec<DSparkSlotRing>,
}

impl Ds41DSparkDrafter {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        rt: &Arc<CudaRuntime>,
        dspark_gguf_path: &Path,
        dspark_exl3_path: &Path,
        trunk_meta: &DeepSeek41GgufMeta,
        max_slots: usize,
        dense_requant_q6k: bool,
        direct_pool: &DirectReadPool,
    ) -> Result<Self, ModelError> {
        let gguf = GgufFile::open(dspark_gguf_path)?;
        let meta = DSparkGgufMeta::from_gguf_for_target(&gguf, trunk_meta, None)?;
        meta.validate_against_target(trunk_meta)?;
        let exl3 = DSparkExl3File::open(dspark_exl3_path)?;

        if exl3.header.n_blocks != DS41_DSPARK_STAGES
            || exl3.header.n_experts != meta.expert_count
            || exl3.header.n_embd != meta.hidden_size
            || exl3.header.n_ff != meta.moe_intermediate_size
        {
            return Err(ModelError::ShapeMismatch(format!(
                "DSpark EXL3 header ({}B, {}E, {}D, {}FF) != GGUF ({}B, {}E, {}D, {}FF)",
                exl3.header.n_blocks,
                exl3.header.n_experts,
                exl3.header.n_embd,
                exl3.header.n_ff,
                DS41_DSPARK_STAGES,
                meta.expert_count,
                meta.hidden_size,
                meta.moe_intermediate_size
            )));
        }

        let target_layers = resolve_dspark_target_layers(trunk_meta, &meta);
        let mask_token_id = meta.mask_token_id.unwrap_or(DSPARK_DEFAULT_NOISE_TOKEN_ID);
        let d = meta.hidden_size;
        let hc = meta.hc_count;
        let mix = (2 + hc) * hc;
        let nh = meta.num_attention_heads;
        let dh = meta.head_dim;
        let rq = meta.q_lora_rank;
        let og = meta.o_groups;
        let ol = meta.o_lora_rank;
        let ogd = (nh * dh) / og;
        let ff = meta.moe_intermediate_size;
        let ne = meta.expert_count;
        let vocab = meta.vocab_size;

        let mut planner = DSparkStashPlanner::new();
        let (main_proj, _) = planner.plan_mat(
            &gguf,
            &meta,
            "mtp.0.main_proj.weight",
            3 * d,
            d,
            dense_requant_q6k,
            false,
        )?;
        let main_norm = planner.plan_vec(&gguf, &meta, "mtp.0.main_norm.weight", d)?;
        let out_norm = planner.plan_vec(&gguf, &meta, "mtp.2.norm.weight", d)?;
        let (markov_w1, markov_w1_format) = planner.plan_mat(
            &gguf,
            &meta,
            "mtp.2.markov_head.embed.weight",
            DSPARK_MARKOV_DIM,
            vocab,
            false,
            true,
        )?;
        let (markov_w2, markov_w2_format) = planner.plan_mat(
            &gguf,
            &meta,
            "mtp.2.markov_head.head.weight",
            DSPARK_MARKOV_DIM,
            vocab,
            false,
            true,
        )?;
        let conf_proj = planner.plan_vec(
            &gguf,
            &meta,
            "mtp.2.confidence_head.proj.weight",
            d + DSPARK_MARKOV_DIM,
        )?;

        let data_len = usize::try_from(exl3.header.data_bytes)
            .map_err(|_| ModelError::InvalidConfig("DSpark EXL3 data_bytes overflow".into()))?;
        let mut exl3_data =
            HostMmapBuffer::alloc(data_len.max(DIRECT_IO_ALIGN), 0).map_err(CudaError::from)?;
        if data_len >= (8 << 20) {
            exl3_data.prefault_write_parallel(4);
        }
        if data_len > 0 {
            let got = direct_pool
                .read_spans_parallel(
                    &mut [(
                        dspark_exl3_path,
                        exl3.header.data_off,
                        &mut exl3_data.as_mut_slice()[..data_len],
                    )],
                    16,
                )
                .map_err(CudaError::from)?;
            if got != data_len {
                return Err(ModelError::InvalidConfig(format!(
                    "short DSpark EXL3 bulk read: got {got} expected {data_len}"
                )));
            }
        }
        let exl3_raw_slice = &exl3_data.as_slice()[..data_len];

        let mut stages = Vec::with_capacity(DS41_DSPARK_STAGES);
        for b in 0..DS41_DSPARK_STAGES {
            let pfx = format!("mtp.{b}");
            let (hc_attn_fn, _) = planner.plan_mat(
                &gguf,
                &meta,
                &format!("{pfx}.hc_attn_fn"),
                hc * d,
                mix,
                false,
                false,
            )?;
            let hc_attn_base =
                planner.plan_vec(&gguf, &meta, &format!("{pfx}.hc_attn_base"), mix)?;
            let hc_attn_scale =
                planner.plan_vec(&gguf, &meta, &format!("{pfx}.hc_attn_scale"), 3)?;
            let (hc_ffn_fn, _) = planner.plan_mat(
                &gguf,
                &meta,
                &format!("{pfx}.hc_ffn_fn"),
                hc * d,
                mix,
                false,
                false,
            )?;
            let hc_ffn_base = planner.plan_vec(&gguf, &meta, &format!("{pfx}.hc_ffn_base"), mix)?;
            let hc_ffn_scale = planner.plan_vec(&gguf, &meta, &format!("{pfx}.hc_ffn_scale"), 3)?;

            let attn_norm =
                planner.plan_vec(&gguf, &meta, &format!("{pfx}.attn_norm.weight"), d)?;
            let ffn_norm = planner.plan_vec(&gguf, &meta, &format!("{pfx}.ffn_norm.weight"), d)?;
            let (wq_a, _) = planner.plan_mat(
                &gguf,
                &meta,
                &format!("{pfx}.attn.wq_a.weight"),
                d,
                rq,
                dense_requant_q6k,
                false,
            )?;
            let q_norm =
                planner.plan_vec(&gguf, &meta, &format!("{pfx}.attn.q_norm.weight"), rq)?;
            let (wq_b, _) = planner.plan_mat(
                &gguf,
                &meta,
                &format!("{pfx}.attn.wq_b.weight"),
                rq,
                nh * dh,
                dense_requant_q6k,
                false,
            )?;
            let (wkv, _) = planner.plan_mat(
                &gguf,
                &meta,
                &format!("{pfx}.attn.wkv.weight"),
                d,
                dh,
                dense_requant_q6k,
                false,
            )?;
            let kv_norm =
                planner.plan_vec(&gguf, &meta, &format!("{pfx}.attn.kv_norm.weight"), dh)?;
            let attn_sink = planner.plan_vec(&gguf, &meta, &format!("{pfx}.attn.attn_sink"), nh)?;
            let (wo_a, wo_a_format) = planner.plan_mat(
                &gguf,
                &meta,
                &format!("{pfx}.attn.wo_a.weight"),
                ogd,
                og * ol,
                dense_requant_q6k,
                true,
            )?;
            let (wo_b, _) = planner.plan_mat(
                &gguf,
                &meta,
                &format!("{pfx}.attn.wo_b.weight"),
                og * ol,
                d,
                dense_requant_q6k,
                false,
            )?;

            let gate_weight = if meta
                .binding_for_canonical(&format!("{pfx}.ffn.gate.weight"))
                .is_some()
            {
                planner
                    .plan_mat(
                        &gguf,
                        &meta,
                        &format!("{pfx}.ffn.gate.weight"),
                        d,
                        ne,
                        false,
                        false,
                    )?
                    .0
            } else {
                let gw_f16 = exl3
                    .gate_weight_f16(b)
                    .ok_or_else(|| ModelError::MissingTensor(format!("{pfx}.ffn.gate.weight")))?;
                if gw_f16.len() != ne * d {
                    return Err(ModelError::ShapeMismatch(
                        "DSpark EXL3 gate_weight_f16 length mismatch".into(),
                    ));
                }
                let mut raw = vec![0u8; gw_f16.len() * 2];
                for (i, &w16) in gw_f16.iter().enumerate() {
                    raw[i * 2..(i + 1) * 2].copy_from_slice(&w16.to_le_bytes());
                }
                let off = planner.push_bytes(&raw);
                Ds41GpuMatrix {
                    ptr: off as u64,
                    offset: off,
                    byte_len: raw.len(),
                    dtype: Ds41MatrixDType::F16,
                    in_dim: d,
                    out_dim: ne,
                }
            };

            let gate_bias = if meta
                .binding_for_canonical(&format!("{pfx}.ffn.gate.bias"))
                .is_some()
            {
                planner.plan_vec(&gguf, &meta, &format!("{pfx}.ffn.gate.bias"), ne)?
            } else {
                let gb = exl3
                    .gate_bias_f32(b)
                    .ok_or_else(|| ModelError::MissingTensor(format!("{pfx}.ffn.gate.bias")))?;
                if gb.len() != ne {
                    return Err(ModelError::ShapeMismatch(
                        "DSpark EXL3 gate_bias_f32 length mismatch".into(),
                    ));
                }
                planner.push_f32(gb)
            };

            let (shexp_w1, _) = planner.plan_mat(
                &gguf,
                &meta,
                &format!("{pfx}.ffn.shared_experts.w1.weight"),
                d,
                ff,
                dense_requant_q6k,
                false,
            )?;
            let (shexp_w2, _) = planner.plan_mat(
                &gguf,
                &meta,
                &format!("{pfx}.ffn.shared_experts.w2.weight"),
                ff,
                d,
                dense_requant_q6k,
                false,
            )?;
            let (shexp_w3, _) = planner.plan_mat(
                &gguf,
                &meta,
                &format!("{pfx}.ffn.shared_experts.w3.weight"),
                d,
                ff,
                dense_requant_q6k,
                false,
            )?;

            let mut k2_to_bkt: HashMap<[u16; 3], u8> = HashMap::new();
            let mut rate_descs: Vec<Ds41Exl3RateDesc> = Vec::new();
            let mut rate_buckets = Vec::with_capacity(ne);
            let mut expert_blob_offs = Vec::with_capacity(ne);

            for e in 0..ne {
                let hdrs = exl3.entry_record_headers(b, e).ok_or_else(|| {
                    ModelError::InvalidConfig(format!(
                        "missing DSpark EXL3 record headers ({b}, {e})"
                    ))
                })?;
                let k2 = [hdrs[0].k2, hdrs[1].k2, hdrs[2].k2];
                let entry = *exl3.entry(b, e).ok_or_else(|| {
                    ModelError::InvalidConfig(format!("missing DSpark EXL3 entry ({b}, {e})"))
                })?;
                let rel_start = usize::try_from(entry.rel_off).map_err(|_| {
                    ModelError::InvalidConfig("DSpark EXL3 rel_off overflow".into())
                })?;
                let rel_end = rel_start + entry.bytes as usize;
                let (layout, aligned_blob) =
                    exl3.unpack_entry_aligned_blob(b, e, &exl3_raw_slice[rel_start..rel_end])?;
                let bkt = if let Some(&existing) = k2_to_bkt.get(&k2) {
                    existing
                } else {
                    let idx = u8::try_from(rate_descs.len()).map_err(|_| {
                        ModelError::InvalidConfig("DSpark EXL3 rate class overflow".into())
                    })?;
                    let check_layout = exl3_expert_layout(k2[0], k2[1], k2[2], d, ff)?;
                    if check_layout != layout {
                        return Err(ModelError::ShapeMismatch(
                            "DSpark EXL3 layout mismatch".into(),
                        ));
                    }
                    rate_descs.push(rate_desc_from_layout(&layout, k2));
                    k2_to_bkt.insert(k2, idx);
                    idx
                };
                rate_buckets.push(bkt);
                let off = planner.push_bytes(&aligned_blob);
                expert_blob_offs.push(off);
            }

            let rd_bytes = serialize_rate_descs_le(&rate_descs);
            let rate_descs_off = planner.push_bytes(&rd_bytes);
            let rate_buckets_off = planner.push_bytes(&rate_buckets);
            let expert_ptrs_off = planner.push_bytes(&vec![0u8; ne * 8]);

            stages.push(DSparkStageGpu {
                hc_attn_fn,
                hc_attn_base,
                hc_attn_scale,
                hc_ffn_fn,
                hc_ffn_base,
                hc_ffn_scale,
                attn_norm,
                ffn_norm,
                wq_a,
                q_norm,
                wq_b,
                wkv,
                kv_norm,
                attn_sink,
                wo_a,
                wo_a_format,
                wo_b,
                gate_weight,
                gate_bias,
                shexp_w1,
                shexp_w2,
                shexp_w3,
                rate_descs_off,
                num_rate_descs: rate_descs.len(),
                rate_buckets_off,
                expert_blob_offs,
                expert_ptrs_off,
            });
        }
        drop(exl3_data);
        planner.execute_dense_reads(direct_pool)?;

        let raw_cap = DS41_DSPARK_SWA_WIN + DS41_SWA_SLACK;
        let mut slots = Vec::with_capacity(max_slots.max(1));
        for _ in 0..max_slots.max(1) {
            slots.push(Self::alloc_slot_ring(rt, dh, d, raw_cap)?);
        }

        let draft_stage_layout = DraftStageLayout::compute(DSPARK_DRAFT_BLOCK_SIZE, hc, d);
        let draft_stage_host =
            PinnedHostMmap::alloc_and_register(rt, draft_stage_layout.total_bytes, 0)?;
        let cap_stream = OwnedCuStream::new_non_blocking(rt)?;

        let mut drafter = Self {
            meta,
            target_layers,
            mask_token_id,
            exl3_swiglu_limit: exl3.header.swiglu_limit,
            conf_threshold: DSPARK_DEFAULT_CONF_THRESHOLD,
            cum_threshold: DSPARK_DEFAULT_CUM_THRESHOLD,
            raw_cap,
            host_stash: planner.host_stash,
            weights_gpu: None,
            scratch_gpu: None,
            draft_stage_layout,
            draft_stage_host,
            cap_stream,
            draft_graphs: ModelGraphCache::with_capacity(8),
            main_proj,
            main_norm,
            out_norm,
            markov_w1,
            markov_w1_format,
            markov_w2,
            markov_w2_format,
            conf_proj,
            stages,
            slots,
        };
        drafter.reload_to_gpu(rt)?;
        Ok(drafter)
    }

    pub fn pinned_host_bytes(&self) -> usize {
        self.draft_stage_host.len()
    }

    fn alloc_slot_ring(
        rt: &Arc<CudaRuntime>,
        dh: usize,
        d: usize,
        raw_cap: usize,
    ) -> Result<DSparkSlotRing, ModelError> {
        let mut cur = 0usize;
        let mut ring_offs = [0usize; DS41_DSPARK_STAGES];
        let mut pos_offs = [0usize; DS41_DSPARK_STAGES];
        for b in 0..DS41_DSPARK_STAGES {
            let r_o = align_up(cur, TENSOR_ALIGN);
            let p_o = align_up(r_o + raw_cap * dh * 2, TENSOR_ALIGN);
            cur = align_up(p_o + raw_cap * 4, TENSOR_ALIGN);
            ring_offs[b] = r_o;
            pos_offs[b] = p_o;
        }
        let swa_buf = GpuBuffer::alloc(rt, cur.max(256))?;
        let mut init = vec![0u8; cur.max(256)];
        for &p_o in &pos_offs {
            for i in 0..raw_cap {
                init[p_o + i * 4..p_o + (i + 1) * 4].copy_from_slice(&(-1i32).to_le_bytes());
            }
        }
        swa_buf.copy_from_slice_sync(0, &init)?;
        let lh_bytes = (3 * d * 4).max(256);
        let last_target_hidden_gpu = GpuBuffer::alloc(rt, lh_bytes)?;
        last_target_hidden_gpu.copy_from_slice_sync(0, &vec![0u8; lh_bytes])?;
        Ok(DSparkSlotRing {
            swa_buf,
            ring_offs,
            pos_offs,
            pos_shadow: [
                vec![-1i32; raw_cap],
                vec![-1i32; raw_cap],
                vec![-1i32; raw_cap],
            ],
            last_target_hidden_gpu,
        })
    }

    pub fn set_cuda_graphs_enabled(&mut self, enabled: bool) {
        self.draft_graphs.set_enabled(enabled);
    }

    pub fn cuda_graphs_enabled(&self) -> bool {
        self.draft_graphs.is_enabled()
    }

    pub fn invalidate_graphs(&mut self) {
        self.draft_graphs.invalidate_all();
    }

    pub fn cuda_graph_stats(&self) -> (u64, u64, u64) {
        (
            self.draft_graphs.hits(),
            self.draft_graphs.misses(),
            self.draft_graphs.invalidations(),
        )
    }

    fn compute_scratch_bytes(&self, max_feed_tokens: usize) -> usize {
        DSparkScratchCarve::compute(0, max_feed_tokens, &self.meta, self.draft_stage_layout)
            .total_bytes
    }

    pub fn is_resident(&self) -> bool {
        self.weights_gpu.is_some() && self.scratch_gpu.is_some()
    }

    pub fn resident_vram_bytes(&self) -> usize {
        self.weights_gpu.as_ref().map_or(0, GpuBuffer::len)
            + self.scratch_gpu.as_ref().map_or(0, GpuBuffer::len)
    }

    pub fn slot_rings_vram_bytes(&self) -> usize {
        self.slots
            .iter()
            .map(|s| s.swa_buf.len() + s.last_target_hidden_gpu.len())
            .sum()
    }

    pub fn evict_to_host(&mut self, rt: &CudaRuntime) -> Result<usize, ModelError> {
        if !self.is_resident() {
            return Ok(0);
        }
        self.draft_graphs.invalidate_all();
        rt.blocking_sync_compute()?;
        let freed = self.resident_vram_bytes();
        self.weights_gpu = None;
        self.scratch_gpu = None;
        Ok(freed)
    }

    pub fn reload_to_gpu(&mut self, rt: &Arc<CudaRuntime>) -> Result<usize, ModelError> {
        if self.is_resident() {
            return Ok(0);
        }
        self.draft_graphs.invalidate_all();
        let w_buf = GpuBuffer::alloc(rt, self.host_stash.len().max(256))?;
        let base = w_buf.dev_ptr();

        for st in &mut self.stages {
            for (e, &off) in st.expert_blob_offs.iter().enumerate() {
                let ptr = base + off as u64;
                let dst_off = st.expert_ptrs_off + e * 8;
                self.host_stash[dst_off..dst_off + 8].copy_from_slice(&ptr.to_le_bytes());
            }
        }
        w_buf.copy_from_slice_sync(0, &self.host_stash)?;

        self.main_proj.ptr = base + self.main_proj.offset as u64;
        self.main_norm.ptr = base + self.main_norm.offset as u64;
        self.out_norm.ptr = base + self.out_norm.offset as u64;
        self.markov_w1.ptr = base + self.markov_w1.offset as u64;
        self.markov_w2.ptr = base + self.markov_w2.offset as u64;
        self.conf_proj.ptr = base + self.conf_proj.offset as u64;
        for st in &mut self.stages {
            st.hc_attn_fn.ptr = base + st.hc_attn_fn.offset as u64;
            st.hc_attn_base.ptr = base + st.hc_attn_base.offset as u64;
            st.hc_attn_scale.ptr = base + st.hc_attn_scale.offset as u64;
            st.hc_ffn_fn.ptr = base + st.hc_ffn_fn.offset as u64;
            st.hc_ffn_base.ptr = base + st.hc_ffn_base.offset as u64;
            st.hc_ffn_scale.ptr = base + st.hc_ffn_scale.offset as u64;
            st.attn_norm.ptr = base + st.attn_norm.offset as u64;
            st.ffn_norm.ptr = base + st.ffn_norm.offset as u64;
            st.wq_a.ptr = base + st.wq_a.offset as u64;
            st.q_norm.ptr = base + st.q_norm.offset as u64;
            st.wq_b.ptr = base + st.wq_b.offset as u64;
            st.wkv.ptr = base + st.wkv.offset as u64;
            st.kv_norm.ptr = base + st.kv_norm.offset as u64;
            st.attn_sink.ptr = base + st.attn_sink.offset as u64;
            st.wo_a.ptr = base + st.wo_a.offset as u64;
            st.wo_b.ptr = base + st.wo_b.offset as u64;
            st.gate_weight.ptr = base + st.gate_weight.offset as u64;
            st.gate_bias.ptr = base + st.gate_bias.offset as u64;
            st.shexp_w1.ptr = base + st.shexp_w1.offset as u64;
            st.shexp_w2.ptr = base + st.shexp_w2.offset as u64;
            st.shexp_w3.ptr = base + st.shexp_w3.offset as u64;
        }

        let scr_bytes = self.compute_scratch_bytes(512);
        let s_buf = GpuBuffer::alloc(rt, scr_bytes)?;
        let sc_init =
            DSparkScratchCarve::compute(s_buf.dev_ptr(), 512, &self.meta, self.draft_stage_layout);
        rt.memset_async(
            sc_init.dtoh_dev_base,
            0,
            self.draft_stage_layout.dtoh_with_ts_bytes + 32,
            rt.compute_stream,
        )?;
        rt.blocking_sync_compute()?;
        let added = w_buf.len() + s_buf.len();
        self.weights_gpu = Some(w_buf);
        self.scratch_gpu = Some(s_buf);
        Ok(added)
    }

    pub fn demote_slot_rings(&mut self, rt: &Arc<CudaRuntime>) {
        self.draft_graphs.invalidate_all();
        for s in &mut self.slots {
            s.swa_buf = GpuBuffer::empty(rt);
            s.last_target_hidden_gpu = GpuBuffer::empty(rt);
        }
    }

    pub fn promote_slot_rings(&mut self, rt: &Arc<CudaRuntime>) -> Result<(), ModelError> {
        self.draft_graphs.invalidate_all();
        let dh = self.meta.head_dim;
        let d = self.meta.hidden_size;
        let n_slots = self.slots.len();
        let mut new_slots = Vec::with_capacity(n_slots);
        for _ in 0..n_slots {
            new_slots.push(Self::alloc_slot_ring(rt, dh, d, self.raw_cap)?);
        }
        self.slots = new_slots;
        Ok(())
    }

    pub fn reset_slot(&mut self, seq_slot: usize) -> Result<(), ModelError> {
        self.draft_graphs.invalidate_all();
        if seq_slot >= self.slots.len() {
            return Ok(());
        }
        let d = self.meta.hidden_size;
        let sl = &mut self.slots[seq_slot];
        if !sl.swa_buf.is_empty() {
            let mut init = vec![0u8; sl.swa_buf.len()];
            for &p_o in &sl.pos_offs {
                for i in 0..self.raw_cap {
                    init[p_o + i * 4..p_o + (i + 1) * 4].copy_from_slice(&(-1i32).to_le_bytes());
                }
            }
            sl.swa_buf.copy_from_slice_sync(0, &init)?;
        }
        for rp in &mut sl.pos_shadow {
            rp.fill(-1);
        }
        if !sl.last_target_hidden_gpu.is_empty() {
            sl.last_target_hidden_gpu
                .copy_from_slice_sync(0, &vec![0u8; 3 * d * 4])?;
        }
        Ok(())
    }

    pub fn rewind_slot(
        &mut self,
        rt: &CudaRuntime,
        seq_slot: usize,
        target_len: usize,
        ckpt_blob: Option<&[u8]>,
    ) -> Result<(), ModelError> {
        if seq_slot >= self.slots.len() {
            return Ok(());
        }
        if let Some(blob) = ckpt_blob {
            return self.import_slot_running_bytes(seq_slot, blob);
        }
        if target_len == 0 {
            return self.reset_slot(seq_slot);
        }
        rt.blocking_sync_compute()?;
        let sl = &mut self.slots[seq_slot];
        for b in 0..DS41_DSPARK_STAGES {
            for pos_slot in sl.pos_shadow[b].iter_mut().take(self.raw_cap) {
                let p = *pos_slot;
                if p >= target_len as i32 {
                    let prev = p - self.raw_cap as i32;
                    *pos_slot = if prev >= 0 { prev } else { -1 };
                }
            }
            if !sl.swa_buf.is_empty() {
                let mut raw = vec![0u8; self.raw_cap * 4];
                for (i, &pv) in sl.pos_shadow[b].iter().enumerate() {
                    raw[i * 4..(i + 1) * 4].copy_from_slice(&pv.to_le_bytes());
                }
                sl.swa_buf.copy_from_slice_sync(sl.pos_offs[b], &raw)?;
            }
        }
        Ok(())
    }

    pub fn clone_slot(
        &mut self,
        rt: &CudaRuntime,
        src_slot: usize,
        dst_slot: usize,
        prefix_len: usize,
        ckpt_blob: Option<&[u8]>,
    ) -> Result<(), ModelError> {
        if src_slot >= self.slots.len() || dst_slot >= self.slots.len() {
            return Ok(());
        }
        if let Some(blob) = ckpt_blob {
            return self.import_slot_running_bytes(dst_slot, blob);
        }
        if prefix_len == 0 {
            return self.reset_slot(dst_slot);
        }
        if src_slot != dst_slot {
            let len = self.slots[src_slot].swa_buf.len();
            if len > 0 && self.slots[dst_slot].swa_buf.len() == len {
                rt.copy_dtod_async(
                    self.slots[dst_slot].swa_buf.dev_ptr(),
                    self.slots[src_slot].swa_buf.dev_ptr(),
                    len,
                    rt.compute_stream,
                )?;
            }
            let lh_bytes = 3 * self.meta.hidden_size * 4;
            if self.slots[src_slot].last_target_hidden_gpu.len() >= lh_bytes
                && self.slots[dst_slot].last_target_hidden_gpu.len() >= lh_bytes
            {
                rt.copy_dtod_async(
                    self.slots[dst_slot].last_target_hidden_gpu.dev_ptr(),
                    self.slots[src_slot].last_target_hidden_gpu.dev_ptr(),
                    lh_bytes,
                    rt.compute_stream,
                )?;
            }
            rt.blocking_sync_compute()?;
            self.slots[dst_slot].pos_shadow = self.slots[src_slot].pos_shadow.clone();
        }
        self.rewind_slot(rt, dst_slot, prefix_len, None)
    }

    pub fn export_slot_running_bytes(
        &self,
        rt: &CudaRuntime,
        seq_slot: usize,
    ) -> Result<Vec<u8>, ModelError> {
        let dh = self.meta.head_dim;
        let d = self.meta.hidden_size;
        let ring_b = self.raw_cap * dh * 2;
        let pos_b = self.raw_cap * 4;
        let lh_b = 3 * d * 4;
        let expected = DS41_DSPARK_STAGES * (ring_b + pos_b) + lh_b;
        if seq_slot >= self.slots.len() || self.slots[seq_slot].swa_buf.is_empty() {
            return Ok(vec![0u8; expected]);
        }
        rt.blocking_sync_compute()?;
        let sl = &self.slots[seq_slot];
        let mut raw_gpu = vec![0u8; sl.swa_buf.len()];
        sl.swa_buf.copy_to_slice_sync(0, &mut raw_gpu)?;
        let mut out = Vec::with_capacity(expected);
        for b in 0..DS41_DSPARK_STAGES {
            let r_o = sl.ring_offs[b];
            let p_o = sl.pos_offs[b];
            out.extend_from_slice(&raw_gpu[r_o..r_o + ring_b]);
            out.extend_from_slice(&raw_gpu[p_o..p_o + pos_b]);
        }
        let mut lh = vec![0u8; lh_b];
        if sl.last_target_hidden_gpu.len() >= lh_b {
            sl.last_target_hidden_gpu.copy_to_slice_sync(0, &mut lh)?;
        }
        out.extend_from_slice(&lh);
        Ok(out)
    }

    pub fn import_slot_running_bytes(
        &mut self,
        seq_slot: usize,
        blob: &[u8],
    ) -> Result<(), ModelError> {
        if seq_slot >= self.slots.len() {
            return Ok(());
        }
        let dh = self.meta.head_dim;
        let d = self.meta.hidden_size;
        let ring_b = self.raw_cap * dh * 2;
        let pos_b = self.raw_cap * 4;
        let lh_b = 3 * d * 4;
        let expected = DS41_DSPARK_STAGES * (ring_b + pos_b) + lh_b;
        if blob.len() != expected {
            return Err(ModelError::ShapeMismatch(format!(
                "DSpark running state len {} != expected {expected}",
                blob.len()
            )));
        }
        let sl = &mut self.slots[seq_slot];
        let mut raw_gpu = vec![0u8; sl.swa_buf.len()];
        let mut cur = 0usize;
        for b in 0..DS41_DSPARK_STAGES {
            let r_o = sl.ring_offs[b];
            let p_o = sl.pos_offs[b];
            if !raw_gpu.is_empty() {
                raw_gpu[r_o..r_o + ring_b].copy_from_slice(&blob[cur..cur + ring_b]);
            }
            cur += ring_b;
            let p_slice = &blob[cur..cur + pos_b];
            if !raw_gpu.is_empty() {
                raw_gpu[p_o..p_o + pos_b].copy_from_slice(p_slice);
            }
            for (i, &c) in p_slice.as_chunks::<4>().0.iter().enumerate() {
                sl.pos_shadow[b][i] = i32::from_le_bytes(c);
            }
            cur += pos_b;
        }
        if !sl.swa_buf.is_empty() {
            sl.swa_buf.copy_from_slice_sync(0, &raw_gpu)?;
        }
        if sl.last_target_hidden_gpu.len() >= lh_b {
            sl.last_target_hidden_gpu
                .copy_from_slice_sync(0, &blob[cur..cur + lh_b])?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn feed_main_hidden(
        &mut self,
        rt: &Arc<CudaRuntime>,
        ds41: &DeepSeekV4Kernels,
        sm89: &Sm89Kernels,
        gemm: &NvrtcGemmBackend,
        trunk_meta: &DeepSeek41GgufMeta,
        lora: &Ds41GpuLoraSet,
        seq_slot: usize,
        h_targets_ptr: CuDevicePtr,
        pos0: usize,
        num_tokens: usize,
    ) -> Result<(), ModelError> {
        if num_tokens == 0 || seq_slot >= self.slots.len() || !self.is_resident() {
            return Ok(());
        }
        let scr_base = self
            .scratch_gpu
            .as_ref()
            .expect("checked resident")
            .dev_ptr();
        let d = self.meta.hidden_size;
        let dh = self.meta.head_dim;
        let rms_eps = trunk_meta.rms_norm_eps as f32;
        let rope_theta = trunk_meta.yarn.rope_theta as f32;
        let yarn = Ds41YarnConfig::default();

        let take = num_tokens.min(512);
        let skip = num_tokens - take;
        let eff_pos0 = pos0 + skip;
        let src_ptr = h_targets_ptr + (skip * 3 * d * 4) as u64;

        let sc = DSparkScratchCarve::compute(scr_base, 512, &self.meta, self.draft_stage_layout);
        let mx_raw = sc.feed_mx_raw;
        let mx_norm = sc.feed_mx_norm;
        let kv_raw = sc.feed_kv_raw;
        let kv_rot = sc.feed_kv_rot;
        let feed_dscr = (take <= 8).then_some(Ds41DecodeScratchSlice {
            q8_ptr: sc.q8_xn_buf,
            q8_bytes: sc.q8_xn_bytes,
            splitk_ptr: sc.dense_splitk_buf,
            splitk_bytes: sc.dense_splitk_bytes,
        });

        let s = rt.compute_stream;
        launch_dense_linear_with_q8_1(
            s,
            ds41,
            sm89,
            gemm,
            false,
            src_ptr,
            self.main_proj,
            mx_raw,
            take,
            feed_dscr,
            None,
        )?;
        apply_lora_if_present(
            s,
            ds41,
            lora,
            0,
            DenseLoraTarget::MtpEhProj,
            src_ptr,
            mx_raw,
            take,
        )?;
        ds41.launch_rms_norm_f32(
            s,
            Ds41RmsNormParams {
                x: mx_raw,
                weight: Some(self.main_norm.ptr),
                out: mx_norm,
                rows: take as u32,
                hidden_size: d as u32,
                w_dtype: DType::F32,
                eps: rms_eps,
            },
        )?;

        let mut mx_q8_ready = false;
        if let Some(dscr) = feed_dscr
            && self
                .stages
                .iter()
                .any(|st| matches!(st.wkv.dtype, Ds41MatrixDType::Q6K | Ds41MatrixDType::Q8_0))
            && d.is_multiple_of(32)
            && ds41_q8_1_scratch_offsets(take, d).1 <= dscr.q8_bytes
        {
            quantize_decode_x_q8_1(s, ds41, mx_norm, take, d, false, dscr)?;
            mx_q8_ready = true;
        }

        for b in 0..DS41_DSPARK_STAGES {
            let st = &self.stages[b];
            launch_dense_linear_with_q8_1(
                s,
                ds41,
                sm89,
                gemm,
                mx_q8_ready,
                mx_norm,
                st.wkv,
                kv_raw,
                take,
                feed_dscr,
                None,
            )?;
            ds41.launch_rms_norm_f32(
                s,
                Ds41RmsNormParams {
                    x: kv_raw,
                    weight: Some(st.kv_norm.ptr),
                    out: kv_raw,
                    rows: take as u32,
                    hidden_size: dh as u32,
                    w_dtype: DType::F32,
                    eps: rms_eps,
                },
            )?;
            ds41.launch_rope_tail64_normal_f32(
                s,
                Ds41RopeTail64Params {
                    src: kv_raw,
                    dst: kv_rot,
                    positions: None,
                    num_tokens: take as u32,
                    num_heads: 1,
                    head_dim: dh as u32,
                    pos_offset: eff_pos0 as i32,
                    ratio: 0,
                    inverse: false,
                    rope_theta,
                    yarn,
                },
            )?;
            let ring_base = self.slots[seq_slot].swa_buf.dev_ptr();
            ds41.launch_swa_ring_write_bf16(
                s,
                Ds41SwaRingWriteBf16Params {
                    kv_in: kv_rot,
                    positions: None,
                    swa_ring: ring_base + self.slots[seq_slot].ring_offs[b] as u64,
                    swa_ring_pos: Some(ring_base + self.slots[seq_slot].pos_offs[b] as u64),
                    kv_fq_out: None,
                    num_tokens: take as u32,
                    d_head: dh as u32,
                    raw_cap: self.raw_cap as u32,
                    pos_offset: eff_pos0 as i32,
                    apply_fp8_fake_quant: true,
                },
            )?;
            for t in 0..take {
                let p = (eff_pos0 + t) as i32;
                let rslot = p.rem_euclid(self.raw_cap as i32) as usize;
                self.slots[seq_slot].pos_shadow[b][rslot] = p;
            }
        }

        let last_ptr = src_ptr + ((take - 1) * 3 * d * 4) as u64;
        rt.copy_dtod_async(
            self.slots[seq_slot].last_target_hidden_gpu.dev_ptr(),
            last_ptr,
            3 * d * 4,
            s,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn draft_chain(
        &mut self,
        rt: &Arc<CudaRuntime>,
        ds41: &DeepSeekV4Kernels,
        sm89: &Sm89Kernels,
        gemm: &NvrtcGemmBackend,
        trunk_meta: &DeepSeek41GgufMeta,
        token_embd: &HostTokenEmbd,
        token_embd_dtype: Ds41MatrixDType,
        trunk_output_weight: Ds41GpuMatrix,
        seq_slot: usize,
        seq_len: usize,
        last_token: u32,
        max_depth: usize,
        record_timestamps: bool,
    ) -> Result<(Vec<u32>, Vec<f32>, Option<(u64, u64)>), ModelError> {
        let want = max_depth.min(DSPARK_DRAFT_BLOCK_SIZE);
        if want == 0 || seq_len == 0 || seq_slot >= self.slots.len() || !self.is_resident() {
            return Ok((Vec::new(), Vec::new(), None));
        }

        let w_base = self
            .weights_gpu
            .as_ref()
            .expect("checked resident")
            .dev_ptr();
        let scr_base = self
            .scratch_gpu
            .as_ref()
            .expect("checked resident")
            .dev_ptr();
        let d = self.meta.hidden_size;
        let hc = self.meta.hc_count;
        let nh = self.meta.num_attention_heads;
        let dh = self.meta.head_dim;
        let rq = self.meta.q_lora_rank;
        let og = self.meta.o_groups;
        let ol = self.meta.o_lora_rank;
        let ogd = (nh * dh) / og;
        let ff = self.meta.moe_intermediate_size;
        let ne = self.meta.expert_count;
        let nu = self.meta.expert_used_count;
        let vocab = self.meta.vocab_size;
        let bs = DSPARK_DRAFT_BLOCK_SIZE;
        let rms_eps = trunk_meta.rms_norm_eps as f32;
        let hc_eps = trunk_meta.hc_eps as f32;
        let hc_iters = trunk_meta.hc_iters as u32;
        let rope_theta = trunk_meta.yarn.rope_theta as f32;
        let yarn = Ds41YarnConfig::default();
        let attn_scale = 1.0f32 / (dh as f32).sqrt();
        let shexp_limit = trunk_meta.swiglu_limit as f32;

        let ly_st = self.draft_stage_layout;
        let sc = DSparkScratchCarve::compute(scr_base, 512, &self.meta, ly_st);
        let dscr_xn = Ds41DecodeScratchSlice {
            q8_ptr: sc.q8_xn_buf,
            q8_bytes: sc.q8_xn_bytes,
            splitk_ptr: sc.dense_splitk_buf,
            splitk_bytes: sc.dense_splitk_bytes,
        };
        let dscr_aux = Ds41DecodeScratchSlice {
            q8_ptr: sc.q8_aux_buf,
            q8_bytes: sc.q8_aux_bytes,
            splitk_ptr: sc.dense_splitk_buf,
            splitk_bytes: sc.dense_splitk_bytes,
        };

        let mask_id = if (self.mask_token_id as usize) < vocab {
            self.mask_token_id
        } else {
            0
        };
        let mut emb_pair = vec![0.0f32; 2 * d];
        decode_ds41_token_embd_rows(
            token_embd,
            token_embd_dtype,
            d,
            &[last_token, mask_id],
            &mut emb_pair,
        )?;
        let (emb_bonus, emb_mask) = emb_pair.split_at(d);

        let x_bytes = bs * hc * d * 4;
        let pre_bytes = bs * hc * 4;
        {
            let stage_bytes = self.draft_stage_host.as_bytes_mut();
            let x_dst = &mut stage_bytes[ly_st.init_x_off..ly_st.init_x_off + x_bytes];
            for t in 0..bs {
                let src_row = if t == 0 { emb_bonus } else { emb_mask };
                for s_idx in 0..hc {
                    let row_off = (t * hc + s_idx) * d * 4;
                    write_f32_le(src_row, &mut x_dst[row_off..row_off + d * 4]);
                }
            }
            let pre_dst = &mut stage_bytes[ly_st.init_pre_off..ly_st.init_pre_off + pre_bytes];
            pre_dst.fill(0);
            for t in 0..bs {
                let off = (t * hc) * 4;
                pre_dst[off..off + 4].copy_from_slice(&1.0f32.to_le_bytes());
            }
            let pos_dst = &mut stage_bytes[ly_st.q_pos_off..ly_st.q_pos_off + bs * 4];
            for t in 0..bs {
                let p = (seq_len + t) as i32;
                pos_dst[t * 4..(t + 1) * 4].copy_from_slice(&p.to_le_bytes());
            }
            let lt_i32 = last_token as i32;
            stage_bytes[ly_st.last_tok_off..ly_st.last_tok_off + 4]
                .copy_from_slice(&lt_i32.to_le_bytes());
        }

        let sl_ring_base = self.slots[seq_slot].swa_buf.dev_ptr();
        let sl_ring_offs = self.slots[seq_slot].ring_offs;
        let sl_pos_offs = self.slots[seq_slot].pos_offs;
        let raw_cap = self.raw_cap;
        let exl3_swiglu_limit = self.exl3_swiglu_limit;
        let out_norm = self.out_norm;
        let markov_w1 = self.markov_w1;
        let markov_w1_format = self.markov_w1_format;
        let markov_w2 = self.markov_w2;
        let markov_w2_format = self.markov_w2_format;
        let conf_proj = self.conf_proj;
        let trunk_out_dtype_code = match trunk_output_weight.dtype {
            Ds41MatrixDType::F32 => 0u8,
            Ds41MatrixDType::Bf16 => 1u8,
            Ds41MatrixDType::F16 => 2u8,
            Ds41MatrixDType::Q8_0 => 3u8,
            Ds41MatrixDType::Q6K => 4u8,
            Ds41MatrixDType::Q5K => 5u8,
        };

        let record_draft_body = |s: caldera_cuda::CuStream,
                                 stages: &[DSparkStageGpu],
                                 stage_host: &mut PinnedHostMmap|
         -> Result<(), ModelError> {
            rt.copy_htod_pinned_async(sc.htod_dev_base, stage_host, 0, ly_st.htod_bytes, s)?;

            if record_timestamps {
                ds41.launch_record_globaltimer_u64(s, sc.draft_stamps_buf, 0)?;
            }
            for b in 0..DS41_DSPARK_STAGES {
                let st = &stages[b];
                ds41.launch_hc_pre_f32(
                    s,
                    Ds41HcPreParams {
                        x_state: sc.x_state,
                        hc_pre: sc.pre_state,
                        x_collapsed_out: sc.xin_buf,
                        num_tokens: bs as u32,
                        hidden_size: d as u32,
                        hc_count: hc as u32,
                    },
                )?;
                ds41.launch_rms_norm_f32(
                    s,
                    Ds41RmsNormParams {
                        x: sc.x_state,
                        weight: None,
                        out: sc.hc_flat_norm,
                        rows: bs as u32,
                        hidden_size: (hc * d) as u32,
                        w_dtype: DType::F32,
                        eps: rms_eps,
                    },
                )?;
                launch_dense_linear_with_q8_1(
                    s,
                    ds41,
                    sm89,
                    gemm,
                    false,
                    sc.hc_flat_norm,
                    st.hc_attn_fn,
                    sc.hc_mixes,
                    bs,
                    Some(dscr_aux),
                    None,
                )?;
                ds41.launch_hc_mix_sinkhorn_f32(
                    s,
                    Ds41HcMixSinkhornParams {
                        mixes: sc.hc_mixes,
                        hc_scale: st.hc_attn_scale.ptr,
                        hc_base: st.hc_attn_base.ptr,
                        x_state: None,
                        pre_override: None,
                        sublayer_out: None,
                        hc_pre_out: Some(sc.hc_pre_buf),
                        hc_post_out: Some(sc.hc_post_buf),
                        hc_comb_out: Some(sc.hc_comb_buf),
                        x_collapsed_out: None,
                        x_state_out: None,
                        num_tokens: bs as u32,
                        hidden_size: d as u32,
                        hc_iters,
                        hc_eps,
                    },
                )?;

                ds41.launch_rms_norm_f32(
                    s,
                    Ds41RmsNormParams {
                        x: sc.xin_buf,
                        weight: Some(st.attn_norm.ptr),
                        out: sc.xn_buf,
                        rows: bs as u32,
                        hidden_size: d as u32,
                        w_dtype: DType::F32,
                        eps: rms_eps,
                    },
                )?;

                let mut xn_q8_ready = false;
                if (matches!(st.wq_a.dtype, Ds41MatrixDType::Q6K | Ds41MatrixDType::Q8_0)
                    || matches!(st.wkv.dtype, Ds41MatrixDType::Q6K | Ds41MatrixDType::Q8_0))
                    && d.is_multiple_of(32)
                    && ds41_q8_1_scratch_offsets(bs, d).1 <= dscr_xn.q8_bytes
                {
                    quantize_decode_x_q8_1(s, ds41, sc.xn_buf, bs, d, false, dscr_xn)?;
                    xn_q8_ready = true;
                }

                launch_dense_linear_with_q8_1(
                    s,
                    ds41,
                    sm89,
                    gemm,
                    xn_q8_ready,
                    sc.xn_buf,
                    st.wq_a,
                    sc.qa_buf,
                    bs,
                    Some(dscr_xn),
                    None,
                )?;
                ds41.launch_rms_norm_f32(
                    s,
                    Ds41RmsNormParams {
                        x: sc.qa_buf,
                        weight: Some(st.q_norm.ptr),
                        out: sc.qa_buf,
                        rows: bs as u32,
                        hidden_size: rq as u32,
                        w_dtype: DType::F32,
                        eps: rms_eps,
                    },
                )?;
                launch_dense_linear_with_q8_1(
                    s,
                    ds41,
                    sm89,
                    gemm,
                    false,
                    sc.qa_buf,
                    st.wq_b,
                    sc.q_buf,
                    bs,
                    Some(dscr_aux),
                    None,
                )?;
                ds41.launch_rope_tail64_normal_f32(
                    s,
                    Ds41RopeTail64Params {
                        src: sc.q_buf,
                        dst: sc.q_buf,
                        positions: Some(sc.q_pos_buf),
                        num_tokens: bs as u32,
                        num_heads: nh as u32,
                        head_dim: dh as u32,
                        pos_offset: 0,
                        ratio: 0,
                        inverse: false,
                        rope_theta,
                        yarn,
                    },
                )?;

                launch_dense_linear_with_q8_1(
                    s,
                    ds41,
                    sm89,
                    gemm,
                    xn_q8_ready,
                    sc.xn_buf,
                    st.wkv,
                    sc.kvb_buf,
                    bs,
                    Some(dscr_xn),
                    None,
                )?;
                ds41.launch_rms_norm_f32(
                    s,
                    Ds41RmsNormParams {
                        x: sc.kvb_buf,
                        weight: Some(st.kv_norm.ptr),
                        out: sc.kvb_buf,
                        rows: bs as u32,
                        hidden_size: dh as u32,
                        w_dtype: DType::F32,
                        eps: rms_eps,
                    },
                )?;
                ds41.launch_rope_tail64_normal_f32(
                    s,
                    Ds41RopeTail64Params {
                        src: sc.kvb_buf,
                        dst: sc.kvb_buf,
                        positions: Some(sc.q_pos_buf),
                        num_tokens: bs as u32,
                        num_heads: 1,
                        head_dim: dh as u32,
                        pos_offset: 0,
                        ratio: 0,
                        inverse: false,
                        rope_theta,
                        yarn,
                    },
                )?;
                ds41.launch_fake_quant_fp8_pow2_32_f32(
                    s,
                    Ds41FakeQuantFp8Pow2Params {
                        src: sc.kvb_buf,
                        dst: sc.kvb_buf,
                        n: (bs * dh) as u32,
                    },
                )?;

                let dspark_splits = if DS41_DSPARK_SWA_WIN >= 64 {
                    2u32
                } else {
                    1u32
                };
                ds41.launch_csa_flash_attn_d512_mixed(
                    s,
                    Ds41CsaFlashAttnD512MixedParams {
                        q: sc.q_buf,
                        q_positions: Some(sc.q_pos_buf),
                        swa_ring_bf16: Some(sl_ring_base + sl_ring_offs[b] as u64),
                        swa_ring_pos: Some(sl_ring_base + sl_pos_offs[b] as u64),
                        cur_kv_f32: Some(sc.kvb_buf),
                        comp_kv_nvfp4: None,
                        block_table: None,
                        comp_indices: None,
                        comp_mask: None,
                        comp_nvis: None,
                        attn_sinks: Some(st.attn_sink.ptr),
                        splitk_scratch: (dspark_splits > 1).then_some(sc.csa_splitk_buf),
                        splitk_scratch_bytes: if dspark_splits > 1 {
                            sc.csa_splitk_bytes
                        } else {
                            0
                        },
                        out: sc.attn_o_buf,
                        q_len: bs as u32,
                        n_head: nh as u32,
                        raw_cap: raw_cap as u32,
                        swa_window: DS41_DSPARK_SWA_WIN as u32,
                        page_size: 0,
                        comp_cap: 0,
                        comp_topk: 0,
                        num_splits: dspark_splits,
                        pos_offset: 0,
                        cur_kv_pos0: DS41_CUR_KV_POS0_FROM_QPOS,
                        scale: attn_scale,
                        apply_inv_rope: true,
                        bidir_block: true,
                        ratio: 0,
                        rope_theta,
                        yarn,
                    },
                )?;

                launch_grouped_wo_a_decode(
                    s,
                    ds41,
                    sc.attn_o_buf,
                    st.wo_a.ptr,
                    st.wo_a_format,
                    sc.oa_buf,
                    bs,
                    og,
                    ogd,
                    ol,
                    trunk_meta.attn_o_fp8,
                    Some(dscr_aux),
                )?;
                launch_dense_linear_with_q8_1(
                    s,
                    ds41,
                    sm89,
                    gemm,
                    false,
                    sc.oa_buf,
                    st.wo_b,
                    sc.attn_out_buf,
                    bs,
                    Some(dscr_aux),
                    None,
                )?;

                ds41.launch_hc_post_f32(
                    s,
                    Ds41HcPostParams {
                        delta: sc.attn_out_buf,
                        x_state: sc.x_state,
                        hc_post: sc.hc_post_buf,
                        hc_comb: sc.hc_comb_buf,
                        x_out: sc.h_state,
                        num_tokens: bs as u32,
                        hidden_size: d as u32,
                        hc_count: hc as u32,
                    },
                )?;
                ds41.launch_hc_pre_f32(
                    s,
                    Ds41HcPreParams {
                        x_state: sc.h_state,
                        hc_pre: sc.hc_pre_buf,
                        x_collapsed_out: sc.xin_buf,
                        num_tokens: bs as u32,
                        hidden_size: d as u32,
                        hc_count: hc as u32,
                    },
                )?;

                ds41.launch_rms_norm_f32(
                    s,
                    Ds41RmsNormParams {
                        x: sc.h_state,
                        weight: None,
                        out: sc.hc_flat_norm,
                        rows: bs as u32,
                        hidden_size: (hc * d) as u32,
                        w_dtype: DType::F32,
                        eps: rms_eps,
                    },
                )?;
                launch_dense_linear_with_q8_1(
                    s,
                    ds41,
                    sm89,
                    gemm,
                    false,
                    sc.hc_flat_norm,
                    st.hc_ffn_fn,
                    sc.hc_mixes,
                    bs,
                    Some(dscr_aux),
                    None,
                )?;
                ds41.launch_hc_mix_sinkhorn_f32(
                    s,
                    Ds41HcMixSinkhornParams {
                        mixes: sc.hc_mixes,
                        hc_scale: st.hc_ffn_scale.ptr,
                        hc_base: st.hc_ffn_base.ptr,
                        x_state: None,
                        pre_override: None,
                        sublayer_out: None,
                        hc_pre_out: Some(sc.pre_state),
                        hc_post_out: Some(sc.hc_post_buf),
                        hc_comb_out: Some(sc.hc_comb_buf),
                        x_collapsed_out: None,
                        x_state_out: None,
                        num_tokens: bs as u32,
                        hidden_size: d as u32,
                        hc_iters,
                        hc_eps,
                    },
                )?;

                ds41.launch_rms_norm_f32(
                    s,
                    Ds41RmsNormParams {
                        x: sc.xin_buf,
                        weight: Some(st.ffn_norm.ptr),
                        out: sc.xn_buf,
                        rows: bs as u32,
                        hidden_size: d as u32,
                        w_dtype: DType::F32,
                        eps: rms_eps,
                    },
                )?;

                let mut ffn_q8_ready = false;
                if (matches!(
                    st.gate_weight.dtype,
                    Ds41MatrixDType::Q6K | Ds41MatrixDType::Q8_0
                ) || matches!(
                    st.shexp_w1.dtype,
                    Ds41MatrixDType::Q6K | Ds41MatrixDType::Q8_0
                ) || matches!(
                    st.shexp_w3.dtype,
                    Ds41MatrixDType::Q6K | Ds41MatrixDType::Q8_0
                )) && d.is_multiple_of(32)
                    && ds41_q8_1_scratch_offsets(bs, d).1 <= dscr_xn.q8_bytes
                {
                    quantize_decode_x_q8_1(s, ds41, sc.xn_buf, bs, d, false, dscr_xn)?;
                    ffn_q8_ready = true;
                }

                launch_dense_linear_with_q8_1(
                    s,
                    ds41,
                    sm89,
                    gemm,
                    ffn_q8_ready,
                    sc.xn_buf,
                    st.gate_weight,
                    sc.rl_buf,
                    bs,
                    Some(dscr_xn),
                    None,
                )?;
                ds41.launch_router_sqrt_softplus_topk_f32(
                    s,
                    Ds41RouterTopkParams {
                        logits: sc.rl_buf,
                        bias: Some(st.gate_bias.ptr),
                        vl_bias: None,
                        is_img: None,
                        route_bias: None,
                        top_ids: sc.top_ids_buf,
                        top_weights: Some(sc.top_wts_buf),
                        num_tokens: bs as u32,
                        num_experts: ne as u32,
                        top_k: nu as u32,
                        norm_topk: trunk_meta.norm_topk_prob && nu > 1,
                        weights_scale: trunk_meta.weights_scale as f32,
                    },
                )?;

                ds41.launch_dspark_exl3_moe_fused(
                    s,
                    Ds41DSparkExl3MoeFusedParams {
                        rate_descs: w_base + st.rate_descs_off as u64,
                        expert_ptrs: w_base + st.expert_ptrs_off as u64,
                        rate_buckets: w_base + st.rate_buckets_off as u64,
                        top_ids: sc.top_ids_buf,
                        top_weights: sc.top_wts_buf,
                        x: sc.xn_buf,
                        scratch: sc.moe_scr_buf,
                        scratch_bytes: sc.moe_scr_bytes,
                        out: sc.routed_buf,
                        num_tokens: bs as u32,
                        top_k: nu as u32,
                        num_experts: ne as u32,
                        num_rate_descs: st.num_rate_descs as u32,
                        n_embd: d as u32,
                        n_ff: ff as u32,
                        swiglu_limit: exl3_swiglu_limit,
                    },
                )?;

                let mut fused_shexp = false;
                if ffn_q8_ready
                    && st.shexp_w1.dtype == st.shexp_w3.dtype
                    && st.shexp_w1.in_dim == d
                    && st.shexp_w3.in_dim == d
                    && st.shexp_w1.out_dim == ff
                    && st.shexp_w3.out_dim == ff
                {
                    match st.shexp_w1.dtype {
                        Ds41MatrixDType::Q6K if d.is_multiple_of(256) => {
                            ds41.launch_gemv_gate_up_clamped_swiglu_q6_k_q8_1(
                                s,
                                Ds41GemvGateUpSwigluQ81Params {
                                    q8_scratch: dscr_xn.q8_ptr,
                                    q8_scratch_bytes: dscr_xn.q8_bytes,
                                    w_gate: st.shexp_w1.ptr,
                                    w_up: st.shexp_w3.ptr,
                                    inter_out: sc.sh_i_buf,
                                    m: bs as u32,
                                    n: ff as u32,
                                    k: d as u32,
                                    limit: shexp_limit,
                                },
                            )?;
                            fused_shexp = true;
                        }
                        Ds41MatrixDType::Q8_0 if d.is_multiple_of(32) => {
                            ds41.launch_gemv_gate_up_clamped_swiglu_q8_0_q8_1(
                                s,
                                Ds41GemvGateUpSwigluQ81Params {
                                    q8_scratch: dscr_xn.q8_ptr,
                                    q8_scratch_bytes: dscr_xn.q8_bytes,
                                    w_gate: st.shexp_w1.ptr,
                                    w_up: st.shexp_w3.ptr,
                                    inter_out: sc.sh_i_buf,
                                    m: bs as u32,
                                    n: ff as u32,
                                    k: d as u32,
                                    limit: shexp_limit,
                                },
                            )?;
                            fused_shexp = true;
                        }
                        _ => {}
                    }
                }
                if !fused_shexp {
                    launch_dense_linear_with_q8_1(
                        s,
                        ds41,
                        sm89,
                        gemm,
                        ffn_q8_ready,
                        sc.xn_buf,
                        st.shexp_w1,
                        sc.sh_g_buf,
                        bs,
                        Some(dscr_xn),
                        None,
                    )?;
                    launch_dense_linear_with_q8_1(
                        s,
                        ds41,
                        sm89,
                        gemm,
                        ffn_q8_ready,
                        sc.xn_buf,
                        st.shexp_w3,
                        sc.sh_u_buf,
                        bs,
                        Some(dscr_xn),
                        None,
                    )?;
                    ds41.launch_clamped_swiglu_f32(
                        s,
                        Ds41ClampedSwigluParams {
                            gate: sc.sh_g_buf,
                            up: sc.sh_u_buf,
                            out: sc.sh_i_buf,
                            n: (bs * ff) as u32,
                            limit: shexp_limit,
                        },
                    )?;
                }
                launch_dense_linear_with_q8_1(
                    s,
                    ds41,
                    sm89,
                    gemm,
                    false,
                    sc.sh_i_buf,
                    st.shexp_w2,
                    sc.sh_o_buf,
                    bs,
                    Some(dscr_aux),
                    None,
                )?;

                ds41.launch_add_inplace_f32(
                    s,
                    Ds41AddInplaceParams {
                        dst: sc.routed_buf,
                        delta: sc.sh_o_buf,
                        n: (bs * d) as u32,
                    },
                )?;

                ds41.launch_hc_post_f32(
                    s,
                    Ds41HcPostParams {
                        delta: sc.routed_buf,
                        x_state: sc.h_state,
                        hc_post: sc.hc_post_buf,
                        hc_comb: sc.hc_comb_buf,
                        x_out: sc.x_state,
                        num_tokens: bs as u32,
                        hidden_size: d as u32,
                        hc_count: hc as u32,
                    },
                )?;
            }

            if record_timestamps {
                ds41.launch_record_globaltimer_u64(s, sc.draft_stamps_buf, 1)?;
            }
            ds41.launch_hc_pre_f32(
                s,
                Ds41HcPreParams {
                    x_state: sc.x_state,
                    hc_pre: sc.pre_state,
                    x_collapsed_out: sc.xin_buf,
                    num_tokens: bs as u32,
                    hidden_size: d as u32,
                    hc_count: hc as u32,
                },
            )?;
            ds41.launch_rms_norm_f32(
                s,
                Ds41RmsNormParams {
                    x: sc.xin_buf,
                    weight: Some(out_norm.ptr),
                    out: sc.xn_buf,
                    rows: bs as u32,
                    hidden_size: d as u32,
                    w_dtype: DType::F32,
                    eps: rms_eps,
                },
            )?;
            launch_dense_linear_with_q8_1(
                s,
                ds41,
                sm89,
                gemm,
                false,
                sc.xn_buf,
                trunk_output_weight,
                sc.logits_buf,
                bs,
                Some(dscr_xn),
                None,
            )?;

            for step in 0..bs {
                let prev_ptr = if step == 0 {
                    Some(sc.last_tok_buf)
                } else {
                    Some(sc.out_toks_buf + ((step - 1) * 4) as u64)
                };
                ds41.launch_dspark_markov_conf_step(
                    s,
                    Ds41DSparkMarkovConfStepParams {
                        logits: sc.logits_buf + (step * vocab * 4) as u64,
                        hn: Some(sc.xin_buf + (step * d * 4) as u64),
                        markov_w1: markov_w1.ptr,
                        markov_w2: markov_w2.ptr,
                        conf_proj: Some(conf_proj.ptr),
                        prev_tok_ptr: prev_ptr,
                        gumbel_noise: None,
                        adjusted_logits_out: None,
                        scratch: Some(sc.markov_scr_buf),
                        scratch_bytes: sc.markov_scr_bytes,
                        next_tok_out: sc.out_toks_buf + (step * 4) as u64,
                        conf_out: Some(sc.out_confs_buf + (step * 4) as u64),
                        vocab_size: vocab as u32,
                        hidden_size: d as u32,
                        markov_dim: DSPARK_MARKOV_DIM as u32,
                        w1_format: markov_w1_format,
                        w2_format: markov_w2_format,
                        prev_tok_fallback: 0,
                        temperature: 0.0,
                        rng_seed: 0,
                        step_idx: step as u32,
                        conf_bias: 0.0,
                        apply_sigmoid: true,
                    },
                )?;
            }

            if record_timestamps {
                ds41.launch_record_globaltimer_u64(s, sc.draft_stamps_buf, 2)?;
            }
            let dtoh_len = if record_timestamps {
                ly_st.dtoh_with_ts_bytes
            } else {
                ly_st.dtoh_no_ts_bytes
            };
            rt.copy_dtoh_pinned_async(
                stage_host,
                ly_st.tok_out_off,
                sc.dtoh_dev_base,
                dtoh_len,
                s,
            )?;
            Ok(())
        };

        let run_res: Result<(), ModelError> = if self.draft_graphs.is_enabled() {
            let key = DSparkDraftGraphKey {
                seq_slot,
                weights_base: w_base,
                scratch_base: scr_base,
                ring_base: sl_ring_base,
                trunk_out_ptr: trunk_output_weight.ptr,
                trunk_out_dtype: trunk_out_dtype_code,
                record_timestamps,
            };
            let Self {
                ref mut draft_graphs,
                ref mut draft_stage_host,
                ref cap_stream,
                ref stages,
                ..
            } = *self;
            let mut body_err: Option<ModelError> = None;
            let graph_res = draft_graphs.get_or_capture_single(
                rt,
                cap_stream.raw(),
                CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                key,
                |cs| match record_draft_body(cs, stages, draft_stage_host) {
                    Ok(()) => Ok(()),
                    Err(ModelError::Cuda(ce)) => Err(ce),
                    Err(other) => {
                        body_err = Some(other);
                        Err(CudaError::InvalidArg(
                            "DSpark draft graph capture callback failed".into(),
                        ))
                    }
                },
            );
            let graph = match graph_res {
                Ok(g) => g,
                Err(e) => {
                    if let Some(orig) = body_err {
                        return Err(orig);
                    }
                    return Err(e);
                }
            };
            graph
                .launch_all(rt.compute_stream)
                .map_err(ModelError::Cuda)
        } else {
            let Self {
                ref mut draft_stage_host,
                ref stages,
                ..
            } = *self;
            record_draft_body(rt.compute_stream, stages, draft_stage_host)
        };
        let sync_res = rt.blocking_sync_compute();
        run_res?;
        sync_res?;

        let stage_bytes = self.draft_stage_host.as_bytes();
        let draft_ts = if record_timestamps {
            let mut st_u64 = [0u64; 3];
            for (i, &c) in stage_bytes[ly_st.stamps_off..ly_st.stamps_off + 24]
                .as_chunks::<8>()
                .0
                .iter()
                .enumerate()
            {
                st_u64[i] = u64::from_le_bytes(c);
            }
            Some((
                st_u64[1].saturating_sub(st_u64[0]),
                st_u64[2].saturating_sub(st_u64[1]),
            ))
        } else {
            None
        };
        let mut tok_i32 = [0i32; DSPARK_DRAFT_BLOCK_SIZE];
        let mut conf_f32 = [0.0f32; DSPARK_DRAFT_BLOCK_SIZE];
        for (i, &c) in stage_bytes[ly_st.tok_out_off..ly_st.tok_out_off + bs * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
        {
            tok_i32[i] = i32::from_le_bytes(c);
        }
        for (i, &c) in stage_bytes[ly_st.conf_out_off..ly_st.conf_out_off + bs * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
        {
            conf_f32[i] = f32::from_le_bytes(c);
        }

        let mut tokens = Vec::with_capacity(want);
        let mut confs = Vec::with_capacity(want);
        let mut cum = 1.0f32;
        for i in 0..want {
            let tid = tok_i32[i];
            let cf = conf_f32[i];
            if tid < 0 || (tid as usize) >= vocab {
                break;
            }
            cum *= cf;
            if cf < self.conf_threshold || cum < self.cum_threshold {
                break;
            }
            tokens.push(tid as u32);
            confs.push(1.0);
        }

        Ok((tokens, confs, draft_ts))
    }
}

pub fn resolve_dspark_target_layers(
    trunk_meta: &DeepSeek41GgufMeta,
    dspark_meta: &DSparkGgufMeta,
) -> [usize; 3] {
    let nl = trunk_meta.num_layers.max(1);
    let cand = if !trunk_meta.dspark_target_layers.is_empty() {
        &trunk_meta.dspark_target_layers
    } else {
        &dspark_meta.target_layers
    };
    if cand.len() == 3 && cand.iter().all(|&l| l < nl) {
        return [cand[0], cand[1], cand[2]];
    }
    if nl >= 3 {
        [nl - 3, nl - 2, nl - 1]
    } else if nl == 2 {
        [0, 1, 1]
    } else {
        [0, 0, 0]
    }
}
