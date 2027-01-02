use crate::deepseek_v4_src::DEEPSEEK_V4_KERNELS_SRC;
use crate::{
    CuDevicePtr, CuStream, CudaError, CudaRuntimeRef, KernelArg, KernelPack, NvrtcApi,
    OwnedCuModule, OwnedKernelFn,
};
use caldera_hal::DType;
use std::path::Path;
use std::sync::Arc;

pub const DEEPSEEK_V4_KERNEL_COUNT: usize = 50;
pub const DS41_NVFP4_BLOCK_BYTES: usize = 9;
pub const DS41_NVFP4_D512_ROW_BYTES: usize = 288;
pub const DS41_MXFP4_BLOCK_BYTES: usize = 17;
pub const DS41_MXFP4_ID128_ROW_BYTES: usize = 68;
pub const DS41_CUR_KV_POS0_FROM_QPOS: i32 = i32::MIN;
pub const DS41_DENSE_MAX_SPLITK: usize = 32;

pub fn compile_deepseek_v4_ptx_and_cubin(
    nvrtc: &NvrtcApi,
    arch: &str,
) -> Result<(Vec<u8>, Vec<u8>), CudaError> {
    let cache_dir = crate::default_nvrtc_cache_dir();
    let compute_arch = if arch == "sm_120a" || arch == "sm_120f" || arch == "sm_120" {
        "compute_120a"
    } else if let Some(rest) = arch.strip_prefix("sm_") {
        let comp = format!("compute_{rest}");
        let ptx = nvrtc.compile_cached_with_driver(
            DEEPSEEK_V4_KERNELS_SRC,
            &comp,
            0,
            cache_dir.as_deref(),
        )?;
        let cubin = nvrtc.compile_cached_with_driver(
            DEEPSEEK_V4_KERNELS_SRC,
            arch,
            0,
            cache_dir.as_deref(),
        )?;
        return if !cubin.is_cubin {
            Err(CudaError::Unsupported(format!(
                "NVRTC failed to emit native {arch} DeepSeekV4 CUBIN"
            )))
        } else {
            Ok((ptx.image, cubin.image))
        };
    } else {
        "compute_120a"
    };
    let ptx = nvrtc.compile_cached_with_driver(
        DEEPSEEK_V4_KERNELS_SRC,
        compute_arch,
        0,
        cache_dir.as_deref(),
    )?;
    let cubin =
        nvrtc.compile_cached_with_driver(DEEPSEEK_V4_KERNELS_SRC, arch, 0, cache_dir.as_deref())?;
    if !cubin.is_cubin {
        return Err(CudaError::Unsupported(format!(
            "NVRTC failed to emit native {arch} DeepSeekV4 CUBIN"
        )));
    }
    Ok((ptx.image, cubin.image))
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Ds41Exl3RateDesc {
    pub gate_trellis_off: u32,
    pub gate_suh_off: u32,
    pub gate_svh_off: u32,
    pub up_trellis_off: u32,
    pub up_suh_off: u32,
    pub up_svh_off: u32,
    pub down_trellis_off: u32,
    pub down_suh_off: u32,
    pub down_svh_off: u32,
    pub k2_gate: u16,
    pub k2_up: u16,
    pub k2_down: u16,
    pub pad: u16,
    pub total_bytes: u32,
}

pub fn ds41_exl3_rate_desc_for_k2(
    k2_gate: u16,
    k2_up: u16,
    k2_down: u16,
    n_embd: usize,
    n_ff: usize,
) -> Result<Ds41Exl3RateDesc, CudaError> {
    let valid_k2 = |k2: u16| matches!(k2, 2 | 4 | 5 | 6 | 8 | 10 | 12 | 14 | 16);
    if !valid_k2(k2_gate) || !valid_k2(k2_up) || !valid_k2(k2_down) {
        return Err(CudaError::InvalidArg(format!(
            "unsupported EXL3 k2 triple ({k2_gate}, {k2_up}, {k2_down})"
        )));
    }
    if n_embd == 0 || n_ff == 0 || !n_embd.is_multiple_of(128) || !n_ff.is_multiple_of(128) {
        return Err(CudaError::InvalidArg(format!(
            "EXL3 dims ({n_embd}, {n_ff}) must be non-zero multiples of 128"
        )));
    }
    let align256 = |n: usize| -> Result<usize, CudaError> {
        n.checked_add(255)
            .map(|v| v & !255usize)
            .ok_or_else(|| CudaError::InvalidArg("EXL3 layout align256 overflow".into()))
    };
    let mat_offs =
        |k: usize, n: usize, k2: u16, base: usize| -> Result<(u32, u32, u32, usize), CudaError> {
            let tr_bytes = (k / 16)
                .checked_mul(n / 16)
                .and_then(|t| t.checked_mul(16 * (k2 as usize)))
                .ok_or_else(|| CudaError::InvalidArg("EXL3 trellis bytes overflow".into()))?;
            let tr_al = align256(tr_bytes)?;
            let suh_al = align256(k * 2)?;
            let svh_al = align256(n * 2)?;
            let suh = base + tr_al;
            let svh = suh + suh_al;
            let end = svh + svh_al;
            Ok((
                u32::try_from(base)
                    .map_err(|_| CudaError::InvalidArg("EXL3 offset u32 overflow".into()))?,
                u32::try_from(suh)
                    .map_err(|_| CudaError::InvalidArg("EXL3 offset u32 overflow".into()))?,
                u32::try_from(svh)
                    .map_err(|_| CudaError::InvalidArg("EXL3 offset u32 overflow".into()))?,
                end,
            ))
        };
    let (gt, gsu, gsv, up_base) = mat_offs(n_embd, n_ff, k2_gate, 0)?;
    let (ut, usu, usv, dn_base) = mat_offs(n_embd, n_ff, k2_up, up_base)?;
    let (dt, dsu, dsv, end) = mat_offs(n_ff, n_embd, k2_down, dn_base)?;
    let total_bytes = u32::try_from(end)
        .map_err(|_| CudaError::InvalidArg("EXL3 total bytes u32 overflow".into()))?;
    Ok(Ds41Exl3RateDesc {
        gate_trellis_off: gt,
        gate_suh_off: gsu,
        gate_svh_off: gsv,
        up_trellis_off: ut,
        up_suh_off: usu,
        up_svh_off: usv,
        down_trellis_off: dt,
        down_suh_off: dsu,
        down_svh_off: dsv,
        k2_gate,
        k2_up,
        k2_down,
        pad: 0,
        total_bytes,
    })
}

#[derive(Debug, Clone, Copy)]
pub struct Ds41Had128MulParams {
    pub x: CuDevicePtr,
    pub suh: CuDevicePtr,
    pub out: CuDevicePtr,
    pub num_tokens: u32,
    pub k_dim: u32,
    pub x_is_f16: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct Ds41Exl3Mul1GemvParams {
    pub trellis: CuDevicePtr,
    pub x: CuDevicePtr,
    pub suh: CuDevicePtr,
    pub svh: CuDevicePtr,
    pub y: CuDevicePtr,
    pub k_dim: u32,
    pub n_dim: u32,
    pub num_tokens: u32,
    pub k2: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct Ds41DSparkBuildGroupsParams {
    pub top_ids: CuDevicePtr,
    pub top_weights: Option<CuDevicePtr>,
    pub expert_ptrs: Option<CuDevicePtr>,
    pub rate_buckets: Option<CuDevicePtr>,
    pub grp_ptr_out: CuDevicePtr,
    pub grp_eid_out: Option<CuDevicePtr>,
    pub grp_bucket_out: Option<CuDevicePtr>,
    pub grp_start_out: CuDevicePtr,
    pub n_groups_out: CuDevicePtr,
    pub ent_tok_out: CuDevicePtr,
    pub ent_weights_out: Option<CuDevicePtr>,
    pub out_to_zero: Option<CuDevicePtr>,
    pub num_tokens: u32,
    pub top_k: u32,
    pub num_experts: u32,
    pub out_zero_floats: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct Ds41Exl3GroupedGuSwigluParams {
    pub rate_descs: CuDevicePtr,
    pub expert_ptrs: Option<CuDevicePtr>,
    pub rate_buckets: Option<CuDevicePtr>,
    pub grp_ptr: Option<CuDevicePtr>,
    pub grp_eid: Option<CuDevicePtr>,
    pub grp_bucket: Option<CuDevicePtr>,
    pub grp_start: CuDevicePtr,
    pub n_groups_ptr: Option<CuDevicePtr>,
    pub ent_tok: Option<CuDevicePtr>,
    pub ent_dst: Option<CuDevicePtr>,
    pub x: CuDevicePtr,
    pub inter_out: CuDevicePtr,
    pub n_embd: u32,
    pub n_ff: u32,
    pub num_experts: u32,
    pub num_rate_descs: u32,
    pub max_groups: u32,
    pub max_entries_per_group: u32,
    pub swiglu_limit: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct Ds41Exl3GroupedDownParams {
    pub rate_descs: CuDevicePtr,
    pub expert_ptrs: Option<CuDevicePtr>,
    pub rate_buckets: Option<CuDevicePtr>,
    pub grp_ptr: Option<CuDevicePtr>,
    pub grp_eid: Option<CuDevicePtr>,
    pub grp_bucket: Option<CuDevicePtr>,
    pub grp_start: CuDevicePtr,
    pub n_groups_ptr: Option<CuDevicePtr>,
    pub ent_src: Option<CuDevicePtr>,
    pub ent_tok: Option<CuDevicePtr>,
    pub ent_weights: Option<CuDevicePtr>,
    pub inter_in: CuDevicePtr,
    pub out: CuDevicePtr,
    pub n_embd: u32,
    pub n_ff: u32,
    pub num_experts: u32,
    pub num_rate_descs: u32,
    pub max_groups: u32,
    pub max_entries_per_group: u32,
    pub atomic_accum: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct Ds41DSparkExl3MoeFusedParams {
    pub rate_descs: CuDevicePtr,
    pub expert_ptrs: CuDevicePtr,
    pub rate_buckets: CuDevicePtr,
    pub top_ids: CuDevicePtr,
    pub top_weights: CuDevicePtr,
    pub x: CuDevicePtr,
    pub scratch: CuDevicePtr,
    pub scratch_bytes: usize,
    pub out: CuDevicePtr,
    pub num_tokens: u32,
    pub top_k: u32,
    pub num_experts: u32,
    pub num_rate_descs: u32,
    pub n_embd: u32,
    pub n_ff: u32,
    pub swiglu_limit: f32,
}

pub fn ds41_dspark_moe_scratch_bytes(max_entries: usize, max_groups: usize, n_ff: usize) -> usize {
    let a256 = |x: usize| (x + 255) & !255usize;
    let s_ptr = a256(max_groups * 8);
    let s_eid = a256(max_groups * 4);
    let s_bkt = a256(max_groups);
    let s_st = a256((max_groups + 1) * 4);
    let s_ng = 256usize;
    let s_tok = a256(max_entries * 4);
    let s_wt = a256(max_entries * 4);
    let s_inter = a256(max_entries * n_ff * 4);
    s_ptr + s_eid + s_bkt + s_st + s_ng + s_tok + s_wt + s_inter
}

#[derive(Debug, Clone, Copy)]
pub struct Ds41ClampedSwigluParams {
    pub gate: CuDevicePtr,
    pub up: CuDevicePtr,
    pub out: CuDevicePtr,
    pub n: u32,
    pub limit: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct Ds41HcMixSinkhornParams {
    pub mixes: CuDevicePtr,
    pub hc_scale: CuDevicePtr,
    pub hc_base: CuDevicePtr,
    pub x_state: Option<CuDevicePtr>,
    pub pre_override: Option<CuDevicePtr>,
    pub sublayer_out: Option<CuDevicePtr>,
    pub hc_pre_out: Option<CuDevicePtr>,
    pub hc_post_out: Option<CuDevicePtr>,
    pub hc_comb_out: Option<CuDevicePtr>,
    pub x_collapsed_out: Option<CuDevicePtr>,
    pub x_state_out: Option<CuDevicePtr>,
    pub num_tokens: u32,
    pub hidden_size: u32,
    pub hc_iters: u32,
    pub hc_eps: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct Ds41HcPreParams {
    pub x_state: CuDevicePtr,
    pub hc_pre: CuDevicePtr,
    pub x_collapsed_out: CuDevicePtr,
    pub num_tokens: u32,
    pub hidden_size: u32,
    pub hc_count: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct Ds41HcPostParams {
    pub delta: CuDevicePtr,
    pub x_state: CuDevicePtr,
    pub hc_post: CuDevicePtr,
    pub hc_comb: CuDevicePtr,
    pub x_out: CuDevicePtr,
    pub num_tokens: u32,
    pub hidden_size: u32,
    pub hc_count: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct Ds41YarnConfig {
    pub compress_rope_theta: f64,
    pub factor: f64,
    pub beta_fast: f64,
    pub beta_slow: f64,
    pub orig_ctx: usize,
    pub mscale: f32,
}

impl Default for Ds41YarnConfig {
    fn default() -> Self {
        Self {
            compress_rope_theta: 160_000.0,
            factor: 16.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
            orig_ctx: 65_536,
            mscale: 1.0,
        }
    }
}

pub fn ds41_yarn_corr_dims(
    rope_dim: usize,
    orig_ctx: usize,
    beta_fast: f64,
    beta_slow: f64,
    freq_base: f64,
) -> (f32, f32) {
    let corr_dim = |n_rot: f64| -> f64 {
        (rope_dim as f64) * ((orig_ctx as f64) / (n_rot * 2.0 * std::f64::consts::PI)).ln()
            / (2.0 * freq_base.ln())
    };
    let start = corr_dim(beta_fast).floor().max(0.0);
    let max_idx = (rope_dim.saturating_sub(1)) as f64;
    let end = corr_dim(beta_slow).ceil().min(max_idx);
    (start as f32, end as f32)
}

#[derive(Debug, Clone, Copy)]
pub struct Ds41RopeTail64Params {
    pub src: CuDevicePtr,
    pub dst: CuDevicePtr,
    pub positions: Option<CuDevicePtr>,
    pub num_tokens: u32,
    pub num_heads: u32,
    pub head_dim: u32,
    pub pos_offset: i32,
    pub ratio: u32,
    pub inverse: bool,
    pub rope_theta: f32,
    pub yarn: Ds41YarnConfig,
}

#[derive(Debug, Clone, Copy)]
pub struct Ds41FakeQuantFp8Pow2Params {
    pub src: CuDevicePtr,
    pub dst: CuDevicePtr,
    pub n: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct Ds41FakeQuantFp4Params {
    pub src: CuDevicePtr,
    pub dst: CuDevicePtr,
    pub n: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct Ds41KvPackScatterParams {
    pub src: CuDevicePtr,
    pub dst_cache: CuDevicePtr,
    pub block_table: Option<CuDevicePtr>,
    pub cslots: Option<CuDevicePtr>,
    pub num_tokens: u32,
    pub row_dim: u32,
    pub page_size: u32,
    pub slot_offset: i32,
}

#[derive(Debug, Clone, Copy)]
pub struct Ds41SwaRingWriteBf16Params {
    pub kv_in: CuDevicePtr,
    pub positions: Option<CuDevicePtr>,
    pub swa_ring: CuDevicePtr,
    pub swa_ring_pos: Option<CuDevicePtr>,
    pub kv_fq_out: Option<CuDevicePtr>,
    pub num_tokens: u32,
    pub d_head: u32,
    pub raw_cap: u32,
    pub pos_offset: i32,
    pub apply_fp8_fake_quant: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct Ds41KvCompressPool2Params {
    pub st_kv: CuDevicePtr,
    pub st_sc: CuDevicePtr,
    pub cur_kv: CuDevicePtr,
    pub cur_sc: CuDevicePtr,
    pub latent_out: CuDevicePtr,
    pub num_tokens: u32,
    pub d_head: u32,
    pub pos0: i32,
}

#[derive(Debug, Clone, Copy)]
pub struct Ds41KvCompressPool2WithHistParams {
    pub st_kv: CuDevicePtr,
    pub st_sc: CuDevicePtr,
    pub cur_kv: CuDevicePtr,
    pub cur_sc: CuDevicePtr,
    pub latent_out: CuDevicePtr,
    pub positions_ptr: Option<CuDevicePtr>,
    pub hist_kv: Option<CuDevicePtr>,
    pub hist_sc: Option<CuDevicePtr>,
    pub num_tokens: u32,
    pub d_head: u32,
    pub pos0: i32,
    pub hist_cap: u32,
}

pub fn ds41_q8_1_scratch_offsets(max_rows: usize, max_k: usize) -> (usize, usize) {
    let a256 = |x: usize| (x + 255) & !255usize;
    let qs_bytes = a256(max_rows.saturating_mul(max_k).saturating_mul(4));
    (qs_bytes, qs_bytes)
}

pub fn ds41_q8_1_slice_ptrs(
    scratch: CuDevicePtr,
    scratch_bytes: usize,
    total_rows: usize,
    k: usize,
) -> Result<(CuDevicePtr, CuDevicePtr), CudaError> {
    let (d_off, needed) = ds41_q8_1_scratch_offsets(total_rows, k);
    if scratch_bytes < needed {
        return Err(CudaError::InvalidArg(format!(
            "ds41 q8_1_scratch {}B < required {needed}B for ({total_rows}, {k})",
            scratch_bytes
        )));
    }
    Ok((scratch, scratch + d_off as u64))
}

pub const fn ds41_dense_splitk_scratch_bytes(max_m: usize, max_n_for_max_splitk: usize) -> usize {
    let raw = DS41_DENSE_MAX_SPLITK * max_m * max_n_for_max_splitk * 4;
    (raw + 255) & !255usize
}

#[derive(Debug, Clone, Copy)]
pub struct Ds41QuantizeXQ81Params {
    pub x: CuDevicePtr,
    pub q8_scratch: CuDevicePtr,
    pub q8_scratch_bytes: usize,
    pub total_rows: u32,
    pub k: u32,
    pub apply_fp8_fake_quant: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct Ds41GemvQ81Params {
    pub q8_scratch: CuDevicePtr,
    pub q8_scratch_bytes: usize,
    pub w: CuDevicePtr,
    pub y: CuDevicePtr,
    pub splitk_scratch: Option<CuDevicePtr>,
    pub splitk_scratch_bytes: usize,
    pub m: u32,
    pub o_groups: u32,
    pub o_lora: u32,
    pub k: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct Ds41GemvFloatSplitKParams {
    pub x: CuDevicePtr,
    pub w: CuDevicePtr,
    pub y: CuDevicePtr,
    pub splitk_scratch: Option<CuDevicePtr>,
    pub splitk_scratch_bytes: usize,
    pub m: u32,
    pub o_groups: u32,
    pub o_lora: u32,
    pub k: u32,
    pub w_dtype: DType,
}

#[derive(Debug, Clone, Copy)]
pub struct Ds41GemvGateUpSwigluQ81Params {
    pub q8_scratch: CuDevicePtr,
    pub q8_scratch_bytes: usize,
    pub w_gate: CuDevicePtr,
    pub w_up: CuDevicePtr,
    pub inter_out: CuDevicePtr,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub limit: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct Ds41LightningIndexerScoresParams {
    pub iq: CuDevicePtr,
    pub iw: CuDevicePtr,
    pub idxk_cache: CuDevicePtr,
    pub block_table: Option<CuDevicePtr>,
    pub nvis: Option<CuDevicePtr>,
    pub cand_blocks: Option<CuDevicePtr>,
    pub scores_out: CuDevicePtr,
    pub q_count: u32,
    pub gcap: u32,
    pub n_heads: u32,
    pub id_dim: u32,
    pub page_size: u32,
    pub cand_k: u32,
    pub cand_block_size: u32,
    pub weight_scale: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct Ds41CandBlockSelectParams {
    pub scores: CuDevicePtr,
    pub nvis: Option<CuDevicePtr>,
    pub cand_blocks_out: CuDevicePtr,
    pub q_count: u32,
    pub gcap: u32,
    pub cbs: u32,
    pub cb: u32,
    pub sort_ascending: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct Ds41IndexerTopkSortedParams {
    pub scores: CuDevicePtr,
    pub nvis: Option<CuDevicePtr>,
    pub sel_out: CuDevicePtr,
    pub selm_out: Option<CuDevicePtr>,
    pub q_count: u32,
    pub gcap: u32,
    pub top_k: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct Ds41CsaFlashAttnD512Params {
    pub q: CuDevicePtr,
    pub swa_kv: Option<CuDevicePtr>,
    pub swa_indices: Option<CuDevicePtr>,
    pub swa_cap: u32,
    pub swa_len: u32,
    pub comp_kv: Option<CuDevicePtr>,
    pub comp_indices: Option<CuDevicePtr>,
    pub comp_cap: u32,
    pub comp_topk: u32,
    pub attn_sinks: Option<CuDevicePtr>,
    pub out: CuDevicePtr,
    pub num_tokens: u32,
    pub n_head: u32,
    pub scale: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct Ds41CsaFlashAttnD512MixedParams {
    pub q: CuDevicePtr,
    pub q_positions: Option<CuDevicePtr>,
    pub swa_ring_bf16: Option<CuDevicePtr>,
    pub swa_ring_pos: Option<CuDevicePtr>,
    pub cur_kv_f32: Option<CuDevicePtr>,
    pub comp_kv_nvfp4: Option<CuDevicePtr>,
    pub block_table: Option<CuDevicePtr>,
    pub comp_indices: Option<CuDevicePtr>,
    pub comp_mask: Option<CuDevicePtr>,
    pub comp_nvis: Option<CuDevicePtr>,
    pub attn_sinks: Option<CuDevicePtr>,
    pub splitk_scratch: Option<CuDevicePtr>,
    pub splitk_scratch_bytes: usize,
    pub out: CuDevicePtr,
    pub q_len: u32,
    pub n_head: u32,
    pub raw_cap: u32,
    pub swa_window: u32,
    pub page_size: u32,
    pub comp_cap: u32,
    pub comp_topk: u32,
    pub num_splits: u32,
    pub pos_offset: i32,
    pub cur_kv_pos0: i32,
    pub scale: f32,
    pub apply_inv_rope: bool,
    pub bidir_block: bool,
    pub ratio: u32,
    pub rope_theta: f32,
    pub yarn: Ds41YarnConfig,
}

pub fn ds41_csa_splitk_scratch_bytes(max_q_len: usize, n_head: usize, max_splits: usize) -> usize {
    let a256 = |x: usize| (x + 255) & !255usize;
    let slots = max_q_len * n_head * max_splits;
    a256(slots * 2 * 4) + a256(slots * 512 * 4)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Ds41DenseWeightFormat {
    F32,
    Bf16,
    F16,
    Q8_0,
    Q6K,
}

#[derive(Debug, Clone, Copy)]
pub struct Ds41GroupedWoAParams {
    pub o_in: CuDevicePtr,
    pub wo_a: CuDevicePtr,
    pub oa_out: CuDevicePtr,
    pub num_tokens: u32,
    pub o_groups: u32,
    pub ogd: u32,
    pub o_lora: u32,
    pub attn_o_fp8: bool,
    pub w_format: Ds41DenseWeightFormat,
}

#[derive(Debug, Clone, Copy)]
pub struct Ds41RmsNormParams {
    pub x: CuDevicePtr,
    pub weight: Option<CuDevicePtr>,
    pub out: CuDevicePtr,
    pub rows: u32,
    pub hidden_size: u32,
    pub w_dtype: DType,
    pub eps: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct Ds41DenseLoraAddParams {
    pub x: CuDevicePtr,
    pub lora_a: CuDevicePtr,
    pub lora_b: CuDevicePtr,
    pub y: CuDevicePtr,
    pub num_tokens: u32,
    pub in_features: u32,
    pub out_features: u32,
    pub rank: u32,
    pub scale: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct Ds41DSparkMarkovConfStepParams {
    pub logits: CuDevicePtr,
    pub hn: Option<CuDevicePtr>,
    pub markov_w1: CuDevicePtr,
    pub markov_w2: CuDevicePtr,
    pub conf_proj: Option<CuDevicePtr>,
    pub prev_tok_ptr: Option<CuDevicePtr>,
    pub gumbel_noise: Option<CuDevicePtr>,
    pub adjusted_logits_out: Option<CuDevicePtr>,
    pub scratch: Option<CuDevicePtr>,
    pub scratch_bytes: usize,
    pub next_tok_out: CuDevicePtr,
    pub conf_out: Option<CuDevicePtr>,
    pub vocab_size: u32,
    pub hidden_size: u32,
    pub markov_dim: u32,
    pub w1_format: Ds41DenseWeightFormat,
    pub w2_format: Ds41DenseWeightFormat,
    pub prev_tok_fallback: i32,
    pub temperature: f32,
    pub rng_seed: u64,
    pub step_idx: u32,
    pub conf_bias: f32,
    pub apply_sigmoid: bool,
}

pub const DS41_MARKOV_CONF_CTAS: usize = 128;

pub const fn ds41_dspark_markov_scratch_bytes() -> usize {
    DS41_MARKOV_CONF_CTAS * 8 + 256
}

#[derive(Debug, Clone, Copy)]
pub struct Ds41RouterTopkParams {
    pub logits: CuDevicePtr,
    pub bias: Option<CuDevicePtr>,
    pub vl_bias: Option<CuDevicePtr>,
    pub is_img: Option<CuDevicePtr>,
    pub route_bias: Option<CuDevicePtr>,
    pub top_ids: CuDevicePtr,
    pub top_weights: Option<CuDevicePtr>,
    pub num_tokens: u32,
    pub num_experts: u32,
    pub top_k: u32,
    pub norm_topk: bool,
    pub weights_scale: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct Ds41EngramGateAddParams {
    pub x_state: CuDevicePtr,
    pub engram_kv: CuDevicePtr,
    pub wqk: CuDevicePtr,
    pub is_img: Option<CuDevicePtr>,
    pub gates_out: Option<CuDevicePtr>,
    pub num_tokens: u32,
    pub hidden_size: u32,
    pub hc_count: u32,
    pub rms_eps: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct Ds41Vision2dRopeParams {
    pub src: CuDevicePtr,
    pub bias: Option<CuDevicePtr>,
    pub dst: CuDevicePtr,
    pub h_patches: u32,
    pub w_patches: u32,
    pub n_heads: u32,
    pub head_dim: u32,
    pub src_row_stride: u32,
    pub dst_row_stride: u32,
    pub rope_theta: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct Ds41VisionFlashAttnHd64Params {
    pub q: CuDevicePtr,
    pub k: CuDevicePtr,
    pub v: CuDevicePtr,
    pub out: CuDevicePtr,
    pub n_patches: u32,
    pub n_heads: u32,
    pub q_row_stride: u32,
    pub k_row_stride: u32,
    pub v_row_stride: u32,
    pub out_row_stride: u32,
    pub scale: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct Ds41VisionDownsampleConcatParams {
    pub src: CuDevicePtr,
    pub dst: CuDevicePtr,
    pub h_patches: u32,
    pub w_patches: u32,
    pub channels: u32,
    pub scale_factor: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct Ds41VisionLayerNormParams {
    pub x: CuDevicePtr,
    pub weight: Option<CuDevicePtr>,
    pub bias: Option<CuDevicePtr>,
    pub out: CuDevicePtr,
    pub rows: u32,
    pub hidden_size: u32,
    pub eps: f32,
    pub subtract_mean: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct Ds41AddBiasRowsParams {
    pub mat: CuDevicePtr,
    pub bias: CuDevicePtr,
    pub rows: u32,
    pub cols: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct Ds41AddInplaceParams {
    pub dst: CuDevicePtr,
    pub delta: CuDevicePtr,
    pub n: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct Ds41SplitQkvParams {
    pub qkv: CuDevicePtr,
    pub q: CuDevicePtr,
    pub k: CuDevicePtr,
    pub v: CuDevicePtr,
    pub rows: u32,
    pub width: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct Ds41GeluErfInplaceParams {
    pub x: CuDevicePtr,
    pub n: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct Ds41F32ToBf16Params {
    pub src: CuDevicePtr,
    pub dst: CuDevicePtr,
    pub n: u32,
}

fn ds41_float_dtype_code(dt: DType) -> Result<u32, CudaError> {
    match dt {
        DType::F32 => Ok(0),
        DType::Bf16 => Ok(1),
        DType::F16 => Ok(2),
        other => Err(CudaError::InvalidArg(format!(
            "unsupported float weight dtype {other:?} (expected F32, BF16, or F16)"
        ))),
    }
}

fn ds41_markov_format_code(fmt: Ds41DenseWeightFormat) -> Result<u32, CudaError> {
    match fmt {
        Ds41DenseWeightFormat::F32 => Ok(0),
        Ds41DenseWeightFormat::Bf16 => Ok(1),
        Ds41DenseWeightFormat::F16 => Ok(2),
        Ds41DenseWeightFormat::Q8_0 => Ok(3),
        other => Err(CudaError::InvalidArg(format!(
            "unsupported Markov weight format {other:?} (expected F32, Bf16, F16, or Q8_0)"
        ))),
    }
}

fn ds41_rope_params_for_ratio(
    ratio: u32,
    rope_theta: f32,
    yarn: Ds41YarnConfig,
) -> Result<(f64, f32, f32, f32, f32, f32), CudaError> {
    if ratio > 0 {
        if yarn.factor <= 0.0 || yarn.compress_rope_theta <= 1.0 || yarn.orig_ctx == 0 {
            return Err(CudaError::InvalidArg(
                "invalid YaRN configuration for compressed RoPE".into(),
            ));
        }
        let (low, high) = ds41_yarn_corr_dims(
            64,
            yarn.orig_ctx,
            yarn.beta_fast,
            yarn.beta_slow,
            yarn.compress_rope_theta,
        );
        Ok((
            yarn.compress_rope_theta.powf(-2.0 / 64.0),
            (1.0 / yarn.factor) as f32,
            low,
            high,
            1.0f32,
            yarn.mscale,
        ))
    } else {
        Ok((
            (rope_theta as f64).powf(-2.0 / 64.0),
            1.0,
            0.0,
            0.0,
            0.0,
            1.0,
        ))
    }
}

pub struct DeepSeekV4Kernels {
    module: Arc<OwnedCuModule>,
    sm_count: u32,
    l2_hints: bool,
    had128_mul_f16: OwnedKernelFn,
    exl3_mul1_gemv: OwnedKernelFn,
    dspark_build_groups: OwnedKernelFn,
    exl3_grouped_gu_swiglu_gemv: OwnedKernelFn,
    exl3_grouped_down_accum_gemv: OwnedKernelFn,
    exl3_grouped_tc_gu_swiglu_gemm: OwnedKernelFn,
    exl3_grouped_tc_down_gemm: OwnedKernelFn,
    clamped_swiglu_f32: OwnedKernelFn,
    hc_mix_sinkhorn_f32: OwnedKernelFn,
    hc_pre_f32: OwnedKernelFn,
    hc_post_f32: OwnedKernelFn,
    rope_tail64_normal_f32: OwnedKernelFn,
    fake_quant_fp8_pow2_32_f32: OwnedKernelFn,
    fake_quant_fp4_e4m3_16_f32: OwnedKernelFn,
    fake_quant_fp4_pow2_32_f32: OwnedKernelFn,
    kv_pack_nvfp4_scatter: OwnedKernelFn,
    idxk_pack_mxfp4_scatter: OwnedKernelFn,
    swa_ring_write_bf16: OwnedKernelFn,
    kv_compress_pool2_f32: OwnedKernelFn,
    lightning_indexer_scores_mxfp4: OwnedKernelFn,
    cand_block_select: OwnedKernelFn,
    indexer_topk_sorted: OwnedKernelFn,
    csa_flash_attn_d512_f32: OwnedKernelFn,
    csa_flash_attn_d512_mixed: OwnedKernelFn,
    csa_flash_attn_d512_splitk_reduce: OwnedKernelFn,
    grouped_wo_a_q8_0: OwnedKernelFn,
    grouped_wo_a_q6_k: OwnedKernelFn,
    grouped_wo_a_f16: OwnedKernelFn,
    rms_norm_f32: OwnedKernelFn,
    dense_lora_add_f32: OwnedKernelFn,
    dspark_markov_conf_step: OwnedKernelFn,
    router_sqrt_softplus_topk_f32: OwnedKernelFn,
    engram_gate_add_f32: OwnedKernelFn,
    vision_2d_rope_f32: OwnedKernelFn,
    vision_flash_attn_hd64_f32: OwnedKernelFn,
    vision_downsample_concat_f32: OwnedKernelFn,
    vision_layernorm_f32: OwnedKernelFn,
    add_bias_rows_f32: OwnedKernelFn,
    add_inplace_f32: OwnedKernelFn,
    split_qkv_f32: OwnedKernelFn,
    gelu_erf_inplace_f32: OwnedKernelFn,
    f32_to_bf16: OwnedKernelFn,
    record_globaltimer_u64: OwnedKernelFn,
    quantize_x_q8_1: OwnedKernelFn,
    splitk_reduce_f32: OwnedKernelFn,
    gemv_q6_k_q8_1: OwnedKernelFn,
    gemv_q8_0_q8_1: OwnedKernelFn,
    gemv_bf16_f16_splitk: OwnedKernelFn,
    gemv_gate_up_clamped_swiglu_q6_k_q8_1: OwnedKernelFn,
    gemv_gate_up_clamped_swiglu_q8_0_q8_1: OwnedKernelFn,
}

impl DeepSeekV4Kernels {
    pub fn load(rt: impl CudaRuntimeRef, cache_dir: Option<&Path>) -> Result<Arc<Self>, CudaError> {
        let rt = rt.into_runtime_arc();
        let arch = if rt.info.is_sm120() {
            rt.info.arch_accelerated()
        } else {
            rt.info.arch_family()
        };
        let arch_opt = format!("--gpu-architecture={arch}");
        let module = OwnedCuModule::compile_and_load(
            &rt,
            "caldera_deepseek_v4_builtin",
            DEEPSEEK_V4_KERNELS_SRC,
            &[&arch_opt],
            cache_dir,
        )?;
        let built = Self::from_module(module)?;
        built.verify_zero_local_memory()?;
        Ok(built)
    }

    pub fn from_pack(pack: &KernelPack) -> Result<Arc<Self>, CudaError> {
        let module = pack.primary_module().ok_or_else(|| {
            CudaError::InvalidArg("DeepSeekV4 KernelPack has no primary module".into())
        })?;
        let built = Self::from_module(Arc::clone(module))?;
        built.verify_zero_local_memory()?;
        Ok(built)
    }

    pub fn from_module(module: Arc<OwnedCuModule>) -> Result<Arc<Self>, CudaError> {
        let sm_count = module.runtime().info.sm_count.max(1) as u32;
        let l2_hints = module.runtime().info.caps().l2_hints;
        Ok(Arc::new(Self {
            sm_count,
            l2_hints,
            had128_mul_f16: module.get_function("ds41_had128_mul_f16")?,
            exl3_mul1_gemv: module.get_function("ds41_exl3_mul1_gemv")?,
            dspark_build_groups: module.get_function("ds41_dspark_build_groups")?,
            exl3_grouped_gu_swiglu_gemv: module.get_function("ds41_exl3_grouped_gu_swiglu_gemv")?,
            exl3_grouped_down_accum_gemv: module
                .get_function("ds41_exl3_grouped_down_accum_gemv")?,
            exl3_grouped_tc_gu_swiglu_gemm: module
                .get_function("ds41_exl3_grouped_tc_gu_swiglu_gemm")?,
            exl3_grouped_tc_down_gemm: module.get_function("ds41_exl3_grouped_tc_down_gemm")?,
            clamped_swiglu_f32: module.get_function("ds41_clamped_swiglu_f32")?,
            hc_mix_sinkhorn_f32: module.get_function("ds41_hc_mix_sinkhorn_f32")?,
            hc_pre_f32: module.get_function("ds41_hc_pre_f32")?,
            hc_post_f32: module.get_function("ds41_hc_post_f32")?,
            rope_tail64_normal_f32: module.get_function("ds41_rope_tail64_normal_f32")?,
            fake_quant_fp8_pow2_32_f32: module.get_function("ds41_fake_quant_fp8_pow2_32_f32")?,
            fake_quant_fp4_e4m3_16_f32: module.get_function("ds41_fake_quant_fp4_e4m3_16_f32")?,
            fake_quant_fp4_pow2_32_f32: module.get_function("ds41_fake_quant_fp4_pow2_32_f32")?,
            kv_pack_nvfp4_scatter: module.get_function("ds41_kv_pack_nvfp4_scatter")?,
            idxk_pack_mxfp4_scatter: module.get_function("ds41_idxk_pack_mxfp4_scatter")?,
            swa_ring_write_bf16: module.get_function("ds41_swa_ring_write_bf16")?,
            kv_compress_pool2_f32: module.get_function("ds41_kv_compress_pool2_f32")?,
            lightning_indexer_scores_mxfp4: module
                .get_function("ds41_lightning_indexer_scores_mxfp4")?,
            cand_block_select: module.get_function("ds41_cand_block_select")?,
            indexer_topk_sorted: module.get_function("ds41_indexer_topk_sorted")?,
            csa_flash_attn_d512_f32: module.get_function("ds41_csa_flash_attn_d512_f32")?,
            csa_flash_attn_d512_mixed: module.get_function("ds41_csa_flash_attn_d512_mixed")?,
            csa_flash_attn_d512_splitk_reduce: module
                .get_function("ds41_csa_flash_attn_d512_splitk_reduce")?,
            grouped_wo_a_q8_0: module.get_function("ds41_grouped_wo_a_q8_0")?,
            grouped_wo_a_q6_k: module.get_function("ds41_grouped_wo_a_q6_k")?,
            grouped_wo_a_f16: module.get_function("ds41_grouped_wo_a_f16")?,
            rms_norm_f32: module.get_function("ds41_rms_norm_f32")?,
            dense_lora_add_f32: module.get_function("ds41_dense_lora_add_f32")?,
            dspark_markov_conf_step: module.get_function("ds41_dspark_markov_conf_step")?,
            router_sqrt_softplus_topk_f32: module
                .get_function("ds41_router_sqrt_softplus_topk_f32")?,
            engram_gate_add_f32: module.get_function("ds41_engram_gate_add_f32")?,
            vision_2d_rope_f32: module.get_function("ds41_vision_2d_rope_f32")?,
            vision_flash_attn_hd64_f32: module.get_function("ds41_vision_flash_attn_hd64_f32")?,
            vision_downsample_concat_f32: module
                .get_function("ds41_vision_downsample_concat_f32")?,
            vision_layernorm_f32: module.get_function("ds41_vision_layernorm_f32")?,
            add_bias_rows_f32: module.get_function("ds41_add_bias_rows_f32")?,
            add_inplace_f32: module.get_function("ds41_add_inplace_f32")?,
            split_qkv_f32: module.get_function("ds41_split_qkv_f32")?,
            gelu_erf_inplace_f32: module.get_function("ds41_gelu_erf_inplace_f32")?,
            f32_to_bf16: module.get_function("ds41_f32_to_bf16")?,
            record_globaltimer_u64: module.get_function("ds41_record_globaltimer_u64")?,
            quantize_x_q8_1: module.get_function("ds41_quantize_x_q8_1")?,
            splitk_reduce_f32: module.get_function("ds41_splitk_reduce_f32")?,
            gemv_q6_k_q8_1: module.get_function("ds41_gemv_q6_k_q8_1")?,
            gemv_q8_0_q8_1: module.get_function("ds41_gemv_q8_0_q8_1")?,
            gemv_bf16_f16_splitk: module.get_function("ds41_gemv_bf16_f16_splitk")?,
            gemv_gate_up_clamped_swiglu_q6_k_q8_1: module
                .get_function("ds41_gemv_gate_up_clamped_swiglu_q6_k_q8_1")?,
            gemv_gate_up_clamped_swiglu_q8_0_q8_1: module
                .get_function("ds41_gemv_gate_up_clamped_swiglu_q8_0_q8_1")?,
            module,
        }))
    }

    pub fn module(&self) -> &Arc<OwnedCuModule> {
        &self.module
    }

    fn all_functions(&self) -> [&OwnedKernelFn; DEEPSEEK_V4_KERNEL_COUNT] {
        [
            &self.had128_mul_f16,
            &self.exl3_mul1_gemv,
            &self.dspark_build_groups,
            &self.exl3_grouped_gu_swiglu_gemv,
            &self.exl3_grouped_down_accum_gemv,
            &self.exl3_grouped_tc_gu_swiglu_gemm,
            &self.exl3_grouped_tc_down_gemm,
            &self.clamped_swiglu_f32,
            &self.hc_mix_sinkhorn_f32,
            &self.hc_pre_f32,
            &self.hc_post_f32,
            &self.rope_tail64_normal_f32,
            &self.fake_quant_fp8_pow2_32_f32,
            &self.fake_quant_fp4_e4m3_16_f32,
            &self.fake_quant_fp4_pow2_32_f32,
            &self.kv_pack_nvfp4_scatter,
            &self.idxk_pack_mxfp4_scatter,
            &self.swa_ring_write_bf16,
            &self.kv_compress_pool2_f32,
            &self.lightning_indexer_scores_mxfp4,
            &self.cand_block_select,
            &self.indexer_topk_sorted,
            &self.csa_flash_attn_d512_f32,
            &self.csa_flash_attn_d512_mixed,
            &self.csa_flash_attn_d512_splitk_reduce,
            &self.grouped_wo_a_q8_0,
            &self.grouped_wo_a_q6_k,
            &self.grouped_wo_a_f16,
            &self.rms_norm_f32,
            &self.dense_lora_add_f32,
            &self.dspark_markov_conf_step,
            &self.router_sqrt_softplus_topk_f32,
            &self.engram_gate_add_f32,
            &self.vision_2d_rope_f32,
            &self.vision_flash_attn_hd64_f32,
            &self.vision_downsample_concat_f32,
            &self.vision_layernorm_f32,
            &self.add_bias_rows_f32,
            &self.add_inplace_f32,
            &self.split_qkv_f32,
            &self.gelu_erf_inplace_f32,
            &self.f32_to_bf16,
            &self.record_globaltimer_u64,
            &self.quantize_x_q8_1,
            &self.splitk_reduce_f32,
            &self.gemv_q6_k_q8_1,
            &self.gemv_q8_0_q8_1,
            &self.gemv_bf16_f16_splitk,
            &self.gemv_gate_up_clamped_swiglu_q6_k_q8_1,
            &self.gemv_gate_up_clamped_swiglu_q8_0_q8_1,
        ]
    }

    pub fn verify_zero_local_memory(&self) -> Result<Vec<(String, i32)>, CudaError> {
        let mut out = Vec::with_capacity(DEEPSEEK_V4_KERNEL_COUNT);
        let mut spilled = Vec::new();
        for f in self.all_functions() {
            let local = f.local_size_bytes()?;
            if local != 0 {
                let regs = f.num_regs().unwrap_or(-1);
                spilled.push(format!("{}(local={}B,regs={})", f.name(), local, regs));
            }
            out.push((f.name().to_string(), local));
        }
        if !spilled.is_empty() {
            return Err(CudaError::Unsupported(format!(
                "deepseek_v4 kernels spilled to local memory: {}",
                spilled.join(", ")
            )));
        }
        Ok(out)
    }

    pub fn launch_had128_mul_f16(
        &self,
        stream: CuStream,
        p: Ds41Had128MulParams,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 || p.k_dim == 0 {
            return Ok(());
        }
        if !p.k_dim.is_multiple_of(128) {
            return Err(CudaError::InvalidArg(format!(
                "ds41_had128_mul_f16 k_dim {} must be divisible by 128",
                p.k_dim
            )));
        }
        let grid_x = p.k_dim.div_ceil(1024);
        self.had128_mul_f16.launch(
            stream,
            (grid_x, p.num_tokens, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.x),
                KernelArg::Ptr(p.suh),
                KernelArg::Ptr(p.out),
                KernelArg::U32(p.num_tokens),
                KernelArg::U32(p.k_dim),
                KernelArg::U32(u32::from(p.x_is_f16)),
            ],
        )
    }

    pub fn launch_exl3_mul1_gemv(
        &self,
        stream: CuStream,
        p: Ds41Exl3Mul1GemvParams,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 || p.k_dim == 0 || p.n_dim == 0 {
            return Ok(());
        }
        if !p.k_dim.is_multiple_of(128) || !p.n_dim.is_multiple_of(128) {
            return Err(CudaError::InvalidArg(format!(
                "ds41_exl3_mul1_gemv dims ({}, {}) must be multiples of 128",
                p.k_dim, p.n_dim
            )));
        }
        if !matches!(p.k2, 2 | 4 | 5 | 6 | 8 | 10 | 12 | 14 | 16) {
            return Err(CudaError::InvalidArg(format!(
                "ds41_exl3_mul1_gemv unsupported k2={} (expected 2, 4, 5, 6, 8, 10, 12, 14, or 16)",
                p.k2
            )));
        }
        let grid_x = p.n_dim / 128;
        let grid_y = p.num_tokens.div_ceil(8);
        self.exl3_mul1_gemv.launch(
            stream,
            (grid_x, grid_y, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.trellis),
                KernelArg::Ptr(p.x),
                KernelArg::Ptr(p.suh),
                KernelArg::Ptr(p.svh),
                KernelArg::Ptr(p.y),
                KernelArg::U32(p.k_dim),
                KernelArg::U32(p.n_dim),
                KernelArg::U32(p.num_tokens),
                KernelArg::U32(p.k2),
            ],
        )
    }

    pub fn launch_dspark_build_groups(
        &self,
        stream: CuStream,
        p: Ds41DSparkBuildGroupsParams,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 || p.top_k == 0 {
            return Ok(());
        }
        if p.num_experts == 0 || p.num_experts > 512 {
            return Err(CudaError::InvalidArg(format!(
                "ds41_dspark_build_groups num_experts {} must be in 1..=512",
                p.num_experts
            )));
        }
        let grid_x = if p.out_to_zero.is_some() && p.out_zero_floats > 0 {
            p.out_zero_floats.div_ceil(1024).clamp(1, 256)
        } else {
            1
        };
        self.dspark_build_groups.launch(
            stream,
            (grid_x, 1, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.top_ids),
                KernelArg::Ptr(p.top_weights.unwrap_or(0)),
                KernelArg::Ptr(p.expert_ptrs.unwrap_or(0)),
                KernelArg::Ptr(p.rate_buckets.unwrap_or(0)),
                KernelArg::Ptr(p.grp_ptr_out),
                KernelArg::Ptr(p.grp_eid_out.unwrap_or(0)),
                KernelArg::Ptr(p.grp_bucket_out.unwrap_or(0)),
                KernelArg::Ptr(p.grp_start_out),
                KernelArg::Ptr(p.n_groups_out),
                KernelArg::Ptr(p.ent_tok_out),
                KernelArg::Ptr(p.ent_weights_out.unwrap_or(0)),
                KernelArg::Ptr(p.out_to_zero.unwrap_or(0)),
                KernelArg::U32(p.num_tokens),
                KernelArg::U32(p.top_k),
                KernelArg::U32(p.num_experts),
                KernelArg::U32(p.out_zero_floats),
            ],
        )
    }

    pub fn launch_exl3_grouped_gu_swiglu_gemv(
        &self,
        stream: CuStream,
        p: Ds41Exl3GroupedGuSwigluParams,
    ) -> Result<(), CudaError> {
        if p.max_groups == 0 || p.n_embd == 0 || p.n_ff == 0 {
            return Ok(());
        }
        if !p.n_embd.is_multiple_of(128) || !p.n_ff.is_multiple_of(128) {
            return Err(CudaError::InvalidArg(format!(
                "ds41_exl3_grouped_gu_swiglu_gemv dims ({}, {}) must be multiples of 128",
                p.n_embd, p.n_ff
            )));
        }
        let grid_x = p.n_ff / 128;
        let grid_y = p.max_groups.min(512);
        self.exl3_grouped_gu_swiglu_gemv.launch(
            stream,
            (grid_x, grid_y, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.rate_descs),
                KernelArg::Ptr(p.expert_ptrs.unwrap_or(0)),
                KernelArg::Ptr(p.rate_buckets.unwrap_or(0)),
                KernelArg::Ptr(p.grp_ptr.unwrap_or(0)),
                KernelArg::Ptr(p.grp_eid.unwrap_or(0)),
                KernelArg::Ptr(p.grp_bucket.unwrap_or(0)),
                KernelArg::Ptr(p.grp_start),
                KernelArg::Ptr(p.n_groups_ptr.unwrap_or(0)),
                KernelArg::Ptr(p.ent_tok.unwrap_or(0)),
                KernelArg::Ptr(p.ent_dst.unwrap_or(0)),
                KernelArg::Ptr(p.x),
                KernelArg::Ptr(p.inter_out),
                KernelArg::U32(p.n_embd),
                KernelArg::U32(p.n_ff),
                KernelArg::U32(p.num_experts),
                KernelArg::U32(p.num_rate_descs),
                KernelArg::U32(p.max_groups),
                KernelArg::F32(p.swiglu_limit),
            ],
        )
    }

    pub fn launch_exl3_grouped_down_accum_gemv(
        &self,
        stream: CuStream,
        p: Ds41Exl3GroupedDownParams,
    ) -> Result<(), CudaError> {
        if p.max_groups == 0 || p.n_embd == 0 || p.n_ff == 0 {
            return Ok(());
        }
        if !p.n_embd.is_multiple_of(128) || !p.n_ff.is_multiple_of(128) {
            return Err(CudaError::InvalidArg(format!(
                "ds41_exl3_grouped_down_accum_gemv dims ({}, {}) must be multiples of 128",
                p.n_embd, p.n_ff
            )));
        }
        let grid_x = p.n_embd / 128;
        let grid_y = p.max_groups.min(512);
        self.exl3_grouped_down_accum_gemv.launch(
            stream,
            (grid_x, grid_y, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.rate_descs),
                KernelArg::Ptr(p.expert_ptrs.unwrap_or(0)),
                KernelArg::Ptr(p.rate_buckets.unwrap_or(0)),
                KernelArg::Ptr(p.grp_ptr.unwrap_or(0)),
                KernelArg::Ptr(p.grp_eid.unwrap_or(0)),
                KernelArg::Ptr(p.grp_bucket.unwrap_or(0)),
                KernelArg::Ptr(p.grp_start),
                KernelArg::Ptr(p.n_groups_ptr.unwrap_or(0)),
                KernelArg::Ptr(p.ent_src.unwrap_or(0)),
                KernelArg::Ptr(p.ent_tok.unwrap_or(0)),
                KernelArg::Ptr(p.ent_weights.unwrap_or(0)),
                KernelArg::Ptr(p.inter_in),
                KernelArg::Ptr(p.out),
                KernelArg::U32(p.n_embd),
                KernelArg::U32(p.n_ff),
                KernelArg::U32(p.num_experts),
                KernelArg::U32(p.num_rate_descs),
                KernelArg::U32(p.max_groups),
                KernelArg::U32(u32::from(p.atomic_accum)),
            ],
        )
    }

    pub fn launch_exl3_grouped_tc_gu_swiglu_gemm(
        &self,
        stream: CuStream,
        p: Ds41Exl3GroupedGuSwigluParams,
    ) -> Result<(), CudaError> {
        if p.max_groups == 0 || p.n_embd == 0 || p.n_ff == 0 {
            return Ok(());
        }
        if !p.n_embd.is_multiple_of(128) || !p.n_ff.is_multiple_of(128) {
            return Err(CudaError::InvalidArg(format!(
                "ds41_exl3_grouped_tc_gu_swiglu_gemm dims ({}, {}) must be multiples of 128",
                p.n_embd, p.n_ff
            )));
        }
        let max_ent = p.max_entries_per_group.max(1);
        let grid_x = max_ent.div_ceil(32).clamp(1, 64);
        let grid_y = p.n_ff / 128;
        let grid_z = p.max_groups.min(512);
        self.exl3_grouped_tc_gu_swiglu_gemm.launch(
            stream,
            (grid_x, grid_y, grid_z),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.rate_descs),
                KernelArg::Ptr(p.expert_ptrs.unwrap_or(0)),
                KernelArg::Ptr(p.rate_buckets.unwrap_or(0)),
                KernelArg::Ptr(p.grp_ptr.unwrap_or(0)),
                KernelArg::Ptr(p.grp_eid.unwrap_or(0)),
                KernelArg::Ptr(p.grp_bucket.unwrap_or(0)),
                KernelArg::Ptr(p.grp_start),
                KernelArg::Ptr(p.n_groups_ptr.unwrap_or(0)),
                KernelArg::Ptr(p.ent_tok.unwrap_or(0)),
                KernelArg::Ptr(p.ent_dst.unwrap_or(0)),
                KernelArg::Ptr(p.x),
                KernelArg::Ptr(p.inter_out),
                KernelArg::U32(p.n_embd),
                KernelArg::U32(p.n_ff),
                KernelArg::U32(p.num_experts),
                KernelArg::U32(p.num_rate_descs),
                KernelArg::U32(p.max_groups),
                KernelArg::F32(p.swiglu_limit),
            ],
        )
    }

    pub fn launch_exl3_grouped_tc_down_gemm(
        &self,
        stream: CuStream,
        p: Ds41Exl3GroupedDownParams,
    ) -> Result<(), CudaError> {
        if p.max_groups == 0 || p.n_embd == 0 || p.n_ff == 0 {
            return Ok(());
        }
        if !p.n_embd.is_multiple_of(128) || !p.n_ff.is_multiple_of(128) {
            return Err(CudaError::InvalidArg(format!(
                "ds41_exl3_grouped_tc_down_gemm dims ({}, {}) must be multiples of 128",
                p.n_embd, p.n_ff
            )));
        }
        let max_ent = p.max_entries_per_group.max(1);
        let grid_x = max_ent.div_ceil(32).clamp(1, 64);
        let grid_y = p.n_embd / 128;
        let grid_z = p.max_groups.min(512);
        self.exl3_grouped_tc_down_gemm.launch(
            stream,
            (grid_x, grid_y, grid_z),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.rate_descs),
                KernelArg::Ptr(p.expert_ptrs.unwrap_or(0)),
                KernelArg::Ptr(p.rate_buckets.unwrap_or(0)),
                KernelArg::Ptr(p.grp_ptr.unwrap_or(0)),
                KernelArg::Ptr(p.grp_eid.unwrap_or(0)),
                KernelArg::Ptr(p.grp_bucket.unwrap_or(0)),
                KernelArg::Ptr(p.grp_start),
                KernelArg::Ptr(p.n_groups_ptr.unwrap_or(0)),
                KernelArg::Ptr(p.ent_src.unwrap_or(0)),
                KernelArg::Ptr(p.ent_tok.unwrap_or(0)),
                KernelArg::Ptr(p.ent_weights.unwrap_or(0)),
                KernelArg::Ptr(p.inter_in),
                KernelArg::Ptr(p.out),
                KernelArg::U32(p.n_embd),
                KernelArg::U32(p.n_ff),
                KernelArg::U32(p.num_experts),
                KernelArg::U32(p.num_rate_descs),
                KernelArg::U32(p.max_groups),
                KernelArg::U32(u32::from(p.atomic_accum)),
            ],
        )
    }

    pub fn launch_dspark_exl3_moe_fused(
        &self,
        stream: CuStream,
        p: Ds41DSparkExl3MoeFusedParams,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 || p.top_k == 0 {
            return Ok(());
        }
        let max_entries = (p.num_tokens as usize) * (p.top_k as usize);
        let max_groups = max_entries.min(p.num_experts as usize);
        let needed = ds41_dspark_moe_scratch_bytes(max_entries, max_groups, p.n_ff as usize);
        if p.scratch_bytes < needed {
            return Err(CudaError::InvalidArg(format!(
                "ds41_dspark_exl3_moe_fused scratch {}B < required {needed}B",
                p.scratch_bytes
            )));
        }
        let a256 = |x: usize| (x + 255) & !255usize;
        let mut cur = p.scratch;
        let grp_ptr = cur;
        cur += a256(max_groups * 8) as u64;
        let grp_eid = cur;
        cur += a256(max_groups * 4) as u64;
        let grp_bkt = cur;
        cur += a256(max_groups) as u64;
        let grp_start = cur;
        cur += a256((max_groups + 1) * 4) as u64;
        let n_groups = cur;
        cur += 256;
        let ent_tok = cur;
        cur += a256(max_entries * 4) as u64;
        let ent_wts = cur;
        cur += a256(max_entries * 4) as u64;
        let inter = cur;

        self.launch_dspark_build_groups(
            stream,
            Ds41DSparkBuildGroupsParams {
                top_ids: p.top_ids,
                top_weights: Some(p.top_weights),
                expert_ptrs: Some(p.expert_ptrs),
                rate_buckets: Some(p.rate_buckets),
                grp_ptr_out: grp_ptr,
                grp_eid_out: Some(grp_eid),
                grp_bucket_out: Some(grp_bkt),
                grp_start_out: grp_start,
                n_groups_out: n_groups,
                ent_tok_out: ent_tok,
                ent_weights_out: Some(ent_wts),
                out_to_zero: Some(p.out),
                num_tokens: p.num_tokens,
                top_k: p.top_k,
                num_experts: p.num_experts,
                out_zero_floats: p.num_tokens * p.n_embd,
            },
        )?;

        let gu_params = Ds41Exl3GroupedGuSwigluParams {
            rate_descs: p.rate_descs,
            expert_ptrs: Some(p.expert_ptrs),
            rate_buckets: Some(p.rate_buckets),
            grp_ptr: Some(grp_ptr),
            grp_eid: Some(grp_eid),
            grp_bucket: Some(grp_bkt),
            grp_start,
            n_groups_ptr: Some(n_groups),
            ent_tok: Some(ent_tok),
            ent_dst: None,
            x: p.x,
            inter_out: inter,
            n_embd: p.n_embd,
            n_ff: p.n_ff,
            num_experts: p.num_experts,
            num_rate_descs: p.num_rate_descs,
            max_groups: max_groups as u32,
            max_entries_per_group: p.num_tokens,
            swiglu_limit: p.swiglu_limit,
        };
        let down_params = Ds41Exl3GroupedDownParams {
            rate_descs: p.rate_descs,
            expert_ptrs: Some(p.expert_ptrs),
            rate_buckets: Some(p.rate_buckets),
            grp_ptr: Some(grp_ptr),
            grp_eid: Some(grp_eid),
            grp_bucket: Some(grp_bkt),
            grp_start,
            n_groups_ptr: Some(n_groups),
            ent_src: None,
            ent_tok: Some(ent_tok),
            ent_weights: Some(ent_wts),
            inter_in: inter,
            out: p.out,
            n_embd: p.n_embd,
            n_ff: p.n_ff,
            num_experts: p.num_experts,
            num_rate_descs: p.num_rate_descs,
            max_groups: max_groups as u32,
            max_entries_per_group: p.num_tokens,
            atomic_accum: true,
        };

        if p.num_tokens > 16 {
            self.launch_exl3_grouped_tc_gu_swiglu_gemm(stream, gu_params)?;
            self.launch_exl3_grouped_tc_down_gemm(stream, down_params)
        } else {
            self.launch_exl3_grouped_gu_swiglu_gemv(stream, gu_params)?;
            self.launch_exl3_grouped_down_accum_gemv(stream, down_params)
        }
    }

    pub fn launch_clamped_swiglu_f32(
        &self,
        stream: CuStream,
        p: Ds41ClampedSwigluParams,
    ) -> Result<(), CudaError> {
        if p.n == 0 {
            return Ok(());
        }
        let grid_x = p.n.div_ceil(256);
        self.clamped_swiglu_f32.launch(
            stream,
            (grid_x, 1, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.gate),
                KernelArg::Ptr(p.up),
                KernelArg::Ptr(p.out),
                KernelArg::U32(p.n),
                KernelArg::F32(p.limit),
            ],
        )
    }

    pub fn launch_hc_mix_sinkhorn_f32(
        &self,
        stream: CuStream,
        p: Ds41HcMixSinkhornParams,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 {
            return Ok(());
        }
        if p.hc_iters == 0 {
            return Err(CudaError::InvalidArg(
                "ds41_hc_mix_sinkhorn_f32 hc_iters must be >= 1".into(),
            ));
        }
        let grid_x = if p.x_state.is_some() {
            p.hidden_size.div_ceil(256).max(1)
        } else {
            1
        };
        self.hc_mix_sinkhorn_f32.launch(
            stream,
            (grid_x, p.num_tokens, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.mixes),
                KernelArg::Ptr(p.hc_scale),
                KernelArg::Ptr(p.hc_base),
                KernelArg::Ptr(p.x_state.unwrap_or(0)),
                KernelArg::Ptr(p.pre_override.unwrap_or(0)),
                KernelArg::Ptr(p.sublayer_out.unwrap_or(0)),
                KernelArg::Ptr(p.hc_pre_out.unwrap_or(0)),
                KernelArg::Ptr(p.hc_post_out.unwrap_or(0)),
                KernelArg::Ptr(p.hc_comb_out.unwrap_or(0)),
                KernelArg::Ptr(p.x_collapsed_out.unwrap_or(0)),
                KernelArg::Ptr(p.x_state_out.unwrap_or(0)),
                KernelArg::U32(p.num_tokens),
                KernelArg::U32(p.hidden_size),
                KernelArg::U32(p.hc_iters),
                KernelArg::F32(p.hc_eps),
            ],
        )
    }

    pub fn launch_hc_pre_f32(&self, stream: CuStream, p: Ds41HcPreParams) -> Result<(), CudaError> {
        if p.num_tokens == 0 || p.hidden_size == 0 {
            return Ok(());
        }
        if p.hc_count == 0 || p.hc_count > 8 {
            return Err(CudaError::InvalidArg(format!(
                "ds41_hc_pre_f32 invalid hc_count {}",
                p.hc_count
            )));
        }
        let grid_x = p.hidden_size.div_ceil(256);
        self.hc_pre_f32.launch(
            stream,
            (grid_x, p.num_tokens, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.x_state),
                KernelArg::Ptr(p.hc_pre),
                KernelArg::Ptr(p.x_collapsed_out),
                KernelArg::U32(p.num_tokens),
                KernelArg::U32(p.hidden_size),
                KernelArg::U32(p.hc_count),
            ],
        )
    }

    pub fn launch_hc_post_f32(
        &self,
        stream: CuStream,
        p: Ds41HcPostParams,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 || p.hidden_size == 0 {
            return Ok(());
        }
        if p.hc_count == 0 || p.hc_count > 8 {
            return Err(CudaError::InvalidArg(format!(
                "ds41_hc_post_f32 invalid hc_count {}",
                p.hc_count
            )));
        }
        let grid_x = p.hidden_size.div_ceil(256);
        self.hc_post_f32.launch(
            stream,
            (grid_x, p.num_tokens, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.delta),
                KernelArg::Ptr(p.x_state),
                KernelArg::Ptr(p.hc_post),
                KernelArg::Ptr(p.hc_comb),
                KernelArg::Ptr(p.x_out),
                KernelArg::U32(p.num_tokens),
                KernelArg::U32(p.hidden_size),
                KernelArg::U32(p.hc_count),
            ],
        )
    }

    pub fn launch_rope_tail64_normal_f32(
        &self,
        stream: CuStream,
        p: Ds41RopeTail64Params,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 || p.num_heads == 0 {
            return Ok(());
        }
        if p.head_dim < 64 {
            return Err(CudaError::InvalidArg(format!(
                "ds41_rope_tail64_normal_f32 head_dim {} must be >= 64",
                p.head_dim
            )));
        }
        let (inv_freq_step, freq_scale, corr_low, corr_high, ext_factor, mscale) =
            ds41_rope_params_for_ratio(p.ratio, p.rope_theta, p.yarn)?;
        self.rope_tail64_normal_f32.launch(
            stream,
            (p.num_heads, p.num_tokens, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.src),
                KernelArg::Ptr(p.dst),
                KernelArg::Ptr(p.positions.unwrap_or(0)),
                KernelArg::U32(p.num_tokens),
                KernelArg::U32(p.num_heads),
                KernelArg::U32(p.head_dim),
                KernelArg::I32(p.pos_offset),
                KernelArg::U32(u32::from(p.inverse)),
                KernelArg::F64(inv_freq_step),
                KernelArg::F32(freq_scale),
                KernelArg::F32(corr_low),
                KernelArg::F32(corr_high),
                KernelArg::F32(ext_factor),
                KernelArg::F32(mscale),
            ],
        )
    }

    pub fn launch_fake_quant_fp8_pow2_32_f32(
        &self,
        stream: CuStream,
        p: Ds41FakeQuantFp8Pow2Params,
    ) -> Result<(), CudaError> {
        if p.n == 0 {
            return Ok(());
        }
        if !p.n.is_multiple_of(32) {
            return Err(CudaError::InvalidArg(format!(
                "ds41_fake_quant_fp8_pow2_32_f32 length {} must be divisible by 32",
                p.n
            )));
        }
        let grid_x = p.n.div_ceil(256);
        self.fake_quant_fp8_pow2_32_f32.launch(
            stream,
            (grid_x, 1, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.src),
                KernelArg::Ptr(p.dst),
                KernelArg::U32(p.n),
            ],
        )
    }

    pub fn launch_fake_quant_fp4_e4m3_16_f32(
        &self,
        stream: CuStream,
        p: Ds41FakeQuantFp4Params,
    ) -> Result<(), CudaError> {
        if p.n == 0 {
            return Ok(());
        }
        if !p.n.is_multiple_of(16) {
            return Err(CudaError::InvalidArg(format!(
                "ds41_fake_quant_fp4_e4m3_16_f32 length {} must be divisible by 16",
                p.n
            )));
        }
        let grid_x = p.n.div_ceil(256);
        self.fake_quant_fp4_e4m3_16_f32.launch(
            stream,
            (grid_x, 1, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.src),
                KernelArg::Ptr(p.dst),
                KernelArg::U32(p.n),
            ],
        )
    }

    pub fn launch_fake_quant_fp4_pow2_32_f32(
        &self,
        stream: CuStream,
        p: Ds41FakeQuantFp4Params,
    ) -> Result<(), CudaError> {
        if p.n == 0 {
            return Ok(());
        }
        if !p.n.is_multiple_of(32) {
            return Err(CudaError::InvalidArg(format!(
                "ds41_fake_quant_fp4_pow2_32_f32 length {} must be divisible by 32",
                p.n
            )));
        }
        let grid_x = p.n.div_ceil(256);
        self.fake_quant_fp4_pow2_32_f32.launch(
            stream,
            (grid_x, 1, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.src),
                KernelArg::Ptr(p.dst),
                KernelArg::U32(p.n),
            ],
        )
    }

    pub fn launch_kv_pack_nvfp4_scatter(
        &self,
        stream: CuStream,
        p: Ds41KvPackScatterParams,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 || p.row_dim == 0 {
            return Ok(());
        }
        if !p.row_dim.is_multiple_of(16) {
            return Err(CudaError::InvalidArg(format!(
                "ds41_kv_pack_nvfp4_scatter row_dim {} must be divisible by 16",
                p.row_dim
            )));
        }
        let grid_x = p.row_dim.div_ceil(256);
        self.kv_pack_nvfp4_scatter.launch(
            stream,
            (grid_x, p.num_tokens, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.src),
                KernelArg::Ptr(p.dst_cache),
                KernelArg::Ptr(p.block_table.unwrap_or(0)),
                KernelArg::Ptr(p.cslots.unwrap_or(0)),
                KernelArg::U32(p.num_tokens),
                KernelArg::U32(p.row_dim),
                KernelArg::U32(p.page_size),
                KernelArg::I32(p.slot_offset),
            ],
        )
    }

    pub fn launch_idxk_pack_mxfp4_scatter(
        &self,
        stream: CuStream,
        p: Ds41KvPackScatterParams,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 || p.row_dim == 0 {
            return Ok(());
        }
        if !p.row_dim.is_multiple_of(32) {
            return Err(CudaError::InvalidArg(format!(
                "ds41_idxk_pack_mxfp4_scatter row_dim {} must be divisible by 32",
                p.row_dim
            )));
        }
        let grid_x = p.row_dim.div_ceil(256);
        self.idxk_pack_mxfp4_scatter.launch(
            stream,
            (grid_x, p.num_tokens, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.src),
                KernelArg::Ptr(p.dst_cache),
                KernelArg::Ptr(p.block_table.unwrap_or(0)),
                KernelArg::Ptr(p.cslots.unwrap_or(0)),
                KernelArg::U32(p.num_tokens),
                KernelArg::U32(p.row_dim),
                KernelArg::U32(p.page_size),
                KernelArg::I32(p.slot_offset),
            ],
        )
    }

    pub fn launch_swa_ring_write_bf16(
        &self,
        stream: CuStream,
        p: Ds41SwaRingWriteBf16Params,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 || p.d_head == 0 {
            return Ok(());
        }
        if p.raw_cap == 0 || !p.d_head.is_multiple_of(32) {
            return Err(CudaError::InvalidArg(format!(
                "ds41_swa_ring_write_bf16 invalid raw_cap={} d_head={}",
                p.raw_cap, p.d_head
            )));
        }
        let grid_x = p.d_head.div_ceil(256);
        self.swa_ring_write_bf16.launch(
            stream,
            (grid_x, p.num_tokens, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.kv_in),
                KernelArg::Ptr(p.positions.unwrap_or(0)),
                KernelArg::Ptr(p.swa_ring),
                KernelArg::Ptr(p.swa_ring_pos.unwrap_or(0)),
                KernelArg::Ptr(p.kv_fq_out.unwrap_or(0)),
                KernelArg::U32(p.num_tokens),
                KernelArg::U32(p.d_head),
                KernelArg::U32(p.raw_cap),
                KernelArg::I32(p.pos_offset),
                KernelArg::U32(u32::from(p.apply_fp8_fake_quant)),
            ],
        )
    }

    pub fn launch_kv_compress_pool2_f32(
        &self,
        stream: CuStream,
        p: Ds41KvCompressPool2Params,
    ) -> Result<(), CudaError> {
        self.launch_kv_compress_pool2_with_hist_f32(
            stream,
            Ds41KvCompressPool2WithHistParams {
                st_kv: p.st_kv,
                st_sc: p.st_sc,
                cur_kv: p.cur_kv,
                cur_sc: p.cur_sc,
                latent_out: p.latent_out,
                positions_ptr: None,
                hist_kv: None,
                hist_sc: None,
                num_tokens: p.num_tokens,
                d_head: p.d_head,
                pos0: p.pos0,
                hist_cap: 0,
            },
        )
    }

    pub fn launch_kv_compress_pool2_with_hist_f32(
        &self,
        stream: CuStream,
        p: Ds41KvCompressPool2WithHistParams,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 || p.d_head == 0 {
            return Ok(());
        }
        if p.positions_ptr.is_none() && p.pos0 < 0 {
            return Err(CudaError::InvalidArg(format!(
                "ds41_kv_compress_pool2_f32 pos0 {} must be >= 0",
                p.pos0
            )));
        }
        let grid_x = p.d_head.div_ceil(256);
        self.kv_compress_pool2_f32.launch(
            stream,
            (grid_x, 1, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.st_kv),
                KernelArg::Ptr(p.st_sc),
                KernelArg::Ptr(p.cur_kv),
                KernelArg::Ptr(p.cur_sc),
                KernelArg::Ptr(p.latent_out),
                KernelArg::Ptr(p.positions_ptr.unwrap_or(0)),
                KernelArg::Ptr(p.hist_kv.unwrap_or(0)),
                KernelArg::Ptr(p.hist_sc.unwrap_or(0)),
                KernelArg::U32(p.num_tokens),
                KernelArg::U32(p.d_head),
                KernelArg::I32(p.pos0),
                KernelArg::U32(p.hist_cap),
            ],
        )
    }

    pub fn launch_lightning_indexer_scores_mxfp4(
        &self,
        stream: CuStream,
        p: Ds41LightningIndexerScoresParams,
    ) -> Result<(), CudaError> {
        if p.q_count == 0 || p.gcap == 0 {
            return Ok(());
        }
        if p.n_heads == 0 || p.n_heads > 64 || p.id_dim == 0 || !p.id_dim.is_multiple_of(32) {
            return Err(CudaError::InvalidArg(format!(
                "ds41_lightning_indexer_scores_mxfp4 invalid n_heads={} id_dim={}",
                p.n_heads, p.id_dim
            )));
        }
        let grid_x = p.gcap.div_ceil(32);
        self.lightning_indexer_scores_mxfp4.launch(
            stream,
            (grid_x, p.q_count, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.iq),
                KernelArg::Ptr(p.iw),
                KernelArg::Ptr(p.idxk_cache),
                KernelArg::Ptr(p.block_table.unwrap_or(0)),
                KernelArg::Ptr(p.nvis.unwrap_or(0)),
                KernelArg::Ptr(p.cand_blocks.unwrap_or(0)),
                KernelArg::Ptr(p.scores_out),
                KernelArg::U32(p.q_count),
                KernelArg::U32(p.gcap),
                KernelArg::U32(p.n_heads),
                KernelArg::U32(p.id_dim),
                KernelArg::U32(p.page_size),
                KernelArg::U32(p.cand_k),
                KernelArg::U32(p.cand_block_size),
                KernelArg::F32(p.weight_scale),
            ],
        )
    }

    pub fn launch_cand_block_select(
        &self,
        stream: CuStream,
        p: Ds41CandBlockSelectParams,
    ) -> Result<(), CudaError> {
        if p.q_count == 0 || p.gcap == 0 || p.cb == 0 {
            return Ok(());
        }
        if p.cbs == 0 || p.cb > 2048 {
            return Err(CudaError::InvalidArg(format!(
                "ds41_cand_block_select invalid cbs={} cb={} (cb must be <= 2048)",
                p.cbs, p.cb
            )));
        }
        self.cand_block_select.launch(
            stream,
            (p.q_count, 1, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.scores),
                KernelArg::Ptr(p.nvis.unwrap_or(0)),
                KernelArg::Ptr(p.cand_blocks_out),
                KernelArg::U32(p.q_count),
                KernelArg::U32(p.gcap),
                KernelArg::U32(p.cbs),
                KernelArg::U32(p.cb),
                KernelArg::U32(u32::from(p.sort_ascending)),
            ],
        )
    }

    pub fn launch_indexer_topk_sorted(
        &self,
        stream: CuStream,
        p: Ds41IndexerTopkSortedParams,
    ) -> Result<(), CudaError> {
        if p.q_count == 0 || p.gcap == 0 || p.top_k == 0 {
            return Ok(());
        }
        if p.top_k > 1024 {
            return Err(CudaError::InvalidArg(format!(
                "ds41_indexer_topk_sorted top_k {} exceeds 1024",
                p.top_k
            )));
        }
        self.indexer_topk_sorted.launch(
            stream,
            (p.q_count, 1, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.scores),
                KernelArg::Ptr(p.nvis.unwrap_or(0)),
                KernelArg::Ptr(p.sel_out),
                KernelArg::Ptr(p.selm_out.unwrap_or(0)),
                KernelArg::U32(p.q_count),
                KernelArg::U32(p.gcap),
                KernelArg::U32(p.top_k),
            ],
        )
    }

    pub fn launch_csa_flash_attn_d512_f32(
        &self,
        stream: CuStream,
        p: Ds41CsaFlashAttnD512Params,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 || p.n_head == 0 {
            return Ok(());
        }
        let grid_x = p.n_head.div_ceil(8);
        self.csa_flash_attn_d512_f32.launch(
            stream,
            (grid_x, p.num_tokens, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.q),
                KernelArg::Ptr(p.swa_kv.unwrap_or(0)),
                KernelArg::Ptr(p.swa_indices.unwrap_or(0)),
                KernelArg::U32(p.swa_cap),
                KernelArg::U32(p.swa_len),
                KernelArg::Ptr(p.comp_kv.unwrap_or(0)),
                KernelArg::Ptr(p.comp_indices.unwrap_or(0)),
                KernelArg::U32(p.comp_cap),
                KernelArg::U32(p.comp_topk),
                KernelArg::Ptr(p.attn_sinks.unwrap_or(0)),
                KernelArg::Ptr(p.out),
                KernelArg::U32(p.num_tokens),
                KernelArg::U32(p.n_head),
                KernelArg::F32(p.scale),
            ],
        )
    }

    pub fn launch_csa_flash_attn_d512_mixed(
        &self,
        stream: CuStream,
        p: Ds41CsaFlashAttnD512MixedParams,
    ) -> Result<(), CudaError> {
        if p.q_len == 0 || p.n_head == 0 {
            return Ok(());
        }
        let num_splits = p.num_splits.max(1);
        if num_splits > 32 {
            return Err(CudaError::InvalidArg(format!(
                "ds41_csa_flash_attn_d512_mixed num_splits {num_splits} exceeds 32"
            )));
        }
        let (inv_freq_step, freq_scale, corr_low, corr_high, ext_factor, mscale) =
            if p.apply_inv_rope {
                ds41_rope_params_for_ratio(p.ratio, p.rope_theta, p.yarn)?
            } else {
                (1.0, 1.0, 0.0, 0.0, 0.0, 1.0)
            };

        let (partial_ml, partial_o) = if num_splits > 1 {
            let needed = ds41_csa_splitk_scratch_bytes(
                p.q_len as usize,
                p.n_head as usize,
                num_splits as usize,
            );
            let base = p.splitk_scratch.ok_or_else(|| {
                CudaError::InvalidArg(
                    "ds41_csa_flash_attn_d512_mixed num_splits > 1 requires splitk_scratch".into(),
                )
            })?;
            if p.splitk_scratch_bytes < needed {
                return Err(CudaError::InvalidArg(format!(
                    "ds41_csa_flash_attn_d512_mixed splitk_scratch {}B < required {needed}B",
                    p.splitk_scratch_bytes
                )));
            }
            let a256 = |x: usize| (x + 255) & !255usize;
            let slots = (p.q_len as usize) * (p.n_head as usize) * (num_splits as usize);
            let ml_bytes = a256(slots * 2 * 4);
            (base, base + ml_bytes as u64)
        } else {
            (0, 0)
        };

        let grid_x = p.n_head.div_ceil(8);
        self.csa_flash_attn_d512_mixed.launch(
            stream,
            (grid_x, p.q_len, num_splits),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.q),
                KernelArg::Ptr(p.q_positions.unwrap_or(0)),
                KernelArg::Ptr(p.swa_ring_bf16.unwrap_or(0)),
                KernelArg::Ptr(p.swa_ring_pos.unwrap_or(0)),
                KernelArg::Ptr(p.cur_kv_f32.unwrap_or(0)),
                KernelArg::Ptr(p.comp_kv_nvfp4.unwrap_or(0)),
                KernelArg::Ptr(p.block_table.unwrap_or(0)),
                KernelArg::Ptr(p.comp_indices.unwrap_or(0)),
                KernelArg::Ptr(p.comp_mask.unwrap_or(0)),
                KernelArg::Ptr(p.comp_nvis.unwrap_or(0)),
                KernelArg::Ptr(p.attn_sinks.unwrap_or(0)),
                KernelArg::Ptr(partial_ml),
                KernelArg::Ptr(partial_o),
                KernelArg::Ptr(p.out),
                KernelArg::U32(p.q_len),
                KernelArg::U32(p.n_head),
                KernelArg::U32(p.raw_cap),
                KernelArg::U32(p.swa_window),
                KernelArg::U32(p.page_size),
                KernelArg::U32(p.comp_cap),
                KernelArg::U32(p.comp_topk),
                KernelArg::U32(num_splits),
                KernelArg::I32(p.pos_offset),
                KernelArg::I32(p.cur_kv_pos0),
                KernelArg::F32(p.scale),
                KernelArg::U32(u32::from(p.apply_inv_rope)),
                KernelArg::F64(inv_freq_step),
                KernelArg::F32(freq_scale),
                KernelArg::F32(corr_low),
                KernelArg::F32(corr_high),
                KernelArg::F32(ext_factor),
                KernelArg::F32(mscale),
                KernelArg::U32(u32::from(p.bidir_block)),
            ],
        )?;

        if num_splits > 1 {
            self.csa_flash_attn_d512_splitk_reduce.launch(
                stream,
                (grid_x, p.q_len, 1),
                (256, 1, 1),
                0,
                &[
                    KernelArg::Ptr(partial_ml),
                    KernelArg::Ptr(partial_o),
                    KernelArg::Ptr(p.attn_sinks.unwrap_or(0)),
                    KernelArg::Ptr(p.q_positions.unwrap_or(0)),
                    KernelArg::Ptr(p.out),
                    KernelArg::U32(p.q_len),
                    KernelArg::U32(p.n_head),
                    KernelArg::U32(num_splits),
                    KernelArg::I32(p.pos_offset),
                    KernelArg::U32(u32::from(p.apply_inv_rope)),
                    KernelArg::F64(inv_freq_step),
                    KernelArg::F32(freq_scale),
                    KernelArg::F32(corr_low),
                    KernelArg::F32(corr_high),
                    KernelArg::F32(ext_factor),
                    KernelArg::F32(mscale),
                ],
            )?;
        }
        Ok(())
    }

    pub fn launch_grouped_wo_a(
        &self,
        stream: CuStream,
        p: Ds41GroupedWoAParams,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 || p.o_groups == 0 || p.ogd == 0 || p.o_lora == 0 {
            return Ok(());
        }
        let grid = (p.o_lora.div_ceil(8), p.o_groups, p.num_tokens.div_ceil(8));
        match p.w_format {
            Ds41DenseWeightFormat::Q8_0 => {
                if !p.ogd.is_multiple_of(32) {
                    return Err(CudaError::InvalidArg(format!(
                        "ds41_grouped_wo_a_q8_0 ogd {} must be divisible by 32",
                        p.ogd
                    )));
                }
                self.grouped_wo_a_q8_0.launch(
                    stream,
                    grid,
                    (256, 1, 1),
                    0,
                    &[
                        KernelArg::Ptr(p.o_in),
                        KernelArg::Ptr(p.wo_a),
                        KernelArg::Ptr(p.oa_out),
                        KernelArg::U32(p.num_tokens),
                        KernelArg::U32(p.o_groups),
                        KernelArg::U32(p.ogd),
                        KernelArg::U32(p.o_lora),
                        KernelArg::U32(u32::from(p.attn_o_fp8)),
                    ],
                )
            }
            Ds41DenseWeightFormat::Q6K => {
                if !p.ogd.is_multiple_of(256) {
                    return Err(CudaError::InvalidArg(format!(
                        "ds41_grouped_wo_a_q6_k ogd {} must be divisible by 256",
                        p.ogd
                    )));
                }
                self.grouped_wo_a_q6_k.launch(
                    stream,
                    grid,
                    (256, 1, 1),
                    0,
                    &[
                        KernelArg::Ptr(p.o_in),
                        KernelArg::Ptr(p.wo_a),
                        KernelArg::Ptr(p.oa_out),
                        KernelArg::U32(p.num_tokens),
                        KernelArg::U32(p.o_groups),
                        KernelArg::U32(p.ogd),
                        KernelArg::U32(p.o_lora),
                        KernelArg::U32(u32::from(p.attn_o_fp8)),
                    ],
                )
            }
            Ds41DenseWeightFormat::F32
            | Ds41DenseWeightFormat::Bf16
            | Ds41DenseWeightFormat::F16 => {
                if !p.ogd.is_multiple_of(32) {
                    return Err(CudaError::InvalidArg(format!(
                        "ds41_grouped_wo_a_f16 ogd {} must be divisible by 32",
                        p.ogd
                    )));
                }
                let code = match p.w_format {
                    Ds41DenseWeightFormat::F32 => 0u32,
                    Ds41DenseWeightFormat::Bf16 => 1u32,
                    Ds41DenseWeightFormat::F16 => 2u32,
                    _ => unreachable!(),
                };
                self.grouped_wo_a_f16.launch(
                    stream,
                    grid,
                    (256, 1, 1),
                    0,
                    &[
                        KernelArg::Ptr(p.o_in),
                        KernelArg::Ptr(p.wo_a),
                        KernelArg::Ptr(p.oa_out),
                        KernelArg::U32(p.num_tokens),
                        KernelArg::U32(p.o_groups),
                        KernelArg::U32(p.ogd),
                        KernelArg::U32(p.o_lora),
                        KernelArg::U32(u32::from(p.attn_o_fp8)),
                        KernelArg::U32(code),
                    ],
                )
            }
        }
    }

    pub fn launch_rms_norm_f32(
        &self,
        stream: CuStream,
        p: Ds41RmsNormParams,
    ) -> Result<(), CudaError> {
        if p.rows == 0 || p.hidden_size == 0 {
            return Ok(());
        }
        let w_code = if p.weight.is_some() {
            ds41_float_dtype_code(p.w_dtype)?
        } else {
            0
        };
        self.rms_norm_f32.launch(
            stream,
            (p.rows, 1, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.x),
                KernelArg::Ptr(p.weight.unwrap_or(0)),
                KernelArg::Ptr(p.out),
                KernelArg::U32(p.rows),
                KernelArg::U32(p.hidden_size),
                KernelArg::U32(w_code),
                KernelArg::F32(p.eps),
            ],
        )
    }

    pub fn launch_dense_lora_add_f32(
        &self,
        stream: CuStream,
        p: Ds41DenseLoraAddParams,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 || p.rank == 0 || p.scale == 0.0 {
            return Ok(());
        }
        if p.rank > 64 || p.in_features == 0 || p.out_features == 0 {
            return Err(CudaError::InvalidArg(format!(
                "ds41_dense_lora_add_f32 invalid rank={} in={} out={}",
                p.rank, p.in_features, p.out_features
            )));
        }
        let max_ctas = self.sm_count.saturating_mul(2).clamp(32, 256);
        let max_tiles = p.out_features.div_ceil(256).clamp(1, max_ctas);
        let grid_x = if p.num_tokens >= max_ctas {
            1
        } else {
            (max_ctas / p.num_tokens).clamp(1, max_tiles)
        };
        self.dense_lora_add_f32.launch(
            stream,
            (grid_x, p.num_tokens, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.x),
                KernelArg::Ptr(p.lora_a),
                KernelArg::Ptr(p.lora_b),
                KernelArg::Ptr(p.y),
                KernelArg::U32(p.num_tokens),
                KernelArg::U32(p.in_features),
                KernelArg::U32(p.out_features),
                KernelArg::U32(p.rank),
                KernelArg::F32(p.scale),
            ],
        )
    }

    pub fn launch_dspark_markov_conf_step(
        &self,
        stream: CuStream,
        p: Ds41DSparkMarkovConfStepParams,
    ) -> Result<(), CudaError> {
        if p.vocab_size == 0 {
            return Ok(());
        }
        if p.markov_dim == 0 || p.markov_dim > 512 || !p.markov_dim.is_multiple_of(32) {
            return Err(CudaError::InvalidArg(format!(
                "ds41_dspark_markov_conf_step markov_dim {} must be in 32..=512 and divisible by 32",
                p.markov_dim
            )));
        }
        let w1_code = ds41_markov_format_code(p.w1_format)?;
        let w2_code = ds41_markov_format_code(p.w2_format)?;
        let (grid_x, partial_ptr, retire_ptr) = if let Some(scr) = p.scratch {
            if p.scratch_bytes < ds41_dspark_markov_scratch_bytes() {
                return Err(CudaError::InvalidArg(format!(
                    "ds41_dspark_markov_conf_step scratch {}B < required {}B",
                    p.scratch_bytes,
                    ds41_dspark_markov_scratch_bytes()
                )));
            }
            let ctas = (p.vocab_size.div_ceil(256)).clamp(1, DS41_MARKOV_CONF_CTAS as u32);
            (ctas, scr, scr + (DS41_MARKOV_CONF_CTAS * 8) as u64)
        } else {
            (1, 0, 0)
        };
        if grid_x > 1 && retire_ptr != 0 {
            self.module
                .runtime()
                .memset_async(retire_ptr, 0, 4, stream)?;
        }

        self.dspark_markov_conf_step.launch(
            stream,
            (grid_x, 1, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.logits),
                KernelArg::Ptr(p.hn.unwrap_or(0)),
                KernelArg::Ptr(p.markov_w1),
                KernelArg::Ptr(p.markov_w2),
                KernelArg::Ptr(p.conf_proj.unwrap_or(0)),
                KernelArg::Ptr(p.prev_tok_ptr.unwrap_or(0)),
                KernelArg::Ptr(p.gumbel_noise.unwrap_or(0)),
                KernelArg::Ptr(p.adjusted_logits_out.unwrap_or(0)),
                KernelArg::Ptr(partial_ptr),
                KernelArg::Ptr(retire_ptr),
                KernelArg::Ptr(p.next_tok_out),
                KernelArg::Ptr(p.conf_out.unwrap_or(0)),
                KernelArg::U32(p.vocab_size),
                KernelArg::U32(p.hidden_size),
                KernelArg::U32(p.markov_dim),
                KernelArg::U32(w1_code),
                KernelArg::U32(w2_code),
                KernelArg::I32(p.prev_tok_fallback),
                KernelArg::F32(p.temperature),
                KernelArg::U64(p.rng_seed),
                KernelArg::U32(p.step_idx),
                KernelArg::F32(p.conf_bias),
                KernelArg::U32(u32::from(p.apply_sigmoid)),
            ],
        )
    }

    pub fn launch_router_sqrt_softplus_topk_f32(
        &self,
        stream: CuStream,
        p: Ds41RouterTopkParams,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 {
            return Ok(());
        }
        if p.num_experts == 0
            || p.num_experts > 1024
            || p.top_k == 0
            || p.top_k > 32
            || p.top_k > p.num_experts
        {
            return Err(CudaError::InvalidArg(format!(
                "ds41_router_sqrt_softplus_topk_f32 invalid experts={} top_k={}",
                p.num_experts, p.top_k
            )));
        }
        self.router_sqrt_softplus_topk_f32.launch(
            stream,
            (p.num_tokens, 1, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.logits),
                KernelArg::Ptr(p.bias.unwrap_or(0)),
                KernelArg::Ptr(p.vl_bias.unwrap_or(0)),
                KernelArg::Ptr(p.is_img.unwrap_or(0)),
                KernelArg::Ptr(p.route_bias.unwrap_or(0)),
                KernelArg::Ptr(p.top_ids),
                KernelArg::Ptr(p.top_weights.unwrap_or(0)),
                KernelArg::U32(p.num_tokens),
                KernelArg::U32(p.num_experts),
                KernelArg::U32(p.top_k),
                KernelArg::U32(u32::from(p.norm_topk)),
                KernelArg::F32(p.weights_scale),
            ],
        )
    }

    pub fn launch_engram_gate_add_f32(
        &self,
        stream: CuStream,
        p: Ds41EngramGateAddParams,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 || p.hidden_size == 0 || p.hc_count == 0 {
            return Ok(());
        }
        self.engram_gate_add_f32.launch(
            stream,
            (p.hc_count, p.num_tokens, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.x_state),
                KernelArg::Ptr(p.engram_kv),
                KernelArg::Ptr(p.wqk),
                KernelArg::Ptr(p.is_img.unwrap_or(0)),
                KernelArg::Ptr(p.gates_out.unwrap_or(0)),
                KernelArg::U32(p.num_tokens),
                KernelArg::U32(p.hidden_size),
                KernelArg::U32(p.hc_count),
                KernelArg::F32(p.rms_eps),
            ],
        )
    }

    pub fn launch_vision_2d_rope_f32(
        &self,
        stream: CuStream,
        p: Ds41Vision2dRopeParams,
    ) -> Result<(), CudaError> {
        let n_patches = p.h_patches * p.w_patches;
        if n_patches == 0 || p.n_heads == 0 {
            return Ok(());
        }
        if p.head_dim == 0 || !p.head_dim.is_multiple_of(4) {
            return Err(CudaError::InvalidArg(format!(
                "ds41_vision_2d_rope_f32 head_dim {} must be a non-zero multiple of 4",
                p.head_dim
            )));
        }
        let total_pairs = p.n_heads * (p.head_dim / 2);
        let grid_x = total_pairs.div_ceil(256).max(1);
        self.vision_2d_rope_f32.launch(
            stream,
            (grid_x, n_patches, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.src),
                KernelArg::Ptr(p.bias.unwrap_or(0)),
                KernelArg::Ptr(p.dst),
                KernelArg::U32(p.h_patches),
                KernelArg::U32(p.w_patches),
                KernelArg::U32(p.n_heads),
                KernelArg::U32(p.head_dim),
                KernelArg::U32(p.src_row_stride),
                KernelArg::U32(p.dst_row_stride),
                KernelArg::F32(p.rope_theta),
            ],
        )
    }

    pub fn launch_vision_flash_attn_hd64_f32(
        &self,
        stream: CuStream,
        p: Ds41VisionFlashAttnHd64Params,
    ) -> Result<(), CudaError> {
        if p.n_patches == 0 || p.n_heads == 0 {
            return Ok(());
        }
        let grid_x = p.n_patches.div_ceil(64);
        self.vision_flash_attn_hd64_f32.launch(
            stream,
            (grid_x, p.n_heads, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.q),
                KernelArg::Ptr(p.k),
                KernelArg::Ptr(p.v),
                KernelArg::Ptr(p.out),
                KernelArg::U32(p.n_patches),
                KernelArg::U32(p.n_heads),
                KernelArg::U32(p.q_row_stride),
                KernelArg::U32(p.k_row_stride),
                KernelArg::U32(p.v_row_stride),
                KernelArg::U32(p.out_row_stride),
                KernelArg::F32(p.scale),
            ],
        )
    }

    pub fn launch_vision_downsample_concat_f32(
        &self,
        stream: CuStream,
        p: Ds41VisionDownsampleConcatParams,
    ) -> Result<(), CudaError> {
        if p.h_patches == 0 || p.w_patches == 0 || p.channels == 0 || p.scale_factor == 0 {
            return Ok(());
        }
        let out_h = p.h_patches.div_ceil(p.scale_factor);
        let out_w = p.w_patches.div_ceil(p.scale_factor);
        let out_dim = p.channels * p.scale_factor * p.scale_factor;
        let grid_x = out_dim.div_ceil(256).max(1);
        self.vision_downsample_concat_f32.launch(
            stream,
            (grid_x, out_h * out_w, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.src),
                KernelArg::Ptr(p.dst),
                KernelArg::U32(p.h_patches),
                KernelArg::U32(p.w_patches),
                KernelArg::U32(p.channels),
                KernelArg::U32(p.scale_factor),
            ],
        )
    }

    pub fn launch_vision_layernorm_f32(
        &self,
        stream: CuStream,
        p: Ds41VisionLayerNormParams,
    ) -> Result<(), CudaError> {
        if p.rows == 0 || p.hidden_size == 0 {
            return Ok(());
        }
        self.vision_layernorm_f32.launch(
            stream,
            (p.rows, 1, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.x),
                KernelArg::Ptr(p.weight.unwrap_or(0)),
                KernelArg::Ptr(p.bias.unwrap_or(0)),
                KernelArg::Ptr(p.out),
                KernelArg::U32(p.rows),
                KernelArg::U32(p.hidden_size),
                KernelArg::F32(p.eps),
                KernelArg::U32(u32::from(p.subtract_mean)),
            ],
        )
    }

    pub fn launch_add_bias_rows_f32(
        &self,
        stream: CuStream,
        p: Ds41AddBiasRowsParams,
    ) -> Result<(), CudaError> {
        if p.rows == 0 || p.cols == 0 {
            return Ok(());
        }
        let grid_x = p.cols.div_ceil(256);
        let grid_y = p.rows.min(65_535);
        self.add_bias_rows_f32.launch(
            stream,
            (grid_x, grid_y, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.mat),
                KernelArg::Ptr(p.bias),
                KernelArg::U32(p.rows),
                KernelArg::U32(p.cols),
            ],
        )
    }

    pub fn launch_add_inplace_f32(
        &self,
        stream: CuStream,
        p: Ds41AddInplaceParams,
    ) -> Result<(), CudaError> {
        if p.n == 0 {
            return Ok(());
        }
        let grid_x = p.n.div_ceil(256);
        self.add_inplace_f32.launch(
            stream,
            (grid_x, 1, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.dst),
                KernelArg::Ptr(p.delta),
                KernelArg::U32(p.n),
            ],
        )
    }

    pub fn launch_split_qkv_f32(
        &self,
        stream: CuStream,
        p: Ds41SplitQkvParams,
    ) -> Result<(), CudaError> {
        if p.rows == 0 || p.width == 0 {
            return Ok(());
        }
        let grid_x = p.width.div_ceil(256);
        let grid_y = p.rows.min(65_535);
        self.split_qkv_f32.launch(
            stream,
            (grid_x, grid_y, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.qkv),
                KernelArg::Ptr(p.q),
                KernelArg::Ptr(p.k),
                KernelArg::Ptr(p.v),
                KernelArg::U32(p.rows),
                KernelArg::U32(p.width),
            ],
        )
    }

    pub fn launch_gelu_erf_inplace_f32(
        &self,
        stream: CuStream,
        p: Ds41GeluErfInplaceParams,
    ) -> Result<(), CudaError> {
        if p.n == 0 {
            return Ok(());
        }
        let grid_x = p.n.div_ceil(256);
        self.gelu_erf_inplace_f32.launch(
            stream,
            (grid_x, 1, 1),
            (256, 1, 1),
            0,
            &[KernelArg::Ptr(p.x), KernelArg::U32(p.n)],
        )
    }

    pub fn launch_f32_to_bf16(
        &self,
        stream: CuStream,
        p: Ds41F32ToBf16Params,
    ) -> Result<(), CudaError> {
        if p.n == 0 {
            return Ok(());
        }
        let grid_x = p.n.div_ceil(512);
        self.f32_to_bf16.launch(
            stream,
            (grid_x, 1, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.src),
                KernelArg::Ptr(p.dst),
                KernelArg::U32(p.n),
            ],
        )
    }

    pub fn launch_record_globaltimer_u64(
        &self,
        stream: CuStream,
        dst: CuDevicePtr,
        idx: u32,
    ) -> Result<(), CudaError> {
        self.record_globaltimer_u64.launch(
            stream,
            (1, 1, 1),
            (1, 1, 1),
            0,
            &[KernelArg::Ptr(dst), KernelArg::U32(idx)],
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn choose_dense_split_k(
        &self,
        base_blocks: u32,
        k_units: u32,
        min_units_per_split: u32,
        max_split_k: u32,
        m: u32,
        total_n: u32,
        splitk_scratch: Option<CuDevicePtr>,
        splitk_scratch_bytes: usize,
    ) -> u32 {
        if splitk_scratch.is_none() || splitk_scratch_bytes == 0 || m == 0 || total_n == 0 {
            return 1;
        }
        let target_blocks = self.sm_count.saturating_mul(6).max(256);
        if base_blocks >= target_blocks || k_units < min_units_per_split.saturating_mul(2) {
            return 1;
        }
        let want = target_blocks.div_ceil(base_blocks.max(1));
        let max_by_k = k_units / min_units_per_split.max(1);
        let eff_m = (m as usize).max(8);
        let per_split_bytes = eff_m.saturating_mul(total_n as usize).saturating_mul(4);
        let max_by_mem = splitk_scratch_bytes
            .checked_div(per_split_bytes)
            .map_or(1, |v| v as u32);
        want.min(max_by_k).min(max_by_mem).min(max_split_k).max(1)
    }

    pub fn launch_splitk_reduce_f32(
        &self,
        stream: CuStream,
        part: CuDevicePtr,
        out: CuDevicePtr,
        total_elems: u32,
        split_k: u32,
    ) -> Result<(), CudaError> {
        if total_elems == 0 || split_k == 0 {
            return Ok(());
        }
        let vec4 = total_elems.is_multiple_of(4) && ((part | out) & 15) == 0;
        let work = if vec4 { total_elems / 4 } else { total_elems };
        let grid_x = work.div_ceil(256).max(1);
        self.splitk_reduce_f32.launch(
            stream,
            (grid_x, 1, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(part),
                KernelArg::Ptr(out),
                KernelArg::U32(total_elems),
                KernelArg::U32(split_k),
            ],
        )
    }

    pub fn launch_quantize_x_q8_1(
        &self,
        stream: CuStream,
        p: Ds41QuantizeXQ81Params,
    ) -> Result<(), CudaError> {
        if p.total_rows == 0 || p.k == 0 {
            return Ok(());
        }
        if !p.k.is_multiple_of(32) {
            return Err(CudaError::InvalidArg(format!(
                "ds41_quantize_x_q8_1 k {} must be divisible by 32",
                p.k
            )));
        }
        let (qs_ptr, _) = ds41_q8_1_slice_ptrs(
            p.q8_scratch,
            p.q8_scratch_bytes,
            p.total_rows as usize,
            p.k as usize,
        )?;
        let n_blocks = p.k / 32;
        let grid_x = n_blocks.div_ceil(8).max(1);
        self.quantize_x_q8_1.launch(
            stream,
            (grid_x, p.total_rows, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.x),
                KernelArg::Ptr(qs_ptr),
                KernelArg::U32(p.total_rows),
                KernelArg::U32(p.k),
                KernelArg::U32(u32::from(p.apply_fp8_fake_quant)),
            ],
        )
    }

    pub fn launch_gemv_q6_k_q8_1(
        &self,
        stream: CuStream,
        p: Ds41GemvQ81Params,
    ) -> Result<(), CudaError> {
        if p.m == 0 || p.o_groups == 0 || p.o_lora == 0 || p.k == 0 {
            return Ok(());
        }
        if p.m > 8 {
            return Err(CudaError::InvalidArg(format!(
                "ds41_gemv_q6_k_q8_1 m {} exceeds 8",
                p.m
            )));
        }
        if !p.k.is_multiple_of(256) {
            return Err(CudaError::InvalidArg(format!(
                "ds41_gemv_q6_k_q8_1 k {} must be divisible by 256",
                p.k
            )));
        }
        let total_rows = (p.m as usize).saturating_mul(p.o_groups as usize);
        let (qs_ptr, _) =
            ds41_q8_1_slice_ptrs(p.q8_scratch, p.q8_scratch_bytes, total_rows, p.k as usize)?;
        let n_sb = p.k / 256;
        let n_tiles = p.o_lora.div_ceil(4);
        let total_n = p.o_groups.saturating_mul(p.o_lora);
        let split_k = self.choose_dense_split_k(
            n_tiles.saturating_mul(p.o_groups),
            n_sb,
            2,
            16,
            p.m,
            total_n,
            p.splitk_scratch,
            p.splitk_scratch_bytes,
        );
        let dst = if split_k > 1 {
            p.splitk_scratch.expect("checked Some when split_k > 1")
        } else {
            p.y
        };
        self.gemv_q6_k_q8_1.launch(
            stream,
            (n_tiles, p.o_groups, split_k),
            (128, 1, 1),
            0,
            &[
                KernelArg::Ptr(qs_ptr),
                KernelArg::Ptr(p.w),
                KernelArg::Ptr(dst),
                KernelArg::U32(p.m),
                KernelArg::U32(p.o_groups),
                KernelArg::U32(p.o_lora),
                KernelArg::U32(n_sb),
                KernelArg::U32(split_k),
                KernelArg::U32(u32::from(self.l2_hints)),
            ],
        )?;
        if split_k > 1 {
            self.launch_splitk_reduce_f32(stream, dst, p.y, p.m.saturating_mul(total_n), split_k)?;
        }
        Ok(())
    }

    pub fn launch_gemv_q8_0_q8_1(
        &self,
        stream: CuStream,
        p: Ds41GemvQ81Params,
    ) -> Result<(), CudaError> {
        if p.m == 0 || p.o_groups == 0 || p.o_lora == 0 || p.k == 0 {
            return Ok(());
        }
        if p.m > 8 {
            return Err(CudaError::InvalidArg(format!(
                "ds41_gemv_q8_0_q8_1 m {} exceeds 8",
                p.m
            )));
        }
        if !p.k.is_multiple_of(32) {
            return Err(CudaError::InvalidArg(format!(
                "ds41_gemv_q8_0_q8_1 k {} must be divisible by 32",
                p.k
            )));
        }
        let total_rows = (p.m as usize).saturating_mul(p.o_groups as usize);
        let (qs_ptr, _) =
            ds41_q8_1_slice_ptrs(p.q8_scratch, p.q8_scratch_bytes, total_rows, p.k as usize)?;
        let n_blocks = p.k / 32;
        let n_quads = n_blocks.div_ceil(4);
        let n_tiles = p.o_lora.div_ceil(4);
        let total_n = p.o_groups.saturating_mul(p.o_lora);
        let split_k = self.choose_dense_split_k(
            n_tiles.saturating_mul(p.o_groups),
            n_quads,
            2,
            16,
            p.m,
            total_n,
            p.splitk_scratch,
            p.splitk_scratch_bytes,
        );
        let dst = if split_k > 1 {
            p.splitk_scratch.expect("checked Some when split_k > 1")
        } else {
            p.y
        };
        self.gemv_q8_0_q8_1.launch(
            stream,
            (n_tiles, p.o_groups, split_k),
            (128, 1, 1),
            0,
            &[
                KernelArg::Ptr(qs_ptr),
                KernelArg::Ptr(p.w),
                KernelArg::Ptr(dst),
                KernelArg::U32(p.m),
                KernelArg::U32(p.o_groups),
                KernelArg::U32(p.o_lora),
                KernelArg::U32(n_blocks),
                KernelArg::U32(split_k),
                KernelArg::U32(u32::from(self.l2_hints)),
            ],
        )?;
        if split_k > 1 {
            self.launch_splitk_reduce_f32(stream, dst, p.y, p.m.saturating_mul(total_n), split_k)?;
        }
        Ok(())
    }

    pub fn launch_gemv_bf16_f16_splitk(
        &self,
        stream: CuStream,
        p: Ds41GemvFloatSplitKParams,
    ) -> Result<(), CudaError> {
        if p.m == 0 || p.o_groups == 0 || p.o_lora == 0 || p.k == 0 {
            return Ok(());
        }
        if p.m > 8 {
            return Err(CudaError::InvalidArg(format!(
                "ds41_gemv_bf16_f16_splitk m {} exceeds 8",
                p.m
            )));
        }
        let w_code = ds41_float_dtype_code(p.w_dtype)?;
        let align16 = ((p.x | p.w) & 15) == 0;
        let steps = if w_code == 0 && p.k.is_multiple_of(4) && align16 {
            (p.k / 4).div_ceil(32)
        } else if (w_code == 1 || w_code == 2) && p.k.is_multiple_of(8) && align16 {
            (p.k / 8).div_ceil(32)
        } else {
            p.k.div_ceil(32)
        };
        let n_tiles = p.o_lora.div_ceil(4);
        let total_n = p.o_groups.saturating_mul(p.o_lora);
        let split_k = self.choose_dense_split_k(
            n_tiles.saturating_mul(p.o_groups),
            steps,
            2,
            DS41_DENSE_MAX_SPLITK as u32,
            p.m,
            total_n,
            p.splitk_scratch,
            p.splitk_scratch_bytes,
        );
        let dst = if split_k > 1 {
            p.splitk_scratch.expect("checked Some when split_k > 1")
        } else {
            p.y
        };
        self.gemv_bf16_f16_splitk.launch(
            stream,
            (n_tiles, p.o_groups, split_k),
            (128, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.x),
                KernelArg::Ptr(p.w),
                KernelArg::Ptr(dst),
                KernelArg::U32(p.m),
                KernelArg::U32(p.o_groups),
                KernelArg::U32(p.o_lora),
                KernelArg::U32(p.k),
                KernelArg::U32(split_k),
                KernelArg::U32(w_code),
                KernelArg::U32(u32::from(self.l2_hints)),
            ],
        )?;
        if split_k > 1 {
            self.launch_splitk_reduce_f32(stream, dst, p.y, p.m.saturating_mul(total_n), split_k)?;
        }
        Ok(())
    }

    pub fn launch_gemv_gate_up_clamped_swiglu_q6_k_q8_1(
        &self,
        stream: CuStream,
        p: Ds41GemvGateUpSwigluQ81Params,
    ) -> Result<(), CudaError> {
        if p.m == 0 || p.n == 0 || p.k == 0 {
            return Ok(());
        }
        if p.m > 8 {
            return Err(CudaError::InvalidArg(format!(
                "ds41_gemv_gate_up_clamped_swiglu_q6_k_q8_1 m {} exceeds 8",
                p.m
            )));
        }
        if !p.k.is_multiple_of(256) {
            return Err(CudaError::InvalidArg(format!(
                "ds41_gemv_gate_up_clamped_swiglu_q6_k_q8_1 k {} must be divisible by 256",
                p.k
            )));
        }
        let (qs_ptr, _) =
            ds41_q8_1_slice_ptrs(p.q8_scratch, p.q8_scratch_bytes, p.m as usize, p.k as usize)?;
        let n_sb = p.k / 256;
        let n_tiles = p.n.div_ceil(4);
        self.gemv_gate_up_clamped_swiglu_q6_k_q8_1.launch(
            stream,
            (n_tiles, 1, 1),
            (128, 1, 1),
            0,
            &[
                KernelArg::Ptr(qs_ptr),
                KernelArg::Ptr(p.w_gate),
                KernelArg::Ptr(p.w_up),
                KernelArg::Ptr(p.inter_out),
                KernelArg::U32(p.m),
                KernelArg::U32(p.n),
                KernelArg::U32(n_sb),
                KernelArg::F32(p.limit),
                KernelArg::U32(u32::from(self.l2_hints)),
            ],
        )
    }

    pub fn launch_gemv_gate_up_clamped_swiglu_q8_0_q8_1(
        &self,
        stream: CuStream,
        p: Ds41GemvGateUpSwigluQ81Params,
    ) -> Result<(), CudaError> {
        if p.m == 0 || p.n == 0 || p.k == 0 {
            return Ok(());
        }
        if p.m > 8 {
            return Err(CudaError::InvalidArg(format!(
                "ds41_gemv_gate_up_clamped_swiglu_q8_0_q8_1 m {} exceeds 8",
                p.m
            )));
        }
        if !p.k.is_multiple_of(32) {
            return Err(CudaError::InvalidArg(format!(
                "ds41_gemv_gate_up_clamped_swiglu_q8_0_q8_1 k {} must be divisible by 32",
                p.k
            )));
        }
        let (qs_ptr, _) =
            ds41_q8_1_slice_ptrs(p.q8_scratch, p.q8_scratch_bytes, p.m as usize, p.k as usize)?;
        let n_blocks = p.k / 32;
        let n_tiles = p.n.div_ceil(4);
        self.gemv_gate_up_clamped_swiglu_q8_0_q8_1.launch(
            stream,
            (n_tiles, 1, 1),
            (128, 1, 1),
            0,
            &[
                KernelArg::Ptr(qs_ptr),
                KernelArg::Ptr(p.w_gate),
                KernelArg::Ptr(p.w_up),
                KernelArg::Ptr(p.inter_out),
                KernelArg::U32(p.m),
                KernelArg::U32(p.n),
                KernelArg::U32(n_blocks),
                KernelArg::F32(p.limit),
                KernelArg::U32(u32::from(self.l2_hints)),
            ],
        )
    }
}

pub fn ds41_bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

pub fn ds41_f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

pub fn ds41_f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x03ff) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = 127i32 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        return f32::from_bits(sign | ((e as u32) << 23) | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7f80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

pub fn ds41_f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let abs = bits & 0x7fff_ffff;
    if abs > 0x7f80_0000 {
        return sign | 0x7e00;
    }
    if abs >= 0x4780_0000 {
        return sign | 0x7c00;
    }
    if abs < 0x3300_0000 {
        return sign;
    }
    let exp = ((abs >> 23) as i32) - 127;
    let mant = abs & 0x007f_ffff;
    if exp < -14 {
        let shift = -14 - exp;
        let full_mant = 0x0080_0000u32 | mant;
        let rshift = 13 + shift;
        let half_bit = 1u32 << (rshift - 1);
        let mask = (1u32 << rshift) - 1;
        let rem = full_mant & mask;
        let mut q = full_mant >> rshift;
        if rem > half_bit || (rem == half_bit && (q & 1) != 0) {
            q += 1;
        }
        return sign | (q as u16);
    }
    let e16 = ((exp + 15) as u32) << 10;
    let rem = mant & 0x1fff;
    let mut m16 = mant >> 13;
    if rem > 0x1000 || (rem == 0x1000 && (m16 & 1) != 0) {
        m16 += 1;
    }
    sign | ((e16 + m16) as u16)
}

pub fn ds41_fp8_e4m3_to_f32(b: u8) -> f32 {
    let sign = ((b & 0x80) as u32) << 24;
    let exp = ((b >> 3) & 0x0f) as u32;
    let mant = (b & 0x07) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let v = (mant as f32) * (1.0 / 512.0);
        return if sign != 0 { -v } else { v };
    }
    if exp == 15 && mant == 7 {
        return f32::from_bits(sign | 0x7fc0_0000);
    }
    f32::from_bits(sign | ((exp + 120) << 23) | (mant << 20))
}

pub fn ds41_f32_to_fp8_e4m3(x: f32) -> u8 {
    let bits = x.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let abs_bits = bits & 0x7fff_ffff;
    if abs_bits > 0x7f80_0000 {
        return sign | 0x7f;
    }
    let ax = f32::from_bits(abs_bits);
    if ax >= 448.0 {
        return sign | 0x7e;
    }
    if ax < (1.0 / 1024.0) {
        return sign;
    }
    if ax < (1.0 / 64.0) {
        let scaled = ax * 512.0;
        let fl = scaled.floor();
        let diff = scaled - fl;
        let mut m = fl as u32;
        if diff > 0.5 || (diff == 0.5 && (m & 1) != 0) {
            m += 1;
        }
        if m >= 8 {
            return sign | 0x08;
        }
        return sign | (m as u8);
    }
    let mut exp = ((abs_bits >> 23) & 0xff) as i32 - 127;
    let mant23 = abs_bits & 0x007f_ffff;
    let mut rounded = mant23 + 0x0008_0000;
    if (mant23 & 0x000f_ffff) == 0x0008_0000 && ((mant23 >> 20) & 1) == 0 {
        rounded = mant23;
    }
    if rounded >= 0x0080_0000 {
        rounded = 0;
        exp += 1;
    }
    let e4 = exp + 7;
    let m3 = (rounded >> 20) & 0x7;
    if e4 > 15 || (e4 == 15 && m3 == 7) {
        return sign | 0x7e;
    }
    sign | (((e4 as u32) << 3) | m3) as u8
}

pub fn ds41_ue8m0_to_f32(u: u8) -> f32 {
    if u == 0 {
        f32::from_bits(0x0040_0000)
    } else if u == 0xff {
        0.0
    } else {
        f32::from_bits((u as u32) << 23)
    }
}

pub fn ds41_e2m1_to_f32(code: u8) -> f32 {
    const MAGS: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let v = MAGS[(code & 0x07) as usize];
    if (code & 0x08) != 0 && v != 0.0 {
        -v
    } else {
        v
    }
}

fn ds41_cpu_ord_desc_f32(v: f32) -> u32 {
    if v.is_nan() {
        return u32::MAX;
    }
    let u = v.to_bits();
    !if (u & 0x8000_0000) != 0 {
        !u
    } else {
        u | 0x8000_0000
    }
}

pub fn ds41_had128_in_place_f32(block: &mut [f32; 128]) {
    let mut h = 1usize;
    while h < 128 {
        let mut i = 0usize;
        while i < 128 {
            for j in i..(i + h) {
                let a = block[j];
                let b = block[j + h];
                block[j] = a + b;
                block[j + h] = a - b;
            }
            i += 2 * h;
        }
        h <<= 1;
    }
    let scale = (1.0f64 / 128.0f64.sqrt()) as f32;
    for v in block.iter_mut() {
        *v *= scale;
    }
}

pub fn ds41_cpu_had128_mul_f16(x: &[f32], suh: &[u16], k_dim: usize) -> Vec<u16> {
    assert!(k_dim > 0 && k_dim.is_multiple_of(128));
    assert_eq!(suh.len(), k_dim);
    assert!(x.len().is_multiple_of(k_dim));
    let num_tokens = x.len() / k_dim;
    let mut out = vec![0u16; x.len()];
    for t in 0..num_tokens {
        for b0 in (0..k_dim).step_by(128) {
            let mut blk = [0.0f32; 128];
            for i in 0..128 {
                blk[i] = x[t * k_dim + b0 + i] * ds41_f16_to_f32(suh[b0 + i]);
            }
            ds41_had128_in_place_f32(&mut blk);
            for i in 0..128 {
                out[t * k_dim + b0 + i] = ds41_f32_to_f16(blk[i]);
            }
        }
    }
    out
}

pub fn ds41_cpu_decode_mul1_state(state: u32) -> f32 {
    let prod = (state & 0xffff).wrapping_mul(0x83DC_D12D);
    let bs = (prod & 0xff) + ((prod >> 8) & 0xff) + ((prod >> 16) & 0xff) + (prod >> 24);
    let inv = ds41_f16_to_f32(0x1eee);
    let bias = ds41_f16_to_f32(0xc931);
    (1024.0f32 + (bs as f32)) * inv + bias
}

pub fn ds41_cpu_read_trellis_state_k2(tile_words: &[u32], k2: usize, pos: usize) -> u32 {
    let ka = k2 / 2;
    let mut acc = 0isize;
    let mut b1 = 0isize;
    for q in 0..256usize {
        acc += if (k2 & 1) != 0 {
            (ka + (((0xAAAAu32 >> (q & 15)) & 1) as usize)) as isize
        } else {
            ka as isize
        };
        if q == pos {
            b1 = acc;
        }
    }
    let nbits = acc;
    let mut state = 0u32;
    for i in 0..16isize {
        let bit_pos = (b1 - 16 + i).rem_euclid(nbits) as usize;
        let word_idx = bit_pos >> 5;
        let bit_in_word = 31 - (bit_pos & 31);
        state = (state << 1) | ((tile_words[word_idx] >> bit_in_word) & 1);
    }
    state
}

pub fn ds41_cpu_exl3_mul1_gemv(
    trellis: &[u32],
    x: &[f32],
    suh: &[u16],
    svh: &[u16],
    k_dim: usize,
    n_dim: usize,
    k2: usize,
) -> Vec<f32> {
    assert!(k_dim > 0 && k_dim.is_multiple_of(128));
    assert!(n_dim > 0 && n_dim.is_multiple_of(128));
    assert!(matches!(k2, 2 | 4 | 5 | 6 | 8 | 10 | 12 | 14 | 16));
    assert_eq!(suh.len(), k_dim);
    assert_eq!(svh.len(), n_dim);
    assert!(x.len().is_multiple_of(k_dim));
    let num_tokens = x.len() / k_dim;
    let nw = 4 * k2;
    let ld = n_dim / 16;
    assert_eq!(trellis.len(), (k_dim / 16) * ld * nw);

    let x_rot_f16 = ds41_cpu_had128_mul_f16(x, suh, k_dim);
    let x_rot: Vec<f32> = x_rot_f16.iter().copied().map(ds41_f16_to_f32).collect();

    let mut w_tiles = vec![0.0f32; (k_dim / 16) * ld * 256];
    for kr in 0..(k_dim / 16) {
        for nc in 0..ld {
            let tile_idx = kr * ld + nc;
            let tile = &trellis[tile_idx * nw..(tile_idx + 1) * nw];
            for p in 0..256 {
                let lane = p >> 3;
                let j = p & 7;
                let r = (lane & 3) * 2 + (j & 1) + 8 * ((j >> 1) & 1);
                let c = (lane >> 2) + 8 * (j >> 2);
                let w_f16 = ds41_f32_to_f16(ds41_cpu_decode_mul1_state(
                    ds41_cpu_read_trellis_state_k2(tile, k2, p),
                ));
                w_tiles[tile_idx * 256 + r * 16 + c] = ds41_f16_to_f32(w_f16);
            }
        }
    }

    let mut out = vec![0.0f32; num_tokens * n_dim];
    for t in 0..num_tokens {
        let xt = &x_rot[t * k_dim..(t + 1) * k_dim];
        let yt = &mut out[t * n_dim..(t + 1) * n_dim];
        for kr in 0..(k_dim / 16) {
            for nc in 0..ld {
                let w_mat = &w_tiles[(kr * ld + nc) * 256..(kr * ld + nc + 1) * 256];
                for r in 0..16 {
                    let xv = xt[kr * 16 + r];
                    for c in 0..16 {
                        yt[nc * 16 + c] += xv * w_mat[r * 16 + c];
                    }
                }
            }
        }
        for b0 in (0..n_dim).step_by(128) {
            let mut blk = [0.0f32; 128];
            blk.copy_from_slice(&yt[b0..b0 + 128]);
            ds41_had128_in_place_f32(&mut blk);
            for i in 0..128 {
                yt[b0 + i] = blk[i] * ds41_f16_to_f32(svh[b0 + i]);
            }
        }
    }
    out
}

fn ds41_slice_u32_le(bytes: &[u8], off: usize, count: usize) -> Vec<u32> {
    bytes[off..off + count * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect()
}

fn ds41_slice_u16_le(bytes: &[u8], off: usize, count: usize) -> Vec<u16> {
    bytes[off..off + count * 2]
        .as_chunks::<2>()
        .0
        .iter()
        .copied()
        .map(u16::from_le_bytes)
        .collect()
}

#[allow(clippy::too_many_arguments)]
pub fn ds41_cpu_exl3_grouped_moe(
    expert_blobs: &[Option<&[u8]>],
    rate_buckets: &[u8],
    rate_descs: &[Ds41Exl3RateDesc],
    top_ids: &[i32],
    top_weights: &[f32],
    x: &[f32],
    num_tokens: usize,
    top_k: usize,
    n_embd: usize,
    n_ff: usize,
    swiglu_limit: f32,
) -> Vec<f32> {
    assert_eq!(expert_blobs.len(), rate_buckets.len());
    assert_eq!(top_ids.len(), num_tokens * top_k);
    assert_eq!(top_weights.len(), num_tokens * top_k);
    assert_eq!(x.len(), num_tokens * n_embd);

    let mut out = vec![0.0f32; num_tokens * n_embd];
    for (eid, maybe_blob) in expert_blobs.iter().enumerate() {
        let Some(blob) = maybe_blob else {
            continue;
        };
        let mut tok_indices = Vec::new();
        let mut tok_weights = Vec::new();
        for t in 0..num_tokens {
            for u in 0..top_k {
                if top_ids[t * top_k + u] == eid as i32 {
                    tok_indices.push(t);
                    tok_weights.push(top_weights[t * top_k + u]);
                }
            }
        }
        if tok_indices.is_empty() {
            continue;
        }

        let desc = rate_descs[rate_buckets[eid] as usize];
        let mut x_grp = Vec::with_capacity(tok_indices.len() * n_embd);
        for &t in &tok_indices {
            x_grp.extend_from_slice(&x[t * n_embd..(t + 1) * n_embd]);
        }

        let nw_g = (n_embd / 16) * (n_ff / 16) * (4 * (desc.k2_gate as usize));
        let tr_g = ds41_slice_u32_le(blob, desc.gate_trellis_off as usize, nw_g);
        let suh_g = ds41_slice_u16_le(blob, desc.gate_suh_off as usize, n_embd);
        let svh_g = ds41_slice_u16_le(blob, desc.gate_svh_off as usize, n_ff);
        let gate = ds41_cpu_exl3_mul1_gemv(
            &tr_g,
            &x_grp,
            &suh_g,
            &svh_g,
            n_embd,
            n_ff,
            desc.k2_gate as usize,
        );

        let nw_u = (n_embd / 16) * (n_ff / 16) * (4 * (desc.k2_up as usize));
        let tr_u = ds41_slice_u32_le(blob, desc.up_trellis_off as usize, nw_u);
        let suh_u = ds41_slice_u16_le(blob, desc.up_suh_off as usize, n_embd);
        let svh_u = ds41_slice_u16_le(blob, desc.up_svh_off as usize, n_ff);
        let up = ds41_cpu_exl3_mul1_gemv(
            &tr_u,
            &x_grp,
            &suh_u,
            &svh_u,
            n_embd,
            n_ff,
            desc.k2_up as usize,
        );

        let inter = ds41_cpu_clamped_swiglu_f32(&gate, &up, swiglu_limit);

        let nw_d = (n_ff / 16) * (n_embd / 16) * (4 * (desc.k2_down as usize));
        let tr_d = ds41_slice_u32_le(blob, desc.down_trellis_off as usize, nw_d);
        let suh_d = ds41_slice_u16_le(blob, desc.down_suh_off as usize, n_ff);
        let svh_d = ds41_slice_u16_le(blob, desc.down_svh_off as usize, n_embd);
        let down = ds41_cpu_exl3_mul1_gemv(
            &tr_d,
            &inter,
            &suh_d,
            &svh_d,
            n_ff,
            n_embd,
            desc.k2_down as usize,
        );

        for (idx, (&t, &w)) in tok_indices.iter().zip(tok_weights.iter()).enumerate() {
            for d in 0..n_embd {
                out[t * n_embd + d] += w * down[idx * n_embd + d];
            }
        }
    }
    out
}

pub fn ds41_cpu_clamped_swiglu_f32(gate: &[f32], up: &[f32], limit: f32) -> Vec<f32> {
    assert_eq!(gate.len(), up.len());
    gate.iter()
        .zip(up.iter())
        .map(|(&g_in, &u_in)| {
            let (g, u) = if limit > 0.0 {
                (g_in.min(limit), u_in.clamp(-limit, limit))
            } else {
                (g_in, u_in)
            };
            (g / (1.0 + (-g).exp())) * u
        })
        .collect()
}

#[derive(Debug, Clone)]
pub struct Ds41CpuHcResult {
    pub hc_pre: Vec<f32>,
    pub hc_post: Vec<f32>,
    pub hc_comb: Vec<f32>,
    pub x_collapsed: Vec<f32>,
    pub x_state_out: Vec<f32>,
}

#[allow(clippy::too_many_arguments)]
pub fn ds41_cpu_hc_mix_sinkhorn_f32(
    mixes: &[f32],
    hc_scale: &[f32; 3],
    hc_base: &[f32; 24],
    x_state: &[f32],
    pre_override: Option<&[f32]>,
    sublayer_out: &[f32],
    num_tokens: usize,
    hidden_size: usize,
    hc_iters: usize,
    hc_eps: f32,
) -> Ds41CpuHcResult {
    assert_eq!(mixes.len(), num_tokens * 24);
    assert_eq!(x_state.len(), num_tokens * 4 * hidden_size);
    assert_eq!(sublayer_out.len(), num_tokens * hidden_size);
    if let Some(po) = pre_override {
        assert_eq!(po.len(), num_tokens * 4);
    }

    let mut hc_pre = vec![0.0f32; num_tokens * 4];
    let mut hc_post = vec![0.0f32; num_tokens * 4];
    let mut hc_comb = vec![0.0f32; num_tokens * 16];
    let mut x_collapsed = vec![0.0f32; num_tokens * hidden_size];
    let mut x_state_out = vec![0.0f32; num_tokens * 4 * hidden_size];

    let sigmoid = |v: f32| -> f32 { 1.0 / (1.0 + (-v).exp()) };

    for t in 0..num_tokens {
        let m = &mixes[t * 24..(t + 1) * 24];
        for s in 0..4 {
            hc_pre[t * 4 + s] = sigmoid(m[s] * hc_scale[0] + hc_base[s]) + hc_eps;
            hc_post[t * 4 + s] = 2.0 * sigmoid(m[4 + s] * hc_scale[1] + hc_base[4 + s]);
        }

        let cb = &mut hc_comb[t * 16..(t + 1) * 16];
        for src in 0..4 {
            let mut mx = f32::NEG_INFINITY;
            for dst in 0..4 {
                let idx = 8 + src * 4 + dst;
                let v = m[idx] * hc_scale[2] + hc_base[idx];
                cb[src * 4 + dst] = v;
                mx = mx.max(v);
            }
            let mut den = 0.0f32;
            for dst in 0..4 {
                let e = (cb[src * 4 + dst] - mx).exp();
                cb[src * 4 + dst] = e;
                den += e;
            }
            for dst in 0..4 {
                cb[src * 4 + dst] = cb[src * 4 + dst] / den + hc_eps;
            }
        }

        for dst in 0..4 {
            let mut col_sum = hc_eps;
            for src in 0..4 {
                col_sum += cb[src * 4 + dst];
            }
            for src in 0..4 {
                cb[src * 4 + dst] /= col_sum;
            }
        }

        for _ in 1..hc_iters {
            for src in 0..4 {
                let mut row_sum = hc_eps;
                for dst in 0..4 {
                    row_sum += cb[src * 4 + dst];
                }
                for dst in 0..4 {
                    cb[src * 4 + dst] /= row_sum;
                }
            }
            for dst in 0..4 {
                let mut col_sum = hc_eps;
                for src in 0..4 {
                    col_sum += cb[src * 4 + dst];
                }
                for src in 0..4 {
                    cb[src * 4 + dst] /= col_sum;
                }
            }
        }

        let pre_w = match pre_override {
            Some(po) => &po[t * 4..(t + 1) * 4],
            None => &hc_pre[t * 4..(t + 1) * 4],
        };
        for d in 0..hidden_size {
            let mut acc = 0.0f32;
            for s in 0..4 {
                acc += pre_w[s] * x_state[(t * 4 + s) * hidden_size + d];
            }
            x_collapsed[t * hidden_size + d] = acc;
        }

        for dst in 0..4 {
            let post_w = hc_post[t * 4 + dst];
            for d in 0..hidden_size {
                let mut val = post_w * sublayer_out[t * hidden_size + d];
                for src in 0..4 {
                    val += cb[src * 4 + dst] * x_state[(t * 4 + src) * hidden_size + d];
                }
                x_state_out[(t * 4 + dst) * hidden_size + d] = val;
            }
        }
    }

    Ds41CpuHcResult {
        hc_pre,
        hc_post,
        hc_comb,
        x_collapsed,
        x_state_out,
    }
}

pub fn ds41_cpu_hc_pre_f32(
    x_state: &[f32],
    hc_pre: &[f32],
    num_tokens: usize,
    hidden_size: usize,
    hc_count: usize,
) -> Vec<f32> {
    assert_eq!(x_state.len(), num_tokens * hc_count * hidden_size);
    assert_eq!(hc_pre.len(), num_tokens * hc_count);
    let mut out = vec![0.0f32; num_tokens * hidden_size];
    for t in 0..num_tokens {
        for d in 0..hidden_size {
            let mut acc = 0.0f32;
            for c in 0..hc_count {
                acc += hc_pre[t * hc_count + c] * x_state[(t * hc_count + c) * hidden_size + d];
            }
            out[t * hidden_size + d] = acc;
        }
    }
    out
}

pub fn ds41_cpu_hc_post_f32(
    delta: &[f32],
    x_state: &[f32],
    hc_post: &[f32],
    hc_comb: &[f32],
    num_tokens: usize,
    hidden_size: usize,
    hc_count: usize,
) -> Vec<f32> {
    assert_eq!(delta.len(), num_tokens * hidden_size);
    assert_eq!(x_state.len(), num_tokens * hc_count * hidden_size);
    assert_eq!(hc_post.len(), num_tokens * hc_count);
    assert_eq!(hc_comb.len(), num_tokens * hc_count * hc_count);
    let mut out = vec![0.0f32; num_tokens * hc_count * hidden_size];
    for t in 0..num_tokens {
        let cb = &hc_comb[t * hc_count * hc_count..(t + 1) * hc_count * hc_count];
        for dst in 0..hc_count {
            let qw = hc_post[t * hc_count + dst];
            for d in 0..hidden_size {
                let mut val = qw * delta[t * hidden_size + d];
                for src in 0..hc_count {
                    val +=
                        cb[src * hc_count + dst] * x_state[(t * hc_count + src) * hidden_size + d];
                }
                out[(t * hc_count + dst) * hidden_size + d] = val;
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub fn ds41_cpu_rope_tail64_normal_f32(
    src: &[f32],
    positions: Option<&[i32]>,
    num_tokens: usize,
    num_heads: usize,
    head_dim: usize,
    pos_offset: i32,
    ratio: u32,
    inverse: bool,
    rope_theta: f32,
    yarn: Ds41YarnConfig,
) -> Vec<f32> {
    assert!(head_dim >= 64);
    assert_eq!(src.len(), num_tokens * num_heads * head_dim);
    if let Some(p) = positions {
        assert_eq!(p.len(), num_tokens);
    }
    let (inv_freq_step, freq_scale, corr_low, corr_high, ext_factor, mscale) =
        ds41_rope_params_for_ratio(ratio, rope_theta, yarn).unwrap();

    let mut inv_freqs = [0.0f32; 32];
    for (pair, slot) in inv_freqs.iter_mut().enumerate() {
        let mut base_p = inv_freq_step;
        let mut inv_d = 1.0f64;
        let mut p_bits = pair as u32;
        for _ in 0..5 {
            if (p_bits & 1) != 0 {
                inv_d *= base_p;
            }
            base_p *= base_p;
            p_bits >>= 1;
        }
        *slot = inv_d as f32;
    }

    let mut out = src.to_vec();
    let tail_off = head_dim - 64;
    for t in 0..num_tokens {
        let pos = positions.map_or(t as i32, |p| p[t]) + pos_offset;
        for h in 0..num_heads {
            let base = (t * num_heads + h) * head_dim + tail_off;
            for (pair, &inv_freq) in inv_freqs.iter().enumerate() {
                let theta_extrap = (pos as f32) * inv_freq;
                let mut theta = freq_scale * theta_extrap;
                if ext_factor != 0.0 {
                    let denom = (corr_high - corr_low).max(0.001);
                    let y = ((pair as f32) - corr_low) / denom;
                    let ramp_mix = (1.0 - y.clamp(0.0, 1.0)) * ext_factor;
                    theta = theta * (1.0 - ramp_mix) + theta_extrap * ramp_mix;
                }
                let mut s_val = theta.sin() * mscale;
                let c_val = theta.cos() * mscale;
                if inverse {
                    s_val = -s_val;
                }
                let x0 = src[base + 2 * pair];
                let x1 = src[base + 2 * pair + 1];
                out[base + 2 * pair] = x0 * c_val - x1 * s_val;
                out[base + 2 * pair + 1] = x0 * s_val + x1 * c_val;
            }
        }
    }
    out
}

fn cpu_fq_pow2_ceil(a: f32) -> f32 {
    let g = std::hint::black_box(a * 8_388_609.0f32);
    let hi = std::hint::black_box(g + (a - g));
    let step = if a - hi > 0.0 { 1.0f32 } else { 0.0f32 };
    hi * (step + 1.0)
}

fn cpu_fq_pow2_floor(a: f32) -> f32 {
    let f = cpu_fq_pow2_ceil(a);
    let step = if f - a > 0.0 { 1.0f32 } else { 0.0f32 };
    f * (-0.5 * step + 1.0)
}

fn cpu_fq_round_fmt(v: f32, mbits: u32, min_normal: f32) -> f32 {
    let p = cpu_fq_pow2_floor(v.abs()).max(min_normal);
    let k = (1u32 << mbits) as f32;
    let c = 12_582_912.0f32;
    let y = (v / p) * k;
    let yc = std::hint::black_box(y + c);
    let r = yc - c;
    (r * (1.0 / k)) * p
}

fn cpu_f32_to_e2m1_code(q: f32, orig_x: f32) -> u8 {
    let aq = q.abs();
    let mag = if aq >= 5.0 {
        7u8
    } else if aq >= 3.5 {
        6u8
    } else if aq >= 2.5 {
        5u8
    } else if aq >= 1.75 {
        4u8
    } else if aq >= 1.25 {
        3u8
    } else if aq >= 0.75 {
        2u8
    } else if aq >= 0.25 {
        1u8
    } else {
        0u8
    };
    let sign = if (orig_x.to_bits() & 0x8000_0000) != 0 && mag != 0 {
        8u8
    } else {
        0u8
    };
    sign | mag
}

pub fn ds41_cpu_fake_quant_fp8_pow2_32_f32(src: &[f32]) -> Vec<f32> {
    assert!(src.len().is_multiple_of(32));
    let mut out = vec![0.0f32; src.len()];
    for (in_blk, out_blk) in src
        .as_chunks::<32>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<32>().0)
    {
        let mut amax = 1e-4f32;
        for &v in in_blk {
            amax = amax.max(v.abs());
        }
        let s = cpu_fq_pow2_ceil(amax / 448.0);
        for (o, &xi) in out_blk.iter_mut().zip(in_blk.iter()) {
            let v = (xi / s).clamp(-448.0, 448.0);
            *o = cpu_fq_round_fmt(v, 3, 1.0 / 64.0) * s;
        }
    }
    out
}

pub fn ds41_cpu_fake_quant_fp4_e4m3_16_f32(src: &[f32]) -> Vec<f32> {
    assert!(src.len().is_multiple_of(16));
    let mut out = vec![0.0f32; src.len()];
    for (in_blk, out_blk) in src
        .as_chunks::<16>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<16>().0)
    {
        let mut amax = 6.0f32 / 512.0f32;
        for &v in in_blk {
            amax = amax.max(v.abs());
        }
        let s = cpu_fq_round_fmt(amax / 6.0, 3, 1.0 / 64.0);
        for (o, &xi) in out_blk.iter_mut().zip(in_blk.iter()) {
            let v = (xi / s).clamp(-6.0, 6.0);
            *o = cpu_fq_round_fmt(v, 1, 1.0) * s;
        }
    }
    out
}

pub fn ds41_cpu_fake_quant_fp4_pow2_32_f32(src: &[f32]) -> Vec<f32> {
    assert!(src.len().is_multiple_of(32));
    let floor_v = 6.0f32 * f32::from_bits(0x0080_0000);
    let mut out = vec![0.0f32; src.len()];
    for (in_blk, out_blk) in src
        .as_chunks::<32>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<32>().0)
    {
        let mut amax = floor_v;
        for &v in in_blk {
            amax = amax.max(v.abs());
        }
        let s = cpu_fq_pow2_ceil(amax / 6.0);
        for (o, &xi) in out_blk.iter_mut().zip(in_blk.iter()) {
            let v = (xi / s).clamp(-6.0, 6.0);
            *o = cpu_fq_round_fmt(v, 1, 1.0) * s;
        }
    }
    out
}

pub fn ds41_cpu_kv_pack_nvfp4_row(row: &[f32]) -> Vec<u8> {
    assert!(!row.is_empty() && row.len().is_multiple_of(16));
    let n_blks = row.len() / 16;
    let mut out = vec![0u8; n_blks * DS41_NVFP4_BLOCK_BYTES];
    for (b, in_blk) in row.as_chunks::<16>().0.iter().enumerate() {
        let mut amax = 6.0f32 / 512.0f32;
        for &v in in_blk {
            amax = amax.max(v.abs());
        }
        let s_raw = cpu_fq_round_fmt(amax / 6.0, 3, 1.0 / 64.0).min(448.0);
        let sb = ds41_f32_to_fp8_e4m3(s_raw);
        let s = ds41_fp8_e4m3_to_f32(sb);
        let dst = &mut out[b * 9..(b + 1) * 9];
        dst[0] = sb;
        for j in 0..8 {
            let x0 = in_blk[2 * j];
            let x1 = in_blk[2 * j + 1];
            let q0 = cpu_fq_round_fmt((x0 / s).clamp(-6.0, 6.0), 1, 1.0);
            let q1 = cpu_fq_round_fmt((x1 / s).clamp(-6.0, 6.0), 1, 1.0);
            let c0 = cpu_f32_to_e2m1_code(q0, x0);
            let c1 = cpu_f32_to_e2m1_code(q1, x1);
            dst[1 + j] = (c0 & 0x0f) | ((c1 & 0x0f) << 4);
        }
    }
    out
}

pub fn ds41_cpu_kv_unpack_nvfp4_row(packed: &[u8], d_head: usize) -> Vec<f32> {
    assert!(d_head > 0 && d_head.is_multiple_of(16));
    assert_eq!(packed.len(), (d_head / 16) * DS41_NVFP4_BLOCK_BYTES);
    let mut out = vec![0.0f32; d_head];
    for b in 0..(d_head / 16) {
        let blk = &packed[b * 9..(b + 1) * 9];
        let s = ds41_fp8_e4m3_to_f32(blk[0]);
        for j in 0..8 {
            let byte = blk[1 + j];
            out[b * 16 + 2 * j] = s * ds41_e2m1_to_f32(byte & 0x0f);
            out[b * 16 + 2 * j + 1] = s * ds41_e2m1_to_f32(byte >> 4);
        }
    }
    out
}

pub fn ds41_cpu_idxk_pack_mxfp4_row(row: &[f32]) -> Vec<u8> {
    assert!(!row.is_empty() && row.len().is_multiple_of(32));
    let floor_v = 6.0f32 * f32::from_bits(0x0080_0000);
    let n_blks = row.len() / 32;
    let mut out = vec![0u8; n_blks * DS41_MXFP4_BLOCK_BYTES];
    for (b, in_blk) in row.as_chunks::<32>().0.iter().enumerate() {
        let mut amax = floor_v;
        for &v in in_blk {
            amax = amax.max(v.abs());
        }
        let s = cpu_fq_pow2_ceil(amax / 6.0);
        let mut e8 = ((s.to_bits() >> 23) & 0xff) as u8;
        if e8 == 0 {
            e8 = 1;
        } else if e8 == 255 {
            e8 = 254;
        }
        let s_dec = ds41_ue8m0_to_f32(e8);
        let dst = &mut out[b * 17..(b + 1) * 17];
        dst[0] = e8;
        for j in 0..16 {
            let x0 = in_blk[j];
            let x1 = in_blk[j + 16];
            let q0 = cpu_fq_round_fmt((x0 / s_dec).clamp(-6.0, 6.0), 1, 1.0);
            let q1 = cpu_fq_round_fmt((x1 / s_dec).clamp(-6.0, 6.0), 1, 1.0);
            let c0 = cpu_f32_to_e2m1_code(q0, x0);
            let c1 = cpu_f32_to_e2m1_code(q1, x1);
            dst[1 + j] = (c0 & 0x0f) | ((c1 & 0x0f) << 4);
        }
    }
    out
}

pub fn ds41_cpu_idxk_unpack_mxfp4_row(packed: &[u8], id_dim: usize) -> Vec<f32> {
    assert!(id_dim > 0 && id_dim.is_multiple_of(32));
    assert_eq!(packed.len(), (id_dim / 32) * DS41_MXFP4_BLOCK_BYTES);
    let mut out = vec![0.0f32; id_dim];
    for b in 0..(id_dim / 32) {
        let blk = &packed[b * 17..(b + 1) * 17];
        let s = ds41_ue8m0_to_f32(blk[0]);
        for j in 0..16 {
            let byte = blk[1 + j];
            out[b * 32 + j] = s * ds41_e2m1_to_f32(byte & 0x0f);
            out[b * 32 + j + 16] = s * ds41_e2m1_to_f32(byte >> 4);
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub fn ds41_cpu_swa_ring_write_bf16(
    kv_in: &[f32],
    positions: Option<&[i32]>,
    swa_ring: &mut [u16],
    mut swa_ring_pos: Option<&mut [i32]>,
    num_tokens: usize,
    d_head: usize,
    raw_cap: usize,
    pos_offset: i32,
    apply_fp8_fake_quant: bool,
) -> Vec<f32> {
    assert_eq!(kv_in.len(), num_tokens * d_head);
    assert_eq!(swa_ring.len(), raw_cap * d_head);
    assert!(d_head.is_multiple_of(32));
    if let Some(ref rp) = swa_ring_pos {
        assert_eq!(rp.len(), raw_cap);
    }
    let fq = if apply_fp8_fake_quant {
        ds41_cpu_fake_quant_fp8_pow2_32_f32(kv_in)
    } else {
        kv_in.to_vec()
    };
    for t in 0..num_tokens {
        let p = positions.map_or(t as i32, |ps| ps[t]) + pos_offset;
        let slot = p.rem_euclid(raw_cap as i32) as usize;
        if let Some(rp) = swa_ring_pos.as_deref_mut() {
            rp[slot] = p;
        }
        for d in 0..d_head {
            swa_ring[slot * d_head + d] = ds41_f32_to_bf16(fq[t * d_head + d]);
        }
    }
    fq
}

pub fn ds41_cpu_kv_compress_pool2_f32(
    st_kv: &mut [f32],
    st_sc: &mut [f32],
    cur_kv: &[f32],
    cur_sc: &[f32],
    num_tokens: usize,
    d_head: usize,
    pos0: usize,
) -> Vec<f32> {
    assert_eq!(st_kv.len(), 2 * d_head);
    assert_eq!(st_sc.len(), 2 * d_head);
    assert_eq!(cur_kv.len(), num_tokens * d_head);
    assert_eq!(cur_sc.len(), num_tokens * d_head);

    let prev_kv = st_kv.to_vec();
    let prev_sc = st_sc.to_vec();
    let mut out = vec![0.0f32; num_tokens * d_head];

    for t in 0..num_tokens {
        let p = pos0 + t;
        let g0 = (p / 2) * 2;
        let q0 = g0;
        let q1 = if p > g0 { g0 + 1 } else { g0 };
        for d in 0..d_head {
            let (kv0, sc0) = if q0 >= pos0 {
                (
                    cur_kv[(q0 - pos0) * d_head + d],
                    cur_sc[(q0 - pos0) * d_head + d],
                )
            } else {
                (
                    prev_kv[(q0 & 1) * d_head + d],
                    prev_sc[(q0 & 1) * d_head + d],
                )
            };
            let (kv1, sc1) = if q1 >= pos0 {
                (
                    cur_kv[(q1 - pos0) * d_head + d],
                    cur_sc[(q1 - pos0) * d_head + d],
                )
            } else {
                (
                    prev_kv[(q1 & 1) * d_head + d],
                    prev_sc[(q1 & 1) * d_head + d],
                )
            };
            let m = sc0.max(sc1);
            let e0 = (sc0 - m).exp();
            let e1 = (sc1 - m).exp();
            out[t * d_head + d] = (kv0 * e0 + kv1 * e1) / (e0 + e1);
        }
    }

    let keep = num_tokens.min(2);
    for j in 0..keep {
        let src_t = num_tokens - keep + j;
        let slot = (pos0 + src_t) & 1;
        st_kv[slot * d_head..(slot + 1) * d_head]
            .copy_from_slice(&cur_kv[src_t * d_head..(src_t + 1) * d_head]);
        st_sc[slot * d_head..(slot + 1) * d_head]
            .copy_from_slice(&cur_sc[src_t * d_head..(src_t + 1) * d_head]);
    }

    out
}

#[allow(clippy::too_many_arguments)]
pub fn ds41_cpu_lightning_indexer_scores_mxfp4(
    iq: &[f32],
    iw: &[f32],
    idxk_cache: &[u8],
    block_table: Option<&[u32]>,
    nvis: Option<&[i32]>,
    cand_blocks: Option<&[i32]>,
    q_count: usize,
    gcap: usize,
    n_heads: usize,
    id_dim: usize,
    page_size: usize,
    cand_k: usize,
    cand_block_size: usize,
    weight_scale: f32,
) -> Vec<f32> {
    assert_eq!(iq.len(), q_count * n_heads * id_dim);
    assert_eq!(iw.len(), q_count * n_heads);
    assert!(id_dim > 0 && id_dim.is_multiple_of(32));
    if let Some(nv) = nvis {
        assert_eq!(nv.len(), q_count);
    }
    if let Some(cb) = cand_blocks {
        assert_eq!(cb.len(), q_count * cand_k);
    }
    let row_bytes = (id_dim / 32) * DS41_MXFP4_BLOCK_BYTES;
    let mut k_rows = vec![0.0f32; gcap * id_dim];
    for k in 0..gcap {
        let byte_off = if let Some(bt) = block_table
            && page_size > 0
        {
            let pid = bt[k / page_size] as usize;
            let poff = k % page_size;
            (pid * page_size + poff) * row_bytes
        } else {
            k * row_bytes
        };
        let dec =
            ds41_cpu_idxk_unpack_mxfp4_row(&idxk_cache[byte_off..byte_off + row_bytes], id_dim);
        k_rows[k * id_dim..(k + 1) * id_dim].copy_from_slice(&dec);
    }

    let mut out = vec![f32::NEG_INFINITY; q_count * gcap];
    for q in 0..q_count {
        let nv = nvis.map_or(gcap as i32, |v| v[q]).max(0) as usize;
        let vis_lim = nv.min(gcap);
        for k in 0..vis_lim {
            if let Some(cb) = cand_blocks
                && cand_k > 0
                && cand_block_size > 0
            {
                let blk = (k / cand_block_size) as i32;
                let cq = &cb[q * cand_k..(q + 1) * cand_k];
                if !cq.contains(&blk) {
                    continue;
                }
            }
            let kr = &k_rows[k * id_dim..(k + 1) * id_dim];
            let mut sc = 0.0f32;
            for h in 0..n_heads {
                let qh = &iq[(q * n_heads + h) * id_dim..(q * n_heads + h + 1) * id_dim];
                let mut dot = 0.0f32;
                for d in 0..id_dim {
                    dot += qh[d] * kr[d];
                }
                if dot > 0.0 {
                    sc += (iw[q * n_heads + h] * weight_scale) * dot;
                }
            }
            out[q * gcap + k] = sc;
        }
    }
    out
}

pub fn ds41_cpu_cand_block_select(
    scores: &[f32],
    nvis: Option<&[i32]>,
    q_count: usize,
    gcap: usize,
    cbs: usize,
    cb: usize,
    sort_ascending: bool,
) -> Vec<i32> {
    assert_eq!(scores.len(), q_count * gcap);
    assert!(cbs > 0 && cb > 0);
    let nblk = gcap.div_ceil(cbs);
    let ncb = cb.min(nblk);
    let mut out = vec![0i32; q_count * ncb];
    for q in 0..q_count {
        let nv = nvis.map_or(gcap as i32, |v| v[q]);
        let pinned = if nv > 0 { (nv - 1) / (cbs as i32) } else { -1 };
        let sc_row = &scores[q * gcap..(q + 1) * gcap];
        let mut keys: Vec<(u64, i32)> = Vec::with_capacity(nblk);
        for blk in 0..nblk {
            let k0 = blk * cbs;
            let k1 = (k0 + cbs).min(gcap);
            let mut mx = sc_row[k0];
            for &v in &sc_row[k0 + 1..k1] {
                mx = mx.max(v);
            }
            if blk as i32 == pinned {
                mx += 1.0e30f32;
            }
            let key = ((ds41_cpu_ord_desc_f32(mx) as u64) << 32) | (blk as u64);
            keys.push((key, blk as i32));
        }
        keys.sort_unstable_by_key(|&(k, _)| k);
        let mut picked: Vec<i32> = keys[..ncb].iter().map(|&(_, b)| b).collect();
        if sort_ascending {
            picked.sort_unstable();
        }
        out[q * ncb..(q + 1) * ncb].copy_from_slice(&picked);
    }
    out
}

pub fn ds41_cpu_indexer_topk_sorted(
    scores: &[f32],
    nvis: Option<&[i32]>,
    q_count: usize,
    gcap: usize,
    top_k: usize,
) -> (Vec<i32>, Vec<f32>) {
    assert_eq!(scores.len(), q_count * gcap);
    assert!(top_k > 0);
    let k_pick = top_k.min(gcap);
    let mut sel = vec![0i32; q_count * k_pick];
    let mut selm = vec![f32::NEG_INFINITY; q_count * k_pick];
    for q in 0..q_count {
        let nv = nvis.map_or(gcap as i32, |v| v[q]);
        let sc_row = &scores[q * gcap..(q + 1) * gcap];
        let mut keys: Vec<(u64, i32)> = (0..gcap)
            .map(|idx| {
                let key = ((ds41_cpu_ord_desc_f32(sc_row[idx]) as u64) << 32) | (idx as u64);
                (key, idx as i32)
            })
            .collect();
        keys.sort_unstable_by_key(|&(k, _)| k);
        let mut picked: Vec<i32> = keys[..k_pick].iter().map(|&(_, i)| i).collect();
        picked.sort_unstable();
        for (j, &idx) in picked.iter().enumerate() {
            sel[q * k_pick + j] = idx;
            selm[q * k_pick + j] = if idx >= 0 && idx < nv {
                0.0
            } else {
                f32::NEG_INFINITY
            };
        }
    }
    (sel, selm)
}

#[allow(clippy::too_many_arguments)]
pub fn ds41_cpu_csa_flash_attn_d512_f32(
    q: &[f32],
    swa_kv: &[f32],
    swa_indices: Option<&[i32]>,
    swa_len: usize,
    comp_kv: Option<&[f32]>,
    comp_indices: Option<&[i32]>,
    comp_topk: usize,
    attn_sinks: Option<&[f32]>,
    num_tokens: usize,
    n_head: usize,
    scale: f32,
) -> Vec<f32> {
    assert_eq!(q.len(), num_tokens * n_head * 512);
    assert!(swa_kv.len().is_multiple_of(512));
    let swa_cap = swa_kv.len() / 512;
    if let Some(si) = swa_indices {
        assert_eq!(si.len(), num_tokens * swa_len);
    }
    let comp_cap = comp_kv.map_or(0, |ck| {
        assert!(ck.len().is_multiple_of(512));
        ck.len() / 512
    });
    if let Some(ci) = comp_indices {
        assert_eq!(ci.len(), num_tokens * comp_topk);
    }
    if let Some(sinks) = attn_sinks {
        assert_eq!(sinks.len(), n_head);
    }

    let mut out = vec![0.0f32; num_tokens * n_head * 512];
    for t in 0..num_tokens {
        let mut rows: Vec<&[f32]> = Vec::with_capacity(swa_len + comp_topk);
        for k in 0..swa_len {
            let idx = swa_indices.map_or(k as i32, |si| si[t * swa_len + k]);
            if idx >= 0 && (idx as usize) < swa_cap {
                let r = idx as usize;
                rows.push(&swa_kv[r * 512..(r + 1) * 512]);
            }
        }
        if let (Some(ck), Some(ci)) = (comp_kv, comp_indices) {
            for k in 0..comp_topk {
                let idx = ci[t * comp_topk + k];
                if idx >= 0 && (idx as usize) < comp_cap {
                    let r = idx as usize;
                    rows.push(&ck[r * 512..(r + 1) * 512]);
                }
            }
        }

        for h in 0..n_head {
            let qh = &q[(t * n_head + h) * 512..(t * n_head + h + 1) * 512];
            let oh = &mut out[(t * n_head + h) * 512..(t * n_head + h + 1) * 512];
            let mut scores = Vec::with_capacity(rows.len());
            let mut mx = attn_sinks.map_or(f32::NEG_INFINITY, |s| s[h]);
            for kv_row in &rows {
                let mut dot = 0.0f32;
                for d in 0..512 {
                    dot += qh[d] * kv_row[d];
                }
                let sc = dot * scale;
                mx = mx.max(sc);
                scores.push(sc);
            }
            let mut den = attn_sinks.map_or(0.0f32, |s| (s[h] - mx).exp());
            for (&sc, kv_row) in scores.iter().zip(rows.iter()) {
                let p = (sc - mx).exp();
                den += p;
                for d in 0..512 {
                    oh[d] += p * kv_row[d];
                }
            }
            if den > 0.0 {
                for v in oh.iter_mut() {
                    *v /= den;
                }
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub fn ds41_cpu_csa_flash_attn_d512_mixed(
    q: &[f32],
    q_positions: Option<&[i32]>,
    swa_ring_bf16: Option<&[u16]>,
    swa_ring_pos: Option<&[i32]>,
    cur_kv_f32: Option<&[f32]>,
    comp_kv_nvfp4: Option<&[u8]>,
    block_table: Option<&[u32]>,
    comp_indices: Option<&[i32]>,
    comp_mask: Option<&[f32]>,
    comp_nvis: Option<&[i32]>,
    attn_sinks: Option<&[f32]>,
    q_len: usize,
    n_head: usize,
    raw_cap: usize,
    swa_window: usize,
    page_size: usize,
    comp_cap: usize,
    comp_topk: usize,
    pos_offset: i32,
    cur_kv_pos0: i32,
    scale: f32,
    apply_inv_rope: bool,
    ratio: u32,
    rope_theta: f32,
    yarn: Ds41YarnConfig,
) -> Vec<f32> {
    ds41_cpu_csa_flash_attn_d512_mixed_bidir(
        q,
        q_positions,
        swa_ring_bf16,
        swa_ring_pos,
        cur_kv_f32,
        comp_kv_nvfp4,
        block_table,
        comp_indices,
        comp_mask,
        comp_nvis,
        attn_sinks,
        q_len,
        n_head,
        raw_cap,
        swa_window,
        page_size,
        comp_cap,
        comp_topk,
        pos_offset,
        cur_kv_pos0,
        scale,
        apply_inv_rope,
        false,
        ratio,
        rope_theta,
        yarn,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn ds41_cpu_csa_flash_attn_d512_mixed_bidir(
    q: &[f32],
    q_positions: Option<&[i32]>,
    swa_ring_bf16: Option<&[u16]>,
    swa_ring_pos: Option<&[i32]>,
    cur_kv_f32: Option<&[f32]>,
    comp_kv_nvfp4: Option<&[u8]>,
    block_table: Option<&[u32]>,
    comp_indices: Option<&[i32]>,
    comp_mask: Option<&[f32]>,
    comp_nvis: Option<&[i32]>,
    attn_sinks: Option<&[f32]>,
    q_len: usize,
    n_head: usize,
    raw_cap: usize,
    swa_window: usize,
    page_size: usize,
    comp_cap: usize,
    comp_topk: usize,
    pos_offset: i32,
    cur_kv_pos0: i32,
    scale: f32,
    apply_inv_rope: bool,
    bidir_block: bool,
    ratio: u32,
    rope_theta: f32,
    yarn: Ds41YarnConfig,
) -> Vec<f32> {
    assert_eq!(q.len(), q_len * n_head * 512);
    let mut out = vec![0.0f32; q_len * n_head * 512];

    for t in 0..q_len {
        let q_pos = q_positions.map_or(t as i32, |ps| ps[t]) + pos_offset;
        let mut rows: Vec<[f32; 512]> = Vec::new();

        let (p_lo, p_hi, has_range) = if bidir_block {
            let lo = ((cur_kv_pos0 - 1) - (swa_window as i32) + 1).max(0);
            let hi = cur_kv_pos0 + (q_len as i32) - 1;
            (lo, hi, hi >= lo)
        } else {
            let lo = (q_pos - (swa_window as i32) + 1).max(0);
            (lo, q_pos, swa_window > 0 && q_pos >= lo)
        };

        if has_range {
            for raw_p in p_lo..=p_hi {
                if let Some(ckv) = cur_kv_f32
                    && raw_p >= cur_kv_pos0
                    && raw_p < cur_kv_pos0 + (q_len as i32)
                {
                    let idx = (raw_p - cur_kv_pos0) as usize;
                    let mut arr = [0.0f32; 512];
                    arr.copy_from_slice(&ckv[idx * 512..(idx + 1) * 512]);
                    rows.push(arr);
                } else if (!bidir_block || raw_p < cur_kv_pos0)
                    && swa_window > 0
                    && let Some(ring) = swa_ring_bf16
                    && raw_cap > 0
                {
                    let rslot = raw_p.rem_euclid(raw_cap as i32) as usize;
                    if swa_ring_pos.is_none_or(|rp| rp[rslot] == raw_p) {
                        let mut arr = [0.0f32; 512];
                        for (d, dst) in arr.iter_mut().enumerate() {
                            *dst = ds41_bf16_to_f32(ring[rslot * 512 + d]);
                        }
                        rows.push(arr);
                    }
                }
            }
        }

        if let (Some(comp), Some(ci)) = (comp_kv_nvfp4, comp_indices) {
            for c in 0..comp_topk {
                let c_row = ci[t * comp_topk + c];
                let mask_ok = comp_mask.is_none_or(|m| m[t * comp_topk + c] > -1.0e30);
                let nvis_ok = comp_nvis.is_none_or(|nv| c_row < nv[t]);
                if c_row >= 0
                    && (comp_cap == 0 || (c_row as usize) < comp_cap)
                    && mask_ok
                    && nvis_ok
                {
                    let r = c_row as usize;
                    let byte_off = if let Some(bt) = block_table
                        && page_size > 0
                    {
                        let pid = bt[r / page_size] as usize;
                        let poff = r % page_size;
                        (pid * page_size + poff) * DS41_NVFP4_D512_ROW_BYTES
                    } else {
                        r * DS41_NVFP4_D512_ROW_BYTES
                    };
                    let dec = ds41_cpu_kv_unpack_nvfp4_row(
                        &comp[byte_off..byte_off + DS41_NVFP4_D512_ROW_BYTES],
                        512,
                    );
                    let mut arr = [0.0f32; 512];
                    arr.copy_from_slice(&dec);
                    rows.push(arr);
                }
            }
        }

        for h in 0..n_head {
            let qh = &q[(t * n_head + h) * 512..(t * n_head + h + 1) * 512];
            let oh = &mut out[(t * n_head + h) * 512..(t * n_head + h + 1) * 512];
            let mut mx = attn_sinks.map_or(f32::NEG_INFINITY, |s| s[h]);
            let mut scores = Vec::with_capacity(rows.len());
            for kv_row in &rows {
                let mut dot = 0.0f32;
                for d in 0..512 {
                    dot += qh[d] * kv_row[d];
                }
                let sc = dot * scale;
                mx = mx.max(sc);
                scores.push(sc);
            }
            let mut den = if mx.is_finite() {
                attn_sinks.map_or(0.0f32, |s| (s[h] - mx).exp())
            } else {
                0.0f32
            };
            for (&sc, kv_row) in scores.iter().zip(rows.iter()) {
                let p = (sc - mx).exp();
                den += p;
                for d in 0..512 {
                    oh[d] += p * kv_row[d];
                }
            }
            if den > 0.0 {
                for v in oh.iter_mut() {
                    *v /= den;
                }
            }
        }
    }

    if apply_inv_rope {
        ds41_cpu_rope_tail64_normal_f32(
            &out,
            q_positions,
            q_len,
            n_head,
            512,
            pos_offset,
            ratio,
            true,
            rope_theta,
            yarn,
        )
    } else {
        out
    }
}

pub fn ds41_cpu_quantize_dequantize_q8_1_f32(src: &[f32], apply_fp8_fake_quant: bool) -> Vec<f32> {
    assert!(src.len().is_multiple_of(32));
    let act = if apply_fp8_fake_quant {
        ds41_cpu_fake_quant_fp8_pow2_32_f32(src)
    } else {
        src.to_vec()
    };
    let mut out = vec![0.0f32; act.len()];
    for (in_q, out_q) in act
        .as_chunks::<4>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<4>().0)
    {
        let mut amax = 0.0f32;
        for &v in in_q {
            amax = amax.max(v.abs());
        }
        let d = amax * (1.0f32 / 8_323_071.0f32);
        let inv_d = if amax > 0.0 {
            8_323_071.0f32 / amax
        } else {
            0.0
        };
        for (o, &v) in out_q.iter_mut().zip(in_q.iter()) {
            let qi = (v * inv_d)
                .round_ties_even()
                .clamp(-8_323_071.0, 8_323_071.0) as i32;
            *o = d * (qi as f32);
        }
    }
    out
}

pub fn ds41_cpu_quantize_q8_0_row(src: &[f32]) -> Vec<u8> {
    assert!(src.len().is_multiple_of(32));
    let mut out = Vec::with_capacity((src.len() / 32) * 34);
    for blk in src.as_chunks::<32>().0 {
        let mut amax = 0.0f32;
        for &v in blk {
            amax = amax.max(v.abs());
        }
        let d_f16 = ds41_f32_to_f16(amax / 127.0);
        let d = ds41_f16_to_f32(d_f16);
        let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&d_f16.to_le_bytes());
        for &v in blk {
            let q = (v * inv_d).round().clamp(-127.0, 127.0) as i8;
            out.push(q as u8);
        }
    }
    out
}

pub fn ds41_cpu_dequantize_q8_0_row(packed: &[u8], k: usize) -> Vec<f32> {
    assert!(k.is_multiple_of(32));
    assert_eq!(packed.len(), (k / 32) * 34);
    let mut out = vec![0.0f32; k];
    for b in 0..(k / 32) {
        let blk = &packed[b * 34..(b + 1) * 34];
        let d = ds41_f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        for j in 0..32 {
            out[b * 32 + j] = d * ((blk[2 + j] as i8) as f32);
        }
    }
    out
}

pub fn ds41_cpu_quantize_q6_k_row(src: &[f32]) -> Vec<u8> {
    assert!(src.len().is_multiple_of(256));
    let n_sb = src.len() / 256;
    let mut out = vec![0u8; n_sb * 210];
    for (sb, chunk) in src.as_chunks::<256>().0.iter().enumerate() {
        let mut sc_f = [0.0f32; 16];
        let mut max_sc = 0.0f32;
        for g in 0..16 {
            let sub = &chunk[g * 16..(g + 1) * 16];
            let mut amax = 0.0f32;
            for &v in sub {
                amax = amax.max(v.abs());
            }
            sc_f[g] = amax / 31.0;
            max_sc = max_sc.max(sc_f[g]);
        }
        let d_f16 = ds41_f32_to_f16(max_sc / 127.0);
        let d = ds41_f16_to_f32(d_f16);
        let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
        let mut sc_i8 = [0i8; 16];
        for g in 0..16 {
            sc_i8[g] = (sc_f[g] * inv_d).round().clamp(-127.0, 127.0) as i8;
        }
        let mut q6 = [32u8; 256];
        for g in 0..16 {
            let eff = d * (sc_i8[g] as f32);
            let inv_eff = if eff.abs() > 0.0 { 1.0 / eff } else { 0.0 };
            for j in 0..16 {
                let v = chunk[g * 16 + j];
                let qi = (v * inv_eff).round().clamp(-32.0, 31.0) as i32 + 32;
                q6[g * 16 + j] = qi as u8;
            }
        }
        let dst = &mut out[sb * 210..(sb + 1) * 210];
        for half in 0..2 {
            for l in 0..32 {
                let q1 = q6[half * 128 + l];
                let q2 = q6[half * 128 + l + 32];
                let q3 = q6[half * 128 + l + 64];
                let q4 = q6[half * 128 + l + 96];
                dst[half * 64 + l] = (q1 & 0x0f) | ((q3 & 0x0f) << 4);
                dst[half * 64 + 32 + l] = (q2 & 0x0f) | ((q4 & 0x0f) << 4);
                dst[128 + half * 32 + l] = ((q1 >> 4) & 3)
                    | (((q2 >> 4) & 3) << 2)
                    | (((q3 >> 4) & 3) << 4)
                    | (((q4 >> 4) & 3) << 6);
            }
        }
        for g in 0..16 {
            dst[192 + g] = sc_i8[g] as u8;
        }
        dst[208..210].copy_from_slice(&d_f16.to_le_bytes());
    }
    out
}

pub fn ds41_cpu_dequantize_q6_k_row(packed: &[u8], k: usize) -> Vec<f32> {
    assert!(k.is_multiple_of(256));
    assert_eq!(packed.len(), (k / 256) * 210);
    let mut out = vec![0.0f32; k];
    for sb in 0..(k / 256) {
        let blk = &packed[sb * 210..(sb + 1) * 210];
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let sc = &blk[192..208];
        let d = ds41_f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
        for half in 0..2 {
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql[half * 64 + l] & 0x0f) | ((qh[half * 32 + l] & 3) << 4)) as i32 - 32;
                let q2 = ((ql[half * 64 + 32 + l] & 0x0f) | (((qh[half * 32 + l] >> 2) & 3) << 4))
                    as i32
                    - 32;
                let q3 =
                    ((ql[half * 64 + l] >> 4) | (((qh[half * 32 + l] >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((ql[half * 64 + 32 + l] >> 4) | (((qh[half * 32 + l] >> 6) & 3) << 4))
                    as i32
                    - 32;
                let base = sb * 256 + half * 128;
                out[base + l] = d * ((sc[half * 8 + is] as i8) as f32) * (q1 as f32);
                out[base + l + 32] = d * ((sc[half * 8 + is + 2] as i8) as f32) * (q2 as f32);
                out[base + l + 64] = d * ((sc[half * 8 + is + 4] as i8) as f32) * (q3 as f32);
                out[base + l + 96] = d * ((sc[half * 8 + is + 6] as i8) as f32) * (q4 as f32);
            }
        }
    }
    out
}

pub fn ds41_cpu_grouped_wo_a_f32(
    o_in: &[f32],
    wo_a_f32: &[f32],
    num_tokens: usize,
    o_groups: usize,
    ogd: usize,
    o_lora: usize,
    attn_o_fp8: bool,
) -> Vec<f32> {
    assert_eq!(o_in.len(), num_tokens * o_groups * ogd);
    assert_eq!(wo_a_f32.len(), o_groups * o_lora * ogd);
    let act = if attn_o_fp8 {
        ds41_cpu_fake_quant_fp8_pow2_32_f32(o_in)
    } else {
        o_in.to_vec()
    };
    let mut out = vec![0.0f32; num_tokens * o_groups * o_lora];
    for t in 0..num_tokens {
        for g in 0..o_groups {
            let x_row = &act[(t * o_groups + g) * ogd..(t * o_groups + g + 1) * ogd];
            let y_row = &mut out[(t * o_groups + g) * o_lora..(t * o_groups + g + 1) * o_lora];
            for r in 0..o_lora {
                let w_row = &wo_a_f32[(g * o_lora + r) * ogd..(g * o_lora + r + 1) * ogd];
                let mut acc = 0.0f32;
                for k in 0..ogd {
                    acc += w_row[k] * x_row[k];
                }
                y_row[r] = acc;
            }
        }
    }
    out
}

pub fn ds41_cpu_rms_norm_f32(
    x: &[f32],
    weight: Option<&[f32]>,
    rows: usize,
    hidden_size: usize,
    eps: f32,
) -> Vec<f32> {
    assert_eq!(x.len(), rows * hidden_size);
    if let Some(w) = weight {
        assert_eq!(w.len(), hidden_size);
    }
    let mut out = vec![0.0f32; rows * hidden_size];
    for r in 0..rows {
        let xr = &x[r * hidden_size..(r + 1) * hidden_size];
        let mut sq = 0.0f64;
        for &v in xr {
            let d = v as f64;
            sq += d * d;
        }
        let inv_rms = (1.0 / (sq / (hidden_size as f64) + (eps as f64)).sqrt()) as f32;
        for i in 0..hidden_size {
            let wv = weight.map_or(1.0, |w| w[i]);
            out[r * hidden_size + i] = (xr[i] * inv_rms) * wv;
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub fn ds41_cpu_dense_lora_add_f32(
    x: &[f32],
    lora_a: &[f32],
    lora_b: &[f32],
    y: &mut [f32],
    num_tokens: usize,
    in_features: usize,
    out_features: usize,
    rank: usize,
    scale: f32,
) {
    assert_eq!(x.len(), num_tokens * in_features);
    assert_eq!(lora_a.len(), rank * in_features);
    assert_eq!(lora_b.len(), out_features * rank);
    assert_eq!(y.len(), num_tokens * out_features);
    if rank == 0 || scale == 0.0 {
        return;
    }
    let mut hidden = vec![0.0f32; rank];
    for t in 0..num_tokens {
        let xt = &x[t * in_features..(t + 1) * in_features];
        for r in 0..rank {
            let ar = &lora_a[r * in_features..(r + 1) * in_features];
            let mut acc = 0.0f64;
            for k in 0..in_features {
                acc += (ar[k] as f64) * (xt[k] as f64);
            }
            hidden[r] = (acc as f32) * scale;
        }
        let yt = &mut y[t * out_features..(t + 1) * out_features];
        for (n, yn) in yt.iter_mut().enumerate() {
            let br = &lora_b[n * rank..(n + 1) * rank];
            let mut acc = 0.0f64;
            for r in 0..rank {
                acc += (br[r] as f64) * (hidden[r] as f64);
            }
            *yn += acc as f32;
        }
    }
}

pub fn ds41_cpu_gumbel_from_counter(seed: u64, step_idx: u32, vocab_idx: u32) -> f32 {
    let mut z = seed ^ (((step_idx as u64) << 32) | (vocab_idx as u64));
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    let r = (z >> 32) as u32;
    let u = (((r as f32) + 0.5) * (1.0 / 4_294_967_296.0)).clamp(1.0e-7, 1.0 - 1.0e-7);
    -(-u.ln()).ln()
}

#[allow(clippy::too_many_arguments)]
pub fn ds41_cpu_dspark_markov_conf_step(
    logits: &[f32],
    hn: &[f32],
    markov_w1_f32: &[f32],
    markov_w2_f32: &[f32],
    conf_proj: &[f32],
    prev_tok: usize,
    gumbel_noise: Option<&[f32]>,
    vocab_size: usize,
    hidden_size: usize,
    markov_dim: usize,
    temperature: f32,
    rng_seed: u64,
    step_idx: u32,
    conf_bias: f32,
    apply_sigmoid: bool,
) -> (i32, f32, Vec<f32>) {
    assert_eq!(logits.len(), vocab_size);
    assert_eq!(hn.len(), hidden_size);
    assert_eq!(markov_w1_f32.len(), vocab_size * markov_dim);
    assert_eq!(markov_w2_f32.len(), vocab_size * markov_dim);
    assert_eq!(conf_proj.len(), hidden_size + markov_dim);
    let ptok = if prev_tok < vocab_size { prev_tok } else { 0 };
    let e = &markov_w1_f32[ptok * markov_dim..(ptok + 1) * markov_dim];

    let mut conf_dot = 0.0f32;
    for d in 0..hidden_size {
        conf_dot += conf_proj[d] * hn[d];
    }
    for m in 0..markov_dim {
        conf_dot += conf_proj[hidden_size + m] * e[m];
    }
    let c_raw = conf_dot + conf_bias;
    let conf = if apply_sigmoid {
        1.0 / (1.0 + (-c_raw).exp())
    } else {
        c_raw
    };

    let sampled = temperature > 0.0;
    let inv_t = if sampled { 1.0 / temperature } else { 1.0 };
    let mut adj = vec![0.0f32; vocab_size];
    let mut best_key = u64::MAX;
    for v in 0..vocab_size {
        let w2_row = &markov_w2_f32[v * markov_dim..(v + 1) * markov_dim];
        let mut bias_v = 0.0f32;
        for m in 0..markov_dim {
            bias_v += w2_row[m] * e[m];
        }
        let li = logits[v] + bias_v;
        adj[v] = li;
        let sc = if sampled {
            let gum = gumbel_noise.map_or_else(
                || ds41_cpu_gumbel_from_counter(rng_seed, step_idx, v as u32),
                |gn| gn[v],
            );
            li * inv_t + gum
        } else {
            li
        };
        let key = ((ds41_cpu_ord_desc_f32(sc) as u64) << 32) | (v as u64);
        if key < best_key {
            best_key = key;
        }
    }
    let best_tok = (best_key & 0xffff_ffff) as i32;
    (best_tok, conf, adj)
}

#[allow(clippy::too_many_arguments)]
pub fn ds41_cpu_router_sqrt_softplus_topk_f32(
    logits: &[f32],
    bias: Option<&[f32]>,
    vl_bias: Option<&[f32]>,
    is_img: Option<&[u8]>,
    route_bias: Option<&[f32]>,
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    norm_topk: bool,
    weights_scale: f32,
) -> (Vec<i32>, Vec<f32>) {
    assert_eq!(logits.len(), num_tokens * num_experts);
    assert!(top_k > 0 && top_k <= num_experts);
    let mut ids_out = vec![0i32; num_tokens * top_k];
    let mut wts_out = vec![0.0f32; num_tokens * top_k];

    for t in 0..num_tokens {
        let img = vl_bias.is_some() && is_img.is_some_and(|m| m[t] != 0);
        let row = &logits[t * num_experts..(t + 1) * num_experts];
        let mut scores = Vec::with_capacity(num_experts);
        let mut cands: Vec<(u64, usize)> = Vec::with_capacity(num_experts);
        for (e, &xv) in row.iter().enumerate() {
            let sp = if xv > 20.0 { xv } else { xv.exp().ln_1p() };
            let sc = sp.sqrt();
            let mut b = if img {
                vl_bias.unwrap()[e]
            } else {
                bias.map_or(0.0, |bs| bs[e])
            };
            if let Some(rb) = route_bias {
                b += rb[e];
            }
            let sel = sc + b;
            let key = ((ds41_cpu_ord_desc_f32(sel) as u64) << 32) | (e as u64);
            scores.push(sc);
            cands.push((key, e));
        }
        cands.sort_unstable_by_key(|&(k, _)| k);
        let mut picked_scores = Vec::with_capacity(top_k);
        for j in 0..top_k {
            let eid = cands[j].1;
            ids_out[t * top_k + j] = eid as i32;
            picked_scores.push(scores[eid]);
        }
        let sum: f32 = picked_scores.iter().sum();
        for j in 0..top_k {
            let q = if norm_topk {
                picked_scores[j] / (sum + 1e-20)
            } else {
                picked_scores[j]
            };
            wts_out[t * top_k + j] = q * weights_scale;
        }
    }
    (ids_out, wts_out)
}

#[allow(clippy::too_many_arguments)]
pub fn ds41_cpu_engram_gate_add_f32(
    x_state: &mut [f32],
    engram_kv: &[f32],
    wqk: &[f32],
    is_img: Option<&[u8]>,
    num_tokens: usize,
    hidden_size: usize,
    hc_count: usize,
    rms_eps: f32,
) -> Vec<f32> {
    assert_eq!(x_state.len(), num_tokens * hc_count * hidden_size);
    assert_eq!(engram_kv.len(), num_tokens * (hc_count + 1) * hidden_size);
    assert_eq!(wqk.len(), hc_count * hidden_size);
    if let Some(m) = is_img {
        assert_eq!(m.len(), num_tokens);
    }

    let mut gates = vec![0.0f32; num_tokens * hc_count];
    let inv_d = 1.0f32 / (hidden_size as f32);
    let inv_sqrt_d = 1.0f32 / (hidden_size as f32).sqrt();

    for t in 0..num_tokens {
        if is_img.is_some_and(|m| m[t] != 0) {
            continue;
        }
        let kv_t =
            &engram_kv[t * (hc_count + 1) * hidden_size..(t + 1) * (hc_count + 1) * hidden_size];
        let v_vec = &kv_t[hc_count * hidden_size..(hc_count + 1) * hidden_size];
        for h in 0..hc_count {
            let x_vec = &mut x_state
                [(t * hc_count + h) * hidden_size..(t * hc_count + h + 1) * hidden_size];
            let k_vec = &kv_t[h * hidden_size..(h + 1) * hidden_size];
            let w_vec = &wqk[h * hidden_size..(h + 1) * hidden_size];

            let sum_x2: f32 = x_vec.iter().map(|&v| v * v).sum();
            let sum_k2: f32 = k_vec.iter().map(|&v| v * v).sum();
            let inv_rms_x = 1.0 / (sum_x2 * inv_d + rms_eps).sqrt();
            let inv_rms_k = 1.0 / (sum_k2 * inv_d + rms_eps).sqrt();

            let mut dot = 0.0f32;
            for d in 0..hidden_size {
                dot += (x_vec[d] * inv_rms_x) * (k_vec[d] * inv_rms_k) * w_vec[d];
            }
            dot *= inv_sqrt_d;
            let sgn = if dot > 0.0 {
                1.0f32
            } else if dot < 0.0 {
                -1.0f32
            } else {
                0.0f32
            };
            let mag = dot.abs().max(1e-6).sqrt();
            let gate = 1.0 / (1.0 + (-(sgn * mag)).exp());
            gates[t * hc_count + h] = gate;
            for d in 0..hidden_size {
                x_vec[d] += gate * v_vec[d];
            }
        }
    }
    gates
}

pub fn ds41_cpu_vision_2d_rope_f32(
    src: &[f32],
    bias: Option<&[f32]>,
    h_patches: usize,
    w_patches: usize,
    n_heads: usize,
    head_dim: usize,
    rope_theta: f32,
) -> Vec<f32> {
    let n_patches = h_patches * w_patches;
    assert_eq!(src.len(), n_patches * n_heads * head_dim);
    assert!(head_dim > 0 && head_dim.is_multiple_of(4));
    if let Some(b) = bias {
        assert_eq!(b.len(), n_heads * head_dim);
    }
    let half = head_dim / 2;
    let nf = head_dim / 4;
    let mut out = vec![0.0f32; src.len()];

    for p in 0..n_patches {
        let row = (p / w_patches) as f32;
        let col = (p % w_patches) as f32;
        for h in 0..n_heads {
            let base = (p * n_heads + h) * head_dim;
            let b_base = h * head_dim;
            for d in 0..half {
                let mut x1 = src[base + d];
                let mut x2 = src[base + d + half];
                if let Some(b) = bias {
                    x1 += b[b_base + d];
                    x2 += b[b_base + d + half];
                }
                let freq_idx = d % nf;
                let inv_freq = rope_theta.powf(-((2 * freq_idx) as f32) / (half as f32));
                let coord = if d < nf { row } else { col };
                let angle = coord * inv_freq;
                let (sn, cs) = angle.sin_cos();
                out[base + d] = x1 * cs - x2 * sn;
                out[base + d + half] = x2 * cs + x1 * sn;
            }
        }
    }
    out
}

pub fn ds41_cpu_vision_flash_attn_hd64_f32(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    n_patches: usize,
    n_heads: usize,
    scale: f32,
) -> Vec<f32> {
    assert_eq!(q.len(), n_patches * n_heads * 64);
    assert_eq!(k.len(), n_patches * n_heads * 64);
    assert_eq!(v.len(), n_patches * n_heads * 64);
    let mut out = vec![0.0f32; q.len()];

    for qi in 0..n_patches {
        for h in 0..n_heads {
            let qh = &q[(qi * n_heads + h) * 64..(qi * n_heads + h + 1) * 64];
            let mut scores = vec![0.0f32; n_patches];
            let mut mx = f32::NEG_INFINITY;
            for ki in 0..n_patches {
                let kh = &k[(ki * n_heads + h) * 64..(ki * n_heads + h + 1) * 64];
                let mut dot = 0.0f32;
                for d in 0..64 {
                    dot += qh[d] * kh[d];
                }
                let sc = dot * scale;
                mx = mx.max(sc);
                scores[ki] = sc;
            }
            let oh = &mut out[(qi * n_heads + h) * 64..(qi * n_heads + h + 1) * 64];
            let mut den = 0.0f32;
            for (ki, &sc) in scores.iter().enumerate() {
                let p = (sc - mx).exp();
                den += p;
                let vh = &v[(ki * n_heads + h) * 64..(ki * n_heads + h + 1) * 64];
                for d in 0..64 {
                    oh[d] += p * vh[d];
                }
            }
            if den > 0.0 {
                for x in oh.iter_mut() {
                    *x /= den;
                }
            }
        }
    }
    out
}

pub fn ds41_cpu_vision_downsample_concat_f32(
    src: &[f32],
    h_patches: usize,
    w_patches: usize,
    channels: usize,
    scale_factor: usize,
) -> Vec<f32> {
    assert_eq!(src.len(), h_patches * w_patches * channels);
    assert!(scale_factor > 0);
    let out_h = h_patches.div_ceil(scale_factor);
    let out_w = w_patches.div_ceil(scale_factor);
    let mm = scale_factor * scale_factor;
    let out_dim = channels * mm;
    let mut out = vec![0.0f32; out_h * out_w * out_dim];

    for bi in 0..out_h {
        for bj in 0..out_w {
            let out_row = bi * out_w + bj;
            for c in 0..channels {
                for kh in 0..scale_factor {
                    for kw in 0..scale_factor {
                        let py = bi * scale_factor + kh;
                        let px = bj * scale_factor + kw;
                        let f = c * mm + kh * scale_factor + kw;
                        let val = if py < h_patches && px < w_patches {
                            src[(py * w_patches + px) * channels + c]
                        } else {
                            0.0
                        };
                        out[out_row * out_dim + f] = val;
                    }
                }
            }
        }
    }
    out
}

pub fn ds41_cpu_vision_layernorm_f32(
    x: &[f32],
    weight: Option<&[f32]>,
    bias: Option<&[f32]>,
    rows: usize,
    hidden_size: usize,
    eps: f32,
    subtract_mean: bool,
) -> Vec<f32> {
    assert_eq!(x.len(), rows * hidden_size);
    if let Some(w) = weight {
        assert_eq!(w.len(), hidden_size);
    }
    if let Some(b) = bias {
        assert_eq!(b.len(), hidden_size);
    }
    let mut out = vec![0.0f32; rows * hidden_size];
    for r in 0..rows {
        let xr = &x[r * hidden_size..(r + 1) * hidden_size];
        let mean = if subtract_mean {
            xr.iter().map(|&v| v as f64).sum::<f64>() / (hidden_size as f64)
        } else {
            0.0
        };
        let var = xr
            .iter()
            .map(|&v| {
                let d = (v as f64) - mean;
                d * d
            })
            .sum::<f64>()
            / (hidden_size as f64);
        let inv_std = (1.0 / (var + (eps as f64)).sqrt()) as f32;
        let mean_f = mean as f32;
        for i in 0..hidden_size {
            let w = weight.map_or(1.0, |wv| wv[i]);
            let b = bias.map_or(0.0, |bv| bv[i]);
            out[r * hidden_size + i] = ((xr[i] - mean_f) * inv_std) * w + b;
        }
    }
    out
}

unsafe extern "C" {
    fn erf(x: f64) -> f64;
}

pub fn ds41_cpu_add_bias_rows_f32(mat: &mut [f32], bias: &[f32], rows: usize, cols: usize) {
    assert_eq!(mat.len(), rows * cols);
    assert_eq!(bias.len(), cols);
    for r in 0..rows {
        let row = &mut mat[r * cols..(r + 1) * cols];
        for c in 0..cols {
            row[c] += bias[c];
        }
    }
}

pub fn ds41_cpu_add_inplace_f32(dst: &mut [f32], delta: &[f32]) {
    assert_eq!(dst.len(), delta.len());
    for (d, &s) in dst.iter_mut().zip(delta.iter()) {
        *d += s;
    }
}

pub fn ds41_cpu_split_qkv_f32(
    qkv: &[f32],
    rows: usize,
    width: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    assert_eq!(qkv.len(), rows * 3 * width);
    let mut q = vec![0.0f32; rows * width];
    let mut k = vec![0.0f32; rows * width];
    let mut v = vec![0.0f32; rows * width];
    for r in 0..rows {
        let src = &qkv[r * 3 * width..(r + 1) * 3 * width];
        q[r * width..(r + 1) * width].copy_from_slice(&src[0..width]);
        k[r * width..(r + 1) * width].copy_from_slice(&src[width..2 * width]);
        v[r * width..(r + 1) * width].copy_from_slice(&src[2 * width..3 * width]);
    }
    (q, k, v)
}

pub fn ds41_cpu_gelu_erf_inplace_f32(x: &mut [f32]) {
    for v in x.iter_mut() {
        let vd = *v as f64;
        let e = unsafe { erf(vd * std::f64::consts::FRAC_1_SQRT_2) };
        *v = (0.5 * vd * (1.0 + e)) as f32;
    }
}

pub fn ds41_cpu_f32_to_bf16_vec(src: &[f32]) -> Vec<u16> {
    src.iter().copied().map(ds41_f32_to_bf16).collect()
}
