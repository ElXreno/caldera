use crate::sm89_moe_src::SM89_MOE_KERNELS_SRC;
use crate::{
    CuDevicePtr, CuStream, CudaError, CudaRuntimeRef, KernelArg, NvrtcApi, OwnedCuModule,
    OwnedKernelFn,
};
use caldera_hal::DType;
use std::path::Path;
use std::sync::Arc;

pub const SM89_MOE_KERNEL_COUNT: usize = 30;

pub fn compile_sm89_moe_ptx_and_cubin(nvrtc: &NvrtcApi) -> Result<(Vec<u8>, Vec<u8>), CudaError> {
    let cache_dir = crate::default_nvrtc_cache_dir();
    let ptx = nvrtc.compile_cached_with_driver(
        SM89_MOE_KERNELS_SRC,
        "compute_89",
        0,
        cache_dir.as_deref(),
    )?;
    let cubin =
        nvrtc.compile_cached_with_driver(SM89_MOE_KERNELS_SRC, "sm_89", 0, cache_dir.as_deref())?;
    if !cubin.is_cubin {
        return Err(CudaError::Unsupported(
            "NVRTC failed to emit native sm_89 MoE CUBIN".to_string(),
        ));
    }
    Ok((ptx.image, cubin.image))
}

fn sm89_moe_dtype_code(dt: DType) -> Result<u32, CudaError> {
    match dt {
        DType::F32 => Ok(0),
        DType::Bf16 => Ok(1),
        DType::F16 => Ok(2),
        DType::Fp8E4m3 => Ok(3),
        other => Err(CudaError::Unsupported(format!(
            "Sm89MoeKernels unsupported dtype {other:?}"
        ))),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Sm89MoeWeightFormat {
    Bf16,
    F16,
    Q8_0,
    Q4K,
    Q5K,
    Q6K,
    MxFp4,
    NvFp4,
}

impl Sm89MoeWeightFormat {
    pub const ALL: [Sm89MoeWeightFormat; 8] = [
        Sm89MoeWeightFormat::Bf16,
        Sm89MoeWeightFormat::F16,
        Sm89MoeWeightFormat::Q8_0,
        Sm89MoeWeightFormat::Q4K,
        Sm89MoeWeightFormat::Q5K,
        Sm89MoeWeightFormat::Q6K,
        Sm89MoeWeightFormat::MxFp4,
        Sm89MoeWeightFormat::NvFp4,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Sm89MoeWeightFormat::Bf16 => "bf16",
            Sm89MoeWeightFormat::F16 => "f16",
            Sm89MoeWeightFormat::Q8_0 => "q8_0",
            Sm89MoeWeightFormat::Q4K => "q4_k",
            Sm89MoeWeightFormat::Q5K => "q5_k",
            Sm89MoeWeightFormat::Q6K => "q6_k",
            Sm89MoeWeightFormat::MxFp4 => "mxfp4",
            Sm89MoeWeightFormat::NvFp4 => "nvfp4",
        }
    }

    pub const fn block_alignment(self, ggml_interleaved: bool) -> u32 {
        match self {
            Sm89MoeWeightFormat::Bf16 | Sm89MoeWeightFormat::F16 => 2,
            Sm89MoeWeightFormat::Q8_0 | Sm89MoeWeightFormat::MxFp4 => 32,
            Sm89MoeWeightFormat::Q4K | Sm89MoeWeightFormat::Q5K | Sm89MoeWeightFormat::Q6K => 256,
            Sm89MoeWeightFormat::NvFp4 => {
                if ggml_interleaved {
                    64
                } else {
                    16
                }
            }
        }
    }

    pub const fn row_bytes(self, cols: usize) -> usize {
        match self {
            Sm89MoeWeightFormat::Bf16 | Sm89MoeWeightFormat::F16 => cols * 2,
            Sm89MoeWeightFormat::Q8_0 => (cols / 32) * 34,
            Sm89MoeWeightFormat::Q4K => (cols / 256) * 144,
            Sm89MoeWeightFormat::Q5K => (cols / 256) * 176,
            Sm89MoeWeightFormat::Q6K => (cols / 256) * 210,
            Sm89MoeWeightFormat::MxFp4 => (cols / 32) * 17,
            Sm89MoeWeightFormat::NvFp4 => (cols / 16) * 9,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Sm89QsaKvFormat {
    Bf16,
    Q8_0,
}

impl Sm89QsaKvFormat {
    pub const fn is_q8_0(self) -> bool {
        matches!(self, Sm89QsaKvFormat::Q8_0)
    }

    pub const fn slot_bytes(self, head_dim: usize) -> usize {
        match self {
            Sm89QsaKvFormat::Bf16 => head_dim * 2,
            Sm89QsaKvFormat::Q8_0 => (head_dim / 32) * 34,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Sm89MoeRouterTopkParams {
    pub logits: CuDevicePtr,
    pub top_ids: CuDevicePtr,
    pub top_weights: CuDevicePtr,
    pub num_tokens: u32,
    pub num_experts: u32,
    pub top_k: u32,
    pub use_sigmoid: bool,
    pub norm_weights: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct Sm89ShexpGateSigmoidParams {
    pub x: CuDevicePtr,
    pub w_shexp: CuDevicePtr,
    pub out_gate: CuDevicePtr,
    pub num_tokens: u32,
    pub hidden_size: u32,
    pub x_dtype: DType,
    pub w_dtype: DType,
}

#[derive(Debug, Clone, Copy)]
pub struct Sm89MoeCombineParams {
    pub expert_outs: Option<CuDevicePtr>,
    pub top_weights: Option<CuDevicePtr>,
    pub routed_out: Option<CuDevicePtr>,
    pub shexp_out: Option<CuDevicePtr>,
    pub shexp_gate: Option<CuDevicePtr>,
    pub out: CuDevicePtr,
    pub num_tokens: u32,
    pub hidden_size: u32,
    pub top_k: u32,
    pub shexp_dtype: DType,
}

#[derive(Debug, Clone, Copy)]
pub struct Sm89MoeNvFp4ScaleParams {
    pub ggml_interleaved: bool,
    pub gate_scale: f32,
    pub up_scale: f32,
    pub down_scale: f32,
    pub expert_gate_scales: Option<CuDevicePtr>,
    pub expert_up_scales: Option<CuDevicePtr>,
    pub expert_down_scales: Option<CuDevicePtr>,
}

impl Default for Sm89MoeNvFp4ScaleParams {
    fn default() -> Self {
        Self {
            ggml_interleaved: false,
            gate_scale: 1.0,
            up_scale: 1.0,
            down_scale: 1.0,
            expert_gate_scales: None,
            expert_up_scales: None,
            expert_down_scales: None,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Sm89MoeGateUpSwigluParams {
    pub x: CuDevicePtr,
    pub expert_ptrs: CuDevicePtr,
    pub top_ids: CuDevicePtr,
    pub inter_out: CuDevicePtr,
    pub up_offset_bytes: u64,
    pub num_tokens: u32,
    pub top_k: u32,
    pub num_experts: u32,
    pub hidden_size: u32,
    pub ff_size: u32,
    pub x_dtype: DType,
    pub nvfp4: Sm89MoeNvFp4ScaleParams,
}

#[derive(Debug, Clone, Copy)]
pub struct Sm89MoeDownAccumParams {
    pub inter: CuDevicePtr,
    pub expert_ptrs: CuDevicePtr,
    pub top_ids: CuDevicePtr,
    pub top_weights: CuDevicePtr,
    pub out: CuDevicePtr,
    pub down_offset_bytes: u64,
    pub num_tokens: u32,
    pub top_k: u32,
    pub num_experts: u32,
    pub hidden_size: u32,
    pub ff_size: u32,
    pub accumulate: bool,
    pub nvfp4: Sm89MoeNvFp4ScaleParams,
}

#[derive(Debug, Clone, Copy)]
pub struct Sm89HcReadParams {
    pub r_streams: CuDevicePtr,
    pub norm_w: CuDevicePtr,
    pub down_w: Option<CuDevicePtr>,
    pub down_scales: Option<CuDevicePtr>,
    pub up_w: Option<CuDevicePtr>,
    pub up_scales: Option<CuDevicePtr>,
    pub inject_w: Option<CuDevicePtr>,
    pub pre_gates: Option<CuDevicePtr>,
    pub pre_inject: Option<CuDevicePtr>,
    pub r_mix_w: Option<CuDevicePtr>,
    pub r_mixed_out: Option<CuDevicePtr>,
    pub x_in_out: Option<CuDevicePtr>,
    pub inject_scale_out: Option<CuDevicePtr>,
    pub num_tokens: u32,
    pub hidden_size: u32,
    pub hc_count: u32,
    pub hc_lr: u32,
    pub norm_w_dtype: DType,
    pub down_w_dtype: DType,
    pub down_scale_dtype: DType,
    pub up_w_dtype: DType,
    pub up_scale_dtype: DType,
    pub inject_w_dtype: DType,
    pub r_mix_per_token: bool,
    pub eps: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct Sm89HcWriteParams {
    pub r_mixed: CuDevicePtr,
    pub inject_scale: Option<CuDevicePtr>,
    pub block_out: CuDevicePtr,
    pub r_out: CuDevicePtr,
    pub num_tokens: u32,
    pub hidden_size: u32,
    pub hc_count: u32,
    pub block_out_dtype: DType,
}

#[derive(Debug, Clone, Copy)]
pub struct Sm89GdnConv1dSiluParams {
    pub qkv_in: CuDevicePtr,
    pub conv_w: CuDevicePtr,
    pub conv_bias: Option<CuDevicePtr>,
    pub conv_state: Option<CuDevicePtr>,
    pub out: CuDevicePtr,
    pub num_tokens: u32,
    pub channels: u32,
    pub kernel_size: u32,
    pub in_stride: u32,
    pub out_stride: u32,
    pub in_dtype: DType,
    pub w_dtype: DType,
    pub bias_dtype: DType,
}

#[derive(Debug, Clone, Copy)]
pub struct Sm89GdnAlphaBetaParams {
    pub alpha_in: CuDevicePtr,
    pub beta_raw_in: CuDevicePtr,
    pub a_log: CuDevicePtr,
    pub dt_bias: Option<CuDevicePtr>,
    pub g_out: CuDevicePtr,
    pub beta_out: CuDevicePtr,
    pub num_tokens: u32,
    pub num_v_heads: u32,
    pub alpha_stride: u32,
    pub beta_stride: u32,
    pub ab_dtype: DType,
    pub dt_bias_dtype: DType,
    pub a_is_neg_exp: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct Sm89GdnRecurrentStepParams {
    pub q_in: CuDevicePtr,
    pub k_in: CuDevicePtr,
    pub v_in: CuDevicePtr,
    pub z_in: Option<CuDevicePtr>,
    pub g_in: CuDevicePtr,
    pub beta_in: CuDevicePtr,
    pub ssm_norm_w: Option<CuDevicePtr>,
    pub s_state: CuDevicePtr,
    pub out: Option<CuDevicePtr>,
    pub num_tokens: u32,
    pub num_qk_heads: u32,
    pub num_v_heads: u32,
    pub d_k: u32,
    pub d_v: u32,
    pub q_stride: u32,
    pub k_stride: u32,
    pub v_stride: u32,
    pub z_stride: u32,
    pub z_dtype: DType,
    pub norm_w_dtype: DType,
    pub l2_norm_qk: bool,
    pub gqa_modulo: bool,
    pub gate_sigmoid: bool,
    pub l2_eps: f32,
    pub rms_eps: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct Sm89QsaPrepKvAppendParams {
    pub q_gate_in: CuDevicePtr,
    pub k_in: CuDevicePtr,
    pub v_in: CuDevicePtr,
    pub idx_k_in: Option<CuDevicePtr>,
    pub q_norm_w: Option<CuDevicePtr>,
    pub k_norm_w: Option<CuDevicePtr>,
    pub idx_k_norm_w: Option<CuDevicePtr>,
    pub positions: Option<CuDevicePtr>,
    pub mrope_pos3: Option<CuDevicePtr>,
    pub block_table: Option<CuDevicePtr>,
    pub q_out: CuDevicePtr,
    pub gate_out: Option<CuDevicePtr>,
    pub k_cache: CuDevicePtr,
    pub v_cache: CuDevicePtr,
    pub idx_k_tail: Option<CuDevicePtr>,
    pub idx_pooled_k: Option<CuDevicePtr>,
    pub num_tokens: u32,
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub idx_dim: u32,
    pub rotary_dim: u32,
    pub mrope_sections: [u32; 3],
    pub mrope_interleaved: bool,
    pub page_size: u32,
    pub block_size: u32,
    pub start_pos: u32,
    pub q_gate_stride: u32,
    pub k_stride: u32,
    pub v_stride: u32,
    pub idx_k_stride: u32,
    pub in_dtype: DType,
    pub norm_w_dtype: DType,
    pub q_out_dtype: DType,
    pub gate_out_dtype: DType,
    pub kv_format: Sm89QsaKvFormat,
    pub eps: f32,
    pub rope_theta: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct Sm89QsaIndexerSelectParams {
    pub idx_q_in: CuDevicePtr,
    pub idx_q_norm_w: Option<CuDevicePtr>,
    pub idx_pooled_k: CuDevicePtr,
    pub positions: Option<CuDevicePtr>,
    pub mrope_pos3: Option<CuDevicePtr>,
    pub scores_scratch: Option<CuDevicePtr>,
    pub selected_blocks: CuDevicePtr,
    pub selected_counts: CuDevicePtr,
    pub num_queries: u32,
    pub idx_heads: u32,
    pub idx_dim: u32,
    pub rotary_dim: u32,
    pub mrope_sections: [u32; 3],
    pub mrope_interleaved: bool,
    pub start_pos: u32,
    pub block_size: u32,
    pub top_k_budget: u32,
    pub max_sel: u32,
    pub idx_q_stride: u32,
    pub max_blocks_stride: u32,
    pub emit_token_indices: bool,
    pub idx_q_dtype: DType,
    pub norm_w_dtype: DType,
    pub eps: f32,
    pub rope_theta: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct Sm89QsaIndexedAttnParams {
    pub q: CuDevicePtr,
    pub gate: Option<CuDevicePtr>,
    pub k_cache: CuDevicePtr,
    pub v_cache: CuDevicePtr,
    pub block_table: Option<CuDevicePtr>,
    pub selected_blocks: CuDevicePtr,
    pub selected_counts: CuDevicePtr,
    pub positions: Option<CuDevicePtr>,
    pub out: CuDevicePtr,
    pub num_queries: u32,
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub page_size: u32,
    pub sel_block_size: u32,
    pub max_sel: u32,
    pub start_pos: u32,
    pub total_kv_len: u32,
    pub q_dtype: DType,
    pub gate_dtype: DType,
    pub out_dtype: DType,
    pub kv_format: Sm89QsaKvFormat,
    pub causal: bool,
    pub scale: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct Sm89QsaFullAttnParams {
    pub q: CuDevicePtr,
    pub gate: Option<CuDevicePtr>,
    pub k_cache: CuDevicePtr,
    pub v_cache: CuDevicePtr,
    pub block_table: Option<CuDevicePtr>,
    pub positions: Option<CuDevicePtr>,
    pub out: CuDevicePtr,
    pub num_queries: u32,
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub page_size: u32,
    pub start_pos: u32,
    pub total_kv_len: u32,
    pub q_dtype: DType,
    pub gate_dtype: DType,
    pub out_dtype: DType,
    pub kv_format: Sm89QsaKvFormat,
    pub causal: bool,
    pub scale: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct Sm89NextnEhConcatParams {
    pub e_in: CuDevicePtr,
    pub enorm_w: CuDevicePtr,
    pub h_in: CuDevicePtr,
    pub hnorm_w: CuDevicePtr,
    pub eh_out: CuDevicePtr,
    pub num_tokens: u32,
    pub hidden_size: u32,
    pub hc_count: u32,
    pub e_dtype: DType,
    pub enorm_w_dtype: DType,
    pub hnorm_w_dtype: DType,
    pub out_dtype: DType,
    pub eps: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct Sm89PleNgramGatherParams {
    pub ple_table: CuDevicePtr,
    pub token_ids: CuDevicePtr,
    pub prev_tokens: Option<CuDevicePtr>,
    pub multipliers: CuDevicePtr,
    pub head_vocab_sizes: CuDevicePtr,
    pub head_offsets: CuDevicePtr,
    pub ple_emb_out: CuDevicePtr,
    pub token_offset: u32,
    pub num_tokens: u32,
    pub ple_num_heads: u32,
    pub ple_head_dim: u32,
    pub eos_token_id: i32,
    pub table_dtype: DType,
    pub table_scale: f32,
    pub advance_prev: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct Sm89PleGateConvParams {
    pub ple_key_proj: CuDevicePtr,
    pub ple_val_proj: CuDevicePtr,
    pub norm_key_w: CuDevicePtr,
    pub norm_query_w: CuDevicePtr,
    pub norm_conv_w: CuDevicePtr,
    pub conv_w: CuDevicePtr,
    pub ple_hist: Option<CuDevicePtr>,
    pub r_streams: CuDevicePtr,
    pub num_tokens: u32,
    pub hidden_size: u32,
    pub hc_count: u32,
    pub conv_kernel: u32,
    pub conv_dilation: u32,
    pub norm_w_dtype: DType,
    pub conv_w_dtype: DType,
    pub eps: f32,
}

pub struct Sm89MoeKernels {
    module: Arc<OwnedCuModule>,
    moe_router_topk_f32: OwnedKernelFn,
    shexp_gate_sigmoid_f32: OwnedKernelFn,
    moe_combine_f32: OwnedKernelFn,
    moe_gate_up_swiglu_bf16: OwnedKernelFn,
    moe_gate_up_swiglu_f16: OwnedKernelFn,
    moe_gate_up_swiglu_q8_0: OwnedKernelFn,
    moe_gate_up_swiglu_q4_k: OwnedKernelFn,
    moe_gate_up_swiglu_q5_k: OwnedKernelFn,
    moe_gate_up_swiglu_q6_k: OwnedKernelFn,
    moe_gate_up_swiglu_mxfp4: OwnedKernelFn,
    moe_gate_up_swiglu_nvfp4: OwnedKernelFn,
    moe_down_accum_bf16: OwnedKernelFn,
    moe_down_accum_f16: OwnedKernelFn,
    moe_down_accum_q8_0: OwnedKernelFn,
    moe_down_accum_q4_k: OwnedKernelFn,
    moe_down_accum_q5_k: OwnedKernelFn,
    moe_down_accum_q6_k: OwnedKernelFn,
    moe_down_accum_mxfp4: OwnedKernelFn,
    moe_down_accum_nvfp4: OwnedKernelFn,
    hc_read_f32: OwnedKernelFn,
    hc_write_f32: OwnedKernelFn,
    gdn_conv1d_silu_f32: OwnedKernelFn,
    gdn_alpha_beta_f32: OwnedKernelFn,
    gdn_recurrent_step_f32: OwnedKernelFn,
    qsa_prep_kv_append_f32: OwnedKernelFn,
    qsa_indexer_select_f32: OwnedKernelFn,
    qsa_indexed_attn_f32: OwnedKernelFn,
    ple_ngram_gather_f32: OwnedKernelFn,
    ple_gate_conv_f32: OwnedKernelFn,
    nextn_eh_concat_f32: OwnedKernelFn,
}

impl Sm89MoeKernels {
    pub fn load(rt: impl CudaRuntimeRef, cache_dir: Option<&Path>) -> Result<Arc<Self>, CudaError> {
        let rt = rt.into_runtime_arc();
        let arch_opt = if rt.info.is_sm89() {
            "--gpu-architecture=sm_89"
        } else {
            "--gpu-architecture=compute_89"
        };
        let module = OwnedCuModule::compile_and_load(
            &rt,
            "caldera_sm89_moe_kernels",
            SM89_MOE_KERNELS_SRC,
            &[arch_opt],
            cache_dir,
        )?;
        Self::from_module(module)
    }

    pub fn load_ptx_compute89(
        rt: impl CudaRuntimeRef,
        cache_dir: Option<&Path>,
    ) -> Result<Arc<Self>, CudaError> {
        let rt = rt.into_runtime_arc();
        let module = OwnedCuModule::compile_and_load(
            &rt,
            "caldera_sm89_moe_kernels_ptx",
            SM89_MOE_KERNELS_SRC,
            &["--gpu-architecture=compute_89"],
            cache_dir,
        )?;
        Self::from_module(module)
    }

    pub fn from_module(module: Arc<OwnedCuModule>) -> Result<Arc<Self>, CudaError> {
        let moe_router_topk_f32 = module.get_function("sm89_moe_router_topk_f32")?;
        let shexp_gate_sigmoid_f32 = module.get_function("sm89_shexp_gate_sigmoid_f32")?;
        let moe_combine_f32 = module.get_function("sm89_moe_combine_f32")?;
        let moe_gate_up_swiglu_bf16 = module.get_function("sm89_moe_gate_up_swiglu_bf16")?;
        let moe_gate_up_swiglu_f16 = module.get_function("sm89_moe_gate_up_swiglu_f16")?;
        let moe_gate_up_swiglu_q8_0 = module.get_function("sm89_moe_gate_up_swiglu_q8_0")?;
        let moe_gate_up_swiglu_q4_k = module.get_function("sm89_moe_gate_up_swiglu_q4_k")?;
        let moe_gate_up_swiglu_q5_k = module.get_function("sm89_moe_gate_up_swiglu_q5_k")?;
        let moe_gate_up_swiglu_q6_k = module.get_function("sm89_moe_gate_up_swiglu_q6_k")?;
        let moe_gate_up_swiglu_mxfp4 = module.get_function("sm89_moe_gate_up_swiglu_mxfp4")?;
        let moe_gate_up_swiglu_nvfp4 = module.get_function("sm89_moe_gate_up_swiglu_nvfp4")?;
        let moe_down_accum_bf16 = module.get_function("sm89_moe_down_accum_bf16")?;
        let moe_down_accum_f16 = module.get_function("sm89_moe_down_accum_f16")?;
        let moe_down_accum_q8_0 = module.get_function("sm89_moe_down_accum_q8_0")?;
        let moe_down_accum_q4_k = module.get_function("sm89_moe_down_accum_q4_k")?;
        let moe_down_accum_q5_k = module.get_function("sm89_moe_down_accum_q5_k")?;
        let moe_down_accum_q6_k = module.get_function("sm89_moe_down_accum_q6_k")?;
        let moe_down_accum_mxfp4 = module.get_function("sm89_moe_down_accum_mxfp4")?;
        let moe_down_accum_nvfp4 = module.get_function("sm89_moe_down_accum_nvfp4")?;
        let hc_read_f32 = module.get_function("sm89_hc_read_f32")?;
        let hc_write_f32 = module.get_function("sm89_hc_write_f32")?;
        let gdn_conv1d_silu_f32 = module.get_function("sm89_gdn_conv1d_silu_f32")?;
        let gdn_alpha_beta_f32 = module.get_function("sm89_gdn_alpha_beta_f32")?;
        let gdn_recurrent_step_f32 = module.get_function("sm89_gdn_recurrent_step_f32")?;
        let qsa_prep_kv_append_f32 = module.get_function("sm89_qsa_prep_kv_append_f32")?;
        let qsa_indexer_select_f32 = module.get_function("sm89_qsa_indexer_select_f32")?;
        let qsa_indexed_attn_f32 = module.get_function("sm89_qsa_indexed_attn_f32")?;
        let ple_ngram_gather_f32 = module.get_function("sm89_ple_ngram_gather_f32")?;
        let ple_gate_conv_f32 = module.get_function("sm89_ple_gate_conv_f32")?;
        let nextn_eh_concat_f32 = module.get_function("sm89_nextn_eh_concat_f32")?;

        Ok(Arc::new(Self {
            module,
            moe_router_topk_f32,
            shexp_gate_sigmoid_f32,
            moe_combine_f32,
            moe_gate_up_swiglu_bf16,
            moe_gate_up_swiglu_f16,
            moe_gate_up_swiglu_q8_0,
            moe_gate_up_swiglu_q4_k,
            moe_gate_up_swiglu_q5_k,
            moe_gate_up_swiglu_q6_k,
            moe_gate_up_swiglu_mxfp4,
            moe_gate_up_swiglu_nvfp4,
            moe_down_accum_bf16,
            moe_down_accum_f16,
            moe_down_accum_q8_0,
            moe_down_accum_q4_k,
            moe_down_accum_q5_k,
            moe_down_accum_q6_k,
            moe_down_accum_mxfp4,
            moe_down_accum_nvfp4,
            hc_read_f32,
            hc_write_f32,
            gdn_conv1d_silu_f32,
            gdn_alpha_beta_f32,
            gdn_recurrent_step_f32,
            qsa_prep_kv_append_f32,
            qsa_indexer_select_f32,
            qsa_indexed_attn_f32,
            ple_ngram_gather_f32,
            ple_gate_conv_f32,
            nextn_eh_concat_f32,
        }))
    }

    pub fn module(&self) -> &Arc<OwnedCuModule> {
        &self.module
    }

    pub(crate) fn has_external_module_refs(&self) -> bool {
        Arc::strong_count(&self.module) != (1 + SM89_MOE_KERNEL_COUNT)
    }

    pub(crate) fn runtime_ref_count(&self) -> usize {
        1
    }

    fn all_functions(&self) -> [&OwnedKernelFn; SM89_MOE_KERNEL_COUNT] {
        [
            &self.moe_router_topk_f32,
            &self.shexp_gate_sigmoid_f32,
            &self.moe_combine_f32,
            &self.moe_gate_up_swiglu_bf16,
            &self.moe_gate_up_swiglu_f16,
            &self.moe_gate_up_swiglu_q8_0,
            &self.moe_gate_up_swiglu_q4_k,
            &self.moe_gate_up_swiglu_q5_k,
            &self.moe_gate_up_swiglu_q6_k,
            &self.moe_gate_up_swiglu_mxfp4,
            &self.moe_gate_up_swiglu_nvfp4,
            &self.moe_down_accum_bf16,
            &self.moe_down_accum_f16,
            &self.moe_down_accum_q8_0,
            &self.moe_down_accum_q4_k,
            &self.moe_down_accum_q5_k,
            &self.moe_down_accum_q6_k,
            &self.moe_down_accum_mxfp4,
            &self.moe_down_accum_nvfp4,
            &self.hc_read_f32,
            &self.hc_write_f32,
            &self.gdn_conv1d_silu_f32,
            &self.gdn_alpha_beta_f32,
            &self.gdn_recurrent_step_f32,
            &self.qsa_prep_kv_append_f32,
            &self.qsa_indexer_select_f32,
            &self.qsa_indexed_attn_f32,
            &self.ple_ngram_gather_f32,
            &self.ple_gate_conv_f32,
            &self.nextn_eh_concat_f32,
        ]
    }

    pub fn verify_zero_local_memory(&self) -> Result<Vec<(String, i32)>, CudaError> {
        let mut out = Vec::with_capacity(SM89_MOE_KERNEL_COUNT);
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
                "sm89_moe kernels spilled to local memory: {}",
                spilled.join(", ")
            )));
        }
        Ok(out)
    }

    pub fn kernel_resource_stats(&self) -> Result<Vec<(String, i32, i32, i32)>, CudaError> {
        let mut out = Vec::with_capacity(SM89_MOE_KERNEL_COUNT);
        for f in self.all_functions() {
            let regs = f.num_regs()?;
            let local = f.local_size_bytes()?;
            let smem = f.shared_size_bytes()?;
            out.push((f.name().to_string(), regs, local, smem));
        }
        Ok(out)
    }

    pub fn launch_moe_router_topk_f32(
        &self,
        stream: CuStream,
        p: Sm89MoeRouterTopkParams,
    ) -> Result<(), CudaError> {
        self.launch_moe_router_topk_scaled_f32(stream, p, 1.0)
    }

    pub fn launch_moe_router_topk_scaled_f32(
        &self,
        stream: CuStream,
        p: Sm89MoeRouterTopkParams,
        weights_scale: f32,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 || p.top_k == 0 || p.num_experts == 0 {
            return Ok(());
        }
        if p.num_experts > 512 || p.top_k > 16 || p.top_k > p.num_experts {
            return Err(CudaError::InvalidArg(format!(
                "sm89_moe_router_topk_f32 invalid num_experts={} top_k={}",
                p.num_experts, p.top_k
            )));
        }
        self.moe_router_topk_f32.launch(
            stream,
            (p.num_tokens, 1, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.logits),
                KernelArg::Ptr(p.top_ids),
                KernelArg::Ptr(p.top_weights),
                KernelArg::U32(p.num_tokens),
                KernelArg::U32(p.num_experts),
                KernelArg::U32(p.top_k),
                KernelArg::U32(u32::from(p.use_sigmoid)),
                KernelArg::U32(u32::from(p.norm_weights)),
                KernelArg::F32(weights_scale),
            ],
        )
    }

    pub fn launch_shexp_gate_sigmoid_f32(
        &self,
        stream: CuStream,
        p: Sm89ShexpGateSigmoidParams,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 || p.hidden_size == 0 {
            return Ok(());
        }
        let x_dt = sm89_moe_dtype_code(p.x_dtype)?;
        let w_dt = sm89_moe_dtype_code(p.w_dtype)?;
        self.shexp_gate_sigmoid_f32.launch(
            stream,
            (p.num_tokens, 1, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.x),
                KernelArg::Ptr(p.w_shexp),
                KernelArg::Ptr(p.out_gate),
                KernelArg::U32(p.num_tokens),
                KernelArg::U32(p.hidden_size),
                KernelArg::U32(x_dt),
                KernelArg::U32(w_dt),
            ],
        )
    }

    pub fn launch_moe_combine_f32(
        &self,
        stream: CuStream,
        p: Sm89MoeCombineParams,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 || p.hidden_size == 0 {
            return Ok(());
        }
        if p.expert_outs.is_some() && p.top_weights.is_none() {
            return Err(CudaError::InvalidArg(
                "sm89_moe_combine_f32 requires top_weights when expert_outs is set".into(),
            ));
        }
        let sh_dt = sm89_moe_dtype_code(p.shexp_dtype)?;
        let total = u64::from(p.num_tokens) * u64::from(p.hidden_size);
        let grid_x = u32::try_from(total.div_ceil(256)).map_err(|_| {
            CudaError::InvalidArg("sm89_moe_combine_f32 grid dimension overflow".into())
        })?;
        self.moe_combine_f32.launch(
            stream,
            (grid_x, 1, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.expert_outs.unwrap_or(0)),
                KernelArg::Ptr(p.top_weights.unwrap_or(0)),
                KernelArg::Ptr(p.routed_out.unwrap_or(0)),
                KernelArg::Ptr(p.shexp_out.unwrap_or(0)),
                KernelArg::Ptr(p.shexp_gate.unwrap_or(0)),
                KernelArg::Ptr(p.out),
                KernelArg::U32(p.num_tokens),
                KernelArg::U32(p.hidden_size),
                KernelArg::U32(p.top_k),
                KernelArg::U32(sh_dt),
            ],
        )
    }

    pub fn launch_moe_gate_up_swiglu(
        &self,
        stream: CuStream,
        format: Sm89MoeWeightFormat,
        p: Sm89MoeGateUpSwigluParams,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 || p.top_k == 0 || p.hidden_size == 0 || p.ff_size == 0 {
            return Ok(());
        }
        let align = format.block_alignment(p.nvfp4.ggml_interleaved);
        if !p.hidden_size.is_multiple_of(align) {
            return Err(CudaError::InvalidArg(format!(
                "sm89_moe_gate_up_swiglu_{} hidden_size={} must be a multiple of {align}",
                format.as_str(),
                p.hidden_size
            )));
        }
        let x_dt = sm89_moe_dtype_code(p.x_dtype)?;
        let row_blocks = u64::from(p.ff_size.div_ceil(4));
        let tasks = u64::from(p.num_tokens) * u64::from(p.top_k);
        let grid_x = u32::try_from(row_blocks * tasks).map_err(|_| {
            CudaError::InvalidArg("sm89_moe_gate_up_swiglu grid dimension overflow".into())
        })?;

        if format == Sm89MoeWeightFormat::NvFp4 {
            return self.moe_gate_up_swiglu_nvfp4.launch(
                stream,
                (grid_x, 1, 1),
                (128, 1, 1),
                0,
                &[
                    KernelArg::Ptr(p.x),
                    KernelArg::Ptr(p.expert_ptrs),
                    KernelArg::Ptr(p.top_ids),
                    KernelArg::Ptr(p.nvfp4.expert_gate_scales.unwrap_or(0)),
                    KernelArg::Ptr(p.nvfp4.expert_up_scales.unwrap_or(0)),
                    KernelArg::Ptr(p.inter_out),
                    KernelArg::U64(p.up_offset_bytes),
                    KernelArg::U32(p.num_tokens),
                    KernelArg::U32(p.top_k),
                    KernelArg::U32(p.num_experts),
                    KernelArg::U32(p.hidden_size),
                    KernelArg::U32(p.ff_size),
                    KernelArg::U32(x_dt),
                    KernelArg::U32(u32::from(p.nvfp4.ggml_interleaved)),
                    KernelArg::F32(p.nvfp4.gate_scale),
                    KernelArg::F32(p.nvfp4.up_scale),
                ],
            );
        }

        let func = match format {
            Sm89MoeWeightFormat::Bf16 => &self.moe_gate_up_swiglu_bf16,
            Sm89MoeWeightFormat::F16 => &self.moe_gate_up_swiglu_f16,
            Sm89MoeWeightFormat::Q8_0 => &self.moe_gate_up_swiglu_q8_0,
            Sm89MoeWeightFormat::Q4K => &self.moe_gate_up_swiglu_q4_k,
            Sm89MoeWeightFormat::Q5K => &self.moe_gate_up_swiglu_q5_k,
            Sm89MoeWeightFormat::Q6K => &self.moe_gate_up_swiglu_q6_k,
            Sm89MoeWeightFormat::MxFp4 => &self.moe_gate_up_swiglu_mxfp4,
            Sm89MoeWeightFormat::NvFp4 => unreachable!(),
        };
        func.launch(
            stream,
            (grid_x, 1, 1),
            (128, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.x),
                KernelArg::Ptr(p.expert_ptrs),
                KernelArg::Ptr(p.top_ids),
                KernelArg::Ptr(p.inter_out),
                KernelArg::U64(p.up_offset_bytes),
                KernelArg::U32(p.num_tokens),
                KernelArg::U32(p.top_k),
                KernelArg::U32(p.num_experts),
                KernelArg::U32(p.hidden_size),
                KernelArg::U32(p.ff_size),
                KernelArg::U32(x_dt),
            ],
        )
    }

    pub fn launch_moe_down_accum(
        &self,
        stream: CuStream,
        format: Sm89MoeWeightFormat,
        p: Sm89MoeDownAccumParams,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 || p.hidden_size == 0 || p.ff_size == 0 {
            return Ok(());
        }
        let align = format.block_alignment(p.nvfp4.ggml_interleaved);
        if !p.ff_size.is_multiple_of(align) {
            return Err(CudaError::InvalidArg(format!(
                "sm89_moe_down_accum_{} ff_size={} must be a multiple of {align}",
                format.as_str(),
                p.ff_size
            )));
        }
        let row_blocks = u64::from(p.hidden_size.div_ceil(4));
        let grid_x = u32::try_from(row_blocks * u64::from(p.num_tokens)).map_err(|_| {
            CudaError::InvalidArg("sm89_moe_down_accum grid dimension overflow".into())
        })?;

        if format == Sm89MoeWeightFormat::NvFp4 {
            return self.moe_down_accum_nvfp4.launch(
                stream,
                (grid_x, 1, 1),
                (128, 1, 1),
                0,
                &[
                    KernelArg::Ptr(p.inter),
                    KernelArg::Ptr(p.expert_ptrs),
                    KernelArg::Ptr(p.top_ids),
                    KernelArg::Ptr(p.top_weights),
                    KernelArg::Ptr(p.nvfp4.expert_down_scales.unwrap_or(0)),
                    KernelArg::Ptr(p.out),
                    KernelArg::U64(p.down_offset_bytes),
                    KernelArg::U32(p.num_tokens),
                    KernelArg::U32(p.top_k),
                    KernelArg::U32(p.num_experts),
                    KernelArg::U32(p.hidden_size),
                    KernelArg::U32(p.ff_size),
                    KernelArg::U32(u32::from(p.nvfp4.ggml_interleaved)),
                    KernelArg::F32(p.nvfp4.down_scale),
                    KernelArg::U32(u32::from(p.accumulate)),
                ],
            );
        }

        let func = match format {
            Sm89MoeWeightFormat::Bf16 => &self.moe_down_accum_bf16,
            Sm89MoeWeightFormat::F16 => &self.moe_down_accum_f16,
            Sm89MoeWeightFormat::Q8_0 => &self.moe_down_accum_q8_0,
            Sm89MoeWeightFormat::Q4K => &self.moe_down_accum_q4_k,
            Sm89MoeWeightFormat::Q5K => &self.moe_down_accum_q5_k,
            Sm89MoeWeightFormat::Q6K => &self.moe_down_accum_q6_k,
            Sm89MoeWeightFormat::MxFp4 => &self.moe_down_accum_mxfp4,
            Sm89MoeWeightFormat::NvFp4 => unreachable!(),
        };
        func.launch(
            stream,
            (grid_x, 1, 1),
            (128, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.inter),
                KernelArg::Ptr(p.expert_ptrs),
                KernelArg::Ptr(p.top_ids),
                KernelArg::Ptr(p.top_weights),
                KernelArg::Ptr(p.out),
                KernelArg::U64(p.down_offset_bytes),
                KernelArg::U32(p.num_tokens),
                KernelArg::U32(p.top_k),
                KernelArg::U32(p.num_experts),
                KernelArg::U32(p.hidden_size),
                KernelArg::U32(p.ff_size),
                KernelArg::U32(u32::from(p.accumulate)),
            ],
        )
    }

    pub fn launch_hc_read_f32(
        &self,
        stream: CuStream,
        p: Sm89HcReadParams,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 || p.hidden_size == 0 || p.hc_count == 0 {
            return Ok(());
        }
        if p.hc_count > 8 || p.hc_lr > 256 {
            return Err(CudaError::InvalidArg(format!(
                "sm89_hc_read_f32 unsupported hc_count={} hc_lr={}",
                p.hc_count, p.hc_lr
            )));
        }
        let nw_dt = sm89_moe_dtype_code(p.norm_w_dtype)?;
        let dw_dt = sm89_moe_dtype_code(p.down_w_dtype)?;
        let ds_dt = sm89_moe_dtype_code(p.down_scale_dtype)?;
        let uw_dt = sm89_moe_dtype_code(p.up_w_dtype)?;
        let us_dt = sm89_moe_dtype_code(p.up_scale_dtype)?;
        let iw_dt = sm89_moe_dtype_code(p.inject_w_dtype)?;

        self.hc_read_f32.launch(
            stream,
            (p.num_tokens, 1, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.r_streams),
                KernelArg::Ptr(p.norm_w),
                KernelArg::Ptr(p.down_w.unwrap_or(0)),
                KernelArg::Ptr(p.down_scales.unwrap_or(0)),
                KernelArg::Ptr(p.up_w.unwrap_or(0)),
                KernelArg::Ptr(p.up_scales.unwrap_or(0)),
                KernelArg::Ptr(p.inject_w.unwrap_or(0)),
                KernelArg::Ptr(p.pre_gates.unwrap_or(0)),
                KernelArg::Ptr(p.pre_inject.unwrap_or(0)),
                KernelArg::Ptr(p.r_mix_w.unwrap_or(0)),
                KernelArg::Ptr(p.r_mixed_out.unwrap_or(0)),
                KernelArg::Ptr(p.x_in_out.unwrap_or(0)),
                KernelArg::Ptr(p.inject_scale_out.unwrap_or(0)),
                KernelArg::U32(p.num_tokens),
                KernelArg::U32(p.hidden_size),
                KernelArg::U32(p.hc_count),
                KernelArg::U32(p.hc_lr),
                KernelArg::U32(nw_dt),
                KernelArg::U32(dw_dt),
                KernelArg::U32(ds_dt),
                KernelArg::U32(uw_dt),
                KernelArg::U32(us_dt),
                KernelArg::U32(iw_dt),
                KernelArg::U32(u32::from(p.r_mix_per_token)),
                KernelArg::F32(p.eps),
            ],
        )
    }

    pub fn launch_hc_write_f32(
        &self,
        stream: CuStream,
        p: Sm89HcWriteParams,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 || p.hidden_size == 0 || p.hc_count == 0 {
            return Ok(());
        }
        let bo_dt = sm89_moe_dtype_code(p.block_out_dtype)?;
        let total = u64::from(p.num_tokens) * u64::from(p.hc_count) * u64::from(p.hidden_size);
        let grid_x = u32::try_from(total.div_ceil(256)).map_err(|_| {
            CudaError::InvalidArg("sm89_hc_write_f32 grid dimension overflow".into())
        })?;
        self.hc_write_f32.launch(
            stream,
            (grid_x, 1, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.r_mixed),
                KernelArg::Ptr(p.inject_scale.unwrap_or(0)),
                KernelArg::Ptr(p.block_out),
                KernelArg::Ptr(p.r_out),
                KernelArg::U32(p.num_tokens),
                KernelArg::U32(p.hidden_size),
                KernelArg::U32(p.hc_count),
                KernelArg::U32(bo_dt),
            ],
        )
    }

    pub fn launch_gdn_conv1d_silu_f32(
        &self,
        stream: CuStream,
        p: Sm89GdnConv1dSiluParams,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 || p.channels == 0 {
            return Ok(());
        }
        if p.kernel_size == 0 || p.kernel_size > 8 {
            return Err(CudaError::InvalidArg(format!(
                "sm89_gdn_conv1d_silu_f32 kernel_size={} must be in 1..=8",
                p.kernel_size
            )));
        }
        let in_dt = sm89_moe_dtype_code(p.in_dtype)?;
        let w_dt = sm89_moe_dtype_code(p.w_dtype)?;
        let b_dt = sm89_moe_dtype_code(p.bias_dtype)?;
        let in_stride = if p.in_stride == 0 {
            p.channels
        } else {
            p.in_stride
        };
        let out_stride = if p.out_stride == 0 {
            p.channels
        } else {
            p.out_stride
        };
        self.gdn_conv1d_silu_f32.launch(
            stream,
            (p.channels.div_ceil(256), 1, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.qkv_in),
                KernelArg::Ptr(p.conv_w),
                KernelArg::Ptr(p.conv_bias.unwrap_or(0)),
                KernelArg::Ptr(p.conv_state.unwrap_or(0)),
                KernelArg::Ptr(p.out),
                KernelArg::U32(p.num_tokens),
                KernelArg::U32(p.channels),
                KernelArg::U32(p.kernel_size),
                KernelArg::U32(in_stride),
                KernelArg::U32(out_stride),
                KernelArg::U32(in_dt),
                KernelArg::U32(w_dt),
                KernelArg::U32(b_dt),
            ],
        )
    }

    pub fn launch_gdn_alpha_beta_f32(
        &self,
        stream: CuStream,
        p: Sm89GdnAlphaBetaParams,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 || p.num_v_heads == 0 {
            return Ok(());
        }
        let ab_dt = sm89_moe_dtype_code(p.ab_dtype)?;
        let dtb_dt = sm89_moe_dtype_code(p.dt_bias_dtype)?;
        let a_stride = if p.alpha_stride == 0 {
            p.num_v_heads
        } else {
            p.alpha_stride
        };
        let b_stride = if p.beta_stride == 0 {
            p.num_v_heads
        } else {
            p.beta_stride
        };
        let total = u64::from(p.num_tokens) * u64::from(p.num_v_heads);
        let grid_x = u32::try_from(total.div_ceil(256)).map_err(|_| {
            CudaError::InvalidArg("sm89_gdn_alpha_beta_f32 grid dimension overflow".into())
        })?;
        self.gdn_alpha_beta_f32.launch(
            stream,
            (grid_x, 1, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.alpha_in),
                KernelArg::Ptr(p.beta_raw_in),
                KernelArg::Ptr(p.a_log),
                KernelArg::Ptr(p.dt_bias.unwrap_or(0)),
                KernelArg::Ptr(p.g_out),
                KernelArg::Ptr(p.beta_out),
                KernelArg::U32(p.num_tokens),
                KernelArg::U32(p.num_v_heads),
                KernelArg::U32(a_stride),
                KernelArg::U32(b_stride),
                KernelArg::U32(ab_dt),
                KernelArg::U32(dtb_dt),
                KernelArg::U32(u32::from(p.a_is_neg_exp)),
            ],
        )
    }

    pub fn launch_gdn_recurrent_step_f32(
        &self,
        stream: CuStream,
        p: Sm89GdnRecurrentStepParams,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 || p.num_v_heads == 0 {
            return Ok(());
        }
        if p.num_qk_heads == 0
            || !p.num_v_heads.is_multiple_of(p.num_qk_heads)
            || p.d_k == 0
            || p.d_k > 128
            || p.d_v == 0
            || p.d_v > 128
        {
            return Err(CudaError::InvalidArg(format!(
                "sm89_gdn_recurrent_step_f32 invalid heads=({}/{}) dims=({},{})",
                p.num_qk_heads, p.num_v_heads, p.d_k, p.d_v
            )));
        }
        let z_dt = sm89_moe_dtype_code(p.z_dtype)?;
        let nw_dt = sm89_moe_dtype_code(p.norm_w_dtype)?;
        let q_stride = if p.q_stride == 0 {
            p.num_qk_heads * p.d_k
        } else {
            p.q_stride
        };
        let k_stride = if p.k_stride == 0 {
            p.num_qk_heads * p.d_k
        } else {
            p.k_stride
        };
        let v_stride = if p.v_stride == 0 {
            p.num_v_heads * p.d_v
        } else {
            p.v_stride
        };
        let z_stride = if p.z_stride == 0 {
            p.num_v_heads * p.d_v
        } else {
            p.z_stride
        };
        self.gdn_recurrent_step_f32.launch(
            stream,
            (p.num_v_heads, 1, 1),
            (512, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.q_in),
                KernelArg::Ptr(p.k_in),
                KernelArg::Ptr(p.v_in),
                KernelArg::Ptr(p.z_in.unwrap_or(0)),
                KernelArg::Ptr(p.g_in),
                KernelArg::Ptr(p.beta_in),
                KernelArg::Ptr(p.ssm_norm_w.unwrap_or(0)),
                KernelArg::Ptr(p.s_state),
                KernelArg::Ptr(p.out.unwrap_or(0)),
                KernelArg::U32(p.num_tokens),
                KernelArg::U32(p.num_qk_heads),
                KernelArg::U32(p.num_v_heads),
                KernelArg::U32(p.d_k),
                KernelArg::U32(p.d_v),
                KernelArg::U32(q_stride),
                KernelArg::U32(k_stride),
                KernelArg::U32(v_stride),
                KernelArg::U32(z_stride),
                KernelArg::U32(z_dt),
                KernelArg::U32(nw_dt),
                KernelArg::U32(u32::from(p.l2_norm_qk)),
                KernelArg::U32(u32::from(p.gqa_modulo)),
                KernelArg::U32(u32::from(p.gate_sigmoid)),
                KernelArg::F32(p.l2_eps),
                KernelArg::F32(p.rms_eps),
            ],
        )
    }

    pub fn launch_qsa_prep_kv_append_f32(
        &self,
        stream: CuStream,
        p: Sm89QsaPrepKvAppendParams,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 {
            return Ok(());
        }
        if p.head_dim == 0 || p.head_dim > 256 || !p.rotary_dim.is_multiple_of(2) {
            return Err(CudaError::InvalidArg(format!(
                "sm89_qsa_prep_kv_append_f32 invalid head_dim={} rotary_dim={}",
                p.head_dim, p.rotary_dim
            )));
        }
        if p.kv_format.is_q8_0() && !p.head_dim.is_multiple_of(32) {
            return Err(CudaError::InvalidArg(format!(
                "sm89_qsa_prep_kv_append_f32 Q8_0 KV requires head_dim multiple of 32, got {}",
                p.head_dim
            )));
        }
        if p.idx_k_in.is_some() && (p.idx_dim == 0 || p.idx_dim > 256 || p.block_size == 0) {
            return Err(CudaError::InvalidArg(format!(
                "sm89_qsa_prep_kv_append_f32 invalid idx_dim={} block_size={}",
                p.idx_dim, p.block_size
            )));
        }

        let in_dt = sm89_moe_dtype_code(p.in_dtype)?;
        let nw_dt = sm89_moe_dtype_code(p.norm_w_dtype)?;
        let qo_dt = sm89_moe_dtype_code(p.q_out_dtype)?;
        let go_dt = sm89_moe_dtype_code(p.gate_out_dtype)?;

        let qg_stride = if p.q_gate_stride == 0 {
            p.num_q_heads * 2 * p.head_dim
        } else {
            p.q_gate_stride
        };
        let k_stride = if p.k_stride == 0 {
            p.num_kv_heads * p.head_dim
        } else {
            p.k_stride
        };
        let v_stride = if p.v_stride == 0 {
            p.num_kv_heads * p.head_dim
        } else {
            p.v_stride
        };
        let ik_stride = if p.idx_k_stride == 0 {
            p.idx_dim
        } else {
            p.idx_k_stride
        };

        let do_idx = p.idx_k_in.is_some() && p.idx_pooled_k.is_some();
        let grid_y = p.num_q_heads + 2 * p.num_kv_heads + u32::from(do_idx);
        if grid_y == 0 {
            return Ok(());
        }

        let end_pos = p.start_pos.saturating_add(p.num_tokens);
        let par_idx = do_idx && p.positions.is_none() && p.num_tokens >= p.block_size;
        let need_split_tail = par_idx
            && p.idx_k_tail.is_some()
            && !p.start_pos.is_multiple_of(p.block_size)
            && !end_pos.is_multiple_of(p.block_size);
        let first_idx_mode = if !par_idx {
            0u32
        } else if need_split_tail {
            1u32
        } else {
            3u32
        };

        self.qsa_prep_kv_append_f32.launch(
            stream,
            (p.num_tokens, grid_y, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.q_gate_in),
                KernelArg::Ptr(p.k_in),
                KernelArg::Ptr(p.v_in),
                KernelArg::Ptr(p.idx_k_in.unwrap_or(0)),
                KernelArg::Ptr(p.q_norm_w.unwrap_or(0)),
                KernelArg::Ptr(p.k_norm_w.unwrap_or(0)),
                KernelArg::Ptr(p.idx_k_norm_w.unwrap_or(0)),
                KernelArg::Ptr(p.positions.unwrap_or(0)),
                KernelArg::Ptr(p.mrope_pos3.unwrap_or(0)),
                KernelArg::Ptr(p.block_table.unwrap_or(0)),
                KernelArg::Ptr(p.q_out),
                KernelArg::Ptr(p.gate_out.unwrap_or(0)),
                KernelArg::Ptr(p.k_cache),
                KernelArg::Ptr(p.v_cache),
                KernelArg::Ptr(p.idx_k_tail.unwrap_or(0)),
                KernelArg::Ptr(p.idx_pooled_k.unwrap_or(0)),
                KernelArg::U32(p.num_tokens),
                KernelArg::U32(p.num_q_heads),
                KernelArg::U32(p.num_kv_heads),
                KernelArg::U32(p.head_dim),
                KernelArg::U32(p.idx_dim),
                KernelArg::U32(p.rotary_dim),
                KernelArg::U32(p.mrope_sections[0]),
                KernelArg::U32(p.mrope_sections[1]),
                KernelArg::U32(p.mrope_sections[2]),
                KernelArg::U32(u32::from(p.mrope_interleaved)),
                KernelArg::U32(p.page_size),
                KernelArg::U32(p.block_size),
                KernelArg::U32(p.start_pos),
                KernelArg::U32(qg_stride),
                KernelArg::U32(k_stride),
                KernelArg::U32(v_stride),
                KernelArg::U32(ik_stride),
                KernelArg::U32(in_dt),
                KernelArg::U32(nw_dt),
                KernelArg::U32(qo_dt),
                KernelArg::U32(go_dt),
                KernelArg::U32(u32::from(p.kv_format.is_q8_0())),
                KernelArg::F32(p.eps),
                KernelArg::F32(p.rope_theta),
                KernelArg::U32(first_idx_mode),
            ],
        )?;

        if need_split_tail {
            let tail_len = end_pos % p.block_size;
            if tail_len > 0 {
                self.qsa_prep_kv_append_f32.launch(
                    stream,
                    (tail_len, 1, 1),
                    (256, 1, 1),
                    0,
                    &[
                        KernelArg::Ptr(p.q_gate_in),
                        KernelArg::Ptr(p.k_in),
                        KernelArg::Ptr(p.v_in),
                        KernelArg::Ptr(p.idx_k_in.unwrap_or(0)),
                        KernelArg::Ptr(p.q_norm_w.unwrap_or(0)),
                        KernelArg::Ptr(p.k_norm_w.unwrap_or(0)),
                        KernelArg::Ptr(p.idx_k_norm_w.unwrap_or(0)),
                        KernelArg::Ptr(p.positions.unwrap_or(0)),
                        KernelArg::Ptr(p.mrope_pos3.unwrap_or(0)),
                        KernelArg::Ptr(p.block_table.unwrap_or(0)),
                        KernelArg::Ptr(p.q_out),
                        KernelArg::Ptr(p.gate_out.unwrap_or(0)),
                        KernelArg::Ptr(p.k_cache),
                        KernelArg::Ptr(p.v_cache),
                        KernelArg::Ptr(p.idx_k_tail.unwrap_or(0)),
                        KernelArg::Ptr(p.idx_pooled_k.unwrap_or(0)),
                        KernelArg::U32(p.num_tokens),
                        KernelArg::U32(p.num_q_heads),
                        KernelArg::U32(p.num_kv_heads),
                        KernelArg::U32(p.head_dim),
                        KernelArg::U32(p.idx_dim),
                        KernelArg::U32(p.rotary_dim),
                        KernelArg::U32(p.mrope_sections[0]),
                        KernelArg::U32(p.mrope_sections[1]),
                        KernelArg::U32(p.mrope_sections[2]),
                        KernelArg::U32(u32::from(p.mrope_interleaved)),
                        KernelArg::U32(p.page_size),
                        KernelArg::U32(p.block_size),
                        KernelArg::U32(p.start_pos),
                        KernelArg::U32(qg_stride),
                        KernelArg::U32(k_stride),
                        KernelArg::U32(v_stride),
                        KernelArg::U32(ik_stride),
                        KernelArg::U32(in_dt),
                        KernelArg::U32(nw_dt),
                        KernelArg::U32(qo_dt),
                        KernelArg::U32(go_dt),
                        KernelArg::U32(u32::from(p.kv_format.is_q8_0())),
                        KernelArg::F32(p.eps),
                        KernelArg::F32(p.rope_theta),
                        KernelArg::U32(2u32),
                    ],
                )?;
            }
        }
        Ok(())
    }

    pub fn launch_qsa_indexer_select_f32(
        &self,
        stream: CuStream,
        p: Sm89QsaIndexerSelectParams,
    ) -> Result<(), CudaError> {
        if p.num_queries == 0 {
            return Ok(());
        }
        if p.block_size == 0
            || p.idx_heads == 0
            || p.idx_dim == 0
            || p.idx_dim > 256
            || p.idx_heads.checked_mul(p.idx_dim).is_none_or(|v| v > 1024)
            || p.max_sel == 0
        {
            return Err(CudaError::InvalidArg(format!(
                "sm89_qsa_indexer_select_f32 invalid idx_heads={} idx_dim={} block_size={} max_sel={}",
                p.idx_heads, p.idx_dim, p.block_size, p.max_sel
            )));
        }
        let max_n_bid = p.start_pos.saturating_add(p.num_queries) / p.block_size;
        if (max_n_bid > 4096 || (p.positions.is_some() && p.max_blocks_stride > 4096))
            && (p.scores_scratch.is_none() || p.max_blocks_stride < max_n_bid)
        {
            return Err(CudaError::InvalidArg(format!(
                "sm89_qsa_indexer_select_f32 requires scores_scratch with max_blocks_stride >= {} when n_bid > 4096 (got scratch={} stride={})",
                max_n_bid,
                p.scores_scratch.is_some(),
                p.max_blocks_stride
            )));
        }
        let iq_dt = sm89_moe_dtype_code(p.idx_q_dtype)?;
        let nw_dt = sm89_moe_dtype_code(p.norm_w_dtype)?;
        let iq_stride = if p.idx_q_stride == 0 {
            p.idx_heads * p.idx_dim
        } else {
            p.idx_q_stride
        };
        self.qsa_indexer_select_f32.launch(
            stream,
            (p.num_queries, 1, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.idx_q_in),
                KernelArg::Ptr(p.idx_q_norm_w.unwrap_or(0)),
                KernelArg::Ptr(p.idx_pooled_k),
                KernelArg::Ptr(p.positions.unwrap_or(0)),
                KernelArg::Ptr(p.mrope_pos3.unwrap_or(0)),
                KernelArg::Ptr(p.scores_scratch.unwrap_or(0)),
                KernelArg::Ptr(p.selected_blocks),
                KernelArg::Ptr(p.selected_counts),
                KernelArg::U32(p.num_queries),
                KernelArg::U32(p.idx_heads),
                KernelArg::U32(p.idx_dim),
                KernelArg::U32(p.rotary_dim),
                KernelArg::U32(p.mrope_sections[0]),
                KernelArg::U32(p.mrope_sections[1]),
                KernelArg::U32(p.mrope_sections[2]),
                KernelArg::U32(u32::from(p.mrope_interleaved)),
                KernelArg::U32(p.start_pos),
                KernelArg::U32(p.block_size),
                KernelArg::U32(p.top_k_budget),
                KernelArg::U32(p.max_sel),
                KernelArg::U32(iq_stride),
                KernelArg::U32(p.max_blocks_stride),
                KernelArg::U32(u32::from(p.emit_token_indices)),
                KernelArg::U32(iq_dt),
                KernelArg::U32(nw_dt),
                KernelArg::F32(p.eps),
                KernelArg::F32(p.rope_theta),
            ],
        )
    }

    pub fn launch_qsa_indexed_attn_f32(
        &self,
        stream: CuStream,
        p: Sm89QsaIndexedAttnParams,
    ) -> Result<(), CudaError> {
        if p.num_queries == 0 || p.num_q_heads == 0 {
            return Ok(());
        }
        if p.num_kv_heads == 0
            || !p.num_q_heads.is_multiple_of(p.num_kv_heads)
            || p.head_dim == 0
            || p.head_dim > 256
        {
            return Err(CudaError::InvalidArg(format!(
                "sm89_qsa_indexed_attn_f32 invalid heads=({}/{}) head_dim={}",
                p.num_q_heads, p.num_kv_heads, p.head_dim
            )));
        }
        if p.kv_format.is_q8_0() && !p.head_dim.is_multiple_of(32) {
            return Err(CudaError::InvalidArg(format!(
                "sm89_qsa_indexed_attn_f32 Q8_0 KV requires head_dim multiple of 32, got {}",
                p.head_dim
            )));
        }
        let q_dt = sm89_moe_dtype_code(p.q_dtype)?;
        let g_dt = sm89_moe_dtype_code(p.gate_dtype)?;
        let o_dt = sm89_moe_dtype_code(p.out_dtype)?;
        let sel_b = p.sel_block_size.max(1);
        let gqa_ratio = p.num_q_heads / p.num_kv_heads;
        let groups_per_kv = gqa_ratio.div_ceil(4);
        let grid_x = p.num_kv_heads.checked_mul(groups_per_kv).ok_or_else(|| {
            CudaError::InvalidArg("sm89_qsa_indexed_attn_f32 grid dimension overflow".into())
        })?;
        self.qsa_indexed_attn_f32.launch(
            stream,
            (grid_x, p.num_queries, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.q),
                KernelArg::Ptr(p.gate.unwrap_or(0)),
                KernelArg::Ptr(p.k_cache),
                KernelArg::Ptr(p.v_cache),
                KernelArg::Ptr(p.block_table.unwrap_or(0)),
                KernelArg::Ptr(p.selected_blocks),
                KernelArg::Ptr(p.selected_counts),
                KernelArg::Ptr(p.positions.unwrap_or(0)),
                KernelArg::Ptr(p.out),
                KernelArg::U32(p.num_queries),
                KernelArg::U32(p.num_q_heads),
                KernelArg::U32(p.num_kv_heads),
                KernelArg::U32(p.head_dim),
                KernelArg::U32(p.page_size),
                KernelArg::U32(sel_b),
                KernelArg::U32(p.max_sel),
                KernelArg::U32(p.start_pos),
                KernelArg::U32(p.total_kv_len),
                KernelArg::U32(q_dt),
                KernelArg::U32(g_dt),
                KernelArg::U32(o_dt),
                KernelArg::U32(u32::from(p.kv_format.is_q8_0())),
                KernelArg::U32(u32::from(p.causal)),
                KernelArg::F32(p.scale),
            ],
        )
    }

    pub fn launch_qsa_full_attn_f32(
        &self,
        stream: CuStream,
        p: Sm89QsaFullAttnParams,
    ) -> Result<(), CudaError> {
        self.launch_qsa_indexed_attn_f32(
            stream,
            Sm89QsaIndexedAttnParams {
                q: p.q,
                gate: p.gate,
                k_cache: p.k_cache,
                v_cache: p.v_cache,
                block_table: p.block_table,
                selected_blocks: 0,
                selected_counts: 0,
                positions: p.positions,
                out: p.out,
                num_queries: p.num_queries,
                num_q_heads: p.num_q_heads,
                num_kv_heads: p.num_kv_heads,
                head_dim: p.head_dim,
                page_size: p.page_size,
                sel_block_size: 1,
                max_sel: 0,
                start_pos: p.start_pos,
                total_kv_len: p.total_kv_len,
                q_dtype: p.q_dtype,
                gate_dtype: p.gate_dtype,
                out_dtype: p.out_dtype,
                kv_format: p.kv_format,
                causal: p.causal,
                scale: p.scale,
            },
        )
    }

    pub fn launch_nextn_eh_concat_f32(
        &self,
        stream: CuStream,
        p: Sm89NextnEhConcatParams,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 || p.hidden_size == 0 || p.hc_count == 0 {
            return Ok(());
        }
        let e_dt = sm89_moe_dtype_code(p.e_dtype)?;
        let ew_dt = sm89_moe_dtype_code(p.enorm_w_dtype)?;
        let hw_dt = sm89_moe_dtype_code(p.hnorm_w_dtype)?;
        let out_dt = sm89_moe_dtype_code(p.out_dtype)?;
        self.nextn_eh_concat_f32.launch(
            stream,
            (p.num_tokens, 1, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.e_in),
                KernelArg::Ptr(p.enorm_w),
                KernelArg::Ptr(p.h_in),
                KernelArg::Ptr(p.hnorm_w),
                KernelArg::Ptr(p.eh_out),
                KernelArg::U32(p.num_tokens),
                KernelArg::U32(p.hidden_size),
                KernelArg::U32(p.hc_count),
                KernelArg::U32(e_dt),
                KernelArg::U32(ew_dt),
                KernelArg::U32(hw_dt),
                KernelArg::U32(out_dt),
                KernelArg::F32(p.eps),
            ],
        )
    }

    pub fn launch_ple_ngram_gather_f32(
        &self,
        stream: CuStream,
        p: Sm89PleNgramGatherParams,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 || p.ple_num_heads == 0 || p.ple_head_dim == 0 {
            return Ok(());
        }
        if p.ple_num_heads > 32 {
            return Err(CudaError::InvalidArg(format!(
                "sm89_ple_ngram_gather_f32 ple_num_heads={} exceeds 32",
                p.ple_num_heads
            )));
        }
        let tab_dt = sm89_moe_dtype_code(p.table_dtype)?;
        let do_adv = p.advance_prev && p.prev_tokens.is_some();
        let first_mode = if do_adv && p.num_tokens == 1 {
            1u32
        } else {
            0u32
        };

        self.ple_ngram_gather_f32.launch(
            stream,
            (p.num_tokens, 1, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.ple_table),
                KernelArg::Ptr(p.token_ids),
                KernelArg::Ptr(p.prev_tokens.unwrap_or(0)),
                KernelArg::Ptr(p.multipliers),
                KernelArg::Ptr(p.head_vocab_sizes),
                KernelArg::Ptr(p.head_offsets),
                KernelArg::Ptr(p.ple_emb_out),
                KernelArg::U32(p.token_offset),
                KernelArg::U32(p.num_tokens),
                KernelArg::U32(p.ple_num_heads),
                KernelArg::U32(p.ple_head_dim),
                KernelArg::I32(p.eos_token_id),
                KernelArg::U32(tab_dt),
                KernelArg::F32(p.table_scale),
                KernelArg::U32(first_mode),
            ],
        )?;

        if do_adv && p.num_tokens > 1 {
            self.ple_ngram_gather_f32.launch(
                stream,
                (1, 1, 1),
                (32, 1, 1),
                0,
                &[
                    KernelArg::Ptr(p.ple_table),
                    KernelArg::Ptr(p.token_ids),
                    KernelArg::Ptr(p.prev_tokens.unwrap_or(0)),
                    KernelArg::Ptr(p.multipliers),
                    KernelArg::Ptr(p.head_vocab_sizes),
                    KernelArg::Ptr(p.head_offsets),
                    KernelArg::Ptr(p.ple_emb_out),
                    KernelArg::U32(p.token_offset),
                    KernelArg::U32(p.num_tokens),
                    KernelArg::U32(p.ple_num_heads),
                    KernelArg::U32(p.ple_head_dim),
                    KernelArg::I32(p.eos_token_id),
                    KernelArg::U32(tab_dt),
                    KernelArg::F32(p.table_scale),
                    KernelArg::U32(2u32),
                ],
            )?;
        }
        Ok(())
    }

    pub fn launch_ple_gate_conv_f32(
        &self,
        stream: CuStream,
        p: Sm89PleGateConvParams,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 || p.hidden_size == 0 || p.hc_count == 0 {
            return Ok(());
        }
        if p.conv_kernel == 0 || p.conv_dilation == 0 {
            return Err(CudaError::InvalidArg(format!(
                "sm89_ple_gate_conv_f32 invalid conv_kernel={} conv_dilation={}",
                p.conv_kernel, p.conv_dilation
            )));
        }
        let nw_dt = sm89_moe_dtype_code(p.norm_w_dtype)?;
        let cw_dt = sm89_moe_dtype_code(p.conv_w_dtype)?;
        self.ple_gate_conv_f32.launch(
            stream,
            (p.hc_count, 1, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.ple_key_proj),
                KernelArg::Ptr(p.ple_val_proj),
                KernelArg::Ptr(p.norm_key_w),
                KernelArg::Ptr(p.norm_query_w),
                KernelArg::Ptr(p.norm_conv_w),
                KernelArg::Ptr(p.conv_w),
                KernelArg::Ptr(p.ple_hist.unwrap_or(0)),
                KernelArg::Ptr(p.r_streams),
                KernelArg::U32(p.num_tokens),
                KernelArg::U32(p.hidden_size),
                KernelArg::U32(p.hc_count),
                KernelArg::U32(p.conv_kernel),
                KernelArg::U32(p.conv_dilation),
                KernelArg::U32(nw_dt),
                KernelArg::U32(cw_dt),
                KernelArg::F32(p.eps),
            ],
        )
    }
}
