use crate::cuda_src::{SM120_GENERAL_KERNELS_SRC, SM120_MMA_KERNELS_SRC};
use crate::deepseek_v4_src::DEEPSEEK_V4_KERNELS_SRC;
use crate::dflash2_src::SM120_DFLASH2_KERNELS_SRC;
use crate::farkv_src::SM120_FARKV_KERNELS_SRC;
use crate::mistral5_src::{MISTRAL5_GENERAL_KERNELS_SRC, MISTRAL5_MMA_KERNELS_SRC};
use crate::nvfp4_src::SM120_NVFP4_KERNELS_SRC;
use crate::nvrtc_gemm::NvrtcGemmBackend;
use crate::qwen4_stq_src::SM120_QWEN4_STQ_KERNELS_SRC;
use crate::sm120_prefill_src::SM120_PREFILL_KERNELS_SRC;
use crate::{
    CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, CU_FUNC_ATTRIBUTE_NUM_REGS, CU_TENSOR_MAP_DATA_TYPE_UINT8,
    CU_TENSOR_MAP_DATA_TYPE_UINT16, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
    CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_SWIZZLE_128B,
    CU_TENSOR_MAP_SWIZZLE_NONE, CuDevicePtr, CuFunction, CuModule, CuStream, CuTensorMap,
    CudaError, CudaRuntime, CudaRuntimeRef, GemmExOp, NvrtcApi, PdlLaunchConfig, cu_ok,
};
use caldera_hal::DType;
use std::ffi::{CString, c_void};
use std::path::Path;
use std::sync::Arc;

#[derive(Debug, Clone, Copy)]
pub struct RmsNormParams {
    pub x: CuDevicePtr,
    pub weight: CuDevicePtr,
    pub out: CuDevicePtr,
    pub residual_in: CuDevicePtr,
    pub residual_out: CuDevicePtr,
    pub abl_u: CuDevicePtr,
    pub abl_scales: CuDevicePtr,
    pub rows: u32,
    pub hidden_size: u32,
    pub abl_rank: u32,
    pub eps: f32,
    pub dtype: DType,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct RopeParams {
    pub q: CuDevicePtr,
    pub k: CuDevicePtr,
    pub positions: CuDevicePtr,
    pub num_tokens: u32,
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub rotary_dim: u32,
    pub pos_offset: i32,
    pub rope_theta: f32,
    pub interleaved: bool,
    pub dtype: DType,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct DecodeGemvParams {
    pub x: CuDevicePtr,
    pub w: CuDevicePtr,
    pub y: CuDevicePtr,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub weight_dtype: DType,
    pub out_dtype: DType,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct DecodeGemvFp8Params {
    pub x: CuDevicePtr,
    pub w: CuDevicePtr,
    pub y: CuDevicePtr,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub scale: f32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct KvAppendParams {
    pub k_in: CuDevicePtr,
    pub v_in: CuDevicePtr,
    pub k_cache: CuDevicePtr,
    pub v_cache: CuDevicePtr,
    pub block_table: CuDevicePtr,
    pub num_tokens: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub page_size: u32,
    pub start_pos: u32,
    pub in_dtype: DType,
    pub cache_dtype: DType,
    pub k_scale: f32,
    pub v_scale: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct SwigluParams {
    pub gate: CuDevicePtr,
    pub up: CuDevicePtr,
    pub out: CuDevicePtr,
    pub n: u32,
    pub dtype: DType,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct DecodeGemvMxfp4QuantParams {
    pub x: CuDevicePtr,
    pub w: CuDevicePtr,
    pub y: CuDevicePtr,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct EmbedLookupParams {
    pub table: CuDevicePtr,
    pub token_ids: CuDevicePtr,
    pub out: CuDevicePtr,
    pub num_tokens: u32,
    pub hidden_size: u32,
    pub vocab_size: u32,
    pub table_dtype: DType,
    pub out_dtype: DType,
}

#[derive(Debug, Clone, Copy)]
pub struct EmbedGatherDevParams {
    pub table: CuDevicePtr,
    pub token_ids: CuDevicePtr,
    pub out: CuDevicePtr,
    pub token_offset: u32,
    pub num_tokens: u32,
    pub hidden_size: u32,
    pub vocab_size: u32,
    pub table_dtype: DType,
    pub out_dtype: DType,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct SoftmaxParams {
    pub input: CuDevicePtr,
    pub output: CuDevicePtr,
    pub rows: u32,
    pub cols: u32,
    pub dtype: DType,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct ArgmaxParams {
    pub logits: CuDevicePtr,
    pub out_idx: CuDevicePtr,
    pub out_val: CuDevicePtr,
    pub rows: u32,
    pub cols: u32,
    pub dtype: DType,
}

#[derive(Debug, Clone, Copy)]
pub struct AddBiasParams {
    pub x: CuDevicePtr,
    pub bias: CuDevicePtr,
    pub rows: u32,
    pub cols: u32,
    pub dtype: DType,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct PagedAttentionParams {
    pub q: CuDevicePtr,
    pub k_cache: CuDevicePtr,
    pub v_cache: CuDevicePtr,
    pub block_table: CuDevicePtr,
    pub out: CuDevicePtr,
    pub q_len: u32,
    pub past_len: u32,
    pub total_kv_len: u32,
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub page_size: u32,
    pub scale: f32,
    pub k_scale: f32,
    pub v_scale: f32,
    pub causal: bool,
    pub sliding_window: u32,
    pub qo_dtype: DType,
    pub kv_dtype: DType,
    pub enable_pdl: bool,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Abl4VramHeader {
    pub hidden_size: u32,
    pub num_layers: u32,
    pub max_rank: u32,
    pub scale: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct LoraSlotDesc {
    pub a_ptr: u64,
    pub b_ptr: u64,
    pub in_features: u32,
    pub out_features: u32,
    pub rank: u32,
    pub scale: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct WideResidualStepParams {
    pub streams: CuDevicePtr,
    pub update: CuDevicePtr,
    pub update2: CuDevicePtr,
    pub write_logits: CuDevicePtr,
    pub retain_logits: CuDevicePtr,
    pub read1_logits: CuDevicePtr,
    pub norm1: CuDevicePtr,
    pub out1: CuDevicePtr,
    pub read2_logits: CuDevicePtr,
    pub norm2: CuDevicePtr,
    pub out2: CuDevicePtr,
    pub rows: u32,
    pub hidden_size: u32,
    pub max_forget: f32,
    pub eps: f32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct WideResidualStepAbl4Params {
    pub streams: CuDevicePtr,
    pub update: CuDevicePtr,
    pub update2: CuDevicePtr,
    pub write_logits: CuDevicePtr,
    pub retain_logits: CuDevicePtr,
    pub read1_logits: CuDevicePtr,
    pub norm1: CuDevicePtr,
    pub out1: CuDevicePtr,
    pub read2_logits: CuDevicePtr,
    pub norm2: CuDevicePtr,
    pub out2: CuDevicePtr,
    pub abl_slot: CuDevicePtr,
    pub abl_layer: u32,
    pub abl_site: u32,
    pub abl_scale_override: f32,
    pub rows: u32,
    pub hidden_size: u32,
    pub max_forget: f32,
    pub eps: f32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct WideResidualStepPrefillFusedParams {
    pub streams: CuDevicePtr,
    pub update: CuDevicePtr,
    pub update2: CuDevicePtr,
    pub write_logits: CuDevicePtr,
    pub retain_logits: CuDevicePtr,
    pub read1_logits: CuDevicePtr,
    pub norm1: CuDevicePtr,
    pub out1: CuDevicePtr,
    pub out1_bf16: CuDevicePtr,
    pub out1_codes: CuDevicePtr,
    pub out1_scales: CuDevicePtr,
    pub read2_logits: CuDevicePtr,
    pub norm2: CuDevicePtr,
    pub out2: CuDevicePtr,
    pub out2_bf16: CuDevicePtr,
    pub abl_slot: CuDevicePtr,
    pub abl_layer: u32,
    pub abl_site: u32,
    pub abl_scale_override: f32,
    pub rows: u32,
    pub hidden_size: u32,
    pub max_forget: f32,
    pub eps: f32,
    pub enable_pdl: bool,
}

pub const MXFP8_QUANT2_BLOCK_BYTES: usize = 80;

#[derive(Debug, Clone, Copy)]
pub struct MxFp8QuantizeXParams {
    pub x: CuDevicePtr,
    pub x_dtype: DType,
    pub out_q: CuDevicePtr,
    pub rows: u32,
    pub k: u32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct MxFp8DecodeGemvPrequantParams {
    pub qx: CuDevicePtr,
    pub w: CuDevicePtr,
    pub y: CuDevicePtr,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct MxFp8PrefillGemmPrequantParams {
    pub qx: CuDevicePtr,
    pub w: CuDevicePtr,
    pub y: CuDevicePtr,
    pub y_dtype: DType,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct MxFp8DecodeGemvParams {
    pub x: CuDevicePtr,
    pub w: CuDevicePtr,
    pub y: CuDevicePtr,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct MxFp8SubsetLmHeadArgmaxParams {
    pub x: CuDevicePtr,
    pub w: CuDevicePtr,
    pub vocab_ids: CuDevicePtr,
    pub out_token_ids: CuDevicePtr,
    pub out_values: CuDevicePtr,
    pub scratch: CuDevicePtr,
    pub scratch_bytes: usize,
    pub m: u32,
    pub v_sub: u32,
    pub full_vocab: u32,
    pub k: u32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct MxFp8PrefillGemmParams {
    pub x: CuDevicePtr,
    pub x_dtype: DType,
    pub w: CuDevicePtr,
    pub y: CuDevicePtr,
    pub y_dtype: DType,
    pub scratch: CuDevicePtr,
    pub scratch_bytes: usize,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub tile_n: u32,
    pub enable_pdl: bool,
}

pub const MXFP4_QUANT3_BLOCK_BYTES: usize = 64;

#[derive(Debug, Clone, Copy)]
pub struct MxFp4QuantizeXParams {
    pub x: CuDevicePtr,
    pub out_q: CuDevicePtr,
    pub rows: u32,
    pub k: u32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct MxFp4MoeGroupedGemvPrequantParams {
    pub qx: CuDevicePtr,
    pub expert_table: CuDevicePtr,
    pub task_expert_ids: CuDevicePtr,
    pub task_token_ids: CuDevicePtr,
    pub task_weights: CuDevicePtr,
    pub y: CuDevicePtr,
    pub blob_offset_bytes: u64,
    pub num_tasks: u32,
    pub num_experts: u32,
    pub n: u32,
    pub k: u32,
    pub relu2_clamp: f32,
    pub zero_missing: bool,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct MxFp4MoePrefillGroupedGemmPrequantParams {
    pub qx: CuDevicePtr,
    pub expert_table: CuDevicePtr,
    pub task_expert_ids: CuDevicePtr,
    pub task_token_ids: CuDevicePtr,
    pub task_weights: CuDevicePtr,
    pub group_expert_ids: CuDevicePtr,
    pub group_offsets: CuDevicePtr,
    pub sorted_task_ids: CuDevicePtr,
    pub y: CuDevicePtr,
    pub blob_offset_bytes: u64,
    pub num_groups: u32,
    pub max_group_len: u32,
    pub num_tasks: u32,
    pub num_experts: u32,
    pub n: u32,
    pub k: u32,
    pub relu2_clamp: f32,
    pub zero_missing: bool,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct MxFp4MoeGroupedGemvParams {
    pub x: CuDevicePtr,
    pub expert_table: CuDevicePtr,
    pub task_expert_ids: CuDevicePtr,
    pub task_token_ids: CuDevicePtr,
    pub task_weights: CuDevicePtr,
    pub y: CuDevicePtr,
    pub blob_offset_bytes: u64,
    pub num_tasks: u32,
    pub num_experts: u32,
    pub n: u32,
    pub k: u32,
    pub relu2_clamp: f32,
    pub zero_missing: bool,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct MxFp4MoePrefillGroupedGemmParams {
    pub x: CuDevicePtr,
    pub expert_table: CuDevicePtr,
    pub task_expert_ids: CuDevicePtr,
    pub task_token_ids: CuDevicePtr,
    pub task_weights: CuDevicePtr,
    pub group_expert_ids: CuDevicePtr,
    pub group_offsets: CuDevicePtr,
    pub sorted_task_ids: CuDevicePtr,
    pub y: CuDevicePtr,
    pub blob_offset_bytes: u64,
    pub num_groups: u32,
    pub max_group_len: u32,
    pub num_tasks: u32,
    pub num_experts: u32,
    pub n: u32,
    pub k: u32,
    pub relu2_clamp: f32,
    pub zero_missing: bool,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct GdpConvPrepParams {
    pub proj: CuDevicePtr,
    pub conv_w: CuDevicePtr,
    pub conv_state: CuDevicePtr,
    pub conv_state_ptrs: CuDevicePtr,
    pub y_out: CuDevicePtr,
    pub batch: u32,
    pub tokens_per_seq: u32,
    pub conv_cols: u32,
    pub proj_stride: u32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct GdpScanParams {
    pub conv_y: CuDevicePtr,
    pub ab: CuDevicePtr,
    pub a_log: CuDevicePtr,
    pub dt_bias: CuDevicePtr,
    pub s_state: CuDevicePtr,
    pub s_state_ptrs: CuDevicePtr,
    pub out: CuDevicePtr,
    pub batch: u32,
    pub tokens_per_seq: u32,
    pub n_heads: u32,
    pub qk_dim: u32,
    pub v_dim: u32,
    pub num_householder: u32,
    pub conv_cols: u32,
    pub ab_stride: u32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct GdpGramParams {
    pub conv_y: CuDevicePtr,
    pub ab: CuDevicePtr,
    pub a_log: CuDevicePtr,
    pub dt_bias: CuDevicePtr,
    pub q_normed: CuDevicePtr,
    pub k_normed: CuDevicePtr,
    pub v_out: CuDevicePtr,
    pub decay_out: CuDevicePtr,
    pub beta_out: CuDevicePtr,
    pub gram_kk: CuDevicePtr,
    pub gram_kq: CuDevicePtr,
    pub batch: u32,
    pub tokens_per_seq: u32,
    pub n_heads: u32,
    pub qk_dim: u32,
    pub v_dim: u32,
    pub conv_cols: u32,
    pub ab_stride: u32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct GdpScanPromptParams {
    pub q_normed: CuDevicePtr,
    pub k_normed: CuDevicePtr,
    pub v_in: CuDevicePtr,
    pub decay_in: CuDevicePtr,
    pub beta_in: CuDevicePtr,
    pub gram_kk: CuDevicePtr,
    pub gram_kq: CuDevicePtr,
    pub s_state: CuDevicePtr,
    pub s_state_ptrs: CuDevicePtr,
    pub out: CuDevicePtr,
    pub batch: u32,
    pub tokens_per_seq: u32,
    pub n_heads: u32,
    pub qk_dim: u32,
    pub v_dim: u32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct GdpGateNormParams {
    pub o: CuDevicePtr,
    pub z: CuDevicePtr,
    pub norm_weight: CuDevicePtr,
    pub out: CuDevicePtr,
    pub num_tokens: u32,
    pub n_heads: u32,
    pub head_dim: u32,
    pub z_stride: u32,
    pub eps: f32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct LayerNormParams {
    pub x: CuDevicePtr,
    pub weight: CuDevicePtr,
    pub bias: CuDevicePtr,
    pub out: CuDevicePtr,
    pub rows: u32,
    pub cols: u32,
    pub eps: f32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct SdsaKvStoreParams {
    pub k_in: CuDevicePtr,
    pub v_in: CuDevicePtr,
    pub kv_pages: CuDevicePtr,
    pub block_tables: CuDevicePtr,
    pub positions: CuDevicePtr,
    pub seq_ids: CuDevicePtr,
    pub num_tokens: u32,
    pub k_stride: u32,
    pub v_stride: u32,
    pub head_dim: u32,
    pub page_bytes: u32,
    pub tokens_per_page: u32,
    pub kv_offset_in_page: u32,
    pub block_table_stride: u32,
    pub is_bf16_kv: bool,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct SdsaIdxPrepareParams {
    pub q_idx_raw: CuDevicePtr,
    pub k_idx_raw: CuDevicePtr,
    pub w_raw: CuDevicePtr,
    pub idx_k_norm: CuDevicePtr,
    pub idx_k_norm_b: CuDevicePtr,
    pub kv_pages: CuDevicePtr,
    pub block_tables: CuDevicePtr,
    pub positions: CuDevicePtr,
    pub seq_ids: CuDevicePtr,
    pub qf_out: CuDevicePtr,
    pub qw_out: CuDevicePtr,
    pub num_tokens: u32,
    pub idx_heads: u32,
    pub idx_dim: u32,
    pub k_stride: u32,
    pub w_stride: u32,
    pub page_bytes: u32,
    pub tokens_per_page: u32,
    pub idx_offset_in_page: u32,
    pub block_table_stride: u32,
    pub eps: f32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct SdsaIdxScoresParams {
    pub qf: CuDevicePtr,
    pub qw: CuDevicePtr,
    pub kv_pages: CuDevicePtr,
    pub block_tables: CuDevicePtr,
    pub kv_lens: CuDevicePtr,
    pub q_positions: CuDevicePtr,
    pub seq_ids: CuDevicePtr,
    pub scores_out: CuDevicePtr,
    pub num_queries: u32,
    pub max_kv_len: u32,
    pub scores_stride: u32,
    pub idx_heads: u32,
    pub idx_dim: u32,
    pub page_bytes: u32,
    pub tokens_per_page: u32,
    pub idx_offset_in_page: u32,
    pub block_table_stride: u32,
    pub causal: bool,
    pub enable_pdl: bool,
}

pub const SDSA_KEY_PANEL_KEYS: usize = 128;
pub const SDSA_KEY_PANEL_BYTES: usize = 4224 * 4;
pub const SDSA_QUERY_PANEL_ROW_BYTES: usize = 512;
pub const SDSA_TOPK_RUNNING_SAMPLED_MAX_TOP_K: usize = 2048;
pub const SDSA_TOPK_RUNNING_SAMPLED_SMEM_BYTES: u32 = 49_312;
const GDP_SCAN_PROMPT_TF32_SMEM_BYTES: u32 = 71_728;

#[derive(Debug, Clone, Copy)]
pub struct SdsaIdxKeyPanelsSliceParams {
    pub kv_pages: CuDevicePtr,
    pub block_tables: CuDevicePtr,
    pub kv_lens: CuDevicePtr,
    pub panels_out: CuDevicePtr,
    pub seq_id: u32,
    pub k_start: u32,
    pub k_count: u32,
    pub page_bytes: u32,
    pub tokens_per_page: u32,
    pub idx_offset_in_page: u32,
    pub block_table_stride: u32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct SdsaIdxQueryPanelsParams {
    pub qf: CuDevicePtr,
    pub q_panels_out: CuDevicePtr,
    pub num_queries: u32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct SdsaIdxPanelScoresParams {
    pub q_panels: CuDevicePtr,
    pub qw: CuDevicePtr,
    pub kv_lens: CuDevicePtr,
    pub q_positions: CuDevicePtr,
    pub seq_ids: CuDevicePtr,
    pub k_panels: CuDevicePtr,
    pub scores_out: CuDevicePtr,
    pub sub_q: u32,
    pub k_start: u32,
    pub k_count: u32,
    pub scores_stride: u32,
    pub top_k: u32,
    pub causal: bool,
    pub stream_stores: bool,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct SdsaIdxTopkRunningSampledParams {
    pub scores: CuDevicePtr,
    pub kv_lens: CuDevicePtr,
    pub q_positions: CuDevicePtr,
    pub seq_ids: CuDevicePtr,
    pub running_cand: CuDevicePtr,
    pub running_min: CuDevicePtr,
    pub running_cnt: CuDevicePtr,
    pub out_indices: CuDevicePtr,
    pub out_counts: CuDevicePtr,
    pub sub_q: u32,
    pub k_start: u32,
    pub k_count: u32,
    pub scores_stride: u32,
    pub top_k: u32,
    pub causal: bool,
    pub is_first_slice: bool,
    pub is_last_slice: bool,
    pub reverse_slices: bool,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct SdsaIdxTopkParams {
    pub scores: CuDevicePtr,
    pub kv_lens: CuDevicePtr,
    pub q_positions: CuDevicePtr,
    pub seq_ids: CuDevicePtr,
    pub out_indices: CuDevicePtr,
    pub out_counts: CuDevicePtr,
    pub num_queries: u32,
    pub scores_stride: u32,
    pub top_k: u32,
    pub causal: bool,
    pub enable_pdl: bool,
    pub scratch: CuDevicePtr,
    pub scratch_bytes: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct SdsaAttendParams {
    pub q: CuDevicePtr,
    pub kv_pages: CuDevicePtr,
    pub block_tables: CuDevicePtr,
    pub sel_indices: CuDevicePtr,
    pub sel_counts: CuDevicePtr,
    pub seq_ids: CuDevicePtr,
    pub out: CuDevicePtr,
    pub num_queries: u32,
    pub q_stride: u32,
    pub top_k_stride: u32,
    pub num_q_heads: u32,
    pub head_dim: u32,
    pub page_bytes: u32,
    pub tokens_per_page: u32,
    pub kv_offset_in_page: u32,
    pub block_table_stride: u32,
    pub scale: f32,
    pub is_bf16_kv: bool,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct MoeRouterSigmoidTop10Params {
    pub logits: CuDevicePtr,
    pub bias: CuDevicePtr,
    pub out_ids: CuDevicePtr,
    pub out_weights: CuDevicePtr,
    pub num_tokens: u32,
    pub num_experts: u32,
    pub top_k: u32,
    pub routed_scale: f32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct MoeRingParams {
    pub lat: CuDevicePtr,
    pub expert_ids: CuDevicePtr,
    pub weights: CuDevicePtr,
    pub expert_table: CuDevicePtr,
    pub ctrl_dev: CuDevicePtr,
    pub payload_dev: CuDevicePtr,
    pub task_cpu_slot: CuDevicePtr,
    pub seq_counter_dev: CuDevicePtr,
    pub batch: u32,
    pub top_k: u32,
    pub layer: u32,
    pub latent_dim: u32,
    pub hidden_dim: u32,
    pub clamp: f32,
    pub ring_even_if_empty: bool,
    pub allow_multi_batch: bool,
    pub dedup_cold: bool,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct MoeMergeParams {
    pub gpu_out: CuDevicePtr,
    pub ctrl_dev: CuDevicePtr,
    pub payload_dev: CuDevicePtr,
    pub task_cpu_slot: CuDevicePtr,
    pub task_weights: CuDevicePtr,
    pub lat_sum_out: CuDevicePtr,
    pub batch: u32,
    pub top_k: u32,
    pub latent_dim: u32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct MoeGroupHotSmallParams {
    pub expert_ids: CuDevicePtr,
    pub expert_table: CuDevicePtr,
    pub group_eids: CuDevicePtr,
    pub group_offs: CuDevicePtr,
    pub sorted_tids: CuDevicePtr,
    pub total_tasks: u32,
    pub num_experts: u32,
    pub max_groups: u32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct Relu2Q81Params {
    pub x: CuDevicePtr,
    pub out_q8_1: CuDevicePtr,
    pub out_f32: CuDevicePtr,
    pub rows: u32,
    pub cols: u32,
    pub clamp: f32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct LatentCombineParams {
    pub inputs: CuDevicePtr,
    pub weights: CuDevicePtr,
    pub norm_weight: CuDevicePtr,
    pub out: CuDevicePtr,
    pub out_bf16: CuDevicePtr,
    pub rows: u32,
    pub num_items: u32,
    pub cols: u32,
    pub eps: f32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct Abl4FullRxrRowsParams {
    pub y: CuDevicePtr,
    pub abl_slot: CuDevicePtr,
    pub layer_index: u32,
    pub site: u32,
    pub rows: u32,
    pub hidden_size: u32,
    pub scale_override: f32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct LoraApplyGemvParams {
    pub x: CuDevicePtr,
    pub y: CuDevicePtr,
    pub descs: CuDevicePtr,
    pub slot_idx: u32,
    pub rows: u32,
    pub in_features: u32,
    pub out_features: u32,
    pub extra_scale: f32,
    pub enable_pdl: bool,
}

pub fn mxfp8_planes_scale_offset(rows: u32, cols: u32) -> usize {
    let raw = (rows as usize) * (cols as usize);
    (raw + 255) & !255
}

pub fn mxfp8_planes_bytes(rows: u32, cols: u32) -> usize {
    let sc_off = mxfp8_planes_scale_offset(rows, cols);
    let sc_bytes = ((rows as usize) * (cols as usize / 32) + 255) & !255;
    sc_off + sc_bytes
}

pub fn mxfp4_w4a8_block_tokens(total_tasks: u32, num_groups: u32) -> u32 {
    if num_groups == 0 {
        return 64;
    }
    if total_tasks / num_groups <= 64 {
        64
    } else {
        96
    }
}

pub fn mxfp4_w4a8_max_blocks(total_tasks: u32, num_groups: u32, block_tokens: u32) -> u32 {
    let bt = block_tokens.max(1);
    num_groups + total_tasks / bt
}

pub fn mx_head_proxy_offsets(vocab: u32, k: u32) -> (usize, usize, usize, usize) {
    let align256 = |v: usize| -> usize { (v + 255) & !255 };
    let v_pad = (vocab as usize).div_ceil(16) * 16;
    let n_chunks = (k as usize) / 128;
    let wq_bytes = align256(v_pad * n_chunks * 32);
    let sc_bytes = align256(v_pad * n_chunks * 8);
    let sc_off = wq_bytes;
    let total = sc_off + sc_bytes;
    (0, sc_off, total, total)
}

pub fn mx_head_proxy_bytes(vocab: u32, k: u32) -> usize {
    mx_head_proxy_offsets(vocab, k).3
}

#[derive(Debug, Clone, Copy)]
pub struct MxFp8QuantizePlanesParams {
    pub x: CuDevicePtr,
    pub row_ids: CuDevicePtr,
    pub x_dtype: DType,
    pub out_codes: CuDevicePtr,
    pub out_scales: CuDevicePtr,
    pub rows: u32,
    pub cols: u32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct MxFp8DensePlanesParams {
    pub a_codes: CuDevicePtr,
    pub a_scales: CuDevicePtr,
    pub w: CuDevicePtr,
    pub y: CuDevicePtr,
    pub y_dtype: DType,
    pub ld_y: u64,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct MxFp8DenseRelu2Params {
    pub a_codes: CuDevicePtr,
    pub a_scales: CuDevicePtr,
    pub w: CuDevicePtr,
    pub out_codes: CuDevicePtr,
    pub out_scales: CuDevicePtr,
    pub relu2_cap: f32,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct MxFp4W4A8PlanBlocksParams {
    pub group_offsets: CuDevicePtr,
    pub blk_off: CuDevicePtr,
    pub num_groups: u32,
    pub block_tokens: u32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct MxFp4MoeW4A8Params {
    pub a_codes: CuDevicePtr,
    pub a_scales: CuDevicePtr,
    pub expert_table: CuDevicePtr,
    pub blob_offset_bytes: u64,
    pub group_expert_ids: CuDevicePtr,
    pub group_offsets: CuDevicePtr,
    pub blk_off: CuDevicePtr,
    pub sorted_task_ids: CuDevicePtr,
    pub task_token_ids: CuDevicePtr,
    pub scatter_tok_ids: CuDevicePtr,
    pub task_weights: CuDevicePtr,
    pub dst: CuDevicePtr,
    pub relu2_codes: CuDevicePtr,
    pub relu2_scales: CuDevicePtr,
    pub ld_dst: u64,
    pub relu2_clamp: f32,
    pub total_tasks: u32,
    pub num_groups: u32,
    pub num_experts: u32,
    pub n: u32,
    pub k: u32,
    pub block_tokens: u32,
    pub in_sorted_order: bool,
    pub out_in_sorted_order: bool,
    pub out_dtype: DType,
    pub colmajor_w4: bool,
    pub zero_missing: bool,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct MxHeadProxyPackParams {
    pub head_mxfp8: CuDevicePtr,
    pub proxy_buf: CuDevicePtr,
    pub vocab: u32,
    pub k: u32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct MxHeadProxyPackSubsetParams {
    pub head_mxfp8: CuDevicePtr,
    pub vocab_ids: CuDevicePtr,
    pub proxy_buf: CuDevicePtr,
    pub row_offset: u32,
    pub row_count: u32,
    pub total_rows: u32,
    pub full_vocab: u32,
    pub k: u32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct MxScreenTop1Params {
    pub w_mxfp8: CuDevicePtr,
    pub proxy_buf: CuDevicePtr,
    pub x: CuDevicePtr,
    pub scratch: CuDevicePtr,
    pub scratch_bytes: usize,
    pub out_token_ids: CuDevicePtr,
    pub out_values: CuDevicePtr,
    pub out_probs: CuDevicePtr,
    pub m: u32,
    pub vocab: u32,
    pub k: u32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct MxScreenTop1SubsetParams {
    pub w_mxfp8: CuDevicePtr,
    pub proxy_buf: CuDevicePtr,
    pub vocab_ids: CuDevicePtr,
    pub x: CuDevicePtr,
    pub scratch: CuDevicePtr,
    pub scratch_bytes: usize,
    pub out_token_ids: CuDevicePtr,
    pub out_values: CuDevicePtr,
    pub out_probs: CuDevicePtr,
    pub m: u32,
    pub vocab: u32,
    pub full_vocab: u32,
    pub k: u32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct MxVheadParams {
    pub w_mxfp8: CuDevicePtr,
    pub proxy_buf: CuDevicePtr,
    pub x: CuDevicePtr,
    pub y: CuDevicePtr,
    pub ld_y: u64,
    pub scratch: CuDevicePtr,
    pub scratch_bytes: usize,
    pub out_token_ids: CuDevicePtr,
    pub m: u32,
    pub vocab: u32,
    pub k: u32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct MxVheadWithPmaxParams {
    pub w_mxfp8: CuDevicePtr,
    pub proxy_buf: CuDevicePtr,
    pub x: CuDevicePtr,
    pub y: CuDevicePtr,
    pub ld_y: u64,
    pub scratch: CuDevicePtr,
    pub scratch_bytes: usize,
    pub out_token_ids: CuDevicePtr,
    pub out_pmax: CuDevicePtr,
    pub m: u32,
    pub vocab: u32,
    pub k: u32,
    pub enable_pdl: bool,
}

pub const MXFP8_Q8_1_BLOCK_BYTES: usize = 36;

pub fn mxfp8_q8_1_bytes(rows: u32, cols: u32) -> usize {
    (rows as usize) * (cols.div_ceil(32) as usize) * MXFP8_Q8_1_BLOCK_BYTES
}

#[derive(Debug, Clone, Copy, Default)]
pub struct MxFp8DecodeGemvQ81Params {
    pub x_f32: CuDevicePtr,
    pub x_q8_1: CuDevicePtr,
    pub q8_scratch: CuDevicePtr,
    pub w: CuDevicePtr,
    pub y: CuDevicePtr,
    pub ld_y: u64,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub paired_weights: bool,
    pub early_pdl_trigger: bool,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct MxFp8DecodeGemvRelu2Q81Params {
    pub x_f32: CuDevicePtr,
    pub x_q8_1: CuDevicePtr,
    pub q8_scratch: CuDevicePtr,
    pub w: CuDevicePtr,
    pub out_q8_1: CuDevicePtr,
    pub out_f32: CuDevicePtr,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub clamp: f32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct MxFp8PairPackParams {
    pub src: CuDevicePtr,
    pub dst: CuDevicePtr,
    pub invalid_flag: CuDevicePtr,
    pub n: u32,
    pub k: u32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct MxFp8PairDownQ81Params {
    pub w_paired: CuDevicePtr,
    pub x_q8_1: CuDevicePtr,
    pub y: CuDevicePtr,
    pub ld_y: u64,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub discard_x_q8: bool,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct MoeRouterEarlyBf16Params {
    pub x: CuDevicePtr,
    pub w_bf16: CuDevicePtr,
    pub logits: CuDevicePtr,
    pub m: u32,
    pub num_experts: u32,
    pub hidden_size: u32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct MoeRouterLatentTop10Params {
    pub logits: CuDevicePtr,
    pub bias: CuDevicePtr,
    pub x: CuDevicePtr,
    pub w_lat_bf16: CuDevicePtr,
    pub out_ids: CuDevicePtr,
    pub out_weights: CuDevicePtr,
    pub out_lat: CuDevicePtr,
    pub m: u32,
    pub num_experts: u32,
    pub top_k: u32,
    pub hidden_size: u32,
    pub latent_dim: u32,
    pub routed_scale: f32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct MoePlanQ81Params {
    pub lat_f32: CuDevicePtr,
    pub out_lat_q8_1: CuDevicePtr,
    pub expert_ids: CuDevicePtr,
    pub expert_table: CuDevicePtr,
    pub group_eids: CuDevicePtr,
    pub group_offs: CuDevicePtr,
    pub sorted_tids: CuDevicePtr,
    pub batch: u32,
    pub latent_dim: u32,
    pub total_tasks: u32,
    pub num_experts: u32,
    pub max_groups: u32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct MxFp4MoeUpQ81Pair24Params {
    pub lat_q8_1: CuDevicePtr,
    pub expert_table: CuDevicePtr,
    pub group_expert_ids: CuDevicePtr,
    pub group_offsets: CuDevicePtr,
    pub sorted_task_ids: CuDevicePtr,
    pub task_token_ids: CuDevicePtr,
    pub out_aux_q8: CuDevicePtr,
    pub out_group_masks: CuDevicePtr,
    pub out_f32: CuDevicePtr,
    pub blob_offset_bytes: u64,
    pub num_groups: u32,
    pub num_tasks: u32,
    pub num_experts: u32,
    pub top_k: u32,
    pub n: u32,
    pub k: u32,
    pub relu2_clamp: f32,
    pub out_indexed_by_pos: bool,
    pub enable_pdl: bool,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GdpCommitLayerWeights {
    pub conv_w: CuDevicePtr,
    pub a_log: CuDevicePtr,
    pub dt_bias: CuDevicePtr,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct GdpCommit2dParams<'a> {
    pub saved_proj_base: CuDevicePtr,
    pub saved_ab_base: CuDevicePtr,
    pub proj_layer_stride_elems: u64,
    pub ab_layer_stride_elems: u64,
    pub proj_batch_stride_elems: u64,
    pub ab_batch_stride_elems: u64,
    pub s_state_base: CuDevicePtr,
    pub s_state_layer_stride_bytes: u64,
    pub conv_state_offset_bytes: u64,
    pub s_state_batch_stride_bytes: u64,
    pub s_state_ptrs: CuDevicePtr,
    pub conv_state_ptrs: CuDevicePtr,
    pub ptr_layer_stride: u32,
    pub layer_weights_dev: CuDevicePtr,
    pub layers: &'a [GdpCommitLayerWeights],
    pub n_gdp: u32,
    pub batch: u32,
    pub accepted_tokens: u32,
    pub n_heads: u32,
    pub qk_dim: u32,
    pub v_dim: u32,
    pub num_householder: u32,
    pub conv_cols: u32,
    pub proj_stride: u32,
    pub ab_stride: u32,
    pub enable_pdl: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GdpCommit2dKernelArgs {
    saved_proj_base: u64,
    saved_ab_base: u64,
    proj_layer_stride_elems: u64,
    ab_layer_stride_elems: u64,
    proj_batch_stride_elems: u64,
    ab_batch_stride_elems: u64,
    s_state_base: u64,
    s_state_layer_stride_bytes: u64,
    conv_state_offset_bytes: u64,
    s_state_batch_stride_bytes: u64,
    s_state_ptrs: u64,
    conv_state_ptrs: u64,
    layer_weights_dev: u64,
    inline_layers: [GdpCommitLayerWeights; 32],
    ptr_layer_stride: u32,
    n_gdp: u32,
    batch: u32,
    accepted_tokens: u32,
    n_heads: u32,
    qk_dim: u32,
    v_dim: u32,
    num_householder: u32,
    conv_cols: u32,
    proj_stride: u32,
    ab_stride: u32,
    pdl: u32,
}

const _: () = assert!(std::mem::size_of::<GdpCommit2dKernelArgs>() == 920);

#[derive(Debug, Clone, Copy)]
pub struct MxSampleLogitsTop64Params {
    pub y: CuDevicePtr,
    pub vhead_vs_ptr: CuDevicePtr,
    pub out_token_ids: CuDevicePtr,
    pub out_pmax: CuDevicePtr,
    pub vocab: u32,
    pub m: u32,
    pub ld_y: u64,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub min_p: f32,
    pub seed: u64,
    pub base_step: u64,
    pub enable_pdl: bool,
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Mx8DenseTmaArgs {
    tm_act: CuTensorMap,
    tm_w: CuTensorMap,
    tm_w_sc: CuTensorMap,
    a_scale: u64,
    dst: u64,
    relu2_scales: u64,
    ld_dst: u64,
    relu2_cap: f32,
    ntok: i32,
    n_rows: i32,
    tok_tiles: i32,
    row_tiles: i32,
    group: i32,
    k_tiles: i32,
    tiles: i32,
    bf16: i32,
    wide: i32,
    pdl: u32,
    _pad: [u32; 3],
}

const _: () = assert!(std::mem::size_of::<Mx8DenseTmaArgs>() == 512);

#[repr(C)]
#[derive(Clone, Copy)]
struct W4A8MoeArgs {
    a_codes: u64,
    a_scales: u64,
    expert_table: u64,
    blob_offset_bytes: u64,
    group_expert_ids: u64,
    group_offsets: u64,
    blk_off: u64,
    sorted_task_ids: u64,
    task_token_ids: u64,
    scatter_tok_ids: u64,
    task_weights: u64,
    dst: u64,
    relu2_codes: u64,
    relu2_scales: u64,
    ld_dst: u64,
    relu2_clamp: f32,
    num_groups: u32,
    num_experts: u32,
    n_rows: u32,
    k_cols: u32,
    row_tiles: u32,
    out_in_sorted_order: u32,
    bf16: u32,
    zero_missing: u32,
    pdl: u32,
    _pad: u32,
}

const MX8_TMA_SMEM_BYTES: u32 = 86_048;
const MX8_CPASYNC_SMEM_BYTES: u32 = 70_656;
const W4A8_BT64_SMEM_BYTES: u32 = 37_376;
const W4A8_BT96_SMEM_BYTES: u32 = 45_824;
const VHEAD_SCRATCH_STRUCT_BYTES: usize = 33_280;
pub const VHEAD_SCRATCH_RESCORED_CNT_OFFSET: usize = 33_092;
pub const VHEAD_SCRATCH_UNCERTAIN_MASK_OFFSET: usize = 33_124;
const NVFP4_TMA_SMEM_BYTES: u32 = 85_120;
const NVFP4_DECODE_ATTN_SMEM_BYTES: u32 = 13_312;
const QWEN4_I8_TMA_SMEM_BYTES: u32 = 68_608;
const QWEN4_STQ_PF_SMEM_BYTES: u32 = 92_160;
const QWEN4_STQ_PF_BM128_SMEM_BYTES: u32 = 58_368;

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Qwen4I8TmaGemmArgs {
    tm_a: CuTensorMap,
    tm_b: CuTensorMap,
    a_scale: u64,
    w_scale: u64,
    dst: u64,
    m_rows: u32,
    m_padded: u32,
    n_rows: u32,
    k_cols: u32,
    dst_bf16: u32,
    pdl: u32,
    _pad: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<Qwen4I8TmaGemmArgs>() == 320);

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct NvFp4DenseTmaArgs {
    a_codes0: CuTensorMap,
    a_codes1: CuTensorMap,
    a_scales0: CuTensorMap,
    a_scales1: CuTensorMap,
    b_codes: CuTensorMap,
    b_scales: CuTensorMap,
    gs: u64,
    w_scale_ptr: u64,
    residual: u64,
    dst: u64,
    ld_dst: u64,
    w_scale_val: f32,
    tokens: i32,
    n_rows: i32,
    k_cols: i32,
    tok_tiles: i32,
    add_residual: u32,
    res_bf16: u32,
    out_bf16: u32,
    pdl: u32,
    _pad: [u32; 13],
}

const _: () = assert!(std::mem::size_of::<NvFp4DenseTmaArgs>() == 896);

pub fn nvfp4_planes_scale_offset(rows: u32, k: u32) -> usize {
    (rows as usize) * (k as usize / 2)
}

pub fn nvfp4_planes_bytes(rows: u32, k: u32) -> usize {
    let sc_off = nvfp4_planes_scale_offset(rows, k);
    let sc_bytes = (rows as usize).div_ceil(128) * (k as usize / 64) * 512;
    sc_off + sc_bytes
}

pub fn nvfp4_decode_scratch_bytes(max_m: u32, max_n: u32, max_k: u32) -> usize {
    let align256 = |v: usize| -> usize { (v + 255) & !255 };
    let max_cols = (max_m.max(1) as usize) * 3;
    let codes = align256(max_cols * (max_k as usize).div_ceil(2));
    let scales = align256(max_cols * (max_k as usize).div_ceil(64) * 4);
    let gs = align256((max_m.max(1) as usize) * 4);
    let tmp_y = align256(2 * (max_m.max(1) as usize) * (max_n as usize) * 4);
    let splitk_y = align256(16 * (max_n as usize) * 4);
    codes + scales + gs + tmp_y + splitk_y
}

pub fn nvfp4_prefill_scratch_bytes(max_m: u32, max_k: u32) -> usize {
    let align256 = |v: usize| -> usize { (v + 255) & !255 };
    let pad_m = (max_m.max(1) as usize).div_ceil(256) * 256;
    let pad_k = (max_k.max(64) as usize).div_ceil(256) * 256;
    let codes = align256(pad_m * (pad_k / 2));
    let scales = align256(pad_m * (pad_k / 16));
    let gs = align256(pad_m * 4);
    2 * codes + 2 * scales + gs
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum NvFp4Epilogue {
    Plain,
    ResidualAdd {
        residual: CuDevicePtr,
        residual_dtype: DType,
    },
    SwiGlu {
        w_up: CuDevicePtr,
        w_up_scale_ptr: CuDevicePtr,
        w_up_scale: f32,
    },
    Abl4 {
        abl_slot: CuDevicePtr,
        layer_index: u32,
        site: u32,
        scale_override: f32,
        residual: CuDevicePtr,
        residual_dtype: DType,
    },
}

#[derive(Debug, Clone, Copy)]
pub struct NvFp4BlocksToPlanesParams {
    pub src_blocks: CuDevicePtr,
    pub dst_planes: CuDevicePtr,
    pub rows: u32,
    pub k: u32,
    pub ggml_interleaved: bool,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct NvFp4DecodeGemvParams {
    pub x: CuDevicePtr,
    pub x_dtype: DType,
    pub w: CuDevicePtr,
    pub w_scale_ptr: CuDevicePtr,
    pub w_scale: f32,
    pub y: CuDevicePtr,
    pub y_dtype: DType,
    pub scratch: CuDevicePtr,
    pub scratch_bytes: usize,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub epilogue: NvFp4Epilogue,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct NvFp4PrefillGemmParams {
    pub x: CuDevicePtr,
    pub x_dtype: DType,
    pub ld_x: u32,
    pub w: CuDevicePtr,
    pub w_scale_ptr: CuDevicePtr,
    pub w_scale: f32,
    pub residual: CuDevicePtr,
    pub residual_dtype: DType,
    pub add_residual: bool,
    pub y: CuDevicePtr,
    pub y_dtype: DType,
    pub ld_y: u64,
    pub scratch: CuDevicePtr,
    pub scratch_bytes: usize,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub single_term_fast: bool,
    pub enable_pdl: bool,
}

pub const HYBRID_ATTN_PASS_INIT: u32 = 1;
pub const HYBRID_ATTN_PASS_FINALIZE: u32 = 2;
pub const HYBRID_ATTN_PASS_SINGLE: u32 = HYBRID_ATTN_PASS_INIT | HYBRID_ATTN_PASS_FINALIZE;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HybridKvFormat {
    Fp16,
    NvFp4,
    Int8,
}

impl HybridKvFormat {
    fn code(self) -> u32 {
        match self {
            Self::Fp16 => 0,
            Self::NvFp4 => 1,
            Self::Int8 => 2,
        }
    }
}

pub fn hybrid_kv_cell_bytes(format: HybridKvFormat, num_kv_heads: u32, head_dim: u32) -> usize {
    let n_kv = num_kv_heads as usize;
    let hd = head_dim as usize;
    match format {
        HybridKvFormat::Fp16 => n_kv * hd * 2,
        HybridKvFormat::NvFp4 => (n_kv * ((hd / 2) + (hd / 16)) + 15) & !15,
        HybridKvFormat::Int8 => (n_kv * hd + n_kv * (hd / 64) * 2 + 15) & !15,
    }
}

pub fn hybrid_swa_ring_cells(window: u32, max_append_tokens: u32) -> u32 {
    let extra = max_append_tokens.max(16);
    (window.saturating_add(extra).saturating_add(15)) & !15
}

pub fn hybrid_decode_attn_scratch_bytes(
    max_queries: u32,
    num_q_heads: u32,
    head_dim: u32,
    max_splits: u32,
) -> usize {
    let align256 = |v: usize| -> usize { (v + 255) & !255 };
    let eff_splits = if max_splits == 0 {
        512
    } else {
        max_splits.clamp(1, 512)
    };
    let slots =
        (max_queries.max(1) as usize) * (num_q_heads.max(1) as usize) * (eff_splits as usize);
    let part_o = align256(slots * (head_dim as usize) * 4);
    let part_ml = align256(slots * 8);
    part_o + part_ml
}

pub fn hybrid_attn_accum_bytes(
    max_queries: u32,
    num_q_heads: u32,
    head_dim: u32,
) -> (usize, usize) {
    let align256 = |v: usize| -> usize { (v + 255) & !255 };
    let qh = (max_queries.max(1) as usize) * (num_q_heads.max(1) as usize);
    (align256(qh * (head_dim as usize) * 4), align256(qh * 8))
}

#[derive(Debug, Clone, Copy)]
pub struct HybridKvAppendParams {
    pub k_in: CuDevicePtr,
    pub v_in: CuDevicePtr,
    pub in_dtype: DType,
    pub k_cache: CuDevicePtr,
    pub v_cache: CuDevicePtr,
    pub positions: CuDevicePtr,
    pub num_tokens: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub k_in_stride: u32,
    pub v_in_stride: u32,
    pub k_cell_stride: u64,
    pub v_cell_stride: u64,
    pub start_pos: u32,
    pub kv_base_pos: u32,
    pub ring_cells: u32,
    pub kv_format: HybridKvFormat,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct HybridDecodeAttnParams {
    pub q: CuDevicePtr,
    pub q_dtype: DType,
    pub k_cache: CuDevicePtr,
    pub v_cache: CuDevicePtr,
    pub positions: CuDevicePtr,
    pub acc_o: CuDevicePtr,
    pub acc_ml: CuDevicePtr,
    pub gate: CuDevicePtr,
    pub gate_dtype: DType,
    pub out: CuDevicePtr,
    pub out_dtype: DType,
    pub scratch: CuDevicePtr,
    pub scratch_bytes: usize,
    pub num_queries: u32,
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub q_stride: u32,
    pub gate_stride: u32,
    pub k_cell_stride: u64,
    pub v_cell_stride: u64,
    pub default_pos0: u32,
    pub kv_base_pos: u32,
    pub ring_cells: u32,
    pub window: u32,
    pub key_lo: u32,
    pub key_hi: u32,
    pub scale: f32,
    pub num_splits: u32,
    pub kv_format: HybridKvFormat,
    pub pass_flags: u32,
    pub causal: bool,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct HybridPromptAttnParams {
    pub q: CuDevicePtr,
    pub q_dtype: DType,
    pub k_cache: CuDevicePtr,
    pub v_cache: CuDevicePtr,
    pub positions: CuDevicePtr,
    pub acc_o: CuDevicePtr,
    pub acc_ml: CuDevicePtr,
    pub gate: CuDevicePtr,
    pub gate_dtype: DType,
    pub out: CuDevicePtr,
    pub out_dtype: DType,
    pub num_queries: u32,
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub q_stride: u32,
    pub gate_stride: u32,
    pub k_cell_stride: u64,
    pub v_cell_stride: u64,
    pub pos0: u32,
    pub kv_base_pos: u32,
    pub ring_cells: u32,
    pub window: u32,
    pub key_lo: u32,
    pub key_hi: u32,
    pub scale: f32,
    pub kv_format: HybridKvFormat,
    pub pass_flags: u32,
    pub causal: bool,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct FarKvHostSpan {
    pub k_host: *const u8,
    pub v_host: *const u8,
    pub kv_base_pos: u32,
    pub num_cells: u32,
    pub cell_bytes: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct FarKvDoubleBufferDecodeParams {
    pub base: HybridDecodeAttnParams,
    pub stage_k: [CuDevicePtr; 2],
    pub stage_v: [CuDevicePtr; 2],
    pub stage_cap_bytes: usize,
    pub resident_k: CuDevicePtr,
    pub resident_v: CuDevicePtr,
    pub resident_base_pos: u32,
    pub resident_key_lo: u32,
    pub resident_key_hi: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DFlash2MaskMode {
    BlockBidirectional,
    Causal,
    CustomBitmask,
}

impl DFlash2MaskMode {
    fn code(self) -> u32 {
        match self {
            Self::BlockBidirectional => 0,
            Self::Causal => 1,
            Self::CustomBitmask => 2,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DFlash2EmbedFormat {
    F32,
    Bf16,
    NvFp4Planes,
}

impl DFlash2EmbedFormat {
    fn code(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::Bf16 => 1,
            Self::NvFp4Planes => 2,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct DFlash2DynConv2Params {
    pub x: CuDevicePtr,
    pub x_dtype: DType,
    pub prev_x: CuDevicePtr,
    pub base: CuDevicePtr,
    pub dyn_w: CuDevicePtr,
    pub dyn_dtype: DType,
    pub residual: CuDevicePtr,
    pub residual_dtype: DType,
    pub out: CuDevicePtr,
    pub out_dtype: DType,
    pub total_rows: u32,
    pub block_len: u32,
    pub hidden_size: u32,
    pub conv_group: u32,
    pub ld_x: u32,
    pub ld_dyn: u32,
    pub ld_res: u32,
    pub ld_out: u32,
    pub base_offset: u32,
    pub dyn_col_offset: u32,
    pub add_residual: bool,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct DFlash2WindowGatherParams {
    pub src: CuDevicePtr,
    pub src_dtype: DType,
    pub row_indices: CuDevicePtr,
    pub norm_weight: CuDevicePtr,
    pub dst: CuDevicePtr,
    pub dst_dtype: DType,
    pub num_rows: u32,
    pub hidden_size: u32,
    pub src_row_offset: u32,
    pub src_stride: u32,
    pub dst_col_offset: u32,
    pub dst_stride: u32,
    pub eps: f32,
    pub apply_norm: bool,
    pub accumulate: bool,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct DFlash2PrepareBlockInputsParams {
    pub embed_table: CuDevicePtr,
    pub embed_format: DFlash2EmbedFormat,
    pub embed_scale_ptr: CuDevicePtr,
    pub embed_scale: f32,
    pub mask_embed: CuDevicePtr,
    pub mask_dtype: DType,
    pub anchor_tokens_dev: CuDevicePtr,
    pub pos0_dev: CuDevicePtr,
    pub anchor_norm_weight: CuDevicePtr,
    pub out_x: CuDevicePtr,
    pub out_dtype: DType,
    pub out_positions: CuDevicePtr,
    pub num_segments: u32,
    pub block_len: u32,
    pub hidden_size: u32,
    pub vocab_size: u32,
    pub default_anchor_token: u32,
    pub default_pos0: u32,
    pub eps: f32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct DFlash2GatherDraftRowsParams {
    pub block_hidden: CuDevicePtr,
    pub in_dtype: DType,
    pub norm_weight: CuDevicePtr,
    pub out_draft: CuDevicePtr,
    pub out_dtype: DType,
    pub num_segments: u32,
    pub block_len: u32,
    pub skip_anchor: u32,
    pub hidden_size: u32,
    pub eps: f32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct DFlash2QkPrepParams {
    pub q_in: CuDevicePtr,
    pub q_in_dtype: DType,
    pub k_in: CuDevicePtr,
    pub v_in: CuDevicePtr,
    pub kv_in_dtype: DType,
    pub k_add: CuDevicePtr,
    pub v_add: CuDevicePtr,
    pub kv_add_dtype: DType,
    pub q_norm: CuDevicePtr,
    pub k_norm: CuDevicePtr,
    pub inv_freq: CuDevicePtr,
    pub pos0_dev: CuDevicePtr,
    pub positions: CuDevicePtr,
    pub q_out: CuDevicePtr,
    pub q_out_dtype: DType,
    pub k_cache: CuDevicePtr,
    pub v_cache: CuDevicePtr,
    pub num_segments: u32,
    pub block_len: u32,
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub rotary_dim: u32,
    pub q_in_stride: u32,
    pub k_in_stride: u32,
    pub v_in_stride: u32,
    pub ring_cap: u32,
    pub seg_kv_cell_stride: u64,
    pub default_pos0: u32,
    pub eps: f32,
    pub rope_theta: f32,
    pub mscale: f32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct DFlash2BlockAttnParams {
    pub q: CuDevicePtr,
    pub q_dtype: DType,
    pub k_cache: CuDevicePtr,
    pub v_cache: CuDevicePtr,
    pub pos0_dev: CuDevicePtr,
    pub min_pos_dev: CuDevicePtr,
    pub intra_mask_dev: CuDevicePtr,
    pub gate: CuDevicePtr,
    pub gate_dtype: DType,
    pub out: CuDevicePtr,
    pub out_dtype: DType,
    pub num_segments: u32,
    pub block_len: u32,
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub q_stride: u32,
    pub gate_stride: u32,
    pub ring_cap: u32,
    pub seg_kv_cell_stride: u64,
    pub window: u32,
    pub default_pos0: u32,
    pub default_min_pos: u32,
    pub scale: f32,
    pub mask_mode: DFlash2MaskMode,
    pub mask_per_segment: bool,
    pub shared_block_window: bool,
    pub enable_pdl: bool,
}

pub fn qwen4_stq_moe_decode_scratch_bytes(
    max_tokens: u32,
    top_k: u32,
    hidden_size: u32,
    ff_size: u32,
) -> usize {
    let align256 = |v: usize| -> usize { (v + 255) & !255 };
    let max_slices = (max_tokens.max(1) as usize) * (top_k.max(1) as usize);
    let h = hidden_size as usize;
    let ff = ff_size as usize;
    let nb_h = h / 128;
    let nb_ff = ff / 128;
    let eids = align256(max_slices * 4);
    let cnts = align256(max_slices * 4);
    let tids = align256(max_slices * 8 * 4);
    let ns = align256(4);
    let hi_gu = align256(max_slices * 2 * h * 8 * 2);
    let inv_gu = align256(max_slices * 2 * nb_h * 8 * 4);
    let u_gu = align256(max_slices * 2 * 8 * ff * 4);
    let hi_dn = align256(max_slices * ff * 8 * 2);
    let inv_dn = align256(max_slices * nb_ff * 8 * 4);
    let u_dn = align256(max_slices * 8 * h * 4);
    eids + cnts + tids + ns + hi_gu + inv_gu + u_gu + hi_dn + inv_dn + u_dn
}

pub fn qwen4_stq_moe_prefill_scratch_bytes(
    max_tokens: u32,
    top_k: u32,
    num_experts: u32,
    hidden_size: u32,
    ff_size: u32,
) -> usize {
    let align256 = |v: usize| -> usize { (v + 255) & !255 };
    let total_tasks = (max_tokens.max(1) as usize) * (top_k.max(1) as usize);
    let ne = num_experts.max(1) as usize;
    let max_tiles = total_tasks.div_ceil(64) + ne;
    let h = hidden_size as usize;
    let ff = ff_size as usize;
    let nb_h = h / 128;
    let nb_ff = ff / 128;
    let counts = align256(ne * 4);
    let offsets = align256((ne + 1) * 4);
    let sorted = align256(total_tasks * 4);
    let tile_eids = align256(max_tiles * 4);
    let tile_m0 = align256(max_tiles * 4);
    let tot_tiles = align256(4);
    let hi_gu = align256(2 * total_tasks * h * 2);
    let inv_gu = align256(2 * nb_h * total_tasks * 4);
    let u_gu = align256(2 * total_tasks * ff * 4);
    let hi_dn = align256(total_tasks * ff * 2);
    let inv_dn = align256(nb_ff * total_tasks * 4);
    counts
        + offsets
        + sorted
        + tile_eids
        + tile_m0
        + tot_tiles
        + hi_gu
        + inv_gu
        + u_gu
        + hi_dn
        + inv_dn
}

pub fn qwen4_i8_quant_scratch_bytes(max_m: u32, max_k: u32) -> usize {
    let align256 = |v: usize| -> usize { (v + 255) & !255 };
    let m_pad = (max_m.max(1) as usize).div_ceil(128) * 128;
    let k = (max_k.max(128) as usize).div_ceil(128) * 128;
    align256(m_pad * k) + align256((k / 128) * m_pad * 4)
}

pub fn qwen4_hc_read_scratch_bytes(
    max_tokens: u32,
    hidden_size: u32,
    hc_lr: u32,
    hc_count: u32,
) -> usize {
    let align256 = |v: usize| -> usize { (v + 255) & !255 };
    let m = max_tokens.max(1) as usize;
    let hc_dim = (hc_count as usize) * (hidden_size as usize);
    let xn = align256(m * hc_dim * 4);
    let lo = align256(m * (hc_lr as usize) * 4);
    let gates = align256(m * hc_dim * 4);
    let inj_raw = align256(m * (hc_count as usize) * 4);
    let dec_split = align256(4 * ((hc_lr + hc_count) as usize) * 16 * 4);
    let pf_split = align256(m * hc_dim * 2)
        + lo
        + align256(m * (hc_count as usize) * (hc_count as usize) * 4)
        + align256(8 * m * (hc_lr as usize) * 4);
    (xn + lo + gates + inj_raw + dec_split).max(pf_split)
}

#[derive(Debug, Clone, Copy)]
pub struct Qwen4MoeRouterTop8Params {
    pub x: CuDevicePtr,
    pub x_dtype: DType,
    pub router_w: CuDevicePtr,
    pub shexp_gate_w: CuDevicePtr,
    pub out_ids: CuDevicePtr,
    pub out_weights: CuDevicePtr,
    pub out_shexp_scale: CuDevicePtr,
    pub scratch: CuDevicePtr,
    pub scratch_bytes: usize,
    pub num_tokens: u32,
    pub hidden_size: u32,
    pub num_experts: u32,
    pub top_k: u32,
    pub renorm: bool,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct Qwen4StqMoeDecodeParams {
    pub x: CuDevicePtr,
    pub x_dtype: DType,
    pub experts_base: CuDevicePtr,
    pub expert_ids: CuDevicePtr,
    pub scratch: CuDevicePtr,
    pub scratch_bytes: usize,
    pub parts_out: CuDevicePtr,
    pub num_tokens: u32,
    pub num_experts: u32,
    pub top_k: u32,
    pub hidden_size: u32,
    pub ff_size: u32,
    pub expert_blob_bytes: u64,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct Qwen4StqMoePrefillParams {
    pub x: CuDevicePtr,
    pub x_dtype: DType,
    pub experts_base: CuDevicePtr,
    pub expert_ids: CuDevicePtr,
    pub scratch: CuDevicePtr,
    pub scratch_bytes: usize,
    pub parts_out: CuDevicePtr,
    pub num_tokens: u32,
    pub num_experts: u32,
    pub top_k: u32,
    pub hidden_size: u32,
    pub ff_size: u32,
    pub expert_blob_bytes: u64,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct Qwen4MoeCombineAblParams {
    pub parts: CuDevicePtr,
    pub router_weights: CuDevicePtr,
    pub shared_raw: CuDevicePtr,
    pub shexp_scale: CuDevicePtr,
    pub abl_slot: CuDevicePtr,
    pub abl_layer: u32,
    pub abl_site: u32,
    pub abl_scale_override: f32,
    pub inject_scale: CuDevicePtr,
    pub r_streams: CuDevicePtr,
    pub block_out: CuDevicePtr,
    pub num_tokens: u32,
    pub hidden_size: u32,
    pub top_k: u32,
    pub hc_count: u32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct Qwen4QuantizeActI8Params {
    pub x: CuDevicePtr,
    pub x_dtype: DType,
    pub out_q: CuDevicePtr,
    pub out_scale: CuDevicePtr,
    pub m_rows: u32,
    pub m_padded: u32,
    pub k_cols: u32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct Qwen4SwigluQuantizeI8Params {
    pub gate_up: CuDevicePtr,
    pub in_dtype: DType,
    pub up_offset: u32,
    pub in_stride: u32,
    pub out_q: CuDevicePtr,
    pub out_scale: CuDevicePtr,
    pub m_rows: u32,
    pub m_padded: u32,
    pub k_cols: u32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct Qwen4I8DecodeGemvParams {
    pub x: CuDevicePtr,
    pub x_dtype: DType,
    pub qx: CuDevicePtr,
    pub a_scale: CuDevicePtr,
    pub a_scale_stride: u32,
    pub w_codes: CuDevicePtr,
    pub w_scale: CuDevicePtr,
    pub y: CuDevicePtr,
    pub y_dtype: DType,
    pub scratch: CuDevicePtr,
    pub scratch_bytes: usize,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct Qwen4I8PrefillGemmParams {
    pub x: CuDevicePtr,
    pub x_dtype: DType,
    pub qx: CuDevicePtr,
    pub a_scale: CuDevicePtr,
    pub a_scale_stride: u32,
    pub w_codes: CuDevicePtr,
    pub w_scale: CuDevicePtr,
    pub y: CuDevicePtr,
    pub y_dtype: DType,
    pub scratch: CuDevicePtr,
    pub scratch_bytes: usize,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub force_fallback: bool,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct Qwen4EmbedQ80Params {
    pub table_q8_0: CuDevicePtr,
    pub token_ids: CuDevicePtr,
    pub out_emb: CuDevicePtr,
    pub out_r_streams: CuDevicePtr,
    pub token_offset: u32,
    pub num_tokens: u32,
    pub hidden_size: u32,
    pub vocab_size: u32,
    pub hc_count: u32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct Qwen4Q80GemvParams {
    pub x: CuDevicePtr,
    pub x_dtype: DType,
    pub w_q8_0: CuDevicePtr,
    pub y: CuDevicePtr,
    pub y_dtype: DType,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct Qwen4Bf16GemvParams {
    pub x: CuDevicePtr,
    pub x_dtype: DType,
    pub w_bf16: CuDevicePtr,
    pub y: CuDevicePtr,
    pub y_dtype: DType,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct Qwen4HcReadParams {
    pub r_streams: CuDevicePtr,
    pub w_norm: CuDevicePtr,
    pub down_codes: CuDevicePtr,
    pub down_scales: CuDevicePtr,
    pub up_codes: CuDevicePtr,
    pub up_scales: CuDevicePtr,
    pub inject_bf16: CuDevicePtr,
    pub mixed_out: CuDevicePtr,
    pub inject_scale_out: CuDevicePtr,
    pub scratch: CuDevicePtr,
    pub scratch_bytes: usize,
    pub num_tokens: u32,
    pub hidden_size: u32,
    pub hc_lr: u32,
    pub hc_count: u32,
    pub eps: f32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct Qwen4HcWriteAblParams {
    pub block_in: CuDevicePtr,
    pub in_dtype: DType,
    pub abl_slot: CuDevicePtr,
    pub abl_layer: u32,
    pub abl_site: u32,
    pub abl_scale_override: f32,
    pub inject_scale: CuDevicePtr,
    pub r_streams: CuDevicePtr,
    pub num_tokens: u32,
    pub hidden_size: u32,
    pub hc_count: u32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct Qwen4PleNgramGatherParams {
    pub ple_table: CuDevicePtr,
    pub token_ids: CuDevicePtr,
    pub prev_tokens: CuDevicePtr,
    pub multipliers: CuDevicePtr,
    pub head_vocab_sizes: CuDevicePtr,
    pub head_offsets: CuDevicePtr,
    pub out_ple_emb: CuDevicePtr,
    pub token_offset: u32,
    pub num_tokens: u32,
    pub ple_head_dim: u32,
    pub ple_num_heads: u32,
    pub ple_eos_id: i32,
    pub advance_prev: bool,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct Qwen4PleGateConvParams {
    pub ple_key_proj: CuDevicePtr,
    pub ple_val_proj: CuDevicePtr,
    pub norm_key_w: CuDevicePtr,
    pub norm_query_w: CuDevicePtr,
    pub norm_conv_w: CuDevicePtr,
    pub conv1d_f16: CuDevicePtr,
    pub ple_hist: CuDevicePtr,
    pub r_streams: CuDevicePtr,
    pub norm_seq_scratch: CuDevicePtr,
    pub num_tokens: u32,
    pub hidden_size: u32,
    pub hc_count: u32,
    pub eps: f32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct Qwen4GdnConvPrepParams {
    pub qkv_in: CuDevicePtr,
    pub qkv_stride: u32,
    pub conv_w: CuDevicePtr,
    pub conv_hist: CuDevicePtr,
    pub conv_out: CuDevicePtr,
    pub num_tokens: u32,
    pub conv_channels: u32,
    pub qk_heads_total: u32,
    pub eps: f32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct Qwen4GdnAlphaBetaParams {
    pub x: CuDevicePtr,
    pub x_dtype: DType,
    pub w_alpha: CuDevicePtr,
    pub w_beta: CuDevicePtr,
    pub dt_bias: CuDevicePtr,
    pub ssm_a: CuDevicePtr,
    pub gate_out: CuDevicePtr,
    pub beta_out: CuDevicePtr,
    pub num_tokens: u32,
    pub hidden_size: u32,
    pub num_v_heads: u32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct Qwen4GdnScanParams {
    pub conv_qkv: CuDevicePtr,
    pub z_in: CuDevicePtr,
    pub z_offset: u32,
    pub z_stride: u32,
    pub gate_in: CuDevicePtr,
    pub beta_in: CuDevicePtr,
    pub ssm_norm_w: CuDevicePtr,
    pub s_state: CuDevicePtr,
    pub y_out: CuDevicePtr,
    pub num_tokens: u32,
    pub num_k_heads: u32,
    pub num_v_heads: u32,
    pub eps: f32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct Qwen4QsaPrepKvAppendParams {
    pub qkv_in: CuDevicePtr,
    pub q_offset: u32,
    pub k_offset: u32,
    pub v_offset: u32,
    pub row_stride: u32,
    pub q_norm_w: CuDevicePtr,
    pub k_norm_w: CuDevicePtr,
    pub positions_dev: CuDevicePtr,
    pub mrope_pos3_dev: CuDevicePtr,
    pub q_rot_bf16: CuDevicePtr,
    pub q_gate_bf16: CuDevicePtr,
    pub k_cache: CuDevicePtr,
    pub v_cache: CuDevicePtr,
    pub num_tokens: u32,
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub start_pos: u32,
    pub kv_cell_stride: u64,
    pub eps: f32,
    pub rope_theta: f32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct Qwen4QsaIndexerPrepParams {
    pub qkv_in: CuDevicePtr,
    pub idx_q_offset: u32,
    pub idx_k_offset: u32,
    pub row_stride: u32,
    pub idx_q_norm_w: CuDevicePtr,
    pub idx_k_norm_w: CuDevicePtr,
    pub positions_dev: CuDevicePtr,
    pub mrope_pos3_dev: CuDevicePtr,
    pub idx_tail_raw: CuDevicePtr,
    pub idx_pooled_k: CuDevicePtr,
    pub idx_q_rot_out: CuDevicePtr,
    pub num_tokens: u32,
    pub idx_heads: u32,
    pub start_pos: u32,
    pub eps: f32,
    pub rope_theta: f32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct Qwen4QsaIndexerSelectParams {
    pub idx_q_rot: CuDevicePtr,
    pub idx_pooled_k: CuDevicePtr,
    pub positions_dev: CuDevicePtr,
    pub block_scores_scratch: CuDevicePtr,
    pub sel_cells_out: CuDevicePtr,
    pub sel_counts_out: CuDevicePtr,
    pub num_queries: u32,
    pub idx_heads: u32,
    pub start_pos: u32,
    pub max_blocks_stride: u32,
    pub top_k_cells: u32,
    pub sel_stride: u32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct Qwen4QsaIndexedAttnParams {
    pub q_bf16: CuDevicePtr,
    pub gate_bf16: CuDevicePtr,
    pub k_cache: CuDevicePtr,
    pub v_cache: CuDevicePtr,
    pub sel_cells: CuDevicePtr,
    pub sel_counts: CuDevicePtr,
    pub out: CuDevicePtr,
    pub out_dtype: DType,
    pub num_queries: u32,
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub kv_cell_stride: u64,
    pub sel_stride: u32,
    pub scale: f32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct Qwen4LogprobTopkParams {
    pub logits: CuDevicePtr,
    pub lp_rows_out: CuDevicePtr,
    pub scratch: CuDevicePtr,
    pub scratch_bytes: usize,
    pub num_rows: u32,
    pub vocab_size: u32,
    pub top_k: u32,
    pub lp_stride: u32,
    pub enable_pdl: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct Qwen4DFlash2CandidatePathParams {
    pub lp_rows: CuDevicePtr,
    pub lp_stride: u32,
    pub top_k: u32,
    pub h_proj: CuDevicePtr,
    pub pred_codebook: CuDevicePtr,
    pub succ_codebook: CuDevicePtr,
    pub rank: u32,
    pub anchor_dev: CuDevicePtr,
    pub default_anchor: u32,
    pub num_draft: u32,
    pub out_ids: CuDevicePtr,
    pub out_conf: CuDevicePtr,
    pub enable_pdl: bool,
}

pub struct KernelLibrary {
    rt: Arc<CudaRuntime>,
    general_module: CuModule,
    mma_module: Option<CuModule>,
    mistral5_general_module: CuModule,
    mistral5_mma_module: Option<CuModule>,
    sm120_prefill_module: Option<CuModule>,
    sm120_nvfp4_module: Option<CuModule>,
    sm120_farkv_module: Option<CuModule>,
    sm120_dflash2_module: Option<CuModule>,
    sm120_qwen4_module: Option<CuModule>,
    pub general_cache_hit: bool,
    pub mma_cache_hit: bool,
    pub general_is_cubin: bool,
    pub mma_is_cubin: bool,
    pub mistral5_general_cache_hit: bool,
    pub mistral5_mma_cache_hit: bool,
    pub sm120_prefill_cache_hit: bool,
    pub sm120_nvfp4_cache_hit: bool,
    pub sm120_farkv_cache_hit: bool,
    pub sm120_dflash2_cache_hit: bool,
    pub sm120_qwen4_cache_hit: bool,
    rmsnorm_f32: CuFunction,
    rmsnorm_bf16: CuFunction,
    rope_inplace_f32: CuFunction,
    rope_inplace_bf16: CuFunction,
    swiglu_f32: CuFunction,
    swiglu_bf16: CuFunction,
    decode_gemv_bf16_f32: CuFunction,
    decode_gemv_bf16_bf16: CuFunction,
    decode_gemv_q8_0_f32: CuFunction,
    decode_gemv_fp8_qmma_f32: Option<CuFunction>,
    decode_gemv_mxfp4_mma_f32: Option<CuFunction>,
    decode_gemv_mxfp4_quant_mma_f32: Option<CuFunction>,
    kv_cache_append_f32_to_bf16: CuFunction,
    kv_cache_append_bf16_to_bf16: CuFunction,
    kv_cache_append_f32_to_fp8: CuFunction,
    kv_cache_append_bf16_to_fp8: CuFunction,
    paged_gqa_attention_f32_bf16: CuFunction,
    paged_gqa_attention_bf16_bf16: CuFunction,
    paged_gqa_attention_f32_fp8: CuFunction,
    paged_gqa_attention_bf16_fp8: CuFunction,
    embed_lookup_f32: CuFunction,
    embed_lookup_bf16: CuFunction,
    embed_lookup_bf16_to_f32: CuFunction,
    softmax_f32: CuFunction,
    softmax_bf16: CuFunction,
    argmax_f32: CuFunction,
    argmax_bf16: CuFunction,
    add_bias_f32: CuFunction,
    add_bias_bf16: CuFunction,
    stamp_globaltimer_u64: CuFunction,
    wide_residual_step_fn: CuFunction,
    wide_residual_step_abl4_fn: CuFunction,
    wide_residual_step_prefill_fused_fn: CuFunction,
    wide_residual_step_abl4_prefill_fused_fn: CuFunction,
    dequant_mxfp8_tile_to_bf16_fn: CuFunction,
    dequant_mxfp8_pair_tile_to_bf16_fn: CuFunction,
    f32_to_bf16_vec_fn: CuFunction,
    copy_tile_strided_f32_fn: CuFunction,
    copy_tile_strided_bf16_fn: CuFunction,
    mxfp8_decode_gemv_general_fn: CuFunction,
    mxfp4_moe_grouped_gemv_general_fn: CuFunction,
    mxfp4_moe_prefill_grouped_gemm_general_fn: CuFunction,
    mxfp4_moe_prefill_tc16_general_fn: CuFunction,
    mx_sample_logits_top64_f32_fn: CuFunction,
    gdp_conv_prep_fn: CuFunction,
    gdp_conv_prep_prompt_fn: CuFunction,
    gdp_conv_state_update_fn: CuFunction,
    gdp_scan_fn: CuFunction,
    gdp_gram_fn: CuFunction,
    gdp_scan_prompt_fn: CuFunction,
    gdp_gate_norm_fn: CuFunction,
    layernorm_f32_fn: CuFunction,
    sdsa_kv_store_fn: CuFunction,
    sdsa_idx_prepare_fn: CuFunction,
    sdsa_idx_scores_fn: CuFunction,
    sdsa_idx_topk_fn: CuFunction,
    sdsa_idx_topk_chunk_reg8k_fn: CuFunction,
    sdsa_idx_topk_chunk_fn: CuFunction,
    sdsa_idx_topk_group_fn: CuFunction,
    sdsa_idx_topk_merge_fn: CuFunction,
    sdsa_attend_fn: CuFunction,
    sdsa_attend_grouped4_fn: CuFunction,
    sdsa_attend_grouped4_splitk_fn: CuFunction,
    sdsa_attend_splitk_reduce_fn: CuFunction,
    moe_router_sigmoid_top10_fn: CuFunction,
    moe_router_sigmoid_top10_w32_fn: CuFunction,
    moe_ring_fn: CuFunction,
    moe_merge_fn: CuFunction,
    moe_group_hot_small_fn: CuFunction,
    relu2_q8_1_fn: CuFunction,
    latent_combine_fn: CuFunction,
    abl4_full_rxr_rows_fn: CuFunction,
    lora_apply_gemv_fn: CuFunction,
    embed_gather_dev_bf16_fn: CuFunction,
    embed_gather_dev_bf16_to_f32_fn: CuFunction,
    embed_gather_dev_f32_fn: CuFunction,
    l2_discard_fn: CuFunction,
    mxfp8_quantize_x_q8_1_fn: CuFunction,
    mxfp8_pair_layout_pack_fn: CuFunction,
    mxfp8_pair_decode_gemv_f32_fn: CuFunction,
    moe_router_early_3072_bf16_g2_fn: CuFunction,
    moe_router_early_general_bf16_fn: CuFunction,
    moe_router_latent_top10_3072_fn: CuFunction,
    moe_router_latent_top10_general_fn: CuFunction,
    moe_plan_q8_1_fn: CuFunction,
    mxfp4_moe_up_q8_1_pair24_fn: CuFunction,
    gdp_commit_2d_fn: CuFunction,
    mxfp8_quantize_x_2term_fn: Option<CuFunction>,
    mxfp8_quantize_x_2term_relu2_fn: Option<CuFunction>,
    gdp_gate_norm_q2term_fn: Option<CuFunction>,
    wide_residual_step_abl4_q2term_fn: Option<CuFunction>,
    mxfp8_unpack_w_sfatom_fn: Option<CuFunction>,
    mxfp8_quantize_x_2term_sfatom_fn: Option<CuFunction>,
    mxfp8_decode_gemv_fn: Option<CuFunction>,
    mxfp8_decode_gemv_prequant_fn: Option<CuFunction>,
    mxfp8_decode_gemv_prequant_cpasync_r16_fn: Option<CuFunction>,
    mxfp8_decode_gemv_prequant_cpasync_r16_occ5_fn: Option<CuFunction>,
    mxfp8_decode_gemv_prequant_cpasync_r8_fn: Option<CuFunction>,
    mxfp8_subset_lm_head_block_argmax_fn: Option<CuFunction>,
    mxfp8_subset_argmax_reduce_fn: Option<CuFunction>,
    mxfp8_prefill_gemm_qmma_64x32_fn: Option<CuFunction>,
    mxfp8_prefill_gemm_qmma_128x64_fn: Option<CuFunction>,
    mxfp8_prefill_gemm_qmma_128x128_fn: Option<CuFunction>,
    mxfp4_quantize_x_3term_fn: Option<CuFunction>,
    mxfp4_moe_grouped_gemv_fn: Option<CuFunction>,
    mxfp4_moe_grouped_gemv_prequant_fn: Option<CuFunction>,
    mxfp4_moe_small_grouped_gemv_prequant_fn: Option<CuFunction>,
    mxfp4_moe_small_grouped_gemv_warp_prequant_fn: Option<CuFunction>,
    mxfp4_moe_prefill_grouped_gemm_fn: Option<CuFunction>,
    mxfp4_moe_prefill_grouped_gemm_prequant_fn: Option<CuFunction>,
    mxfp4_moe_prefill_gemm_pq_128x64_fn: Option<CuFunction>,
    mxfp4_moe_prefill_gemm_pq_64x64_fn: Option<CuFunction>,
    mxfp4_moe_prefill_gemm_pq_64x32_fn: Option<CuFunction>,
    sdsa_idx_scores_qmma_fn: Option<CuFunction>,
    sdsa_idx_scores_decode_qmma_fn: Option<CuFunction>,
    sdsa_idx_key_panels_slice_fn: Option<CuFunction>,
    sdsa_idx_query_panels_fn: Option<CuFunction>,
    sdsa_idx_panel_scores_fn: Option<CuFunction>,
    sdsa_idx_topk_running_sampled_fn: Option<CuFunction>,
    sdsa_attend_flash16_fn: Option<CuFunction>,
    gdp_gram_tf32_fn: Option<CuFunction>,
    gdp_scan_prompt_tf32_fn: Option<CuFunction>,
    mxfp8_decode_gemv_q8_1_w8_r16_fn: Option<CuFunction>,
    mxfp8_decode_gemv_q8_1_w16_r16_fn: Option<CuFunction>,
    mxfp8_decode_gemv_q8_1_w16_r8_fn: Option<CuFunction>,
    mxfp8_decode_gemv_q8_1_w32_r16_fn: Option<CuFunction>,
    mxfp8_decode_gemv_q8_1_w32_r8_fn: Option<CuFunction>,
    mxfp8_decode_gemv_f16tc_w8_r16_fn: Option<CuFunction>,
    mxfp8_decode_gemv_f16tc_w16_r16_fn: Option<CuFunction>,
    mxfp8_decode_gemv_f16tc_w16_r8_fn: Option<CuFunction>,
    mxfp8_decode_gemv_f16tc_w32_r16_fn: Option<CuFunction>,
    mxfp8_decode_gemv_f16tc_w32_r8_fn: Option<CuFunction>,
    mxfp8_decode_gemv_q8_1_paired_w8_r16_fn: Option<CuFunction>,
    mxfp8_decode_gemv_q8_1_paired_w16_r16_fn: Option<CuFunction>,
    mxfp8_decode_gemv_q8_1_paired_w32_r16_fn: Option<CuFunction>,
    mxfp8_decode_gemv_q8_1_relu2_q8_1_w8_fn: Option<CuFunction>,
    mxfp8_decode_gemv_q8_1_relu2_q8_1_w16_fn: Option<CuFunction>,
    mxfp8_pair_down_q8_1_fn: Option<CuFunction>,
    mxfp8_quantize_planes_f32_fn: Option<CuFunction>,
    mxfp8_quantize_planes_bf16_fn: Option<CuFunction>,
    gdp_gate_norm_planes_fn: Option<CuFunction>,
    mx8_dense_tma_fn: Option<CuFunction>,
    mx8_dense_tma_paired_fn: Option<CuFunction>,
    mx8_dense_tma_relu2_fn: Option<CuFunction>,
    mx8_dense_cpasync_fn: Option<CuFunction>,
    mx8_dense_cpasync_paired_fn: Option<CuFunction>,
    mx8_dense_cpasync_relu2_fn: Option<CuFunction>,
    mxfp4_w4a8_plan_blocks_fn: Option<CuFunction>,
    mxfp4_w4a8_moe_64_rm_gather_fn: Option<CuFunction>,
    mxfp4_w4a8_moe_64_rm_contig_fn: Option<CuFunction>,
    mxfp4_w4a8_moe_64_cm_gather_fn: Option<CuFunction>,
    mxfp4_w4a8_moe_64_cm_contig_fn: Option<CuFunction>,
    mxfp4_w4a8_moe_96_rm_gather_fn: Option<CuFunction>,
    mxfp4_w4a8_moe_96_rm_contig_fn: Option<CuFunction>,
    mxfp4_w4a8_moe_96_cm_gather_fn: Option<CuFunction>,
    mxfp4_w4a8_moe_96_cm_contig_fn: Option<CuFunction>,
    verify_e2m1x4_to_e4m3x4_fn: Option<CuFunction>,
    mx_head_proxy_pack_fn: Option<CuFunction>,
    mx_head_proxy_pack_subset_fn: Option<CuFunction>,
    mx_quantize_x_q8_1_and_reset_fn: Option<CuFunction>,
    mx_screen_p0_m1_w6_fn: Option<CuFunction>,
    mx_screen_p0_m1_w8_fn: Option<CuFunction>,
    mx_screen_p0_score_w6_fn: Option<CuFunction>,
    mx_screen_p0_score_w8_fn: Option<CuFunction>,
    mx_screen_exact_block_fn: Option<CuFunction>,
    mx_screen_final_reduce_fn: Option<CuFunction>,
    mx_vhead_score_2bit_w6_fn: Option<CuFunction>,
    mx_vhead_score_2bit_w8_fn: Option<CuFunction>,
    mx_vhead_rescore_exact_fn: Option<CuFunction>,
    mx_vhead_exact_fallback_fn: Option<CuFunction>,
    mx_vhead_argmax_cols_fn: Option<CuFunction>,
    nvfp4_blocks_to_planes_fn: Option<CuFunction>,
    nvfp4_quantize_act_decode_fn: Option<CuFunction>,
    nvfp4_decode_gemv_m1_fused_fn: Option<CuFunction>,
    nvfp4_decode_gemv_m1_splitk_fn: Option<CuFunction>,
    nvfp4_decode_m1_splitk_reduce_fn: Option<CuFunction>,
    nvfp4_decode_gemv_kernel_fn: Option<CuFunction>,
    nvfp4_swiglu_finish_fn: Option<CuFunction>,
    nvfp4_abl4_residual_epilogue_fn: Option<CuFunction>,
    nvfp4_quantize_act_prefill_fn: Option<CuFunction>,
    nvfp4_prefill_tma_2term_fn: Option<CuFunction>,
    nvfp4_prefill_tma_1term_fn: Option<CuFunction>,
    nvfp4_prefill_fallback_gemm_fn: Option<CuFunction>,
    hybrid_kv_append_fn: Option<CuFunction>,
    hybrid_decode_nvfp4_2kv128_chunks_fn: Option<CuFunction>,
    hybrid_decode_general_chunks_128_fn: Option<CuFunction>,
    hybrid_decode_general_chunks_256_fn: Option<CuFunction>,
    hybrid_decode_attn_merge_fn: Option<CuFunction>,
    hybrid_prompt_attn_128_fn: Option<CuFunction>,
    hybrid_prompt_attn_256_fn: Option<CuFunction>,
    dflash2_dyn_conv2_fn: Option<CuFunction>,
    dflash2_window_gather_fn: Option<CuFunction>,
    dflash2_prepare_block_inputs_fn: Option<CuFunction>,
    dflash2_gather_draft_rows_fn: Option<CuFunction>,
    dflash2_qk_prep_fn: Option<CuFunction>,
    dflash2_block_attn_128_fn: Option<CuFunction>,
    dflash2_block_attn_256_fn: Option<CuFunction>,
    qwen4_moe_router_top8_fn: Option<CuFunction>,
    qwen4_moe_router_softmax_top8_fn: Option<CuFunction>,
    qwen4_moe_group_decode_fn: Option<CuFunction>,
    qwen4_stq_moe_prep_gu_fn: Option<CuFunction>,
    qwen4_stq_moe_gu_t8_fn: Option<CuFunction>,
    qwen4_stq_moe_swiglu_prep_down_fn: Option<CuFunction>,
    qwen4_stq_moe_down_t8_fn: Option<CuFunction>,
    qwen4_stq_moe_down_out_fn: Option<CuFunction>,
    qwen4_moe_combine_abl_grwrite_fn: Option<CuFunction>,
    qwen4_moe_build_prefill_plan_fn: Option<CuFunction>,
    qwen4_stq_prefill_prep_gu_fn: Option<CuFunction>,
    qwen4_stq_prefill_swiglu_prep_down_fn: Option<CuFunction>,
    qwen4_stq_prefill_grouped_gemm_bm256_fn: Option<CuFunction>,
    qwen4_stq_prefill_grouped_gemm_bm128_fn: Option<CuFunction>,
    qwen4_stq_prefill_grouped_gemm_bm64_fn: Option<CuFunction>,
    qwen4_quantize_act_i8_k128_fn: Option<CuFunction>,
    qwen4_swiglu_quantize_i8_k128_fn: Option<CuFunction>,
    qwen4_i8_decode_gemv_m1_r1_fn: Option<CuFunction>,
    qwen4_i8_decode_gemv_m1_r4_fn: Option<CuFunction>,
    qwen4_i8_decode_gemv_m8_r4_fn: Option<CuFunction>,
    qwen4_i8_decode_gemv_multi_fn: Option<CuFunction>,
    qwen4_i8_decode_mma_m16_bn32_fn: Option<CuFunction>,
    qwen4_i8_prefill_tma_gemm_fn: Option<CuFunction>,
    qwen4_i8_fallback_gemm_fn: Option<CuFunction>,
    qwen4_embed_q8_0_fn: Option<CuFunction>,
    qwen4_q8_0_gemv_fn: Option<CuFunction>,
    qwen4_bf16_gemv_fn: Option<CuFunction>,
    qwen4_bf16_gemm_prefill_fn: Option<CuFunction>,
    qwen4_hc_rms_norm_fn: Option<CuFunction>,
    qwen4_hc_down_inject_decode_fn: Option<CuFunction>,
    qwen4_hc_down_inject_splitk_part_fn: Option<CuFunction>,
    qwen4_hc_down_inject_splitk_reduce_fn: Option<CuFunction>,
    qwen4_hc_up_mix_decode_fn: Option<CuFunction>,
    qwen4_hc_fp8_gemm_prefill_fn: Option<CuFunction>,
    qwen4_hc_fp8_down_gemm_bn16_fn: Option<CuFunction>,
    qwen4_hc_fp8_down_splitk_part_fn: Option<CuFunction>,
    qwen4_hc_fp8_down_splitk_reduce_fn: Option<CuFunction>,
    qwen4_hc_fp8_up_fused_prefill_fn: Option<CuFunction>,
    qwen4_hc_inject_scale_prefill_fn: Option<CuFunction>,
    qwen4_hc_write_abl_fn: Option<CuFunction>,
    qwen4_ple_ngram_gather_iq4nl_fn: Option<CuFunction>,
    qwen4_ple_gate_conv_add_fn: Option<CuFunction>,
    qwen4_gdn_conv_l2_prep_fn: Option<CuFunction>,
    qwen4_gdn_conv_l2_parallel_fn: Option<CuFunction>,
    qwen4_gdn_conv_save_hist_fn: Option<CuFunction>,
    qwen4_gdn_alpha_beta_fn: Option<CuFunction>,
    qwen4_gdn_alpha_beta_prefill_fn: Option<CuFunction>,
    qwen4_gdn_scan_prefill_fn: Option<CuFunction>,
    qwen4_gdn_scan_col8_fn: Option<CuFunction>,
    qwen4_gdn_rms_gate_fn: Option<CuFunction>,
    qwen4_qsa_prep_kv_append_fn: Option<CuFunction>,
    qwen4_qsa_indexer_prep_and_pool4_fn: Option<CuFunction>,
    qwen4_qsa_indexer_block_scores_fn: Option<CuFunction>,
    qwen4_qsa_indexer_block_scores_q16_fn: Option<CuFunction>,
    qwen4_qsa_select_top_blocks_fn: Option<CuFunction>,
    qwen4_qsa_indexed_int8_attn_256_fn: Option<CuFunction>,
    qwen4_logprob_topk16_fn: Option<CuFunction>,
    qwen4_logprob_topk16_part_fn: Option<CuFunction>,
    qwen4_logprob_topk16_reduce_fn: Option<CuFunction>,
    qwen4_dflash2_candidate_path_fn: Option<CuFunction>,
}

unsafe impl Send for KernelLibrary {}
unsafe impl Sync for KernelLibrary {}

fn load_module_fn(rt: &CudaRuntime, module: CuModule, name: &str) -> Result<CuFunction, CudaError> {
    let cname = CString::new(name).unwrap();
    let mut func: CuFunction = std::ptr::null_mut();
    unsafe {
        cu_ok((rt.api.cu_module_get_function)(
            &mut func,
            module,
            cname.as_ptr(),
        ))?;
    }
    Ok(func)
}

impl KernelLibrary {
    pub fn runtime(&self) -> &Arc<CudaRuntime> {
        &self.rt
    }

    pub fn load(rt: impl CudaRuntimeRef, cache_dir: Option<&Path>) -> Result<Self, CudaError> {
        Self::load_inner(rt, cache_dir, None)
    }

    pub fn load_with_sm89_prefill_ptx(
        rt: impl CudaRuntimeRef,
        cache_dir: Option<&Path>,
    ) -> Result<Self, CudaError> {
        Self::load_inner(rt, cache_dir, Some("compute_89"))
    }

    pub fn load_with_sm86_prefill_ptx(
        rt: impl CudaRuntimeRef,
        cache_dir: Option<&Path>,
    ) -> Result<Self, CudaError> {
        Self::load_inner(rt, cache_dir, Some("compute_86"))
    }

    fn load_inner(
        rt: impl CudaRuntimeRef,
        cache_dir: Option<&Path>,
        force_prefill_ptx_arch: Option<&'static str>,
    ) -> Result<Self, CudaError> {
        let rt_arc = rt.into_runtime_arc();
        let rt: &CudaRuntime = &rt_arc;
        rt.bind_current_thread()?;
        let nvrtc = NvrtcApi::load()?;
        let default_cache = if cache_dir.is_none() {
            crate::default_nvrtc_cache_dir()
        } else {
            None
        };
        let eff_cache = cache_dir.or(default_cache.as_deref());
        let arch_family = rt.info.arch_family();
        let arch_acc = rt.info.arch_accelerated();
        let is_sm120 = rt.caps().mxfp_block_tc;
        let has_fp8_prefill = is_sm120 || rt.caps().tc_sm80;
        let pf_arch: &str = force_prefill_ptx_arch.unwrap_or(&arch_acc);
        let pf_has_sm120_only = is_sm120 && force_prefill_ptx_arch.is_none();
        let drv_ver = rt.info.driver_version;

        let (
            general_prog,
            mma_prog,
            m5_gen_prog,
            m5_mma_prog,
            sm120_pf_prog,
            sm120_nvfp4_prog,
            sm120_farkv_prog,
            sm120_dflash2_prog,
            sm120_qwen4_prog,
        ) = std::thread::scope(|s| {
            let h_gen = s.spawn(|| {
                nvrtc.compile_cached_with_driver(
                    SM120_GENERAL_KERNELS_SRC,
                    &arch_family,
                    drv_ver,
                    eff_cache,
                )
            });
            let h_mma = s.spawn(|| {
                if is_sm120 {
                    nvrtc
                        .compile_cached_with_driver(
                            SM120_MMA_KERNELS_SRC,
                            &arch_acc,
                            drv_ver,
                            eff_cache,
                        )
                        .map(Some)
                } else {
                    Ok(None)
                }
            });
            let h_m5_gen = s.spawn(|| {
                nvrtc.compile_cached_with_driver(
                    MISTRAL5_GENERAL_KERNELS_SRC,
                    &arch_family,
                    drv_ver,
                    eff_cache,
                )
            });
            let h_m5_mma = s.spawn(|| {
                if is_sm120 {
                    nvrtc
                        .compile_cached_with_driver(
                            MISTRAL5_MMA_KERNELS_SRC,
                            &arch_acc,
                            drv_ver,
                            eff_cache,
                        )
                        .map(Some)
                } else {
                    Ok(None)
                }
            });
            let h_sm120_pf = s.spawn(|| {
                if has_fp8_prefill {
                    nvrtc
                        .compile_cached_with_driver(
                            SM120_PREFILL_KERNELS_SRC,
                            pf_arch,
                            drv_ver,
                            eff_cache,
                        )
                        .map(Some)
                } else {
                    Ok(None)
                }
            });
            let h_sm120_nvfp4 = s.spawn(|| {
                if is_sm120 {
                    nvrtc
                        .compile_cached_with_driver(
                            SM120_NVFP4_KERNELS_SRC,
                            &arch_acc,
                            drv_ver,
                            eff_cache,
                        )
                        .map(Some)
                } else {
                    Ok(None)
                }
            });
            let h_sm120_farkv = s.spawn(|| {
                if is_sm120 {
                    nvrtc
                        .compile_cached_with_driver(
                            SM120_FARKV_KERNELS_SRC,
                            &arch_acc,
                            drv_ver,
                            eff_cache,
                        )
                        .map(Some)
                } else {
                    Ok(None)
                }
            });
            let h_sm120_dflash2 = s.spawn(|| {
                if is_sm120 {
                    nvrtc
                        .compile_cached_with_driver(
                            SM120_DFLASH2_KERNELS_SRC,
                            &arch_acc,
                            drv_ver,
                            eff_cache,
                        )
                        .map(Some)
                } else {
                    Ok(None)
                }
            });
            let h_sm120_qwen4 = s.spawn(|| {
                if is_sm120 {
                    nvrtc
                        .compile_cached_with_driver(
                            SM120_QWEN4_STQ_KERNELS_SRC,
                            &arch_acc,
                            drv_ver,
                            eff_cache,
                        )
                        .map(Some)
                } else {
                    Ok(None)
                }
            });
            (
                h_gen.join().unwrap(),
                h_mma.join().unwrap(),
                h_m5_gen.join().unwrap(),
                h_m5_mma.join().unwrap(),
                h_sm120_pf.join().unwrap(),
                h_sm120_nvfp4.join().unwrap(),
                h_sm120_farkv.join().unwrap(),
                h_sm120_dflash2.join().unwrap(),
                h_sm120_qwen4.join().unwrap(),
            )
        });
        let general_prog = general_prog?;
        let mma_prog = mma_prog?;
        let m5_gen_prog = m5_gen_prog?;
        let m5_mma_prog = m5_mma_prog?;
        let sm120_pf_prog = sm120_pf_prog?;
        let sm120_nvfp4_prog = sm120_nvfp4_prog?;
        let sm120_farkv_prog = sm120_farkv_prog?;
        let sm120_dflash2_prog = sm120_dflash2_prog?;
        let sm120_qwen4_prog = sm120_qwen4_prog?;

        struct LoadedModulesCleanup<'b> {
            rt: &'b CudaRuntime,
            modules: Vec<CuModule>,
            armed: bool,
        }
        impl Drop for LoadedModulesCleanup<'_> {
            fn drop(&mut self) {
                if self.armed {
                    let _ = self.rt.bind_current_thread();
                    for &m in self.modules.iter().rev() {
                        if !m.is_null() {
                            unsafe {
                                let _ = (self.rt.api.cu_module_unload)(m);
                            }
                        }
                    }
                }
            }
        }

        let mut cleanup = LoadedModulesCleanup {
            rt,
            modules: Vec::with_capacity(9),
            armed: true,
        };

        let (general_module, general_prog) = nvrtc.load_module_with_cache_fallback(
            rt,
            general_prog,
            SM120_GENERAL_KERNELS_SRC,
            &arch_family,
            eff_cache,
        )?;
        cleanup.modules.push(general_module);

        let (mma_module, mma_cache_hit, mma_is_cubin) = if let Some(prog) = mma_prog {
            let (m, loaded) = nvrtc.load_module_with_cache_fallback(
                rt,
                prog,
                SM120_MMA_KERNELS_SRC,
                &arch_acc,
                eff_cache,
            )?;
            cleanup.modules.push(m);
            (Some(m), loaded.cache_hit, loaded.is_cubin)
        } else {
            (None, false, false)
        };

        let (mistral5_general_module, m5_gen_prog) = nvrtc.load_module_with_cache_fallback(
            rt,
            m5_gen_prog,
            MISTRAL5_GENERAL_KERNELS_SRC,
            &arch_family,
            eff_cache,
        )?;
        cleanup.modules.push(mistral5_general_module);

        let (mistral5_mma_module, mistral5_mma_cache_hit) = if let Some(prog) = m5_mma_prog {
            let (m, loaded) = nvrtc.load_module_with_cache_fallback(
                rt,
                prog,
                MISTRAL5_MMA_KERNELS_SRC,
                &arch_acc,
                eff_cache,
            )?;
            cleanup.modules.push(m);
            (Some(m), loaded.cache_hit)
        } else {
            (None, false)
        };

        let (sm120_prefill_module, sm120_prefill_cache_hit) = if let Some(prog) = sm120_pf_prog {
            let (m, loaded) = nvrtc.load_module_with_cache_fallback(
                rt,
                prog,
                SM120_PREFILL_KERNELS_SRC,
                pf_arch,
                eff_cache,
            )?;
            cleanup.modules.push(m);
            (Some(m), loaded.cache_hit)
        } else {
            (None, false)
        };

        let (sm120_nvfp4_module, sm120_nvfp4_cache_hit) = if let Some(prog) = sm120_nvfp4_prog {
            let (m, loaded) = nvrtc.load_module_with_cache_fallback(
                rt,
                prog,
                SM120_NVFP4_KERNELS_SRC,
                &arch_acc,
                eff_cache,
            )?;
            cleanup.modules.push(m);
            (Some(m), loaded.cache_hit)
        } else {
            (None, false)
        };

        let (sm120_farkv_module, sm120_farkv_cache_hit) = if let Some(prog) = sm120_farkv_prog {
            let (m, loaded) = nvrtc.load_module_with_cache_fallback(
                rt,
                prog,
                SM120_FARKV_KERNELS_SRC,
                &arch_acc,
                eff_cache,
            )?;
            cleanup.modules.push(m);
            (Some(m), loaded.cache_hit)
        } else {
            (None, false)
        };

        let (sm120_dflash2_module, sm120_dflash2_cache_hit) = if let Some(prog) = sm120_dflash2_prog
        {
            let (m, loaded) = nvrtc.load_module_with_cache_fallback(
                rt,
                prog,
                SM120_DFLASH2_KERNELS_SRC,
                &arch_acc,
                eff_cache,
            )?;
            cleanup.modules.push(m);
            (Some(m), loaded.cache_hit)
        } else {
            (None, false)
        };

        let (sm120_qwen4_module, sm120_qwen4_cache_hit) = if let Some(prog) = sm120_qwen4_prog {
            let (m, loaded) = nvrtc.load_module_with_cache_fallback(
                rt,
                prog,
                SM120_QWEN4_STQ_KERNELS_SRC,
                &arch_acc,
                eff_cache,
            )?;
            cleanup.modules.push(m);
            (Some(m), loaded.cache_hit)
        } else {
            (None, false)
        };
        cleanup.armed = false;

        let result = (|| -> Result<Self, CudaError> {
            let rmsnorm_f32 = load_module_fn(rt, general_module, "rmsnorm_f32")?;
            let rmsnorm_bf16 = load_module_fn(rt, general_module, "rmsnorm_bf16")?;
            let rope_inplace_f32 = load_module_fn(rt, general_module, "rope_inplace_f32")?;
            let rope_inplace_bf16 = load_module_fn(rt, general_module, "rope_inplace_bf16")?;
            let swiglu_f32 = load_module_fn(rt, general_module, "swiglu_f32")?;
            let swiglu_bf16 = load_module_fn(rt, general_module, "swiglu_bf16")?;
            let decode_gemv_bf16_f32 = load_module_fn(rt, general_module, "decode_gemv_bf16_f32")?;
            let decode_gemv_bf16_bf16 =
                load_module_fn(rt, general_module, "decode_gemv_bf16_bf16")?;
            let decode_gemv_q8_0_f32 = load_module_fn(rt, general_module, "decode_gemv_q8_0_f32")?;
            let kv_cache_append_f32_to_bf16 =
                load_module_fn(rt, general_module, "kv_cache_append_f32_to_bf16")?;
            let kv_cache_append_bf16_to_bf16 =
                load_module_fn(rt, general_module, "kv_cache_append_bf16_to_bf16")?;
            let kv_cache_append_f32_to_fp8 =
                load_module_fn(rt, general_module, "kv_cache_append_f32_to_fp8")?;
            let kv_cache_append_bf16_to_fp8 =
                load_module_fn(rt, general_module, "kv_cache_append_bf16_to_fp8")?;
            let paged_gqa_attention_f32_bf16 =
                load_module_fn(rt, general_module, "paged_gqa_attention_f32_bf16")?;
            let paged_gqa_attention_bf16_bf16 =
                load_module_fn(rt, general_module, "paged_gqa_attention_bf16_bf16")?;
            let paged_gqa_attention_f32_fp8 =
                load_module_fn(rt, general_module, "paged_gqa_attention_f32_fp8")?;
            let paged_gqa_attention_bf16_fp8 =
                load_module_fn(rt, general_module, "paged_gqa_attention_bf16_fp8")?;
            let embed_lookup_f32 = load_module_fn(rt, general_module, "embed_lookup_f32")?;
            let embed_lookup_bf16 = load_module_fn(rt, general_module, "embed_lookup_bf16")?;
            let embed_lookup_bf16_to_f32 =
                load_module_fn(rt, general_module, "embed_lookup_bf16_to_f32")?;
            let softmax_f32 = load_module_fn(rt, general_module, "softmax_f32")?;
            let softmax_bf16 = load_module_fn(rt, general_module, "softmax_bf16")?;
            let argmax_f32 = load_module_fn(rt, general_module, "argmax_f32")?;
            let argmax_bf16 = load_module_fn(rt, general_module, "argmax_bf16")?;
            let add_bias_f32 = load_module_fn(rt, general_module, "add_bias_f32")?;
            let add_bias_bf16 = load_module_fn(rt, general_module, "add_bias_bf16")?;
            let stamp_globaltimer_u64 =
                load_module_fn(rt, general_module, "stamp_globaltimer_u64")?;

            let (
                decode_gemv_fp8_qmma_f32,
                decode_gemv_mxfp4_mma_f32,
                decode_gemv_mxfp4_quant_mma_f32,
            ) = if let Some(m) = mma_module {
                (
                    Some(load_module_fn(rt, m, "decode_gemv_fp8_qmma_f32")?),
                    Some(load_module_fn(rt, m, "decode_gemv_mxfp4_mma_f32")?),
                    Some(load_module_fn(rt, m, "decode_gemv_mxfp4_quant_mma_f32")?),
                )
            } else {
                (None, None, None)
            };

            let wide_residual_step_fn =
                load_module_fn(rt, mistral5_general_module, "wide_residual_step")?;
            let wide_residual_step_abl4_fn =
                load_module_fn(rt, mistral5_general_module, "wide_residual_step_abl4")?;
            let wide_residual_step_prefill_fused_fn = load_module_fn(
                rt,
                mistral5_general_module,
                "wide_residual_step_prefill_fused",
            )?;
            let wide_residual_step_abl4_prefill_fused_fn = load_module_fn(
                rt,
                mistral5_general_module,
                "wide_residual_step_abl4_prefill_fused",
            )?;
            let dequant_mxfp8_tile_to_bf16_fn =
                load_module_fn(rt, mistral5_general_module, "dequant_mxfp8_tile_to_bf16")?;
            let dequant_mxfp8_pair_tile_to_bf16_fn = load_module_fn(
                rt,
                mistral5_general_module,
                "dequant_mxfp8_pair_tile_to_bf16",
            )?;
            let f32_to_bf16_vec_fn =
                load_module_fn(rt, mistral5_general_module, "f32_to_bf16_vec")?;
            let copy_tile_strided_f32_fn =
                load_module_fn(rt, mistral5_general_module, "copy_tile_strided_f32")?;
            let copy_tile_strided_bf16_fn =
                load_module_fn(rt, mistral5_general_module, "copy_tile_strided_bf16")?;
            let mxfp8_decode_gemv_general_fn =
                load_module_fn(rt, mistral5_general_module, "mxfp8_decode_gemv_general")?;
            let mxfp4_moe_grouped_gemv_general_fn = load_module_fn(
                rt,
                mistral5_general_module,
                "mxfp4_moe_grouped_gemv_general",
            )?;
            let mxfp4_moe_prefill_grouped_gemm_general_fn = load_module_fn(
                rt,
                mistral5_general_module,
                "mxfp4_moe_prefill_grouped_gemm_general",
            )?;
            let mxfp4_moe_prefill_tc16_general_fn = load_module_fn(
                rt,
                mistral5_general_module,
                "mxfp4_moe_prefill_tc16_general",
            )?;
            let mx_sample_logits_top64_f32_fn =
                load_module_fn(rt, mistral5_general_module, "mx_sample_logits_top64_f32")?;
            let mx_head_proxy_pack_fn = Some(load_module_fn(
                rt,
                mistral5_general_module,
                "mx_head_proxy_pack",
            )?);
            let mx_head_proxy_pack_subset_fn = Some(load_module_fn(
                rt,
                mistral5_general_module,
                "mx_head_proxy_pack_subset",
            )?);
            let mx_quantize_x_q8_1_and_reset_fn = Some(load_module_fn(
                rt,
                mistral5_general_module,
                "mx_quantize_x_q8_1_and_reset",
            )?);
            let mx_screen_p0_m1_w6_fn = Some(load_module_fn(
                rt,
                mistral5_general_module,
                "mx_screen_p0_m1_w6",
            )?);
            let mx_screen_p0_m1_w8_fn = Some(load_module_fn(
                rt,
                mistral5_general_module,
                "mx_screen_p0_m1_w8",
            )?);
            let mx_screen_p0_score_w6_fn = Some(load_module_fn(
                rt,
                mistral5_general_module,
                "mx_screen_p0_score_w6",
            )?);
            let mx_screen_p0_score_w8_fn = Some(load_module_fn(
                rt,
                mistral5_general_module,
                "mx_screen_p0_score_w8",
            )?);
            let mx_screen_exact_block_fn = Some(load_module_fn(
                rt,
                mistral5_general_module,
                "mx_screen_exact_block",
            )?);
            let mx_screen_final_reduce_fn = Some(load_module_fn(
                rt,
                mistral5_general_module,
                "mx_screen_final_reduce",
            )?);
            let mx_vhead_score_2bit_w6_fn = Some(load_module_fn(
                rt,
                mistral5_general_module,
                "mx_vhead_score_2bit_w6",
            )?);
            let mx_vhead_score_2bit_w8_fn = Some(load_module_fn(
                rt,
                mistral5_general_module,
                "mx_vhead_score_2bit_w8",
            )?);
            let mx_vhead_rescore_exact_fn = Some(load_module_fn(
                rt,
                mistral5_general_module,
                "mx_vhead_rescore_exact",
            )?);
            let mx_vhead_exact_fallback_fn = Some(load_module_fn(
                rt,
                mistral5_general_module,
                "mx_vhead_exact_fallback",
            )?);
            let mx_vhead_argmax_cols_fn = Some(load_module_fn(
                rt,
                mistral5_general_module,
                "mx_vhead_argmax_cols",
            )?);
            let gdp_conv_prep_fn = load_module_fn(rt, mistral5_general_module, "gdp_conv_prep")?;
            let gdp_conv_prep_prompt_fn =
                load_module_fn(rt, mistral5_general_module, "gdp_conv_prep_prompt")?;
            let gdp_conv_state_update_fn =
                load_module_fn(rt, mistral5_general_module, "gdp_conv_state_update")?;
            let gdp_scan_fn = load_module_fn(rt, mistral5_general_module, "gdp_scan")?;
            let gdp_gram_fn = load_module_fn(rt, mistral5_general_module, "gdp_gram")?;
            let gdp_scan_prompt_fn =
                load_module_fn(rt, mistral5_general_module, "gdp_scan_prompt")?;
            let gdp_gate_norm_fn = load_module_fn(rt, mistral5_general_module, "gdp_gate_norm")?;
            let layernorm_f32_fn = load_module_fn(rt, mistral5_general_module, "layernorm_f32")?;
            let sdsa_kv_store_fn = load_module_fn(rt, mistral5_general_module, "sdsa_kv_store")?;
            let sdsa_idx_prepare_fn =
                load_module_fn(rt, mistral5_general_module, "sdsa_idx_prepare")?;
            let sdsa_idx_scores_fn =
                load_module_fn(rt, mistral5_general_module, "sdsa_idx_scores")?;
            let sdsa_idx_topk_fn = load_module_fn(rt, mistral5_general_module, "sdsa_idx_topk")?;
            let sdsa_idx_topk_chunk_reg8k_fn =
                load_module_fn(rt, mistral5_general_module, "sdsa_idx_topk_chunk_reg8k")?;
            let sdsa_idx_topk_chunk_fn =
                load_module_fn(rt, mistral5_general_module, "sdsa_idx_topk_chunk")?;
            let sdsa_idx_topk_group_fn =
                load_module_fn(rt, mistral5_general_module, "sdsa_idx_topk_group")?;
            let sdsa_idx_topk_merge_fn =
                load_module_fn(rt, mistral5_general_module, "sdsa_idx_topk_merge")?;
            let sdsa_attend_fn = load_module_fn(rt, mistral5_general_module, "sdsa_attend")?;
            let sdsa_attend_grouped4_fn =
                load_module_fn(rt, mistral5_general_module, "sdsa_attend_grouped4")?;
            let sdsa_attend_grouped4_splitk_fn =
                load_module_fn(rt, mistral5_general_module, "sdsa_attend_grouped4_splitk")?;
            let sdsa_attend_splitk_reduce_fn =
                load_module_fn(rt, mistral5_general_module, "sdsa_attend_splitk_reduce")?;
            let moe_router_sigmoid_top10_fn =
                load_module_fn(rt, mistral5_general_module, "moe_router_sigmoid_top10")?;
            let moe_router_sigmoid_top10_w32_fn =
                load_module_fn(rt, mistral5_general_module, "moe_router_sigmoid_top10_w32")?;
            let moe_ring_fn = load_module_fn(rt, mistral5_general_module, "moe_ring")?;
            let moe_merge_fn = load_module_fn(rt, mistral5_general_module, "moe_merge")?;
            let moe_group_hot_small_fn =
                load_module_fn(rt, mistral5_general_module, "moe_group_hot_small")?;
            let relu2_q8_1_fn = load_module_fn(rt, mistral5_general_module, "relu2_q8_1")?;
            let latent_combine_fn = load_module_fn(rt, mistral5_general_module, "latent_combine")?;
            let abl4_full_rxr_rows_fn =
                load_module_fn(rt, mistral5_general_module, "abl4_full_rxr_rows")?;
            let lora_apply_gemv_fn =
                load_module_fn(rt, mistral5_general_module, "lora_apply_gemv")?;
            let embed_gather_dev_bf16_fn =
                load_module_fn(rt, mistral5_general_module, "embed_gather_dev_bf16")?;
            let embed_gather_dev_bf16_to_f32_fn =
                load_module_fn(rt, mistral5_general_module, "embed_gather_dev_bf16_to_f32")?;
            let embed_gather_dev_f32_fn =
                load_module_fn(rt, mistral5_general_module, "embed_gather_dev_f32")?;
            let l2_discard_fn = load_module_fn(rt, mistral5_general_module, "l2_discard_kernel")?;
            let mxfp8_quantize_x_q8_1_fn =
                load_module_fn(rt, mistral5_general_module, "mxfp8_quantize_x_q8_1_kernel")?;
            let mxfp8_pair_layout_pack_fn =
                load_module_fn(rt, mistral5_general_module, "mxfp8_pair_layout_pack_kernel")?;
            let mxfp8_pair_decode_gemv_f32_fn = load_module_fn(
                rt,
                mistral5_general_module,
                "mxfp8_pair_decode_gemv_f32_kernel",
            )?;
            let moe_router_early_3072_bf16_g2_fn =
                load_module_fn(rt, mistral5_general_module, "moe_router_early_3072_bf16_g2")?;
            let moe_router_early_general_bf16_fn =
                load_module_fn(rt, mistral5_general_module, "moe_router_early_general_bf16")?;
            let moe_router_latent_top10_3072_fn =
                load_module_fn(rt, mistral5_general_module, "moe_router_latent_top10_3072")?;
            let moe_router_latent_top10_general_fn = load_module_fn(
                rt,
                mistral5_general_module,
                "moe_router_latent_top10_general",
            )?;
            let moe_plan_q8_1_fn =
                load_module_fn(rt, mistral5_general_module, "moe_plan_q8_1_kernel")?;
            let mxfp4_moe_up_q8_1_pair24_fn = load_module_fn(
                rt,
                mistral5_general_module,
                "mxfp4_moe_up_q8_1_pair24_kernel",
            )?;
            let gdp_commit_2d_fn =
                load_module_fn(rt, mistral5_general_module, "gdp_commit_2d_kernel")?;

            let sdsa_idx_scores_qmma_fn = Some(load_module_fn(
                rt,
                mistral5_general_module,
                "sdsa_idx_scores_qmma",
            )?);
            let sdsa_idx_scores_decode_qmma_fn = Some(load_module_fn(
                rt,
                mistral5_general_module,
                "sdsa_idx_scores_decode_qmma",
            )?);
            let sdsa_idx_key_panels_slice_fn = Some(load_module_fn(
                rt,
                mistral5_general_module,
                "sdsa_idx_key_panels_slice",
            )?);
            let sdsa_idx_query_panels_fn = Some(load_module_fn(
                rt,
                mistral5_general_module,
                "sdsa_idx_query_panels",
            )?);
            let sdsa_idx_panel_scores_fn = Some(load_module_fn(
                rt,
                mistral5_general_module,
                "sdsa_idx_panel_scores",
            )?);
            let sdsa_idx_topk_running_sampled_fn = {
                let f =
                    load_module_fn(rt, mistral5_general_module, "sdsa_idx_topk_running_sampled")?;
                if rt
                    .set_func_max_dynamic_smem(f, SDSA_TOPK_RUNNING_SAMPLED_SMEM_BYTES as usize)
                    .is_ok()
                {
                    unsafe {
                        let _ = (rt.api.cu_func_set_attribute)(f, 9, 100);
                    }
                    Some(f)
                } else {
                    None
                }
            };
            let sdsa_attend_flash16_fn = {
                let f = load_module_fn(rt, mistral5_general_module, "sdsa_attend_flash16")?;
                unsafe {
                    let _ = (rt.api.cu_func_set_attribute)(f, 9, 100);
                }
                Some(f)
            };
            let gdp_gram_tf32_fn = {
                let f = load_module_fn(rt, mistral5_general_module, "gdp_gram_tf32")?;
                unsafe {
                    let _ = (rt.api.cu_func_set_attribute)(f, 9, 100);
                }
                Some(f)
            };
            let gdp_scan_prompt_tf32_fn = {
                let f = load_module_fn(rt, mistral5_general_module, "gdp_scan_prompt_tf32")?;
                if rt
                    .set_func_max_dynamic_smem(f, GDP_SCAN_PROMPT_TF32_SMEM_BYTES as usize)
                    .is_ok()
                {
                    unsafe {
                        let _ = (rt.api.cu_func_set_attribute)(f, 9, 100);
                    }
                    Some(f)
                } else {
                    None
                }
            };
            let mxfp8_decode_gemv_q8_1_w8_r16_fn = Some(load_module_fn(
                rt,
                mistral5_general_module,
                "mxfp8_decode_gemv_q8_1_w8_r16",
            )?);
            let mxfp8_decode_gemv_f16tc_w8_r16_fn = Some(load_module_fn(
                rt,
                mistral5_general_module,
                "mxfp8_decode_gemv_f16tc_w8_r16",
            )?);
            let mxfp8_decode_gemv_f16tc_w16_r16_fn = Some(load_module_fn(
                rt,
                mistral5_general_module,
                "mxfp8_decode_gemv_f16tc_w16_r16",
            )?);
            let mxfp8_decode_gemv_f16tc_w16_r8_fn = Some(load_module_fn(
                rt,
                mistral5_general_module,
                "mxfp8_decode_gemv_f16tc_w16_r8",
            )?);
            let mxfp8_decode_gemv_f16tc_w32_r16_fn = Some(load_module_fn(
                rt,
                mistral5_general_module,
                "mxfp8_decode_gemv_f16tc_w32_r16",
            )?);
            let mxfp8_decode_gemv_f16tc_w32_r8_fn = Some(load_module_fn(
                rt,
                mistral5_general_module,
                "mxfp8_decode_gemv_f16tc_w32_r8",
            )?);
            let mxfp8_decode_gemv_q8_1_w16_r16_fn = Some(load_module_fn(
                rt,
                mistral5_general_module,
                "mxfp8_decode_gemv_q8_1_w16_r16",
            )?);
            let mxfp8_decode_gemv_q8_1_w16_r8_fn = Some(load_module_fn(
                rt,
                mistral5_general_module,
                "mxfp8_decode_gemv_q8_1_w16_r8",
            )?);
            let mxfp8_decode_gemv_q8_1_w32_r16_fn = Some(load_module_fn(
                rt,
                mistral5_general_module,
                "mxfp8_decode_gemv_q8_1_w32_r16",
            )?);
            let mxfp8_decode_gemv_q8_1_w32_r8_fn = Some(load_module_fn(
                rt,
                mistral5_general_module,
                "mxfp8_decode_gemv_q8_1_w32_r8",
            )?);
            let mxfp8_decode_gemv_q8_1_paired_w8_r16_fn = Some(load_module_fn(
                rt,
                mistral5_general_module,
                "mxfp8_decode_gemv_q8_1_paired_w8_r16",
            )?);
            let mxfp8_decode_gemv_q8_1_paired_w16_r16_fn = Some(load_module_fn(
                rt,
                mistral5_general_module,
                "mxfp8_decode_gemv_q8_1_paired_w16_r16",
            )?);
            let mxfp8_decode_gemv_q8_1_paired_w32_r16_fn = Some(load_module_fn(
                rt,
                mistral5_general_module,
                "mxfp8_decode_gemv_q8_1_paired_w32_r16",
            )?);
            let mxfp8_decode_gemv_q8_1_relu2_q8_1_w8_fn = Some(load_module_fn(
                rt,
                mistral5_general_module,
                "mxfp8_decode_gemv_q8_1_relu2_q8_1_w8",
            )?);
            let mxfp8_decode_gemv_q8_1_relu2_q8_1_w16_fn = Some(load_module_fn(
                rt,
                mistral5_general_module,
                "mxfp8_decode_gemv_q8_1_relu2_q8_1_w16",
            )?);
            let mxfp8_pair_down_q8_1_fn = Some(load_module_fn(
                rt,
                mistral5_general_module,
                "mxfp8_pair_down_q8_1_kernel",
            )?);

            let (
                mxfp8_quantize_x_2term_fn,
                mxfp8_quantize_x_2term_relu2_fn,
                gdp_gate_norm_q2term_fn,
                wide_residual_step_abl4_q2term_fn,
                mxfp8_unpack_w_sfatom_fn,
                mxfp8_quantize_x_2term_sfatom_fn,
                mxfp8_decode_gemv_fn,
                mxfp8_decode_gemv_prequant_fn,
                mxfp8_decode_gemv_prequant_cpasync_r16_fn,
                mxfp8_decode_gemv_prequant_cpasync_r16_occ5_fn,
                mxfp8_decode_gemv_prequant_cpasync_r8_fn,
                mxfp8_subset_lm_head_block_argmax_fn,
                mxfp8_subset_argmax_reduce_fn,
                mxfp8_prefill_gemm_qmma_64x32_fn,
                mxfp8_prefill_gemm_qmma_128x64_fn,
                mxfp8_prefill_gemm_qmma_128x128_fn,
                mxfp4_quantize_x_3term_fn,
                mxfp4_moe_grouped_gemv_fn,
                mxfp4_moe_grouped_gemv_prequant_fn,
                mxfp4_moe_small_grouped_gemv_prequant_fn,
                mxfp4_moe_small_grouped_gemv_warp_prequant_fn,
                mxfp4_moe_prefill_grouped_gemm_fn,
                mxfp4_moe_prefill_grouped_gemm_prequant_fn,
                mxfp4_moe_prefill_gemm_pq_128x64_fn,
                mxfp4_moe_prefill_gemm_pq_64x64_fn,
                mxfp4_moe_prefill_gemm_pq_64x32_fn,
            ) = if let Some(m) = mistral5_mma_module {
                (
                    Some(load_module_fn(rt, m, "mxfp8_quantize_x_2term")?),
                    Some(load_module_fn(rt, m, "mxfp8_quantize_x_2term_relu2")?),
                    Some(load_module_fn(rt, m, "gdp_gate_norm_q2term")?),
                    Some(load_module_fn(rt, m, "wide_residual_step_abl4_q2term")?),
                    Some(load_module_fn(rt, m, "mxfp8_unpack_w_sfatom")?),
                    Some(load_module_fn(rt, m, "mxfp8_quantize_x_2term_sfatom")?),
                    Some(load_module_fn(rt, m, "mxfp8_decode_gemv")?),
                    {
                        let f = load_module_fn(rt, m, "mxfp8_decode_gemv_prequant")?;
                        unsafe {
                            let _ = (rt.api.cu_func_set_attribute)(f, 9, 100);
                        }
                        Some(f)
                    },
                    {
                        let f = load_module_fn(rt, m, "mxfp8_decode_gemv_prequant_cpasync_r16")?;
                        unsafe {
                            let _ = (rt.api.cu_func_set_attribute)(f, 9, 100);
                        }
                        Some(f)
                    },
                    {
                        let f =
                            load_module_fn(rt, m, "mxfp8_decode_gemv_prequant_cpasync_r16_occ5")?;
                        unsafe {
                            let _ = (rt.api.cu_func_set_attribute)(f, 9, 100);
                        }
                        Some(f)
                    },
                    {
                        let f = load_module_fn(rt, m, "mxfp8_decode_gemv_prequant_cpasync_r8")?;
                        unsafe {
                            let _ = (rt.api.cu_func_set_attribute)(f, 9, 100);
                        }
                        Some(f)
                    },
                    Some(load_module_fn(rt, m, "mxfp8_subset_lm_head_block_argmax")?),
                    Some(load_module_fn(rt, m, "mxfp8_subset_argmax_reduce")?),
                    Some(load_module_fn(rt, m, "mxfp8_prefill_gemm_qmma_64x32")?),
                    Some(load_module_fn(rt, m, "mxfp8_prefill_gemm_qmma_128x64")?),
                    Some(load_module_fn(rt, m, "mxfp8_prefill_gemm_qmma_128x128")?),
                    Some(load_module_fn(rt, m, "mxfp4_quantize_x_3term")?),
                    Some(load_module_fn(rt, m, "mxfp4_moe_grouped_gemv")?),
                    Some(load_module_fn(rt, m, "mxfp4_moe_grouped_gemv_prequant")?),
                    Some(load_module_fn(
                        rt,
                        m,
                        "mxfp4_moe_small_grouped_gemv_prequant",
                    )?),
                    {
                        let f =
                            load_module_fn(rt, m, "mxfp4_moe_small_grouped_gemv_warp_prequant")?;
                        unsafe {
                            let _ = (rt.api.cu_func_set_attribute)(f, 9, 100);
                        }
                        Some(f)
                    },
                    Some(load_module_fn(rt, m, "mxfp4_moe_prefill_grouped_gemm")?),
                    Some(load_module_fn(
                        rt,
                        m,
                        "mxfp4_moe_prefill_grouped_gemm_prequant",
                    )?),
                    Some(load_module_fn(rt, m, "mxfp4_moe_prefill_gemm_pq_128x64")?),
                    Some(load_module_fn(rt, m, "mxfp4_moe_prefill_gemm_pq_64x64")?),
                    Some(load_module_fn(rt, m, "mxfp4_moe_prefill_gemm_pq_64x32")?),
                )
            } else {
                (
                    None, None, None, None, None, None, None, None, None, None, None, None, None,
                    None, None, None, None, None, None, None, None, None, None, None, None, None,
                )
            };

            let (
                mxfp8_quantize_planes_f32_fn,
                mxfp8_quantize_planes_bf16_fn,
                gdp_gate_norm_planes_fn,
                mx8_dense_tma_fn,
                mx8_dense_tma_paired_fn,
                mx8_dense_tma_relu2_fn,
                mx8_dense_cpasync_fn,
                mx8_dense_cpasync_paired_fn,
                mx8_dense_cpasync_relu2_fn,
                mxfp4_w4a8_plan_blocks_fn,
                mxfp4_w4a8_moe_64_rm_gather_fn,
                mxfp4_w4a8_moe_64_rm_contig_fn,
                mxfp4_w4a8_moe_64_cm_gather_fn,
                mxfp4_w4a8_moe_64_cm_contig_fn,
                mxfp4_w4a8_moe_96_rm_gather_fn,
                mxfp4_w4a8_moe_96_rm_contig_fn,
                mxfp4_w4a8_moe_96_cm_gather_fn,
                mxfp4_w4a8_moe_96_cm_contig_fn,
                verify_e2m1x4_to_e4m3x4_fn,
            ) = if let Some(m) = sm120_prefill_module {
                let cpasync = load_module_fn(rt, m, "mx8_dense_cpasync")?;
                let cpasync_p = load_module_fn(rt, m, "mx8_dense_cpasync_paired")?;
                let cpasync_r2 = load_module_fn(rt, m, "mx8_dense_cpasync_relu2")?;
                rt.set_func_max_dynamic_smem(cpasync, MX8_CPASYNC_SMEM_BYTES as usize)?;
                rt.set_func_max_dynamic_smem(cpasync_p, MX8_CPASYNC_SMEM_BYTES as usize)?;
                rt.set_func_max_dynamic_smem(cpasync_r2, MX8_CPASYNC_SMEM_BYTES as usize)?;
                let q_f32 = load_module_fn(rt, m, "mxfp8_quantize_planes_f32")?;
                let q_bf16 = load_module_fn(rt, m, "mxfp8_quantize_planes_bf16")?;
                let gn_planes = load_module_fn(rt, m, "gdp_gate_norm_planes")?;
                let plan_blocks = load_module_fn(rt, m, "mxfp4_w4a8_plan_blocks")?;
                let moe64_rg = load_module_fn(rt, m, "mxfp4_w4a8_moe_64_rm_gather")?;
                let moe64_rc = load_module_fn(rt, m, "mxfp4_w4a8_moe_64_rm_contig")?;
                let moe64_cg = load_module_fn(rt, m, "mxfp4_w4a8_moe_64_cm_gather")?;
                let moe64_cc = load_module_fn(rt, m, "mxfp4_w4a8_moe_64_cm_contig")?;
                let moe96_rg = load_module_fn(rt, m, "mxfp4_w4a8_moe_96_rm_gather")?;
                let moe96_rc = load_module_fn(rt, m, "mxfp4_w4a8_moe_96_rm_contig")?;
                let moe96_cg = load_module_fn(rt, m, "mxfp4_w4a8_moe_96_cm_gather")?;
                let moe96_cc = load_module_fn(rt, m, "mxfp4_w4a8_moe_96_cm_contig")?;
                let verify_e2m1 = load_module_fn(rt, m, "verify_e2m1x4_to_e4m3x4")?;
                for f in [moe64_rg, moe64_rc, moe64_cg, moe64_cc] {
                    rt.set_func_max_dynamic_smem(f, W4A8_BT64_SMEM_BYTES as usize)?;
                }
                for f in [moe96_rg, moe96_rc, moe96_cg, moe96_cc] {
                    rt.set_func_max_dynamic_smem(f, W4A8_BT96_SMEM_BYTES as usize)?;
                }
                let (tma, tma_p, tma_r2) = if pf_has_sm120_only {
                    let tma = load_module_fn(rt, m, "mx8_dense_tma")?;
                    let tma_p = load_module_fn(rt, m, "mx8_dense_tma_paired")?;
                    let tma_r2 = load_module_fn(rt, m, "mx8_dense_tma_relu2")?;
                    rt.set_func_max_dynamic_smem(tma, MX8_TMA_SMEM_BYTES as usize)?;
                    rt.set_func_max_dynamic_smem(tma_p, MX8_TMA_SMEM_BYTES as usize)?;
                    rt.set_func_max_dynamic_smem(tma_r2, MX8_TMA_SMEM_BYTES as usize)?;
                    if rt.func_static_smem_bytes(tma)? % 1024 != 0
                        || rt.func_static_smem_bytes(tma_p)? % 1024 != 0
                        || rt.func_static_smem_bytes(tma_r2)? % 1024 != 0
                    {
                        return Err(CudaError::InvalidArg(
                            "mx8_dense_tma static shared memory breaks 1024B alignment".to_string(),
                        ));
                    }
                    (Some(tma), Some(tma_p), Some(tma_r2))
                } else {
                    (None, None, None)
                };
                (
                    Some(q_f32),
                    Some(q_bf16),
                    Some(gn_planes),
                    tma,
                    tma_p,
                    tma_r2,
                    Some(cpasync),
                    Some(cpasync_p),
                    Some(cpasync_r2),
                    Some(plan_blocks),
                    Some(moe64_rg),
                    Some(moe64_rc),
                    Some(moe64_cg),
                    Some(moe64_cc),
                    Some(moe96_rg),
                    Some(moe96_rc),
                    Some(moe96_cg),
                    Some(moe96_cc),
                    Some(verify_e2m1),
                )
            } else {
                (
                    None, None, None, None, None, None, None, None, None, None, None, None, None,
                    None, None, None, None, None, None,
                )
            };

            let (
                nvfp4_blocks_to_planes_fn,
                nvfp4_quantize_act_decode_fn,
                nvfp4_decode_gemv_m1_fused_fn,
                nvfp4_decode_gemv_m1_splitk_fn,
                nvfp4_decode_m1_splitk_reduce_fn,
                nvfp4_decode_gemv_kernel_fn,
                nvfp4_swiglu_finish_fn,
                nvfp4_abl4_residual_epilogue_fn,
                nvfp4_quantize_act_prefill_fn,
                nvfp4_prefill_tma_2term_fn,
                nvfp4_prefill_tma_1term_fn,
                nvfp4_prefill_fallback_gemm_fn,
            ) = if let Some(m) = sm120_nvfp4_module {
                let tma2 = load_module_fn(rt, m, "nvfp4_prefill_tma_2term")?;
                let tma1 = load_module_fn(rt, m, "nvfp4_prefill_tma_1term")?;
                rt.set_func_max_dynamic_smem(tma2, NVFP4_TMA_SMEM_BYTES as usize)?;
                rt.set_func_max_dynamic_smem(tma1, NVFP4_TMA_SMEM_BYTES as usize)?;
                let m1_fused = load_module_fn(rt, m, "nvfp4_decode_gemv_m1_fused")?;
                rt.set_func_max_dynamic_smem(m1_fused, 36_864)?;
                (
                    Some(load_module_fn(rt, m, "nvfp4_blocks_to_planes")?),
                    Some(load_module_fn(rt, m, "nvfp4_quantize_act_decode")?),
                    Some(m1_fused),
                    Some(load_module_fn(rt, m, "nvfp4_decode_gemv_m1_splitk")?),
                    Some(load_module_fn(rt, m, "nvfp4_decode_m1_splitk_reduce")?),
                    Some(load_module_fn(rt, m, "nvfp4_decode_gemv_kernel")?),
                    Some(load_module_fn(rt, m, "nvfp4_swiglu_finish")?),
                    Some(load_module_fn(rt, m, "nvfp4_abl4_residual_epilogue")?),
                    Some(load_module_fn(rt, m, "nvfp4_quantize_act_prefill")?),
                    Some(tma2),
                    Some(tma1),
                    Some(load_module_fn(rt, m, "nvfp4_prefill_fallback_gemm")?),
                )
            } else {
                (
                    None, None, None, None, None, None, None, None, None, None, None, None,
                )
            };

            let (
                hybrid_kv_append_fn,
                hybrid_decode_nvfp4_2kv128_chunks_fn,
                hybrid_decode_general_chunks_128_fn,
                hybrid_decode_general_chunks_256_fn,
                hybrid_decode_attn_merge_fn,
                hybrid_prompt_attn_128_fn,
                hybrid_prompt_attn_256_fn,
            ) = if let Some(m) = sm120_farkv_module {
                let nv4_dec = load_module_fn(rt, m, "hybrid_decode_nvfp4_2kv128_chunks")?;
                unsafe {
                    let _ = (rt.api.cu_func_set_attribute)(nv4_dec, 9, 100);
                }
                rt.set_func_max_dynamic_smem(nv4_dec, NVFP4_DECODE_ATTN_SMEM_BYTES as usize)?;
                (
                    Some(load_module_fn(rt, m, "hybrid_kv_append")?),
                    Some(nv4_dec),
                    Some(load_module_fn(rt, m, "hybrid_decode_general_chunks_128")?),
                    Some(load_module_fn(rt, m, "hybrid_decode_general_chunks_256")?),
                    Some(load_module_fn(rt, m, "hybrid_decode_attn_merge")?),
                    Some(load_module_fn(rt, m, "hybrid_prompt_attn_128")?),
                    Some(load_module_fn(rt, m, "hybrid_prompt_attn_256")?),
                )
            } else {
                (None, None, None, None, None, None, None)
            };

            let (
                dflash2_dyn_conv2_fn,
                dflash2_window_gather_fn,
                dflash2_prepare_block_inputs_fn,
                dflash2_gather_draft_rows_fn,
                dflash2_qk_prep_fn,
                dflash2_block_attn_128_fn,
                dflash2_block_attn_256_fn,
            ) = if let Some(m) = sm120_dflash2_module {
                (
                    Some(load_module_fn(rt, m, "dflash2_dyn_conv2")?),
                    Some(load_module_fn(rt, m, "dflash2_window_gather")?),
                    Some(load_module_fn(rt, m, "dflash2_prepare_block_inputs")?),
                    Some(load_module_fn(rt, m, "dflash2_gather_draft_rows")?),
                    Some(load_module_fn(rt, m, "dflash2_qk_prep")?),
                    Some(load_module_fn(rt, m, "dflash2_block_attn_128")?),
                    Some(load_module_fn(rt, m, "dflash2_block_attn_256")?),
                )
            } else {
                (None, None, None, None, None, None, None)
            };

            let (
                qwen4_moe_router_top8_fn,
                qwen4_moe_router_softmax_top8_fn,
                qwen4_moe_group_decode_fn,
                qwen4_stq_moe_prep_gu_fn,
                qwen4_stq_moe_gu_t8_fn,
                qwen4_stq_moe_swiglu_prep_down_fn,
                qwen4_stq_moe_down_t8_fn,
                qwen4_stq_moe_down_out_fn,
                qwen4_moe_combine_abl_grwrite_fn,
                qwen4_moe_build_prefill_plan_fn,
                qwen4_stq_prefill_prep_gu_fn,
                qwen4_stq_prefill_swiglu_prep_down_fn,
                qwen4_stq_prefill_grouped_gemm_bm256_fn,
                qwen4_stq_prefill_grouped_gemm_bm128_fn,
                qwen4_stq_prefill_grouped_gemm_bm64_fn,
                qwen4_quantize_act_i8_k128_fn,
                qwen4_swiglu_quantize_i8_k128_fn,
                qwen4_i8_decode_gemv_m1_r1_fn,
                qwen4_i8_decode_gemv_m1_r4_fn,
                qwen4_i8_decode_gemv_m8_r4_fn,
                qwen4_i8_decode_gemv_multi_fn,
                qwen4_i8_decode_mma_m16_bn32_fn,
                qwen4_i8_prefill_tma_gemm_fn,
                qwen4_i8_fallback_gemm_fn,
                qwen4_embed_q8_0_fn,
                qwen4_q8_0_gemv_fn,
                qwen4_bf16_gemv_fn,
                qwen4_bf16_gemm_prefill_fn,
                qwen4_hc_rms_norm_fn,
                qwen4_hc_down_inject_decode_fn,
                qwen4_hc_down_inject_splitk_part_fn,
                qwen4_hc_down_inject_splitk_reduce_fn,
                qwen4_hc_up_mix_decode_fn,
                qwen4_hc_fp8_gemm_prefill_fn,
                qwen4_hc_fp8_down_gemm_bn16_fn,
                qwen4_hc_fp8_down_splitk_part_fn,
                qwen4_hc_fp8_down_splitk_reduce_fn,
                qwen4_hc_fp8_up_fused_prefill_fn,
                qwen4_hc_inject_scale_prefill_fn,
                qwen4_hc_write_abl_fn,
                qwen4_ple_ngram_gather_iq4nl_fn,
                qwen4_ple_gate_conv_add_fn,
                qwen4_gdn_conv_l2_prep_fn,
                qwen4_gdn_conv_l2_parallel_fn,
                qwen4_gdn_conv_save_hist_fn,
                qwen4_gdn_alpha_beta_fn,
                qwen4_gdn_alpha_beta_prefill_fn,
                qwen4_gdn_scan_prefill_fn,
                qwen4_gdn_scan_col8_fn,
                qwen4_gdn_rms_gate_fn,
                qwen4_qsa_prep_kv_append_fn,
                qwen4_qsa_indexer_prep_and_pool4_fn,
                qwen4_qsa_indexer_block_scores_fn,
                qwen4_qsa_indexer_block_scores_q16_fn,
                qwen4_qsa_select_top_blocks_fn,
                qwen4_qsa_indexed_int8_attn_256_fn,
                qwen4_logprob_topk16_fn,
                qwen4_logprob_topk16_part_fn,
                qwen4_logprob_topk16_reduce_fn,
                qwen4_dflash2_candidate_path_fn,
            ) = if let Some(m) = sm120_qwen4_module {
                let i8_tma = load_module_fn(rt, m, "qwen4_i8_prefill_tma_gemm")?;
                rt.set_func_max_dynamic_smem(i8_tma, QWEN4_I8_TMA_SMEM_BYTES as usize)?;
                if rt.func_static_smem_bytes(i8_tma)? % 1024 != 0 {
                    return Err(CudaError::InvalidArg(
                        "qwen4_i8_prefill_tma_gemm static shared memory breaks 1024B alignment"
                            .to_string(),
                    ));
                }
                let stq_pf = load_module_fn(rt, m, "qwen4_stq_prefill_grouped_gemm_bm256")?;
                rt.set_func_max_dynamic_smem(stq_pf, QWEN4_STQ_PF_SMEM_BYTES as usize)?;
                let stq_pf128 = load_module_fn(rt, m, "qwen4_stq_prefill_grouped_gemm_bm128")?;
                rt.set_func_max_dynamic_smem(stq_pf128, QWEN4_STQ_PF_BM128_SMEM_BYTES as usize)?;
                (
                    Some(load_module_fn(rt, m, "qwen4_moe_router_top8")?),
                    Some(load_module_fn(rt, m, "qwen4_moe_router_softmax_top8")?),
                    Some(load_module_fn(rt, m, "qwen4_moe_group_decode")?),
                    Some(load_module_fn(rt, m, "qwen4_stq_moe_prep_gu")?),
                    Some(load_module_fn(rt, m, "qwen4_stq_moe_gu_t8")?),
                    Some(load_module_fn(rt, m, "qwen4_stq_moe_swiglu_prep_down")?),
                    Some(load_module_fn(rt, m, "qwen4_stq_moe_down_t8")?),
                    Some(load_module_fn(rt, m, "qwen4_stq_moe_down_out")?),
                    Some(load_module_fn(rt, m, "qwen4_moe_combine_abl_grwrite")?),
                    Some(load_module_fn(rt, m, "qwen4_moe_build_prefill_plan")?),
                    Some(load_module_fn(rt, m, "qwen4_stq_prefill_prep_gu")?),
                    Some(load_module_fn(rt, m, "qwen4_stq_prefill_swiglu_prep_down")?),
                    Some(stq_pf),
                    Some(stq_pf128),
                    Some(load_module_fn(
                        rt,
                        m,
                        "qwen4_stq_prefill_grouped_gemm_bm64",
                    )?),
                    Some(load_module_fn(rt, m, "qwen4_quantize_act_i8_k128")?),
                    Some(load_module_fn(rt, m, "qwen4_swiglu_quantize_i8_k128")?),
                    Some(load_module_fn(rt, m, "qwen4_i8_decode_gemv_m1_r1")?),
                    Some(load_module_fn(rt, m, "qwen4_i8_decode_gemv_m1_r4")?),
                    Some(load_module_fn(rt, m, "qwen4_i8_decode_gemv_m8_r4")?),
                    Some(load_module_fn(rt, m, "qwen4_i8_decode_gemv_multi")?),
                    Some(load_module_fn(rt, m, "qwen4_i8_decode_mma_m16_bn32")?),
                    Some(i8_tma),
                    Some(load_module_fn(rt, m, "qwen4_i8_fallback_gemm")?),
                    Some(load_module_fn(rt, m, "qwen4_embed_q8_0")?),
                    Some(load_module_fn(rt, m, "qwen4_q8_0_gemv")?),
                    Some(load_module_fn(rt, m, "qwen4_bf16_gemv")?),
                    Some(load_module_fn(rt, m, "qwen4_bf16_gemm_prefill")?),
                    Some(load_module_fn(rt, m, "qwen4_hc_rms_norm")?),
                    Some(load_module_fn(rt, m, "qwen4_hc_down_inject_decode")?),
                    Some(load_module_fn(rt, m, "qwen4_hc_down_inject_splitk_part")?),
                    Some(load_module_fn(rt, m, "qwen4_hc_down_inject_splitk_reduce")?),
                    Some(load_module_fn(rt, m, "qwen4_hc_up_mix_decode")?),
                    Some(load_module_fn(rt, m, "qwen4_hc_fp8_gemm_prefill")?),
                    Some(load_module_fn(rt, m, "qwen4_hc_fp8_down_gemm_bn16")?),
                    Some(load_module_fn(rt, m, "qwen4_hc_fp8_down_splitk_part")?),
                    Some(load_module_fn(rt, m, "qwen4_hc_fp8_down_splitk_reduce")?),
                    Some(load_module_fn(rt, m, "qwen4_hc_fp8_up_fused_prefill")?),
                    Some(load_module_fn(rt, m, "qwen4_hc_inject_scale_prefill")?),
                    Some(load_module_fn(rt, m, "qwen4_hc_write_abl")?),
                    Some(load_module_fn(rt, m, "qwen4_ple_ngram_gather_iq4nl")?),
                    Some(load_module_fn(rt, m, "qwen4_ple_gate_conv_add")?),
                    Some(load_module_fn(rt, m, "qwen4_gdn_conv_l2_prep")?),
                    Some(load_module_fn(rt, m, "qwen4_gdn_conv_l2_parallel")?),
                    Some(load_module_fn(rt, m, "qwen4_gdn_conv_save_hist")?),
                    Some(load_module_fn(rt, m, "qwen4_gdn_alpha_beta")?),
                    Some(load_module_fn(rt, m, "qwen4_gdn_alpha_beta_prefill")?),
                    Some(load_module_fn(rt, m, "qwen4_gdn_scan_prefill")?),
                    Some(load_module_fn(rt, m, "qwen4_gdn_scan_col8")?),
                    Some(load_module_fn(rt, m, "qwen4_gdn_rms_gate")?),
                    Some(load_module_fn(rt, m, "qwen4_qsa_prep_kv_append")?),
                    Some(load_module_fn(rt, m, "qwen4_qsa_indexer_prep_and_pool4")?),
                    Some(load_module_fn(rt, m, "qwen4_qsa_indexer_block_scores")?),
                    Some(load_module_fn(rt, m, "qwen4_qsa_indexer_block_scores_q16")?),
                    Some(load_module_fn(rt, m, "qwen4_qsa_select_top_blocks")?),
                    Some(load_module_fn(rt, m, "qwen4_qsa_indexed_int8_attn_256")?),
                    Some(load_module_fn(rt, m, "qwen4_logprob_topk16")?),
                    Some(load_module_fn(rt, m, "qwen4_logprob_topk16_part")?),
                    Some(load_module_fn(rt, m, "qwen4_logprob_topk16_reduce")?),
                    Some(load_module_fn(rt, m, "qwen4_dflash2_candidate_path")?),
                )
            } else {
                (
                    None, None, None, None, None, None, None, None, None, None, None, None, None,
                    None, None, None, None, None, None, None, None, None, None, None, None, None,
                    None, None, None, None, None, None, None, None, None, None, None, None, None,
                    None, None, None, None, None, None, None, None, None, None, None, None, None,
                    None, None, None, None, None, None, None, None,
                )
            };

            Ok(Self {
                rt: Arc::clone(&rt_arc),
                general_module,
                mma_module,
                mistral5_general_module,
                mistral5_mma_module,
                sm120_prefill_module,
                sm120_nvfp4_module,
                sm120_farkv_module,
                sm120_dflash2_module,
                sm120_qwen4_module,
                general_cache_hit: general_prog.cache_hit,
                mma_cache_hit,
                general_is_cubin: general_prog.is_cubin,
                mma_is_cubin,
                mistral5_general_cache_hit: m5_gen_prog.cache_hit,
                mistral5_mma_cache_hit,
                sm120_prefill_cache_hit,
                sm120_nvfp4_cache_hit,
                sm120_farkv_cache_hit,
                sm120_dflash2_cache_hit,
                sm120_qwen4_cache_hit,
                rmsnorm_f32,
                rmsnorm_bf16,
                rope_inplace_f32,
                rope_inplace_bf16,
                swiglu_f32,
                swiglu_bf16,
                decode_gemv_bf16_f32,
                decode_gemv_bf16_bf16,
                decode_gemv_q8_0_f32,
                decode_gemv_fp8_qmma_f32,
                decode_gemv_mxfp4_mma_f32,
                decode_gemv_mxfp4_quant_mma_f32,
                kv_cache_append_f32_to_bf16,
                kv_cache_append_bf16_to_bf16,
                kv_cache_append_f32_to_fp8,
                kv_cache_append_bf16_to_fp8,
                paged_gqa_attention_f32_bf16,
                paged_gqa_attention_bf16_bf16,
                paged_gqa_attention_f32_fp8,
                paged_gqa_attention_bf16_fp8,
                embed_lookup_f32,
                embed_lookup_bf16,
                embed_lookup_bf16_to_f32,
                softmax_f32,
                softmax_bf16,
                argmax_f32,
                argmax_bf16,
                add_bias_f32,
                add_bias_bf16,
                stamp_globaltimer_u64,
                wide_residual_step_fn,
                wide_residual_step_abl4_fn,
                wide_residual_step_prefill_fused_fn,
                wide_residual_step_abl4_prefill_fused_fn,
                dequant_mxfp8_tile_to_bf16_fn,
                dequant_mxfp8_pair_tile_to_bf16_fn,
                f32_to_bf16_vec_fn,
                copy_tile_strided_f32_fn,
                copy_tile_strided_bf16_fn,
                mxfp8_decode_gemv_general_fn,
                mxfp4_moe_grouped_gemv_general_fn,
                mxfp4_moe_prefill_grouped_gemm_general_fn,
                mxfp4_moe_prefill_tc16_general_fn,
                mx_sample_logits_top64_f32_fn,
                gdp_conv_prep_fn,
                gdp_conv_prep_prompt_fn,
                gdp_conv_state_update_fn,
                gdp_scan_fn,
                gdp_gram_fn,
                gdp_scan_prompt_fn,
                gdp_gate_norm_fn,
                layernorm_f32_fn,
                sdsa_kv_store_fn,
                sdsa_idx_prepare_fn,
                sdsa_idx_scores_fn,
                sdsa_idx_topk_fn,
                sdsa_idx_topk_chunk_reg8k_fn,
                sdsa_idx_topk_chunk_fn,
                sdsa_idx_topk_group_fn,
                sdsa_idx_topk_merge_fn,
                sdsa_attend_fn,
                sdsa_attend_grouped4_fn,
                sdsa_attend_grouped4_splitk_fn,
                sdsa_attend_splitk_reduce_fn,
                moe_router_sigmoid_top10_fn,
                moe_router_sigmoid_top10_w32_fn,
                moe_ring_fn,
                moe_merge_fn,
                moe_group_hot_small_fn,
                relu2_q8_1_fn,
                latent_combine_fn,
                abl4_full_rxr_rows_fn,
                lora_apply_gemv_fn,
                embed_gather_dev_bf16_fn,
                embed_gather_dev_bf16_to_f32_fn,
                embed_gather_dev_f32_fn,
                l2_discard_fn,
                mxfp8_quantize_x_q8_1_fn,
                mxfp8_pair_layout_pack_fn,
                mxfp8_pair_decode_gemv_f32_fn,
                moe_router_early_3072_bf16_g2_fn,
                moe_router_early_general_bf16_fn,
                moe_router_latent_top10_3072_fn,
                moe_router_latent_top10_general_fn,
                moe_plan_q8_1_fn,
                mxfp4_moe_up_q8_1_pair24_fn,
                gdp_commit_2d_fn,
                mxfp8_quantize_x_2term_fn,
                mxfp8_quantize_x_2term_relu2_fn,
                gdp_gate_norm_q2term_fn,
                wide_residual_step_abl4_q2term_fn,
                mxfp8_unpack_w_sfatom_fn,
                mxfp8_quantize_x_2term_sfatom_fn,
                mxfp8_decode_gemv_fn,
                mxfp8_decode_gemv_prequant_fn,
                mxfp8_decode_gemv_prequant_cpasync_r16_fn,
                mxfp8_decode_gemv_prequant_cpasync_r16_occ5_fn,
                mxfp8_decode_gemv_prequant_cpasync_r8_fn,
                mxfp8_subset_lm_head_block_argmax_fn,
                mxfp8_subset_argmax_reduce_fn,
                mxfp8_prefill_gemm_qmma_64x32_fn,
                mxfp8_prefill_gemm_qmma_128x64_fn,
                mxfp8_prefill_gemm_qmma_128x128_fn,
                mxfp4_quantize_x_3term_fn,
                mxfp4_moe_grouped_gemv_fn,
                mxfp4_moe_grouped_gemv_prequant_fn,
                mxfp4_moe_small_grouped_gemv_prequant_fn,
                mxfp4_moe_small_grouped_gemv_warp_prequant_fn,
                mxfp4_moe_prefill_grouped_gemm_fn,
                mxfp4_moe_prefill_grouped_gemm_prequant_fn,
                mxfp4_moe_prefill_gemm_pq_128x64_fn,
                mxfp4_moe_prefill_gemm_pq_64x64_fn,
                mxfp4_moe_prefill_gemm_pq_64x32_fn,
                sdsa_idx_scores_qmma_fn,
                sdsa_idx_scores_decode_qmma_fn,
                sdsa_idx_key_panels_slice_fn,
                sdsa_idx_query_panels_fn,
                sdsa_idx_panel_scores_fn,
                sdsa_idx_topk_running_sampled_fn,
                sdsa_attend_flash16_fn,
                gdp_gram_tf32_fn,
                gdp_scan_prompt_tf32_fn,
                mxfp8_decode_gemv_q8_1_w8_r16_fn,
                mxfp8_decode_gemv_q8_1_w16_r16_fn,
                mxfp8_decode_gemv_q8_1_w16_r8_fn,
                mxfp8_decode_gemv_q8_1_w32_r16_fn,
                mxfp8_decode_gemv_q8_1_w32_r8_fn,
                mxfp8_decode_gemv_f16tc_w8_r16_fn,
                mxfp8_decode_gemv_f16tc_w16_r16_fn,
                mxfp8_decode_gemv_f16tc_w16_r8_fn,
                mxfp8_decode_gemv_f16tc_w32_r16_fn,
                mxfp8_decode_gemv_f16tc_w32_r8_fn,
                mxfp8_decode_gemv_q8_1_paired_w8_r16_fn,
                mxfp8_decode_gemv_q8_1_paired_w16_r16_fn,
                mxfp8_decode_gemv_q8_1_paired_w32_r16_fn,
                mxfp8_decode_gemv_q8_1_relu2_q8_1_w8_fn,
                mxfp8_decode_gemv_q8_1_relu2_q8_1_w16_fn,
                mxfp8_pair_down_q8_1_fn,
                mxfp8_quantize_planes_f32_fn,
                mxfp8_quantize_planes_bf16_fn,
                gdp_gate_norm_planes_fn,
                mx8_dense_tma_fn,
                mx8_dense_tma_paired_fn,
                mx8_dense_tma_relu2_fn,
                mx8_dense_cpasync_fn,
                mx8_dense_cpasync_paired_fn,
                mx8_dense_cpasync_relu2_fn,
                mxfp4_w4a8_plan_blocks_fn,
                mxfp4_w4a8_moe_64_rm_gather_fn,
                mxfp4_w4a8_moe_64_rm_contig_fn,
                mxfp4_w4a8_moe_64_cm_gather_fn,
                mxfp4_w4a8_moe_64_cm_contig_fn,
                mxfp4_w4a8_moe_96_rm_gather_fn,
                mxfp4_w4a8_moe_96_rm_contig_fn,
                mxfp4_w4a8_moe_96_cm_gather_fn,
                mxfp4_w4a8_moe_96_cm_contig_fn,
                verify_e2m1x4_to_e4m3x4_fn,
                mx_head_proxy_pack_fn,
                mx_head_proxy_pack_subset_fn,
                mx_quantize_x_q8_1_and_reset_fn,
                mx_screen_p0_m1_w6_fn,
                mx_screen_p0_m1_w8_fn,
                mx_screen_p0_score_w6_fn,
                mx_screen_p0_score_w8_fn,
                mx_screen_exact_block_fn,
                mx_screen_final_reduce_fn,
                mx_vhead_score_2bit_w6_fn,
                mx_vhead_score_2bit_w8_fn,
                mx_vhead_rescore_exact_fn,
                mx_vhead_exact_fallback_fn,
                mx_vhead_argmax_cols_fn,
                nvfp4_blocks_to_planes_fn,
                nvfp4_quantize_act_decode_fn,
                nvfp4_decode_gemv_m1_fused_fn,
                nvfp4_decode_gemv_m1_splitk_fn,
                nvfp4_decode_m1_splitk_reduce_fn,
                nvfp4_decode_gemv_kernel_fn,
                nvfp4_swiglu_finish_fn,
                nvfp4_abl4_residual_epilogue_fn,
                nvfp4_quantize_act_prefill_fn,
                nvfp4_prefill_tma_2term_fn,
                nvfp4_prefill_tma_1term_fn,
                nvfp4_prefill_fallback_gemm_fn,
                hybrid_kv_append_fn,
                hybrid_decode_nvfp4_2kv128_chunks_fn,
                hybrid_decode_general_chunks_128_fn,
                hybrid_decode_general_chunks_256_fn,
                hybrid_decode_attn_merge_fn,
                hybrid_prompt_attn_128_fn,
                hybrid_prompt_attn_256_fn,
                dflash2_dyn_conv2_fn,
                dflash2_window_gather_fn,
                dflash2_prepare_block_inputs_fn,
                dflash2_gather_draft_rows_fn,
                dflash2_qk_prep_fn,
                dflash2_block_attn_128_fn,
                dflash2_block_attn_256_fn,
                qwen4_moe_router_top8_fn,
                qwen4_moe_router_softmax_top8_fn,
                qwen4_moe_group_decode_fn,
                qwen4_stq_moe_prep_gu_fn,
                qwen4_stq_moe_gu_t8_fn,
                qwen4_stq_moe_swiglu_prep_down_fn,
                qwen4_stq_moe_down_t8_fn,
                qwen4_stq_moe_down_out_fn,
                qwen4_moe_combine_abl_grwrite_fn,
                qwen4_moe_build_prefill_plan_fn,
                qwen4_stq_prefill_prep_gu_fn,
                qwen4_stq_prefill_swiglu_prep_down_fn,
                qwen4_stq_prefill_grouped_gemm_bm256_fn,
                qwen4_stq_prefill_grouped_gemm_bm128_fn,
                qwen4_stq_prefill_grouped_gemm_bm64_fn,
                qwen4_quantize_act_i8_k128_fn,
                qwen4_swiglu_quantize_i8_k128_fn,
                qwen4_i8_decode_gemv_m1_r1_fn,
                qwen4_i8_decode_gemv_m1_r4_fn,
                qwen4_i8_decode_gemv_m8_r4_fn,
                qwen4_i8_decode_gemv_multi_fn,
                qwen4_i8_decode_mma_m16_bn32_fn,
                qwen4_i8_prefill_tma_gemm_fn,
                qwen4_i8_fallback_gemm_fn,
                qwen4_embed_q8_0_fn,
                qwen4_q8_0_gemv_fn,
                qwen4_bf16_gemv_fn,
                qwen4_bf16_gemm_prefill_fn,
                qwen4_hc_rms_norm_fn,
                qwen4_hc_down_inject_decode_fn,
                qwen4_hc_down_inject_splitk_part_fn,
                qwen4_hc_down_inject_splitk_reduce_fn,
                qwen4_hc_up_mix_decode_fn,
                qwen4_hc_fp8_gemm_prefill_fn,
                qwen4_hc_fp8_down_gemm_bn16_fn,
                qwen4_hc_fp8_down_splitk_part_fn,
                qwen4_hc_fp8_down_splitk_reduce_fn,
                qwen4_hc_fp8_up_fused_prefill_fn,
                qwen4_hc_inject_scale_prefill_fn,
                qwen4_hc_write_abl_fn,
                qwen4_ple_ngram_gather_iq4nl_fn,
                qwen4_ple_gate_conv_add_fn,
                qwen4_gdn_conv_l2_prep_fn,
                qwen4_gdn_conv_l2_parallel_fn,
                qwen4_gdn_conv_save_hist_fn,
                qwen4_gdn_alpha_beta_fn,
                qwen4_gdn_alpha_beta_prefill_fn,
                qwen4_gdn_scan_prefill_fn,
                qwen4_gdn_scan_col8_fn,
                qwen4_gdn_rms_gate_fn,
                qwen4_qsa_prep_kv_append_fn,
                qwen4_qsa_indexer_prep_and_pool4_fn,
                qwen4_qsa_indexer_block_scores_fn,
                qwen4_qsa_indexer_block_scores_q16_fn,
                qwen4_qsa_select_top_blocks_fn,
                qwen4_qsa_indexed_int8_attn_256_fn,
                qwen4_logprob_topk16_fn,
                qwen4_logprob_topk16_part_fn,
                qwen4_logprob_topk16_reduce_fn,
                qwen4_dflash2_candidate_path_fn,
            })
        })();

        if result.is_err() {
            unsafe {
                if let Some(m) = sm120_qwen4_module {
                    let _ = (rt.api.cu_module_unload)(m);
                }
                if let Some(m) = sm120_dflash2_module {
                    let _ = (rt.api.cu_module_unload)(m);
                }
                if let Some(m) = sm120_farkv_module {
                    let _ = (rt.api.cu_module_unload)(m);
                }
                if let Some(m) = sm120_nvfp4_module {
                    let _ = (rt.api.cu_module_unload)(m);
                }
                if let Some(m) = sm120_prefill_module {
                    let _ = (rt.api.cu_module_unload)(m);
                }
                if let Some(m) = mistral5_mma_module {
                    let _ = (rt.api.cu_module_unload)(m);
                }
                let _ = (rt.api.cu_module_unload)(mistral5_general_module);
                if let Some(m) = mma_module {
                    let _ = (rt.api.cu_module_unload)(m);
                }
                let _ = (rt.api.cu_module_unload)(general_module);
            }
        }
        result
    }

    pub fn kernel_resource_stats(&self) -> Vec<(&'static str, i32, i32, i32)> {
        let mut out = Vec::new();
        let funcs: &[(&'static str, Option<CuFunction>)] = &[
            ("stamp_globaltimer_u64", Some(self.stamp_globaltimer_u64)),
            ("wide_residual_step", Some(self.wide_residual_step_fn)),
            (
                "paged_gqa_attention_f32_bf16",
                Some(self.paged_gqa_attention_f32_bf16),
            ),
            (
                "paged_gqa_attention_bf16_bf16",
                Some(self.paged_gqa_attention_bf16_bf16),
            ),
            (
                "paged_gqa_attention_f32_fp8",
                Some(self.paged_gqa_attention_f32_fp8),
            ),
            (
                "paged_gqa_attention_bf16_fp8",
                Some(self.paged_gqa_attention_bf16_fp8),
            ),
            (
                "wide_residual_step_abl4",
                Some(self.wide_residual_step_abl4_fn),
            ),
            (
                "wide_residual_step_prefill_fused",
                Some(self.wide_residual_step_prefill_fused_fn),
            ),
            (
                "wide_residual_step_abl4_prefill_fused",
                Some(self.wide_residual_step_abl4_prefill_fused_fn),
            ),
            ("latent_combine", Some(self.latent_combine_fn)),
            (
                "dequant_mxfp8_tile_to_bf16",
                Some(self.dequant_mxfp8_tile_to_bf16_fn),
            ),
            (
                "dequant_mxfp8_pair_tile_to_bf16",
                Some(self.dequant_mxfp8_pair_tile_to_bf16_fn),
            ),
            ("f32_to_bf16_vec", Some(self.f32_to_bf16_vec_fn)),
            ("copy_tile_strided_f32", Some(self.copy_tile_strided_f32_fn)),
            (
                "copy_tile_strided_bf16",
                Some(self.copy_tile_strided_bf16_fn),
            ),
            (
                "mxfp8_decode_gemv_general",
                Some(self.mxfp8_decode_gemv_general_fn),
            ),
            (
                "mxfp4_moe_grouped_gemv_general",
                Some(self.mxfp4_moe_grouped_gemv_general_fn),
            ),
            (
                "mxfp4_moe_prefill_grouped_gemm_general",
                Some(self.mxfp4_moe_prefill_grouped_gemm_general_fn),
            ),
            (
                "mxfp4_moe_prefill_tc16_general",
                Some(self.mxfp4_moe_prefill_tc16_general_fn),
            ),
            (
                "mx_sample_logits_top64_f32",
                Some(self.mx_sample_logits_top64_f32_fn),
            ),
            ("embed_gather_dev_bf16", Some(self.embed_gather_dev_bf16_fn)),
            (
                "embed_gather_dev_bf16_to_f32",
                Some(self.embed_gather_dev_bf16_to_f32_fn),
            ),
            ("embed_gather_dev_f32", Some(self.embed_gather_dev_f32_fn)),
            ("gdp_scan", Some(self.gdp_scan_fn)),
            ("gdp_gram", Some(self.gdp_gram_fn)),
            ("gdp_scan_prompt", Some(self.gdp_scan_prompt_fn)),
            ("gdp_gram_tf32", self.gdp_gram_tf32_fn),
            ("gdp_scan_prompt_tf32", self.gdp_scan_prompt_tf32_fn),
            ("sdsa_idx_scores", Some(self.sdsa_idx_scores_fn)),
            ("sdsa_idx_scores_qmma", self.sdsa_idx_scores_qmma_fn),
            (
                "sdsa_idx_scores_decode_qmma",
                self.sdsa_idx_scores_decode_qmma_fn,
            ),
            (
                "sdsa_idx_key_panels_slice",
                self.sdsa_idx_key_panels_slice_fn,
            ),
            ("sdsa_idx_query_panels", self.sdsa_idx_query_panels_fn),
            ("sdsa_idx_panel_scores", self.sdsa_idx_panel_scores_fn),
            (
                "sdsa_idx_topk_running_sampled",
                self.sdsa_idx_topk_running_sampled_fn,
            ),
            ("sdsa_idx_topk", Some(self.sdsa_idx_topk_fn)),
            (
                "sdsa_idx_topk_chunk_reg8k",
                Some(self.sdsa_idx_topk_chunk_reg8k_fn),
            ),
            ("sdsa_idx_topk_chunk", Some(self.sdsa_idx_topk_chunk_fn)),
            ("sdsa_idx_topk_group", Some(self.sdsa_idx_topk_group_fn)),
            ("sdsa_idx_topk_merge", Some(self.sdsa_idx_topk_merge_fn)),
            ("sdsa_attend", Some(self.sdsa_attend_fn)),
            ("sdsa_attend_grouped4", Some(self.sdsa_attend_grouped4_fn)),
            (
                "sdsa_attend_grouped4_splitk",
                Some(self.sdsa_attend_grouped4_splitk_fn),
            ),
            (
                "sdsa_attend_splitk_reduce",
                Some(self.sdsa_attend_splitk_reduce_fn),
            ),
            ("sdsa_attend_flash16", self.sdsa_attend_flash16_fn),
            (
                "moe_router_sigmoid_top10_w32",
                Some(self.moe_router_sigmoid_top10_w32_fn),
            ),
            ("mxfp8_quantize_x_2term", self.mxfp8_quantize_x_2term_fn),
            (
                "mxfp8_quantize_x_2term_relu2",
                self.mxfp8_quantize_x_2term_relu2_fn,
            ),
            ("gdp_gate_norm_q2term", self.gdp_gate_norm_q2term_fn),
            (
                "wide_residual_step_abl4_q2term",
                self.wide_residual_step_abl4_q2term_fn,
            ),
            ("mxfp8_unpack_w_sfatom", self.mxfp8_unpack_w_sfatom_fn),
            (
                "mxfp8_quantize_x_2term_sfatom",
                self.mxfp8_quantize_x_2term_sfatom_fn,
            ),
            ("mxfp8_decode_gemv", self.mxfp8_decode_gemv_fn),
            (
                "mxfp8_decode_gemv_prequant",
                self.mxfp8_decode_gemv_prequant_fn,
            ),
            (
                "mxfp8_decode_gemv_prequant_cpasync_r16",
                self.mxfp8_decode_gemv_prequant_cpasync_r16_fn,
            ),
            (
                "mxfp8_decode_gemv_prequant_cpasync_r16_occ5",
                self.mxfp8_decode_gemv_prequant_cpasync_r16_occ5_fn,
            ),
            (
                "mxfp8_decode_gemv_prequant_cpasync_r8",
                self.mxfp8_decode_gemv_prequant_cpasync_r8_fn,
            ),
            (
                "mxfp8_subset_lm_head_block_argmax",
                self.mxfp8_subset_lm_head_block_argmax_fn,
            ),
            (
                "mxfp8_subset_argmax_reduce",
                self.mxfp8_subset_argmax_reduce_fn,
            ),
            (
                "mxfp8_prefill_gemm_qmma_64x32",
                self.mxfp8_prefill_gemm_qmma_64x32_fn,
            ),
            (
                "mxfp8_prefill_gemm_qmma_128x64",
                self.mxfp8_prefill_gemm_qmma_128x64_fn,
            ),
            (
                "mxfp8_prefill_gemm_qmma_128x128",
                self.mxfp8_prefill_gemm_qmma_128x128_fn,
            ),
            ("mxfp4_quantize_x_3term", self.mxfp4_quantize_x_3term_fn),
            ("mxfp4_moe_grouped_gemv", self.mxfp4_moe_grouped_gemv_fn),
            (
                "mxfp4_moe_grouped_gemv_prequant",
                self.mxfp4_moe_grouped_gemv_prequant_fn,
            ),
            (
                "mxfp4_moe_prefill_grouped_gemm",
                self.mxfp4_moe_prefill_grouped_gemm_fn,
            ),
            (
                "mxfp4_moe_prefill_grouped_gemm_prequant",
                self.mxfp4_moe_prefill_grouped_gemm_prequant_fn,
            ),
            (
                "mxfp4_moe_prefill_gemm_pq_128x64",
                self.mxfp4_moe_prefill_gemm_pq_128x64_fn,
            ),
            (
                "mxfp4_moe_prefill_gemm_pq_64x64",
                self.mxfp4_moe_prefill_gemm_pq_64x64_fn,
            ),
            (
                "mxfp4_moe_prefill_gemm_pq_64x32",
                self.mxfp4_moe_prefill_gemm_pq_64x32_fn,
            ),
            (
                "moe_router_sigmoid_top10",
                Some(self.moe_router_sigmoid_top10_fn),
            ),
            ("gdp_conv_prep_prompt", Some(self.gdp_conv_prep_prompt_fn)),
            ("gdp_conv_state_update", Some(self.gdp_conv_state_update_fn)),
            (
                "mxfp8_quantize_planes_f32",
                self.mxfp8_quantize_planes_f32_fn,
            ),
            (
                "mxfp8_quantize_planes_bf16",
                self.mxfp8_quantize_planes_bf16_fn,
            ),
            ("gdp_gate_norm_planes", self.gdp_gate_norm_planes_fn),
            ("mx8_dense_tma", self.mx8_dense_tma_fn),
            ("mx8_dense_tma_paired", self.mx8_dense_tma_paired_fn),
            ("mx8_dense_tma_relu2", self.mx8_dense_tma_relu2_fn),
            ("mx8_dense_cpasync", self.mx8_dense_cpasync_fn),
            ("mx8_dense_cpasync_paired", self.mx8_dense_cpasync_paired_fn),
            ("mx8_dense_cpasync_relu2", self.mx8_dense_cpasync_relu2_fn),
            ("l2_discard_kernel", Some(self.l2_discard_fn)),
            (
                "mxfp8_quantize_x_q8_1_kernel",
                Some(self.mxfp8_quantize_x_q8_1_fn),
            ),
            (
                "mxfp8_pair_layout_pack_kernel",
                Some(self.mxfp8_pair_layout_pack_fn),
            ),
            (
                "mxfp8_pair_decode_gemv_f32_kernel",
                Some(self.mxfp8_pair_decode_gemv_f32_fn),
            ),
            (
                "moe_router_early_3072_bf16_g2",
                Some(self.moe_router_early_3072_bf16_g2_fn),
            ),
            (
                "moe_router_early_general_bf16",
                Some(self.moe_router_early_general_bf16_fn),
            ),
            (
                "moe_router_latent_top10_3072",
                Some(self.moe_router_latent_top10_3072_fn),
            ),
            (
                "moe_router_latent_top10_general",
                Some(self.moe_router_latent_top10_general_fn),
            ),
            ("moe_plan_q8_1_kernel", Some(self.moe_plan_q8_1_fn)),
            (
                "mxfp4_moe_up_q8_1_pair24_kernel",
                Some(self.mxfp4_moe_up_q8_1_pair24_fn),
            ),
            ("gdp_commit_2d_kernel", Some(self.gdp_commit_2d_fn)),
            (
                "mxfp8_decode_gemv_q8_1_w8_r16",
                self.mxfp8_decode_gemv_q8_1_w8_r16_fn,
            ),
            (
                "mxfp8_decode_gemv_f16tc_w8_r16",
                self.mxfp8_decode_gemv_f16tc_w8_r16_fn,
            ),
            (
                "mxfp8_decode_gemv_f16tc_w16_r16",
                self.mxfp8_decode_gemv_f16tc_w16_r16_fn,
            ),
            (
                "mxfp8_decode_gemv_f16tc_w16_r8",
                self.mxfp8_decode_gemv_f16tc_w16_r8_fn,
            ),
            (
                "mxfp8_decode_gemv_f16tc_w32_r16",
                self.mxfp8_decode_gemv_f16tc_w32_r16_fn,
            ),
            (
                "mxfp8_decode_gemv_f16tc_w32_r8",
                self.mxfp8_decode_gemv_f16tc_w32_r8_fn,
            ),
            (
                "mxfp8_decode_gemv_q8_1_w16_r16",
                self.mxfp8_decode_gemv_q8_1_w16_r16_fn,
            ),
            (
                "mxfp8_decode_gemv_q8_1_w16_r8",
                self.mxfp8_decode_gemv_q8_1_w16_r8_fn,
            ),
            (
                "mxfp8_decode_gemv_q8_1_w32_r16",
                self.mxfp8_decode_gemv_q8_1_w32_r16_fn,
            ),
            (
                "mxfp8_decode_gemv_q8_1_w32_r8",
                self.mxfp8_decode_gemv_q8_1_w32_r8_fn,
            ),
            (
                "mxfp8_decode_gemv_q8_1_paired_w8_r16",
                self.mxfp8_decode_gemv_q8_1_paired_w8_r16_fn,
            ),
            (
                "mxfp8_decode_gemv_q8_1_paired_w16_r16",
                self.mxfp8_decode_gemv_q8_1_paired_w16_r16_fn,
            ),
            (
                "mxfp8_decode_gemv_q8_1_paired_w32_r16",
                self.mxfp8_decode_gemv_q8_1_paired_w32_r16_fn,
            ),
            (
                "mxfp8_decode_gemv_q8_1_relu2_q8_1_w8",
                self.mxfp8_decode_gemv_q8_1_relu2_q8_1_w8_fn,
            ),
            (
                "mxfp8_decode_gemv_q8_1_relu2_q8_1_w16",
                self.mxfp8_decode_gemv_q8_1_relu2_q8_1_w16_fn,
            ),
            ("mxfp8_pair_down_q8_1_kernel", self.mxfp8_pair_down_q8_1_fn),
            ("mxfp4_w4a8_plan_blocks", self.mxfp4_w4a8_plan_blocks_fn),
            (
                "mxfp4_w4a8_moe_64_rm_gather",
                self.mxfp4_w4a8_moe_64_rm_gather_fn,
            ),
            (
                "mxfp4_w4a8_moe_64_rm_contig",
                self.mxfp4_w4a8_moe_64_rm_contig_fn,
            ),
            (
                "mxfp4_w4a8_moe_64_cm_gather",
                self.mxfp4_w4a8_moe_64_cm_gather_fn,
            ),
            (
                "mxfp4_w4a8_moe_64_cm_contig",
                self.mxfp4_w4a8_moe_64_cm_contig_fn,
            ),
            (
                "mxfp4_w4a8_moe_96_rm_gather",
                self.mxfp4_w4a8_moe_96_rm_gather_fn,
            ),
            (
                "mxfp4_w4a8_moe_96_rm_contig",
                self.mxfp4_w4a8_moe_96_rm_contig_fn,
            ),
            (
                "mxfp4_w4a8_moe_96_cm_gather",
                self.mxfp4_w4a8_moe_96_cm_gather_fn,
            ),
            (
                "mxfp4_w4a8_moe_96_cm_contig",
                self.mxfp4_w4a8_moe_96_cm_contig_fn,
            ),
            ("verify_e2m1x4_to_e4m3x4", self.verify_e2m1x4_to_e4m3x4_fn),
            ("mx_head_proxy_pack", self.mx_head_proxy_pack_fn),
            (
                "mx_head_proxy_pack_subset",
                self.mx_head_proxy_pack_subset_fn,
            ),
            (
                "mx_quantize_x_q8_1_and_reset",
                self.mx_quantize_x_q8_1_and_reset_fn,
            ),
            ("mx_screen_p0_m1_w6", self.mx_screen_p0_m1_w6_fn),
            ("mx_screen_p0_m1_w8", self.mx_screen_p0_m1_w8_fn),
            ("mx_screen_p0_score_w6", self.mx_screen_p0_score_w6_fn),
            ("mx_screen_p0_score_w8", self.mx_screen_p0_score_w8_fn),
            ("mx_screen_exact_block", self.mx_screen_exact_block_fn),
            ("mx_screen_final_reduce", self.mx_screen_final_reduce_fn),
            ("mx_vhead_score_2bit_w6", self.mx_vhead_score_2bit_w6_fn),
            ("mx_vhead_score_2bit_w8", self.mx_vhead_score_2bit_w8_fn),
            ("mx_vhead_rescore_exact", self.mx_vhead_rescore_exact_fn),
            ("mx_vhead_exact_fallback", self.mx_vhead_exact_fallback_fn),
            ("mx_vhead_argmax_cols", self.mx_vhead_argmax_cols_fn),
            ("nvfp4_blocks_to_planes", self.nvfp4_blocks_to_planes_fn),
            (
                "nvfp4_quantize_act_decode",
                self.nvfp4_quantize_act_decode_fn,
            ),
            (
                "nvfp4_decode_gemv_m1_fused",
                self.nvfp4_decode_gemv_m1_fused_fn,
            ),
            (
                "nvfp4_decode_gemv_m1_splitk",
                self.nvfp4_decode_gemv_m1_splitk_fn,
            ),
            (
                "nvfp4_decode_m1_splitk_reduce",
                self.nvfp4_decode_m1_splitk_reduce_fn,
            ),
            ("nvfp4_decode_gemv_kernel", self.nvfp4_decode_gemv_kernel_fn),
            ("nvfp4_swiglu_finish", self.nvfp4_swiglu_finish_fn),
            (
                "nvfp4_abl4_residual_epilogue",
                self.nvfp4_abl4_residual_epilogue_fn,
            ),
            (
                "nvfp4_quantize_act_prefill",
                self.nvfp4_quantize_act_prefill_fn,
            ),
            ("nvfp4_prefill_tma_2term", self.nvfp4_prefill_tma_2term_fn),
            ("nvfp4_prefill_tma_1term", self.nvfp4_prefill_tma_1term_fn),
            (
                "nvfp4_prefill_fallback_gemm",
                self.nvfp4_prefill_fallback_gemm_fn,
            ),
            ("hybrid_kv_append", self.hybrid_kv_append_fn),
            (
                "hybrid_decode_nvfp4_2kv128_chunks",
                self.hybrid_decode_nvfp4_2kv128_chunks_fn,
            ),
            (
                "hybrid_decode_general_chunks_128",
                self.hybrid_decode_general_chunks_128_fn,
            ),
            (
                "hybrid_decode_general_chunks_256",
                self.hybrid_decode_general_chunks_256_fn,
            ),
            ("hybrid_decode_attn_merge", self.hybrid_decode_attn_merge_fn),
            ("hybrid_prompt_attn_128", self.hybrid_prompt_attn_128_fn),
            ("hybrid_prompt_attn_256", self.hybrid_prompt_attn_256_fn),
            ("dflash2_dyn_conv2", self.dflash2_dyn_conv2_fn),
            ("dflash2_window_gather", self.dflash2_window_gather_fn),
            (
                "dflash2_prepare_block_inputs",
                self.dflash2_prepare_block_inputs_fn,
            ),
            (
                "dflash2_gather_draft_rows",
                self.dflash2_gather_draft_rows_fn,
            ),
            ("dflash2_qk_prep", self.dflash2_qk_prep_fn),
            ("dflash2_block_attn_128", self.dflash2_block_attn_128_fn),
            ("dflash2_block_attn_256", self.dflash2_block_attn_256_fn),
        ];
        for &(name, fopt) in funcs {
            if let Some(f) = fopt {
                let mut regs = 0i32;
                let mut local = 0i32;
                let mut smem = 0i32;
                unsafe {
                    let _ = (self.rt.api.cu_func_get_attribute)(&mut regs, 4, f);
                    let _ = (self.rt.api.cu_func_get_attribute)(&mut local, 3, f);
                    let _ = (self.rt.api.cu_func_get_attribute)(&mut smem, 1, f);
                }
                out.push((name, regs, local, smem));
            }
        }
        out
    }

    pub fn rmsnorm(&self, stream: CuStream, mut p: RmsNormParams) -> Result<(), CudaError> {
        if p.rows == 0 || p.hidden_size == 0 {
            return Ok(());
        }
        if p.abl_rank > 64 {
            return Err(CudaError::InvalidArg(format!(
                "abl_rank {} exceeds max 64",
                p.abl_rank
            )));
        }
        let func = match p.dtype {
            DType::F32 => self.rmsnorm_f32,
            DType::Bf16 => self.rmsnorm_bf16,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "rmsnorm unsupported dtype {other:?}"
                )));
            }
        };
        let mut pdl = u32::from(p.enable_pdl);
        let smem = if p.hidden_size <= 8192 {
            p.hidden_size * 4
        } else {
            0
        };
        let mut args: [*mut c_void; 12] = [
            &mut p.x as *mut CuDevicePtr as *mut c_void,
            &mut p.weight as *mut CuDevicePtr as *mut c_void,
            &mut p.out as *mut CuDevicePtr as *mut c_void,
            &mut p.residual_in as *mut CuDevicePtr as *mut c_void,
            &mut p.residual_out as *mut CuDevicePtr as *mut c_void,
            &mut p.abl_u as *mut CuDevicePtr as *mut c_void,
            &mut p.abl_scales as *mut CuDevicePtr as *mut c_void,
            &mut p.rows as *mut u32 as *mut c_void,
            &mut p.hidden_size as *mut u32 as *mut c_void,
            &mut p.abl_rank as *mut u32 as *mut c_void,
            &mut p.eps as *mut f32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([p.rows, 1, 1], [256, 1, 1], smem, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn rope_inplace(&self, stream: CuStream, mut p: RopeParams) -> Result<(), CudaError> {
        if p.num_tokens == 0 || p.rotary_dim == 0 {
            return Ok(());
        }
        if !p.rotary_dim.is_multiple_of(2) || p.rotary_dim > p.head_dim {
            return Err(CudaError::InvalidArg(format!(
                "invalid rotary_dim={} head_dim={}",
                p.rotary_dim, p.head_dim
            )));
        }
        let func = match p.dtype {
            DType::F32 => self.rope_inplace_f32,
            DType::Bf16 => self.rope_inplace_bf16,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "rope_inplace unsupported dtype {other:?}"
                )));
            }
        };
        let total_heads = p.num_q_heads + if p.k != 0 { p.num_kv_heads } else { 0 };
        if total_heads == 0 {
            return Ok(());
        }
        let mut interleaved = u32::from(p.interleaved);
        let mut pdl = u32::from(p.enable_pdl);
        let block_x = (p.rotary_dim / 2)
            .clamp(32, 256)
            .next_power_of_two()
            .min(256);
        let mut args: [*mut c_void; 12] = [
            &mut p.q as *mut CuDevicePtr as *mut c_void,
            &mut p.k as *mut CuDevicePtr as *mut c_void,
            &mut p.positions as *mut CuDevicePtr as *mut c_void,
            &mut p.num_tokens as *mut u32 as *mut c_void,
            &mut p.num_q_heads as *mut u32 as *mut c_void,
            &mut p.num_kv_heads as *mut u32 as *mut c_void,
            &mut p.head_dim as *mut u32 as *mut c_void,
            &mut p.rotary_dim as *mut u32 as *mut c_void,
            &mut p.pos_offset as *mut i32 as *mut c_void,
            &mut p.rope_theta as *mut f32 as *mut c_void,
            &mut interleaved as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new(
            [p.num_tokens, total_heads, 1],
            [block_x, 1, 1],
            0,
            p.enable_pdl,
        );
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn swiglu(&self, stream: CuStream, mut p: SwigluParams) -> Result<(), CudaError> {
        if p.n == 0 {
            return Ok(());
        }
        let func = match p.dtype {
            DType::F32 => self.swiglu_f32,
            DType::Bf16 => self.swiglu_bf16,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "swiglu unsupported dtype {other:?}"
                )));
            }
        };
        let mut pdl = u32::from(p.enable_pdl);
        let grid_x = p.n.div_ceil(256).min(65535);
        let mut args: [*mut c_void; 5] = [
            &mut p.gate as *mut CuDevicePtr as *mut c_void,
            &mut p.up as *mut CuDevicePtr as *mut c_void,
            &mut p.out as *mut CuDevicePtr as *mut c_void,
            &mut p.n as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([grid_x, 1, 1], [256, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn decode_gemv(&self, stream: CuStream, mut p: DecodeGemvParams) -> Result<(), CudaError> {
        if p.m == 0 || p.n == 0 || p.k == 0 {
            return Ok(());
        }
        if p.m > 4 {
            return Err(CudaError::InvalidArg(format!(
                "decode_gemv expects M in 1..=4, got {}",
                p.m
            )));
        }
        let mut pdl = u32::from(p.enable_pdl);
        let mut args: [*mut c_void; 7] = [
            &mut p.x as *mut CuDevicePtr as *mut c_void,
            &mut p.w as *mut CuDevicePtr as *mut c_void,
            &mut p.y as *mut CuDevicePtr as *mut c_void,
            &mut p.m as *mut u32 as *mut c_void,
            &mut p.n as *mut u32 as *mut c_void,
            &mut p.k as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        match (p.weight_dtype, p.out_dtype) {
            (DType::Bf16, DType::F32) => {
                let grid_x = p.n.div_ceil(4);
                let cfg = PdlLaunchConfig::new([grid_x, 1, 1], [128, 1, 1], 0, p.enable_pdl);
                unsafe { cfg.launch(&self.rt, self.decode_gemv_bf16_f32, stream, &mut args) }
            }
            (DType::Bf16, DType::Bf16) => {
                let grid_x = p.n.div_ceil(4);
                let cfg = PdlLaunchConfig::new([grid_x, 1, 1], [128, 1, 1], 0, p.enable_pdl);
                unsafe { cfg.launch(&self.rt, self.decode_gemv_bf16_bf16, stream, &mut args) }
            }
            (DType::Q8_0, DType::F32) => {
                if !p.k.is_multiple_of(32) {
                    return Err(CudaError::InvalidArg(format!(
                        "Q8_0 K={} must be multiple of 32",
                        p.k
                    )));
                }
                let grid_x = p.n.div_ceil(4);
                let cfg = PdlLaunchConfig::new([grid_x, 1, 1], [128, 1, 1], 0, p.enable_pdl);
                unsafe { cfg.launch(&self.rt, self.decode_gemv_q8_0_f32, stream, &mut args) }
            }
            (DType::MxFp4, DType::F32) => {
                if !p.k.is_multiple_of(32) {
                    return Err(CudaError::InvalidArg(format!(
                        "MXFP4 K={} must be multiple of 32",
                        p.k
                    )));
                }
                let func = self.decode_gemv_mxfp4_mma_f32.ok_or_else(|| {
                    CudaError::Unsupported("MXFP4 m16n8k64.mxf4 requires SM120".to_string())
                })?;
                let grid_x = p.n.div_ceil(16);
                let cfg = PdlLaunchConfig::new([grid_x, 1, 1], [128, 1, 1], 0, p.enable_pdl);
                unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
            }
            (wd, od) => Err(CudaError::Unsupported(format!(
                "decode_gemv unsupported weight={wd:?} out={od:?}"
            ))),
        }
    }

    pub fn decode_gemv_fp8(
        &self,
        stream: CuStream,
        mut p: DecodeGemvFp8Params,
    ) -> Result<(), CudaError> {
        if p.m == 0 || p.n == 0 || p.k == 0 {
            return Ok(());
        }
        if p.m > 4 {
            return Err(CudaError::InvalidArg(format!(
                "decode_gemv_fp8 expects M in 1..=4, got {}",
                p.m
            )));
        }
        let func = self.decode_gemv_fp8_qmma_f32.ok_or_else(|| {
            CudaError::Unsupported("FP8 QMMA.SF.16832.F32 requires SM120".to_string())
        })?;
        let mut pdl = u32::from(p.enable_pdl);
        let grid_x = p.n.div_ceil(16);
        let mut args: [*mut c_void; 8] = [
            &mut p.x as *mut CuDevicePtr as *mut c_void,
            &mut p.w as *mut CuDevicePtr as *mut c_void,
            &mut p.y as *mut CuDevicePtr as *mut c_void,
            &mut p.m as *mut u32 as *mut c_void,
            &mut p.n as *mut u32 as *mut c_void,
            &mut p.k as *mut u32 as *mut c_void,
            &mut p.scale as *mut f32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([grid_x, 1, 1], [128, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn decode_gemv_mxfp4_quantized(
        &self,
        stream: CuStream,
        mut p: DecodeGemvMxfp4QuantParams,
    ) -> Result<(), CudaError> {
        if p.m == 0 || p.n == 0 || p.k == 0 {
            return Ok(());
        }
        if p.m > 4 || !p.k.is_multiple_of(32) {
            return Err(CudaError::InvalidArg(format!(
                "invalid mxfp4 quantized args m={} k={}",
                p.m, p.k
            )));
        }
        let func = self.decode_gemv_mxfp4_quant_mma_f32.ok_or_else(|| {
            CudaError::Unsupported("MXFP4 m16n8k64.mxf4 requires SM120".to_string())
        })?;
        let mut pdl = u32::from(p.enable_pdl);
        let grid_x = p.n.div_ceil(16);
        let mut args: [*mut c_void; 7] = [
            &mut p.x as *mut CuDevicePtr as *mut c_void,
            &mut p.w as *mut CuDevicePtr as *mut c_void,
            &mut p.y as *mut CuDevicePtr as *mut c_void,
            &mut p.m as *mut u32 as *mut c_void,
            &mut p.n as *mut u32 as *mut c_void,
            &mut p.k as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([grid_x, 1, 1], [128, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn kv_cache_append(
        &self,
        stream: CuStream,
        mut p: KvAppendParams,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 || p.num_kv_heads == 0 || p.head_dim == 0 {
            return Ok(());
        }
        let block_x = p.head_dim.clamp(32, 256).next_power_of_two().min(256);
        let grid = [p.num_tokens, p.num_kv_heads, 1];
        match (p.in_dtype, p.cache_dtype) {
            (DType::F32, DType::Bf16) => {
                let mut args: [*mut c_void; 10] = [
                    &mut p.k_in as *mut CuDevicePtr as *mut c_void,
                    &mut p.v_in as *mut CuDevicePtr as *mut c_void,
                    &mut p.k_cache as *mut CuDevicePtr as *mut c_void,
                    &mut p.v_cache as *mut CuDevicePtr as *mut c_void,
                    &mut p.block_table as *mut CuDevicePtr as *mut c_void,
                    &mut p.num_tokens as *mut u32 as *mut c_void,
                    &mut p.num_kv_heads as *mut u32 as *mut c_void,
                    &mut p.head_dim as *mut u32 as *mut c_void,
                    &mut p.page_size as *mut u32 as *mut c_void,
                    &mut p.start_pos as *mut u32 as *mut c_void,
                ];
                let cfg = PdlLaunchConfig::new(grid, [block_x, 1, 1], 0, false);
                unsafe {
                    cfg.launch(
                        &self.rt,
                        self.kv_cache_append_f32_to_bf16,
                        stream,
                        &mut args,
                    )
                }
            }
            (DType::Bf16, DType::Bf16) => {
                let mut args: [*mut c_void; 10] = [
                    &mut p.k_in as *mut CuDevicePtr as *mut c_void,
                    &mut p.v_in as *mut CuDevicePtr as *mut c_void,
                    &mut p.k_cache as *mut CuDevicePtr as *mut c_void,
                    &mut p.v_cache as *mut CuDevicePtr as *mut c_void,
                    &mut p.block_table as *mut CuDevicePtr as *mut c_void,
                    &mut p.num_tokens as *mut u32 as *mut c_void,
                    &mut p.num_kv_heads as *mut u32 as *mut c_void,
                    &mut p.head_dim as *mut u32 as *mut c_void,
                    &mut p.page_size as *mut u32 as *mut c_void,
                    &mut p.start_pos as *mut u32 as *mut c_void,
                ];
                let cfg = PdlLaunchConfig::new(grid, [block_x, 1, 1], 0, false);
                unsafe {
                    cfg.launch(
                        &self.rt,
                        self.kv_cache_append_bf16_to_bf16,
                        stream,
                        &mut args,
                    )
                }
            }
            (DType::F32, DType::Fp8E4m3) => {
                let mut inv_k = 1.0f32 / p.k_scale;
                let mut inv_v = 1.0f32 / p.v_scale;
                let mut args: [*mut c_void; 12] = [
                    &mut p.k_in as *mut CuDevicePtr as *mut c_void,
                    &mut p.v_in as *mut CuDevicePtr as *mut c_void,
                    &mut p.k_cache as *mut CuDevicePtr as *mut c_void,
                    &mut p.v_cache as *mut CuDevicePtr as *mut c_void,
                    &mut p.block_table as *mut CuDevicePtr as *mut c_void,
                    &mut p.num_tokens as *mut u32 as *mut c_void,
                    &mut p.num_kv_heads as *mut u32 as *mut c_void,
                    &mut p.head_dim as *mut u32 as *mut c_void,
                    &mut p.page_size as *mut u32 as *mut c_void,
                    &mut p.start_pos as *mut u32 as *mut c_void,
                    &mut inv_k as *mut f32 as *mut c_void,
                    &mut inv_v as *mut f32 as *mut c_void,
                ];
                let cfg = PdlLaunchConfig::new(grid, [block_x, 1, 1], 0, false);
                unsafe { cfg.launch(&self.rt, self.kv_cache_append_f32_to_fp8, stream, &mut args) }
            }
            (DType::Bf16, DType::Fp8E4m3) => {
                let mut inv_k = 1.0f32 / p.k_scale;
                let mut inv_v = 1.0f32 / p.v_scale;
                let mut args: [*mut c_void; 12] = [
                    &mut p.k_in as *mut CuDevicePtr as *mut c_void,
                    &mut p.v_in as *mut CuDevicePtr as *mut c_void,
                    &mut p.k_cache as *mut CuDevicePtr as *mut c_void,
                    &mut p.v_cache as *mut CuDevicePtr as *mut c_void,
                    &mut p.block_table as *mut CuDevicePtr as *mut c_void,
                    &mut p.num_tokens as *mut u32 as *mut c_void,
                    &mut p.num_kv_heads as *mut u32 as *mut c_void,
                    &mut p.head_dim as *mut u32 as *mut c_void,
                    &mut p.page_size as *mut u32 as *mut c_void,
                    &mut p.start_pos as *mut u32 as *mut c_void,
                    &mut inv_k as *mut f32 as *mut c_void,
                    &mut inv_v as *mut f32 as *mut c_void,
                ];
                let cfg = PdlLaunchConfig::new(grid, [block_x, 1, 1], 0, false);
                unsafe {
                    cfg.launch(
                        &self.rt,
                        self.kv_cache_append_bf16_to_fp8,
                        stream,
                        &mut args,
                    )
                }
            }
            (id, cd) => Err(CudaError::Unsupported(format!(
                "kv_cache_append unsupported in={id:?} cache={cd:?}"
            ))),
        }
    }

    pub fn paged_gqa_attention(
        &self,
        stream: CuStream,
        mut p: PagedAttentionParams,
    ) -> Result<(), CudaError> {
        if p.q_len == 0 || p.num_q_heads == 0 || p.head_dim == 0 {
            return Ok(());
        }
        if p.num_kv_heads == 0 || !p.num_q_heads.is_multiple_of(p.num_kv_heads) {
            return Err(CudaError::InvalidArg(format!(
                "invalid GQA heads q={} kv={}",
                p.num_q_heads, p.num_kv_heads
            )));
        }
        if p.head_dim > 256 {
            return Err(CudaError::InvalidArg(format!(
                "head_dim {} exceeds 256",
                p.head_dim
            )));
        }
        let mut causal = u32::from(p.causal);
        let mut pdl = u32::from(p.enable_pdl);
        let cfg = PdlLaunchConfig::new([p.num_q_heads, p.q_len, 1], [128, 1, 1], 0, p.enable_pdl);
        match (p.qo_dtype, p.kv_dtype) {
            (DType::F32, DType::Bf16) => {
                let mut args: [*mut c_void; 16] = [
                    &mut p.q as *mut CuDevicePtr as *mut c_void,
                    &mut p.k_cache as *mut CuDevicePtr as *mut c_void,
                    &mut p.v_cache as *mut CuDevicePtr as *mut c_void,
                    &mut p.block_table as *mut CuDevicePtr as *mut c_void,
                    &mut p.out as *mut CuDevicePtr as *mut c_void,
                    &mut p.q_len as *mut u32 as *mut c_void,
                    &mut p.past_len as *mut u32 as *mut c_void,
                    &mut p.total_kv_len as *mut u32 as *mut c_void,
                    &mut p.num_q_heads as *mut u32 as *mut c_void,
                    &mut p.num_kv_heads as *mut u32 as *mut c_void,
                    &mut p.head_dim as *mut u32 as *mut c_void,
                    &mut p.page_size as *mut u32 as *mut c_void,
                    &mut p.scale as *mut f32 as *mut c_void,
                    &mut causal as *mut u32 as *mut c_void,
                    &mut p.sliding_window as *mut u32 as *mut c_void,
                    &mut pdl as *mut u32 as *mut c_void,
                ];
                unsafe {
                    cfg.launch(
                        &self.rt,
                        self.paged_gqa_attention_f32_bf16,
                        stream,
                        &mut args,
                    )
                }
            }
            (DType::Bf16, DType::Bf16) => {
                let mut args: [*mut c_void; 16] = [
                    &mut p.q as *mut CuDevicePtr as *mut c_void,
                    &mut p.k_cache as *mut CuDevicePtr as *mut c_void,
                    &mut p.v_cache as *mut CuDevicePtr as *mut c_void,
                    &mut p.block_table as *mut CuDevicePtr as *mut c_void,
                    &mut p.out as *mut CuDevicePtr as *mut c_void,
                    &mut p.q_len as *mut u32 as *mut c_void,
                    &mut p.past_len as *mut u32 as *mut c_void,
                    &mut p.total_kv_len as *mut u32 as *mut c_void,
                    &mut p.num_q_heads as *mut u32 as *mut c_void,
                    &mut p.num_kv_heads as *mut u32 as *mut c_void,
                    &mut p.head_dim as *mut u32 as *mut c_void,
                    &mut p.page_size as *mut u32 as *mut c_void,
                    &mut p.scale as *mut f32 as *mut c_void,
                    &mut causal as *mut u32 as *mut c_void,
                    &mut p.sliding_window as *mut u32 as *mut c_void,
                    &mut pdl as *mut u32 as *mut c_void,
                ];
                unsafe {
                    cfg.launch(
                        &self.rt,
                        self.paged_gqa_attention_bf16_bf16,
                        stream,
                        &mut args,
                    )
                }
            }
            (DType::F32, DType::Fp8E4m3) => {
                let mut args: [*mut c_void; 18] = [
                    &mut p.q as *mut CuDevicePtr as *mut c_void,
                    &mut p.k_cache as *mut CuDevicePtr as *mut c_void,
                    &mut p.v_cache as *mut CuDevicePtr as *mut c_void,
                    &mut p.block_table as *mut CuDevicePtr as *mut c_void,
                    &mut p.out as *mut CuDevicePtr as *mut c_void,
                    &mut p.q_len as *mut u32 as *mut c_void,
                    &mut p.past_len as *mut u32 as *mut c_void,
                    &mut p.total_kv_len as *mut u32 as *mut c_void,
                    &mut p.num_q_heads as *mut u32 as *mut c_void,
                    &mut p.num_kv_heads as *mut u32 as *mut c_void,
                    &mut p.head_dim as *mut u32 as *mut c_void,
                    &mut p.page_size as *mut u32 as *mut c_void,
                    &mut p.scale as *mut f32 as *mut c_void,
                    &mut p.k_scale as *mut f32 as *mut c_void,
                    &mut p.v_scale as *mut f32 as *mut c_void,
                    &mut causal as *mut u32 as *mut c_void,
                    &mut p.sliding_window as *mut u32 as *mut c_void,
                    &mut pdl as *mut u32 as *mut c_void,
                ];
                unsafe {
                    cfg.launch(
                        &self.rt,
                        self.paged_gqa_attention_f32_fp8,
                        stream,
                        &mut args,
                    )
                }
            }
            (DType::Bf16, DType::Fp8E4m3) => {
                let mut args: [*mut c_void; 18] = [
                    &mut p.q as *mut CuDevicePtr as *mut c_void,
                    &mut p.k_cache as *mut CuDevicePtr as *mut c_void,
                    &mut p.v_cache as *mut CuDevicePtr as *mut c_void,
                    &mut p.block_table as *mut CuDevicePtr as *mut c_void,
                    &mut p.out as *mut CuDevicePtr as *mut c_void,
                    &mut p.q_len as *mut u32 as *mut c_void,
                    &mut p.past_len as *mut u32 as *mut c_void,
                    &mut p.total_kv_len as *mut u32 as *mut c_void,
                    &mut p.num_q_heads as *mut u32 as *mut c_void,
                    &mut p.num_kv_heads as *mut u32 as *mut c_void,
                    &mut p.head_dim as *mut u32 as *mut c_void,
                    &mut p.page_size as *mut u32 as *mut c_void,
                    &mut p.scale as *mut f32 as *mut c_void,
                    &mut p.k_scale as *mut f32 as *mut c_void,
                    &mut p.v_scale as *mut f32 as *mut c_void,
                    &mut causal as *mut u32 as *mut c_void,
                    &mut p.sliding_window as *mut u32 as *mut c_void,
                    &mut pdl as *mut u32 as *mut c_void,
                ];
                unsafe {
                    cfg.launch(
                        &self.rt,
                        self.paged_gqa_attention_bf16_fp8,
                        stream,
                        &mut args,
                    )
                }
            }
            (qo, kv) => Err(CudaError::Unsupported(format!(
                "paged_gqa_attention unsupported qo={qo:?} kv={kv:?}"
            ))),
        }
    }

    pub fn embed_lookup(
        &self,
        stream: CuStream,
        mut p: EmbedLookupParams,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 || p.hidden_size == 0 {
            return Ok(());
        }
        let func = match (p.table_dtype, p.out_dtype) {
            (DType::F32, DType::F32) => self.embed_lookup_f32,
            (DType::Bf16, DType::Bf16) => self.embed_lookup_bf16,
            (DType::Bf16, DType::F32) => self.embed_lookup_bf16_to_f32,
            (td, od) => {
                return Err(CudaError::Unsupported(format!(
                    "embed_lookup unsupported table={td:?} out={od:?}"
                )));
            }
        };
        let grid_y = p.hidden_size.div_ceil(256);
        let mut args: [*mut c_void; 6] = [
            &mut p.table as *mut CuDevicePtr as *mut c_void,
            &mut p.token_ids as *mut CuDevicePtr as *mut c_void,
            &mut p.out as *mut CuDevicePtr as *mut c_void,
            &mut p.num_tokens as *mut u32 as *mut c_void,
            &mut p.hidden_size as *mut u32 as *mut c_void,
            &mut p.vocab_size as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([p.num_tokens, grid_y, 1], [256, 1, 1], 0, false);
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn softmax(&self, stream: CuStream, mut p: SoftmaxParams) -> Result<(), CudaError> {
        if p.rows == 0 || p.cols == 0 {
            return Ok(());
        }
        let func = match p.dtype {
            DType::F32 => self.softmax_f32,
            DType::Bf16 => self.softmax_bf16,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "softmax unsupported dtype {other:?}"
                )));
            }
        };
        let mut pdl = u32::from(p.enable_pdl);
        let mut args: [*mut c_void; 5] = [
            &mut p.input as *mut CuDevicePtr as *mut c_void,
            &mut p.output as *mut CuDevicePtr as *mut c_void,
            &mut p.rows as *mut u32 as *mut c_void,
            &mut p.cols as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([p.rows, 1, 1], [256, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn argmax(&self, stream: CuStream, mut p: ArgmaxParams) -> Result<(), CudaError> {
        if p.rows == 0 || p.cols == 0 {
            return Ok(());
        }
        let func = match p.dtype {
            DType::F32 => self.argmax_f32,
            DType::Bf16 => self.argmax_bf16,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "argmax unsupported dtype {other:?}"
                )));
            }
        };
        let mut args: [*mut c_void; 5] = [
            &mut p.logits as *mut CuDevicePtr as *mut c_void,
            &mut p.out_idx as *mut CuDevicePtr as *mut c_void,
            &mut p.out_val as *mut CuDevicePtr as *mut c_void,
            &mut p.rows as *mut u32 as *mut c_void,
            &mut p.cols as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([p.rows, 1, 1], [256, 1, 1], 0, false);
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn add_bias(&self, stream: CuStream, mut p: AddBiasParams) -> Result<(), CudaError> {
        if p.rows == 0 || p.cols == 0 {
            return Ok(());
        }
        let func = match p.dtype {
            DType::F32 => self.add_bias_f32,
            DType::Bf16 => self.add_bias_bf16,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "add_bias unsupported dtype {other:?}"
                )));
            }
        };
        let mut pdl = u32::from(p.enable_pdl);
        let total = (p.rows as u64).saturating_mul(p.cols as u64);
        let grid_x = total.div_ceil(256).min(65535) as u32;
        let mut args: [*mut c_void; 5] = [
            &mut p.x as *mut CuDevicePtr as *mut c_void,
            &mut p.bias as *mut CuDevicePtr as *mut c_void,
            &mut p.rows as *mut u32 as *mut c_void,
            &mut p.cols as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([grid_x, 1, 1], [256, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn wide_residual_step(
        &self,
        stream: CuStream,
        mut p: WideResidualStepParams,
    ) -> Result<(), CudaError> {
        if p.rows == 0 || p.hidden_size == 0 {
            return Ok(());
        }
        let mut pdl = u32::from(p.enable_pdl);
        let mut args: [*mut c_void; 16] = [
            &mut p.streams as *mut CuDevicePtr as *mut c_void,
            &mut p.update as *mut CuDevicePtr as *mut c_void,
            &mut p.update2 as *mut CuDevicePtr as *mut c_void,
            &mut p.write_logits as *mut CuDevicePtr as *mut c_void,
            &mut p.retain_logits as *mut CuDevicePtr as *mut c_void,
            &mut p.read1_logits as *mut CuDevicePtr as *mut c_void,
            &mut p.norm1 as *mut CuDevicePtr as *mut c_void,
            &mut p.out1 as *mut CuDevicePtr as *mut c_void,
            &mut p.read2_logits as *mut CuDevicePtr as *mut c_void,
            &mut p.norm2 as *mut CuDevicePtr as *mut c_void,
            &mut p.out2 as *mut CuDevicePtr as *mut c_void,
            &mut p.rows as *mut u32 as *mut c_void,
            &mut p.hidden_size as *mut u32 as *mut c_void,
            &mut p.max_forget as *mut f32 as *mut c_void,
            &mut p.eps as *mut f32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([p.rows, 1, 1], [256, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, self.wide_residual_step_fn, stream, &mut args) }
    }

    pub fn wide_residual_step_abl4(
        &self,
        stream: CuStream,
        mut p: WideResidualStepAbl4Params,
    ) -> Result<(), CudaError> {
        if p.rows == 0 || p.hidden_size == 0 {
            return Ok(());
        }
        let mut pdl = u32::from(p.enable_pdl);
        let mut args: [*mut c_void; 20] = [
            &mut p.streams as *mut CuDevicePtr as *mut c_void,
            &mut p.update as *mut CuDevicePtr as *mut c_void,
            &mut p.update2 as *mut CuDevicePtr as *mut c_void,
            &mut p.write_logits as *mut CuDevicePtr as *mut c_void,
            &mut p.retain_logits as *mut CuDevicePtr as *mut c_void,
            &mut p.read1_logits as *mut CuDevicePtr as *mut c_void,
            &mut p.norm1 as *mut CuDevicePtr as *mut c_void,
            &mut p.out1 as *mut CuDevicePtr as *mut c_void,
            &mut p.read2_logits as *mut CuDevicePtr as *mut c_void,
            &mut p.norm2 as *mut CuDevicePtr as *mut c_void,
            &mut p.out2 as *mut CuDevicePtr as *mut c_void,
            &mut p.abl_slot as *mut CuDevicePtr as *mut c_void,
            &mut p.abl_layer as *mut u32 as *mut c_void,
            &mut p.abl_site as *mut u32 as *mut c_void,
            &mut p.abl_scale_override as *mut f32 as *mut c_void,
            &mut p.rows as *mut u32 as *mut c_void,
            &mut p.hidden_size as *mut u32 as *mut c_void,
            &mut p.max_forget as *mut f32 as *mut c_void,
            &mut p.eps as *mut f32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([p.rows, 1, 1], [256, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, self.wide_residual_step_abl4_fn, stream, &mut args) }
    }

    pub fn wide_residual_step_prefill_fused(
        &self,
        stream: CuStream,
        mut p: WideResidualStepPrefillFusedParams,
    ) -> Result<(), CudaError> {
        if p.rows == 0 || p.hidden_size == 0 {
            return Ok(());
        }
        if (p.out1_codes != 0) != (p.out1_scales != 0) {
            return Err(CudaError::InvalidArg(
                "wide_residual_step_prefill_fused requires both out1_codes and out1_scales or neither".to_string(),
            ));
        }
        if p.out1_codes != 0 && !p.hidden_size.is_multiple_of(128) {
            return Err(CudaError::InvalidArg(format!(
                "wide_residual_step_prefill_fused MXFP8 planes require hidden_size={} multiple of 128",
                p.hidden_size
            )));
        }
        let mut pdl = u32::from(p.enable_pdl);
        let cfg = PdlLaunchConfig::new([p.rows, 1, 1], [256, 1, 1], 0, p.enable_pdl);
        if p.abl_slot != 0 && p.update != 0 {
            let mut args: [*mut c_void; 24] = [
                &mut p.streams as *mut CuDevicePtr as *mut c_void,
                &mut p.update as *mut CuDevicePtr as *mut c_void,
                &mut p.update2 as *mut CuDevicePtr as *mut c_void,
                &mut p.write_logits as *mut CuDevicePtr as *mut c_void,
                &mut p.retain_logits as *mut CuDevicePtr as *mut c_void,
                &mut p.read1_logits as *mut CuDevicePtr as *mut c_void,
                &mut p.norm1 as *mut CuDevicePtr as *mut c_void,
                &mut p.out1 as *mut CuDevicePtr as *mut c_void,
                &mut p.out1_bf16 as *mut CuDevicePtr as *mut c_void,
                &mut p.out1_codes as *mut CuDevicePtr as *mut c_void,
                &mut p.out1_scales as *mut CuDevicePtr as *mut c_void,
                &mut p.read2_logits as *mut CuDevicePtr as *mut c_void,
                &mut p.norm2 as *mut CuDevicePtr as *mut c_void,
                &mut p.out2 as *mut CuDevicePtr as *mut c_void,
                &mut p.out2_bf16 as *mut CuDevicePtr as *mut c_void,
                &mut p.abl_slot as *mut CuDevicePtr as *mut c_void,
                &mut p.abl_layer as *mut u32 as *mut c_void,
                &mut p.abl_site as *mut u32 as *mut c_void,
                &mut p.abl_scale_override as *mut f32 as *mut c_void,
                &mut p.rows as *mut u32 as *mut c_void,
                &mut p.hidden_size as *mut u32 as *mut c_void,
                &mut p.max_forget as *mut f32 as *mut c_void,
                &mut p.eps as *mut f32 as *mut c_void,
                &mut pdl as *mut u32 as *mut c_void,
            ];
            unsafe {
                cfg.launch(
                    &self.rt,
                    self.wide_residual_step_abl4_prefill_fused_fn,
                    stream,
                    &mut args,
                )
            }
        } else {
            let mut args: [*mut c_void; 20] = [
                &mut p.streams as *mut CuDevicePtr as *mut c_void,
                &mut p.update as *mut CuDevicePtr as *mut c_void,
                &mut p.update2 as *mut CuDevicePtr as *mut c_void,
                &mut p.write_logits as *mut CuDevicePtr as *mut c_void,
                &mut p.retain_logits as *mut CuDevicePtr as *mut c_void,
                &mut p.read1_logits as *mut CuDevicePtr as *mut c_void,
                &mut p.norm1 as *mut CuDevicePtr as *mut c_void,
                &mut p.out1 as *mut CuDevicePtr as *mut c_void,
                &mut p.out1_bf16 as *mut CuDevicePtr as *mut c_void,
                &mut p.out1_codes as *mut CuDevicePtr as *mut c_void,
                &mut p.out1_scales as *mut CuDevicePtr as *mut c_void,
                &mut p.read2_logits as *mut CuDevicePtr as *mut c_void,
                &mut p.norm2 as *mut CuDevicePtr as *mut c_void,
                &mut p.out2 as *mut CuDevicePtr as *mut c_void,
                &mut p.out2_bf16 as *mut CuDevicePtr as *mut c_void,
                &mut p.rows as *mut u32 as *mut c_void,
                &mut p.hidden_size as *mut u32 as *mut c_void,
                &mut p.max_forget as *mut f32 as *mut c_void,
                &mut p.eps as *mut f32 as *mut c_void,
                &mut pdl as *mut u32 as *mut c_void,
            ];
            unsafe {
                cfg.launch(
                    &self.rt,
                    self.wide_residual_step_prefill_fused_fn,
                    stream,
                    &mut args,
                )
            }
        }
    }

    pub fn mxfp8_quantize_x_2term(
        &self,
        stream: CuStream,
        mut p: MxFp8QuantizeXParams,
    ) -> Result<(), CudaError> {
        if p.rows == 0 || p.k == 0 {
            return Ok(());
        }
        if !p.k.is_multiple_of(32) {
            return Err(CudaError::InvalidArg(format!(
                "mxfp8_quantize_x_2term K={} must be multiple of 32",
                p.k
            )));
        }
        let mut x_is_bf16 = match p.x_dtype {
            DType::F32 => 0u32,
            DType::Bf16 => 1u32,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "mxfp8_quantize_x_2term unsupported x_dtype {other:?}"
                )));
            }
        };
        let func = self.mxfp8_quantize_x_2term_fn.ok_or_else(|| {
            CudaError::Unsupported("MXFP8 QMMA.SF.16832.F32 requires SM120".to_string())
        })?;
        let mut pdl = u32::from(p.enable_pdl);
        let n_sgs = p.k / 32;
        let grid_x = n_sgs.div_ceil(8);
        let mut args: [*mut c_void; 6] = [
            &mut p.x as *mut CuDevicePtr as *mut c_void,
            &mut p.out_q as *mut CuDevicePtr as *mut c_void,
            &mut p.rows as *mut u32 as *mut c_void,
            &mut p.k as *mut u32 as *mut c_void,
            &mut x_is_bf16 as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([grid_x, p.rows, 1], [256, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mxfp8_quantize_x_2term_relu2(
        &self,
        stream: CuStream,
        mut x_inout: CuDevicePtr,
        mut out_q: CuDevicePtr,
        mut rows: u32,
        mut k: u32,
        mut clamp: f32,
        write_back: bool,
        enable_pdl: bool,
    ) -> Result<(), CudaError> {
        if rows == 0 || k == 0 {
            return Ok(());
        }
        if !k.is_multiple_of(32) {
            return Err(CudaError::InvalidArg(format!(
                "mxfp8_quantize_x_2term_relu2 K={k} must be multiple of 32"
            )));
        }
        let func = self.mxfp8_quantize_x_2term_relu2_fn.ok_or_else(|| {
            CudaError::Unsupported("MXFP8 QMMA.SF.16832.F32 requires SM120".to_string())
        })?;
        let mut wb = u32::from(write_back);
        let mut pdl = u32::from(enable_pdl);
        let n_sgs = k / 32;
        let grid_x = n_sgs.div_ceil(8);
        let mut args: [*mut c_void; 7] = [
            &mut x_inout as *mut CuDevicePtr as *mut c_void,
            &mut out_q as *mut CuDevicePtr as *mut c_void,
            &mut rows as *mut u32 as *mut c_void,
            &mut k as *mut u32 as *mut c_void,
            &mut clamp as *mut f32 as *mut c_void,
            &mut wb as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([grid_x, rows, 1], [256, 1, 1], 0, enable_pdl);
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn gdp_gate_norm_q2term(
        &self,
        stream: CuStream,
        mut p: GdpGateNormParams,
        mut out_f32: CuDevicePtr,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 || p.n_heads == 0 || p.head_dim == 0 {
            return Ok(());
        }
        if p.head_dim != 64 {
            return Err(CudaError::InvalidArg(format!(
                "gdp_gate_norm_q2term requires head_dim=64, got {}",
                p.head_dim
            )));
        }
        let func = self.gdp_gate_norm_q2term_fn.ok_or_else(|| {
            CudaError::Unsupported("gdp_gate_norm_q2term requires SM120".to_string())
        })?;
        let mut pdl = u32::from(p.enable_pdl);
        let mut args: [*mut c_void; 11] = [
            &mut p.o as *mut CuDevicePtr as *mut c_void,
            &mut p.z as *mut CuDevicePtr as *mut c_void,
            &mut p.norm_weight as *mut CuDevicePtr as *mut c_void,
            &mut p.out as *mut CuDevicePtr as *mut c_void,
            &mut out_f32 as *mut CuDevicePtr as *mut c_void,
            &mut p.num_tokens as *mut u32 as *mut c_void,
            &mut p.n_heads as *mut u32 as *mut c_void,
            &mut p.head_dim as *mut u32 as *mut c_void,
            &mut p.z_stride as *mut u32 as *mut c_void,
            &mut p.eps as *mut f32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([p.num_tokens, p.n_heads, 1], [32, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn wide_residual_step_abl4_q2term(
        &self,
        stream: CuStream,
        mut p: WideResidualStepAbl4Params,
        mut out1_q: CuDevicePtr,
    ) -> Result<(), CudaError> {
        if p.rows == 0 || p.hidden_size == 0 {
            return Ok(());
        }
        let func = self.wide_residual_step_abl4_q2term_fn.ok_or_else(|| {
            CudaError::Unsupported("wide_residual_step_abl4_q2term requires SM120".to_string())
        })?;
        let mut pdl = u32::from(p.enable_pdl);
        let mut args: [*mut c_void; 21] = [
            &mut p.streams as *mut CuDevicePtr as *mut c_void,
            &mut p.update as *mut CuDevicePtr as *mut c_void,
            &mut p.update2 as *mut CuDevicePtr as *mut c_void,
            &mut p.write_logits as *mut CuDevicePtr as *mut c_void,
            &mut p.retain_logits as *mut CuDevicePtr as *mut c_void,
            &mut p.read1_logits as *mut CuDevicePtr as *mut c_void,
            &mut p.norm1 as *mut CuDevicePtr as *mut c_void,
            &mut p.out1 as *mut CuDevicePtr as *mut c_void,
            &mut p.read2_logits as *mut CuDevicePtr as *mut c_void,
            &mut p.norm2 as *mut CuDevicePtr as *mut c_void,
            &mut p.out2 as *mut CuDevicePtr as *mut c_void,
            &mut out1_q as *mut CuDevicePtr as *mut c_void,
            &mut p.abl_slot as *mut CuDevicePtr as *mut c_void,
            &mut p.abl_layer as *mut u32 as *mut c_void,
            &mut p.abl_site as *mut u32 as *mut c_void,
            &mut p.abl_scale_override as *mut f32 as *mut c_void,
            &mut p.rows as *mut u32 as *mut c_void,
            &mut p.hidden_size as *mut u32 as *mut c_void,
            &mut p.max_forget as *mut f32 as *mut c_void,
            &mut p.eps as *mut f32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([p.rows, 1, 1], [256, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn mxfp8_decode_gemv_general(
        &self,
        stream: CuStream,
        mut p: MxFp8DecodeGemvParams,
    ) -> Result<(), CudaError> {
        if p.m == 0 || p.n == 0 || p.k == 0 {
            return Ok(());
        }
        if !p.k.is_multiple_of(128) {
            return Err(CudaError::InvalidArg(format!(
                "invalid mxfp8_decode_gemv_general args m={} k={}",
                p.m, p.k
            )));
        }
        let mut pdl = self.rt.pdl_arg(p.enable_pdl);
        if self.rt.caps().fp8_tc && p.m <= 8 && p.n.is_multiple_of(16) {
            let nb = p.k / 32;
            let row_blocks = p.n / 16;
            let sms = (self.rt.info.sm_count as u32).max(1);
            let narrow_32w = nb >= 128 && row_blocks <= sms / 4;
            let wide_32w = nb >= 128 && row_blocks <= sms;
            let mid_16w = (row_blocks <= 2 * sms && nb >= 48)
                || nb >= 96
                || (row_blocks <= 3 * sms && p.n == 3072 && p.k == 1536);
            let (func_opt, grid_x, threads) = if narrow_32w {
                (self.mxfp8_decode_gemv_f16tc_w32_r8_fn, p.n / 8, 1024u32)
            } else if wide_32w {
                (self.mxfp8_decode_gemv_f16tc_w32_r16_fn, row_blocks, 1024u32)
            } else if mid_16w
                && p.n == 3072
                && (p.k == 12288 || ((p.k == 4096 || p.k == 6144) && p.m <= 4))
            {
                (self.mxfp8_decode_gemv_f16tc_w16_r8_fn, p.n / 8, 512u32)
            } else if mid_16w {
                (self.mxfp8_decode_gemv_f16tc_w16_r16_fn, row_blocks, 512u32)
            } else {
                (self.mxfp8_decode_gemv_f16tc_w8_r16_fn, row_blocks, 256u32)
            };
            if let Some(func) = func_opt {
                let mut ld_y = p.n as u64;
                let mut args: [*mut c_void; 8] = [
                    &mut p.w as *mut CuDevicePtr as *mut c_void,
                    &mut p.x as *mut CuDevicePtr as *mut c_void,
                    &mut p.y as *mut CuDevicePtr as *mut c_void,
                    &mut ld_y as *mut u64 as *mut c_void,
                    &mut p.m as *mut u32 as *mut c_void,
                    &mut p.n as *mut u32 as *mut c_void,
                    &mut p.k as *mut u32 as *mut c_void,
                    &mut pdl as *mut u32 as *mut c_void,
                ];
                let cfg = PdlLaunchConfig::new([grid_x, 1, 1], [threads, 1, 1], 0, p.enable_pdl);
                return unsafe { cfg.launch(&self.rt, func, stream, &mut args) };
            }
        }
        let grid_x = p.n.div_ceil(4);
        let grid_y = p.m.div_ceil(4);
        let mut args: [*mut c_void; 7] = [
            &mut p.x as *mut CuDevicePtr as *mut c_void,
            &mut p.w as *mut CuDevicePtr as *mut c_void,
            &mut p.y as *mut CuDevicePtr as *mut c_void,
            &mut p.m as *mut u32 as *mut c_void,
            &mut p.n as *mut u32 as *mut c_void,
            &mut p.k as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([grid_x, grid_y, 1], [128, 1, 1], 0, p.enable_pdl);
        unsafe {
            cfg.launch(
                &self.rt,
                self.mxfp8_decode_gemv_general_fn,
                stream,
                &mut args,
            )
        }
    }

    pub fn mxfp8_decode_gemv(
        &self,
        stream: CuStream,
        mut p: MxFp8DecodeGemvParams,
    ) -> Result<(), CudaError> {
        if p.m == 0 || p.n == 0 || p.k == 0 {
            return Ok(());
        }
        if !p.k.is_multiple_of(128) {
            return Err(CudaError::InvalidArg(format!(
                "invalid mxfp8_decode_gemv args m={} k={}",
                p.m, p.k
            )));
        }
        let Some(func) = self.mxfp8_decode_gemv_fn else {
            return self.mxfp8_decode_gemv_general(stream, p);
        };
        if p.m > 4 {
            return self.mxfp8_decode_gemv_general(stream, p);
        }
        let mut pdl = u32::from(p.enable_pdl);
        let grid_x = p.n.div_ceil(16);
        let block_x: u32 = if p.n <= 8192 && p.k >= 1024 { 256 } else { 128 };
        let smem_bytes = (block_x / 32) * 16 * 36 * 4;
        let mut args: [*mut c_void; 7] = [
            &mut p.x as *mut CuDevicePtr as *mut c_void,
            &mut p.w as *mut CuDevicePtr as *mut c_void,
            &mut p.y as *mut CuDevicePtr as *mut c_void,
            &mut p.m as *mut u32 as *mut c_void,
            &mut p.n as *mut u32 as *mut c_void,
            &mut p.k as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([grid_x, 1, 1], [block_x, 1, 1], smem_bytes, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn mxfp8_decode_gemv_prequant(
        &self,
        stream: CuStream,
        mut p: MxFp8DecodeGemvPrequantParams,
    ) -> Result<(), CudaError> {
        if p.m == 0 || p.n == 0 || p.k == 0 {
            return Ok(());
        }
        if p.m > 8 || !p.k.is_multiple_of(128) {
            return Err(CudaError::InvalidArg(format!(
                "invalid mxfp8_decode_gemv_prequant args m={} k={}",
                p.m, p.k
            )));
        }
        let func = self.mxfp8_decode_gemv_prequant_fn.ok_or_else(|| {
            CudaError::Unsupported("MXFP8 QMMA.SF.16832.F32 requires SM120".to_string())
        })?;
        let mut pdl = u32::from(p.enable_pdl);
        if p.k.is_multiple_of(512) && (p.w & 15) == 0 {
            if p.n >= 256
                && p.n <= 1024
                && p.n.is_multiple_of(8)
                && let Some(r8_fn) = self.mxfp8_decode_gemv_prequant_cpasync_r8_fn
            {
                let mut args: [*mut c_void; 7] = [
                    &mut p.qx as *mut CuDevicePtr as *mut c_void,
                    &mut p.w as *mut CuDevicePtr as *mut c_void,
                    &mut p.y as *mut CuDevicePtr as *mut c_void,
                    &mut p.m as *mut u32 as *mut c_void,
                    &mut p.n as *mut u32 as *mut c_void,
                    &mut p.k as *mut u32 as *mut c_void,
                    &mut pdl as *mut u32 as *mut c_void,
                ];
                let cfg = PdlLaunchConfig::new([p.n / 8, 1, 1], [256, 1, 1], 0, p.enable_pdl);
                return unsafe { cfg.launch(&self.rt, r8_fn, stream, &mut args) };
            }
            if p.n > 1024 && p.n.is_multiple_of(16) {
                let r16_opt = if p.n <= 4096 {
                    self.mxfp8_decode_gemv_prequant_cpasync_r16_occ5_fn
                        .or(self.mxfp8_decode_gemv_prequant_cpasync_r16_fn)
                } else {
                    self.mxfp8_decode_gemv_prequant_cpasync_r16_fn
                };
                if let Some(r16_fn) = r16_opt {
                    let mut args: [*mut c_void; 7] = [
                        &mut p.qx as *mut CuDevicePtr as *mut c_void,
                        &mut p.w as *mut CuDevicePtr as *mut c_void,
                        &mut p.y as *mut CuDevicePtr as *mut c_void,
                        &mut p.m as *mut u32 as *mut c_void,
                        &mut p.n as *mut u32 as *mut c_void,
                        &mut p.k as *mut u32 as *mut c_void,
                        &mut pdl as *mut u32 as *mut c_void,
                    ];
                    let cfg = PdlLaunchConfig::new([p.n / 16, 1, 1], [256, 1, 1], 0, p.enable_pdl);
                    return unsafe { cfg.launch(&self.rt, r16_fn, stream, &mut args) };
                }
            }
        }
        let grid_x = p.n.div_ceil(16);
        let n_chunks = p.k / 128;
        let split_k: u32 = if p.n <= 1024 && n_chunks >= 8 {
            164u32
                .div_ceil(grid_x.max(1))
                .clamp(1, (n_chunks / 4).max(1))
        } else {
            1
        };
        let block_x: u32 =
            if split_k == 1 && p.n <= 4096 && p.k >= 1024 && n_chunks.is_multiple_of(8) {
                256
            } else if split_k == 1 && p.n <= 4096 && p.k >= 1024 && n_chunks.is_multiple_of(6) {
                192
            } else {
                128
            };
        let smem_bytes = (block_x / 32) * 16 * 36 * 4;
        if split_k > 1 {
            self.rt
                .memset_async(p.y, 0, (p.m as usize) * (p.n as usize) * 4, stream)?;
        }
        let mut args: [*mut c_void; 7] = [
            &mut p.qx as *mut CuDevicePtr as *mut c_void,
            &mut p.w as *mut CuDevicePtr as *mut c_void,
            &mut p.y as *mut CuDevicePtr as *mut c_void,
            &mut p.m as *mut u32 as *mut c_void,
            &mut p.n as *mut u32 as *mut c_void,
            &mut p.k as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new(
            [grid_x, split_k, 1],
            [block_x, 1, 1],
            smem_bytes,
            p.enable_pdl,
        );
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn mxfp8_prefill_gemm_prequant(
        &self,
        stream: CuStream,
        mut p: MxFp8PrefillGemmPrequantParams,
    ) -> Result<(), CudaError> {
        if p.m == 0 || p.n == 0 || p.k == 0 {
            return Ok(());
        }
        if !p.k.is_multiple_of(128) {
            return Err(CudaError::InvalidArg(format!(
                "mxfp8_prefill_gemm_prequant K={} must be multiple of 128",
                p.k
            )));
        }
        let mut y_is_bf16 = match p.y_dtype {
            DType::F32 => 0u32,
            DType::Bf16 => 1u32,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "mxfp8_prefill_gemm_prequant unsupported y_dtype {other:?}"
                )));
            }
        };
        let mut pdl = u32::from(p.enable_pdl);
        let mut args: [*mut c_void; 8] = [
            &mut p.qx as *mut CuDevicePtr as *mut c_void,
            &mut p.w as *mut CuDevicePtr as *mut c_void,
            &mut p.y as *mut CuDevicePtr as *mut c_void,
            &mut p.m as *mut u32 as *mut c_void,
            &mut p.n as *mut u32 as *mut c_void,
            &mut p.k as *mut u32 as *mut c_void,
            &mut y_is_bf16 as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let ctas_128x128 = p.n.div_ceil(128).saturating_mul(p.m.div_ceil(128));
        let ctas_128x64 = p.n.div_ceil(128).saturating_mul(p.m.div_ceil(64));
        if p.m >= 128 && p.n >= 128 && ctas_128x128 >= 164 {
            let func = self.mxfp8_prefill_gemm_qmma_128x128_fn.ok_or_else(|| {
                CudaError::Unsupported("MXFP8 QMMA.SF.16832.F32 requires SM120".to_string())
            })?;
            let cfg = PdlLaunchConfig::new(
                [p.n.div_ceil(128), p.m.div_ceil(128), 1],
                [256, 1, 1],
                39_936,
                p.enable_pdl,
            );
            unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
        } else if p.m > 32 && p.n >= 128 && ctas_128x64 >= 48 {
            let func = self.mxfp8_prefill_gemm_qmma_128x64_fn.ok_or_else(|| {
                CudaError::Unsupported("MXFP8 QMMA.SF.16832.F32 requires SM120".to_string())
            })?;
            let cfg = PdlLaunchConfig::new(
                [p.n.div_ceil(128), p.m.div_ceil(64), 1],
                [128, 1, 1],
                26_880,
                p.enable_pdl,
            );
            unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
        } else {
            let func = self.mxfp8_prefill_gemm_qmma_64x32_fn.ok_or_else(|| {
                CudaError::Unsupported("MXFP8 QMMA.SF.16832.F32 requires SM120".to_string())
            })?;
            let cfg = PdlLaunchConfig::new(
                [p.n.div_ceil(64), p.m.div_ceil(32), 1],
                [128, 1, 1],
                0,
                p.enable_pdl,
            );
            unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dequant_mxfp8_pair_tile_to_bf16(
        &self,
        stream: CuStream,
        mut w: CuDevicePtr,
        mut out_bf16: CuDevicePtr,
        mut n_start: u32,
        mut cur_n: u32,
        mut k: u32,
        enable_pdl: bool,
    ) -> Result<(), CudaError> {
        if cur_n == 0 || k == 0 {
            return Ok(());
        }
        if !k.is_multiple_of(128) || !n_start.is_multiple_of(16) || !cur_n.is_multiple_of(16) {
            return Err(CudaError::InvalidArg(format!(
                "dequant_mxfp8_pair_tile_to_bf16 invalid n_start={n_start} cur_n={cur_n} k={k}"
            )));
        }
        let mut pdl = self.rt.pdl_arg(enable_pdl);
        let nb = k / 32;
        let mut args: [*mut c_void; 6] = [
            &mut w as *mut CuDevicePtr as *mut c_void,
            &mut out_bf16 as *mut CuDevicePtr as *mut c_void,
            &mut n_start as *mut u32 as *mut c_void,
            &mut cur_n as *mut u32 as *mut c_void,
            &mut k as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([nb.div_ceil(8), cur_n / 16, 1], [256, 1, 1], 0, enable_pdl);
        unsafe {
            cfg.launch(
                &self.rt,
                self.dequant_mxfp8_pair_tile_to_bf16_fn,
                stream,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dequant_mxfp8_tile_to_bf16(
        &self,
        stream: CuStream,
        mut w: CuDevicePtr,
        mut out_bf16: CuDevicePtr,
        mut n_start: u32,
        mut cur_n: u32,
        mut k: u32,
        enable_pdl: bool,
    ) -> Result<(), CudaError> {
        if cur_n == 0 || k == 0 {
            return Ok(());
        }
        if !k.is_multiple_of(128) {
            return Err(CudaError::InvalidArg(format!(
                "dequant_mxfp8_tile_to_bf16 K={} must be multiple of 128",
                k
            )));
        }
        let mut pdl = u32::from(enable_pdl);
        let n_chunks = k / 128;
        let mut args: [*mut c_void; 6] = [
            &mut w as *mut CuDevicePtr as *mut c_void,
            &mut out_bf16 as *mut CuDevicePtr as *mut c_void,
            &mut n_start as *mut u32 as *mut c_void,
            &mut cur_n as *mut u32 as *mut c_void,
            &mut k as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg =
            PdlLaunchConfig::new([n_chunks.div_ceil(4), cur_n, 1], [128, 1, 1], 0, enable_pdl);
        unsafe {
            cfg.launch(
                &self.rt,
                self.dequant_mxfp8_tile_to_bf16_fn,
                stream,
                &mut args,
            )
        }
    }

    pub fn f32_to_bf16_vec(
        &self,
        stream: CuStream,
        mut src: CuDevicePtr,
        mut dst: CuDevicePtr,
        mut count: u64,
        enable_pdl: bool,
    ) -> Result<(), CudaError> {
        if count == 0 {
            return Ok(());
        }
        let mut pdl = u32::from(enable_pdl);
        let mut args: [*mut c_void; 4] = [
            &mut src as *mut CuDevicePtr as *mut c_void,
            &mut dst as *mut CuDevicePtr as *mut c_void,
            &mut count as *mut u64 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let elems_per_block = if (src & 15) == 0 && (dst & 7) == 0 {
            1024
        } else {
            256
        };
        let grid_x = count.div_ceil(elems_per_block).clamp(1, 65535) as u32;
        let cfg = PdlLaunchConfig::new([grid_x, 1, 1], [256, 1, 1], 0, enable_pdl);
        unsafe { cfg.launch(&self.rt, self.f32_to_bf16_vec_fn, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn copy_tile_strided_f32(
        &self,
        stream: CuStream,
        mut tile: CuDevicePtr,
        mut dst: CuDevicePtr,
        mut m: u32,
        mut cur_n: u32,
        mut n_start: u32,
        mut full_n: u32,
        enable_pdl: bool,
    ) -> Result<(), CudaError> {
        if m == 0 || cur_n == 0 {
            return Ok(());
        }
        let mut pdl = u32::from(enable_pdl);
        let mut args: [*mut c_void; 7] = [
            &mut tile as *mut CuDevicePtr as *mut c_void,
            &mut dst as *mut CuDevicePtr as *mut c_void,
            &mut m as *mut u32 as *mut c_void,
            &mut cur_n as *mut u32 as *mut c_void,
            &mut n_start as *mut u32 as *mut c_void,
            &mut full_n as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([cur_n.div_ceil(256), m, 1], [256, 1, 1], 0, enable_pdl);
        unsafe { cfg.launch(&self.rt, self.copy_tile_strided_f32_fn, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn copy_tile_strided_bf16(
        &self,
        stream: CuStream,
        mut tile: CuDevicePtr,
        mut dst: CuDevicePtr,
        mut m: u32,
        mut cur_n: u32,
        mut n_start: u32,
        mut full_n: u32,
        enable_pdl: bool,
    ) -> Result<(), CudaError> {
        if m == 0 || cur_n == 0 {
            return Ok(());
        }
        let mut pdl = u32::from(enable_pdl);
        let mut args: [*mut c_void; 7] = [
            &mut tile as *mut CuDevicePtr as *mut c_void,
            &mut dst as *mut CuDevicePtr as *mut c_void,
            &mut m as *mut u32 as *mut c_void,
            &mut cur_n as *mut u32 as *mut c_void,
            &mut n_start as *mut u32 as *mut c_void,
            &mut full_n as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([cur_n.div_ceil(256), m, 1], [256, 1, 1], 0, enable_pdl);
        unsafe { cfg.launch(&self.rt, self.copy_tile_strided_bf16_fn, stream, &mut args) }
    }

    pub fn mxfp8_prefill_gemm_bf16_fallback(
        &self,
        stream: CuStream,
        gemm: &NvrtcGemmBackend,
        p: MxFp8PrefillGemmParams,
    ) -> Result<(), CudaError> {
        self.mxfp8_prefill_gemm_bf16_fallback_inner(stream, gemm, p, false)
    }

    pub fn mxfp8_prefill_gemm_paired_bf16_fallback(
        &self,
        stream: CuStream,
        gemm: &NvrtcGemmBackend,
        p: MxFp8PrefillGemmParams,
    ) -> Result<(), CudaError> {
        self.mxfp8_prefill_gemm_bf16_fallback_inner(stream, gemm, p, true)
    }

    fn mxfp8_prefill_gemm_bf16_fallback_inner(
        &self,
        stream: CuStream,
        gemm: &NvrtcGemmBackend,
        p: MxFp8PrefillGemmParams,
        paired: bool,
    ) -> Result<(), CudaError> {
        if p.m == 0 || p.n == 0 || p.k == 0 {
            return Ok(());
        }
        if !p.k.is_multiple_of(128) {
            return Err(CudaError::InvalidArg(format!(
                "mxfp8_prefill_gemm_bf16_fallback K={} must be multiple of 128",
                p.k
            )));
        }
        let x_elem_bytes: usize = match p.x_dtype {
            DType::F32 => 4,
            DType::Bf16 => 2,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "mxfp8_prefill_gemm_bf16_fallback unsupported x_dtype {other:?}"
                )));
            }
        };
        let y_elem_bytes: usize = match p.y_dtype {
            DType::F32 => 4,
            DType::Bf16 => 2,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "mxfp8_prefill_gemm_bf16_fallback unsupported y_dtype {other:?}"
                )));
            }
        };
        let align256 = |v: usize| (v + 255) & !255;
        let m_usize = p.m as usize;
        let n_usize = p.n as usize;
        let k_usize = p.k as usize;
        let needs_x_conv = p.x_dtype == DType::F32;

        let mut max_m = if needs_x_conv {
            let x_budget = (p.scratch_bytes / 4).max(align256(k_usize * 2));
            (x_budget / (k_usize * 2)).clamp(1, m_usize)
        } else {
            m_usize
        };

        let (tile_n, needs_y_tile) = loop {
            let x_bytes = if needs_x_conv {
                align256(max_m * k_usize * 2)
            } else {
                0
            };
            let rem = p.scratch_bytes.saturating_sub(x_bytes);
            if align256(n_usize * k_usize * 2) <= rem {
                break (n_usize, false);
            }
            let per_n = k_usize * 2 + max_m * y_elem_bytes;
            let raw_tn = rem.saturating_sub(512) / per_n.max(1);
            let capped = raw_tn.min(p.tile_n.max(64) as usize).min(n_usize);
            let aligned = if capped >= 16 { capped & !15 } else { capped };
            if aligned > 0
                && x_bytes
                    + align256(aligned * k_usize * 2)
                    + align256(max_m * aligned * y_elem_bytes)
                    <= p.scratch_bytes
            {
                break (aligned, true);
            }
            if max_m > 1 {
                max_m = (max_m / 2).max(1);
            } else {
                return Err(CudaError::InvalidArg(format!(
                    "mxfp8_prefill_gemm_bf16_fallback scratch {} too small for m={} n={} k={}",
                    p.scratch_bytes, p.m, p.n, p.k
                )));
            }
        };

        if p.scratch == 0 {
            return Err(CudaError::InvalidArg(
                "mxfp8_prefill_gemm_bf16_fallback scratch pointer is null".to_string(),
            ));
        }

        let x_bytes = if needs_x_conv {
            align256(max_m * k_usize * 2)
        } else {
            0
        };
        let w_bytes = align256(tile_n * k_usize * 2);
        let x_bf16_ptr = p.scratch;
        let w_bf16_ptr = p.scratch + x_bytes as u64;
        let y_tile_ptr = w_bf16_ptr + w_bytes as u64;

        let mut m_start = 0usize;
        while m_start < m_usize {
            let cur_m = (m_usize - m_start).min(max_m);
            let x_src = p.x + (m_start * k_usize * x_elem_bytes) as u64;
            let y_dst = p.y + (m_start * n_usize * y_elem_bytes) as u64;
            let a_ptr = if needs_x_conv {
                self.f32_to_bf16_vec(
                    stream,
                    x_src,
                    x_bf16_ptr,
                    (cur_m * k_usize) as u64,
                    p.enable_pdl,
                )?;
                x_bf16_ptr
            } else {
                x_src
            };

            let mut n_start = 0usize;
            while n_start < n_usize {
                let cur_n = (n_usize - n_start).min(tile_n);
                if paired {
                    self.dequant_mxfp8_pair_tile_to_bf16(
                        stream,
                        p.w,
                        w_bf16_ptr,
                        n_start as u32,
                        cur_n as u32,
                        p.k,
                        p.enable_pdl,
                    )?;
                } else {
                    self.dequant_mxfp8_tile_to_bf16(
                        stream,
                        p.w,
                        w_bf16_ptr,
                        n_start as u32,
                        cur_n as u32,
                        p.k,
                        p.enable_pdl,
                    )?;
                }
                let out_ptr = if needs_y_tile { y_tile_ptr } else { y_dst };
                gemm.matmul_ex(
                    stream,
                    GemmExOp {
                        m: cur_m,
                        n: cur_n,
                        k: k_usize,
                        a: a_ptr,
                        b: w_bf16_ptr,
                        c: out_ptr,
                        d: out_ptr,
                        a_dtype: DType::Bf16,
                        b_dtype: DType::Bf16,
                        c_dtype: p.y_dtype,
                        d_dtype: p.y_dtype,
                        trans_a: false,
                        trans_b: true,
                        alpha: 1.0,
                        beta: 0.0,
                        a_scale: None,
                        b_scale: None,
                        d_scale: None,
                    },
                )?;
                if needs_y_tile {
                    match p.y_dtype {
                        DType::F32 => self.copy_tile_strided_f32(
                            stream,
                            y_tile_ptr,
                            y_dst,
                            cur_m as u32,
                            cur_n as u32,
                            n_start as u32,
                            p.n,
                            p.enable_pdl,
                        )?,
                        DType::Bf16 => self.copy_tile_strided_bf16(
                            stream,
                            y_tile_ptr,
                            y_dst,
                            cur_m as u32,
                            cur_n as u32,
                            n_start as u32,
                            p.n,
                            p.enable_pdl,
                        )?,
                        _ => unreachable!(),
                    }
                }
                n_start += cur_n;
            }
            m_start += cur_m;
        }
        Ok(())
    }

    pub fn mxfp8_prefill_gemm_with_fallback(
        &self,
        stream: CuStream,
        gemm: &NvrtcGemmBackend,
        p: MxFp8PrefillGemmParams,
    ) -> Result<(), CudaError> {
        if self.rt.caps().mxfp_block_tc && self.mx8_dense_cpasync_fn.is_some() {
            self.mxfp8_prefill_gemm_native(stream, p)
        } else {
            self.mxfp8_prefill_gemm_bf16_fallback(stream, gemm, p)
        }
    }

    pub fn mxfp8_prefill_gemm_paired_with_fallback(
        &self,
        stream: CuStream,
        gemm: &NvrtcGemmBackend,
        p: MxFp8PrefillGemmParams,
    ) -> Result<(), CudaError> {
        if self.rt.caps().mxfp_block_tc && self.mx8_dense_cpasync_paired_fn.is_some() {
            self.mxfp8_prefill_gemm_native_paired(stream, p)
        } else {
            self.mxfp8_prefill_gemm_paired_bf16_fallback(stream, gemm, p)
        }
    }

    pub fn mxfp8_prefill_gemm(
        &self,
        stream: CuStream,
        p: MxFp8PrefillGemmParams,
    ) -> Result<(), CudaError> {
        self.mxfp8_prefill_gemm_native(stream, p)
    }

    pub fn mxfp8_quantize_planes(
        &self,
        stream: CuStream,
        mut p: MxFp8QuantizePlanesParams,
    ) -> Result<(), CudaError> {
        if p.rows == 0 || p.cols == 0 {
            return Ok(());
        }
        if !p.cols.is_multiple_of(128) {
            return Err(CudaError::InvalidArg(format!(
                "mxfp8_quantize_planes cols={} must be multiple of 128",
                p.cols
            )));
        }
        let func = match p.x_dtype {
            DType::F32 => self.mxfp8_quantize_planes_f32_fn,
            DType::Bf16 => self.mxfp8_quantize_planes_bf16_fn,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "mxfp8_quantize_planes unsupported x_dtype {other:?}"
                )));
            }
        }
        .ok_or_else(|| {
            CudaError::Unsupported(
                "mxfp8_quantize_planes requires fp8_tc or mxfp_block_tc".to_string(),
            )
        })?;
        let mut ld = p.cols;
        let mut pdl = u32::from(p.enable_pdl);
        let groups_128 = p.cols / 128;
        let blocks_x = groups_128.div_ceil(8);
        let mut args: [*mut c_void; 8] = [
            &mut p.x as *mut CuDevicePtr as *mut c_void,
            &mut p.row_ids as *mut CuDevicePtr as *mut c_void,
            &mut p.out_codes as *mut CuDevicePtr as *mut c_void,
            &mut p.out_scales as *mut CuDevicePtr as *mut c_void,
            &mut p.rows as *mut u32 as *mut c_void,
            &mut p.cols as *mut u32 as *mut c_void,
            &mut ld as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([blocks_x, p.rows, 1], [256, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn gdp_gate_norm_planes(
        &self,
        stream: CuStream,
        mut p: GdpGateNormParams,
        mut out_codes: CuDevicePtr,
        mut out_scales: CuDevicePtr,
        mut out_f32: CuDevicePtr,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 || p.n_heads == 0 {
            return Ok(());
        }
        if p.head_dim != 64 || !p.n_heads.is_multiple_of(2) {
            return Err(CudaError::InvalidArg(format!(
                "gdp_gate_norm_planes requires head_dim=64 and even n_heads, got {} {}",
                p.head_dim, p.n_heads
            )));
        }
        let func = self.gdp_gate_norm_planes_fn.ok_or_else(|| {
            CudaError::Unsupported(
                "gdp_gate_norm_planes requires fp8_tc or mxfp_block_tc".to_string(),
            )
        })?;
        let mut pdl = u32::from(p.enable_pdl);
        let groups_128 = p.n_heads / 2;
        let blocks_x = groups_128.div_ceil(8);
        let mut args: [*mut c_void; 11] = [
            &mut p.o as *mut CuDevicePtr as *mut c_void,
            &mut p.z as *mut CuDevicePtr as *mut c_void,
            &mut p.norm_weight as *mut CuDevicePtr as *mut c_void,
            &mut out_codes as *mut CuDevicePtr as *mut c_void,
            &mut out_scales as *mut CuDevicePtr as *mut c_void,
            &mut out_f32 as *mut CuDevicePtr as *mut c_void,
            &mut p.num_tokens as *mut u32 as *mut c_void,
            &mut p.n_heads as *mut u32 as *mut c_void,
            &mut p.z_stride as *mut u32 as *mut c_void,
            &mut p.eps as *mut f32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([blocks_x, p.num_tokens, 1], [256, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn mxfp8_dense_planes(
        &self,
        stream: CuStream,
        mut p: MxFp8DensePlanesParams,
    ) -> Result<(), CudaError> {
        if p.m == 0 || p.n == 0 || p.k == 0 {
            return Ok(());
        }
        if !p.k.is_multiple_of(128) {
            return Err(CudaError::InvalidArg(format!(
                "mxfp8_dense_planes K={} must be multiple of 128",
                p.k
            )));
        }
        let is_bf16 = match p.y_dtype {
            DType::F32 => false,
            DType::Bf16 => true,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "mxfp8_dense_planes unsupported y_dtype {other:?}"
                )));
            }
        };
        let ld_y = if p.ld_y == 0 { p.n as u64 } else { p.ld_y };
        let elem_bytes: u64 = if is_bf16 { 2 } else { 4 };

        if let Some(tma_fn) = self.mx8_dense_tma_fn
            && p.k.is_multiple_of(512)
            && (p.a_codes & 15) == 0
            && (p.w & 15) == 0
            && (p.m as u64) < (1u64 << 24)
        {
            let nkt = (p.k / 128) as u64;
            let row_bytes = nkt * 132;
            let tm_act = self.rt.encode_tensor_map_2d(
                CU_TENSOR_MAP_DATA_TYPE_UINT8,
                p.a_codes,
                p.k as u64,
                p.m as u64,
                p.k as u64,
                128,
                192,
                CU_TENSOR_MAP_SWIZZLE_128B,
                CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
            )?;
            let tm_w = self.rt.encode_tensor_map_2d(
                CU_TENSOR_MAP_DATA_TYPE_UINT8,
                p.w,
                row_bytes,
                p.n as u64,
                row_bytes,
                144,
                128,
                CU_TENSOR_MAP_SWIZZLE_NONE,
                CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
            )?;
            let tok_tiles = p.m.div_ceil(192) as i32;
            let row_tiles = p.n.div_ceil(128) as i32;
            let tiles = tok_tiles * row_tiles;
            let l2 = (self.rt.info.l2_bytes as i64).max(1 << 20);
            let group = ((l2 / 4) / (192i64 * p.k as i64)).clamp(1, tok_tiles as i64) as i32;
            let n_align_ok = if is_bf16 {
                p.n.is_multiple_of(8)
            } else {
                p.n.is_multiple_of(4)
            };
            let wide =
                i32::from(n_align_ok && (p.y & 15) == 0 && (ld_y * elem_bytes).is_multiple_of(16));
            let mut tma_args = Mx8DenseTmaArgs {
                tm_act,
                tm_w,
                tm_w_sc: CuTensorMap::default(),
                a_scale: p.a_scales,
                dst: p.y,
                relu2_scales: 0,
                ld_dst: ld_y,
                relu2_cap: 0.0,
                ntok: p.m as i32,
                n_rows: p.n as i32,
                tok_tiles,
                row_tiles,
                group,
                k_tiles: nkt as i32,
                tiles,
                bf16: i32::from(is_bf16),
                wide,
                pdl: u32::from(p.enable_pdl),
                _pad: [0; 3],
            };
            let sm_count = (self.rt.info.sm_count as u32).max(1);
            let grid_x = (tiles as u32).min(sm_count).max(1);
            let mut args: [*mut c_void; 1] = [&mut tma_args as *mut Mx8DenseTmaArgs as *mut c_void];
            let cfg = PdlLaunchConfig::new(
                [grid_x, 1, 1],
                [416, 1, 1],
                MX8_TMA_SMEM_BYTES,
                p.enable_pdl,
            );
            return unsafe { cfg.launch(&self.rt, tma_fn, stream, &mut args) };
        }

        let func = self.mx8_dense_cpasync_fn.ok_or_else(|| {
            CudaError::Unsupported(
                "mxfp8_dense_planes requires fp8_tc or mxfp_block_tc".to_string(),
            )
        })?;
        let mut ld_dst = ld_y;
        let mut ntok = p.m as i32;
        let mut n_rows = p.n as i32;
        let mut k_cols = p.k as i32;
        let mut bf16 = i32::from(is_bf16);
        let mut pdl = u32::from(p.enable_pdl);
        let mut args: [*mut c_void; 10] = [
            &mut p.a_codes as *mut CuDevicePtr as *mut c_void,
            &mut p.a_scales as *mut CuDevicePtr as *mut c_void,
            &mut p.w as *mut CuDevicePtr as *mut c_void,
            &mut p.y as *mut CuDevicePtr as *mut c_void,
            &mut ld_dst as *mut u64 as *mut c_void,
            &mut ntok as *mut i32 as *mut c_void,
            &mut n_rows as *mut i32 as *mut c_void,
            &mut k_cols as *mut i32 as *mut c_void,
            &mut bf16 as *mut i32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new(
            [
                p.m.div_ceil(128).saturating_mul(p.n.div_ceil(128)).max(1),
                1,
                1,
            ],
            [256, 1, 1],
            MX8_CPASYNC_SMEM_BYTES,
            p.enable_pdl,
        );
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn mxfp8_dense_planes_relu2(
        &self,
        stream: CuStream,
        mut p: MxFp8DenseRelu2Params,
    ) -> Result<(), CudaError> {
        if p.m == 0 || p.n == 0 || p.k == 0 {
            return Ok(());
        }
        if !p.k.is_multiple_of(128) || !p.n.is_multiple_of(32) {
            return Err(CudaError::InvalidArg(format!(
                "mxfp8_dense_planes_relu2 K={} must be mult of 128 and N={} mult of 32",
                p.k, p.n
            )));
        }

        if let Some(tma_fn) = self.mx8_dense_tma_relu2_fn
            && p.k.is_multiple_of(512)
            && (p.a_codes & 15) == 0
            && (p.w & 15) == 0
            && (p.out_codes & 15) == 0
            && (p.m as u64) < (1u64 << 24)
        {
            let nkt = (p.k / 128) as u64;
            let row_bytes = nkt * 132;
            let tm_act = self.rt.encode_tensor_map_2d(
                CU_TENSOR_MAP_DATA_TYPE_UINT8,
                p.a_codes,
                p.k as u64,
                p.m as u64,
                p.k as u64,
                128,
                192,
                CU_TENSOR_MAP_SWIZZLE_128B,
                CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
            )?;
            let tm_w = self.rt.encode_tensor_map_2d(
                CU_TENSOR_MAP_DATA_TYPE_UINT8,
                p.w,
                row_bytes,
                p.n as u64,
                row_bytes,
                144,
                128,
                CU_TENSOR_MAP_SWIZZLE_NONE,
                CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
            )?;
            let tok_tiles = p.m.div_ceil(192) as i32;
            let row_tiles = p.n.div_ceil(128) as i32;
            let tiles = tok_tiles * row_tiles;
            let l2 = (self.rt.info.l2_bytes as i64).max(1 << 20);
            let group = ((l2 / 4) / (192i64 * p.k as i64)).clamp(1, tok_tiles as i64) as i32;
            let mut tma_args = Mx8DenseTmaArgs {
                tm_act,
                tm_w,
                tm_w_sc: CuTensorMap::default(),
                a_scale: p.a_scales,
                dst: p.out_codes,
                relu2_scales: p.out_scales,
                ld_dst: p.n as u64,
                relu2_cap: p.relu2_cap,
                ntok: p.m as i32,
                n_rows: p.n as i32,
                tok_tiles,
                row_tiles,
                group,
                k_tiles: nkt as i32,
                tiles,
                bf16: 0,
                wide: 1,
                pdl: u32::from(p.enable_pdl),
                _pad: [0; 3],
            };
            let sm_count = (self.rt.info.sm_count as u32).max(1);
            let grid_x = (tiles as u32).min(sm_count).max(1);
            let mut args: [*mut c_void; 1] = [&mut tma_args as *mut Mx8DenseTmaArgs as *mut c_void];
            let cfg = PdlLaunchConfig::new(
                [grid_x, 1, 1],
                [416, 1, 1],
                MX8_TMA_SMEM_BYTES,
                p.enable_pdl,
            );
            return unsafe { cfg.launch(&self.rt, tma_fn, stream, &mut args) };
        }

        let func = self.mx8_dense_cpasync_relu2_fn.ok_or_else(|| {
            CudaError::Unsupported(
                "mxfp8_dense_planes_relu2 requires fp8_tc or mxfp_block_tc".to_string(),
            )
        })?;
        let mut ntok = p.m as i32;
        let mut n_rows = p.n as i32;
        let mut k_cols = p.k as i32;
        let mut pdl = u32::from(p.enable_pdl);
        let mut args: [*mut c_void; 10] = [
            &mut p.a_codes as *mut CuDevicePtr as *mut c_void,
            &mut p.a_scales as *mut CuDevicePtr as *mut c_void,
            &mut p.w as *mut CuDevicePtr as *mut c_void,
            &mut p.out_codes as *mut CuDevicePtr as *mut c_void,
            &mut p.out_scales as *mut CuDevicePtr as *mut c_void,
            &mut p.relu2_cap as *mut f32 as *mut c_void,
            &mut ntok as *mut i32 as *mut c_void,
            &mut n_rows as *mut i32 as *mut c_void,
            &mut k_cols as *mut i32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new(
            [
                p.m.div_ceil(128).saturating_mul(p.n.div_ceil(128)).max(1),
                1,
                1,
            ],
            [256, 1, 1],
            MX8_CPASYNC_SMEM_BYTES,
            p.enable_pdl,
        );
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn mxfp8_prefill_gemm_native(
        &self,
        stream: CuStream,
        p: MxFp8PrefillGemmParams,
    ) -> Result<(), CudaError> {
        if p.m == 0 || p.n == 0 || p.k == 0 {
            return Ok(());
        }
        if !p.k.is_multiple_of(128) {
            return Err(CudaError::InvalidArg(format!(
                "mxfp8_prefill_gemm_native K={} must be multiple of 128",
                p.k
            )));
        }
        let x_elem_bytes: usize = match p.x_dtype {
            DType::F32 => 4,
            DType::Bf16 => 2,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "mxfp8_prefill_gemm_native unsupported x_dtype {other:?}"
                )));
            }
        };
        let y_elem_bytes: usize = match p.y_dtype {
            DType::F32 => 4,
            DType::Bf16 => 2,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "mxfp8_prefill_gemm_native unsupported y_dtype {other:?}"
                )));
            }
        };

        let min_one = mxfp8_planes_bytes(1, p.k);
        if p.scratch == 0 || p.scratch_bytes < min_one {
            return Err(CudaError::InvalidArg(format!(
                "mxfp8_prefill_gemm_native scratch {} < minimum {} bytes for K={}",
                p.scratch_bytes, min_one, p.k
            )));
        }

        let per_row_est = (p.k as usize) + (p.k as usize / 32);
        let mut max_m =
            ((p.scratch_bytes.saturating_sub(512)) / per_row_est.max(1)).clamp(1, p.m as usize);
        while max_m > 1 && mxfp8_planes_bytes(max_m as u32, p.k) > p.scratch_bytes {
            max_m -= 1;
        }

        let m_usize = p.m as usize;
        let k_usize = p.k as usize;
        let n_usize = p.n as usize;
        let mut m_start = 0usize;
        while m_start < m_usize {
            let cur_m = (m_usize - m_start).min(max_m);
            let sc_off = mxfp8_planes_scale_offset(cur_m as u32, p.k);
            let codes_ptr = p.scratch;
            let scales_ptr = p.scratch + sc_off as u64;
            let x_src = p.x + (m_start * k_usize * x_elem_bytes) as u64;
            let y_dst = p.y + (m_start * n_usize * y_elem_bytes) as u64;

            self.mxfp8_quantize_planes(
                stream,
                MxFp8QuantizePlanesParams {
                    x: x_src,
                    row_ids: 0,
                    x_dtype: p.x_dtype,
                    out_codes: codes_ptr,
                    out_scales: scales_ptr,
                    rows: cur_m as u32,
                    cols: p.k,
                    enable_pdl: p.enable_pdl,
                },
            )?;

            self.mxfp8_dense_planes(
                stream,
                MxFp8DensePlanesParams {
                    a_codes: codes_ptr,
                    a_scales: scales_ptr,
                    w: p.w,
                    y: y_dst,
                    y_dtype: p.y_dtype,
                    ld_y: n_usize as u64,
                    m: cur_m as u32,
                    n: p.n,
                    k: p.k,
                    enable_pdl: p.enable_pdl,
                },
            )?;

            m_start += cur_m;
        }
        Ok(())
    }

    pub fn mxfp4_w4a8_plan_blocks(
        &self,
        stream: CuStream,
        mut p: MxFp4W4A8PlanBlocksParams,
    ) -> Result<(), CudaError> {
        if p.num_groups == 0 {
            return Ok(());
        }
        if p.block_tokens != 64 && p.block_tokens != 96 {
            return Err(CudaError::InvalidArg(format!(
                "mxfp4_w4a8_plan_blocks block_tokens={} must be 64 or 96",
                p.block_tokens
            )));
        }
        if p.num_groups > 1024 {
            return Err(CudaError::InvalidArg(format!(
                "mxfp4_w4a8_plan_blocks num_groups={} exceeds 1024",
                p.num_groups
            )));
        }
        let func = self.mxfp4_w4a8_plan_blocks_fn.ok_or_else(|| {
            CudaError::Unsupported("mxfp4_w4a8_plan_blocks requires tc_sm80".to_string())
        })?;
        let mut pdl = u32::from(p.enable_pdl);
        let mut args: [*mut c_void; 5] = [
            &mut p.group_offsets as *mut CuDevicePtr as *mut c_void,
            &mut p.num_groups as *mut u32 as *mut c_void,
            &mut p.blk_off as *mut CuDevicePtr as *mut c_void,
            &mut p.block_tokens as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let threads = p.num_groups.next_power_of_two().clamp(32, 1024);
        let cfg = PdlLaunchConfig::new([1, 1, 1], [threads, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn mxfp4_moe_w4a8_gemm(
        &self,
        stream: CuStream,
        p: MxFp4MoeW4A8Params,
    ) -> Result<(), CudaError> {
        if p.total_tasks == 0 || p.num_groups == 0 || p.n == 0 || p.k == 0 {
            return Ok(());
        }
        if !p.k.is_multiple_of(128) {
            return Err(CudaError::InvalidArg(format!(
                "mxfp4_moe_w4a8_gemm K={} must be multiple of 128",
                p.k
            )));
        }
        if p.colmajor_w4 && !p.n.is_multiple_of(128) {
            return Err(CudaError::InvalidArg(format!(
                "mxfp4_moe_w4a8_gemm colmajor_w4 requires N={} multiple of 128",
                p.n
            )));
        }
        if p.relu2_codes != 0 && !p.n.is_multiple_of(32) {
            return Err(CudaError::InvalidArg(format!(
                "mxfp4_moe_w4a8_gemm fused relu2 requires N={} multiple of 32",
                p.n
            )));
        }
        let bt = if p.block_tokens == 0 {
            mxfp4_w4a8_block_tokens(p.total_tasks, p.num_groups)
        } else if p.block_tokens == 64 || p.block_tokens == 96 {
            p.block_tokens
        } else {
            return Err(CudaError::InvalidArg(format!(
                "mxfp4_moe_w4a8_gemm block_tokens={} must be 0, 64, or 96",
                p.block_tokens
            )));
        };
        let is_bf16 = match p.out_dtype {
            DType::F32 => false,
            DType::Bf16 => true,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "mxfp4_moe_w4a8_gemm unsupported out_dtype {other:?}"
                )));
            }
        };
        let gather = !p.in_sorted_order && (p.task_token_ids != 0 || p.sorted_task_ids != 0);
        let (func, smem_bytes) = match (bt, p.colmajor_w4, gather) {
            (64, false, true) => (self.mxfp4_w4a8_moe_64_rm_gather_fn, W4A8_BT64_SMEM_BYTES),
            (64, false, false) => (self.mxfp4_w4a8_moe_64_rm_contig_fn, W4A8_BT64_SMEM_BYTES),
            (64, true, true) => (self.mxfp4_w4a8_moe_64_cm_gather_fn, W4A8_BT64_SMEM_BYTES),
            (64, true, false) => (self.mxfp4_w4a8_moe_64_cm_contig_fn, W4A8_BT64_SMEM_BYTES),
            (96, false, true) => (self.mxfp4_w4a8_moe_96_rm_gather_fn, W4A8_BT96_SMEM_BYTES),
            (96, false, false) => (self.mxfp4_w4a8_moe_96_rm_contig_fn, W4A8_BT96_SMEM_BYTES),
            (96, true, true) => (self.mxfp4_w4a8_moe_96_cm_gather_fn, W4A8_BT96_SMEM_BYTES),
            (96, true, false) => (self.mxfp4_w4a8_moe_96_cm_contig_fn, W4A8_BT96_SMEM_BYTES),
            _ => unreachable!(),
        };
        let func = func.ok_or_else(|| {
            CudaError::Unsupported("mxfp4_moe_w4a8_gemm requires tc_sm80".to_string())
        })?;
        let row_tiles = p.n.div_ceil(128);
        let max_blocks = mxfp4_w4a8_max_blocks(p.total_tasks, p.num_groups, bt);
        let grid_x = max_blocks.saturating_mul(row_tiles).max(1);
        let ld_dst = if p.ld_dst == 0 { p.n as u64 } else { p.ld_dst };
        let mut kern_args = W4A8MoeArgs {
            a_codes: p.a_codes,
            a_scales: p.a_scales,
            expert_table: p.expert_table,
            blob_offset_bytes: p.blob_offset_bytes,
            group_expert_ids: p.group_expert_ids,
            group_offsets: p.group_offsets,
            blk_off: p.blk_off,
            sorted_task_ids: p.sorted_task_ids,
            task_token_ids: p.task_token_ids,
            scatter_tok_ids: p.scatter_tok_ids,
            task_weights: p.task_weights,
            dst: p.dst,
            relu2_codes: p.relu2_codes,
            relu2_scales: p.relu2_scales,
            ld_dst,
            relu2_clamp: p.relu2_clamp,
            num_groups: p.num_groups,
            num_experts: p.num_experts,
            n_rows: p.n,
            k_cols: p.k,
            row_tiles,
            out_in_sorted_order: u32::from(p.out_in_sorted_order),
            bf16: u32::from(is_bf16),
            zero_missing: u32::from(p.zero_missing),
            pdl: u32::from(p.enable_pdl),
            _pad: 0,
        };
        let mut args: [*mut c_void; 1] = [&mut kern_args as *mut W4A8MoeArgs as *mut c_void];
        let cfg = PdlLaunchConfig::new([grid_x, 1, 1], [256, 1, 1], smem_bytes, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn verify_e2m1x4_to_e4m3x4(
        &self,
        stream: CuStream,
        mut in_raw16: CuDevicePtr,
        mut out_e4m3x4: CuDevicePtr,
        mut n: u32,
    ) -> Result<(), CudaError> {
        if n == 0 {
            return Ok(());
        }
        let func = self.verify_e2m1x4_to_e4m3x4_fn.ok_or_else(|| {
            CudaError::Unsupported("verify_e2m1x4_to_e4m3x4 unavailable".to_string())
        })?;
        let mut args: [*mut c_void; 3] = [
            &mut in_raw16 as *mut CuDevicePtr as *mut c_void,
            &mut out_e4m3x4 as *mut CuDevicePtr as *mut c_void,
            &mut n as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([n.div_ceil(128), 1, 1], [128, 1, 1], 0, false);
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn mx_head_proxy_pack(
        &self,
        stream: CuStream,
        mut p: MxHeadProxyPackParams,
    ) -> Result<(), CudaError> {
        if p.vocab == 0 || p.k == 0 {
            return Ok(());
        }
        if !p.k.is_multiple_of(128) {
            return Err(CudaError::InvalidArg(format!(
                "mx_head_proxy_pack K={} must be multiple of 128",
                p.k
            )));
        }
        let func = self.mx_head_proxy_pack_fn.ok_or_else(|| {
            CudaError::Unsupported("mx_head_proxy_pack requires SM120".to_string())
        })?;
        let (wq_off, sc_off, _, _) = mx_head_proxy_offsets(p.vocab, p.k);
        let mut wq_ptr = p.proxy_buf + wq_off as u64;
        let mut sc_ptr = p.proxy_buf + sc_off as u64;
        let mut n_chunks = p.k / 128;
        let mut pdl = u32::from(p.enable_pdl);
        let n_tiles = p.vocab.div_ceil(16);
        let mut args: [*mut c_void; 6] = [
            &mut p.head_mxfp8 as *mut CuDevicePtr as *mut c_void,
            &mut wq_ptr as *mut CuDevicePtr as *mut c_void,
            &mut sc_ptr as *mut CuDevicePtr as *mut c_void,
            &mut p.vocab as *mut u32 as *mut c_void,
            &mut n_chunks as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([n_chunks, n_tiles, 1], [256, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn mx_head_proxy_pack_subset(
        &self,
        stream: CuStream,
        mut p: MxHeadProxyPackSubsetParams,
    ) -> Result<(), CudaError> {
        if !p.row_offset.is_multiple_of(16) {
            return Err(CudaError::InvalidArg(format!(
                "mx_head_proxy_pack_subset row_offset={} must be multiple of 16",
                p.row_offset
            )));
        }
        if p.row_count == 0 || p.total_rows == 0 || p.full_vocab == 0 || p.k == 0 {
            return Ok(());
        }
        if !p.k.is_multiple_of(128) {
            return Err(CudaError::InvalidArg(format!(
                "mx_head_proxy_pack_subset K={} must be multiple of 128",
                p.k
            )));
        }
        if p.row_offset >= p.total_rows {
            return Err(CudaError::InvalidArg(format!(
                "mx_head_proxy_pack_subset row_offset={} >= total_rows={}",
                p.row_offset, p.total_rows
            )));
        }
        let func = self.mx_head_proxy_pack_subset_fn.ok_or_else(|| {
            CudaError::Unsupported("mx_head_proxy_pack_subset requires SM120".to_string())
        })?;
        let (wq_off, sc_off, _, _) = mx_head_proxy_offsets(p.total_rows, p.k);
        let mut wq_ptr = p.proxy_buf + wq_off as u64;
        let mut sc_ptr = p.proxy_buf + sc_off as u64;
        let mut n_chunks = p.k / 128;
        let mut pdl = u32::from(p.enable_pdl);
        let n_tiles = p.row_count.div_ceil(16);
        let mut args: [*mut c_void; 10] = [
            &mut p.head_mxfp8 as *mut CuDevicePtr as *mut c_void,
            &mut p.vocab_ids as *mut CuDevicePtr as *mut c_void,
            &mut wq_ptr as *mut CuDevicePtr as *mut c_void,
            &mut sc_ptr as *mut CuDevicePtr as *mut c_void,
            &mut p.row_offset as *mut u32 as *mut c_void,
            &mut p.row_count as *mut u32 as *mut c_void,
            &mut p.total_rows as *mut u32 as *mut c_void,
            &mut p.full_vocab as *mut u32 as *mut c_void,
            &mut n_chunks as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([n_chunks, n_tiles, 1], [256, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn mx_screen_top1_scratch_bytes(m: u32, k: u32) -> usize {
        let align256 = |v: usize| -> usize { (v + 255) & !255 };
        let q8_bytes = align256((m as usize) * (k as usize / 32) * 36);
        let max_cands = 512 * 8;
        let cand_vals = align256((m as usize) * max_cands * 4);
        let cand_ids = align256((m as usize) * max_cands * 4);
        let blk_vals = align256((m as usize) * 256 * 4);
        let blk_ids = align256((m as usize) * 256 * 4);
        let cta_lse = align256((m as usize) * 512 * 8);
        let blk_ex_lse = align256((m as usize) * 256 * 8);
        let blk_ap_lse = align256((m as usize) * 256 * 8);
        q8_bytes + cand_vals + cand_ids + blk_vals + blk_ids + cta_lse + blk_ex_lse + blk_ap_lse
    }

    pub fn mx_screen_top1(&self, stream: CuStream, p: MxScreenTop1Params) -> Result<(), CudaError> {
        self.mx_screen_top1_subset(
            stream,
            MxScreenTop1SubsetParams {
                w_mxfp8: p.w_mxfp8,
                proxy_buf: p.proxy_buf,
                vocab_ids: 0,
                x: p.x,
                scratch: p.scratch,
                scratch_bytes: p.scratch_bytes,
                out_token_ids: p.out_token_ids,
                out_values: p.out_values,
                out_probs: p.out_probs,
                m: p.m,
                vocab: p.vocab,
                full_vocab: p.vocab,
                k: p.k,
                enable_pdl: p.enable_pdl,
            },
        )
    }

    pub fn mx_screen_top1_subset(
        &self,
        stream: CuStream,
        mut p: MxScreenTop1SubsetParams,
    ) -> Result<(), CudaError> {
        if p.m == 0 || p.vocab == 0 || p.full_vocab == 0 || p.k == 0 {
            return Ok(());
        }
        if p.m > 8 || !p.k.is_multiple_of(128) {
            return Err(CudaError::InvalidArg(format!(
                "invalid mx_screen_top1 args m={} k={}",
                p.m, p.k
            )));
        }
        let need = Self::mx_screen_top1_scratch_bytes(p.m, p.k);
        if p.scratch == 0 || p.scratch_bytes < need {
            return Err(CudaError::InvalidArg(format!(
                "mx_screen_top1 scratch {} < required {}",
                p.scratch_bytes, need
            )));
        }
        let q_fn = self
            .mx_quantize_x_q8_1_and_reset_fn
            .ok_or_else(|| CudaError::Unsupported("mx_screen_top1 requires SM120".to_string()))?;
        let score_m1_w6 = self.mx_screen_p0_m1_w6_fn.unwrap();
        let score_m1_w8 = self.mx_screen_p0_m1_w8_fn.unwrap();
        let score_w6 = self.mx_screen_p0_score_w6_fn.unwrap();
        let score_w8 = self.mx_screen_p0_score_w8_fn.unwrap();
        let exact_fn = self.mx_screen_exact_block_fn.unwrap();
        let red_fn = self.mx_screen_final_reduce_fn.unwrap();

        let align256 = |v: usize| -> usize { (v + 255) & !255 };
        let n_blks = p.k / 32;
        let mut n_chunks = p.k / 128;
        let sm_count = (self.rt.info.sm_count as u32).max(1);
        let use_w6 = !n_chunks.is_multiple_of(8) && n_chunks.is_multiple_of(3);
        let (score_fn, warps, ctas_per_sm) = if p.m == 1 {
            if use_w6 {
                (score_m1_w6, 6u32, 2u32)
            } else {
                (score_m1_w8, 8u32, 2u32)
            }
        } else if use_w6 {
            (score_w6, 6u32, 2u32)
        } else {
            (score_w8, 8u32, 2u32)
        };
        let tiles_16 = p.vocab.div_ceil(16);
        let max_ctas = (sm_count * ctas_per_sm).clamp(1, 512);
        let score_grid = tiles_16.min(max_ctas).max(1);
        let mut n_cands = score_grid * 4;
        let exact_grid = n_cands.div_ceil(8).min(sm_count).clamp(1, 256);

        let q8_bytes = align256((p.m as usize) * (n_blks as usize) * 36);
        let cand_vals_bytes = align256((p.m as usize) * (n_cands as usize) * 4);
        let cand_ids_bytes = align256((p.m as usize) * (n_cands as usize) * 4);
        let blk_vals_bytes = align256((p.m as usize) * (exact_grid as usize) * 4);
        let blk_ids_bytes = align256((p.m as usize) * (exact_grid as usize) * 4);
        let cta_lse_bytes = align256((p.m as usize) * (score_grid as usize) * 8);
        let blk_lse_bytes = align256((p.m as usize) * (exact_grid as usize) * 8);

        let mut q8_ptr = p.scratch;
        let mut cand_vals_ptr = q8_ptr + q8_bytes as u64;
        let mut cand_ids_ptr = cand_vals_ptr + cand_vals_bytes as u64;
        let mut blk_vals_ptr = cand_ids_ptr + cand_ids_bytes as u64;
        let mut blk_ids_ptr = blk_vals_ptr + blk_vals_bytes as u64;
        let mut cta_lse_ptr = if p.out_probs != 0 {
            blk_ids_ptr + blk_ids_bytes as u64
        } else {
            0
        };
        let mut blk_ex_lse_ptr = if p.out_probs != 0 {
            cta_lse_ptr + cta_lse_bytes as u64
        } else {
            0
        };
        let mut blk_ap_lse_ptr = if p.out_probs != 0 {
            blk_ex_lse_ptr + blk_lse_bytes as u64
        } else {
            0
        };
        let mut null_vs: CuDevicePtr = 0;
        let mut pdl = u32::from(p.enable_pdl);

        let mut q_args: [*mut c_void; 6] = [
            &mut p.x as *mut CuDevicePtr as *mut c_void,
            &mut q8_ptr as *mut CuDevicePtr as *mut c_void,
            &mut null_vs as *mut CuDevicePtr as *mut c_void,
            &mut p.m as *mut u32 as *mut c_void,
            &mut p.k as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let q_cfg =
            PdlLaunchConfig::new([n_blks.div_ceil(8), p.m, 1], [256, 1, 1], 0, p.enable_pdl);
        unsafe { q_cfg.launch(&self.rt, q_fn, stream, &mut q_args)? };

        let (wq_off, sc_off, _, _) = mx_head_proxy_offsets(p.vocab, p.k);
        let mut wq_ptr = p.proxy_buf + wq_off as u64;
        let mut sc_ptr = p.proxy_buf + sc_off as u64;
        if p.m == 1 {
            let score_smem = (n_blks * 2 + 2 * warps * 16 + 8) * 4;
            let mut s_args: [*mut c_void; 11] = [
                &mut wq_ptr as *mut CuDevicePtr as *mut c_void,
                &mut sc_ptr as *mut CuDevicePtr as *mut c_void,
                &mut q8_ptr as *mut CuDevicePtr as *mut c_void,
                &mut p.vocab_ids as *mut CuDevicePtr as *mut c_void,
                &mut cand_vals_ptr as *mut CuDevicePtr as *mut c_void,
                &mut cand_ids_ptr as *mut CuDevicePtr as *mut c_void,
                &mut cta_lse_ptr as *mut CuDevicePtr as *mut c_void,
                &mut p.vocab as *mut u32 as *mut c_void,
                &mut p.full_vocab as *mut u32 as *mut c_void,
                &mut n_chunks as *mut u32 as *mut c_void,
                &mut pdl as *mut u32 as *mut c_void,
            ];
            let s_cfg = PdlLaunchConfig::new(
                [score_grid, 1, 1],
                [warps * 32, 1, 1],
                score_smem,
                p.enable_pdl,
            );
            unsafe { s_cfg.launch(&self.rt, score_fn, stream, &mut s_args)? };
        } else {
            let score_smem = (n_blks * 16 + warps * 144 + 128) * 4;
            let mut s_args: [*mut c_void; 12] = [
                &mut wq_ptr as *mut CuDevicePtr as *mut c_void,
                &mut sc_ptr as *mut CuDevicePtr as *mut c_void,
                &mut q8_ptr as *mut CuDevicePtr as *mut c_void,
                &mut p.vocab_ids as *mut CuDevicePtr as *mut c_void,
                &mut cand_vals_ptr as *mut CuDevicePtr as *mut c_void,
                &mut cand_ids_ptr as *mut CuDevicePtr as *mut c_void,
                &mut cta_lse_ptr as *mut CuDevicePtr as *mut c_void,
                &mut p.vocab as *mut u32 as *mut c_void,
                &mut p.full_vocab as *mut u32 as *mut c_void,
                &mut n_chunks as *mut u32 as *mut c_void,
                &mut p.m as *mut u32 as *mut c_void,
                &mut pdl as *mut u32 as *mut c_void,
            ];
            let s_cfg = PdlLaunchConfig::new(
                [score_grid, 1, 1],
                [warps * 32, 1, 1],
                score_smem,
                p.enable_pdl,
            );
            unsafe { s_cfg.launch(&self.rt, score_fn, stream, &mut s_args)? };
        }

        let mut e_args: [*mut c_void; 15] = [
            &mut p.w_mxfp8 as *mut CuDevicePtr as *mut c_void,
            &mut p.x as *mut CuDevicePtr as *mut c_void,
            &mut p.vocab_ids as *mut CuDevicePtr as *mut c_void,
            &mut cand_vals_ptr as *mut CuDevicePtr as *mut c_void,
            &mut cand_ids_ptr as *mut CuDevicePtr as *mut c_void,
            &mut blk_vals_ptr as *mut CuDevicePtr as *mut c_void,
            &mut blk_ids_ptr as *mut CuDevicePtr as *mut c_void,
            &mut blk_ex_lse_ptr as *mut CuDevicePtr as *mut c_void,
            &mut blk_ap_lse_ptr as *mut CuDevicePtr as *mut c_void,
            &mut n_cands as *mut u32 as *mut c_void,
            &mut p.vocab as *mut u32 as *mut c_void,
            &mut p.full_vocab as *mut u32 as *mut c_void,
            &mut n_chunks as *mut u32 as *mut c_void,
            &mut p.k as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let e_cfg = PdlLaunchConfig::new([exact_grid, p.m, 1], [256, 1, 1], 0, p.enable_pdl);
        unsafe { e_cfg.launch(&self.rt, exact_fn, stream, &mut e_args)? };

        let mut n_blocks = exact_grid;
        let mut n_p0_blocks = score_grid;
        let mut r_args: [*mut c_void; 11] = [
            &mut blk_vals_ptr as *mut CuDevicePtr as *mut c_void,
            &mut blk_ids_ptr as *mut CuDevicePtr as *mut c_void,
            &mut cta_lse_ptr as *mut CuDevicePtr as *mut c_void,
            &mut blk_ex_lse_ptr as *mut CuDevicePtr as *mut c_void,
            &mut blk_ap_lse_ptr as *mut CuDevicePtr as *mut c_void,
            &mut p.out_token_ids as *mut CuDevicePtr as *mut c_void,
            &mut p.out_values as *mut CuDevicePtr as *mut c_void,
            &mut p.out_probs as *mut CuDevicePtr as *mut c_void,
            &mut n_blocks as *mut u32 as *mut c_void,
            &mut n_p0_blocks as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let r_cfg = PdlLaunchConfig::new([p.m, 1, 1], [128, 1, 1], 0, p.enable_pdl);
        unsafe { r_cfg.launch(&self.rt, red_fn, stream, &mut r_args) }
    }

    pub fn stamp_globaltimer_u64(
        &self,
        stream: CuStream,
        mut dst: CuDevicePtr,
        mut idx: u32,
        enable_pdl: bool,
    ) -> Result<(), CudaError> {
        let mut pdl = self.rt.pdl_arg(enable_pdl);
        let mut args: [*mut c_void; 3] = [
            &mut dst as *mut CuDevicePtr as *mut c_void,
            &mut idx as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([1, 1, 1], [1, 1, 1], 0, pdl != 0);
        unsafe { cfg.launch(&self.rt, self.stamp_globaltimer_u64, stream, &mut args) }
    }

    pub fn mx_vhead_vs_offset(m: u32, k: u32) -> usize {
        let align256 = |v: usize| -> usize { (v + 255) & !255 };
        align256((m as usize) * (k as usize / 32) * 36)
    }

    pub fn mx_vhead_scratch_bytes(m: u32, k: u32) -> usize {
        let align256 = |v: usize| -> usize { (v + 255) & !255 };
        let q8_bytes = Self::mx_vhead_vs_offset(m, k);
        let vs_bytes = align256(VHEAD_SCRATCH_STRUCT_BYTES);
        q8_bytes + vs_bytes
    }

    pub fn mx_vhead(&self, stream: CuStream, p: MxVheadParams) -> Result<(), CudaError> {
        self.mx_vhead_with_pmax(
            stream,
            MxVheadWithPmaxParams {
                w_mxfp8: p.w_mxfp8,
                proxy_buf: p.proxy_buf,
                x: p.x,
                y: p.y,
                ld_y: p.ld_y,
                scratch: p.scratch,
                scratch_bytes: p.scratch_bytes,
                out_token_ids: p.out_token_ids,
                out_pmax: 0,
                m: p.m,
                vocab: p.vocab,
                k: p.k,
                enable_pdl: p.enable_pdl,
            },
        )
    }

    pub fn mx_vhead_with_pmax(
        &self,
        stream: CuStream,
        mut p: MxVheadWithPmaxParams,
    ) -> Result<(), CudaError> {
        if p.m == 0 || p.vocab == 0 || p.k == 0 {
            return Ok(());
        }
        if p.m > 8 || !p.k.is_multiple_of(128) {
            return Err(CudaError::InvalidArg(format!(
                "invalid mx_vhead args m={} k={}",
                p.m, p.k
            )));
        }
        let need = Self::mx_vhead_scratch_bytes(p.m, p.k);
        if p.scratch == 0 || p.scratch_bytes < need {
            return Err(CudaError::InvalidArg(format!(
                "mx_vhead scratch {} < required {}",
                p.scratch_bytes, need
            )));
        }
        let q_fn = self
            .mx_quantize_x_q8_1_and_reset_fn
            .ok_or_else(|| CudaError::Unsupported("mx_vhead requires SM120".to_string()))?;
        let score_w6 = self.mx_vhead_score_2bit_w6_fn.unwrap();
        let score_w8 = self.mx_vhead_score_2bit_w8_fn.unwrap();
        let rescore_fn = self.mx_vhead_rescore_exact_fn.unwrap();
        let fallback_fn = self.mx_vhead_exact_fallback_fn.unwrap();
        let argmax_fn = self.mx_vhead_argmax_cols_fn.unwrap();

        let align256 = |v: usize| -> usize { (v + 255) & !255 };
        let n_blks = p.k / 32;
        let mut n_chunks = p.k / 128;
        let sm_count = (self.rt.info.sm_count as u32).max(1);
        let mut ld_y = if p.ld_y == 0 { p.vocab as u64 } else { p.ld_y };

        let q8_bytes = align256((p.m as usize) * (n_blks as usize) * 36);
        let mut q8_ptr = p.scratch;
        let mut vs_ptr = q8_ptr + q8_bytes as u64;
        let mut compute_pmax = u32::from(p.out_pmax != 0);
        let mut pdl = u32::from(p.enable_pdl);

        let mut q_args: [*mut c_void; 6] = [
            &mut p.x as *mut CuDevicePtr as *mut c_void,
            &mut q8_ptr as *mut CuDevicePtr as *mut c_void,
            &mut vs_ptr as *mut CuDevicePtr as *mut c_void,
            &mut p.m as *mut u32 as *mut c_void,
            &mut p.k as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let q_cfg = PdlLaunchConfig::new(
            [n_blks.div_ceil(8).max(1), p.m, 1],
            [256, 1, 1],
            0,
            p.enable_pdl,
        );
        unsafe { q_cfg.launch(&self.rt, q_fn, stream, &mut q_args)? };

        let (wq_off, sc_off, _, _) = mx_head_proxy_offsets(p.vocab, p.k);
        let mut wq_ptr = p.proxy_buf + wq_off as u64;
        let mut sc_ptr = p.proxy_buf + sc_off as u64;
        let use_w6 = !n_chunks.is_multiple_of(8) && n_chunks.is_multiple_of(3);
        let (score_fn, warps) = if use_w6 {
            (score_w6, 6u32)
        } else {
            (score_w8, 8u32)
        };
        let tiles_16 = p.vocab.div_ceil(16);
        let score_grid = tiles_16.min(sm_count * 2).clamp(1, 168);
        let score_smem = (n_blks * 16 + warps * 144) * 4;
        let mut s_args: [*mut c_void; 11] = [
            &mut wq_ptr as *mut CuDevicePtr as *mut c_void,
            &mut sc_ptr as *mut CuDevicePtr as *mut c_void,
            &mut q8_ptr as *mut CuDevicePtr as *mut c_void,
            &mut p.y as *mut CuDevicePtr as *mut c_void,
            &mut vs_ptr as *mut CuDevicePtr as *mut c_void,
            &mut p.vocab as *mut u32 as *mut c_void,
            &mut n_chunks as *mut u32 as *mut c_void,
            &mut p.m as *mut u32 as *mut c_void,
            &mut ld_y as *mut u64 as *mut c_void,
            &mut compute_pmax as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let s_cfg = PdlLaunchConfig::new(
            [score_grid, 1, 1],
            [warps * 32, 1, 1],
            score_smem,
            p.enable_pdl,
        );
        unsafe { s_cfg.launch(&self.rt, score_fn, stream, &mut s_args)? };

        let rescore_grid = (sm_count * 2)
            .min(p.vocab.div_ceil(2048).max(1))
            .clamp(1, 128);
        let mut rs_args: [*mut c_void; 12] = [
            &mut p.w_mxfp8 as *mut CuDevicePtr as *mut c_void,
            &mut q8_ptr as *mut CuDevicePtr as *mut c_void,
            &mut p.y as *mut CuDevicePtr as *mut c_void,
            &mut vs_ptr as *mut CuDevicePtr as *mut c_void,
            &mut p.out_token_ids as *mut CuDevicePtr as *mut c_void,
            &mut p.out_pmax as *mut CuDevicePtr as *mut c_void,
            &mut p.vocab as *mut u32 as *mut c_void,
            &mut n_chunks as *mut u32 as *mut c_void,
            &mut p.m as *mut u32 as *mut c_void,
            &mut p.k as *mut u32 as *mut c_void,
            &mut ld_y as *mut u64 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let rs_cfg = PdlLaunchConfig::new([rescore_grid, 1, 1], [512, 1, 1], 0, p.enable_pdl);
        unsafe { rs_cfg.launch(&self.rt, rescore_fn, stream, &mut rs_args)? };

        let fb_grid = (sm_count * 2).min(p.vocab.div_ceil(16).max(1)).max(1);
        let mut fb_args: [*mut c_void; 10] = [
            &mut p.w_mxfp8 as *mut CuDevicePtr as *mut c_void,
            &mut q8_ptr as *mut CuDevicePtr as *mut c_void,
            &mut p.y as *mut CuDevicePtr as *mut c_void,
            &mut vs_ptr as *mut CuDevicePtr as *mut c_void,
            &mut p.vocab as *mut u32 as *mut c_void,
            &mut n_chunks as *mut u32 as *mut c_void,
            &mut p.m as *mut u32 as *mut c_void,
            &mut p.k as *mut u32 as *mut c_void,
            &mut ld_y as *mut u64 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let fb_cfg = PdlLaunchConfig::new([fb_grid, 1, 1], [256, 1, 1], 0, p.enable_pdl);
        unsafe { fb_cfg.launch(&self.rt, fallback_fn, stream, &mut fb_args)? };

        if p.out_token_ids != 0 || p.out_pmax != 0 {
            let mut am_args: [*mut c_void; 8] = [
                &mut p.y as *mut CuDevicePtr as *mut c_void,
                &mut vs_ptr as *mut CuDevicePtr as *mut c_void,
                &mut p.out_token_ids as *mut CuDevicePtr as *mut c_void,
                &mut p.out_pmax as *mut CuDevicePtr as *mut c_void,
                &mut p.vocab as *mut u32 as *mut c_void,
                &mut p.m as *mut u32 as *mut c_void,
                &mut ld_y as *mut u64 as *mut c_void,
                &mut pdl as *mut u32 as *mut c_void,
            ];
            let am_cfg = PdlLaunchConfig::new([p.m, 1, 1], [256, 1, 1], 0, p.enable_pdl);
            unsafe { am_cfg.launch(&self.rt, argmax_fn, stream, &mut am_args)? };
        }
        Ok(())
    }

    pub fn mx_sample_logits_top64_f32(
        &self,
        stream: CuStream,
        mut p: MxSampleLogitsTop64Params,
    ) -> Result<(), CudaError> {
        if p.m == 0 || p.vocab == 0 {
            return Ok(());
        }
        if p.m > 8 && p.vhead_vs_ptr != 0 {
            return Err(CudaError::InvalidArg(format!(
                "mx_sample_logits_top64_f32 m={} > 8 with vhead_vs_ptr",
                p.m
            )));
        }
        let func = self.mx_sample_logits_top64_f32_fn;
        let mut ld_y = if p.ld_y == 0 { p.vocab as u64 } else { p.ld_y };
        let mut pdl = u32::from(p.enable_pdl);
        let mut args: [*mut c_void; 14] = [
            &mut p.y as *mut CuDevicePtr as *mut c_void,
            &mut p.vhead_vs_ptr as *mut CuDevicePtr as *mut c_void,
            &mut p.out_token_ids as *mut CuDevicePtr as *mut c_void,
            &mut p.out_pmax as *mut CuDevicePtr as *mut c_void,
            &mut p.vocab as *mut u32 as *mut c_void,
            &mut p.m as *mut u32 as *mut c_void,
            &mut ld_y as *mut u64 as *mut c_void,
            &mut p.temperature as *mut f32 as *mut c_void,
            &mut p.top_p as *mut f32 as *mut c_void,
            &mut p.top_k as *mut u32 as *mut c_void,
            &mut p.min_p as *mut f32 as *mut c_void,
            &mut p.seed as *mut u64 as *mut c_void,
            &mut p.base_step as *mut u64 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([p.m, 1, 1], [256, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn mxfp4_quantize_x_3term(
        &self,
        stream: CuStream,
        mut p: MxFp4QuantizeXParams,
    ) -> Result<(), CudaError> {
        if p.rows == 0 || p.k == 0 {
            return Ok(());
        }
        if !p.k.is_multiple_of(32) {
            return Err(CudaError::InvalidArg(format!(
                "mxfp4_quantize_x_3term K={} must be multiple of 32",
                p.k
            )));
        }
        let func = self.mxfp4_quantize_x_3term_fn.ok_or_else(|| {
            CudaError::Unsupported("MXFP4 m16n8k64.mxf4 requires SM120".to_string())
        })?;
        let mut pdl = u32::from(p.enable_pdl);
        let n_blocks = p.k / 32;
        let grid_x = n_blocks.div_ceil(8);
        let mut args: [*mut c_void; 5] = [
            &mut p.x as *mut CuDevicePtr as *mut c_void,
            &mut p.out_q as *mut CuDevicePtr as *mut c_void,
            &mut p.rows as *mut u32 as *mut c_void,
            &mut p.k as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([grid_x, p.rows, 1], [256, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn mxfp4_moe_grouped_gemv_general(
        &self,
        stream: CuStream,
        mut p: MxFp4MoeGroupedGemvParams,
    ) -> Result<(), CudaError> {
        if p.num_tasks == 0 || p.n == 0 || p.k == 0 {
            return Ok(());
        }
        if !p.k.is_multiple_of(32) {
            return Err(CudaError::InvalidArg(format!(
                "mxfp4_moe_grouped_gemv_general K={} must be multiple of 32",
                p.k
            )));
        }
        let mut zero_missing = u32::from(p.zero_missing);
        let mut pdl = u32::from(p.enable_pdl);
        let grid_x = p.n.div_ceil(4);
        let mut args: [*mut c_void; 14] = [
            &mut p.x as *mut CuDevicePtr as *mut c_void,
            &mut p.expert_table as *mut CuDevicePtr as *mut c_void,
            &mut p.task_expert_ids as *mut CuDevicePtr as *mut c_void,
            &mut p.task_token_ids as *mut CuDevicePtr as *mut c_void,
            &mut p.task_weights as *mut CuDevicePtr as *mut c_void,
            &mut p.y as *mut CuDevicePtr as *mut c_void,
            &mut p.blob_offset_bytes as *mut u64 as *mut c_void,
            &mut p.num_tasks as *mut u32 as *mut c_void,
            &mut p.num_experts as *mut u32 as *mut c_void,
            &mut p.n as *mut u32 as *mut c_void,
            &mut p.k as *mut u32 as *mut c_void,
            &mut p.relu2_clamp as *mut f32 as *mut c_void,
            &mut zero_missing as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([grid_x, p.num_tasks, 1], [128, 1, 1], 0, p.enable_pdl);
        unsafe {
            cfg.launch(
                &self.rt,
                self.mxfp4_moe_grouped_gemv_general_fn,
                stream,
                &mut args,
            )
        }
    }

    pub fn mxfp4_moe_grouped_gemv(
        &self,
        stream: CuStream,
        mut p: MxFp4MoeGroupedGemvParams,
    ) -> Result<(), CudaError> {
        if p.num_tasks == 0 || p.n == 0 || p.k == 0 {
            return Ok(());
        }
        if !p.k.is_multiple_of(32) {
            return Err(CudaError::InvalidArg(format!(
                "mxfp4_moe_grouped_gemv K={} must be multiple of 32",
                p.k
            )));
        }
        let Some(func) = self.mxfp4_moe_grouped_gemv_fn else {
            return self.mxfp4_moe_grouped_gemv_general(stream, p);
        };
        let mut zero_missing = u32::from(p.zero_missing);
        let mut pdl = u32::from(p.enable_pdl);
        let grid_x = p.n.div_ceil(32);
        let block_x = if p.k >= 2048 && grid_x * p.num_tasks < 600 {
            256
        } else {
            128
        };
        let mut args: [*mut c_void; 14] = [
            &mut p.x as *mut CuDevicePtr as *mut c_void,
            &mut p.expert_table as *mut CuDevicePtr as *mut c_void,
            &mut p.task_expert_ids as *mut CuDevicePtr as *mut c_void,
            &mut p.task_token_ids as *mut CuDevicePtr as *mut c_void,
            &mut p.task_weights as *mut CuDevicePtr as *mut c_void,
            &mut p.y as *mut CuDevicePtr as *mut c_void,
            &mut p.blob_offset_bytes as *mut u64 as *mut c_void,
            &mut p.num_tasks as *mut u32 as *mut c_void,
            &mut p.num_experts as *mut u32 as *mut c_void,
            &mut p.n as *mut u32 as *mut c_void,
            &mut p.k as *mut u32 as *mut c_void,
            &mut p.relu2_clamp as *mut f32 as *mut c_void,
            &mut zero_missing as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([grid_x, p.num_tasks, 1], [block_x, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn mxfp4_moe_grouped_gemv_prequant(
        &self,
        stream: CuStream,
        mut p: MxFp4MoeGroupedGemvPrequantParams,
    ) -> Result<(), CudaError> {
        if p.num_tasks == 0 || p.n == 0 || p.k == 0 {
            return Ok(());
        }
        if !p.k.is_multiple_of(32) {
            return Err(CudaError::InvalidArg(format!(
                "mxfp4_moe_grouped_gemv_prequant K={} must be multiple of 32",
                p.k
            )));
        }
        let func = self.mxfp4_moe_grouped_gemv_prequant_fn.ok_or_else(|| {
            CudaError::Unsupported("MXFP4 m16n8k64.mxf4 requires SM120".to_string())
        })?;
        let mut zero_missing = u32::from(p.zero_missing);
        let mut pdl = u32::from(p.enable_pdl);
        let n_blocks = p.k / 32;
        if p.k <= 1024
            && n_blocks.is_multiple_of(8)
            && let Some(warp_fn) = self.mxfp4_moe_small_grouped_gemv_warp_prequant_fn
        {
            let mut zero_ptr: CuDevicePtr = 0;
            let mut num_groups = p.num_tasks;
            let mut args: [*mut c_void; 18] = [
                &mut p.qx as *mut CuDevicePtr as *mut c_void,
                &mut p.expert_table as *mut CuDevicePtr as *mut c_void,
                &mut p.task_expert_ids as *mut CuDevicePtr as *mut c_void,
                &mut p.task_token_ids as *mut CuDevicePtr as *mut c_void,
                &mut p.task_weights as *mut CuDevicePtr as *mut c_void,
                &mut zero_ptr as *mut CuDevicePtr as *mut c_void,
                &mut zero_ptr as *mut CuDevicePtr as *mut c_void,
                &mut zero_ptr as *mut CuDevicePtr as *mut c_void,
                &mut p.y as *mut CuDevicePtr as *mut c_void,
                &mut p.blob_offset_bytes as *mut u64 as *mut c_void,
                &mut num_groups as *mut u32 as *mut c_void,
                &mut p.num_tasks as *mut u32 as *mut c_void,
                &mut p.num_experts as *mut u32 as *mut c_void,
                &mut p.n as *mut u32 as *mut c_void,
                &mut p.k as *mut u32 as *mut c_void,
                &mut p.relu2_clamp as *mut f32 as *mut c_void,
                &mut zero_missing as *mut u32 as *mut c_void,
                &mut pdl as *mut u32 as *mut c_void,
            ];
            let smem_bytes = 4 * (16 * 8 * 17 + 16);
            let cfg = PdlLaunchConfig::new(
                [p.n.div_ceil(64), p.num_tasks, 1],
                [128, 1, 1],
                smem_bytes,
                p.enable_pdl,
            );
            return unsafe { cfg.launch(&self.rt, warp_fn, stream, &mut args) };
        }
        let grid_x = p.n.div_ceil(16);
        let block_x = if p.k >= 2048 && grid_x * p.num_tasks < 800 {
            256
        } else {
            128
        };
        let mut args: [*mut c_void; 14] = [
            &mut p.qx as *mut CuDevicePtr as *mut c_void,
            &mut p.expert_table as *mut CuDevicePtr as *mut c_void,
            &mut p.task_expert_ids as *mut CuDevicePtr as *mut c_void,
            &mut p.task_token_ids as *mut CuDevicePtr as *mut c_void,
            &mut p.task_weights as *mut CuDevicePtr as *mut c_void,
            &mut p.y as *mut CuDevicePtr as *mut c_void,
            &mut p.blob_offset_bytes as *mut u64 as *mut c_void,
            &mut p.num_tasks as *mut u32 as *mut c_void,
            &mut p.num_experts as *mut u32 as *mut c_void,
            &mut p.n as *mut u32 as *mut c_void,
            &mut p.k as *mut u32 as *mut c_void,
            &mut p.relu2_clamp as *mut f32 as *mut c_void,
            &mut zero_missing as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([grid_x, p.num_tasks, 1], [block_x, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn mxfp4_moe_prefill_tc16_general(
        &self,
        stream: CuStream,
        mut p: MxFp4MoePrefillGroupedGemmParams,
    ) -> Result<(), CudaError> {
        if p.num_tasks == 0 || p.n == 0 || p.k == 0 {
            return Ok(());
        }
        if !p.k.is_multiple_of(32) {
            return Err(CudaError::InvalidArg(format!(
                "mxfp4_moe_prefill_tc16_general K={} must be multiple of 32",
                p.k
            )));
        }
        let mut zero_missing = u32::from(p.zero_missing);
        let mut pdl = self.rt.pdl_arg(p.enable_pdl);
        let grid_x = p.n.div_ceil(64);
        let (grid_y, grid_z) = if p.group_offsets != 0 && p.group_expert_ids != 0 {
            if p.num_groups == 0 {
                return Ok(());
            }
            (p.num_groups, p.max_group_len.max(1).div_ceil(16))
        } else {
            (p.num_tasks, 1)
        };
        let mut args: [*mut c_void; 18] = [
            &mut p.x as *mut CuDevicePtr as *mut c_void,
            &mut p.expert_table as *mut CuDevicePtr as *mut c_void,
            &mut p.task_expert_ids as *mut CuDevicePtr as *mut c_void,
            &mut p.task_token_ids as *mut CuDevicePtr as *mut c_void,
            &mut p.task_weights as *mut CuDevicePtr as *mut c_void,
            &mut p.group_expert_ids as *mut CuDevicePtr as *mut c_void,
            &mut p.group_offsets as *mut CuDevicePtr as *mut c_void,
            &mut p.sorted_task_ids as *mut CuDevicePtr as *mut c_void,
            &mut p.y as *mut CuDevicePtr as *mut c_void,
            &mut p.blob_offset_bytes as *mut u64 as *mut c_void,
            &mut p.num_groups as *mut u32 as *mut c_void,
            &mut p.num_tasks as *mut u32 as *mut c_void,
            &mut p.num_experts as *mut u32 as *mut c_void,
            &mut p.n as *mut u32 as *mut c_void,
            &mut p.k as *mut u32 as *mut c_void,
            &mut p.relu2_clamp as *mut f32 as *mut c_void,
            &mut zero_missing as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([grid_x, grid_y, grid_z], [128, 1, 1], 0, p.enable_pdl);
        unsafe {
            cfg.launch(
                &self.rt,
                self.mxfp4_moe_prefill_tc16_general_fn,
                stream,
                &mut args,
            )
        }
    }

    pub fn mxfp4_moe_prefill_grouped_gemm_general(
        &self,
        stream: CuStream,
        mut p: MxFp4MoePrefillGroupedGemmParams,
    ) -> Result<(), CudaError> {
        if p.num_tasks == 0 || p.n == 0 || p.k == 0 {
            return Ok(());
        }
        if !p.k.is_multiple_of(32) {
            return Err(CudaError::InvalidArg(format!(
                "mxfp4_moe_prefill_grouped_gemm_general K={} must be multiple of 32",
                p.k
            )));
        }
        if p.group_offsets != 0
            && p.group_expert_ids != 0
            && p.max_group_len >= 6
            && self.rt.caps().tc_sm80
        {
            return self.mxfp4_moe_prefill_tc16_general(stream, p);
        }
        let mut zero_missing = u32::from(p.zero_missing);
        let mut pdl = self.rt.pdl_arg(p.enable_pdl);
        let grid_x = p.n.div_ceil(4);
        let (grid_y, grid_z) = if p.group_offsets != 0 && p.group_expert_ids != 0 {
            if p.num_groups == 0 {
                return Ok(());
            }
            (p.num_groups, p.max_group_len.max(1).div_ceil(4))
        } else {
            (p.num_tasks, 1)
        };
        let mut args: [*mut c_void; 18] = [
            &mut p.x as *mut CuDevicePtr as *mut c_void,
            &mut p.expert_table as *mut CuDevicePtr as *mut c_void,
            &mut p.task_expert_ids as *mut CuDevicePtr as *mut c_void,
            &mut p.task_token_ids as *mut CuDevicePtr as *mut c_void,
            &mut p.task_weights as *mut CuDevicePtr as *mut c_void,
            &mut p.group_expert_ids as *mut CuDevicePtr as *mut c_void,
            &mut p.group_offsets as *mut CuDevicePtr as *mut c_void,
            &mut p.sorted_task_ids as *mut CuDevicePtr as *mut c_void,
            &mut p.y as *mut CuDevicePtr as *mut c_void,
            &mut p.blob_offset_bytes as *mut u64 as *mut c_void,
            &mut p.num_groups as *mut u32 as *mut c_void,
            &mut p.num_tasks as *mut u32 as *mut c_void,
            &mut p.num_experts as *mut u32 as *mut c_void,
            &mut p.n as *mut u32 as *mut c_void,
            &mut p.k as *mut u32 as *mut c_void,
            &mut p.relu2_clamp as *mut f32 as *mut c_void,
            &mut zero_missing as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([grid_x, grid_y, grid_z], [128, 1, 1], 0, p.enable_pdl);
        unsafe {
            cfg.launch(
                &self.rt,
                self.mxfp4_moe_prefill_grouped_gemm_general_fn,
                stream,
                &mut args,
            )
        }
    }

    pub fn mxfp4_moe_prefill_grouped_gemm(
        &self,
        stream: CuStream,
        mut p: MxFp4MoePrefillGroupedGemmParams,
    ) -> Result<(), CudaError> {
        if p.num_tasks == 0 || p.n == 0 || p.k == 0 {
            return Ok(());
        }
        if !p.k.is_multiple_of(32) {
            return Err(CudaError::InvalidArg(format!(
                "mxfp4_moe_prefill_grouped_gemm K={} must be multiple of 32",
                p.k
            )));
        }
        let Some(func) = self.mxfp4_moe_prefill_grouped_gemm_fn else {
            return self.mxfp4_moe_prefill_grouped_gemm_general(stream, p);
        };
        let mut zero_missing = u32::from(p.zero_missing);
        let mut pdl = u32::from(p.enable_pdl);
        let grid_x = p.n.div_ceil(128);
        let (grid_y, grid_z) = if p.group_offsets != 0 && p.group_expert_ids != 0 {
            if p.num_groups == 0 {
                return Ok(());
            }
            (p.num_groups, p.max_group_len.max(1).div_ceil(32))
        } else {
            (p.num_tasks, 1)
        };
        let mut args: [*mut c_void; 18] = [
            &mut p.x as *mut CuDevicePtr as *mut c_void,
            &mut p.expert_table as *mut CuDevicePtr as *mut c_void,
            &mut p.task_expert_ids as *mut CuDevicePtr as *mut c_void,
            &mut p.task_token_ids as *mut CuDevicePtr as *mut c_void,
            &mut p.task_weights as *mut CuDevicePtr as *mut c_void,
            &mut p.group_expert_ids as *mut CuDevicePtr as *mut c_void,
            &mut p.group_offsets as *mut CuDevicePtr as *mut c_void,
            &mut p.sorted_task_ids as *mut CuDevicePtr as *mut c_void,
            &mut p.y as *mut CuDevicePtr as *mut c_void,
            &mut p.blob_offset_bytes as *mut u64 as *mut c_void,
            &mut p.num_groups as *mut u32 as *mut c_void,
            &mut p.num_tasks as *mut u32 as *mut c_void,
            &mut p.num_experts as *mut u32 as *mut c_void,
            &mut p.n as *mut u32 as *mut c_void,
            &mut p.k as *mut u32 as *mut c_void,
            &mut p.relu2_clamp as *mut f32 as *mut c_void,
            &mut zero_missing as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([grid_x, grid_y, grid_z], [128, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn mxfp4_moe_prefill_grouped_gemm_prequant(
        &self,
        stream: CuStream,
        mut p: MxFp4MoePrefillGroupedGemmPrequantParams,
    ) -> Result<(), CudaError> {
        if p.num_tasks == 0 || p.n == 0 || p.k == 0 {
            return Ok(());
        }
        if !p.k.is_multiple_of(32) {
            return Err(CudaError::InvalidArg(format!(
                "mxfp4_moe_prefill_grouped_gemm_prequant K={} must be multiple of 32",
                p.k
            )));
        }
        let func = self
            .mxfp4_moe_prefill_grouped_gemm_prequant_fn
            .ok_or_else(|| {
                CudaError::Unsupported("MXFP4 m16n8k64.mxf4 requires SM120".to_string())
            })?;
        let mut zero_missing = u32::from(p.zero_missing);
        let mut pdl = u32::from(p.enable_pdl);
        if p.max_group_len <= 8
            && p.group_offsets != 0
            && p.group_expert_ids != 0
            && let Some(small_fn) = self.mxfp4_moe_small_grouped_gemv_prequant_fn
        {
            if p.num_groups == 0 {
                return Ok(());
            }
            let mut args: [*mut c_void; 18] = [
                &mut p.qx as *mut CuDevicePtr as *mut c_void,
                &mut p.expert_table as *mut CuDevicePtr as *mut c_void,
                &mut p.task_expert_ids as *mut CuDevicePtr as *mut c_void,
                &mut p.task_token_ids as *mut CuDevicePtr as *mut c_void,
                &mut p.task_weights as *mut CuDevicePtr as *mut c_void,
                &mut p.group_expert_ids as *mut CuDevicePtr as *mut c_void,
                &mut p.group_offsets as *mut CuDevicePtr as *mut c_void,
                &mut p.sorted_task_ids as *mut CuDevicePtr as *mut c_void,
                &mut p.y as *mut CuDevicePtr as *mut c_void,
                &mut p.blob_offset_bytes as *mut u64 as *mut c_void,
                &mut p.num_groups as *mut u32 as *mut c_void,
                &mut p.num_tasks as *mut u32 as *mut c_void,
                &mut p.num_experts as *mut u32 as *mut c_void,
                &mut p.n as *mut u32 as *mut c_void,
                &mut p.k as *mut u32 as *mut c_void,
                &mut p.relu2_clamp as *mut f32 as *mut c_void,
                &mut zero_missing as *mut u32 as *mut c_void,
                &mut pdl as *mut u32 as *mut c_void,
            ];
            let warp_grid_x = p.n.div_ceil(64);
            if (p.k <= 1024 || warp_grid_x.saturating_mul(p.num_groups) >= 164)
                && let Some(warp_fn) = self.mxfp4_moe_small_grouped_gemv_warp_prequant_fn
            {
                let n_blocks = p.k / 32;
                let smem_bytes = if n_blocks.is_multiple_of(8) {
                    4 * (16 * 8 * 17 + 16)
                } else {
                    0
                };
                let cfg = PdlLaunchConfig::new(
                    [warp_grid_x, p.num_groups, 1],
                    [128, 1, 1],
                    smem_bytes,
                    p.enable_pdl,
                );
                return unsafe { cfg.launch(&self.rt, warp_fn, stream, &mut args) };
            }
            let grid_x = p.n.div_ceil(16);
            let block_x = if p.k >= 2048 && grid_x * p.num_groups < 800 {
                256
            } else {
                128
            };
            let cfg =
                PdlLaunchConfig::new([grid_x, p.num_groups, 1], [block_x, 1, 1], 0, p.enable_pdl);
            return unsafe { cfg.launch(&self.rt, small_fn, stream, &mut args) };
        }
        let mut args: [*mut c_void; 18] = [
            &mut p.qx as *mut CuDevicePtr as *mut c_void,
            &mut p.expert_table as *mut CuDevicePtr as *mut c_void,
            &mut p.task_expert_ids as *mut CuDevicePtr as *mut c_void,
            &mut p.task_token_ids as *mut CuDevicePtr as *mut c_void,
            &mut p.task_weights as *mut CuDevicePtr as *mut c_void,
            &mut p.group_expert_ids as *mut CuDevicePtr as *mut c_void,
            &mut p.group_offsets as *mut CuDevicePtr as *mut c_void,
            &mut p.sorted_task_ids as *mut CuDevicePtr as *mut c_void,
            &mut p.y as *mut CuDevicePtr as *mut c_void,
            &mut p.blob_offset_bytes as *mut u64 as *mut c_void,
            &mut p.num_groups as *mut u32 as *mut c_void,
            &mut p.num_tasks as *mut u32 as *mut c_void,
            &mut p.num_experts as *mut u32 as *mut c_void,
            &mut p.n as *mut u32 as *mut c_void,
            &mut p.k as *mut u32 as *mut c_void,
            &mut p.relu2_clamp as *mut f32 as *mut c_void,
            &mut zero_missing as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        if p.k.is_multiple_of(128)
            && p.blob_offset_bytes.is_multiple_of(4)
            && p.group_offsets != 0
            && p.group_expert_ids != 0
        {
            if p.num_groups == 0 {
                return Ok(());
            }
            if p.max_group_len <= 32
                && let Some(f_64x32) = self.mxfp4_moe_prefill_gemm_pq_64x32_fn
            {
                let cfg = PdlLaunchConfig::new(
                    [p.n.div_ceil(64), p.num_groups, 1],
                    [128, 1, 1],
                    0,
                    p.enable_pdl,
                );
                return unsafe { cfg.launch(&self.rt, f_64x32, stream, &mut args) };
            }
            if p.n <= 1024
                && p.num_groups <= 32
                && let Some(f_64x64) = self.mxfp4_moe_prefill_gemm_pq_64x64_fn
            {
                let cfg = PdlLaunchConfig::new(
                    [
                        p.n.div_ceil(64),
                        p.num_groups,
                        p.max_group_len.max(1).div_ceil(64),
                    ],
                    [256, 1, 1],
                    0,
                    p.enable_pdl,
                );
                return unsafe { cfg.launch(&self.rt, f_64x64, stream, &mut args) };
            }
            if let Some(f_128x64) = self.mxfp4_moe_prefill_gemm_pq_128x64_fn {
                let cfg = PdlLaunchConfig::new(
                    [
                        p.n.div_ceil(128),
                        p.num_groups,
                        p.max_group_len.max(1).div_ceil(64),
                    ],
                    [256, 1, 1],
                    0,
                    p.enable_pdl,
                );
                return unsafe { cfg.launch(&self.rt, f_128x64, stream, &mut args) };
            }
        }
        let grid_x = p.n.div_ceil(128);
        let (grid_y, grid_z) = if p.group_offsets != 0 && p.group_expert_ids != 0 {
            if p.num_groups == 0 {
                return Ok(());
            }
            (p.num_groups, p.max_group_len.max(1).div_ceil(32))
        } else {
            (p.num_tasks, 1)
        };
        let cfg = PdlLaunchConfig::new([grid_x, grid_y, grid_z], [128, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn gdp_conv_prep(
        &self,
        stream: CuStream,
        mut p: GdpConvPrepParams,
    ) -> Result<(), CudaError> {
        if p.batch == 0 || p.tokens_per_seq == 0 || p.conv_cols == 0 {
            return Ok(());
        }
        let mut pdl = u32::from(p.enable_pdl);
        let grid_x = p.conv_cols.div_ceil(256);
        if p.tokens_per_seq > 16 {
            let grid_y = p.tokens_per_seq.div_ceil(16);
            let mut args: [*mut c_void; 10] = [
                &mut p.proj as *mut CuDevicePtr as *mut c_void,
                &mut p.conv_w as *mut CuDevicePtr as *mut c_void,
                &mut p.conv_state as *mut CuDevicePtr as *mut c_void,
                &mut p.conv_state_ptrs as *mut CuDevicePtr as *mut c_void,
                &mut p.y_out as *mut CuDevicePtr as *mut c_void,
                &mut p.batch as *mut u32 as *mut c_void,
                &mut p.tokens_per_seq as *mut u32 as *mut c_void,
                &mut p.conv_cols as *mut u32 as *mut c_void,
                &mut p.proj_stride as *mut u32 as *mut c_void,
                &mut pdl as *mut u32 as *mut c_void,
            ];
            let cfg = PdlLaunchConfig::new([grid_x, grid_y, p.batch], [256, 1, 1], 0, p.enable_pdl);
            unsafe { cfg.launch(&self.rt, self.gdp_conv_prep_prompt_fn, stream, &mut args) }?;
            let mut st_args: [*mut c_void; 8] = [
                &mut p.proj as *mut CuDevicePtr as *mut c_void,
                &mut p.conv_state as *mut CuDevicePtr as *mut c_void,
                &mut p.conv_state_ptrs as *mut CuDevicePtr as *mut c_void,
                &mut p.batch as *mut u32 as *mut c_void,
                &mut p.tokens_per_seq as *mut u32 as *mut c_void,
                &mut p.conv_cols as *mut u32 as *mut c_void,
                &mut p.proj_stride as *mut u32 as *mut c_void,
                &mut pdl as *mut u32 as *mut c_void,
            ];
            let st_cfg = PdlLaunchConfig::new([grid_x, p.batch, 1], [256, 1, 1], 0, p.enable_pdl);
            return unsafe {
                st_cfg.launch(
                    &self.rt,
                    self.gdp_conv_state_update_fn,
                    stream,
                    &mut st_args,
                )
            };
        }
        let mut args: [*mut c_void; 10] = [
            &mut p.proj as *mut CuDevicePtr as *mut c_void,
            &mut p.conv_w as *mut CuDevicePtr as *mut c_void,
            &mut p.conv_state as *mut CuDevicePtr as *mut c_void,
            &mut p.conv_state_ptrs as *mut CuDevicePtr as *mut c_void,
            &mut p.y_out as *mut CuDevicePtr as *mut c_void,
            &mut p.batch as *mut u32 as *mut c_void,
            &mut p.tokens_per_seq as *mut u32 as *mut c_void,
            &mut p.conv_cols as *mut u32 as *mut c_void,
            &mut p.proj_stride as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([grid_x, p.batch, 1], [256, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, self.gdp_conv_prep_fn, stream, &mut args) }
    }

    pub fn gdp_scan(&self, stream: CuStream, mut p: GdpScanParams) -> Result<(), CudaError> {
        if p.batch == 0 || p.tokens_per_seq == 0 || p.n_heads == 0 {
            return Ok(());
        }
        if p.qk_dim > 128 || p.v_dim > 64 || p.num_householder > 3 || !p.v_dim.is_multiple_of(8) {
            return Err(CudaError::InvalidArg(format!(
                "invalid gdp_scan dims qk={} v={} hh={}",
                p.qk_dim, p.v_dim, p.num_householder
            )));
        }
        let mut pdl = u32::from(p.enable_pdl);
        let mut args: [*mut c_void; 16] = [
            &mut p.conv_y as *mut CuDevicePtr as *mut c_void,
            &mut p.ab as *mut CuDevicePtr as *mut c_void,
            &mut p.a_log as *mut CuDevicePtr as *mut c_void,
            &mut p.dt_bias as *mut CuDevicePtr as *mut c_void,
            &mut p.s_state as *mut CuDevicePtr as *mut c_void,
            &mut p.s_state_ptrs as *mut CuDevicePtr as *mut c_void,
            &mut p.out as *mut CuDevicePtr as *mut c_void,
            &mut p.batch as *mut u32 as *mut c_void,
            &mut p.tokens_per_seq as *mut u32 as *mut c_void,
            &mut p.n_heads as *mut u32 as *mut c_void,
            &mut p.qk_dim as *mut u32 as *mut c_void,
            &mut p.v_dim as *mut u32 as *mut c_void,
            &mut p.num_householder as *mut u32 as *mut c_void,
            &mut p.conv_cols as *mut u32 as *mut c_void,
            &mut p.ab_stride as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([p.n_heads, p.batch, 1], [256, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, self.gdp_scan_fn, stream, &mut args) }
    }

    pub fn gdp_gram(&self, stream: CuStream, mut p: GdpGramParams) -> Result<(), CudaError> {
        if p.batch == 0 || p.tokens_per_seq == 0 || p.n_heads == 0 {
            return Ok(());
        }
        if p.qk_dim > 128 || p.v_dim > 64 {
            return Err(CudaError::InvalidArg(format!(
                "invalid gdp_gram dims qk={} v={}",
                p.qk_dim, p.v_dim
            )));
        }
        let mut pdl = u32::from(p.enable_pdl);
        let n_chunks = p.tokens_per_seq.div_ceil(16);
        let mut args: [*mut c_void; 19] = [
            &mut p.conv_y as *mut CuDevicePtr as *mut c_void,
            &mut p.ab as *mut CuDevicePtr as *mut c_void,
            &mut p.a_log as *mut CuDevicePtr as *mut c_void,
            &mut p.dt_bias as *mut CuDevicePtr as *mut c_void,
            &mut p.q_normed as *mut CuDevicePtr as *mut c_void,
            &mut p.k_normed as *mut CuDevicePtr as *mut c_void,
            &mut p.v_out as *mut CuDevicePtr as *mut c_void,
            &mut p.decay_out as *mut CuDevicePtr as *mut c_void,
            &mut p.beta_out as *mut CuDevicePtr as *mut c_void,
            &mut p.gram_kk as *mut CuDevicePtr as *mut c_void,
            &mut p.gram_kq as *mut CuDevicePtr as *mut c_void,
            &mut p.batch as *mut u32 as *mut c_void,
            &mut p.tokens_per_seq as *mut u32 as *mut c_void,
            &mut p.n_heads as *mut u32 as *mut c_void,
            &mut p.qk_dim as *mut u32 as *mut c_void,
            &mut p.v_dim as *mut u32 as *mut c_void,
            &mut p.conv_cols as *mut u32 as *mut c_void,
            &mut p.ab_stride as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg =
            PdlLaunchConfig::new([n_chunks, p.n_heads, p.batch], [256, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, self.gdp_gram_fn, stream, &mut args) }
    }

    pub fn gdp_scan_prompt(
        &self,
        stream: CuStream,
        mut p: GdpScanPromptParams,
    ) -> Result<(), CudaError> {
        if p.batch == 0 || p.tokens_per_seq == 0 || p.n_heads == 0 {
            return Ok(());
        }
        if p.qk_dim > 128 || p.v_dim > 64 || !p.v_dim.is_multiple_of(8) {
            return Err(CudaError::InvalidArg(format!(
                "invalid gdp_scan_prompt dims qk={} v={}",
                p.qk_dim, p.v_dim
            )));
        }
        let mut pdl = u32::from(p.enable_pdl);
        let mut args: [*mut c_void; 16] = [
            &mut p.q_normed as *mut CuDevicePtr as *mut c_void,
            &mut p.k_normed as *mut CuDevicePtr as *mut c_void,
            &mut p.v_in as *mut CuDevicePtr as *mut c_void,
            &mut p.decay_in as *mut CuDevicePtr as *mut c_void,
            &mut p.beta_in as *mut CuDevicePtr as *mut c_void,
            &mut p.gram_kk as *mut CuDevicePtr as *mut c_void,
            &mut p.gram_kq as *mut CuDevicePtr as *mut c_void,
            &mut p.s_state as *mut CuDevicePtr as *mut c_void,
            &mut p.s_state_ptrs as *mut CuDevicePtr as *mut c_void,
            &mut p.out as *mut CuDevicePtr as *mut c_void,
            &mut p.batch as *mut u32 as *mut c_void,
            &mut p.tokens_per_seq as *mut u32 as *mut c_void,
            &mut p.n_heads as *mut u32 as *mut c_void,
            &mut p.qk_dim as *mut u32 as *mut c_void,
            &mut p.v_dim as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let v_splits = p.v_dim.div_ceil(16);
        let cfg = PdlLaunchConfig::new([p.n_heads, v_splits, p.batch], [64, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, self.gdp_scan_prompt_fn, stream, &mut args) }
    }

    pub fn gdp_gram_tf32(&self, stream: CuStream, mut p: GdpGramParams) -> Result<(), CudaError> {
        if p.batch == 0 || p.tokens_per_seq == 0 || p.n_heads == 0 {
            return Ok(());
        }
        if p.qk_dim != 128 || p.v_dim != 64 {
            return Err(CudaError::InvalidArg(format!(
                "invalid gdp_gram_tf32 dims qk={} v={}",
                p.qk_dim, p.v_dim
            )));
        }
        let func = self
            .gdp_gram_tf32_fn
            .ok_or_else(|| CudaError::Unsupported("gdp_gram_tf32 unavailable".to_string()))?;
        let mut pdl = self.rt.pdl_arg(p.enable_pdl);
        let n_chunks = p.tokens_per_seq.div_ceil(16);
        let mut args: [*mut c_void; 19] = [
            &mut p.conv_y as *mut CuDevicePtr as *mut c_void,
            &mut p.ab as *mut CuDevicePtr as *mut c_void,
            &mut p.a_log as *mut CuDevicePtr as *mut c_void,
            &mut p.dt_bias as *mut CuDevicePtr as *mut c_void,
            &mut p.q_normed as *mut CuDevicePtr as *mut c_void,
            &mut p.k_normed as *mut CuDevicePtr as *mut c_void,
            &mut p.v_out as *mut CuDevicePtr as *mut c_void,
            &mut p.decay_out as *mut CuDevicePtr as *mut c_void,
            &mut p.beta_out as *mut CuDevicePtr as *mut c_void,
            &mut p.gram_kk as *mut CuDevicePtr as *mut c_void,
            &mut p.gram_kq as *mut CuDevicePtr as *mut c_void,
            &mut p.batch as *mut u32 as *mut c_void,
            &mut p.tokens_per_seq as *mut u32 as *mut c_void,
            &mut p.n_heads as *mut u32 as *mut c_void,
            &mut p.qk_dim as *mut u32 as *mut c_void,
            &mut p.v_dim as *mut u32 as *mut c_void,
            &mut p.conv_cols as *mut u32 as *mut c_void,
            &mut p.ab_stride as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg =
            PdlLaunchConfig::new([n_chunks, p.n_heads, p.batch], [256, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn gdp_scan_prompt_tf32(
        &self,
        stream: CuStream,
        mut p: GdpScanPromptParams,
    ) -> Result<(), CudaError> {
        if p.batch == 0 || p.tokens_per_seq == 0 || p.n_heads == 0 {
            return Ok(());
        }
        if p.qk_dim != 128 || p.v_dim != 64 {
            return Err(CudaError::InvalidArg(format!(
                "invalid gdp_scan_prompt_tf32 dims qk={} v={}",
                p.qk_dim, p.v_dim
            )));
        }
        let func = self.gdp_scan_prompt_tf32_fn.ok_or_else(|| {
            CudaError::Unsupported("gdp_scan_prompt_tf32 unavailable".to_string())
        })?;
        let mut pdl = self.rt.pdl_arg(p.enable_pdl);
        let mut args: [*mut c_void; 16] = [
            &mut p.q_normed as *mut CuDevicePtr as *mut c_void,
            &mut p.k_normed as *mut CuDevicePtr as *mut c_void,
            &mut p.v_in as *mut CuDevicePtr as *mut c_void,
            &mut p.decay_in as *mut CuDevicePtr as *mut c_void,
            &mut p.beta_in as *mut CuDevicePtr as *mut c_void,
            &mut p.gram_kk as *mut CuDevicePtr as *mut c_void,
            &mut p.gram_kq as *mut CuDevicePtr as *mut c_void,
            &mut p.s_state as *mut CuDevicePtr as *mut c_void,
            &mut p.s_state_ptrs as *mut CuDevicePtr as *mut c_void,
            &mut p.out as *mut CuDevicePtr as *mut c_void,
            &mut p.batch as *mut u32 as *mut c_void,
            &mut p.tokens_per_seq as *mut u32 as *mut c_void,
            &mut p.n_heads as *mut u32 as *mut c_void,
            &mut p.qk_dim as *mut u32 as *mut c_void,
            &mut p.v_dim as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new(
            [3, p.n_heads, p.batch],
            [128, 1, 1],
            GDP_SCAN_PROMPT_TF32_SMEM_BYTES,
            p.enable_pdl,
        );
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn gdp_gate_norm(
        &self,
        stream: CuStream,
        mut p: GdpGateNormParams,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 || p.n_heads == 0 || p.head_dim == 0 {
            return Ok(());
        }
        if p.head_dim > 64 {
            return Err(CudaError::InvalidArg(format!(
                "gdp_gate_norm head_dim {} exceeds 64",
                p.head_dim
            )));
        }
        let mut pdl = u32::from(p.enable_pdl);
        let mut args: [*mut c_void; 10] = [
            &mut p.o as *mut CuDevicePtr as *mut c_void,
            &mut p.z as *mut CuDevicePtr as *mut c_void,
            &mut p.norm_weight as *mut CuDevicePtr as *mut c_void,
            &mut p.out as *mut CuDevicePtr as *mut c_void,
            &mut p.num_tokens as *mut u32 as *mut c_void,
            &mut p.n_heads as *mut u32 as *mut c_void,
            &mut p.head_dim as *mut u32 as *mut c_void,
            &mut p.z_stride as *mut u32 as *mut c_void,
            &mut p.eps as *mut f32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([p.num_tokens, p.n_heads, 1], [32, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, self.gdp_gate_norm_fn, stream, &mut args) }
    }

    pub fn layernorm_f32(&self, stream: CuStream, mut p: LayerNormParams) -> Result<(), CudaError> {
        if p.rows == 0 || p.cols == 0 {
            return Ok(());
        }
        let mut pdl = u32::from(p.enable_pdl);
        let mut args: [*mut c_void; 8] = [
            &mut p.x as *mut CuDevicePtr as *mut c_void,
            &mut p.weight as *mut CuDevicePtr as *mut c_void,
            &mut p.bias as *mut CuDevicePtr as *mut c_void,
            &mut p.out as *mut CuDevicePtr as *mut c_void,
            &mut p.rows as *mut u32 as *mut c_void,
            &mut p.cols as *mut u32 as *mut c_void,
            &mut p.eps as *mut f32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([p.rows, 1, 1], [256, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, self.layernorm_f32_fn, stream, &mut args) }
    }

    pub fn sdsa_kv_store(
        &self,
        stream: CuStream,
        mut p: SdsaKvStoreParams,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 || p.head_dim == 0 {
            return Ok(());
        }
        if !p.is_bf16_kv && p.head_dim != 256 {
            return Err(CudaError::InvalidArg(format!(
                "sdsa_kv_store fp8 expects head_dim 256, got {}",
                p.head_dim
            )));
        }
        let mut is_bf16 = u32::from(p.is_bf16_kv);
        let mut pdl = u32::from(p.enable_pdl);
        let mut args: [*mut c_void; 16] = [
            &mut p.k_in as *mut CuDevicePtr as *mut c_void,
            &mut p.v_in as *mut CuDevicePtr as *mut c_void,
            &mut p.kv_pages as *mut CuDevicePtr as *mut c_void,
            &mut p.block_tables as *mut CuDevicePtr as *mut c_void,
            &mut p.positions as *mut CuDevicePtr as *mut c_void,
            &mut p.seq_ids as *mut CuDevicePtr as *mut c_void,
            &mut p.num_tokens as *mut u32 as *mut c_void,
            &mut p.k_stride as *mut u32 as *mut c_void,
            &mut p.v_stride as *mut u32 as *mut c_void,
            &mut p.head_dim as *mut u32 as *mut c_void,
            &mut p.page_bytes as *mut u32 as *mut c_void,
            &mut p.tokens_per_page as *mut u32 as *mut c_void,
            &mut p.kv_offset_in_page as *mut u32 as *mut c_void,
            &mut p.block_table_stride as *mut u32 as *mut c_void,
            &mut is_bf16 as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([p.num_tokens, 1, 1], [64, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, self.sdsa_kv_store_fn, stream, &mut args) }
    }

    pub fn sdsa_idx_prepare(
        &self,
        stream: CuStream,
        mut p: SdsaIdxPrepareParams,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 {
            return Ok(());
        }
        if p.idx_dim > 128 || (p.idx_heads == 0 && p.q_idx_raw != 0) {
            return Err(CudaError::InvalidArg(format!(
                "invalid sdsa_idx_prepare heads={} dim={}",
                p.idx_heads, p.idx_dim
            )));
        }
        let block_x = (p.idx_heads + 1) * 32;
        let mut pdl = u32::from(p.enable_pdl);
        let mut args: [*mut c_void; 22] = [
            &mut p.q_idx_raw as *mut CuDevicePtr as *mut c_void,
            &mut p.k_idx_raw as *mut CuDevicePtr as *mut c_void,
            &mut p.w_raw as *mut CuDevicePtr as *mut c_void,
            &mut p.idx_k_norm as *mut CuDevicePtr as *mut c_void,
            &mut p.idx_k_norm_b as *mut CuDevicePtr as *mut c_void,
            &mut p.kv_pages as *mut CuDevicePtr as *mut c_void,
            &mut p.block_tables as *mut CuDevicePtr as *mut c_void,
            &mut p.positions as *mut CuDevicePtr as *mut c_void,
            &mut p.seq_ids as *mut CuDevicePtr as *mut c_void,
            &mut p.qf_out as *mut CuDevicePtr as *mut c_void,
            &mut p.qw_out as *mut CuDevicePtr as *mut c_void,
            &mut p.num_tokens as *mut u32 as *mut c_void,
            &mut p.idx_heads as *mut u32 as *mut c_void,
            &mut p.idx_dim as *mut u32 as *mut c_void,
            &mut p.k_stride as *mut u32 as *mut c_void,
            &mut p.w_stride as *mut u32 as *mut c_void,
            &mut p.page_bytes as *mut u32 as *mut c_void,
            &mut p.tokens_per_page as *mut u32 as *mut c_void,
            &mut p.idx_offset_in_page as *mut u32 as *mut c_void,
            &mut p.block_table_stride as *mut u32 as *mut c_void,
            &mut p.eps as *mut f32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([p.num_tokens, 1, 1], [block_x, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, self.sdsa_idx_prepare_fn, stream, &mut args) }
    }

    pub fn sdsa_idx_scores(
        &self,
        stream: CuStream,
        mut p: SdsaIdxScoresParams,
    ) -> Result<(), CudaError> {
        if p.num_queries == 0 || p.max_kv_len == 0 {
            return Ok(());
        }
        if p.idx_dim > 128 {
            return Err(CudaError::InvalidArg(format!(
                "sdsa_idx_scores idx_dim {} > 128",
                p.idx_dim
            )));
        }
        let mut causal = u32::from(p.causal);
        let mut pdl = u32::from(p.enable_pdl);
        let mut args: [*mut c_void; 19] = [
            &mut p.qf as *mut CuDevicePtr as *mut c_void,
            &mut p.qw as *mut CuDevicePtr as *mut c_void,
            &mut p.kv_pages as *mut CuDevicePtr as *mut c_void,
            &mut p.block_tables as *mut CuDevicePtr as *mut c_void,
            &mut p.kv_lens as *mut CuDevicePtr as *mut c_void,
            &mut p.q_positions as *mut CuDevicePtr as *mut c_void,
            &mut p.seq_ids as *mut CuDevicePtr as *mut c_void,
            &mut p.scores_out as *mut CuDevicePtr as *mut c_void,
            &mut p.num_queries as *mut u32 as *mut c_void,
            &mut p.max_kv_len as *mut u32 as *mut c_void,
            &mut p.scores_stride as *mut u32 as *mut c_void,
            &mut p.idx_heads as *mut u32 as *mut c_void,
            &mut p.idx_dim as *mut u32 as *mut c_void,
            &mut p.page_bytes as *mut u32 as *mut c_void,
            &mut p.tokens_per_page as *mut u32 as *mut c_void,
            &mut p.idx_offset_in_page as *mut u32 as *mut c_void,
            &mut p.block_table_stride as *mut u32 as *mut c_void,
            &mut causal as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        if p.num_queries >= 16
            && p.idx_heads == 4
            && p.idx_dim == 128
            && let Some(qmma_fn) = self.sdsa_idx_scores_qmma_fn
        {
            let cfg = PdlLaunchConfig::new(
                [p.max_kv_len.div_ceil(64), p.num_queries.div_ceil(64), 1],
                [128, 1, 1],
                0,
                p.enable_pdl,
            );
            return unsafe { cfg.launch(&self.rt, qmma_fn, stream, &mut args) };
        }
        if p.num_queries < 16
            && p.idx_heads == 4
            && p.idx_dim == 128
            && let Some(dec_fn) = self.sdsa_idx_scores_decode_qmma_fn
        {
            let cfg = PdlLaunchConfig::new(
                [p.max_kv_len.div_ceil(64), p.num_queries.div_ceil(4), 1],
                [128, 1, 1],
                0,
                p.enable_pdl,
            );
            return unsafe { cfg.launch(&self.rt, dec_fn, stream, &mut args) };
        }
        let grid_x = p.max_kv_len.div_ceil(8);
        let cfg = PdlLaunchConfig::new([grid_x, p.num_queries, 1], [256, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, self.sdsa_idx_scores_fn, stream, &mut args) }
    }

    pub fn sdsa_idx_topk_scratch_bytes(top_k: u32) -> usize {
        let max_blocks = 512usize;
        let max_groups = max_blocks / 4;
        let cand_bytes = (max_blocks * top_k as usize * 8).next_multiple_of(256)
            + (max_blocks * 4).next_multiple_of(256);
        let gcand_bytes = (max_groups * top_k as usize * 8).next_multiple_of(256)
            + (max_groups * 4).next_multiple_of(256);
        cand_bytes + gcand_bytes + 512
    }

    pub fn sdsa_idx_topk(
        &self,
        stream: CuStream,
        mut p: SdsaIdxTopkParams,
    ) -> Result<(), CudaError> {
        if p.num_queries == 0 || p.top_k == 0 {
            return Ok(());
        }
        let mut causal = u32::from(p.causal);
        let mut pdl = u32::from(p.enable_pdl);
        if p.scores_stride >= 16_384 && p.scratch != 0 && p.top_k <= 8192 {
            let min_chunk = if p.scores_stride < 32_768 {
                4096u32.max(p.top_k)
            } else {
                8192u32.max(p.top_k)
            };
            let by_keys = p.scores_stride.div_ceil(min_chunk);
            let by_budget = 512u32 / p.num_queries.max(1);
            let raw_chunks = by_keys.min(by_budget).min(128);
            if raw_chunks >= 2 {
                let mut chunk = p.scores_stride.div_ceil(raw_chunks).next_multiple_of(1024);
                let mut chunks = p.scores_stride.div_ceil(chunk);
                if chunks >= 2 && chunk >= p.top_k {
                    let cand_bytes =
                        (p.num_queries as usize * chunks as usize * p.top_k as usize * 8)
                            .next_multiple_of(256);
                    let cnt_bytes =
                        (p.num_queries as usize * chunks as usize * 4).next_multiple_of(256);
                    let need_group = chunks > 8;
                    let mut groups = chunks.div_ceil(8);
                    let gcand_bytes = if need_group {
                        (p.num_queries as usize * groups as usize * p.top_k as usize * 8)
                            .next_multiple_of(256)
                    } else {
                        0
                    };
                    let gcnt_bytes = if need_group {
                        (p.num_queries as usize * groups as usize * 4).next_multiple_of(256)
                    } else {
                        0
                    };
                    if p.scratch_bytes >= cand_bytes + cnt_bytes + gcand_bytes + gcnt_bytes {
                        let mut cand_ptr = p.scratch;
                        let mut cnt_ptr = cand_ptr + cand_bytes as u64;
                        let mut c_args: [*mut c_void; 13] = [
                            &mut p.scores as *mut CuDevicePtr as *mut c_void,
                            &mut p.kv_lens as *mut CuDevicePtr as *mut c_void,
                            &mut p.q_positions as *mut CuDevicePtr as *mut c_void,
                            &mut p.seq_ids as *mut CuDevicePtr as *mut c_void,
                            &mut cand_ptr as *mut CuDevicePtr as *mut c_void,
                            &mut cnt_ptr as *mut CuDevicePtr as *mut c_void,
                            &mut p.num_queries as *mut u32 as *mut c_void,
                            &mut p.scores_stride as *mut u32 as *mut c_void,
                            &mut p.top_k as *mut u32 as *mut c_void,
                            &mut chunk as *mut u32 as *mut c_void,
                            &mut chunks as *mut u32 as *mut c_void,
                            &mut causal as *mut u32 as *mut c_void,
                            &mut pdl as *mut u32 as *mut c_void,
                        ];
                        let chunk_fn = if chunk <= 8192 {
                            self.sdsa_idx_topk_chunk_reg8k_fn
                        } else {
                            self.sdsa_idx_topk_chunk_fn
                        };
                        let c_cfg = PdlLaunchConfig::new(
                            [chunks, p.num_queries, 1],
                            [1024, 1, 1],
                            0,
                            p.enable_pdl,
                        );
                        unsafe { c_cfg.launch(&self.rt, chunk_fn, stream, &mut c_args)? };

                        if need_group {
                            let mut gcand_ptr = cnt_ptr + cnt_bytes as u64;
                            let mut gcnt_ptr = gcand_ptr + gcand_bytes as u64;
                            let mut g_args: [*mut c_void; 15] = [
                                &mut p.kv_lens as *mut CuDevicePtr as *mut c_void,
                                &mut p.q_positions as *mut CuDevicePtr as *mut c_void,
                                &mut p.seq_ids as *mut CuDevicePtr as *mut c_void,
                                &mut cand_ptr as *mut CuDevicePtr as *mut c_void,
                                &mut cnt_ptr as *mut CuDevicePtr as *mut c_void,
                                &mut gcand_ptr as *mut CuDevicePtr as *mut c_void,
                                &mut gcnt_ptr as *mut CuDevicePtr as *mut c_void,
                                &mut p.num_queries as *mut u32 as *mut c_void,
                                &mut p.scores_stride as *mut u32 as *mut c_void,
                                &mut p.top_k as *mut u32 as *mut c_void,
                                &mut chunk as *mut u32 as *mut c_void,
                                &mut chunks as *mut u32 as *mut c_void,
                                &mut groups as *mut u32 as *mut c_void,
                                &mut causal as *mut u32 as *mut c_void,
                                &mut pdl as *mut u32 as *mut c_void,
                            ];
                            let g_cfg = PdlLaunchConfig::new(
                                [groups, p.num_queries, 1],
                                [1024, 1, 1],
                                0,
                                p.enable_pdl,
                            );
                            unsafe {
                                g_cfg.launch(
                                    &self.rt,
                                    self.sdsa_idx_topk_group_fn,
                                    stream,
                                    &mut g_args,
                                )?;
                            }

                            let mut eff_chunk = chunk * 8;
                            let mut m_args: [*mut c_void; 14] = [
                                &mut p.kv_lens as *mut CuDevicePtr as *mut c_void,
                                &mut p.q_positions as *mut CuDevicePtr as *mut c_void,
                                &mut p.seq_ids as *mut CuDevicePtr as *mut c_void,
                                &mut gcand_ptr as *mut CuDevicePtr as *mut c_void,
                                &mut gcnt_ptr as *mut CuDevicePtr as *mut c_void,
                                &mut p.out_indices as *mut CuDevicePtr as *mut c_void,
                                &mut p.out_counts as *mut CuDevicePtr as *mut c_void,
                                &mut p.num_queries as *mut u32 as *mut c_void,
                                &mut p.scores_stride as *mut u32 as *mut c_void,
                                &mut p.top_k as *mut u32 as *mut c_void,
                                &mut eff_chunk as *mut u32 as *mut c_void,
                                &mut groups as *mut u32 as *mut c_void,
                                &mut causal as *mut u32 as *mut c_void,
                                &mut pdl as *mut u32 as *mut c_void,
                            ];
                            let m_cfg = PdlLaunchConfig::new(
                                [p.num_queries, 1, 1],
                                [1024, 1, 1],
                                0,
                                p.enable_pdl,
                            );
                            return unsafe {
                                m_cfg.launch(
                                    &self.rt,
                                    self.sdsa_idx_topk_merge_fn,
                                    stream,
                                    &mut m_args,
                                )
                            };
                        }

                        let mut m_args: [*mut c_void; 14] = [
                            &mut p.kv_lens as *mut CuDevicePtr as *mut c_void,
                            &mut p.q_positions as *mut CuDevicePtr as *mut c_void,
                            &mut p.seq_ids as *mut CuDevicePtr as *mut c_void,
                            &mut cand_ptr as *mut CuDevicePtr as *mut c_void,
                            &mut cnt_ptr as *mut CuDevicePtr as *mut c_void,
                            &mut p.out_indices as *mut CuDevicePtr as *mut c_void,
                            &mut p.out_counts as *mut CuDevicePtr as *mut c_void,
                            &mut p.num_queries as *mut u32 as *mut c_void,
                            &mut p.scores_stride as *mut u32 as *mut c_void,
                            &mut p.top_k as *mut u32 as *mut c_void,
                            &mut chunk as *mut u32 as *mut c_void,
                            &mut chunks as *mut u32 as *mut c_void,
                            &mut causal as *mut u32 as *mut c_void,
                            &mut pdl as *mut u32 as *mut c_void,
                        ];
                        let m_cfg = PdlLaunchConfig::new(
                            [p.num_queries, 1, 1],
                            [1024, 1, 1],
                            0,
                            p.enable_pdl,
                        );
                        return unsafe {
                            m_cfg.launch(&self.rt, self.sdsa_idx_topk_merge_fn, stream, &mut m_args)
                        };
                    }
                }
            }
        }
        let mut args: [*mut c_void; 11] = [
            &mut p.scores as *mut CuDevicePtr as *mut c_void,
            &mut p.kv_lens as *mut CuDevicePtr as *mut c_void,
            &mut p.q_positions as *mut CuDevicePtr as *mut c_void,
            &mut p.seq_ids as *mut CuDevicePtr as *mut c_void,
            &mut p.out_indices as *mut CuDevicePtr as *mut c_void,
            &mut p.out_counts as *mut CuDevicePtr as *mut c_void,
            &mut p.num_queries as *mut u32 as *mut c_void,
            &mut p.scores_stride as *mut u32 as *mut c_void,
            &mut p.top_k as *mut u32 as *mut c_void,
            &mut causal as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([p.num_queries, 1, 1], [512, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, self.sdsa_idx_topk_fn, stream, &mut args) }
    }

    pub fn has_sdsa_kslice_panel(&self) -> bool {
        self.sdsa_idx_key_panels_slice_fn.is_some()
            && self.sdsa_idx_query_panels_fn.is_some()
            && self.sdsa_idx_panel_scores_fn.is_some()
            && self.sdsa_idx_topk_running_sampled_fn.is_some()
    }

    pub fn sdsa_idx_key_panels_slice(
        &self,
        stream: CuStream,
        mut p: SdsaIdxKeyPanelsSliceParams,
    ) -> Result<(), CudaError> {
        if p.k_count == 0 {
            return Ok(());
        }
        if (p.panels_out & 15) != 0 {
            return Err(CudaError::InvalidArg(
                "sdsa_idx_key_panels_slice panels_out must be 16-byte aligned".to_string(),
            ));
        }
        let func = self.sdsa_idx_key_panels_slice_fn.ok_or_else(|| {
            CudaError::Unsupported("sdsa_idx_key_panels_slice unavailable".to_string())
        })?;
        let mut pdl = self.rt.pdl_arg(p.enable_pdl);
        let mut args: [*mut c_void; 12] = [
            &mut p.kv_pages as *mut CuDevicePtr as *mut c_void,
            &mut p.block_tables as *mut CuDevicePtr as *mut c_void,
            &mut p.kv_lens as *mut CuDevicePtr as *mut c_void,
            &mut p.panels_out as *mut CuDevicePtr as *mut c_void,
            &mut p.seq_id as *mut u32 as *mut c_void,
            &mut p.k_start as *mut u32 as *mut c_void,
            &mut p.k_count as *mut u32 as *mut c_void,
            &mut p.page_bytes as *mut u32 as *mut c_void,
            &mut p.tokens_per_page as *mut u32 as *mut c_void,
            &mut p.idx_offset_in_page as *mut u32 as *mut c_void,
            &mut p.block_table_stride as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let grid_x = p.k_count.div_ceil(SDSA_KEY_PANEL_KEYS as u32);
        let cfg = PdlLaunchConfig::new([grid_x, 1, 1], [256, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn sdsa_idx_query_panels(
        &self,
        stream: CuStream,
        mut p: SdsaIdxQueryPanelsParams,
    ) -> Result<(), CudaError> {
        if p.num_queries == 0 {
            return Ok(());
        }
        if (p.qf & 15) != 0 || (p.q_panels_out & 15) != 0 {
            return Err(CudaError::InvalidArg(
                "sdsa_idx_query_panels qf and q_panels_out must be 16-byte aligned".to_string(),
            ));
        }
        let func = self.sdsa_idx_query_panels_fn.ok_or_else(|| {
            CudaError::Unsupported("sdsa_idx_query_panels unavailable".to_string())
        })?;
        let mut pdl = self.rt.pdl_arg(p.enable_pdl);
        let mut args: [*mut c_void; 4] = [
            &mut p.qf as *mut CuDevicePtr as *mut c_void,
            &mut p.q_panels_out as *mut CuDevicePtr as *mut c_void,
            &mut p.num_queries as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let grid_x = p.num_queries.div_ceil(32);
        let cfg = PdlLaunchConfig::new([grid_x, 1, 1], [256, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn sdsa_idx_panel_scores(
        &self,
        stream: CuStream,
        mut p: SdsaIdxPanelScoresParams,
    ) -> Result<(), CudaError> {
        if p.sub_q == 0 || p.k_count == 0 {
            return Ok(());
        }
        if (p.q_panels & 15) != 0 || (p.k_panels & 15) != 0 {
            return Err(CudaError::InvalidArg(
                "sdsa_idx_panel_scores q_panels and k_panels must be 16-byte aligned".to_string(),
            ));
        }
        if p.scores_stride < p.k_count {
            return Err(CudaError::InvalidArg(format!(
                "sdsa_idx_panel_scores scores_stride {} < k_count {}",
                p.scores_stride, p.k_count
            )));
        }
        let func = self.sdsa_idx_panel_scores_fn.ok_or_else(|| {
            CudaError::Unsupported("sdsa_idx_panel_scores unavailable".to_string())
        })?;
        let mut causal = u32::from(p.causal);
        let mut stream_stores = u32::from(p.stream_stores);
        let mut pdl = self.rt.pdl_arg(p.enable_pdl);
        let mut args: [*mut c_void; 15] = [
            &mut p.q_panels as *mut CuDevicePtr as *mut c_void,
            &mut p.qw as *mut CuDevicePtr as *mut c_void,
            &mut p.kv_lens as *mut CuDevicePtr as *mut c_void,
            &mut p.q_positions as *mut CuDevicePtr as *mut c_void,
            &mut p.seq_ids as *mut CuDevicePtr as *mut c_void,
            &mut p.k_panels as *mut CuDevicePtr as *mut c_void,
            &mut p.scores_out as *mut CuDevicePtr as *mut c_void,
            &mut p.sub_q as *mut u32 as *mut c_void,
            &mut p.k_start as *mut u32 as *mut c_void,
            &mut p.k_count as *mut u32 as *mut c_void,
            &mut p.scores_stride as *mut u32 as *mut c_void,
            &mut p.top_k as *mut u32 as *mut c_void,
            &mut causal as *mut u32 as *mut c_void,
            &mut stream_stores as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let grid_x = p.k_count.div_ceil(SDSA_KEY_PANEL_KEYS as u32);
        let grid_y = p.sub_q.div_ceil(32);
        let cfg = PdlLaunchConfig::new([grid_x, grid_y, 1], [256, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn sdsa_idx_topk_running_sampled(
        &self,
        stream: CuStream,
        mut p: SdsaIdxTopkRunningSampledParams,
    ) -> Result<(), CudaError> {
        if p.sub_q == 0 || p.top_k == 0 {
            return Ok(());
        }
        if p.top_k as usize > SDSA_TOPK_RUNNING_SAMPLED_MAX_TOP_K {
            return Err(CudaError::InvalidArg(format!(
                "sdsa_idx_topk_running_sampled top_k {} > {}",
                p.top_k, SDSA_TOPK_RUNNING_SAMPLED_MAX_TOP_K
            )));
        }
        let func = self.sdsa_idx_topk_running_sampled_fn.ok_or_else(|| {
            CudaError::Unsupported("sdsa_idx_topk_running_sampled unavailable".to_string())
        })?;
        let mut causal = u32::from(p.causal);
        let mut is_first = u32::from(p.is_first_slice);
        let mut is_last = u32::from(p.is_last_slice);
        let mut reverse_slices = u32::from(p.reverse_slices);
        let mut pdl = self.rt.pdl_arg(p.enable_pdl);
        let mut args: [*mut c_void; 19] = [
            &mut p.scores as *mut CuDevicePtr as *mut c_void,
            &mut p.kv_lens as *mut CuDevicePtr as *mut c_void,
            &mut p.q_positions as *mut CuDevicePtr as *mut c_void,
            &mut p.seq_ids as *mut CuDevicePtr as *mut c_void,
            &mut p.running_cand as *mut CuDevicePtr as *mut c_void,
            &mut p.running_min as *mut CuDevicePtr as *mut c_void,
            &mut p.running_cnt as *mut CuDevicePtr as *mut c_void,
            &mut p.out_indices as *mut CuDevicePtr as *mut c_void,
            &mut p.out_counts as *mut CuDevicePtr as *mut c_void,
            &mut p.sub_q as *mut u32 as *mut c_void,
            &mut p.k_start as *mut u32 as *mut c_void,
            &mut p.k_count as *mut u32 as *mut c_void,
            &mut p.scores_stride as *mut u32 as *mut c_void,
            &mut p.top_k as *mut u32 as *mut c_void,
            &mut causal as *mut u32 as *mut c_void,
            &mut is_first as *mut u32 as *mut c_void,
            &mut is_last as *mut u32 as *mut c_void,
            &mut reverse_slices as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new(
            [p.sub_q, 1, 1],
            [512, 1, 1],
            SDSA_TOPK_RUNNING_SAMPLED_SMEM_BYTES,
            p.enable_pdl,
        );
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn sdsa_attend_splitk_scratch_bytes(max_queries: u32, num_q_heads: u32) -> usize {
        let max_partials = (max_queries as usize)
            .saturating_mul(num_q_heads as usize)
            .saturating_mul(32);
        let ml_bytes = (max_partials * 8).next_multiple_of(256);
        let o_bytes = (max_partials * 1024).next_multiple_of(256);
        ml_bytes + o_bytes
    }

    pub fn sdsa_attend(&self, stream: CuStream, p: SdsaAttendParams) -> Result<(), CudaError> {
        let max_k_sel = p.top_k_stride;
        self.sdsa_attend_with_scratch(stream, p, 0, 0, max_k_sel)
    }

    pub fn sdsa_attend_with_scratch(
        &self,
        stream: CuStream,
        mut p: SdsaAttendParams,
        scratch: CuDevicePtr,
        scratch_bytes: usize,
        max_k_sel: u32,
    ) -> Result<(), CudaError> {
        if p.num_queries == 0 || p.num_q_heads == 0 || p.head_dim == 0 {
            return Ok(());
        }
        if p.head_dim > 256 {
            return Err(CudaError::InvalidArg(format!(
                "sdsa_attend head_dim {} exceeds 256",
                p.head_dim
            )));
        }
        let mut is_bf16 = u32::from(p.is_bf16_kv);
        let mut pdl = u32::from(p.enable_pdl);
        let can_grouped4 = p.num_q_heads.is_multiple_of(4) && p.head_dim == 256 && !p.is_bf16_kv;
        if can_grouped4 && p.num_queries < 32 && scratch != 0 {
            let head_groups = p.num_q_heads / 4;
            let base_ctas = head_groups.saturating_mul(p.num_queries).max(1);
            let sm_count = (self.rt.info.sm_count.max(1) as u32).min(256);
            let eff_k = max_k_sel.min(p.top_k_stride).max(1);
            let by_sm = ((sm_count * 2) / base_ctas).max(1);
            let by_keys = (eff_k / 64).max(1);
            let mut splits = by_sm.min(by_keys).min(32);
            if splits >= 2 {
                let total_partials = (p.num_queries as usize)
                    .saturating_mul(p.num_q_heads as usize)
                    .saturating_mul(splits as usize);
                let ml_bytes = (total_partials * 8).next_multiple_of(256);
                let o_bytes = (total_partials * 1024).next_multiple_of(256);
                if scratch_bytes >= ml_bytes + o_bytes {
                    let mut partial_ml = scratch;
                    let mut partial_o = scratch + ml_bytes as u64;
                    let mut sk_args: [*mut c_void; 19] = [
                        &mut p.q as *mut CuDevicePtr as *mut c_void,
                        &mut p.kv_pages as *mut CuDevicePtr as *mut c_void,
                        &mut p.block_tables as *mut CuDevicePtr as *mut c_void,
                        &mut p.sel_indices as *mut CuDevicePtr as *mut c_void,
                        &mut p.sel_counts as *mut CuDevicePtr as *mut c_void,
                        &mut p.seq_ids as *mut CuDevicePtr as *mut c_void,
                        &mut partial_ml as *mut CuDevicePtr as *mut c_void,
                        &mut partial_o as *mut CuDevicePtr as *mut c_void,
                        &mut p.num_queries as *mut u32 as *mut c_void,
                        &mut p.q_stride as *mut u32 as *mut c_void,
                        &mut p.top_k_stride as *mut u32 as *mut c_void,
                        &mut p.num_q_heads as *mut u32 as *mut c_void,
                        &mut p.page_bytes as *mut u32 as *mut c_void,
                        &mut p.tokens_per_page as *mut u32 as *mut c_void,
                        &mut p.kv_offset_in_page as *mut u32 as *mut c_void,
                        &mut p.block_table_stride as *mut u32 as *mut c_void,
                        &mut splits as *mut u32 as *mut c_void,
                        &mut p.scale as *mut f32 as *mut c_void,
                        &mut pdl as *mut u32 as *mut c_void,
                    ];
                    let sk_cfg = PdlLaunchConfig::new(
                        [head_groups, p.num_queries, splits],
                        [128, 1, 1],
                        0,
                        p.enable_pdl,
                    );
                    unsafe {
                        sk_cfg.launch(
                            &self.rt,
                            self.sdsa_attend_grouped4_splitk_fn,
                            stream,
                            &mut sk_args,
                        )?;
                    }
                    let mut red_args: [*mut c_void; 7] = [
                        &mut partial_ml as *mut CuDevicePtr as *mut c_void,
                        &mut partial_o as *mut CuDevicePtr as *mut c_void,
                        &mut p.out as *mut CuDevicePtr as *mut c_void,
                        &mut p.num_queries as *mut u32 as *mut c_void,
                        &mut p.num_q_heads as *mut u32 as *mut c_void,
                        &mut splits as *mut u32 as *mut c_void,
                        &mut pdl as *mut u32 as *mut c_void,
                    ];
                    let red_cfg = PdlLaunchConfig::new(
                        [p.num_q_heads, p.num_queries, 1],
                        [256, 1, 1],
                        0,
                        p.enable_pdl,
                    );
                    return unsafe {
                        red_cfg.launch(
                            &self.rt,
                            self.sdsa_attend_splitk_reduce_fn,
                            stream,
                            &mut red_args,
                        )
                    };
                }
            }
        }
        let mut args: [*mut c_void; 19] = [
            &mut p.q as *mut CuDevicePtr as *mut c_void,
            &mut p.kv_pages as *mut CuDevicePtr as *mut c_void,
            &mut p.block_tables as *mut CuDevicePtr as *mut c_void,
            &mut p.sel_indices as *mut CuDevicePtr as *mut c_void,
            &mut p.sel_counts as *mut CuDevicePtr as *mut c_void,
            &mut p.seq_ids as *mut CuDevicePtr as *mut c_void,
            &mut p.out as *mut CuDevicePtr as *mut c_void,
            &mut p.num_queries as *mut u32 as *mut c_void,
            &mut p.q_stride as *mut u32 as *mut c_void,
            &mut p.top_k_stride as *mut u32 as *mut c_void,
            &mut p.num_q_heads as *mut u32 as *mut c_void,
            &mut p.head_dim as *mut u32 as *mut c_void,
            &mut p.page_bytes as *mut u32 as *mut c_void,
            &mut p.tokens_per_page as *mut u32 as *mut c_void,
            &mut p.kv_offset_in_page as *mut u32 as *mut c_void,
            &mut p.block_table_stride as *mut u32 as *mut c_void,
            &mut p.scale as *mut f32 as *mut c_void,
            &mut is_bf16 as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        if p.num_queries >= 32
            && p.num_q_heads == 16
            && p.head_dim == 256
            && !p.is_bf16_kv
            && let Some(flash16_fn) = self.sdsa_attend_flash16_fn
        {
            let cfg = PdlLaunchConfig::new([p.num_queries, 1, 1], [256, 1, 1], 0, p.enable_pdl);
            return unsafe { cfg.launch(&self.rt, flash16_fn, stream, &mut args) };
        }
        let use_grouped4 = p.num_queries >= 4 && can_grouped4;
        let grid_x = if use_grouped4 {
            p.num_q_heads / 4
        } else {
            p.num_q_heads
        };
        let total_ctas = grid_x.saturating_mul(p.num_queries);
        let block_x: u32 = if use_grouped4 {
            if total_ctas <= 82 { 512 } else { 256 }
        } else if total_ctas <= 32 {
            1024
        } else if total_ctas <= 64 {
            512
        } else {
            256
        };
        let num_warps = block_x / 32;
        let smem_bytes = (64 + num_warps * p.head_dim) * 4;
        let func = if use_grouped4 {
            self.sdsa_attend_grouped4_fn
        } else {
            self.sdsa_attend_fn
        };
        let cfg = PdlLaunchConfig::new(
            [grid_x, p.num_queries, 1],
            [block_x, 1, 1],
            smem_bytes,
            p.enable_pdl,
        );
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn moe_router_sigmoid_top10(
        &self,
        stream: CuStream,
        mut p: MoeRouterSigmoidTop10Params,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 || p.top_k == 0 {
            return Ok(());
        }
        if p.num_experts > 1024 || p.top_k > 32 || p.top_k > p.num_experts {
            return Err(CudaError::InvalidArg(format!(
                "invalid moe_router_sigmoid_top10 n_exp={} top_k={}",
                p.num_experts, p.top_k
            )));
        }
        let mut pdl = u32::from(p.enable_pdl);
        let mut args: [*mut c_void; 9] = [
            &mut p.logits as *mut CuDevicePtr as *mut c_void,
            &mut p.bias as *mut CuDevicePtr as *mut c_void,
            &mut p.out_ids as *mut CuDevicePtr as *mut c_void,
            &mut p.out_weights as *mut CuDevicePtr as *mut c_void,
            &mut p.num_tokens as *mut u32 as *mut c_void,
            &mut p.num_experts as *mut u32 as *mut c_void,
            &mut p.top_k as *mut u32 as *mut c_void,
            &mut p.routed_scale as *mut f32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        if p.num_tokens > 8 && p.num_experts <= 512 && p.top_k <= 32 {
            let cfg = PdlLaunchConfig::new(
                [p.num_tokens.div_ceil(8), 1, 1],
                [256, 1, 1],
                0,
                p.enable_pdl,
            );
            return unsafe {
                cfg.launch(
                    &self.rt,
                    self.moe_router_sigmoid_top10_w32_fn,
                    stream,
                    &mut args,
                )
            };
        }
        let cfg = PdlLaunchConfig::new([p.num_tokens, 1, 1], [256, 1, 1], 0, p.enable_pdl);
        unsafe {
            cfg.launch(
                &self.rt,
                self.moe_router_sigmoid_top10_fn,
                stream,
                &mut args,
            )
        }
    }

    pub fn moe_ring(&self, stream: CuStream, mut p: MoeRingParams) -> Result<(), CudaError> {
        if p.batch == 0 || p.top_k == 0 {
            return Ok(());
        }
        let mut ring_flags = u32::from(p.ring_even_if_empty)
            | (u32::from(p.allow_multi_batch) << 1)
            | (u32::from(p.dedup_cold) << 2);
        let mut pdl = u32::from(p.enable_pdl);
        let mut args: [*mut c_void; 16] = [
            &mut p.lat as *mut CuDevicePtr as *mut c_void,
            &mut p.expert_ids as *mut CuDevicePtr as *mut c_void,
            &mut p.weights as *mut CuDevicePtr as *mut c_void,
            &mut p.expert_table as *mut CuDevicePtr as *mut c_void,
            &mut p.ctrl_dev as *mut CuDevicePtr as *mut c_void,
            &mut p.payload_dev as *mut CuDevicePtr as *mut c_void,
            &mut p.task_cpu_slot as *mut CuDevicePtr as *mut c_void,
            &mut p.seq_counter_dev as *mut CuDevicePtr as *mut c_void,
            &mut p.batch as *mut u32 as *mut c_void,
            &mut p.top_k as *mut u32 as *mut c_void,
            &mut p.layer as *mut u32 as *mut c_void,
            &mut p.latent_dim as *mut u32 as *mut c_void,
            &mut p.hidden_dim as *mut u32 as *mut c_void,
            &mut p.clamp as *mut f32 as *mut c_void,
            &mut ring_flags as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([1, 1, 1], [256, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, self.moe_ring_fn, stream, &mut args) }
    }

    pub fn moe_merge(&self, stream: CuStream, mut p: MoeMergeParams) -> Result<(), CudaError> {
        if p.batch == 0 || p.latent_dim == 0 {
            return Ok(());
        }
        let mut pdl = u32::from(p.enable_pdl);
        let grid_x = p.latent_dim.div_ceil(256);
        let mut args: [*mut c_void; 10] = [
            &mut p.gpu_out as *mut CuDevicePtr as *mut c_void,
            &mut p.ctrl_dev as *mut CuDevicePtr as *mut c_void,
            &mut p.payload_dev as *mut CuDevicePtr as *mut c_void,
            &mut p.task_cpu_slot as *mut CuDevicePtr as *mut c_void,
            &mut p.task_weights as *mut CuDevicePtr as *mut c_void,
            &mut p.lat_sum_out as *mut CuDevicePtr as *mut c_void,
            &mut p.batch as *mut u32 as *mut c_void,
            &mut p.top_k as *mut u32 as *mut c_void,
            &mut p.latent_dim as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([grid_x, p.batch, 1], [256, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, self.moe_merge_fn, stream, &mut args) }
    }

    pub fn moe_group_hot_small(
        &self,
        stream: CuStream,
        mut p: MoeGroupHotSmallParams,
    ) -> Result<(), CudaError> {
        if p.total_tasks == 0 || p.max_groups == 0 {
            return Ok(());
        }
        if p.total_tasks > 80 || p.max_groups > 80 {
            return Err(CudaError::InvalidArg(format!(
                "moe_group_hot_small supports <= 80 tasks/groups, got {}/{}",
                p.total_tasks, p.max_groups
            )));
        }
        let mut pdl = u32::from(p.enable_pdl);
        let mut args: [*mut c_void; 9] = [
            &mut p.expert_ids as *mut CuDevicePtr as *mut c_void,
            &mut p.expert_table as *mut CuDevicePtr as *mut c_void,
            &mut p.group_eids as *mut CuDevicePtr as *mut c_void,
            &mut p.group_offs as *mut CuDevicePtr as *mut c_void,
            &mut p.sorted_tids as *mut CuDevicePtr as *mut c_void,
            &mut p.total_tasks as *mut u32 as *mut c_void,
            &mut p.num_experts as *mut u32 as *mut c_void,
            &mut p.max_groups as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([1, 1, 1], [32, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, self.moe_group_hot_small_fn, stream, &mut args) }
    }

    pub fn relu2_q8_1(&self, stream: CuStream, mut p: Relu2Q81Params) -> Result<(), CudaError> {
        if p.rows == 0 || p.cols == 0 {
            return Ok(());
        }
        if !p.cols.is_multiple_of(32) {
            return Err(CudaError::InvalidArg(format!(
                "relu2_q8_1 cols={} must be multiple of 32",
                p.cols
            )));
        }
        let mut pdl = u32::from(p.enable_pdl);
        let n_blocks = p.cols / 32;
        let grid_x = n_blocks.div_ceil(8);
        let mut args: [*mut c_void; 7] = [
            &mut p.x as *mut CuDevicePtr as *mut c_void,
            &mut p.out_q8_1 as *mut CuDevicePtr as *mut c_void,
            &mut p.out_f32 as *mut CuDevicePtr as *mut c_void,
            &mut p.rows as *mut u32 as *mut c_void,
            &mut p.cols as *mut u32 as *mut c_void,
            &mut p.clamp as *mut f32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([grid_x, p.rows, 1], [256, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, self.relu2_q8_1_fn, stream, &mut args) }
    }

    pub fn latent_combine(
        &self,
        stream: CuStream,
        mut p: LatentCombineParams,
    ) -> Result<(), CudaError> {
        if p.rows == 0 || p.cols == 0 || p.num_items == 0 || (p.out == 0 && p.out_bf16 == 0) {
            return Ok(());
        }
        let mut pdl = u32::from(p.enable_pdl);
        let smem = if p.cols <= 8192 { p.cols * 4 } else { 0 };
        let mut args: [*mut c_void; 10] = [
            &mut p.inputs as *mut CuDevicePtr as *mut c_void,
            &mut p.weights as *mut CuDevicePtr as *mut c_void,
            &mut p.norm_weight as *mut CuDevicePtr as *mut c_void,
            &mut p.out as *mut CuDevicePtr as *mut c_void,
            &mut p.out_bf16 as *mut CuDevicePtr as *mut c_void,
            &mut p.rows as *mut u32 as *mut c_void,
            &mut p.num_items as *mut u32 as *mut c_void,
            &mut p.cols as *mut u32 as *mut c_void,
            &mut p.eps as *mut f32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([p.rows, 1, 1], [256, 1, 1], smem, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, self.latent_combine_fn, stream, &mut args) }
    }

    pub fn abl4_full_rxr_rows(
        &self,
        stream: CuStream,
        mut p: Abl4FullRxrRowsParams,
    ) -> Result<(), CudaError> {
        if p.rows == 0 || p.hidden_size == 0 {
            return Ok(());
        }
        let mut pdl = u32::from(p.enable_pdl);
        let mut args: [*mut c_void; 8] = [
            &mut p.y as *mut CuDevicePtr as *mut c_void,
            &mut p.abl_slot as *mut CuDevicePtr as *mut c_void,
            &mut p.layer_index as *mut u32 as *mut c_void,
            &mut p.site as *mut u32 as *mut c_void,
            &mut p.rows as *mut u32 as *mut c_void,
            &mut p.hidden_size as *mut u32 as *mut c_void,
            &mut p.scale_override as *mut f32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([p.rows, 1, 1], [256, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, self.abl4_full_rxr_rows_fn, stream, &mut args) }
    }

    pub fn lora_apply_gemv(
        &self,
        stream: CuStream,
        mut p: LoraApplyGemvParams,
    ) -> Result<(), CudaError> {
        if p.rows == 0 || p.in_features == 0 || p.out_features == 0 {
            return Ok(());
        }
        let mut pdl = u32::from(p.enable_pdl);
        let grid_x = p.out_features.div_ceil(256);
        let mut args: [*mut c_void; 9] = [
            &mut p.x as *mut CuDevicePtr as *mut c_void,
            &mut p.y as *mut CuDevicePtr as *mut c_void,
            &mut p.descs as *mut CuDevicePtr as *mut c_void,
            &mut p.slot_idx as *mut u32 as *mut c_void,
            &mut p.rows as *mut u32 as *mut c_void,
            &mut p.in_features as *mut u32 as *mut c_void,
            &mut p.out_features as *mut u32 as *mut c_void,
            &mut p.extra_scale as *mut f32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([grid_x, p.rows, 1], [256, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, self.lora_apply_gemv_fn, stream, &mut args) }
    }

    pub fn embed_gather_dev(
        &self,
        stream: CuStream,
        mut p: EmbedGatherDevParams,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 || p.hidden_size == 0 {
            return Ok(());
        }
        let func = match (p.table_dtype, p.out_dtype) {
            (DType::Bf16, DType::Bf16) => self.embed_gather_dev_bf16_fn,
            (DType::Bf16, DType::F32) => self.embed_gather_dev_bf16_to_f32_fn,
            (DType::F32, DType::F32) => self.embed_gather_dev_f32_fn,
            (td, od) => {
                return Err(CudaError::Unsupported(format!(
                    "embed_gather_dev unsupported table={td:?} out={od:?}"
                )));
            }
        };
        let mut pdl = u32::from(p.enable_pdl);
        let mut args: [*mut c_void; 8] = [
            &mut p.table as *mut CuDevicePtr as *mut c_void,
            &mut p.token_ids as *mut CuDevicePtr as *mut c_void,
            &mut p.out as *mut CuDevicePtr as *mut c_void,
            &mut p.token_offset as *mut u32 as *mut c_void,
            &mut p.num_tokens as *mut u32 as *mut c_void,
            &mut p.hidden_size as *mut u32 as *mut c_void,
            &mut p.vocab_size as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([p.num_tokens, 1, 1], [256, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn mxfp8_subset_lm_head_argmax_scratch_bytes(m: u32, k: u32) -> usize {
        let align256 = |v: usize| -> usize { (v + 255) & !255 };
        let qx_bytes = align256((m as usize) * (k as usize / 32) * MXFP8_QUANT2_BLOCK_BYTES);
        let partial_bytes = align256((m as usize) * 1024 * 16);
        qx_bytes + partial_bytes
    }

    pub fn mxfp8_subset_lm_head_argmax(
        &self,
        stream: CuStream,
        mut p: MxFp8SubsetLmHeadArgmaxParams,
    ) -> Result<(), CudaError> {
        if p.m == 0 || p.v_sub == 0 || p.k == 0 {
            return Ok(());
        }
        if p.m > 8 || !p.k.is_multiple_of(128) {
            return Err(CudaError::InvalidArg(format!(
                "invalid mxfp8_subset_lm_head_argmax args m={} k={}",
                p.m, p.k
            )));
        }
        let need = Self::mxfp8_subset_lm_head_argmax_scratch_bytes(p.m, p.k);
        if p.scratch == 0 || p.scratch_bytes < need {
            return Err(CudaError::InvalidArg(format!(
                "mxfp8_subset_lm_head_argmax scratch {} < required {}",
                p.scratch_bytes, need
            )));
        }
        let block_fn = self.mxfp8_subset_lm_head_block_argmax_fn.ok_or_else(|| {
            CudaError::Unsupported("MXFP8 subset lm_head argmax requires SM120".to_string())
        })?;
        let reduce_fn = self.mxfp8_subset_argmax_reduce_fn.ok_or_else(|| {
            CudaError::Unsupported("MXFP8 subset argmax reduce requires SM120".to_string())
        })?;

        let align256 = |v: usize| -> usize { (v + 255) & !255 };
        let qx_bytes = align256((p.m as usize) * (p.k as usize / 32) * MXFP8_QUANT2_BLOCK_BYTES);
        let mut qx_ptr = p.scratch;
        let mut partials_ptr = p.scratch + qx_bytes as u64;

        self.mxfp8_quantize_x_2term(
            stream,
            MxFp8QuantizeXParams {
                x: p.x,
                x_dtype: DType::F32,
                out_q: qx_ptr,
                rows: p.m,
                k: p.k,
                enable_pdl: p.enable_pdl,
            },
        )?;

        let cta_tiles = p.v_sub.div_ceil(64).max(1);
        let mut grid_x = if cta_tiles <= 1024 {
            cta_tiles
        } else {
            let per_cta = cta_tiles.div_ceil(1024);
            cta_tiles.div_ceil(per_cta).min(1024)
        };
        let mut pdl = u32::from(p.enable_pdl);
        let smem_bytes = 4 * 16 * 36 * 4;
        let mut block_args: [*mut c_void; 9] = [
            &mut qx_ptr as *mut CuDevicePtr as *mut c_void,
            &mut p.w as *mut CuDevicePtr as *mut c_void,
            &mut p.vocab_ids as *mut CuDevicePtr as *mut c_void,
            &mut partials_ptr as *mut CuDevicePtr as *mut c_void,
            &mut p.m as *mut u32 as *mut c_void,
            &mut p.v_sub as *mut u32 as *mut c_void,
            &mut p.full_vocab as *mut u32 as *mut c_void,
            &mut p.k as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let block_cfg = PdlLaunchConfig::new([grid_x, 1, 1], [128, 1, 1], smem_bytes, p.enable_pdl);
        unsafe { block_cfg.launch(&self.rt, block_fn, stream, &mut block_args)? };

        let mut red_args: [*mut c_void; 5] = [
            &mut partials_ptr as *mut CuDevicePtr as *mut c_void,
            &mut p.out_token_ids as *mut CuDevicePtr as *mut c_void,
            &mut p.out_values as *mut CuDevicePtr as *mut c_void,
            &mut grid_x as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let red_cfg = PdlLaunchConfig::new([p.m, 1, 1], [256, 1, 1], 0, p.enable_pdl);
        unsafe { red_cfg.launch(&self.rt, reduce_fn, stream, &mut red_args) }
    }

    pub fn nvfp4_blocks_to_planes(
        &self,
        stream: CuStream,
        mut p: NvFp4BlocksToPlanesParams,
    ) -> Result<(), CudaError> {
        if p.rows == 0 || p.k == 0 {
            return Ok(());
        }
        if !p.k.is_multiple_of(64) {
            return Err(CudaError::InvalidArg(format!(
                "nvfp4_blocks_to_planes k={} must be multiple of 64",
                p.k
            )));
        }
        let func = self.nvfp4_blocks_to_planes_fn.ok_or_else(|| {
            CudaError::Unsupported("nvfp4_blocks_to_planes requires SM120".to_string())
        })?;
        let mut ggml = u32::from(p.ggml_interleaved);
        let mut pdl = u32::from(p.enable_pdl);
        let total = (p.rows as u64) * ((p.k / 64) as u64);
        let grid_x = total.div_ceil(256) as u32;
        let mut args: [*mut c_void; 6] = [
            &mut p.src_blocks as *mut CuDevicePtr as *mut c_void,
            &mut p.dst_planes as *mut CuDevicePtr as *mut c_void,
            &mut p.rows as *mut u32 as *mut c_void,
            &mut p.k as *mut u32 as *mut c_void,
            &mut ggml as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([grid_x, 1, 1], [256, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn nvfp4_decode_gemv(
        &self,
        stream: CuStream,
        mut p: NvFp4DecodeGemvParams,
    ) -> Result<(), CudaError> {
        if p.m == 0 || p.n == 0 || p.k == 0 {
            return Ok(());
        }
        if p.m > 16 || !p.k.is_multiple_of(64) {
            return Err(CudaError::InvalidArg(format!(
                "nvfp4_decode_gemv expects m in 1..=16 and k%64==0, got m={} k={}",
                p.m, p.k
            )));
        }
        let mut x_bf16 = match p.x_dtype {
            DType::Bf16 => 1u32,
            DType::F32 => 0u32,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "nvfp4_decode_gemv unsupported x_dtype {other:?}"
                )));
            }
        };
        let mut out_bf16 = match p.y_dtype {
            DType::Bf16 => 1u32,
            DType::F32 => 0u32,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "nvfp4_decode_gemv unsupported y_dtype {other:?}"
                )));
            }
        };

        let (
            epi_mode,
            mut residual_ptr,
            mut res_bf16,
            mut w1_ptr,
            mut w1_scale_ptr,
            mut w1_scale_val,
        ) = match p.epilogue {
            NvFp4Epilogue::Plain => (0u32, 0u64, 0u32, 0u64, 0u64, 1.0f32),
            NvFp4Epilogue::ResidualAdd {
                residual,
                residual_dtype,
            } => {
                let rb = match residual_dtype {
                    DType::Bf16 => 1u32,
                    DType::F32 => 0u32,
                    other => {
                        return Err(CudaError::Unsupported(format!(
                            "nvfp4_decode_gemv unsupported residual_dtype {other:?}"
                        )));
                    }
                };
                (1u32, residual, rb, 0u64, 0u64, 1.0f32)
            }
            NvFp4Epilogue::Abl4 { residual_dtype, .. } => {
                let rb = match residual_dtype {
                    DType::Bf16 => 1u32,
                    DType::F32 => 0u32,
                    other => {
                        return Err(CudaError::Unsupported(format!(
                            "nvfp4_decode_gemv unsupported residual_dtype {other:?}"
                        )));
                    }
                };
                (2u32, 0u64, rb, 0u64, 0u64, 1.0f32)
            }
            NvFp4Epilogue::SwiGlu {
                w_up,
                w_up_scale_ptr,
                w_up_scale,
            } => (3u32, 0u64, 0u32, w_up, w_up_scale_ptr, w_up_scale),
        };

        let align256 = |v: usize| -> usize { (v + 255) & !255 };
        let mut num_terms: u32 = if (p.m == 1 && p.k <= 8192) || (p.m == 2 && p.k <= 4096) {
            3
        } else {
            2
        };
        let total_cols = (p.m * num_terms) as usize;
        let codes_bytes = align256(total_cols * (p.k as usize / 2));
        let scales_bytes = align256(total_cols * (p.k as usize / 64) * 4);
        let gs_bytes = align256((p.m as usize) * 4);
        let need_tmp_y = matches!(
            p.epilogue,
            NvFp4Epilogue::SwiGlu { .. } | NvFp4Epilogue::Abl4 { .. }
        );
        let tmp_y_bytes = if matches!(p.epilogue, NvFp4Epilogue::SwiGlu { .. }) {
            align256(2 * (p.m as usize) * (p.n as usize) * 4)
        } else if matches!(p.epilogue, NvFp4Epilogue::Abl4 { .. }) {
            align256((p.m as usize) * (p.n as usize) * 4)
        } else {
            0
        };

        let n_tiles = p.n.div_ceil(16);
        let grid_y = if epi_mode == 3 { 2u32 } else { 1u32 };
        let sm_count = (self.rt.info.sm_count.max(1) as u32).min(256);
        let max_sk_by_k = ((p.k / 64) / 8).max(1);
        let mut split_k = if p.m == 1 {
            if p.k > 4096 && n_tiles < (sm_count * 4) / grid_y {
                let target_ctas = (sm_count * 13) / grid_y;
                (target_ctas / n_tiles.max(1)).clamp(2, 8).min(max_sk_by_k)
            } else if p.k >= 1024 && n_tiles <= 32 && max_sk_by_k >= 2 {
                2
            } else {
                1
            }
        } else {
            1
        };
        let splitk_part_bytes = if p.m == 1 && split_k > 1 {
            align256((grid_y as usize) * (split_k as usize) * (p.n as usize) * 4)
        } else {
            0
        };
        let splitk_need = codes_bytes + scales_bytes + gs_bytes + tmp_y_bytes + splitk_part_bytes;
        let use_m1_splitk =
            p.m == 1 && split_k > 1 && p.scratch != 0 && p.scratch_bytes >= splitk_need;
        let can_use_m1_fused = !use_m1_splitk && p.m == 1 && p.k <= 32768 && (p.x & 15) == 0;
        let req_scratch = if use_m1_splitk {
            splitk_need
        } else if can_use_m1_fused {
            tmp_y_bytes
        } else {
            codes_bytes + scales_bytes + gs_bytes + tmp_y_bytes
        };
        if req_scratch > 0 && (p.scratch == 0 || p.scratch_bytes < req_scratch) {
            return Err(CudaError::InvalidArg(format!(
                "nvfp4_decode_gemv scratch {} < required {}",
                p.scratch_bytes, req_scratch
            )));
        }

        let mut pdl = u32::from(p.enable_pdl);
        let mut gemv_out_ptr = if need_tmp_y {
            if can_use_m1_fused {
                p.scratch
            } else {
                p.scratch + (codes_bytes + scales_bytes + gs_bytes) as u64
            }
        } else {
            p.y
        };
        let mut gemv_out_bf16 = if need_tmp_y { 0u32 } else { out_bf16 };
        let mut swiglu_done_in_reduce = false;

        if use_m1_splitk {
            let quant_fn = self.nvfp4_quantize_act_decode_fn.ok_or_else(|| {
                CudaError::Unsupported("nvfp4_quantize_act_decode requires SM120".to_string())
            })?;
            let sk_fn = self.nvfp4_decode_gemv_m1_splitk_fn.ok_or_else(|| {
                CudaError::Unsupported("nvfp4_decode_gemv_m1_splitk requires SM120".to_string())
            })?;
            let mut q_codes = p.scratch;
            let mut q_scales = q_codes + codes_bytes as u64;
            let mut q_gs = q_scales + scales_bytes as u64;
            let mut part_y =
                p.scratch + (codes_bytes + scales_bytes + gs_bytes + tmp_y_bytes) as u64;

            let mut q_args: [*mut c_void; 9] = [
                &mut p.x as *mut CuDevicePtr as *mut c_void,
                &mut q_codes as *mut CuDevicePtr as *mut c_void,
                &mut q_scales as *mut CuDevicePtr as *mut c_void,
                &mut q_gs as *mut CuDevicePtr as *mut c_void,
                &mut p.m as *mut u32 as *mut c_void,
                &mut p.k as *mut u32 as *mut c_void,
                &mut x_bf16 as *mut u32 as *mut c_void,
                &mut num_terms as *mut u32 as *mut c_void,
                &mut pdl as *mut u32 as *mut c_void,
            ];
            let q_cfg = PdlLaunchConfig::new([1, 1, 1], [256, 1, 1], 0, p.enable_pdl);
            unsafe { q_cfg.launch(&self.rt, quant_fn, stream, &mut q_args)? };

            let mut gemv_epi = if epi_mode == 2 { 0u32 } else { epi_mode };
            let mut sk_args: [*mut c_void; 20] = [
                &mut q_codes as *mut CuDevicePtr as *mut c_void,
                &mut q_scales as *mut CuDevicePtr as *mut c_void,
                &mut q_gs as *mut CuDevicePtr as *mut c_void,
                &mut p.w as *mut CuDevicePtr as *mut c_void,
                &mut w1_ptr as *mut CuDevicePtr as *mut c_void,
                &mut p.w_scale_ptr as *mut CuDevicePtr as *mut c_void,
                &mut w1_scale_ptr as *mut CuDevicePtr as *mut c_void,
                &mut p.w_scale as *mut f32 as *mut c_void,
                &mut w1_scale_val as *mut f32 as *mut c_void,
                &mut residual_ptr as *mut CuDevicePtr as *mut c_void,
                &mut part_y as *mut CuDevicePtr as *mut c_void,
                &mut gemv_out_ptr as *mut CuDevicePtr as *mut c_void,
                &mut p.n as *mut u32 as *mut c_void,
                &mut p.k as *mut u32 as *mut c_void,
                &mut num_terms as *mut u32 as *mut c_void,
                &mut split_k as *mut u32 as *mut c_void,
                &mut gemv_epi as *mut u32 as *mut c_void,
                &mut res_bf16 as *mut u32 as *mut c_void,
                &mut gemv_out_bf16 as *mut u32 as *mut c_void,
                &mut pdl as *mut u32 as *mut c_void,
            ];
            let sk_cfg =
                PdlLaunchConfig::new([n_tiles, split_k, grid_y], [256, 1, 1], 0, p.enable_pdl);
            unsafe { sk_cfg.launch(&self.rt, sk_fn, stream, &mut sk_args)? };

            if split_k > 1 {
                let red_fn = self.nvfp4_decode_m1_splitk_reduce_fn.ok_or_else(|| {
                    CudaError::Unsupported(
                        "nvfp4_decode_m1_splitk_reduce requires SM120".to_string(),
                    )
                })?;
                let mut red_out = if epi_mode == 3 { p.y } else { gemv_out_ptr };
                let mut red_out_bf16 = if epi_mode == 3 {
                    out_bf16
                } else {
                    gemv_out_bf16
                };
                let mut r_args: [*mut c_void; 9] = [
                    &mut part_y as *mut CuDevicePtr as *mut c_void,
                    &mut residual_ptr as *mut CuDevicePtr as *mut c_void,
                    &mut red_out as *mut CuDevicePtr as *mut c_void,
                    &mut p.n as *mut u32 as *mut c_void,
                    &mut split_k as *mut u32 as *mut c_void,
                    &mut gemv_epi as *mut u32 as *mut c_void,
                    &mut res_bf16 as *mut u32 as *mut c_void,
                    &mut red_out_bf16 as *mut u32 as *mut c_void,
                    &mut pdl as *mut u32 as *mut c_void,
                ];
                let r_cfg =
                    PdlLaunchConfig::new([p.n.div_ceil(256), 1, 1], [256, 1, 1], 0, p.enable_pdl);
                unsafe { r_cfg.launch(&self.rt, red_fn, stream, &mut r_args)? };
                if epi_mode == 3 {
                    swiglu_done_in_reduce = true;
                }
            }
        } else if can_use_m1_fused {
            let m1_fn = self.nvfp4_decode_gemv_m1_fused_fn.ok_or_else(|| {
                CudaError::Unsupported("nvfp4_decode_gemv requires SM120".to_string())
            })?;
            let max_persistent = (sm_count * 4) / grid_y;
            let grid_x = n_tiles.min(max_persistent.max(1));
            let smem_bytes = num_terms * (p.k / 2) + num_terms * (p.k / 16);
            let mut gemv_epi = if epi_mode == 2 { 0u32 } else { epi_mode };
            let mut args: [*mut c_void; 17] = [
                &mut p.x as *mut CuDevicePtr as *mut c_void,
                &mut p.w as *mut CuDevicePtr as *mut c_void,
                &mut w1_ptr as *mut CuDevicePtr as *mut c_void,
                &mut p.w_scale_ptr as *mut CuDevicePtr as *mut c_void,
                &mut w1_scale_ptr as *mut CuDevicePtr as *mut c_void,
                &mut p.w_scale as *mut f32 as *mut c_void,
                &mut w1_scale_val as *mut f32 as *mut c_void,
                &mut residual_ptr as *mut CuDevicePtr as *mut c_void,
                &mut gemv_out_ptr as *mut CuDevicePtr as *mut c_void,
                &mut p.n as *mut u32 as *mut c_void,
                &mut p.k as *mut u32 as *mut c_void,
                &mut num_terms as *mut u32 as *mut c_void,
                &mut x_bf16 as *mut u32 as *mut c_void,
                &mut gemv_epi as *mut u32 as *mut c_void,
                &mut res_bf16 as *mut u32 as *mut c_void,
                &mut gemv_out_bf16 as *mut u32 as *mut c_void,
                &mut pdl as *mut u32 as *mut c_void,
            ];
            let cfg =
                PdlLaunchConfig::new([grid_x, grid_y, 1], [256, 1, 1], smem_bytes, p.enable_pdl);
            unsafe { cfg.launch(&self.rt, m1_fn, stream, &mut args)? };
        } else {
            let quant_fn = self.nvfp4_quantize_act_decode_fn.ok_or_else(|| {
                CudaError::Unsupported("nvfp4_quantize_act_decode requires SM120".to_string())
            })?;
            let gemv_fn = self.nvfp4_decode_gemv_kernel_fn.ok_or_else(|| {
                CudaError::Unsupported("nvfp4_decode_gemv requires SM120".to_string())
            })?;
            let mut q_codes = p.scratch;
            let mut q_scales = q_codes + codes_bytes as u64;
            let mut q_gs = q_scales + scales_bytes as u64;

            let mut q_args: [*mut c_void; 9] = [
                &mut p.x as *mut CuDevicePtr as *mut c_void,
                &mut q_codes as *mut CuDevicePtr as *mut c_void,
                &mut q_scales as *mut CuDevicePtr as *mut c_void,
                &mut q_gs as *mut CuDevicePtr as *mut c_void,
                &mut p.m as *mut u32 as *mut c_void,
                &mut p.k as *mut u32 as *mut c_void,
                &mut x_bf16 as *mut u32 as *mut c_void,
                &mut num_terms as *mut u32 as *mut c_void,
                &mut pdl as *mut u32 as *mut c_void,
            ];
            let q_cfg = PdlLaunchConfig::new([p.m, 1, 1], [256, 1, 1], 0, p.enable_pdl);
            unsafe { q_cfg.launch(&self.rt, quant_fn, stream, &mut q_args)? };

            let grid_x = p.n.div_ceil(16);
            let grid_y = if epi_mode == 3 { 2 } else { 1 };
            let mut gemv_epi = if epi_mode == 2 { 0u32 } else { epi_mode };
            let mut g_args: [*mut c_void; 19] = [
                &mut q_codes as *mut CuDevicePtr as *mut c_void,
                &mut q_scales as *mut CuDevicePtr as *mut c_void,
                &mut q_gs as *mut CuDevicePtr as *mut c_void,
                &mut p.w as *mut CuDevicePtr as *mut c_void,
                &mut w1_ptr as *mut CuDevicePtr as *mut c_void,
                &mut p.w_scale_ptr as *mut CuDevicePtr as *mut c_void,
                &mut w1_scale_ptr as *mut CuDevicePtr as *mut c_void,
                &mut p.w_scale as *mut f32 as *mut c_void,
                &mut w1_scale_val as *mut f32 as *mut c_void,
                &mut residual_ptr as *mut CuDevicePtr as *mut c_void,
                &mut gemv_out_ptr as *mut CuDevicePtr as *mut c_void,
                &mut p.m as *mut u32 as *mut c_void,
                &mut p.n as *mut u32 as *mut c_void,
                &mut p.k as *mut u32 as *mut c_void,
                &mut num_terms as *mut u32 as *mut c_void,
                &mut gemv_epi as *mut u32 as *mut c_void,
                &mut res_bf16 as *mut u32 as *mut c_void,
                &mut gemv_out_bf16 as *mut u32 as *mut c_void,
                &mut pdl as *mut u32 as *mut c_void,
            ];
            let g_cfg = PdlLaunchConfig::new([grid_x, grid_y, 1], [256, 1, 1], 0, p.enable_pdl);
            unsafe { g_cfg.launch(&self.rt, gemv_fn, stream, &mut g_args)? };
        }

        match p.epilogue {
            NvFp4Epilogue::SwiGlu { .. } => {
                if swiglu_done_in_reduce {
                    return Ok(());
                }
                let swiglu_fn = self.nvfp4_swiglu_finish_fn.ok_or_else(|| {
                    CudaError::Unsupported("nvfp4_swiglu_finish requires SM120".to_string())
                })?;
                let total = (p.m as u64) * (p.n as u64);
                let grid_x = total.div_ceil(256) as u32;
                let mut s_args: [*mut c_void; 6] = [
                    &mut gemv_out_ptr as *mut CuDevicePtr as *mut c_void,
                    &mut p.y as *mut CuDevicePtr as *mut c_void,
                    &mut p.m as *mut u32 as *mut c_void,
                    &mut p.n as *mut u32 as *mut c_void,
                    &mut out_bf16 as *mut u32 as *mut c_void,
                    &mut pdl as *mut u32 as *mut c_void,
                ];
                let s_cfg = PdlLaunchConfig::new([grid_x, 1, 1], [256, 1, 1], 0, p.enable_pdl);
                unsafe { s_cfg.launch(&self.rt, swiglu_fn, stream, &mut s_args) }
            }
            NvFp4Epilogue::Abl4 {
                mut abl_slot,
                mut layer_index,
                mut site,
                mut scale_override,
                mut residual,
                ..
            } => {
                let abl_fn = self.nvfp4_abl4_residual_epilogue_fn.ok_or_else(|| {
                    CudaError::Unsupported(
                        "nvfp4_abl4_residual_epilogue requires SM120".to_string(),
                    )
                })?;
                let mut a_args: [*mut c_void; 12] = [
                    &mut gemv_out_ptr as *mut CuDevicePtr as *mut c_void,
                    &mut residual as *mut CuDevicePtr as *mut c_void,
                    &mut abl_slot as *mut CuDevicePtr as *mut c_void,
                    &mut p.y as *mut CuDevicePtr as *mut c_void,
                    &mut layer_index as *mut u32 as *mut c_void,
                    &mut site as *mut u32 as *mut c_void,
                    &mut p.m as *mut u32 as *mut c_void,
                    &mut p.n as *mut u32 as *mut c_void,
                    &mut scale_override as *mut f32 as *mut c_void,
                    &mut res_bf16 as *mut u32 as *mut c_void,
                    &mut out_bf16 as *mut u32 as *mut c_void,
                    &mut pdl as *mut u32 as *mut c_void,
                ];
                let a_cfg = PdlLaunchConfig::new([p.m, 1, 1], [256, 1, 1], 0, p.enable_pdl);
                unsafe { a_cfg.launch(&self.rt, abl_fn, stream, &mut a_args) }
            }
            NvFp4Epilogue::Plain | NvFp4Epilogue::ResidualAdd { .. } => Ok(()),
        }
    }

    pub fn nvfp4_prefill_gemm(
        &self,
        stream: CuStream,
        mut p: NvFp4PrefillGemmParams,
    ) -> Result<(), CudaError> {
        if p.m == 0 || p.n == 0 || p.k == 0 {
            return Ok(());
        }
        if !p.k.is_multiple_of(64) {
            return Err(CudaError::InvalidArg(format!(
                "nvfp4_prefill_gemm k={} must be multiple of 64",
                p.k
            )));
        }
        let mut x_bf16 = match p.x_dtype {
            DType::Bf16 => 1u32,
            DType::F32 => 0u32,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "nvfp4_prefill_gemm unsupported x_dtype {other:?}"
                )));
            }
        };
        let mut out_bf16 = match p.y_dtype {
            DType::Bf16 => 1u32,
            DType::F32 => 0u32,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "nvfp4_prefill_gemm unsupported y_dtype {other:?}"
                )));
            }
        };
        let mut res_bf16 = if p.add_residual && p.residual != 0 {
            match p.residual_dtype {
                DType::Bf16 => 1u32,
                DType::F32 => 0u32,
                other => {
                    return Err(CudaError::Unsupported(format!(
                        "nvfp4_prefill_gemm unsupported residual_dtype {other:?}"
                    )));
                }
            }
        } else {
            0u32
        };

        let mut ld_x = if p.ld_x == 0 { p.k } else { p.ld_x };
        let mut ld_y = if p.ld_y == 0 { p.n as u64 } else { p.ld_y };
        let mut two_term = u32::from(!p.single_term_fast);
        let mut pdl = u32::from(p.enable_pdl);
        let align256 = |v: usize| -> usize { (v + 255) & !255 };

        let can_tma = self.rt.api.cu_tensor_map_encode_tiled.is_some()
            && p.n.is_multiple_of(128)
            && p.k.is_multiple_of(256)
            && (p.w & 15) == 0
            && (p.scratch & 255) == 0
            && ld_y.is_multiple_of(2);

        if can_tma {
            let mut tile_bt: u32 = if p.single_term_fast { 256 } else { 128 };
            let mut padded_m = p.m.div_ceil(tile_bt) * tile_bt;
            let codes_bytes = align256((padded_m as usize) * (p.k as usize / 2));
            let scales_bytes = align256((padded_m as usize) * (p.k as usize / 16));
            let gs_bytes = align256((padded_m as usize) * 4);
            let need = if p.single_term_fast {
                codes_bytes + scales_bytes + gs_bytes
            } else {
                2 * codes_bytes + 2 * scales_bytes + gs_bytes
            };
            if p.scratch == 0 || p.scratch_bytes < need {
                return Err(CudaError::InvalidArg(format!(
                    "nvfp4_prefill_gemm scratch {} < required {}",
                    p.scratch_bytes, need
                )));
            }

            let mut codes0 = p.scratch;
            let mut codes1 = if p.single_term_fast {
                codes0
            } else {
                codes0 + codes_bytes as u64
            };
            let mut scales0 = if p.single_term_fast {
                codes0 + codes_bytes as u64
            } else {
                codes1 + codes_bytes as u64
            };
            let mut scales1 = if p.single_term_fast {
                scales0
            } else {
                scales0 + scales_bytes as u64
            };
            let mut gs_ptr = if p.single_term_fast {
                scales0 + scales_bytes as u64
            } else {
                scales1 + scales_bytes as u64
            };

            let q_fn = self.nvfp4_quantize_act_prefill_fn.ok_or_else(|| {
                CudaError::Unsupported("nvfp4_quantize_act_prefill requires SM120".to_string())
            })?;
            let mut q_args: [*mut c_void; 14] = [
                &mut p.x as *mut CuDevicePtr as *mut c_void,
                &mut codes0 as *mut CuDevicePtr as *mut c_void,
                &mut codes1 as *mut CuDevicePtr as *mut c_void,
                &mut scales0 as *mut CuDevicePtr as *mut c_void,
                &mut scales1 as *mut CuDevicePtr as *mut c_void,
                &mut gs_ptr as *mut CuDevicePtr as *mut c_void,
                &mut p.m as *mut u32 as *mut c_void,
                &mut padded_m as *mut u32 as *mut c_void,
                &mut p.k as *mut u32 as *mut c_void,
                &mut ld_x as *mut u32 as *mut c_void,
                &mut x_bf16 as *mut u32 as *mut c_void,
                &mut two_term as *mut u32 as *mut c_void,
                &mut tile_bt as *mut u32 as *mut c_void,
                &mut pdl as *mut u32 as *mut c_void,
            ];
            let q_cfg =
                PdlLaunchConfig::new([padded_m.div_ceil(4), 1, 1], [128, 1, 1], 0, p.enable_pdl);
            unsafe { q_cfg.launch(&self.rt, q_fn, stream, &mut q_args)? };

            let code_w = (p.k / 2) as u64;
            let tm_a0 = self.rt.encode_tensor_map_2d(
                CU_TENSOR_MAP_DATA_TYPE_UINT8,
                codes0,
                code_w,
                padded_m as u64,
                code_w,
                64,
                tile_bt,
                CU_TENSOR_MAP_SWIZZLE_64B,
                CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
            )?;
            let tm_a1 = if p.single_term_fast {
                tm_a0
            } else {
                self.rt.encode_tensor_map_2d(
                    CU_TENSOR_MAP_DATA_TYPE_UINT8,
                    codes1,
                    code_w,
                    padded_m as u64,
                    code_w,
                    64,
                    tile_bt,
                    CU_TENSOR_MAP_SWIZZLE_64B,
                    CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                )?
            };
            let sc_box_h = tile_bt / 16;
            let sc_rows = ((padded_m / tile_bt) * (p.k / 256) * sc_box_h) as u64;
            let tm_as0 = self.rt.encode_tensor_map_2d(
                CU_TENSOR_MAP_DATA_TYPE_UINT16,
                scales0,
                128,
                sc_rows,
                256,
                128,
                sc_box_h,
                CU_TENSOR_MAP_SWIZZLE_NONE,
                CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
            )?;
            let tm_as1 = if p.single_term_fast {
                tm_as0
            } else {
                self.rt.encode_tensor_map_2d(
                    CU_TENSOR_MAP_DATA_TYPE_UINT16,
                    scales1,
                    128,
                    sc_rows,
                    256,
                    128,
                    sc_box_h,
                    CU_TENSOR_MAP_SWIZZLE_NONE,
                    CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                )?
            };
            let tm_bc = self.rt.encode_tensor_map_2d(
                CU_TENSOR_MAP_DATA_TYPE_UINT8,
                p.w,
                code_w,
                p.n as u64,
                code_w,
                64,
                128,
                CU_TENSOR_MAP_SWIZZLE_64B,
                CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
            )?;
            let w_sc_ptr = p.w + nvfp4_planes_scale_offset(p.n, p.k) as u64;
            let w_sc_rows = ((p.n / 128) * (p.k / 64) * 32) as u64;
            let tm_bs = self.rt.encode_tensor_map_2d(
                CU_TENSOR_MAP_DATA_TYPE_UINT8,
                w_sc_ptr,
                16,
                w_sc_rows,
                16,
                16,
                64,
                CU_TENSOR_MAP_SWIZZLE_NONE,
                CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
            )?;

            let tok_tiles = (padded_m / tile_bt) as i32;
            let row_tiles = (p.n / 128) as i32;
            let mut tma_args = NvFp4DenseTmaArgs {
                a_codes0: tm_a0,
                a_codes1: tm_a1,
                a_scales0: tm_as0,
                a_scales1: tm_as1,
                b_codes: tm_bc,
                b_scales: tm_bs,
                gs: gs_ptr,
                w_scale_ptr: p.w_scale_ptr,
                residual: p.residual,
                dst: p.y,
                ld_dst: ld_y,
                w_scale_val: p.w_scale,
                tokens: p.m as i32,
                n_rows: p.n as i32,
                k_cols: p.k as i32,
                tok_tiles,
                add_residual: u32::from(p.add_residual && p.residual != 0),
                res_bf16,
                out_bf16,
                pdl,
                _pad: [0; 13],
            };
            let tma_fn = if p.single_term_fast {
                self.nvfp4_prefill_tma_1term_fn
            } else {
                self.nvfp4_prefill_tma_2term_fn
            }
            .ok_or_else(|| {
                CudaError::Unsupported("nvfp4_prefill_tma requires SM120".to_string())
            })?;
            let grid_x = (tok_tiles * row_tiles) as u32;
            let mut k_args: [*mut c_void; 1] =
                [&mut tma_args as *mut NvFp4DenseTmaArgs as *mut c_void];
            let cfg = PdlLaunchConfig::new(
                [grid_x, 1, 1],
                [384, 1, 1],
                NVFP4_TMA_SMEM_BYTES,
                p.enable_pdl,
            );
            return unsafe { cfg.launch(&self.rt, tma_fn, stream, &mut k_args) };
        }

        if ld_x != p.k {
            return Err(CudaError::InvalidArg(format!(
                "nvfp4_prefill_gemm fallback requires contiguous x (ld_x={} != k={})",
                ld_x, p.k
            )));
        }
        let mut num_terms: u32 = if p.single_term_fast { 1 } else { 2 };
        let total_cols = (p.m as usize) * (num_terms as usize);
        let codes_bytes = align256(total_cols * (p.k as usize / 2));
        let scales_bytes = align256(total_cols * (p.k as usize / 64) * 4);
        let gs_bytes = align256((p.m as usize) * 4);
        let need = codes_bytes + scales_bytes + gs_bytes;
        if p.scratch == 0 || p.scratch_bytes < need {
            return Err(CudaError::InvalidArg(format!(
                "nvfp4_prefill_gemm fallback scratch {} < required {}",
                p.scratch_bytes, need
            )));
        }
        let q_fn = self.nvfp4_quantize_act_decode_fn.ok_or_else(|| {
            CudaError::Unsupported("nvfp4_quantize_act_decode requires SM120".to_string())
        })?;
        let fb_fn = self.nvfp4_prefill_fallback_gemm_fn.ok_or_else(|| {
            CudaError::Unsupported("nvfp4_prefill_fallback_gemm requires SM120".to_string())
        })?;

        let mut q_codes = p.scratch;
        let mut q_scales = q_codes + codes_bytes as u64;
        let mut q_gs = q_scales + scales_bytes as u64;
        let mut q_args: [*mut c_void; 9] = [
            &mut p.x as *mut CuDevicePtr as *mut c_void,
            &mut q_codes as *mut CuDevicePtr as *mut c_void,
            &mut q_scales as *mut CuDevicePtr as *mut c_void,
            &mut q_gs as *mut CuDevicePtr as *mut c_void,
            &mut p.m as *mut u32 as *mut c_void,
            &mut p.k as *mut u32 as *mut c_void,
            &mut x_bf16 as *mut u32 as *mut c_void,
            &mut num_terms as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let q_cfg = PdlLaunchConfig::new([p.m, 1, 1], [256, 1, 1], 0, p.enable_pdl);
        unsafe { q_cfg.launch(&self.rt, q_fn, stream, &mut q_args)? };

        let mut add_res = u32::from(p.add_residual && p.residual != 0);
        let mut fb_args: [*mut c_void; 17] = [
            &mut q_codes as *mut CuDevicePtr as *mut c_void,
            &mut q_scales as *mut CuDevicePtr as *mut c_void,
            &mut q_gs as *mut CuDevicePtr as *mut c_void,
            &mut p.w as *mut CuDevicePtr as *mut c_void,
            &mut p.w_scale_ptr as *mut CuDevicePtr as *mut c_void,
            &mut p.w_scale as *mut f32 as *mut c_void,
            &mut p.residual as *mut CuDevicePtr as *mut c_void,
            &mut p.y as *mut CuDevicePtr as *mut c_void,
            &mut p.m as *mut u32 as *mut c_void,
            &mut p.n as *mut u32 as *mut c_void,
            &mut p.k as *mut u32 as *mut c_void,
            &mut ld_y as *mut u64 as *mut c_void,
            &mut two_term as *mut u32 as *mut c_void,
            &mut add_res as *mut u32 as *mut c_void,
            &mut res_bf16 as *mut u32 as *mut c_void,
            &mut out_bf16 as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let fb_cfg = PdlLaunchConfig::new(
            [p.m.div_ceil(16), p.n.div_ceil(32), 1],
            [128, 1, 1],
            0,
            p.enable_pdl,
        );
        unsafe { fb_cfg.launch(&self.rt, fb_fn, stream, &mut fb_args) }
    }

    pub fn hybrid_kv_append(
        &self,
        stream: CuStream,
        mut p: HybridKvAppendParams,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 || p.num_kv_heads == 0 || p.head_dim == 0 {
            return Ok(());
        }
        if !p.head_dim.is_multiple_of(128) {
            return Err(CudaError::InvalidArg(format!(
                "hybrid_kv_append head_dim={} must be multiple of 128",
                p.head_dim
            )));
        }
        let mut in_bf16 = match p.in_dtype {
            DType::Bf16 => 1u32,
            DType::F32 => 0u32,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "hybrid_kv_append unsupported in_dtype {other:?}"
                )));
            }
        };
        let func = self
            .hybrid_kv_append_fn
            .ok_or_else(|| CudaError::Unsupported("hybrid_kv_append requires SM120".to_string()))?;
        let mut kv_fmt = p.kv_format.code();
        let mut pdl = u32::from(p.enable_pdl);
        let total_items = p.num_tokens * p.num_kv_heads * 2;
        let grid_x = total_items.div_ceil(8);
        let mut args: [*mut c_void; 18] = [
            &mut p.k_in as *mut CuDevicePtr as *mut c_void,
            &mut p.v_in as *mut CuDevicePtr as *mut c_void,
            &mut p.k_cache as *mut CuDevicePtr as *mut c_void,
            &mut p.v_cache as *mut CuDevicePtr as *mut c_void,
            &mut p.positions as *mut CuDevicePtr as *mut c_void,
            &mut p.num_tokens as *mut u32 as *mut c_void,
            &mut p.num_kv_heads as *mut u32 as *mut c_void,
            &mut p.head_dim as *mut u32 as *mut c_void,
            &mut p.k_in_stride as *mut u32 as *mut c_void,
            &mut p.v_in_stride as *mut u32 as *mut c_void,
            &mut p.k_cell_stride as *mut u64 as *mut c_void,
            &mut p.v_cell_stride as *mut u64 as *mut c_void,
            &mut p.start_pos as *mut u32 as *mut c_void,
            &mut p.kv_base_pos as *mut u32 as *mut c_void,
            &mut p.ring_cells as *mut u32 as *mut c_void,
            &mut kv_fmt as *mut u32 as *mut c_void,
            &mut in_bf16 as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([grid_x, 1, 1], [256, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn hybrid_decode_attn(
        &self,
        stream: CuStream,
        mut p: HybridDecodeAttnParams,
    ) -> Result<(), CudaError> {
        if p.num_queries == 0 || p.num_q_heads == 0 || p.num_kv_heads == 0 {
            return Ok(());
        }
        if (p.head_dim != 128 && p.head_dim != 256)
            || !p.num_q_heads.is_multiple_of(p.num_kv_heads)
            || (p.num_q_heads / p.num_kv_heads) > 16
        {
            return Err(CudaError::InvalidArg(format!(
                "hybrid_decode_attn invalid heads/dim q={} kv={} hd={}",
                p.num_q_heads, p.num_kv_heads, p.head_dim
            )));
        }
        let mut q_bf16 = match p.q_dtype {
            DType::Bf16 => 1u32,
            DType::F32 => 0u32,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "hybrid_decode_attn unsupported q_dtype {other:?}"
                )));
            }
        };
        let mut gate_bf16 = if p.gate != 0 {
            match p.gate_dtype {
                DType::Bf16 => 1u32,
                DType::F32 => 0u32,
                other => {
                    return Err(CudaError::Unsupported(format!(
                        "hybrid_decode_attn unsupported gate_dtype {other:?}"
                    )));
                }
            }
        } else {
            0u32
        };
        let mut out_bf16 = match p.out_dtype {
            DType::Bf16 => 1u32,
            DType::F32 => 0u32,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "hybrid_decode_attn unsupported out_dtype {other:?}"
                )));
            }
        };

        let span = p.key_hi.saturating_sub(p.key_lo);
        let eff_span = if p.window > 0 {
            span.min(p.window)
        } else {
            span
        };
        let est_tiles = eff_span.div_ceil(16).max(1);
        let sm_count = (self.rt.info.sm_count.max(1) as u32).min(512);
        let per_split_bytes = (p.num_queries.max(1) as usize)
            * (p.num_q_heads.max(1) as usize)
            * ((p.head_dim as usize) * 4 + 8);
        let scratch_split_cap = if per_split_bytes > 0 && p.scratch_bytes > 512 {
            ((p.scratch_bytes - 512) / per_split_bytes).clamp(1, 512) as u32
        } else {
            1
        };
        let auto_cap = scratch_split_cap.min(512);
        let cap_mult = if est_tiles <= 2048 { 4 } else { 6 };
        let max_balanced_splits = if auto_cap >= sm_count {
            ((auto_cap / sm_count).min(cap_mult)) * sm_count
        } else {
            auto_cap
        };
        let mut splits = if p.num_splits > 0 {
            p.num_splits.min(512)
        } else if p.kv_format == HybridKvFormat::NvFp4
            && p.num_kv_heads == 2
            && p.head_dim == 128
            && p.num_queries == 1
        {
            if est_tiles >= max_balanced_splits * 4 {
                max_balanced_splits
            } else {
                est_tiles.div_ceil(4).clamp(1, max_balanced_splits)
            }
        } else {
            est_tiles.div_ceil(8).clamp(1, 128.min(auto_cap))
        };

        let need =
            hybrid_decode_attn_scratch_bytes(p.num_queries, p.num_q_heads, p.head_dim, splits);
        if p.scratch == 0 || p.scratch_bytes < need {
            return Err(CudaError::InvalidArg(format!(
                "hybrid_decode_attn scratch {} < required {} for splits={}",
                p.scratch_bytes, need, splits
            )));
        }

        let align256 = |v: usize| -> usize { (v + 255) & !255 };
        let slots = (p.num_queries as usize) * (p.num_q_heads as usize) * (splits as usize);
        let mut part_o = p.scratch;
        let mut part_ml = part_o + align256(slots * (p.head_dim as usize) * 4) as u64;
        let mut causal = u32::from(p.causal);
        let mut pdl = u32::from(p.enable_pdl);

        if p.kv_format == HybridKvFormat::NvFp4 && p.num_kv_heads == 2 && p.head_dim == 128 {
            let fast_fn = self.hybrid_decode_nvfp4_2kv128_chunks_fn.ok_or_else(|| {
                CudaError::Unsupported(
                    "hybrid_decode_nvfp4_2kv128_chunks requires SM120".to_string(),
                )
            })?;
            let mut args: [*mut c_void; 22] = [
                &mut p.q as *mut CuDevicePtr as *mut c_void,
                &mut p.k_cache as *mut CuDevicePtr as *mut c_void,
                &mut p.v_cache as *mut CuDevicePtr as *mut c_void,
                &mut p.positions as *mut CuDevicePtr as *mut c_void,
                &mut part_o as *mut CuDevicePtr as *mut c_void,
                &mut part_ml as *mut CuDevicePtr as *mut c_void,
                &mut p.num_queries as *mut u32 as *mut c_void,
                &mut p.num_q_heads as *mut u32 as *mut c_void,
                &mut p.q_stride as *mut u32 as *mut c_void,
                &mut p.k_cell_stride as *mut u64 as *mut c_void,
                &mut p.v_cell_stride as *mut u64 as *mut c_void,
                &mut p.default_pos0 as *mut u32 as *mut c_void,
                &mut p.kv_base_pos as *mut u32 as *mut c_void,
                &mut p.ring_cells as *mut u32 as *mut c_void,
                &mut p.window as *mut u32 as *mut c_void,
                &mut p.key_lo as *mut u32 as *mut c_void,
                &mut p.key_hi as *mut u32 as *mut c_void,
                &mut p.scale as *mut f32 as *mut c_void,
                &mut splits as *mut u32 as *mut c_void,
                &mut q_bf16 as *mut u32 as *mut c_void,
                &mut causal as *mut u32 as *mut c_void,
                &mut pdl as *mut u32 as *mut c_void,
            ];
            let cfg = PdlLaunchConfig::new(
                [splits, p.num_queries, 1],
                [64, 1, 1],
                NVFP4_DECODE_ATTN_SMEM_BYTES,
                p.enable_pdl,
            );
            unsafe { cfg.launch(&self.rt, fast_fn, stream, &mut args)? };
        } else {
            let (gen_fn, threads) = if p.head_dim == 128 {
                (self.hybrid_decode_general_chunks_128_fn, 32u32)
            } else {
                (self.hybrid_decode_general_chunks_256_fn, 64u32)
            };
            let gen_fn = gen_fn.ok_or_else(|| {
                CudaError::Unsupported("hybrid_decode_general_chunks requires SM120".to_string())
            })?;
            let mut kv_fmt = p.kv_format.code();
            let mut args: [*mut c_void; 25] = [
                &mut p.q as *mut CuDevicePtr as *mut c_void,
                &mut p.k_cache as *mut CuDevicePtr as *mut c_void,
                &mut p.v_cache as *mut CuDevicePtr as *mut c_void,
                &mut p.positions as *mut CuDevicePtr as *mut c_void,
                &mut part_o as *mut CuDevicePtr as *mut c_void,
                &mut part_ml as *mut CuDevicePtr as *mut c_void,
                &mut p.num_queries as *mut u32 as *mut c_void,
                &mut p.num_q_heads as *mut u32 as *mut c_void,
                &mut p.num_kv_heads as *mut u32 as *mut c_void,
                &mut p.head_dim as *mut u32 as *mut c_void,
                &mut p.q_stride as *mut u32 as *mut c_void,
                &mut p.k_cell_stride as *mut u64 as *mut c_void,
                &mut p.v_cell_stride as *mut u64 as *mut c_void,
                &mut p.default_pos0 as *mut u32 as *mut c_void,
                &mut p.kv_base_pos as *mut u32 as *mut c_void,
                &mut p.ring_cells as *mut u32 as *mut c_void,
                &mut p.window as *mut u32 as *mut c_void,
                &mut p.key_lo as *mut u32 as *mut c_void,
                &mut p.key_hi as *mut u32 as *mut c_void,
                &mut p.scale as *mut f32 as *mut c_void,
                &mut splits as *mut u32 as *mut c_void,
                &mut kv_fmt as *mut u32 as *mut c_void,
                &mut q_bf16 as *mut u32 as *mut c_void,
                &mut causal as *mut u32 as *mut c_void,
                &mut pdl as *mut u32 as *mut c_void,
            ];
            let cfg = PdlLaunchConfig::new(
                [splits, p.num_queries * p.num_kv_heads, 1],
                [threads, 1, 1],
                0,
                p.enable_pdl,
            );
            unsafe { cfg.launch(&self.rt, gen_fn, stream, &mut args)? };
        }

        let merge_fn = self.hybrid_decode_attn_merge_fn.ok_or_else(|| {
            CudaError::Unsupported("hybrid_decode_attn_merge requires SM120".to_string())
        })?;
        let mut m_args: [*mut c_void; 15] = [
            &mut part_o as *mut CuDevicePtr as *mut c_void,
            &mut part_ml as *mut CuDevicePtr as *mut c_void,
            &mut p.acc_o as *mut CuDevicePtr as *mut c_void,
            &mut p.acc_ml as *mut CuDevicePtr as *mut c_void,
            &mut p.gate as *mut CuDevicePtr as *mut c_void,
            &mut p.out as *mut CuDevicePtr as *mut c_void,
            &mut p.num_queries as *mut u32 as *mut c_void,
            &mut p.num_q_heads as *mut u32 as *mut c_void,
            &mut p.head_dim as *mut u32 as *mut c_void,
            &mut p.gate_stride as *mut u32 as *mut c_void,
            &mut splits as *mut u32 as *mut c_void,
            &mut p.pass_flags as *mut u32 as *mut c_void,
            &mut gate_bf16 as *mut u32 as *mut c_void,
            &mut out_bf16 as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let merge_grid_y = if (p.pass_flags & HYBRID_ATTN_PASS_INIT) != 0 {
            (p.head_dim >> 5).max(1)
        } else {
            1
        };
        let m_cfg = PdlLaunchConfig::new(
            [p.num_queries * p.num_q_heads, merge_grid_y, 1],
            [256, 1, 1],
            0,
            p.enable_pdl,
        );
        unsafe { m_cfg.launch(&self.rt, merge_fn, stream, &mut m_args) }
    }

    pub fn hybrid_prompt_attn(
        &self,
        stream: CuStream,
        mut p: HybridPromptAttnParams,
    ) -> Result<(), CudaError> {
        if p.num_queries == 0 || p.num_q_heads == 0 || p.num_kv_heads == 0 {
            return Ok(());
        }
        if (p.head_dim != 128 && p.head_dim != 256) || !p.num_q_heads.is_multiple_of(p.num_kv_heads)
        {
            return Err(CudaError::InvalidArg(format!(
                "hybrid_prompt_attn invalid heads/dim q={} kv={} hd={}",
                p.num_q_heads, p.num_kv_heads, p.head_dim
            )));
        }
        let mut q_bf16 = match p.q_dtype {
            DType::Bf16 => 1u32,
            DType::F32 => 0u32,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "hybrid_prompt_attn unsupported q_dtype {other:?}"
                )));
            }
        };
        let mut gate_bf16 = if p.gate != 0 {
            match p.gate_dtype {
                DType::Bf16 => 1u32,
                DType::F32 => 0u32,
                other => {
                    return Err(CudaError::Unsupported(format!(
                        "hybrid_prompt_attn unsupported gate_dtype {other:?}"
                    )));
                }
            }
        } else {
            0u32
        };
        let mut out_bf16 = match p.out_dtype {
            DType::Bf16 => 1u32,
            DType::F32 => 0u32,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "hybrid_prompt_attn unsupported out_dtype {other:?}"
                )));
            }
        };
        let (func, rows_per_cta) = if p.head_dim == 128 {
            (self.hybrid_prompt_attn_128_fn, 64u32)
        } else {
            (self.hybrid_prompt_attn_256_fn, 32u32)
        };
        let func = func.ok_or_else(|| {
            CudaError::Unsupported("hybrid_prompt_attn requires SM120".to_string())
        })?;
        let mut kv_fmt = p.kv_format.code();
        let mut causal = u32::from(p.causal);
        let mut pdl = u32::from(p.enable_pdl);
        let g = p.num_q_heads / p.num_kv_heads;
        let grid_x = (p.num_queries * g).div_ceil(rows_per_cta);
        let mut args: [*mut c_void; 30] = [
            &mut p.q as *mut CuDevicePtr as *mut c_void,
            &mut p.k_cache as *mut CuDevicePtr as *mut c_void,
            &mut p.v_cache as *mut CuDevicePtr as *mut c_void,
            &mut p.positions as *mut CuDevicePtr as *mut c_void,
            &mut p.acc_o as *mut CuDevicePtr as *mut c_void,
            &mut p.acc_ml as *mut CuDevicePtr as *mut c_void,
            &mut p.gate as *mut CuDevicePtr as *mut c_void,
            &mut p.out as *mut CuDevicePtr as *mut c_void,
            &mut p.num_queries as *mut u32 as *mut c_void,
            &mut p.num_q_heads as *mut u32 as *mut c_void,
            &mut p.num_kv_heads as *mut u32 as *mut c_void,
            &mut p.head_dim as *mut u32 as *mut c_void,
            &mut p.q_stride as *mut u32 as *mut c_void,
            &mut p.gate_stride as *mut u32 as *mut c_void,
            &mut p.k_cell_stride as *mut u64 as *mut c_void,
            &mut p.v_cell_stride as *mut u64 as *mut c_void,
            &mut p.pos0 as *mut u32 as *mut c_void,
            &mut p.kv_base_pos as *mut u32 as *mut c_void,
            &mut p.ring_cells as *mut u32 as *mut c_void,
            &mut p.window as *mut u32 as *mut c_void,
            &mut p.key_lo as *mut u32 as *mut c_void,
            &mut p.key_hi as *mut u32 as *mut c_void,
            &mut p.scale as *mut f32 as *mut c_void,
            &mut kv_fmt as *mut u32 as *mut c_void,
            &mut p.pass_flags as *mut u32 as *mut c_void,
            &mut q_bf16 as *mut u32 as *mut c_void,
            &mut gate_bf16 as *mut u32 as *mut c_void,
            &mut out_bf16 as *mut u32 as *mut c_void,
            &mut causal as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([grid_x, p.num_kv_heads, 1], [128, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn hybrid_farkv_staged_decode_attn(
        &self,
        p: FarKvDoubleBufferDecodeParams,
        far_chunks: &[FarKvHostSpan],
    ) -> Result<(), CudaError> {
        let has_resident = p.resident_key_hi > p.resident_key_lo;
        let total_passes = far_chunks.len() + usize::from(has_resident);
        if total_passes == 0 {
            return Ok(());
        }
        if !far_chunks.is_empty() && (p.base.acc_o == 0 || p.base.acc_ml == 0) {
            return Err(CudaError::InvalidArg(
                "hybrid_farkv_staged_decode_attn requires non-null acc_o and acc_ml".to_string(),
            ));
        }

        let copy_done = [
            self.rt.create_blocking_event()?,
            self.rt.create_blocking_event()?,
        ];
        let stage_free = [
            self.rt.create_blocking_event()?,
            self.rt.create_blocking_event()?,
        ];

        let run_res = (|| -> Result<(), CudaError> {
            let compute = self.rt.compute_stream;
            let copy = self.rt.copy_stream;
            for &ev in &stage_free {
                self.rt.record_event(ev, compute)?;
            }
            if !far_chunks.is_empty() {
                let c0 = &far_chunks[0];
                let bytes0 = (c0.num_cells as usize) * c0.cell_bytes;
                if bytes0 > p.stage_cap_bytes {
                    return Err(CudaError::InvalidArg(format!(
                        "FarKv chunk bytes {} > stage_cap_bytes {}",
                        bytes0, p.stage_cap_bytes
                    )));
                }
                self.rt.stream_wait_event(copy, stage_free[0])?;
                self.rt.copy_htod_async_raw(
                    p.stage_k[0],
                    c0.k_host as *const c_void,
                    bytes0,
                    copy,
                )?;
                self.rt.copy_htod_async_raw(
                    p.stage_v[0],
                    c0.v_host as *const c_void,
                    bytes0,
                    copy,
                )?;
                self.rt.record_event(copy_done[0], copy)?;
            }

            for (idx, chunk) in far_chunks.iter().enumerate() {
                let buf = idx & 1;
                if idx + 1 < far_chunks.len() {
                    let nxt = &far_chunks[idx + 1];
                    let nxt_buf = buf ^ 1;
                    let nbytes = (nxt.num_cells as usize) * nxt.cell_bytes;
                    if nbytes > p.stage_cap_bytes {
                        return Err(CudaError::InvalidArg(format!(
                            "FarKv chunk bytes {} > stage_cap_bytes {}",
                            nbytes, p.stage_cap_bytes
                        )));
                    }
                    self.rt.stream_wait_event(copy, stage_free[nxt_buf])?;
                    self.rt.copy_htod_async_raw(
                        p.stage_k[nxt_buf],
                        nxt.k_host as *const c_void,
                        nbytes,
                        copy,
                    )?;
                    self.rt.copy_htod_async_raw(
                        p.stage_v[nxt_buf],
                        nxt.v_host as *const c_void,
                        nbytes,
                        copy,
                    )?;
                    self.rt.record_event(copy_done[nxt_buf], copy)?;
                }

                self.rt.stream_wait_event(compute, copy_done[buf])?;
                let mut flags = 0u32;
                if idx == 0 {
                    flags |= HYBRID_ATTN_PASS_INIT;
                }
                if idx + 1 == total_passes {
                    flags |= HYBRID_ATTN_PASS_FINALIZE;
                }
                let mut sub = p.base;
                sub.k_cache = p.stage_k[buf];
                sub.v_cache = p.stage_v[buf];
                sub.k_cell_stride = chunk.cell_bytes as u64;
                sub.v_cell_stride = chunk.cell_bytes as u64;
                sub.kv_base_pos = chunk.kv_base_pos;
                sub.ring_cells = 0;
                sub.key_lo = chunk.kv_base_pos;
                sub.key_hi = chunk.kv_base_pos + chunk.num_cells;
                sub.pass_flags = flags;
                self.hybrid_decode_attn(compute, sub)?;
                self.rt.record_event(stage_free[buf], compute)?;
            }

            if has_resident {
                let mut flags = HYBRID_ATTN_PASS_FINALIZE;
                if far_chunks.is_empty() {
                    flags |= HYBRID_ATTN_PASS_INIT;
                }
                let mut sub = p.base;
                sub.k_cache = p.resident_k;
                sub.v_cache = p.resident_v;
                sub.kv_base_pos = p.resident_base_pos;
                sub.ring_cells = 0;
                sub.key_lo = p.resident_key_lo;
                sub.key_hi = p.resident_key_hi;
                sub.pass_flags = flags;
                self.hybrid_decode_attn(compute, sub)?;
            }
            Ok(())
        })();

        for b in 0..2 {
            let _ = self.rt.destroy_event(copy_done[b]);
            let _ = self.rt.destroy_event(stage_free[b]);
        }
        run_res
    }

    pub fn dflash2_dyn_conv2(
        &self,
        stream: CuStream,
        mut p: DFlash2DynConv2Params,
    ) -> Result<(), CudaError> {
        if p.total_rows == 0 || p.hidden_size == 0 {
            return Ok(());
        }
        if p.conv_group == 0 || !p.hidden_size.is_multiple_of(p.conv_group) {
            return Err(CudaError::InvalidArg(format!(
                "dflash2_dyn_conv2 invalid hidden_size={} conv_group={}",
                p.hidden_size, p.conv_group
            )));
        }
        let mut x_bf16 = match p.x_dtype {
            DType::Bf16 => 1u32,
            DType::F32 => 0u32,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "dflash2_dyn_conv2 unsupported x_dtype {other:?}"
                )));
            }
        };
        let mut dyn_bf16 = match p.dyn_dtype {
            DType::Bf16 => 1u32,
            DType::F32 => 0u32,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "dflash2_dyn_conv2 unsupported dyn_dtype {other:?}"
                )));
            }
        };
        let mut res_bf16 = if p.add_residual {
            match p.residual_dtype {
                DType::Bf16 => 1u32,
                DType::F32 => 0u32,
                other => {
                    return Err(CudaError::Unsupported(format!(
                        "dflash2_dyn_conv2 unsupported residual_dtype {other:?}"
                    )));
                }
            }
        } else {
            0u32
        };
        let mut out_bf16 = match p.out_dtype {
            DType::Bf16 => 1u32,
            DType::F32 => 0u32,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "dflash2_dyn_conv2 unsupported out_dtype {other:?}"
                )));
            }
        };
        let func = self.dflash2_dyn_conv2_fn.ok_or_else(|| {
            CudaError::Unsupported("dflash2_dyn_conv2 requires SM120".to_string())
        })?;
        let mut add_res = u32::from(p.add_residual);
        let mut pdl = u32::from(p.enable_pdl);
        let grid_x = p.hidden_size.div_ceil(256);
        let mut args: [*mut c_void; 22] = [
            &mut p.x as *mut CuDevicePtr as *mut c_void,
            &mut p.prev_x as *mut CuDevicePtr as *mut c_void,
            &mut p.base as *mut CuDevicePtr as *mut c_void,
            &mut p.dyn_w as *mut CuDevicePtr as *mut c_void,
            &mut p.residual as *mut CuDevicePtr as *mut c_void,
            &mut p.out as *mut CuDevicePtr as *mut c_void,
            &mut p.total_rows as *mut u32 as *mut c_void,
            &mut p.block_len as *mut u32 as *mut c_void,
            &mut p.hidden_size as *mut u32 as *mut c_void,
            &mut p.conv_group as *mut u32 as *mut c_void,
            &mut p.ld_x as *mut u32 as *mut c_void,
            &mut p.ld_dyn as *mut u32 as *mut c_void,
            &mut p.ld_res as *mut u32 as *mut c_void,
            &mut p.ld_out as *mut u32 as *mut c_void,
            &mut p.base_offset as *mut u32 as *mut c_void,
            &mut p.dyn_col_offset as *mut u32 as *mut c_void,
            &mut add_res as *mut u32 as *mut c_void,
            &mut x_bf16 as *mut u32 as *mut c_void,
            &mut dyn_bf16 as *mut u32 as *mut c_void,
            &mut res_bf16 as *mut u32 as *mut c_void,
            &mut out_bf16 as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([grid_x, p.total_rows, 1], [256, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn dflash2_dyn_conv2_add_bf16(
        &self,
        stream: CuStream,
        mut p: DFlash2DynConv2Params,
    ) -> Result<(), CudaError> {
        p.add_residual = true;
        p.residual_dtype = DType::Bf16;
        p.out_dtype = DType::Bf16;
        self.dflash2_dyn_conv2(stream, p)
    }

    pub fn dflash2_window_gather(
        &self,
        stream: CuStream,
        mut p: DFlash2WindowGatherParams,
    ) -> Result<(), CudaError> {
        if p.num_rows == 0 || p.hidden_size == 0 {
            return Ok(());
        }
        let mut src_bf16 = match p.src_dtype {
            DType::Bf16 => 1u32,
            DType::F32 => 0u32,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "dflash2_window_gather unsupported src_dtype {other:?}"
                )));
            }
        };
        let mut dst_bf16 = match p.dst_dtype {
            DType::Bf16 => 1u32,
            DType::F32 => 0u32,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "dflash2_window_gather unsupported dst_dtype {other:?}"
                )));
            }
        };
        let func = self.dflash2_window_gather_fn.ok_or_else(|| {
            CudaError::Unsupported("dflash2_window_gather requires SM120".to_string())
        })?;
        let mut apply_norm = u32::from(p.apply_norm);
        let mut accum_mode = u32::from(p.accumulate);
        let mut pdl = u32::from(p.enable_pdl);
        let mut args: [*mut c_void; 16] = [
            &mut p.src as *mut CuDevicePtr as *mut c_void,
            &mut p.row_indices as *mut CuDevicePtr as *mut c_void,
            &mut p.norm_weight as *mut CuDevicePtr as *mut c_void,
            &mut p.dst as *mut CuDevicePtr as *mut c_void,
            &mut p.num_rows as *mut u32 as *mut c_void,
            &mut p.hidden_size as *mut u32 as *mut c_void,
            &mut p.src_row_offset as *mut u32 as *mut c_void,
            &mut p.src_stride as *mut u32 as *mut c_void,
            &mut p.dst_col_offset as *mut u32 as *mut c_void,
            &mut p.dst_stride as *mut u32 as *mut c_void,
            &mut p.eps as *mut f32 as *mut c_void,
            &mut apply_norm as *mut u32 as *mut c_void,
            &mut accum_mode as *mut u32 as *mut c_void,
            &mut src_bf16 as *mut u32 as *mut c_void,
            &mut dst_bf16 as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([p.num_rows, 1, 1], [256, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn dflash2_prepare_block_inputs(
        &self,
        stream: CuStream,
        mut p: DFlash2PrepareBlockInputsParams,
    ) -> Result<(), CudaError> {
        if p.num_segments == 0 || p.block_len == 0 || p.hidden_size == 0 {
            return Ok(());
        }
        let mut mask_bf16 = match p.mask_dtype {
            DType::Bf16 => 1u32,
            DType::F32 => 0u32,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "dflash2_prepare_block_inputs unsupported mask_dtype {other:?}"
                )));
            }
        };
        let mut out_bf16 = match p.out_dtype {
            DType::Bf16 => 1u32,
            DType::F32 => 0u32,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "dflash2_prepare_block_inputs unsupported out_dtype {other:?}"
                )));
            }
        };
        let func = self.dflash2_prepare_block_inputs_fn.ok_or_else(|| {
            CudaError::Unsupported("dflash2_prepare_block_inputs requires SM120".to_string())
        })?;
        let mut emb_fmt = p.embed_format.code();
        let mut pdl = u32::from(p.enable_pdl);
        let total_rows = p.num_segments * p.block_len;
        let mut args: [*mut c_void; 20] = [
            &mut p.embed_table as *mut CuDevicePtr as *mut c_void,
            &mut p.embed_scale_ptr as *mut CuDevicePtr as *mut c_void,
            &mut p.embed_scale as *mut f32 as *mut c_void,
            &mut p.mask_embed as *mut CuDevicePtr as *mut c_void,
            &mut p.anchor_tokens_dev as *mut CuDevicePtr as *mut c_void,
            &mut p.pos0_dev as *mut CuDevicePtr as *mut c_void,
            &mut p.anchor_norm_weight as *mut CuDevicePtr as *mut c_void,
            &mut p.out_x as *mut CuDevicePtr as *mut c_void,
            &mut p.out_positions as *mut CuDevicePtr as *mut c_void,
            &mut p.num_segments as *mut u32 as *mut c_void,
            &mut p.block_len as *mut u32 as *mut c_void,
            &mut p.hidden_size as *mut u32 as *mut c_void,
            &mut p.vocab_size as *mut u32 as *mut c_void,
            &mut p.default_anchor_token as *mut u32 as *mut c_void,
            &mut p.default_pos0 as *mut u32 as *mut c_void,
            &mut p.eps as *mut f32 as *mut c_void,
            &mut emb_fmt as *mut u32 as *mut c_void,
            &mut mask_bf16 as *mut u32 as *mut c_void,
            &mut out_bf16 as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([total_rows, 1, 1], [256, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn dflash2_gather_draft_rows(
        &self,
        stream: CuStream,
        mut p: DFlash2GatherDraftRowsParams,
    ) -> Result<(), CudaError> {
        if p.num_segments == 0 || p.block_len <= p.skip_anchor || p.hidden_size == 0 {
            return Ok(());
        }
        let mut in_bf16 = match p.in_dtype {
            DType::Bf16 => 1u32,
            DType::F32 => 0u32,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "dflash2_gather_draft_rows unsupported in_dtype {other:?}"
                )));
            }
        };
        let mut out_bf16 = match p.out_dtype {
            DType::Bf16 => 1u32,
            DType::F32 => 0u32,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "dflash2_gather_draft_rows unsupported out_dtype {other:?}"
                )));
            }
        };
        let func = self.dflash2_gather_draft_rows_fn.ok_or_else(|| {
            CudaError::Unsupported("dflash2_gather_draft_rows requires SM120".to_string())
        })?;
        let mut pdl = u32::from(p.enable_pdl);
        let out_rows = p.num_segments * (p.block_len - p.skip_anchor);
        let mut args: [*mut c_void; 11] = [
            &mut p.block_hidden as *mut CuDevicePtr as *mut c_void,
            &mut p.norm_weight as *mut CuDevicePtr as *mut c_void,
            &mut p.out_draft as *mut CuDevicePtr as *mut c_void,
            &mut p.num_segments as *mut u32 as *mut c_void,
            &mut p.block_len as *mut u32 as *mut c_void,
            &mut p.skip_anchor as *mut u32 as *mut c_void,
            &mut p.hidden_size as *mut u32 as *mut c_void,
            &mut p.eps as *mut f32 as *mut c_void,
            &mut in_bf16 as *mut u32 as *mut c_void,
            &mut out_bf16 as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([out_rows, 1, 1], [256, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn dflash2_qk_prep(
        &self,
        stream: CuStream,
        mut p: DFlash2QkPrepParams,
    ) -> Result<(), CudaError> {
        if p.num_segments == 0 || p.block_len == 0 || (p.num_q_heads + p.num_kv_heads) == 0 {
            return Ok(());
        }
        if (p.head_dim != 128 && p.head_dim != 256)
            || !p.rotary_dim.is_multiple_of(2)
            || p.rotary_dim > p.head_dim
        {
            return Err(CudaError::InvalidArg(format!(
                "dflash2_qk_prep invalid head_dim={} rotary_dim={}",
                p.head_dim, p.rotary_dim
            )));
        }
        let mut q_in_bf16 = match p.q_in_dtype {
            DType::Bf16 => 1u32,
            DType::F32 => 0u32,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "dflash2_qk_prep unsupported q_in_dtype {other:?}"
                )));
            }
        };
        let mut kv_in_bf16 = match p.kv_in_dtype {
            DType::Bf16 => 1u32,
            DType::F32 => 0u32,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "dflash2_qk_prep unsupported kv_in_dtype {other:?}"
                )));
            }
        };
        let mut kv_add_bf16 = if p.k_add != 0 || p.v_add != 0 {
            match p.kv_add_dtype {
                DType::Bf16 => 1u32,
                DType::F32 => 0u32,
                other => {
                    return Err(CudaError::Unsupported(format!(
                        "dflash2_qk_prep unsupported kv_add_dtype {other:?}"
                    )));
                }
            }
        } else {
            0u32
        };
        let mut q_out_bf16 = match p.q_out_dtype {
            DType::Bf16 => 1u32,
            DType::F32 => 0u32,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "dflash2_qk_prep unsupported q_out_dtype {other:?}"
                )));
            }
        };
        let func = self
            .dflash2_qk_prep_fn
            .ok_or_else(|| CudaError::Unsupported("dflash2_qk_prep requires SM120".to_string()))?;
        let mut mscale = if p.mscale == 0.0 { 1.0 } else { p.mscale };
        let mut pdl = u32::from(p.enable_pdl);
        let total_rows = p.num_segments * p.block_len;
        let total_heads = p.num_q_heads + p.num_kv_heads;
        let mut args: [*mut c_void; 33] = [
            &mut p.q_in as *mut CuDevicePtr as *mut c_void,
            &mut p.k_in as *mut CuDevicePtr as *mut c_void,
            &mut p.v_in as *mut CuDevicePtr as *mut c_void,
            &mut p.k_add as *mut CuDevicePtr as *mut c_void,
            &mut p.v_add as *mut CuDevicePtr as *mut c_void,
            &mut p.q_norm as *mut CuDevicePtr as *mut c_void,
            &mut p.k_norm as *mut CuDevicePtr as *mut c_void,
            &mut p.inv_freq as *mut CuDevicePtr as *mut c_void,
            &mut p.pos0_dev as *mut CuDevicePtr as *mut c_void,
            &mut p.positions as *mut CuDevicePtr as *mut c_void,
            &mut p.q_out as *mut CuDevicePtr as *mut c_void,
            &mut p.k_cache as *mut CuDevicePtr as *mut c_void,
            &mut p.v_cache as *mut CuDevicePtr as *mut c_void,
            &mut p.num_segments as *mut u32 as *mut c_void,
            &mut p.block_len as *mut u32 as *mut c_void,
            &mut p.num_q_heads as *mut u32 as *mut c_void,
            &mut p.num_kv_heads as *mut u32 as *mut c_void,
            &mut p.head_dim as *mut u32 as *mut c_void,
            &mut p.rotary_dim as *mut u32 as *mut c_void,
            &mut p.q_in_stride as *mut u32 as *mut c_void,
            &mut p.k_in_stride as *mut u32 as *mut c_void,
            &mut p.v_in_stride as *mut u32 as *mut c_void,
            &mut p.ring_cap as *mut u32 as *mut c_void,
            &mut p.seg_kv_cell_stride as *mut u64 as *mut c_void,
            &mut p.default_pos0 as *mut u32 as *mut c_void,
            &mut p.eps as *mut f32 as *mut c_void,
            &mut p.rope_theta as *mut f32 as *mut c_void,
            &mut mscale as *mut f32 as *mut c_void,
            &mut q_in_bf16 as *mut u32 as *mut c_void,
            &mut kv_in_bf16 as *mut u32 as *mut c_void,
            &mut kv_add_bf16 as *mut u32 as *mut c_void,
            &mut q_out_bf16 as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new(
            [total_rows, total_heads, 1],
            [p.head_dim, 1, 1],
            0,
            p.enable_pdl,
        );
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn dflash2_block_attn(
        &self,
        stream: CuStream,
        mut p: DFlash2BlockAttnParams,
    ) -> Result<(), CudaError> {
        if p.num_segments == 0 || p.block_len == 0 || p.num_q_heads == 0 || p.num_kv_heads == 0 {
            return Ok(());
        }
        if (p.head_dim != 128 && p.head_dim != 256)
            || !p.num_q_heads.is_multiple_of(p.num_kv_heads)
            || p.block_len > 32
        {
            return Err(CudaError::InvalidArg(format!(
                "dflash2_block_attn invalid block_len={} q={} kv={} hd={}",
                p.block_len, p.num_q_heads, p.num_kv_heads, p.head_dim
            )));
        }
        let mut q_bf16 = match p.q_dtype {
            DType::Bf16 => 1u32,
            DType::F32 => 0u32,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "dflash2_block_attn unsupported q_dtype {other:?}"
                )));
            }
        };
        let mut gate_bf16 = if p.gate != 0 {
            match p.gate_dtype {
                DType::Bf16 => 1u32,
                DType::F32 => 0u32,
                other => {
                    return Err(CudaError::Unsupported(format!(
                        "dflash2_block_attn unsupported gate_dtype {other:?}"
                    )));
                }
            }
        } else {
            0u32
        };
        let mut out_bf16 = match p.out_dtype {
            DType::Bf16 => 1u32,
            DType::F32 => 0u32,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "dflash2_block_attn unsupported out_dtype {other:?}"
                )));
            }
        };

        let (func, rows_per_cta) = if p.head_dim == 128 {
            (self.dflash2_block_attn_128_fn, 64u32)
        } else {
            (self.dflash2_block_attn_256_fn, 32u32)
        };
        let func = func.ok_or_else(|| {
            CudaError::Unsupported("dflash2_block_attn requires SM120".to_string())
        })?;

        let mut mask_mode = p.mask_mode.code();
        let mut mask_per_seg = u32::from(p.mask_per_segment);
        let mut shared_win = u32::from(p.shared_block_window);
        let mut pdl = u32::from(p.enable_pdl);
        let g = p.num_q_heads / p.num_kv_heads;
        let grid_x = (p.block_len * g).div_ceil(rows_per_cta);
        let mut args: [*mut c_void; 27] = [
            &mut p.q as *mut CuDevicePtr as *mut c_void,
            &mut p.k_cache as *mut CuDevicePtr as *mut c_void,
            &mut p.v_cache as *mut CuDevicePtr as *mut c_void,
            &mut p.pos0_dev as *mut CuDevicePtr as *mut c_void,
            &mut p.min_pos_dev as *mut CuDevicePtr as *mut c_void,
            &mut p.intra_mask_dev as *mut CuDevicePtr as *mut c_void,
            &mut p.gate as *mut CuDevicePtr as *mut c_void,
            &mut p.out as *mut CuDevicePtr as *mut c_void,
            &mut p.num_segments as *mut u32 as *mut c_void,
            &mut p.block_len as *mut u32 as *mut c_void,
            &mut p.num_q_heads as *mut u32 as *mut c_void,
            &mut p.num_kv_heads as *mut u32 as *mut c_void,
            &mut p.q_stride as *mut u32 as *mut c_void,
            &mut p.gate_stride as *mut u32 as *mut c_void,
            &mut p.ring_cap as *mut u32 as *mut c_void,
            &mut p.seg_kv_cell_stride as *mut u64 as *mut c_void,
            &mut p.window as *mut u32 as *mut c_void,
            &mut p.default_pos0 as *mut u32 as *mut c_void,
            &mut p.default_min_pos as *mut u32 as *mut c_void,
            &mut p.scale as *mut f32 as *mut c_void,
            &mut mask_mode as *mut u32 as *mut c_void,
            &mut mask_per_seg as *mut u32 as *mut c_void,
            &mut shared_win as *mut u32 as *mut c_void,
            &mut q_bf16 as *mut u32 as *mut c_void,
            &mut gate_bf16 as *mut u32 as *mut c_void,
            &mut out_bf16 as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new(
            [grid_x, p.num_kv_heads, p.num_segments],
            [128, 1, 1],
            0,
            p.enable_pdl,
        );
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn qwen4_kernel_resource_stats(&self) -> Vec<(&'static str, i32, i32, i32)> {
        let funcs: &[(&'static str, Option<CuFunction>)] = &[
            ("qwen4_moe_router_top8", self.qwen4_moe_router_top8_fn),
            (
                "qwen4_moe_router_softmax_top8",
                self.qwen4_moe_router_softmax_top8_fn,
            ),
            ("qwen4_moe_group_decode", self.qwen4_moe_group_decode_fn),
            ("qwen4_stq_moe_prep_gu", self.qwen4_stq_moe_prep_gu_fn),
            ("qwen4_stq_moe_gu_t8", self.qwen4_stq_moe_gu_t8_fn),
            (
                "qwen4_stq_moe_swiglu_prep_down",
                self.qwen4_stq_moe_swiglu_prep_down_fn,
            ),
            ("qwen4_stq_moe_down_t8", self.qwen4_stq_moe_down_t8_fn),
            ("qwen4_stq_moe_down_out", self.qwen4_stq_moe_down_out_fn),
            (
                "qwen4_moe_combine_abl_grwrite",
                self.qwen4_moe_combine_abl_grwrite_fn,
            ),
            (
                "qwen4_moe_build_prefill_plan",
                self.qwen4_moe_build_prefill_plan_fn,
            ),
            (
                "qwen4_stq_prefill_prep_gu",
                self.qwen4_stq_prefill_prep_gu_fn,
            ),
            (
                "qwen4_stq_prefill_swiglu_prep_down",
                self.qwen4_stq_prefill_swiglu_prep_down_fn,
            ),
            (
                "qwen4_stq_prefill_grouped_gemm_bm256",
                self.qwen4_stq_prefill_grouped_gemm_bm256_fn,
            ),
            (
                "qwen4_stq_prefill_grouped_gemm_bm128",
                self.qwen4_stq_prefill_grouped_gemm_bm128_fn,
            ),
            (
                "qwen4_stq_prefill_grouped_gemm_bm64",
                self.qwen4_stq_prefill_grouped_gemm_bm64_fn,
            ),
            (
                "qwen4_quantize_act_i8_k128",
                self.qwen4_quantize_act_i8_k128_fn,
            ),
            (
                "qwen4_swiglu_quantize_i8_k128",
                self.qwen4_swiglu_quantize_i8_k128_fn,
            ),
            (
                "qwen4_i8_decode_gemv_m1_r1",
                self.qwen4_i8_decode_gemv_m1_r1_fn,
            ),
            (
                "qwen4_i8_decode_gemv_m1_r4",
                self.qwen4_i8_decode_gemv_m1_r4_fn,
            ),
            (
                "qwen4_i8_decode_gemv_m8_r4",
                self.qwen4_i8_decode_gemv_m8_r4_fn,
            ),
            (
                "qwen4_i8_decode_gemv_multi",
                self.qwen4_i8_decode_gemv_multi_fn,
            ),
            (
                "qwen4_i8_decode_mma_m16_bn32",
                self.qwen4_i8_decode_mma_m16_bn32_fn,
            ),
            (
                "qwen4_i8_prefill_tma_gemm",
                self.qwen4_i8_prefill_tma_gemm_fn,
            ),
            ("qwen4_i8_fallback_gemm", self.qwen4_i8_fallback_gemm_fn),
            ("qwen4_embed_q8_0", self.qwen4_embed_q8_0_fn),
            ("qwen4_q8_0_gemv", self.qwen4_q8_0_gemv_fn),
            ("qwen4_bf16_gemv", self.qwen4_bf16_gemv_fn),
            ("qwen4_bf16_gemm_prefill", self.qwen4_bf16_gemm_prefill_fn),
            ("qwen4_hc_rms_norm", self.qwen4_hc_rms_norm_fn),
            (
                "qwen4_hc_down_inject_decode",
                self.qwen4_hc_down_inject_decode_fn,
            ),
            (
                "qwen4_hc_down_inject_splitk_part",
                self.qwen4_hc_down_inject_splitk_part_fn,
            ),
            (
                "qwen4_hc_down_inject_splitk_reduce",
                self.qwen4_hc_down_inject_splitk_reduce_fn,
            ),
            ("qwen4_hc_up_mix_decode", self.qwen4_hc_up_mix_decode_fn),
            (
                "qwen4_hc_fp8_gemm_prefill",
                self.qwen4_hc_fp8_gemm_prefill_fn,
            ),
            (
                "qwen4_hc_fp8_down_gemm_bn16",
                self.qwen4_hc_fp8_down_gemm_bn16_fn,
            ),
            (
                "qwen4_hc_fp8_down_splitk_part",
                self.qwen4_hc_fp8_down_splitk_part_fn,
            ),
            (
                "qwen4_hc_fp8_down_splitk_reduce",
                self.qwen4_hc_fp8_down_splitk_reduce_fn,
            ),
            (
                "qwen4_hc_fp8_up_fused_prefill",
                self.qwen4_hc_fp8_up_fused_prefill_fn,
            ),
            (
                "qwen4_hc_inject_scale_prefill",
                self.qwen4_hc_inject_scale_prefill_fn,
            ),
            ("qwen4_hc_write_abl", self.qwen4_hc_write_abl_fn),
            (
                "qwen4_ple_ngram_gather_iq4nl",
                self.qwen4_ple_ngram_gather_iq4nl_fn,
            ),
            ("qwen4_ple_gate_conv_add", self.qwen4_ple_gate_conv_add_fn),
            ("qwen4_gdn_conv_l2_prep", self.qwen4_gdn_conv_l2_prep_fn),
            (
                "qwen4_gdn_conv_l2_parallel",
                self.qwen4_gdn_conv_l2_parallel_fn,
            ),
            ("qwen4_gdn_conv_save_hist", self.qwen4_gdn_conv_save_hist_fn),
            ("qwen4_gdn_alpha_beta", self.qwen4_gdn_alpha_beta_fn),
            (
                "qwen4_gdn_alpha_beta_prefill",
                self.qwen4_gdn_alpha_beta_prefill_fn,
            ),
            ("qwen4_gdn_scan_prefill", self.qwen4_gdn_scan_prefill_fn),
            ("qwen4_gdn_scan_col8", self.qwen4_gdn_scan_col8_fn),
            ("qwen4_gdn_rms_gate", self.qwen4_gdn_rms_gate_fn),
            ("qwen4_qsa_prep_kv_append", self.qwen4_qsa_prep_kv_append_fn),
            (
                "qwen4_qsa_indexer_prep_and_pool4",
                self.qwen4_qsa_indexer_prep_and_pool4_fn,
            ),
            (
                "qwen4_qsa_indexer_block_scores",
                self.qwen4_qsa_indexer_block_scores_fn,
            ),
            (
                "qwen4_qsa_indexer_block_scores_q16",
                self.qwen4_qsa_indexer_block_scores_q16_fn,
            ),
            (
                "qwen4_qsa_select_top_blocks",
                self.qwen4_qsa_select_top_blocks_fn,
            ),
            (
                "qwen4_qsa_indexed_int8_attn_256",
                self.qwen4_qsa_indexed_int8_attn_256_fn,
            ),
            ("qwen4_logprob_topk16", self.qwen4_logprob_topk16_fn),
            (
                "qwen4_logprob_topk16_part",
                self.qwen4_logprob_topk16_part_fn,
            ),
            (
                "qwen4_logprob_topk16_reduce",
                self.qwen4_logprob_topk16_reduce_fn,
            ),
            (
                "qwen4_dflash2_candidate_path",
                self.qwen4_dflash2_candidate_path_fn,
            ),
        ];
        let mut out = Vec::with_capacity(funcs.len());
        for &(name, opt_fn) in funcs {
            if let Some(f) = opt_fn {
                let mut regs = 0i32;
                let mut smem = 0i32;
                let mut local = 0i32;
                unsafe {
                    let _ = (self.rt.api.cu_func_get_attribute)(
                        &mut regs,
                        CU_FUNC_ATTRIBUTE_NUM_REGS,
                        f,
                    );
                    let _ = (self.rt.api.cu_func_get_attribute)(
                        &mut smem,
                        crate::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
                        f,
                    );
                    let _ = (self.rt.api.cu_func_get_attribute)(
                        &mut local,
                        CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,
                        f,
                    );
                }
                out.push((name, regs, smem, local));
            }
        }
        out
    }

    pub fn qwen4_moe_router_top8(
        &self,
        stream: CuStream,
        mut p: Qwen4MoeRouterTop8Params,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 {
            return Ok(());
        }
        let mut x_bf16 = match p.x_dtype {
            DType::Bf16 => 1u32,
            DType::F32 => 0u32,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "qwen4_moe_router_top8 unsupported x_dtype {other:?}"
                )));
            }
        };
        if p.hidden_size > 4096 || !p.hidden_size.is_multiple_of(8) || p.num_experts > 256 {
            return Err(CudaError::InvalidArg(format!(
                "qwen4_moe_router_top8 invalid hidden={} experts={}",
                p.hidden_size, p.num_experts
            )));
        }
        let mut renorm = u32::from(p.renorm);
        let mut pdl = u32::from(p.enable_pdl);
        let logits_need = (p.num_tokens as usize) * (p.num_experts as usize) * 4;
        if p.scratch != 0 && p.scratch_bytes >= logits_need {
            self.qwen4_bf16_gemv(
                stream,
                Qwen4Bf16GemvParams {
                    x: p.x,
                    x_dtype: p.x_dtype,
                    w_bf16: p.router_w,
                    y: p.scratch,
                    y_dtype: DType::F32,
                    m: p.num_tokens,
                    n: p.num_experts,
                    k: p.hidden_size,
                    enable_pdl: p.enable_pdl,
                },
            )?;
            let sm_fn = self.qwen4_moe_router_softmax_top8_fn.ok_or_else(|| {
                CudaError::Unsupported("qwen4_moe_router_softmax_top8 requires SM120".to_string())
            })?;
            let mut args: [*mut c_void; 13] = [
                &mut p.x as *mut CuDevicePtr as *mut c_void,
                &mut x_bf16 as *mut u32 as *mut c_void,
                &mut p.scratch as *mut CuDevicePtr as *mut c_void,
                &mut p.shexp_gate_w as *mut CuDevicePtr as *mut c_void,
                &mut p.out_ids as *mut CuDevicePtr as *mut c_void,
                &mut p.out_weights as *mut CuDevicePtr as *mut c_void,
                &mut p.out_shexp_scale as *mut CuDevicePtr as *mut c_void,
                &mut p.num_tokens as *mut u32 as *mut c_void,
                &mut p.hidden_size as *mut u32 as *mut c_void,
                &mut p.num_experts as *mut u32 as *mut c_void,
                &mut p.top_k as *mut u32 as *mut c_void,
                &mut renorm as *mut u32 as *mut c_void,
                &mut pdl as *mut u32 as *mut c_void,
            ];
            let cfg = PdlLaunchConfig::new([p.num_tokens, 1, 1], [256, 1, 1], 0, p.enable_pdl);
            return unsafe { cfg.launch(&self.rt, sm_fn, stream, &mut args) };
        }
        let func = self.qwen4_moe_router_top8_fn.ok_or_else(|| {
            CudaError::Unsupported("qwen4_moe_router_top8 requires SM120".to_string())
        })?;
        let mut args: [*mut c_void; 13] = [
            &mut p.x as *mut CuDevicePtr as *mut c_void,
            &mut x_bf16 as *mut u32 as *mut c_void,
            &mut p.router_w as *mut CuDevicePtr as *mut c_void,
            &mut p.shexp_gate_w as *mut CuDevicePtr as *mut c_void,
            &mut p.out_ids as *mut CuDevicePtr as *mut c_void,
            &mut p.out_weights as *mut CuDevicePtr as *mut c_void,
            &mut p.out_shexp_scale as *mut CuDevicePtr as *mut c_void,
            &mut p.num_tokens as *mut u32 as *mut c_void,
            &mut p.hidden_size as *mut u32 as *mut c_void,
            &mut p.num_experts as *mut u32 as *mut c_void,
            &mut p.top_k as *mut u32 as *mut c_void,
            &mut renorm as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([p.num_tokens, 1, 1], [256, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn qwen4_stq_moe_decode(
        &self,
        stream: CuStream,
        mut p: Qwen4StqMoeDecodeParams,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 || p.top_k == 0 {
            return Ok(());
        }
        if !p.hidden_size.is_multiple_of(128) || !p.ff_size.is_multiple_of(128) {
            return Err(CudaError::InvalidArg(format!(
                "qwen4_stq_moe_decode invalid hidden={} ff={}",
                p.hidden_size, p.ff_size
            )));
        }
        let mut x_bf16 = match p.x_dtype {
            DType::Bf16 => 1u32,
            DType::F32 => 0u32,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "qwen4_stq_moe_decode unsupported x_dtype {other:?}"
                )));
            }
        };
        let need =
            qwen4_stq_moe_decode_scratch_bytes(p.num_tokens, p.top_k, p.hidden_size, p.ff_size);
        if p.scratch == 0 || p.scratch_bytes < need {
            return Err(CudaError::InvalidArg(format!(
                "qwen4_stq_moe_decode scratch {} < required {}",
                p.scratch_bytes, need
            )));
        }
        let grp_fn = self.qwen4_moe_group_decode_fn.ok_or_else(|| {
            CudaError::Unsupported("qwen4_moe_group_decode requires SM120".to_string())
        })?;
        let prep_gu_fn = self.qwen4_stq_moe_prep_gu_fn.ok_or_else(|| {
            CudaError::Unsupported("qwen4_stq_moe_prep_gu requires SM120".to_string())
        })?;
        let gu_fn = self.qwen4_stq_moe_gu_t8_fn.ok_or_else(|| {
            CudaError::Unsupported("qwen4_stq_moe_gu_t8 requires SM120".to_string())
        })?;
        let swiglu_fn = self.qwen4_stq_moe_swiglu_prep_down_fn.ok_or_else(|| {
            CudaError::Unsupported("qwen4_stq_moe_swiglu_prep_down requires SM120".to_string())
        })?;
        let dn_fn = self.qwen4_stq_moe_down_t8_fn.ok_or_else(|| {
            CudaError::Unsupported("qwen4_stq_moe_down_t8 requires SM120".to_string())
        })?;
        let out_fn = self.qwen4_stq_moe_down_out_fn.ok_or_else(|| {
            CudaError::Unsupported("qwen4_stq_moe_down_out requires SM120".to_string())
        })?;

        let align256 = |v: usize| -> usize { (v + 255) & !255 };
        let mut total_tasks = p.num_tokens * p.top_k;
        let mut max_slices = total_tasks;
        let ms = max_slices as usize;
        let h = p.hidden_size as usize;
        let ff = p.ff_size as usize;
        let nb_h = h / 128;
        let nb_ff = ff / 128;

        let mut cur = p.scratch;
        let mut slice_eids = cur;
        cur += align256(ms * 4) as u64;
        let mut slice_counts = cur;
        cur += align256(ms * 4) as u64;
        let mut slice_tids = cur;
        cur += align256(ms * 8 * 4) as u64;
        let mut num_slices_dev = cur;
        cur += align256(4) as u64;
        let mut hi_gu = cur;
        cur += align256(ms * 2 * h * 8 * 2) as u64;
        let mut inv_gu = cur;
        cur += align256(ms * 2 * nb_h * 8 * 4) as u64;
        let mut u_gu = cur;
        cur += align256(ms * 2 * 8 * ff * 4) as u64;
        let mut hi_dn = cur;
        cur += align256(ms * ff * 8 * 2) as u64;
        let mut inv_dn = cur;
        cur += align256(ms * nb_ff * 8 * 4) as u64;
        let mut u_dn = cur;

        let mut pdl = u32::from(p.enable_pdl);

        let mut g_args: [*mut c_void; 9] = [
            &mut p.expert_ids as *mut CuDevicePtr as *mut c_void,
            &mut slice_eids as *mut CuDevicePtr as *mut c_void,
            &mut slice_counts as *mut CuDevicePtr as *mut c_void,
            &mut slice_tids as *mut CuDevicePtr as *mut c_void,
            &mut num_slices_dev as *mut CuDevicePtr as *mut c_void,
            &mut total_tasks as *mut u32 as *mut c_void,
            &mut max_slices as *mut u32 as *mut c_void,
            &mut p.num_experts as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        unsafe {
            PdlLaunchConfig::new([1, 1, 1], [256, 1, 1], 0, p.enable_pdl).launch(
                &self.rt,
                grp_fn,
                stream,
                &mut g_args,
            )?;
        }

        let mut pgu_args: [*mut c_void; 15] = [
            &mut p.x as *mut CuDevicePtr as *mut c_void,
            &mut x_bf16 as *mut u32 as *mut c_void,
            &mut p.experts_base as *mut CuDevicePtr as *mut c_void,
            &mut slice_eids as *mut CuDevicePtr as *mut c_void,
            &mut slice_counts as *mut CuDevicePtr as *mut c_void,
            &mut slice_tids as *mut CuDevicePtr as *mut c_void,
            &mut num_slices_dev as *mut CuDevicePtr as *mut c_void,
            &mut hi_gu as *mut CuDevicePtr as *mut c_void,
            &mut inv_gu as *mut CuDevicePtr as *mut c_void,
            &mut max_slices as *mut u32 as *mut c_void,
            &mut p.top_k as *mut u32 as *mut c_void,
            &mut p.hidden_size as *mut u32 as *mut c_void,
            &mut p.ff_size as *mut u32 as *mut c_void,
            &mut p.expert_blob_bytes as *mut u64 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        unsafe {
            PdlLaunchConfig::new(
                [max_slices * 2 * (p.hidden_size / 128), 1, 1],
                [128, 1, 1],
                0,
                p.enable_pdl,
            )
            .launch(&self.rt, prep_gu_fn, stream, &mut pgu_args)?;
        }

        let mut gu_args: [*mut c_void; 12] = [
            &mut p.experts_base as *mut CuDevicePtr as *mut c_void,
            &mut slice_eids as *mut CuDevicePtr as *mut c_void,
            &mut slice_counts as *mut CuDevicePtr as *mut c_void,
            &mut num_slices_dev as *mut CuDevicePtr as *mut c_void,
            &mut hi_gu as *mut CuDevicePtr as *mut c_void,
            &mut inv_gu as *mut CuDevicePtr as *mut c_void,
            &mut u_gu as *mut CuDevicePtr as *mut c_void,
            &mut max_slices as *mut u32 as *mut c_void,
            &mut p.hidden_size as *mut u32 as *mut c_void,
            &mut p.ff_size as *mut u32 as *mut c_void,
            &mut p.expert_blob_bytes as *mut u64 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        unsafe {
            PdlLaunchConfig::new(
                [max_slices * 2 * (p.ff_size / 32), 1, 1],
                [128, 1, 1],
                0,
                p.enable_pdl,
            )
            .launch(&self.rt, gu_fn, stream, &mut gu_args)?;
        }

        let mut sw_args: [*mut c_void; 12] = [
            &mut p.experts_base as *mut CuDevicePtr as *mut c_void,
            &mut slice_eids as *mut CuDevicePtr as *mut c_void,
            &mut slice_counts as *mut CuDevicePtr as *mut c_void,
            &mut num_slices_dev as *mut CuDevicePtr as *mut c_void,
            &mut u_gu as *mut CuDevicePtr as *mut c_void,
            &mut hi_dn as *mut CuDevicePtr as *mut c_void,
            &mut inv_dn as *mut CuDevicePtr as *mut c_void,
            &mut max_slices as *mut u32 as *mut c_void,
            &mut p.hidden_size as *mut u32 as *mut c_void,
            &mut p.ff_size as *mut u32 as *mut c_void,
            &mut p.expert_blob_bytes as *mut u64 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        unsafe {
            PdlLaunchConfig::new(
                [max_slices * (p.ff_size / 128), 1, 1],
                [128, 1, 1],
                0,
                p.enable_pdl,
            )
            .launch(&self.rt, swiglu_fn, stream, &mut sw_args)?;
        }

        let mut dn_args: [*mut c_void; 12] = [
            &mut p.experts_base as *mut CuDevicePtr as *mut c_void,
            &mut slice_eids as *mut CuDevicePtr as *mut c_void,
            &mut slice_counts as *mut CuDevicePtr as *mut c_void,
            &mut num_slices_dev as *mut CuDevicePtr as *mut c_void,
            &mut hi_dn as *mut CuDevicePtr as *mut c_void,
            &mut inv_dn as *mut CuDevicePtr as *mut c_void,
            &mut u_dn as *mut CuDevicePtr as *mut c_void,
            &mut max_slices as *mut u32 as *mut c_void,
            &mut p.hidden_size as *mut u32 as *mut c_void,
            &mut p.ff_size as *mut u32 as *mut c_void,
            &mut p.expert_blob_bytes as *mut u64 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        unsafe {
            PdlLaunchConfig::new(
                [max_slices * (p.hidden_size / 32), 1, 1],
                [128, 1, 1],
                0,
                p.enable_pdl,
            )
            .launch(&self.rt, dn_fn, stream, &mut dn_args)?;
        }

        let mut out_args: [*mut c_void; 12] = [
            &mut p.experts_base as *mut CuDevicePtr as *mut c_void,
            &mut slice_eids as *mut CuDevicePtr as *mut c_void,
            &mut slice_counts as *mut CuDevicePtr as *mut c_void,
            &mut slice_tids as *mut CuDevicePtr as *mut c_void,
            &mut num_slices_dev as *mut CuDevicePtr as *mut c_void,
            &mut u_dn as *mut CuDevicePtr as *mut c_void,
            &mut p.parts_out as *mut CuDevicePtr as *mut c_void,
            &mut max_slices as *mut u32 as *mut c_void,
            &mut p.hidden_size as *mut u32 as *mut c_void,
            &mut p.ff_size as *mut u32 as *mut c_void,
            &mut p.expert_blob_bytes as *mut u64 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        unsafe {
            PdlLaunchConfig::new(
                [max_slices * (p.hidden_size / 128), 1, 1],
                [128, 1, 1],
                0,
                p.enable_pdl,
            )
            .launch(&self.rt, out_fn, stream, &mut out_args)
        }
    }

    pub fn qwen4_stq_moe_prefill(
        &self,
        stream: CuStream,
        mut p: Qwen4StqMoePrefillParams,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 || p.top_k == 0 {
            return Ok(());
        }
        if !p.hidden_size.is_multiple_of(128) || !p.ff_size.is_multiple_of(128) {
            return Err(CudaError::InvalidArg(format!(
                "qwen4_stq_moe_prefill invalid hidden={} ff={}",
                p.hidden_size, p.ff_size
            )));
        }
        let mut x_bf16 = match p.x_dtype {
            DType::Bf16 => 1u32,
            DType::F32 => 0u32,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "qwen4_stq_moe_prefill unsupported x_dtype {other:?}"
                )));
            }
        };
        let need = qwen4_stq_moe_prefill_scratch_bytes(
            p.num_tokens,
            p.top_k,
            p.num_experts,
            p.hidden_size,
            p.ff_size,
        );
        if p.scratch == 0 || p.scratch_bytes < need {
            return Err(CudaError::InvalidArg(format!(
                "qwen4_stq_moe_prefill scratch {} < required {}",
                p.scratch_bytes, need
            )));
        }

        let plan_fn = self.qwen4_moe_build_prefill_plan_fn.ok_or_else(|| {
            CudaError::Unsupported("qwen4_moe_build_prefill_plan requires SM120".to_string())
        })?;
        let prep_gu_fn = self.qwen4_stq_prefill_prep_gu_fn.ok_or_else(|| {
            CudaError::Unsupported("qwen4_stq_prefill_prep_gu requires SM120".to_string())
        })?;
        let swiglu_fn = self.qwen4_stq_prefill_swiglu_prep_down_fn.ok_or_else(|| {
            CudaError::Unsupported("qwen4_stq_prefill_swiglu_prep_down requires SM120".to_string())
        })?;
        let align256 = |v: usize| -> usize { (v + 255) & !255 };
        let mut total_tasks = p.num_tokens * p.top_k;
        let tt = total_tasks as usize;
        let ne = p.num_experts as usize;
        let (gemm_fn, mut tile_m, gemm_block_x, gemm_smem) = if tt < ne.saturating_mul(192) {
            (
                self.qwen4_stq_prefill_grouped_gemm_bm64_fn.ok_or_else(|| {
                    CudaError::Unsupported(
                        "qwen4_stq_prefill_grouped_gemm_bm64 requires SM120".to_string(),
                    )
                })?,
                64u32,
                256u32,
                0u32,
            )
        } else {
            (
                self.qwen4_stq_prefill_grouped_gemm_bm256_fn
                    .ok_or_else(|| {
                        CudaError::Unsupported(
                            "qwen4_stq_prefill_grouped_gemm_bm256 requires SM120".to_string(),
                        )
                    })?,
                256u32,
                512u32,
                QWEN4_STQ_PF_SMEM_BYTES,
            )
        };
        let mut max_tiles = (tt.div_ceil(tile_m as usize) + ne) as u32;
        let mt = max_tiles as usize;
        let h = p.hidden_size as usize;
        let ff = p.ff_size as usize;
        let nb_h = h / 128;

        let mut cur = p.scratch;
        let mut counts = cur;
        cur += align256(ne * 4) as u64;
        let mut offsets = cur;
        cur += align256((ne + 1) * 4) as u64;
        let mut sorted_tids = cur;
        cur += align256(tt * 4) as u64;
        let mut tile_eids = cur;
        cur += align256(mt * 4) as u64;
        let mut tile_m0 = cur;
        cur += align256(mt * 4) as u64;
        let mut tot_tiles_dev = cur;
        cur += align256(4) as u64;
        let mut hi_gu = cur;
        cur += align256(2 * tt * h * 2) as u64;
        let mut inv_gu = cur;
        cur += align256(2 * nb_h * tt * 4) as u64;
        let mut u_gu = cur;
        cur += align256(2 * tt * ff * 4) as u64;
        let mut hi_dn = cur;
        cur += align256(tt * ff * 2) as u64;
        let mut inv_dn = cur;

        let mut pdl = u32::from(p.enable_pdl);

        let mut pl_args: [*mut c_void; 12] = [
            &mut p.expert_ids as *mut CuDevicePtr as *mut c_void,
            &mut counts as *mut CuDevicePtr as *mut c_void,
            &mut offsets as *mut CuDevicePtr as *mut c_void,
            &mut sorted_tids as *mut CuDevicePtr as *mut c_void,
            &mut tile_eids as *mut CuDevicePtr as *mut c_void,
            &mut tile_m0 as *mut CuDevicePtr as *mut c_void,
            &mut tot_tiles_dev as *mut CuDevicePtr as *mut c_void,
            &mut total_tasks as *mut u32 as *mut c_void,
            &mut p.num_experts as *mut u32 as *mut c_void,
            &mut tile_m as *mut u32 as *mut c_void,
            &mut max_tiles as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        unsafe {
            PdlLaunchConfig::new([1, 1, 1], [256, 1, 1], 0, p.enable_pdl).launch(
                &self.rt,
                plan_fn,
                stream,
                &mut pl_args,
            )?;
        }

        let mut pgu_args: [*mut c_void; 13] = [
            &mut p.x as *mut CuDevicePtr as *mut c_void,
            &mut x_bf16 as *mut u32 as *mut c_void,
            &mut p.experts_base as *mut CuDevicePtr as *mut c_void,
            &mut p.expert_ids as *mut CuDevicePtr as *mut c_void,
            &mut sorted_tids as *mut CuDevicePtr as *mut c_void,
            &mut hi_gu as *mut CuDevicePtr as *mut c_void,
            &mut inv_gu as *mut CuDevicePtr as *mut c_void,
            &mut total_tasks as *mut u32 as *mut c_void,
            &mut p.top_k as *mut u32 as *mut c_void,
            &mut p.hidden_size as *mut u32 as *mut c_void,
            &mut p.ff_size as *mut u32 as *mut c_void,
            &mut p.expert_blob_bytes as *mut u64 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        unsafe {
            PdlLaunchConfig::new(
                [p.hidden_size / 128, total_tasks.div_ceil(128), 1],
                [128, 1, 1],
                0,
                p.enable_pdl,
            )
            .launch(&self.rt, prep_gu_fn, stream, &mut pgu_args)?;
        }

        let gu_mat_bytes = ((p.ff_size as u64) >> 4) * ((p.hidden_size as u64) >> 4) * 128;
        let mut tail_bytes_u32 = 6 * (p.hidden_size + p.ff_size);
        let mut mat0_gu = 0u64;
        let mut mat1_gu = gu_mat_bytes;
        let mut svh0_gu = 2 * (p.hidden_size as u64);
        let mut svh1_gu = 2 * ((2 * p.hidden_size + p.ff_size) as u64);
        let mut scatter0 = 0u32;
        let mut gu_args: [*mut c_void; 20] = [
            &mut p.experts_base as *mut CuDevicePtr as *mut c_void,
            &mut offsets as *mut CuDevicePtr as *mut c_void,
            &mut sorted_tids as *mut CuDevicePtr as *mut c_void,
            &mut tile_eids as *mut CuDevicePtr as *mut c_void,
            &mut tile_m0 as *mut CuDevicePtr as *mut c_void,
            &mut tot_tiles_dev as *mut CuDevicePtr as *mut c_void,
            &mut hi_gu as *mut CuDevicePtr as *mut c_void,
            &mut inv_gu as *mut CuDevicePtr as *mut c_void,
            &mut u_gu as *mut CuDevicePtr as *mut c_void,
            &mut total_tasks as *mut u32 as *mut c_void,
            &mut p.ff_size as *mut u32 as *mut c_void,
            &mut p.hidden_size as *mut u32 as *mut c_void,
            &mut tail_bytes_u32 as *mut u32 as *mut c_void,
            &mut mat0_gu as *mut u64 as *mut c_void,
            &mut mat1_gu as *mut u64 as *mut c_void,
            &mut svh0_gu as *mut u64 as *mut c_void,
            &mut svh1_gu as *mut u64 as *mut c_void,
            &mut p.expert_blob_bytes as *mut u64 as *mut c_void,
            &mut scatter0 as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        unsafe {
            PdlLaunchConfig::new(
                [p.ff_size / 128, max_tiles, 2],
                [gemm_block_x, 1, 1],
                gemm_smem,
                p.enable_pdl,
            )
            .launch(&self.rt, gemm_fn, stream, &mut gu_args)?;
        }

        let mut sw_args: [*mut c_void; 11] = [
            &mut p.experts_base as *mut CuDevicePtr as *mut c_void,
            &mut p.expert_ids as *mut CuDevicePtr as *mut c_void,
            &mut sorted_tids as *mut CuDevicePtr as *mut c_void,
            &mut u_gu as *mut CuDevicePtr as *mut c_void,
            &mut hi_dn as *mut CuDevicePtr as *mut c_void,
            &mut inv_dn as *mut CuDevicePtr as *mut c_void,
            &mut total_tasks as *mut u32 as *mut c_void,
            &mut p.hidden_size as *mut u32 as *mut c_void,
            &mut p.ff_size as *mut u32 as *mut c_void,
            &mut p.expert_blob_bytes as *mut u64 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        unsafe {
            PdlLaunchConfig::new(
                [p.ff_size / 128, total_tasks.div_ceil(128), 1],
                [128, 1, 1],
                0,
                p.enable_pdl,
            )
            .launch(&self.rt, swiglu_fn, stream, &mut sw_args)?;
        }

        let mut mat0_dn = 2 * gu_mat_bytes;
        let mut mat1_dn = 2 * gu_mat_bytes;
        let mut svh_dn = 4 * ((p.hidden_size + p.ff_size) as u64) + 2 * (p.ff_size as u64);
        let mut scatter1 = 1u32;
        let mut dn_args: [*mut c_void; 20] = [
            &mut p.experts_base as *mut CuDevicePtr as *mut c_void,
            &mut offsets as *mut CuDevicePtr as *mut c_void,
            &mut sorted_tids as *mut CuDevicePtr as *mut c_void,
            &mut tile_eids as *mut CuDevicePtr as *mut c_void,
            &mut tile_m0 as *mut CuDevicePtr as *mut c_void,
            &mut tot_tiles_dev as *mut CuDevicePtr as *mut c_void,
            &mut hi_dn as *mut CuDevicePtr as *mut c_void,
            &mut inv_dn as *mut CuDevicePtr as *mut c_void,
            &mut p.parts_out as *mut CuDevicePtr as *mut c_void,
            &mut total_tasks as *mut u32 as *mut c_void,
            &mut p.hidden_size as *mut u32 as *mut c_void,
            &mut p.ff_size as *mut u32 as *mut c_void,
            &mut tail_bytes_u32 as *mut u32 as *mut c_void,
            &mut mat0_dn as *mut u64 as *mut c_void,
            &mut mat1_dn as *mut u64 as *mut c_void,
            &mut svh_dn as *mut u64 as *mut c_void,
            &mut svh_dn as *mut u64 as *mut c_void,
            &mut p.expert_blob_bytes as *mut u64 as *mut c_void,
            &mut scatter1 as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        unsafe {
            PdlLaunchConfig::new(
                [p.hidden_size / 128, max_tiles, 1],
                [gemm_block_x, 1, 1],
                gemm_smem,
                p.enable_pdl,
            )
            .launch(&self.rt, gemm_fn, stream, &mut dn_args)
        }
    }

    pub fn qwen4_stq_prefill_grouped_gemm_prequant_gu(
        &self,
        stream: CuStream,
        mut p: Qwen4StqMoePrefillParams,
    ) -> Result<(), CudaError> {
        let gemm_fn = self
            .qwen4_stq_prefill_grouped_gemm_bm256_fn
            .ok_or_else(|| {
                CudaError::Unsupported(
                    "qwen4_stq_prefill_grouped_gemm_bm256 requires SM120".to_string(),
                )
            })?;
        let align256 = |v: usize| -> usize { (v + 255) & !255 };
        let mut total_tasks = p.num_tokens * p.top_k;
        let tt = total_tasks as usize;
        let ne = p.num_experts as usize;
        let max_tiles = (tt.div_ceil(256) + ne) as u32;
        let mt = max_tiles as usize;
        let h = p.hidden_size as usize;
        let nb_h = h / 128;

        let mut cur = p.scratch;
        cur += align256(ne * 4) as u64;
        let mut offsets = cur;
        cur += align256((ne + 1) * 4) as u64;
        let mut sorted_tids = cur;
        cur += align256(tt * 4) as u64;
        let mut tile_eids = cur;
        cur += align256(mt * 4) as u64;
        let mut tile_m0 = cur;
        cur += align256(mt * 4) as u64;
        let mut tot_tiles_dev = cur;
        cur += align256(4) as u64;
        let mut hi_gu = cur;
        cur += align256(2 * tt * h * 2) as u64;
        let mut inv_gu = cur;
        cur += align256(2 * nb_h * tt * 4) as u64;
        let mut u_gu = cur;

        let gu_mat_bytes = ((p.ff_size as u64) >> 4) * ((p.hidden_size as u64) >> 4) * 128;
        let mut tail_bytes_u32 = 6 * (p.hidden_size + p.ff_size);
        let mut mat0_gu = 0u64;
        let mut mat1_gu = gu_mat_bytes;
        let mut svh0_gu = 2 * (p.hidden_size as u64);
        let mut svh1_gu = 2 * ((2 * p.hidden_size + p.ff_size) as u64);
        let mut scatter0 = 0u32;
        let mut pdl = u32::from(p.enable_pdl);
        let mut gu_args: [*mut c_void; 20] = [
            &mut p.experts_base as *mut CuDevicePtr as *mut c_void,
            &mut offsets as *mut CuDevicePtr as *mut c_void,
            &mut sorted_tids as *mut CuDevicePtr as *mut c_void,
            &mut tile_eids as *mut CuDevicePtr as *mut c_void,
            &mut tile_m0 as *mut CuDevicePtr as *mut c_void,
            &mut tot_tiles_dev as *mut CuDevicePtr as *mut c_void,
            &mut hi_gu as *mut CuDevicePtr as *mut c_void,
            &mut inv_gu as *mut CuDevicePtr as *mut c_void,
            &mut u_gu as *mut CuDevicePtr as *mut c_void,
            &mut total_tasks as *mut u32 as *mut c_void,
            &mut p.ff_size as *mut u32 as *mut c_void,
            &mut p.hidden_size as *mut u32 as *mut c_void,
            &mut tail_bytes_u32 as *mut u32 as *mut c_void,
            &mut mat0_gu as *mut u64 as *mut c_void,
            &mut mat1_gu as *mut u64 as *mut c_void,
            &mut svh0_gu as *mut u64 as *mut c_void,
            &mut svh1_gu as *mut u64 as *mut c_void,
            &mut p.expert_blob_bytes as *mut u64 as *mut c_void,
            &mut scatter0 as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        unsafe {
            PdlLaunchConfig::new(
                [p.ff_size / 128, max_tiles, 2],
                [512, 1, 1],
                QWEN4_STQ_PF_SMEM_BYTES,
                p.enable_pdl,
            )
            .launch(&self.rt, gemm_fn, stream, &mut gu_args)
        }
    }

    pub fn qwen4_moe_combine_abl(
        &self,
        stream: CuStream,
        mut p: Qwen4MoeCombineAblParams,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 {
            return Ok(());
        }
        let func = self.qwen4_moe_combine_abl_grwrite_fn.ok_or_else(|| {
            CudaError::Unsupported("qwen4_moe_combine_abl_grwrite requires SM120".to_string())
        })?;
        let mut pdl = u32::from(p.enable_pdl);
        let mut args: [*mut c_void; 16] = [
            &mut p.parts as *mut CuDevicePtr as *mut c_void,
            &mut p.router_weights as *mut CuDevicePtr as *mut c_void,
            &mut p.shared_raw as *mut CuDevicePtr as *mut c_void,
            &mut p.shexp_scale as *mut CuDevicePtr as *mut c_void,
            &mut p.abl_slot as *mut CuDevicePtr as *mut c_void,
            &mut p.abl_layer as *mut u32 as *mut c_void,
            &mut p.abl_site as *mut u32 as *mut c_void,
            &mut p.abl_scale_override as *mut f32 as *mut c_void,
            &mut p.inject_scale as *mut CuDevicePtr as *mut c_void,
            &mut p.r_streams as *mut CuDevicePtr as *mut c_void,
            &mut p.block_out as *mut CuDevicePtr as *mut c_void,
            &mut p.num_tokens as *mut u32 as *mut c_void,
            &mut p.hidden_size as *mut u32 as *mut c_void,
            &mut p.top_k as *mut u32 as *mut c_void,
            &mut p.hc_count as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([p.num_tokens, 1, 1], [256, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn qwen4_quantize_act_i8(
        &self,
        stream: CuStream,
        mut p: Qwen4QuantizeActI8Params,
    ) -> Result<(), CudaError> {
        if p.m_rows == 0 || p.k_cols == 0 {
            return Ok(());
        }
        if !p.k_cols.is_multiple_of(128) || p.m_padded < p.m_rows {
            return Err(CudaError::InvalidArg(format!(
                "qwen4_quantize_act_i8 invalid m={} m_padded={} k={}",
                p.m_rows, p.m_padded, p.k_cols
            )));
        }
        let mut x_bf16 = match p.x_dtype {
            DType::Bf16 => 1u32,
            DType::F32 => 0u32,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "qwen4_quantize_act_i8 unsupported x_dtype {other:?}"
                )));
            }
        };
        let func = self.qwen4_quantize_act_i8_k128_fn.ok_or_else(|| {
            CudaError::Unsupported("qwen4_quantize_act_i8_k128 requires SM120".to_string())
        })?;
        let mut pdl = u32::from(p.enable_pdl);
        let mut args: [*mut c_void; 8] = [
            &mut p.x as *mut CuDevicePtr as *mut c_void,
            &mut x_bf16 as *mut u32 as *mut c_void,
            &mut p.out_q as *mut CuDevicePtr as *mut c_void,
            &mut p.out_scale as *mut CuDevicePtr as *mut c_void,
            &mut p.m_rows as *mut u32 as *mut c_void,
            &mut p.m_padded as *mut u32 as *mut c_void,
            &mut p.k_cols as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new(
            [p.k_cols / 128, p.m_padded.div_ceil(16), 1],
            [128, 1, 1],
            0,
            p.enable_pdl,
        );
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn qwen4_swiglu_quantize_i8(
        &self,
        stream: CuStream,
        mut p: Qwen4SwigluQuantizeI8Params,
    ) -> Result<(), CudaError> {
        if p.m_rows == 0 || p.k_cols == 0 {
            return Ok(());
        }
        if !p.k_cols.is_multiple_of(128) || p.m_padded < p.m_rows {
            return Err(CudaError::InvalidArg(format!(
                "qwen4_swiglu_quantize_i8 invalid m={} m_padded={} k={}",
                p.m_rows, p.m_padded, p.k_cols
            )));
        }
        let mut in_bf16 = match p.in_dtype {
            DType::Bf16 => 1u32,
            DType::F32 => 0u32,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "qwen4_swiglu_quantize_i8 unsupported in_dtype {other:?}"
                )));
            }
        };
        let func = self.qwen4_swiglu_quantize_i8_k128_fn.ok_or_else(|| {
            CudaError::Unsupported("qwen4_swiglu_quantize_i8_k128 requires SM120".to_string())
        })?;
        let mut pdl = u32::from(p.enable_pdl);
        let mut args: [*mut c_void; 10] = [
            &mut p.gate_up as *mut CuDevicePtr as *mut c_void,
            &mut in_bf16 as *mut u32 as *mut c_void,
            &mut p.up_offset as *mut u32 as *mut c_void,
            &mut p.in_stride as *mut u32 as *mut c_void,
            &mut p.out_q as *mut CuDevicePtr as *mut c_void,
            &mut p.out_scale as *mut CuDevicePtr as *mut c_void,
            &mut p.m_rows as *mut u32 as *mut c_void,
            &mut p.m_padded as *mut u32 as *mut c_void,
            &mut p.k_cols as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new(
            [p.k_cols / 128, p.m_padded.div_ceil(16), 1],
            [128, 1, 1],
            0,
            p.enable_pdl,
        );
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn qwen4_i8_decode_gemv(
        &self,
        stream: CuStream,
        p: Qwen4I8DecodeGemvParams,
    ) -> Result<(), CudaError> {
        self.qwen4_i8_decode_gemv_inner(stream, p, 0)
    }

    pub fn qwen4_i8_swiglu_decode_gemv(
        &self,
        stream: CuStream,
        p: Qwen4I8DecodeGemvParams,
        swiglu_up_offset: u32,
    ) -> Result<(), CudaError> {
        self.qwen4_i8_decode_gemv_inner(stream, p, swiglu_up_offset)
    }

    fn qwen4_i8_decode_gemv_inner(
        &self,
        stream: CuStream,
        mut p: Qwen4I8DecodeGemvParams,
        mut swiglu_up_offset: u32,
    ) -> Result<(), CudaError> {
        if p.m == 0 || p.n == 0 || p.k == 0 {
            return Ok(());
        }
        if !p.k.is_multiple_of(128) || p.k > 8192 {
            return Err(CudaError::InvalidArg(format!(
                "qwen4_i8_decode_gemv invalid k={}",
                p.k
            )));
        }
        if p.m > 16 {
            if swiglu_up_offset != 0 {
                let m_pad = p.m.div_ceil(128) * 128;
                let align256 = |v: usize| -> usize { (v + 255) & !255 };
                let qx_bytes = align256((m_pad as usize) * (p.k as usize));
                let need = qwen4_i8_quant_scratch_bytes(p.m, p.k);
                if p.scratch == 0 || p.scratch_bytes < need {
                    return Err(CudaError::InvalidArg(format!(
                        "qwen4_i8_swiglu_decode_gemv scratch {} < required {}",
                        p.scratch_bytes, need
                    )));
                }
                let qx = p.scratch;
                let asc = p.scratch + qx_bytes as u64;
                self.qwen4_swiglu_quantize_i8(
                    stream,
                    Qwen4SwigluQuantizeI8Params {
                        gate_up: p.x,
                        in_dtype: p.x_dtype,
                        up_offset: swiglu_up_offset,
                        in_stride: 2 * p.k,
                        out_q: qx,
                        out_scale: asc,
                        m_rows: p.m,
                        m_padded: m_pad,
                        k_cols: p.k,
                        enable_pdl: p.enable_pdl,
                    },
                )?;
                return self.qwen4_i8_prefill_gemm(
                    stream,
                    Qwen4I8PrefillGemmParams {
                        x: 0,
                        x_dtype: p.x_dtype,
                        qx,
                        a_scale: asc,
                        a_scale_stride: m_pad,
                        w_codes: p.w_codes,
                        w_scale: p.w_scale,
                        y: p.y,
                        y_dtype: p.y_dtype,
                        scratch: 0,
                        scratch_bytes: 0,
                        m: p.m,
                        n: p.n,
                        k: p.k,
                        force_fallback: false,
                        enable_pdl: p.enable_pdl,
                    },
                );
            }
            return self.qwen4_i8_prefill_gemm(
                stream,
                Qwen4I8PrefillGemmParams {
                    x: p.x,
                    x_dtype: p.x_dtype,
                    qx: p.qx,
                    a_scale: p.a_scale,
                    a_scale_stride: p.a_scale_stride,
                    w_codes: p.w_codes,
                    w_scale: p.w_scale,
                    y: p.y,
                    y_dtype: p.y_dtype,
                    scratch: p.scratch,
                    scratch_bytes: p.scratch_bytes,
                    m: p.m,
                    n: p.n,
                    k: p.k,
                    force_fallback: false,
                    enable_pdl: p.enable_pdl,
                },
            );
        }
        let mut x_bf16 = match p.x_dtype {
            DType::Bf16 => 1u32,
            DType::F32 => 0u32,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "qwen4_i8_decode_gemv unsupported x_dtype {other:?}"
                )));
            }
        };
        let mut y_bf16 = match p.y_dtype {
            DType::Bf16 => 1u32,
            DType::F32 => 0u32,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "qwen4_i8_decode_gemv unsupported y_dtype {other:?}"
                )));
            }
        };

        let (mut qx_ptr, mut asc_ptr, mut asc_stride) = if p.qx != 0 && p.a_scale != 0 {
            let st = if p.a_scale_stride == 0 {
                p.m
            } else {
                p.a_scale_stride
            };
            (p.qx, p.a_scale, st)
        } else {
            (0, 0, p.m)
        };

        let mut pdl = u32::from(p.enable_pdl);
        let align256 = |v: usize| -> usize { (v + 255) & !255 };
        let m16_qx_bytes = align256(16 * (p.k as usize));
        let m16_need = m16_qx_bytes + align256(((p.k as usize) / 128) * 16 * 4);
        if p.m >= 2
            && (p.w_codes & 15) == 0
            && let Some(func) = self.qwen4_i8_decode_mma_m16_bn32_fn
            && ((qx_ptr != 0 && asc_ptr != 0 && (qx_ptr & 15) == 0)
                || (p.scratch != 0 && p.scratch_bytes >= m16_need && (p.scratch & 15) == 0))
        {
            let (mut mma_qx, mut mma_asc, mut mma_pad) = if qx_ptr != 0 && asc_ptr != 0 {
                (qx_ptr, asc_ptr, asc_stride)
            } else {
                let qx = p.scratch;
                let asc = p.scratch + m16_qx_bytes as u64;
                if swiglu_up_offset != 0 {
                    self.qwen4_swiglu_quantize_i8(
                        stream,
                        Qwen4SwigluQuantizeI8Params {
                            gate_up: p.x,
                            in_dtype: p.x_dtype,
                            up_offset: swiglu_up_offset,
                            in_stride: 2 * p.k,
                            out_q: qx,
                            out_scale: asc,
                            m_rows: p.m,
                            m_padded: 16,
                            k_cols: p.k,
                            enable_pdl: p.enable_pdl,
                        },
                    )?;
                } else {
                    self.qwen4_quantize_act_i8(
                        stream,
                        Qwen4QuantizeActI8Params {
                            x: p.x,
                            x_dtype: p.x_dtype,
                            out_q: qx,
                            out_scale: asc,
                            m_rows: p.m,
                            m_padded: 16,
                            k_cols: p.k,
                            enable_pdl: p.enable_pdl,
                        },
                    )?;
                }
                (qx, asc, 16u32)
            };
            let mut args: [*mut c_void; 11] = [
                &mut mma_qx as *mut CuDevicePtr as *mut c_void,
                &mut mma_asc as *mut CuDevicePtr as *mut c_void,
                &mut mma_pad as *mut u32 as *mut c_void,
                &mut p.w_codes as *mut CuDevicePtr as *mut c_void,
                &mut p.w_scale as *mut CuDevicePtr as *mut c_void,
                &mut p.y as *mut CuDevicePtr as *mut c_void,
                &mut y_bf16 as *mut u32 as *mut c_void,
                &mut p.m as *mut u32 as *mut c_void,
                &mut p.n as *mut u32 as *mut c_void,
                &mut p.k as *mut u32 as *mut c_void,
                &mut pdl as *mut u32 as *mut c_void,
            ];
            let cfg = PdlLaunchConfig::new([p.n.div_ceil(32), 1, 1], [128, 1, 1], 0, p.enable_pdl);
            return unsafe { cfg.launch(&self.rt, func, stream, &mut args) };
        }
        if p.m == 1 {
            let (func, rows_per_cta) = if p.n <= 6144 {
                (
                    self.qwen4_i8_decode_gemv_m1_r1_fn.ok_or_else(|| {
                        CudaError::Unsupported(
                            "qwen4_i8_decode_gemv_m1_r1 requires SM120".to_string(),
                        )
                    })?,
                    8u32,
                )
            } else {
                (
                    self.qwen4_i8_decode_gemv_m1_r4_fn.ok_or_else(|| {
                        CudaError::Unsupported(
                            "qwen4_i8_decode_gemv_m1_r4 requires SM120".to_string(),
                        )
                    })?,
                    32u32,
                )
            };
            let mut args: [*mut c_void; 13] = [
                &mut p.x as *mut CuDevicePtr as *mut c_void,
                &mut x_bf16 as *mut u32 as *mut c_void,
                &mut swiglu_up_offset as *mut u32 as *mut c_void,
                &mut qx_ptr as *mut CuDevicePtr as *mut c_void,
                &mut asc_ptr as *mut CuDevicePtr as *mut c_void,
                &mut asc_stride as *mut u32 as *mut c_void,
                &mut p.w_codes as *mut CuDevicePtr as *mut c_void,
                &mut p.w_scale as *mut CuDevicePtr as *mut c_void,
                &mut p.y as *mut CuDevicePtr as *mut c_void,
                &mut y_bf16 as *mut u32 as *mut c_void,
                &mut p.n as *mut u32 as *mut c_void,
                &mut p.k as *mut u32 as *mut c_void,
                &mut pdl as *mut u32 as *mut c_void,
            ];
            let cfg = PdlLaunchConfig::new(
                [p.n.div_ceil(rows_per_cta), 1, 1],
                [256, 1, 1],
                0,
                p.enable_pdl,
            );
            unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
        } else if p.m <= 8 {
            let func = self.qwen4_i8_decode_gemv_m8_r4_fn.ok_or_else(|| {
                CudaError::Unsupported("qwen4_i8_decode_gemv_m8_r4 requires SM120".to_string())
            })?;
            let mut args: [*mut c_void; 14] = [
                &mut p.x as *mut CuDevicePtr as *mut c_void,
                &mut x_bf16 as *mut u32 as *mut c_void,
                &mut swiglu_up_offset as *mut u32 as *mut c_void,
                &mut qx_ptr as *mut CuDevicePtr as *mut c_void,
                &mut asc_ptr as *mut CuDevicePtr as *mut c_void,
                &mut asc_stride as *mut u32 as *mut c_void,
                &mut p.w_codes as *mut CuDevicePtr as *mut c_void,
                &mut p.w_scale as *mut CuDevicePtr as *mut c_void,
                &mut p.y as *mut CuDevicePtr as *mut c_void,
                &mut y_bf16 as *mut u32 as *mut c_void,
                &mut p.m as *mut u32 as *mut c_void,
                &mut p.n as *mut u32 as *mut c_void,
                &mut p.k as *mut u32 as *mut c_void,
                &mut pdl as *mut u32 as *mut c_void,
            ];
            let cfg = PdlLaunchConfig::new([p.n.div_ceil(32), 1, 1], [256, 1, 1], 0, p.enable_pdl);
            unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
        } else {
            let func = self.qwen4_i8_decode_gemv_multi_fn.ok_or_else(|| {
                CudaError::Unsupported("qwen4_i8_decode_gemv_multi requires SM120".to_string())
            })?;
            let mut args: [*mut c_void; 14] = [
                &mut p.x as *mut CuDevicePtr as *mut c_void,
                &mut x_bf16 as *mut u32 as *mut c_void,
                &mut swiglu_up_offset as *mut u32 as *mut c_void,
                &mut qx_ptr as *mut CuDevicePtr as *mut c_void,
                &mut asc_ptr as *mut CuDevicePtr as *mut c_void,
                &mut asc_stride as *mut u32 as *mut c_void,
                &mut p.w_codes as *mut CuDevicePtr as *mut c_void,
                &mut p.w_scale as *mut CuDevicePtr as *mut c_void,
                &mut p.y as *mut CuDevicePtr as *mut c_void,
                &mut y_bf16 as *mut u32 as *mut c_void,
                &mut p.m as *mut u32 as *mut c_void,
                &mut p.n as *mut u32 as *mut c_void,
                &mut p.k as *mut u32 as *mut c_void,
                &mut pdl as *mut u32 as *mut c_void,
            ];
            let cfg = PdlLaunchConfig::new([p.n.div_ceil(16), 1, 1], [256, 1, 1], 0, p.enable_pdl);
            unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
        }
    }

    pub fn qwen4_i8_prefill_gemm(
        &self,
        stream: CuStream,
        mut p: Qwen4I8PrefillGemmParams,
    ) -> Result<(), CudaError> {
        if p.m == 0 || p.n == 0 || p.k == 0 {
            return Ok(());
        }
        if !p.k.is_multiple_of(128) {
            return Err(CudaError::InvalidArg(format!(
                "qwen4_i8_prefill_gemm k={} must be multiple of 128",
                p.k
            )));
        }
        let mut dst_bf16 = match p.y_dtype {
            DType::Bf16 => 1u32,
            DType::F32 => 0u32,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "qwen4_i8_prefill_gemm unsupported y_dtype {other:?}"
                )));
            }
        };

        let m_pad_need = p.m.div_ceil(128) * 128;
        let (mut qx_ptr, mut asc_ptr, mut m_padded) = if p.qx != 0 && p.a_scale != 0 {
            let st = if p.a_scale_stride == 0 {
                p.m
            } else {
                p.a_scale_stride
            };
            (p.qx, p.a_scale, st)
        } else {
            let align256 = |v: usize| -> usize { (v + 255) & !255 };
            let qx_bytes = align256((m_pad_need as usize) * (p.k as usize));
            let need = qwen4_i8_quant_scratch_bytes(p.m, p.k);
            if p.scratch == 0 || p.scratch_bytes < need {
                return Err(CudaError::InvalidArg(format!(
                    "qwen4_i8_prefill_gemm scratch {} < required {}",
                    p.scratch_bytes, need
                )));
            }
            let qx = p.scratch;
            let asc = p.scratch + qx_bytes as u64;
            self.qwen4_quantize_act_i8(
                stream,
                Qwen4QuantizeActI8Params {
                    x: p.x,
                    x_dtype: p.x_dtype,
                    out_q: qx,
                    out_scale: asc,
                    m_rows: p.m,
                    m_padded: m_pad_need,
                    k_cols: p.k,
                    enable_pdl: p.enable_pdl,
                },
            )?;
            (qx, asc, m_pad_need)
        };

        let mut pdl = u32::from(p.enable_pdl);
        let can_tma = !p.force_fallback
            && self.rt.api.cu_tensor_map_encode_tiled.is_some()
            && self.qwen4_i8_prefill_tma_gemm_fn.is_some()
            && m_padded >= m_pad_need
            && (qx_ptr & 15) == 0
            && (p.w_codes & 15) == 0;

        if can_tma {
            let func = self.qwen4_i8_prefill_tma_gemm_fn.unwrap();
            let tm_a = self.rt.encode_tensor_map_2d(
                CU_TENSOR_MAP_DATA_TYPE_UINT8,
                qx_ptr,
                p.k as u64,
                m_padded as u64,
                p.k as u64,
                128,
                128,
                CU_TENSOR_MAP_SWIZZLE_128B,
                CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
            )?;
            let tm_b = self.rt.encode_tensor_map_2d(
                CU_TENSOR_MAP_DATA_TYPE_UINT8,
                p.w_codes,
                p.k as u64,
                p.n as u64,
                p.k as u64,
                128,
                128,
                CU_TENSOR_MAP_SWIZZLE_128B,
                CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
            )?;
            let mut tma_args = Qwen4I8TmaGemmArgs {
                tm_a,
                tm_b,
                a_scale: asc_ptr,
                w_scale: p.w_scale,
                dst: p.y,
                m_rows: p.m,
                m_padded,
                n_rows: p.n,
                k_cols: p.k,
                dst_bf16,
                pdl,
                _pad: [0; 4],
            };
            let mut args: [*mut c_void; 1] =
                [&mut tma_args as *mut Qwen4I8TmaGemmArgs as *mut c_void];
            let cfg = PdlLaunchConfig::new(
                [p.n.div_ceil(128), p.m.div_ceil(128), 1],
                [288, 1, 1],
                QWEN4_I8_TMA_SMEM_BYTES,
                p.enable_pdl,
            );
            unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
        } else {
            let func = self.qwen4_i8_fallback_gemm_fn.ok_or_else(|| {
                CudaError::Unsupported("qwen4_i8_fallback_gemm requires SM120".to_string())
            })?;
            let mut args: [*mut c_void; 11] = [
                &mut qx_ptr as *mut CuDevicePtr as *mut c_void,
                &mut asc_ptr as *mut CuDevicePtr as *mut c_void,
                &mut m_padded as *mut u32 as *mut c_void,
                &mut p.w_codes as *mut CuDevicePtr as *mut c_void,
                &mut p.w_scale as *mut CuDevicePtr as *mut c_void,
                &mut p.y as *mut CuDevicePtr as *mut c_void,
                &mut dst_bf16 as *mut u32 as *mut c_void,
                &mut p.m as *mut u32 as *mut c_void,
                &mut p.n as *mut u32 as *mut c_void,
                &mut p.k as *mut u32 as *mut c_void,
                &mut pdl as *mut u32 as *mut c_void,
            ];
            let cfg = PdlLaunchConfig::new(
                [p.n.div_ceil(64), p.m.div_ceil(64), 1],
                [128, 1, 1],
                0,
                p.enable_pdl,
            );
            unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
        }
    }

    pub fn qwen4_embed_q8_0(
        &self,
        stream: CuStream,
        mut p: Qwen4EmbedQ80Params,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 || p.hidden_size == 0 {
            return Ok(());
        }
        let func = self
            .qwen4_embed_q8_0_fn
            .ok_or_else(|| CudaError::Unsupported("qwen4_embed_q8_0 requires SM120".to_string()))?;
        let mut pdl = u32::from(p.enable_pdl);
        let mut args: [*mut c_void; 10] = [
            &mut p.table_q8_0 as *mut CuDevicePtr as *mut c_void,
            &mut p.token_ids as *mut CuDevicePtr as *mut c_void,
            &mut p.out_emb as *mut CuDevicePtr as *mut c_void,
            &mut p.out_r_streams as *mut CuDevicePtr as *mut c_void,
            &mut p.token_offset as *mut u32 as *mut c_void,
            &mut p.num_tokens as *mut u32 as *mut c_void,
            &mut p.hidden_size as *mut u32 as *mut c_void,
            &mut p.vocab_size as *mut u32 as *mut c_void,
            &mut p.hc_count as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([p.num_tokens, 1, 1], [256, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn qwen4_q8_0_gemv(
        &self,
        stream: CuStream,
        mut p: Qwen4Q80GemvParams,
    ) -> Result<(), CudaError> {
        if p.m == 0 || p.n == 0 || p.k == 0 {
            return Ok(());
        }
        let mut x_bf16 = match p.x_dtype {
            DType::Bf16 => 1u32,
            DType::F32 => 0u32,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "qwen4_q8_0_gemv unsupported x_dtype {other:?}"
                )));
            }
        };
        let mut y_bf16 = match p.y_dtype {
            DType::Bf16 => 1u32,
            DType::F32 => 0u32,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "qwen4_q8_0_gemv unsupported y_dtype {other:?}"
                )));
            }
        };
        let func = self
            .qwen4_q8_0_gemv_fn
            .ok_or_else(|| CudaError::Unsupported("qwen4_q8_0_gemv requires SM120".to_string()))?;
        let mut pdl = u32::from(p.enable_pdl);
        let mut args: [*mut c_void; 9] = [
            &mut p.x as *mut CuDevicePtr as *mut c_void,
            &mut x_bf16 as *mut u32 as *mut c_void,
            &mut p.w_q8_0 as *mut CuDevicePtr as *mut c_void,
            &mut p.y as *mut CuDevicePtr as *mut c_void,
            &mut y_bf16 as *mut u32 as *mut c_void,
            &mut p.m as *mut u32 as *mut c_void,
            &mut p.n as *mut u32 as *mut c_void,
            &mut p.k as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new(
            [p.n.div_ceil(4), p.m.div_ceil(16), 1],
            [128, 1, 1],
            0,
            p.enable_pdl,
        );
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn qwen4_bf16_gemv(
        &self,
        stream: CuStream,
        mut p: Qwen4Bf16GemvParams,
    ) -> Result<(), CudaError> {
        if p.m == 0 || p.n == 0 || p.k == 0 {
            return Ok(());
        }
        let mut x_bf16 = match p.x_dtype {
            DType::Bf16 => 1u32,
            DType::F32 => 0u32,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "qwen4_bf16_gemv unsupported x_dtype {other:?}"
                )));
            }
        };
        let mut y_bf16 = match p.y_dtype {
            DType::Bf16 => 1u32,
            DType::F32 => 0u32,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "qwen4_bf16_gemv unsupported y_dtype {other:?}"
                )));
            }
        };
        let mut pdl = u32::from(p.enable_pdl);
        let mut args: [*mut c_void; 9] = [
            &mut p.x as *mut CuDevicePtr as *mut c_void,
            &mut x_bf16 as *mut u32 as *mut c_void,
            &mut p.w_bf16 as *mut CuDevicePtr as *mut c_void,
            &mut p.y as *mut CuDevicePtr as *mut c_void,
            &mut y_bf16 as *mut u32 as *mut c_void,
            &mut p.m as *mut u32 as *mut c_void,
            &mut p.n as *mut u32 as *mut c_void,
            &mut p.k as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        if p.m > 16 && p.k.is_multiple_of(64) && (p.x & 15) == 0 && (p.w_bf16 & 7) == 0 {
            let func = self.qwen4_bf16_gemm_prefill_fn.ok_or_else(|| {
                CudaError::Unsupported("qwen4_bf16_gemm_prefill requires SM120".to_string())
            })?;
            let cfg = PdlLaunchConfig::new(
                [p.n.div_ceil(64), p.m.div_ceil(64), 1],
                [128, 1, 1],
                0,
                p.enable_pdl,
            );
            return unsafe { cfg.launch(&self.rt, func, stream, &mut args) };
        }
        let func = self
            .qwen4_bf16_gemv_fn
            .ok_or_else(|| CudaError::Unsupported("qwen4_bf16_gemv requires SM120".to_string()))?;
        let cfg = PdlLaunchConfig::new(
            [p.n.div_ceil(8), p.m.div_ceil(16), 1],
            [256, 1, 1],
            0,
            p.enable_pdl,
        );
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn qwen4_hc_read(
        &self,
        stream: CuStream,
        mut p: Qwen4HcReadParams,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 {
            return Ok(());
        }
        let need = qwen4_hc_read_scratch_bytes(p.num_tokens, p.hidden_size, p.hc_lr, p.hc_count);
        if p.scratch == 0 || p.scratch_bytes < need {
            return Err(CudaError::InvalidArg(format!(
                "qwen4_hc_read scratch {} < required {}",
                p.scratch_bytes, need
            )));
        }
        let norm_fn = self.qwen4_hc_rms_norm_fn.ok_or_else(|| {
            CudaError::Unsupported("qwen4_hc_rms_norm requires SM120".to_string())
        })?;
        let align256 = |v: usize| -> usize { (v + 255) & !255 };
        let m = p.num_tokens as usize;
        let mut hc_dim = p.hc_count * p.hidden_size;
        let mut pdl = u32::from(p.enable_pdl);

        if p.num_tokens <= 16 {
            let mut cur = p.scratch;
            let mut xn = cur;
            cur += align256(m * (hc_dim as usize) * 4) as u64;
            let mut lo = cur;
            cur += align256(m * (p.hc_lr as usize) * 4) as u64;
            let mut split_part = cur;
            let mut zero_ptr: CuDevicePtr = 0;

            let mut n_args: [*mut c_void; 11] = [
                &mut p.r_streams as *mut CuDevicePtr as *mut c_void,
                &mut p.w_norm as *mut CuDevicePtr as *mut c_void,
                &mut zero_ptr as *mut CuDevicePtr as *mut c_void,
                &mut xn as *mut CuDevicePtr as *mut c_void,
                &mut zero_ptr as *mut CuDevicePtr as *mut c_void,
                &mut zero_ptr as *mut CuDevicePtr as *mut c_void,
                &mut p.num_tokens as *mut u32 as *mut c_void,
                &mut p.hidden_size as *mut u32 as *mut c_void,
                &mut p.hc_count as *mut u32 as *mut c_void,
                &mut p.eps as *mut f32 as *mut c_void,
                &mut pdl as *mut u32 as *mut c_void,
            ];
            unsafe {
                PdlLaunchConfig::new([p.hc_count, p.num_tokens, 1], [256, 1, 1], 0, p.enable_pdl)
                    .launch(&self.rt, norm_fn, stream, &mut n_args)?;
            }

            let up_fn = self.qwen4_hc_up_mix_decode_fn.ok_or_else(|| {
                CudaError::Unsupported("qwen4_hc_up_mix_decode requires SM120".to_string())
            })?;
            let mut total_rows = p.hc_lr + if p.inject_bf16 != 0 { p.hc_count } else { 0 };
            if hc_dim >= 1024
                && hc_dim.is_multiple_of(1024)
                && let Some(part_fn) = self.qwen4_hc_down_inject_splitk_part_fn
                && let Some(red_fn) = self.qwen4_hc_down_inject_splitk_reduce_fn
            {
                let mut p_args: [*mut c_void; 9] = [
                    &mut xn as *mut CuDevicePtr as *mut c_void,
                    &mut p.down_codes as *mut CuDevicePtr as *mut c_void,
                    &mut p.inject_bf16 as *mut CuDevicePtr as *mut c_void,
                    &mut split_part as *mut CuDevicePtr as *mut c_void,
                    &mut p.num_tokens as *mut u32 as *mut c_void,
                    &mut hc_dim as *mut u32 as *mut c_void,
                    &mut p.hc_lr as *mut u32 as *mut c_void,
                    &mut p.hc_count as *mut u32 as *mut c_void,
                    &mut pdl as *mut u32 as *mut c_void,
                ];
                unsafe {
                    PdlLaunchConfig::new([total_rows, 4, 1], [128, 1, 1], 0, p.enable_pdl).launch(
                        &self.rt,
                        part_fn,
                        stream,
                        &mut p_args,
                    )?;
                }
                let mut r_args: [*mut c_void; 9] = [
                    &mut split_part as *mut CuDevicePtr as *mut c_void,
                    &mut p.down_scales as *mut CuDevicePtr as *mut c_void,
                    &mut lo as *mut CuDevicePtr as *mut c_void,
                    &mut p.inject_scale_out as *mut CuDevicePtr as *mut c_void,
                    &mut p.num_tokens as *mut u32 as *mut c_void,
                    &mut total_rows as *mut u32 as *mut c_void,
                    &mut p.hc_lr as *mut u32 as *mut c_void,
                    &mut p.hc_count as *mut u32 as *mut c_void,
                    &mut pdl as *mut u32 as *mut c_void,
                ];
                unsafe {
                    PdlLaunchConfig::new(
                        [(total_rows * 16).div_ceil(256), 1, 1],
                        [256, 1, 1],
                        0,
                        p.enable_pdl,
                    )
                    .launch(&self.rt, red_fn, stream, &mut r_args)?;
                }
            } else {
                let dn_fn = self.qwen4_hc_down_inject_decode_fn.ok_or_else(|| {
                    CudaError::Unsupported("qwen4_hc_down_inject_decode requires SM120".to_string())
                })?;
                let mut d_args: [*mut c_void; 11] = [
                    &mut xn as *mut CuDevicePtr as *mut c_void,
                    &mut p.down_codes as *mut CuDevicePtr as *mut c_void,
                    &mut p.down_scales as *mut CuDevicePtr as *mut c_void,
                    &mut p.inject_bf16 as *mut CuDevicePtr as *mut c_void,
                    &mut lo as *mut CuDevicePtr as *mut c_void,
                    &mut p.inject_scale_out as *mut CuDevicePtr as *mut c_void,
                    &mut p.num_tokens as *mut u32 as *mut c_void,
                    &mut hc_dim as *mut u32 as *mut c_void,
                    &mut p.hc_lr as *mut u32 as *mut c_void,
                    &mut p.hc_count as *mut u32 as *mut c_void,
                    &mut pdl as *mut u32 as *mut c_void,
                ];
                unsafe {
                    PdlLaunchConfig::new(
                        [total_rows.div_ceil(2), 1, 1],
                        [256, 1, 1],
                        0,
                        p.enable_pdl,
                    )
                    .launch(&self.rt, dn_fn, stream, &mut d_args)?;
                }
            }

            let mut u_args: [*mut c_void; 10] = [
                &mut xn as *mut CuDevicePtr as *mut c_void,
                &mut lo as *mut CuDevicePtr as *mut c_void,
                &mut p.up_codes as *mut CuDevicePtr as *mut c_void,
                &mut p.up_scales as *mut CuDevicePtr as *mut c_void,
                &mut p.mixed_out as *mut CuDevicePtr as *mut c_void,
                &mut p.num_tokens as *mut u32 as *mut c_void,
                &mut p.hidden_size as *mut u32 as *mut c_void,
                &mut p.hc_lr as *mut u32 as *mut c_void,
                &mut p.hc_count as *mut u32 as *mut c_void,
                &mut pdl as *mut u32 as *mut c_void,
            ];
            unsafe {
                PdlLaunchConfig::new(
                    [p.hidden_size.div_ceil(8), 1, 1],
                    [128, 1, 1],
                    0,
                    p.enable_pdl,
                )
                .launch(&self.rt, up_fn, stream, &mut u_args)
            }
        } else {
            let mut cur = p.scratch;
            let mut xn_f16 = cur;
            cur += align256(m * (hc_dim as usize) * 2) as u64;
            let mut lo = cur;
            cur += align256(m * (p.hc_lr as usize) * 4) as u64;
            let mut inj_part = cur;
            cur += align256(m * (p.hc_count as usize) * (p.hc_count as usize) * 4) as u64;
            let mut split_part = cur;
            let mut zero_ptr: CuDevicePtr = 0;
            let want_inj = p.inject_bf16 != 0 && p.inject_scale_out != 0;
            let mut inj_w_arg = if want_inj { p.inject_bf16 } else { 0 };
            let mut inj_p_arg = if want_inj { inj_part } else { 0 };

            let mut n_args: [*mut c_void; 11] = [
                &mut p.r_streams as *mut CuDevicePtr as *mut c_void,
                &mut p.w_norm as *mut CuDevicePtr as *mut c_void,
                &mut inj_w_arg as *mut CuDevicePtr as *mut c_void,
                &mut zero_ptr as *mut CuDevicePtr as *mut c_void,
                &mut xn_f16 as *mut CuDevicePtr as *mut c_void,
                &mut inj_p_arg as *mut CuDevicePtr as *mut c_void,
                &mut p.num_tokens as *mut u32 as *mut c_void,
                &mut p.hidden_size as *mut u32 as *mut c_void,
                &mut p.hc_count as *mut u32 as *mut c_void,
                &mut p.eps as *mut f32 as *mut c_void,
                &mut pdl as *mut u32 as *mut c_void,
            ];
            unsafe {
                PdlLaunchConfig::new(
                    [p.hc_count, p.num_tokens.div_ceil(4), 1],
                    [256, 1, 1],
                    0,
                    p.enable_pdl,
                )
                .launch(&self.rt, norm_fn, stream, &mut n_args)?;
            }

            let up_fused_fn = self.qwen4_hc_fp8_up_fused_prefill_fn.ok_or_else(|| {
                CudaError::Unsupported("qwen4_hc_fp8_up_fused_prefill requires SM120".to_string())
            })?;
            let mut inv_hc = 1.0f32 / (p.hc_count as f32);
            let mut mode1 = 1u32;
            if hc_dim >= 512
                && hc_dim.is_multiple_of(512)
                && let Some(part_fn) = self.qwen4_hc_fp8_down_splitk_part_fn
                && let Some(red_fn) = self.qwen4_hc_fp8_down_splitk_reduce_fn
            {
                let mut p_args: [*mut c_void; 7] = [
                    &mut xn_f16 as *mut CuDevicePtr as *mut c_void,
                    &mut p.down_codes as *mut CuDevicePtr as *mut c_void,
                    &mut split_part as *mut CuDevicePtr as *mut c_void,
                    &mut p.num_tokens as *mut u32 as *mut c_void,
                    &mut p.hc_lr as *mut u32 as *mut c_void,
                    &mut hc_dim as *mut u32 as *mut c_void,
                    &mut pdl as *mut u32 as *mut c_void,
                ];
                unsafe {
                    PdlLaunchConfig::new(
                        [p.hc_lr.div_ceil(64), p.num_tokens.div_ceil(32), 8],
                        [128, 1, 1],
                        0,
                        p.enable_pdl,
                    )
                    .launch(&self.rt, part_fn, stream, &mut p_args)?;
                }
                let mut r_args: [*mut c_void; 8] = [
                    &mut split_part as *mut CuDevicePtr as *mut c_void,
                    &mut p.down_scales as *mut CuDevicePtr as *mut c_void,
                    &mut lo as *mut CuDevicePtr as *mut c_void,
                    &mut p.num_tokens as *mut u32 as *mut c_void,
                    &mut p.hc_lr as *mut u32 as *mut c_void,
                    &mut mode1 as *mut u32 as *mut c_void,
                    &mut inv_hc as *mut f32 as *mut c_void,
                    &mut pdl as *mut u32 as *mut c_void,
                ];
                unsafe {
                    PdlLaunchConfig::new(
                        [(p.num_tokens * p.hc_lr).div_ceil(256), 1, 1],
                        [256, 1, 1],
                        0,
                        p.enable_pdl,
                    )
                    .launch(&self.rt, red_fn, stream, &mut r_args)?;
                }
            } else {
                let (down_fn, down_tile_n, down_tile_m, down_block_x) = if p.hc_lr <= 64 {
                    (
                        self.qwen4_hc_fp8_down_gemm_bn16_fn.ok_or_else(|| {
                            CudaError::Unsupported(
                                "qwen4_hc_fp8_down_gemm_bn16 requires SM120".to_string(),
                            )
                        })?,
                        16u32,
                        32u32,
                        64u32,
                    )
                } else {
                    (
                        self.qwen4_hc_fp8_gemm_prefill_fn.ok_or_else(|| {
                            CudaError::Unsupported(
                                "qwen4_hc_fp8_gemm_prefill requires SM120".to_string(),
                            )
                        })?,
                        64u32,
                        64u32,
                        128u32,
                    )
                };
                let mut x_is_f16 = 1u32;
                let mut d_args: [*mut c_void; 11] = [
                    &mut xn_f16 as *mut CuDevicePtr as *mut c_void,
                    &mut x_is_f16 as *mut u32 as *mut c_void,
                    &mut p.down_codes as *mut CuDevicePtr as *mut c_void,
                    &mut p.down_scales as *mut CuDevicePtr as *mut c_void,
                    &mut lo as *mut CuDevicePtr as *mut c_void,
                    &mut p.num_tokens as *mut u32 as *mut c_void,
                    &mut p.hc_lr as *mut u32 as *mut c_void,
                    &mut hc_dim as *mut u32 as *mut c_void,
                    &mut mode1 as *mut u32 as *mut c_void,
                    &mut inv_hc as *mut f32 as *mut c_void,
                    &mut pdl as *mut u32 as *mut c_void,
                ];
                unsafe {
                    PdlLaunchConfig::new(
                        [
                            p.hc_lr.div_ceil(down_tile_n),
                            p.num_tokens.div_ceil(down_tile_m),
                            1,
                        ],
                        [down_block_x, 1, 1],
                        0,
                        p.enable_pdl,
                    )
                    .launch(&self.rt, down_fn, stream, &mut d_args)?;
                }
            }

            let mut u_args: [*mut c_void; 11] = [
                &mut lo as *mut CuDevicePtr as *mut c_void,
                &mut xn_f16 as *mut CuDevicePtr as *mut c_void,
                &mut p.up_codes as *mut CuDevicePtr as *mut c_void,
                &mut p.up_scales as *mut CuDevicePtr as *mut c_void,
                &mut p.mixed_out as *mut CuDevicePtr as *mut c_void,
                &mut p.num_tokens as *mut u32 as *mut c_void,
                &mut p.hidden_size as *mut u32 as *mut c_void,
                &mut p.hc_lr as *mut u32 as *mut c_void,
                &mut p.hc_count as *mut u32 as *mut c_void,
                &mut inv_hc as *mut f32 as *mut c_void,
                &mut pdl as *mut u32 as *mut c_void,
            ];
            unsafe {
                PdlLaunchConfig::new(
                    [p.hidden_size.div_ceil(64), p.num_tokens.div_ceil(64), 1],
                    [128, 1, 1],
                    0,
                    p.enable_pdl,
                )
                .launch(&self.rt, up_fused_fn, stream, &mut u_args)?;
            }

            if want_inj {
                let isc_fn = self.qwen4_hc_inject_scale_prefill_fn.ok_or_else(|| {
                    CudaError::Unsupported(
                        "qwen4_hc_inject_scale_prefill requires SM120".to_string(),
                    )
                })?;
                let mut total_elems = p.num_tokens * p.hc_count;
                let mut i_args: [*mut c_void; 6] = [
                    &mut inj_part as *mut CuDevicePtr as *mut c_void,
                    &mut p.inject_scale_out as *mut CuDevicePtr as *mut c_void,
                    &mut total_elems as *mut u32 as *mut c_void,
                    &mut p.hc_count as *mut u32 as *mut c_void,
                    &mut inv_hc as *mut f32 as *mut c_void,
                    &mut pdl as *mut u32 as *mut c_void,
                ];
                unsafe {
                    PdlLaunchConfig::new(
                        [total_elems.div_ceil(256), 1, 1],
                        [256, 1, 1],
                        0,
                        p.enable_pdl,
                    )
                    .launch(&self.rt, isc_fn, stream, &mut i_args)?;
                }
            }
            Ok(())
        }
    }

    pub fn qwen4_hc_write_abl(
        &self,
        stream: CuStream,
        mut p: Qwen4HcWriteAblParams,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 {
            return Ok(());
        }
        let mut in_bf16 = match p.in_dtype {
            DType::Bf16 => 1u32,
            DType::F32 => 0u32,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "qwen4_hc_write_abl unsupported in_dtype {other:?}"
                )));
            }
        };
        let func = self.qwen4_hc_write_abl_fn.ok_or_else(|| {
            CudaError::Unsupported("qwen4_hc_write_abl requires SM120".to_string())
        })?;
        let mut pdl = u32::from(p.enable_pdl);
        let mut args: [*mut c_void; 12] = [
            &mut p.block_in as *mut CuDevicePtr as *mut c_void,
            &mut in_bf16 as *mut u32 as *mut c_void,
            &mut p.abl_slot as *mut CuDevicePtr as *mut c_void,
            &mut p.abl_layer as *mut u32 as *mut c_void,
            &mut p.abl_site as *mut u32 as *mut c_void,
            &mut p.abl_scale_override as *mut f32 as *mut c_void,
            &mut p.inject_scale as *mut CuDevicePtr as *mut c_void,
            &mut p.r_streams as *mut CuDevicePtr as *mut c_void,
            &mut p.num_tokens as *mut u32 as *mut c_void,
            &mut p.hidden_size as *mut u32 as *mut c_void,
            &mut p.hc_count as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([p.num_tokens, 1, 1], [256, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn qwen4_ple_ngram_gather(
        &self,
        stream: CuStream,
        mut p: Qwen4PleNgramGatherParams,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 {
            return Ok(());
        }
        let func = self.qwen4_ple_ngram_gather_iq4nl_fn.ok_or_else(|| {
            CudaError::Unsupported("qwen4_ple_ngram_gather_iq4nl requires SM120".to_string())
        })?;
        let split_advance = p.advance_prev && p.num_tokens > 1 && p.prev_tokens != 0;
        let mut adv = if split_advance {
            0u32
        } else {
            u32::from(p.advance_prev)
        };
        let mut pdl = u32::from(p.enable_pdl);
        let mut args: [*mut c_void; 14] = [
            &mut p.ple_table as *mut CuDevicePtr as *mut c_void,
            &mut p.token_ids as *mut CuDevicePtr as *mut c_void,
            &mut p.prev_tokens as *mut CuDevicePtr as *mut c_void,
            &mut p.multipliers as *mut CuDevicePtr as *mut c_void,
            &mut p.head_vocab_sizes as *mut CuDevicePtr as *mut c_void,
            &mut p.head_offsets as *mut CuDevicePtr as *mut c_void,
            &mut p.out_ple_emb as *mut CuDevicePtr as *mut c_void,
            &mut p.token_offset as *mut u32 as *mut c_void,
            &mut p.num_tokens as *mut u32 as *mut c_void,
            &mut p.ple_head_dim as *mut u32 as *mut c_void,
            &mut p.ple_num_heads as *mut u32 as *mut c_void,
            &mut p.ple_eos_id as *mut i32 as *mut c_void,
            &mut adv as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([p.num_tokens, 1, 1], [256, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, func, stream, &mut args)? };
        if split_advance {
            let mut adv2 = 2u32;
            let mut args2: [*mut c_void; 14] = [
                &mut p.ple_table as *mut CuDevicePtr as *mut c_void,
                &mut p.token_ids as *mut CuDevicePtr as *mut c_void,
                &mut p.prev_tokens as *mut CuDevicePtr as *mut c_void,
                &mut p.multipliers as *mut CuDevicePtr as *mut c_void,
                &mut p.head_vocab_sizes as *mut CuDevicePtr as *mut c_void,
                &mut p.head_offsets as *mut CuDevicePtr as *mut c_void,
                &mut p.out_ple_emb as *mut CuDevicePtr as *mut c_void,
                &mut p.token_offset as *mut u32 as *mut c_void,
                &mut p.num_tokens as *mut u32 as *mut c_void,
                &mut p.ple_head_dim as *mut u32 as *mut c_void,
                &mut p.ple_num_heads as *mut u32 as *mut c_void,
                &mut p.ple_eos_id as *mut i32 as *mut c_void,
                &mut adv2 as *mut u32 as *mut c_void,
                &mut pdl as *mut u32 as *mut c_void,
            ];
            let cfg2 = PdlLaunchConfig::new([1, 1, 1], [32, 1, 1], 0, p.enable_pdl);
            unsafe { cfg2.launch(&self.rt, func, stream, &mut args2)? };
        }
        Ok(())
    }

    pub fn qwen4_ple_gate_conv(
        &self,
        stream: CuStream,
        mut p: Qwen4PleGateConvParams,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 {
            return Ok(());
        }
        let func = self.qwen4_ple_gate_conv_add_fn.ok_or_else(|| {
            CudaError::Unsupported("qwen4_ple_gate_conv_add requires SM120".to_string())
        })?;
        let mut pdl = u32::from(p.enable_pdl);
        let mut args: [*mut c_void; 14] = [
            &mut p.ple_key_proj as *mut CuDevicePtr as *mut c_void,
            &mut p.ple_val_proj as *mut CuDevicePtr as *mut c_void,
            &mut p.norm_key_w as *mut CuDevicePtr as *mut c_void,
            &mut p.norm_query_w as *mut CuDevicePtr as *mut c_void,
            &mut p.norm_conv_w as *mut CuDevicePtr as *mut c_void,
            &mut p.conv1d_f16 as *mut CuDevicePtr as *mut c_void,
            &mut p.ple_hist as *mut CuDevicePtr as *mut c_void,
            &mut p.r_streams as *mut CuDevicePtr as *mut c_void,
            &mut p.norm_seq_scratch as *mut CuDevicePtr as *mut c_void,
            &mut p.num_tokens as *mut u32 as *mut c_void,
            &mut p.hidden_size as *mut u32 as *mut c_void,
            &mut p.hc_count as *mut u32 as *mut c_void,
            &mut p.eps as *mut f32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([p.hc_count, 1, 1], [256, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn qwen4_gdn_conv_prep(
        &self,
        stream: CuStream,
        mut p: Qwen4GdnConvPrepParams,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 || p.conv_channels == 0 {
            return Ok(());
        }
        let mut pdl = u32::from(p.enable_pdl);
        if p.num_tokens <= 4 {
            let func = self.qwen4_gdn_conv_l2_prep_fn.ok_or_else(|| {
                CudaError::Unsupported("qwen4_gdn_conv_l2_prep requires SM120".to_string())
            })?;
            let mut args: [*mut c_void; 10] = [
                &mut p.qkv_in as *mut CuDevicePtr as *mut c_void,
                &mut p.qkv_stride as *mut u32 as *mut c_void,
                &mut p.conv_w as *mut CuDevicePtr as *mut c_void,
                &mut p.conv_hist as *mut CuDevicePtr as *mut c_void,
                &mut p.conv_out as *mut CuDevicePtr as *mut c_void,
                &mut p.num_tokens as *mut u32 as *mut c_void,
                &mut p.conv_channels as *mut u32 as *mut c_void,
                &mut p.qk_heads_total as *mut u32 as *mut c_void,
                &mut p.eps as *mut f32 as *mut c_void,
                &mut pdl as *mut u32 as *mut c_void,
            ];
            let cfg = PdlLaunchConfig::new(
                [p.conv_channels.div_ceil(128), 1, 1],
                [128, 1, 1],
                0,
                p.enable_pdl,
            );
            unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
        } else {
            let par_fn = self.qwen4_gdn_conv_l2_parallel_fn.ok_or_else(|| {
                CudaError::Unsupported("qwen4_gdn_conv_l2_parallel requires SM120".to_string())
            })?;
            let save_fn = self.qwen4_gdn_conv_save_hist_fn.ok_or_else(|| {
                CudaError::Unsupported("qwen4_gdn_conv_save_hist requires SM120".to_string())
            })?;
            let mut args: [*mut c_void; 10] = [
                &mut p.qkv_in as *mut CuDevicePtr as *mut c_void,
                &mut p.qkv_stride as *mut u32 as *mut c_void,
                &mut p.conv_w as *mut CuDevicePtr as *mut c_void,
                &mut p.conv_hist as *mut CuDevicePtr as *mut c_void,
                &mut p.conv_out as *mut CuDevicePtr as *mut c_void,
                &mut p.num_tokens as *mut u32 as *mut c_void,
                &mut p.conv_channels as *mut u32 as *mut c_void,
                &mut p.qk_heads_total as *mut u32 as *mut c_void,
                &mut p.eps as *mut f32 as *mut c_void,
                &mut pdl as *mut u32 as *mut c_void,
            ];
            unsafe {
                PdlLaunchConfig::new(
                    [p.conv_channels.div_ceil(128), p.num_tokens.div_ceil(32), 1],
                    [128, 1, 1],
                    0,
                    p.enable_pdl,
                )
                .launch(&self.rt, par_fn, stream, &mut args)?;
            }
            let mut s_args: [*mut c_void; 6] = [
                &mut p.qkv_in as *mut CuDevicePtr as *mut c_void,
                &mut p.qkv_stride as *mut u32 as *mut c_void,
                &mut p.conv_hist as *mut CuDevicePtr as *mut c_void,
                &mut p.num_tokens as *mut u32 as *mut c_void,
                &mut p.conv_channels as *mut u32 as *mut c_void,
                &mut pdl as *mut u32 as *mut c_void,
            ];
            unsafe {
                PdlLaunchConfig::new(
                    [p.conv_channels.div_ceil(128), 1, 1],
                    [128, 1, 1],
                    0,
                    p.enable_pdl,
                )
                .launch(&self.rt, save_fn, stream, &mut s_args)
            }
        }
    }

    pub fn qwen4_gdn_alpha_beta(
        &self,
        stream: CuStream,
        mut p: Qwen4GdnAlphaBetaParams,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 || p.num_v_heads == 0 {
            return Ok(());
        }
        let mut x_bf16 = match p.x_dtype {
            DType::Bf16 => 1u32,
            DType::F32 => 0u32,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "qwen4_gdn_alpha_beta unsupported x_dtype {other:?}"
                )));
            }
        };
        let mut pdl = u32::from(p.enable_pdl);
        let mut args: [*mut c_void; 12] = [
            &mut p.x as *mut CuDevicePtr as *mut c_void,
            &mut x_bf16 as *mut u32 as *mut c_void,
            &mut p.w_alpha as *mut CuDevicePtr as *mut c_void,
            &mut p.w_beta as *mut CuDevicePtr as *mut c_void,
            &mut p.dt_bias as *mut CuDevicePtr as *mut c_void,
            &mut p.ssm_a as *mut CuDevicePtr as *mut c_void,
            &mut p.gate_out as *mut CuDevicePtr as *mut c_void,
            &mut p.beta_out as *mut CuDevicePtr as *mut c_void,
            &mut p.num_tokens as *mut u32 as *mut c_void,
            &mut p.hidden_size as *mut u32 as *mut c_void,
            &mut p.num_v_heads as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        if p.num_tokens > 16
            && p.hidden_size.is_multiple_of(64)
            && (p.x & 15) == 0
            && (p.w_alpha & 7) == 0
            && (p.w_beta & 7) == 0
        {
            let func = self.qwen4_gdn_alpha_beta_prefill_fn.ok_or_else(|| {
                CudaError::Unsupported("qwen4_gdn_alpha_beta_prefill requires SM120".to_string())
            })?;
            let cfg = PdlLaunchConfig::new(
                [
                    (2 * p.num_v_heads).div_ceil(64),
                    p.num_tokens.div_ceil(64),
                    1,
                ],
                [128, 1, 1],
                0,
                p.enable_pdl,
            );
            return unsafe { cfg.launch(&self.rt, func, stream, &mut args) };
        }
        let func = self.qwen4_gdn_alpha_beta_fn.ok_or_else(|| {
            CudaError::Unsupported("qwen4_gdn_alpha_beta requires SM120".to_string())
        })?;
        let cfg = PdlLaunchConfig::new(
            [
                (2 * p.num_v_heads).div_ceil(2),
                p.num_tokens.div_ceil(16),
                1,
            ],
            [128, 1, 1],
            0,
            p.enable_pdl,
        );
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn qwen4_gdn_scan(
        &self,
        stream: CuStream,
        mut p: Qwen4GdnScanParams,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 || p.num_v_heads == 0 {
            return Ok(());
        }
        let (scan_fn, scan_grid_y) = if p.num_tokens > 16 {
            (
                self.qwen4_gdn_scan_prefill_fn.ok_or_else(|| {
                    CudaError::Unsupported("qwen4_gdn_scan_prefill requires SM120".to_string())
                })?,
                32u32,
            )
        } else {
            (
                self.qwen4_gdn_scan_col8_fn.ok_or_else(|| {
                    CudaError::Unsupported("qwen4_gdn_scan_col8 requires SM120".to_string())
                })?,
                8u32,
            )
        };
        let mut pdl = u32::from(p.enable_pdl);
        let mut args: [*mut c_void; 9] = [
            &mut p.conv_qkv as *mut CuDevicePtr as *mut c_void,
            &mut p.gate_in as *mut CuDevicePtr as *mut c_void,
            &mut p.beta_in as *mut CuDevicePtr as *mut c_void,
            &mut p.s_state as *mut CuDevicePtr as *mut c_void,
            &mut p.y_out as *mut CuDevicePtr as *mut c_void,
            &mut p.num_tokens as *mut u32 as *mut c_void,
            &mut p.num_k_heads as *mut u32 as *mut c_void,
            &mut p.num_v_heads as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        unsafe {
            PdlLaunchConfig::new([p.num_v_heads, scan_grid_y, 1], [64, 1, 1], 0, p.enable_pdl)
                .launch(&self.rt, scan_fn, stream, &mut args)?;
        }
        if p.y_out != 0 && p.z_in != 0 {
            let gate_fn = self.qwen4_gdn_rms_gate_fn.ok_or_else(|| {
                CudaError::Unsupported("qwen4_gdn_rms_gate requires SM120".to_string())
            })?;
            let mut g_args: [*mut c_void; 9] = [
                &mut p.z_in as *mut CuDevicePtr as *mut c_void,
                &mut p.z_offset as *mut u32 as *mut c_void,
                &mut p.z_stride as *mut u32 as *mut c_void,
                &mut p.ssm_norm_w as *mut CuDevicePtr as *mut c_void,
                &mut p.y_out as *mut CuDevicePtr as *mut c_void,
                &mut p.num_tokens as *mut u32 as *mut c_void,
                &mut p.num_v_heads as *mut u32 as *mut c_void,
                &mut p.eps as *mut f32 as *mut c_void,
                &mut pdl as *mut u32 as *mut c_void,
            ];
            unsafe {
                PdlLaunchConfig::new(
                    [p.num_v_heads, p.num_tokens.div_ceil(32), 1],
                    [128, 1, 1],
                    0,
                    p.enable_pdl,
                )
                .launch(&self.rt, gate_fn, stream, &mut g_args)?;
            }
        }
        Ok(())
    }

    pub fn qwen4_qsa_prep_kv_append(
        &self,
        stream: CuStream,
        mut p: Qwen4QsaPrepKvAppendParams,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 || (p.num_q_heads + p.num_kv_heads) == 0 {
            return Ok(());
        }
        let func = self.qwen4_qsa_prep_kv_append_fn.ok_or_else(|| {
            CudaError::Unsupported("qwen4_qsa_prep_kv_append requires SM120".to_string())
        })?;
        let mut pdl = u32::from(p.enable_pdl);
        let mut args: [*mut c_void; 21] = [
            &mut p.qkv_in as *mut CuDevicePtr as *mut c_void,
            &mut p.q_offset as *mut u32 as *mut c_void,
            &mut p.k_offset as *mut u32 as *mut c_void,
            &mut p.v_offset as *mut u32 as *mut c_void,
            &mut p.row_stride as *mut u32 as *mut c_void,
            &mut p.q_norm_w as *mut CuDevicePtr as *mut c_void,
            &mut p.k_norm_w as *mut CuDevicePtr as *mut c_void,
            &mut p.positions_dev as *mut CuDevicePtr as *mut c_void,
            &mut p.mrope_pos3_dev as *mut CuDevicePtr as *mut c_void,
            &mut p.q_rot_bf16 as *mut CuDevicePtr as *mut c_void,
            &mut p.q_gate_bf16 as *mut CuDevicePtr as *mut c_void,
            &mut p.k_cache as *mut CuDevicePtr as *mut c_void,
            &mut p.v_cache as *mut CuDevicePtr as *mut c_void,
            &mut p.num_tokens as *mut u32 as *mut c_void,
            &mut p.num_q_heads as *mut u32 as *mut c_void,
            &mut p.num_kv_heads as *mut u32 as *mut c_void,
            &mut p.start_pos as *mut u32 as *mut c_void,
            &mut p.kv_cell_stride as *mut u64 as *mut c_void,
            &mut p.eps as *mut f32 as *mut c_void,
            &mut p.rope_theta as *mut f32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new(
            [p.num_tokens, p.num_q_heads + p.num_kv_heads, 1],
            [256, 1, 1],
            0,
            p.enable_pdl,
        );
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn qwen4_qsa_indexer_prep(
        &self,
        stream: CuStream,
        mut p: Qwen4QsaIndexerPrepParams,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 {
            return Ok(());
        }
        let func = self.qwen4_qsa_indexer_prep_and_pool4_fn.ok_or_else(|| {
            CudaError::Unsupported("qwen4_qsa_indexer_prep_and_pool4 requires SM120".to_string())
        })?;
        let mut pdl = u32::from(p.enable_pdl);
        let mut args: [*mut c_void; 17] = [
            &mut p.qkv_in as *mut CuDevicePtr as *mut c_void,
            &mut p.idx_q_offset as *mut u32 as *mut c_void,
            &mut p.idx_k_offset as *mut u32 as *mut c_void,
            &mut p.row_stride as *mut u32 as *mut c_void,
            &mut p.idx_q_norm_w as *mut CuDevicePtr as *mut c_void,
            &mut p.idx_k_norm_w as *mut CuDevicePtr as *mut c_void,
            &mut p.positions_dev as *mut CuDevicePtr as *mut c_void,
            &mut p.mrope_pos3_dev as *mut CuDevicePtr as *mut c_void,
            &mut p.idx_tail_raw as *mut CuDevicePtr as *mut c_void,
            &mut p.idx_pooled_k as *mut CuDevicePtr as *mut c_void,
            &mut p.idx_q_rot_out as *mut CuDevicePtr as *mut c_void,
            &mut p.num_tokens as *mut u32 as *mut c_void,
            &mut p.idx_heads as *mut u32 as *mut c_void,
            &mut p.start_pos as *mut u32 as *mut c_void,
            &mut p.eps as *mut f32 as *mut c_void,
            &mut p.rope_theta as *mut f32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new(
            [p.num_tokens * p.idx_heads + 1, 1, 1],
            [128, 1, 1],
            0,
            p.enable_pdl,
        );
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn qwen4_qsa_indexer_select(
        &self,
        stream: CuStream,
        mut p: Qwen4QsaIndexerSelectParams,
    ) -> Result<(), CudaError> {
        if p.num_queries == 0 {
            return Ok(());
        }
        let sel_fn = self.qwen4_qsa_select_top_blocks_fn.ok_or_else(|| {
            CudaError::Unsupported("qwen4_qsa_select_top_blocks requires SM120".to_string())
        })?;
        let mut pdl = u32::from(p.enable_pdl);
        let grid_x_q2 = p.max_blocks_stride.max(1).div_ceil(8);
        let grid_x_q16 = p.max_blocks_stride.max(1).div_ceil(64);
        let mut sc_args: [*mut c_void; 9] = [
            &mut p.idx_q_rot as *mut CuDevicePtr as *mut c_void,
            &mut p.idx_pooled_k as *mut CuDevicePtr as *mut c_void,
            &mut p.positions_dev as *mut CuDevicePtr as *mut c_void,
            &mut p.block_scores_scratch as *mut CuDevicePtr as *mut c_void,
            &mut p.num_queries as *mut u32 as *mut c_void,
            &mut p.idx_heads as *mut u32 as *mut c_void,
            &mut p.start_pos as *mut u32 as *mut c_void,
            &mut p.max_blocks_stride as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        if p.num_queries <= 2 {
            let sc_fn = self.qwen4_qsa_indexer_block_scores_fn.ok_or_else(|| {
                CudaError::Unsupported("qwen4_qsa_indexer_block_scores requires SM120".to_string())
            })?;
            unsafe {
                PdlLaunchConfig::new([grid_x_q2, p.num_queries, 1], [256, 1, 1], 0, p.enable_pdl)
                    .launch(&self.rt, sc_fn, stream, &mut sc_args)?;
            }
        } else {
            let sc_fn = self.qwen4_qsa_indexer_block_scores_q16_fn.ok_or_else(|| {
                CudaError::Unsupported(
                    "qwen4_qsa_indexer_block_scores_q16 requires SM120".to_string(),
                )
            })?;
            unsafe {
                PdlLaunchConfig::new(
                    [grid_x_q16, p.num_queries.div_ceil(16), 1],
                    [256, 1, 1],
                    0,
                    p.enable_pdl,
                )
                .launch(&self.rt, sc_fn, stream, &mut sc_args)?;
            }
        }

        let mut sel_args: [*mut c_void; 10] = [
            &mut p.block_scores_scratch as *mut CuDevicePtr as *mut c_void,
            &mut p.positions_dev as *mut CuDevicePtr as *mut c_void,
            &mut p.sel_cells_out as *mut CuDevicePtr as *mut c_void,
            &mut p.sel_counts_out as *mut CuDevicePtr as *mut c_void,
            &mut p.num_queries as *mut u32 as *mut c_void,
            &mut p.start_pos as *mut u32 as *mut c_void,
            &mut p.max_blocks_stride as *mut u32 as *mut c_void,
            &mut p.top_k_cells as *mut u32 as *mut c_void,
            &mut p.sel_stride as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        unsafe {
            PdlLaunchConfig::new([p.num_queries, 1, 1], [256, 1, 1], 0, p.enable_pdl).launch(
                &self.rt,
                sel_fn,
                stream,
                &mut sel_args,
            )
        }
    }

    pub fn qwen4_qsa_indexed_attn(
        &self,
        stream: CuStream,
        mut p: Qwen4QsaIndexedAttnParams,
    ) -> Result<(), CudaError> {
        if p.num_queries == 0 || p.num_q_heads == 0 || p.num_kv_heads == 0 {
            return Ok(());
        }
        let mut out_bf16 = match p.out_dtype {
            DType::Bf16 => 1u32,
            DType::F32 => 0u32,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "qwen4_qsa_indexed_attn unsupported out_dtype {other:?}"
                )));
            }
        };
        let func = self.qwen4_qsa_indexed_int8_attn_256_fn.ok_or_else(|| {
            CudaError::Unsupported("qwen4_qsa_indexed_int8_attn_256 requires SM120".to_string())
        })?;
        let mut pdl = u32::from(p.enable_pdl);
        let mut args: [*mut c_void; 15] = [
            &mut p.q_bf16 as *mut CuDevicePtr as *mut c_void,
            &mut p.gate_bf16 as *mut CuDevicePtr as *mut c_void,
            &mut p.k_cache as *mut CuDevicePtr as *mut c_void,
            &mut p.v_cache as *mut CuDevicePtr as *mut c_void,
            &mut p.sel_cells as *mut CuDevicePtr as *mut c_void,
            &mut p.sel_counts as *mut CuDevicePtr as *mut c_void,
            &mut p.out as *mut CuDevicePtr as *mut c_void,
            &mut out_bf16 as *mut u32 as *mut c_void,
            &mut p.num_queries as *mut u32 as *mut c_void,
            &mut p.num_q_heads as *mut u32 as *mut c_void,
            &mut p.num_kv_heads as *mut u32 as *mut c_void,
            &mut p.kv_cell_stride as *mut u64 as *mut c_void,
            &mut p.sel_stride as *mut u32 as *mut c_void,
            &mut p.scale as *mut f32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new(
            [1, p.num_kv_heads, p.num_queries],
            [128, 1, 1],
            0,
            p.enable_pdl,
        );
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn qwen4_logprob_topk16(
        &self,
        stream: CuStream,
        mut p: Qwen4LogprobTopkParams,
    ) -> Result<(), CudaError> {
        if p.num_rows == 0 || p.vocab_size == 0 {
            return Ok(());
        }
        let mut pdl = u32::from(p.enable_pdl);
        let part_need = (p.num_rows as usize) * 64 * 34 * 4;
        if p.scratch != 0
            && p.scratch_bytes >= part_need
            && p.vocab_size >= 1024
            && p.vocab_size <= 262_144
        {
            let part_fn = self.qwen4_logprob_topk16_part_fn.ok_or_else(|| {
                CudaError::Unsupported("qwen4_logprob_topk16_part requires SM120".to_string())
            })?;
            let red_fn = self.qwen4_logprob_topk16_reduce_fn.ok_or_else(|| {
                CudaError::Unsupported("qwen4_logprob_topk16_reduce requires SM120".to_string())
            })?;
            let mut p_args: [*mut c_void; 6] = [
                &mut p.logits as *mut CuDevicePtr as *mut c_void,
                &mut p.scratch as *mut CuDevicePtr as *mut c_void,
                &mut p.num_rows as *mut u32 as *mut c_void,
                &mut p.vocab_size as *mut u32 as *mut c_void,
                &mut p.top_k as *mut u32 as *mut c_void,
                &mut pdl as *mut u32 as *mut c_void,
            ];
            unsafe {
                PdlLaunchConfig::new([64, p.num_rows, 1], [256, 1, 1], 0, p.enable_pdl).launch(
                    &self.rt,
                    part_fn,
                    stream,
                    &mut p_args,
                )?;
            }
            let mut r_args: [*mut c_void; 6] = [
                &mut p.scratch as *mut CuDevicePtr as *mut c_void,
                &mut p.lp_rows_out as *mut CuDevicePtr as *mut c_void,
                &mut p.num_rows as *mut u32 as *mut c_void,
                &mut p.top_k as *mut u32 as *mut c_void,
                &mut p.lp_stride as *mut u32 as *mut c_void,
                &mut pdl as *mut u32 as *mut c_void,
            ];
            return unsafe {
                PdlLaunchConfig::new([p.num_rows, 1, 1], [64, 1, 1], 0, p.enable_pdl).launch(
                    &self.rt,
                    red_fn,
                    stream,
                    &mut r_args,
                )
            };
        }
        let func = self.qwen4_logprob_topk16_fn.ok_or_else(|| {
            CudaError::Unsupported("qwen4_logprob_topk16 requires SM120".to_string())
        })?;
        let mut args: [*mut c_void; 7] = [
            &mut p.logits as *mut CuDevicePtr as *mut c_void,
            &mut p.lp_rows_out as *mut CuDevicePtr as *mut c_void,
            &mut p.num_rows as *mut u32 as *mut c_void,
            &mut p.vocab_size as *mut u32 as *mut c_void,
            &mut p.top_k as *mut u32 as *mut c_void,
            &mut p.lp_stride as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([p.num_rows, 1, 1], [256, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn qwen4_dflash2_candidate_path(
        &self,
        stream: CuStream,
        mut p: Qwen4DFlash2CandidatePathParams,
    ) -> Result<(), CudaError> {
        if p.num_draft == 0 {
            return Ok(());
        }
        let func = self.qwen4_dflash2_candidate_path_fn.ok_or_else(|| {
            CudaError::Unsupported("qwen4_dflash2_candidate_path requires SM120".to_string())
        })?;
        let mut pdl = u32::from(p.enable_pdl);
        let mut args: [*mut c_void; 13] = [
            &mut p.lp_rows as *mut CuDevicePtr as *mut c_void,
            &mut p.lp_stride as *mut u32 as *mut c_void,
            &mut p.top_k as *mut u32 as *mut c_void,
            &mut p.h_proj as *mut CuDevicePtr as *mut c_void,
            &mut p.pred_codebook as *mut CuDevicePtr as *mut c_void,
            &mut p.succ_codebook as *mut CuDevicePtr as *mut c_void,
            &mut p.rank as *mut u32 as *mut c_void,
            &mut p.anchor_dev as *mut CuDevicePtr as *mut c_void,
            &mut p.default_anchor as *mut u32 as *mut c_void,
            &mut p.num_draft as *mut u32 as *mut c_void,
            &mut p.out_ids as *mut CuDevicePtr as *mut c_void,
            &mut p.out_conf as *mut CuDevicePtr as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([1, 1, 1], [256, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn l2_discard_range(
        &self,
        stream: CuStream,
        mut ptr: CuDevicePtr,
        bytes: usize,
        enable_pdl: bool,
    ) -> Result<(), CudaError> {
        if ptr == 0 || bytes < 128 {
            return Ok(());
        }
        let mut bytes_u64 = bytes as u64;
        let mut pdl = self.rt.pdl_arg(enable_pdl);
        let lines = (bytes / 128) as u32;
        let grid_x = lines.div_ceil(256).clamp(1, 32);
        let mut args: [*mut c_void; 3] = [
            &mut ptr as *mut CuDevicePtr as *mut c_void,
            &mut bytes_u64 as *mut u64 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([grid_x, 1, 1], [256, 1, 1], 0, pdl != 0);
        unsafe { cfg.launch(&self.rt, self.l2_discard_fn, stream, &mut args) }
    }

    pub fn mxfp8_quantize_x_q8_1(
        &self,
        stream: CuStream,
        mut x_f32: CuDevicePtr,
        mut out_q8_1: CuDevicePtr,
        mut rows: u32,
        mut cols: u32,
        enable_pdl: bool,
    ) -> Result<(), CudaError> {
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        if !cols.is_multiple_of(32) {
            return Err(CudaError::InvalidArg(format!(
                "mxfp8_quantize_x_q8_1 cols={} must be multiple of 32",
                cols
            )));
        }
        if x_f32 == 0 || out_q8_1 == 0 {
            return Err(CudaError::InvalidArg(
                "mxfp8_quantize_x_q8_1 null pointer".to_string(),
            ));
        }
        let n_blocks = cols / 32;
        let mut pdl = self.rt.pdl_arg(enable_pdl);
        let mut args: [*mut c_void; 5] = [
            &mut x_f32 as *mut CuDevicePtr as *mut c_void,
            &mut out_q8_1 as *mut CuDevicePtr as *mut c_void,
            &mut rows as *mut u32 as *mut c_void,
            &mut cols as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new(
            [n_blocks.div_ceil(8).max(1), rows, 1],
            [256, 1, 1],
            0,
            pdl != 0,
        );
        unsafe { cfg.launch(&self.rt, self.mxfp8_quantize_x_q8_1_fn, stream, &mut args) }
    }

    pub fn mxfp8_decode_gemv_q8_1(
        &self,
        stream: CuStream,
        mut p: MxFp8DecodeGemvQ81Params,
    ) -> Result<(), CudaError> {
        if p.m == 0 || p.n == 0 || p.k == 0 {
            return Ok(());
        }
        if !p.k.is_multiple_of(128) || !p.n.is_multiple_of(16) {
            return Err(CudaError::InvalidArg(format!(
                "mxfp8_decode_gemv_q8_1 K={} must be mult of 128 and N={} mult of 16",
                p.k, p.n
            )));
        }
        if p.w == 0 || p.y == 0 {
            return Err(CudaError::InvalidArg(
                "mxfp8_decode_gemv_q8_1 null weight or output pointer".to_string(),
            ));
        }
        if !self.rt.caps().fp8_tc && p.paired_weights && p.x_f32 != 0 {
            return self.mxfp8_pair_decode_gemv_f32(
                stream,
                p.x_f32,
                p.w,
                p.y,
                p.ld_y,
                p.m,
                p.n,
                p.k,
                p.enable_pdl,
            );
        }
        let mut x_q8 = if p.x_q8_1 != 0 {
            p.x_q8_1
        } else if p.x_f32 != 0 && p.q8_scratch != 0 {
            self.mxfp8_quantize_x_q8_1(stream, p.x_f32, p.q8_scratch, p.m, p.k, p.enable_pdl)?;
            p.q8_scratch
        } else {
            return Err(CudaError::InvalidArg(
                "mxfp8_decode_gemv_q8_1 requires x_q8_1 or (x_f32 + q8_scratch)".to_string(),
            ));
        };

        let mut ld_y = if p.ld_y == 0 { p.n as u64 } else { p.ld_y };
        let nb = p.k / 32;
        let y_tiles = p.m.div_ceil(8);
        let row_blocks = p.n / 16;
        let blocks = row_blocks * y_tiles;
        let sms = (self.rt.info.sm_count as u32).max(1);
        let narrow_32w = y_tiles == 1 && nb >= 128 && blocks <= sms / 4;
        let wide_32w = y_tiles <= 2 && nb >= 128 && blocks <= sms;
        let mid_16w = y_tiles <= 2
            && ((blocks <= 2 * sms && nb >= 48)
                || nb >= 96
                || (blocks <= 3 * sms && p.n == 3072 && p.k == 1536));

        let (func_opt, grid_x, threads) = if p.paired_weights {
            if wide_32w {
                (
                    self.mxfp8_decode_gemv_q8_1_paired_w32_r16_fn,
                    row_blocks,
                    1024u32,
                )
            } else if mid_16w {
                (
                    self.mxfp8_decode_gemv_q8_1_paired_w16_r16_fn,
                    row_blocks,
                    512u32,
                )
            } else {
                (
                    self.mxfp8_decode_gemv_q8_1_paired_w8_r16_fn,
                    row_blocks,
                    256u32,
                )
            }
        } else if narrow_32w {
            (self.mxfp8_decode_gemv_q8_1_w32_r8_fn, p.n / 8, 1024u32)
        } else if wide_32w {
            (self.mxfp8_decode_gemv_q8_1_w32_r16_fn, row_blocks, 1024u32)
        } else if mid_16w
            && y_tiles == 1
            && p.n == 3072
            && (p.k == 12288 || ((p.k == 4096 || p.k == 6144) && p.m <= 4))
        {
            (self.mxfp8_decode_gemv_q8_1_w16_r8_fn, p.n / 8, 512u32)
        } else if mid_16w {
            (self.mxfp8_decode_gemv_q8_1_w16_r16_fn, row_blocks, 512u32)
        } else {
            (self.mxfp8_decode_gemv_q8_1_w8_r16_fn, row_blocks, 256u32)
        };
        let func = func_opt.ok_or_else(|| {
            CudaError::Unsupported("mxfp8_decode_gemv_q8_1 unavailable".to_string())
        })?;
        let use_pdl = p.enable_pdl && self.rt.caps().pdl;
        let mut pdl = u32::from(use_pdl)
            | (if use_pdl && p.early_pdl_trigger {
                2u32
            } else {
                0u32
            });
        let mut args: [*mut c_void; 8] = [
            &mut p.w as *mut CuDevicePtr as *mut c_void,
            &mut x_q8 as *mut CuDevicePtr as *mut c_void,
            &mut p.y as *mut CuDevicePtr as *mut c_void,
            &mut ld_y as *mut u64 as *mut c_void,
            &mut p.m as *mut u32 as *mut c_void,
            &mut p.n as *mut u32 as *mut c_void,
            &mut p.k as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([grid_x, y_tiles, 1], [threads, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn mxfp8_decode_gemv_q8_1_relu2_q8_1(
        &self,
        stream: CuStream,
        mut p: MxFp8DecodeGemvRelu2Q81Params,
    ) -> Result<(), CudaError> {
        if p.m == 0 || p.n == 0 || p.k == 0 {
            return Ok(());
        }
        if p.m > 8 || !p.k.is_multiple_of(128) || !p.n.is_multiple_of(32) {
            return Err(CudaError::InvalidArg(format!(
                "mxfp8_decode_gemv_q8_1_relu2_q8_1 invalid m={} N={} K={}",
                p.m, p.n, p.k
            )));
        }
        if p.w == 0 || p.out_q8_1 == 0 {
            return Err(CudaError::InvalidArg(
                "mxfp8_decode_gemv_q8_1_relu2_q8_1 null weight or out_q8_1".to_string(),
            ));
        }
        let mut x_q8 = if p.x_q8_1 != 0 {
            p.x_q8_1
        } else if p.x_f32 != 0 && p.q8_scratch != 0 {
            self.mxfp8_quantize_x_q8_1(stream, p.x_f32, p.q8_scratch, p.m, p.k, p.enable_pdl)?;
            p.q8_scratch
        } else {
            return Err(CudaError::InvalidArg(
                "mxfp8_decode_gemv_q8_1_relu2_q8_1 requires x_q8_1 or (x_f32 + q8_scratch)"
                    .to_string(),
            ));
        };
        if x_q8 == p.out_q8_1 {
            return Err(CudaError::InvalidArg(
                "mxfp8_decode_gemv_q8_1_relu2_q8_1 x_q8_1 and out_q8_1 alias".to_string(),
            ));
        }
        let (func_opt, threads) = if p.k / 32 >= 96 {
            (self.mxfp8_decode_gemv_q8_1_relu2_q8_1_w16_fn, 1024u32)
        } else {
            (self.mxfp8_decode_gemv_q8_1_relu2_q8_1_w8_fn, 512u32)
        };
        let func = func_opt.ok_or_else(|| {
            CudaError::Unsupported("mxfp8_decode_gemv_q8_1_relu2_q8_1 unavailable".to_string())
        })?;
        let mut pdl = self.rt.pdl_arg(p.enable_pdl);
        let mut args: [*mut c_void; 9] = [
            &mut p.w as *mut CuDevicePtr as *mut c_void,
            &mut x_q8 as *mut CuDevicePtr as *mut c_void,
            &mut p.out_q8_1 as *mut CuDevicePtr as *mut c_void,
            &mut p.out_f32 as *mut CuDevicePtr as *mut c_void,
            &mut p.m as *mut u32 as *mut c_void,
            &mut p.n as *mut u32 as *mut c_void,
            &mut p.k as *mut u32 as *mut c_void,
            &mut p.clamp as *mut f32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([p.n / 32, 1, 1], [threads, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn mxfp8_pair_layout_pack(
        &self,
        stream: CuStream,
        mut p: MxFp8PairPackParams,
    ) -> Result<(), CudaError> {
        if p.n == 0 || p.k == 0 {
            return Ok(());
        }
        if !p.n.is_multiple_of(16) || !p.k.is_multiple_of(512) {
            return Err(CudaError::InvalidArg(format!(
                "mxfp8_pair_layout_pack N={} must be mult of 16 and K={} mult of 512",
                p.n, p.k
            )));
        }
        if p.src == 0 || p.dst == 0 || p.src == p.dst {
            return Err(CudaError::InvalidArg(
                "mxfp8_pair_layout_pack invalid or aliased pointers".to_string(),
            ));
        }
        if p.invalid_flag != 0 {
            self.rt.memset_async(p.invalid_flag, 0, 4, stream)?;
        }
        let mut pdl = self.rt.pdl_arg(p.enable_pdl);
        let nb = p.k / 32;
        let mut args: [*mut c_void; 6] = [
            &mut p.src as *mut CuDevicePtr as *mut c_void,
            &mut p.dst as *mut CuDevicePtr as *mut c_void,
            &mut p.invalid_flag as *mut CuDevicePtr as *mut c_void,
            &mut p.n as *mut u32 as *mut c_void,
            &mut p.k as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([p.n / 16, nb.div_ceil(8), 1], [256, 1, 1], 0, pdl != 0);
        unsafe { cfg.launch(&self.rt, self.mxfp8_pair_layout_pack_fn, stream, &mut args) }
    }

    pub fn mxfp8_pair_down_q8_1(
        &self,
        stream: CuStream,
        mut p: MxFp8PairDownQ81Params,
    ) -> Result<(), CudaError> {
        if p.m == 0 || p.n == 0 || p.k == 0 {
            return Ok(());
        }
        if p.m > 8 || !p.n.is_multiple_of(16) || !p.k.is_multiple_of(512) {
            return Err(CudaError::InvalidArg(format!(
                "mxfp8_pair_down_q8_1 invalid m={} N={} K={}",
                p.m, p.n, p.k
            )));
        }
        if p.w_paired == 0 || p.x_q8_1 == 0 || p.y == 0 {
            return Err(CudaError::InvalidArg(
                "mxfp8_pair_down_q8_1 null pointer".to_string(),
            ));
        }
        let func = self.mxfp8_pair_down_q8_1_fn.ok_or_else(|| {
            CudaError::Unsupported("mxfp8_pair_down_q8_1 unavailable".to_string())
        })?;
        let mut ld_y = if p.ld_y == 0 { p.n as u64 } else { p.ld_y };
        let mut pdl = self.rt.pdl_arg(p.enable_pdl);
        let mut args: [*mut c_void; 8] = [
            &mut p.w_paired as *mut CuDevicePtr as *mut c_void,
            &mut p.x_q8_1 as *mut CuDevicePtr as *mut c_void,
            &mut p.y as *mut CuDevicePtr as *mut c_void,
            &mut ld_y as *mut u64 as *mut c_void,
            &mut p.m as *mut u32 as *mut c_void,
            &mut p.n as *mut u32 as *mut c_void,
            &mut p.k as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([p.n / 16, 1, 1], [512, 1, 1], 0, p.enable_pdl);
        unsafe { cfg.launch(&self.rt, func, stream, &mut args)? };
        if p.discard_x_q8 {
            self.l2_discard_range(stream, p.x_q8_1, mxfp8_q8_1_bytes(p.m, p.k), p.enable_pdl)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mxfp8_pair_decode_gemv_f32(
        &self,
        stream: CuStream,
        mut x_f32: CuDevicePtr,
        mut w_paired: CuDevicePtr,
        mut y: CuDevicePtr,
        ld_y: u64,
        mut m: u32,
        mut n: u32,
        mut k: u32,
        enable_pdl: bool,
    ) -> Result<(), CudaError> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if !n.is_multiple_of(16) || !k.is_multiple_of(128) {
            return Err(CudaError::InvalidArg(format!(
                "mxfp8_pair_decode_gemv_f32 N={} must be mult of 16 and K={} mult of 128",
                n, k
            )));
        }
        if x_f32 == 0 || w_paired == 0 || y == 0 {
            return Err(CudaError::InvalidArg(
                "mxfp8_pair_decode_gemv_f32 null pointer".to_string(),
            ));
        }
        let mut ld_dst = if ld_y == 0 { n as u64 } else { ld_y };
        let mut pdl = self.rt.pdl_arg(enable_pdl);
        let mut args: [*mut c_void; 8] = [
            &mut x_f32 as *mut CuDevicePtr as *mut c_void,
            &mut w_paired as *mut CuDevicePtr as *mut c_void,
            &mut y as *mut CuDevicePtr as *mut c_void,
            &mut ld_dst as *mut u64 as *mut c_void,
            &mut m as *mut u32 as *mut c_void,
            &mut n as *mut u32 as *mut c_void,
            &mut k as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([n / 16, m, 1], [256, 1, 1], 0, pdl != 0);
        unsafe {
            cfg.launch(
                &self.rt,
                self.mxfp8_pair_decode_gemv_f32_fn,
                stream,
                &mut args,
            )
        }
    }

    pub fn mxfp8_dense_planes_paired(
        &self,
        stream: CuStream,
        mut p: MxFp8DensePlanesParams,
    ) -> Result<(), CudaError> {
        if p.m == 0 || p.n == 0 || p.k == 0 {
            return Ok(());
        }
        if !p.k.is_multiple_of(128) || !p.n.is_multiple_of(16) {
            return Err(CudaError::InvalidArg(format!(
                "mxfp8_dense_planes_paired K={} must be mult of 128 and N={} mult of 16",
                p.k, p.n
            )));
        }
        let is_bf16 = match p.y_dtype {
            DType::F32 => false,
            DType::Bf16 => true,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "mxfp8_dense_planes_paired unsupported y_dtype {other:?}"
                )));
            }
        };
        let ld_y = if p.ld_y == 0 { p.n as u64 } else { p.ld_y };
        let elem_bytes: u64 = if is_bf16 { 2 } else { 4 };

        if let Some(tma_fn) = self.mx8_dense_tma_paired_fn
            && (p.a_codes & 15) == 0
            && (p.w & 15) == 0
            && (p.m as u64) < (1u64 << 24)
        {
            let nkt = (p.k / 128) as u64;
            let row_bytes = nkt * 132;
            let tile_stride = 16 * row_bytes;
            let n_pair_tiles = (p.n / 16) as u64;
            let tm_act = self.rt.encode_tensor_map_2d(
                CU_TENSOR_MAP_DATA_TYPE_UINT8,
                p.a_codes,
                p.k as u64,
                p.m as u64,
                p.k as u64,
                128,
                192,
                CU_TENSOR_MAP_SWIZZLE_128B,
                CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
            )?;
            let tm_w = self.rt.encode_tensor_map_3d(
                CU_TENSOR_MAP_DATA_TYPE_UINT8,
                p.w,
                128,
                nkt * 16,
                n_pair_tiles,
                128,
                tile_stride,
                128,
                16,
                8,
                CU_TENSOR_MAP_SWIZZLE_NONE,
                CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
            )?;
            let tm_w_sc = self.rt.encode_tensor_map_2d(
                CU_TENSOR_MAP_DATA_TYPE_UINT8,
                p.w + 16 * (p.k as u64),
                nkt * 64,
                n_pair_tiles,
                tile_stride,
                64,
                8,
                CU_TENSOR_MAP_SWIZZLE_NONE,
                CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
            )?;
            let tok_tiles = p.m.div_ceil(192) as i32;
            let row_tiles = p.n.div_ceil(128) as i32;
            let tiles = tok_tiles * row_tiles;
            let l2 = (self.rt.info.l2_bytes as i64).max(1 << 20);
            let group = ((l2 / 4) / (192i64 * p.k as i64)).clamp(1, tok_tiles as i64) as i32;
            let n_align_ok = if is_bf16 {
                p.n.is_multiple_of(8)
            } else {
                p.n.is_multiple_of(4)
            };
            let wide =
                i32::from(n_align_ok && (p.y & 15) == 0 && (ld_y * elem_bytes).is_multiple_of(16));
            let mut tma_args = Mx8DenseTmaArgs {
                tm_act,
                tm_w,
                tm_w_sc,
                a_scale: p.a_scales,
                dst: p.y,
                relu2_scales: 0,
                ld_dst: ld_y,
                relu2_cap: 0.0,
                ntok: p.m as i32,
                n_rows: p.n as i32,
                tok_tiles,
                row_tiles,
                group,
                k_tiles: nkt as i32,
                tiles,
                bf16: i32::from(is_bf16),
                wide,
                pdl: u32::from(p.enable_pdl),
                _pad: [0; 3],
            };
            let sm_count = (self.rt.info.sm_count as u32).max(1);
            let grid_x = (tiles as u32).min(sm_count).max(1);
            let mut args: [*mut c_void; 1] = [&mut tma_args as *mut Mx8DenseTmaArgs as *mut c_void];
            let cfg = PdlLaunchConfig::new(
                [grid_x, 1, 1],
                [416, 1, 1],
                MX8_TMA_SMEM_BYTES,
                p.enable_pdl,
            );
            return unsafe { cfg.launch(&self.rt, tma_fn, stream, &mut args) };
        }

        let func = self.mx8_dense_cpasync_paired_fn.ok_or_else(|| {
            CudaError::Unsupported(
                "mxfp8_dense_planes_paired requires fp8_tc or mxfp_block_tc".to_string(),
            )
        })?;
        let mut ld_dst = ld_y;
        let mut ntok = p.m as i32;
        let mut n_rows = p.n as i32;
        let mut k_cols = p.k as i32;
        let mut bf16 = i32::from(is_bf16);
        let mut pdl = u32::from(p.enable_pdl);
        let mut args: [*mut c_void; 10] = [
            &mut p.a_codes as *mut CuDevicePtr as *mut c_void,
            &mut p.a_scales as *mut CuDevicePtr as *mut c_void,
            &mut p.w as *mut CuDevicePtr as *mut c_void,
            &mut p.y as *mut CuDevicePtr as *mut c_void,
            &mut ld_dst as *mut u64 as *mut c_void,
            &mut ntok as *mut i32 as *mut c_void,
            &mut n_rows as *mut i32 as *mut c_void,
            &mut k_cols as *mut i32 as *mut c_void,
            &mut bf16 as *mut i32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new(
            [
                p.m.div_ceil(128).saturating_mul(p.n.div_ceil(128)).max(1),
                1,
                1,
            ],
            [256, 1, 1],
            MX8_CPASYNC_SMEM_BYTES,
            p.enable_pdl,
        );
        unsafe { cfg.launch(&self.rt, func, stream, &mut args) }
    }

    pub fn mxfp8_prefill_gemm_native_paired(
        &self,
        stream: CuStream,
        p: MxFp8PrefillGemmParams,
    ) -> Result<(), CudaError> {
        if p.m == 0 || p.n == 0 || p.k == 0 {
            return Ok(());
        }
        if !p.k.is_multiple_of(128) || !p.n.is_multiple_of(16) {
            return Err(CudaError::InvalidArg(format!(
                "mxfp8_prefill_gemm_native_paired K={} must be mult of 128 and N={} mult of 16",
                p.k, p.n
            )));
        }
        if self.mx8_dense_cpasync_paired_fn.is_none()
            && p.x_dtype == DType::F32
            && p.y_dtype == DType::F32
        {
            return self.mxfp8_pair_decode_gemv_f32(
                stream,
                p.x,
                p.w,
                p.y,
                p.n as u64,
                p.m,
                p.n,
                p.k,
                p.enable_pdl,
            );
        }
        let x_elem_bytes: usize = match p.x_dtype {
            DType::F32 => 4,
            DType::Bf16 => 2,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "mxfp8_prefill_gemm_native_paired unsupported x_dtype {other:?}"
                )));
            }
        };
        let y_elem_bytes: usize = match p.y_dtype {
            DType::F32 => 4,
            DType::Bf16 => 2,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "mxfp8_prefill_gemm_native_paired unsupported y_dtype {other:?}"
                )));
            }
        };
        let min_one = mxfp8_planes_bytes(1, p.k);
        if p.scratch == 0 || p.scratch_bytes < min_one {
            return Err(CudaError::InvalidArg(format!(
                "mxfp8_prefill_gemm_native_paired scratch {} < minimum {} bytes for K={}",
                p.scratch_bytes, min_one, p.k
            )));
        }
        let per_row_est = (p.k as usize) + (p.k as usize / 32);
        let mut max_m =
            ((p.scratch_bytes.saturating_sub(512)) / per_row_est.max(1)).clamp(1, p.m as usize);
        while max_m > 1 && mxfp8_planes_bytes(max_m as u32, p.k) > p.scratch_bytes {
            max_m -= 1;
        }
        let m_usize = p.m as usize;
        let k_usize = p.k as usize;
        let n_usize = p.n as usize;
        let mut m_start = 0usize;
        while m_start < m_usize {
            let cur_m = (m_usize - m_start).min(max_m);
            let sc_off = mxfp8_planes_scale_offset(cur_m as u32, p.k);
            let codes_ptr = p.scratch;
            let scales_ptr = p.scratch + sc_off as u64;
            let x_src = p.x + (m_start * k_usize * x_elem_bytes) as u64;
            let y_dst = p.y + (m_start * n_usize * y_elem_bytes) as u64;

            self.mxfp8_quantize_planes(
                stream,
                MxFp8QuantizePlanesParams {
                    x: x_src,
                    row_ids: 0,
                    x_dtype: p.x_dtype,
                    out_codes: codes_ptr,
                    out_scales: scales_ptr,
                    rows: cur_m as u32,
                    cols: p.k,
                    enable_pdl: p.enable_pdl,
                },
            )?;
            self.mxfp8_dense_planes_paired(
                stream,
                MxFp8DensePlanesParams {
                    a_codes: codes_ptr,
                    a_scales: scales_ptr,
                    w: p.w,
                    y: y_dst,
                    y_dtype: p.y_dtype,
                    ld_y: n_usize as u64,
                    m: cur_m as u32,
                    n: p.n,
                    k: p.k,
                    enable_pdl: p.enable_pdl,
                },
            )?;
            m_start += cur_m;
        }
        Ok(())
    }

    pub fn moe_router_early_bf16(
        &self,
        stream: CuStream,
        mut p: MoeRouterEarlyBf16Params,
    ) -> Result<(), CudaError> {
        if p.m == 0 || p.num_experts == 0 || p.hidden_size == 0 {
            return Ok(());
        }
        if p.m > 8 {
            return Err(CudaError::InvalidArg(format!(
                "moe_router_early_bf16 m={} exceeds 8",
                p.m
            )));
        }
        if p.x == 0 || p.w_bf16 == 0 || p.logits == 0 {
            return Err(CudaError::InvalidArg(
                "moe_router_early_bf16 null pointer".to_string(),
            ));
        }
        let mut pdl = self.rt.pdl_arg(p.enable_pdl);
        if p.hidden_size == 3072
            && p.num_experts.is_multiple_of(2)
            && (p.x & 15) == 0
            && (p.w_bf16 & 7) == 0
        {
            let mut args: [*mut c_void; 6] = [
                &mut p.x as *mut CuDevicePtr as *mut c_void,
                &mut p.w_bf16 as *mut CuDevicePtr as *mut c_void,
                &mut p.logits as *mut CuDevicePtr as *mut c_void,
                &mut p.m as *mut u32 as *mut c_void,
                &mut p.num_experts as *mut u32 as *mut c_void,
                &mut pdl as *mut u32 as *mut c_void,
            ];
            let cfg = PdlLaunchConfig::new([p.num_experts / 2, 1, 1], [256, 1, 1], 0, pdl != 0);
            return unsafe {
                cfg.launch(
                    &self.rt,
                    self.moe_router_early_3072_bf16_g2_fn,
                    stream,
                    &mut args,
                )
            };
        }
        let mut args: [*mut c_void; 7] = [
            &mut p.x as *mut CuDevicePtr as *mut c_void,
            &mut p.w_bf16 as *mut CuDevicePtr as *mut c_void,
            &mut p.logits as *mut CuDevicePtr as *mut c_void,
            &mut p.m as *mut u32 as *mut c_void,
            &mut p.num_experts as *mut u32 as *mut c_void,
            &mut p.hidden_size as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([p.num_experts, 1, 1], [256, 1, 1], 0, pdl != 0);
        unsafe {
            cfg.launch(
                &self.rt,
                self.moe_router_early_general_bf16_fn,
                stream,
                &mut args,
            )
        }
    }

    pub fn moe_router_latent_top10(
        &self,
        stream: CuStream,
        mut p: MoeRouterLatentTop10Params,
    ) -> Result<(), CudaError> {
        if p.m == 0 {
            return Ok(());
        }
        if p.m > 8
            || p.num_experts == 0
            || p.num_experts > 1024
            || p.top_k == 0
            || p.top_k > 32
            || p.top_k > p.num_experts
        {
            return Err(CudaError::InvalidArg(format!(
                "moe_router_latent_top10 invalid m={} experts={} top_k={}",
                p.m, p.num_experts, p.top_k
            )));
        }
        if p.logits == 0
            || p.out_ids == 0
            || p.out_weights == 0
            || (p.latent_dim > 0 && (p.x == 0 || p.w_lat_bf16 == 0 || p.out_lat == 0))
        {
            return Err(CudaError::InvalidArg(
                "moe_router_latent_top10 null pointer".to_string(),
            ));
        }
        let mut pdl = self.rt.pdl_arg(p.enable_pdl);
        if p.hidden_size == 3072 && (p.x & 15) == 0 && (p.w_lat_bf16 & 7) == 0 {
            let lat_ctas = p.latent_dim.div_ceil(4);
            let mut args: [*mut c_void; 13] = [
                &mut p.logits as *mut CuDevicePtr as *mut c_void,
                &mut p.bias as *mut CuDevicePtr as *mut c_void,
                &mut p.x as *mut CuDevicePtr as *mut c_void,
                &mut p.w_lat_bf16 as *mut CuDevicePtr as *mut c_void,
                &mut p.out_ids as *mut CuDevicePtr as *mut c_void,
                &mut p.out_weights as *mut CuDevicePtr as *mut c_void,
                &mut p.out_lat as *mut CuDevicePtr as *mut c_void,
                &mut p.m as *mut u32 as *mut c_void,
                &mut p.num_experts as *mut u32 as *mut c_void,
                &mut p.top_k as *mut u32 as *mut c_void,
                &mut p.latent_dim as *mut u32 as *mut c_void,
                &mut p.routed_scale as *mut f32 as *mut c_void,
                &mut pdl as *mut u32 as *mut c_void,
            ];
            let cfg = PdlLaunchConfig::new([p.m + lat_ctas, 1, 1], [512, 1, 1], 0, pdl != 0);
            return unsafe {
                cfg.launch(
                    &self.rt,
                    self.moe_router_latent_top10_3072_fn,
                    stream,
                    &mut args,
                )
            };
        }
        let lat_ctas = p.latent_dim.div_ceil(2);
        let mut args: [*mut c_void; 14] = [
            &mut p.logits as *mut CuDevicePtr as *mut c_void,
            &mut p.bias as *mut CuDevicePtr as *mut c_void,
            &mut p.x as *mut CuDevicePtr as *mut c_void,
            &mut p.w_lat_bf16 as *mut CuDevicePtr as *mut c_void,
            &mut p.out_ids as *mut CuDevicePtr as *mut c_void,
            &mut p.out_weights as *mut CuDevicePtr as *mut c_void,
            &mut p.out_lat as *mut CuDevicePtr as *mut c_void,
            &mut p.m as *mut u32 as *mut c_void,
            &mut p.num_experts as *mut u32 as *mut c_void,
            &mut p.top_k as *mut u32 as *mut c_void,
            &mut p.hidden_size as *mut u32 as *mut c_void,
            &mut p.latent_dim as *mut u32 as *mut c_void,
            &mut p.routed_scale as *mut f32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([p.m + lat_ctas, 1, 1], [512, 1, 1], 0, pdl != 0);
        unsafe {
            cfg.launch(
                &self.rt,
                self.moe_router_latent_top10_general_fn,
                stream,
                &mut args,
            )
        }
    }

    pub fn moe_plan_q8_1(
        &self,
        stream: CuStream,
        mut p: MoePlanQ81Params,
    ) -> Result<(), CudaError> {
        if p.batch == 0 && p.total_tasks == 0 {
            return Ok(());
        }
        if !p.latent_dim.is_multiple_of(32) || p.total_tasks > 80 {
            return Err(CudaError::InvalidArg(format!(
                "moe_plan_q8_1 invalid latent_dim={} total_tasks={}",
                p.latent_dim, p.total_tasks
            )));
        }
        let mut pdl = self.rt.pdl_arg(p.enable_pdl);
        let mut args: [*mut c_void; 13] = [
            &mut p.lat_f32 as *mut CuDevicePtr as *mut c_void,
            &mut p.out_lat_q8_1 as *mut CuDevicePtr as *mut c_void,
            &mut p.expert_ids as *mut CuDevicePtr as *mut c_void,
            &mut p.expert_table as *mut CuDevicePtr as *mut c_void,
            &mut p.group_eids as *mut CuDevicePtr as *mut c_void,
            &mut p.group_offs as *mut CuDevicePtr as *mut c_void,
            &mut p.sorted_tids as *mut CuDevicePtr as *mut c_void,
            &mut p.batch as *mut u32 as *mut c_void,
            &mut p.latent_dim as *mut u32 as *mut c_void,
            &mut p.total_tasks as *mut u32 as *mut c_void,
            &mut p.num_experts as *mut u32 as *mut c_void,
            &mut p.max_groups as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([1 + p.batch, 1, 1], [256, 1, 1], 0, pdl != 0);
        unsafe { cfg.launch(&self.rt, self.moe_plan_q8_1_fn, stream, &mut args) }
    }

    pub fn mxfp4_moe_up_q8_1_pair24(
        &self,
        stream: CuStream,
        mut p: MxFp4MoeUpQ81Pair24Params,
    ) -> Result<(), CudaError> {
        if p.num_groups == 0 || p.num_tasks == 0 || p.n == 0 {
            return Ok(());
        }
        if p.k != 768 || !p.n.is_multiple_of(32) || p.top_k == 0 {
            return Err(CudaError::InvalidArg(format!(
                "mxfp4_moe_up_q8_1_pair24 requires K=768 (got {}), N={} mult of 32, top_k={}",
                p.k, p.n, p.top_k
            )));
        }
        if p.lat_q8_1 == 0
            || p.expert_table == 0
            || p.group_expert_ids == 0
            || p.group_offsets == 0
            || p.out_aux_q8 == 0
            || p.out_group_masks == 0
        {
            return Err(CudaError::InvalidArg(
                "mxfp4_moe_up_q8_1_pair24 null pointer".to_string(),
            ));
        }
        let mut out_by_pos = u32::from(p.out_indexed_by_pos);
        let mut pdl = self.rt.pdl_arg(p.enable_pdl);
        let mut args: [*mut c_void; 18] = [
            &mut p.lat_q8_1 as *mut CuDevicePtr as *mut c_void,
            &mut p.expert_table as *mut CuDevicePtr as *mut c_void,
            &mut p.group_expert_ids as *mut CuDevicePtr as *mut c_void,
            &mut p.group_offsets as *mut CuDevicePtr as *mut c_void,
            &mut p.sorted_task_ids as *mut CuDevicePtr as *mut c_void,
            &mut p.task_token_ids as *mut CuDevicePtr as *mut c_void,
            &mut p.out_aux_q8 as *mut CuDevicePtr as *mut c_void,
            &mut p.out_group_masks as *mut CuDevicePtr as *mut c_void,
            &mut p.out_f32 as *mut CuDevicePtr as *mut c_void,
            &mut p.blob_offset_bytes as *mut u64 as *mut c_void,
            &mut p.num_groups as *mut u32 as *mut c_void,
            &mut p.num_tasks as *mut u32 as *mut c_void,
            &mut p.num_experts as *mut u32 as *mut c_void,
            &mut p.top_k as *mut u32 as *mut c_void,
            &mut p.n as *mut u32 as *mut c_void,
            &mut p.relu2_clamp as *mut f32 as *mut c_void,
            &mut out_by_pos as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([p.n / 32, p.num_groups, 1], [512, 1, 1], 0, pdl != 0);
        unsafe {
            cfg.launch(
                &self.rt,
                self.mxfp4_moe_up_q8_1_pair24_fn,
                stream,
                &mut args,
            )
        }
    }

    pub fn gdp_commit_2d(
        &self,
        stream: CuStream,
        p: GdpCommit2dParams<'_>,
    ) -> Result<(), CudaError> {
        if p.n_gdp == 0 || p.batch == 0 || p.accepted_tokens == 0 || p.n_heads == 0 {
            return Ok(());
        }
        if p.qk_dim > 128
            || p.v_dim > 64
            || p.num_householder > 4
            || p.num_householder * p.v_dim > 256
        {
            return Err(CudaError::InvalidArg(format!(
                "gdp_commit_2d unsupported dims qk={} v={} hh={}",
                p.qk_dim, p.v_dim, p.num_householder
            )));
        }
        if p.saved_proj_base == 0 || p.saved_ab_base == 0 {
            return Err(CudaError::InvalidArg(
                "gdp_commit_2d null replay buffer".to_string(),
            ));
        }
        if p.s_state_base == 0 && p.s_state_ptrs == 0 {
            return Err(CudaError::InvalidArg(
                "gdp_commit_2d requires s_state_base or s_state_ptrs".to_string(),
            ));
        }
        let mut inline_layers = [GdpCommitLayerWeights::default(); 32];
        if p.layer_weights_dev == 0 {
            if (p.n_gdp as usize) > inline_layers.len() || p.layers.len() < (p.n_gdp as usize) {
                return Err(CudaError::InvalidArg(format!(
                    "gdp_commit_2d n_gdp={} invalid for inline layers len={}",
                    p.n_gdp,
                    p.layers.len()
                )));
            }
            inline_layers[..(p.n_gdp as usize)].copy_from_slice(&p.layers[..(p.n_gdp as usize)]);
        }
        let pdl = self.rt.pdl_arg(p.enable_pdl);
        let mut kern_args = GdpCommit2dKernelArgs {
            saved_proj_base: p.saved_proj_base,
            saved_ab_base: p.saved_ab_base,
            proj_layer_stride_elems: p.proj_layer_stride_elems,
            ab_layer_stride_elems: p.ab_layer_stride_elems,
            proj_batch_stride_elems: p.proj_batch_stride_elems,
            ab_batch_stride_elems: p.ab_batch_stride_elems,
            s_state_base: p.s_state_base,
            s_state_layer_stride_bytes: p.s_state_layer_stride_bytes,
            conv_state_offset_bytes: p.conv_state_offset_bytes,
            s_state_batch_stride_bytes: p.s_state_batch_stride_bytes,
            s_state_ptrs: p.s_state_ptrs,
            conv_state_ptrs: p.conv_state_ptrs,
            layer_weights_dev: p.layer_weights_dev,
            inline_layers,
            ptr_layer_stride: p.ptr_layer_stride,
            n_gdp: p.n_gdp,
            batch: p.batch,
            accepted_tokens: p.accepted_tokens,
            n_heads: p.n_heads,
            qk_dim: p.qk_dim,
            v_dim: p.v_dim,
            num_householder: p.num_householder,
            conv_cols: p.conv_cols,
            proj_stride: p.proj_stride,
            ab_stride: p.ab_stride,
            pdl,
        };
        let mut args: [*mut c_void; 1] =
            [&mut kern_args as *mut GdpCommit2dKernelArgs as *mut c_void];
        let cfg = PdlLaunchConfig::new([p.n_heads, p.n_gdp, p.batch], [256, 1, 1], 0, pdl != 0);
        unsafe { cfg.launch(&self.rt, self.gdp_commit_2d_fn, stream, &mut args) }
    }
}

pub fn verify_sm89_general_compilation() -> Result<(), CudaError> {
    let nvrtc = NvrtcApi::load()?;
    for (name, src) in [
        ("core_general", SM120_GENERAL_KERNELS_SRC),
        ("mistral5_general", MISTRAL5_GENERAL_KERNELS_SRC),
        ("sm120_prefill_sm89", SM120_PREFILL_KERNELS_SRC),
        ("dflash2", SM120_DFLASH2_KERNELS_SRC),
        ("deepseek_v4", DEEPSEEK_V4_KERNELS_SRC),
    ] {
        let ptx = nvrtc.compile_cached(src, "compute_89", None)?;
        let cubin = nvrtc.compile_cached_with_driver(src, "sm_89", 0, None)?;
        if ptx.is_empty() || !cubin.is_cubin || cubin.image.is_empty() {
            return Err(CudaError::InvalidArg(format!(
                "empty sm_89 NVRTC output for {name}"
            )));
        }
    }
    let gemm_cubin = NvrtcGemmBackend::compile_sm89_gemm_cubin(&nvrtc)?;
    if gemm_cubin.is_empty() {
        return Err(CudaError::InvalidArg(
            "empty sm_89 NVRTC output for nvrtc_gemm".to_string(),
        ));
    }
    Ok(())
}

pub fn compile_arch_verification_cubins(
    arch: &str,
) -> Result<Vec<(&'static str, Vec<u8>)>, CudaError> {
    let nvrtc = NvrtcApi::load()?;
    let cache_dir = crate::default_nvrtc_cache_dir();
    let cache = cache_dir.as_deref();
    let compile_one =
        |name: &'static str, src: &str| -> Result<(&'static str, Vec<u8>), CudaError> {
            let prog = nvrtc.compile_cached_with_driver(src, arch, 0, cache)?;
            if !prog.is_cubin || prog.image.is_empty() {
                return Err(CudaError::Unsupported(format!(
                    "NVRTC failed to emit {arch} CUBIN for {name}"
                )));
            }
            Ok((name, prog.image))
        };
    let mut out = Vec::new();
    match arch {
        "sm_120f" => {
            out.push(compile_one("core_general", SM120_GENERAL_KERNELS_SRC)?);
            out.push(compile_one(
                "mistral5_general",
                MISTRAL5_GENERAL_KERNELS_SRC,
            )?);
        }
        "sm_120a" => {
            out.push(compile_one("sm120_prefill", SM120_PREFILL_KERNELS_SRC)?);
            out.push(compile_one("mistral5_mma", MISTRAL5_MMA_KERNELS_SRC)?);
            out.push((
                "nvrtc_gemm_sm120",
                NvrtcGemmBackend::compile_sm120_gemm_cubin(&nvrtc)?,
            ));
        }
        "sm_89" => {
            out.push(compile_one("core_general", SM120_GENERAL_KERNELS_SRC)?);
            out.push(compile_one(
                "mistral5_general",
                MISTRAL5_GENERAL_KERNELS_SRC,
            )?);
            out.push(compile_one("sm120_prefill", SM120_PREFILL_KERNELS_SRC)?);
            out.push((
                "nvrtc_gemm_sm89",
                NvrtcGemmBackend::compile_sm89_gemm_cubin(&nvrtc)?,
            ));
        }
        "sm_86" => {
            out.push(compile_one("core_general", SM120_GENERAL_KERNELS_SRC)?);
            out.push(compile_one(
                "mistral5_general",
                MISTRAL5_GENERAL_KERNELS_SRC,
            )?);
            out.push(compile_one("sm120_prefill", SM120_PREFILL_KERNELS_SRC)?);
            out.push(compile_one("deepseek_v4", DEEPSEEK_V4_KERNELS_SRC)?);
            out.push((
                "nvrtc_gemm_sm86",
                NvrtcGemmBackend::compile_sm86_gemm_cubin(&nvrtc)?,
            ));
        }
        other => {
            return Err(CudaError::InvalidArg(format!(
                "unsupported verification arch {other}"
            )));
        }
    }
    Ok(out)
}

impl Drop for KernelLibrary {
    fn drop(&mut self) {
        let _ = self.rt.bind_current_thread();
        unsafe {
            if let Some(m) = self.sm120_qwen4_module {
                let _ = (self.rt.api.cu_module_unload)(m);
            }
            if let Some(m) = self.sm120_dflash2_module {
                let _ = (self.rt.api.cu_module_unload)(m);
            }
            if let Some(m) = self.sm120_farkv_module {
                let _ = (self.rt.api.cu_module_unload)(m);
            }
            if let Some(m) = self.sm120_nvfp4_module {
                let _ = (self.rt.api.cu_module_unload)(m);
            }
            if let Some(m) = self.sm120_prefill_module {
                let _ = (self.rt.api.cu_module_unload)(m);
            }
            if let Some(m) = self.mistral5_mma_module {
                let _ = (self.rt.api.cu_module_unload)(m);
            }
            let _ = (self.rt.api.cu_module_unload)(self.mistral5_general_module);
            if let Some(m) = self.mma_module {
                let _ = (self.rt.api.cu_module_unload)(m);
            }
            let _ = (self.rt.api.cu_module_unload)(self.general_module);
        }
    }
}
