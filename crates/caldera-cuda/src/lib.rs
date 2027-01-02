#![allow(clippy::not_unsafe_ptr_arg_deref)]

mod cuda_src;
pub mod deepseek_v4;
mod deepseek_v4_src;
mod dflash2_src;
mod farkv_src;
pub mod graph;
pub mod kernels;
mod mistral5_src;
mod nvfp4_src;
pub mod nvrtc_gemm;
mod qwen4_stq_src;
pub mod raii;
pub mod shared_runtime;
mod sm120_prefill_src;
pub mod sm89;
pub mod sm89_moe;
mod sm89_moe_src;
mod sm89_src;
pub mod virtual_headers;
pub mod vram_broker;

pub use caldera_io::{
    DirectRawSpan, DirectReadHandle, DirectReadPool, HOST_MMAP_ALIGN_BYTES, HostMmapBuffer,
};
pub use deepseek_v4::{
    DEEPSEEK_V4_KERNEL_COUNT, DS41_CUR_KV_POS0_FROM_QPOS, DS41_DENSE_MAX_SPLITK,
    DS41_MARKOV_CONF_CTAS, DS41_MXFP4_BLOCK_BYTES, DS41_MXFP4_ID128_ROW_BYTES,
    DS41_NVFP4_BLOCK_BYTES, DS41_NVFP4_D512_ROW_BYTES, DeepSeekV4Kernels,
    Ds41CandBlockSelectParams, Ds41ClampedSwigluParams, Ds41CpuHcResult,
    Ds41CsaFlashAttnD512MixedParams, Ds41CsaFlashAttnD512Params, Ds41DSparkBuildGroupsParams,
    Ds41DSparkExl3MoeFusedParams, Ds41DSparkMarkovConfStepParams, Ds41DenseLoraAddParams,
    Ds41DenseWeightFormat, Ds41EngramGateAddParams, Ds41Exl3GroupedDownParams,
    Ds41Exl3GroupedGuSwigluParams, Ds41Exl3Mul1GemvParams, Ds41Exl3RateDesc,
    Ds41FakeQuantFp4Params, Ds41FakeQuantFp8Pow2Params, Ds41GemvFloatSplitKParams,
    Ds41GemvGateUpSwigluQ81Params, Ds41GemvQ81Params, Ds41GroupedWoAParams, Ds41Had128MulParams,
    Ds41HcMixSinkhornParams, Ds41HcPostParams, Ds41HcPreParams, Ds41IndexerTopkSortedParams,
    Ds41KvCompressPool2Params, Ds41KvCompressPool2WithHistParams, Ds41KvPackScatterParams,
    Ds41LightningIndexerScoresParams, Ds41QuantizeXQ81Params, Ds41RmsNormParams,
    Ds41RopeTail64Params, Ds41RouterTopkParams, Ds41SwaRingWriteBf16Params, Ds41Vision2dRopeParams,
    Ds41VisionDownsampleConcatParams, Ds41VisionFlashAttnHd64Params, Ds41VisionLayerNormParams,
    Ds41YarnConfig, compile_deepseek_v4_ptx_and_cubin, ds41_bf16_to_f32,
    ds41_cpu_cand_block_select, ds41_cpu_clamped_swiglu_f32, ds41_cpu_csa_flash_attn_d512_f32,
    ds41_cpu_csa_flash_attn_d512_mixed, ds41_cpu_csa_flash_attn_d512_mixed_bidir,
    ds41_cpu_decode_mul1_state, ds41_cpu_dense_lora_add_f32, ds41_cpu_dequantize_q6_k_row,
    ds41_cpu_dequantize_q8_0_row, ds41_cpu_dspark_markov_conf_step, ds41_cpu_engram_gate_add_f32,
    ds41_cpu_exl3_grouped_moe, ds41_cpu_exl3_mul1_gemv, ds41_cpu_fake_quant_fp4_e4m3_16_f32,
    ds41_cpu_fake_quant_fp4_pow2_32_f32, ds41_cpu_fake_quant_fp8_pow2_32_f32,
    ds41_cpu_grouped_wo_a_f32, ds41_cpu_gumbel_from_counter, ds41_cpu_had128_mul_f16,
    ds41_cpu_hc_mix_sinkhorn_f32, ds41_cpu_hc_post_f32, ds41_cpu_hc_pre_f32,
    ds41_cpu_idxk_pack_mxfp4_row, ds41_cpu_idxk_unpack_mxfp4_row, ds41_cpu_indexer_topk_sorted,
    ds41_cpu_kv_compress_pool2_f32, ds41_cpu_kv_pack_nvfp4_row, ds41_cpu_kv_unpack_nvfp4_row,
    ds41_cpu_lightning_indexer_scores_mxfp4, ds41_cpu_quantize_dequantize_q8_1_f32,
    ds41_cpu_quantize_q6_k_row, ds41_cpu_quantize_q8_0_row, ds41_cpu_read_trellis_state_k2,
    ds41_cpu_rms_norm_f32, ds41_cpu_rope_tail64_normal_f32, ds41_cpu_router_sqrt_softplus_topk_f32,
    ds41_cpu_swa_ring_write_bf16, ds41_cpu_vision_2d_rope_f32,
    ds41_cpu_vision_downsample_concat_f32, ds41_cpu_vision_flash_attn_hd64_f32,
    ds41_cpu_vision_layernorm_f32, ds41_csa_splitk_scratch_bytes, ds41_dense_splitk_scratch_bytes,
    ds41_dspark_markov_scratch_bytes, ds41_dspark_moe_scratch_bytes, ds41_e2m1_to_f32,
    ds41_exl3_rate_desc_for_k2, ds41_f16_to_f32, ds41_f32_to_bf16, ds41_f32_to_f16,
    ds41_f32_to_fp8_e4m3, ds41_fp8_e4m3_to_f32, ds41_had128_in_place_f32,
    ds41_q8_1_scratch_offsets, ds41_q8_1_slice_ptrs, ds41_ue8m0_to_f32, ds41_yarn_corr_dims,
};
pub use graph::{
    CU_LAUNCH_ATTRIBUTE_IGNORE, CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION,
    CU_STREAM_CAPTURE_MODE_GLOBAL, CU_STREAM_CAPTURE_MODE_RELAXED,
    CU_STREAM_CAPTURE_MODE_THREAD_LOCAL, CapturedGraph, CuGraph, CuGraphExec, CuLaunchAttribute,
    CuLaunchConfig, EagerDebugTap, PdlLaunchConfig, SegmentedCudaGraph, SideStreamForkJoin,
    TapRecord, TapRequest,
};
pub use kernels::{
    Abl4FullRxrRowsParams, Abl4VramHeader, AddBiasParams, ArgmaxParams, DFlash2BlockAttnParams,
    DFlash2DynConv2Params, DFlash2EmbedFormat, DFlash2GatherDraftRowsParams, DFlash2MaskMode,
    DFlash2PrepareBlockInputsParams, DFlash2QkPrepParams, DFlash2WindowGatherParams,
    DecodeGemvFp8Params, DecodeGemvMxfp4QuantParams, DecodeGemvParams, EmbedGatherDevParams,
    EmbedLookupParams, FarKvDoubleBufferDecodeParams, FarKvHostSpan, GdpCommit2dParams,
    GdpCommitLayerWeights, GdpConvPrepParams, GdpGateNormParams, GdpGramParams, GdpScanParams,
    GdpScanPromptParams, HYBRID_ATTN_PASS_FINALIZE, HYBRID_ATTN_PASS_INIT, HYBRID_ATTN_PASS_SINGLE,
    HybridDecodeAttnParams, HybridKvAppendParams, HybridKvFormat, HybridPromptAttnParams,
    KernelLibrary, KvAppendParams, LatentCombineParams, LayerNormParams, LoraApplyGemvParams,
    LoraSlotDesc, MXFP4_QUANT3_BLOCK_BYTES, MXFP8_Q8_1_BLOCK_BYTES, MXFP8_QUANT2_BLOCK_BYTES,
    MoeGroupHotSmallParams, MoeMergeParams, MoePlanQ81Params, MoeRingParams,
    MoeRouterEarlyBf16Params, MoeRouterLatentTop10Params, MoeRouterSigmoidTop10Params,
    MxFp4MoeGroupedGemvParams, MxFp4MoeGroupedGemvPrequantParams, MxFp4MoePrefillGroupedGemmParams,
    MxFp4MoePrefillGroupedGemmPrequantParams, MxFp4MoeUpQ81Pair24Params, MxFp4MoeW4A8Params,
    MxFp4QuantizeXParams, MxFp4W4A8PlanBlocksParams, MxFp8DecodeGemvParams,
    MxFp8DecodeGemvPrequantParams, MxFp8DecodeGemvQ81Params, MxFp8DecodeGemvRelu2Q81Params,
    MxFp8DensePlanesParams, MxFp8DenseRelu2Params, MxFp8PairDownQ81Params, MxFp8PairPackParams,
    MxFp8PrefillGemmParams, MxFp8PrefillGemmPrequantParams, MxFp8QuantizePlanesParams,
    MxFp8QuantizeXParams, MxFp8SubsetLmHeadArgmaxParams, MxHeadProxyPackParams,
    MxHeadProxyPackSubsetParams, MxSampleLogitsTop64Params, MxScreenTop1Params,
    MxScreenTop1SubsetParams, MxVheadParams, MxVheadWithPmaxParams, NvFp4BlocksToPlanesParams,
    NvFp4DecodeGemvParams, NvFp4Epilogue, NvFp4PrefillGemmParams, PagedAttentionParams,
    Qwen4Bf16GemvParams, Qwen4DFlash2CandidatePathParams, Qwen4EmbedQ80Params,
    Qwen4GdnAlphaBetaParams, Qwen4GdnConvPrepParams, Qwen4GdnScanParams, Qwen4HcReadParams,
    Qwen4HcWriteAblParams, Qwen4I8DecodeGemvParams, Qwen4I8PrefillGemmParams,
    Qwen4LogprobTopkParams, Qwen4MoeCombineAblParams, Qwen4MoeRouterTop8Params,
    Qwen4PleGateConvParams, Qwen4PleNgramGatherParams, Qwen4Q80GemvParams,
    Qwen4QsaIndexedAttnParams, Qwen4QsaIndexerPrepParams, Qwen4QsaIndexerSelectParams,
    Qwen4QsaPrepKvAppendParams, Qwen4QuantizeActI8Params, Qwen4StqMoeDecodeParams,
    Qwen4StqMoePrefillParams, Qwen4SwigluQuantizeI8Params, Relu2Q81Params, RmsNormParams,
    RopeParams, SDSA_KEY_PANEL_BYTES, SDSA_KEY_PANEL_KEYS, SDSA_QUERY_PANEL_ROW_BYTES,
    SDSA_TOPK_RUNNING_SAMPLED_MAX_TOP_K, SDSA_TOPK_RUNNING_SAMPLED_SMEM_BYTES, SdsaAttendParams,
    SdsaIdxKeyPanelsSliceParams, SdsaIdxPanelScoresParams, SdsaIdxPrepareParams,
    SdsaIdxQueryPanelsParams, SdsaIdxScoresParams, SdsaIdxTopkParams,
    SdsaIdxTopkRunningSampledParams, SdsaKvStoreParams, SoftmaxParams, SwigluParams,
    VHEAD_SCRATCH_RESCORED_CNT_OFFSET, VHEAD_SCRATCH_UNCERTAIN_MASK_OFFSET,
    WideResidualStepAbl4Params, WideResidualStepParams, WideResidualStepPrefillFusedParams,
    compile_arch_verification_cubins, hybrid_attn_accum_bytes, hybrid_decode_attn_scratch_bytes,
    hybrid_kv_cell_bytes, hybrid_swa_ring_cells, mx_head_proxy_bytes, mx_head_proxy_offsets,
    mxfp4_w4a8_block_tokens, mxfp4_w4a8_max_blocks, mxfp8_planes_bytes, mxfp8_planes_scale_offset,
    mxfp8_q8_1_bytes, nvfp4_decode_scratch_bytes, nvfp4_planes_bytes, nvfp4_planes_scale_offset,
    nvfp4_prefill_scratch_bytes, qwen4_hc_read_scratch_bytes, qwen4_i8_quant_scratch_bytes,
    qwen4_stq_moe_decode_scratch_bytes, qwen4_stq_moe_prefill_scratch_bytes,
    verify_sm89_general_compilation,
};
pub use nvrtc_gemm::NvrtcGemmBackend;
pub use raii::{
    AsyncStagingBuf, GpuBuffer, KernelArg, OwnedCuModule, OwnedCuStream, OwnedKernelFn,
};
pub use shared_runtime::{
    DeviceRuntimeLease, KernelPack, KernelPackId, KernelPackRegistry, SharedDeviceRuntime,
};
pub use sm89::{
    Sm89DequantParams, Sm89EmbedLookupParams, Sm89FlashAttnParams, Sm89Fp8GemmParams,
    Sm89GemmParams, Sm89GemvParams, Sm89Kernels, Sm89KvAppendParams, Sm89NvFp4DequantParams,
    Sm89NvFp4GemvParams, Sm89PerHeadRmsNormParams, Sm89RmsNormParams, Sm89RopeNeoxParams,
    compile_sm89_ptx_and_cubin, default_vram_headroom_mib_for_total,
    recommended_sm89_vram_budget_bytes,
};
pub use sm89_moe::{
    SM89_MOE_KERNEL_COUNT, Sm89GdnAlphaBetaParams, Sm89GdnConv1dSiluParams,
    Sm89GdnRecurrentStepParams, Sm89HcReadParams, Sm89HcWriteParams, Sm89MoeCombineParams,
    Sm89MoeDownAccumParams, Sm89MoeGateUpSwigluParams, Sm89MoeKernels, Sm89MoeNvFp4ScaleParams,
    Sm89MoeRouterTopkParams, Sm89MoeWeightFormat, Sm89PleGateConvParams, Sm89PleNgramGatherParams,
    Sm89QsaIndexedAttnParams, Sm89QsaIndexerSelectParams, Sm89QsaKvFormat,
    Sm89QsaPrepKvAppendParams, Sm89ShexpGateSigmoidParams, compile_sm89_moe_ptx_and_cubin,
};
pub use virtual_headers::{
    FP_CVT_CUH, PDL_CUH, PTX_COMMON_CUH, REDUCE_CUH, ROPE_MATH_CUH, TMA_MBAR_CUH, VIRTUAL_HEADERS,
    VirtualHeader, virtual_headers_digest,
};
pub use vram_broker::{
    ArenaOwnerId, AsWarmGpuSlice, BrokeredVmmArena, TransientVramLease, VRAM_BROKER_SLAB_BYTES,
    VramBroker, VramBrokerConfig, VramBrokerSnapshot, WarmDemoteOutcome, WarmGpuSlice,
    WarmRamBundle,
};

use caldera_hal::DType;
use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use thiserror::Error;

pub type CuResult = c_int;
pub type CuDevice = c_int;
pub type CuContext = *mut c_void;
pub type CuStream = *mut c_void;
pub type CuEvent = *mut c_void;
pub type CuModule = *mut c_void;
pub type CuFunction = *mut c_void;
pub type CuDevicePtr = u64;
pub type CuMemHandle = u64;
pub type CUstream = CuStream;
pub type CUevent = CuEvent;
pub type CUmodule = CuModule;
pub type CUfunction = CuFunction;
pub type CUdeviceptr = CuDevicePtr;
pub type NvrtcProgram = *mut c_void;
pub type NvrtcResult = c_int;

pub const CUDA_SUCCESS: CuResult = 0;
pub const NVRTC_SUCCESS: NvrtcResult = 0;
pub const CU_CTX_SCHED_BLOCKING_SYNC: c_uint = 0x04;
pub const CU_STREAM_NON_BLOCKING: c_uint = 0x01;
pub const CU_EVENT_BLOCKING_SYNC: c_uint = 0x01;
pub const CU_EVENT_DISABLE_TIMING: c_uint = 0x02;
pub const CU_MEMHOSTREGISTER_PORTABLE: c_uint = 0x01;
pub const CU_MEMHOSTREGISTER_DEVICEMAP: c_uint = 0x02;
pub const CU_MEMHOSTALLOC_PORTABLE: c_uint = 0x01;
pub const CU_MEMHOSTALLOC_DEVICEMAP: c_uint = 0x02;
pub const CU_MEMCPY_FLAG_DEFAULT: c_uint = 0x0;
pub const CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE: c_uint = 0x1;
pub const CU_MEMCPY_SRC_ACCESS_ORDER_STREAM: c_int = 0x1;
pub const CU_MEMCPY_SRC_ACCESS_ORDER_ANY: c_int = 0x3;

pub const CU_STREAM_WAIT_VALUE_GEQ: c_uint = 0x0;
pub const CU_STREAM_WAIT_VALUE_EQ: c_uint = 0x1;
pub const CU_STREAM_WAIT_VALUE_AND: c_uint = 0x2;
pub const CU_STREAM_WAIT_VALUE_NOR: c_uint = 0x3;
pub const CU_STREAM_WAIT_VALUE_FLUSH: c_uint = 1 << 30;
pub const CU_STREAM_WRITE_VALUE_DEFAULT: c_uint = 0x0;
pub const CU_STREAM_WRITE_VALUE_NO_MEMORY_BARRIER: c_uint = 0x1;

pub const MISTRAL5_HOST_CHUNK_BYTES: usize = 128 << 20;
pub const DEFAULT_FINE_HOST_CHUNK_BYTES: usize = 32 << 20;
pub const MISTRAL5_EXPERT_BLOB_BYTES: usize = 3_342_336;
pub const MISTRAL5_EXPERTS_PER_CHUNK: usize = 40;
pub const MISTRAL5_CHUNKS_PER_LAYER: usize = 13;
pub const MISTRAL5_EXPERT_LAYERS: usize = 29;
pub const MISTRAL5_TOTAL_CHUNKS: usize = MISTRAL5_EXPERT_LAYERS * MISTRAL5_CHUNKS_PER_LAYER;
pub const MISTRAL5_EXPERTS_PER_LAYER: usize = 512;

pub const CU_DEV_ATTR_MULTIPROCESSOR_COUNT: c_int = 16;
pub const CU_DEV_ATTR_MEMORY_CLOCK_RATE: c_int = 36;
pub const CU_DEV_ATTR_GLOBAL_MEMORY_BUS_WIDTH: c_int = 37;
pub const CU_DEV_ATTR_L2_CACHE_SIZE: c_int = 38;
pub const CU_DEV_ATTR_CC_MAJOR: c_int = 75;
pub const CU_DEV_ATTR_CC_MINOR: c_int = 76;
pub const CU_DEV_ATTR_MAX_SMEM_PER_MP: c_int = 81;
pub const CU_DEV_ATTR_MAX_SMEM_PER_BLOCK_OPTIN: c_int = 97;
pub const CU_DEV_ATTR_CAN_USE_STREAM_MEM_OPS_V1: c_int = 123;

pub const CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES: c_int = 1;
pub const CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES: c_int = 3;
pub const CU_FUNC_ATTRIBUTE_NUM_REGS: c_int = 4;
pub const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: c_int = 8;

pub const CU_TENSOR_MAP_DATA_TYPE_UINT8: c_int = 0;
pub const CU_TENSOR_MAP_DATA_TYPE_UINT16: c_int = 1;
pub const CU_TENSOR_MAP_DATA_TYPE_FLOAT16: c_int = 6;
pub const CU_TENSOR_MAP_DATA_TYPE_FLOAT32: c_int = 7;
pub const CU_TENSOR_MAP_DATA_TYPE_BFLOAT16: c_int = 9;
pub const CU_TENSOR_MAP_INTERLEAVE_NONE: c_int = 0;
pub const CU_TENSOR_MAP_SWIZZLE_NONE: c_int = 0;
pub const CU_TENSOR_MAP_SWIZZLE_32B: c_int = 1;
pub const CU_TENSOR_MAP_SWIZZLE_64B: c_int = 2;
pub const CU_TENSOR_MAP_SWIZZLE_128B: c_int = 3;
pub const CU_TENSOR_MAP_L2_PROMOTION_NONE: c_int = 0;
pub const CU_TENSOR_MAP_L2_PROMOTION_L2_64B: c_int = 1;
pub const CU_TENSOR_MAP_L2_PROMOTION_L2_128B: c_int = 2;
pub const CU_TENSOR_MAP_L2_PROMOTION_L2_256B: c_int = 3;
pub const CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE: c_int = 0;

#[repr(C, align(64))]
#[derive(Clone, Copy, Default)]
pub struct CuTensorMap {
    pub opaque: [u64; 16],
}

pub type CuTensorMapEncodeTiledFn = unsafe extern "C" fn(
    *mut CuTensorMap,
    c_int,
    u32,
    *mut c_void,
    *const u64,
    *const u64,
    *const u32,
    *const u32,
    c_int,
    c_int,
    c_int,
    c_int,
) -> CuResult;

pub type CuOccupancyMaxActiveBlocksFn =
    unsafe extern "C" fn(*mut c_int, CuFunction, c_int, usize) -> CuResult;

pub const CU_MEM_ALLOCATION_TYPE_PINNED: c_int = 1;
pub const CU_MEM_LOCATION_TYPE_DEVICE: c_int = 1;
pub const CU_MEM_LOCATION_TYPE_HOST: c_int = 2;
pub const CU_MEM_ACCESS_FLAGS_PROT_READWRITE: c_int = 3;
pub const CU_MEM_ALLOC_GRANULARITY_MINIMUM: c_int = 0;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CuMemLocation {
    pub r#type: c_int,
    pub id: c_int,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CuMemAllocationProp {
    pub r#type: c_int,
    pub requested_handle_types: c_int,
    pub location: CuMemLocation,
    pub win32_handle_meta_data: *mut c_void,
    pub alloc_flags: CuMemAllocFlags,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CuMemAllocFlags {
    pub compression_type: u8,
    pub gpu_direct_rdma_capable: u8,
    pub usage: u16,
    pub reserved: [u8; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CuMemAccessDesc {
    pub location: CuMemLocation,
    pub flags: c_int,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CuMemcpyAttributes {
    pub src_access_order: c_int,
    pub src_loc_hint: CuMemLocation,
    pub dst_loc_hint: CuMemLocation,
    pub flags: c_uint,
}

pub type CuMemcpyBatchAsyncV2Fn = unsafe extern "C" fn(
    *mut CuDevicePtr,
    *mut CuDevicePtr,
    *mut usize,
    usize,
    *mut CuMemcpyAttributes,
    *mut usize,
    usize,
    CuStream,
) -> CuResult;

pub type CuMemcpyBatchAsyncV1Fn = unsafe extern "C" fn(
    *mut CuDevicePtr,
    *mut CuDevicePtr,
    *mut usize,
    usize,
    *mut CuMemcpyAttributes,
    *mut usize,
    usize,
    *mut usize,
    CuStream,
) -> CuResult;

#[derive(Debug, Error)]
pub enum CudaError {
    #[error("dlopen failed for {0}")]
    DlOpen(String),
    #[error("dlsym failed for {0}")]
    DlSym(String),
    #[error("cuda driver error {0}")]
    Driver(CuResult),
    #[error("nvrtc error {0}: {1}")]
    Nvrtc(NvrtcResult, String),
    #[error("unsupported configuration: {0}")]
    Unsupported(String),
    #[error("invalid argument: {0}")]
    InvalidArg(String),
    #[error("out of arena capacity")]
    OutOfArena,
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("direct io error: {0}")]
    DirectIo(#[from] caldera_io::IoError),
}

pub trait CudaRuntimeRef {
    fn into_runtime_arc(self) -> Arc<CudaRuntime>;
}

impl CudaRuntimeRef for Arc<CudaRuntime> {
    fn into_runtime_arc(self) -> Arc<CudaRuntime> {
        self
    }
}

impl CudaRuntimeRef for &Arc<CudaRuntime> {
    fn into_runtime_arc(self) -> Arc<CudaRuntime> {
        Arc::clone(self)
    }
}

impl CudaRuntimeRef for &&Arc<CudaRuntime> {
    fn into_runtime_arc(self) -> Arc<CudaRuntime> {
        Arc::clone(self)
    }
}

pub(crate) fn cu_ok(r: CuResult) -> Result<(), CudaError> {
    if r == CUDA_SUCCESS {
        Ok(())
    } else {
        Err(CudaError::Driver(r))
    }
}

pub(crate) unsafe fn load_lib(candidates: &[String]) -> Result<*mut c_void, CudaError> {
    for path in candidates {
        let cstr = CString::new(path.as_str()).unwrap();
        let h = unsafe { libc::dlopen(cstr.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if !h.is_null() {
            return Ok(h);
        }
    }
    Err(CudaError::DlOpen(candidates.join(", ")))
}

pub(crate) unsafe fn load_sym<T>(handle: *mut c_void, name: &str) -> Result<T, CudaError> {
    let cstr = CString::new(name).unwrap();
    let ptr = unsafe { libc::dlsym(handle, cstr.as_ptr()) };
    if ptr.is_null() {
        return Err(CudaError::DlSym(name.to_string()));
    }
    Ok(unsafe { std::mem::transmute_copy(&ptr) })
}

pub struct CudaApi {
    _lib: *mut c_void,
    pub cu_init: unsafe extern "C" fn(c_uint) -> CuResult,
    pub cu_driver_get_version: unsafe extern "C" fn(*mut c_int) -> CuResult,
    pub cu_device_get: unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult,
    pub cu_device_get_name: unsafe extern "C" fn(*mut c_char, c_int, CuDevice) -> CuResult,
    pub cu_device_get_attribute: unsafe extern "C" fn(*mut c_int, c_int, CuDevice) -> CuResult,
    pub cu_ctx_create_v4:
        unsafe extern "C" fn(*mut CuContext, *mut c_void, c_uint, CuDevice) -> CuResult,
    pub cu_ctx_set_current: unsafe extern "C" fn(CuContext) -> CuResult,
    pub cu_ctx_destroy: unsafe extern "C" fn(CuContext) -> CuResult,
    pub cu_device_primary_ctx_set_flags: unsafe extern "C" fn(CuDevice, c_uint) -> CuResult,
    pub cu_device_primary_ctx_retain: unsafe extern "C" fn(*mut CuContext, CuDevice) -> CuResult,
    pub cu_device_primary_ctx_release: unsafe extern "C" fn(CuDevice) -> CuResult,
    pub cu_ctx_synchronize: unsafe extern "C" fn() -> CuResult,
    pub cu_mem_get_info: unsafe extern "C" fn(*mut usize, *mut usize) -> CuResult,
    pub cu_mem_alloc: unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult,
    pub cu_mem_free: unsafe extern "C" fn(CuDevicePtr) -> CuResult,
    pub cu_memcpy_htod_async:
        unsafe extern "C" fn(CuDevicePtr, *const c_void, usize, CuStream) -> CuResult,
    pub cu_memcpy_dtoh: unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize) -> CuResult,
    pub cu_memcpy_dtoh_async:
        unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize, CuStream) -> CuResult,
    pub cu_memcpy_dtod_async:
        unsafe extern "C" fn(CuDevicePtr, CuDevicePtr, usize, CuStream) -> CuResult,
    pub cu_memcpy_batch_async_v2: Option<CuMemcpyBatchAsyncV2Fn>,
    pub cu_memcpy_batch_async_v1: Option<CuMemcpyBatchAsyncV1Fn>,
    pub cu_memset_d8_async: unsafe extern "C" fn(CuDevicePtr, u8, usize, CuStream) -> CuResult,
    pub cu_mem_host_register: unsafe extern "C" fn(*mut c_void, usize, c_uint) -> CuResult,
    pub cu_mem_host_unregister: unsafe extern "C" fn(*mut c_void) -> CuResult,
    pub cu_mem_host_alloc: unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> CuResult,
    pub cu_mem_free_host: unsafe extern "C" fn(*mut c_void) -> CuResult,
    pub cu_mem_host_get_device_pointer:
        unsafe extern "C" fn(*mut CuDevicePtr, *mut c_void, c_uint) -> CuResult,
    pub cu_mem_address_reserve:
        unsafe extern "C" fn(*mut CuDevicePtr, usize, usize, CuDevicePtr, u64) -> CuResult,
    pub cu_mem_address_free: unsafe extern "C" fn(CuDevicePtr, usize) -> CuResult,
    pub cu_mem_create:
        unsafe extern "C" fn(*mut CuMemHandle, usize, *const CuMemAllocationProp, u64) -> CuResult,
    pub cu_mem_release: unsafe extern "C" fn(CuMemHandle) -> CuResult,
    pub cu_mem_map: unsafe extern "C" fn(CuDevicePtr, usize, usize, CuMemHandle, u64) -> CuResult,
    pub cu_mem_unmap: unsafe extern "C" fn(CuDevicePtr, usize) -> CuResult,
    pub cu_mem_set_access:
        unsafe extern "C" fn(CuDevicePtr, usize, *const CuMemAccessDesc, usize) -> CuResult,
    pub cu_mem_get_allocation_granularity:
        unsafe extern "C" fn(*mut usize, *const CuMemAllocationProp, c_int) -> CuResult,
    pub cu_stream_create: unsafe extern "C" fn(*mut CuStream, c_uint) -> CuResult,
    pub cu_stream_destroy: unsafe extern "C" fn(CuStream) -> CuResult,
    pub cu_stream_synchronize: unsafe extern "C" fn(CuStream) -> CuResult,
    pub cu_stream_begin_capture: unsafe extern "C" fn(CuStream, c_int) -> CuResult,
    pub cu_stream_end_capture: unsafe extern "C" fn(CuStream, *mut CuGraph) -> CuResult,
    pub cu_stream_is_capturing: unsafe extern "C" fn(CuStream, *mut c_int) -> CuResult,
    pub cu_graph_instantiate: unsafe extern "C" fn(*mut CuGraphExec, CuGraph, u64) -> CuResult,
    pub cu_graph_launch: unsafe extern "C" fn(CuGraphExec, CuStream) -> CuResult,
    pub cu_graph_destroy: unsafe extern "C" fn(CuGraph) -> CuResult,
    pub cu_graph_exec_destroy: unsafe extern "C" fn(CuGraphExec) -> CuResult,
    pub cu_event_create: unsafe extern "C" fn(*mut CuEvent, c_uint) -> CuResult,
    pub cu_event_destroy: unsafe extern "C" fn(CuEvent) -> CuResult,
    pub cu_event_record: unsafe extern "C" fn(CuEvent, CuStream) -> CuResult,
    pub cu_event_synchronize: unsafe extern "C" fn(CuEvent) -> CuResult,
    pub cu_event_query: unsafe extern "C" fn(CuEvent) -> CuResult,
    pub cu_event_elapsed_time: unsafe extern "C" fn(*mut f32, CuEvent, CuEvent) -> CuResult,
    pub cu_stream_wait_event: unsafe extern "C" fn(CuStream, CuEvent, c_uint) -> CuResult,
    pub cu_stream_write_value32:
        unsafe extern "C" fn(CuStream, CuDevicePtr, u32, c_uint) -> CuResult,
    pub cu_stream_wait_value32:
        unsafe extern "C" fn(CuStream, CuDevicePtr, u32, c_uint) -> CuResult,
    pub cu_module_load_data: unsafe extern "C" fn(*mut CuModule, *const c_void) -> CuResult,
    pub cu_module_unload: unsafe extern "C" fn(CuModule) -> CuResult,
    pub cu_module_get_function:
        unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult,
    pub cu_func_set_attribute: unsafe extern "C" fn(CuFunction, c_int, c_int) -> CuResult,
    pub cu_func_get_attribute: unsafe extern "C" fn(*mut c_int, c_int, CuFunction) -> CuResult,
    pub cu_launch_kernel: unsafe extern "C" fn(
        CuFunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        CuStream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CuResult,
    pub cu_launch_kernel_ex: unsafe extern "C" fn(
        *const CuLaunchConfig,
        CuFunction,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CuResult,
    pub cu_tensor_map_encode_tiled: Option<CuTensorMapEncodeTiledFn>,
    pub cu_occupancy_max_active_blocks: Option<CuOccupancyMaxActiveBlocksFn>,
}

unsafe impl Send for CudaApi {}
unsafe impl Sync for CudaApi {}

impl CudaApi {
    pub fn load() -> Result<Self, CudaError> {
        let mut candidates = Vec::new();
        if let Ok(dir) = std::env::var("CALDERA_CUDA_LIB_DIR") {
            candidates.push(format!("{dir}/libcuda.so.1"));
        }
        candidates.push("/run/opengl-driver/lib/libcuda.so.1".to_string());
        candidates.push("libcuda.so.1".to_string());
        let lib = unsafe { load_lib(&candidates)? };
        unsafe {
            Ok(Self {
                _lib: lib,
                cu_init: load_sym(lib, "cuInit")?,
                cu_driver_get_version: load_sym(lib, "cuDriverGetVersion")?,
                cu_device_get: load_sym(lib, "cuDeviceGet")?,
                cu_device_get_name: load_sym(lib, "cuDeviceGetName")?,
                cu_device_get_attribute: load_sym(lib, "cuDeviceGetAttribute")?,
                cu_ctx_create_v4: load_sym(lib, "cuCtxCreate_v4")?,
                cu_ctx_set_current: load_sym(lib, "cuCtxSetCurrent")?,
                cu_ctx_destroy: load_sym(lib, "cuCtxDestroy_v2")?,
                cu_device_primary_ctx_set_flags: load_sym(lib, "cuDevicePrimaryCtxSetFlags_v2")
                    .or_else(|_| load_sym(lib, "cuDevicePrimaryCtxSetFlags"))?,
                cu_device_primary_ctx_retain: load_sym(lib, "cuDevicePrimaryCtxRetain")?,
                cu_device_primary_ctx_release: load_sym(lib, "cuDevicePrimaryCtxRelease_v2")
                    .or_else(|_| load_sym(lib, "cuDevicePrimaryCtxRelease"))?,
                cu_ctx_synchronize: load_sym(lib, "cuCtxSynchronize")?,
                cu_mem_get_info: load_sym(lib, "cuMemGetInfo_v2")?,
                cu_mem_alloc: load_sym(lib, "cuMemAlloc_v2")?,
                cu_mem_free: load_sym(lib, "cuMemFree_v2")?,
                cu_memcpy_htod_async: load_sym(lib, "cuMemcpyHtoDAsync_v2")?,
                cu_memcpy_dtoh: load_sym(lib, "cuMemcpyDtoH_v2")?,
                cu_memcpy_dtoh_async: load_sym(lib, "cuMemcpyDtoHAsync_v2")?,
                cu_memcpy_dtod_async: load_sym(lib, "cuMemcpyDtoDAsync_v2")?,
                cu_memcpy_batch_async_v2: load_sym(lib, "cuMemcpyBatchAsync_v2").ok(),
                cu_memcpy_batch_async_v1: load_sym(lib, "cuMemcpyBatchAsync").ok(),
                cu_memset_d8_async: load_sym(lib, "cuMemsetD8Async")?,
                cu_mem_host_register: load_sym(lib, "cuMemHostRegister_v2")?,
                cu_mem_host_unregister: load_sym(lib, "cuMemHostUnregister")?,
                cu_mem_host_alloc: load_sym(lib, "cuMemHostAlloc")?,
                cu_mem_free_host: load_sym(lib, "cuMemFreeHost")?,
                cu_mem_host_get_device_pointer: load_sym(lib, "cuMemHostGetDevicePointer_v2")?,
                cu_mem_address_reserve: load_sym(lib, "cuMemAddressReserve")?,
                cu_mem_address_free: load_sym(lib, "cuMemAddressFree")?,
                cu_mem_create: load_sym(lib, "cuMemCreate")?,
                cu_mem_release: load_sym(lib, "cuMemRelease")?,
                cu_mem_map: load_sym(lib, "cuMemMap")?,
                cu_mem_unmap: load_sym(lib, "cuMemUnmap")?,
                cu_mem_set_access: load_sym(lib, "cuMemSetAccess")?,
                cu_mem_get_allocation_granularity: load_sym(lib, "cuMemGetAllocationGranularity")?,
                cu_stream_create: load_sym(lib, "cuStreamCreate")?,
                cu_stream_destroy: load_sym(lib, "cuStreamDestroy_v2")?,
                cu_stream_synchronize: load_sym(lib, "cuStreamSynchronize")?,
                cu_stream_begin_capture: load_sym(lib, "cuStreamBeginCapture_v2")?,
                cu_stream_end_capture: load_sym(lib, "cuStreamEndCapture")?,
                cu_stream_is_capturing: load_sym(lib, "cuStreamIsCapturing")?,
                cu_graph_instantiate: load_sym(lib, "cuGraphInstantiateWithFlags")?,
                cu_graph_launch: load_sym(lib, "cuGraphLaunch")?,
                cu_graph_destroy: load_sym(lib, "cuGraphDestroy")?,
                cu_graph_exec_destroy: load_sym(lib, "cuGraphExecDestroy")?,
                cu_event_create: load_sym(lib, "cuEventCreate")?,
                cu_event_destroy: load_sym(lib, "cuEventDestroy_v2")?,
                cu_event_record: load_sym(lib, "cuEventRecord")?,
                cu_event_synchronize: load_sym(lib, "cuEventSynchronize")?,
                cu_event_query: load_sym(lib, "cuEventQuery")?,
                cu_event_elapsed_time: load_sym(lib, "cuEventElapsedTime_v2")
                    .or_else(|_| load_sym(lib, "cuEventElapsedTime"))?,
                cu_stream_wait_event: load_sym(lib, "cuStreamWaitEvent")?,
                cu_stream_write_value32: load_sym(lib, "cuStreamWriteValue32_v2")
                    .or_else(|_| load_sym(lib, "cuStreamWriteValue32"))?,
                cu_stream_wait_value32: load_sym(lib, "cuStreamWaitValue32_v2")
                    .or_else(|_| load_sym(lib, "cuStreamWaitValue32"))?,
                cu_module_load_data: load_sym(lib, "cuModuleLoadData")?,
                cu_module_unload: load_sym(lib, "cuModuleUnload")?,
                cu_module_get_function: load_sym(lib, "cuModuleGetFunction")?,
                cu_func_set_attribute: load_sym(lib, "cuFuncSetAttribute")?,
                cu_func_get_attribute: load_sym(lib, "cuFuncGetAttribute")?,
                cu_launch_kernel: load_sym(lib, "cuLaunchKernel")?,
                cu_launch_kernel_ex: load_sym(lib, "cuLaunchKernelEx")?,
                cu_tensor_map_encode_tiled: load_sym(lib, "cuTensorMapEncodeTiled").ok(),
                cu_occupancy_max_active_blocks: load_sym(
                    lib,
                    "cuOccupancyMaxActiveBlocksPerMultiprocessor",
                )
                .ok(),
            })
        }
    }
}

static CACHE_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

pub fn default_nvrtc_cache_dir() -> Option<PathBuf> {
    std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
        .map(|p| p.join("caldera").join("cubin"))
}

#[derive(Debug, Clone)]
pub struct CompiledProgram {
    pub image: Vec<u8>,
    pub is_cubin: bool,
    pub cache_key: String,
    pub cache_hit: bool,
}

pub struct NvrtcApi {
    _lib: *mut c_void,
    pub version: unsafe extern "C" fn(*mut c_int, *mut c_int) -> NvrtcResult,
    pub create_program: unsafe extern "C" fn(
        *mut NvrtcProgram,
        *const c_char,
        *const c_char,
        c_int,
        *const *const c_char,
        *const *const c_char,
    ) -> NvrtcResult,
    pub destroy_program: unsafe extern "C" fn(*mut NvrtcProgram) -> NvrtcResult,
    pub compile_program:
        unsafe extern "C" fn(NvrtcProgram, c_int, *const *const c_char) -> NvrtcResult,
    pub get_ptx_size: unsafe extern "C" fn(NvrtcProgram, *mut usize) -> NvrtcResult,
    pub get_ptx: unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> NvrtcResult,
    pub get_cubin_size: unsafe extern "C" fn(NvrtcProgram, *mut usize) -> NvrtcResult,
    pub get_cubin: unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> NvrtcResult,
    pub get_log_size: unsafe extern "C" fn(NvrtcProgram, *mut usize) -> NvrtcResult,
    pub get_log: unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> NvrtcResult,
}

unsafe impl Send for NvrtcApi {}
unsafe impl Sync for NvrtcApi {}

impl NvrtcApi {
    pub fn load() -> Result<Self, CudaError> {
        let mut candidates = Vec::new();
        if let Ok(dir) = std::env::var("CALDERA_NVRTC_LIB_DIR") {
            candidates.push(format!("{dir}/libnvrtc.so"));
        }
        candidates.push("libnvrtc.so".to_string());
        candidates.push("libnvrtc.so.13".to_string());
        let lib = unsafe { load_lib(&candidates)? };
        unsafe {
            Ok(Self {
                _lib: lib,
                version: load_sym(lib, "nvrtcVersion")?,
                create_program: load_sym(lib, "nvrtcCreateProgram")?,
                destroy_program: load_sym(lib, "nvrtcDestroyProgram")?,
                compile_program: load_sym(lib, "nvrtcCompileProgram")?,
                get_ptx_size: load_sym(lib, "nvrtcGetPTXSize")?,
                get_ptx: load_sym(lib, "nvrtcGetPTX")?,
                get_cubin_size: load_sym(lib, "nvrtcGetCUBINSize")?,
                get_cubin: load_sym(lib, "nvrtcGetCUBIN")?,
                get_log_size: load_sym(lib, "nvrtcGetProgramLogSize")?,
                get_log: load_sym(lib, "nvrtcGetProgramLog")?,
            })
        }
    }

    pub fn try_nvrtc_version(&self) -> Result<(i32, i32), CudaError> {
        let mut major = 0i32;
        let mut minor = 0i32;
        let rc = unsafe { (self.version)(&mut major, &mut minor) };
        if rc != NVRTC_SUCCESS {
            return Err(CudaError::Nvrtc(rc, "nvrtcVersion failed".to_string()));
        }
        Ok((major, minor))
    }

    pub fn nvrtc_version(&self) -> (i32, i32) {
        self.try_nvrtc_version().unwrap_or((0, 0))
    }

    pub fn compile_cached(
        &self,
        src: &str,
        arch: &str,
        cache_dir: Option<&Path>,
    ) -> Result<Vec<u8>, CudaError> {
        Ok(self
            .compile_cached_with_driver(src, arch, 0, cache_dir)?
            .image)
    }

    pub fn compile_cached_with_driver(
        &self,
        src: &str,
        arch: &str,
        driver_version: i32,
        cache_dir: Option<&Path>,
    ) -> Result<CompiledProgram, CudaError> {
        self.compile_with_driver_inner(
            "caldera_jit",
            src,
            arch,
            &[],
            driver_version,
            cache_dir,
            true,
        )
    }

    pub fn compile_uncached_with_driver(
        &self,
        src: &str,
        arch: &str,
        driver_version: i32,
        cache_dir: Option<&Path>,
    ) -> Result<CompiledProgram, CudaError> {
        self.compile_with_driver_inner(
            "caldera_jit",
            src,
            arch,
            &[],
            driver_version,
            cache_dir,
            false,
        )
    }

    pub fn compile_to_cubin_cached(
        &self,
        name: &str,
        src: &str,
        arch: &str,
        extra_opts: &[&str],
        driver_version: i32,
        cache_dir: Option<&Path>,
    ) -> Result<CompiledProgram, CudaError> {
        self.compile_with_driver_inner(name, src, arch, extra_opts, driver_version, cache_dir, true)
    }

    pub fn invalidate_cache_entry(cache_dir: &Path, cache_key: &str) {
        let _ = fs::remove_file(cache_dir.join(format!("{cache_key}.cubin")));
        let _ = fs::remove_file(cache_dir.join(format!("{cache_key}.ptx")));
    }

    pub fn load_module_with_cache_fallback(
        &self,
        rt: &CudaRuntime,
        prog: CompiledProgram,
        src: &str,
        arch: &str,
        cache_dir: Option<&Path>,
    ) -> Result<(CuModule, CompiledProgram), CudaError> {
        self.load_module_with_options_fallback(rt, prog, "caldera_jit", src, arch, &[], cache_dir)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_module_with_options_fallback(
        &self,
        rt: &CudaRuntime,
        prog: CompiledProgram,
        name: &str,
        src: &str,
        arch: &str,
        extra_opts: &[&str],
        cache_dir: Option<&Path>,
    ) -> Result<(CuModule, CompiledProgram), CudaError> {
        rt.bind_current_thread()?;
        let mut module: CuModule = std::ptr::null_mut();
        let rc = unsafe {
            (rt.api.cu_module_load_data)(&mut module, prog.image.as_ptr() as *const c_void)
        };
        if rc == CUDA_SUCCESS {
            return Ok((module, prog));
        }
        if !prog.cache_hit {
            return Err(CudaError::Driver(rc));
        }
        if let Some(dir) = cache_dir {
            Self::invalidate_cache_entry(dir, &prog.cache_key);
        }
        caldera_hal::log_warn(
            "cuda",
            &format!(
                "cuModuleLoadData failed ({rc}) on cached NVRTC artifact {}; invalidating and recompiling once",
                prog.cache_key
            ),
        );
        let fresh = self.compile_with_driver_inner(
            name,
            src,
            arch,
            extra_opts,
            rt.info.driver_version,
            cache_dir,
            false,
        )?;
        let mut fresh_module: CuModule = std::ptr::null_mut();
        unsafe {
            cu_ok((rt.api.cu_module_load_data)(
                &mut fresh_module,
                fresh.image.as_ptr() as *const c_void,
            ))?;
        }
        Ok((fresh_module, fresh))
    }

    #[allow(clippy::too_many_arguments)]
    fn compile_with_driver_inner(
        &self,
        prog_name: &str,
        src: &str,
        arch: &str,
        extra_opts: &[&str],
        driver_version: i32,
        cache_dir: Option<&Path>,
        allow_cache_read: bool,
    ) -> Result<CompiledProgram, CudaError> {
        let (nvrtc_major, nvrtc_minor) = self.try_nvrtc_version()?;
        let want_cubin = arch.starts_with("sm_");

        let mut hasher = blake3::Hasher::new();
        hasher.update(b"caldera_nvrtc_v3\0");
        hasher.update(&virtual_headers::virtual_headers_digest());
        hasher.update(arch.as_bytes());
        hasher.update(b"\0");
        hasher.update(&driver_version.to_le_bytes());
        hasher.update(&nvrtc_major.to_le_bytes());
        hasher.update(&nvrtc_minor.to_le_bytes());
        for &opt in extra_opts {
            hasher.update(opt.as_bytes());
            hasher.update(b"\0");
        }
        hasher.update(src.as_bytes());
        let hash_hex = hasher.finalize().to_hex().to_string();
        let cache_key =
            format!("{arch}_drv{driver_version}_nvrtc{nvrtc_major}_{nvrtc_minor}_{hash_hex}");

        if allow_cache_read && let Some(dir) = cache_dir {
            if want_cubin {
                let cubin_path = dir.join(format!("{cache_key}.cubin"));
                if let Ok(bytes) = fs::read(&cubin_path)
                    && !bytes.is_empty()
                {
                    return Ok(CompiledProgram {
                        image: bytes,
                        is_cubin: true,
                        cache_key,
                        cache_hit: true,
                    });
                }
            }
            let ptx_path = dir.join(format!("{cache_key}.ptx"));
            if let Ok(bytes) = fs::read(&ptx_path)
                && !bytes.is_empty()
            {
                return Ok(CompiledProgram {
                    image: bytes,
                    is_cubin: false,
                    cache_key,
                    cache_hit: true,
                });
            }
        }

        let c_src = CString::new(src)
            .map_err(|_| CudaError::InvalidArg("NVRTC source contains interior NUL".to_string()))?;
        let clean_name = if prog_name.is_empty() {
            "caldera_jit.cu".to_string()
        } else if prog_name.ends_with(".cu") {
            prog_name.to_string()
        } else {
            format!("{prog_name}.cu")
        };
        let c_name = CString::new(clean_name)
            .map_err(|_| CudaError::InvalidArg("NVRTC name contains interior NUL".to_string()))?;
        let mut c_opts = Vec::with_capacity(1 + extra_opts.len());
        c_opts.push(
            CString::new(format!("--gpu-architecture={arch}")).map_err(|_| {
                CudaError::InvalidArg("NVRTC arch contains interior NUL".to_string())
            })?,
        );
        for &opt in extra_opts {
            c_opts.push(CString::new(opt).map_err(|_| {
                CudaError::InvalidArg("NVRTC option contains interior NUL".to_string())
            })?);
        }
        let opt_ptrs: Vec<*const c_char> = c_opts.iter().map(|s| s.as_ptr()).collect();
        let vhdrs = virtual_headers::PreparedVirtualHeaders::global();
        let mut prog: NvrtcProgram = std::ptr::null_mut();
        unsafe {
            let r = (self.create_program)(
                &mut prog,
                c_src.as_ptr(),
                c_name.as_ptr(),
                vhdrs.count(),
                vhdrs.header_ptrs(),
                vhdrs.include_name_ptrs(),
            );
            if r != NVRTC_SUCCESS {
                return Err(CudaError::Nvrtc(r, String::new()));
            }
            let cr = (self.compile_program)(prog, opt_ptrs.len() as c_int, opt_ptrs.as_ptr());
            if cr != NVRTC_SUCCESS {
                let mut lsz = 0usize;
                (self.get_log_size)(prog, &mut lsz);
                let mut log = vec![0u8; lsz.max(1)];
                if lsz > 0 {
                    (self.get_log)(prog, log.as_mut_ptr() as *mut c_char);
                }
                (self.destroy_program)(&mut prog);
                return Err(CudaError::Nvrtc(
                    cr,
                    String::from_utf8_lossy(&log).into_owned(),
                ));
            }

            let mut is_cubin = false;
            let mut image = Vec::new();
            if want_cubin {
                let mut cubin_sz = 0usize;
                if (self.get_cubin_size)(prog, &mut cubin_sz) == NVRTC_SUCCESS && cubin_sz > 0 {
                    image.resize(cubin_sz, 0);
                    let gr = (self.get_cubin)(prog, image.as_mut_ptr() as *mut c_char);
                    if gr == NVRTC_SUCCESS {
                        is_cubin = true;
                    } else {
                        image.clear();
                    }
                }
            }
            if image.is_empty() {
                let mut ptx_sz = 0usize;
                let sr = (self.get_ptx_size)(prog, &mut ptx_sz);
                if sr != NVRTC_SUCCESS {
                    (self.destroy_program)(&mut prog);
                    return Err(CudaError::Nvrtc(sr, "nvrtcGetPTXSize failed".to_string()));
                }
                image.resize(ptx_sz, 0);
                let gr = (self.get_ptx)(prog, image.as_mut_ptr() as *mut c_char);
                if gr != NVRTC_SUCCESS {
                    (self.destroy_program)(&mut prog);
                    return Err(CudaError::Nvrtc(gr, "nvrtcGetPTX failed".to_string()));
                }
            }
            (self.destroy_program)(&mut prog);

            if let Some(dir) = cache_dir {
                let actual_ext = if is_cubin { "cubin" } else { "ptx" };
                let final_path = dir.join(format!("{cache_key}.{actual_ext}"));
                if let Some(parent) = final_path.parent() {
                    let _ = fs::create_dir_all(parent);
                }
                let seq = CACHE_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
                let tmp = final_path
                    .with_extension(format!("{actual_ext}.tmp.{}.{seq}", std::process::id()));
                let write_res = (|| -> std::io::Result<()> {
                    use std::io::Write;
                    let mut f = fs::OpenOptions::new()
                        .write(true)
                        .create_new(true)
                        .open(&tmp)?;
                    f.write_all(&image)?;
                    f.sync_all()?;
                    Ok(())
                })();
                if write_res.is_ok() {
                    if fs::rename(&tmp, &final_path).is_err() {
                        let _ = fs::remove_file(&tmp);
                    }
                } else {
                    let _ = fs::remove_file(&tmp);
                }
            }

            Ok(CompiledProgram {
                image,
                is_cubin,
                cache_key,
                cache_hit: false,
            })
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuCaps {
    pub tc_sm80: bool,
    pub fp8_tc: bool,
    pub pdl: bool,
    pub tma: bool,
    pub l2_hints: bool,
    pub mxfp_block_tc: bool,
}

#[derive(Debug, Clone)]
pub struct CudaDeviceInfo {
    pub name: String,
    pub cc_major: i32,
    pub cc_minor: i32,
    pub driver_version: i32,
    pub sm_count: i32,
    pub l2_bytes: i32,
    pub smem_per_sm: i32,
    pub smem_per_cta: i32,
    pub vram_free: usize,
    pub vram_total: usize,
    pub can_stream_mem_ops: bool,
    pub mem_clock_khz: i32,
    pub mem_bus_width_bits: i32,
}

impl CudaDeviceInfo {
    pub fn vram_roofline_gb_s(&self) -> f64 {
        if self.mem_clock_khz <= 0 || self.mem_bus_width_bits <= 0 {
            return 0.0;
        }
        2.0 * (self.mem_clock_khz as f64 * 1e3) * (self.mem_bus_width_bits as f64 / 8.0) / 1e9
    }

    pub fn caps(&self) -> GpuCaps {
        let cc = (self.cc_major, self.cc_minor);
        GpuCaps {
            tc_sm80: self.cc_major >= 8,
            fp8_tc: cc >= (8, 9),
            pdl: self.cc_major >= 9,
            tma: self.cc_major >= 9,
            l2_hints: self.cc_major >= 9,
            mxfp_block_tc: self.is_sm120(),
        }
    }

    pub fn is_sm120(&self) -> bool {
        self.cc_major == 12 && self.cc_minor == 0
    }

    pub fn is_sm89(&self) -> bool {
        self.cc_major == 8 && self.cc_minor == 9
    }

    pub fn arch_family(&self) -> String {
        if self.is_sm120() {
            "sm_120f".to_string()
        } else {
            format!("sm_{}{}", self.cc_major, self.cc_minor)
        }
    }

    pub fn arch_accelerated(&self) -> String {
        if self.is_sm120() {
            "sm_120a".to_string()
        } else {
            format!("sm_{}{}", self.cc_major, self.cc_minor)
        }
    }
}

pub struct CudaRuntime {
    pub api: CudaApi,
    pub device: CuDevice,
    pub ctx: CuContext,
    pub compute_stream: CuStream,
    pub copy_stream: CuStream,
    pub side_stream: CuStream,
    pub info: CudaDeviceInfo,
}

unsafe impl Send for CudaRuntime {}
unsafe impl Sync for CudaRuntime {}

impl CudaRuntime {
    pub fn caps(&self) -> GpuCaps {
        self.info.caps()
    }

    pub fn pdl_arg(&self, enable_pdl: bool) -> u32 {
        u32::from(enable_pdl && self.info.caps().pdl)
    }

    pub fn new(device_id: i32) -> Result<Arc<Self>, CudaError> {
        let ordinal = device_id;
        let api = CudaApi::load()?;
        unsafe {
            cu_ok((api.cu_init)(0))?;
            let mut driver_version = 0i32;
            cu_ok((api.cu_driver_get_version)(&mut driver_version))?;
            let mut device: CuDevice = 0;
            cu_ok((api.cu_device_get)(&mut device, ordinal))?;
            let mut name_buf = [0i8; 128];
            cu_ok((api.cu_device_get_name)(name_buf.as_mut_ptr(), 128, device))?;
            let name = CStr::from_ptr(name_buf.as_ptr())
                .to_string_lossy()
                .into_owned();
            let get_attr = |attr: c_int| -> Result<i32, CudaError> {
                let mut v = 0i32;
                cu_ok((api.cu_device_get_attribute)(&mut v, attr, device))?;
                Ok(v)
            };
            let cc_major = get_attr(CU_DEV_ATTR_CC_MAJOR)?;
            let cc_minor = get_attr(CU_DEV_ATTR_CC_MINOR)?;
            let sm_count = get_attr(CU_DEV_ATTR_MULTIPROCESSOR_COUNT)?;
            let l2_bytes = get_attr(CU_DEV_ATTR_L2_CACHE_SIZE)?;
            let smem_per_sm = get_attr(CU_DEV_ATTR_MAX_SMEM_PER_MP)?;
            let smem_per_cta = get_attr(CU_DEV_ATTR_MAX_SMEM_PER_BLOCK_OPTIN)?;
            let can_stream_mem_ops =
                get_attr(CU_DEV_ATTR_CAN_USE_STREAM_MEM_OPS_V1).unwrap_or(0) != 0;
            let mem_clock_khz = get_attr(CU_DEV_ATTR_MEMORY_CLOCK_RATE).unwrap_or(0);
            let mem_bus_width_bits = get_attr(CU_DEV_ATTR_GLOBAL_MEMORY_BUS_WIDTH).unwrap_or(0);

            struct PrimaryCtxGuard {
                release_fn: unsafe extern "C" fn(CuDevice) -> CuResult,
                device: CuDevice,
                active: bool,
            }
            impl Drop for PrimaryCtxGuard {
                fn drop(&mut self) {
                    if self.active {
                        unsafe {
                            let _ = (self.release_fn)(self.device);
                        }
                    }
                }
            }

            let mut ctx: CuContext = std::ptr::null_mut();
            let _ = (api.cu_device_primary_ctx_set_flags)(device, CU_CTX_SCHED_BLOCKING_SYNC);
            cu_ok((api.cu_device_primary_ctx_retain)(&mut ctx, device))?;
            let mut ctx_guard = PrimaryCtxGuard {
                release_fn: api.cu_device_primary_ctx_release,
                device,
                active: true,
            };
            cu_ok((api.cu_ctx_set_current)(ctx))?;
            let mut vram_free = 0usize;
            let mut vram_total = 0usize;
            cu_ok((api.cu_mem_get_info)(&mut vram_free, &mut vram_total))?;

            let mut compute_stream: CuStream = std::ptr::null_mut();
            let mut copy_stream: CuStream = std::ptr::null_mut();
            let mut side_stream: CuStream = std::ptr::null_mut();
            cu_ok((api.cu_stream_create)(
                &mut compute_stream,
                CU_STREAM_NON_BLOCKING,
            ))?;
            if let Err(e) = cu_ok((api.cu_stream_create)(
                &mut copy_stream,
                CU_STREAM_NON_BLOCKING,
            )) {
                let _ = (api.cu_stream_destroy)(compute_stream);
                return Err(e);
            }
            if let Err(e) = cu_ok((api.cu_stream_create)(
                &mut side_stream,
                CU_STREAM_NON_BLOCKING,
            )) {
                let _ = (api.cu_stream_destroy)(copy_stream);
                let _ = (api.cu_stream_destroy)(compute_stream);
                return Err(e);
            }
            ctx_guard.active = false;

            Ok(Arc::new(Self {
                api,
                device,
                ctx,
                compute_stream,
                copy_stream,
                side_stream,
                info: CudaDeviceInfo {
                    name,
                    cc_major,
                    cc_minor,
                    driver_version,
                    sm_count,
                    l2_bytes,
                    smem_per_sm,
                    smem_per_cta,
                    vram_free,
                    vram_total,
                    can_stream_mem_ops,
                    mem_clock_khz,
                    mem_bus_width_bits,
                },
            }))
        }
    }

    pub fn bind_current_thread(&self) -> Result<(), CudaError> {
        unsafe { cu_ok((self.api.cu_ctx_set_current)(self.ctx)) }
    }

    pub fn free_vram(&self) -> Result<(usize, usize), CudaError> {
        self.bind_current_thread()?;
        let mut free = 0usize;
        let mut total = 0usize;
        unsafe { cu_ok((self.api.cu_mem_get_info)(&mut free, &mut total))? };
        Ok((free, total))
    }

    pub fn alloc_bytes(&self, bytes: usize) -> Result<CuDevicePtr, CudaError> {
        let sz = bytes.max(1);
        let mut ptr: CuDevicePtr = 0;
        unsafe { cu_ok((self.api.cu_mem_alloc)(&mut ptr, sz))? };
        Ok(ptr)
    }

    pub fn free_bytes(&self, ptr: CuDevicePtr) -> Result<(), CudaError> {
        if ptr == 0 {
            return Ok(());
        }
        unsafe { cu_ok((self.api.cu_mem_free)(ptr)) }
    }

    pub fn memset_async(
        &self,
        dst: CuDevicePtr,
        val: u8,
        bytes: usize,
        stream: CuStream,
    ) -> Result<(), CudaError> {
        if bytes == 0 {
            return Ok(());
        }
        unsafe { cu_ok((self.api.cu_memset_d8_async)(dst, val, bytes, stream)) }
    }

    pub fn copy_htod_async<T>(
        &self,
        dst: CuDevicePtr,
        src: &[T],
        stream: CuStream,
    ) -> Result<(), CudaError> {
        let bytes = std::mem::size_of_val(src);
        if bytes == 0 {
            return Ok(());
        }
        unsafe {
            cu_ok((self.api.cu_memcpy_htod_async)(
                dst,
                src.as_ptr() as *const c_void,
                bytes,
                stream,
            ))
        }
    }

    #[allow(clippy::missing_safety_doc)]
    pub unsafe fn copy_htod_raw_async(
        &self,
        dst: CuDevicePtr,
        src: *const u8,
        bytes: usize,
        stream: CuStream,
    ) -> Result<(), CudaError> {
        if bytes == 0 {
            return Ok(());
        }
        unsafe {
            cu_ok((self.api.cu_memcpy_htod_async)(
                dst,
                src as *const c_void,
                bytes,
                stream,
            ))
        }
    }

    pub fn copy_dtoh_async<T>(
        &self,
        dst: &mut [T],
        src: CuDevicePtr,
        stream: CuStream,
    ) -> Result<(), CudaError> {
        let bytes = std::mem::size_of_val(dst);
        if bytes == 0 {
            return Ok(());
        }
        unsafe {
            cu_ok((self.api.cu_memcpy_dtoh_async)(
                dst.as_mut_ptr() as *mut c_void,
                src,
                bytes,
                stream,
            ))
        }
    }

    #[allow(clippy::missing_safety_doc)]
    pub unsafe fn copy_dtoh_raw_async(
        &self,
        dst: *mut u8,
        src: CuDevicePtr,
        bytes: usize,
        stream: CuStream,
    ) -> Result<(), CudaError> {
        if bytes == 0 {
            return Ok(());
        }
        unsafe {
            cu_ok((self.api.cu_memcpy_dtoh_async)(
                dst as *mut c_void,
                src,
                bytes,
                stream,
            ))
        }
    }

    pub fn copy_dtod_async(
        &self,
        dst: CuDevicePtr,
        src: CuDevicePtr,
        bytes: usize,
        stream: CuStream,
    ) -> Result<(), CudaError> {
        if bytes == 0 {
            return Ok(());
        }
        unsafe { cu_ok((self.api.cu_memcpy_dtod_async)(dst, src, bytes, stream)) }
    }

    pub fn copy_htod_pinned_async(
        &self,
        dst: u64,
        src: &PinnedHostMmap,
        byte_off: usize,
        len: usize,
        stream: CuStream,
    ) -> Result<(), CudaError> {
        let end = byte_off.checked_add(len).ok_or_else(|| {
            CudaError::InvalidArg("copy_htod_pinned_async offset overflow".into())
        })?;
        if end > src.len() {
            return Err(CudaError::OutOfArena);
        }
        if len == 0 {
            return Ok(());
        }
        unsafe {
            cu_ok((self.api.cu_memcpy_htod_async)(
                dst,
                src.as_ptr().add(byte_off) as *const c_void,
                len,
                stream,
            ))
        }
    }

    pub fn copy_dtoh_pinned_async(
        &self,
        dst: &mut PinnedHostMmap,
        byte_off: usize,
        src: u64,
        len: usize,
        stream: CuStream,
    ) -> Result<(), CudaError> {
        let end = byte_off.checked_add(len).ok_or_else(|| {
            CudaError::InvalidArg("copy_dtoh_pinned_async offset overflow".into())
        })?;
        if end > dst.len() {
            return Err(CudaError::OutOfArena);
        }
        if len == 0 {
            return Ok(());
        }
        unsafe {
            cu_ok((self.api.cu_memcpy_dtoh_async)(
                dst.as_mut_ptr().add(byte_off) as *mut c_void,
                src,
                len,
                stream,
            ))
        }
    }

    pub fn copy_htod_slice_async<T: Copy>(
        &self,
        dst: u64,
        src: &[T],
        stream: CuStream,
    ) -> Result<(), CudaError> {
        self.copy_htod_async(dst, src, stream)
    }

    pub fn copy_dtoh_slice_async<T: Copy>(
        &self,
        dst: &mut [T],
        src: u64,
        stream: CuStream,
    ) -> Result<(), CudaError> {
        self.copy_dtoh_async(dst, src, stream)
    }

    pub fn copy_htod_sync<T>(&self, dst: CuDevicePtr, src: &[T]) -> Result<(), CudaError> {
        self.copy_htod_async(dst, src, self.compute_stream)?;
        self.blocking_sync_compute()
    }

    pub fn copy_dtoh_sync<T>(&self, dst: &mut [T], src: CuDevicePtr) -> Result<(), CudaError> {
        self.blocking_sync_compute()?;
        let bytes = std::mem::size_of_val(dst);
        if bytes == 0 {
            return Ok(());
        }
        unsafe {
            cu_ok((self.api.cu_memcpy_dtoh)(
                dst.as_mut_ptr() as *mut c_void,
                src,
                bytes,
            ))
        }
    }

    pub fn blocking_sync_compute(&self) -> Result<(), CudaError> {
        self.blocking_sync_stream(self.compute_stream)
    }

    pub fn blocking_sync_copy(&self) -> Result<(), CudaError> {
        self.blocking_sync_stream(self.copy_stream)
    }

    pub fn blocking_sync_side(&self) -> Result<(), CudaError> {
        self.blocking_sync_stream(self.side_stream)
    }

    pub fn create_stream(&self) -> Result<CuStream, CudaError> {
        let mut s: CuStream = std::ptr::null_mut();
        unsafe { cu_ok((self.api.cu_stream_create)(&mut s, CU_STREAM_NON_BLOCKING))? };
        Ok(s)
    }

    pub fn destroy_stream(&self, stream: CuStream) -> Result<(), CudaError> {
        if stream.is_null() {
            return Ok(());
        }
        unsafe { cu_ok((self.api.cu_stream_destroy)(stream)) }
    }

    pub fn create_event_disable_timing(&self) -> Result<CuEvent, CudaError> {
        let mut ev: CuEvent = std::ptr::null_mut();
        unsafe { cu_ok((self.api.cu_event_create)(&mut ev, CU_EVENT_DISABLE_TIMING))? };
        Ok(ev)
    }

    pub fn is_stream_capturing(&self, stream: CuStream) -> Result<bool, CudaError> {
        let mut status: c_int = 0;
        unsafe { cu_ok((self.api.cu_stream_is_capturing)(stream, &mut status))? };
        Ok(status != 0)
    }

    pub fn fork_stream(
        &self,
        main_stream: CuStream,
        side_stream: CuStream,
        fork_event: CuEvent,
    ) -> Result<(), CudaError> {
        self.record_event(fork_event, main_stream)?;
        self.stream_wait_event(side_stream, fork_event)
    }

    pub fn join_stream(
        &self,
        main_stream: CuStream,
        side_stream: CuStream,
        join_event: CuEvent,
    ) -> Result<(), CudaError> {
        self.record_event(join_event, side_stream)?;
        self.stream_wait_event(main_stream, join_event)
    }

    pub fn has_memcpy_batch_async(&self) -> bool {
        self.api.cu_memcpy_batch_async_v2.is_some() || self.api.cu_memcpy_batch_async_v1.is_some()
    }

    pub fn memcpy_htod_batch_async(
        &self,
        dsts: &[CuDevicePtr],
        srcs: &[*const c_void],
        sizes: &[usize],
        stream: CuStream,
    ) -> Result<(), CudaError> {
        if dsts.len() != srcs.len() || dsts.len() != sizes.len() {
            return Err(CudaError::InvalidArg(format!(
                "memcpy_htod_batch_async length mismatch: dsts={} srcs={} sizes={}",
                dsts.len(),
                srcs.len(),
                sizes.len()
            )));
        }
        if dsts.is_empty() {
            return Ok(());
        }

        let mut nz_dsts: Vec<CuDevicePtr> = Vec::with_capacity(dsts.len());
        let mut nz_srcs: Vec<CuDevicePtr> = Vec::with_capacity(srcs.len());
        let mut nz_sizes: Vec<usize> = Vec::with_capacity(sizes.len());
        for i in 0..dsts.len() {
            if sizes[i] > 0 {
                nz_dsts.push(dsts[i]);
                nz_srcs.push(srcs[i] as usize as CuDevicePtr);
                nz_sizes.push(sizes[i]);
            }
        }
        if nz_dsts.is_empty() {
            return Ok(());
        }

        if !stream.is_null() && self.has_memcpy_batch_async() {
            let mut attr = CuMemcpyAttributes {
                src_access_order: CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
                src_loc_hint: CuMemLocation::default(),
                dst_loc_hint: CuMemLocation::default(),
                flags: CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE,
            };
            let mut attr_idx = 0usize;
            let rc = unsafe {
                if let Some(f2) = self.api.cu_memcpy_batch_async_v2 {
                    f2(
                        nz_dsts.as_mut_ptr(),
                        nz_srcs.as_mut_ptr(),
                        nz_sizes.as_mut_ptr(),
                        nz_dsts.len(),
                        &mut attr,
                        &mut attr_idx,
                        1,
                        stream,
                    )
                } else if let Some(f1) = self.api.cu_memcpy_batch_async_v1 {
                    let mut fail_idx = 0usize;
                    f1(
                        nz_dsts.as_mut_ptr(),
                        nz_srcs.as_mut_ptr(),
                        nz_sizes.as_mut_ptr(),
                        nz_dsts.len(),
                        &mut attr,
                        &mut attr_idx,
                        1,
                        &mut fail_idx,
                        stream,
                    )
                } else {
                    801
                }
            };
            if rc == CUDA_SUCCESS {
                return Ok(());
            }
            if rc != 801 {
                return Err(CudaError::Driver(rc));
            }
        }

        for i in 0..nz_dsts.len() {
            unsafe {
                cu_ok((self.api.cu_memcpy_htod_async)(
                    nz_dsts[i],
                    nz_srcs[i] as usize as *const c_void,
                    nz_sizes[i],
                    stream,
                ))?;
            }
        }
        Ok(())
    }

    pub fn blocking_sync_stream(&self, stream: CuStream) -> Result<(), CudaError> {
        struct RawBlockingEvent<'a> {
            rt: &'a CudaRuntime,
            ev: CuEvent,
        }
        impl Drop for RawBlockingEvent<'_> {
            fn drop(&mut self) {
                if !self.ev.is_null() {
                    let _ = self.rt.destroy_event(self.ev);
                }
            }
        }
        self.bind_current_thread()?;
        let ev = self.create_blocking_event()?;
        let guard = RawBlockingEvent { rt: self, ev };
        self.record_event(guard.ev, stream)?;
        self.synchronize_event(guard.ev)
    }

    pub fn create_blocking_event(&self) -> Result<CuEvent, CudaError> {
        let mut ev: CuEvent = std::ptr::null_mut();
        unsafe {
            cu_ok((self.api.cu_event_create)(
                &mut ev,
                CU_EVENT_BLOCKING_SYNC | CU_EVENT_DISABLE_TIMING,
            ))?;
        }
        Ok(ev)
    }

    pub fn create_timing_event(&self) -> Result<CuEvent, CudaError> {
        let mut ev: CuEvent = std::ptr::null_mut();
        unsafe {
            cu_ok((self.api.cu_event_create)(&mut ev, CU_EVENT_BLOCKING_SYNC))?;
        }
        Ok(ev)
    }

    pub fn event_elapsed_ms(&self, start: CuEvent, end: CuEvent) -> Result<f32, CudaError> {
        let mut ms = 0.0f32;
        unsafe {
            cu_ok((self.api.cu_event_elapsed_time)(&mut ms, start, end))?;
        }
        Ok(ms)
    }

    pub fn destroy_event(&self, event: CuEvent) -> Result<(), CudaError> {
        if event.is_null() {
            return Ok(());
        }
        unsafe { cu_ok((self.api.cu_event_destroy)(event)) }
    }

    pub fn record_event(&self, event: CuEvent, stream: CuStream) -> Result<(), CudaError> {
        unsafe { cu_ok((self.api.cu_event_record)(event, stream)) }
    }

    pub fn synchronize_event(&self, event: CuEvent) -> Result<(), CudaError> {
        unsafe { cu_ok((self.api.cu_event_synchronize)(event)) }
    }

    pub fn event_is_ready(&self, event: CuEvent) -> Result<bool, CudaError> {
        let rc = unsafe { (self.api.cu_event_query)(event) };
        if rc == CUDA_SUCCESS {
            Ok(true)
        } else if rc == 600 {
            Ok(false)
        } else {
            Err(CudaError::Driver(rc))
        }
    }

    pub fn stream_wait_event(&self, stream: CuStream, event: CuEvent) -> Result<(), CudaError> {
        unsafe { cu_ok((self.api.cu_stream_wait_event)(stream, event, 0)) }
    }

    pub fn can_stream_mem_ops(&self) -> bool {
        self.info.can_stream_mem_ops
    }

    pub fn stream_write_value32(
        &self,
        stream: CuStream,
        addr: CuDevicePtr,
        value: u32,
        flags: c_uint,
    ) -> Result<(), CudaError> {
        if !self.info.can_stream_mem_ops {
            return Err(CudaError::Unsupported(
                "stream mem ops not supported on device".to_string(),
            ));
        }
        unsafe {
            cu_ok((self.api.cu_stream_write_value32)(
                stream, addr, value, flags,
            ))
        }
    }

    pub fn stream_wait_value32(
        &self,
        stream: CuStream,
        addr: CuDevicePtr,
        value: u32,
        flags: c_uint,
    ) -> Result<(), CudaError> {
        if !self.info.can_stream_mem_ops {
            return Err(CudaError::Unsupported(
                "stream mem ops not supported on device".to_string(),
            ));
        }
        unsafe {
            cu_ok((self.api.cu_stream_wait_value32)(
                stream, addr, value, flags,
            ))
        }
    }

    pub fn copy_htod_async_raw(
        &self,
        dst: CuDevicePtr,
        src: *const c_void,
        bytes: usize,
        stream: CuStream,
    ) -> Result<(), CudaError> {
        if bytes == 0 {
            return Ok(());
        }
        unsafe { cu_ok((self.api.cu_memcpy_htod_async)(dst, src, bytes, stream)) }
    }

    pub fn copy_dtoh_async_raw(
        &self,
        dst: *mut c_void,
        src: CuDevicePtr,
        bytes: usize,
        stream: CuStream,
    ) -> Result<(), CudaError> {
        if bytes == 0 {
            return Ok(());
        }
        unsafe { cu_ok((self.api.cu_memcpy_dtoh_async)(dst, src, bytes, stream)) }
    }

    pub fn set_func_max_dynamic_smem(
        &self,
        func: CuFunction,
        bytes: usize,
    ) -> Result<(), CudaError> {
        unsafe {
            cu_ok((self.api.cu_func_set_attribute)(
                func,
                CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                bytes as c_int,
            ))
        }
    }

    pub fn func_static_smem_bytes(&self, func: CuFunction) -> Result<usize, CudaError> {
        let mut bytes = 0i32;
        unsafe {
            cu_ok((self.api.cu_func_get_attribute)(
                &mut bytes,
                CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
                func,
            ))?;
        }
        Ok(bytes.max(0) as usize)
    }

    pub fn max_active_blocks_per_sm(
        &self,
        func: CuFunction,
        block_size: i32,
        dynamic_smem: usize,
    ) -> Result<i32, CudaError> {
        let Some(f) = self.api.cu_occupancy_max_active_blocks else {
            return Ok(1);
        };
        let mut num_blocks = 0i32;
        unsafe { cu_ok(f(&mut num_blocks, func, block_size, dynamic_smem))? };
        Ok(num_blocks.max(1))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_tensor_map_2d(
        &self,
        data_type: c_int,
        base: CuDevicePtr,
        width: u64,
        height: u64,
        row_stride_bytes: u64,
        box_w: u32,
        box_h: u32,
        swizzle: c_int,
        l2_promotion: c_int,
    ) -> Result<CuTensorMap, CudaError> {
        let f = self.api.cu_tensor_map_encode_tiled.ok_or_else(|| {
            CudaError::Unsupported("cuTensorMapEncodeTiled not available".to_string())
        })?;
        let mut tm = CuTensorMap::default();
        let dim = [width, height];
        let strides = [row_stride_bytes];
        let box_dim = [box_w, box_h];
        let elem_strides = [1u32, 1u32];
        unsafe {
            cu_ok(f(
                &mut tm,
                data_type,
                2,
                base as usize as *mut c_void,
                dim.as_ptr(),
                strides.as_ptr(),
                box_dim.as_ptr(),
                elem_strides.as_ptr(),
                CU_TENSOR_MAP_INTERLEAVE_NONE,
                swizzle,
                l2_promotion,
                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
            ))?;
        }
        Ok(tm)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_tensor_map_3d(
        &self,
        data_type: c_int,
        base: CuDevicePtr,
        d0: u64,
        d1: u64,
        d2: u64,
        s0_bytes: u64,
        s1_bytes: u64,
        box0: u32,
        box1: u32,
        box2: u32,
        swizzle: c_int,
        l2_promotion: c_int,
    ) -> Result<CuTensorMap, CudaError> {
        let f = self.api.cu_tensor_map_encode_tiled.ok_or_else(|| {
            CudaError::Unsupported("cuTensorMapEncodeTiled not available".to_string())
        })?;
        let mut tm = CuTensorMap::default();
        let dim = [d0, d1, d2];
        let strides = [s0_bytes, s1_bytes];
        let box_dim = [box0, box1, box2];
        let elem_strides = [1u32, 1u32, 1u32];
        unsafe {
            cu_ok(f(
                &mut tm,
                data_type,
                3,
                base as usize as *mut c_void,
                dim.as_ptr(),
                strides.as_ptr(),
                box_dim.as_ptr(),
                elem_strides.as_ptr(),
                CU_TENSOR_MAP_INTERLEAVE_NONE,
                swizzle,
                l2_promotion,
                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
            ))?;
        }
        Ok(tm)
    }
}

impl Drop for CudaRuntime {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.api.cu_ctx_set_current)(self.ctx);
            let _ = (self.api.cu_stream_destroy)(self.side_stream);
            let _ = (self.api.cu_stream_destroy)(self.copy_stream);
            let _ = (self.api.cu_stream_destroy)(self.compute_stream);
            let _ = (self.api.cu_ctx_set_current)(std::ptr::null_mut());
            let _ = (self.api.cu_device_primary_ctx_release)(self.device);
        }
    }
}

pub struct OwnedCuEvent {
    rt: Arc<CudaRuntime>,
    event: CuEvent,
}

pub type CuEventGuard = OwnedCuEvent;

unsafe impl Send for OwnedCuEvent {}
unsafe impl Sync for OwnedCuEvent {}

impl OwnedCuEvent {
    pub fn new(rt: impl CudaRuntimeRef, flags: u32) -> Result<Self, CudaError> {
        let rt = rt.into_runtime_arc();
        rt.bind_current_thread()?;
        let mut event: CuEvent = std::ptr::null_mut();
        unsafe {
            cu_ok((rt.api.cu_event_create)(&mut event, flags as c_uint))?;
        }
        Ok(Self { rt, event })
    }

    pub fn new_blocking(rt: impl CudaRuntimeRef) -> Result<Self, CudaError> {
        Self::new(rt, CU_EVENT_BLOCKING_SYNC | CU_EVENT_DISABLE_TIMING)
    }

    pub fn new_disable_timing(rt: impl CudaRuntimeRef) -> Result<Self, CudaError> {
        Self::new(rt, CU_EVENT_DISABLE_TIMING)
    }

    pub fn new_timing(rt: impl CudaRuntimeRef) -> Result<Self, CudaError> {
        Self::new(rt, CU_EVENT_BLOCKING_SYNC)
    }

    pub fn from_raw(rt: impl CudaRuntimeRef, event: CuEvent) -> Self {
        Self {
            rt: rt.into_runtime_arc(),
            event,
        }
    }

    pub fn raw(&self) -> CuEvent {
        self.event
    }

    pub fn into_raw(mut self) -> CuEvent {
        let ev = self.event;
        self.event = std::ptr::null_mut();
        ev
    }

    pub fn record(&self, stream: CuStream) -> Result<(), CudaError> {
        self.rt.record_event(self.event, stream)
    }

    pub fn synchronize(&self) -> Result<(), CudaError> {
        self.rt.synchronize_event(self.event)
    }

    pub fn query_ready(&self) -> Result<bool, CudaError> {
        self.rt.event_is_ready(self.event)
    }

    pub fn is_ready(&self) -> Result<bool, CudaError> {
        self.query_ready()
    }

    pub fn stream_wait(&self, stream: CuStream) -> Result<(), CudaError> {
        self.rt.stream_wait_event(stream, self.event)
    }

    pub fn elapsed_ms_since(&self, start: &OwnedCuEvent) -> Result<f32, CudaError> {
        self.rt.event_elapsed_ms(start.event, self.event)
    }

    pub fn runtime(&self) -> &Arc<CudaRuntime> {
        &self.rt
    }
}

impl Drop for OwnedCuEvent {
    fn drop(&mut self) {
        if !self.event.is_null() {
            let _ = self.rt.bind_current_thread();
            let _ = self.rt.destroy_event(self.event);
            self.event = std::ptr::null_mut();
        }
    }
}

pub struct CoarseVmmPool {
    rt: Arc<CudaRuntime>,
    location_type: c_int,
    va_base: CuDevicePtr,
    reserved_bytes: usize,
    slab_bytes: usize,
    handles: Vec<Option<CuMemHandle>>,
}

unsafe impl Send for CoarseVmmPool {}
unsafe impl Sync for CoarseVmmPool {}

impl CoarseVmmPool {
    pub fn new_vram(
        rt: impl CudaRuntimeRef,
        max_bytes: usize,
        slab_bytes: usize,
    ) -> Result<Self, CudaError> {
        Self::new_inner(
            rt.into_runtime_arc(),
            CU_MEM_LOCATION_TYPE_DEVICE,
            max_bytes,
            slab_bytes,
        )
    }

    pub fn new_host(
        rt: impl CudaRuntimeRef,
        max_bytes: usize,
        slab_bytes: usize,
    ) -> Result<Self, CudaError> {
        Self::new_inner(
            rt.into_runtime_arc(),
            CU_MEM_LOCATION_TYPE_HOST,
            max_bytes,
            slab_bytes,
        )
    }

    fn alloc_prop(rt: &CudaRuntime, location_type: c_int) -> CuMemAllocationProp {
        CuMemAllocationProp {
            r#type: CU_MEM_ALLOCATION_TYPE_PINNED,
            location: CuMemLocation {
                r#type: location_type,
                id: if location_type == CU_MEM_LOCATION_TYPE_DEVICE {
                    rt.device
                } else {
                    0
                },
            },
            ..Default::default()
        }
    }

    fn new_inner(
        rt: Arc<CudaRuntime>,
        location_type: c_int,
        max_bytes: usize,
        slab_bytes: usize,
    ) -> Result<Self, CudaError> {
        if slab_bytes == 0 {
            return Err(CudaError::InvalidArg(
                "CoarseVmmPool slab_bytes must be > 0".to_string(),
            ));
        }
        rt.bind_current_thread()?;
        let prop = Self::alloc_prop(&rt, location_type);
        let mut min_gran: usize = 0;
        unsafe {
            cu_ok((rt.api.cu_mem_get_allocation_granularity)(
                &mut min_gran,
                &prop,
                CU_MEM_ALLOC_GRANULARITY_MINIMUM,
            ))?;
        }
        if min_gran == 0 || !slab_bytes.is_multiple_of(min_gran) {
            return Err(CudaError::InvalidArg(format!(
                "CoarseVmmPool slab_bytes {} must be a non-zero multiple of granularity {}",
                slab_bytes, min_gran
            )));
        }
        let count = max_bytes / slab_bytes;
        if count == 0 {
            return Err(CudaError::InvalidArg(format!(
                "CoarseVmmPool max_bytes {} smaller than slab_bytes {}",
                max_bytes, slab_bytes
            )));
        }
        let reserved = count.checked_mul(slab_bytes).ok_or_else(|| {
            CudaError::InvalidArg("CoarseVmmPool reserved_bytes overflow".to_string())
        })?;
        let mut va_base: CuDevicePtr = 0;
        unsafe {
            cu_ok((rt.api.cu_mem_address_reserve)(
                &mut va_base,
                reserved,
                slab_bytes,
                0,
                0,
            ))?;
        }
        Ok(Self {
            rt,
            location_type,
            va_base,
            reserved_bytes: reserved,
            slab_bytes,
            handles: vec![None; count],
        })
    }

    pub fn runtime(&self) -> &Arc<CudaRuntime> {
        &self.rt
    }

    pub fn map_slab(&mut self, idx: usize) -> Result<CuDevicePtr, CudaError> {
        if idx >= self.handles.len() {
            return Err(CudaError::OutOfArena);
        }
        self.rt.bind_current_thread()?;
        let addr = self.va_base + (idx * self.slab_bytes) as u64;
        if self.handles[idx].is_some() {
            return Ok(addr);
        }
        let prop = Self::alloc_prop(&self.rt, self.location_type);
        let mut h: CuMemHandle = 0;
        unsafe {
            cu_ok((self.rt.api.cu_mem_create)(
                &mut h,
                self.slab_bytes,
                &prop,
                0,
            ))?;
            if let Err(e) = cu_ok((self.rt.api.cu_mem_map)(addr, self.slab_bytes, 0, h, 0)) {
                let _ = (self.rt.api.cu_mem_release)(h);
                return Err(e);
            }
            let access_rc = if self.location_type == CU_MEM_LOCATION_TYPE_DEVICE {
                let acc = CuMemAccessDesc {
                    location: CuMemLocation {
                        r#type: CU_MEM_LOCATION_TYPE_DEVICE,
                        id: self.rt.device,
                    },
                    flags: CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
                };
                (self.rt.api.cu_mem_set_access)(addr, self.slab_bytes, &acc, 1)
            } else {
                let acc = [
                    CuMemAccessDesc {
                        location: CuMemLocation {
                            r#type: CU_MEM_LOCATION_TYPE_HOST,
                            id: 0,
                        },
                        flags: CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
                    },
                    CuMemAccessDesc {
                        location: CuMemLocation {
                            r#type: CU_MEM_LOCATION_TYPE_DEVICE,
                            id: self.rt.device,
                        },
                        flags: CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
                    },
                ];
                (self.rt.api.cu_mem_set_access)(addr, self.slab_bytes, acc.as_ptr(), 2)
            };
            if let Err(e) = cu_ok(access_rc) {
                let _ = (self.rt.api.cu_mem_unmap)(addr, self.slab_bytes);
                let _ = (self.rt.api.cu_mem_release)(h);
                return Err(e);
            }
        }
        self.handles[idx] = Some(h);
        Ok(addr)
    }

    pub fn unmap_and_release_slab(&mut self, idx: usize) -> Result<(), CudaError> {
        if idx >= self.handles.len() {
            return Err(CudaError::OutOfArena);
        }
        self.rt.bind_current_thread()?;
        if let Some(h) = self.handles[idx] {
            let addr = self.va_base + (idx * self.slab_bytes) as u64;
            unsafe {
                cu_ok((self.rt.api.cu_mem_unmap)(addr, self.slab_bytes))?;
                self.handles[idx] = None;
                cu_ok((self.rt.api.cu_mem_release)(h))?;
            }
        }
        Ok(())
    }

    pub fn base_ptr(&self) -> CuDevicePtr {
        self.va_base
    }

    pub fn mapped_bytes(&self) -> usize {
        self.handles.iter().filter(|h| h.is_some()).count() * self.slab_bytes
    }

    pub fn slab_bytes(&self) -> usize {
        self.slab_bytes
    }

    pub fn slab_count(&self) -> usize {
        self.handles.len()
    }

    pub fn reserved_bytes(&self) -> usize {
        self.reserved_bytes
    }

    pub fn is_slab_mapped(&self, idx: usize) -> bool {
        idx < self.handles.len() && self.handles[idx].is_some()
    }

    pub fn slab_ptr(&self, idx: usize) -> Option<CuDevicePtr> {
        if self.is_slab_mapped(idx) {
            Some(self.va_base + (idx * self.slab_bytes) as u64)
        } else {
            None
        }
    }

    pub fn checked_slab_ptr(&self, idx: usize) -> Result<CuDevicePtr, CudaError> {
        if idx >= self.handles.len() || self.handles[idx].is_none() {
            return Err(CudaError::OutOfArena);
        }
        Ok(self.va_base + (idx * self.slab_bytes) as u64)
    }

    pub fn regrow_slabs(&mut self, target_add_bytes: usize) -> Result<usize, CudaError> {
        self.rt.bind_current_thread()?;
        let mut added = 0usize;
        for idx in 0..self.handles.len() {
            if added >= target_add_bytes {
                break;
            }
            if self.handles[idx].is_none() {
                self.map_slab(idx)?;
                added += self.slab_bytes;
            }
        }
        Ok(added)
    }

    pub fn shrink_slabs_excluding(
        &mut self,
        target_release_bytes: usize,
        is_pinned: impl Fn(usize) -> bool,
    ) -> Result<usize, CudaError> {
        self.rt.bind_current_thread()?;
        let mut released = 0usize;
        for idx in (0..self.handles.len()).rev() {
            if released >= target_release_bytes {
                break;
            }
            if self.handles[idx].is_some() && !is_pinned(idx) {
                self.unmap_and_release_slab(idx)?;
                released += self.slab_bytes;
            }
        }
        Ok(released)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ChunkState {
    Unmapped = 0,
    Mapped = 1,
    Evicting = 2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertChunkCoord {
    pub chunk_idx: usize,
    pub offset_in_chunk: usize,
}

pub trait HostExpertDiskFallback: Send + Sync {
    fn read_expert(
        &self,
        layer: usize,
        expert_id: usize,
        dst: &mut [u8],
    ) -> Result<usize, CudaError>;

    fn read_experts_batch(
        &self,
        layer: usize,
        reqs: &mut [(usize, &mut [u8])],
    ) -> Result<usize, CudaError> {
        let mut total = 0usize;
        for (expert_id, dst) in reqs.iter_mut() {
            total = total.saturating_add(self.read_expert(layer, *expert_id, dst)?);
        }
        Ok(total)
    }

    fn read_experts_multi_layer(
        &self,
        reqs: &mut [(usize, usize, &mut [u8])],
    ) -> Result<usize, CudaError> {
        let mut total = 0usize;
        for (layer, eid, dst) in reqs.iter_mut() {
            total = total.saturating_add(self.read_expert(*layer, *eid, dst)?);
        }
        Ok(total)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PinnedDirectSpan {
    pub path: PathBuf,
    pub file_offset: u64,
    pub dst_offset: usize,
    pub len: usize,
}

pub struct PinnedDirectReadGuard<'a> {
    handle: Option<caldera_io::DirectReadHandle>,
    _pin: std::marker::PhantomData<&'a mut PinnedHostMmap>,
}

impl<'a> PinnedDirectReadGuard<'a> {
    pub fn wait(mut self) -> Result<usize, CudaError> {
        match self.handle.take() {
            Some(h) => Ok(h.wait()?),
            None => Ok(0),
        }
    }
}

impl Drop for PinnedDirectReadGuard<'_> {
    fn drop(&mut self) {
        if let Some(h) = self.handle.take() {
            let _ = h.wait();
        }
    }
}

pub struct PinnedHostMmap {
    rt: Arc<CudaRuntime>,
    buf: HostMmapBuffer,
    dev_ptr: Option<CuDevicePtr>,
}

unsafe impl Send for PinnedHostMmap {}
unsafe impl Sync for PinnedHostMmap {}

impl PinnedHostMmap {
    pub fn alloc_and_register(
        rt: impl CudaRuntimeRef,
        len: usize,
        remaining_needed_bytes: usize,
    ) -> Result<Self, CudaError> {
        let buf = HostMmapBuffer::alloc(len, remaining_needed_bytes)?;
        Self::register_existing(rt, buf)
    }

    pub fn register_existing(
        rt: impl CudaRuntimeRef,
        buf: HostMmapBuffer,
    ) -> Result<Self, CudaError> {
        let rt = rt.into_runtime_arc();
        rt.bind_current_thread()?;
        unsafe {
            cu_ok((rt.api.cu_mem_host_register)(
                buf.as_ptr() as *mut c_void,
                buf.len(),
                CU_MEMHOSTREGISTER_PORTABLE,
            ))?;
        }
        Ok(Self {
            rt,
            buf,
            dev_ptr: None,
        })
    }

    pub fn register_existing_mapped(
        rt: impl CudaRuntimeRef,
        buf: HostMmapBuffer,
    ) -> Result<Self, CudaError> {
        let rt = rt.into_runtime_arc();
        rt.bind_current_thread()?;
        let mut dev_ptr: CuDevicePtr = 0;
        unsafe {
            cu_ok((rt.api.cu_mem_host_register)(
                buf.as_ptr() as *mut c_void,
                buf.len(),
                CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_DEVICEMAP,
            ))?;
            if let Err(e) = cu_ok((rt.api.cu_mem_host_get_device_pointer)(
                &mut dev_ptr,
                buf.as_ptr() as *mut c_void,
                0,
            )) {
                let _ = (rt.api.cu_mem_host_unregister)(buf.as_ptr() as *mut c_void);
                return Err(e);
            }
        }
        Ok(Self {
            rt,
            buf,
            dev_ptr: Some(dev_ptr),
        })
    }

    pub fn runtime(&self) -> &Arc<CudaRuntime> {
        &self.rt
    }

    pub fn dev_ptr(&self) -> Option<CuDevicePtr> {
        self.dev_ptr
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.buf.as_ptr()
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.buf.as_mut_ptr()
    }

    pub fn len(&self) -> usize {
        self.buf.len()
    }

    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    pub fn as_bytes(&self) -> &[u8] {
        self.buf.as_slice()
    }

    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        self.buf.as_mut_slice()
    }

    pub fn as_slice<T: Copy>(&self) -> &[T] {
        let elem_size = std::mem::size_of::<T>();
        let elem_align = std::mem::align_of::<T>();
        assert!(
            elem_size > 0,
            "PinnedHostMmap::as_slice does not support zero-sized types"
        );
        assert!(
            (self.as_ptr() as usize).is_multiple_of(elem_align),
            "PinnedHostMmap pointer {:p} misaligned for align {}",
            self.as_ptr(),
            elem_align
        );
        assert!(
            self.len().is_multiple_of(elem_size),
            "PinnedHostMmap byte len {} is not a multiple of element size {}",
            self.len(),
            elem_size
        );
        let count = self.len() / elem_size;
        if count == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.as_ptr() as *const T, count) }
        }
    }

    pub fn as_mut_slice<T: Copy>(&mut self) -> &mut [T] {
        let elem_size = std::mem::size_of::<T>();
        let elem_align = std::mem::align_of::<T>();
        assert!(
            elem_size > 0,
            "PinnedHostMmap::as_mut_slice does not support zero-sized types"
        );
        assert!(
            (self.as_ptr() as usize).is_multiple_of(elem_align),
            "PinnedHostMmap pointer {:p} misaligned for align {}",
            self.as_ptr(),
            elem_align
        );
        assert!(
            self.len().is_multiple_of(elem_size),
            "PinnedHostMmap byte len {} is not a multiple of element size {}",
            self.len(),
            elem_size
        );
        let count = self.len() / elem_size;
        if count == 0 {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.as_mut_ptr() as *mut T, count) }
        }
    }

    pub fn as_u32_slice(&self) -> &[u32] {
        self.as_slice::<u32>()
    }

    pub fn as_u32_mut(&mut self) -> &mut [u32] {
        self.as_mut_slice::<u32>()
    }

    pub fn as_f32_slice(&self) -> &[f32] {
        self.as_slice::<f32>()
    }

    pub fn as_f32_mut(&mut self) -> &mut [f32] {
        self.as_mut_slice::<f32>()
    }

    pub fn copy_from_slice_at(&mut self, byte_off: usize, src: &[u8]) -> Result<(), CudaError> {
        self.buf.copy_from_slice_at(byte_off, src)?;
        Ok(())
    }

    pub fn read_from_direct_file(
        &mut self,
        df: &caldera_io::DirectFile,
        file_offset: u64,
        dst_byte_off: usize,
        len: usize,
    ) -> Result<(), CudaError> {
        df.read_exact_into_mmap(file_offset, &mut self.buf, dst_byte_off, len)?;
        Ok(())
    }

    pub fn read_from_uring(
        &mut self,
        ring: &mut caldera_io::DirectUringReader,
        df: &caldera_io::DirectFile,
        file_offset: u64,
        dst_byte_off: usize,
        len: usize,
    ) -> Result<usize, CudaError> {
        let got = ring.read_into_mmap(df, file_offset, &mut self.buf, dst_byte_off, len)?;
        Ok(got)
    }

    pub fn read_spans_direct_async<'a>(
        &'a mut self,
        pool: &caldera_io::DirectReadPool,
        spans: &[PinnedDirectSpan],
        target_total_parts: usize,
    ) -> Result<PinnedDirectReadGuard<'a>, CudaError> {
        let buf_len = self.len();
        if spans.is_empty() {
            return Ok(PinnedDirectReadGuard {
                handle: None,
                _pin: std::marker::PhantomData,
            });
        }

        let mut sorted: Vec<(usize, usize, usize)> = Vec::with_capacity(spans.len());
        for (idx, span) in spans.iter().enumerate() {
            span.file_offset
                .checked_add(span.len as u64)
                .ok_or_else(|| {
                    CudaError::InvalidArg("PinnedDirectSpan file_offset + len overflow".into())
                })?;
            let end = span.dst_offset.checked_add(span.len).ok_or_else(|| {
                CudaError::InvalidArg("PinnedDirectSpan dst_offset + len overflow".into())
            })?;
            if end > buf_len {
                return Err(CudaError::InvalidArg(format!(
                    "PinnedDirectSpan [{}..{end}) exceeds PinnedHostMmap len {buf_len}",
                    span.dst_offset
                )));
            }
            if span.len > 0 {
                sorted.push((span.dst_offset, end, idx));
            }
        }

        if sorted.is_empty() {
            return Ok(PinnedDirectReadGuard {
                handle: None,
                _pin: std::marker::PhantomData,
            });
        }

        sorted.sort_unstable_by_key(|&(start, end, idx)| (start, end, idx));
        for w in sorted.windows(2) {
            if w[0].1 > w[1].0 {
                return Err(CudaError::InvalidArg(format!(
                    "overlapping PinnedDirectSpan destination ranges [{}..{}) and [{}..{})",
                    w[0].0, w[0].1, w[1].0, w[1].1
                )));
            }
        }

        let mut caps = vec![0usize; spans.len()];
        let align = caldera_io::DIRECT_IO_ALIGN;
        for (pos, &(start, end, orig_idx)) in sorted.iter().enumerate() {
            let next_start = if pos + 1 < sorted.len() {
                sorted[pos + 1].0
            } else {
                buf_len
            };
            let len = end - start;
            let avail = next_start - start;
            let aligned_len = len.checked_add(align - 1).map(|v| v & !(align - 1));
            caps[orig_idx] = match aligned_len {
                Some(al) if avail >= al => al,
                _ => len,
            };
        }

        let base_ptr = self.as_mut_ptr();
        let mut raw_spans = Vec::with_capacity(sorted.len());
        for (idx, span) in spans.iter().enumerate() {
            if span.len == 0 {
                continue;
            }
            raw_spans.push(caldera_io::DirectRawSpan {
                path: span.path.clone(),
                file_offset: span.file_offset,
                dst_ptr: unsafe { base_ptr.add(span.dst_offset) },
                dst_capacity: caps[idx],
                len: span.len,
            });
        }

        let handle = unsafe { pool.start_raw_spans_async(raw_spans, target_total_parts)? };
        Ok(PinnedDirectReadGuard {
            handle: Some(handle),
            _pin: std::marker::PhantomData,
        })
    }

    pub fn read_spans_direct_sync(
        &mut self,
        pool: &caldera_io::DirectReadPool,
        spans: &[PinnedDirectSpan],
        target_total_parts: usize,
    ) -> Result<usize, CudaError> {
        self.read_spans_direct_async(pool, spans, target_total_parts)?
            .wait()
    }
}

impl Drop for PinnedHostMmap {
    fn drop(&mut self) {
        if !self.buf.is_empty() {
            let _ = self.rt.bind_current_thread();
            let rc =
                unsafe { (self.rt.api.cu_mem_host_unregister)(self.buf.as_ptr() as *mut c_void) };
            if rc != CUDA_SUCCESS {
                caldera_hal::log_warn(
                    "cuda",
                    &format!(
                        "cuMemHostUnregister failed ({rc}) in PinnedHostMmap::drop; skipping munmap of pinned pages"
                    ),
                );
                self.buf.leak_mapping();
            }
        }
    }
}

struct MappedHostChunk {
    ptr: *mut u8,
    len: usize,
    hugepage_advised: bool,
}

struct HostExpertChunk {
    pin_count: AtomicU32,
    state: AtomicU8,
    access_count: AtomicU64,
    last_access_epoch: AtomicU64,
    mapping: Mutex<Option<MappedHostChunk>>,
}

struct HostVmmExpertStoreInner {
    rt: Arc<CudaRuntime>,
    reserved_bytes: usize,
    page_size: usize,
    num_layers: usize,
    experts_per_layer: usize,
    expert_blob_bytes: usize,
    chunk_bytes: usize,
    experts_per_chunk: usize,
    chunks_per_layer: usize,
    access_clock: AtomicU64,
    chunks: Vec<HostExpertChunk>,
}

unsafe impl Send for HostVmmExpertStoreInner {}
unsafe impl Sync for HostVmmExpertStoreInner {}

impl HostVmmExpertStoreInner {
    fn touch_chunk(&self, chunk: &HostExpertChunk) {
        chunk.access_count.fetch_add(1, Ordering::Relaxed);
        let epoch = self.access_clock.fetch_add(1, Ordering::Relaxed) + 1;
        chunk.last_access_epoch.store(epoch, Ordering::Relaxed);
    }

    fn pin_chunk(&self, chunk_idx: usize) -> Option<(CuDevicePtr, usize)> {
        let chunk = self.chunks.get(chunk_idx)?;
        self.touch_chunk(chunk);
        let guard = chunk.mapping.lock().unwrap_or_else(|e| e.into_inner());
        let m = guard.as_ref()?;
        if chunk.state.load(Ordering::Acquire) != ChunkState::Mapped as u8 {
            return None;
        }
        let mut cur = chunk.pin_count.load(Ordering::Acquire);
        loop {
            let next = cur.checked_add(1)?;
            match chunk.pin_count.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Some((m.ptr as CuDevicePtr, m.len)),
                Err(actual) => cur = actual,
            }
        }
    }

    fn unpin_chunk(&self, chunk_idx: usize) -> bool {
        let Some(chunk) = self.chunks.get(chunk_idx) else {
            caldera_hal::log_warn(
                "cuda",
                &format!("unpin_chunk out-of-range chunk_idx {chunk_idx}"),
            );
            return false;
        };
        let mut cur = chunk.pin_count.load(Ordering::Acquire);
        loop {
            if cur == 0 {
                caldera_hal::log_warn(
                    "cuda",
                    &format!("unpin_chunk underflow on chunk {chunk_idx}"),
                );
                return false;
            }
            match chunk.pin_count.compare_exchange_weak(
                cur,
                cur - 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return true,
                Err(next) => cur = next,
            }
        }
    }
}

impl Drop for HostVmmExpertStoreInner {
    fn drop(&mut self) {
        let mut taken: Vec<MappedHostChunk> = Vec::new();
        for chunk in &self.chunks {
            let mut guard = chunk.mapping.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(m) = guard.take() {
                chunk
                    .state
                    .store(ChunkState::Unmapped as u8, Ordering::Release);
                taken.push(m);
            }
        }
        if taken.is_empty() {
            return;
        }
        if let Err(e) = self.rt.bind_current_thread() {
            caldera_hal::log_warn(
                "cuda",
                &format!(
                    "bind_current_thread failed in HostVmmExpertStore::drop ({e}); skipping munmap of pinned pages"
                ),
            );
            return;
        }
        let sync_rc = unsafe { (self.rt.api.cu_ctx_synchronize)() };
        if sync_rc != CUDA_SUCCESS {
            caldera_hal::log_warn(
                "cuda",
                &format!(
                    "cuCtxSynchronize failed in HostVmmExpertStore::drop ({sync_rc}); skipping munmap of pinned pages"
                ),
            );
            return;
        }
        for m in taken {
            let rc = unsafe { (self.rt.api.cu_mem_host_unregister)(m.ptr as *mut c_void) };
            if rc == CUDA_SUCCESS {
                unsafe {
                    libc::munmap(m.ptr as *mut c_void, m.len);
                }
            } else {
                caldera_hal::log_warn(
                    "cuda",
                    &format!(
                        "cuMemHostUnregister failed in HostVmmExpertStore::drop ({rc}); skipping munmap of pinned pages"
                    ),
                );
            }
        }
    }
}

pub struct ChunkPinLease {
    inner: Arc<HostVmmExpertStoreInner>,
    chunk_idx: usize,
    ptr: *const u8,
    len: usize,
}

unsafe impl Send for ChunkPinLease {}
unsafe impl Sync for ChunkPinLease {}

impl ChunkPinLease {
    pub fn chunk_idx(&self) -> usize {
        self.chunk_idx
    }

    pub fn as_slice(&self) -> &[u8] {
        if self.ptr.is_null() || self.len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    pub fn dev_visible_ptr(&self) -> *const u8 {
        self.ptr
    }

    pub fn dev_ptr(&self) -> CuDevicePtr {
        self.ptr as CuDevicePtr
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl AsRef<[u8]> for ChunkPinLease {
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl Drop for ChunkPinLease {
    fn drop(&mut self) {
        self.inner.unpin_chunk(self.chunk_idx);
    }
}

pub struct PinnedExpertSlice<'a> {
    store: &'a HostVmmExpertStore,
    chunk_idx: usize,
    ptr: *const u8,
    len: usize,
}

unsafe impl Send for PinnedExpertSlice<'_> {}
unsafe impl Sync for PinnedExpertSlice<'_> {}

impl<'a> PinnedExpertSlice<'a> {
    pub fn chunk_idx(&self) -> usize {
        self.chunk_idx
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for PinnedExpertSlice<'_> {
    fn drop(&mut self) {
        self.store.unpin_chunk(self.chunk_idx);
    }
}

pub struct PendingExpertCopy<'a> {
    rt: &'a CudaRuntime,
    store: &'a HostVmmExpertStore,
    event: CuEvent,
    pinned_chunk: Option<usize>,
    used_disk_fallback: bool,
}

unsafe impl Send for PendingExpertCopy<'_> {}
unsafe impl Sync for PendingExpertCopy<'_> {}

impl<'a> PendingExpertCopy<'a> {
    pub fn used_disk_fallback(&self) -> bool {
        self.used_disk_fallback
    }

    pub fn is_ready(&self) -> Result<bool, CudaError> {
        if self.event.is_null() {
            return Ok(true);
        }
        self.rt.event_is_ready(self.event)
    }

    pub fn sync(mut self) -> Result<(), CudaError> {
        self.finish()
    }

    fn finish(&mut self) -> Result<(), CudaError> {
        let mut res = Ok(());
        if !self.event.is_null() {
            res = self.rt.synchronize_event(self.event);
            let _ = self.rt.destroy_event(self.event);
            self.event = std::ptr::null_mut();
        }
        if let Some(chunk_idx) = self.pinned_chunk.take() {
            self.store.unpin_chunk(chunk_idx);
        }
        res
    }
}

impl Drop for PendingExpertCopy<'_> {
    fn drop(&mut self) {
        let _ = self.finish();
    }
}

pub struct HostVmmExpertStore {
    inner: Arc<HostVmmExpertStoreInner>,
}

impl HostVmmExpertStore {
    pub fn mistral5(rt: impl CudaRuntimeRef) -> Result<Self, CudaError> {
        Self::new(
            rt,
            MISTRAL5_EXPERT_LAYERS,
            MISTRAL5_EXPERTS_PER_LAYER,
            MISTRAL5_EXPERT_BLOB_BYTES,
            MISTRAL5_HOST_CHUNK_BYTES,
        )
    }

    pub fn with_chunk_bytes(
        rt: impl CudaRuntimeRef,
        num_layers: usize,
        experts_per_layer: usize,
        expert_blob_bytes: usize,
        chunk_bytes: usize,
    ) -> Result<Self, CudaError> {
        Self::new(
            rt,
            num_layers,
            experts_per_layer,
            expert_blob_bytes,
            chunk_bytes,
        )
    }

    pub fn new(
        rt: impl CudaRuntimeRef,
        num_layers: usize,
        experts_per_layer: usize,
        expert_blob_bytes: usize,
        chunk_bytes: usize,
    ) -> Result<Self, CudaError> {
        let rt = rt.into_runtime_arc();
        if num_layers == 0 || experts_per_layer == 0 || expert_blob_bytes == 0 || chunk_bytes == 0 {
            return Err(CudaError::InvalidArg(
                "HostVmmExpertStore dimensions must be non-zero".to_string(),
            ));
        }
        let page = caldera_hal::system_page_size().max(4096) as usize;
        if !chunk_bytes.is_multiple_of(page) {
            return Err(CudaError::InvalidArg(format!(
                "chunk_bytes {} must be multiple of page size {}",
                chunk_bytes, page
            )));
        }
        let experts_per_chunk = chunk_bytes / expert_blob_bytes;
        if experts_per_chunk == 0 {
            return Err(CudaError::InvalidArg(format!(
                "expert_blob_bytes {} exceeds chunk_bytes {}",
                expert_blob_bytes, chunk_bytes
            )));
        }
        let chunks_per_layer = experts_per_layer.div_ceil(experts_per_chunk);
        let total_chunks = num_layers.checked_mul(chunks_per_layer).ok_or_else(|| {
            CudaError::InvalidArg("HostVmmExpertStore chunk count overflow".to_string())
        })?;
        let full_chunk_alloc = experts_per_chunk
            .checked_mul(expert_blob_bytes)
            .and_then(|b| b.div_ceil(page).checked_mul(page))
            .ok_or_else(|| {
                CudaError::InvalidArg("HostVmmExpertStore chunk byte overflow".to_string())
            })?
            .min(chunk_bytes);
        let tail_count = experts_per_layer - (chunks_per_layer - 1) * experts_per_chunk;
        let tail_chunk_alloc = tail_count
            .checked_mul(expert_blob_bytes)
            .and_then(|b| b.div_ceil(page).checked_mul(page))
            .ok_or_else(|| {
                CudaError::InvalidArg("HostVmmExpertStore tail chunk byte overflow".to_string())
            })?
            .min(chunk_bytes);
        let per_layer_bytes = (chunks_per_layer - 1)
            .checked_mul(full_chunk_alloc)
            .and_then(|b| b.checked_add(tail_chunk_alloc))
            .ok_or_else(|| {
                CudaError::InvalidArg("HostVmmExpertStore layer byte overflow".to_string())
            })?;
        let reserved_bytes = num_layers.checked_mul(per_layer_bytes).ok_or_else(|| {
            CudaError::InvalidArg("HostVmmExpertStore byte reservation overflow".to_string())
        })?;

        let mut chunks = Vec::with_capacity(total_chunks);
        for _ in 0..total_chunks {
            chunks.push(HostExpertChunk {
                pin_count: AtomicU32::new(0),
                state: AtomicU8::new(ChunkState::Unmapped as u8),
                access_count: AtomicU64::new(0),
                last_access_epoch: AtomicU64::new(0),
                mapping: Mutex::new(None),
            });
        }

        Ok(Self {
            inner: Arc::new(HostVmmExpertStoreInner {
                rt,
                reserved_bytes,
                page_size: page,
                num_layers,
                experts_per_layer,
                expert_blob_bytes,
                chunk_bytes,
                experts_per_chunk,
                chunks_per_layer,
                access_clock: AtomicU64::new(0),
                chunks,
            }),
        })
    }

    pub fn layer_mapped_chunks(&self, layer: usize) -> usize {
        if layer >= self.inner.num_layers {
            return 0;
        }
        let start = layer * self.inner.chunks_per_layer;
        let end = (start + self.inner.chunks_per_layer).min(self.inner.chunks.len());
        self.inner.chunks[start..end]
            .iter()
            .filter(|c| c.state.load(Ordering::Acquire) == ChunkState::Mapped as u8)
            .count()
    }

    pub fn runtime(&self) -> &Arc<CudaRuntime> {
        &self.inner.rt
    }

    pub fn num_layers(&self) -> usize {
        self.inner.num_layers
    }

    pub fn experts_per_layer(&self) -> usize {
        self.inner.experts_per_layer
    }

    pub fn expert_blob_bytes(&self) -> usize {
        self.inner.expert_blob_bytes
    }

    pub fn chunk_bytes(&self) -> usize {
        self.inner.chunk_bytes
    }

    pub fn chunk_expert_count(&self, chunk_idx: usize) -> usize {
        if chunk_idx >= self.inner.chunks.len() {
            return 0;
        }
        let chunk_in_layer = chunk_idx % self.inner.chunks_per_layer;
        let e_start = chunk_in_layer * self.inner.experts_per_chunk;
        self.inner
            .experts_per_layer
            .saturating_sub(e_start)
            .min(self.inner.experts_per_chunk)
    }

    pub fn chunk_alloc_bytes(&self, chunk_idx: usize) -> usize {
        let count = self.chunk_expert_count(chunk_idx);
        if count == 0 {
            return 0;
        }
        let payload = count.saturating_mul(self.inner.expert_blob_bytes);
        let page = self.inner.page_size;
        payload
            .div_ceil(page)
            .saturating_mul(page)
            .min(self.inner.chunk_bytes)
    }

    pub fn layer_reserved_bytes(&self, layer: usize) -> usize {
        if layer >= self.inner.num_layers {
            return 0;
        }
        let start = layer * self.inner.chunks_per_layer;
        let end = (start + self.inner.chunks_per_layer).min(self.inner.chunks.len());
        (start..end).map(|idx| self.chunk_alloc_bytes(idx)).sum()
    }

    pub fn experts_per_chunk(&self) -> usize {
        self.inner.experts_per_chunk
    }

    pub fn chunks_per_layer(&self) -> usize {
        self.inner.chunks_per_layer
    }

    pub fn total_chunks(&self) -> usize {
        self.inner.chunks.len()
    }

    pub fn reserved_bytes(&self) -> usize {
        self.inner.reserved_bytes
    }

    pub fn hugepage_advised_chunks(&self) -> usize {
        self.inner
            .chunks
            .iter()
            .filter(|c| {
                c.mapping
                    .lock()
                    .unwrap()
                    .as_ref()
                    .is_some_and(|m| m.hugepage_advised)
            })
            .count()
    }

    pub fn locate(&self, layer: usize, expert_id: usize) -> Result<ExpertChunkCoord, CudaError> {
        if layer >= self.inner.num_layers || expert_id >= self.inner.experts_per_layer {
            return Err(CudaError::InvalidArg(format!(
                "expert ({layer}, {expert_id}) out of range ({}, {})",
                self.inner.num_layers, self.inner.experts_per_layer
            )));
        }
        let chunk_idx =
            layer * self.inner.chunks_per_layer + (expert_id / self.inner.experts_per_chunk);
        let offset_in_chunk =
            (expert_id % self.inner.experts_per_chunk) * self.inner.expert_blob_bytes;
        Ok(ExpertChunkCoord {
            chunk_idx,
            offset_in_chunk,
        })
    }

    pub fn chunk_state(&self, chunk_idx: usize) -> ChunkState {
        match self
            .inner
            .chunks
            .get(chunk_idx)
            .map(|c| c.state.load(Ordering::Acquire))
        {
            Some(1) => ChunkState::Mapped,
            Some(2) => ChunkState::Evicting,
            _ => ChunkState::Unmapped,
        }
    }

    pub fn is_chunk_mapped(&self, chunk_idx: usize) -> bool {
        self.chunk_state(chunk_idx) == ChunkState::Mapped
    }

    pub fn pin_count(&self, chunk_idx: usize) -> u32 {
        self.inner
            .chunks
            .get(chunk_idx)
            .map(|c| c.pin_count.load(Ordering::Acquire))
            .unwrap_or(0)
    }

    pub fn chunk_access_stats(&self, chunk_idx: usize) -> Option<(u64, u64)> {
        self.inner.chunks.get(chunk_idx).map(|c| {
            (
                c.access_count.load(Ordering::Relaxed),
                c.last_access_epoch.load(Ordering::Relaxed),
            )
        })
    }

    pub fn mapped_chunks(&self) -> usize {
        self.inner
            .chunks
            .iter()
            .filter(|c| c.state.load(Ordering::Acquire) == ChunkState::Mapped as u8)
            .count()
    }

    pub fn mapped_bytes(&self) -> usize {
        self.inner
            .chunks
            .iter()
            .enumerate()
            .filter(|(_, c)| c.state.load(Ordering::Acquire) == ChunkState::Mapped as u8)
            .map(|(idx, _)| self.chunk_alloc_bytes(idx))
            .sum()
    }

    pub fn ensure_chunk_mapped(&self, chunk_idx: usize) -> Result<CuDevicePtr, CudaError> {
        self.ensure_chunk_mapped_for_remaining(chunk_idx, self.chunk_alloc_bytes(chunk_idx))
    }

    pub fn ensure_chunk_mapped_for_remaining(
        &self,
        chunk_idx: usize,
        remaining_needed_bytes: usize,
    ) -> Result<CuDevicePtr, CudaError> {
        let chunk = self
            .inner
            .chunks
            .get(chunk_idx)
            .ok_or(CudaError::OutOfArena)?;
        {
            let guard = chunk.mapping.lock().unwrap_or_else(|e| e.into_inner());
            if chunk.state.load(Ordering::Acquire) == ChunkState::Evicting as u8 {
                return Err(CudaError::OutOfArena);
            }
            if let Some(ref m) = *guard {
                chunk
                    .state
                    .store(ChunkState::Mapped as u8, Ordering::Release);
                return Ok(m.ptr as CuDevicePtr);
            }
        }
        let alloc_bytes = self.chunk_alloc_bytes(chunk_idx);
        let buf = HostMmapBuffer::alloc(alloc_bytes, remaining_needed_bytes)?;
        let _ = self.register_and_install_chunk(chunk_idx, buf)?;
        let guard = chunk.mapping.lock().unwrap_or_else(|e| e.into_inner());
        if chunk.state.load(Ordering::Acquire) == ChunkState::Mapped as u8
            && let Some(ref m) = *guard
        {
            return Ok(m.ptr as CuDevicePtr);
        }
        Err(CudaError::OutOfArena)
    }

    pub fn register_and_install_chunk(
        &self,
        chunk_idx: usize,
        buf: HostMmapBuffer,
    ) -> Result<bool, CudaError> {
        let chunk = self
            .inner
            .chunks
            .get(chunk_idx)
            .ok_or(CudaError::OutOfArena)?;
        let expected_bytes = self.chunk_alloc_bytes(chunk_idx);
        if buf.len() != expected_bytes {
            return Err(CudaError::InvalidArg(format!(
                "chunk buffer len {} != expected {}",
                buf.len(),
                expected_bytes
            )));
        }
        if chunk.state.load(Ordering::Acquire) != ChunkState::Unmapped as u8 {
            drop(buf);
            return Ok(false);
        }
        self.inner.rt.bind_current_thread()?;
        unsafe {
            cu_ok((self.inner.rt.api.cu_mem_host_register)(
                buf.as_ptr() as *mut c_void,
                buf.len(),
                CU_MEMHOSTREGISTER_PORTABLE,
            ))?;
        }
        let mut guard = chunk.mapping.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_some() || chunk.state.load(Ordering::Acquire) != ChunkState::Unmapped as u8 {
            let rc =
                unsafe { (self.inner.rt.api.cu_mem_host_unregister)(buf.as_ptr() as *mut c_void) };
            if rc != CUDA_SUCCESS {
                caldera_hal::log_warn(
                    "cuda",
                    &format!(
                        "cuMemHostUnregister failed ({rc}) discarding redundant chunk {chunk_idx}; leaking pinned mapping instead of munmap"
                    ),
                );
                std::mem::forget(buf);
            } else {
                drop(buf);
            }
            return Ok(false);
        }
        let (ptr, len, hugepage_advised) = buf.into_raw();
        *guard = Some(MappedHostChunk {
            ptr,
            len,
            hugepage_advised,
        });
        chunk
            .state
            .store(ChunkState::Mapped as u8, Ordering::Release);
        Ok(true)
    }

    pub fn regrow_chunk(&self, chunk_idx: usize) -> Result<CuDevicePtr, CudaError> {
        self.ensure_chunk_mapped(chunk_idx)
    }

    pub fn regrow_chunks(
        &self,
        target_add_bytes: usize,
        mut fill: impl FnMut(usize, &mut [u8]) -> Result<(), CudaError>,
    ) -> Result<usize, CudaError> {
        let mut candidates: Vec<(u64, u64, usize)> = Vec::new();
        for (chunk_idx, chunk) in self.inner.chunks.iter().enumerate() {
            if chunk.state.load(Ordering::Acquire) == ChunkState::Unmapped as u8 {
                candidates.push((
                    chunk.access_count.load(Ordering::Relaxed),
                    chunk.last_access_epoch.load(Ordering::Relaxed),
                    chunk_idx,
                ));
            }
        }
        candidates.sort_unstable_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| a.2.cmp(&b.2))
        });

        let mut added = 0usize;
        for (_, _, chunk_idx) in candidates {
            if added >= target_add_bytes {
                break;
            }
            let alloc_bytes = self.chunk_alloc_bytes(chunk_idx);
            if alloc_bytes == 0 || alloc_bytes > target_add_bytes.saturating_sub(added) {
                continue;
            }
            if self.chunk_state(chunk_idx) == ChunkState::Unmapped {
                let remaining = target_add_bytes.saturating_sub(added);
                let mut buf = HostMmapBuffer::alloc(alloc_bytes, remaining)?;
                if alloc_bytes >= (8 << 20) {
                    buf.prefault_write_parallel(4);
                }
                fill(chunk_idx, buf.as_mut_slice())?;
                if self.register_and_install_chunk(chunk_idx, buf)? {
                    added += alloc_bytes;
                }
            }
        }
        Ok(added)
    }

    pub fn shrink_unpinned(&self, target_release_bytes: usize) -> Result<usize, CudaError> {
        if target_release_bytes == 0 {
            return Ok(0);
        }
        let mut candidates: Vec<(u64, u64, usize)> = Vec::new();
        for (chunk_idx, chunk) in self.inner.chunks.iter().enumerate() {
            if chunk.state.load(Ordering::Acquire) == ChunkState::Mapped as u8
                && chunk.pin_count.load(Ordering::Acquire) == 0
            {
                candidates.push((
                    chunk.access_count.load(Ordering::Relaxed),
                    chunk.last_access_epoch.load(Ordering::Relaxed),
                    chunk_idx,
                ));
            }
        }
        candidates.sort_unstable_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| b.2.cmp(&a.2))
        });

        let mut taken: Vec<(usize, MappedHostChunk)> = Vec::new();
        let mut planned_bytes = 0usize;
        for (_, _, chunk_idx) in candidates {
            if planned_bytes >= target_release_bytes {
                break;
            }
            let chunk = &self.inner.chunks[chunk_idx];
            let mut guard = chunk.mapping.lock().unwrap_or_else(|e| e.into_inner());
            if chunk.state.load(Ordering::Acquire) != ChunkState::Mapped as u8
                || guard.is_none()
                || chunk.pin_count.load(Ordering::Acquire) > 0
            {
                continue;
            }
            let m = guard.take().unwrap();
            chunk
                .state
                .store(ChunkState::Evicting as u8, Ordering::Release);
            planned_bytes += m.len;
            taken.push((chunk_idx, m));
        }

        if taken.is_empty() {
            return Ok(0);
        }

        let restore_chunk = |idx: usize, m: MappedHostChunk| {
            let c = &self.inner.chunks[idx];
            let mut g = c.mapping.lock().unwrap_or_else(|e| e.into_inner());
            assert!(
                g.is_none(),
                "HostVmmExpertStore chunk {idx} overwritten while Evicting"
            );
            *g = Some(m);
            c.state.store(ChunkState::Mapped as u8, Ordering::Release);
        };

        let sync_res = self
            .inner
            .rt
            .bind_current_thread()
            .and_then(|()| self.inner.rt.blocking_sync_copy());
        if let Err(err) = sync_res {
            for (idx, m) in taken {
                restore_chunk(idx, m);
            }
            return Err(err);
        }

        let mut released = 0usize;
        let mut iter = taken.into_iter();
        while let Some((chunk_idx, m)) = iter.next() {
            let rc = unsafe { (self.inner.rt.api.cu_mem_host_unregister)(m.ptr as *mut c_void) };
            if rc != CUDA_SUCCESS {
                caldera_hal::log_warn(
                    "cuda",
                    &format!(
                        "cuMemHostUnregister failed ({rc}) on chunk {chunk_idx}; keeping driver-pinned mapping instead of munmap"
                    ),
                );
                restore_chunk(chunk_idx, m);
                for (rem_idx, rem_m) in iter {
                    restore_chunk(rem_idx, rem_m);
                }
                return Err(CudaError::Driver(rc));
            }
            unsafe {
                libc::munmap(m.ptr as *mut c_void, m.len);
            }
            {
                let c = &self.inner.chunks[chunk_idx];
                let _g = c.mapping.lock().unwrap_or_else(|e| e.into_inner());
                c.state.store(ChunkState::Unmapped as u8, Ordering::Release);
            }
            released += m.len;
        }
        Ok(released)
    }

    pub fn pin_chunk(&self, chunk_idx: usize) -> Option<(CuDevicePtr, usize)> {
        self.inner.pin_chunk(chunk_idx)
    }

    pub fn unpin_chunk(&self, chunk_idx: usize) -> bool {
        self.inner.unpin_chunk(chunk_idx)
    }

    pub fn pin_chunk_lease(&self, chunk_idx: usize) -> Result<ChunkPinLease, CudaError> {
        if chunk_idx >= self.inner.chunks.len() {
            return Err(CudaError::OutOfArena);
        }
        let (addr, len) = self
            .inner
            .pin_chunk(chunk_idx)
            .ok_or(CudaError::OutOfArena)?;
        Ok(ChunkPinLease {
            inner: Arc::clone(&self.inner),
            chunk_idx,
            ptr: addr as *const u8,
            len,
        })
    }

    pub fn try_pin_expert(
        &self,
        layer: usize,
        expert_id: usize,
    ) -> Result<Option<PinnedExpertSlice<'_>>, CudaError> {
        let coord = self.locate(layer, expert_id)?;
        let Some((chunk_addr, chunk_len)) = self.pin_chunk(coord.chunk_idx) else {
            return Ok(None);
        };
        let end = coord
            .offset_in_chunk
            .checked_add(self.inner.expert_blob_bytes)
            .ok_or_else(|| {
                self.unpin_chunk(coord.chunk_idx);
                CudaError::InvalidArg("expert offset_in_chunk overflow".into())
            })?;
        if end > chunk_len {
            self.unpin_chunk(coord.chunk_idx);
            return Err(CudaError::OutOfArena);
        }
        let ptr = (chunk_addr + coord.offset_in_chunk as u64) as *const u8;
        Ok(Some(PinnedExpertSlice {
            store: self,
            chunk_idx: coord.chunk_idx,
            ptr,
            len: self.inner.expert_blob_bytes,
        }))
    }

    pub fn write_expert_bytes(
        &self,
        layer: usize,
        expert_id: usize,
        src: &[u8],
    ) -> Result<(), CudaError> {
        if src.len() != self.inner.expert_blob_bytes {
            return Err(CudaError::InvalidArg(format!(
                "write_expert_bytes len {} != expected {}",
                src.len(),
                self.inner.expert_blob_bytes
            )));
        }
        let coord = self.locate(layer, expert_id)?;
        self.ensure_chunk_mapped(coord.chunk_idx)?;
        let lease = self.pin_chunk_lease(coord.chunk_idx)?;
        let end = coord
            .offset_in_chunk
            .checked_add(self.inner.expert_blob_bytes)
            .ok_or_else(|| CudaError::InvalidArg("write_expert_bytes offset overflow".into()))?;
        if end > lease.len() {
            return Err(CudaError::OutOfArena);
        }
        unsafe {
            let dst_ptr = (lease.dev_ptr() + coord.offset_in_chunk as u64) as *mut u8;
            std::ptr::copy_nonoverlapping(src.as_ptr(), dst_ptr, self.inner.expert_blob_bytes);
        }
        Ok(())
    }

    pub fn read_expert_with_fallback(
        &self,
        layer: usize,
        expert_id: usize,
        dst: &mut [u8],
        fallback: Option<&dyn HostExpertDiskFallback>,
    ) -> Result<bool, CudaError> {
        let blob_bytes = self.inner.expert_blob_bytes;
        if dst.len() < blob_bytes {
            return Err(CudaError::InvalidArg(format!(
                "dst len {} < expert_blob_bytes {}",
                dst.len(),
                blob_bytes
            )));
        }
        if let Some(pinned) = self.try_pin_expert(layer, expert_id)? {
            dst[..blob_bytes].copy_from_slice(pinned.as_slice());
            return Ok(true);
        }
        let fb = fallback.ok_or_else(|| {
            CudaError::Unsupported(format!(
                "expert ({layer}, {expert_id}) chunk unmapped and no disk fallback provided"
            ))
        })?;
        let n = fb.read_expert(layer, expert_id, &mut dst[..blob_bytes])?;
        if n < blob_bytes {
            return Err(CudaError::InvalidArg(format!(
                "disk fallback short read {} < {}",
                n, blob_bytes
            )));
        }
        Ok(false)
    }

    pub fn promote_expert_async(
        &self,
        dst_vram: CuDevicePtr,
        layer: usize,
        expert_id: usize,
        fallback: Option<&dyn HostExpertDiskFallback>,
    ) -> Result<PendingExpertCopy<'_>, CudaError> {
        let rt: &CudaRuntime = &self.inner.rt;
        if let Some(pinned) = self.try_pin_expert(layer, expert_id)? {
            let ev = rt.create_blocking_event()?;
            let copy_res = rt.copy_htod_async_raw(
                dst_vram,
                pinned.as_ptr() as *const c_void,
                pinned.len(),
                rt.copy_stream,
            );
            if let Err(e) = copy_res {
                let _ = rt.destroy_event(ev);
                return Err(e);
            }
            if let Err(e) = rt.record_event(ev, rt.copy_stream) {
                let _ = rt.destroy_event(ev);
                return Err(e);
            }
            let chunk_idx = pinned.chunk_idx();
            std::mem::forget(pinned);
            return Ok(PendingExpertCopy {
                rt,
                store: self,
                event: ev,
                pinned_chunk: Some(chunk_idx),
                used_disk_fallback: false,
            });
        }

        let blob_bytes = self.inner.expert_blob_bytes;
        let fb = fallback.ok_or_else(|| {
            CudaError::Unsupported(format!(
                "expert ({layer}, {expert_id}) chunk unmapped and no disk fallback provided"
            ))
        })?;
        let mut tmp = vec![0u8; blob_bytes];
        let n = fb.read_expert(layer, expert_id, &mut tmp)?;
        if n < blob_bytes {
            return Err(CudaError::InvalidArg(format!(
                "disk fallback short read {} < {}",
                n, blob_bytes
            )));
        }
        let ev = rt.create_blocking_event()?;
        if let Err(e) = rt.copy_htod_async_raw(
            dst_vram,
            tmp.as_ptr() as *const c_void,
            blob_bytes,
            rt.copy_stream,
        ) {
            let _ = rt.destroy_event(ev);
            return Err(e);
        }
        if let Err(e) = rt.record_event(ev, rt.copy_stream) {
            let _ = rt.destroy_event(ev);
            return Err(e);
        }
        let sync_res = rt.synchronize_event(ev);
        let _ = rt.destroy_event(ev);
        sync_res?;
        Ok(PendingExpertCopy {
            rt,
            store: self,
            event: std::ptr::null_mut(),
            pinned_chunk: None,
            used_disk_fallback: true,
        })
    }
}

impl caldera_cpu::ExpertHostSource for HostVmmExpertStore {
    fn with_chunk_bytes(&self, chunk_idx: usize, f: &mut dyn FnMut(&[u8])) -> bool {
        let Ok(lease) = self.pin_chunk_lease(chunk_idx) else {
            return false;
        };
        f(lease.as_slice());
        true
    }

    fn pin_chunk_bytes(&self, chunk_idx: usize) -> Option<Box<dyn AsRef<[u8]> + Send + Sync>> {
        self.pin_chunk_lease(chunk_idx)
            .ok()
            .map(|lease| Box::new(lease) as Box<dyn AsRef<[u8]> + Send + Sync>)
    }
}

impl caldera_hal::HostEvictionCallback for HostVmmExpertStore {
    fn current_bytes(&self) -> usize {
        self.mapped_bytes()
    }

    fn evict_bytes(&self, target_bytes: usize) -> usize {
        self.shrink_unpinned(target_bytes).unwrap_or(0)
    }
}

pub struct MappedBellBuffer {
    rt: Arc<CudaRuntime>,
    host_ptr: *mut u8,
    dev_ptr: CuDevicePtr,
    bytes: usize,
}

unsafe impl Send for MappedBellBuffer {}
unsafe impl Sync for MappedBellBuffer {}

impl MappedBellBuffer {
    pub fn allocate(rt: impl CudaRuntimeRef, bytes: usize) -> Result<Self, CudaError> {
        let rt = rt.into_runtime_arc();
        rt.bind_current_thread()?;
        let alloc_bytes = bytes.max(64);
        let mut host_raw: *mut c_void = std::ptr::null_mut();
        unsafe {
            cu_ok((rt.api.cu_mem_host_alloc)(
                &mut host_raw,
                alloc_bytes,
                CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP,
            ))?;
            std::ptr::write_bytes(host_raw as *mut u8, 0, alloc_bytes);
            let mut dev_ptr: CuDevicePtr = 0;
            if let Err(e) = cu_ok((rt.api.cu_mem_host_get_device_pointer)(
                &mut dev_ptr,
                host_raw,
                0,
            )) {
                let _ = (rt.api.cu_mem_free_host)(host_raw);
                return Err(e);
            }
            Ok(Self {
                rt,
                host_ptr: host_raw as *mut u8,
                dev_ptr,
                bytes: alloc_bytes,
            })
        }
    }

    pub fn runtime(&self) -> &Arc<CudaRuntime> {
        &self.rt
    }

    pub fn host_ptr(&self) -> *mut u8 {
        self.host_ptr
    }

    pub fn dev_ptr(&self) -> CuDevicePtr {
        self.dev_ptr
    }

    pub fn control_block_addr(&self) -> u64 {
        self.dev_ptr
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    pub fn zero_all(&mut self) {
        self.as_bytes_mut().fill(0);
    }

    pub fn as_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.host_ptr, self.bytes) }
    }

    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.host_ptr, self.bytes) }
    }

    pub fn as_u32_slice(&self) -> &[u32] {
        assert!(
            (self.host_ptr as usize).is_multiple_of(std::mem::align_of::<u32>()),
            "MappedBellBuffer pointer misaligned for u32"
        );
        unsafe { std::slice::from_raw_parts(self.host_ptr as *const u32, self.bytes / 4) }
    }

    pub fn as_u32_mut(&mut self) -> &mut [u32] {
        assert!(
            (self.host_ptr as usize).is_multiple_of(std::mem::align_of::<u32>()),
            "MappedBellBuffer pointer misaligned for u32"
        );
        unsafe { std::slice::from_raw_parts_mut(self.host_ptr as *mut u32, self.bytes / 4) }
    }

    pub fn as_f32_slice(&self) -> &[f32] {
        assert!(
            (self.host_ptr as usize).is_multiple_of(std::mem::align_of::<f32>()),
            "MappedBellBuffer pointer misaligned for f32"
        );
        unsafe { std::slice::from_raw_parts(self.host_ptr as *const f32, self.bytes / 4) }
    }

    pub fn as_f32_mut(&mut self) -> &mut [f32] {
        assert!(
            (self.host_ptr as usize).is_multiple_of(std::mem::align_of::<f32>()),
            "MappedBellBuffer pointer misaligned for f32"
        );
        unsafe { std::slice::from_raw_parts_mut(self.host_ptr as *mut f32, self.bytes / 4) }
    }

    pub fn read_u32_volatile(&self, idx: usize) -> u32 {
        let len = self.bytes / 4;
        assert!(
            idx < len,
            "MappedBellBuffer::read_u32_volatile index {idx} out of bounds {len}"
        );
        assert!(
            (self.host_ptr as usize).is_multiple_of(std::mem::align_of::<u32>()),
            "MappedBellBuffer pointer misaligned for u32"
        );
        unsafe { std::ptr::read_volatile((self.host_ptr as *const u32).add(idx)) }
    }

    pub fn write_u32_volatile(&self, idx: usize, val: u32) {
        let len = self.bytes / 4;
        assert!(
            idx < len,
            "MappedBellBuffer::write_u32_volatile index {idx} out of bounds {len}"
        );
        assert!(
            (self.host_ptr as usize).is_multiple_of(std::mem::align_of::<u32>()),
            "MappedBellBuffer pointer misaligned for u32"
        );
        unsafe {
            std::ptr::write_volatile((self.host_ptr as *mut u32).add(idx), val);
        }
    }

    pub fn control_block(&self) -> Result<&caldera_cpu::BellControlBlock, CudaError> {
        let align = std::mem::align_of::<caldera_cpu::BellControlBlock>();
        let min_sz = std::mem::size_of::<caldera_cpu::BellControlBlock>();
        if !(self.host_ptr as usize).is_multiple_of(align) || self.bytes < min_sz {
            return Err(CudaError::InvalidArg(format!(
                "MappedBellBuffer unsuitable for BellControlBlock (align={align} min_sz={min_sz} bytes={})",
                self.bytes
            )));
        }
        Ok(unsafe { &*(self.host_ptr as *const caldera_cpu::BellControlBlock) })
    }

    pub fn control_block_mut(&mut self) -> Result<&mut caldera_cpu::BellControlBlock, CudaError> {
        let align = std::mem::align_of::<caldera_cpu::BellControlBlock>();
        let min_sz = std::mem::size_of::<caldera_cpu::BellControlBlock>();
        if !(self.host_ptr as usize).is_multiple_of(align) || self.bytes < min_sz {
            return Err(CudaError::InvalidArg(format!(
                "MappedBellBuffer unsuitable for BellControlBlock (align={align} min_sz={min_sz} bytes={})",
                self.bytes
            )));
        }
        Ok(unsafe { &mut *(self.host_ptr as *mut caldera_cpu::BellControlBlock) })
    }

    pub fn as_bell_region(
        &self,
        payload: &MappedBellBuffer,
    ) -> Result<caldera_cpu::MappedBellRegion, CudaError> {
        let region = caldera_cpu::MappedBellRegion {
            ctrl_ptr: self.host_ptr,
            ctrl_bytes: self.bytes,
            payload_ptr: payload.host_ptr,
            payload_bytes: payload.bytes,
        };
        region
            .validate()
            .map_err(|e| CudaError::InvalidArg(e.to_string()))?;
        Ok(region)
    }
}

impl Drop for MappedBellBuffer {
    fn drop(&mut self) {
        if !self.host_ptr.is_null() {
            let _ = self.rt.bind_current_thread();
            unsafe {
                let _ = (self.rt.api.cu_mem_free_host)(self.host_ptr as *mut c_void);
            }
        }
    }
}

impl Drop for CoarseVmmPool {
    fn drop(&mut self) {
        let _ = self.rt.bind_current_thread();
        for idx in 0..self.handles.len() {
            let _ = self.unmap_and_release_slab(idx);
        }
        if self.va_base != 0 && self.reserved_bytes > 0 {
            unsafe {
                let _ = (self.rt.api.cu_mem_address_free)(self.va_base, self.reserved_bytes);
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct TwoSidedSuperblockArena {
    pub base_ptr: CuDevicePtr,
    pub superblock_bytes: usize,
    pub total_blocks: usize,
    pub expert_hi: usize,
    pub kv_lo: usize,
}

impl TwoSidedSuperblockArena {
    pub fn new(base_ptr: CuDevicePtr, total_bytes: usize, superblock_bytes: usize) -> Self {
        let total_blocks = total_bytes / superblock_bytes;
        Self {
            base_ptr,
            superblock_bytes,
            total_blocks,
            expert_hi: 0,
            kv_lo: total_blocks,
        }
    }

    pub fn alloc_expert_block(&mut self) -> Result<(usize, CuDevicePtr), CudaError> {
        if self.expert_hi >= self.kv_lo {
            return Err(CudaError::OutOfArena);
        }
        let idx = self.expert_hi;
        self.expert_hi += 1;
        Ok((idx, self.block_ptr(idx)))
    }

    pub fn alloc_kv_block(&mut self) -> Result<(usize, CuDevicePtr), CudaError> {
        if self.kv_lo <= self.expert_hi {
            return Err(CudaError::OutOfArena);
        }
        self.kv_lo -= 1;
        let idx = self.kv_lo;
        Ok((idx, self.block_ptr(idx)))
    }

    pub fn block_ptr(&self, idx: usize) -> CuDevicePtr {
        self.base_ptr + (idx * self.superblock_bytes) as u64
    }

    pub fn free_blocks(&self) -> usize {
        self.kv_lo.saturating_sub(self.expert_hi)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct GemmOp {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub a: CuDevicePtr,
    pub b: CuDevicePtr,
    pub c: CuDevicePtr,
    pub dtype: DType,
}

#[derive(Debug, Clone, Copy)]
pub struct GemmExOp {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub a: CuDevicePtr,
    pub b: CuDevicePtr,
    pub c: CuDevicePtr,
    pub d: CuDevicePtr,
    pub a_dtype: DType,
    pub b_dtype: DType,
    pub c_dtype: DType,
    pub d_dtype: DType,
    pub trans_a: bool,
    pub trans_b: bool,
    pub alpha: f32,
    pub beta: f32,
    pub a_scale: Option<CuDevicePtr>,
    pub b_scale: Option<CuDevicePtr>,
    pub d_scale: Option<CuDevicePtr>,
}

pub trait GemmBackend: Send + Sync {
    fn name(&self) -> &'static str;
    fn matmul(&self, stream: CuStream, op: GemmOp) -> Result<(), CudaError>;
}

pub const QMMA_SF_SMOKE_SRC: &str = r#"
extern "C" __global__ void smoke_qmma_sf(float* out) {
    unsigned int a0 = 0x38383838u;
    unsigned int a1 = 0x38383838u;
    unsigned int a2 = 0x38383838u;
    unsigned int a3 = 0x38383838u;
    unsigned int b0 = 0x38383838u;
    unsigned int b1 = 0x38383838u;
    unsigned int sfa = 0x7f7f7f7fu;
    unsigned int sfb = 0x7f7f7f7fu;
    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
    if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = c0 + c1 + c2 + c3;
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn superblock_arena_two_sided_bounds() {
        let mut a = TwoSidedSuperblockArena::new(0x1000_0000, 16 << 20, 4 << 20);
        assert_eq!(a.free_blocks(), 4);
        let (e0, _) = a.alloc_expert_block().unwrap();
        let (k0, _) = a.alloc_kv_block().unwrap();
        let (e1, _) = a.alloc_expert_block().unwrap();
        let (k1, _) = a.alloc_kv_block().unwrap();
        assert_eq!((e0, e1, k0, k1), (0, 1, 3, 2));
        assert!(a.alloc_expert_block().is_err());
        assert!(a.alloc_kv_block().is_err());
    }

    #[test]
    fn host_mmap_buffer_alignment_and_smaps_flags() {
        let mut buf = HostMmapBuffer::alloc(4 << 20, 4 << 20).unwrap();
        let addr = buf.as_ptr() as usize;
        assert_eq!(addr % HOST_MMAP_ALIGN_BYTES, 0);
        assert_eq!(buf.len(), 4 << 20);
        buf.prefault_write();
        if let Ok(smaps) = fs::read_to_string("/proc/self/smaps") {
            let needle = format!("{addr:x}-");
            let mut in_vma = false;
            let mut found_flags = false;
            for line in smaps.lines() {
                if !in_vma {
                    if line.starts_with(&needle) {
                        in_vma = true;
                    }
                } else if let Some(rest) = line.strip_prefix("VmFlags:") {
                    let flags: Vec<&str> = rest.split_whitespace().collect();
                    assert!(flags.contains(&"dd"), "missing MADV_DONTDUMP flag: {rest}");
                    assert!(flags.contains(&"dc"), "missing MADV_DONTFORK flag: {rest}");
                    found_flags = true;
                    break;
                }
            }
            assert!(found_flags, "missing smaps VmFlags for {needle}");
        }
    }

    #[test]
    fn live_sm120_vmm_and_qmma_sf_smoke() {
        let Ok(rt) = CudaRuntime::new(0) else {
            return;
        };
        let mut vram_pool = CoarseVmmPool::new_vram(&rt, 512 << 20, 256 << 20).unwrap();
        let p0 = vram_pool.map_slab(0).unwrap();
        assert_ne!(p0, 0);
        assert_eq!(vram_pool.mapped_bytes(), 256 << 20);
        vram_pool.unmap_and_release_slab(0).unwrap();
        assert_eq!(vram_pool.mapped_bytes(), 0);

        let mut host_pool = CoarseVmmPool::new_host(&rt, 256 << 20, 128 << 20).unwrap();
        let hp = host_pool.map_slab(0).unwrap();
        assert_ne!(hp, 0);
        host_pool.unmap_and_release_slab(0).unwrap();

        if rt.info.is_sm120() {
            let nvrtc = NvrtcApi::load().unwrap();
            let ptx = nvrtc
                .compile_cached(QMMA_SF_SMOKE_SRC, "sm_120a", None)
                .unwrap();
            unsafe {
                let mut module: CuModule = std::ptr::null_mut();
                cu_ok((rt.api.cu_module_load_data)(
                    &mut module,
                    ptx.as_ptr() as *const c_void,
                ))
                .unwrap();
                let mut func: CuFunction = std::ptr::null_mut();
                let cname = CString::new("smoke_qmma_sf").unwrap();
                cu_ok((rt.api.cu_module_get_function)(
                    &mut func,
                    module,
                    cname.as_ptr(),
                ))
                .unwrap();
                let mut d_out: CuDevicePtr = 0;
                cu_ok((rt.api.cu_mem_alloc)(&mut d_out, 4)).unwrap();
                let mut arg0 = &mut d_out as *mut CuDevicePtr as *mut c_void;
                cu_ok((rt.api.cu_launch_kernel)(
                    func,
                    1,
                    1,
                    1,
                    32,
                    1,
                    1,
                    0,
                    rt.compute_stream,
                    &mut arg0,
                    std::ptr::null_mut(),
                ))
                .unwrap();
                rt.blocking_sync_compute().unwrap();
                let mut h_out = 0.0f32;
                cu_ok((rt.api.cu_memcpy_dtoh)(
                    &mut h_out as *mut f32 as *mut c_void,
                    d_out,
                    4,
                ))
                .unwrap();
                cu_ok((rt.api.cu_mem_free)(d_out)).unwrap();
                cu_ok((rt.api.cu_module_unload)(module)).unwrap();
                assert!((h_out - 128.0).abs() < 1e-3, "got {}", h_out);
            }
        }
    }

    #[test]
    fn default_cache_dir_unpin_underflow_vmm_validation_graph_guard_and_cache_fallback() {
        if let Some(dir) = default_nvrtc_cache_dir() {
            assert!(dir.ends_with("caldera/cubin"));
        }

        let Ok(rt) = CudaRuntime::new(0) else {
            return;
        };

        assert!(CoarseVmmPool::new_vram(&rt, 256 << 20, 0).is_err());
        assert!(CoarseVmmPool::new_vram(&rt, 256 << 20, 4096).is_err());

        let store = HostVmmExpertStore::new(&rt, 1, 2, 4096, 65536).unwrap();
        assert_eq!(store.chunk_alloc_bytes(0), 8192);
        assert!(!store.unpin_chunk(0));
        assert_eq!(store.pin_count(0), 0);
        assert!(!store.unpin_chunk(99));
        store.ensure_chunk_mapped(0).unwrap();
        let _ = store.pin_chunk(0).unwrap();
        assert_eq!(store.pin_count(0), 1);
        assert!(store.unpin_chunk(0));
        assert_eq!(store.pin_count(0), 0);
        assert!(!store.unpin_chunk(0));
        assert_eq!(store.pin_count(0), 0);
        assert_eq!(store.shrink_unpinned(65536).unwrap(), 8192);

        let ev_guard = OwnedCuEvent::new_disable_timing(&rt).unwrap();
        ev_guard.record(rt.compute_stream).unwrap();
        ev_guard.synchronize().unwrap();
        drop(ev_guard);

        let panic_cap = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = CapturedGraph::capture(
                &rt,
                rt.compute_stream,
                CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                |_s| -> Result<(), CudaError> {
                    panic!("injected capture panic");
                },
            );
        }));
        assert!(panic_cap.is_err());
        assert!(!rt.is_stream_capturing(rt.compute_stream).unwrap());

        let cache_dir = std::env::temp_dir().join(format!(
            "caldera_nvrtc_fallback_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&cache_dir);
        fs::create_dir_all(&cache_dir).unwrap();

        let nvrtc = NvrtcApi::load().unwrap();
        let ptx_prog = nvrtc
            .compile_cached_with_driver(
                "extern \"C\" __global__ void noop_k() {}",
                "compute_89",
                rt.info.driver_version,
                Some(&cache_dir),
            )
            .unwrap();
        assert!(!ptx_prog.is_cubin);
        let ptx_file = cache_dir.join(format!("{}.ptx", ptx_prog.cache_key));
        assert!(ptx_file.is_file());
        fs::write(&ptx_file, b"CORRUPT_PTX_GARBAGE\0").unwrap();
        let cached_corrupt = nvrtc
            .compile_cached_with_driver(
                "extern \"C\" __global__ void noop_k() {}",
                "compute_89",
                rt.info.driver_version,
                Some(&cache_dir),
            )
            .unwrap();
        assert!(cached_corrupt.cache_hit);
        let (reloaded_mod, fresh_prog) = nvrtc
            .load_module_with_cache_fallback(
                &rt,
                cached_corrupt,
                "extern \"C\" __global__ void noop_k() {}",
                "compute_89",
                Some(&cache_dir),
            )
            .unwrap();
        assert!(!fresh_prog.cache_hit);
        unsafe {
            let _ = (rt.api.cu_module_unload)(reloaded_mod);
        }
        let hit_again = nvrtc
            .compile_cached_with_driver(
                "extern \"C\" __global__ void noop_k() {}",
                "compute_89",
                rt.info.driver_version,
                Some(&cache_dir),
            )
            .unwrap();
        assert!(hit_again.cache_hit);
        let _ = fs::remove_dir_all(&cache_dir);
    }

    #[test]
    fn host_vmm_lfu_evicts_coldest_first_and_regrows_hottest_first() {
        let Ok(rt) = CudaRuntime::new(0) else {
            return;
        };
        let chunk_bytes = 65536usize;
        let store = HostVmmExpertStore::with_chunk_bytes(&rt, 4, 1, 4096, chunk_bytes).unwrap();
        let alloc_bytes = store.chunk_alloc_bytes(0);
        assert_eq!(alloc_bytes, 4096);
        assert_eq!(store.total_chunks(), 4);
        for c in 0..4 {
            store.ensure_chunk_mapped(c).unwrap();
        }
        assert_eq!(store.mapped_chunks(), 4);

        for _ in 0..5 {
            let _lease = store.pin_chunk_lease(3).unwrap();
        }
        for _ in 0..3 {
            let _lease = store.pin_chunk_lease(1).unwrap();
        }
        {
            let _lease = store.pin_chunk_lease(0).unwrap();
        }

        assert_eq!(store.chunk_access_stats(2).unwrap().0, 0);
        assert_eq!(store.chunk_access_stats(0).unwrap().0, 1);
        assert_eq!(store.chunk_access_stats(1).unwrap().0, 3);
        assert_eq!(store.chunk_access_stats(3).unwrap().0, 5);

        let freed = store.shrink_unpinned(2 * alloc_bytes).unwrap();
        assert_eq!(freed, 2 * alloc_bytes);
        assert_eq!(store.chunk_state(2), ChunkState::Unmapped);
        assert_eq!(store.chunk_state(0), ChunkState::Unmapped);
        assert_eq!(store.chunk_state(1), ChunkState::Mapped);
        assert_eq!(store.chunk_state(3), ChunkState::Mapped);

        for _ in 0..4 {
            assert!(store.pin_chunk(2).is_none());
        }
        assert_eq!(store.chunk_access_stats(2).unwrap().0, 4);
        assert_eq!(store.chunk_access_stats(0).unwrap().0, 1);

        let mut regrown_ids = Vec::new();
        let added = store
            .regrow_chunks(alloc_bytes, |cidx, slice| {
                regrown_ids.push(cidx);
                slice.fill(0xab);
                Ok(())
            })
            .unwrap();
        assert_eq!(added, alloc_bytes);
        assert_eq!(regrown_ids, vec![2]);
        assert_eq!(store.chunk_state(2), ChunkState::Mapped);
        assert_eq!(store.chunk_state(0), ChunkState::Unmapped);

        let mut regrown_ids2 = Vec::new();
        let added2 = store
            .regrow_chunks(alloc_bytes, |cidx, slice| {
                regrown_ids2.push(cidx);
                slice.fill(0xcd);
                Ok(())
            })
            .unwrap();
        assert_eq!(added2, alloc_bytes);
        assert_eq!(regrown_ids2, vec![0]);
        assert_eq!(store.mapped_chunks(), 4);
    }

    #[test]
    fn host_vmm_layer_mapped_chunks_reports_per_layer_residency() {
        let Ok(rt) = CudaRuntime::new(0) else {
            return;
        };
        let chunk_bytes = 65536usize;
        let store = HostVmmExpertStore::with_chunk_bytes(&rt, 3, 4, 32768, chunk_bytes).unwrap();
        assert_eq!(store.chunks_per_layer(), 2);
        for c in 0..5 {
            store.ensure_chunk_mapped(c).unwrap();
        }
        assert_eq!(store.layer_mapped_chunks(0), 2);
        assert_eq!(store.layer_mapped_chunks(1), 2);
        assert_eq!(store.layer_mapped_chunks(2), 1);
        assert_eq!(store.layer_mapped_chunks(3), 0);
    }

    #[test]
    fn host_vmm_evicting_state_and_regrow_accounting() {
        let Ok(rt) = CudaRuntime::new(0) else {
            return;
        };
        let chunk_bytes = 65536usize;
        let store = HostVmmExpertStore::with_chunk_bytes(&rt, 3, 1, 4096, chunk_bytes).unwrap();
        let alloc_bytes = store.chunk_alloc_bytes(0);
        assert_eq!(alloc_bytes, 4096);

        let buf0 = HostMmapBuffer::alloc(alloc_bytes, alloc_bytes).unwrap();
        assert!(store.register_and_install_chunk(0, buf0).unwrap());
        let dup_buf0 = HostMmapBuffer::alloc(alloc_bytes, alloc_bytes).unwrap();
        assert!(!store.register_and_install_chunk(0, dup_buf0).unwrap());
        assert_eq!(store.chunk_state(0), ChunkState::Mapped);

        {
            let c1 = &store.inner.chunks[1];
            let _g = c1.mapping.lock().unwrap();
            c1.state
                .store(ChunkState::Evicting as u8, Ordering::Release);
        }
        assert_eq!(store.chunk_state(1), ChunkState::Evicting);
        assert!(store.pin_chunk(1).is_none());
        assert!(matches!(
            store.ensure_chunk_mapped(1),
            Err(CudaError::OutOfArena)
        ));
        let evict_buf = HostMmapBuffer::alloc(alloc_bytes, alloc_bytes).unwrap();
        assert!(!store.register_and_install_chunk(1, evict_buf).unwrap());
        assert_eq!(store.chunk_state(1), ChunkState::Evicting);

        let added = store
            .regrow_chunks(2 * alloc_bytes, |cidx, slice| {
                assert_ne!(cidx, 1);
                slice.fill(0x55);
                Ok(())
            })
            .unwrap();
        assert_eq!(added, alloc_bytes);
        assert_eq!(store.chunk_state(1), ChunkState::Evicting);
        assert_eq!(store.chunk_state(2), ChunkState::Mapped);

        {
            let c1 = &store.inner.chunks[1];
            let _g = c1.mapping.lock().unwrap();
            c1.state
                .store(ChunkState::Unmapped as u8, Ordering::Release);
        }
        let added_race = store
            .regrow_chunks(alloc_bytes, |cidx, slice| {
                slice.fill(0x77);
                store.ensure_chunk_mapped(cidx)?;
                Ok(())
            })
            .unwrap();
        assert_eq!(added_race, 0);
        assert_eq!(store.chunk_state(1), ChunkState::Mapped);
        assert_eq!(store.mapped_chunks(), 3);
        assert_eq!(
            store.shrink_unpinned(3 * alloc_bytes).unwrap(),
            3 * alloc_bytes
        );
        assert_eq!(store.mapped_chunks(), 0);
    }

    #[test]
    fn host_vmm_exact_tail_chunk_sizing_saves_padding() {
        let Ok(rt) = CudaRuntime::new(0) else {
            return;
        };
        let store = HostVmmExpertStore::with_chunk_bytes(&rt, 2, 10, 8192, 65536).unwrap();
        assert_eq!(store.experts_per_chunk(), 8);
        assert_eq!(store.chunks_per_layer(), 2);
        assert_eq!(store.chunk_alloc_bytes(0), 65536);
        assert_eq!(store.chunk_alloc_bytes(1), 16384);
        assert_eq!(store.chunk_alloc_bytes(2), 65536);
        assert_eq!(store.chunk_alloc_bytes(3), 16384);
        assert_eq!(store.layer_reserved_bytes(0), 81920);
        assert_eq!(store.reserved_bytes(), 163840);

        let payload: Vec<u8> = (0..8192).map(|i| ((i * 3 + 7) & 0xff) as u8).collect();
        store.write_expert_bytes(0, 9, &payload).unwrap();
        assert_eq!(store.mapped_bytes(), 16384);
        let pin = store.try_pin_expert(0, 9).unwrap().unwrap();
        assert_eq!(pin.as_slice(), payload.as_slice());
        drop(pin);

        for c in 0..4 {
            store.ensure_chunk_mapped(c).unwrap();
        }
        assert_eq!(store.mapped_bytes(), 163840);
        assert_eq!(store.shrink_unpinned(16384).unwrap(), 16384);
        assert_eq!(store.mapped_bytes(), 163840 - 16384);
        assert_eq!(
            store
                .regrow_chunks(16384, |_cidx, slice| {
                    assert_eq!(slice.len(), 16384);
                    slice.fill(0x42);
                    Ok(())
                })
                .unwrap(),
            16384
        );
        assert_eq!(store.mapped_bytes(), 163840);
    }

    #[test]
    fn stamp_globaltimer_u64_monotonic_stream_and_graph_zero_local() {
        assert_eq!(crate::VHEAD_SCRATCH_RESCORED_CNT_OFFSET, 33_092);
        assert_eq!(crate::VHEAD_SCRATCH_UNCERTAIN_MASK_OFFSET, 33_124);

        let Ok(rt) = CudaRuntime::new(0) else {
            return;
        };
        assert!(rt.info.mem_bus_width_bits >= 0);
        if rt.info.mem_clock_khz > 0 && rt.info.mem_bus_width_bits > 0 {
            assert!(rt.info.vram_roofline_gb_s() > 10.0);
        }

        let nvrtc = NvrtcApi::load().unwrap();
        let arch = rt.info.arch_family();
        let prog = nvrtc
            .compile_cached_with_driver(
                crate::cuda_src::SM120_GENERAL_KERNELS_SRC,
                &arch,
                rt.info.driver_version,
                None,
            )
            .unwrap();
        if prog.is_cubin {
            let cubin_path = std::env::temp_dir().join(format!(
                "caldera_general_stamp_check_{}.cubin",
                std::process::id()
            ));
            fs::write(&cubin_path, &prog.image).unwrap();
            let output = std::process::Command::new("cuobjdump")
                .arg("--dump-resource-usage")
                .arg(&cubin_path)
                .output();
            let _ = fs::remove_file(&cubin_path);
            if let Ok(out) = output
                && out.status.success()
            {
                let stdout = String::from_utf8_lossy(&out.stdout);
                let mut checked = 0usize;
                for line in stdout.lines() {
                    if let Some(pos) = line.find("LOCAL:") {
                        let tail = line[pos + 6..].trim_start();
                        let num_str: String =
                            tail.chars().take_while(|c| c.is_ascii_digit()).collect();
                        let local_bytes: usize = num_str.parse().unwrap_or(usize::MAX);
                        assert_eq!(
                            local_bytes, 0,
                            "general cubin reported non-zero LOCAL in line: {line}"
                        );
                        checked += 1;
                    }
                }
                assert!(checked > 0);
            }
        }

        let cache = crate::default_nvrtc_cache_dir();
        let lib = crate::KernelLibrary::load(&rt, cache.as_deref()).unwrap();
        let stats = lib.kernel_resource_stats();
        let mut saw_stamp = false;
        for (name, _regs, local, _smem) in stats {
            assert_eq!(local, 0, "kernel {name} spilled {local}B local memory");
            if name == "stamp_globaltimer_u64" {
                saw_stamp = true;
            }
        }
        assert!(saw_stamp);

        let n_stamps = 16usize;
        let stamps_buf =
            crate::GpuBuffer::alloc_zeroed(&rt, n_stamps * 8, rt.compute_stream).unwrap();
        let enable_pdl = rt.info.is_sm120();
        for idx in 0..n_stamps {
            lib.stamp_globaltimer_u64(
                rt.compute_stream,
                stamps_buf.dev_ptr(),
                idx as u32,
                enable_pdl,
            )
            .unwrap();
        }
        rt.blocking_sync_compute().unwrap();
        let mut host_a = vec![0u64; n_stamps];
        rt.copy_dtoh_sync(&mut host_a, stamps_buf.dev_ptr())
            .unwrap();
        assert!(host_a[0] > 0);
        for w in host_a.windows(2) {
            assert!(
                w[0] <= w[1],
                "non-monotonic stream stamp {} > {}",
                w[0],
                w[1]
            );
        }

        rt.memset_async(stamps_buf.dev_ptr(), 0, n_stamps * 8, rt.compute_stream)
            .unwrap();
        rt.blocking_sync_compute().unwrap();

        let mut graph = crate::SegmentedCudaGraph::new();
        graph
            .capture_segment(&rt, rt.compute_stream, |stream| {
                for idx in 0..n_stamps {
                    lib.stamp_globaltimer_u64(
                        stream,
                        stamps_buf.dev_ptr(),
                        idx as u32,
                        enable_pdl,
                    )?;
                }
                Ok(())
            })
            .unwrap();

        graph.launch_segment(0, rt.compute_stream).unwrap();
        rt.blocking_sync_compute().unwrap();
        let mut g_run1 = vec![0u64; n_stamps];
        rt.copy_dtoh_sync(&mut g_run1, stamps_buf.dev_ptr())
            .unwrap();
        assert!(g_run1[0] >= host_a[n_stamps - 1]);
        for w in g_run1.windows(2) {
            assert!(
                w[0] <= w[1],
                "non-monotonic graph stamp {} > {}",
                w[0],
                w[1]
            );
        }

        graph.launch_segment(0, rt.compute_stream).unwrap();
        rt.blocking_sync_compute().unwrap();
        let mut g_run2 = vec![0u64; n_stamps];
        rt.copy_dtoh_sync(&mut g_run2, stamps_buf.dev_ptr())
            .unwrap();
        assert!(g_run2[0] >= g_run1[n_stamps - 1]);
        for w in g_run2.windows(2) {
            assert!(
                w[0] <= w[1],
                "non-monotonic graph replay stamp {} > {}",
                w[0],
                w[1]
            );
        }
    }
}
