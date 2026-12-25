use crate::sm89_src::SM89_KERNELS_SRC;
use crate::{
    CuDevicePtr, CuStream, CudaError, CudaRuntimeRef, KernelArg, NvrtcApi, OwnedCuModule,
    OwnedKernelFn,
};
use caldera_hal::DType;
use std::path::Path;
use std::sync::Arc;

pub fn default_vram_headroom_mib_for_total(vram_total_bytes: usize) -> usize {
    if vram_total_bytes <= (9usize << 30) {
        512
    } else {
        1331
    }
}

pub fn recommended_sm89_vram_budget_bytes(vram_total_bytes: usize) -> usize {
    let headroom_bytes = default_vram_headroom_mib_for_total(vram_total_bytes) << 20;
    vram_total_bytes
        .saturating_sub(headroom_bytes)
        .min(8usize << 30)
}

pub fn compile_sm89_ptx_and_cubin(nvrtc: &NvrtcApi) -> Result<(Vec<u8>, Vec<u8>), CudaError> {
    let cache_dir = crate::default_nvrtc_cache_dir();
    let ptx = nvrtc.compile_cached_with_driver(
        SM89_KERNELS_SRC,
        "compute_89",
        0,
        cache_dir.as_deref(),
    )?;
    let cubin =
        nvrtc.compile_cached_with_driver(SM89_KERNELS_SRC, "sm_89", 0, cache_dir.as_deref())?;
    if !cubin.is_cubin {
        return Err(CudaError::Unsupported(
            "NVRTC failed to emit native sm_89 CUBIN".to_string(),
        ));
    }
    Ok((ptx.image, cubin.image))
}

fn sm89_dtype_code(dt: DType) -> Result<u32, CudaError> {
    match dt {
        DType::F32 => Ok(0),
        DType::Bf16 => Ok(1),
        DType::F16 => Ok(2),
        DType::Fp8E4m3 => Ok(3),
        other => Err(CudaError::Unsupported(format!(
            "Sm89Kernels unsupported activation/output dtype {other:?}"
        ))),
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Sm89GemmParams {
    pub a: CuDevicePtr,
    pub b: CuDevicePtr,
    pub c: Option<CuDevicePtr>,
    pub d: CuDevicePtr,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub c_dtype: DType,
    pub d_dtype: DType,
    pub trans_a: bool,
    pub trans_b: bool,
    pub alpha: f32,
    pub beta: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct Sm89Fp8GemmParams {
    pub a: CuDevicePtr,
    pub b: CuDevicePtr,
    pub c: Option<CuDevicePtr>,
    pub d: CuDevicePtr,
    pub a_scale: Option<CuDevicePtr>,
    pub b_scale: Option<CuDevicePtr>,
    pub d_scale: Option<CuDevicePtr>,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub c_dtype: DType,
    pub d_dtype: DType,
    pub trans_a: bool,
    pub trans_b: bool,
    pub alpha: f32,
    pub beta: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct Sm89GemvParams {
    pub x: CuDevicePtr,
    pub w: CuDevicePtr,
    pub y: CuDevicePtr,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub x_dtype: DType,
    pub y_dtype: DType,
}

#[derive(Debug, Clone, Copy)]
pub struct Sm89NvFp4GemvParams {
    pub x: CuDevicePtr,
    pub w: CuDevicePtr,
    pub y: CuDevicePtr,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub x_dtype: DType,
    pub y_dtype: DType,
    pub ggml_interleaved: bool,
    pub w_scale: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct Sm89DequantParams {
    pub w: CuDevicePtr,
    pub dst: CuDevicePtr,
    pub row_start: u32,
    pub num_rows: u32,
    pub k: u32,
    pub dst_f16: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct Sm89NvFp4DequantParams {
    pub w: CuDevicePtr,
    pub dst: CuDevicePtr,
    pub row_start: u32,
    pub num_rows: u32,
    pub k: u32,
    pub dst_f16: bool,
    pub ggml_interleaved: bool,
    pub w_scale: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct Sm89RmsNormParams {
    pub x: CuDevicePtr,
    pub weight: CuDevicePtr,
    pub out: CuDevicePtr,
    pub rows: u32,
    pub hidden_size: u32,
    pub x_is_bf16: bool,
    pub w_is_bf16: bool,
    pub eps: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct Sm89PerHeadRmsNormParams {
    pub x: CuDevicePtr,
    pub weight: CuDevicePtr,
    pub num_tokens: u32,
    pub num_heads: u32,
    pub head_dim: u32,
    pub w_is_bf16: bool,
    pub eps: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct Sm89RopeNeoxParams {
    pub q: CuDevicePtr,
    pub k: Option<CuDevicePtr>,
    pub positions: Option<CuDevicePtr>,
    pub num_tokens: u32,
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub rotary_dim: u32,
    pub pos_offset: i32,
    pub rope_theta: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct Sm89KvAppendParams {
    pub k_in: CuDevicePtr,
    pub v_in: CuDevicePtr,
    pub k_cache: CuDevicePtr,
    pub v_cache: CuDevicePtr,
    pub block_table: Option<CuDevicePtr>,
    pub num_tokens: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub page_size: u32,
    pub start_pos: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct Sm89EmbedLookupParams {
    pub table: CuDevicePtr,
    pub token_ids: CuDevicePtr,
    pub out: CuDevicePtr,
    pub num_tokens: u32,
    pub hidden_size: u32,
    pub vocab_size: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct Sm89FlashAttnParams {
    pub q: CuDevicePtr,
    pub k_cache: CuDevicePtr,
    pub v_cache: CuDevicePtr,
    pub block_table: Option<CuDevicePtr>,
    pub out: CuDevicePtr,
    pub q_len: u32,
    pub past_len: u32,
    pub total_kv_len: u32,
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub page_size: u32,
    pub scale: f32,
    pub causal: bool,
}

const SM89_KERNEL_COUNT: usize = 28;

pub struct Sm89Kernels {
    module: Arc<OwnedCuModule>,
    gemm_bf16_mma: OwnedKernelFn,
    gemm_f16_mma: OwnedKernelFn,
    gemm_fp8_mma: OwnedKernelFn,
    gemv_bf16: OwnedKernelFn,
    gemv_f16: OwnedKernelFn,
    gemv_q8_0: OwnedKernelFn,
    dequant_q8_0_to_bf16: OwnedKernelFn,
    gemv_q4_k: OwnedKernelFn,
    dequant_q4_k_to_bf16: OwnedKernelFn,
    gemv_q5_k: OwnedKernelFn,
    dequant_q5_k_to_bf16: OwnedKernelFn,
    gemv_q6_k: OwnedKernelFn,
    dequant_q6_k_to_bf16: OwnedKernelFn,
    gemv_mxfp4: OwnedKernelFn,
    dequant_mxfp4_to_bf16: OwnedKernelFn,
    gemv_nvfp4: OwnedKernelFn,
    dequant_nvfp4_to_bf16: OwnedKernelFn,
    rmsnorm_f32_bf16: OwnedKernelFn,
    rmsnorm_per_head_bf16: OwnedKernelFn,
    rope_neox_bf16: OwnedKernelFn,
    swiglu_bf16: OwnedKernelFn,
    add_residual_bf16: OwnedKernelFn,
    kv_append_bf16: OwnedKernelFn,
    embed_lookup_bf16: OwnedKernelFn,
    embed_lookup_f16: OwnedKernelFn,
    embed_lookup_q8_0: OwnedKernelFn,
    flash_attn_prefill_bf16: OwnedKernelFn,
    flash_attn_decode_bf16: OwnedKernelFn,
}

impl Sm89Kernels {
    pub fn load(rt: impl CudaRuntimeRef, cache_dir: Option<&Path>) -> Result<Arc<Self>, CudaError> {
        let rt = rt.into_runtime_arc();
        let arch_opt = if rt.info.is_sm89() {
            "--gpu-architecture=sm_89"
        } else {
            "--gpu-architecture=compute_89"
        };
        let module = OwnedCuModule::compile_and_load(
            &rt,
            "caldera_sm89_kernels",
            SM89_KERNELS_SRC,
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
            "caldera_sm89_kernels_ptx",
            SM89_KERNELS_SRC,
            &["--gpu-architecture=compute_89"],
            cache_dir,
        )?;
        Self::from_module(module)
    }

    pub fn from_module(module: Arc<OwnedCuModule>) -> Result<Arc<Self>, CudaError> {
        let gemm_bf16_mma = module.get_function("sm89_gemm_bf16_mma")?;
        let gemm_f16_mma = module.get_function("sm89_gemm_f16_mma")?;
        let gemm_fp8_mma = module.get_function("sm89_gemm_fp8_mma")?;
        let gemv_bf16 = module.get_function("sm89_gemv_bf16")?;
        let gemv_f16 = module.get_function("sm89_gemv_f16")?;
        let gemv_q8_0 = module.get_function("sm89_gemv_q8_0")?;
        let dequant_q8_0_to_bf16 = module.get_function("sm89_dequant_q8_0_to_bf16")?;
        let gemv_q4_k = module.get_function("sm89_gemv_q4_k")?;
        let dequant_q4_k_to_bf16 = module.get_function("sm89_dequant_q4_k_to_bf16")?;
        let gemv_q5_k = module.get_function("sm89_gemv_q5_k")?;
        let dequant_q5_k_to_bf16 = module.get_function("sm89_dequant_q5_k_to_bf16")?;
        let gemv_q6_k = module.get_function("sm89_gemv_q6_k")?;
        let dequant_q6_k_to_bf16 = module.get_function("sm89_dequant_q6_k_to_bf16")?;
        let gemv_mxfp4 = module.get_function("sm89_gemv_mxfp4")?;
        let dequant_mxfp4_to_bf16 = module.get_function("sm89_dequant_mxfp4_to_bf16")?;
        let gemv_nvfp4 = module.get_function("sm89_gemv_nvfp4")?;
        let dequant_nvfp4_to_bf16 = module.get_function("sm89_dequant_nvfp4_to_bf16")?;
        let rmsnorm_f32_bf16 = module.get_function("sm89_rmsnorm_f32_bf16")?;
        let rmsnorm_per_head_bf16 = module.get_function("sm89_rmsnorm_per_head_bf16")?;
        let rope_neox_bf16 = module.get_function("sm89_rope_neox_bf16")?;
        let swiglu_bf16 = module.get_function("sm89_swiglu_bf16")?;
        let add_residual_bf16 = module.get_function("sm89_add_residual_bf16")?;
        let kv_append_bf16 = module.get_function("sm89_kv_append_bf16")?;
        let embed_lookup_bf16 = module.get_function("sm89_embed_lookup_bf16")?;
        let embed_lookup_f16 = module.get_function("sm89_embed_lookup_f16")?;
        let embed_lookup_q8_0 = module.get_function("sm89_embed_lookup_q8_0")?;
        let flash_attn_prefill_bf16 = module.get_function("sm89_flash_attn_prefill_bf16")?;
        let flash_attn_decode_bf16 = module.get_function("sm89_flash_attn_decode_bf16")?;

        Ok(Arc::new(Self {
            module,
            gemm_bf16_mma,
            gemm_f16_mma,
            gemm_fp8_mma,
            gemv_bf16,
            gemv_f16,
            gemv_q8_0,
            dequant_q8_0_to_bf16,
            gemv_q4_k,
            dequant_q4_k_to_bf16,
            gemv_q5_k,
            dequant_q5_k_to_bf16,
            gemv_q6_k,
            dequant_q6_k_to_bf16,
            gemv_mxfp4,
            dequant_mxfp4_to_bf16,
            gemv_nvfp4,
            dequant_nvfp4_to_bf16,
            rmsnorm_f32_bf16,
            rmsnorm_per_head_bf16,
            rope_neox_bf16,
            swiglu_bf16,
            add_residual_bf16,
            kv_append_bf16,
            embed_lookup_bf16,
            embed_lookup_f16,
            embed_lookup_q8_0,
            flash_attn_prefill_bf16,
            flash_attn_decode_bf16,
        }))
    }

    pub fn module(&self) -> &Arc<OwnedCuModule> {
        &self.module
    }

    pub(crate) fn has_external_module_refs(&self) -> bool {
        Arc::strong_count(&self.module) != (1 + SM89_KERNEL_COUNT)
    }

    pub(crate) fn runtime_ref_count(&self) -> usize {
        1
    }

    fn all_functions(&self) -> [&OwnedKernelFn; SM89_KERNEL_COUNT] {
        [
            &self.gemm_bf16_mma,
            &self.gemm_f16_mma,
            &self.gemm_fp8_mma,
            &self.gemv_bf16,
            &self.gemv_f16,
            &self.gemv_q8_0,
            &self.dequant_q8_0_to_bf16,
            &self.gemv_q4_k,
            &self.dequant_q4_k_to_bf16,
            &self.gemv_q5_k,
            &self.dequant_q5_k_to_bf16,
            &self.gemv_q6_k,
            &self.dequant_q6_k_to_bf16,
            &self.gemv_mxfp4,
            &self.dequant_mxfp4_to_bf16,
            &self.gemv_nvfp4,
            &self.dequant_nvfp4_to_bf16,
            &self.rmsnorm_f32_bf16,
            &self.rmsnorm_per_head_bf16,
            &self.rope_neox_bf16,
            &self.swiglu_bf16,
            &self.add_residual_bf16,
            &self.kv_append_bf16,
            &self.embed_lookup_bf16,
            &self.embed_lookup_f16,
            &self.embed_lookup_q8_0,
            &self.flash_attn_prefill_bf16,
            &self.flash_attn_decode_bf16,
        ]
    }

    pub fn verify_zero_local_memory(&self) -> Result<Vec<(String, i32)>, CudaError> {
        let mut out = Vec::with_capacity(SM89_KERNEL_COUNT);
        for f in self.all_functions() {
            let local = f.local_size_bytes()?;
            if local != 0 {
                return Err(CudaError::Unsupported(format!(
                    "sm89 kernel {} spilled {} bytes to local memory",
                    f.name(),
                    local
                )));
            }
            out.push((f.name().to_string(), local));
        }
        Ok(out)
    }

    pub fn launch_gemm_bf16_mma(
        &self,
        stream: CuStream,
        p: Sm89GemmParams,
    ) -> Result<(), CudaError> {
        self.launch_hmma_gemm(&self.gemm_bf16_mma, stream, p)
    }

    pub fn launch_gemm_f16_mma(
        &self,
        stream: CuStream,
        p: Sm89GemmParams,
    ) -> Result<(), CudaError> {
        self.launch_hmma_gemm(&self.gemm_f16_mma, stream, p)
    }

    fn launch_hmma_gemm(
        &self,
        func: &OwnedKernelFn,
        stream: CuStream,
        p: Sm89GemmParams,
    ) -> Result<(), CudaError> {
        if p.m == 0 || p.n == 0 || p.k == 0 {
            return Ok(());
        }
        let c_dt = sm89_dtype_code(p.c_dtype)?;
        let d_dt = sm89_dtype_code(p.d_dtype)?;
        let grid_x = p.m.div_ceil(64) * p.n.div_ceil(64);
        func.launch(
            stream,
            (grid_x, 1, 1),
            (128, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.a),
                KernelArg::Ptr(p.b),
                KernelArg::Ptr(p.c.unwrap_or(0)),
                KernelArg::Ptr(p.d),
                KernelArg::U32(p.m),
                KernelArg::U32(p.n),
                KernelArg::U32(p.k),
                KernelArg::U32(c_dt),
                KernelArg::U32(d_dt),
                KernelArg::U32(u32::from(p.trans_a)),
                KernelArg::U32(u32::from(p.trans_b)),
                KernelArg::F32(p.alpha),
                KernelArg::F32(p.beta),
            ],
        )
    }

    pub fn launch_gemm_fp8_mma(
        &self,
        stream: CuStream,
        p: Sm89Fp8GemmParams,
    ) -> Result<(), CudaError> {
        if p.m == 0 || p.n == 0 || p.k == 0 {
            return Ok(());
        }
        let c_dt = sm89_dtype_code(p.c_dtype)?;
        let d_dt = sm89_dtype_code(p.d_dtype)?;
        let grid_x = p.m.div_ceil(64) * p.n.div_ceil(64);
        self.gemm_fp8_mma.launch(
            stream,
            (grid_x, 1, 1),
            (128, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.a),
                KernelArg::Ptr(p.b),
                KernelArg::Ptr(p.c.unwrap_or(0)),
                KernelArg::Ptr(p.d),
                KernelArg::Ptr(p.a_scale.unwrap_or(0)),
                KernelArg::Ptr(p.b_scale.unwrap_or(0)),
                KernelArg::Ptr(p.d_scale.unwrap_or(0)),
                KernelArg::U32(p.m),
                KernelArg::U32(p.n),
                KernelArg::U32(p.k),
                KernelArg::U32(c_dt),
                KernelArg::U32(d_dt),
                KernelArg::U32(u32::from(p.trans_a)),
                KernelArg::U32(u32::from(p.trans_b)),
                KernelArg::F32(p.alpha),
                KernelArg::F32(p.beta),
            ],
        )
    }

    fn launch_gemv_common(
        &self,
        func: &OwnedKernelFn,
        stream: CuStream,
        p: Sm89GemvParams,
        block_align: u32,
    ) -> Result<(), CudaError> {
        if p.m == 0 || p.n == 0 || p.k == 0 {
            return Ok(());
        }
        if p.m > 8 {
            return Err(CudaError::InvalidArg(format!(
                "Sm89Kernels GEMV supports m in 1..=8, got {}",
                p.m
            )));
        }
        if !p.k.is_multiple_of(block_align) {
            return Err(CudaError::InvalidArg(format!(
                "Sm89Kernels GEMV k={} must be a multiple of {block_align}",
                p.k
            )));
        }
        let x_dt = sm89_dtype_code(p.x_dtype)?;
        let y_dt = sm89_dtype_code(p.y_dtype)?;
        func.launch(
            stream,
            (p.n.div_ceil(4), 1, 1),
            (128, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.x),
                KernelArg::Ptr(p.w),
                KernelArg::Ptr(p.y),
                KernelArg::U32(p.m),
                KernelArg::U32(p.n),
                KernelArg::U32(p.k),
                KernelArg::U32(x_dt),
                KernelArg::U32(y_dt),
            ],
        )
    }

    pub fn launch_gemv_bf16(&self, stream: CuStream, p: Sm89GemvParams) -> Result<(), CudaError> {
        self.launch_gemv_common(&self.gemv_bf16, stream, p, 1)
    }

    pub fn launch_gemv_f16(&self, stream: CuStream, p: Sm89GemvParams) -> Result<(), CudaError> {
        self.launch_gemv_common(&self.gemv_f16, stream, p, 1)
    }

    pub fn launch_gemv_q8_0(&self, stream: CuStream, p: Sm89GemvParams) -> Result<(), CudaError> {
        self.launch_gemv_common(&self.gemv_q8_0, stream, p, 32)
    }

    pub fn launch_gemv_q4_k(&self, stream: CuStream, p: Sm89GemvParams) -> Result<(), CudaError> {
        self.launch_gemv_common(&self.gemv_q4_k, stream, p, 256)
    }

    pub fn launch_gemv_q5_k(&self, stream: CuStream, p: Sm89GemvParams) -> Result<(), CudaError> {
        self.launch_gemv_common(&self.gemv_q5_k, stream, p, 256)
    }

    pub fn launch_gemv_q6_k(&self, stream: CuStream, p: Sm89GemvParams) -> Result<(), CudaError> {
        self.launch_gemv_common(&self.gemv_q6_k, stream, p, 256)
    }

    pub fn launch_gemv_mxfp4(&self, stream: CuStream, p: Sm89GemvParams) -> Result<(), CudaError> {
        self.launch_gemv_common(&self.gemv_mxfp4, stream, p, 32)
    }

    pub fn launch_gemv_nvfp4(
        &self,
        stream: CuStream,
        p: Sm89NvFp4GemvParams,
    ) -> Result<(), CudaError> {
        if p.m == 0 || p.n == 0 || p.k == 0 {
            return Ok(());
        }
        if p.m > 8 {
            return Err(CudaError::InvalidArg(format!(
                "Sm89Kernels NVFP4 GEMV supports m in 1..=8, got {}",
                p.m
            )));
        }
        let req_align = if p.ggml_interleaved { 64 } else { 16 };
        if !p.k.is_multiple_of(req_align) {
            return Err(CudaError::InvalidArg(format!(
                "Sm89Kernels NVFP4 GEMV k={} must be a multiple of {req_align}",
                p.k
            )));
        }
        let x_dt = sm89_dtype_code(p.x_dtype)?;
        let y_dt = sm89_dtype_code(p.y_dtype)?;
        self.gemv_nvfp4.launch(
            stream,
            (p.n.div_ceil(4), 1, 1),
            (128, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.x),
                KernelArg::Ptr(p.w),
                KernelArg::Ptr(p.y),
                KernelArg::U32(p.m),
                KernelArg::U32(p.n),
                KernelArg::U32(p.k),
                KernelArg::U32(x_dt),
                KernelArg::U32(y_dt),
                KernelArg::U32(u32::from(p.ggml_interleaved)),
                KernelArg::F32(p.w_scale),
            ],
        )
    }

    fn launch_dequant_common(
        &self,
        func: &OwnedKernelFn,
        stream: CuStream,
        p: Sm89DequantParams,
        block_align: u32,
    ) -> Result<(), CudaError> {
        if p.num_rows == 0 || p.k == 0 {
            return Ok(());
        }
        if !p.k.is_multiple_of(block_align) {
            return Err(CudaError::InvalidArg(format!(
                "Sm89Kernels dequant k={} must be a multiple of {block_align}",
                p.k
            )));
        }
        let total = (p.num_rows as u64).checked_mul(p.k as u64).ok_or_else(|| {
            CudaError::InvalidArg("Sm89Kernels dequant element count overflow".into())
        })?;
        let grid_x = u32::try_from(total.div_ceil(256))
            .map_err(|_| CudaError::InvalidArg("Sm89Kernels dequant grid_x overflow".into()))?;
        func.launch(
            stream,
            (grid_x, 1, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.w),
                KernelArg::Ptr(p.dst),
                KernelArg::U32(p.row_start),
                KernelArg::U32(p.num_rows),
                KernelArg::U32(p.k),
                KernelArg::U32(u32::from(p.dst_f16)),
            ],
        )
    }

    pub fn launch_dequant_q8_0(
        &self,
        stream: CuStream,
        p: Sm89DequantParams,
    ) -> Result<(), CudaError> {
        self.launch_dequant_common(&self.dequant_q8_0_to_bf16, stream, p, 32)
    }

    pub fn launch_dequant_q4_k(
        &self,
        stream: CuStream,
        p: Sm89DequantParams,
    ) -> Result<(), CudaError> {
        self.launch_dequant_common(&self.dequant_q4_k_to_bf16, stream, p, 256)
    }

    pub fn launch_dequant_q5_k(
        &self,
        stream: CuStream,
        p: Sm89DequantParams,
    ) -> Result<(), CudaError> {
        self.launch_dequant_common(&self.dequant_q5_k_to_bf16, stream, p, 256)
    }

    pub fn launch_dequant_q6_k(
        &self,
        stream: CuStream,
        p: Sm89DequantParams,
    ) -> Result<(), CudaError> {
        self.launch_dequant_common(&self.dequant_q6_k_to_bf16, stream, p, 256)
    }

    pub fn launch_dequant_mxfp4(
        &self,
        stream: CuStream,
        p: Sm89DequantParams,
    ) -> Result<(), CudaError> {
        self.launch_dequant_common(&self.dequant_mxfp4_to_bf16, stream, p, 32)
    }

    pub fn launch_dequant_nvfp4(
        &self,
        stream: CuStream,
        p: Sm89NvFp4DequantParams,
    ) -> Result<(), CudaError> {
        if p.num_rows == 0 || p.k == 0 {
            return Ok(());
        }
        let req_align = if p.ggml_interleaved { 64 } else { 16 };
        if !p.k.is_multiple_of(req_align) {
            return Err(CudaError::InvalidArg(format!(
                "Sm89Kernels NVFP4 dequant k={} must be a multiple of {req_align}",
                p.k
            )));
        }
        let total = (p.num_rows as u64).checked_mul(p.k as u64).ok_or_else(|| {
            CudaError::InvalidArg("Sm89Kernels NVFP4 dequant element count overflow".into())
        })?;
        let grid_x = u32::try_from(total.div_ceil(256)).map_err(|_| {
            CudaError::InvalidArg("Sm89Kernels NVFP4 dequant grid_x overflow".into())
        })?;
        self.dequant_nvfp4_to_bf16.launch(
            stream,
            (grid_x, 1, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.w),
                KernelArg::Ptr(p.dst),
                KernelArg::U32(p.row_start),
                KernelArg::U32(p.num_rows),
                KernelArg::U32(p.k),
                KernelArg::U32(u32::from(p.dst_f16)),
                KernelArg::U32(u32::from(p.ggml_interleaved)),
                KernelArg::F32(p.w_scale),
            ],
        )
    }

    pub fn launch_rmsnorm_f32_bf16(
        &self,
        stream: CuStream,
        p: Sm89RmsNormParams,
    ) -> Result<(), CudaError> {
        if p.rows == 0 || p.hidden_size == 0 {
            return Ok(());
        }
        self.rmsnorm_f32_bf16.launch(
            stream,
            (p.rows, 1, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.x),
                KernelArg::Ptr(p.weight),
                KernelArg::Ptr(p.out),
                KernelArg::U32(p.rows),
                KernelArg::U32(p.hidden_size),
                KernelArg::U32(u32::from(p.x_is_bf16)),
                KernelArg::U32(u32::from(p.w_is_bf16)),
                KernelArg::F32(p.eps),
            ],
        )
    }

    pub fn launch_rmsnorm_per_head_bf16(
        &self,
        stream: CuStream,
        p: Sm89PerHeadRmsNormParams,
    ) -> Result<(), CudaError> {
        let total = (p.num_tokens as u64).saturating_mul(p.num_heads as u64);
        if total == 0 || p.head_dim == 0 {
            return Ok(());
        }
        let grid_x = u32::try_from(total.div_ceil(4)).map_err(|_| {
            CudaError::InvalidArg("Sm89Kernels rmsnorm_per_head grid overflow".into())
        })?;
        self.rmsnorm_per_head_bf16.launch(
            stream,
            (grid_x, 1, 1),
            (128, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.x),
                KernelArg::Ptr(p.weight),
                KernelArg::U32(p.num_tokens),
                KernelArg::U32(p.num_heads),
                KernelArg::U32(p.head_dim),
                KernelArg::U32(u32::from(p.w_is_bf16)),
                KernelArg::F32(p.eps),
            ],
        )
    }

    pub fn launch_rope_neox_bf16(
        &self,
        stream: CuStream,
        p: Sm89RopeNeoxParams,
    ) -> Result<(), CudaError> {
        let total_heads = p.num_q_heads + if p.k.is_some() { p.num_kv_heads } else { 0 };
        if p.num_tokens == 0 || total_heads == 0 || p.rotary_dim == 0 {
            return Ok(());
        }
        self.rope_neox_bf16.launch(
            stream,
            (p.num_tokens, total_heads, 1),
            (128, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.q),
                KernelArg::Ptr(p.k.unwrap_or(0)),
                KernelArg::Ptr(p.positions.unwrap_or(0)),
                KernelArg::U32(p.num_tokens),
                KernelArg::U32(p.num_q_heads),
                KernelArg::U32(p.num_kv_heads),
                KernelArg::U32(p.head_dim),
                KernelArg::U32(p.rotary_dim),
                KernelArg::I32(p.pos_offset),
                KernelArg::F32(p.rope_theta),
            ],
        )
    }

    pub fn launch_swiglu_bf16(
        &self,
        stream: CuStream,
        gate: CuDevicePtr,
        up: CuDevicePtr,
        out: CuDevicePtr,
        n: u32,
    ) -> Result<(), CudaError> {
        if n == 0 {
            return Ok(());
        }
        self.swiglu_bf16.launch(
            stream,
            (n.div_ceil(256), 1, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(gate),
                KernelArg::Ptr(up),
                KernelArg::Ptr(out),
                KernelArg::U32(n),
            ],
        )
    }

    pub fn launch_add_residual_bf16(
        &self,
        stream: CuStream,
        dst: CuDevicePtr,
        a: CuDevicePtr,
        b: CuDevicePtr,
        alpha: f32,
        n: u32,
    ) -> Result<(), CudaError> {
        if n == 0 {
            return Ok(());
        }
        self.add_residual_bf16.launch(
            stream,
            (n.div_ceil(256), 1, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(dst),
                KernelArg::Ptr(a),
                KernelArg::Ptr(b),
                KernelArg::F32(alpha),
                KernelArg::U32(n),
            ],
        )
    }

    pub fn launch_kv_append_bf16(
        &self,
        stream: CuStream,
        p: Sm89KvAppendParams,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 || p.num_kv_heads == 0 || p.head_dim == 0 {
            return Ok(());
        }
        self.kv_append_bf16.launch(
            stream,
            (p.num_tokens, p.num_kv_heads, 1),
            (128, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.k_in),
                KernelArg::Ptr(p.v_in),
                KernelArg::Ptr(p.k_cache),
                KernelArg::Ptr(p.v_cache),
                KernelArg::Ptr(p.block_table.unwrap_or(0)),
                KernelArg::U32(p.num_tokens),
                KernelArg::U32(p.num_kv_heads),
                KernelArg::U32(p.head_dim),
                KernelArg::U32(p.page_size),
                KernelArg::U32(p.start_pos),
            ],
        )
    }

    pub fn launch_embed_lookup_bf16(
        &self,
        stream: CuStream,
        p: Sm89EmbedLookupParams,
    ) -> Result<(), CudaError> {
        self.launch_embed_common(&self.embed_lookup_bf16, stream, p)
    }

    pub fn launch_embed_lookup_f16(
        &self,
        stream: CuStream,
        p: Sm89EmbedLookupParams,
    ) -> Result<(), CudaError> {
        self.launch_embed_common(&self.embed_lookup_f16, stream, p)
    }

    pub fn launch_embed_lookup_q8_0(
        &self,
        stream: CuStream,
        p: Sm89EmbedLookupParams,
    ) -> Result<(), CudaError> {
        if !p.hidden_size.is_multiple_of(32) {
            return Err(CudaError::InvalidArg(format!(
                "sm89_embed_lookup_q8_0 hidden_size {} must be a multiple of 32",
                p.hidden_size
            )));
        }
        self.launch_embed_common(&self.embed_lookup_q8_0, stream, p)
    }

    fn launch_embed_common(
        &self,
        func: &OwnedKernelFn,
        stream: CuStream,
        p: Sm89EmbedLookupParams,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 || p.hidden_size == 0 {
            return Ok(());
        }
        func.launch(
            stream,
            (p.num_tokens, p.hidden_size.div_ceil(256), 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.table),
                KernelArg::Ptr(p.token_ids),
                KernelArg::Ptr(p.out),
                KernelArg::U32(p.num_tokens),
                KernelArg::U32(p.hidden_size),
                KernelArg::U32(p.vocab_size),
            ],
        )
    }

    pub fn launch_flash_attn_prefill_bf16(
        &self,
        stream: CuStream,
        p: Sm89FlashAttnParams,
    ) -> Result<(), CudaError> {
        if p.q_len == 0 || p.num_q_heads == 0 || p.head_dim == 0 {
            return Ok(());
        }
        if p.head_dim > 256 || p.num_kv_heads == 0 || !p.num_q_heads.is_multiple_of(p.num_kv_heads)
        {
            return Err(CudaError::InvalidArg(format!(
                "invalid sm89 flash_attn_prefill head config: q_heads={} kv_heads={} head_dim={}",
                p.num_q_heads, p.num_kv_heads, p.head_dim
            )));
        }
        self.flash_attn_prefill_bf16.launch(
            stream,
            (p.num_q_heads, p.q_len.div_ceil(4), 1),
            (128, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.q),
                KernelArg::Ptr(p.k_cache),
                KernelArg::Ptr(p.v_cache),
                KernelArg::Ptr(p.block_table.unwrap_or(0)),
                KernelArg::Ptr(p.out),
                KernelArg::U32(p.q_len),
                KernelArg::U32(p.past_len),
                KernelArg::U32(p.total_kv_len),
                KernelArg::U32(p.num_q_heads),
                KernelArg::U32(p.num_kv_heads),
                KernelArg::U32(p.head_dim),
                KernelArg::U32(p.page_size),
                KernelArg::F32(p.scale),
                KernelArg::U32(u32::from(p.causal)),
            ],
        )
    }

    pub fn launch_flash_attn_decode_bf16(
        &self,
        stream: CuStream,
        p: Sm89FlashAttnParams,
    ) -> Result<(), CudaError> {
        if p.q_len == 0 || p.num_q_heads == 0 || p.head_dim == 0 {
            return Ok(());
        }
        if p.head_dim > 256 || p.num_kv_heads == 0 || !p.num_q_heads.is_multiple_of(p.num_kv_heads)
        {
            return Err(CudaError::InvalidArg(format!(
                "invalid sm89 flash_attn_decode head config: q_heads={} kv_heads={} head_dim={}",
                p.num_q_heads, p.num_kv_heads, p.head_dim
            )));
        }
        self.flash_attn_decode_bf16.launch(
            stream,
            (p.num_q_heads, p.q_len, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(p.q),
                KernelArg::Ptr(p.k_cache),
                KernelArg::Ptr(p.v_cache),
                KernelArg::Ptr(p.block_table.unwrap_or(0)),
                KernelArg::Ptr(p.out),
                KernelArg::U32(p.q_len),
                KernelArg::U32(p.past_len),
                KernelArg::U32(p.total_kv_len),
                KernelArg::U32(p.num_q_heads),
                KernelArg::U32(p.num_kv_heads),
                KernelArg::U32(p.head_dim),
                KernelArg::U32(p.page_size),
                KernelArg::F32(p.scale),
                KernelArg::U32(u32::from(p.causal)),
            ],
        )
    }
}
