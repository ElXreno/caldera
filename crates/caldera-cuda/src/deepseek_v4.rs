use crate::deepseek_v4_src::DEEPSEEK_V4_KERNELS_SRC;
use crate::{
    CuDevicePtr, CuStream, CudaError, CudaRuntimeRef, KernelArg, KernelPack, NvrtcApi,
    OwnedCuModule, OwnedKernelFn,
};
use std::path::Path;
use std::sync::Arc;

pub const DEEPSEEK_V4_KERNEL_COUNT: usize = 10;

pub fn compile_deepseek_v4_ptx_and_cubin(
    nvrtc: &NvrtcApi,
    arch: &str,
) -> Result<(Vec<u8>, Vec<u8>), CudaError> {
    let cache_dir = crate::default_nvrtc_cache_dir();
    let compute_arch = if arch == "sm_120a" || arch == "sm_120f" || arch == "sm_120" {
        "compute_120a"
    } else if let Some(rest) = arch.strip_prefix("sm_") {
        return {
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
            if !cubin.is_cubin {
                Err(CudaError::Unsupported(format!(
                    "NVRTC failed to emit native {arch} DeepSeekV4 CUBIN"
                )))
            } else {
                Ok((ptx.image, cubin.image))
            }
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

pub struct DeepSeekV4Kernels {
    module: Arc<OwnedCuModule>,
    had128_mul_f16: OwnedKernelFn,
    exl3_mul1_gemv: OwnedKernelFn,
    clamped_swiglu_f32: OwnedKernelFn,
    hc_mix_sinkhorn_f32: OwnedKernelFn,
    rope_tail64_normal_f32: OwnedKernelFn,
    fake_quant_fp8_pow2_32_f32: OwnedKernelFn,
    kv_compress_pool2_f32: OwnedKernelFn,
    csa_flash_attn_d512_f32: OwnedKernelFn,
    router_sqrt_softplus_topk_f32: OwnedKernelFn,
    engram_gate_add_f32: OwnedKernelFn,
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
        let had128_mul_f16 = module.get_function("ds41_had128_mul_f16")?;
        let exl3_mul1_gemv = module.get_function("ds41_exl3_mul1_gemv")?;
        let clamped_swiglu_f32 = module.get_function("ds41_clamped_swiglu_f32")?;
        let hc_mix_sinkhorn_f32 = module.get_function("ds41_hc_mix_sinkhorn_f32")?;
        let rope_tail64_normal_f32 = module.get_function("ds41_rope_tail64_normal_f32")?;
        let fake_quant_fp8_pow2_32_f32 = module.get_function("ds41_fake_quant_fp8_pow2_32_f32")?;
        let kv_compress_pool2_f32 = module.get_function("ds41_kv_compress_pool2_f32")?;
        let csa_flash_attn_d512_f32 = module.get_function("ds41_csa_flash_attn_d512_f32")?;
        let router_sqrt_softplus_topk_f32 =
            module.get_function("ds41_router_sqrt_softplus_topk_f32")?;
        let engram_gate_add_f32 = module.get_function("ds41_engram_gate_add_f32")?;

        Ok(Arc::new(Self {
            module,
            had128_mul_f16,
            exl3_mul1_gemv,
            clamped_swiglu_f32,
            hc_mix_sinkhorn_f32,
            rope_tail64_normal_f32,
            fake_quant_fp8_pow2_32_f32,
            kv_compress_pool2_f32,
            csa_flash_attn_d512_f32,
            router_sqrt_softplus_topk_f32,
            engram_gate_add_f32,
        }))
    }

    pub fn module(&self) -> &Arc<OwnedCuModule> {
        &self.module
    }

    fn all_functions(&self) -> [&OwnedKernelFn; DEEPSEEK_V4_KERNEL_COUNT] {
        [
            &self.had128_mul_f16,
            &self.exl3_mul1_gemv,
            &self.clamped_swiglu_f32,
            &self.hc_mix_sinkhorn_f32,
            &self.rope_tail64_normal_f32,
            &self.fake_quant_fp8_pow2_32_f32,
            &self.kv_compress_pool2_f32,
            &self.csa_flash_attn_d512_f32,
            &self.router_sqrt_softplus_topk_f32,
            &self.engram_gate_add_f32,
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
        if !matches!(p.k2, 4 | 5 | 6 | 8) {
            return Err(CudaError::InvalidArg(format!(
                "ds41_exl3_mul1_gemv unsupported k2={} (expected 4, 5, 6, or 8)",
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
        let grid_x = p.hidden_size.div_ceil(256).max(1);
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
        let (inv_freq_step, freq_scale, corr_low, corr_high, ext_factor, mscale) = if p.ratio > 0 {
            if p.yarn.factor <= 0.0 || p.yarn.compress_rope_theta <= 1.0 || p.yarn.orig_ctx == 0 {
                return Err(CudaError::InvalidArg(
                    "invalid YaRN configuration for compressed RoPE".into(),
                ));
            }
            let (low, high) = ds41_yarn_corr_dims(
                64,
                p.yarn.orig_ctx,
                p.yarn.beta_fast,
                p.yarn.beta_slow,
                p.yarn.compress_rope_theta,
            );
            (
                p.yarn.compress_rope_theta.powf(-2.0 / 64.0),
                (1.0 / p.yarn.factor) as f32,
                low,
                high,
                1.0f32,
                p.yarn.mscale,
            )
        } else {
            (
                (p.rope_theta as f64).powf(-2.0 / 64.0),
                1.0f32,
                0.0f32,
                0.0f32,
                0.0f32,
                1.0f32,
            )
        };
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

    pub fn launch_kv_compress_pool2_f32(
        &self,
        stream: CuStream,
        p: Ds41KvCompressPool2Params,
    ) -> Result<(), CudaError> {
        if p.num_tokens == 0 || p.d_head == 0 {
            return Ok(());
        }
        if p.pos0 < 0 {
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
                KernelArg::U32(p.num_tokens),
                KernelArg::U32(p.d_head),
                KernelArg::I32(p.pos0),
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
    assert!(matches!(k2, 4 | 5 | 6 | 8));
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
    let (inv_freq_step, freq_scale, corr_low, corr_high, ext_factor, mscale) = if ratio > 0 {
        let (low, high) = ds41_yarn_corr_dims(
            64,
            yarn.orig_ctx,
            yarn.beta_fast,
            yarn.beta_slow,
            yarn.compress_rope_theta,
        );
        (
            yarn.compress_rope_theta.powf(-2.0 / 64.0),
            (1.0 / yarn.factor) as f32,
            low,
            high,
            1.0f32,
            yarn.mscale,
        )
    } else {
        (
            (rope_theta as f64).powf(-2.0 / 64.0),
            1.0f32,
            0.0f32,
            0.0f32,
            0.0f32,
            1.0f32,
        )
    };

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

fn cpu_round_e4m3fn(x: f32) -> f32 {
    let bits = x.to_bits();
    let sign = if (bits & 0x8000_0000) != 0 {
        -1.0f32
    } else {
        1.0f32
    };
    let ax = x.abs().min(448.0);
    if ax < (1.0 / 1024.0) {
        return 0.0f32.copysign(x);
    }
    if ax < (1.0 / 64.0) {
        let scaled = ax * 512.0;
        let fl = scaled.floor();
        let diff = scaled - fl;
        let mut q = fl as u32;
        if diff > 0.5 || (diff == 0.5 && (q & 1) != 0) {
            q += 1;
        }
        return sign * ((q as f32) / 512.0);
    }
    let exp = (((ax.to_bits() >> 23) & 0xff) as i32) - 127;
    let step = 2.0f32.powi(exp - 3);
    let scaled = ax / step;
    let fl = scaled.floor();
    let diff = scaled - fl;
    let mut q = fl as u32;
    if diff > 0.5 || (diff == 0.5 && (q & 1) != 0) {
        q += 1;
    }
    let val = (q as f32) * step;
    sign * val.min(448.0)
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
        let t = amax / 448.0;
        let tbits = t.to_bits();
        let s = if (tbits & 0x007f_ffff) == 0 {
            t
        } else {
            f32::from_bits((tbits & 0xff80_0000) + 0x0080_0000)
        };
        for (o, &xi) in out_blk.iter_mut().zip(in_blk.iter()) {
            let v = (xi / s).clamp(-448.0, 448.0);
            *o = cpu_round_e4m3fn(v) * s;
        }
    }
    out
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

    let float_desc_key = |v: f32| -> u32 {
        if v.is_nan() {
            return u32::MAX;
        }
        let u = v.to_bits();
        !if (u & 0x8000_0000) != 0 {
            !u
        } else {
            u | 0x8000_0000
        }
    };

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
            let key = ((float_desc_key(sel) as u64) << 32) | (e as u64);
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
