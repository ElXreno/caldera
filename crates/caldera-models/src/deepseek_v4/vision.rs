use crate::ModelError;
use crate::backend::{EncodedMedia, MediaInput, PlannedMedia};
use crate::common::vision::{DecodedImage, VisionEmbeddingCache, decode_image_bytes};
use crate::common::{TENSOR_ALIGN, align_up};
use crate::deepseek_v4::loader::{
    Ds41GpuMatrix, Ds41MatrixDType, dequant_dense_row_to_f32, find_tensor, find_tensor_opt,
    launch_dense_linear_f32, read_file_span_into, read_gguf_vec_f32, write_f32_le,
};
use caldera_cuda::deepseek_v4::{
    Ds41AddBiasRowsParams, Ds41AddInplaceParams, Ds41F32ToBf16Params, Ds41GeluErfInplaceParams,
    Ds41SplitQkvParams,
};
use caldera_cuda::{
    CuDevicePtr, CuStream, CudaRuntime, DeepSeekV4Kernels, Ds41ClampedSwigluParams,
    Ds41Vision2dRopeParams, Ds41VisionDownsampleConcatParams, Ds41VisionFlashAttnHd64Params,
    Ds41VisionLayerNormParams, GemmExOp, NvrtcGemmBackend, Sm89Kernels, TransientVramLease,
    VramBroker, ds41_cpu_clamped_swiglu_f32, ds41_cpu_vision_2d_rope_f32,
    ds41_cpu_vision_downsample_concat_f32, ds41_cpu_vision_flash_attn_hd64_f32,
    ds41_cpu_vision_layernorm_f32,
};
use caldera_formats::{GgufFile, GgufValue};
use caldera_hal::DType;
use caldera_io::SharedUringDiskFallback;
use std::path::Path;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ds41VisionConfig {
    pub num_layers: usize,
    pub hidden_size: usize,
    pub ffn_size: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub patch_size: usize,
    pub scale_factor: usize,
    pub image_size: usize,
    pub min_pixels: usize,
    pub max_image_tokens: usize,
    pub rope_theta: f32,
    pub norm_eps: f32,
    pub llm_hidden_size: usize,
    pub image_token_id: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ds41ImageGridPlan {
    pub target_width: usize,
    pub target_height: usize,
    pub h_patches: usize,
    pub w_patches: usize,
    pub n_llm_h: usize,
    pub n_llm_w: usize,
    pub span_tokens: usize,
}

#[derive(Debug, Clone)]
struct Ds41VisionBlockDesc {
    ln1_w_off: usize,
    ln1_b_off: Option<usize>,
    qkv_w: Ds41GpuMatrix,
    q_bias_off: usize,
    k_bias_off: usize,
    v_bias_off: usize,
    out_w: Ds41GpuMatrix,
    out_b_off: usize,
    ln2_w_off: usize,
    ln2_b_off: Option<usize>,
    ffn_gate_w: Ds41GpuMatrix,
    ffn_up_w: Ds41GpuMatrix,
    ffn_down_w: Ds41GpuMatrix,
}

#[derive(Debug, Clone)]
pub struct CpuVisionBlockWeights {
    pub ln1_w: Vec<f32>,
    pub ln1_b: Option<Vec<f32>>,
    pub qkv_w: Vec<f32>,
    pub qkv_b: Vec<f32>,
    pub out_w: Vec<f32>,
    pub out_b: Vec<f32>,
    pub ln2_w: Vec<f32>,
    pub ln2_b: Option<Vec<f32>>,
    pub ffn_gate_w: Vec<f32>,
    pub ffn_up_w: Vec<f32>,
    pub ffn_down_w: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct Ds41CpuVisionRef {
    pub cfg: Ds41VisionConfig,
    pub patch_w: Vec<f32>,
    pub patch_b: Vec<f32>,
    pub blocks: Vec<CpuVisionBlockWeights>,
    pub post_ln_w: Vec<f32>,
    pub post_ln_b: Option<Vec<f32>>,
    pub mm1_w: Vec<f32>,
    pub mm1_b: Vec<f32>,
    pub mm2_w: Vec<f32>,
    pub mm2_b: Vec<f32>,
    pub img_start: Vec<f32>,
    pub img_end: Vec<f32>,
    pub img_newline: Vec<f32>,
}

pub struct Ds41VisionEncoder {
    pub cfg: Ds41VisionConfig,
    host_weights: Vec<u8>,
    patch_w: Ds41GpuMatrix,
    patch_b_off: usize,
    blocks: Vec<Ds41VisionBlockDesc>,
    post_ln_w_off: usize,
    post_ln_b_off: Option<usize>,
    mm1_w: Ds41GpuMatrix,
    mm1_b_off: usize,
    mm2_w: Ds41GpuMatrix,
    mm2_b_off: usize,
    img_start: Vec<f32>,
    img_end: Vec<f32>,
    img_newline: Vec<f32>,
    pub cache: VisionEmbeddingCache,
    cpu_ref: Ds41CpuVisionRef,
}

fn gguf_meta_usize(gguf: &GgufFile, key: &str) -> Option<usize> {
    let val = gguf.meta(key)?;
    val.as_usize()
        .or_else(|| val.as_i64().and_then(|v| usize::try_from(v).ok()))
}

fn gguf_meta_f32(gguf: &GgufFile, key: &str) -> Option<f32> {
    match gguf.meta(key)? {
        GgufValue::F32(v) => Some(*v),
        GgufValue::F64(v) => Some(*v as f32),
        other => other
            .as_u64()
            .map(|u| u as f32)
            .or_else(|| other.as_i64().map(|i| i as f32)),
    }
}

pub fn plan_ds41_image(
    width: usize,
    height: usize,
    cfg: &Ds41VisionConfig,
) -> Result<Ds41ImageGridPlan, ModelError> {
    if width == 0 || height == 0 || cfg.patch_size == 0 || cfg.scale_factor == 0 {
        return Err(ModelError::InvalidConfig(
            "invalid image dimensions or vision patch geometry".into(),
        ));
    }
    let cell = cfg.patch_size * cfg.scale_factor;
    let snap = |scale: f64| -> (usize, usize) {
        let sw = (((width as f64) * scale / (cell as f64)).round_ties_even() as usize)
            .max(1)
            .saturating_mul(cell);
        let sh = (((height as f64) * scale / (cell as f64)).round_ties_even() as usize)
            .max(1)
            .saturating_mul(cell);
        (sw, sh)
    };
    let span_for = |w: usize, h: usize| -> usize {
        let gh = h / cfg.patch_size;
        let gw = w / cfg.patch_size;
        let nh = gh.div_ceil(cfg.scale_factor);
        let nw = gw.div_ceil(cfg.scale_factor);
        nh * (nw + 1) + 2
    };

    let mut scale = 1.0f64;
    let px = width.saturating_mul(height);
    if cfg.min_pixels > 0 && px < cfg.min_pixels {
        scale = ((cfg.min_pixels as f64) / (px as f64)).sqrt();
    }
    let (mut tw, mut th) = snap(scale);
    while span_for(tw, th) > cfg.max_image_tokens {
        scale *= 0.95;
        let (nw, nh) = snap(scale);
        tw = nw;
        th = nh;
        if tw == cell && th == cell {
            break;
        }
    }

    let h_patches = th / cfg.patch_size;
    let w_patches = tw / cfg.patch_size;
    let n_llm_h = h_patches.div_ceil(cfg.scale_factor);
    let n_llm_w = w_patches.div_ceil(cfg.scale_factor);
    let span_tokens = n_llm_h * (n_llm_w + 1) + 2;
    Ok(Ds41ImageGridPlan {
        target_width: tw,
        target_height: th,
        h_patches,
        w_patches,
        n_llm_h,
        n_llm_w,
        span_tokens,
    })
}

pub fn preprocess_ds41_patches(
    img: &DecodedImage,
    plan: Ds41ImageGridPlan,
    patch_size: usize,
) -> Vec<f32> {
    let tw = plan.target_width;
    let th = plan.target_height;
    let resized = resize_rgb_bilinear(img, tw, th);
    let hp = plan.h_patches;
    let wp = plan.w_patches;
    let patch_dim = 3 * patch_size * patch_size;
    let mut patches = vec![0.0f32; hp * wp * patch_dim];
    for py in 0..hp {
        for px in 0..wp {
            let p_idx = py * wp + px;
            let dst = &mut patches[p_idx * patch_dim..(p_idx + 1) * patch_dim];
            for c in 0..3 {
                for ky in 0..patch_size {
                    for kx in 0..patch_size {
                        let y = py * patch_size + ky;
                        let x = px * patch_size + kx;
                        let v = resized[(y * tw + x) * 3 + c];
                        let norm = (v / 255.0 - 0.5) / 0.5;
                        dst[(c * patch_size + ky) * patch_size + kx] = norm;
                    }
                }
            }
        }
    }
    patches
}

fn resize_rgb_bilinear(src: &DecodedImage, dst_w: usize, dst_h: usize) -> Vec<f32> {
    if src.width == dst_w && src.height == dst_h {
        return src.rgb.iter().map(|&b| b as f32).collect();
    }
    let sx = (src.width as f64) / (dst_w as f64);
    let sy = (src.height as f64) / (dst_h as f64);
    let max_x = (src.width - 1) as isize;
    let max_y = (src.height - 1) as isize;
    let mut out = vec![0.0f32; dst_h * dst_w * 3];
    for dy in 0..dst_h {
        let fy = (((dy as f64) + 0.5) * sy - 0.5) as f32;
        let y0 = fy.floor() as isize;
        let wy = fy - (y0 as f32);
        let y_a = y0.clamp(0, max_y) as usize;
        let y_b = (y0 + 1).clamp(0, max_y) as usize;
        for dx in 0..dst_w {
            let fx = (((dx as f64) + 0.5) * sx - 0.5) as f32;
            let x0 = fx.floor() as isize;
            let wx = fx - (x0 as f32);
            let x_a = x0.clamp(0, max_x) as usize;
            let x_b = (x0 + 1).clamp(0, max_x) as usize;
            let w00 = (1.0 - wx) * (1.0 - wy);
            let w10 = wx * (1.0 - wy);
            let w01 = (1.0 - wx) * wy;
            let w11 = wx * wy;
            for c in 0..3 {
                let p00 = src.rgb[(y_a * src.width + x_a) * 3 + c] as f32;
                let p10 = src.rgb[(y_a * src.width + x_b) * 3 + c] as f32;
                let p01 = src.rgb[(y_b * src.width + x_a) * 3 + c] as f32;
                let p11 = src.rgb[(y_b * src.width + x_b) * 3 + c] as f32;
                out[(dy * dst_w + dx) * 3 + c] = w00 * p00 + w10 * p10 + w01 * p01 + w11 * p11;
            }
        }
    }
    out
}

fn gelu_erf_f32(x: f32) -> f32 {
    0.5 * x * (1.0 + erf_approx_f32(x * std::f32::consts::FRAC_1_SQRT_2))
}

fn erf_approx_f32(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0f32 } else { 1.0f32 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = t
        * (0.254_829_6
            + t * (-0.284_496_74 + t * (1.421_413_8 + t * (-1.453_152_1 + t * 1.061_405_4))));
    sign * (1.0 - poly * (-ax * ax).exp())
}

fn cpu_linear_f32(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    rows: usize,
    in_dim: usize,
    out_dim: usize,
) -> Vec<f32> {
    assert_eq!(x.len(), rows * in_dim);
    assert_eq!(w.len(), out_dim * in_dim);
    let mut y = vec![0.0f32; rows * out_dim];
    for r in 0..rows {
        let xr = &x[r * in_dim..(r + 1) * in_dim];
        let yr = &mut y[r * out_dim..(r + 1) * out_dim];
        for o in 0..out_dim {
            let wr = &w[o * in_dim..(o + 1) * in_dim];
            let mut acc = bias.map_or(0.0f64, |b| b[o] as f64);
            for k in 0..in_dim {
                acc += (xr[k] as f64) * (wr[k] as f64);
            }
            yr[o] = acc as f32;
        }
    }
    y
}

impl Ds41CpuVisionRef {
    pub fn forward_patches(&self, patches: &[f32], plan: Ds41ImageGridPlan) -> Vec<f32> {
        let cfg = &self.cfg;
        let n_patches = plan.h_patches * plan.w_patches;
        let patch_dim = 3 * cfg.patch_size * cfg.patch_size;
        let w = cfg.hidden_size;
        let f = cfg.ffn_size;
        let nh = cfg.num_heads;
        let hd = cfg.head_dim;
        assert_eq!(patches.len(), n_patches * patch_dim);

        let mut x = cpu_linear_f32(
            patches,
            &self.patch_w,
            Some(&self.patch_b),
            n_patches,
            patch_dim,
            w,
        );

        for blk in &self.blocks {
            let xn = ds41_cpu_vision_layernorm_f32(
                &x,
                Some(&blk.ln1_w),
                blk.ln1_b.as_deref(),
                n_patches,
                w,
                cfg.norm_eps,
                blk.ln1_b.is_some(),
            );
            let qkv = cpu_linear_f32(&xn, &blk.qkv_w, None, n_patches, w, 3 * w);
            let mut q_raw = vec![0.0f32; n_patches * w];
            let mut k_raw = vec![0.0f32; n_patches * w];
            let mut v_raw = vec![0.0f32; n_patches * w];
            let v_bias = &blk.qkv_b[2 * w..3 * w];
            for r in 0..n_patches {
                q_raw[r * w..(r + 1) * w].copy_from_slice(&qkv[r * 3 * w..r * 3 * w + w]);
                k_raw[r * w..(r + 1) * w].copy_from_slice(&qkv[r * 3 * w + w..r * 3 * w + 2 * w]);
                for d in 0..w {
                    v_raw[r * w + d] = qkv[r * 3 * w + 2 * w + d] + v_bias[d];
                }
            }
            let q_rot = ds41_cpu_vision_2d_rope_f32(
                &q_raw,
                Some(&blk.qkv_b[0..w]),
                plan.h_patches,
                plan.w_patches,
                nh,
                hd,
                cfg.rope_theta,
            );
            let k_rot = ds41_cpu_vision_2d_rope_f32(
                &k_raw,
                Some(&blk.qkv_b[w..2 * w]),
                plan.h_patches,
                plan.w_patches,
                nh,
                hd,
                cfg.rope_theta,
            );
            let attn_o = ds41_cpu_vision_flash_attn_hd64_f32(
                &q_rot,
                &k_rot,
                &v_raw,
                n_patches,
                nh,
                1.0 / (hd as f32).sqrt(),
            );
            let proj_o = cpu_linear_f32(&attn_o, &blk.out_w, Some(&blk.out_b), n_patches, w, w);
            for (xi, &pi) in x.iter_mut().zip(proj_o.iter()) {
                *xi += pi;
            }

            let fn_in = ds41_cpu_vision_layernorm_f32(
                &x,
                Some(&blk.ln2_w),
                blk.ln2_b.as_deref(),
                n_patches,
                w,
                cfg.norm_eps,
                blk.ln2_b.is_some(),
            );
            let gate = cpu_linear_f32(&fn_in, &blk.ffn_gate_w, None, n_patches, w, f);
            let up = cpu_linear_f32(&fn_in, &blk.ffn_up_w, None, n_patches, w, f);
            let inter = ds41_cpu_clamped_swiglu_f32(&gate, &up, 0.0);
            let down = cpu_linear_f32(&inter, &blk.ffn_down_w, None, n_patches, f, w);
            for (xi, &di) in x.iter_mut().zip(down.iter()) {
                *xi += di;
            }
        }

        let post = ds41_cpu_vision_layernorm_f32(
            &x,
            Some(&self.post_ln_w),
            self.post_ln_b.as_deref(),
            n_patches,
            w,
            cfg.norm_eps,
            self.post_ln_b.is_some(),
        );
        let merged = ds41_cpu_vision_downsample_concat_f32(
            &post,
            plan.h_patches,
            plan.w_patches,
            w,
            cfg.scale_factor,
        );
        let n_merged = plan.n_llm_h * plan.n_llm_w;
        let in_mm1 = w * cfg.scale_factor * cfg.scale_factor;
        let d_llm = cfg.llm_hidden_size;
        let mut mid = cpu_linear_f32(
            &merged,
            &self.mm1_w,
            Some(&self.mm1_b),
            n_merged,
            in_mm1,
            d_llm,
        );
        for v in &mut mid {
            *v = gelu_erf_f32(*v);
        }
        let aligned = cpu_linear_f32(&mid, &self.mm2_w, Some(&self.mm2_b), n_merged, d_llm, d_llm);

        assemble_ds41_vision_span(
            &aligned,
            &self.img_start,
            &self.img_newline,
            &self.img_end,
            plan.n_llm_h,
            plan.n_llm_w,
            d_llm,
        )
    }
}

pub fn assemble_ds41_vision_span(
    aligned: &[f32],
    img_start: &[f32],
    img_newline: &[f32],
    img_end: &[f32],
    n_llm_h: usize,
    n_llm_w: usize,
    d_llm: usize,
) -> Vec<f32> {
    let total_rows = n_llm_h * (n_llm_w + 1) + 2;
    let mut out = Vec::with_capacity(total_rows * d_llm);
    out.extend_from_slice(img_start);
    for r in 0..n_llm_h {
        let row_slice = &aligned[r * n_llm_w * d_llm..(r + 1) * n_llm_w * d_llm];
        out.extend_from_slice(row_slice);
        out.extend_from_slice(img_newline);
    }
    out.extend_from_slice(img_end);
    out
}

#[allow(clippy::too_many_arguments)]
fn launch_vision_linear_f32(
    stream: CuStream,
    ds41: &DeepSeekV4Kernels,
    sm89: &Sm89Kernels,
    gemm: &NvrtcGemmBackend,
    x_f32: CuDevicePtr,
    w: Ds41GpuMatrix,
    y_f32: CuDevicePtr,
    num_tokens: usize,
    d_x_bf16: CuDevicePtr,
    x_bf16_cap_bytes: usize,
) -> Result<(), ModelError> {
    if num_tokens == 0 || w.in_dim == 0 || w.out_dim == 0 {
        return Ok(());
    }
    let x_elems = num_tokens.saturating_mul(w.in_dim);
    if w.dtype == Ds41MatrixDType::Bf16
        && num_tokens > 8
        && x_elems.saturating_mul(2) <= x_bf16_cap_bytes
        && let Ok(n_u32) = u32::try_from(x_elems)
    {
        ds41.launch_f32_to_bf16(
            stream,
            Ds41F32ToBf16Params {
                src: x_f32,
                dst: d_x_bf16,
                n: n_u32,
            },
        )?;
        gemm.matmul_ex(
            stream,
            GemmExOp {
                m: num_tokens,
                n: w.out_dim,
                k: w.in_dim,
                a: d_x_bf16,
                b: w.ptr,
                c: y_f32,
                d: y_f32,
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
        return Ok(());
    }
    launch_dense_linear_f32(stream, ds41, sm89, gemm, x_f32, w, y_f32, num_tokens, None)
}

impl Ds41VisionEncoder {
    pub fn load(
        mmproj_path: &Path,
        llm_hidden_size: usize,
        image_token_id: u32,
        shared_uring: Option<&Arc<SharedUringDiskFallback>>,
    ) -> Result<Self, ModelError> {
        let gguf = GgufFile::open(mmproj_path)?;
        let arch = gguf.architecture().unwrap_or("");
        if arch.eq_ignore_ascii_case("clip") {
            let proj = gguf.meta_str("clip.projector_type").unwrap_or("");
            if proj != "deepseek41v" && proj != "deepseek4v" {
                return Err(ModelError::UnsupportedArch(format!(
                    "unsupported clip.projector_type '{proj}', expected deepseek41v or deepseek4v"
                )));
            }
        }

        let num_layers = gguf_meta_usize(&gguf, "clip.vision.block_count").ok_or_else(|| {
            ModelError::InvalidConfig("mmproj missing clip.vision.block_count".into())
        })?;
        let hidden_size =
            gguf_meta_usize(&gguf, "clip.vision.embedding_length").ok_or_else(|| {
                ModelError::InvalidConfig("mmproj missing clip.vision.embedding_length".into())
            })?;
        let ffn_size =
            gguf_meta_usize(&gguf, "clip.vision.feed_forward_length").ok_or_else(|| {
                ModelError::InvalidConfig("mmproj missing clip.vision.feed_forward_length".into())
            })?;
        let num_heads =
            gguf_meta_usize(&gguf, "clip.vision.attention.head_count").ok_or_else(|| {
                ModelError::InvalidConfig("mmproj missing clip.vision.attention.head_count".into())
            })?;
        if num_heads == 0 || !hidden_size.is_multiple_of(num_heads) {
            return Err(ModelError::InvalidConfig(format!(
                "invalid vision hidden_size={hidden_size} num_heads={num_heads}"
            )));
        }
        let head_dim = hidden_size / num_heads;
        if head_dim != 64 {
            return Err(ModelError::UnsupportedArch(format!(
                "DeepSeek-V4.1 ViT requires head_dim == 64, got {head_dim}"
            )));
        }
        let patch_size = gguf_meta_usize(&gguf, "clip.vision.patch_size").unwrap_or(14);
        let scale_factor =
            gguf_meta_usize(&gguf, "clip.vision.projector.scale_factor").unwrap_or(3);
        let image_size = gguf_meta_usize(&gguf, "clip.vision.image_size").unwrap_or(672);
        let min_pixels = gguf_meta_usize(&gguf, "clip.vision.image_min_pixels").unwrap_or(295_936);
        let max_image_tokens =
            gguf_meta_usize(&gguf, "clip.vision.max_image_tokens").unwrap_or(1024);
        let norm_eps =
            gguf_meta_f32(&gguf, "clip.vision.attention.layer_norm_epsilon").unwrap_or(1.0e-6);
        let rope_theta = gguf_meta_f32(&gguf, "clip.vision.rope.freq_base").unwrap_or(10_000.0);

        let cfg = Ds41VisionConfig {
            num_layers,
            hidden_size,
            ffn_size,
            num_heads,
            head_dim,
            patch_size,
            scale_factor,
            image_size,
            min_pixels,
            max_image_tokens,
            rope_theta,
            norm_eps,
            llm_hidden_size,
            image_token_id,
        };

        let mut host_weights: Vec<u8> = Vec::new();
        let push_bytes = |stash: &mut Vec<u8>, raw: &[u8]| -> usize {
            let off = align_up(stash.len(), TENSOR_ALIGN);
            stash.resize(align_up(off + raw.len().max(4), TENSOR_ALIGN), 0);
            stash[off..off + raw.len()].copy_from_slice(raw);
            off
        };
        let push_f32 = |stash: &mut Vec<u8>, vals: &[f32]| -> usize {
            let mut raw = vec![0u8; vals.len() * 4];
            write_f32_le(vals, &mut raw);
            push_bytes(stash, &raw)
        };

        let read_vec = |cands: &[&str], len: usize| -> Result<Vec<f32>, ModelError> {
            let info = find_tensor(&gguf, cands)?;
            read_gguf_vec_f32(&gguf, mmproj_path, info, len, shared_uring)
        };
        let read_vec_opt = |cands: &[&str], len: usize| -> Result<Option<Vec<f32>>, ModelError> {
            let Some(info) = find_tensor_opt(&gguf, cands) else {
                return Ok(None);
            };
            Ok(Some(read_gguf_vec_f32(
                &gguf,
                mmproj_path,
                info,
                len,
                shared_uring,
            )?))
        };
        let read_mat_and_f32 = |stash: &mut Vec<u8>,
                                cands: &[&str],
                                in_dim: usize,
                                out_dim: usize,
                                force_f32_gpu: bool|
         -> Result<(Ds41GpuMatrix, Vec<f32>), ModelError> {
            let info = find_tensor(&gguf, cands)?;
            let total_elems: usize = info.shape.iter().copied().product();
            if total_elems != in_dim * out_dim {
                return Err(ModelError::ShapeMismatch(format!(
                    "{} expected {} elems ({in_dim}x{out_dim}), got {} ({:?})",
                    info.name,
                    in_dim * out_dim,
                    total_elems,
                    info.shape
                )));
            }
            let dt = Ds41MatrixDType::from_gguf_type(info.ggml_type)?;
            let row_b = dt.row_bytes(in_dim)?;
            let total_b = row_b * out_dim;
            let (shard_path, file_off, _) = gguf.tensor_file_location(&info.name)?;
            let mut raw = vec![0u8; total_b];
            read_file_span_into(shard_path, file_off, &mut raw, shared_uring)?;
            let mut f32_vals = vec![0.0f32; in_dim * out_dim];
            for r in 0..out_dim {
                dequant_dense_row_to_f32(
                    &raw[r * row_b..(r + 1) * row_b],
                    dt,
                    in_dim,
                    &mut f32_vals[r * in_dim..(r + 1) * in_dim],
                )?;
            }
            if force_f32_gpu || !in_dim.is_multiple_of(32) {
                let off = push_f32(stash, &f32_vals);
                Ok((
                    Ds41GpuMatrix {
                        ptr: off as u64,
                        offset: off,
                        byte_len: f32_vals.len() * 4,
                        dtype: Ds41MatrixDType::F32,
                        in_dim,
                        out_dim,
                    },
                    f32_vals,
                ))
            } else {
                let off = push_bytes(stash, &raw);
                Ok((
                    Ds41GpuMatrix {
                        ptr: off as u64,
                        offset: off,
                        byte_len: total_b,
                        dtype: dt,
                        in_dim,
                        out_dim,
                    },
                    f32_vals,
                ))
            }
        };

        let patch_dim = 3 * patch_size * patch_size;
        let (patch_w, patch_w_f32) = read_mat_and_f32(
            &mut host_weights,
            &["v.patch_embd.weight", "vision.patch_embed.proj.weight"],
            patch_dim,
            hidden_size,
            true,
        )?;
        let patch_b_f32 = read_vec(
            &["v.patch_embd.bias", "vision.patch_embed.proj.bias"],
            hidden_size,
        )?;
        let patch_b_off = push_f32(&mut host_weights, &patch_b_f32);

        let mut blocks = Vec::with_capacity(num_layers);
        let mut cpu_blocks = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let ln1_w = read_vec(
                &[
                    &format!("v.blk.{l}.ln1.weight"),
                    &format!("vision.blocks.{l}.norm1.weight"),
                ],
                hidden_size,
            )?;
            let ln1_b = read_vec_opt(
                &[
                    &format!("v.blk.{l}.ln1.bias"),
                    &format!("vision.blocks.{l}.norm1.bias"),
                ],
                hidden_size,
            )?;
            let ln1_w_off = push_f32(&mut host_weights, &ln1_w);
            let ln1_b_off = ln1_b.as_ref().map(|b| push_f32(&mut host_weights, b));

            let (qkv_w, qkv_w_f32) = read_mat_and_f32(
                &mut host_weights,
                &[
                    &format!("v.blk.{l}.attn_qkv.weight"),
                    &format!("vision.blocks.{l}.attn.wqkv.weight"),
                ],
                hidden_size,
                3 * hidden_size,
                false,
            )?;
            let qkv_b = read_vec(
                &[
                    &format!("v.blk.{l}.attn_qkv.bias"),
                    &format!("vision.blocks.{l}.attn.wqkv.bias"),
                ],
                3 * hidden_size,
            )?;
            let q_bias_off = push_f32(&mut host_weights, &qkv_b[0..hidden_size]);
            let k_bias_off = push_f32(&mut host_weights, &qkv_b[hidden_size..2 * hidden_size]);
            let v_bias_off = push_f32(&mut host_weights, &qkv_b[2 * hidden_size..3 * hidden_size]);

            let (out_w, out_w_f32) = read_mat_and_f32(
                &mut host_weights,
                &[
                    &format!("v.blk.{l}.attn_out.weight"),
                    &format!("vision.blocks.{l}.attn.wo.weight"),
                ],
                hidden_size,
                hidden_size,
                false,
            )?;
            let out_b = read_vec(
                &[
                    &format!("v.blk.{l}.attn_out.bias"),
                    &format!("vision.blocks.{l}.attn.wo.bias"),
                ],
                hidden_size,
            )?;
            let out_b_off = push_f32(&mut host_weights, &out_b);

            let ln2_w = read_vec(
                &[
                    &format!("v.blk.{l}.ln2.weight"),
                    &format!("vision.blocks.{l}.norm2.weight"),
                ],
                hidden_size,
            )?;
            let ln2_b = read_vec_opt(
                &[
                    &format!("v.blk.{l}.ln2.bias"),
                    &format!("vision.blocks.{l}.norm2.bias"),
                ],
                hidden_size,
            )?;
            let ln2_w_off = push_f32(&mut host_weights, &ln2_w);
            let ln2_b_off = ln2_b.as_ref().map(|b| push_f32(&mut host_weights, b));

            let (ffn_gate_w, ffn_gate_f32, ffn_up_w, ffn_up_f32) =
                if find_tensor_opt(&gguf, &[&format!("v.blk.{l}.ffn_gate.weight")]).is_some() {
                    let (gw, gf) = read_mat_and_f32(
                        &mut host_weights,
                        &[&format!("v.blk.{l}.ffn_gate.weight")],
                        hidden_size,
                        ffn_size,
                        false,
                    )?;
                    let (uw, uf) = read_mat_and_f32(
                        &mut host_weights,
                        &[&format!("v.blk.{l}.ffn_up.weight")],
                        hidden_size,
                        ffn_size,
                        false,
                    )?;
                    (gw, gf, uw, uf)
                } else {
                    let (_, gu_f32) = read_mat_and_f32(
                        &mut host_weights,
                        &[&format!("vision.blocks.{l}.mlp.w1.weight")],
                        hidden_size,
                        2 * ffn_size,
                        true,
                    )?;
                    let gf = gu_f32[..ffn_size * hidden_size].to_vec();
                    let uf = gu_f32[ffn_size * hidden_size..].to_vec();
                    let g_off = push_f32(&mut host_weights, &gf);
                    let u_off = push_f32(&mut host_weights, &uf);
                    (
                        Ds41GpuMatrix {
                            ptr: g_off as u64,
                            offset: g_off,
                            byte_len: gf.len() * 4,
                            dtype: Ds41MatrixDType::F32,
                            in_dim: hidden_size,
                            out_dim: ffn_size,
                        },
                        gf,
                        Ds41GpuMatrix {
                            ptr: u_off as u64,
                            offset: u_off,
                            byte_len: uf.len() * 4,
                            dtype: Ds41MatrixDType::F32,
                            in_dim: hidden_size,
                            out_dim: ffn_size,
                        },
                        uf,
                    )
                };

            let (ffn_down_w, ffn_down_f32) = read_mat_and_f32(
                &mut host_weights,
                &[
                    &format!("v.blk.{l}.ffn_down.weight"),
                    &format!("vision.blocks.{l}.mlp.w2.weight"),
                ],
                ffn_size,
                hidden_size,
                false,
            )?;

            blocks.push(Ds41VisionBlockDesc {
                ln1_w_off,
                ln1_b_off,
                qkv_w,
                q_bias_off,
                k_bias_off,
                v_bias_off,
                out_w,
                out_b_off,
                ln2_w_off,
                ln2_b_off,
                ffn_gate_w,
                ffn_up_w,
                ffn_down_w,
            });
            cpu_blocks.push(CpuVisionBlockWeights {
                ln1_w,
                ln1_b,
                qkv_w: qkv_w_f32,
                qkv_b,
                out_w: out_w_f32,
                out_b,
                ln2_w,
                ln2_b,
                ffn_gate_w: ffn_gate_f32,
                ffn_up_w: ffn_up_f32,
                ffn_down_w: ffn_down_f32,
            });
        }

        let post_ln_w = read_vec(&["v.post_ln.weight", "vision.norm.weight"], hidden_size)?;
        let post_ln_b = read_vec_opt(&["v.post_ln.bias", "vision.norm.bias"], hidden_size)?;
        let post_ln_w_off = push_f32(&mut host_weights, &post_ln_w);
        let post_ln_b_off = post_ln_b.as_ref().map(|b| push_f32(&mut host_weights, b));

        let in_mm1 = hidden_size * scale_factor * scale_factor;
        let (mm1_w, mm1_w_f32) = read_mat_and_f32(
            &mut host_weights,
            &["mm.1.weight", "aligner.w1.weight"],
            in_mm1,
            llm_hidden_size,
            false,
        )?;
        let mm1_b = read_vec(&["mm.1.bias", "aligner.w1.bias"], llm_hidden_size)?;
        let mm1_b_off = push_f32(&mut host_weights, &mm1_b);

        let (mm2_w, mm2_w_f32) = read_mat_and_f32(
            &mut host_weights,
            &["mm.2.weight", "aligner.w2.weight"],
            llm_hidden_size,
            llm_hidden_size,
            false,
        )?;
        let mm2_b = read_vec(&["mm.2.bias", "aligner.w2.bias"], llm_hidden_size)?;
        let mm2_b_off = push_f32(&mut host_weights, &mm2_b);

        let img_start = read_vec(&["v.token_embd.img_start", "image_start"], llm_hidden_size)?;
        let img_end = read_vec(&["v.token_embd.img_end", "image_end"], llm_hidden_size)?;
        let img_newline = read_vec(&["v.image_newline", "image_newline"], llm_hidden_size)?;

        let cpu_ref = Ds41CpuVisionRef {
            cfg,
            patch_w: patch_w_f32,
            patch_b: patch_b_f32,
            blocks: cpu_blocks,
            post_ln_w,
            post_ln_b,
            mm1_w: mm1_w_f32,
            mm1_b,
            mm2_w: mm2_w_f32,
            mm2_b,
            img_start: img_start.clone(),
            img_end: img_end.clone(),
            img_newline: img_newline.clone(),
        };

        Ok(Self {
            cfg,
            host_weights,
            patch_w,
            patch_b_off,
            blocks,
            post_ln_w_off,
            post_ln_b_off,
            mm1_w,
            mm1_b_off,
            mm2_w,
            mm2_b_off,
            img_start,
            img_end,
            img_newline,
            cache: VisionEmbeddingCache::new(32, 256 << 20),
            cpu_ref,
        })
    }

    pub fn host_bytes(&self) -> usize {
        self.host_weights.len() + self.cache.byte_len()
    }

    pub fn cpu_reference(&self) -> &Ds41CpuVisionRef {
        &self.cpu_ref
    }

    pub fn plan_media(&self, input: &MediaInput) -> Result<PlannedMedia, ModelError> {
        match input {
            MediaInput::Image { bytes, .. } => {
                let content_hash = VisionEmbeddingCache::hash_bytes(bytes);
                let decoded = decode_image_bytes(bytes)?;
                let plan = plan_ds41_image(decoded.width, decoded.height, &self.cfg)?;
                Ok(PlannedMedia {
                    token_count: plan.span_tokens,
                    grid_thw: [1, plan.n_llm_h, plan.n_llm_w],
                    content_hash,
                    expanded_placeholder_tokens: vec![self.cfg.image_token_id; plan.span_tokens],
                })
            }
            MediaInput::VideoFrames { .. } => Err(ModelError::UnsupportedArch(
                "DeepSeek-V4.1 ViT encoder does not support VideoFrames".into(),
            )),
        }
    }

    pub fn required_transient_bytes(&self, plan: Ds41ImageGridPlan) -> usize {
        let n_patches = (plan.h_patches * plan.w_patches).max(1);
        let n_merged = (plan.n_llm_h * plan.n_llm_w).max(1);
        let w = self.cfg.hidden_size;
        let f = self.cfg.ffn_size;
        let patch_dim = 3 * self.cfg.patch_size * self.cfg.patch_size;
        let in_mm1 = w * self.cfg.scale_factor * self.cfg.scale_factor;
        let d_llm = self.cfg.llm_hidden_size;
        let x_bf16_bytes = n_patches.max(n_merged) * in_mm1.max(f).max(d_llm).max(w) * 2;

        let mut total = align_up(self.host_weights.len(), TENSOR_ALIGN);
        let mut add = |b: usize| {
            total = align_up(total + b.max(TENSOR_ALIGN), TENSOR_ALIGN);
        };
        add(n_patches * patch_dim * 4);
        add(n_patches * w * 4);
        add(n_patches * w * 4);
        add(n_patches * 3 * w * 4);
        add(n_patches * w * 4);
        add(n_patches * w * 4);
        add(n_patches * w * 4);
        add(n_patches * w * 4);
        add(n_patches * f * 4);
        add(n_patches * f * 4);
        add(n_patches * f * 4);
        add(x_bf16_bytes);
        add(n_merged * in_mm1 * 4);
        add(n_merged * d_llm * 4);
        add(n_merged * d_llm * 4);
        total
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_image_with_lease(
        &mut self,
        rt: &Arc<CudaRuntime>,
        ds41: &DeepSeekV4Kernels,
        sm89: &Sm89Kernels,
        gemm: &NvrtcGemmBackend,
        lease: TransientVramLease,
        decoded: &DecodedImage,
        plan: Ds41ImageGridPlan,
        content_hash: [u8; 32],
    ) -> Result<Arc<EncodedMedia>, ModelError> {
        let patches = preprocess_ds41_patches(decoded, plan, self.cfg.patch_size);
        let rows = self.run_gpu_pipeline_in_lease(rt, ds41, sm89, gemm, &lease, &patches, plan)?;
        drop(lease);
        let media = Arc::new(EncodedMedia {
            embeddings_f32: rows,
            token_count: plan.span_tokens,
            hidden_size: self.cfg.llm_hidden_size,
            mrope_positions: None,
            content_hash,
        });
        self.cache.insert(Arc::clone(&media));
        Ok(media)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_patches_with_broker(
        &self,
        rt: &Arc<CudaRuntime>,
        ds41: &DeepSeekV4Kernels,
        sm89: &Sm89Kernels,
        gemm: &NvrtcGemmBackend,
        broker: &VramBroker,
        patches: &[f32],
        plan: Ds41ImageGridPlan,
    ) -> Result<Vec<f32>, ModelError> {
        let req = self.required_transient_bytes(plan);
        let n_slabs = req.div_ceil(broker.slab_bytes().max(1)).max(1);
        let lease = broker.borrow_transient(n_slabs)?;
        let out = self.run_gpu_pipeline_in_lease(rt, ds41, sm89, gemm, &lease, patches, plan)?;
        drop(lease);
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_gpu_pipeline_in_lease(
        &self,
        rt: &Arc<CudaRuntime>,
        ds41: &DeepSeekV4Kernels,
        sm89: &Sm89Kernels,
        gemm: &NvrtcGemmBackend,
        lease: &TransientVramLease,
        patches: &[f32],
        plan: Ds41ImageGridPlan,
    ) -> Result<Vec<f32>, ModelError> {
        let base = lease.dev_ptr();
        let n_patches = plan.h_patches * plan.w_patches;
        let n_merged = plan.n_llm_h * plan.n_llm_w;
        let w = self.cfg.hidden_size;
        let f = self.cfg.ffn_size;
        let nh = self.cfg.num_heads;
        let hd = self.cfg.head_dim;
        let patch_dim = 3 * self.cfg.patch_size * self.cfg.patch_size;
        let in_mm1 = w * self.cfg.scale_factor * self.cfg.scale_factor;
        let d_llm = self.cfg.llm_hidden_size;
        let x_bf16_bytes = n_patches.max(n_merged).max(1) * in_mm1.max(f).max(d_llm).max(w) * 2;

        rt.copy_htod_sync(base, &self.host_weights)?;

        let mut cur = base + align_up(self.host_weights.len(), TENSOR_ALIGN) as u64;
        let mut alloc = |b: usize| -> CuDevicePtr {
            let p = cur;
            cur += align_up(b.max(TENSOR_ALIGN), TENSOR_ALIGN) as u64;
            p
        };
        let d_patches = alloc(n_patches * patch_dim * 4);
        let d_x = alloc(n_patches * w * 4);
        let d_xn = alloc(n_patches * w * 4);
        let d_qkv = alloc(n_patches * 3 * w * 4);
        let d_q = alloc(n_patches * w * 4);
        let d_k = alloc(n_patches * w * 4);
        let d_v = alloc(n_patches * w * 4);
        let d_attn_o = alloc(n_patches * w * 4);
        let d_gate = alloc(n_patches * f * 4);
        let d_up = alloc(n_patches * f * 4);
        let d_inter = alloc(n_patches * f * 4);
        let d_x_bf16 = alloc(x_bf16_bytes);
        let d_merged = alloc(n_merged * in_mm1 * 4);
        let d_mid = alloc(n_merged * d_llm * 4);
        let d_aligned = alloc(n_merged * d_llm * 4);

        rt.copy_htod_sync(d_patches, patches)?;

        let reb = |mut m: Ds41GpuMatrix| -> Ds41GpuMatrix {
            m.ptr = base + m.offset as u64;
            m
        };

        let s = rt.compute_stream;
        launch_vision_linear_f32(
            s,
            ds41,
            sm89,
            gemm,
            d_patches,
            reb(self.patch_w),
            d_x,
            n_patches,
            d_x_bf16,
            x_bf16_bytes,
        )?;
        ds41.launch_add_bias_rows_f32(
            s,
            Ds41AddBiasRowsParams {
                mat: d_x,
                bias: base + self.patch_b_off as u64,
                rows: n_patches as u32,
                cols: w as u32,
            },
        )?;

        for blk in &self.blocks {
            ds41.launch_vision_layernorm_f32(
                s,
                Ds41VisionLayerNormParams {
                    x: d_x,
                    weight: Some(base + blk.ln1_w_off as u64),
                    bias: blk.ln1_b_off.map(|o| base + o as u64),
                    out: d_xn,
                    rows: n_patches as u32,
                    hidden_size: w as u32,
                    eps: self.cfg.norm_eps,
                    subtract_mean: blk.ln1_b_off.is_some(),
                },
            )?;
            launch_vision_linear_f32(
                s,
                ds41,
                sm89,
                gemm,
                d_xn,
                reb(blk.qkv_w),
                d_qkv,
                n_patches,
                d_x_bf16,
                x_bf16_bytes,
            )?;
            ds41.launch_split_qkv_f32(
                s,
                Ds41SplitQkvParams {
                    qkv: d_qkv,
                    q: d_q,
                    k: d_k,
                    v: d_v,
                    rows: n_patches as u32,
                    width: w as u32,
                },
            )?;
            ds41.launch_add_bias_rows_f32(
                s,
                Ds41AddBiasRowsParams {
                    mat: d_v,
                    bias: base + blk.v_bias_off as u64,
                    rows: n_patches as u32,
                    cols: w as u32,
                },
            )?;
            ds41.launch_vision_2d_rope_f32(
                s,
                Ds41Vision2dRopeParams {
                    src: d_q,
                    bias: Some(base + blk.q_bias_off as u64),
                    dst: d_q,
                    h_patches: plan.h_patches as u32,
                    w_patches: plan.w_patches as u32,
                    n_heads: nh as u32,
                    head_dim: hd as u32,
                    src_row_stride: w as u32,
                    dst_row_stride: w as u32,
                    rope_theta: self.cfg.rope_theta,
                },
            )?;
            ds41.launch_vision_2d_rope_f32(
                s,
                Ds41Vision2dRopeParams {
                    src: d_k,
                    bias: Some(base + blk.k_bias_off as u64),
                    dst: d_k,
                    h_patches: plan.h_patches as u32,
                    w_patches: plan.w_patches as u32,
                    n_heads: nh as u32,
                    head_dim: hd as u32,
                    src_row_stride: w as u32,
                    dst_row_stride: w as u32,
                    rope_theta: self.cfg.rope_theta,
                },
            )?;
            ds41.launch_vision_flash_attn_hd64_f32(
                s,
                Ds41VisionFlashAttnHd64Params {
                    q: d_q,
                    k: d_k,
                    v: d_v,
                    out: d_attn_o,
                    n_patches: n_patches as u32,
                    n_heads: nh as u32,
                    q_row_stride: w as u32,
                    k_row_stride: w as u32,
                    v_row_stride: w as u32,
                    out_row_stride: w as u32,
                    scale: 1.0 / (hd as f32).sqrt(),
                },
            )?;
            launch_vision_linear_f32(
                s,
                ds41,
                sm89,
                gemm,
                d_attn_o,
                reb(blk.out_w),
                d_xn,
                n_patches,
                d_x_bf16,
                x_bf16_bytes,
            )?;
            ds41.launch_add_bias_rows_f32(
                s,
                Ds41AddBiasRowsParams {
                    mat: d_xn,
                    bias: base + blk.out_b_off as u64,
                    rows: n_patches as u32,
                    cols: w as u32,
                },
            )?;
            ds41.launch_add_inplace_f32(
                s,
                Ds41AddInplaceParams {
                    dst: d_x,
                    delta: d_xn,
                    n: (n_patches * w) as u32,
                },
            )?;

            ds41.launch_vision_layernorm_f32(
                s,
                Ds41VisionLayerNormParams {
                    x: d_x,
                    weight: Some(base + blk.ln2_w_off as u64),
                    bias: blk.ln2_b_off.map(|o| base + o as u64),
                    out: d_xn,
                    rows: n_patches as u32,
                    hidden_size: w as u32,
                    eps: self.cfg.norm_eps,
                    subtract_mean: blk.ln2_b_off.is_some(),
                },
            )?;
            launch_vision_linear_f32(
                s,
                ds41,
                sm89,
                gemm,
                d_xn,
                reb(blk.ffn_gate_w),
                d_gate,
                n_patches,
                d_x_bf16,
                x_bf16_bytes,
            )?;
            launch_vision_linear_f32(
                s,
                ds41,
                sm89,
                gemm,
                d_xn,
                reb(blk.ffn_up_w),
                d_up,
                n_patches,
                d_x_bf16,
                x_bf16_bytes,
            )?;
            ds41.launch_clamped_swiglu_f32(
                s,
                Ds41ClampedSwigluParams {
                    gate: d_gate,
                    up: d_up,
                    out: d_inter,
                    n: (n_patches * f) as u32,
                    limit: 0.0,
                },
            )?;
            launch_vision_linear_f32(
                s,
                ds41,
                sm89,
                gemm,
                d_inter,
                reb(blk.ffn_down_w),
                d_xn,
                n_patches,
                d_x_bf16,
                x_bf16_bytes,
            )?;
            ds41.launch_add_inplace_f32(
                s,
                Ds41AddInplaceParams {
                    dst: d_x,
                    delta: d_xn,
                    n: (n_patches * w) as u32,
                },
            )?;
        }

        ds41.launch_vision_layernorm_f32(
            s,
            Ds41VisionLayerNormParams {
                x: d_x,
                weight: Some(base + self.post_ln_w_off as u64),
                bias: self.post_ln_b_off.map(|o| base + o as u64),
                out: d_xn,
                rows: n_patches as u32,
                hidden_size: w as u32,
                eps: self.cfg.norm_eps,
                subtract_mean: self.post_ln_b_off.is_some(),
            },
        )?;
        ds41.launch_vision_downsample_concat_f32(
            s,
            Ds41VisionDownsampleConcatParams {
                src: d_xn,
                dst: d_merged,
                h_patches: plan.h_patches as u32,
                w_patches: plan.w_patches as u32,
                channels: w as u32,
                scale_factor: self.cfg.scale_factor as u32,
            },
        )?;
        launch_vision_linear_f32(
            s,
            ds41,
            sm89,
            gemm,
            d_merged,
            reb(self.mm1_w),
            d_mid,
            n_merged,
            d_x_bf16,
            x_bf16_bytes,
        )?;
        ds41.launch_add_bias_rows_f32(
            s,
            Ds41AddBiasRowsParams {
                mat: d_mid,
                bias: base + self.mm1_b_off as u64,
                rows: n_merged as u32,
                cols: d_llm as u32,
            },
        )?;
        ds41.launch_gelu_erf_inplace_f32(
            s,
            Ds41GeluErfInplaceParams {
                x: d_mid,
                n: (n_merged * d_llm) as u32,
            },
        )?;
        launch_vision_linear_f32(
            s,
            ds41,
            sm89,
            gemm,
            d_mid,
            reb(self.mm2_w),
            d_aligned,
            n_merged,
            d_x_bf16,
            x_bf16_bytes,
        )?;
        ds41.launch_add_bias_rows_f32(
            s,
            Ds41AddBiasRowsParams {
                mat: d_aligned,
                bias: base + self.mm2_b_off as u64,
                rows: n_merged as u32,
                cols: d_llm as u32,
            },
        )?;

        let mut aligned_f32 = vec![0.0f32; n_merged * d_llm];
        rt.copy_dtoh_sync(&mut aligned_f32, d_aligned)?;

        Ok(assemble_ds41_vision_span(
            &aligned_f32,
            &self.img_start,
            &self.img_newline,
            &self.img_end,
            plan.n_llm_h,
            plan.n_llm_w,
            d_llm,
        ))
    }
}
