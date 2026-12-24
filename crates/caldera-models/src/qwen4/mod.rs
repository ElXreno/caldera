pub mod cpu_ref;
pub mod decode;
pub mod dflash2;
pub mod loader;
pub mod prefill;

use crate::common::adapters::compute_adapter_identity_hash;
use crate::common::align_up;
use crate::common::vision::{DecodedImage, ImagePlan, decode_image_bytes, plan_image};
use crate::{CapturedLayerOutput, Model, ModelConfig, ModelError};
use caldera_cpu::{bf16_to_f32, f32_to_bf16};
use caldera_cuda::{
    CudaRuntime, GemmExOp, HostMmapBuffer, KernelLibrary, NvrtcGemmBackend, hybrid_kv_cell_bytes,
};
use caldera_formats::{Abl4File, BasaltFile, GgufFile};
use caldera_hal::DType;
use caldera_io::{DIRECT_IO_ALIGN, DirectFile, DirectUringReader};
use std::io::Cursor;
use std::path::{Path, PathBuf};

pub use cpu_ref::{
    CpuQwen4Ref, Qwen4Config, Qwen4DFlash2Config, Qwen4ForwardOutput, Qwen4LayerKind,
    write_synthetic_qwen4_abl2, write_synthetic_qwen4_basalt,
};
pub use decode::{Qwen4DecodeEngine, Qwen4SpecStepResult};
pub use dflash2::Qwen4DFlash2Engine;
pub use loader::{
    QWEN4_INITIAL_KV_CAP, QWEN4_MAX_DECODE_TOKENS, QWEN4_MAX_ELASTIC_KV_CAP, QWEN4_MAX_SLOTS,
    QWEN4_MAX_VRAM_KV_CAP, QWEN4_PREFILL_CHUNK, Qwen4LoadOptions, Qwen4LoadedStorage,
    Qwen4PhaseProfile,
};
pub use prefill::{Qwen4ImageEmbedSpan, prefill_qwen4, prefill_qwen4_traced};

pub struct Qwen4Model<'a> {
    basalt_path: PathBuf,
    vision_loc: Option<(PathBuf, u64, usize)>,
    qwen4_cfg: Qwen4Config,
    model_cfg: ModelConfig,
    kl: KernelLibrary<'a>,
    gemm: NvrtcGemmBackend<'a>,
    storage: Qwen4LoadedStorage<'a>,
    dflash2: Qwen4DFlash2Engine<'a>,
    decode: Qwen4DecodeEngine<'a>,
}

impl<'a> Qwen4Model<'a> {
    pub fn open(
        rt: &'a CudaRuntime,
        basalt_path: impl AsRef<Path>,
        opts: Qwen4LoadOptions,
    ) -> Result<Self, ModelError> {
        let path = basalt_path.as_ref().to_path_buf();
        let bf = BasaltFile::open(&path)?;
        let mut qwen4_cfg = Qwen4Config::from_basalt(&bf)?;
        if opts.max_context_len > 0 {
            qwen4_cfg.context_length = opts.max_context_len.min(QWEN4_MAX_ELASTIC_KV_CAP);
        }
        let vision_loc = bf.meta.as_ref().and_then(|m| {
            m.qwen4_config().ok().and_then(|pm| {
                pm.vision_mmproj_section.and_then(|sec_name| {
                    bf.section(&sec_name).and_then(|sec| {
                        bf.part_paths
                            .get(sec.part as usize)
                            .cloned()
                            .map(|pp| (pp, sec.offset, sec.bytes as usize))
                    })
                })
            })
        });
        let kl = KernelLibrary::load(rt, opts.nvrtc_cache_dir.as_deref())?;
        let gemm = NvrtcGemmBackend::new(rt, opts.nvrtc_cache_dir.as_deref())?;
        let storage = loader::load_qwen4_storage(rt, &bf, &qwen4_cfg, &opts)?;
        let dflash2 = Qwen4DFlash2Engine::new(&storage, &qwen4_cfg)?;
        let decode = Qwen4DecodeEngine::new();
        let model_id = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("qwen4")
            .to_string();
        let model_cfg = ModelConfig::from_qwen4(model_id, &qwen4_cfg, DType::Q8_0);
        Ok(Self {
            basalt_path: path,
            vision_loc,
            qwen4_cfg,
            model_cfg,
            kl,
            gemm,
            storage,
            dflash2,
            decode,
        })
    }

    pub fn basalt_path(&self) -> &Path {
        &self.basalt_path
    }

    pub fn qwen4_config(&self) -> &Qwen4Config {
        &self.qwen4_cfg
    }

    pub fn phase_profile(&self) -> &Qwen4PhaseProfile {
        &self.storage.profile
    }

    pub fn kernel_library(&self) -> &KernelLibrary<'a> {
        &self.kl
    }

    pub fn adapter_hash(&self) -> [u8; 32] {
        self.storage.adapter_hash
    }

    pub fn host_pinned_bytes(&self) -> usize {
        self.storage.profile.host_pinned_bytes
    }

    pub fn has_vision(&self) -> bool {
        self.vision_loc.is_some()
    }

    pub fn has_dflash2(&self) -> bool {
        self.qwen4_cfg.dflash2.is_some() && self.storage.dflash2.is_some()
    }

    pub fn slot_seq_len(&self, slot_idx: usize) -> usize {
        self.storage.slots[slot_idx].seq_len
    }

    pub fn reset_slot(&mut self, slot_idx: usize) -> Result<(), ModelError> {
        self.storage.reset_slot(slot_idx)
    }

    pub fn swap_abl4(
        &mut self,
        abl4: Option<&Abl4File>,
        scale: f32,
    ) -> Result<[u8; 32], ModelError> {
        self.storage.adapters.swap_abl4(
            self.storage.rt,
            self.qwen4_cfg.hidden_size,
            abl4,
            scale,
        )?;
        self.storage.adapter_hash = compute_adapter_identity_hash(abl4, scale, None, 1.0).0;
        for s in &mut self.storage.slots {
            s.graph_generation += 1;
        }
        self.decode.invalidate_graphs();
        Ok(self.storage.adapter_hash)
    }

    pub fn prefill(
        &mut self,
        slot_idx: usize,
        prompt_tokens: &[u32],
    ) -> Result<Vec<f32>, ModelError> {
        prefill_qwen4(
            &self.kl,
            Some(&self.gemm),
            &self.dflash2,
            &mut self.storage,
            &self.qwen4_cfg,
            slot_idx,
            prompt_tokens,
            &[],
        )
    }

    pub fn prefill_with_images(
        &mut self,
        slot_idx: usize,
        prompt_tokens: &[u32],
        images: &[Qwen4ImageEmbedSpan],
    ) -> Result<Vec<f32>, ModelError> {
        prefill_qwen4(
            &self.kl,
            Some(&self.gemm),
            &self.dflash2,
            &mut self.storage,
            &self.qwen4_cfg,
            slot_idx,
            prompt_tokens,
            images,
        )
    }

    pub fn prefill_traced(
        &mut self,
        slot_idx: usize,
        prompt_tokens: &[u32],
        images: &[Qwen4ImageEmbedSpan],
    ) -> Result<(Vec<f32>, Vec<CapturedLayerOutput>), ModelError> {
        let mut layers = Vec::with_capacity(self.qwen4_cfg.num_layers);
        let logits = prefill_qwen4_traced(
            &self.kl,
            Some(&self.gemm),
            &self.dflash2,
            &mut self.storage,
            &self.qwen4_cfg,
            slot_idx,
            prompt_tokens,
            images,
            Some(&mut layers),
        )?;
        Ok((logits, layers))
    }

    pub fn decode_one_greedy(&mut self, slot_idx: usize, token: u32) -> Result<u32, ModelError> {
        self.decode.decode_one_greedy(
            &self.kl,
            &self.dflash2,
            &mut self.storage,
            &self.qwen4_cfg,
            slot_idx,
            token,
        )
    }

    pub fn decode_one_logits(
        &mut self,
        slot_idx: usize,
        token: u32,
    ) -> Result<Vec<f32>, ModelError> {
        self.decode.decode_one_logits(
            &self.kl,
            &self.dflash2,
            &mut self.storage,
            &self.qwen4_cfg,
            slot_idx,
            token,
        )
    }

    pub fn speculative_step_greedy(
        &mut self,
        slot_idx: usize,
        anchor: u32,
        max_new_tokens: usize,
        stop_tokens: &[u32],
    ) -> Result<Qwen4SpecStepResult, ModelError> {
        self.decode.speculative_step_greedy(
            &self.kl,
            &mut self.dflash2,
            &mut self.storage,
            &self.qwen4_cfg,
            slot_idx,
            anchor,
            max_new_tokens,
            stop_tokens,
        )
    }

    pub fn speculative_step_with_sampler<F>(
        &mut self,
        slot_idx: usize,
        anchor: u32,
        max_new_tokens: usize,
        stop_tokens: &[u32],
        sample_row: F,
    ) -> Result<Qwen4SpecStepResult, ModelError>
    where
        F: FnMut(usize, &mut [f32], Option<u32>) -> (u32, bool),
    {
        self.decode.speculative_step_with_sampler(
            &self.kl,
            &mut self.dflash2,
            &mut self.storage,
            &self.qwen4_cfg,
            slot_idx,
            anchor,
            max_new_tokens,
            stop_tokens,
            sample_row,
        )
    }

    pub fn decode_pair_b2_greedy(
        &mut self,
        tok0: u32,
        tok1: u32,
    ) -> Result<(u32, u32), ModelError> {
        self.decode.decode_pair_b2_greedy(
            &self.kl,
            &self.dflash2,
            &mut self.storage,
            &self.qwen4_cfg,
            tok0,
            tok1,
        )
    }

    pub fn decode_pair_b2_logits(
        &mut self,
        tok0: u32,
        tok1: u32,
    ) -> Result<(Vec<f32>, Vec<f32>), ModelError> {
        self.decode.decode_pair_b2_logits(
            &self.kl,
            &self.dflash2,
            &mut self.storage,
            &self.qwen4_cfg,
            tok0,
            tok1,
        )
    }

    pub fn speculative_pair_b2_greedy(
        &mut self,
        tok0: u32,
        tok1: u32,
        max_new0: usize,
        max_new1: usize,
    ) -> Result<(Qwen4SpecStepResult, Qwen4SpecStepResult), ModelError> {
        self.decode.speculative_pair_b2_greedy(
            &self.kl,
            &mut self.dflash2,
            &mut self.storage,
            &self.qwen4_cfg,
            tok0,
            tok1,
            max_new0,
            max_new1,
        )
    }

    pub fn plan_vision_image(
        &self,
        image_bytes: &[u8],
    ) -> Result<(DecodedImage, ImagePlan), ModelError> {
        let img = decode_image_bytes(image_bytes)?;
        let plan = plan_image(img.width, img.height, 768, 16, 2)?;
        Ok((img, plan))
    }

    pub fn encode_vision_image(
        &self,
        image_bytes: &[u8],
    ) -> Result<(ImagePlan, Vec<f32>), ModelError> {
        let (part_path, sec_off, sec_len) = self.vision_loc.as_ref().ok_or_else(|| {
            ModelError::InvalidConfig("model has no vision mmproj section".into())
        })?;
        let (img, plan) = self.plan_vision_image(image_bytes)?;
        let mmproj_bytes = read_direct_span(part_path, *sec_off, *sec_len)?;
        let emb = encode_qwen3vl_mmproj_gpu(
            self.storage.rt,
            &self.gemm,
            &mmproj_bytes,
            &img,
            plan,
            self.qwen4_cfg.hidden_size,
        )?;
        Ok((plan, emb))
    }
}

impl Drop for Qwen4Model<'_> {
    fn drop(&mut self) {
        self.decode.invalidate_graphs();
        dflash2::drop_dflash2_engine(&mut self.dflash2, &self.storage);
    }
}

impl Model for Qwen4Model<'_> {
    fn config(&self) -> &ModelConfig {
        &self.model_cfg
    }

    fn estimated_cold_weights_bytes(&self) -> u64 {
        (self.storage.weights_vram_bytes + self.storage.experts_vram_bytes) as u64
    }

    fn estimated_kv_bytes_per_token(&self) -> usize {
        let cell = hybrid_kv_cell_bytes(
            caldera_cuda::HybridKvFormat::Int8,
            self.qwen4_cfg.qsa_kv_heads as u32,
            self.qwen4_cfg.qsa_head_dim as u32,
        );
        self.qwen4_cfg.num_qsa_layers() * (2 * cell + (self.qwen4_cfg.qsa_idx_dim * 4) / 4)
    }
}

fn read_direct_span(path: &Path, offset: u64, len: usize) -> Result<Vec<u8>, ModelError> {
    let df =
        DirectFile::open_readonly(path).map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
    let file_len = df
        .file_len()
        .map_err(|e| ModelError::InvalidConfig(e.to_string()))? as usize;
    let lead = (offset as usize) & (DIRECT_IO_ALIGN - 1);
    let aligned_off = offset - lead as u64;
    let read_len =
        align_up(lead + len, DIRECT_IO_ALIGN).min(file_len.saturating_sub(aligned_off as usize));
    let mut buf = HostMmapBuffer::alloc(read_len.max(DIRECT_IO_ALIGN), 0)?;
    let mut ring = DirectUringReader::new(16, 64 << 10)
        .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
    let mut done = 0usize;
    let step = 32 << 20;
    while done < read_len {
        let take = (read_len - done).min(step);
        let got = unsafe {
            ring.read_fd_direct_into_raw(
                &df,
                aligned_off + done as u64,
                buf.as_mut_ptr().add(done),
                buf.len() - done,
                take,
            )
        }
        .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
        if got != take {
            return Err(ModelError::InvalidConfig(
                "short direct read on vision mmproj".into(),
            ));
        }
        done += take;
    }
    let slice = unsafe { std::slice::from_raw_parts(buf.as_ptr().add(lead), len) };
    Ok(slice.to_vec())
}

fn preprocess_qwen3vl_merge_patches(src: &DecodedImage, plan: ImagePlan) -> Vec<f32> {
    let dst_w = plan.width_px();
    let dst_h = plan.height_px();
    let sw = src.width.max(1);
    let sh = src.height.max(1);
    let mut resized = vec![0.0f32; dst_h * dst_w * 3];
    for y in 0..dst_h {
        let fy =
            (((y as f64) + 0.5) * (sh as f64) / (dst_h as f64) - 0.5).clamp(0.0, (sh - 1) as f64);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let dy = (fy - y0 as f64) as f32;
        for x in 0..dst_w {
            let fx = (((x as f64) + 0.5) * (sw as f64) / (dst_w as f64) - 0.5)
                .clamp(0.0, (sw - 1) as f64);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let dx = (fx - x0 as f64) as f32;
            for c in 0..3 {
                let p00 = src.rgb[(y0 * sw + x0) * 3 + c] as f32;
                let p01 = src.rgb[(y0 * sw + x1) * 3 + c] as f32;
                let p10 = src.rgb[(y1 * sw + x0) * 3 + c] as f32;
                let p11 = src.rgb[(y1 * sw + x1) * 3 + c] as f32;
                let v =
                    (1.0 - dy) * ((1.0 - dx) * p00 + dx * p01) + dy * ((1.0 - dx) * p10 + dx * p11);
                resized[(y * dst_w + x) * 3 + c] = (v - 127.5) / 127.5;
            }
        }
    }

    let gx = plan.grid_x();
    let gy = plan.grid_y();
    let n_patches = gx * gy;
    let mut patches = vec![0.0f32; n_patches * 768];
    let half_gx = gx / 2;
    for t in 0..n_patches {
        let g = t / 4;
        let r = t % 4;
        let py = (g / half_gx) * 2 + r / 2;
        let px = (g % half_gx) * 2 + r % 2;
        let dst = &mut patches[t * 768..(t + 1) * 768];
        for c in 0..3 {
            for ky in 0..16 {
                for kx in 0..16 {
                    let y = py * 16 + ky;
                    let x = px * 16 + kx;
                    dst[c * 256 + ky * 16 + kx] = resized[(y * dst_w + x) * 3 + c];
                }
            }
        }
    }
    patches
}

fn gelu_exact_f32(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * x * (1.0 + 0.044_715 * x * x)).tanh())
}

fn layer_norm_f32(x: &[f32], w: &[f32], b: &[f32], rows: usize, cols: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let xr = &x[r * cols..(r + 1) * cols];
        let yr = &mut out[r * cols..(r + 1) * cols];
        let mut sum = 0.0f64;
        for &v in xr {
            sum += v as f64;
        }
        let mean = (sum / cols as f64) as f32;
        let mut sq = 0.0f64;
        for &v in xr {
            let d = v - mean;
            sq += (d as f64) * (d as f64);
        }
        let inv = 1.0f32 / ((sq / cols as f64) as f32 + eps).sqrt();
        for c in 0..cols {
            yr[c] = (xr[c] - mean) * inv * w[c] + b[c];
        }
    }
    out
}

fn encode_qwen3vl_mmproj_gpu(
    rt: &CudaRuntime,
    gemm: &NvrtcGemmBackend<'_>,
    mmproj_bytes: &[u8],
    img: &DecodedImage,
    plan: ImagePlan,
    target_hidden: usize,
) -> Result<Vec<f32>, ModelError> {
    rt.bind_current_thread()?;
    let mut cur = Cursor::new(mmproj_bytes);
    let gf = GgufFile::read_from(&mut cur)?;

    let read_f32 = |name: &str, expected: usize| -> Result<Vec<f32>, ModelError> {
        let td = gf
            .tensors
            .get(name)
            .ok_or_else(|| ModelError::MissingTensor(format!("mmproj:{name}")))?;
        let raw = &mmproj_bytes[td.file_offset as usize..(td.file_offset + td.byte_len) as usize];
        let mut out = Vec::with_capacity(expected);
        match td.dtype {
            DType::F32 => {
                for ch in raw.as_chunks::<4>().0 {
                    out.push(f32::from_le_bytes(*ch));
                }
            }
            DType::Bf16 => {
                for ch in raw.as_chunks::<2>().0 {
                    out.push(bf16_to_f32(u16::from_le_bytes(*ch)));
                }
            }
            other => {
                return Err(ModelError::InvalidConfig(format!(
                    "mmproj tensor {name} unexpected dtype {other:?}"
                )));
            }
        }
        if out.len() != expected {
            return Err(ModelError::ShapeMismatch(format!(
                "mmproj:{name} len {} != {expected}",
                out.len()
            )));
        }
        Ok(out)
    };

    let read_bf16_bytes = |name: &str, expected_elems: usize| -> Result<&[u8], ModelError> {
        let td = gf
            .tensors
            .get(name)
            .ok_or_else(|| ModelError::MissingTensor(format!("mmproj:{name}")))?;
        if td.dtype != DType::Bf16 || td.byte_len as usize != expected_elems * 2 {
            return Err(ModelError::ShapeMismatch(format!(
                "mmproj:{name} expected {expected_elems} BF16 elems, got {:?} {}B",
                td.dtype, td.byte_len
            )));
        }
        Ok(&mmproj_bytes[td.file_offset as usize..(td.file_offset + td.byte_len) as usize])
    };

    let e_dim = 1152usize;
    let heads = 16usize;
    let hd = 72usize;
    let f_dim = 4304usize;
    let eps = 1e-6f32;
    let mut num_layers = 0usize;
    while gf
        .tensors
        .contains_key(&format!("v.blk.{num_layers}.ln1.weight"))
    {
        num_layers += 1;
    }
    if num_layers == 0 {
        return Err(ModelError::InvalidConfig(
            "mmproj has 0 vision blocks".into(),
        ));
    }

    let patches = preprocess_qwen3vl_merge_patches(img, plan);
    let gx = plan.grid_x();
    let gy = plan.grid_y();
    let n = gx * gy;

    let w0 = read_f32("v.patch_embd.weight", e_dim * 768)?;
    let w1 = read_f32("v.patch_embd.weight.1", e_dim * 768)?;
    let bpatch = read_f32("v.patch_embd.bias", e_dim)?;
    let pos_tbl = read_f32("v.position_embd.weight", e_dim * 2304)?;

    let mut x = vec![0.0f32; n * e_dim];
    let half_gx = gx / 2;
    let bilinear_axis = |axis_out: usize, axis_in: usize, i: usize| -> (usize, usize, f32) {
        let sf = if axis_out > 1 && axis_in > 1 {
            (axis_out - 1) as f32 / (axis_in - 1) as f32
        } else {
            axis_out as f32 / axis_in as f32
        };
        let v = (i as f32) / sf;
        let a = (v.floor() as isize).clamp(0, (axis_in - 1) as isize) as usize;
        let b = (a + 1).min(axis_in - 1);
        let d = (v - a as f32).clamp(0.0, 1.0);
        (a, b, d)
    };
    for t in 0..n {
        let prow = &patches[t * 768..(t + 1) * 768];
        let g = t / 4;
        let r = t % 4;
        let py = (g / half_gx) * 2 + r / 2;
        let px = (g % half_gx) * 2 + r % 2;
        let (x0, x1, dx) = bilinear_axis(gx, 48, px);
        let (y0, y1, dy) = bilinear_axis(gy, 48, py);
        for c in 0..e_dim {
            let mut sum = bpatch[c];
            let w0r = &w0[c * 768..(c + 1) * 768];
            let w1r = &w1[c * 768..(c + 1) * 768];
            for k in 0..768 {
                sum += prow[k] * (w0r[k] + w1r[k]);
            }
            let pa = pos_tbl[(y0 * 48 + x0) * e_dim + c];
            let pb = pos_tbl[(y0 * 48 + x1) * e_dim + c];
            let pc = pos_tbl[(y1 * 48 + x0) * e_dim + c];
            let pd = pos_tbl[(y1 * 48 + x1) * e_dim + c];
            let pe = pa * (1.0 - dx) * (1.0 - dy)
                + pb * dx * (1.0 - dy)
                + pc * (1.0 - dx) * dy
                + pd * dx * dy;
            x[t * e_dim + c] = sum + pe;
        }
    }

    let mut rc = vec![0.0f32; n * 36];
    let mut rs = vec![0.0f32; n * 36];
    let ts = 10000.0f32.powf(-2.0 / 36.0);
    for t in 0..n {
        let g = t / 4;
        let r = t % 4;
        let py = (g / half_gx) * 2 + r / 2;
        let px = (g % half_gx) * 2 + r % 2;
        let mut th = py as f32;
        for j in 0..36 {
            if j == 18 {
                th = px as f32;
            }
            rc[t * 36 + j] = th.cos();
            rs[t * 36 + j] = th.sin();
            th *= ts;
        }
    }

    let max_a_bytes = align_up(n.max(1) * (4 * e_dim) * 2, 256);
    let max_w_bytes = align_up((4 * e_dim) * (4 * e_dim) * 2, 256);
    let max_y_bytes = align_up(n.max(1) * f_dim.max(4 * e_dim) * 4, 256);
    let tmp_arena_bytes = max_a_bytes + max_w_bytes + max_y_bytes;
    let tmp_arena = rt.alloc_bytes(tmp_arena_bytes)?;
    let a_dev = tmp_arena;
    let w_dev = a_dev + max_a_bytes as u64;
    let y_dev = w_dev + max_w_bytes as u64;

    let run_bf16_mm = |a_f32: &[f32],
                       w_bf16_raw: &[u8],
                       m_rows: usize,
                       n_cols: usize,
                       k_cols: usize|
     -> Result<Vec<f32>, ModelError> {
        let mut a_bf16 = Vec::with_capacity(m_rows * k_cols * 2);
        for &v in a_f32 {
            a_bf16.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
        rt.copy_htod_async(a_dev, &a_bf16, rt.compute_stream)?;
        rt.copy_htod_async(w_dev, w_bf16_raw, rt.compute_stream)?;
        gemm.matmul_ex(
            rt.compute_stream,
            GemmExOp {
                m: m_rows,
                n: n_cols,
                k: k_cols,
                a: a_dev,
                b: w_dev,
                c: y_dev,
                d: y_dev,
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
        let mut y_raw = vec![0u8; m_rows * n_cols * 4];
        rt.copy_dtoh_async(&mut y_raw, y_dev, rt.compute_stream)?;
        rt.blocking_sync_compute()?;
        let mut out = vec![0.0f32; m_rows * n_cols];
        for (i, ch) in y_raw.as_chunks::<4>().0.iter().enumerate() {
            out[i] = f32::from_le_bytes(*ch);
        }
        Ok(out)
    };

    let res = (|| -> Result<Vec<f32>, ModelError> {
        let kq_scale = 1.0f32 / (hd as f32).sqrt();
        for l in 0..num_layers {
            let pfx = format!("v.blk.{l}.");
            let ln1w = read_f32(&format!("{pfx}ln1.weight"), e_dim)?;
            let ln1b = read_f32(&format!("{pfx}ln1.bias"), e_dim)?;
            let h = layer_norm_f32(&x, &ln1w, &ln1b, n, e_dim, eps);

            let wqkv = read_bf16_bytes(&format!("{pfx}attn_qkv.weight"), 3 * e_dim * e_dim)?;
            let bqkv = read_f32(&format!("{pfx}attn_qkv.bias"), 3 * e_dim)?;
            let mut qkv = run_bf16_mm(&h, wqkv, n, 3 * e_dim, e_dim)?;

            for t in 0..n {
                let row = &mut qkv[t * 3 * e_dim..(t + 1) * 3 * e_dim];
                for i in 0..3 * e_dim {
                    row[i] += bqkv[i];
                }
                for part in 0..2 {
                    for head in 0..heads {
                        let base = part * e_dim + head * hd;
                        for j in 0..36 {
                            let c = rc[t * 36 + j];
                            let s = rs[t * 36 + j];
                            let a = row[base + j];
                            let b = row[base + j + 36];
                            row[base + j] = a * c - b * s;
                            row[base + j + 36] = a * s + b * c;
                        }
                    }
                }
            }

            let mut att = vec![0.0f32; n * e_dim];
            let mut scores = vec![0.0f32; n];
            for head in 0..heads {
                let q_off = head * hd;
                let k_off = e_dim + head * hd;
                let v_off = 2 * e_dim + head * hd;
                for qi in 0..n {
                    let qr = &qkv[qi * 3 * e_dim + q_off..qi * 3 * e_dim + q_off + hd];
                    let mut mx = f32::NEG_INFINITY;
                    for ki in 0..n {
                        let kr = &qkv[ki * 3 * e_dim + k_off..ki * 3 * e_dim + k_off + hd];
                        let mut dot = 0.0f32;
                        for d in 0..hd {
                            dot += qr[d] * kr[d];
                        }
                        let sc = dot * kq_scale;
                        scores[ki] = sc;
                        if sc > mx {
                            mx = sc;
                        }
                    }
                    let mut sum = 0.0f32;
                    for sc in &mut scores {
                        *sc = (*sc - mx).exp();
                        sum += *sc;
                    }
                    let inv = 1.0f32 / sum;
                    let dst = &mut att[qi * e_dim + q_off..qi * e_dim + q_off + hd];
                    for (ki, &p_unnorm) in scores.iter().enumerate() {
                        let p = p_unnorm * inv;
                        let vr = &qkv[ki * 3 * e_dim + v_off..ki * 3 * e_dim + v_off + hd];
                        for d in 0..hd {
                            dst[d] += p * vr[d];
                        }
                    }
                }
            }

            let wo = read_bf16_bytes(&format!("{pfx}attn_out.weight"), e_dim * e_dim)?;
            let bo = read_f32(&format!("{pfx}attn_out.bias"), e_dim)?;
            let o_proj = run_bf16_mm(&att, wo, n, e_dim, e_dim)?;
            for t in 0..n {
                for c in 0..e_dim {
                    x[t * e_dim + c] += o_proj[t * e_dim + c] + bo[c];
                }
            }

            let ln2w = read_f32(&format!("{pfx}ln2.weight"), e_dim)?;
            let ln2b = read_f32(&format!("{pfx}ln2.bias"), e_dim)?;
            let h2 = layer_norm_f32(&x, &ln2w, &ln2b, n, e_dim, eps);

            let wup = read_bf16_bytes(&format!("{pfx}ffn_up.weight"), f_dim * e_dim)?;
            let bup = read_f32(&format!("{pfx}ffn_up.bias"), f_dim)?;
            let mut ffn = run_bf16_mm(&h2, wup, n, f_dim, e_dim)?;
            for t in 0..n {
                let row = &mut ffn[t * f_dim..(t + 1) * f_dim];
                for c in 0..f_dim {
                    row[c] = gelu_exact_f32(row[c] + bup[c]);
                }
            }

            let wdn = read_bf16_bytes(&format!("{pfx}ffn_down.weight"), e_dim * f_dim)?;
            let bdn = read_f32(&format!("{pfx}ffn_down.bias"), e_dim)?;
            let d_proj = run_bf16_mm(&ffn, wdn, n, e_dim, f_dim)?;
            for t in 0..n {
                for c in 0..e_dim {
                    x[t * e_dim + c] += d_proj[t * e_dim + c] + bdn[c];
                }
            }
        }

        let postw = read_f32("v.post_ln.weight", e_dim)?;
        let postb = read_f32("v.post_ln.bias", e_dim)?;
        let post = layer_norm_f32(&x, &postw, &postb, n, e_dim, eps);

        let merged_rows = n / 4;
        let wm0 = read_bf16_bytes("mm.0.weight", (4 * e_dim) * (4 * e_dim))?;
        let bm0 = read_f32("mm.0.bias", 4 * e_dim)?;
        let mut mid = run_bf16_mm(&post, wm0, merged_rows, 4 * e_dim, 4 * e_dim)?;
        for r in 0..merged_rows {
            let row = &mut mid[r * 4 * e_dim..(r + 1) * 4 * e_dim];
            for c in 0..4 * e_dim {
                row[c] = gelu_exact_f32(row[c] + bm0[c]);
            }
        }

        let wm2 = read_bf16_bytes("mm.2.weight", target_hidden * (4 * e_dim))?;
        let bm2 = read_f32("mm.2.bias", target_hidden)?;
        let mut out = run_bf16_mm(&mid, wm2, merged_rows, target_hidden, 4 * e_dim)?;
        for r in 0..merged_rows {
            let row = &mut out[r * target_hidden..(r + 1) * target_hidden];
            for c in 0..target_hidden {
                row[c] += bm2[c];
            }
        }
        Ok(out)
    })();

    let _ = rt.blocking_sync_compute();
    let _ = rt.free_bytes(tmp_arena);
    res
}
