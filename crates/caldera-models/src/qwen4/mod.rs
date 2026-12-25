pub mod cpu_ref;
pub mod decode;
pub mod dflash2;
pub mod loader;
pub mod prefill;
pub mod vision;

use crate::common::adapters::compute_adapter_identity_hash;
use crate::common::vision::{
    CachedVisionEmbedding, DecodedImage, ImagePlan, VisionMediaCache, decode_image_bytes,
    plan_image,
};
use crate::{CapturedLayerOutput, Model, ModelConfig, ModelError};
use caldera_cuda::{CudaRuntime, KernelLibrary, NvrtcGemmBackend, hybrid_kv_cell_bytes};
use caldera_formats::{Abl4File, BasaltFile};
use caldera_hal::DType;
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use vision::{
    Qwen4VisionEncoder, encode_qwen4_image_cached_arc_with_hash, read_mmproj_plan_params_from_span,
};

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

enum MaybeOwned<'a, T: 'a> {
    Owned(T),
    Borrowed(&'a T),
}

impl<'a, T: 'a> Deref for MaybeOwned<'a, T> {
    type Target = T;
    fn deref(&self) -> &Self::Target {
        match self {
            Self::Owned(v) => v,
            Self::Borrowed(r) => r,
        }
    }
}

pub struct Qwen4Model<'a> {
    basalt_path: PathBuf,
    nvrtc_cache_dir: Option<PathBuf>,
    vision_loc: Option<(PathBuf, u64, usize)>,
    vision_plan_params: Option<(usize, usize, usize)>,
    vision_encoder: Option<Qwen4VisionEncoder<'a>>,
    vision_cache: VisionMediaCache,
    qwen4_cfg: Qwen4Config,
    model_cfg: ModelConfig,
    kl: MaybeOwned<'a, KernelLibrary<'a>>,
    gemm: MaybeOwned<'a, NvrtcGemmBackend<'a>>,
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
        let kl = KernelLibrary::load(rt, opts.nvrtc_cache_dir.as_deref())?;
        let gemm = NvrtcGemmBackend::new(rt, opts.nvrtc_cache_dir.as_deref())?;
        Self::open_inner(
            rt,
            MaybeOwned::Owned(kl),
            MaybeOwned::Owned(gemm),
            basalt_path,
            opts,
        )
    }

    pub fn open_with_shared(
        rt: &'a CudaRuntime,
        kl: &'a KernelLibrary<'a>,
        gemm: &'a NvrtcGemmBackend<'a>,
        basalt_path: impl AsRef<Path>,
        opts: Qwen4LoadOptions,
    ) -> Result<Self, ModelError> {
        Self::open_inner(
            rt,
            MaybeOwned::Borrowed(kl),
            MaybeOwned::Borrowed(gemm),
            basalt_path,
            opts,
        )
    }

    fn open_inner(
        rt: &'a CudaRuntime,
        kl: MaybeOwned<'a, KernelLibrary<'a>>,
        gemm: MaybeOwned<'a, NvrtcGemmBackend<'a>>,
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
        let vision_plan_params = match vision_loc.as_ref() {
            Some((pp, sec_off, sec_len)) => {
                Some(read_mmproj_plan_params_from_span(pp, *sec_off, *sec_len)?)
            }
            None => None,
        };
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
            nvrtc_cache_dir: opts.nvrtc_cache_dir.clone(),
            vision_loc,
            vision_plan_params,
            vision_encoder: None,
            vision_cache: VisionMediaCache::default(),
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

    pub fn gemm_backend(&self) -> &NvrtcGemmBackend<'a> {
        &self.gemm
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
        loader::validate_qwen4_abl4(&self.qwen4_cfg, abl4)?;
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

    pub fn decode_one_greedy_with_pmax(
        &mut self,
        slot_idx: usize,
        token: u32,
    ) -> Result<(u32, f32), ModelError> {
        self.decode.decode_one_greedy_with_pmax(
            &self.kl,
            &self.dflash2,
            &mut self.storage,
            &self.qwen4_cfg,
            slot_idx,
            token,
        )
    }

    pub fn decode_one_logits_into(
        &mut self,
        slot_idx: usize,
        token: u32,
        out: &mut [f32],
    ) -> Result<(), ModelError> {
        self.decode.decode_one_logits_into(
            &self.kl,
            &self.dflash2,
            &mut self.storage,
            &self.qwen4_cfg,
            slot_idx,
            token,
            out,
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
        F: FnMut(usize, &mut [f32], Option<u32>) -> (u32, f32, bool),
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

    #[allow(clippy::type_complexity)]
    pub fn decode_pair_b2_greedy_with_pmax(
        &mut self,
        tok0: u32,
        tok1: u32,
    ) -> Result<((u32, f32), (u32, f32)), ModelError> {
        self.decode.decode_pair_b2_greedy_with_pmax(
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

    pub fn speculative_pair_b2_greedy_with_stops(
        &mut self,
        tok0: u32,
        tok1: u32,
        max_new0: usize,
        max_new1: usize,
        stop_tokens0: &[u32],
        stop_tokens1: &[u32],
    ) -> Result<(Qwen4SpecStepResult, Qwen4SpecStepResult), ModelError> {
        self.decode.speculative_pair_b2_greedy_with_stops(
            &self.kl,
            &mut self.dflash2,
            &mut self.storage,
            &self.qwen4_cfg,
            tok0,
            tok1,
            max_new0,
            max_new1,
            stop_tokens0,
            stop_tokens1,
        )
    }

    pub fn plan_vision_image(
        &self,
        image_bytes: &[u8],
    ) -> Result<(DecodedImage, ImagePlan), ModelError> {
        let (image_size, patch_size, merge_size) = if let Some(ref enc) = self.vision_encoder {
            let c = enc.config();
            (c.image_size, c.patch_size, c.merge_size)
        } else if let Some(params) = self.vision_plan_params {
            params
        } else {
            return Err(ModelError::InvalidConfig(
                "model has no vision mmproj section".into(),
            ));
        };
        let img = decode_image_bytes(image_bytes)?;
        let plan = plan_image(img.width, img.height, image_size, patch_size, merge_size)?;
        Ok((img, plan))
    }

    pub fn encode_vision_image_cached(
        &mut self,
        image_bytes: &[u8],
    ) -> Result<Arc<CachedVisionEmbedding>, ModelError> {
        let hash = VisionMediaCache::hash_bytes(image_bytes);
        if let Some(hit) = self.vision_cache.get(&hash) {
            return Ok(hit);
        }
        if self.vision_encoder.is_none() {
            let (part_path, sec_off, sec_len) = self.vision_loc.as_ref().ok_or_else(|| {
                ModelError::InvalidConfig("model has no vision mmproj section".into())
            })?;
            let enc = Qwen4VisionEncoder::load_from_span(
                self.storage.rt,
                part_path,
                *sec_off,
                *sec_len,
                self.qwen4_cfg.hidden_size,
                self.nvrtc_cache_dir.as_deref(),
            )?;
            let c = enc.config();
            self.vision_plan_params = Some((c.image_size, c.patch_size, c.merge_size));
            self.vision_encoder = Some(enc);
        }
        let enc = self.vision_encoder.as_mut().unwrap();
        let borrowed = (
            self.storage.scratch.attn_work,
            self.storage.scratch.attn_work_bytes,
        );
        encode_qwen4_image_cached_arc_with_hash(
            enc,
            &mut self.vision_cache,
            &self.gemm,
            image_bytes,
            hash,
            Some(borrowed),
        )
    }

    pub fn encode_vision_image(
        &mut self,
        image_bytes: &[u8],
    ) -> Result<(ImagePlan, Vec<f32>), ModelError> {
        let entry = self.encode_vision_image_cached(image_bytes)?;
        Ok((entry.plan, entry.rows_f32.clone()))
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
