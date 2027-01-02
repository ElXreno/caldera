pub mod cpu_ref;
pub mod decode;
pub mod dflash2;
pub mod loader;
pub mod prefill;
pub mod vision;

use crate::backend::{
    DraftProposal, EncodedMedia, EncodedMediaSpan, ForwardStepOutput, GpuTimestampProfile,
    MediaInput, ModelBackend, ModelExpertLayerMap, ModelGpuPhaseBreakdown, ModelProfileDetail,
    ModelRooflineStats, ModelTopology, ModelVHeadStats, ParkedRunningStateBlob, PlannedMedia,
    PosEncodingKind, PrefixParkable, SideTableSchema, SpeculativeBackend, StepBatchItem,
    VerifyOutcome, VisionBackend, VramShrinkable, WarmRamStandby, compute_argmax_and_pmax,
};
use crate::common::TENSOR_ALIGN;
use crate::common::adapters::compute_adapter_identity_hash;
use crate::common::arena_host::decide_host_load_tightness;
use crate::common::dflash2::tree_primary_chain;
use crate::common::vision::{
    CachedVisionEmbedding, DecodedImage, ImagePlan, Qwen3VlVisionEncoder, VisionEmbeddingCache,
    VisionMediaCache, decode_image_bytes, encode_qwen3vl_image_cached_arc_with_broker,
    encode_qwen3vl_image_cached_arc_with_hash, plan_image, read_mmproj_plan_params_from_span,
};
use crate::{CapturedLayerOutput, Model, ModelConfig, ModelError};
use caldera_cuda::{
    CudaRuntime, CudaRuntimeRef, KernelLibrary, NvrtcGemmBackend, hybrid_kv_cell_bytes,
};
use caldera_formats::{Abl4File, BasaltFile, ExpertLayoutTable, WeightFormat};
use caldera_hal::{DType, log_info};
use caldera_kv::{KvSlotKind, KvSlotSchema, RunningStateRegion, RunningStateSchema};
use std::path::{Path, PathBuf};
use std::sync::Arc;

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

pub const QWEN4_PARK_PAGE_TOKENS: usize = 64;
const QWEN4_RUNNING_STATE_MAGIC: [u8; 4] = *b"Q4RS";
const QWEN4_RUNNING_STATE_VERSION: u32 = 1;
const QWEN4_RUNNING_STATE_HDR_BYTES: usize = 100;

fn build_qwen4_topology(
    model_id: &str,
    cfg: &Qwen4Config,
    basalt: &BasaltFile,
    has_ple_table: bool,
) -> ModelTopology {
    let qsa_layers: Vec<usize> = (0..cfg.num_layers)
        .filter(|&l| cfg.is_qsa_layer(l))
        .collect();
    let mut kv_slots = Vec::new();
    if !qsa_layers.is_empty() {
        kv_slots.push(KvSlotSchema {
            name: "qsa_kv".to_string(),
            layer_indices: qsa_layers.clone(),
            kind: KvSlotKind::SeparateKv {
                k_dtype: DType::Q8_0,
                v_dtype: DType::Q8_0,
                kv_heads: cfg.qsa_kv_heads.max(1),
                head_dim: cfg.qsa_head_dim.max(1),
                k_bits: 8,
                v_bits: 8,
            },
            page_tokens: QWEN4_PARK_PAGE_TOKENS,
            sliding_window: None,
        });
        kv_slots.push(KvSlotSchema {
            name: "qsa_indexer".to_string(),
            layer_indices: qsa_layers,
            kind: KvSlotKind::SparseIndexer {
                index_dim: cfg.qsa_idx_dim.max(1),
                heads: 1,
                dtype: DType::F32,
            },
            page_tokens: (QWEN4_PARK_PAGE_TOKENS / cfg.qsa_block_size.max(1)).max(1),
            sliding_window: None,
        });
    }
    if let Some(ref df) = cfg.dflash2 {
        kv_slots.push(KvSlotSchema {
            name: "dflash2_kv".to_string(),
            layer_indices: (0..df.layers).collect(),
            kind: KvSlotKind::DrafterKv {
                depth: df.layers.max(1),
                kv_heads: df.kv_heads.max(1),
                head_dim: df.head_dim.max(1),
                dtype: DType::Bf16,
            },
            page_tokens: QWEN4_PARK_PAGE_TOKENS,
            sliding_window: Some(df.window),
        });
    }

    let mut regions = Vec::new();
    let n_gdn = cfg.num_gdn_layers();
    if n_gdn > 0 {
        regions.push(RunningStateRegion {
            name: "gdn_conv".to_string(),
            byte_len: n_gdn * cfg.gdn_conv_channels() * 3 * 4,
            align: TENSOR_ALIGN,
        });
        regions.push(RunningStateRegion {
            name: "gdn_state".to_string(),
            byte_len: n_gdn * cfg.gdn_v_heads * cfg.gdn_head_dim * cfg.gdn_head_dim * 4,
            align: TENSOR_ALIGN,
        });
    }
    if !cfg.ple_layers.is_empty() {
        regions.push(RunningStateRegion {
            name: "ple_state".to_string(),
            byte_len: 8 + cfg.ple_layers.len() * cfg.hc_dim() * 9 * 4,
            align: TENSOR_ALIGN,
        });
    }
    let n_qsa = cfg.num_qsa_layers();
    if n_qsa > 0 {
        regions.push(RunningStateRegion {
            name: "qsa_idx_tail".to_string(),
            byte_len: n_qsa * 3 * cfg.qsa_idx_dim * 4,
            align: TENSOR_ALIGN,
        });
    }

    let mut side_tables = Vec::new();
    if has_ple_table && let Some(ple_meta) = basalt.tensor("per_layer_token_embd.weight") {
        let entry_bytes = (cfg.ple_head_dim * 2).max(1);
        let num_entries = (ple_meta.bytes as usize) / entry_bytes;
        side_tables.push(SideTableSchema {
            name: "per_layer_token_embd".to_string(),
            entry_bytes,
            num_entries,
            o_direct_async: false,
        });
    }

    let expert_layout = basalt
        .read_section_bytes("experts.layout")
        .ok()
        .and_then(|raw| std::str::from_utf8(&raw).ok().map(str::to_string))
        .and_then(|txt| ExpertLayoutTable::from_basalt_experts_layout_text(&txt).ok())
        .or_else(|| {
            (cfg.num_experts > 0).then(|| ExpertLayoutTable::Uniform {
                num_layers: cfg.num_layers,
                num_experts: cfg.num_experts,
                format: WeightFormat::StqPair1,
                expert_bytes: cfg.expert_blob_bytes(),
            })
        });

    ModelTopology {
        model_id: model_id.to_string(),
        num_weight_layers: cfg.num_layers,
        num_exec_slots: cfg.num_layers,
        residual_streams: cfg.hc_count,
        max_batch_slots: QWEN4_MAX_SLOTS,
        max_context_len: cfg.context_length,
        vocab_size: cfg.vocab_size,
        pos_encoding: PosEncodingKind::MRoPE3D,
        kv_slots,
        running_state: RunningStateSchema { regions },
        side_tables,
        expert_layout,
    }
}

struct ParsedRunningStateHeader {
    token_count: usize,
    rope_delta: i32,
    host_prev_tokens: [i32; 2],
    mrope_filled_cells: usize,
    dflash2_min_pos: usize,
    recurrent_len: usize,
    mrope_raw_len: usize,
    dflash2_ring_len: usize,
}

fn parse_running_state_header(
    raw: &[u8],
    expected_schema: &[u8; 32],
    expected_token_count: usize,
) -> Result<ParsedRunningStateHeader, ModelError> {
    if raw.len() < QWEN4_RUNNING_STATE_HDR_BYTES {
        return Err(ModelError::InvalidConfig(format!(
            "qwen4 running state blob too small: {} < {}",
            raw.len(),
            QWEN4_RUNNING_STATE_HDR_BYTES
        )));
    }
    if raw[0..4] != QWEN4_RUNNING_STATE_MAGIC {
        return Err(ModelError::InvalidConfig(
            "invalid qwen4 running state magic".into(),
        ));
    }
    let version = u32::from_le_bytes(raw[4..8].try_into().unwrap());
    if version != QWEN4_RUNNING_STATE_VERSION {
        return Err(ModelError::InvalidConfig(format!(
            "unsupported qwen4 running state version {version}"
        )));
    }
    if &raw[8..40] != expected_schema {
        return Err(ModelError::InvalidConfig(
            "qwen4 running state schema hash mismatch".into(),
        ));
    }
    let token_count = u64::from_le_bytes(raw[40..48].try_into().unwrap()) as usize;
    if token_count != expected_token_count {
        return Err(ModelError::InvalidConfig(format!(
            "qwen4 running state token_count {token_count} != blob token_count {expected_token_count}"
        )));
    }
    let rope_delta = i32::from_le_bytes(raw[48..52].try_into().unwrap());
    let prev0 = i32::from_le_bytes(raw[52..56].try_into().unwrap());
    let prev1 = i32::from_le_bytes(raw[56..60].try_into().unwrap());
    let mrope_filled_cells = u64::from_le_bytes(raw[60..68].try_into().unwrap()) as usize;
    let dflash2_min_pos = u64::from_le_bytes(raw[68..76].try_into().unwrap()) as usize;
    let recurrent_len = u64::from_le_bytes(raw[76..84].try_into().unwrap()) as usize;
    let mrope_raw_len = u64::from_le_bytes(raw[84..92].try_into().unwrap()) as usize;
    let dflash2_ring_len = u64::from_le_bytes(raw[92..100].try_into().unwrap()) as usize;
    let expected_total = QWEN4_RUNNING_STATE_HDR_BYTES
        .checked_add(recurrent_len)
        .and_then(|v| v.checked_add(mrope_raw_len))
        .and_then(|v| v.checked_add(dflash2_ring_len))
        .ok_or_else(|| ModelError::InvalidConfig("qwen4 running state size overflow".into()))?;
    if raw.len() != expected_total {
        return Err(ModelError::InvalidConfig(format!(
            "qwen4 running state len {} != expected {expected_total}",
            raw.len()
        )));
    }
    Ok(ParsedRunningStateHeader {
        token_count,
        rope_delta,
        host_prev_tokens: [prev0, prev1],
        mrope_filled_cells,
        dflash2_min_pos,
        recurrent_len,
        mrope_raw_len,
        dflash2_ring_len,
    })
}

pub struct Qwen4Model {
    basalt_path: PathBuf,
    nvrtc_cache_dir: Option<PathBuf>,
    max_ram_bytes: Option<u64>,
    vision_loc: Option<(PathBuf, u64, usize)>,
    vision_plan_params: Option<(usize, usize, usize)>,
    vision_encoder: Option<Qwen3VlVisionEncoder>,
    vision_cache: VisionMediaCache,
    vision_embedding_cache: VisionEmbeddingCache,
    qwen4_cfg: Qwen4Config,
    model_cfg: ModelConfig,
    topology: ModelTopology,
    kl: Arc<KernelLibrary>,
    gemm: Arc<NvrtcGemmBackend>,
    storage: Qwen4LoadedStorage,
    dflash2: Qwen4DFlash2Engine,
    decode: Qwen4DecodeEngine,
    pending_draft_anchor: [Option<u32>; QWEN4_MAX_SLOTS],
    spec_rng_state: u64,
}

impl Qwen4Model {
    pub fn open(
        rt: impl CudaRuntimeRef,
        basalt_path: impl AsRef<Path>,
        opts: Qwen4LoadOptions,
    ) -> Result<Self, ModelError> {
        let rt = rt.into_runtime_arc();
        let kl = Arc::new(KernelLibrary::load(&rt, opts.nvrtc_cache_dir.as_deref())?);
        let gemm = Arc::new(NvrtcGemmBackend::new(&rt, opts.nvrtc_cache_dir.as_deref())?);
        Self::open_with_shared(rt, kl, gemm, basalt_path, opts)
    }

    pub fn open_with_shared(
        rt: impl CudaRuntimeRef,
        kl: Arc<KernelLibrary>,
        gemm: Arc<NvrtcGemmBackend>,
        basalt_path: impl AsRef<Path>,
        opts: Qwen4LoadOptions,
    ) -> Result<Self, ModelError> {
        let rt = rt.into_runtime_arc();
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
        let storage = loader::load_qwen4_storage(&rt, &bf, &qwen4_cfg, &opts)?;
        let dflash2 = Qwen4DFlash2Engine::new(&storage, &qwen4_cfg)?;
        let decode = Qwen4DecodeEngine::new();
        let model_id = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("qwen4")
            .to_string();
        let topology =
            build_qwen4_topology(&model_id, &qwen4_cfg, &bf, storage.ple_table_host.is_some());
        let model_cfg = ModelConfig::from_qwen4(model_id, &qwen4_cfg, DType::Q8_0);
        Ok(Self {
            basalt_path: path,
            nvrtc_cache_dir: opts.nvrtc_cache_dir.clone(),
            max_ram_bytes: opts.max_ram_bytes,
            vision_loc,
            vision_plan_params,
            vision_encoder: None,
            vision_cache: VisionMediaCache::default(),
            vision_embedding_cache: VisionEmbeddingCache::default(),
            qwen4_cfg,
            model_cfg,
            topology,
            kl,
            gemm,
            storage,
            dflash2,
            decode,
            pending_draft_anchor: [None; QWEN4_MAX_SLOTS],
            spec_rng_state: 0x5177_656e_3400_cafe,
        })
    }

    pub fn runtime(&self) -> &Arc<CudaRuntime> {
        &self.storage.rt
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

    pub fn reset_phase_profile(&mut self) {
        self.storage.profile.decode_ns = 0;
        self.storage.profile.dflash_draft_ns = 0;
        self.storage.profile.decode_k1_steps = 0;
        self.storage.profile.verify_steps = 0;
        self.storage.profile.draft_steps = 0;
        self.storage.profile.decode_gpu_bytes_total = 0;
        self.storage.profile.decode_routed_tokens = 0;
    }

    pub fn profile_detail(&self) -> ModelProfileDetail {
        let p = &self.storage.profile;
        let total_steps = p.decode_k1_steps.saturating_add(p.verify_steps);
        let step_gpu_total_us = if total_steps > 0 {
            p.decode_ns as f64 / (total_steps as f64 * 1000.0)
        } else {
            0.0
        };
        let draft_backbone_us = if p.draft_steps > 0 {
            p.dflash_draft_ns as f64 / (p.draft_steps as f64 * 1000.0)
        } else {
            0.0
        };
        let gpu_phases = ModelGpuPhaseBreakdown {
            decode_k1_steps: p.decode_k1_steps,
            verify_steps: p.verify_steps,
            draft_steps: p.draft_steps,
            lm_head_mode: "exact_int8".to_string(),
            draft_backbone_us,
            draft_head_mode: if self.has_dflash2() {
                "dflash2_path".to_string()
            } else {
                String::new()
            },
            step_gpu_total_us,
            step_gpu_active_us: step_gpu_total_us,
            ..Default::default()
        };

        let mut expert_map = Vec::with_capacity(self.qwen4_cfg.num_layers);
        if self.qwen4_cfg.num_experts > 0 {
            let decode_hits = p
                .decode_routed_tokens
                .saturating_mul(self.qwen4_cfg.top_k as u64);
            for l in 0..self.qwen4_cfg.num_layers {
                expert_map.push(ModelExpertLayerMap {
                    expert_layer: l,
                    block_idx: l,
                    role: "backbone".to_string(),
                    vram_slots: self.qwen4_cfg.num_experts,
                    total_experts: self.qwen4_cfg.num_experts,
                    ram_mapped_experts: 0,
                    all_resident: true,
                    decode_vram_hits: decode_hits,
                    decode_ram_hits: 0,
                    decode_disk_misses: 0,
                    decode_vram_hit_pct: 100.0,
                    total_vram_hits: decode_hits,
                    total_ram_hits: 0,
                    total_disk_misses: 0,
                    promotions: 0,
                    evictions: 0,
                    disk_fallback_ms: 0.0,
                });
            }
        }

        let total_gpu_bytes = p.decode_gpu_bytes_total;
        let avg_gpu_bytes_per_step = total_gpu_bytes.checked_div(total_steps).unwrap_or(0);
        let vram_roofline_gb_s = self.storage.rt.info.vram_roofline_gb_s();
        let achieved_vram_gb_s_wall = if p.decode_ns > 0 {
            (total_gpu_bytes as f64 / (p.decode_ns as f64 * 1e-9)) / 1e9
        } else {
            0.0
        };
        let achieved_vram_gb_s_gpu_active = achieved_vram_gb_s_wall;
        let vram_roofline_util_pct =
            if vram_roofline_gb_s > 0.0 && achieved_vram_gb_s_gpu_active > 0.0 {
                100.0 * achieved_vram_gb_s_gpu_active / vram_roofline_gb_s
            } else {
                0.0
            };
        let roofline = ModelRooflineStats {
            mem_clock_khz: self.storage.rt.info.mem_clock_khz,
            mem_bus_width_bits: self.storage.rt.info.mem_bus_width_bits,
            vram_roofline_gb_s,
            achieved_vram_gb_s_gpu_active,
            achieved_vram_gb_s_wall,
            vram_roofline_util_pct,
            achieved_cpu_bell_gb_s: 0.0,
            avg_gpu_bytes_per_step,
            total_gpu_bytes,
            decode_steps: total_steps,
            sum_step_gpu_active_ns: p.decode_ns,
        };

        ModelProfileDetail {
            profile_timestamps_enabled: false,
            gpu_phases,
            raw_timestamps: GpuTimestampProfile::default(),
            layers: Vec::new(),
            expert_map,
            roofline,
            vhead: ModelVHeadStats::default(),
            decode_wall_ns: p.decode_ns,
            bell_bytes: 0,
            bell_busy_ns: 0,
        }
    }

    pub fn kernel_library(&self) -> &Arc<KernelLibrary> {
        &self.kl
    }

    pub fn gemm_backend(&self) -> &Arc<NvrtcGemmBackend> {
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
        if slot_idx >= QWEN4_MAX_SLOTS {
            return Err(ModelError::InvalidConfig(format!(
                "slot_idx {slot_idx} out of bounds {QWEN4_MAX_SLOTS}"
            )));
        }
        self.pending_draft_anchor[slot_idx] = None;
        self.storage.reset_slot(slot_idx)
    }

    pub fn swap_abl4(
        &mut self,
        abl4: Option<&Abl4File>,
        scale: f32,
    ) -> Result<[u8; 32], ModelError> {
        loader::validate_qwen4_abl4(&self.qwen4_cfg, abl4)?;
        self.storage.adapters.swap_abl4(
            &self.storage.rt,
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

    fn should_use_on_demand_vision(&self, mmproj_bytes: usize) -> bool {
        let broker_max = self
            .storage
            .host_memory_broker
            .as_ref()
            .and_then(|hb| hb.max_ram_override());
        let eff_max_ram = match (self.max_ram_bytes, broker_max) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        let existing = self
            .storage
            .host_memory_broker
            .as_ref()
            .map_or(0u64, |hb| hb.snapshot().total_tracked_bytes() as u64)
            .max(self.host_ram_used_bytes() as u64);
        decide_host_load_tightness(eff_max_ram, existing, 0, 0, mmproj_bytes as u64)
            .vision_on_demand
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
            let (part_path, sec_off, sec_len) = self.vision_loc.clone().ok_or_else(|| {
                ModelError::InvalidConfig("model has no vision mmproj section".into())
            })?;
            let enc = if self.should_use_on_demand_vision(sec_len) {
                let e = Qwen3VlVisionEncoder::open_on_demand_from_span(
                    &self.storage.rt,
                    &part_path,
                    sec_off,
                    sec_len,
                    self.qwen4_cfg.hidden_size,
                    self.nvrtc_cache_dir.as_deref(),
                )?;
                log_info(
                    "ram",
                    &format!(
                        "using on-demand Qwen3-VL vision encoder saved_mib={}",
                        sec_len >> 20
                    ),
                );
                e
            } else {
                Qwen3VlVisionEncoder::load_from_span(
                    &self.storage.rt,
                    &part_path,
                    sec_off,
                    sec_len,
                    self.qwen4_cfg.hidden_size,
                    self.nvrtc_cache_dir.as_deref(),
                )?
            };
            let c = enc.config();
            self.vision_plan_params = Some((c.image_size, c.patch_size, c.merge_size));
            self.vision_encoder = Some(enc);
        }
        let enc = self.vision_encoder.as_mut().unwrap();
        let borrowed = (
            self.storage.scratch.attn_work,
            self.storage.scratch.attn_work_bytes,
        );
        if let Some(ref broker) = self.storage.vram_broker {
            let pre_free = broker.snapshot().free_physical_slabs;
            match encode_qwen3vl_image_cached_arc_with_broker(
                enc,
                &mut self.vision_cache,
                broker,
                &self.gemm,
                image_bytes,
                hash,
            ) {
                Ok(res) => {
                    let post_free = broker.snapshot().free_physical_slabs;
                    if post_free > pre_free {
                        let _ = broker.reclaim_free_slabs(post_free - pre_free);
                    }
                    Ok(res)
                }
                Err(ModelError::Cuda(caldera_cuda::CudaError::OutOfArena)) => {
                    encode_qwen3vl_image_cached_arc_with_hash(
                        enc,
                        &mut self.vision_cache,
                        &self.gemm,
                        image_bytes,
                        hash,
                        Some(borrowed),
                    )
                }
                Err(e) => Err(e),
            }
        } else {
            encode_qwen3vl_image_cached_arc_with_hash(
                enc,
                &mut self.vision_cache,
                &self.gemm,
                image_bytes,
                hash,
                Some(borrowed),
            )
        }
    }

    pub fn encode_vision_image(
        &mut self,
        image_bytes: &[u8],
    ) -> Result<(ImagePlan, Vec<f32>), ModelError> {
        let entry = self.encode_vision_image_cached(image_bytes)?;
        Ok((entry.plan, entry.rows_f32.clone()))
    }

    fn park_page_bytes(&self) -> usize {
        let n_qsa = self.qwen4_cfg.num_qsa_layers();
        if n_qsa == 0 {
            return 0;
        }
        let cell_bytes = hybrid_kv_cell_bytes(
            caldera_cuda::HybridKvFormat::Int8,
            self.qwen4_cfg.qsa_kv_heads as u32,
            self.qwen4_cfg.qsa_head_dim as u32,
        );
        let kv_page = QWEN4_PARK_PAGE_TOKENS * cell_bytes;
        let blk_size = self.qwen4_cfg.qsa_block_size.max(1);
        let idx_blocks = QWEN4_PARK_PAGE_TOKENS / blk_size;
        let idx_page = idx_blocks * self.qwen4_cfg.qsa_idx_dim * 4;
        n_qsa * (2 * kv_page + idx_page)
    }

    fn zero_qsa_idx_pooled_after(
        &mut self,
        seq_slot: usize,
        token_count: usize,
    ) -> Result<(), ModelError> {
        let blk_size = self.qwen4_cfg.qsa_block_size.max(1);
        let keep_blocks = token_count / blk_size;
        let keep_bytes = keep_blocks * self.qwen4_cfg.qsa_idx_dim * 4;
        for qkv in &self.storage.slots[seq_slot].qsa_kv {
            if qkv.idx_pooled_vram == 0 || qkv.idx_pooled_bytes <= keep_bytes {
                continue;
            }
            let tail = qkv.idx_pooled_bytes - keep_bytes;
            self.storage.rt.memset_async(
                qkv.idx_pooled_vram + keep_bytes as u64,
                0,
                tail,
                self.storage.rt.compute_stream,
            )?;
        }
        Ok(())
    }

    fn restore_running_state_only(
        &mut self,
        seq_slot: usize,
        state: &ParkedRunningStateBlob,
    ) -> Result<usize, ModelError> {
        let expected_schema = self.topology.v3_schema_hash();
        let hdr = parse_running_state_header(
            &state.running_state_bytes,
            &expected_schema,
            state.token_count,
        )?;
        let expected_rec = self.storage.slots[seq_slot].recurrent_bytes;
        let expected_df = self.storage.slots[seq_slot].dflash2_ring_buf.len();
        if hdr.recurrent_len != expected_rec {
            return Err(ModelError::ShapeMismatch(format!(
                "qwen4 running state recurrent_len {} != expected {expected_rec}",
                hdr.recurrent_len
            )));
        }
        if hdr.dflash2_ring_len != expected_df {
            return Err(ModelError::ShapeMismatch(format!(
                "qwen4 running state dflash2_ring_len {} != expected {expected_df}",
                hdr.dflash2_ring_len
            )));
        }
        let expected_mrope = if hdr.mrope_filled_cells > 0 {
            16 + hdr.mrope_filled_cells * 12
        } else {
            0
        };
        if hdr.mrope_raw_len != expected_mrope {
            return Err(ModelError::ShapeMismatch(format!(
                "qwen4 running state mrope_raw_len {} != expected {expected_mrope}",
                hdr.mrope_raw_len
            )));
        }

        self.storage.rt.bind_current_thread()?;
        let rec_start = QWEN4_RUNNING_STATE_HDR_BYTES;
        let rec_end = rec_start + hdr.recurrent_len;
        let mrope_end = rec_end + hdr.mrope_raw_len;
        let df_end = mrope_end + hdr.dflash2_ring_len;

        let rec_slice = &state.running_state_bytes[rec_start..rec_end];
        let mrope_slice = &state.running_state_bytes[rec_end..mrope_end];
        let df_slice = &state.running_state_bytes[mrope_end..df_end];

        if hdr.mrope_filled_cells > 0 {
            self.storage
                .ensure_slot_mrope_capacity(seq_slot, hdr.mrope_filled_cells)?;
            let mrope_dev = self.storage.slots[seq_slot].mrope_pos3_dev;
            self.storage.rt.copy_htod_slice_async(
                mrope_dev,
                mrope_slice,
                self.storage.rt.compute_stream,
            )?;
        } else if self.storage.slots[seq_slot].mrope_pos3_dev != 0 {
            let mrope_dev = self.storage.slots[seq_slot].mrope_pos3_dev;
            self.storage
                .rt
                .memset_async(mrope_dev, 0, 16, self.storage.rt.compute_stream)?;
        }

        let rec_dev = self.storage.slots[seq_slot].recurrent_blob;
        self.storage.rt.copy_htod_slice_async(
            rec_dev,
            rec_slice,
            self.storage.rt.compute_stream,
        )?;
        if !df_slice.is_empty() {
            let df_dev = self.storage.slots[seq_slot].dflash2_ring_blob;
            self.storage.rt.copy_htod_slice_async(
                df_dev,
                df_slice,
                self.storage.rt.compute_stream,
            )?;
        }

        self.zero_qsa_idx_pooled_after(seq_slot, hdr.token_count)?;
        self.storage.rt.blocking_sync_compute()?;

        let slot = &mut self.storage.slots[seq_slot];
        slot.seq_len = hdr.token_count;
        slot.rope_delta = hdr.rope_delta;
        slot.host_prev_tokens = hdr.host_prev_tokens;
        slot.mrope_filled_cells = hdr.mrope_filled_cells;
        slot.dflash2_min_pos = hdr.dflash2_min_pos;
        self.pending_draft_anchor[seq_slot] = None;
        Ok(hdr.token_count)
    }

    pub fn save_slot_checkpoint(&mut self, seq_slot: usize) -> Result<(), ModelError> {
        let blob = self.export_running_state(seq_slot)?;
        self.storage.slots[seq_slot].record_ckpt(blob);
        Ok(())
    }
}

impl Drop for Qwen4Model {
    fn drop(&mut self) {
        self.decode.invalidate_graphs();
        dflash2::drop_dflash2_engine(&mut self.dflash2, &self.storage);
    }
}

impl Model for Qwen4Model {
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

impl ModelBackend for Qwen4Model {
    fn topology(&self) -> &ModelTopology {
        &self.topology
    }

    fn seq_len(&self, seq_slot: usize) -> usize {
        self.storage
            .slots
            .get(seq_slot)
            .map_or(0, |slot| slot.seq_len)
    }

    fn reset_seq(&mut self, seq_slot: usize) -> Result<(), ModelError> {
        self.reset_slot(seq_slot)
    }

    fn rewind_seq(&mut self, seq_slot: usize, target_len: usize) -> Result<bool, ModelError> {
        if seq_slot >= QWEN4_MAX_SLOTS {
            return Err(ModelError::InvalidConfig(format!(
                "seq_slot {seq_slot} out of bounds {QWEN4_MAX_SLOTS}"
            )));
        }
        let cur_len = self.storage.slots[seq_slot].seq_len;
        if target_len > cur_len {
            return Ok(false);
        }
        if target_len == cur_len {
            return Ok(true);
        }
        if target_len == 0 {
            self.reset_slot(seq_slot)?;
            return Ok(true);
        }
        let Some(ckpt) = self.storage.slots[seq_slot].find_ckpt(target_len) else {
            return Ok(false);
        };
        self.storage
            .ensure_slot_kv_mapped(seq_slot, &self.qwen4_cfg)?;
        self.restore_running_state_only(seq_slot, &ckpt)?;
        self.storage.slots[seq_slot].truncate_ckpts_above(target_len);
        Ok(true)
    }

    fn clone_seq_prefix(
        &mut self,
        src_slot: usize,
        dst_slot: usize,
        prefix_len: usize,
    ) -> Result<bool, ModelError> {
        if src_slot >= QWEN4_MAX_SLOTS || dst_slot >= QWEN4_MAX_SLOTS {
            return Err(ModelError::InvalidConfig(format!(
                "clone_seq_prefix slot ({src_slot}, {dst_slot}) out of bounds {QWEN4_MAX_SLOTS}"
            )));
        }
        if src_slot == dst_slot {
            return self.rewind_seq(src_slot, prefix_len);
        }
        if prefix_len == 0 {
            self.reset_slot(dst_slot)?;
            return Ok(true);
        }
        let src_len = self.storage.slots[src_slot].seq_len;
        if prefix_len > src_len {
            return Ok(false);
        }
        let state_blob = if prefix_len == src_len {
            self.export_running_state(src_slot)?
        } else {
            let Some(ckpt) = self.storage.slots[src_slot].find_ckpt(prefix_len) else {
                return Ok(false);
            };
            (*ckpt).clone()
        };

        self.storage
            .ensure_slot_kv_mapped(src_slot, &self.qwen4_cfg)?;
        self.storage
            .ensure_slot_kv_capacity(dst_slot, &self.qwen4_cfg, prefix_len)?;

        let n_qsa = self.qwen4_cfg.num_qsa_layers();
        let blk_size = self.qwen4_cfg.qsa_block_size.max(1);
        let full_blocks = prefix_len / blk_size;
        let idx_copy_bytes = full_blocks * self.qwen4_cfg.qsa_idx_dim * 4;
        for q in 0..n_qsa {
            let (src_k, src_v) = self.storage.active_qsa_kv_ptrs(src_slot, q);
            let (dst_k, dst_v) = self.storage.active_qsa_kv_ptrs(dst_slot, q);
            let cell_bytes = self.storage.slots[src_slot].qsa_kv[q].kv_cell_bytes;
            let kv_copy_bytes = prefix_len * cell_bytes;
            let src_idx = self.storage.slots[src_slot].qsa_kv[q].idx_pooled_vram;
            let dst_idx = self.storage.slots[dst_slot].qsa_kv[q].idx_pooled_vram;
            self.storage.rt.copy_dtod_async(
                dst_k,
                src_k,
                kv_copy_bytes,
                self.storage.rt.compute_stream,
            )?;
            self.storage.rt.copy_dtod_async(
                dst_v,
                src_v,
                kv_copy_bytes,
                self.storage.rt.compute_stream,
            )?;
            if idx_copy_bytes > 0 {
                self.storage.rt.copy_dtod_async(
                    dst_idx,
                    src_idx,
                    idx_copy_bytes,
                    self.storage.rt.compute_stream,
                )?;
            }
        }
        self.restore_running_state_only(dst_slot, &state_blob)?;
        self.storage.slots[dst_slot].ckpts.clear();
        self.storage.slots[dst_slot].record_ckpt(state_blob);
        Ok(true)
    }

    fn prefill_chunk(
        &mut self,
        seq_slot: usize,
        tokens: &[u32],
        media: &[EncodedMediaSpan],
    ) -> Result<ForwardStepOutput, ModelError> {
        if seq_slot >= QWEN4_MAX_SLOTS {
            return Err(ModelError::InvalidConfig(format!(
                "seq_slot {seq_slot} out of bounds {QWEN4_MAX_SLOTS}"
            )));
        }
        let mut img_spans = Vec::with_capacity(media.len());
        for span in media {
            let span_len = span.token_end.saturating_sub(span.token_start);
            if span_len == 0 || span_len != span.media.token_count {
                return Err(ModelError::ShapeMismatch(format!(
                    "media span [{}..{}) len {span_len} != media token_count {}",
                    span.token_start, span.token_end, span.media.token_count
                )));
            }
            let (cols, rows) = if let Some(ref pos3) = span.media.mrope_positions {
                let max_y = pos3.iter().map(|p| p[1]).max().unwrap_or(0).max(0) as usize;
                let max_x = pos3.iter().map(|p| p[2]).max().unwrap_or(0).max(0) as usize;
                let r = max_y + 1;
                let c = max_x + 1;
                if c * r == span.media.token_count {
                    (c, r)
                } else {
                    (span.media.token_count, 1)
                }
            } else {
                (span.media.token_count, 1)
            };
            img_spans.push(Qwen4ImageEmbedSpan {
                token_start: span.token_start,
                cols,
                rows,
                embeddings_f32: span.media.embeddings_f32.clone(),
            });
        }
        let logits = self.prefill_with_images(seq_slot, tokens, &img_spans)?;
        self.save_slot_checkpoint(seq_slot)?;
        let (argmax_token, p_max) = compute_argmax_and_pmax(&logits, &[]);
        Ok(ForwardStepOutput {
            logits_f32: Some(logits),
            argmax_token,
            p_max,
            expert_hits: 0,
            expert_misses: 0,
        })
    }

    fn decode_one(
        &mut self,
        seq_slot: usize,
        token: u32,
        want_logits: bool,
    ) -> Result<ForwardStepOutput, ModelError> {
        if seq_slot >= QWEN4_MAX_SLOTS {
            return Err(ModelError::InvalidConfig(format!(
                "seq_slot {seq_slot} out of bounds {QWEN4_MAX_SLOTS}"
            )));
        }
        if want_logits {
            let logits = self.decode_one_logits(seq_slot, token)?;
            let (argmax_token, p_max) = compute_argmax_and_pmax(&logits, &[]);
            Ok(ForwardStepOutput {
                logits_f32: Some(logits),
                argmax_token,
                p_max,
                expert_hits: 0,
                expert_misses: 0,
            })
        } else {
            let (argmax_token, p_max) = self.decode_one_greedy_with_pmax(seq_slot, token)?;
            Ok(ForwardStepOutput {
                logits_f32: None,
                argmax_token,
                p_max,
                expert_hits: 0,
                expert_misses: 0,
            })
        }
    }

    fn decode_batch(
        &mut self,
        items: &[StepBatchItem<'_>],
        want_logits: bool,
    ) -> Result<Vec<ForwardStepOutput>, ModelError> {
        if items.len() == 2
            && ((items[0].seq_slot == 0 && items[1].seq_slot == 1)
                || (items[0].seq_slot == 1 && items[1].seq_slot == 0))
        {
            let swapped = items[0].seq_slot == 1;
            let (item0, item1) = if swapped {
                (items[1], items[0])
            } else {
                (items[0], items[1])
            };
            let (out0, out1) =
                if !want_logits && item0.banned_tokens.is_empty() && item1.banned_tokens.is_empty()
                {
                    let ((a0, p0), (a1, p1)) =
                        self.decode_pair_b2_greedy_with_pmax(item0.token, item1.token)?;
                    (
                        ForwardStepOutput {
                            logits_f32: None,
                            argmax_token: a0,
                            p_max: p0,
                            expert_hits: 0,
                            expert_misses: 0,
                        },
                        ForwardStepOutput {
                            logits_f32: None,
                            argmax_token: a1,
                            p_max: p1,
                            expert_hits: 0,
                            expert_misses: 0,
                        },
                    )
                } else {
                    let (mut l0, mut l1) = self.decode_pair_b2_logits(item0.token, item1.token)?;
                    for &b in item0.banned_tokens {
                        if let Some(slot) = l0.get_mut(b as usize) {
                            *slot = f32::NEG_INFINITY;
                        }
                    }
                    for &b in item1.banned_tokens {
                        if let Some(slot) = l1.get_mut(b as usize) {
                            *slot = f32::NEG_INFINITY;
                        }
                    }
                    let (a0, p0) = compute_argmax_and_pmax(&l0, &[]);
                    let (a1, p1) = compute_argmax_and_pmax(&l1, &[]);
                    (
                        ForwardStepOutput {
                            logits_f32: if want_logits { Some(l0) } else { None },
                            argmax_token: a0,
                            p_max: p0,
                            expert_hits: 0,
                            expert_misses: 0,
                        },
                        ForwardStepOutput {
                            logits_f32: if want_logits { Some(l1) } else { None },
                            argmax_token: a1,
                            p_max: p1,
                            expert_hits: 0,
                            expert_misses: 0,
                        },
                    )
                };
            return Ok(if swapped {
                vec![out1, out0]
            } else {
                vec![out0, out1]
            });
        }
        let mut outs = Vec::with_capacity(items.len());
        for item in items {
            let need_logits = want_logits || !item.banned_tokens.is_empty();
            let mut step = self.decode_one(item.seq_slot, item.token, need_logits)?;
            if !item.banned_tokens.is_empty()
                && let Some(ref mut logits) = step.logits_f32
            {
                for &b in item.banned_tokens {
                    if let Some(slot) = logits.get_mut(b as usize) {
                        *slot = f32::NEG_INFINITY;
                    }
                }
                let (argmax, p_max) = compute_argmax_and_pmax(logits, &[]);
                step.argmax_token = argmax;
                step.p_max = p_max;
                if !want_logits {
                    step.logits_f32 = None;
                }
            }
            outs.push(step);
        }
        Ok(outs)
    }

    fn bind_current_thread(&self) -> Result<(), ModelError> {
        self.storage.rt.bind_current_thread()?;
        Ok(())
    }

    fn sync_streams(&self) -> Result<(), ModelError> {
        self.storage.rt.blocking_sync_compute()?;
        self.storage.rt.blocking_sync_copy()?;
        Ok(())
    }

    fn vram_used_bytes(&self) -> usize {
        self.storage.vram_used_bytes() + self.dflash2.vram_used_bytes()
    }

    fn host_ram_used_bytes(&self) -> usize {
        let vision_host = self
            .vision_encoder
            .as_ref()
            .map_or(0, Qwen3VlVisionEncoder::host_pinned_bytes);
        self.storage.host_ram_used_bytes() + vision_host + self.vision_embedding_cache.byte_len()
    }

    fn profile_detail(&self) -> Option<ModelProfileDetail> {
        Some(Qwen4Model::profile_detail(self))
    }

    fn reset_profile_detail(&mut self) {
        Qwen4Model::reset_phase_profile(self);
    }

    fn as_speculative(&mut self) -> Option<&mut dyn SpeculativeBackend> {
        if self.has_dflash2() { Some(self) } else { None }
    }

    fn as_vision(&mut self) -> Option<&mut dyn VisionBackend> {
        if self.has_vision() { Some(self) } else { None }
    }

    fn as_prefix_parkable(&mut self) -> Option<&mut dyn PrefixParkable> {
        Some(self)
    }

    fn as_vram_shrinkable(&mut self) -> Option<&mut dyn VramShrinkable> {
        Some(self)
    }

    fn as_warm_ram_standby(&mut self) -> Option<&mut dyn WarmRamStandby> {
        Some(self)
    }
}

impl SpeculativeBackend for Qwen4Model {
    fn max_draft_depth(&self) -> usize {
        QWEN4_MAX_DECODE_TOKENS - 1
    }

    fn owns_kv_cache(&self) -> bool {
        true
    }

    fn draft_proposal(
        &mut self,
        seq_slot: usize,
        last_token: u32,
        depth: usize,
    ) -> Result<DraftProposal, ModelError> {
        if seq_slot >= QWEN4_MAX_SLOTS {
            return Err(ModelError::InvalidConfig(format!(
                "seq_slot {seq_slot} out of bounds {QWEN4_MAX_SLOTS}"
            )));
        }
        self.storage.ensure_not_demoted()?;
        self.pending_draft_anchor[seq_slot] = Some(last_token);
        let cap = depth.min(self.max_draft_depth());
        if cap == 0 || !self.has_dflash2() {
            return Ok(DraftProposal::Chain {
                tokens: Vec::new(),
                proposal_probs: Some(Vec::new()),
            });
        }
        let pos0 = self.storage.slots[seq_slot].seq_len;
        let (mut tokens, mut conf) = self.dflash2.draft(
            &self.kl,
            &mut self.storage,
            &self.qwen4_cfg,
            seq_slot,
            last_token,
            pos0,
        )?;
        tokens.truncate(cap);
        conf.truncate(cap);
        Ok(DraftProposal::Chain {
            tokens,
            proposal_probs: Some(conf),
        })
    }

    fn verify_proposal(
        &mut self,
        seq_slot: usize,
        proposal: &DraftProposal,
        temperature: f32,
        top_p: f32,
        banned_tokens: &[u32],
    ) -> Result<VerifyOutcome, ModelError> {
        if seq_slot >= QWEN4_MAX_SLOTS {
            return Err(ModelError::InvalidConfig(format!(
                "seq_slot {seq_slot} out of bounds {QWEN4_MAX_SLOTS}"
            )));
        }
        self.storage.ensure_not_demoted()?;
        let anchor = match proposal {
            DraftProposal::Tree { tokens, depths, .. }
                if depths.first() == Some(&0) && !tokens.is_empty() =>
            {
                self.pending_draft_anchor[seq_slot] = None;
                tokens[0]
            }
            _ => self.pending_draft_anchor[seq_slot].take().ok_or_else(|| {
                ModelError::InvalidConfig(
                    "verify_proposal requires prior draft_proposal anchor".into(),
                )
            })?,
        };
        let chain = tree_primary_chain(proposal)?;
        self.decode.verify_chain(
            &self.kl,
            &self.dflash2,
            &mut self.storage,
            &self.qwen4_cfg,
            seq_slot,
            anchor,
            chain.tokens(),
            temperature,
            top_p,
            banned_tokens,
            &mut self.spec_rng_state,
        )
    }
}

impl VisionBackend for Qwen4Model {
    fn plan_media(&self, input: &MediaInput) -> Result<PlannedMedia, ModelError> {
        match input {
            MediaInput::Image { bytes, .. } => {
                let (_, plan) = self.plan_vision_image(bytes)?;
                let token_count = plan.merged_count();
                let content_hash = VisionEmbeddingCache::hash_media_input(input);
                let expanded_placeholder_tokens = vec![self.placeholder_token_id(); token_count];
                Ok(PlannedMedia {
                    token_count,
                    grid_thw: [1, plan.rows, plan.cols],
                    content_hash,
                    expanded_placeholder_tokens,
                })
            }
            MediaInput::VideoFrames { .. } => Err(ModelError::UnsupportedArch(
                "Qwen4 VisionBackend supports Image media only".into(),
            )),
        }
    }

    fn encode_media(&mut self, input: &MediaInput) -> Result<Arc<EncodedMedia>, ModelError> {
        let content_hash = VisionEmbeddingCache::hash_media_input(input);
        if let Some(hit) = self.vision_embedding_cache.get(&content_hash) {
            return Ok(hit);
        }
        match input {
            MediaInput::Image { bytes, .. } => {
                let cached = self.encode_vision_image_cached(bytes)?;
                let cols = cached.plan.cols;
                let rows = cached.plan.rows;
                let token_count = cols * rows;
                let mut mrope = Vec::with_capacity(token_count);
                for r in 0..rows {
                    for c in 0..cols {
                        mrope.push([0i32, r as i32, c as i32]);
                    }
                }
                let encoded = Arc::new(EncodedMedia {
                    embeddings_f32: cached.rows_f32.clone(),
                    token_count,
                    hidden_size: cached.hidden_size,
                    mrope_positions: Some(mrope),
                    content_hash,
                });
                self.vision_embedding_cache.insert(Arc::clone(&encoded));
                Ok(encoded)
            }
            MediaInput::VideoFrames { .. } => Err(ModelError::UnsupportedArch(
                "Qwen4 VisionBackend supports Image media only".into(),
            )),
        }
    }

    fn placeholder_token_id(&self) -> u32 {
        self.qwen4_cfg.ple_image_token_id
    }
}

impl PrefixParkable for Qwen4Model {
    fn park_schema_hash(&self) -> [u8; 32] {
        self.topology.v3_schema_hash()
    }

    fn park_page_tokens(&self) -> usize {
        QWEN4_PARK_PAGE_TOKENS
    }

    fn export_kv_page(&mut self, seq_slot: usize, page_idx: usize) -> Result<Vec<u8>, ModelError> {
        if seq_slot >= QWEN4_MAX_SLOTS {
            return Err(ModelError::InvalidConfig(format!(
                "seq_slot {seq_slot} out of bounds {QWEN4_MAX_SLOTS}"
            )));
        }
        let n_qsa = self.qwen4_cfg.num_qsa_layers();
        if n_qsa == 0 {
            return Ok(Vec::new());
        }
        let seq_len = self.storage.slots[seq_slot].seq_len;
        let cell_start = page_idx
            .checked_mul(QWEN4_PARK_PAGE_TOKENS)
            .ok_or_else(|| ModelError::InvalidConfig("export_kv_page index overflow".into()))?;
        if cell_start >= seq_len {
            return Err(ModelError::InvalidConfig(format!(
                "export_kv_page page {page_idx} starts at {cell_start} >= seq_len {seq_len}"
            )));
        }
        self.storage
            .ensure_slot_kv_mapped(seq_slot, &self.qwen4_cfg)?;
        self.storage.rt.bind_current_thread()?;
        self.storage.rt.blocking_sync_compute()?;

        let cell_bytes = self.storage.slots[seq_slot].qsa_kv[0].kv_cell_bytes;
        let kv_page = QWEN4_PARK_PAGE_TOKENS * cell_bytes;
        let blk_size = self.qwen4_cfg.qsa_block_size.max(1);
        let idx_blocks_per_page = QWEN4_PARK_PAGE_TOKENS / blk_size;
        let idx_block_bytes = self.qwen4_cfg.qsa_idx_dim * 4;
        let idx_page = idx_blocks_per_page * idx_block_bytes;
        let valid_cells = (seq_len - cell_start).min(QWEN4_PARK_PAGE_TOKENS);
        let valid_kv_bytes = valid_cells * cell_bytes;
        let blk_start = page_idx * idx_blocks_per_page;
        let total_full_blocks = seq_len / blk_size;
        let valid_blocks = total_full_blocks
            .saturating_sub(blk_start)
            .min(idx_blocks_per_page);
        let valid_idx_bytes = valid_blocks * idx_block_bytes;

        let mut out = vec![0u8; self.park_page_bytes()];
        let mut cursor = 0usize;
        for q in 0..n_qsa {
            let (k_base, v_base) = self.storage.active_qsa_kv_ptrs(seq_slot, q);
            let idx_base = self.storage.slots[seq_slot].qsa_kv[q].idx_pooled_vram;
            let kv_off = (cell_start * cell_bytes) as u64;
            if valid_kv_bytes > 0 {
                self.storage
                    .rt
                    .copy_dtoh_sync(&mut out[cursor..cursor + valid_kv_bytes], k_base + kv_off)?;
            }
            cursor += kv_page;
            if valid_kv_bytes > 0 {
                self.storage
                    .rt
                    .copy_dtoh_sync(&mut out[cursor..cursor + valid_kv_bytes], v_base + kv_off)?;
            }
            cursor += kv_page;
            if valid_idx_bytes > 0 {
                let idx_off = (blk_start * idx_block_bytes) as u64;
                self.storage.rt.copy_dtoh_sync(
                    &mut out[cursor..cursor + valid_idx_bytes],
                    idx_base + idx_off,
                )?;
            }
            cursor += idx_page;
        }
        Ok(out)
    }

    fn export_running_state(
        &mut self,
        seq_slot: usize,
    ) -> Result<ParkedRunningStateBlob, ModelError> {
        if seq_slot >= QWEN4_MAX_SLOTS {
            return Err(ModelError::InvalidConfig(format!(
                "seq_slot {seq_slot} out of bounds {QWEN4_MAX_SLOTS}"
            )));
        }
        self.storage.rt.bind_current_thread()?;
        self.storage.rt.blocking_sync_compute()?;

        let slot = &self.storage.slots[seq_slot];
        let token_count = slot.seq_len;
        let rec_len = slot.recurrent_bytes;
        let mrope_len = if slot.mrope_filled_cells > 0 {
            16 + slot.mrope_filled_cells * 12
        } else {
            0
        };
        let df_len = slot.dflash2_ring_buf.len();
        let total = QWEN4_RUNNING_STATE_HDR_BYTES + rec_len + mrope_len + df_len;
        let mut buf = vec![0u8; total];

        let schema = self.topology.v3_schema_hash();
        buf[0..4].copy_from_slice(&QWEN4_RUNNING_STATE_MAGIC);
        buf[4..8].copy_from_slice(&QWEN4_RUNNING_STATE_VERSION.to_le_bytes());
        buf[8..40].copy_from_slice(&schema);
        buf[40..48].copy_from_slice(&(token_count as u64).to_le_bytes());
        buf[48..52].copy_from_slice(&slot.rope_delta.to_le_bytes());
        buf[52..56].copy_from_slice(&slot.host_prev_tokens[0].to_le_bytes());
        buf[56..60].copy_from_slice(&slot.host_prev_tokens[1].to_le_bytes());
        buf[60..68].copy_from_slice(&(slot.mrope_filled_cells as u64).to_le_bytes());
        buf[68..76].copy_from_slice(&(slot.dflash2_min_pos as u64).to_le_bytes());
        buf[76..84].copy_from_slice(&(rec_len as u64).to_le_bytes());
        buf[84..92].copy_from_slice(&(mrope_len as u64).to_le_bytes());
        buf[92..100].copy_from_slice(&(df_len as u64).to_le_bytes());

        let rec_start = QWEN4_RUNNING_STATE_HDR_BYTES;
        let rec_end = rec_start + rec_len;
        let mrope_end = rec_end + mrope_len;
        let df_end = mrope_end + df_len;

        self.storage
            .rt
            .copy_dtoh_sync(&mut buf[rec_start..rec_end], slot.recurrent_blob)?;
        if mrope_len > 0 {
            self.storage
                .rt
                .copy_dtoh_sync(&mut buf[rec_end..mrope_end], slot.mrope_pos3_dev)?;
        }
        if df_len > 0 {
            self.storage
                .rt
                .copy_dtoh_sync(&mut buf[mrope_end..df_end], slot.dflash2_ring_blob)?;
        }

        Ok(ParkedRunningStateBlob {
            token_count,
            running_state_bytes: buf,
        })
    }

    fn restore_kv_pages_and_state(
        &mut self,
        seq_slot: usize,
        keep_pages: usize,
        pages: &[&[u8]],
        state: &ParkedRunningStateBlob,
    ) -> Result<usize, ModelError> {
        if seq_slot >= QWEN4_MAX_SLOTS {
            return Err(ModelError::InvalidConfig(format!(
                "seq_slot {seq_slot} out of bounds {QWEN4_MAX_SLOTS}"
            )));
        }
        let expected_schema = self.topology.v3_schema_hash();
        let hdr = parse_running_state_header(
            &state.running_state_bytes,
            &expected_schema,
            state.token_count,
        )?;
        let cur_len = self.storage.slots[seq_slot].seq_len;
        let keep_tokens = keep_pages
            .checked_mul(QWEN4_PARK_PAGE_TOKENS)
            .ok_or_else(|| ModelError::InvalidConfig("keep_pages overflow".into()))?;
        if keep_pages > 0 && keep_tokens > cur_len {
            return Err(ModelError::InvalidConfig(format!(
                "restore_kv_pages_and_state keep_pages={keep_pages} ({keep_tokens} tokens) exceeds live seq_len {cur_len}"
            )));
        }
        let n_qsa = self.qwen4_cfg.num_qsa_layers();
        let covered_tokens = keep_pages
            .saturating_add(pages.len())
            .saturating_mul(QWEN4_PARK_PAGE_TOKENS);
        if n_qsa > 0 && hdr.token_count > 0 && covered_tokens < hdr.token_count {
            return Err(ModelError::InvalidConfig(format!(
                "restore_kv_pages_and_state covers {covered_tokens} tokens < state token_count {}",
                hdr.token_count
            )));
        }
        let expected_page_bytes = self.park_page_bytes();
        for (i, p) in pages.iter().enumerate() {
            if p.len() != expected_page_bytes {
                return Err(ModelError::ShapeMismatch(format!(
                    "restore_kv_pages_and_state page[{i}] len {} != expected {expected_page_bytes}",
                    p.len()
                )));
            }
        }

        if hdr.token_count > 0 {
            self.storage
                .ensure_slot_kv_capacity(seq_slot, &self.qwen4_cfg, hdr.token_count)?;
        } else {
            self.storage
                .ensure_slot_kv_mapped(seq_slot, &self.qwen4_cfg)?;
        }

        if n_qsa > 0 && !pages.is_empty() {
            let cell_bytes = self.storage.slots[seq_slot].qsa_kv[0].kv_cell_bytes;
            let kv_page = QWEN4_PARK_PAGE_TOKENS * cell_bytes;
            let blk_size = self.qwen4_cfg.qsa_block_size.max(1);
            let idx_blocks_per_page = QWEN4_PARK_PAGE_TOKENS / blk_size;
            let idx_block_bytes = self.qwen4_cfg.qsa_idx_dim * 4;
            let idx_page = idx_blocks_per_page * idx_block_bytes;
            let total_full_blocks = hdr.token_count / blk_size;

            for (i, page_bytes) in pages.iter().enumerate() {
                let page_idx = keep_pages + i;
                let cell_start = page_idx * QWEN4_PARK_PAGE_TOKENS;
                if cell_start >= hdr.token_count {
                    break;
                }
                let valid_cells = (hdr.token_count - cell_start).min(QWEN4_PARK_PAGE_TOKENS);
                let valid_kv_bytes = valid_cells * cell_bytes;
                let blk_start = page_idx * idx_blocks_per_page;
                let valid_blocks = total_full_blocks
                    .saturating_sub(blk_start)
                    .min(idx_blocks_per_page);
                let valid_idx_bytes = valid_blocks * idx_block_bytes;

                let mut cursor = 0usize;
                for q in 0..n_qsa {
                    let (k_base, v_base) = self.storage.active_qsa_kv_ptrs(seq_slot, q);
                    let idx_base = self.storage.slots[seq_slot].qsa_kv[q].idx_pooled_vram;
                    let kv_off = (cell_start * cell_bytes) as u64;
                    if valid_kv_bytes > 0 {
                        self.storage.rt.copy_htod_slice_async(
                            k_base + kv_off,
                            &page_bytes[cursor..cursor + valid_kv_bytes],
                            self.storage.rt.compute_stream,
                        )?;
                    }
                    cursor += kv_page;
                    if valid_kv_bytes > 0 {
                        self.storage.rt.copy_htod_slice_async(
                            v_base + kv_off,
                            &page_bytes[cursor..cursor + valid_kv_bytes],
                            self.storage.rt.compute_stream,
                        )?;
                    }
                    cursor += kv_page;
                    if valid_idx_bytes > 0 {
                        let idx_off = (blk_start * idx_block_bytes) as u64;
                        self.storage.rt.copy_htod_slice_async(
                            idx_base + idx_off,
                            &page_bytes[cursor..cursor + valid_idx_bytes],
                            self.storage.rt.compute_stream,
                        )?;
                    }
                    cursor += idx_page;
                }
            }
        }

        let restored_len = self.restore_running_state_only(seq_slot, state)?;
        self.storage.slots[seq_slot].truncate_ckpts_above(restored_len);
        self.storage.slots[seq_slot].record_ckpt(state.clone());
        Ok(restored_len)
    }
}

impl VramShrinkable for Qwen4Model {
    fn shrink_vram_bytes(&mut self, target_bytes: usize) -> Result<usize, ModelError> {
        self.storage
            .shrink_vram_bytes(&self.qwen4_cfg, target_bytes)
    }

    fn regrow_vram_bytes(&mut self, target_bytes: usize) -> Result<usize, ModelError> {
        if self.storage.is_demoted() {
            return Ok(0);
        }
        self.storage.regrow_vram_bytes(target_bytes)
    }

    fn vram_min_resident_bytes(&self) -> usize {
        self.storage.vram_min_resident_bytes(&self.qwen4_cfg) + self.dflash2.vram_used_bytes()
    }

    fn vram_elastic_bytes(&self) -> usize {
        self.storage.vram_elastic_bytes(&self.qwen4_cfg)
    }

    fn has_unmapped_elastic_vram(&self) -> bool {
        if self.storage.is_demoted() {
            return false;
        }
        let broker_has_avail = self.storage.vram_broker.as_ref().is_none_or(|b| {
            let snap = b.snapshot();
            b.max_slabs()
                .saturating_sub(snap.total_leased_slabs() + snap.transient_slabs)
                > 0
        });
        self.storage.slots.iter().any(|slot| {
            slot.kv_vmm.as_ref().is_some_and(|vmm| match vmm {
                loader::Qwen4VmmArena::Brokered(a) => {
                    broker_has_avail && a.mapped_slabs() < a.slab_count()
                }
                loader::Qwen4VmmArena::Coarse(p) => {
                    (0..p.slab_count()).any(|idx| !p.is_slab_mapped(idx))
                }
            })
        })
    }
}

impl WarmRamStandby for Qwen4Model {
    fn demote_to_warm_ram(&mut self) -> Result<usize, ModelError> {
        self.decode.invalidate_graphs();
        self.dflash2.invalidate_graphs();
        self.storage.demote_to_warm_ram()
    }

    fn promote_from_warm_ram(&mut self) -> Result<usize, ModelError> {
        self.storage.promote_from_warm_ram()
    }

    fn is_demoted(&self) -> bool {
        self.storage.is_demoted()
    }

    fn warm_ram_demote_extra_bytes(&self) -> usize {
        self.storage.warm_ram_demote_extra_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use caldera_cuda::{VramBroker, VramBrokerConfig};

    #[test]
    fn qwen4_has_unmapped_elastic_vram_tracks_shrink_regrow_and_demote() {
        let Ok(rt) = CudaRuntime::new(0) else {
            return;
        };
        if !rt.caps().mxfp_block_tc {
            return;
        }
        let dir =
            std::env::temp_dir().join(format!("caldera_qwen4_elastic_unit_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let basalt_path = dir.join("qwen4_tiny_unit.basalt");
        let cfg = Qwen4Config::synthetic_tiny();
        write_synthetic_qwen4_basalt(&basalt_path, &cfg, 0x5177_656e_3400_0101).unwrap();

        let broker = VramBroker::new(
            &rt,
            VramBrokerConfig {
                budget_bytes: Some(128 << 20),
                headroom_bytes: 0,
                slab_bytes: 2 << 20,
                enforce_live_headroom: false,
            },
        )
        .unwrap();
        let kernels = Arc::new(KernelLibrary::load(&rt, None).unwrap());
        let gemm = Arc::new(NvrtcGemmBackend::new(&rt, None).unwrap());
        let mut model = Qwen4Model::open_with_shared(
            Arc::clone(&rt),
            kernels,
            gemm,
            &basalt_path,
            Qwen4LoadOptions {
                max_context_len: 1024,
                vram_broker: Some(Arc::clone(&broker)),
                ..Default::default()
            },
        )
        .unwrap();

        assert!(model.has_unmapped_elastic_vram());
        let initial_regrow = model.regrow_vram_bytes(usize::MAX).unwrap();
        assert!(initial_regrow > 0);
        assert!(!model.has_unmapped_elastic_vram());

        let elastic = model.vram_elastic_bytes();
        assert!(elastic > 0);
        let freed = model.shrink_vram_bytes(elastic).unwrap();
        assert_eq!(freed, elastic);
        assert!(model.has_unmapped_elastic_vram());

        let regrown = model.regrow_vram_bytes(freed).unwrap();
        assert_eq!(regrown, freed);
        assert!(!model.has_unmapped_elastic_vram());

        let _ = model.shrink_vram_bytes(elastic).unwrap();
        assert!(model.has_unmapped_elastic_vram());
        let _ = model.demote_to_warm_ram().unwrap();
        assert!(!model.has_unmapped_elastic_vram());
        assert_eq!(model.regrow_vram_bytes(usize::MAX).unwrap(), 0);
        assert_eq!(broker.snapshot().total_leased_slabs(), 0);

        drop(model);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
