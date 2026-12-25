use crate::common::adapters::{AdapterIdentityHash, compute_adapter_identity_hash};
use crate::common::arena_host::{DensePlanner, upload_dense_slab_from_basalt};
use crate::common::vision::VisionMediaCache;
use crate::common::{TENSOR_ALIGN, align_up, check_cu};
use crate::muse_glimmer::tree_kernels::GlDraftTreeOutHost;
use crate::muse_glimmer::{
    GLIMMER_ABL4_SLOT_BYTES, GLIMMER_DEFAULT_FARKV_CHUNK_CELLS, GLIMMER_DEFAULT_NEAR_KV_CELLS,
    GLIMMER_LOGPROB_CHUNK, GLIMMER_MAX_BATCH, GLIMMER_MAX_LOGPROB_CHUNKS, GLIMMER_MAX_VERIFY_ROWS,
    GLIMMER_PREFILL_CHUNK, GlimmerKernels, MuseGlimmerConfig, MuseGlimmerDFlashConfig,
    nvfp4_dequant_row_f32,
};
use crate::{ModelConfig, ModelError};
use caldera_cpu::bf16_to_f32;
use caldera_cuda::{
    Abl4VramHeader, CapturedGraph, CuDevicePtr, CudaRuntime, FarKvHostSpan, HostMmapBuffer,
    HybridKvFormat, KernelLibrary, NvrtcGemmBackend, PinnedHostMmap, hybrid_attn_accum_bytes,
    hybrid_decode_attn_scratch_bytes, hybrid_kv_cell_bytes, hybrid_swa_ring_cells,
    nvfp4_decode_scratch_bytes, nvfp4_planes_bytes, nvfp4_prefill_scratch_bytes,
};
use caldera_formats::{Abl4File, BasaltFile};
use caldera_hal::DType;
use caldera_io::{DIRECT_IO_ALIGN, DirectFile, DirectUringReader};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct MuseGlimmerLoadOptions {
    pub ctx_size: usize,
    pub near_kv_cells: Option<usize>,
    pub farkv_chunk_cells: Option<usize>,
    pub nvrtc_cache_dir: Option<PathBuf>,
    pub abl4: Option<(Abl4File, f32)>,
    pub kv_dtype: DType,
}

impl Default for MuseGlimmerLoadOptions {
    fn default() -> Self {
        Self {
            ctx_size: 524_288,
            near_kv_cells: None,
            farkv_chunk_cells: None,
            nvrtc_cache_dir: None,
            abl4: None,
            kv_dtype: DType::NvFp4,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MuseGlimmerPhaseProfile {
    pub load_ms: f64,
    pub load_gb_s: f64,
    pub load_bytes: u64,
    pub dense_vram_bytes: usize,
    pub pinned_embed_bytes: usize,
    pub kv_vram_bytes: usize,
    pub scratch_vram_bytes: usize,
    pub prefill_ns: u64,
    pub decode_ns: u64,
    pub dflash_draft_ns: u64,
    pub vision_ns: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct NvFp4WeightGpu {
    pub w_ptr: CuDevicePtr,
    pub scale: f32,
    pub rows: usize,
    pub cols: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct GlimmerLayerWeights {
    pub attn_norm: CuDevicePtr,
    pub post_attn_norm: CuDevicePtr,
    pub ffn_norm: CuDevicePtr,
    pub post_ffw_norm: CuDevicePtr,
    pub qgkv: NvFp4WeightGpu,
    pub attn_output: NvFp4WeightGpu,
    pub ffn_gate: NvFp4WeightGpu,
    pub ffn_up: NvFp4WeightGpu,
    pub ffn_down: NvFp4WeightGpu,
    pub is_swa: bool,
    pub swa_kv_idx: Option<usize>,
    pub global_kv_idx: Option<usize>,
}

#[derive(Debug, Clone, Copy)]
pub struct GlimmerDFlashLayerWeights {
    pub attn_norm: CuDevicePtr,
    pub ffn_norm: CuDevicePtr,
    pub q_norm: CuDevicePtr,
    pub k_norm: CuDevicePtr,
    pub base_a: CuDevicePtr,
    pub base_f: CuDevicePtr,
    pub conv_a: CuDevicePtr,
    pub conv_f: CuDevicePtr,
    pub attn_q: NvFp4WeightGpu,
    pub attn_k: NvFp4WeightGpu,
    pub attn_v: NvFp4WeightGpu,
    pub attn_output: NvFp4WeightGpu,
    pub ffn_gate: NvFp4WeightGpu,
    pub ffn_up: NvFp4WeightGpu,
    pub ffn_down: NvFp4WeightGpu,
}

#[derive(Debug, Clone)]
pub struct GlimmerDFlashWeights {
    pub cfg: MuseGlimmerDFlashConfig,
    pub fc: Vec<NvFp4WeightGpu>,
    pub hidden_norm: CuDevicePtr,
    pub norm: CuDevicePtr,
    pub mask_embed: CuDevicePtr,
    pub sel_h: CuDevicePtr,
    pub pred: CuDevicePtr,
    pub succ: CuDevicePtr,
    pub layers: Vec<GlimmerDFlashLayerWeights>,
}

pub struct FarKvPinnedChunk<'a> {
    pub kv_base_pos: u32,
    pub num_cells: u32,
    pub layer_plane_bytes: usize,
    pub buf: PinnedHostMmap<'a>,
}

impl<'a> FarKvPinnedChunk<'a> {
    pub fn layer_span(&self, global_layer_idx: usize, cell_bytes: usize) -> FarKvHostSpan {
        let base = self.buf.as_ptr();
        let k_off = (global_layer_idx * 2) * self.layer_plane_bytes;
        let v_off = k_off + self.layer_plane_bytes;
        unsafe {
            FarKvHostSpan {
                k_host: base.add(k_off),
                v_host: base.add(v_off),
                kv_base_pos: self.kv_base_pos,
                num_cells: self.num_cells,
                cell_bytes,
            }
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct PendingDraftTree {
    pub base_pos: usize,
    pub n_nodes: usize,
    pub valid_nodes: usize,
    pub prim_len: usize,
    pub tokens: [u32; GLIMMER_MAX_VERIFY_ROWS],
    pub parent: [i32; GLIMMER_MAX_VERIFY_ROWS],
    pub depth: [u32; GLIMMER_MAX_VERIFY_ROWS],
    pub anc_off: [u8; GLIMMER_MAX_VERIFY_ROWS * 16],
}

#[derive(Debug, Clone)]
pub(crate) struct PendingTreeCommit {
    pub prefix_committed: usize,
    pub prefix_tokens: Vec<u32>,
    pub fresh_base_pos: usize,
    pub dacc_row_offset: usize,
    pub prim_accepted: usize,
    pub fresh_compacted_len: usize,
    pub fresh_path_tokens: Vec<u32>,
    pub fresh_path_picks: Vec<(u32, f32)>,
    pub banned_snapshot: Vec<u32>,
}

#[derive(Debug, Clone)]
pub(crate) struct VerifiedLookahead {
    pub base_pos: usize,
    pub kv_end_pos: usize,
    pub tokens: Vec<u32>,
    pub picks: Vec<(u32, f32)>,
    pub banned_snapshot: Vec<u32>,
}

pub struct GlimmerSeqState<'a> {
    pub seq_len: usize,
    pub swa_k: Vec<CuDevicePtr>,
    pub swa_v: Vec<CuDevicePtr>,
    pub global_near_k: Vec<CuDevicePtr>,
    pub global_near_v: Vec<CuDevicePtr>,
    pub global_near_base_pos: usize,
    pub far_chunks: Vec<FarKvPinnedChunk<'a>>,
    pub df_k: Vec<CuDevicePtr>,
    pub df_v: Vec<CuDevicePtr>,
    pub df_min_pos: usize,
    pub df_end_pos: usize,
    pub(crate) pending_tree: Option<PendingDraftTree>,
    pub(crate) pending_commit: Option<PendingTreeCommit>,
    pub(crate) lookahead: Option<VerifiedLookahead>,
    pub(crate) token_history: Vec<u32>,
    pub(crate) last_linear_row_off: usize,
    pub(crate) last_linear_tokens: Vec<u32>,
    pub(crate) swa_max_written: usize,
    pub(crate) df_max_written: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct TargetDecodeGraphKey {
    pub slot0: u8,
    pub rows0: u8,
    pub bucket0: u32,
    pub slot1: u8,
    pub rows1: u8,
    pub bucket1: u32,
    pub abl_active: bool,
    pub num_banned0: u8,
    pub num_banned1: u8,
    pub tree_flags: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct DFlashDraftGraphKey {
    pub slot0: u8,
    pub slot1: Option<u8>,
    pub depth: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct GlimmerHostIoPage {
    pub tokens: [u32; GLIMMER_PREFILL_CHUNK],
    pub positions: [u32; GLIMMER_PREFILL_CHUNK],
    pub skip_mask: [u8; GLIMMER_PREFILL_CHUNK],
    pub banned: [u32; GLIMMER_MAX_BATCH * 16],
    pub greedy_ids: [u32; GLIMMER_MAX_VERIFY_ROWS],
    pub greedy_pmax: [f32; GLIMMER_MAX_VERIFY_ROWS],
    pub df_anchors: [u32; GLIMMER_MAX_BATCH],
    pub df_pos0: [u32; GLIMMER_MAX_BATCH],
    pub df_min_pos: [u32; GLIMMER_MAX_BATCH],
    pub df_draft_ids: [u32; GLIMMER_MAX_BATCH * GLIMMER_MAX_VERIFY_ROWS],
    pub df_draft_confs: [f32; GLIMMER_MAX_BATCH * GLIMMER_MAX_VERIFY_ROWS],
    pub tree_anc: [u8; GLIMMER_MAX_BATCH * GLIMMER_MAX_VERIFY_ROWS * 16],
    pub tree_w0: [u32; GLIMMER_MAX_BATCH],
    pub df_tree_out: GlDraftTreeOutHost,
}

pub(crate) struct GlimmerScratch<'a> {
    pub slab: CuDevicePtr,
    pub slab_bytes: usize,
    pub d_tokens: CuDevicePtr,
    pub d_positions: CuDevicePtr,
    pub d_skip_mask: CuDevicePtr,
    pub d_banned: CuDevicePtr,
    pub d_x: CuDevicePtr,
    pub d_act: CuDevicePtr,
    pub d_qgkv: CuDevicePtr,
    pub d_q: CuDevicePtr,
    pub d_k: CuDevicePtr,
    pub d_v: CuDevicePtr,
    pub d_attn_out: CuDevicePtr,
    pub d_tmp: CuDevicePtr,
    pub d_ffn_gate: CuDevicePtr,
    pub d_ffn_up: CuDevicePtr,
    pub d_ffn_act: CuDevicePtr,
    pub d_mlp: CuDevicePtr,
    pub d_dacc: CuDevicePtr,
    pub d_dtmp: CuDevicePtr,
    pub d_hraw: CuDevicePtr,
    pub d_logits: CuDevicePtr,
    pub d_gemm_scratch: CuDevicePtr,
    pub gemm_scratch_bytes: usize,
    pub d_attn_scratch: CuDevicePtr,
    pub attn_scratch_bytes: usize,
    pub d_acc_o: CuDevicePtr,
    pub d_acc_ml: CuDevicePtr,
    pub d_greedy_part_max: CuDevicePtr,
    pub d_greedy_part_sum: CuDevicePtr,
    pub d_greedy_part_id: CuDevicePtr,
    pub d_greedy_ids: CuDevicePtr,
    pub d_greedy_pmax: CuDevicePtr,
    pub stage_k: [CuDevicePtr; 2],
    pub stage_v: [CuDevicePtr; 2],
    pub stage_cap_bytes: usize,
    pub df_anchors_dev: CuDevicePtr,
    pub df_pos0_dev: CuDevicePtr,
    pub df_min_pos_dev: CuDevicePtr,
    pub df_positions_dev: CuDevicePtr,
    pub df_x: CuDevicePtr,
    pub df_xn: CuDevicePtr,
    pub df_xn_bf16: CuDevicePtr,
    pub df_dyn: CuDevicePtr,
    pub df_bh: CuDevicePtr,
    pub df_bq: CuDevicePtr,
    pub df_bk: CuDevicePtr,
    pub df_bv: CuDevicePtr,
    pub df_bq_prep: CuDevicePtr,
    pub df_battn: CuDevicePtr,
    pub df_tmp: CuDevicePtr,
    pub df_ffn_act: CuDevicePtr,
    pub df_draft_norm_bf16: CuDevicePtr,
    pub df_sel_h: CuDevicePtr,
    pub df_top_part_max: CuDevicePtr,
    pub df_top_part_sum: CuDevicePtr,
    pub df_top_part_ids: CuDevicePtr,
    pub df_top_part_vals: CuDevicePtr,
    pub df_top_ids: CuDevicePtr,
    pub df_top_lps: CuDevicePtr,
    pub df_out_ids: CuDevicePtr,
    pub df_out_confs: CuDevicePtr,
    pub d_tree_anc: CuDevicePtr,
    pub d_tree_w0: CuDevicePtr,
    pub d_df_tree_pairs: CuDevicePtr,
    pub d_df_tree_out: CuDevicePtr,
    pub d_kv_ptrs: CuDevicePtr,
    pub d_layer_is_swa: CuDevicePtr,
    pub host_io: PinnedHostMmap<'a>,
    pub host_logits: PinnedHostMmap<'a>,
}

impl GlimmerScratch<'_> {
    pub(crate) fn io_page(&self) -> &GlimmerHostIoPage {
        unsafe { &*(self.host_io.as_ptr() as *const GlimmerHostIoPage) }
    }

    pub(crate) fn io_page_mut(&mut self) -> &mut GlimmerHostIoPage {
        unsafe { &mut *(self.host_io.as_mut_ptr() as *mut GlimmerHostIoPage) }
    }
}

pub struct MuseGlimmerModel<'a> {
    pub(crate) rt: &'a CudaRuntime,
    pub(crate) kernels: &'a KernelLibrary<'a>,
    pub(crate) gemm: &'a NvrtcGemmBackend<'a>,
    pub(crate) gl_kernels: GlimmerKernels<'a>,
    pub(crate) basalt: BasaltFile,
    pub(crate) model_path: PathBuf,
    pub(crate) cfg: MuseGlimmerConfig,
    pub(crate) model_cfg: ModelConfig,
    pub(crate) nvrtc_cache_dir: Option<PathBuf>,
    pub(crate) embed_pinned: PinnedHostMmap<'a>,
    pub(crate) embed_dev_ptr: CuDevicePtr,
    pub(crate) embed_scale: f32,
    pub(crate) dense_slab: CuDevicePtr,
    pub(crate) dense_slab_bytes: usize,
    pub(crate) norms_slab: CuDevicePtr,
    pub(crate) output_norm: CuDevicePtr,
    pub(crate) output: NvFp4WeightGpu,
    pub(crate) layers: Vec<GlimmerLayerWeights>,
    pub(crate) dflash: Option<GlimmerDFlashWeights>,
    pub(crate) abl4_slot: CuDevicePtr,
    pub(crate) abl4_active: bool,
    pub(crate) abl4_scale: f32,
    pub(crate) adapter_identity: AdapterIdentityHash,
    pub(crate) kv_slab: CuDevicePtr,
    pub(crate) kv_slab_bytes: usize,
    pub(crate) swa_ring_cells: u32,
    pub(crate) swa_cell_bytes: usize,
    pub(crate) global_kv_format: HybridKvFormat,
    pub(crate) global_cell_bytes: usize,
    pub(crate) near_kv_cells: usize,
    pub(crate) farkv_chunk_cells: usize,
    pub(crate) max_ctx_cells: usize,
    pub(crate) df_ring_cap: u32,
    pub(crate) df_cell_bytes: usize,
    pub(crate) seqs: [GlimmerSeqState<'a>; GLIMMER_MAX_BATCH],
    pub(crate) scratch: GlimmerScratch<'a>,
    pub(crate) decode_graphs: HashMap<TargetDecodeGraphKey, CapturedGraph<'a>>,
    pub(crate) seen_decode_keys: std::collections::HashSet<TargetDecodeGraphKey>,
    pub(crate) dflash_graphs: HashMap<DFlashDraftGraphKey, CapturedGraph<'a>>,
    pub(crate) vision_cache: VisionMediaCache,
    pub(crate) vision_state: Option<crate::muse_glimmer::vision::MuseGlimmerVisionState<'a>>,
    pub(crate) profile: MuseGlimmerPhaseProfile,
}

struct VramAllocGuard<'a>(&'a CudaRuntime, CuDevicePtr);

impl<'a> VramAllocGuard<'a> {
    fn new(rt: &'a CudaRuntime, bytes: usize) -> Result<Self, ModelError> {
        Ok(Self(rt, rt.alloc_bytes(bytes)?))
    }

    fn ptr(&self) -> CuDevicePtr {
        self.1
    }

    fn disarm(mut self) -> CuDevicePtr {
        let p = self.1;
        self.1 = 0;
        p
    }
}

impl Drop for VramAllocGuard<'_> {
    fn drop(&mut self) {
        if self.1 != 0 {
            let _ = self.0.blocking_sync_compute();
            let _ = self.0.blocking_sync_copy();
            let _ = self.0.free_bytes(self.1);
        }
    }
}

unsafe impl Send for MuseGlimmerModel<'_> {}
unsafe impl Sync for MuseGlimmerModel<'_> {}

fn read_direct_into_slice(
    ring: &mut DirectUringReader,
    df: &DirectFile,
    file_offset: u64,
    dst: &mut [u8],
) -> Result<(), ModelError> {
    if dst.is_empty() {
        return Ok(());
    }
    let a = DIRECT_IO_ALIGN;
    let chunk_cap = 32 << 20;
    let mut stage = HostMmapBuffer::alloc(chunk_cap + 2 * a, 0)?;
    let flen = df
        .file_len()
        .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
    let mut done = 0usize;
    while done < dst.len() {
        let cur_off = file_offset + done as u64;
        let aligned_off = (cur_off / (a as u64)) * (a as u64);
        let head_pad = (cur_off - aligned_off) as usize;
        let rem = dst.len() - done;
        let take = rem.min(chunk_cap);
        let raw_need = ((cur_off + take as u64).min(flen) - aligned_off) as usize;
        let got = unsafe {
            ring.read_fd_direct_into_raw(df, aligned_off, stage.as_mut_ptr(), stage.len(), raw_need)
        }
        .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
        if head_pad + take > got {
            return Err(ModelError::InvalidConfig(
                "short direct read loading tensor".to_string(),
            ));
        }
        dst[done..done + take].copy_from_slice(&stage.as_slice()[head_pad..head_pad + take]);
        done += take;
    }
    Ok(())
}

fn read_small_tensor_direct(
    ring: &mut DirectUringReader,
    basalt: &BasaltFile,
    part_files: &mut HashMap<u8, DirectFile>,
    name: &str,
) -> Result<Vec<u8>, ModelError> {
    let loc = basalt.tensor_disk_location(name)?;
    if let std::collections::hash_map::Entry::Vacant(e) = part_files.entry(loc.part) {
        let df = DirectFile::open_readonly(&loc.part_path)
            .map_err(|err| ModelError::InvalidConfig(err.to_string()))?;
        e.insert(df);
    }
    let df = part_files.get(&loc.part).unwrap();
    let mut out = vec![0u8; loc.byte_len as usize];
    read_direct_into_slice(ring, df, loc.file_offset, &mut out)?;
    Ok(out)
}

fn read_f32_scalar_direct(
    ring: &mut DirectUringReader,
    basalt: &BasaltFile,
    part_files: &mut HashMap<u8, DirectFile>,
    name: &str,
) -> Result<f32, ModelError> {
    let raw = read_small_tensor_direct(ring, basalt, part_files, name)?;
    if raw.len() != 4 {
        return Err(ModelError::ShapeMismatch(format!(
            "{name} expected 4B F32 scalar, got {}",
            raw.len()
        )));
    }
    let v = f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
    if !v.is_finite() {
        return Err(ModelError::InvalidConfig(format!(
            "{name} scalar is non-finite"
        )));
    }
    Ok(v)
}

fn read_bf16_vec_as_f32_direct(
    ring: &mut DirectUringReader,
    basalt: &BasaltFile,
    part_files: &mut HashMap<u8, DirectFile>,
    name: &str,
    expected_elems: usize,
    centered: bool,
) -> Result<Vec<f32>, ModelError> {
    let raw = read_small_tensor_direct(ring, basalt, part_files, name)?;
    if raw.len() != expected_elems * 2 {
        return Err(ModelError::ShapeMismatch(format!(
            "{name} expected {}B BF16, got {}B",
            expected_elems * 2,
            raw.len()
        )));
    }
    Ok(raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| {
            let v = bf16_to_f32(u16::from_le_bytes(c));
            if centered { 1.0 + v } else { v }
        })
        .collect())
}

impl<'a> MuseGlimmerModel<'a> {
    pub fn open(
        rt: &'a CudaRuntime,
        kernels: &'a KernelLibrary<'a>,
        gemm: &'a NvrtcGemmBackend<'a>,
        path: &Path,
        opts: MuseGlimmerLoadOptions,
    ) -> Result<Self, ModelError> {
        let t0 = Instant::now();
        rt.bind_current_thread()?;
        let basalt = BasaltFile::open(path)?;
        let cfg = MuseGlimmerConfig::from_basalt(path, &basalt)?;
        let max_supported_vocab = GLIMMER_MAX_LOGPROB_CHUNKS * GLIMMER_LOGPROB_CHUNK;
        if cfg.vocab_size > max_supported_vocab {
            return Err(ModelError::InvalidConfig(format!(
                "vocab_size {} exceeds max supported {}",
                cfg.vocab_size, max_supported_vocab
            )));
        }
        let global_kv_format = match opts.kv_dtype {
            DType::F16 | DType::Bf16 => HybridKvFormat::Fp16,
            _ => HybridKvFormat::NvFp4,
        };
        let eff_kv_dtype = match global_kv_format {
            HybridKvFormat::Fp16 => DType::F16,
            HybridKvFormat::NvFp4 | HybridKvFormat::Int8 => DType::NvFp4,
        };
        let model_cfg = ModelConfig::from_muse_glimmer(cfg.model_id.clone(), &cfg, eff_kv_dtype);
        let gl_kernels = GlimmerKernels::load(rt, opts.nvrtc_cache_dir.as_deref())?;

        let mut ring = DirectUringReader::new(16, 64 << 10)
            .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
        let mut part_files: HashMap<u8, DirectFile> = HashMap::new();
        let emb_loc = basalt.tensor_disk_location("token_embd.weight")?;
        let emb_expected = nvfp4_planes_bytes(cfg.vocab_rows as u32, cfg.hidden_size as u32);
        if (emb_loc.byte_len as usize) != emb_expected {
            return Err(ModelError::ShapeMismatch(format!(
                "token_embd.weight expected {emb_expected}B, got {}B",
                emb_loc.byte_len
            )));
        }
        if let std::collections::hash_map::Entry::Vacant(e) = part_files.entry(emb_loc.part) {
            let df = DirectFile::open_readonly(&emb_loc.part_path)
                .map_err(|err| ModelError::InvalidConfig(err.to_string()))?;
            e.insert(df);
        }
        let mut emb_host = HostMmapBuffer::alloc(align_up(emb_expected, DIRECT_IO_ALIGN), 0)?;
        read_direct_into_slice(
            &mut ring,
            part_files.get(&emb_loc.part).unwrap(),
            emb_loc.file_offset,
            &mut emb_host.as_mut_slice()[..emb_expected],
        )?;
        let embed_scale =
            read_f32_scalar_direct(&mut ring, &basalt, &mut part_files, "token_embd.scale")?;
        let embed_pinned = PinnedHostMmap::register_existing_mapped(rt, emb_host)?;
        let embed_dev_ptr = embed_pinned.dev_ptr().ok_or_else(|| {
            ModelError::InvalidConfig("token_embd mapped device pointer missing".to_string())
        })?;

        let mut planner = DensePlanner::new();
        let (out_off, out_meta) = planner.plan_matrix(&basalt, "output.weight")?;
        let out_scale =
            read_f32_scalar_direct(&mut ring, &basalt, &mut part_files, "output.scale")?;

        struct PlannedLayer {
            qgkv_off: usize,
            qgkv_scale: f32,
            o_off: usize,
            o_scale: f32,
            gate_off: usize,
            gate_scale: f32,
            up_off: usize,
            up_scale: f32,
            down_off: usize,
            down_scale: f32,
        }
        let mut planned_layers = Vec::with_capacity(cfg.block_count);
        for l in 0..cfg.block_count {
            let pfx = format!("blk.{l}");
            let (qgkv_off, _) = planner.plan_matrix(&basalt, &format!("{pfx}.attn_qgkv.weight"))?;
            let qgkv_scale = read_f32_scalar_direct(
                &mut ring,
                &basalt,
                &mut part_files,
                &format!("{pfx}.attn_qgkv.scale"),
            )?;
            let (o_off, _) = planner.plan_matrix(&basalt, &format!("{pfx}.attn_output.weight"))?;
            let o_scale = read_f32_scalar_direct(
                &mut ring,
                &basalt,
                &mut part_files,
                &format!("{pfx}.attn_output.scale"),
            )?;
            let (gate_off, _) = planner.plan_matrix(&basalt, &format!("{pfx}.ffn_gate.weight"))?;
            let gate_scale = read_f32_scalar_direct(
                &mut ring,
                &basalt,
                &mut part_files,
                &format!("{pfx}.ffn_gate.scale"),
            )?;
            let (up_off, _) = planner.plan_matrix(&basalt, &format!("{pfx}.ffn_up.weight"))?;
            let up_scale = read_f32_scalar_direct(
                &mut ring,
                &basalt,
                &mut part_files,
                &format!("{pfx}.ffn_up.scale"),
            )?;
            let (down_off, _) = planner.plan_matrix(&basalt, &format!("{pfx}.ffn_down.weight"))?;
            let down_scale = read_f32_scalar_direct(
                &mut ring,
                &basalt,
                &mut part_files,
                &format!("{pfx}.ffn_down.scale"),
            )?;
            planned_layers.push(PlannedLayer {
                qgkv_off,
                qgkv_scale,
                o_off,
                o_scale,
                gate_off,
                gate_scale,
                up_off,
                up_scale,
                down_off,
                down_scale,
            });
        }

        struct PlannedDFlashLayer {
            q_off: usize,
            q_scale: f32,
            k_off: usize,
            k_scale: f32,
            v_off: usize,
            v_scale: f32,
            o_off: usize,
            o_scale: f32,
            gate_off: usize,
            gate_scale: f32,
            up_off: usize,
            up_scale: f32,
            down_off: usize,
            down_scale: f32,
            conv_a_off: usize,
            conv_f_off: usize,
        }
        struct PlannedDFlash {
            fc: Vec<(usize, f32)>,
            sel_h_off: usize,
            pred_off: usize,
            succ_off: usize,
            layers: Vec<PlannedDFlashLayer>,
        }

        let planned_df = if let Some(ref dfc) = cfg.dflash {
            let mut fc = Vec::with_capacity(dfc.target_layer_ids.len());
            for j in 0..dfc.target_layer_ids.len() {
                let (off, _) = planner.plan_matrix(&basalt, &format!("dflash.fc.{j}.weight"))?;
                let sc = read_f32_scalar_direct(
                    &mut ring,
                    &basalt,
                    &mut part_files,
                    &format!("dflash.fc.{j}.scale"),
                )?;
                fc.push((off, sc));
            }
            let (sel_h_off, _) = planner.plan_matrix(&basalt, "dflash.selector.hidden.weight")?;
            let (pred_off, _) = planner.plan_matrix(&basalt, "dflash.selector.pred")?;
            let (succ_off, _) = planner.plan_matrix(&basalt, "dflash.selector.succ")?;
            let mut df_layers = Vec::with_capacity(dfc.block_count);
            for dl in 0..dfc.block_count {
                let pfx = format!("dflash.blk.{dl}");
                let (q_off, _) = planner.plan_matrix(&basalt, &format!("{pfx}.attn_q.weight"))?;
                let q_scale = read_f32_scalar_direct(
                    &mut ring,
                    &basalt,
                    &mut part_files,
                    &format!("{pfx}.attn_q.scale"),
                )?;
                let (k_off, _) = planner.plan_matrix(&basalt, &format!("{pfx}.attn_k.weight"))?;
                let k_scale = read_f32_scalar_direct(
                    &mut ring,
                    &basalt,
                    &mut part_files,
                    &format!("{pfx}.attn_k.scale"),
                )?;
                let (v_off, _) = planner.plan_matrix(&basalt, &format!("{pfx}.attn_v.weight"))?;
                let v_scale = read_f32_scalar_direct(
                    &mut ring,
                    &basalt,
                    &mut part_files,
                    &format!("{pfx}.attn_v.scale"),
                )?;
                let (o_off, _) =
                    planner.plan_matrix(&basalt, &format!("{pfx}.attn_output.weight"))?;
                let o_scale = read_f32_scalar_direct(
                    &mut ring,
                    &basalt,
                    &mut part_files,
                    &format!("{pfx}.attn_output.scale"),
                )?;
                let (gate_off, _) =
                    planner.plan_matrix(&basalt, &format!("{pfx}.ffn_gate.weight"))?;
                let gate_scale = read_f32_scalar_direct(
                    &mut ring,
                    &basalt,
                    &mut part_files,
                    &format!("{pfx}.ffn_gate.scale"),
                )?;
                let (up_off, _) = planner.plan_matrix(&basalt, &format!("{pfx}.ffn_up.weight"))?;
                let up_scale = read_f32_scalar_direct(
                    &mut ring,
                    &basalt,
                    &mut part_files,
                    &format!("{pfx}.ffn_up.scale"),
                )?;
                let (down_off, _) =
                    planner.plan_matrix(&basalt, &format!("{pfx}.ffn_down.weight"))?;
                let down_scale = read_f32_scalar_direct(
                    &mut ring,
                    &basalt,
                    &mut part_files,
                    &format!("{pfx}.ffn_down.scale"),
                )?;
                let (conv_a_off, _) =
                    planner.plan_matrix(&basalt, &format!("{pfx}.attn_conv.weight"))?;
                let (conv_f_off, _) =
                    planner.plan_matrix(&basalt, &format!("{pfx}.ffn_conv.weight"))?;
                df_layers.push(PlannedDFlashLayer {
                    q_off,
                    q_scale,
                    k_off,
                    k_scale,
                    v_off,
                    v_scale,
                    o_off,
                    o_scale,
                    gate_off,
                    gate_scale,
                    up_off,
                    up_scale,
                    down_off,
                    down_scale,
                    conv_a_off,
                    conv_f_off,
                });
            }
            Some(PlannedDFlash {
                fc,
                sel_h_off,
                pred_off,
                succ_off,
                layers: df_layers,
            })
        } else {
            None
        };

        let dense_slab_bytes = align_up(planner.cursor.max(TENSOR_ALIGN), TENSOR_ALIGN);
        let dense_slab_guard = VramAllocGuard::new(rt, dense_slab_bytes)?;
        let dense_slab = dense_slab_guard.ptr();
        let uploaded_dense_bytes =
            upload_dense_slab_from_basalt(rt, &basalt, &planner, dense_slab)?;

        let mut norms_host: Vec<u8> = Vec::new();
        let mut push_f32_vec = |vals: &[f32]| -> usize {
            let off = align_up(norms_host.len(), TENSOR_ALIGN);
            norms_host.resize(off, 0);
            for &v in vals {
                norms_host.extend_from_slice(&v.to_le_bytes());
            }
            off
        };

        let e = cfg.hidden_size;
        let out_norm_vec = read_bf16_vec_as_f32_direct(
            &mut ring,
            &basalt,
            &mut part_files,
            "output_norm.weight",
            e,
            false,
        )?;
        let out_norm_off = push_f32_vec(&out_norm_vec);

        let mut layer_norm_offs = Vec::with_capacity(cfg.block_count);
        for l in 0..cfg.block_count {
            let pfx = format!("blk.{l}");
            let an = read_bf16_vec_as_f32_direct(
                &mut ring,
                &basalt,
                &mut part_files,
                &format!("{pfx}.attn_norm.weight"),
                e,
                true,
            )?;
            let pan = read_bf16_vec_as_f32_direct(
                &mut ring,
                &basalt,
                &mut part_files,
                &format!("{pfx}.post_attention_norm.weight"),
                e,
                true,
            )?;
            let fnw = read_bf16_vec_as_f32_direct(
                &mut ring,
                &basalt,
                &mut part_files,
                &format!("{pfx}.ffn_norm.weight"),
                e,
                true,
            )?;
            let pfw = read_bf16_vec_as_f32_direct(
                &mut ring,
                &basalt,
                &mut part_files,
                &format!("{pfx}.post_ffw_norm.weight"),
                e,
                true,
            )?;
            layer_norm_offs.push((
                push_f32_vec(&an),
                push_f32_vec(&pan),
                push_f32_vec(&fnw),
                push_f32_vec(&pfw),
            ));
        }

        let df_norm_offs = if let Some(ref dfc) = cfg.dflash {
            let hn = read_bf16_vec_as_f32_direct(
                &mut ring,
                &basalt,
                &mut part_files,
                "dflash.hidden_norm.weight",
                e,
                false,
            )?;
            let dn = read_bf16_vec_as_f32_direct(
                &mut ring,
                &basalt,
                &mut part_files,
                "dflash.norm.weight",
                e,
                false,
            )?;
            let mut mask_vec = vec![0.0f32; e];
            nvfp4_dequant_row_f32(
                &embed_pinned.as_slice()[..emb_expected],
                cfg.vocab_rows,
                e,
                (dfc.mask_token_id as usize).min(cfg.vocab_rows.saturating_sub(1)),
                embed_scale,
                &mut mask_vec,
            );
            let hn_off = push_f32_vec(&hn);
            let dn_off = push_f32_vec(&dn);
            let mask_off = push_f32_vec(&mask_vec);
            let mut dl_offs = Vec::with_capacity(dfc.block_count);
            for dl in 0..dfc.block_count {
                let pfx = format!("dflash.blk.{dl}");
                let an = read_bf16_vec_as_f32_direct(
                    &mut ring,
                    &basalt,
                    &mut part_files,
                    &format!("{pfx}.attn_norm.weight"),
                    e,
                    false,
                )?;
                let ffn = read_bf16_vec_as_f32_direct(
                    &mut ring,
                    &basalt,
                    &mut part_files,
                    &format!("{pfx}.post_attention_norm.weight"),
                    e,
                    false,
                )?;
                let qn = read_bf16_vec_as_f32_direct(
                    &mut ring,
                    &basalt,
                    &mut part_files,
                    &format!("{pfx}.attn_q_norm.weight"),
                    dfc.head_dim,
                    false,
                )?;
                let kn = read_bf16_vec_as_f32_direct(
                    &mut ring,
                    &basalt,
                    &mut part_files,
                    &format!("{pfx}.attn_k_norm.weight"),
                    dfc.head_dim,
                    false,
                )?;
                let ba = read_bf16_vec_as_f32_direct(
                    &mut ring,
                    &basalt,
                    &mut part_files,
                    &format!("{pfx}.attn_conv.base"),
                    4 * e,
                    false,
                )?;
                let bf = read_bf16_vec_as_f32_direct(
                    &mut ring,
                    &basalt,
                    &mut part_files,
                    &format!("{pfx}.ffn_conv.base"),
                    4 * e,
                    false,
                )?;
                dl_offs.push((
                    push_f32_vec(&an),
                    push_f32_vec(&ffn),
                    push_f32_vec(&qn),
                    push_f32_vec(&kn),
                    push_f32_vec(&ba),
                    push_f32_vec(&bf),
                ));
            }
            Some((hn_off, dn_off, mask_off, dl_offs))
        } else {
            None
        };

        drop(part_files);

        let norms_bytes = align_up(norms_host.len().max(TENSOR_ALIGN), TENSOR_ALIGN);
        norms_host.resize(norms_bytes, 0);
        let norms_slab_guard = VramAllocGuard::new(rt, norms_bytes)?;
        let norms_slab = norms_slab_guard.ptr();
        rt.copy_htod_async(norms_slab, &norms_host, rt.compute_stream)?;

        let output = NvFp4WeightGpu {
            w_ptr: dense_slab + out_off as u64,
            scale: out_scale,
            rows: out_meta.rows,
            cols: out_meta.cols,
        };
        let output_norm = norms_slab + out_norm_off as u64;

        let qd = cfg.q_dim();
        let qg = cfg.qgkv_rows();
        let f_dim = cfg.feed_forward_length;
        let mut swa_count = 0usize;
        let mut global_count = 0usize;
        let mut layers = Vec::with_capacity(cfg.block_count);
        for (l, pl) in planned_layers.iter().enumerate() {
            let (an_off, pan_off, fn_off, pfw_off) = layer_norm_offs[l];
            let is_swa = cfg.is_swa_layer(l);
            let (swa_kv_idx, global_kv_idx) = if is_swa {
                let idx = swa_count;
                swa_count += 1;
                (Some(idx), None)
            } else {
                let idx = global_count;
                global_count += 1;
                (None, Some(idx))
            };
            layers.push(GlimmerLayerWeights {
                attn_norm: norms_slab + an_off as u64,
                post_attn_norm: norms_slab + pan_off as u64,
                ffn_norm: norms_slab + fn_off as u64,
                post_ffw_norm: norms_slab + pfw_off as u64,
                qgkv: NvFp4WeightGpu {
                    w_ptr: dense_slab + pl.qgkv_off as u64,
                    scale: pl.qgkv_scale,
                    rows: qg,
                    cols: e,
                },
                attn_output: NvFp4WeightGpu {
                    w_ptr: dense_slab + pl.o_off as u64,
                    scale: pl.o_scale,
                    rows: e,
                    cols: qd,
                },
                ffn_gate: NvFp4WeightGpu {
                    w_ptr: dense_slab + pl.gate_off as u64,
                    scale: pl.gate_scale,
                    rows: f_dim,
                    cols: e,
                },
                ffn_up: NvFp4WeightGpu {
                    w_ptr: dense_slab + pl.up_off as u64,
                    scale: pl.up_scale,
                    rows: f_dim,
                    cols: e,
                },
                ffn_down: NvFp4WeightGpu {
                    w_ptr: dense_slab + pl.down_off as u64,
                    scale: pl.down_scale,
                    rows: e,
                    cols: f_dim,
                },
                is_swa,
                swa_kv_idx,
                global_kv_idx,
            });
        }

        let dflash = match (&cfg.dflash, planned_df, df_norm_offs) {
            (Some(dfc), Some(pdf), Some((hn_off, dn_off, mask_off, dl_offs))) => {
                let fc = pdf
                    .fc
                    .iter()
                    .map(|&(off, scale)| NvFp4WeightGpu {
                        w_ptr: dense_slab + off as u64,
                        scale,
                        rows: e,
                        cols: e,
                    })
                    .collect();
                let df_qd = dfc.head_count * dfc.head_dim;
                let df_kd = dfc.head_count_kv * dfc.head_dim;
                let df_f = dfc.feed_forward_length;
                let mut df_layers = Vec::with_capacity(dfc.block_count);
                for (dl, pdl) in pdf.layers.iter().enumerate() {
                    let (an_o, fn_o, qn_o, kn_o, ba_o, bf_o) = dl_offs[dl];
                    df_layers.push(GlimmerDFlashLayerWeights {
                        attn_norm: norms_slab + an_o as u64,
                        ffn_norm: norms_slab + fn_o as u64,
                        q_norm: norms_slab + qn_o as u64,
                        k_norm: norms_slab + kn_o as u64,
                        base_a: norms_slab + ba_o as u64,
                        base_f: norms_slab + bf_o as u64,
                        conv_a: dense_slab + pdl.conv_a_off as u64,
                        conv_f: dense_slab + pdl.conv_f_off as u64,
                        attn_q: NvFp4WeightGpu {
                            w_ptr: dense_slab + pdl.q_off as u64,
                            scale: pdl.q_scale,
                            rows: df_qd,
                            cols: e,
                        },
                        attn_k: NvFp4WeightGpu {
                            w_ptr: dense_slab + pdl.k_off as u64,
                            scale: pdl.k_scale,
                            rows: df_kd,
                            cols: e,
                        },
                        attn_v: NvFp4WeightGpu {
                            w_ptr: dense_slab + pdl.v_off as u64,
                            scale: pdl.v_scale,
                            rows: df_kd,
                            cols: e,
                        },
                        attn_output: NvFp4WeightGpu {
                            w_ptr: dense_slab + pdl.o_off as u64,
                            scale: pdl.o_scale,
                            rows: e,
                            cols: df_qd,
                        },
                        ffn_gate: NvFp4WeightGpu {
                            w_ptr: dense_slab + pdl.gate_off as u64,
                            scale: pdl.gate_scale,
                            rows: df_f,
                            cols: e,
                        },
                        ffn_up: NvFp4WeightGpu {
                            w_ptr: dense_slab + pdl.up_off as u64,
                            scale: pdl.up_scale,
                            rows: df_f,
                            cols: e,
                        },
                        ffn_down: NvFp4WeightGpu {
                            w_ptr: dense_slab + pdl.down_off as u64,
                            scale: pdl.down_scale,
                            rows: e,
                            cols: df_f,
                        },
                    });
                }
                Some(GlimmerDFlashWeights {
                    cfg: dfc.clone(),
                    fc,
                    hidden_norm: norms_slab + hn_off as u64,
                    norm: norms_slab + dn_off as u64,
                    mask_embed: norms_slab + mask_off as u64,
                    sel_h: dense_slab + pdf.sel_h_off as u64,
                    pred: dense_slab + pdf.pred_off as u64,
                    succ: dense_slab + pdf.succ_off as u64,
                    layers: df_layers,
                })
            }
            _ => None,
        };

        let abl4_slot_guard = VramAllocGuard::new(rt, GLIMMER_ABL4_SLOT_BYTES)?;

        let max_ctx_cells = opts.ctx_size.clamp(64, cfg.context_length.max(64));
        let farkv_chunk_cells = opts
            .farkv_chunk_cells
            .unwrap_or(GLIMMER_DEFAULT_FARKV_CHUNK_CELLS)
            .clamp(16, max_ctx_cells);
        let default_near = max_ctx_cells.min(GLIMMER_DEFAULT_NEAR_KV_CELLS);
        let near_kv_cells = match opts.near_kv_cells {
            Some(n) => n.max(farkv_chunk_cells + 16).min(max_ctx_cells),
            None => default_near
                .max(farkv_chunk_cells + GLIMMER_PREFILL_CHUNK.min(max_ctx_cells / 2).max(16))
                .min(max_ctx_cells),
        };

        let swa_ring_cells =
            hybrid_swa_ring_cells(cfg.sliding_window as u32, GLIMMER_PREFILL_CHUNK as u32);
        let swa_cell_bytes = hybrid_kv_cell_bytes(
            HybridKvFormat::Fp16,
            cfg.num_kv_heads as u32,
            cfg.head_dim as u32,
        );
        let global_cell_bytes = hybrid_kv_cell_bytes(
            global_kv_format,
            cfg.num_kv_heads as u32,
            cfg.head_dim as u32,
        );
        let (df_ring_cap, df_cell_bytes, df_layer_cnt) = if let Some(ref dfc) = cfg.dflash {
            (
                hybrid_swa_ring_cells(dfc.sliding_window as u32, GLIMMER_PREFILL_CHUNK as u32),
                dfc.head_count_kv * dfc.head_dim * 2,
                dfc.block_count,
            )
        } else {
            (0u32, 0usize, 0usize)
        };

        let mut kv_cursor = 0usize;
        let mut plan_kv = |bytes: usize| -> usize {
            let off = align_up(kv_cursor, TENSOR_ALIGN);
            kv_cursor = off + bytes.max(TENSOR_ALIGN);
            off
        };
        let swa_plane_bytes = (swa_ring_cells as usize) * swa_cell_bytes;
        let global_near_plane_bytes = near_kv_cells * global_cell_bytes;
        let df_plane_bytes = (df_ring_cap as usize) * df_cell_bytes;

        let mut seq_offs = Vec::with_capacity(GLIMMER_MAX_BATCH);
        for _ in 0..GLIMMER_MAX_BATCH {
            let mut swa_k_offs = Vec::with_capacity(swa_count);
            let mut swa_v_offs = Vec::with_capacity(swa_count);
            for _ in 0..swa_count {
                swa_k_offs.push(plan_kv(swa_plane_bytes));
                swa_v_offs.push(plan_kv(swa_plane_bytes));
            }
            let mut gk_offs = Vec::with_capacity(global_count);
            let mut gv_offs = Vec::with_capacity(global_count);
            for _ in 0..global_count {
                gk_offs.push(plan_kv(global_near_plane_bytes));
                gv_offs.push(plan_kv(global_near_plane_bytes));
            }
            let mut dk_offs = Vec::with_capacity(df_layer_cnt);
            let mut dv_offs = Vec::with_capacity(df_layer_cnt);
            for _ in 0..df_layer_cnt {
                dk_offs.push(plan_kv(df_plane_bytes));
                dv_offs.push(plan_kv(df_plane_bytes));
            }
            seq_offs.push((swa_k_offs, swa_v_offs, gk_offs, gv_offs, dk_offs, dv_offs));
        }
        let kv_slab_bytes = align_up(kv_cursor.max(TENSOR_ALIGN), TENSOR_ALIGN);
        let kv_slab_guard = VramAllocGuard::new(rt, kv_slab_bytes)?;
        let kv_slab = kv_slab_guard.ptr();
        rt.memset_async(kv_slab, 0, kv_slab_bytes, rt.compute_stream)?;

        let build_seq = |idx: usize| -> GlimmerSeqState<'a> {
            let (ref sk, ref sv, ref gk, ref gv, ref dk, ref dv) = seq_offs[idx];
            GlimmerSeqState {
                seq_len: 0,
                swa_k: sk.iter().map(|&o| kv_slab + o as u64).collect(),
                swa_v: sv.iter().map(|&o| kv_slab + o as u64).collect(),
                global_near_k: gk.iter().map(|&o| kv_slab + o as u64).collect(),
                global_near_v: gv.iter().map(|&o| kv_slab + o as u64).collect(),
                global_near_base_pos: 0,
                far_chunks: Vec::new(),
                df_k: dk.iter().map(|&o| kv_slab + o as u64).collect(),
                df_v: dv.iter().map(|&o| kv_slab + o as u64).collect(),
                df_min_pos: 0,
                df_end_pos: 0,
                pending_tree: None,
                pending_commit: None,
                lookahead: None,
                token_history: Vec::new(),
                last_linear_row_off: 0,
                last_linear_tokens: Vec::new(),
                swa_max_written: 0,
                df_max_written: 0,
            }
        };
        let seqs = [build_seq(0), build_seq(1)];

        let scratch = alloc_glimmer_scratch(rt, &cfg, farkv_chunk_cells * global_cell_bytes)?;
        let dense_slab = dense_slab_guard.disarm();
        let norms_slab = norms_slab_guard.disarm();
        let abl4_slot = abl4_slot_guard.disarm();
        let kv_slab = kv_slab_guard.disarm();

        let mut model = Self {
            rt,
            kernels,
            gemm,
            gl_kernels,
            basalt,
            model_path: path.to_path_buf(),
            cfg,
            model_cfg,
            nvrtc_cache_dir: opts.nvrtc_cache_dir,
            embed_pinned,
            embed_dev_ptr,
            embed_scale,
            dense_slab,
            dense_slab_bytes,
            norms_slab,
            output_norm,
            output,
            layers,
            dflash,
            abl4_slot,
            abl4_active: false,
            abl4_scale: 1.0,
            adapter_identity: compute_adapter_identity_hash(None, 0.0, None, 0.0),
            kv_slab,
            kv_slab_bytes,
            swa_ring_cells,
            swa_cell_bytes,
            global_kv_format,
            global_cell_bytes,
            near_kv_cells,
            farkv_chunk_cells,
            max_ctx_cells,
            df_ring_cap,
            df_cell_bytes,
            seqs,
            scratch,
            decode_graphs: HashMap::new(),
            seen_decode_keys: std::collections::HashSet::new(),
            dflash_graphs: HashMap::new(),
            vision_cache: VisionMediaCache::default(),
            vision_state: None,
            profile: MuseGlimmerPhaseProfile::default(),
        };

        if let Some((ref abl, sc)) = opts.abl4 {
            model.swap_abl4(Some(abl), sc)?;
        } else {
            model.swap_abl4(None, 0.0)?;
        }
        {
            let mut kv_ptrs_host =
                Vec::with_capacity(GLIMMER_MAX_BATCH * model.layers.len() * 2 * 8);
            for slot in 0..GLIMMER_MAX_BATCH {
                for lw in &model.layers {
                    let (kp, vp) = if lw.is_swa {
                        let idx = lw.swa_kv_idx.unwrap();
                        (model.seqs[slot].swa_k[idx], model.seqs[slot].swa_v[idx])
                    } else {
                        let idx = lw.global_kv_idx.unwrap();
                        (
                            model.seqs[slot].global_near_k[idx],
                            model.seqs[slot].global_near_v[idx],
                        )
                    };
                    kv_ptrs_host.extend_from_slice(&kp.to_le_bytes());
                    kv_ptrs_host.extend_from_slice(&vp.to_le_bytes());
                }
            }
            let is_swa_host: Vec<u8> = model.layers.iter().map(|lw| u8::from(lw.is_swa)).collect();
            if !kv_ptrs_host.is_empty() {
                rt.copy_htod_async(model.scratch.d_kv_ptrs, &kv_ptrs_host, rt.compute_stream)?;
            }
            if !is_swa_host.is_empty() {
                rt.copy_htod_async(
                    model.scratch.d_layer_is_swa,
                    &is_swa_host,
                    rt.compute_stream,
                )?;
            }
        }
        rt.blocking_sync_compute()?;

        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let load_bytes = uploaded_dense_bytes + (emb_expected as u64) + (norms_bytes as u64);
        let load_gb_s = if load_ms > 0.0 {
            (load_bytes as f64) / (load_ms * 1e6)
        } else {
            0.0
        };
        model.profile.load_ms = load_ms;
        model.profile.load_gb_s = load_gb_s;
        model.profile.load_bytes = load_bytes;
        model.profile.dense_vram_bytes = dense_slab_bytes + norms_bytes + GLIMMER_ABL4_SLOT_BYTES;
        model.profile.pinned_embed_bytes = emb_expected;
        model.profile.kv_vram_bytes = kv_slab_bytes;
        model.profile.scratch_vram_bytes = model.scratch.slab_bytes;

        Ok(model)
    }

    pub fn config(&self) -> &ModelConfig {
        &self.model_cfg
    }

    pub fn model_path(&self) -> &Path {
        &self.model_path
    }

    pub fn nvrtc_cache_dir(&self) -> Option<&Path> {
        self.nvrtc_cache_dir.as_deref()
    }

    pub fn pinned_embed_bytes(&self) -> usize {
        self.embed_pinned.len()
    }

    pub fn dense_vram_bytes(&self) -> usize {
        self.dense_slab_bytes
    }

    pub fn kv_vram_bytes(&self) -> usize {
        self.kv_slab_bytes
    }

    pub fn glimmer_config(&self) -> &MuseGlimmerConfig {
        &self.cfg
    }

    pub fn phase_profile(&self) -> MuseGlimmerPhaseProfile {
        self.profile.clone()
    }

    pub fn reset_phase_profile(&mut self) {
        self.profile.prefill_ns = 0;
        self.profile.decode_ns = 0;
        self.profile.dflash_draft_ns = 0;
        self.profile.vision_ns = 0;
    }

    pub fn has_dflash(&self) -> bool {
        self.dflash.is_some()
    }

    pub fn dflash_max_depth(&self) -> usize {
        self.dflash
            .as_ref()
            .map(|d| d.cfg.block_size.saturating_sub(1))
            .unwrap_or(0)
    }

    pub fn has_vision(&self) -> bool {
        self.cfg.vision.is_some() && self.basalt.tensor("v.patch_embd").is_some()
    }

    pub fn patch_token_id(&self) -> u32 {
        self.cfg.patch_token_id
    }

    pub fn glimmer_kernels(&self) -> &GlimmerKernels<'a> {
        &self.gl_kernels
    }

    pub fn seq_len(&self, slot: usize) -> usize {
        self.seqs.get(slot).map(|s| s.seq_len).unwrap_or(0)
    }

    pub fn far_kv_chunk_count(&self, slot: usize) -> usize {
        self.seqs.get(slot).map(|s| s.far_chunks.len()).unwrap_or(0)
    }

    pub fn near_kv_base_pos(&self, slot: usize) -> usize {
        self.seqs
            .get(slot)
            .map(|s| s.global_near_base_pos)
            .unwrap_or(0)
    }

    pub(crate) fn clear_spec_state(&mut self, slot: usize) {
        if let Some(s) = self.seqs.get_mut(slot) {
            s.pending_tree = None;
            s.pending_commit = None;
            s.lookahead = None;
            s.df_end_pos = s.df_end_pos.min(s.seq_len);
            s.df_min_pos = s.df_min_pos.min(s.df_end_pos);
        }
    }

    pub(crate) fn swa_ring_wrapped_for(&self, slot: usize, target_len: usize) -> bool {
        if target_len == 0 || self.swa_ring_cells == 0 || !self.layers.iter().any(|l| l.is_swa) {
            return false;
        }
        let s = &self.seqs[slot];
        let old_written = s.seq_len.max(s.swa_max_written);
        old_written.saturating_sub(self.swa_ring_cells as usize)
            > target_len.saturating_sub(self.cfg.sliding_window)
    }

    pub fn can_reuse_prefix(&self, slot: usize, target_len: usize) -> bool {
        if slot >= GLIMMER_MAX_BATCH || target_len > self.seqs[slot].seq_len {
            return false;
        }
        if target_len == 0 {
            return true;
        }
        target_len >= self.seqs[slot].global_near_base_pos
            && !self.swa_ring_wrapped_for(slot, target_len)
    }

    pub fn reset_seq(&mut self, slot: usize) -> Result<(), ModelError> {
        if slot >= GLIMMER_MAX_BATCH {
            return Err(ModelError::InvalidConfig(format!(
                "invalid sequence slot {slot}"
            )));
        }
        let s = &mut self.seqs[slot];
        s.seq_len = 0;
        s.global_near_base_pos = 0;
        s.far_chunks.clear();
        s.df_min_pos = 0;
        s.df_end_pos = 0;
        s.pending_tree = None;
        s.pending_commit = None;
        s.lookahead = None;
        s.token_history.clear();
        s.last_linear_row_off = 0;
        s.last_linear_tokens.clear();
        s.swa_max_written = 0;
        s.df_max_written = 0;
        Ok(())
    }

    pub fn truncate_seq(&mut self, slot: usize, target_len: usize) -> Result<(), ModelError> {
        if slot >= GLIMMER_MAX_BATCH {
            return Err(ModelError::InvalidConfig(format!(
                "invalid sequence slot {slot}"
            )));
        }
        if target_len == 0 {
            return self.reset_seq(slot);
        }
        self.clear_spec_state(slot);
        let old_seq_len = self.seqs[slot].seq_len;
        if target_len > old_seq_len {
            return Err(ModelError::InvalidConfig(format!(
                "truncate_seq target {target_len} > seq_len {old_seq_len}"
            )));
        }
        if target_len < self.seqs[slot].global_near_base_pos {
            let _ = self.reset_seq(slot);
            return Err(ModelError::InvalidConfig(format!(
                "truncate_seq target {target_len} < global_near_base_pos",
            )));
        }
        if self.swa_ring_wrapped_for(slot, target_len) {
            let _ = self.reset_seq(slot);
            return Err(ModelError::InvalidConfig(format!(
                "truncate_seq target {target_len} invalidated by wrapped SWA ring (old_seq_len={old_seq_len})"
            )));
        }
        let df_cap = self.df_ring_cap as usize;
        let s = &mut self.seqs[slot];
        s.swa_max_written = s.swa_max_written.max(old_seq_len);
        s.seq_len = target_len;
        let old_df_written = s.df_max_written.max(s.df_end_pos);
        let surviving_df_min = s.df_min_pos.max(old_df_written.saturating_sub(df_cap));
        let clamped_df_end = s.df_end_pos.min(target_len);
        if df_cap == 0 || target_len <= surviving_df_min || clamped_df_end < target_len {
            s.df_min_pos = 0;
            s.df_end_pos = 0;
        } else {
            s.df_min_pos = surviving_df_min;
            s.df_end_pos = clamped_df_end;
        }
        s.df_max_written = old_df_written;
        if s.token_history.len() >= target_len {
            s.token_history.truncate(target_len);
        } else {
            s.token_history.clear();
        }
        Ok(())
    }

    pub fn copy_seq_prefix(
        &mut self,
        src_slot: usize,
        dst_slot: usize,
        prefix_len: usize,
    ) -> Result<(), ModelError> {
        if src_slot >= GLIMMER_MAX_BATCH || dst_slot >= GLIMMER_MAX_BATCH {
            return Err(ModelError::InvalidConfig(
                "invalid slot in copy_seq_prefix".to_string(),
            ));
        }
        if src_slot == dst_slot {
            return self.truncate_seq(dst_slot, prefix_len);
        }
        if prefix_len == 0 {
            return self.reset_seq(dst_slot);
        }
        if prefix_len > self.seqs[src_slot].seq_len {
            return Err(ModelError::InvalidConfig(format!(
                "copy_seq_prefix len {prefix_len} > src seq_len {}",
                self.seqs[src_slot].seq_len
            )));
        }
        if self.swa_ring_wrapped_for(src_slot, prefix_len) {
            return Err(ModelError::InvalidConfig(format!(
                "copy_seq_prefix len {prefix_len} invalidated by wrapped SWA ring on slot {src_slot}"
            )));
        }
        self.rt.bind_current_thread()?;
        let st = self.rt.compute_stream;

        let src_swa_written = self.seqs[src_slot]
            .swa_max_written
            .max(self.seqs[src_slot].seq_len);
        let swa_copy_cells = src_swa_written.min(self.swa_ring_cells as usize);
        let swa_bytes = swa_copy_cells * self.swa_cell_bytes;
        if swa_bytes > 0 {
            for idx in 0..self.seqs[src_slot].swa_k.len() {
                let sk = self.seqs[src_slot].swa_k[idx];
                let dk = self.seqs[dst_slot].swa_k[idx];
                let sv = self.seqs[src_slot].swa_v[idx];
                let dv = self.seqs[dst_slot].swa_v[idx];
                unsafe {
                    check_cu((self.rt.api.cu_memcpy_dtod_async)(dk, sk, swa_bytes, st))?;
                    check_cu((self.rt.api.cu_memcpy_dtod_async)(dv, sv, swa_bytes, st))?;
                }
            }
        }

        let near_base = self.seqs[src_slot].global_near_base_pos;
        let near_cells = prefix_len.saturating_sub(near_base);
        if near_cells > 0 {
            let nbytes = near_cells * self.global_cell_bytes;
            for idx in 0..self.seqs[src_slot].global_near_k.len() {
                let sk = self.seqs[src_slot].global_near_k[idx];
                let dk = self.seqs[dst_slot].global_near_k[idx];
                let sv = self.seqs[src_slot].global_near_v[idx];
                let dv = self.seqs[dst_slot].global_near_v[idx];
                unsafe {
                    check_cu((self.rt.api.cu_memcpy_dtod_async)(dk, sk, nbytes, st))?;
                    check_cu((self.rt.api.cu_memcpy_dtod_async)(dv, sv, nbytes, st))?;
                }
            }
        }

        let mut cloned_far = Vec::with_capacity(self.seqs[src_slot].far_chunks.len());
        for fc in &self.seqs[src_slot].far_chunks {
            if (fc.kv_base_pos as usize) >= prefix_len {
                break;
            }
            let keep_cells =
                (fc.num_cells as usize).min(prefix_len - (fc.kv_base_pos as usize)) as u32;
            let mut dup = PinnedHostMmap::alloc_and_register(self.rt, fc.buf.len(), 0)?;
            dup.as_mut_slice().copy_from_slice(fc.buf.as_slice());
            cloned_far.push(FarKvPinnedChunk {
                kv_base_pos: fc.kv_base_pos,
                num_cells: keep_cells,
                layer_plane_bytes: fc.layer_plane_bytes,
                buf: dup,
            });
        }

        if self.df_ring_cap > 0 && self.df_cell_bytes > 0 {
            let df_bytes = (self.df_ring_cap as usize) * self.df_cell_bytes;
            for idx in 0..self.seqs[src_slot].df_k.len() {
                let sk = self.seqs[src_slot].df_k[idx];
                let dk = self.seqs[dst_slot].df_k[idx];
                let sv = self.seqs[src_slot].df_v[idx];
                let dv = self.seqs[dst_slot].df_v[idx];
                unsafe {
                    check_cu((self.rt.api.cu_memcpy_dtod_async)(dk, sk, df_bytes, st))?;
                    check_cu((self.rt.api.cu_memcpy_dtod_async)(dv, sv, df_bytes, st))?;
                }
            }
        }
        self.rt.blocking_sync_compute()?;

        let src_df_min = self.seqs[src_slot].df_min_pos;
        let src_df_end = self.seqs[src_slot].df_end_pos;
        let src_df_written = self.seqs[src_slot].df_max_written.max(src_df_end);
        let src_swa_written = self.seqs[src_slot]
            .swa_max_written
            .max(self.seqs[src_slot].seq_len);
        let df_cap = self.df_ring_cap as usize;
        let surviving_df_min = src_df_min.max(src_df_written.saturating_sub(df_cap));
        let clamped_df_end = src_df_end.min(prefix_len);
        let (dst_df_min, dst_df_end) =
            if df_cap == 0 || prefix_len <= surviving_df_min || clamped_df_end < prefix_len {
                (0, 0)
            } else {
                (surviving_df_min, clamped_df_end)
            };
        let prefix_hist = if self.seqs[src_slot].token_history.len() >= prefix_len {
            self.seqs[src_slot].token_history[..prefix_len].to_vec()
        } else {
            Vec::new()
        };
        let dst = &mut self.seqs[dst_slot];
        dst.seq_len = prefix_len;
        dst.global_near_base_pos = near_base.min(prefix_len);
        dst.far_chunks = cloned_far;
        dst.df_min_pos = dst_df_min;
        dst.df_end_pos = dst_df_end;
        dst.df_max_written = src_df_written;
        dst.swa_max_written = src_swa_written;
        dst.pending_tree = None;
        dst.pending_commit = None;
        dst.lookahead = None;
        dst.last_linear_row_off = 0;
        dst.last_linear_tokens.clear();
        dst.token_history = prefix_hist;
        Ok(())
    }

    pub(crate) fn ensure_near_kv_room(
        &mut self,
        slot: usize,
        incoming_tokens: usize,
    ) -> Result<(), ModelError> {
        if slot >= GLIMMER_MAX_BATCH || incoming_tokens == 0 {
            return Ok(());
        }
        let mut live_end = self.seqs[slot]
            .lookahead
            .as_ref()
            .map(|la| la.kv_end_pos.max(self.seqs[slot].seq_len))
            .unwrap_or(self.seqs[slot].seq_len);
        let target_end = live_end.saturating_add(incoming_tokens);
        if target_end > self.max_ctx_cells {
            return Err(ModelError::InvalidConfig(format!(
                "sequence length {target_end} exceeds context {}",
                self.max_ctx_cells
            )));
        }
        let num_global = self.seqs[slot].global_near_k.len();
        if num_global == 0 {
            return Ok(());
        }
        while live_end + incoming_tokens > self.seqs[slot].global_near_base_pos + self.near_kv_cells
        {
            let cur_committed_near = self.seqs[slot]
                .seq_len
                .saturating_sub(self.seqs[slot].global_near_base_pos);
            let spill_cells = self.farkv_chunk_cells.min(cur_committed_near);
            if spill_cells == 0 {
                if self.seqs[slot].lookahead.is_some() {
                    self.clear_spec_state(slot);
                    live_end = self.seqs[slot].seq_len;
                    continue;
                }
                return Err(ModelError::InvalidConfig(format!(
                    "incoming_tokens {incoming_tokens} exceeds near_kv_cells {} with 0 committed spillable cells",
                    self.near_kv_cells
                )));
            }
            let cur_live_near = live_end.saturating_sub(self.seqs[slot].global_near_base_pos);
            let layer_plane_bytes = align_up(spill_cells * self.global_cell_bytes, TENSOR_ALIGN);
            let total_chunk_bytes = align_up(num_global * 2 * layer_plane_bytes, DIRECT_IO_ALIGN);
            let mut pinned = PinnedHostMmap::alloc_and_register(self.rt, total_chunk_bytes, 0)?;
            let copy_bytes = spill_cells * self.global_cell_bytes;
            let st = self.rt.compute_stream;
            let copy_res = (|| -> Result<(), ModelError> {
                for gl in 0..num_global {
                    let k_off = (gl * 2) * layer_plane_bytes;
                    let v_off = k_off + layer_plane_bytes;
                    let k_dev = self.seqs[slot].global_near_k[gl];
                    let v_dev = self.seqs[slot].global_near_v[gl];
                    unsafe {
                        self.rt.copy_dtoh_async_raw(
                            pinned.as_mut_ptr().add(k_off) as *mut c_void,
                            k_dev,
                            copy_bytes,
                            st,
                        )?;
                        self.rt.copy_dtoh_async_raw(
                            pinned.as_mut_ptr().add(v_off) as *mut c_void,
                            v_dev,
                            copy_bytes,
                            st,
                        )?;
                    }
                }
                self.rt.blocking_sync_compute()?;
                Ok(())
            })();
            if let Err(err) = copy_res {
                let _ = self.rt.blocking_sync_compute();
                return Err(err);
            }

            let remain_cells = cur_live_near - spill_cells;
            if remain_cells > 0 {
                let rem_bytes = remain_cells * self.global_cell_bytes;
                let src_byte_off = (spill_cells * self.global_cell_bytes) as u64;
                let tmp_stage = self.scratch.d_gemm_scratch;
                for gl in 0..num_global {
                    let k_dev = self.seqs[slot].global_near_k[gl];
                    let v_dev = self.seqs[slot].global_near_v[gl];
                    let mut moved = 0usize;
                    while moved < rem_bytes {
                        let step = (rem_bytes - moved).min(self.scratch.gemm_scratch_bytes);
                        unsafe {
                            check_cu((self.rt.api.cu_memcpy_dtod_async)(
                                tmp_stage,
                                k_dev + src_byte_off + moved as u64,
                                step,
                                st,
                            ))?;
                            check_cu((self.rt.api.cu_memcpy_dtod_async)(
                                k_dev + moved as u64,
                                tmp_stage,
                                step,
                                st,
                            ))?;
                            check_cu((self.rt.api.cu_memcpy_dtod_async)(
                                tmp_stage,
                                v_dev + src_byte_off + moved as u64,
                                step,
                                st,
                            ))?;
                            check_cu((self.rt.api.cu_memcpy_dtod_async)(
                                v_dev + moved as u64,
                                tmp_stage,
                                step,
                                st,
                            ))?;
                        }
                        moved += step;
                    }
                }
                self.rt.blocking_sync_compute()?;
            }

            let base_pos = self.seqs[slot].global_near_base_pos as u32;
            self.seqs[slot].far_chunks.push(FarKvPinnedChunk {
                kv_base_pos: base_pos,
                num_cells: spill_cells as u32,
                layer_plane_bytes,
                buf: pinned,
            });
            self.seqs[slot].global_near_base_pos += spill_cells;
        }
        Ok(())
    }

    pub fn swap_abl4(&mut self, abl: Option<&Abl4File>, scale: f32) -> Result<(), ModelError> {
        self.rt.bind_current_thread()?;
        let prev_active = self.abl4_active;
        match abl {
            None => {
                self.abl4_active = false;
                self.abl4_scale = 0.0;
                let hdr = Abl4VramHeader {
                    hidden_size: self.cfg.hidden_size as u32,
                    num_layers: 0,
                    max_rank: 0,
                    scale: 0.0,
                };
                let raw = unsafe {
                    std::slice::from_raw_parts(
                        &hdr as *const Abl4VramHeader as *const u8,
                        std::mem::size_of::<Abl4VramHeader>(),
                    )
                };
                self.rt
                    .copy_htod_async(self.abl4_slot, raw, self.rt.compute_stream)?;
                self.adapter_identity = compute_adapter_identity_hash(None, 0.0, None, 0.0);
            }
            Some(af) => {
                if af.header.hidden_size != self.cfg.hidden_size {
                    return Err(ModelError::ShapeMismatch(format!(
                        "abl4 hidden_size {} != {}",
                        af.header.hidden_size, self.cfg.hidden_size
                    )));
                }
                let h = af.header.hidden_size;
                let kmax = af.header.max_rank;
                let nl = af.header.num_layers;
                let layer_stride = 4 + (2 * kmax * kmax + h * kmax) * 4;
                let total = 16 + nl * layer_stride;
                if total > GLIMMER_ABL4_SLOT_BYTES {
                    return Err(ModelError::InvalidConfig(format!(
                        "abl4 payload {total}B exceeds {}B slot",
                        GLIMMER_ABL4_SLOT_BYTES
                    )));
                }
                let mut buf = vec![0u8; total];
                let hdr = Abl4VramHeader {
                    hidden_size: h as u32,
                    num_layers: nl as u32,
                    max_rank: kmax as u32,
                    scale,
                };
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        &hdr as *const Abl4VramHeader as *const u8,
                        buf.as_mut_ptr(),
                        16,
                    );
                }
                for (idx, layer) in af.layers.iter().enumerate() {
                    let base = 16 + idx * layer_stride;
                    buf[base..base + 4].copy_from_slice(&(layer.rank as u32).to_le_bytes());
                    let mut off = base + 4;
                    for &v in &layer.attn_matrix {
                        buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
                        off += 4;
                    }
                    for &v in &layer.mlp_matrix {
                        buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
                        off += 4;
                    }
                    for &v in &layer.basis {
                        buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
                        off += 4;
                    }
                }
                self.rt
                    .copy_htod_async(self.abl4_slot, &buf, self.rt.compute_stream)?;
                self.abl4_active = true;
                self.abl4_scale = scale;
                self.adapter_identity = compute_adapter_identity_hash(Some(af), scale, None, 0.0);
            }
        }
        for slot in 0..GLIMMER_MAX_BATCH {
            self.clear_spec_state(slot);
        }
        if prev_active != self.abl4_active {
            self.decode_graphs.clear();
            self.seen_decode_keys.clear();
        }
        Ok(())
    }

    pub fn adapter_identity_hash(&self) -> AdapterIdentityHash {
        self.adapter_identity
    }
}

fn alloc_glimmer_scratch<'a>(
    rt: &'a CudaRuntime,
    cfg: &MuseGlimmerConfig,
    stage_cap_bytes: usize,
) -> Result<GlimmerScratch<'a>, ModelError> {
    let e = cfg.hidden_size;
    let f = cfg.feed_forward_length;
    let qd = cfg.q_dim();
    let kd = cfg.kv_dim();
    let qg = cfg.qgkv_rows();
    let v_rows = cfg.vocab_rows;
    let vs = cfg.vocab_size;
    let max_m = GLIMMER_PREFILL_CHUNK;
    let max_dec = GLIMMER_MAX_VERIFY_ROWS;

    let (df_max_rows, df_qd, df_kd, df_f, df_dyn, df_rank) = if let Some(ref dfc) = cfg.dflash {
        let groups = e / dfc.conv_group_size.max(1);
        (
            GLIMMER_MAX_BATCH * dfc.block_size,
            dfc.head_count * dfc.head_dim,
            dfc.head_count_kv * dfc.head_dim,
            dfc.feed_forward_length,
            4 * groups,
            dfc.selector_rank,
        )
    } else {
        (GLIMMER_MAX_BATCH * 16, qd, kd, f, 256, 64)
    };

    let max_n = v_rows.max(f).max(qg).max(e).max(df_f).max(df_qd);
    let max_k = f.max(e).max(qd).max(df_f).max(df_qd);
    let gemm_scratch_bytes = nvfp4_prefill_scratch_bytes(max_m as u32, max_k as u32)
        .max(nvfp4_decode_scratch_bytes(
            (df_max_rows.max(max_dec)) as u32,
            max_n as u32,
            max_k as u32,
        ))
        .max(16 << 20);
    let attn_scratch_bytes = hybrid_decode_attn_scratch_bytes(
        max_dec as u32,
        cfg.num_q_heads as u32,
        cfg.head_dim as u32,
        512,
    );
    let (acc_o_bytes, acc_ml_bytes) =
        hybrid_attn_accum_bytes(max_m as u32, cfg.num_q_heads as u32, cfg.head_dim as u32);
    let num_chunks = vs
        .div_ceil(GLIMMER_LOGPROB_CHUNK)
        .clamp(1, GLIMMER_MAX_LOGPROB_CHUNKS);
    let eff_stage_cap = align_up(stage_cap_bytes.max(64 << 10), TENSOR_ALIGN);

    let mut cur = 0usize;
    let mut take = |bytes: usize| -> usize {
        let off = align_up(cur, TENSOR_ALIGN);
        cur = off + bytes.max(TENSOR_ALIGN);
        off
    };

    let o_tokens = take(max_m * 4);
    let o_positions = take(max_m * 4);
    let o_skip_mask = take(max_m);
    let o_banned = take(GLIMMER_MAX_BATCH * 16 * 4);
    let o_x = take(max_m * e * 4);
    let o_act = take(max_m * e * 4);
    let o_qgkv = take(max_m * qg * 4);
    let o_q = take(max_m * qd * 4);
    let o_k = take(max_m * kd * 4);
    let o_v = take(max_m * kd * 4);
    let o_attn_out = take(max_m * qd * 4);
    let o_tmp = take(max_m * e * 4);
    let o_ffn_gate = take(max_m * f * 4);
    let o_ffn_up = take(max_m * f * 4);
    let o_ffn_act = take(max_m * f * 4);
    let o_mlp = take(max_m * e * 4);
    let o_dacc = take(max_m * e * 4);
    let o_dtmp = take(max_m * e * 4);
    let o_hraw = take(df_max_rows.max(max_dec) * v_rows * 4);
    let o_logits = take(max_dec * vs * 4);
    let o_gemm = take(gemm_scratch_bytes);
    let o_attn = take(attn_scratch_bytes);
    let o_acc_o = take(acc_o_bytes);
    let o_acc_ml = take(acc_ml_bytes);
    let o_gp_max = take(max_dec * num_chunks * 4);
    let o_gp_sum = take(max_dec * num_chunks * 4);
    let o_gp_id = take(max_dec * num_chunks * 4);
    let o_g_ids = take(max_dec * 4);
    let o_g_pmax = take(max_dec * 4);
    let o_stage_k0 = take(eff_stage_cap);
    let o_stage_k1 = take(eff_stage_cap);
    let o_stage_v0 = take(eff_stage_cap);
    let o_stage_v1 = take(eff_stage_cap);

    let o_df_anc = take(GLIMMER_MAX_BATCH * 4);
    let o_df_pos0 = take(GLIMMER_MAX_BATCH * 4);
    let o_df_min = take(GLIMMER_MAX_BATCH * 4);
    let o_df_pos = take(df_max_rows * 4);
    let o_df_x = take(df_max_rows * e * 4);
    let o_df_xn = take(max_m.max(df_max_rows) * e * 4);
    let o_df_xn_bf16 = take(max_dec.max(df_max_rows) * e * 2);
    let o_df_dyn = take(df_max_rows * df_dyn * 4);
    let o_df_bh = take(df_max_rows * e * 4);
    let o_df_bq = take(df_max_rows * df_qd * 4);
    let o_df_bk = take(max_m.max(df_max_rows) * df_kd * 4);
    let o_df_bv = take(max_m.max(df_max_rows) * df_kd * 4);
    let o_df_bq_prep = take(df_max_rows * df_qd * 4);
    let o_df_battn = take(df_max_rows * df_qd * 4);
    let o_df_tmp = take(df_max_rows * e * 4);
    let o_df_ffn_act = take(df_max_rows * df_f * 4);
    let o_df_dnorm_bf16 = take(df_max_rows * e * 2);
    let o_df_sel_h = take(df_max_rows * df_rank * 4);
    let o_df_tpm = take(df_max_rows * num_chunks * 4);
    let o_df_tps = take(df_max_rows * num_chunks * 4);
    let o_df_tpi = take(df_max_rows * num_chunks * 16 * 4);
    let o_df_tpv = take(df_max_rows * num_chunks * 16 * 4);
    let o_df_tids = take(df_max_rows * 16 * 4);
    let o_df_tlps = take(df_max_rows * 16 * 4);
    let o_df_oids = take(GLIMMER_MAX_BATCH * GLIMMER_MAX_VERIFY_ROWS * 4);
    let o_df_oconfs = take(GLIMMER_MAX_BATCH * GLIMMER_MAX_VERIFY_ROWS * 4);
    let o_tree_anc = take(GLIMMER_MAX_BATCH * GLIMMER_MAX_VERIFY_ROWS * 16);
    let o_tree_w0 = take(64);
    let o_df_tree_pairs = take(32 * 16 * 16 * 4);
    let o_df_tree_out = take(std::mem::size_of::<GlDraftTreeOutHost>());
    let o_kv_ptrs = take(GLIMMER_MAX_BATCH * cfg.block_count.max(1) * 2 * 8);
    let o_layer_is_swa = take(cfg.block_count.max(1));

    let slab_bytes = align_up(cur, TENSOR_ALIGN);
    let slab = rt.alloc_bytes(slab_bytes)?;
    let io_bytes = align_up(std::mem::size_of::<GlimmerHostIoPage>(), DIRECT_IO_ALIGN);
    let host_io = match PinnedHostMmap::alloc_and_register(rt, io_bytes, 0) {
        Ok(h) => h,
        Err(err) => {
            let _ = rt.free_bytes(slab);
            return Err(ModelError::Cuda(err));
        }
    };
    let logits_host_bytes = align_up((max_dec * vs * 4).max(max_m * e * 4), DIRECT_IO_ALIGN);
    let host_logits = match PinnedHostMmap::alloc_and_register(rt, logits_host_bytes, 0) {
        Ok(h) => h,
        Err(err) => {
            drop(host_io);
            let _ = rt.free_bytes(slab);
            return Err(ModelError::Cuda(err));
        }
    };

    Ok(GlimmerScratch {
        slab,
        slab_bytes,
        d_tokens: slab + o_tokens as u64,
        d_positions: slab + o_positions as u64,
        d_skip_mask: slab + o_skip_mask as u64,
        d_banned: slab + o_banned as u64,
        d_x: slab + o_x as u64,
        d_act: slab + o_act as u64,
        d_qgkv: slab + o_qgkv as u64,
        d_q: slab + o_q as u64,
        d_k: slab + o_k as u64,
        d_v: slab + o_v as u64,
        d_attn_out: slab + o_attn_out as u64,
        d_tmp: slab + o_tmp as u64,
        d_ffn_gate: slab + o_ffn_gate as u64,
        d_ffn_up: slab + o_ffn_up as u64,
        d_ffn_act: slab + o_ffn_act as u64,
        d_mlp: slab + o_mlp as u64,
        d_dacc: slab + o_dacc as u64,
        d_dtmp: slab + o_dtmp as u64,
        d_hraw: slab + o_hraw as u64,
        d_logits: slab + o_logits as u64,
        d_gemm_scratch: slab + o_gemm as u64,
        gemm_scratch_bytes,
        d_attn_scratch: slab + o_attn as u64,
        attn_scratch_bytes,
        d_acc_o: slab + o_acc_o as u64,
        d_acc_ml: slab + o_acc_ml as u64,
        d_greedy_part_max: slab + o_gp_max as u64,
        d_greedy_part_sum: slab + o_gp_sum as u64,
        d_greedy_part_id: slab + o_gp_id as u64,
        d_greedy_ids: slab + o_g_ids as u64,
        d_greedy_pmax: slab + o_g_pmax as u64,
        stage_k: [slab + o_stage_k0 as u64, slab + o_stage_k1 as u64],
        stage_v: [slab + o_stage_v0 as u64, slab + o_stage_v1 as u64],
        stage_cap_bytes: eff_stage_cap,
        df_anchors_dev: slab + o_df_anc as u64,
        df_pos0_dev: slab + o_df_pos0 as u64,
        df_min_pos_dev: slab + o_df_min as u64,
        df_positions_dev: slab + o_df_pos as u64,
        df_x: slab + o_df_x as u64,
        df_xn: slab + o_df_xn as u64,
        df_xn_bf16: slab + o_df_xn_bf16 as u64,
        df_dyn: slab + o_df_dyn as u64,
        df_bh: slab + o_df_bh as u64,
        df_bq: slab + o_df_bq as u64,
        df_bk: slab + o_df_bk as u64,
        df_bv: slab + o_df_bv as u64,
        df_bq_prep: slab + o_df_bq_prep as u64,
        df_battn: slab + o_df_battn as u64,
        df_tmp: slab + o_df_tmp as u64,
        df_ffn_act: slab + o_df_ffn_act as u64,
        df_draft_norm_bf16: slab + o_df_dnorm_bf16 as u64,
        df_sel_h: slab + o_df_sel_h as u64,
        df_top_part_max: slab + o_df_tpm as u64,
        df_top_part_sum: slab + o_df_tps as u64,
        df_top_part_ids: slab + o_df_tpi as u64,
        df_top_part_vals: slab + o_df_tpv as u64,
        df_top_ids: slab + o_df_tids as u64,
        df_top_lps: slab + o_df_tlps as u64,
        df_out_ids: slab + o_df_oids as u64,
        df_out_confs: slab + o_df_oconfs as u64,
        d_tree_anc: slab + o_tree_anc as u64,
        d_tree_w0: slab + o_tree_w0 as u64,
        d_df_tree_pairs: slab + o_df_tree_pairs as u64,
        d_df_tree_out: slab + o_df_tree_out as u64,
        d_kv_ptrs: slab + o_kv_ptrs as u64,
        d_layer_is_swa: slab + o_layer_is_swa as u64,
        host_io,
        host_logits,
    })
}

impl Drop for MuseGlimmerModel<'_> {
    fn drop(&mut self) {
        let _ = self.rt.bind_current_thread();
        let _ = self.rt.blocking_sync_compute();
        let _ = self.rt.blocking_sync_copy();
        self.vision_state = None;
        self.decode_graphs.clear();
        self.dflash_graphs.clear();
        let _ = self.rt.free_bytes(self.scratch.slab);
        let _ = self.rt.free_bytes(self.kv_slab);
        let _ = self.rt.free_bytes(self.abl4_slot);
        let _ = self.rt.free_bytes(self.norms_slab);
        let _ = self.rt.free_bytes(self.dense_slab);
    }
}
