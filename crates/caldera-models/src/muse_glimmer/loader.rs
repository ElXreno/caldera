use crate::backend::{
    GpuTimestampProfile, ModelGpuPhaseBreakdown, ModelProfileDetail, ModelRooflineStats,
    ModelTopology, ModelVHeadStats, PosEncodingKind,
};
use crate::common::adapters::{AdapterIdentityHash, compute_adapter_identity_hash};
use crate::common::arena_host::{DensePlanner, upload_dense_slab_from_basalt};
use crate::common::io::DirectWeightReader;
use crate::common::vision::{VisionEmbeddingCache, VisionMediaCache};
use crate::common::{TENSOR_ALIGN, align_up};
use crate::embedder::NvrtcGemmRef;
use crate::muse_glimmer::tree_kernels::{
    GL_DRAFT_TREE_OUT_BYTES, GL_DRAFT_TREE_OUT_WORDS, GlDraftTreeOutHost,
};
use crate::muse_glimmer::{
    GLIMMER_ABL4_SLOT_BYTES, GLIMMER_DEFAULT_FARKV_CHUNK_CELLS, GLIMMER_DEFAULT_NEAR_KV_CELLS,
    GLIMMER_LOGPROB_CHUNK, GLIMMER_MAX_BATCH, GLIMMER_MAX_LOGPROB_CHUNKS, GLIMMER_MAX_VERIFY_ROWS,
    GLIMMER_PREFILL_CHUNK, GlimmerKernels, MuseGlimmerConfig, MuseGlimmerDFlashConfig,
    nvfp4_dequant_row_f32,
};
use crate::{ModelConfig, ModelError};
use caldera_cuda::{
    Abl4VramHeader, ArenaOwnerId, BrokeredVmmArena, CapturedGraph, CuDevicePtr, CuStream,
    CudaError, CudaRuntime, CudaRuntimeRef, FarKvHostSpan, GpuBuffer, HybridKvFormat,
    KernelLibrary, NvrtcGemmBackend, PinnedHostMmap, VRAM_BROKER_SLAB_BYTES, VramBroker,
    WarmRamBundle, hybrid_attn_accum_bytes, hybrid_decode_attn_scratch_bytes, hybrid_kv_cell_bytes,
    hybrid_swa_ring_cells, nvfp4_decode_scratch_bytes, nvfp4_planes_bytes,
    nvfp4_prefill_scratch_bytes,
};
use caldera_formats::{Abl4File, BasaltFile};
use caldera_hal::{BrokerClientId, DType, EvictionTier, HostMemoryBroker};
use caldera_io::{DIRECT_IO_ALIGN, SharedUringDiskFallback};
use caldera_kv::{KvSlotKind, KvSlotSchema, RunningStateRegion, RunningStateSchema};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

pub trait KernelLibraryRef {
    fn into_kernels_arc(self) -> Arc<KernelLibrary>;
}

impl KernelLibraryRef for Arc<KernelLibrary> {
    fn into_kernels_arc(self) -> Arc<KernelLibrary> {
        self
    }
}

impl KernelLibraryRef for &Arc<KernelLibrary> {
    fn into_kernels_arc(self) -> Arc<KernelLibrary> {
        Arc::clone(self)
    }
}

impl KernelLibraryRef for &&Arc<KernelLibrary> {
    fn into_kernels_arc(self) -> Arc<KernelLibrary> {
        Arc::clone(self)
    }
}

#[derive(Clone)]
pub struct MuseGlimmerLoadOptions {
    pub ctx_size: usize,
    pub near_kv_cells: Option<usize>,
    pub farkv_chunk_cells: Option<usize>,
    pub nvrtc_cache_dir: Option<PathBuf>,
    pub abl4: Option<(Abl4File, f32)>,
    pub kv_dtype: DType,
    pub vram_broker: Option<Arc<VramBroker>>,
    pub shared_uring: Option<Arc<SharedUringDiskFallback>>,
    pub host_memory_broker: Option<Arc<HostMemoryBroker>>,
    pub elastic_kv_initial_slabs: Option<usize>,
}

impl fmt::Debug for MuseGlimmerLoadOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MuseGlimmerLoadOptions")
            .field("ctx_size", &self.ctx_size)
            .field("near_kv_cells", &self.near_kv_cells)
            .field("farkv_chunk_cells", &self.farkv_chunk_cells)
            .field("nvrtc_cache_dir", &self.nvrtc_cache_dir)
            .field("has_abl4", &self.abl4.is_some())
            .field("kv_dtype", &self.kv_dtype)
            .field("has_vram_broker", &self.vram_broker.is_some())
            .field("has_shared_uring", &self.shared_uring.is_some())
            .field("has_host_memory_broker", &self.host_memory_broker.is_some())
            .field("elastic_kv_initial_slabs", &self.elastic_kv_initial_slabs)
            .finish()
    }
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
            vram_broker: None,
            shared_uring: None,
            host_memory_broker: None,
            elastic_kv_initial_slabs: None,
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
    #[serde(default)]
    pub decode_k1_steps: u64,
    #[serde(default)]
    pub verify_steps: u64,
    #[serde(default)]
    pub draft_steps: u64,
    #[serde(default)]
    pub decode_gpu_bytes_total: u64,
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

pub struct FarKvPinnedChunk {
    pub kv_base_pos: u32,
    pub num_cells: u32,
    pub layer_plane_bytes: usize,
    pub buf: PinnedHostMmap,
}

impl FarKvPinnedChunk {
    pub fn layer_offsets(&self, global_layer_idx: usize) -> (usize, usize) {
        let k_off = (global_layer_idx * 2) * self.layer_plane_bytes;
        let v_off = k_off + self.layer_plane_bytes;
        (k_off, v_off)
    }

    pub fn layer_span(&self, global_layer_idx: usize, cell_bytes: usize) -> FarKvHostSpan {
        let (k_off, v_off) = self.layer_offsets(global_layer_idx);
        let bytes = self.buf.as_bytes();
        FarKvHostSpan {
            k_host: bytes[k_off..].as_ptr(),
            v_host: bytes[v_off..].as_ptr(),
            kv_base_pos: self.kv_base_pos,
            num_cells: self.num_cells,
            cell_bytes,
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

pub struct GlimmerSeqState {
    pub seq_len: usize,
    pub swa_k: Vec<CuDevicePtr>,
    pub swa_v: Vec<CuDevicePtr>,
    pub global_near_k: Vec<CuDevicePtr>,
    pub global_near_v: Vec<CuDevicePtr>,
    pub global_near_base_pos: usize,
    pub far_chunks: Vec<FarKvPinnedChunk>,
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
    pub(crate) last_draft_anchor: Option<u32>,
    pub(crate) last_draft_chain: Vec<u32>,
    pub(crate) spec_rng_state: u64,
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

pub(crate) const IO_OFF_TOKENS: usize = 0;
pub(crate) const IO_OFF_POSITIONS: usize = IO_OFF_TOKENS + GLIMMER_PREFILL_CHUNK * 4;
pub(crate) const IO_OFF_SKIP_MASK: usize = IO_OFF_POSITIONS + GLIMMER_PREFILL_CHUNK * 4;
pub(crate) const IO_OFF_BANNED: usize = IO_OFF_SKIP_MASK + GLIMMER_PREFILL_CHUNK;
pub(crate) const IO_OFF_GREEDY_IDS: usize = IO_OFF_BANNED + GLIMMER_MAX_BATCH * 16 * 4;
pub(crate) const IO_OFF_GREEDY_PMAX: usize = IO_OFF_GREEDY_IDS + GLIMMER_MAX_VERIFY_ROWS * 4;
pub(crate) const IO_OFF_DF_ANCHORS: usize = IO_OFF_GREEDY_PMAX + GLIMMER_MAX_VERIFY_ROWS * 4;
pub(crate) const IO_OFF_DF_POS0: usize = IO_OFF_DF_ANCHORS + 64;
pub(crate) const IO_OFF_DF_MIN_POS: usize = IO_OFF_DF_POS0 + 64;
pub(crate) const IO_OFF_DF_DRAFT_IDS: usize = IO_OFF_DF_MIN_POS + 64;
pub(crate) const IO_OFF_DF_DRAFT_CONFS: usize =
    IO_OFF_DF_DRAFT_IDS + GLIMMER_MAX_BATCH * GLIMMER_MAX_VERIFY_ROWS * 4;
pub(crate) const IO_OFF_TREE_ANC: usize =
    IO_OFF_DF_DRAFT_CONFS + GLIMMER_MAX_BATCH * GLIMMER_MAX_VERIFY_ROWS * 4;
pub(crate) const IO_OFF_TREE_W0: usize =
    IO_OFF_TREE_ANC + GLIMMER_MAX_BATCH * GLIMMER_MAX_VERIFY_ROWS * 16;
pub(crate) const IO_OFF_DF_TREE_OUT: usize = IO_OFF_TREE_W0 + 64;
pub(crate) const IO_PAGE_TOTAL_BYTES: usize = IO_OFF_DF_TREE_OUT + GL_DRAFT_TREE_OUT_BYTES + 64;

pub(crate) struct GlimmerScratch {
    pub slab_buf: GpuBuffer,
    pub slab_base: CuDevicePtr,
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
    pub host_io: PinnedHostMmap,
    pub host_logits: PinnedHostMmap,
}

impl GlimmerScratch {
    pub(crate) fn tokens_slice(&self) -> &[u32] {
        let base = IO_OFF_TOKENS / 4;
        &self.host_io.as_u32_slice()[base..base + GLIMMER_PREFILL_CHUNK]
    }

    pub(crate) fn tokens_mut(&mut self) -> &mut [u32] {
        let base = IO_OFF_TOKENS / 4;
        &mut self.host_io.as_u32_mut()[base..base + GLIMMER_PREFILL_CHUNK]
    }

    pub(crate) fn positions_mut(&mut self) -> &mut [u32] {
        let base = IO_OFF_POSITIONS / 4;
        &mut self.host_io.as_u32_mut()[base..base + GLIMMER_PREFILL_CHUNK]
    }

    pub(crate) fn skip_mask_mut(&mut self) -> &mut [u8] {
        &mut self.host_io.as_bytes_mut()[IO_OFF_SKIP_MASK..IO_OFF_SKIP_MASK + GLIMMER_PREFILL_CHUNK]
    }

    pub(crate) fn banned_mut(&mut self) -> &mut [u32] {
        let base = IO_OFF_BANNED / 4;
        &mut self.host_io.as_u32_mut()[base..base + GLIMMER_MAX_BATCH * 16]
    }

    pub(crate) fn greedy_ids_slice(&self) -> &[u32] {
        let base = IO_OFF_GREEDY_IDS / 4;
        &self.host_io.as_u32_slice()[base..base + GLIMMER_MAX_VERIFY_ROWS]
    }

    pub(crate) fn greedy_pmax_slice(&self) -> &[f32] {
        let base = IO_OFF_GREEDY_PMAX / 4;
        &self.host_io.as_f32_slice()[base..base + GLIMMER_MAX_VERIFY_ROWS]
    }

    pub(crate) fn df_anchors_mut(&mut self) -> &mut [u32] {
        let base = IO_OFF_DF_ANCHORS / 4;
        &mut self.host_io.as_u32_mut()[base..base + GLIMMER_MAX_BATCH]
    }

    pub(crate) fn df_pos0_mut(&mut self) -> &mut [u32] {
        let base = IO_OFF_DF_POS0 / 4;
        &mut self.host_io.as_u32_mut()[base..base + GLIMMER_MAX_BATCH]
    }

    pub(crate) fn df_min_pos_mut(&mut self) -> &mut [u32] {
        let base = IO_OFF_DF_MIN_POS / 4;
        &mut self.host_io.as_u32_mut()[base..base + GLIMMER_MAX_BATCH]
    }

    pub(crate) fn df_draft_ids_slice(&self) -> &[u32] {
        let base = IO_OFF_DF_DRAFT_IDS / 4;
        &self.host_io.as_u32_slice()[base..base + GLIMMER_MAX_BATCH * GLIMMER_MAX_VERIFY_ROWS]
    }

    pub(crate) fn df_draft_confs_slice(&self) -> &[f32] {
        let base = IO_OFF_DF_DRAFT_CONFS / 4;
        &self.host_io.as_f32_slice()[base..base + GLIMMER_MAX_BATCH * GLIMMER_MAX_VERIFY_ROWS]
    }

    pub(crate) fn tree_anc_mut(&mut self) -> &mut [u8] {
        let len = GLIMMER_MAX_BATCH * GLIMMER_MAX_VERIFY_ROWS * 16;
        &mut self.host_io.as_bytes_mut()[IO_OFF_TREE_ANC..IO_OFF_TREE_ANC + len]
    }

    pub(crate) fn tree_w0_mut(&mut self) -> &mut [u32] {
        let base = IO_OFF_TREE_W0 / 4;
        &mut self.host_io.as_u32_mut()[base..base + GLIMMER_MAX_BATCH]
    }

    pub(crate) fn read_df_tree_out(&self) -> GlDraftTreeOutHost {
        let base = IO_OFF_DF_TREE_OUT / 4;
        GlDraftTreeOutHost::from_u32_words(
            &self.host_io.as_u32_slice()[base..base + GL_DRAFT_TREE_OUT_WORDS],
        )
    }

    pub(crate) fn copy_tokens_htod(
        &self,
        rt: &CudaRuntime,
        elem_off: usize,
        count: usize,
        stream: CuStream,
    ) -> Result<(), CudaError> {
        rt.copy_htod_pinned_async(
            self.d_tokens,
            &self.host_io,
            IO_OFF_TOKENS + elem_off * 4,
            count * 4,
            stream,
        )
    }

    pub(crate) fn copy_positions_htod(
        &self,
        rt: &CudaRuntime,
        elem_off: usize,
        count: usize,
        stream: CuStream,
    ) -> Result<(), CudaError> {
        rt.copy_htod_pinned_async(
            self.d_positions,
            &self.host_io,
            IO_OFF_POSITIONS + elem_off * 4,
            count * 4,
            stream,
        )
    }

    pub(crate) fn copy_skip_mask_htod(
        &self,
        rt: &CudaRuntime,
        count: usize,
        stream: CuStream,
    ) -> Result<(), CudaError> {
        rt.copy_htod_pinned_async(
            self.d_skip_mask,
            &self.host_io,
            IO_OFF_SKIP_MASK,
            count,
            stream,
        )
    }

    pub(crate) fn copy_banned_htod(
        &self,
        rt: &CudaRuntime,
        words: usize,
        stream: CuStream,
    ) -> Result<(), CudaError> {
        rt.copy_htod_pinned_async(
            self.d_banned,
            &self.host_io,
            IO_OFF_BANNED,
            words * 4,
            stream,
        )
    }

    pub(crate) fn copy_tree_meta_htod(
        &self,
        rt: &CudaRuntime,
        stream: CuStream,
    ) -> Result<(), CudaError> {
        rt.copy_htod_pinned_async(
            self.d_tree_anc,
            &self.host_io,
            IO_OFF_TREE_ANC,
            GLIMMER_MAX_BATCH * GLIMMER_MAX_VERIFY_ROWS * 16,
            stream,
        )?;
        rt.copy_htod_pinned_async(
            self.d_tree_w0,
            &self.host_io,
            IO_OFF_TREE_W0,
            GLIMMER_MAX_BATCH * 4,
            stream,
        )
    }

    pub(crate) fn copy_greedy_dtoh(
        &mut self,
        rt: &CudaRuntime,
        rows: usize,
        stream: CuStream,
    ) -> Result<(), CudaError> {
        rt.copy_dtoh_pinned_async(
            &mut self.host_io,
            IO_OFF_GREEDY_IDS,
            self.d_greedy_ids,
            rows * 4,
            stream,
        )?;
        rt.copy_dtoh_pinned_async(
            &mut self.host_io,
            IO_OFF_GREEDY_PMAX,
            self.d_greedy_pmax,
            rows * 4,
            stream,
        )
    }

    pub(crate) fn copy_df_inputs_htod(
        &self,
        rt: &CudaRuntime,
        stream: CuStream,
    ) -> Result<(), CudaError> {
        rt.copy_htod_pinned_async(
            self.df_anchors_dev,
            &self.host_io,
            IO_OFF_DF_ANCHORS,
            4,
            stream,
        )?;
        rt.copy_htod_pinned_async(self.df_pos0_dev, &self.host_io, IO_OFF_DF_POS0, 4, stream)?;
        rt.copy_htod_pinned_async(
            self.df_min_pos_dev,
            &self.host_io,
            IO_OFF_DF_MIN_POS,
            4,
            stream,
        )
    }

    pub(crate) fn copy_df_outputs_dtoh(
        &mut self,
        rt: &CudaRuntime,
        eff_depth: usize,
        stream: CuStream,
    ) -> Result<(), CudaError> {
        rt.copy_dtoh_pinned_async(
            &mut self.host_io,
            IO_OFF_DF_DRAFT_IDS,
            self.df_out_ids,
            eff_depth * 4,
            stream,
        )?;
        rt.copy_dtoh_pinned_async(
            &mut self.host_io,
            IO_OFF_DF_DRAFT_CONFS,
            self.df_out_confs,
            eff_depth * 4,
            stream,
        )?;
        rt.copy_dtoh_pinned_async(
            &mut self.host_io,
            IO_OFF_DF_TREE_OUT,
            self.d_df_tree_out,
            GL_DRAFT_TREE_OUT_BYTES,
            stream,
        )
    }

    fn rebase_device_ptrs(&mut self, new_base: CuDevicePtr) {
        let old = self.slab_base;
        if old == new_base {
            return;
        }
        let reb = |p: &mut CuDevicePtr| {
            *p = (*p - old) + new_base;
        };
        reb(&mut self.d_tokens);
        reb(&mut self.d_positions);
        reb(&mut self.d_skip_mask);
        reb(&mut self.d_banned);
        reb(&mut self.d_x);
        reb(&mut self.d_act);
        reb(&mut self.d_qgkv);
        reb(&mut self.d_q);
        reb(&mut self.d_k);
        reb(&mut self.d_v);
        reb(&mut self.d_attn_out);
        reb(&mut self.d_tmp);
        reb(&mut self.d_ffn_gate);
        reb(&mut self.d_ffn_up);
        reb(&mut self.d_ffn_act);
        reb(&mut self.d_mlp);
        reb(&mut self.d_dacc);
        reb(&mut self.d_dtmp);
        reb(&mut self.d_hraw);
        reb(&mut self.d_logits);
        reb(&mut self.d_gemm_scratch);
        reb(&mut self.d_attn_scratch);
        reb(&mut self.d_acc_o);
        reb(&mut self.d_acc_ml);
        reb(&mut self.d_greedy_part_max);
        reb(&mut self.d_greedy_part_sum);
        reb(&mut self.d_greedy_part_id);
        reb(&mut self.d_greedy_ids);
        reb(&mut self.d_greedy_pmax);
        reb(&mut self.stage_k[0]);
        reb(&mut self.stage_k[1]);
        reb(&mut self.stage_v[0]);
        reb(&mut self.stage_v[1]);
        reb(&mut self.df_anchors_dev);
        reb(&mut self.df_pos0_dev);
        reb(&mut self.df_min_pos_dev);
        reb(&mut self.df_positions_dev);
        reb(&mut self.df_x);
        reb(&mut self.df_xn);
        reb(&mut self.df_xn_bf16);
        reb(&mut self.df_dyn);
        reb(&mut self.df_bh);
        reb(&mut self.df_bq);
        reb(&mut self.df_bk);
        reb(&mut self.df_bv);
        reb(&mut self.df_bq_prep);
        reb(&mut self.df_battn);
        reb(&mut self.df_tmp);
        reb(&mut self.df_ffn_act);
        reb(&mut self.df_draft_norm_bf16);
        reb(&mut self.df_sel_h);
        reb(&mut self.df_top_part_max);
        reb(&mut self.df_top_part_sum);
        reb(&mut self.df_top_part_ids);
        reb(&mut self.df_top_part_vals);
        reb(&mut self.df_top_ids);
        reb(&mut self.df_top_lps);
        reb(&mut self.df_out_ids);
        reb(&mut self.df_out_confs);
        reb(&mut self.d_tree_anc);
        reb(&mut self.d_tree_w0);
        reb(&mut self.d_df_tree_pairs);
        reb(&mut self.d_df_tree_out);
        reb(&mut self.d_kv_ptrs);
        reb(&mut self.d_layer_is_swa);
        self.slab_base = new_base;
    }

    pub(crate) fn release_device(&mut self, rt: &Arc<CudaRuntime>) {
        self.slab_buf = GpuBuffer::empty(rt);
    }

    pub(crate) fn realloc_device(&mut self, rt: &Arc<CudaRuntime>) -> Result<(), ModelError> {
        if !self.slab_buf.is_empty() {
            return Ok(());
        }
        let fresh = GpuBuffer::alloc(rt, self.slab_bytes)?;
        let new_base = fresh.dev_ptr();
        self.slab_buf = fresh;
        self.rebase_device_ptrs(new_base);
        Ok(())
    }
}

#[derive(Clone)]
pub(crate) struct KvRingLayout {
    pub rings_end_off: usize,
    pub swa_k_offs: [Vec<usize>; GLIMMER_MAX_BATCH],
    pub swa_v_offs: [Vec<usize>; GLIMMER_MAX_BATCH],
    pub df_k_offs: [Vec<usize>; GLIMMER_MAX_BATCH],
    pub df_v_offs: [Vec<usize>; GLIMMER_MAX_BATCH],
    pub global_count: usize,
}

pub(crate) fn near_cells_for_mapped_bytes(
    mapped_bytes: usize,
    rings_end_off: usize,
    num_global_planes: usize,
    global_cell_bytes: usize,
    configured_max_cells: usize,
) -> usize {
    if num_global_planes == 0 || global_cell_bytes == 0 {
        return configured_max_cells;
    }
    let avail = mapped_bytes.saturating_sub(rings_end_off);
    let per_plane = avail / num_global_planes;
    let usable = per_plane.saturating_sub(TENSOR_ALIGN);
    let raw_cells = usable / global_cell_bytes;
    if raw_cells >= configured_max_cells {
        configured_max_cells
    } else {
        (raw_cells & !15).max(raw_cells.min(16))
    }
}

pub(crate) fn kv_bytes_for_near_cells(
    rings_end_off: usize,
    num_global_planes: usize,
    global_cell_bytes: usize,
    cells_per_plane: usize,
) -> usize {
    let plane_stride = align_up(
        (cells_per_plane * global_cell_bytes).max(TENSOR_ALIGN),
        TENSOR_ALIGN,
    );
    align_up(
        (rings_end_off + num_global_planes * plane_stride).max(TENSOR_ALIGN),
        TENSOR_ALIGN,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_glimmer_topology(
    cfg: &MuseGlimmerConfig,
    global_kv_format: HybridKvFormat,
    max_ctx_cells: usize,
    park_page_tokens: usize,
    swa_ring_cells: u32,
    swa_cell_bytes: usize,
    df_ring_cap: u32,
    df_cell_bytes: usize,
) -> ModelTopology {
    let mut global_layers = Vec::new();
    let mut swa_layers = Vec::new();
    for l in 0..cfg.block_count {
        if cfg.is_swa_layer(l) {
            swa_layers.push(l);
        } else {
            global_layers.push(l);
        }
    }
    let mut kv_slots = Vec::new();
    if !global_layers.is_empty() {
        let (k_dt, bits) = match global_kv_format {
            HybridKvFormat::Fp16 => (DType::F16, 16u8),
            HybridKvFormat::NvFp4 | HybridKvFormat::Int8 => (DType::NvFp4, 4u8),
        };
        kv_slots.push(KvSlotSchema {
            name: "glimmer_global_kv".to_string(),
            layer_indices: global_layers,
            kind: KvSlotKind::SeparateKv {
                k_dtype: k_dt,
                v_dtype: k_dt,
                kv_heads: cfg.num_kv_heads.max(1),
                head_dim: cfg.head_dim.max(1),
                k_bits: bits,
                v_bits: bits,
            },
            page_tokens: park_page_tokens.max(1),
            sliding_window: None,
        });
    }
    if !swa_layers.is_empty() {
        kv_slots.push(KvSlotSchema {
            name: "glimmer_swa_kv".to_string(),
            layer_indices: swa_layers.clone(),
            kind: KvSlotKind::SeparateKv {
                k_dtype: DType::F16,
                v_dtype: DType::F16,
                kv_heads: cfg.num_kv_heads.max(1),
                head_dim: cfg.head_dim.max(1),
                k_bits: 16,
                v_bits: 16,
            },
            page_tokens: park_page_tokens.max(1),
            sliding_window: Some(cfg.sliding_window),
        });
    }
    if let Some(ref dfc) = cfg.dflash
        && dfc.block_count > 0
    {
        kv_slots.push(KvSlotSchema {
            name: "glimmer_dflash2_kv".to_string(),
            layer_indices: (0..dfc.block_count).collect(),
            kind: KvSlotKind::DrafterKv {
                depth: dfc.block_count.max(1),
                kv_heads: dfc.head_count_kv.max(1),
                head_dim: dfc.head_dim.max(1),
                dtype: DType::F16,
            },
            page_tokens: park_page_tokens.max(1),
            sliding_window: Some(dfc.sliding_window),
        });
    }

    let swa_region_bytes = swa_layers.len() * 2 * (swa_ring_cells as usize) * swa_cell_bytes;
    let df_region_bytes = cfg
        .dflash
        .as_ref()
        .map(|d| d.block_count * 2 * (df_ring_cap as usize) * df_cell_bytes)
        .unwrap_or(0);
    let running_state = RunningStateSchema {
        regions: vec![
            RunningStateRegion {
                name: "swa_ring".to_string(),
                byte_len: swa_region_bytes,
                align: 256,
            },
            RunningStateRegion {
                name: "dflash_ring".to_string(),
                byte_len: df_region_bytes,
                align: 256,
            },
        ],
    };

    ModelTopology {
        model_id: cfg.model_id.clone(),
        num_weight_layers: cfg.block_count,
        num_exec_slots: cfg.block_count,
        residual_streams: 1,
        max_batch_slots: GLIMMER_MAX_BATCH,
        max_context_len: max_ctx_cells,
        vocab_size: cfg.vocab_size,
        pos_encoding: PosEncodingKind::Linear1D,
        kv_slots,
        running_state,
        side_tables: Vec::new(),
        expert_layout: None,
    }
}

fn encode_abl4_header_bytes(hdr: Abl4VramHeader) -> [u8; 16] {
    let mut out = [0u8; 16];
    out[0..4].copy_from_slice(&hdr.hidden_size.to_le_bytes());
    out[4..8].copy_from_slice(&hdr.num_layers.to_le_bytes());
    out[8..12].copy_from_slice(&hdr.max_rank.to_le_bytes());
    out[12..16].copy_from_slice(&hdr.scale.to_le_bytes());
    out
}

pub struct MuseGlimmerModel {
    pub(crate) rt: Arc<CudaRuntime>,
    pub(crate) kernels: Arc<KernelLibrary>,
    pub(crate) gemm: Arc<NvrtcGemmBackend>,
    pub(crate) gl_kernels: GlimmerKernels,
    pub(crate) basalt: BasaltFile,
    pub(crate) model_path: PathBuf,
    pub(crate) cfg: MuseGlimmerConfig,
    pub(crate) model_cfg: ModelConfig,
    pub(crate) topology: ModelTopology,
    pub(crate) park_page_tokens: usize,
    pub(crate) nvrtc_cache_dir: Option<PathBuf>,
    pub(crate) shared_uring: Option<Arc<SharedUringDiskFallback>>,
    pub(crate) embed_pinned: PinnedHostMmap,
    pub(crate) embed_dev_ptr: CuDevicePtr,
    pub(crate) embed_scale: f32,
    pub(crate) dense_planner: DensePlanner,
    pub(crate) dense_buf: GpuBuffer,
    pub(crate) dense_base_ptr: CuDevicePtr,
    pub(crate) dense_slab_bytes: usize,
    pub(crate) norms_host_shadow: Vec<u8>,
    pub(crate) norms_buf: GpuBuffer,
    pub(crate) norms_base_ptr: CuDevicePtr,
    pub(crate) norms_slab_bytes: usize,
    pub(crate) output_norm: CuDevicePtr,
    pub(crate) output: NvFp4WeightGpu,
    pub(crate) layers: Vec<GlimmerLayerWeights>,
    pub(crate) dflash: Option<GlimmerDFlashWeights>,
    pub(crate) abl4_buf: GpuBuffer,
    pub(crate) abl4_host_shadow: Vec<u8>,
    pub(crate) abl4_active: bool,
    pub(crate) abl4_scale: f32,
    pub(crate) adapter_identity: AdapterIdentityHash,
    pub(crate) vram_broker: Arc<VramBroker>,
    pub(crate) owns_private_vram_broker: bool,
    pub(crate) kv_owner_id: ArenaOwnerId,
    pub(crate) kv_arena: BrokeredVmmArena,
    pub(crate) kv_ring_layout: KvRingLayout,
    pub(crate) min_kv_slabs: usize,
    pub(crate) initial_kv_slabs: usize,
    pub(crate) configured_near_kv_cells: usize,
    pub(crate) swa_ring_cells: u32,
    pub(crate) swa_cell_bytes: usize,
    pub(crate) global_kv_format: HybridKvFormat,
    pub(crate) global_cell_bytes: usize,
    pub(crate) near_kv_cells: usize,
    pub(crate) farkv_chunk_cells: usize,
    pub(crate) max_ctx_cells: usize,
    pub(crate) df_ring_cap: u32,
    pub(crate) df_cell_bytes: usize,
    pub(crate) seqs: [GlimmerSeqState; GLIMMER_MAX_BATCH],
    pub(crate) scratch: GlimmerScratch,
    pub(crate) decode_graphs: HashMap<TargetDecodeGraphKey, CapturedGraph>,
    pub(crate) seen_decode_keys: HashSet<TargetDecodeGraphKey>,
    pub(crate) dflash_graphs: HashMap<DFlashDraftGraphKey, CapturedGraph>,
    pub(crate) vision_cache: VisionMediaCache,
    pub(crate) vision_embed_cache: VisionEmbeddingCache,
    pub(crate) vision_state: Option<crate::muse_glimmer::vision::MuseGlimmerVisionState>,
    pub(crate) dense_warm_bundle: Arc<WarmRamBundle>,
    pub(crate) adapter_warm_bundle: Arc<WarmRamBundle>,
    pub(crate) demoted: bool,
    pub(crate) host_memory_broker: Option<Arc<HostMemoryBroker>>,
    pub(crate) host_warm_client_ids: Vec<BrokerClientId>,
    pub(crate) accounted_pinned_bytes: usize,
    pub(crate) profile: MuseGlimmerPhaseProfile,
}

impl MuseGlimmerModel {
    pub fn load_basalt(
        rt: impl CudaRuntimeRef,
        kernels: impl KernelLibraryRef,
        gemm: impl NvrtcGemmRef,
        path: impl AsRef<Path>,
        opts: MuseGlimmerLoadOptions,
    ) -> Result<Self, ModelError> {
        Self::open(rt, kernels, gemm, path.as_ref(), opts)
    }

    pub fn open(
        rt: impl CudaRuntimeRef,
        kernels: impl KernelLibraryRef,
        gemm: impl NvrtcGemmRef,
        path: impl AsRef<Path>,
        opts: MuseGlimmerLoadOptions,
    ) -> Result<Self, ModelError> {
        let rt = rt.into_runtime_arc();
        let kernels = kernels.into_kernels_arc();
        let gemm = gemm.into_gemm_arc();
        let path = path.as_ref();
        let t0 = Instant::now();
        rt.bind_current_thread()?;
        if !rt.caps().mxfp_block_tc {
            return Err(ModelError::InvalidConfig(format!(
                "Muse-Glimmer NVFP4 basalt model requires an NVIDIA SM120 GPU; detected sm_{}{}",
                rt.info.cc_major, rt.info.cc_minor
            )));
        }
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
        let gl_kernels = GlimmerKernels::load(&rt, opts.nvrtc_cache_dir.as_deref())?;

        let mut reader = match opts.shared_uring {
            Some(ref shared) => DirectWeightReader::from_shared_fallback(Arc::clone(shared)),
            None => DirectWeightReader::default_ring()?,
        };

        let emb_loc = basalt.tensor_disk_location("token_embd.weight")?;
        let emb_expected = nvfp4_planes_bytes(cfg.vocab_rows as u32, cfg.hidden_size as u32);
        if (emb_loc.byte_len as usize) != emb_expected {
            return Err(ModelError::ShapeMismatch(format!(
                "token_embd.weight expected {emb_expected}B, got {}B",
                emb_loc.byte_len
            )));
        }
        let embed_pinned = reader.alloc_and_read_pinned_mmap(
            &rt,
            &emb_loc.part_path,
            emb_loc.file_offset,
            emb_expected,
            0,
            true,
        )?;
        let embed_scale = reader.read_basalt_f32_scalar(&basalt, "token_embd.scale")?;
        let embed_dev_ptr = embed_pinned.dev_ptr().ok_or_else(|| {
            ModelError::InvalidConfig("token_embd mapped device pointer missing".to_string())
        })?;

        let mut planner = DensePlanner::new();
        let (out_off, out_meta) = planner.plan_matrix(&basalt, "output.weight")?;
        let out_scale = reader.read_basalt_f32_scalar(&basalt, "output.scale")?;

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
            let qgkv_scale =
                reader.read_basalt_f32_scalar(&basalt, &format!("{pfx}.attn_qgkv.scale"))?;
            let (o_off, _) = planner.plan_matrix(&basalt, &format!("{pfx}.attn_output.weight"))?;
            let o_scale =
                reader.read_basalt_f32_scalar(&basalt, &format!("{pfx}.attn_output.scale"))?;
            let (gate_off, _) = planner.plan_matrix(&basalt, &format!("{pfx}.ffn_gate.weight"))?;
            let gate_scale =
                reader.read_basalt_f32_scalar(&basalt, &format!("{pfx}.ffn_gate.scale"))?;
            let (up_off, _) = planner.plan_matrix(&basalt, &format!("{pfx}.ffn_up.weight"))?;
            let up_scale =
                reader.read_basalt_f32_scalar(&basalt, &format!("{pfx}.ffn_up.scale"))?;
            let (down_off, _) = planner.plan_matrix(&basalt, &format!("{pfx}.ffn_down.weight"))?;
            let down_scale =
                reader.read_basalt_f32_scalar(&basalt, &format!("{pfx}.ffn_down.scale"))?;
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
                let sc = reader.read_basalt_f32_scalar(&basalt, &format!("dflash.fc.{j}.scale"))?;
                fc.push((off, sc));
            }
            let (sel_h_off, _) = planner.plan_matrix(&basalt, "dflash.selector.hidden.weight")?;
            let (pred_off, _) = planner.plan_matrix(&basalt, "dflash.selector.pred")?;
            let (succ_off, _) = planner.plan_matrix(&basalt, "dflash.selector.succ")?;
            let mut df_layers = Vec::with_capacity(dfc.block_count);
            for dl in 0..dfc.block_count {
                let pfx = format!("dflash.blk.{dl}");
                let (q_off, _) = planner.plan_matrix(&basalt, &format!("{pfx}.attn_q.weight"))?;
                let q_scale =
                    reader.read_basalt_f32_scalar(&basalt, &format!("{pfx}.attn_q.scale"))?;
                let (k_off, _) = planner.plan_matrix(&basalt, &format!("{pfx}.attn_k.weight"))?;
                let k_scale =
                    reader.read_basalt_f32_scalar(&basalt, &format!("{pfx}.attn_k.scale"))?;
                let (v_off, _) = planner.plan_matrix(&basalt, &format!("{pfx}.attn_v.weight"))?;
                let v_scale =
                    reader.read_basalt_f32_scalar(&basalt, &format!("{pfx}.attn_v.scale"))?;
                let (o_off, _) =
                    planner.plan_matrix(&basalt, &format!("{pfx}.attn_output.weight"))?;
                let o_scale =
                    reader.read_basalt_f32_scalar(&basalt, &format!("{pfx}.attn_output.scale"))?;
                let (gate_off, _) =
                    planner.plan_matrix(&basalt, &format!("{pfx}.ffn_gate.weight"))?;
                let gate_scale =
                    reader.read_basalt_f32_scalar(&basalt, &format!("{pfx}.ffn_gate.scale"))?;
                let (up_off, _) = planner.plan_matrix(&basalt, &format!("{pfx}.ffn_up.weight"))?;
                let up_scale =
                    reader.read_basalt_f32_scalar(&basalt, &format!("{pfx}.ffn_up.scale"))?;
                let (down_off, _) =
                    planner.plan_matrix(&basalt, &format!("{pfx}.ffn_down.weight"))?;
                let down_scale =
                    reader.read_basalt_f32_scalar(&basalt, &format!("{pfx}.ffn_down.scale"))?;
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
        let dense_buf = GpuBuffer::alloc_zeroed(&rt, dense_slab_bytes, rt.copy_stream)?;
        let dense_base_ptr = dense_buf.dev_ptr();
        let uploaded_dense_bytes =
            upload_dense_slab_from_basalt(&rt, &basalt, &planner, dense_base_ptr)?;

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
        let out_norm_vec = reader.read_basalt_vec_f32(&basalt, "output_norm.weight", e, false)?;
        let out_norm_off = push_f32_vec(&out_norm_vec);

        let mut layer_norm_offs = Vec::with_capacity(cfg.block_count);
        for l in 0..cfg.block_count {
            let pfx = format!("blk.{l}");
            let an =
                reader.read_basalt_vec_f32(&basalt, &format!("{pfx}.attn_norm.weight"), e, true)?;
            let pan = reader.read_basalt_vec_f32(
                &basalt,
                &format!("{pfx}.post_attention_norm.weight"),
                e,
                true,
            )?;
            let fnw =
                reader.read_basalt_vec_f32(&basalt, &format!("{pfx}.ffn_norm.weight"), e, true)?;
            let pfw = reader.read_basalt_vec_f32(
                &basalt,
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
            let hn = reader.read_basalt_vec_f32(&basalt, "dflash.hidden_norm.weight", e, false)?;
            let dn = reader.read_basalt_vec_f32(&basalt, "dflash.norm.weight", e, false)?;
            let mut mask_vec = vec![0.0f32; e];
            nvfp4_dequant_row_f32(
                &embed_pinned.as_bytes()[..emb_expected],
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
                let an = reader.read_basalt_vec_f32(
                    &basalt,
                    &format!("{pfx}.attn_norm.weight"),
                    e,
                    false,
                )?;
                let ffn = reader.read_basalt_vec_f32(
                    &basalt,
                    &format!("{pfx}.post_attention_norm.weight"),
                    e,
                    false,
                )?;
                let qn = reader.read_basalt_vec_f32(
                    &basalt,
                    &format!("{pfx}.attn_q_norm.weight"),
                    dfc.head_dim,
                    false,
                )?;
                let kn = reader.read_basalt_vec_f32(
                    &basalt,
                    &format!("{pfx}.attn_k_norm.weight"),
                    dfc.head_dim,
                    false,
                )?;
                let ba = reader.read_basalt_vec_f32(
                    &basalt,
                    &format!("{pfx}.attn_conv.base"),
                    4 * e,
                    false,
                )?;
                let bf = reader.read_basalt_vec_f32(
                    &basalt,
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
        drop(reader);

        let norms_slab_bytes = align_up(norms_host.len().max(TENSOR_ALIGN), TENSOR_ALIGN);
        norms_host.resize(norms_slab_bytes, 0);
        let norms_buf = GpuBuffer::alloc_zeroed(&rt, norms_slab_bytes, rt.copy_stream)?;
        rt.blocking_sync_copy()?;
        let norms_base_ptr = norms_buf.dev_ptr();
        norms_buf.copy_from_slice_async(0, &norms_host, rt.compute_stream)?;

        let output = NvFp4WeightGpu {
            w_ptr: dense_base_ptr + out_off as u64,
            scale: out_scale,
            rows: out_meta.rows,
            cols: out_meta.cols,
        };
        let output_norm = norms_base_ptr + out_norm_off as u64;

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
                attn_norm: norms_base_ptr + an_off as u64,
                post_attn_norm: norms_base_ptr + pan_off as u64,
                ffn_norm: norms_base_ptr + fn_off as u64,
                post_ffw_norm: norms_base_ptr + pfw_off as u64,
                qgkv: NvFp4WeightGpu {
                    w_ptr: dense_base_ptr + pl.qgkv_off as u64,
                    scale: pl.qgkv_scale,
                    rows: qg,
                    cols: e,
                },
                attn_output: NvFp4WeightGpu {
                    w_ptr: dense_base_ptr + pl.o_off as u64,
                    scale: pl.o_scale,
                    rows: e,
                    cols: qd,
                },
                ffn_gate: NvFp4WeightGpu {
                    w_ptr: dense_base_ptr + pl.gate_off as u64,
                    scale: pl.gate_scale,
                    rows: f_dim,
                    cols: e,
                },
                ffn_up: NvFp4WeightGpu {
                    w_ptr: dense_base_ptr + pl.up_off as u64,
                    scale: pl.up_scale,
                    rows: f_dim,
                    cols: e,
                },
                ffn_down: NvFp4WeightGpu {
                    w_ptr: dense_base_ptr + pl.down_off as u64,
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
                        w_ptr: dense_base_ptr + off as u64,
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
                        attn_norm: norms_base_ptr + an_o as u64,
                        ffn_norm: norms_base_ptr + fn_o as u64,
                        q_norm: norms_base_ptr + qn_o as u64,
                        k_norm: norms_base_ptr + kn_o as u64,
                        base_a: norms_base_ptr + ba_o as u64,
                        base_f: norms_base_ptr + bf_o as u64,
                        conv_a: dense_base_ptr + pdl.conv_a_off as u64,
                        conv_f: dense_base_ptr + pdl.conv_f_off as u64,
                        attn_q: NvFp4WeightGpu {
                            w_ptr: dense_base_ptr + pdl.q_off as u64,
                            scale: pdl.q_scale,
                            rows: df_qd,
                            cols: e,
                        },
                        attn_k: NvFp4WeightGpu {
                            w_ptr: dense_base_ptr + pdl.k_off as u64,
                            scale: pdl.k_scale,
                            rows: df_kd,
                            cols: e,
                        },
                        attn_v: NvFp4WeightGpu {
                            w_ptr: dense_base_ptr + pdl.v_off as u64,
                            scale: pdl.v_scale,
                            rows: df_kd,
                            cols: e,
                        },
                        attn_output: NvFp4WeightGpu {
                            w_ptr: dense_base_ptr + pdl.o_off as u64,
                            scale: pdl.o_scale,
                            rows: e,
                            cols: df_qd,
                        },
                        ffn_gate: NvFp4WeightGpu {
                            w_ptr: dense_base_ptr + pdl.gate_off as u64,
                            scale: pdl.gate_scale,
                            rows: df_f,
                            cols: e,
                        },
                        ffn_up: NvFp4WeightGpu {
                            w_ptr: dense_base_ptr + pdl.up_off as u64,
                            scale: pdl.up_scale,
                            rows: df_f,
                            cols: e,
                        },
                        ffn_down: NvFp4WeightGpu {
                            w_ptr: dense_base_ptr + pdl.down_off as u64,
                            scale: pdl.down_scale,
                            rows: e,
                            cols: df_f,
                        },
                    });
                }
                Some(GlimmerDFlashWeights {
                    cfg: dfc.clone(),
                    fc,
                    hidden_norm: norms_base_ptr + hn_off as u64,
                    norm: norms_base_ptr + dn_off as u64,
                    mask_embed: norms_base_ptr + mask_off as u64,
                    sel_h: dense_base_ptr + pdf.sel_h_off as u64,
                    pred: dense_base_ptr + pdf.pred_off as u64,
                    succ: dense_base_ptr + pdf.succ_off as u64,
                    layers: df_layers,
                })
            }
            _ => None,
        };

        let abl4_buf = GpuBuffer::alloc_zeroed(&rt, GLIMMER_ABL4_SLOT_BYTES, rt.copy_stream)?;
        rt.blocking_sync_copy()?;

        let max_ctx_cells = opts.ctx_size.clamp(64, cfg.context_length.max(64));
        let farkv_chunk_cells = opts
            .farkv_chunk_cells
            .unwrap_or(GLIMMER_DEFAULT_FARKV_CHUNK_CELLS)
            .clamp(16, max_ctx_cells);
        let default_near = max_ctx_cells.min(GLIMMER_DEFAULT_NEAR_KV_CELLS);
        let configured_near_kv_cells = match opts.near_kv_cells {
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

        let scratch = alloc_glimmer_scratch(&rt, &cfg, farkv_chunk_cells * global_cell_bytes)?;

        let mut kv_cursor = 0usize;
        let mut plan_ring = |bytes: usize| -> usize {
            let off = align_up(kv_cursor, TENSOR_ALIGN);
            kv_cursor = off + bytes.max(TENSOR_ALIGN);
            off
        };
        let swa_plane_bytes = (swa_ring_cells as usize) * swa_cell_bytes;
        let df_plane_bytes = (df_ring_cap as usize) * df_cell_bytes;

        let mut swa_k_offs: [Vec<usize>; GLIMMER_MAX_BATCH] = [Vec::new(), Vec::new()];
        let mut swa_v_offs: [Vec<usize>; GLIMMER_MAX_BATCH] = [Vec::new(), Vec::new()];
        let mut df_k_offs: [Vec<usize>; GLIMMER_MAX_BATCH] = [Vec::new(), Vec::new()];
        let mut df_v_offs: [Vec<usize>; GLIMMER_MAX_BATCH] = [Vec::new(), Vec::new()];
        for slot in 0..GLIMMER_MAX_BATCH {
            swa_k_offs[slot].reserve(swa_count);
            swa_v_offs[slot].reserve(swa_count);
            for _ in 0..swa_count {
                swa_k_offs[slot].push(plan_ring(swa_plane_bytes));
                swa_v_offs[slot].push(plan_ring(swa_plane_bytes));
            }
            df_k_offs[slot].reserve(df_layer_cnt);
            df_v_offs[slot].reserve(df_layer_cnt);
            for _ in 0..df_layer_cnt {
                df_k_offs[slot].push(plan_ring(df_plane_bytes));
                df_v_offs[slot].push(plan_ring(df_plane_bytes));
            }
        }
        let rings_end_off = align_up(kv_cursor.max(TENSOR_ALIGN), TENSOR_ALIGN);
        let num_global_planes = GLIMMER_MAX_BATCH * global_count * 2;
        let min_near_cells = configured_near_kv_cells.min(GLIMMER_PREFILL_CHUNK.max(64));

        let (vram_broker, owns_private_vram_broker) = match opts.vram_broker {
            Some(ref b) => (Arc::clone(b), false),
            None => {
                let (free_now, _) = rt.free_vram()?;
                let budget = free_now
                    .saturating_sub(128 << 20)
                    .max(2 * VRAM_BROKER_SLAB_BYTES);
                (VramBroker::with_budget(&rt, budget, 128 << 20)?, true)
            }
        };
        let slab_bytes = vram_broker.slab_bytes();
        let min_kv_bytes = kv_bytes_for_near_cells(
            rings_end_off,
            num_global_planes,
            global_cell_bytes,
            min_near_cells,
        );
        let full_kv_bytes = kv_bytes_for_near_cells(
            rings_end_off,
            num_global_planes,
            global_cell_bytes,
            configured_near_kv_cells,
        );
        let min_kv_slabs = min_kv_bytes.div_ceil(slab_bytes).max(1);
        let full_kv_slabs = full_kv_bytes.div_ceil(slab_bytes).max(min_kv_slabs);
        let reserved_kv_slabs = full_kv_slabs
            .max(opts.elastic_kv_initial_slabs.unwrap_or(0))
            .max(min_kv_slabs + 1);
        let initial_kv_slabs = opts
            .elastic_kv_initial_slabs
            .unwrap_or(min_kv_slabs)
            .clamp(min_kv_slabs, reserved_kv_slabs);

        let kv_owner_id = vram_broker.register_owner(&cfg.model_id);
        let mut kv_arena =
            match vram_broker.create_arena(kv_owner_id, reserved_kv_slabs * slab_bytes) {
                Ok(a) => a,
                Err(e) => {
                    vram_broker.unregister_owner(kv_owner_id);
                    return Err(ModelError::Cuda(e));
                }
            };
        let mut mapped_slabs = 0usize;
        for sidx in 0..initial_kv_slabs {
            match kv_arena.map_slab(sidx) {
                Ok(_) => mapped_slabs += 1,
                Err(CudaError::OutOfArena) if mapped_slabs >= min_kv_slabs => break,
                Err(e) => {
                    drop(kv_arena);
                    vram_broker.unregister_owner(kv_owner_id);
                    return Err(ModelError::Cuda(e));
                }
            }
        }
        let initial_mapped_bytes = kv_arena.mapped_bytes();
        rt.memset_async(
            kv_arena.base_ptr(),
            0,
            initial_mapped_bytes,
            rt.compute_stream,
        )?;

        let active_near_kv_cells = near_cells_for_mapped_bytes(
            initial_mapped_bytes,
            rings_end_off,
            num_global_planes,
            global_cell_bytes,
            configured_near_kv_cells,
        );
        let kv_ring_layout = KvRingLayout {
            rings_end_off,
            swa_k_offs,
            swa_v_offs,
            df_k_offs,
            df_v_offs,
            global_count,
        };

        let va_base = kv_arena.base_ptr();
        let near_plane_stride = align_up(
            (active_near_kv_cells * global_cell_bytes).max(TENSOR_ALIGN),
            TENSOR_ALIGN,
        );
        let build_seq = |slot: usize| -> GlimmerSeqState {
            let mut gk = Vec::with_capacity(global_count);
            let mut gv = Vec::with_capacity(global_count);
            for g in 0..global_count {
                let p_k = slot * (global_count * 2) + g * 2;
                let p_v = p_k + 1;
                gk.push(va_base + (rings_end_off + p_k * near_plane_stride) as u64);
                gv.push(va_base + (rings_end_off + p_v * near_plane_stride) as u64);
            }
            GlimmerSeqState {
                seq_len: 0,
                swa_k: kv_ring_layout.swa_k_offs[slot]
                    .iter()
                    .map(|&o| va_base + o as u64)
                    .collect(),
                swa_v: kv_ring_layout.swa_v_offs[slot]
                    .iter()
                    .map(|&o| va_base + o as u64)
                    .collect(),
                global_near_k: gk,
                global_near_v: gv,
                global_near_base_pos: 0,
                far_chunks: Vec::new(),
                df_k: kv_ring_layout.df_k_offs[slot]
                    .iter()
                    .map(|&o| va_base + o as u64)
                    .collect(),
                df_v: kv_ring_layout.df_v_offs[slot]
                    .iter()
                    .map(|&o| va_base + o as u64)
                    .collect(),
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
                last_draft_anchor: None,
                last_draft_chain: Vec::new(),
                spec_rng_state: 0x9e37_79b9_7f4a_7c15u64 ^ ((slot as u64) << 32),
            }
        };
        let seqs = [build_seq(0), build_seq(1)];

        let park_page_tokens = 64usize.min(farkv_chunk_cells).max(16);
        let topology = build_glimmer_topology(
            &cfg,
            global_kv_format,
            max_ctx_cells,
            park_page_tokens,
            swa_ring_cells,
            swa_cell_bytes,
            df_ring_cap,
            df_cell_bytes,
        );

        let dense_warm_bundle = WarmRamBundle::new_immutable(&rt);
        let adapter_warm_bundle = WarmRamBundle::new_immutable(&rt);
        let accounted_pinned_bytes =
            embed_pinned.len() + scratch.host_io.len() + scratch.host_logits.len();
        let mut host_warm_client_ids = Vec::new();
        if let Some(ref hb) = opts.host_memory_broker {
            hb.record_accounted_bytes(
                EvictionTier::AccountedPinned,
                accounted_pinned_bytes as isize,
            );
            host_warm_client_ids.push(hb.register_client(
                EvictionTier::WarmRamStandby,
                &format!("{}.dense", cfg.model_id),
                dense_warm_bundle.clone(),
            ));
            host_warm_client_ids.push(hb.register_client(
                EvictionTier::WarmRamStandby,
                &format!("{}.adapter", cfg.model_id),
                adapter_warm_bundle.clone(),
            ));
        }

        let mut model = Self {
            rt: Arc::clone(&rt),
            kernels,
            gemm,
            gl_kernels,
            basalt,
            model_path: path.to_path_buf(),
            cfg,
            model_cfg,
            topology,
            park_page_tokens,
            nvrtc_cache_dir: opts.nvrtc_cache_dir,
            shared_uring: opts.shared_uring,
            embed_pinned,
            embed_dev_ptr,
            embed_scale,
            dense_planner: planner,
            dense_buf,
            dense_base_ptr,
            dense_slab_bytes,
            norms_host_shadow: norms_host,
            norms_buf,
            norms_base_ptr,
            norms_slab_bytes,
            output_norm,
            output,
            layers,
            dflash,
            abl4_buf,
            abl4_host_shadow: Vec::new(),
            abl4_active: false,
            abl4_scale: 1.0,
            adapter_identity: compute_adapter_identity_hash(None, 0.0, None, 0.0),
            vram_broker,
            owns_private_vram_broker,
            kv_owner_id,
            kv_arena,
            kv_ring_layout,
            min_kv_slabs,
            initial_kv_slabs: mapped_slabs,
            configured_near_kv_cells,
            swa_ring_cells,
            swa_cell_bytes,
            global_kv_format,
            global_cell_bytes,
            near_kv_cells: active_near_kv_cells,
            farkv_chunk_cells,
            max_ctx_cells,
            df_ring_cap,
            df_cell_bytes,
            seqs,
            scratch,
            decode_graphs: HashMap::new(),
            seen_decode_keys: HashSet::new(),
            dflash_graphs: HashMap::new(),
            vision_cache: VisionMediaCache::default(),
            vision_embed_cache: VisionEmbeddingCache::default(),
            vision_state: None,
            dense_warm_bundle,
            adapter_warm_bundle,
            demoted: false,
            host_memory_broker: opts.host_memory_broker,
            host_warm_client_ids,
            accounted_pinned_bytes,
            profile: MuseGlimmerPhaseProfile::default(),
        };

        if let Some((ref abl, sc)) = opts.abl4 {
            model.swap_abl4(Some(abl), sc)?;
        } else {
            model.swap_abl4(None, 0.0)?;
        }
        model.sync_device_kv_ptrs()?;
        model.prewarm_tma_descriptors()?;
        rt.blocking_sync_compute()?;

        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let load_bytes = uploaded_dense_bytes + (emb_expected as u64) + (norms_slab_bytes as u64);
        let load_gb_s = if load_ms > 0.0 {
            (load_bytes as f64) / (load_ms * 1e6)
        } else {
            0.0
        };
        model.profile.load_ms = load_ms;
        model.profile.load_gb_s = load_gb_s;
        model.profile.load_bytes = load_bytes;
        model.profile.dense_vram_bytes =
            dense_slab_bytes + norms_slab_bytes + GLIMMER_ABL4_SLOT_BYTES;
        model.profile.pinned_embed_bytes = emb_expected;
        model.profile.kv_vram_bytes = model.kv_arena.mapped_bytes();
        model.profile.scratch_vram_bytes = model.scratch.slab_bytes;

        Ok(model)
    }

    pub(crate) fn ensure_not_demoted(&self) -> Result<(), ModelError> {
        if self.demoted {
            return Err(ModelError::InvalidConfig(
                "model is demoted to warm RAM standby; call promote_from_warm_ram first"
                    .to_string(),
            ));
        }
        Ok(())
    }

    pub(crate) fn prewarm_tma_descriptors(&self) -> Result<(), ModelError> {
        if self.rt.api.cu_tensor_map_encode_tiled.is_none() {
            return Ok(());
        }
        let try_enc = |w: NvFp4WeightGpu| -> Result<(), ModelError> {
            if w.rows.is_multiple_of(128) && w.cols.is_multiple_of(256) && (w.w_ptr & 15) == 0 {
                self.gl_kernels.tree.get_or_encode_wmap_ptr(
                    &self.rt,
                    w.w_ptr,
                    w.rows as u32,
                    w.cols as u32,
                )?;
            }
            Ok(())
        };
        try_enc(self.output)?;
        for lw in &self.layers {
            try_enc(lw.qgkv)?;
            try_enc(lw.attn_output)?;
            try_enc(lw.ffn_gate)?;
            try_enc(lw.ffn_up)?;
            try_enc(lw.ffn_down)?;
        }
        if let Some(ref df) = self.dflash {
            for &fc in &df.fc {
                try_enc(fc)?;
            }
            for dl in &df.layers {
                try_enc(dl.attn_q)?;
                try_enc(dl.attn_k)?;
                try_enc(dl.attn_v)?;
                try_enc(dl.attn_output)?;
                try_enc(dl.ffn_gate)?;
                try_enc(dl.ffn_up)?;
                try_enc(dl.ffn_down)?;
            }
        }
        Ok(())
    }

    pub(crate) fn rebase_dense_ptrs(&mut self, new_base: CuDevicePtr) {
        let old = self.dense_base_ptr;
        if old == new_base {
            return;
        }
        let reb = |p: &mut CuDevicePtr| {
            *p = (*p - old) + new_base;
        };
        reb(&mut self.output.w_ptr);
        for lw in &mut self.layers {
            reb(&mut lw.qgkv.w_ptr);
            reb(&mut lw.attn_output.w_ptr);
            reb(&mut lw.ffn_gate.w_ptr);
            reb(&mut lw.ffn_up.w_ptr);
            reb(&mut lw.ffn_down.w_ptr);
        }
        if let Some(ref mut df) = self.dflash {
            for fc in &mut df.fc {
                reb(&mut fc.w_ptr);
            }
            reb(&mut df.sel_h);
            reb(&mut df.pred);
            reb(&mut df.succ);
            for dl in &mut df.layers {
                reb(&mut dl.conv_a);
                reb(&mut dl.conv_f);
                reb(&mut dl.attn_q.w_ptr);
                reb(&mut dl.attn_k.w_ptr);
                reb(&mut dl.attn_v.w_ptr);
                reb(&mut dl.attn_output.w_ptr);
                reb(&mut dl.ffn_gate.w_ptr);
                reb(&mut dl.ffn_up.w_ptr);
                reb(&mut dl.ffn_down.w_ptr);
            }
        }
        self.dense_base_ptr = new_base;
    }

    pub(crate) fn rebase_norms_ptrs(&mut self, new_base: CuDevicePtr) {
        let old = self.norms_base_ptr;
        if old == new_base {
            return;
        }
        let reb = |p: &mut CuDevicePtr| {
            *p = (*p - old) + new_base;
        };
        reb(&mut self.output_norm);
        for lw in &mut self.layers {
            reb(&mut lw.attn_norm);
            reb(&mut lw.post_attn_norm);
            reb(&mut lw.ffn_norm);
            reb(&mut lw.post_ffw_norm);
        }
        if let Some(ref mut df) = self.dflash {
            reb(&mut df.hidden_norm);
            reb(&mut df.norm);
            reb(&mut df.mask_embed);
            for dl in &mut df.layers {
                reb(&mut dl.attn_norm);
                reb(&mut dl.ffn_norm);
                reb(&mut dl.q_norm);
                reb(&mut dl.k_norm);
                reb(&mut dl.base_a);
                reb(&mut dl.base_f);
            }
        }
        self.norms_base_ptr = new_base;
    }

    pub(crate) fn sync_device_kv_ptrs(&mut self) -> Result<(), ModelError> {
        let mut kv_ptrs_host = Vec::with_capacity(GLIMMER_MAX_BATCH * self.layers.len() * 2 * 8);
        for slot in 0..GLIMMER_MAX_BATCH {
            for lw in &self.layers {
                let (kp, vp) = if lw.is_swa {
                    let idx = lw.swa_kv_idx.unwrap();
                    (self.seqs[slot].swa_k[idx], self.seqs[slot].swa_v[idx])
                } else {
                    let idx = lw.global_kv_idx.unwrap();
                    (
                        self.seqs[slot].global_near_k[idx],
                        self.seqs[slot].global_near_v[idx],
                    )
                };
                kv_ptrs_host.extend_from_slice(&kp.to_le_bytes());
                kv_ptrs_host.extend_from_slice(&vp.to_le_bytes());
            }
        }
        let is_swa_host: Vec<u8> = self.layers.iter().map(|lw| u8::from(lw.is_swa)).collect();
        if !kv_ptrs_host.is_empty() {
            self.rt.copy_htod_slice_async(
                self.scratch.d_kv_ptrs,
                &kv_ptrs_host,
                self.rt.compute_stream,
            )?;
        }
        if !is_swa_host.is_empty() {
            self.rt.copy_htod_slice_async(
                self.scratch.d_layer_is_swa,
                &is_swa_host,
                self.rt.compute_stream,
            )?;
        }
        Ok(())
    }

    pub(crate) fn repack_global_near_planes(
        &mut self,
        new_near_cells: usize,
    ) -> Result<(), ModelError> {
        let global_count = self.kv_ring_layout.global_count;
        if global_count == 0 || new_near_cells == self.near_kv_cells {
            self.near_kv_cells = new_near_cells;
            return Ok(());
        }
        let rings_end = self.kv_ring_layout.rings_end_off;
        let va_base = self.kv_arena.base_ptr();
        let old_stride = align_up(
            (self.near_kv_cells * self.global_cell_bytes).max(TENSOR_ALIGN),
            TENSOR_ALIGN,
        );
        let new_stride = align_up(
            (new_near_cells * self.global_cell_bytes).max(TENSOR_ALIGN),
            TENSOR_ALIGN,
        );
        let num_planes = GLIMMER_MAX_BATCH * global_count * 2;
        let st = self.rt.compute_stream;
        let tmp_stage = self.scratch.d_gemm_scratch;
        let tmp_cap = self.scratch.gemm_scratch_bytes;

        let move_plane = |p_idx: usize, live_cells: usize| -> Result<(), ModelError> {
            let live_bytes = live_cells * self.global_cell_bytes;
            let src_base = va_base + (rings_end + p_idx * old_stride) as u64;
            let dst_base = va_base + (rings_end + p_idx * new_stride) as u64;
            if live_bytes == 0 || src_base == dst_base {
                return Ok(());
            }
            if dst_base > src_base {
                let mut remaining = live_bytes;
                while remaining > 0 {
                    let step = remaining.min(tmp_cap);
                    let off = remaining - step;
                    self.rt
                        .copy_dtod_async(tmp_stage, src_base + off as u64, step, st)?;
                    self.rt
                        .copy_dtod_async(dst_base + off as u64, tmp_stage, step, st)?;
                    remaining = off;
                }
            } else {
                let mut moved = 0usize;
                while moved < live_bytes {
                    let step = (live_bytes - moved).min(tmp_cap);
                    self.rt
                        .copy_dtod_async(tmp_stage, src_base + moved as u64, step, st)?;
                    self.rt
                        .copy_dtod_async(dst_base + moved as u64, tmp_stage, step, st)?;
                    moved += step;
                }
            }
            Ok(())
        };

        let slot_live_cells = [
            self.seqs[0]
                .lookahead
                .as_ref()
                .map(|la| la.kv_end_pos.max(self.seqs[0].seq_len))
                .unwrap_or(self.seqs[0].seq_len)
                .saturating_sub(self.seqs[0].global_near_base_pos)
                .min(self.near_kv_cells)
                .min(new_near_cells),
            self.seqs[1]
                .lookahead
                .as_ref()
                .map(|la| la.kv_end_pos.max(self.seqs[1].seq_len))
                .unwrap_or(self.seqs[1].seq_len)
                .saturating_sub(self.seqs[1].global_near_base_pos)
                .min(self.near_kv_cells)
                .min(new_near_cells),
        ];

        if new_stride > old_stride {
            for p_idx in (1..num_planes).rev() {
                let slot = p_idx / (global_count * 2);
                move_plane(p_idx, slot_live_cells[slot])?;
            }
        } else {
            for p_idx in 1..num_planes {
                let slot = p_idx / (global_count * 2);
                move_plane(p_idx, slot_live_cells[slot])?;
            }
        }

        for (slot, seq) in self.seqs.iter_mut().enumerate().take(GLIMMER_MAX_BATCH) {
            for g in 0..global_count {
                let p_k = slot * (global_count * 2) + g * 2;
                let p_v = p_k + 1;
                seq.global_near_k[g] = va_base + (rings_end + p_k * new_stride) as u64;
                seq.global_near_v[g] = va_base + (rings_end + p_v * new_stride) as u64;
            }
        }
        self.near_kv_cells = new_near_cells;
        self.sync_device_kv_ptrs()?;
        self.rt.blocking_sync_compute()?;
        self.decode_graphs.clear();
        self.seen_decode_keys.clear();
        Ok(())
    }

    pub(crate) fn spill_near_kv_cells(
        &mut self,
        slot: usize,
        spill_cells: usize,
        cur_live_near: usize,
    ) -> Result<(), ModelError> {
        if spill_cells == 0 {
            return Ok(());
        }
        let num_global = self.seqs[slot].global_near_k.len();
        if num_global == 0 {
            return Ok(());
        }
        let layer_plane_bytes = align_up(spill_cells * self.global_cell_bytes, TENSOR_ALIGN);
        let total_chunk_bytes = align_up(num_global * 2 * layer_plane_bytes, DIRECT_IO_ALIGN);
        let mut pinned = PinnedHostMmap::alloc_and_register(&self.rt, total_chunk_bytes, 0)?;
        let copy_bytes = spill_cells * self.global_cell_bytes;
        let st = self.rt.compute_stream;
        let copy_res = (|| -> Result<(), ModelError> {
            for gl in 0..num_global {
                let k_off = (gl * 2) * layer_plane_bytes;
                let v_off = k_off + layer_plane_bytes;
                let k_dev = self.seqs[slot].global_near_k[gl];
                let v_dev = self.seqs[slot].global_near_v[gl];
                self.rt
                    .copy_dtoh_pinned_async(&mut pinned, k_off, k_dev, copy_bytes, st)?;
                self.rt
                    .copy_dtoh_pinned_async(&mut pinned, v_off, v_dev, copy_bytes, st)?;
            }
            self.rt.blocking_sync_compute()?;
            Ok(())
        })();
        if let Err(err) = copy_res {
            let _ = self.rt.blocking_sync_compute();
            return Err(err);
        }

        let remain_cells = cur_live_near.saturating_sub(spill_cells);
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
                    self.rt.copy_dtod_async(
                        tmp_stage,
                        k_dev + src_byte_off + moved as u64,
                        step,
                        st,
                    )?;
                    self.rt
                        .copy_dtod_async(k_dev + moved as u64, tmp_stage, step, st)?;
                    self.rt.copy_dtod_async(
                        tmp_stage,
                        v_dev + src_byte_off + moved as u64,
                        step,
                        st,
                    )?;
                    self.rt
                        .copy_dtod_async(v_dev + moved as u64, tmp_stage, step, st)?;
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
        Ok(())
    }

    pub fn runtime(&self) -> &Arc<CudaRuntime> {
        &self.rt
    }

    pub fn vram_broker(&self) -> &Arc<VramBroker> {
        &self.vram_broker
    }

    pub fn shared_uring(&self) -> Option<&Arc<SharedUringDiskFallback>> {
        self.shared_uring.as_ref()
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
        if self.demoted {
            0
        } else {
            self.dense_buf.len()
        }
    }

    pub fn kv_vram_bytes(&self) -> usize {
        self.kv_arena.mapped_bytes()
    }

    pub fn glimmer_config(&self) -> &MuseGlimmerConfig {
        &self.cfg
    }

    pub fn phase_profile(&self) -> MuseGlimmerPhaseProfile {
        let mut p = self.profile.clone();
        p.kv_vram_bytes = self.kv_arena.mapped_bytes();
        p
    }

    pub fn reset_phase_profile(&mut self) {
        self.profile.prefill_ns = 0;
        self.profile.decode_ns = 0;
        self.profile.dflash_draft_ns = 0;
        self.profile.vision_ns = 0;
        self.profile.decode_k1_steps = 0;
        self.profile.verify_steps = 0;
        self.profile.draft_steps = 0;
        self.profile.decode_gpu_bytes_total = 0;
    }

    pub fn profile_detail(&self) -> ModelProfileDetail {
        let decode_k1_steps = self.profile.decode_k1_steps;
        let verify_steps = self.profile.verify_steps;
        let total_steps = decode_k1_steps.saturating_add(verify_steps);
        let draft_steps = self.profile.draft_steps;
        let step_gpu_total_us = if total_steps > 0 {
            self.profile.decode_ns as f64 / (total_steps as f64 * 1000.0)
        } else {
            0.0
        };
        let draft_backbone_us = if draft_steps > 0 {
            self.profile.dflash_draft_ns as f64 / (draft_steps as f64 * 1000.0)
        } else {
            0.0
        };
        let gpu_phases = ModelGpuPhaseBreakdown {
            decode_k1_steps,
            verify_steps,
            draft_steps,
            lm_head_mode: "exact_nvfp4".to_string(),
            draft_backbone_us,
            draft_head_mode: if self.dflash.is_some() {
                "dflash2_tree".to_string()
            } else {
                String::new()
            },
            step_gpu_total_us,
            step_gpu_active_us: step_gpu_total_us,
            ..Default::default()
        };

        let total_gpu_bytes = self.profile.decode_gpu_bytes_total;
        let avg_gpu_bytes_per_step = total_gpu_bytes.checked_div(total_steps).unwrap_or(0);
        let vram_roofline_gb_s = self.rt.info.vram_roofline_gb_s();
        let achieved_vram_gb_s_wall = if self.profile.decode_ns > 0 {
            (total_gpu_bytes as f64 / (self.profile.decode_ns as f64 * 1e-9)) / 1e9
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
            mem_clock_khz: self.rt.info.mem_clock_khz,
            mem_bus_width_bits: self.rt.info.mem_bus_width_bits,
            vram_roofline_gb_s,
            achieved_vram_gb_s_gpu_active,
            achieved_vram_gb_s_wall,
            vram_roofline_util_pct,
            achieved_cpu_bell_gb_s: 0.0,
            avg_gpu_bytes_per_step,
            total_gpu_bytes,
            decode_steps: total_steps,
            sum_step_gpu_active_ns: self.profile.decode_ns,
        };

        ModelProfileDetail {
            profile_timestamps_enabled: false,
            gpu_phases,
            raw_timestamps: GpuTimestampProfile::default(),
            layers: Vec::new(),
            expert_map: Vec::new(),
            roofline,
            vhead: ModelVHeadStats::default(),
            decode_wall_ns: self.profile.decode_ns,
            bell_bytes: 0,
            bell_busy_ns: 0,
        }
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

    pub fn glimmer_kernels(&self) -> &GlimmerKernels {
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
        s.last_draft_anchor = None;
        s.last_draft_chain.clear();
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
        self.ensure_not_demoted()?;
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
                self.rt.copy_dtod_async(dk, sk, swa_bytes, st)?;
                self.rt.copy_dtod_async(dv, sv, swa_bytes, st)?;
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
                self.rt.copy_dtod_async(dk, sk, nbytes, st)?;
                self.rt.copy_dtod_async(dv, sv, nbytes, st)?;
            }
        }

        let mut cloned_far = Vec::with_capacity(self.seqs[src_slot].far_chunks.len());
        for fc in &self.seqs[src_slot].far_chunks {
            if (fc.kv_base_pos as usize) >= prefix_len {
                break;
            }
            let keep_cells =
                (fc.num_cells as usize).min(prefix_len - (fc.kv_base_pos as usize)) as u32;
            let mut dup = PinnedHostMmap::alloc_and_register(&self.rt, fc.buf.len(), 0)?;
            dup.as_bytes_mut().copy_from_slice(fc.buf.as_bytes());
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
                self.rt.copy_dtod_async(dk, sk, df_bytes, st)?;
                self.rt.copy_dtod_async(dv, sv, df_bytes, st)?;
            }
        }
        self.rt.blocking_sync_compute()?;

        let src_df_min = self.seqs[src_slot].df_min_pos;
        let src_df_end = self.seqs[src_slot].df_end_pos;
        let src_df_written = self.seqs[src_slot].df_max_written.max(src_df_end);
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
        dst.last_draft_anchor = None;
        dst.last_draft_chain.clear();
        Ok(())
    }

    fn try_grow_kv_slabs_for_demand(
        &mut self,
        needed_near_cells: usize,
    ) -> Result<bool, ModelError> {
        if self.near_kv_cells >= self.configured_near_kv_cells {
            return Ok(false);
        }
        let target_cells = needed_near_cells.min(self.configured_near_kv_cells);
        if target_cells <= self.near_kv_cells {
            return Ok(false);
        }
        let num_global_planes = GLIMMER_MAX_BATCH * self.kv_ring_layout.global_count * 2;
        let slab_bytes = self.kv_arena.slab_bytes();
        let mut grew_any = false;
        while self.near_kv_cells < target_cells {
            let next_idx =
                (0..self.kv_arena.slab_count()).find(|&idx| !self.kv_arena.is_slab_mapped(idx));
            let Some(sidx) = next_idx else {
                break;
            };
            match self.kv_arena.map_slab(sidx) {
                Ok(addr) => {
                    self.rt
                        .memset_async(addr, 0, slab_bytes, self.rt.compute_stream)?;
                    grew_any = true;
                    let new_cap = near_cells_for_mapped_bytes(
                        self.kv_arena.mapped_bytes(),
                        self.kv_ring_layout.rings_end_off,
                        num_global_planes,
                        self.global_cell_bytes,
                        self.configured_near_kv_cells,
                    );
                    if new_cap > self.near_kv_cells {
                        self.repack_global_near_planes(new_cap)?;
                    } else {
                        break;
                    }
                }
                Err(CudaError::OutOfArena) => break,
                Err(e) => return Err(ModelError::Cuda(e)),
            }
        }
        if grew_any {
            self.profile.kv_vram_bytes = self.kv_arena.mapped_bytes();
        }
        Ok(grew_any)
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
        if live_end + incoming_tokens > self.seqs[slot].global_near_base_pos + self.near_kv_cells {
            let want_near =
                (live_end + incoming_tokens).saturating_sub(self.seqs[slot].global_near_base_pos);
            let _ = self.try_grow_kv_slabs_for_demand(want_near)?;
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
            self.spill_near_kv_cells(slot, spill_cells, cur_live_near)?;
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
                let hdr_bytes = encode_abl4_header_bytes(Abl4VramHeader {
                    hidden_size: self.cfg.hidden_size as u32,
                    num_layers: 0,
                    max_rank: 0,
                    scale: 0.0,
                });
                self.abl4_host_shadow = hdr_bytes.to_vec();
                if !self.demoted {
                    self.abl4_buf.copy_from_slice_async(
                        0,
                        &self.abl4_host_shadow,
                        self.rt.compute_stream,
                    )?;
                }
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
                let hdr_bytes = encode_abl4_header_bytes(Abl4VramHeader {
                    hidden_size: h as u32,
                    num_layers: nl as u32,
                    max_rank: kmax as u32,
                    scale,
                });
                buf[0..16].copy_from_slice(&hdr_bytes);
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
                self.abl4_host_shadow = buf;
                if !self.demoted {
                    self.abl4_buf.copy_from_slice_async(
                        0,
                        &self.abl4_host_shadow,
                        self.rt.compute_stream,
                    )?;
                }
                self.abl4_active = true;
                self.abl4_scale = scale;
                self.adapter_identity = compute_adapter_identity_hash(Some(af), scale, None, 0.0);
            }
        }
        self.adapter_warm_bundle.clear_shadow();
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

fn alloc_glimmer_scratch(
    rt: &Arc<CudaRuntime>,
    cfg: &MuseGlimmerConfig,
    stage_cap_bytes: usize,
) -> Result<GlimmerScratch, ModelError> {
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
    let o_df_tree_out = take(GL_DRAFT_TREE_OUT_BYTES);
    let o_kv_ptrs = take(GLIMMER_MAX_BATCH * cfg.block_count.max(1) * 2 * 8);
    let o_layer_is_swa = take(cfg.block_count.max(1));

    let slab_bytes = align_up(cur, TENSOR_ALIGN);
    let slab_buf = GpuBuffer::alloc(rt, slab_bytes)?;
    let slab = slab_buf.dev_ptr();
    let io_bytes = align_up(IO_PAGE_TOTAL_BYTES, DIRECT_IO_ALIGN);
    let host_io = PinnedHostMmap::alloc_and_register(rt, io_bytes, 0)?;
    let logits_host_bytes = align_up((max_dec * vs * 4).max(max_m * e * 4), DIRECT_IO_ALIGN);
    let host_logits = PinnedHostMmap::alloc_and_register(rt, logits_host_bytes, 0)?;

    Ok(GlimmerScratch {
        slab_buf,
        slab_base: slab,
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

impl Drop for MuseGlimmerModel {
    fn drop(&mut self) {
        let _ = self.rt.bind_current_thread();
        let _ = self.rt.blocking_sync_compute();
        let _ = self.rt.blocking_sync_copy();
        if let Some(ref hb) = self.host_memory_broker {
            for &cid in &self.host_warm_client_ids {
                hb.unregister_client(cid);
            }
            hb.record_accounted_bytes(
                EvictionTier::AccountedPinned,
                -(self.accounted_pinned_bytes as isize),
            );
        }
        self.vision_state = None;
        self.decode_graphs.clear();
        self.dflash_graphs.clear();
        let _ = self.kv_arena.unmap_all();
        self.vram_broker.unregister_owner(self.kv_owner_id);
        if self.owns_private_vram_broker {
            let _ = self.vram_broker.release_all_free_slabs();
        }
    }
}
