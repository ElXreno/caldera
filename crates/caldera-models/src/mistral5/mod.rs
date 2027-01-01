pub(crate) mod aux_kernels;
mod decode;
mod emit;
mod graph;
mod loader;
mod mtp;
mod prefill;

pub use crate::backend::GpuSampleSpec;
pub use crate::common::arena_host::{MemAuditSnapshot, capture_mem_audit};
pub use crate::common::vision::{
    CachedVisionEmbedding, CpuVisionRef, DecodedImage, ImagePlan, VisionEncoder,
    VisionEncoderConfig, VisionMediaCache, decode_image_bytes, plan_image, preprocess_mistral5,
};
pub use mtp::MtpDrafter;
pub use prefill::find_mistral_image_blocks;

use crate::backend::{
    DraftProposal, EncodedMedia, EncodedMediaSpan, ForwardStepOutput, MediaInput, ModelBackend,
    ModelTopology, ParkedRunningStateBlob, PlannedMedia, PrefillChunkOptions, PrefixParkable,
    SpeculativeBackend, SplitVerifyCommit, SplitVerifyEval, SplitVerifyMode, StepBatchItem,
    VerifyOutcome, VisionBackend, VramShrinkable, WarmRamStandby, compute_argmax_and_pmax,
};
use crate::common::adapters::{AdapterIdentityHash, RuntimeAdapterSlots};
use crate::common::arena_host::{BasaltUringDiskFallback, HostTokenEmbd, VramQuotaReclaimable};
use crate::common::moe::{
    DownColmajorGeom, HostBrokerRegistration, InFlightPromotionBatch, SharedBellRegistration,
    permute_expert_blob_down_colmajor,
};
use crate::common::spec::{DraftVocabState, PendingVerifyRouting};
use crate::common::{MatrixWeightPtr, SUPERBLOCK_BYTES, TENSOR_ALIGN, align_up};
use crate::{
    Mistral5BlockSpec, Mistral5Config, Mistral5ForwardOutput, Model, ModelConfig, ModelError,
};
use aux_kernels::AuxKernelLib;
use caldera_cpu::{
    ActiveWindowGuard, BellExpertTask, BellLayerStats, BellStats, BellTimingStats, CpuError,
    MoeBell, SharedBellActiveWindowGuard, SharedMoeBell,
};
use caldera_cuda::{
    ArenaOwnerId, BrokeredVmmArena, ChunkPinLease, CuDevicePtr, CuStream, CudaError, CudaRuntime,
    EagerDebugTap, GpuBuffer, HostExpertDiskFallback, HostVmmExpertStore, KernelLibrary,
    LoraSlotDesc, MappedBellBuffer, NvrtcGemmBackend, OwnedCuEvent, OwnedCuStream, PinnedHostMmap,
    SegmentedCudaGraph, SideStreamForkJoin, TwoSidedSuperblockArena, VramBroker, WarmRamBundle,
};
use caldera_formats::{Abl4File, DenseLoraFile, ExpertsLayout};
use caldera_hal::{DType, HostMemoryBroker};
use caldera_io::{SharedUringDiskFallback, SpanPostCallback};
use caldera_kv::{
    ExpertCacheBank, ExpertCacheTelemetry, GdpCheckpointPool, KvPageHandle, KvPageLayout,
    MISTRAL5_SDSA_TOKENS_PER_PAGE, PagedKvAllocator, PrefixDag,
};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

pub(super) const BASE_SCRATCH_CHUNK: usize = 512;
pub(super) const MAX_PROMPT_CHUNK: usize = 8192;
pub(super) const BELL_PREFILL_BANK_TASKS: usize = 3072;
pub(super) const MAX_BATCH: usize = 2;
pub(super) const MAX_LOGITS_BATCH: usize = 8;
pub(super) const MAX_GRAPH_TOKENS: usize = 8;
pub(super) const MAX_VERIFY_REPLAY: usize = 8;
pub(super) const MAX_DRAFT_CHAIN_DEPTH: usize = 8;

pub(super) const MISTRAL5_CUSTOM_SLOT_WEIGHTS: [u32; 29] = [
    141, 141, 141, 127, 135, 129, 100, 97, 109, 82, 88, 82, 91, 85, 100, 74, 97, 79, 106, 100, 94,
    74, 79, 79, 82, 82, 97, 106, 90,
];

#[allow(dead_code)]
pub(super) enum BellActiveGuard {
    Private(ActiveWindowGuard),
    Shared(SharedBellActiveWindowGuard),
}

pub(super) enum Mistral5Bell {
    Private(Box<MoeBell>),
    Shared(SharedBellRegistration),
}

impl Mistral5Bell {
    pub(super) fn enter_active_window(&self) -> BellActiveGuard {
        match self {
            Self::Private(b) => BellActiveGuard::Private(b.enter_active_window()),
            Self::Shared(s) => BellActiveGuard::Shared(s.enter_active_window()),
        }
    }

    pub(super) fn doorbell_seq(&self) -> u32 {
        match self {
            Self::Private(b) => b.doorbell_seq(),
            Self::Shared(s) => s.doorbell_seq(),
        }
    }

    pub(super) fn done_seq(&self) -> u32 {
        match self {
            Self::Private(b) => b.done_seq(),
            Self::Shared(s) => s.done_seq(),
        }
    }

    pub(super) fn wake_if_sleeping(&self) {
        match self {
            Self::Private(b) => b.wake_if_sleeping(),
            Self::Shared(s) => s.wake_if_sleeping(),
        }
    }

    pub(super) fn wait_done(&self, expected_seq: u32) {
        match self {
            Self::Private(b) => {
                let _ = b.wait_done(expected_seq);
            }
            Self::Shared(s) => {
                let _ = s.wait_done(expected_seq);
            }
        }
    }

    pub(super) fn dispatch_host_async(
        &self,
        layer: u32,
        latent_dim: u32,
        hidden_dim: u32,
        clamp: f32,
        tasks: Vec<BellExpertTask>,
        seq: u32,
    ) -> Result<(), CpuError> {
        match self {
            Self::Private(b) => {
                b.dispatch_host_async(layer, latent_dim, hidden_dim, clamp, tasks, seq)
            }
            Self::Shared(s) => {
                s.dispatch_host_async(layer, latent_dim, hidden_dim, clamp, tasks, seq)
            }
        }
    }

    pub(super) fn dispatch_async(
        &self,
        layer: u32,
        latent_dim: u32,
        hidden_dim: u32,
        clamp: f32,
        tasks: &[BellExpertTask],
        seq: u32,
    ) -> Result<(), CpuError> {
        match self {
            Self::Private(b) => b.dispatch_async(layer, latent_dim, hidden_dim, clamp, tasks, seq),
            Self::Shared(s) => s.dispatch_async(layer, latent_dim, hidden_dim, clamp, tasks, seq),
        }
    }

    pub(super) fn stats(&self) -> BellStats {
        match self {
            Self::Private(b) => b.stats(),
            Self::Shared(s) => s.stats(),
        }
    }

    pub(super) fn timing_stats(&self) -> BellTimingStats {
        match self {
            Self::Private(b) => b.timing_stats(),
            Self::Shared(s) => s.timing_stats(),
        }
    }

    pub(super) fn reset_timing_stats(&self) {
        match self {
            Self::Private(b) => b.reset_timing_stats(),
            Self::Shared(s) => {
                s.shared_bell().reset_timing_stats();
                s.reset_layer_stats();
            }
        }
    }

    pub(super) fn layer_stats(&self, num_layers: usize) -> Vec<BellLayerStats> {
        match self {
            Self::Private(b) => b.layer_stats(num_layers),
            Self::Shared(s) => s.layer_stats(),
        }
    }

    pub(super) fn reset_layer_stats(&self) {
        match self {
            Self::Private(b) => b.reset_layer_stats(),
            Self::Shared(s) => s.reset_layer_stats(),
        }
    }
}

pub(super) struct SharedBasaltDiskFallback {
    pub(super) shared: Arc<SharedUringDiskFallback>,
    pub(super) exp_part_path: PathBuf,
    pub(super) exp_sec_offset: u64,
    pub(super) layout: ExpertsLayout,
    pub(super) experts_per_chunk: usize,
    pub(super) chunks_per_layer: usize,
    pub(super) post_permute: Option<SpanPostCallback>,
}

impl SharedBasaltDiskFallback {
    pub(super) fn new(
        shared: Arc<SharedUringDiskFallback>,
        exp_part_path: PathBuf,
        exp_sec_offset: u64,
        layout: ExpertsLayout,
        experts_per_chunk: usize,
        chunks_per_layer: usize,
        down_colmajor_geom: Option<DownColmajorGeom>,
    ) -> Self {
        let post_permute = down_colmajor_geom.map(|geom| {
            Arc::new(move |buf: &mut [u8]| {
                permute_expert_blob_down_colmajor(buf, geom);
            }) as SpanPostCallback
        });
        Self {
            shared,
            exp_part_path,
            exp_sec_offset,
            layout,
            experts_per_chunk,
            chunks_per_layer,
            post_permute,
        }
    }

    pub(super) fn read_chunk(&self, chunk_idx: usize, dst: &mut [u8]) -> Result<usize, CudaError> {
        let layer = chunk_idx / self.chunks_per_layer;
        let chunk_in_layer = chunk_idx % self.chunks_per_layer;
        let entry = self
            .layout
            .entry(layer)
            .ok_or_else(|| CudaError::InvalidArg(format!("invalid chunk layer {layer}")))?;
        let e_start = chunk_in_layer * self.experts_per_chunk;
        let e_end = (e_start + self.experts_per_chunk).min(self.layout.n_expert);
        let count = e_end.saturating_sub(e_start);
        let blob_bytes = entry.blob_bytes as usize;
        let total_bytes = count * blob_bytes;
        if dst.len() < total_bytes {
            return Err(CudaError::InvalidArg(
                "chunk dst buffer smaller than chunk payload".into(),
            ));
        }
        if total_bytes == 0 {
            return Ok(0);
        }
        let base_off = self.exp_sec_offset + entry.offset + (e_start as u64) * entry.blob_bytes;
        let mut spans: Vec<(u64, &mut [u8])> = dst[..total_bytes]
            .chunks_exact_mut(blob_bytes)
            .enumerate()
            .map(|(i, slice)| (base_off + (i as u64) * entry.blob_bytes, slice))
            .collect();
        let got = self.shared.read_spans_into_slices_with_post(
            &self.exp_part_path,
            &mut spans,
            self.post_permute.clone(),
        )?;
        if got < total_bytes {
            return Err(CudaError::InvalidArg(format!(
                "short shared chunk read: got {got} < {total_bytes}"
            )));
        }
        Ok(total_bytes)
    }
}

impl HostExpertDiskFallback for SharedBasaltDiskFallback {
    fn read_expert(
        &self,
        layer: usize,
        expert_id: usize,
        dst: &mut [u8],
    ) -> Result<usize, CudaError> {
        let entry = self
            .layout
            .entry(layer)
            .ok_or_else(|| CudaError::InvalidArg(format!("invalid expert layer {layer}")))?;
        if expert_id >= self.layout.n_expert {
            return Err(CudaError::InvalidArg(format!(
                "invalid expert_id {expert_id}"
            )));
        }
        let blob_bytes = entry.blob_bytes as usize;
        if dst.len() < blob_bytes {
            return Err(CudaError::InvalidArg(
                "dst buffer smaller than expert blob".into(),
            ));
        }
        let off = self.exp_sec_offset + entry.offset + (expert_id as u64) * entry.blob_bytes;
        let mut spans = [(off, &mut dst[..blob_bytes])];
        let got = self.shared.read_spans_into_slices_with_post(
            &self.exp_part_path,
            &mut spans,
            self.post_permute.clone(),
        )?;
        if got < blob_bytes {
            return Err(CudaError::InvalidArg(format!(
                "short shared expert read: got {got} < {blob_bytes}"
            )));
        }
        Ok(blob_bytes)
    }

    fn read_experts_batch(
        &self,
        layer: usize,
        reqs: &mut [(usize, &mut [u8])],
    ) -> Result<usize, CudaError> {
        if reqs.is_empty() {
            return Ok(0);
        }
        let entry = self
            .layout
            .entry(layer)
            .ok_or_else(|| CudaError::InvalidArg(format!("invalid expert layer {layer}")))?;
        let blob_bytes = entry.blob_bytes as usize;
        let expected = reqs
            .len()
            .checked_mul(blob_bytes)
            .ok_or_else(|| CudaError::InvalidArg("expert batch byte count overflow".into()))?;
        let mut spans: Vec<(u64, &mut [u8])> = Vec::with_capacity(reqs.len());
        for (expert_id, dst) in reqs.iter_mut() {
            if *expert_id >= self.layout.n_expert {
                return Err(CudaError::InvalidArg(format!(
                    "invalid expert_id {expert_id}"
                )));
            }
            if dst.len() < blob_bytes {
                return Err(CudaError::InvalidArg(
                    "dst buffer smaller than expert blob".into(),
                ));
            }
            let off = self.exp_sec_offset + entry.offset + (*expert_id as u64) * entry.blob_bytes;
            spans.push((off, &mut dst[..blob_bytes]));
        }
        let got = self.shared.read_spans_into_slices_with_post(
            &self.exp_part_path,
            &mut spans,
            self.post_permute.clone(),
        )?;
        if got < expected {
            return Err(CudaError::InvalidArg(format!(
                "short shared expert batch read: got {got} < {expected}"
            )));
        }
        Ok(expected)
    }

    fn read_experts_multi_layer(
        &self,
        reqs: &mut [(usize, usize, &mut [u8])],
    ) -> Result<usize, CudaError> {
        if reqs.is_empty() {
            return Ok(0);
        }
        let mut spans: Vec<(u64, &mut [u8])> = Vec::with_capacity(reqs.len());
        let mut expected = 0usize;
        for (layer, expert_id, dst) in reqs.iter_mut() {
            let entry = self
                .layout
                .entry(*layer)
                .ok_or_else(|| CudaError::InvalidArg(format!("invalid expert layer {layer}")))?;
            if *expert_id >= self.layout.n_expert {
                return Err(CudaError::InvalidArg(format!(
                    "invalid expert_id {expert_id}"
                )));
            }
            let blob_bytes = entry.blob_bytes as usize;
            if dst.len() < blob_bytes {
                return Err(CudaError::InvalidArg(
                    "dst buffer smaller than expert blob".into(),
                ));
            }
            let off = self.exp_sec_offset + entry.offset + (*expert_id as u64) * entry.blob_bytes;
            spans.push((off, &mut dst[..blob_bytes]));
            expected = expected.saturating_add(blob_bytes);
        }
        let got = self.shared.read_spans_into_slices_with_post(
            &self.exp_part_path,
            &mut spans,
            self.post_permute.clone(),
        )?;
        if got < expected {
            return Err(CudaError::InvalidArg(format!(
                "short shared multi-layer expert read: got {got} < {expected}"
            )));
        }
        Ok(expected)
    }
}

#[derive(Clone)]
pub(super) enum Mistral5DiskFallback {
    Private(Arc<BasaltUringDiskFallback>),
    Shared(Arc<SharedBasaltDiskFallback>),
}

impl Mistral5DiskFallback {
    pub(super) fn read_chunk(&self, chunk_idx: usize, dst: &mut [u8]) -> Result<usize, CudaError> {
        match self {
            Self::Private(p) => p.read_chunk(chunk_idx, dst),
            Self::Shared(s) => s.read_chunk(chunk_idx, dst),
        }
    }

    pub(super) fn as_dyn(&self) -> Arc<dyn HostExpertDiskFallback> {
        match self {
            Self::Private(p) => Arc::clone(p) as Arc<dyn HostExpertDiskFallback>,
            Self::Shared(s) => Arc::clone(s) as Arc<dyn HostExpertDiskFallback>,
        }
    }
}

impl HostExpertDiskFallback for Mistral5DiskFallback {
    fn read_expert(
        &self,
        layer: usize,
        expert_id: usize,
        dst: &mut [u8],
    ) -> Result<usize, CudaError> {
        match self {
            Self::Private(p) => p.read_expert(layer, expert_id, dst),
            Self::Shared(s) => s.read_expert(layer, expert_id, dst),
        }
    }

    fn read_experts_batch(
        &self,
        layer: usize,
        reqs: &mut [(usize, &mut [u8])],
    ) -> Result<usize, CudaError> {
        match self {
            Self::Private(p) => p.read_experts_batch(layer, reqs),
            Self::Shared(s) => s.read_experts_batch(layer, reqs),
        }
    }

    fn read_experts_multi_layer(
        &self,
        reqs: &mut [(usize, usize, &mut [u8])],
    ) -> Result<usize, CudaError> {
        match self {
            Self::Private(p) => p.read_experts_multi_layer(reqs),
            Self::Shared(s) => s.read_experts_multi_layer(reqs),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct MoeWeightPtrs {
    pub(super) moe_idx: usize,
    pub(super) moe_read: CuDevicePtr,
    pub(super) moe_norm: CuDevicePtr,
    pub(super) moe_router: MatrixWeightPtr,
    pub(super) moe_router_bias: CuDevicePtr,
    pub(super) moe_lat_down: MatrixWeightPtr,
    pub(super) moe_lat_norm: CuDevicePtr,
    pub(super) moe_lat_up: MatrixWeightPtr,
    pub(super) ffn_read: CuDevicePtr,
    pub(super) ffn_norm: CuDevicePtr,
    pub(super) ffn_write: CuDevicePtr,
    pub(super) ffn_retain: CuDevicePtr,
    pub(super) shexp_up: MatrixWeightPtr,
    pub(super) shexp_down: MatrixWeightPtr,
}

#[derive(Clone, Copy)]
pub(super) enum BlockWeightPtrs {
    Gdp {
        spec: Mistral5BlockSpec,
        gdp_idx: usize,
        attn_read: CuDevicePtr,
        attn_norm: CuDevicePtr,
        attn_write: CuDevicePtr,
        attn_retain: CuDevicePtr,
        gdp_in: MatrixWeightPtr,
        gdp_ab: MatrixWeightPtr,
        gdp_conv: CuDevicePtr,
        gdp_a_log: CuDevicePtr,
        gdp_dt_bias: CuDevicePtr,
        gdp_norm: CuDevicePtr,
        gdp_out: MatrixWeightPtr,
        moe: Option<MoeWeightPtrs>,
    },
    Sdsa {
        spec: Mistral5BlockSpec,
        sdsa_idx: usize,
        attn_read: CuDevicePtr,
        attn_norm: CuDevicePtr,
        attn_write: CuDevicePtr,
        attn_retain: CuDevicePtr,
        attn_qkv: MatrixWeightPtr,
        attn_out: MatrixWeightPtr,
        idx_q: MatrixWeightPtr,
        idx_kw: MatrixWeightPtr,
        idx_q_norm: CuDevicePtr,
        idx_q_norm_b: CuDevicePtr,
        idx_k_norm: CuDevicePtr,
        idx_k_norm_b: CuDevicePtr,
        moe: Option<MoeWeightPtrs>,
    },
    Mlp {
        spec: Mistral5BlockSpec,
        ffn_read: CuDevicePtr,
        ffn_norm: CuDevicePtr,
        ffn_write: CuDevicePtr,
        ffn_retain: CuDevicePtr,
        ffn_up: MatrixWeightPtr,
        ffn_down: MatrixWeightPtr,
    },
}

#[derive(Clone, Copy)]
pub(super) struct MtpWeightPtrs {
    pub(super) enorm: CuDevicePtr,
    pub(super) hnorm: CuDevicePtr,
    pub(super) eh_proj: MatrixWeightPtr,
    pub(super) attn_norm: CuDevicePtr,
    pub(super) attn_qkv: MatrixWeightPtr,
    pub(super) attn_out: MatrixWeightPtr,
    pub(super) idx_q: MatrixWeightPtr,
    pub(super) idx_kw: MatrixWeightPtr,
    pub(super) idx_q_norm: CuDevicePtr,
    pub(super) idx_q_norm_b: CuDevicePtr,
    pub(super) idx_k_norm: CuDevicePtr,
    pub(super) idx_k_norm_b: CuDevicePtr,
    pub(super) ffn_norm: CuDevicePtr,
    pub(super) moe_norm: CuDevicePtr,
    pub(super) moe_router: MatrixWeightPtr,
    pub(super) moe_router_bias: CuDevicePtr,
    pub(super) moe_lat_down: MatrixWeightPtr,
    pub(super) moe_lat_norm: CuDevicePtr,
    pub(super) moe_lat_up: MatrixWeightPtr,
    pub(super) shexp_up: MatrixWeightPtr,
    pub(super) shexp_down: MatrixWeightPtr,
    pub(super) norm: CuDevicePtr,
}

pub(super) const MAX_CKPT_RING_ENTRIES: usize = 6;

pub(super) struct SeqRuntimeState {
    pub(super) pos: usize,
    pub(super) page_handles: Vec<Vec<KvPageHandle>>,
    pub(super) block_tables: Vec<Vec<u32>>,
    pub(super) s_state_buf: CuDevicePtr,
    pub(super) last_h_final: CuDevicePtr,
    pub(super) has_last_h: bool,
    pub(super) mtp_pos: usize,
    pub(super) mtp_page_handles: Vec<KvPageHandle>,
    pub(super) mtp_block_table: Vec<u32>,
    pub(super) aligned_ckpt: Option<(usize, Arc<Vec<u8>>)>,
    pub(super) pinned_prefill_ckpt: Option<(usize, Arc<Vec<u8>>)>,
    pub(super) ckpt_ring: Vec<(usize, Arc<Vec<u8>>)>,
}

impl SeqRuntimeState {
    pub(super) fn record_aligned_ckpt(&mut self, pos: usize, buf: Vec<u8>) {
        let arc = Arc::new(buf);
        if let Some((prev_pos, prev_buf)) = self.aligned_ckpt.take()
            && prev_pos < pos
        {
            self.ckpt_ring.retain(|(p, _)| *p != prev_pos);
            self.ckpt_ring.push((prev_pos, prev_buf));
            if self.ckpt_ring.len() > MAX_CKPT_RING_ENTRIES {
                let excess = self.ckpt_ring.len() - MAX_CKPT_RING_ENTRIES;
                self.ckpt_ring.drain(..excess);
            }
        }
        self.aligned_ckpt = Some((pos, arc));
    }

    pub(super) fn reset_ckpts(&mut self, single: Option<(usize, Vec<u8>)>) {
        self.ckpt_ring.clear();
        self.pinned_prefill_ckpt = None;
        self.aligned_ckpt = single.map(|(p, b)| (p, Arc::new(b)));
    }

    pub(super) fn truncate_ckpts_above(&mut self, max_pos: usize) {
        self.ckpt_ring.retain(|(p, _)| *p <= max_pos);
        if let Some((p, _)) = self.pinned_prefill_ckpt
            && p > max_pos
        {
            self.pinned_prefill_ckpt = None;
        }
        if let Some((p, _)) = self.aligned_ckpt
            && p > max_pos
        {
            self.aligned_ckpt = self.ckpt_ring.pop();
        }
    }

    pub(super) fn find_ckpt_exact(&self, target_pos: usize) -> Option<Arc<Vec<u8>>> {
        if let Some((p, ref buf)) = self.aligned_ckpt
            && p == target_pos
        {
            return Some(Arc::clone(buf));
        }
        if let Some((p, ref buf)) = self.pinned_prefill_ckpt
            && p == target_pos
        {
            return Some(Arc::clone(buf));
        }
        self.ckpt_ring
            .iter()
            .rev()
            .find(|(p, _)| *p == target_pos)
            .map(|(_, buf)| Arc::clone(buf))
    }

    pub(super) fn ckpt_positions_le(&self, max_pos: usize) -> Vec<usize> {
        let mut out = Vec::with_capacity(MAX_CKPT_RING_ENTRIES + 2);
        let mut push_if = |p: usize| {
            if p > 0 && p <= max_pos && !out.contains(&p) {
                out.push(p);
            }
        };
        if let Some((p, _)) = self.aligned_ckpt {
            push_if(p);
        }
        if let Some((p, _)) = self.pinned_prefill_ckpt {
            push_if(p);
        }
        for &(p, _) in &self.ckpt_ring {
            push_if(p);
        }
        out.sort_unstable_by(|a, b| b.cmp(a));
        out
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct DraftChainGraphKey {
    pub(super) batch: usize,
    pub(super) depth: usize,
    pub(super) kv_bucket: usize,
    pub(super) record_eids: bool,
    pub(super) use_mtp_bell: bool,
    pub(super) profile_timestamps: bool,
    pub(super) has_adapter: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct GraphKey {
    pub(super) batch_size: usize,
    pub(super) tokens_per_seq: usize,
    pub(super) kv_bucket: usize,
    pub(super) all_on_card: bool,
    pub(super) record_gdp_replay: bool,
    pub(super) hybrid_cold_split: bool,
    pub(super) single_graph_bell: bool,
    pub(super) use_vhead: bool,
    pub(super) profile_timestamps: bool,
    pub(super) has_adapter: bool,
}

#[derive(Clone, Copy)]
pub(super) enum SegmentKind {
    Normal,
    MoERingEnd,
    MoEOverlapEnd,
    MoEHybridMetaEnd { moe_idx: usize },
    MoEHybridOverlapEnd,
}

pub(super) struct CapturedMistral5Graph {
    pub(super) graph: SegmentedCudaGraph,
    pub(super) seg_kinds: Vec<SegmentKind>,
}

pub(super) type ForwardOutputs = (Vec<Mistral5ForwardOutput>, Vec<(u32, f32)>);

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Mistral5PhaseProfile {
    pub dense_bytes: usize,
    pub scratch_bytes: usize,
    pub staging_bytes: usize,
    pub seq_states_bytes: usize,
    pub arena_bytes: usize,
    pub arena_total_blocks: usize,
    pub expert_slots_total: usize,
    pub expert_slots_l0: usize,
    pub expert_slots_l9: usize,
    pub expert_slots_l28: usize,
    pub host_vmm_mapped_bytes: usize,
    pub host_mmap_thp_chunks: usize,
    pub cold_weights_bytes: u64,
    pub load_bytes: u64,
    pub load_ms: f64,
    pub load_gb_s: f64,
    pub load_embd_ms: f64,
    pub load_dense_ms: f64,
    pub load_experts_ms: f64,
    pub load_vram_cache_ms: f64,
    pub load_mem_checkpoints: Vec<MemAuditSnapshot>,
    pub prefill_calls: u64,
    pub prefill_tokens: u64,
    pub prefill_chunks: u64,
    pub prefill_embd_ns: u64,
    pub prefill_gdp_ns: u64,
    pub prefill_gdp_linear_ns: u64,
    pub prefill_gdp_gram_ns: u64,
    pub prefill_gdp_scan_ns: u64,
    pub prefill_sdsa_ns: u64,
    pub prefill_sdsa_linear_ns: u64,
    pub prefill_sdsa_scores_ns: u64,
    pub prefill_sdsa_topk_ns: u64,
    pub prefill_sdsa_attend_ns: u64,
    pub prefill_mlp_ns: u64,
    pub prefill_moe_router_ns: u64,
    pub prefill_meta_sync_ns: u64,
    pub prefill_moe_hot_gemm_ns: u64,
    pub prefill_moe_h2d_ns: u64,
    pub prefill_moe_cold_gemm_ns: u64,
    pub prefill_moe_unpatch_ns: u64,
    pub prefill_moe_promo_ns: u64,
    pub prefill_moe_finish_ns: u64,
    pub prefill_lm_head_ns: u64,
    pub prefill_cold_experts_staged: u64,
    pub prefill_h2d_syncs: u64,
    pub decode_calls: u64,
    pub decode_setup_ns: u64,
    pub decode_graph_launch_ns: u64,
    pub decode_ring_sync_ns: u64,
    pub decode_bell_wait_ns: u64,
    pub decode_post_dtoh_ns: u64,
    pub decode_promo_ns: u64,
    pub decode_gpu_gdp_ns: u64,
    pub decode_gpu_sdsa_ns: u64,
    pub decode_gpu_mlp_ns: u64,
    pub decode_gpu_moe_router_ns: u64,
    pub decode_gpu_moe_gpu_ns: u64,
    pub decode_gpu_moe_finish_ns: u64,
    pub decode_gpu_lm_head_ns: u64,
    pub mtp_draft_calls: u64,
    pub mtp_draft_steps: u64,
    pub mtp_draft_h2d_ns: u64,
    pub mtp_draft_compute_ns: u64,
    pub mtp_draft_dtoh_ns: u64,
    pub mtp_commit_calls: u64,
    pub mtp_commit_ns: u64,
}

impl Mistral5PhaseProfile {
    pub fn reset_runtime_counters(&mut self) {
        self.prefill_calls = 0;
        self.prefill_tokens = 0;
        self.prefill_chunks = 0;
        self.prefill_embd_ns = 0;
        self.prefill_gdp_ns = 0;
        self.prefill_gdp_linear_ns = 0;
        self.prefill_gdp_gram_ns = 0;
        self.prefill_gdp_scan_ns = 0;
        self.prefill_sdsa_ns = 0;
        self.prefill_sdsa_linear_ns = 0;
        self.prefill_sdsa_scores_ns = 0;
        self.prefill_sdsa_topk_ns = 0;
        self.prefill_sdsa_attend_ns = 0;
        self.prefill_mlp_ns = 0;
        self.prefill_moe_router_ns = 0;
        self.prefill_meta_sync_ns = 0;
        self.prefill_moe_hot_gemm_ns = 0;
        self.prefill_moe_h2d_ns = 0;
        self.prefill_moe_cold_gemm_ns = 0;
        self.prefill_moe_unpatch_ns = 0;
        self.prefill_moe_promo_ns = 0;
        self.prefill_moe_finish_ns = 0;
        self.prefill_lm_head_ns = 0;
        self.prefill_cold_experts_staged = 0;
        self.prefill_h2d_syncs = 0;
        self.decode_calls = 0;
        self.decode_setup_ns = 0;
        self.decode_graph_launch_ns = 0;
        self.decode_ring_sync_ns = 0;
        self.decode_bell_wait_ns = 0;
        self.decode_post_dtoh_ns = 0;
        self.decode_promo_ns = 0;
        self.decode_gpu_gdp_ns = 0;
        self.decode_gpu_sdsa_ns = 0;
        self.decode_gpu_mlp_ns = 0;
        self.decode_gpu_moe_router_ns = 0;
        self.decode_gpu_moe_gpu_ns = 0;
        self.decode_gpu_moe_finish_ns = 0;
        self.decode_gpu_lm_head_ns = 0;
        self.mtp_draft_calls = 0;
        self.mtp_draft_steps = 0;
        self.mtp_draft_h2d_ns = 0;
        self.mtp_draft_compute_ns = 0;
        self.mtp_draft_dtoh_ns = 0;
        self.mtp_commit_calls = 0;
        self.mtp_commit_ns = 0;
    }
}

#[derive(Clone)]
pub struct Mistral5LoadOptions {
    pub max_ram_bytes: Option<u64>,
    pub max_vram_arena_bytes: Option<usize>,
    pub expert_cache_slots: Option<usize>,
    pub nvrtc_cache_dir: Option<PathBuf>,
    pub verify_section_checksums: bool,
    pub use_mtp: bool,
    pub abl4: Option<(Abl4File, f32)>,
    pub lora: Option<(DenseLoraFile, f32)>,
    pub moe_worker_cores: Option<Vec<usize>>,
    pub io_core: Option<usize>,
    pub kv_dtype: DType,
    pub vram_broker: Option<Arc<VramBroker>>,
    pub shared_bell: Option<Arc<SharedMoeBell>>,
    pub shared_uring: Option<Arc<SharedUringDiskFallback>>,
    pub host_memory_broker: Option<Arc<HostMemoryBroker>>,
}

impl fmt::Debug for Mistral5LoadOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Mistral5LoadOptions")
            .field("max_ram_bytes", &self.max_ram_bytes)
            .field("max_vram_arena_bytes", &self.max_vram_arena_bytes)
            .field("expert_cache_slots", &self.expert_cache_slots)
            .field("nvrtc_cache_dir", &self.nvrtc_cache_dir)
            .field("verify_section_checksums", &self.verify_section_checksums)
            .field("use_mtp", &self.use_mtp)
            .field("has_abl4", &self.abl4.is_some())
            .field("has_lora", &self.lora.is_some())
            .field("moe_worker_cores", &self.moe_worker_cores)
            .field("io_core", &self.io_core)
            .field("kv_dtype", &self.kv_dtype)
            .field("has_vram_broker", &self.vram_broker.is_some())
            .field("has_shared_bell", &self.shared_bell.is_some())
            .field("has_shared_uring", &self.shared_uring.is_some())
            .field("has_host_memory_broker", &self.host_memory_broker.is_some())
            .finish()
    }
}

impl Default for Mistral5LoadOptions {
    fn default() -> Self {
        Self {
            max_ram_bytes: None,
            max_vram_arena_bytes: None,
            expert_cache_slots: None,
            nvrtc_cache_dir: None,
            verify_section_checksums: false,
            use_mtp: true,
            abl4: None,
            lora: None,
            moe_worker_cores: None,
            io_core: None,
            kv_dtype: DType::MxFp8,
            vram_broker: None,
            shared_bell: None,
            shared_uring: None,
            host_memory_broker: None,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct ActivationScratch {
    pub(super) slab_ptr: CuDevicePtr,
    pub(super) chunk_cap: usize,
    pub(super) embd_bf16: CuDevicePtr,
    pub(super) streams: CuDevicePtr,
    pub(super) x_attn: CuDevicePtr,
    pub(super) x_routed: CuDevicePtr,
    pub(super) x_ffn: CuDevicePtr,
    pub(super) w_upd: CuDevicePtr,
    pub(super) routed_out: CuDevicePtr,
    pub(super) sh_out: CuDevicePtr,
    pub(super) gdp_proj: CuDevicePtr,
    pub(super) gdp_ab: CuDevicePtr,
    pub(super) gdp_conv_y: CuDevicePtr,
    pub(super) gdp_o: CuDevicePtr,
    pub(super) gdp_gn: CuDevicePtr,
    pub(super) gdp_qn: CuDevicePtr,
    pub(super) gdp_kn: CuDevicePtr,
    pub(super) gdp_vn: CuDevicePtr,
    pub(super) gdp_dec: CuDevicePtr,
    pub(super) gdp_beta: CuDevicePtr,
    pub(super) gdp_gkk: CuDevicePtr,
    pub(super) gdp_gkq: CuDevicePtr,
    pub(super) sdsa_qkv: CuDevicePtr,
    pub(super) sdsa_ln_q: CuDevicePtr,
    pub(super) sdsa_idx_q: CuDevicePtr,
    pub(super) sdsa_idx_kw: CuDevicePtr,
    pub(super) sdsa_qf: CuDevicePtr,
    pub(super) sdsa_qw: CuDevicePtr,
    pub(super) sdsa_attn_cat: CuDevicePtr,
    pub(super) sdsa_sel_indices: CuDevicePtr,
    pub(super) sdsa_sel_counts: CuDevicePtr,
    pub(super) sdsa_scores: CuDevicePtr,
    pub(super) sdsa_scores_cap_elems: usize,
    pub(super) sdsa_topk_scratch: CuDevicePtr,
    pub(super) sdsa_topk_scratch_bytes: usize,
    pub(super) sdsa_k_panels: CuDevicePtr,
    pub(super) sdsa_k_panels_cap_keys: usize,
    pub(super) sdsa_q_panels: CuDevicePtr,
    pub(super) sdsa_running_cand: CuDevicePtr,
    pub(super) sdsa_running_min: CuDevicePtr,
    pub(super) sdsa_running_cnt: CuDevicePtr,
    pub(super) moe_router_logits: CuDevicePtr,
    pub(super) moe_expert_ids: CuDevicePtr,
    pub(super) moe_expert_weights: CuDevicePtr,
    pub(super) moe_lat: CuDevicePtr,
    pub(super) moe_exp_h: CuDevicePtr,
    pub(super) moe_gpu_out: CuDevicePtr,
    pub(super) moe_lat_sum: CuDevicePtr,
    pub(super) moe_lat_normed: CuDevicePtr,
    pub(super) moe_task_cpu_slot: CuDevicePtr,
    pub(super) shexp_h: CuDevicePtr,
    pub(super) ffn_h: CuDevicePtr,
    pub(super) bf16_x_tmp: CuDevicePtr,
    pub(super) logits_f32: CuDevicePtr,
    pub(super) mxfp8_scratch: CuDevicePtr,
    pub(super) mxfp8_scratch_bytes: usize,
    pub(super) mtp_cat: CuDevicePtr,
    pub(super) mtp_x: CuDevicePtr,
    pub(super) mtp_res: CuDevicePtr,
    pub(super) mtp_pre_norm: CuDevicePtr,
    pub(super) mtp_hn: CuDevicePtr,
    pub(super) argmax_idx: CuDevicePtr,
    pub(super) argmax_val: CuDevicePtr,
    pub(super) prefill_tok_ids: CuDevicePtr,
    pub(super) prefill_group_eids: [CuDevicePtr; 3],
    pub(super) prefill_group_offs: [CuDevicePtr; 3],
    pub(super) prefill_sorted_tids: [CuDevicePtr; 3],
    pub(super) prefill_w4a8_blk_off: CuDevicePtr,
    pub(super) prefill_exp_tab: [CuDevicePtr; 2],
    pub(super) prefill_scatter_tids: [CuDevicePtr; 2],
    pub(super) verify_gdp_proj: CuDevicePtr,
    pub(super) verify_gdp_ab: CuDevicePtr,
    pub(super) verify_h_finals: CuDevicePtr,
    pub(super) decode_moe_exp_h: CuDevicePtr,
    pub(super) decode_moe_q_scratch: CuDevicePtr,
    pub(super) decode_moe_q_scratch_bytes: usize,
    pub(super) subset_lm_head_scratch: CuDevicePtr,
    pub(super) subset_lm_head_scratch_bytes: usize,
    pub(super) head_proxy_scratch: CuDevicePtr,
    pub(super) head_proxy_scratch_bytes: usize,
}

#[derive(Clone, Copy)]
pub(super) struct StepParamBuffers {
    pub(super) slab_ptr: CuDevicePtr,
    pub(super) pos: CuDevicePtr,
    pub(super) kv_lens: CuDevicePtr,
    pub(super) seq_ids: CuDevicePtr,
    pub(super) block_tables: CuDevicePtr,
    pub(super) block_table_stride: usize,
    pub(super) s_state_ptrs: CuDevicePtr,
    pub(super) conv_state_ptrs: CuDevicePtr,
    pub(super) expert_tables: CuDevicePtr,
    pub(super) task_tok_ids_b1: CuDevicePtr,
    pub(super) task_tok_ids_b2: CuDevicePtr,
    pub(super) seq_counter: CuDevicePtr,
    #[allow(dead_code)]
    pub(super) layer_seq: CuDevicePtr,
    pub(super) step_topk_ids: CuDevicePtr,
    pub(super) mtp_pos: CuDevicePtr,
    pub(super) mtp_kv_len: CuDevicePtr,
    pub(super) mtp_block_table: CuDevicePtr,
    pub(super) mtp_block_table_stride: usize,
    pub(super) prefill_positions: CuDevicePtr,
    pub(super) draft_chain_pos: CuDevicePtr,
    pub(super) draft_chain_kv_len: CuDevicePtr,
    pub(super) draft_chain_tokens: CuDevicePtr,
    pub(super) draft_chain_probs: CuDevicePtr,
    pub(super) draft_chain_eids: CuDevicePtr,
    pub(super) draft_vocab_ids: CuDevicePtr,
    pub(super) decode_stamps_dev: CuDevicePtr,
    pub(super) draft_stamps_dev: CuDevicePtr,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SubPhaseTiming {
    pub sum_ns: u64,
    pub max_ns: u64,
}

impl SubPhaseTiming {
    pub fn record(&mut self, ns: u64) {
        self.sum_ns = self.sum_ns.saturating_add(ns);
        self.max_ns = self.max_ns.max(ns);
    }

    pub fn avg_us(&self, calls: u64) -> f64 {
        if calls == 0 {
            0.0
        } else {
            self.sum_ns as f64 / (calls as f64 * 1000.0)
        }
    }

    pub fn max_us(&self) -> f64 {
        self.max_ns as f64 / 1000.0
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerGpuTiming {
    pub block_idx: usize,
    pub kind: String,
    pub expert_layer: Option<usize>,
    pub calls: u64,
    pub gdp_linear: SubPhaseTiming,
    pub gdp_scan: SubPhaseTiming,
    pub sdsa: SubPhaseTiming,
    pub shexp: SubPhaseTiming,
    pub mlp: SubPhaseTiming,
    pub moe_router: SubPhaseTiming,
    pub moe_gpu: SubPhaseTiming,
    pub bell_wait_exposed: SubPhaseTiming,
    pub bell_overlapped: SubPhaseTiming,
    pub moe_finish: SubPhaseTiming,
    pub total: SubPhaseTiming,
}

impl LayerGpuTiming {
    pub fn reset_counters(&mut self) {
        self.calls = 0;
        self.gdp_linear = SubPhaseTiming::default();
        self.gdp_scan = SubPhaseTiming::default();
        self.sdsa = SubPhaseTiming::default();
        self.shexp = SubPhaseTiming::default();
        self.mlp = SubPhaseTiming::default();
        self.moe_router = SubPhaseTiming::default();
        self.moe_gpu = SubPhaseTiming::default();
        self.bell_wait_exposed = SubPhaseTiming::default();
        self.bell_overlapped = SubPhaseTiming::default();
        self.moe_finish = SubPhaseTiming::default();
        self.total = SubPhaseTiming::default();
    }

    pub fn to_profile_entry(&self) -> Mistral5LayerProfileEntry {
        let c = self.calls;
        Mistral5LayerProfileEntry {
            block_idx: self.block_idx,
            kind: self.kind.clone(),
            expert_layer: self.expert_layer,
            calls: c,
            gdp_linear_us: self.gdp_linear.avg_us(c),
            gdp_scan_us: self.gdp_scan.avg_us(c),
            sdsa_us: self.sdsa.avg_us(c),
            shexp_us: self.shexp.avg_us(c),
            mlp_us: self.mlp.avg_us(c),
            moe_router_us: self.moe_router.avg_us(c),
            moe_gpu_us: self.moe_gpu.avg_us(c),
            bell_wait_exposed_us: self.bell_wait_exposed.avg_us(c),
            bell_overlapped_us: self.bell_overlapped.avg_us(c),
            moe_finish_us: self.moe_finish.avg_us(c),
            total_us: self.total.avg_us(c),
            max_total_us: self.total.max_us(),
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuPhaseBucket {
    pub steps: u64,
    pub gdp_linear_ns: u64,
    pub gdp_scan_ns: u64,
    pub sdsa_ns: u64,
    pub shexp_ns: u64,
    pub mlp_ns: u64,
    pub moe_router_ns: u64,
    pub moe_gpu_ns: u64,
    pub moe_finish_ns: u64,
    pub bell_wait_exposed_ns: u64,
    pub bell_overlapped_ns: u64,
    pub lm_head_ns: u64,
    pub sampler_ns: u64,
    pub step_gpu_total_ns: u64,
    pub step_gpu_active_ns: u64,
    pub layers: Vec<LayerGpuTiming>,
}

impl GpuPhaseBucket {
    pub fn reset_counters(&mut self) {
        self.steps = 0;
        self.gdp_linear_ns = 0;
        self.gdp_scan_ns = 0;
        self.sdsa_ns = 0;
        self.shexp_ns = 0;
        self.mlp_ns = 0;
        self.moe_router_ns = 0;
        self.moe_gpu_ns = 0;
        self.moe_finish_ns = 0;
        self.bell_wait_exposed_ns = 0;
        self.bell_overlapped_ns = 0;
        self.lm_head_ns = 0;
        self.sampler_ns = 0;
        self.step_gpu_total_ns = 0;
        self.step_gpu_active_ns = 0;
        for l in &mut self.layers {
            l.reset_counters();
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuTimestampProfile {
    pub decode_k1: GpuPhaseBucket,
    pub verify: GpuPhaseBucket,
    pub layers_all: Vec<LayerGpuTiming>,
    pub lm_head_mode: String,
    pub draft_steps: u64,
    pub draft_backbone_ns: u64,
    pub draft_head_ns: u64,
    pub draft_head_mode: String,
}

impl GpuTimestampProfile {
    pub(super) fn for_blocks(blocks: &[BlockWeightPtrs]) -> Self {
        let template = init_layer_gpu_timings(blocks);
        Self {
            decode_k1: GpuPhaseBucket {
                layers: template.clone(),
                ..Default::default()
            },
            verify: GpuPhaseBucket {
                layers: template.clone(),
                ..Default::default()
            },
            layers_all: template,
            lm_head_mode: String::new(),
            draft_steps: 0,
            draft_backbone_ns: 0,
            draft_head_ns: 0,
            draft_head_mode: String::new(),
        }
    }

    pub fn reset_counters(&mut self) {
        self.decode_k1.reset_counters();
        self.verify.reset_counters();
        for l in &mut self.layers_all {
            l.reset_counters();
        }
        self.lm_head_mode.clear();
        self.draft_steps = 0;
        self.draft_backbone_ns = 0;
        self.draft_head_ns = 0;
        self.draft_head_mode.clear();
    }
}

fn init_layer_gpu_timings(blocks: &[BlockWeightPtrs]) -> Vec<LayerGpuTiming> {
    let mut out = Vec::with_capacity(blocks.len());
    for (idx, b) in blocks.iter().enumerate() {
        let (kind, expert_layer) = match b {
            BlockWeightPtrs::Gdp { moe: Some(m), .. } => ("gdp_moe", Some(m.moe_idx)),
            BlockWeightPtrs::Gdp { moe: None, .. } => ("gdp", None),
            BlockWeightPtrs::Sdsa { moe: Some(m), .. } => ("sdsa_moe", Some(m.moe_idx)),
            BlockWeightPtrs::Sdsa { moe: None, .. } => ("sdsa", None),
            BlockWeightPtrs::Mlp { .. } => ("mlp", None),
        };
        out.push(LayerGpuTiming {
            block_idx: idx,
            kind: kind.to_string(),
            expert_layer,
            ..Default::default()
        });
    }
    out
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Mistral5GpuPhasesUs {
    pub decode_k1_steps: u64,
    pub verify_steps: u64,
    pub draft_steps: u64,
    pub gdp_linear_us: f64,
    pub gdp_scan_us: f64,
    pub sdsa_us: f64,
    pub shexp_us: f64,
    pub mlp_us: f64,
    pub moe_router_us: f64,
    pub moe_gpu_us: f64,
    pub moe_finish_us: f64,
    pub bell_wait_exposed_us: f64,
    pub bell_overlapped_us: f64,
    pub lm_head_us: f64,
    pub lm_head_mode: String,
    pub draft_backbone_us: f64,
    pub draft_head_us: f64,
    pub draft_head_mode: String,
    pub sampler_us: f64,
    pub step_gpu_total_us: f64,
    pub step_gpu_active_us: f64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Mistral5LayerProfileEntry {
    pub block_idx: usize,
    pub kind: String,
    pub expert_layer: Option<usize>,
    pub calls: u64,
    pub gdp_linear_us: f64,
    pub gdp_scan_us: f64,
    pub sdsa_us: f64,
    pub shexp_us: f64,
    pub mlp_us: f64,
    pub moe_router_us: f64,
    pub moe_gpu_us: f64,
    pub bell_wait_exposed_us: f64,
    pub bell_overlapped_us: f64,
    pub moe_finish_us: f64,
    pub total_us: f64,
    pub max_total_us: f64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ExpertLayerMapEntry {
    pub expert_layer: usize,
    pub block_idx: usize,
    pub role: String,
    pub vram_slots: usize,
    pub total_experts: usize,
    pub all_resident: bool,
    pub decode_vram_hits: u64,
    pub decode_ram_hits: u64,
    pub decode_disk_misses: u64,
    pub decode_vram_hit_pct: f64,
    pub total_vram_hits: u64,
    pub total_ram_hits: u64,
    pub total_disk_misses: u64,
    pub promotions: u64,
    pub evictions: u64,
    pub disk_fallback_ms: f64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Mistral5RooflineDetail {
    pub mem_clock_khz: i32,
    pub mem_bus_width_bits: i32,
    pub vram_roofline_gb_s: f64,
    pub achieved_vram_gb_s_gpu_active: f64,
    pub achieved_vram_gb_s_wall: f64,
    pub vram_roofline_util_pct: f64,
    pub achieved_cpu_bell_gb_s: f64,
    pub avg_gpu_bytes_per_step: u64,
    pub total_gpu_bytes: u64,
    pub decode_steps: u64,
    pub sum_step_gpu_active_ns: u64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Mistral5VheadStats {
    pub vhead_steps: u64,
    pub vhead_cols: u64,
    pub vhead_fallback_steps: u64,
    pub vhead_fallback_cols: u64,
    pub vhead_rescored_rows_total: u64,
    pub vhead_avg_rescored_rows: f64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Mistral5ProfileDetail {
    pub profile_timestamps_enabled: bool,
    pub gpu_phases: Mistral5GpuPhasesUs,
    pub raw_timestamps: GpuTimestampProfile,
    pub layers: Vec<Mistral5LayerProfileEntry>,
    pub expert_map: Vec<ExpertLayerMapEntry>,
    pub roofline: Mistral5RooflineDetail,
    pub vhead: Mistral5VheadStats,
    pub decode_wall_ns: u64,
    pub bell_bytes: u64,
    pub bell_busy_ns: u64,
}

pub(super) struct WidePrefillLoan {
    pub(super) saved_scratch: Option<ActivationScratch>,
    pub(super) saved_staging_slots: Vec<CuDevicePtr>,
    pub(super) loan_start_hi: usize,
    pub(super) shrunk_experts: bool,
    pub(super) full_layer_staging: bool,
}

#[derive(Default)]
pub(super) struct SubPhaseTimers {
    pub(super) gdp_linear_ns: AtomicU64,
    pub(super) gdp_gram_ns: AtomicU64,
    pub(super) gdp_scan_ns: AtomicU64,
    pub(super) sdsa_linear_ns: AtomicU64,
    pub(super) sdsa_scores_ns: AtomicU64,
    pub(super) sdsa_topk_ns: AtomicU64,
    pub(super) sdsa_attend_ns: AtomicU64,
}

impl SubPhaseTimers {
    pub(super) fn reset(&self) {
        self.gdp_linear_ns.store(0, Ordering::Relaxed);
        self.gdp_gram_ns.store(0, Ordering::Relaxed);
        self.gdp_scan_ns.store(0, Ordering::Relaxed);
        self.sdsa_linear_ns.store(0, Ordering::Relaxed);
        self.sdsa_scores_ns.store(0, Ordering::Relaxed);
        self.sdsa_topk_ns.store(0, Ordering::Relaxed);
        self.sdsa_attend_ns.store(0, Ordering::Relaxed);
    }
}

#[derive(Debug, Clone, Copy)]
pub struct VisionEncodeStats {
    pub plan: ImagePlan,
    pub encode_ms: f64,
    pub cache_hit: bool,
    pub borrowed_sbs: usize,
    pub shrunk_expert_sbs: usize,
    pub vram_delta_bytes: i64,
}

pub(super) struct Mistral5VisionState {
    pub(super) encoder: VisionEncoder,
    pub(super) cache: VisionMediaCache,
    pub(super) splice_src_host: MappedBellBuffer,
    pub(super) splice_dst_host: MappedBellBuffer,
    pub(super) splice_ev: OwnedCuEvent,
    pub(super) splice_in_use: bool,
}

pub struct Mistral5Model {
    pub(super) bell: Option<Mistral5Bell>,
    pub(super) bell_ctrl: MappedBellBuffer,
    pub(super) bell_payload: MappedBellBuffer,
    pub(super) bell_bank_tasks: usize,
    pub(super) in_flight_promotions: Vec<InFlightPromotionBatch>,
    pub(super) _host_broker_reg: Option<HostBrokerRegistration>,
    pub(super) expert_store: Arc<HostVmmExpertStore>,
    pub(super) disk_fallback: Mistral5DiskFallback,
    pub(super) host_embd: HostTokenEmbd,
    pub(super) embd_gather_host: PinnedHostMmap,
    pub(super) prefill_eids_host: PinnedHostMmap,
    pub(super) prefill_tail_eids_host: PinnedHostMmap,
    pub(super) prefill_lat_host: MappedBellBuffer,
    pub(super) cpu_lat_tids_host: MappedBellBuffer,
    pub(super) prefill_scatter_tids_host: [PinnedHostMmap; 2],
    pub(super) prefill_meta_host: [PinnedHostMmap; 3],
    pub(super) prefill_tab_host: [PinnedHostMmap; 2],
    pub(super) vram_table_host: [PinnedHostMmap; 2],
    pub(super) mtp_tab_host: PinnedHostMmap,
    pub(super) step_scalars_host: PinnedHostMmap,
    pub(super) s_ptrs_host: PinnedHostMmap,
    pub(super) mtp_bt_host: PinnedHostMmap,
    pub(super) mtp_draft_embd_host: PinnedHostMmap,
    pub(super) mtp_draft_scalars_host: PinnedHostMmap,
    pub(super) draft_vocab_dyn_host: PinnedHostMmap,
    pub(super) decode_readback_host: PinnedHostMmap,
    pub(super) logits_readback_host: PinnedHostMmap,
    pub(super) h_finals_readback_host: PinnedHostMmap,
    pub(super) rt: Arc<CudaRuntime>,
    pub(super) kernels: Arc<KernelLibrary>,
    pub(super) gemm: Arc<NvrtcGemmBackend>,
    pub(super) aux: AuxKernelLib,
    pub(super) basalt_path: PathBuf,
    pub(super) m5_config: Mistral5Config,
    pub(super) model_config: ModelConfig,
    pub(super) topology: ModelTopology,
    pub(super) dense_buf: GpuBuffer,
    pub(super) dense_slab: CuDevicePtr,
    pub(super) dense_bytes: usize,
    pub(super) output_weight: MatrixWeightPtr,
    pub(super) head_proxy_buf: GpuBuffer,
    pub(super) head_proxy: CuDevicePtr,
    pub(super) head_proxy_bytes: usize,
    pub(super) draft_head_proxy_buf: GpuBuffer,
    pub(super) draft_head_proxy: CuDevicePtr,
    pub(super) draft_head_proxy_bytes: usize,
    pub(super) gdp_commit_weights_buf: GpuBuffer,
    pub(super) gdp_commit_weights_dev: CuDevicePtr,
    pub(super) output_norm: CuDevicePtr,
    pub(super) readout_weights: CuDevicePtr,
    pub(super) blocks: Vec<BlockWeightPtrs>,
    pub(super) mtp_weights: Option<MtpWeightPtrs>,
    pub(super) adapters: RuntimeAdapterSlots,
    pub(super) active_abl4: Option<(Abl4File, f32)>,
    pub(super) active_lora: Option<(DenseLoraFile, f32)>,
    pub(super) vision: Option<Mistral5VisionState>,
    pub(super) vram_broker: Arc<VramBroker>,
    pub(super) vram_owner_id: ArenaOwnerId,
    pub(super) is_shared_vram_broker: bool,
    pub(super) vram_vmm: BrokeredVmmArena,
    pub(super) arena: TwoSidedSuperblockArena,
    pub(super) expert_cache: ExpertCacheBank,
    pub(super) expert_slot_weights: Vec<u32>,
    pub(super) use_mtp: bool,
    pub(super) initial_expert_cache_slots: Option<usize>,
    pub(super) kv_headroom_sbs: usize,
    pub(super) allow_dynamic_lending: bool,
    pub(super) kv_allocator: PagedKvAllocator,
    pub(super) gdp_pool: GdpCheckpointPool,
    pub(super) prefix_dag: PrefixDag,
    pub(super) kv_layout: KvPageLayout,
    pub(super) scratch_buf: GpuBuffer,
    pub(super) scratch_bytes_cap: usize,
    pub(super) scratch: ActivationScratch,
    pub(super) step_params_buf: GpuBuffer,
    pub(super) step_params_bytes: usize,
    pub(super) step_params: StepParamBuffers,
    pub(super) staging_buf: GpuBuffer,
    pub(super) staging_bytes: usize,
    pub(super) staging_slots: Vec<CuDevicePtr>,
    pub(super) seq_states_buf: GpuBuffer,
    pub(super) seq_state_stride: usize,
    pub(super) seq_states: [SeqRuntimeState; MAX_BATCH],
    pub(super) verify_backup_s_state: [CuDevicePtr; MAX_BATCH],
    pub(super) graphs: HashMap<GraphKey, CapturedMistral5Graph>,
    pub(super) draft_chain_graphs: HashMap<DraftChainGraphKey, SegmentedCudaGraph>,
    pub(super) replay_graphs: HashMap<(usize, usize, usize, usize), SegmentedCudaGraph>,
    pub(super) graph_capture_count: u64,
    pub(super) ring_ev: OwnedCuEvent,
    pub(super) ring_evs: Vec<OwnedCuEvent>,
    pub(super) decode_done_ev: OwnedCuEvent,
    pub(super) meta_ev: OwnedCuEvent,
    pub(super) cpu_lat_ev: OwnedCuEvent,
    pub(super) promo_comp_ev: OwnedCuEvent,
    pub(super) promo_stream: OwnedCuStream,
    pub(super) side_fj: SideStreamForkJoin,
    pub(super) draft_vocab: DraftVocabState,
    pub(super) pending_verify_routing: Option<PendingVerifyRouting<MAX_BATCH>>,
    pub(super) spec_pending: [Option<(u32, usize)>; MAX_BATCH],
    pub(super) split_verify_state: [Option<(usize, usize)>; MAX_BATCH],
    pub(super) spec_rng_state: u64,
    pub(super) prefill_bank_copy_ev: [OwnedCuEvent; 2],
    pub(super) prefill_bank_comp_ev: [OwnedCuEvent; 2],
    pub(super) prefill_bank_leases: [Vec<ChunkPinLease>; 2],
    pub(super) prefill_bank_in_use: [bool; 2],
    pub(super) prefill_bank_comp_in_use: [bool; 2],
    pub(super) prefill_next_bank: usize,
    pub(super) prefill_hot_meta_ev: OwnedCuEvent,
    pub(super) prefill_hot_meta_in_use: bool,
    pub(super) bell_scatter_ev: [OwnedCuEvent; 2],
    pub(super) bell_scatter_in_use: [bool; 2],
    pub(super) bell_next_bank: usize,
    pub(super) vram_table_ev: [OwnedCuEvent; 2],
    pub(super) vram_table_in_use: [bool; 2],
    pub(super) vram_table_idx: usize,
    pub(super) mtp_promo_ev: OwnedCuEvent,
    pub(super) mtp_promo_leases: Vec<ChunkPinLease>,
    pub(super) mtp_promo_in_use: bool,
    pub(super) mtp_tab_dirty: bool,
    pub(super) host_pinned_ev: OwnedCuEvent,
    pub(super) host_pinned_in_use: bool,
    pub(super) mtp_k0_pinned_in_use: bool,
    pub(super) last_s_ptrs_state: Option<(usize, [usize; MAX_BATCH])>,
    pub(super) last_bt_state: Option<(usize, [usize; MAX_BATCH], [usize; MAX_BATCH])>,
    pub(super) last_seq_ids_shape: Option<(usize, usize)>,
    pub(super) last_mtp_bt_state: Option<(usize, [usize; MAX_BATCH], [usize; MAX_BATCH])>,
    pub(super) verify_gdp_replay_slots: [usize; MAX_BATCH],
    pub(super) verify_gdp_replay_lens: [usize; MAX_BATCH],
    pub(super) verify_logits_rows: usize,
    pub(super) verify_logits_exact: bool,
    pub(super) bell_seq: u32,
    pub(super) n_gdp: usize,
    pub(super) n_sdsa: usize,
    pub(super) n_moe: usize,
    pub(super) _n_expert_layers: usize,
    pub(super) expert_count: usize,
    pub(super) expert_blob_bytes: usize,
    pub(super) expert_up_bytes: usize,
    pub(super) down_colmajor: bool,
    pub(super) max_bf16_cols: usize,
    pub(super) idx_kw_rows: usize,
    pub(super) s_state_layer_bytes: usize,
    pub(super) conv_state_layer_bytes: usize,
    pub(super) ckpt_bytes: usize,
    pub(super) all_on_card: bool,
    pub(super) mtp_all_on_card: bool,
    pub(super) defer_wide_prefill_refill: bool,
    pub(super) prefill_loan_needs_refill: bool,
    pub(super) cold_weights_bytes: u64,
    pub(super) warm_dense_bundle: Arc<WarmRamBundle>,
    pub(super) is_demoted: Arc<AtomicBool>,
    pub(super) profile_gpu_phases: bool,
    pub(super) profile_timestamps: bool,
    pub(super) gpu_ts_profile: GpuTimestampProfile,
    pub(super) prefill_layer_disk_misses: Vec<u64>,
    pub(super) prefill_bell_layer_disk_misses: Vec<u64>,
    pub(super) decode_staging_layer_disk_misses: Vec<u64>,
    pub(super) layer_evictions: Vec<u64>,
    pub(super) decode_dense_read_bytes: u64,
    pub(super) decode_gpu_bytes_total: u64,
    pub(super) decode_ts_gpu_bytes_total: u64,
    pub(super) decode_byte_steps: u64,
    pub(super) decode_wall_ns: u64,
    pub(super) vhead_stats: Mistral5VheadStats,
    pub(super) phase_profile: Mistral5PhaseProfile,
    pub(super) sub_timers: SubPhaseTimers,
}

impl Mistral5Model {
    pub fn runtime(&self) -> &Arc<CudaRuntime> {
        &self.rt
    }

    pub fn kernels(&self) -> &Arc<KernelLibrary> {
        &self.kernels
    }

    pub fn gemm(&self) -> &Arc<NvrtcGemmBackend> {
        &self.gemm
    }

    pub fn mistral5_config(&self) -> &Mistral5Config {
        &self.m5_config
    }

    pub fn has_vision(&self) -> bool {
        self.vision.is_some()
    }

    pub fn vision_config(&self) -> Option<&VisionEncoderConfig> {
        self.vision.as_ref().map(|v| v.encoder.config())
    }

    pub fn vision_host_weights_bytes(&self) -> usize {
        self.vision
            .as_ref()
            .map(|v| v.encoder.host_weights_bytes())
            .unwrap_or(0)
    }

    pub fn vision_cache_stats(&self) -> (usize, u64, u64) {
        self.vision
            .as_ref()
            .map(|v| (v.cache.len(), v.cache.hits(), v.cache.misses()))
            .unwrap_or((0, 0, 0))
    }

    pub fn vision_kernel_resource_stats(&self) -> Vec<(&'static str, i32, i32, i32)> {
        self.vision
            .as_ref()
            .map(|v| v.encoder.kernels().kernel_resource_stats())
            .unwrap_or_default()
    }

    pub fn arena_snapshot(&self) -> (usize, usize, usize, usize) {
        (
            self.arena.total_blocks,
            self.arena.expert_hi,
            self.arena.kv_lo,
            self.arena.free_blocks(),
        )
    }

    pub fn dense_bytes(&self) -> usize {
        self.dense_bytes
    }

    pub fn ckpt_bytes(&self) -> usize {
        self.ckpt_bytes
    }

    pub fn seq_len(&self, seq_slot: usize) -> usize {
        self.seq_states.get(seq_slot).map(|s| s.pos).unwrap_or(0)
    }

    pub fn mtp_pos(&self, seq_slot: usize) -> usize {
        self.seq_states
            .get(seq_slot)
            .map(|s| s.mtp_pos)
            .unwrap_or(0)
    }

    pub fn has_seq_last_h(&self, seq_slot: usize) -> bool {
        self.seq_states.get(seq_slot).is_some_and(|s| s.has_last_h)
    }

    pub fn mtp_max_pages(&self) -> usize {
        self.step_params.mtp_block_table_stride
    }

    pub fn pending_promotion_queue_len(&self) -> usize {
        self.expert_cache.pending_promotions().len()
    }

    pub fn graph_cache_len(&self) -> usize {
        self.graphs.len()
    }

    pub fn graph_capture_count(&self) -> u64 {
        self.graph_capture_count
    }

    pub fn host_vmm_mapped_bytes(&self) -> usize {
        self.expert_store.mapped_bytes()
    }

    pub fn host_vmm_total_bytes(&self) -> usize {
        self.expert_store.reserved_bytes()
    }

    pub fn host_vmm_mapped_chunks(&self) -> usize {
        self.expert_store.mapped_chunks()
    }

    pub fn host_vmm_total_chunks(&self) -> usize {
        self.expert_store.total_chunks()
    }

    pub fn adapter_identity_hash(&self) -> AdapterIdentityHash {
        self.adapters.identity_hash
    }

    pub fn warm_ram_bundle(&self) -> &Arc<WarmRamBundle> {
        &self.warm_dense_bundle
    }

    pub fn expert_cache_telemetry(&self) -> ExpertCacheTelemetry {
        let dec = self.expert_cache.decode_telemetry();
        if dec.total_lookups > 0 {
            dec
        } else {
            self.expert_cache.telemetry()
        }
    }

    pub fn expert_cache_decode_telemetry(&self) -> ExpertCacheTelemetry {
        self.expert_cache.decode_telemetry()
    }

    pub fn expert_cache_prefill_telemetry(&self) -> ExpertCacheTelemetry {
        self.expert_cache.prefill_telemetry()
    }

    pub fn draft_vocab_ids(&self) -> &[u32] {
        &self.draft_vocab.ids
    }

    pub fn observe_draft_vocab_tokens(&mut self, tokens: &[u32]) {
        self.draft_vocab.observe_tokens(tokens);
    }

    pub fn supports_gpu_sampling(&self) -> bool {
        self.head_proxy != 0
    }

    pub fn bell_stats(&self) -> Option<BellStats> {
        self.bell.as_ref().map(Mistral5Bell::stats)
    }

    pub fn bell_timing_stats(&self) -> Option<BellTimingStats> {
        self.bell.as_ref().map(Mistral5Bell::timing_stats)
    }

    pub fn set_profile_gpu_phases(&mut self, enabled: bool) {
        self.profile_gpu_phases = enabled;
    }

    pub fn set_profile_timestamps(&mut self, enabled: bool) {
        self.profile_timestamps = enabled;
    }

    pub fn profile_timestamps_enabled(&self) -> bool {
        self.profile_timestamps
    }

    pub(super) const fn decode_stamp_count_for_blocks(n_blocks: usize) -> usize {
        n_blocks * 12 + 8
    }

    pub(super) const fn draft_stamp_count() -> usize {
        MAX_DRAFT_CHAIN_DEPTH * 8 + 2
    }

    pub(super) fn readback_layout_offsets(
        n_blocks: usize,
        n_moe: usize,
        top_k: usize,
    ) -> (usize, usize, usize, usize, usize, usize, usize) {
        let rb_val_off = align_up(
            MAX_LOGITS_BATCH.max(MAX_DRAFT_CHAIN_DEPTH * MAX_BATCH) * 4,
            64,
        );
        let rb_topk_off = rb_val_off + align_up(MAX_LOGITS_BATCH * 4, 64);
        let rb_mtp_eids_off =
            rb_topk_off + align_up(n_moe.max(1) * MAX_GRAPH_TOKENS * top_k * 4, 64);
        let rb_vhead_off =
            rb_mtp_eids_off + align_up(MAX_DRAFT_CHAIN_DEPTH * MAX_BATCH * top_k * 4, 64);
        let rb_decode_stamps_off = rb_vhead_off + 64;
        let rb_draft_stamps_off =
            rb_decode_stamps_off + align_up(Self::decode_stamp_count_for_blocks(n_blocks) * 8, 64);
        let total_bytes = rb_draft_stamps_off + align_up(Self::draft_stamp_count() * 8, 64);
        (
            rb_val_off,
            rb_topk_off,
            rb_mtp_eids_off,
            rb_vhead_off,
            rb_decode_stamps_off,
            rb_draft_stamps_off,
            total_bytes,
        )
    }

    pub(super) fn emit_decode_stamp(
        &self,
        stream: CuStream,
        enabled: bool,
        slot: usize,
        enable_pdl: bool,
    ) -> Result<(), CudaError> {
        if !enabled {
            return Ok(());
        }
        self.kernels.stamp_globaltimer_u64(
            stream,
            self.step_params.decode_stamps_dev,
            slot as u32,
            enable_pdl,
        )
    }

    pub(super) fn emit_draft_stamp(
        &self,
        stream: CuStream,
        enabled: bool,
        slot: usize,
        enable_pdl: bool,
    ) -> Result<(), CudaError> {
        if !enabled {
            return Ok(());
        }
        self.kernels.stamp_globaltimer_u64(
            stream,
            self.step_params.draft_stamps_dev,
            slot as u32,
            enable_pdl,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_decode_timestamps(
        &mut self,
        tokens_per_seq: usize,
        stamps: &[u64],
        use_single_bell: bool,
        segmented_bell: bool,
        hybrid_cold_split: bool,
        ran_gpu_sampler: bool,
        used_vhead: bool,
    ) {
        let n_blocks = self.blocks.len();
        if stamps.len() < Self::decode_stamp_count_for_blocks(n_blocks) {
            return;
        }
        let is_verify = tokens_per_seq > 1;
        let mut step_gdp_lin = 0u64;
        let mut step_gdp_scan = 0u64;
        let mut step_sdsa = 0u64;
        let mut step_shexp = 0u64;
        let mut step_mlp = 0u64;
        let mut step_moe_router = 0u64;
        let mut step_moe_gpu = 0u64;
        let mut step_moe_finish = 0u64;
        let mut step_bell_exposed = 0u64;
        let mut step_bell_overlap = 0u64;

        for (b_idx, block) in self.blocks.iter().enumerate() {
            let base = b_idx * 12;
            let s = &stamps[base..base + 12];
            let t_blk_start = s[0];
            let t_blk_end = s[8];
            let blk_total = t_blk_end.saturating_sub(t_blk_start);

            let mut gdp_lin = 0u64;
            let mut gdp_scan = 0u64;
            let mut sdsa_ns = 0u64;
            let mut shexp_ns = 0u64;
            let mut mlp_ns = 0u64;
            let mut moe_router_ns = 0u64;
            let mut moe_gpu_ns = 0u64;
            let mut bell_exposed_ns = 0u64;
            let mut bell_overlap_ns = 0u64;
            let mut moe_finish_ns = 0u64;

            match block {
                BlockWeightPtrs::Mlp { .. } => {
                    mlp_ns = blk_total;
                }
                BlockWeightPtrs::Gdp { moe, .. } => {
                    let has_moe = moe.is_some();
                    let t_mixer_start = if has_moe { s[1] } else { t_blk_start };
                    gdp_lin = s[2]
                        .saturating_sub(t_mixer_start)
                        .saturating_add(s[4].saturating_sub(s[3]));
                    gdp_scan = s[3].saturating_sub(s[2]);
                    if has_moe {
                        moe_router_ns = s[1].saturating_sub(t_blk_start);
                        shexp_ns = s[5].saturating_sub(s[4]);
                        moe_gpu_ns = s[10].saturating_sub(s[9]);
                        let t_post_wait =
                            if use_single_bell || (segmented_bell && !hybrid_cold_split) {
                                bell_exposed_ns = s[7].saturating_sub(s[6]);
                                let bell_wall = s[7].saturating_sub(s[1]);
                                bell_overlap_ns = bell_wall.saturating_sub(bell_exposed_ns);
                                s[7]
                            } else if segmented_bell && hybrid_cold_split {
                                moe_gpu_ns = moe_gpu_ns.saturating_add(s[7].saturating_sub(s[6]));
                                s[7]
                            } else {
                                s[6]
                            };
                        moe_finish_ns = t_blk_end.saturating_sub(t_post_wait);
                    }
                }
                BlockWeightPtrs::Sdsa { moe, .. } => {
                    let has_moe = moe.is_some();
                    let t_mixer_start = if has_moe { s[1] } else { t_blk_start };
                    sdsa_ns = s[4].saturating_sub(t_mixer_start);
                    if has_moe {
                        moe_router_ns = s[1].saturating_sub(t_blk_start);
                        shexp_ns = s[5].saturating_sub(s[4]);
                        moe_gpu_ns = s[10].saturating_sub(s[9]);
                        let t_post_wait = if use_single_bell {
                            bell_exposed_ns = s[11].saturating_sub(s[5].max(s[10]));
                            let bell_wall = s[11].saturating_sub(s[1]);
                            bell_overlap_ns = bell_wall.saturating_sub(bell_exposed_ns);
                            s[6]
                        } else if segmented_bell && !hybrid_cold_split {
                            bell_exposed_ns = s[7].saturating_sub(s[6]);
                            let bell_wall = s[7].saturating_sub(s[1]);
                            bell_overlap_ns = bell_wall.saturating_sub(bell_exposed_ns);
                            s[7]
                        } else if segmented_bell && hybrid_cold_split {
                            moe_gpu_ns = moe_gpu_ns.saturating_add(s[7].saturating_sub(s[6]));
                            s[7]
                        } else {
                            s[6]
                        };
                        moe_finish_ns = t_blk_end.saturating_sub(t_post_wait);
                    }
                }
            }

            step_gdp_lin = step_gdp_lin.saturating_add(gdp_lin);
            step_gdp_scan = step_gdp_scan.saturating_add(gdp_scan);
            step_sdsa = step_sdsa.saturating_add(sdsa_ns);
            step_shexp = step_shexp.saturating_add(shexp_ns);
            step_mlp = step_mlp.saturating_add(mlp_ns);
            step_moe_router = step_moe_router.saturating_add(moe_router_ns);
            step_moe_gpu = step_moe_gpu.saturating_add(moe_gpu_ns);
            step_bell_exposed = step_bell_exposed.saturating_add(bell_exposed_ns);
            step_bell_overlap = step_bell_overlap.saturating_add(bell_overlap_ns);
            step_moe_finish = step_moe_finish.saturating_add(moe_finish_ns);

            let update_layer = |lt: &mut LayerGpuTiming| {
                lt.calls += 1;
                lt.gdp_linear.record(gdp_lin);
                lt.gdp_scan.record(gdp_scan);
                lt.sdsa.record(sdsa_ns);
                lt.shexp.record(shexp_ns);
                lt.mlp.record(mlp_ns);
                lt.moe_router.record(moe_router_ns);
                lt.moe_gpu.record(moe_gpu_ns);
                lt.bell_wait_exposed.record(bell_exposed_ns);
                lt.bell_overlapped.record(bell_overlap_ns);
                lt.moe_finish.record(moe_finish_ns);
                lt.total.record(blk_total);
            };
            if let Some(lt) = self.gpu_ts_profile.layers_all.get_mut(b_idx) {
                update_layer(lt);
            }
            let bucket_layers = if is_verify {
                &mut self.gpu_ts_profile.verify.layers
            } else {
                &mut self.gpu_ts_profile.decode_k1.layers
            };
            if let Some(lt) = bucket_layers.get_mut(b_idx) {
                update_layer(lt);
            }
        }

        let tail = n_blocks * 12;
        let t_readout_start = stamps[tail];
        let t_lm_head_end = stamps[tail + 1];
        let lm_head_ns = t_lm_head_end.saturating_sub(t_readout_start);
        let (sampler_ns, t_step_end) = if ran_gpu_sampler {
            let t_s0 = stamps[tail + 2];
            let t_s1 = stamps[tail + 3];
            (t_s1.saturating_sub(t_s0), t_s1)
        } else {
            (0u64, t_lm_head_end)
        };
        let t_step_start = if n_blocks > 0 {
            stamps[0]
        } else {
            t_readout_start
        };
        let step_total_ns = t_step_end.saturating_sub(t_step_start);
        let step_active_ns = step_total_ns.saturating_sub(step_bell_exposed);

        let bucket = if is_verify {
            &mut self.gpu_ts_profile.verify
        } else {
            &mut self.gpu_ts_profile.decode_k1
        };
        bucket.steps += 1;
        bucket.gdp_linear_ns = bucket.gdp_linear_ns.saturating_add(step_gdp_lin);
        bucket.gdp_scan_ns = bucket.gdp_scan_ns.saturating_add(step_gdp_scan);
        bucket.sdsa_ns = bucket.sdsa_ns.saturating_add(step_sdsa);
        bucket.shexp_ns = bucket.shexp_ns.saturating_add(step_shexp);
        bucket.mlp_ns = bucket.mlp_ns.saturating_add(step_mlp);
        bucket.moe_router_ns = bucket.moe_router_ns.saturating_add(step_moe_router);
        bucket.moe_gpu_ns = bucket.moe_gpu_ns.saturating_add(step_moe_gpu);
        bucket.moe_finish_ns = bucket.moe_finish_ns.saturating_add(step_moe_finish);
        bucket.bell_wait_exposed_ns = bucket
            .bell_wait_exposed_ns
            .saturating_add(step_bell_exposed);
        bucket.bell_overlapped_ns = bucket.bell_overlapped_ns.saturating_add(step_bell_overlap);
        bucket.lm_head_ns = bucket.lm_head_ns.saturating_add(lm_head_ns);
        bucket.sampler_ns = bucket.sampler_ns.saturating_add(sampler_ns);
        bucket.step_gpu_total_ns = bucket.step_gpu_total_ns.saturating_add(step_total_ns);
        bucket.step_gpu_active_ns = bucket.step_gpu_active_ns.saturating_add(step_active_ns);

        self.gpu_ts_profile.lm_head_mode = if used_vhead {
            "mx_vhead".to_string()
        } else {
            "exact_mxfp8".to_string()
        };
    }

    pub(super) fn record_draft_timestamps(
        &mut self,
        step_depth: usize,
        stamps: &[u64],
        head_mode: &'static str,
    ) {
        let need = step_depth * 8;
        if stamps.len() < need {
            return;
        }
        for s in 0..step_depth {
            let base = s * 8;
            let t_step_start = stamps[base];
            let t_head_start = stamps[base + 6];
            let t_step_end = stamps[base + 7];
            let backbone_ns = t_head_start.saturating_sub(t_step_start);
            let head_ns = t_step_end.saturating_sub(t_head_start);
            self.gpu_ts_profile.draft_steps += 1;
            self.gpu_ts_profile.draft_backbone_ns = self
                .gpu_ts_profile
                .draft_backbone_ns
                .saturating_add(backbone_ns);
            self.gpu_ts_profile.draft_head_ns =
                self.gpu_ts_profile.draft_head_ns.saturating_add(head_ns);
        }
        self.gpu_ts_profile.draft_head_mode = head_mode.to_string();
    }

    pub fn profile_detail(&self) -> Mistral5ProfileDetail {
        let k1 = &self.gpu_ts_profile.decode_k1;
        let ver = &self.gpu_ts_profile.verify;
        let ts_steps = k1.steps.saturating_add(ver.steps);
        let avg_step_us = |a: u64, b: u64| -> f64 {
            if ts_steps == 0 {
                0.0
            } else {
                a.saturating_add(b) as f64 / (ts_steps as f64 * 1000.0)
            }
        };
        let draft_steps = self.gpu_ts_profile.draft_steps;
        let draft_avg_us = |ns: u64| -> f64 {
            if draft_steps == 0 {
                0.0
            } else {
                ns as f64 / (draft_steps as f64 * 1000.0)
            }
        };
        let default_lm_mode = if self.head_proxy != 0 {
            "mx_vhead"
        } else {
            "exact_mxfp8"
        };
        let lm_head_mode = if self.gpu_ts_profile.lm_head_mode.is_empty() {
            default_lm_mode.to_string()
        } else {
            self.gpu_ts_profile.lm_head_mode.clone()
        };
        let draft_head_mode = if self.gpu_ts_profile.draft_head_mode.is_empty() {
            if self.draft_head_proxy != 0 {
                "mx_screen_top1_subset".to_string()
            } else if self.head_proxy != 0 {
                "mx_screen_top1".to_string()
            } else if self.rt.caps().mxfp_block_tc && self.output_weight.dtype == DType::MxFp8 {
                "subset_mxfp8".to_string()
            } else {
                "full_mxfp8".to_string()
            }
        } else {
            self.gpu_ts_profile.draft_head_mode.clone()
        };

        let gpu_phases = Mistral5GpuPhasesUs {
            decode_k1_steps: k1.steps,
            verify_steps: ver.steps,
            draft_steps,
            gdp_linear_us: avg_step_us(k1.gdp_linear_ns, ver.gdp_linear_ns),
            gdp_scan_us: avg_step_us(k1.gdp_scan_ns, ver.gdp_scan_ns),
            sdsa_us: avg_step_us(k1.sdsa_ns, ver.sdsa_ns),
            shexp_us: avg_step_us(k1.shexp_ns, ver.shexp_ns),
            mlp_us: avg_step_us(k1.mlp_ns, ver.mlp_ns),
            moe_router_us: avg_step_us(k1.moe_router_ns, ver.moe_router_ns),
            moe_gpu_us: avg_step_us(k1.moe_gpu_ns, ver.moe_gpu_ns),
            moe_finish_us: avg_step_us(k1.moe_finish_ns, ver.moe_finish_ns),
            bell_wait_exposed_us: avg_step_us(k1.bell_wait_exposed_ns, ver.bell_wait_exposed_ns),
            bell_overlapped_us: avg_step_us(k1.bell_overlapped_ns, ver.bell_overlapped_ns),
            lm_head_us: avg_step_us(k1.lm_head_ns, ver.lm_head_ns),
            lm_head_mode,
            draft_backbone_us: draft_avg_us(self.gpu_ts_profile.draft_backbone_ns),
            draft_head_us: draft_avg_us(self.gpu_ts_profile.draft_head_ns),
            draft_head_mode,
            sampler_us: avg_step_us(k1.sampler_ns, ver.sampler_ns),
            step_gpu_total_us: avg_step_us(k1.step_gpu_total_ns, ver.step_gpu_total_ns),
            step_gpu_active_us: avg_step_us(k1.step_gpu_active_ns, ver.step_gpu_active_ns),
        };

        let layers: Vec<Mistral5LayerProfileEntry> = self
            .gpu_ts_profile
            .layers_all
            .iter()
            .map(LayerGpuTiming::to_profile_entry)
            .collect();

        let num_exp_layers = self.expert_cache.num_layers();
        let total_experts = self.expert_cache.num_experts();
        let bell_layer_stats = self
            .bell
            .as_ref()
            .map(|b| b.layer_stats(num_exp_layers))
            .unwrap_or_default();
        let mut moe_to_block = vec![self.blocks.len(); num_exp_layers];
        for (b_idx, blk) in self.blocks.iter().enumerate() {
            let opt_m = match blk {
                BlockWeightPtrs::Gdp { moe, .. } | BlockWeightPtrs::Sdsa { moe, .. } => *moe,
                BlockWeightPtrs::Mlp { .. } => None,
            };
            if let Some(m) = opt_m
                && m.moe_idx < num_exp_layers
            {
                moe_to_block[m.moe_idx] = b_idx;
            }
        }

        let mut expert_map = Vec::with_capacity(num_exp_layers);
        for (l, &block_idx) in moe_to_block.iter().enumerate() {
            let role = if l < self.n_moe { "backbone" } else { "mtp" };
            let decode_tel = self
                .expert_cache
                .decode_layer_telemetry(l)
                .unwrap_or_default();
            let total_tel = self.expert_cache.layer_telemetry(l).unwrap_or_default();
            let bell_l = bell_layer_stats.get(l).copied().unwrap_or_default();
            let prefill_staging_disk = self.prefill_layer_disk_misses.get(l).copied().unwrap_or(0);
            let prefill_bell_disk = self
                .prefill_bell_layer_disk_misses
                .get(l)
                .copied()
                .unwrap_or(0);
            let decode_staging_disk = self
                .decode_staging_layer_disk_misses
                .get(l)
                .copied()
                .unwrap_or(0);
            let decode_bell_disk = bell_l.disk_fallbacks.saturating_sub(prefill_bell_disk);
            let decode_disk_misses = decode_bell_disk.saturating_add(decode_staging_disk);
            let decode_ram_hits = decode_tel
                .total_cpu_misses
                .saturating_sub(decode_disk_misses);
            let total_disk_misses = bell_l
                .disk_fallbacks
                .saturating_add(prefill_staging_disk)
                .saturating_add(decode_staging_disk);
            let total_ram_hits = total_tel.total_cpu_misses.saturating_sub(total_disk_misses);
            expert_map.push(ExpertLayerMapEntry {
                expert_layer: l,
                block_idx,
                role: role.to_string(),
                vram_slots: self.expert_cache.layer_slots(l).unwrap_or(0),
                total_experts,
                all_resident: self.expert_cache.is_layer_all_resident(l),
                decode_vram_hits: decode_tel.total_vram_hits,
                decode_ram_hits,
                decode_disk_misses,
                decode_vram_hit_pct: decode_tel.hit_rate_pct,
                total_vram_hits: total_tel.total_vram_hits,
                total_ram_hits,
                total_disk_misses,
                promotions: total_tel.total_h2d_promotions,
                evictions: self.layer_evictions.get(l).copied().unwrap_or(0),
                disk_fallback_ms: bell_l.disk_fallback_ns as f64 / 1e6,
            });
        }

        let bell_timing = self.bell_timing_stats().unwrap_or_default();
        let bell_bytes = bell_timing.total_bytes_processed;
        let bell_busy_ns = bell_timing.total_busy_ns;
        let achieved_cpu_bell_gb_s = if bell_busy_ns > 0 {
            (bell_bytes as f64 / (bell_busy_ns as f64 * 1e-9)) / 1e9
        } else {
            0.0
        };

        let sum_step_gpu_active_ns = k1.step_gpu_active_ns.saturating_add(ver.step_gpu_active_ns);
        let total_gpu_bytes = self.decode_gpu_bytes_total;
        let ts_gpu_bytes = self.decode_ts_gpu_bytes_total;
        let decode_steps = self.decode_byte_steps;
        let avg_gpu_bytes_per_step = total_gpu_bytes.checked_div(decode_steps).unwrap_or(0);
        let vram_roofline_gb_s = self.rt.info.vram_roofline_gb_s();
        let achieved_vram_gb_s_gpu_active = if sum_step_gpu_active_ns > 0 {
            (ts_gpu_bytes as f64 / (sum_step_gpu_active_ns as f64 * 1e-9)) / 1e9
        } else {
            0.0
        };
        let achieved_vram_gb_s_wall = if self.decode_wall_ns > 0 {
            (total_gpu_bytes as f64 / (self.decode_wall_ns as f64 * 1e-9)) / 1e9
        } else {
            0.0
        };
        let vram_roofline_util_pct =
            if vram_roofline_gb_s > 0.0 && achieved_vram_gb_s_gpu_active > 0.0 {
                100.0 * achieved_vram_gb_s_gpu_active / vram_roofline_gb_s
            } else {
                0.0
            };

        let roofline = Mistral5RooflineDetail {
            mem_clock_khz: self.rt.info.mem_clock_khz,
            mem_bus_width_bits: self.rt.info.mem_bus_width_bits,
            vram_roofline_gb_s,
            achieved_vram_gb_s_gpu_active,
            achieved_vram_gb_s_wall,
            vram_roofline_util_pct,
            achieved_cpu_bell_gb_s,
            avg_gpu_bytes_per_step,
            total_gpu_bytes,
            decode_steps,
            sum_step_gpu_active_ns,
        };

        let mut vhead = self.vhead_stats;
        vhead.vhead_avg_rescored_rows = if vhead.vhead_cols > 0 {
            vhead.vhead_rescored_rows_total as f64 / vhead.vhead_cols as f64
        } else {
            0.0
        };

        Mistral5ProfileDetail {
            profile_timestamps_enabled: self.profile_timestamps,
            gpu_phases,
            raw_timestamps: self.gpu_ts_profile.clone(),
            layers,
            expert_map,
            roofline,
            vhead,
            decode_wall_ns: self.decode_wall_ns,
            bell_bytes,
            bell_busy_ns,
        }
    }

    pub fn reset_profile(&mut self) {
        self.reset_phase_profile();
    }

    pub fn phase_profile(&self) -> Mistral5PhaseProfile {
        let mut p = self.phase_profile.clone();
        p.host_vmm_mapped_bytes = self.expert_store.mapped_bytes();
        p.prefill_gdp_linear_ns = self.sub_timers.gdp_linear_ns.load(Ordering::Relaxed);
        p.prefill_gdp_gram_ns = self.sub_timers.gdp_gram_ns.load(Ordering::Relaxed);
        p.prefill_gdp_scan_ns = self.sub_timers.gdp_scan_ns.load(Ordering::Relaxed);
        p.prefill_sdsa_linear_ns = self.sub_timers.sdsa_linear_ns.load(Ordering::Relaxed);
        p.prefill_sdsa_scores_ns = self.sub_timers.sdsa_scores_ns.load(Ordering::Relaxed);
        p.prefill_sdsa_topk_ns = self.sub_timers.sdsa_topk_ns.load(Ordering::Relaxed);
        p.prefill_sdsa_attend_ns = self.sub_timers.sdsa_attend_ns.load(Ordering::Relaxed);
        p
    }

    pub fn reset_phase_profile(&mut self) {
        if !self.is_demoted.load(Ordering::Acquire) {
            let _ = self.flush_pending_verify_routing();
        }
        self.phase_profile.reset_runtime_counters();
        self.sub_timers.reset();
        self.expert_cache.reset_telemetry();
        self.gpu_ts_profile.reset_counters();
        self.prefill_layer_disk_misses.fill(0);
        self.prefill_bell_layer_disk_misses.fill(0);
        self.decode_staging_layer_disk_misses.fill(0);
        self.layer_evictions.fill(0);
        self.decode_gpu_bytes_total = 0;
        self.decode_ts_gpu_bytes_total = 0;
        self.decode_byte_steps = 0;
        self.decode_wall_ns = 0;
        self.vhead_stats = Mistral5VheadStats::default();
        if let Some(ref bell) = self.bell {
            bell.reset_timing_stats();
            bell.reset_layer_stats();
        }
    }

    pub(super) fn ensure_not_demoted(&self) -> Result<(), ModelError> {
        if self.is_demoted.load(Ordering::Acquire) {
            return Err(ModelError::InvalidConfig(
                "Mistral5Model is demoted to warm RAM; call promote_from_warm_ram first".into(),
            ));
        }
        Ok(())
    }

    pub(super) fn adapters_vram_bytes(&self) -> usize {
        let abl = if self.adapters.abl4_slot != 0 {
            self.adapters.abl4_slot_bytes
        } else {
            0
        };
        let lw = if self.adapters.lora_weights_slot != 0 {
            self.adapters.lora_weights_bytes
        } else {
            0
        };
        let ld = if self.adapters.lora_descs_slot != 0 {
            self.adapters.lora_desc_count * std::mem::size_of::<LoraSlotDesc>()
        } else {
            0
        };
        abl + lw + ld
    }

    pub(super) fn static_vram_bytes(&self) -> usize {
        self.dense_buf.len()
            + self.head_proxy_buf.len()
            + self.draft_head_proxy_buf.len()
            + self.gdp_commit_weights_buf.len()
            + self.scratch_buf.len()
            + self.step_params_buf.len()
            + self.staging_buf.len()
            + self.seq_states_buf.len()
            + self.adapters_vram_bytes()
    }

    pub(super) fn pinned_staging_host_bytes(&self) -> usize {
        self.bell_ctrl.bytes()
            + self.bell_payload.bytes()
            + self.embd_gather_host.len()
            + self.prefill_eids_host.len()
            + self.prefill_tail_eids_host.len()
            + self.prefill_lat_host.bytes()
            + self.cpu_lat_tids_host.bytes()
            + self.prefill_scatter_tids_host[0].len()
            + self.prefill_scatter_tids_host[1].len()
            + self.prefill_meta_host[0].len()
            + self.prefill_meta_host[1].len()
            + self.prefill_meta_host[2].len()
            + self.prefill_tab_host[0].len()
            + self.prefill_tab_host[1].len()
            + self.vram_table_host[0].len()
            + self.vram_table_host[1].len()
            + self.mtp_tab_host.len()
            + self.step_scalars_host.len()
            + self.s_ptrs_host.len()
            + self.mtp_bt_host.len()
            + self.mtp_draft_embd_host.len()
            + self.mtp_draft_scalars_host.len()
            + self.draft_vocab_dyn_host.len()
            + self.decode_readback_host.len()
            + self.logits_readback_host.len()
            + self.h_finals_readback_host.len()
            + self
                .vision
                .as_ref()
                .map(|v| v.splice_src_host.bytes() + v.splice_dst_host.bytes())
                .unwrap_or(0)
    }

    fn next_spec_rand_f32(&mut self) -> f32 {
        let mut x = self.spec_rng_state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        self.spec_rng_state = x;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^= x >> 31;
        ((x >> 40) as f32) / ((1u32 << 24) as f32)
    }
}

fn build_target_probs(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    banned_tokens: &[u32],
) -> (Vec<f32>, f32) {
    let n = logits.len();
    if n == 0 {
        return (Vec::new(), 0.0);
    }
    let inv_temp = (1.0f32 / temperature.max(1e-5)).min(1e5);
    let mut probs = vec![0.0f32; n];
    let mut max_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v.is_finite() {
            probs[i] = v * inv_temp;
            if probs[i] > max_v {
                max_v = probs[i];
            }
        } else {
            probs[i] = f32::NEG_INFINITY;
        }
    }
    for &b in banned_tokens {
        if let Some(slot) = probs.get_mut(b as usize) {
            *slot = f32::NEG_INFINITY;
        }
    }
    if !max_v.is_finite() {
        probs[0] = 1.0;
        return (probs, 1.0);
    }
    if !banned_tokens.is_empty() {
        max_v = probs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if !max_v.is_finite() {
            probs.fill(0.0);
            probs[0] = 1.0;
            return (probs, 1.0);
        }
    }
    let mut sum = 0.0f64;
    for p in &mut probs {
        if p.is_finite() {
            let e = ((*p - max_v) as f64).exp();
            *p = e as f32;
            sum += e;
        } else {
            *p = 0.0;
        }
    }
    if sum <= 0.0 {
        probs.fill(0.0);
        probs[0] = 1.0;
        return (probs, 1.0);
    }
    let inv_sum = (1.0 / sum) as f32;
    let mut p_max = 0.0f32;
    for p in &mut probs {
        *p *= inv_sum;
        if *p > p_max {
            p_max = *p;
        }
    }
    if top_p > 0.0 && top_p < 1.0 {
        let mut order: Vec<usize> = (0..n).filter(|&i| probs[i] > 0.0).collect();
        order.sort_unstable_by(|&a, &b| {
            probs[b]
                .partial_cmp(&probs[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut cum = 0.0f32;
        let mut keep_count = 0usize;
        for &idx in &order {
            cum += probs[idx];
            keep_count += 1;
            if cum >= top_p {
                break;
            }
        }
        if keep_count < order.len() {
            for &idx in &order[keep_count..] {
                probs[idx] = 0.0;
            }
            if cum > 0.0 {
                let renorm = 1.0 / cum;
                p_max = 0.0;
                for &idx in &order[..keep_count] {
                    probs[idx] *= renorm;
                    if probs[idx] > p_max {
                        p_max = probs[idx];
                    }
                }
            }
        }
    }
    (probs, p_max)
}

fn sample_categorical(probs: &[f32], u: f32) -> u32 {
    let mut acc = 0.0f32;
    let mut last_nonzero = 0usize;
    for (i, &p) in probs.iter().enumerate() {
        if p > 0.0 {
            last_nonzero = i;
            acc += p;
            if u < acc {
                return i as u32;
            }
        }
    }
    last_nonzero as u32
}

impl Model for Mistral5Model {
    fn config(&self) -> &ModelConfig {
        &self.model_config
    }

    fn estimated_cold_weights_bytes(&self) -> u64 {
        self.cold_weights_bytes
            .max(self.expert_store.reserved_bytes() as u64)
    }

    fn estimated_kv_bytes_per_token(&self) -> usize {
        self.n_sdsa * (528 + 132)
    }
}

impl VramQuotaReclaimable for Mistral5Model {
    fn enforce_vram_quota(&mut self, target_free_bytes: usize) -> Result<usize, ModelError> {
        let need_sbs = target_free_bytes.div_ceil(SUPERBLOCK_BYTES);
        let freed_sbs = self.reclaim_expert_sbs_for_kv(need_sbs)?;
        Ok(freed_sbs * SUPERBLOCK_BYTES)
    }
}

impl ModelBackend for Mistral5Model {
    fn topology(&self) -> &ModelTopology {
        &self.topology
    }

    fn seq_len(&self, seq_slot: usize) -> usize {
        Mistral5Model::seq_len(self, seq_slot)
    }

    fn reset_seq(&mut self, seq_slot: usize) -> Result<(), ModelError> {
        if self.is_demoted.load(Ordering::Acquire) {
            if seq_slot >= MAX_BATCH {
                return Err(ModelError::InvalidConfig(format!(
                    "seq_slot {seq_slot} >= {MAX_BATCH}"
                )));
            }
            self.spec_pending[seq_slot] = None;
            self.split_verify_state[seq_slot] = None;
            return Ok(());
        }
        Mistral5Model::reset_seq(self, seq_slot)
    }

    fn rewind_seq(&mut self, seq_slot: usize, target_len: usize) -> Result<bool, ModelError> {
        self.ensure_not_demoted()?;
        if seq_slot >= MAX_BATCH {
            return Err(ModelError::InvalidConfig(format!(
                "seq_slot {seq_slot} >= {MAX_BATCH}"
            )));
        }
        self.spec_pending[seq_slot] = None;
        self.split_verify_state[seq_slot] = None;
        if target_len == 0 {
            Mistral5Model::reset_seq(self, seq_slot)?;
            return Ok(true);
        }
        if target_len == self.seq_states[seq_slot].pos {
            return Ok(true);
        }
        self.rewind_seq_to_ckpt(seq_slot, target_len)
    }

    fn clone_seq_prefix(
        &mut self,
        src_slot: usize,
        dst_slot: usize,
        prefix_len: usize,
    ) -> Result<bool, ModelError> {
        self.ensure_not_demoted()?;
        if src_slot >= MAX_BATCH || dst_slot >= MAX_BATCH {
            return Err(ModelError::InvalidConfig("invalid seq_slot".into()));
        }
        if src_slot == dst_slot {
            return ModelBackend::rewind_seq(self, src_slot, prefix_len);
        }
        self.spec_pending[dst_slot] = None;
        self.split_verify_state[dst_slot] = None;
        if prefix_len == 0 {
            Mistral5Model::reset_seq(self, dst_slot)?;
            return Ok(true);
        }
        self.clone_seq_prefix_from_slot(dst_slot, src_slot, prefix_len)
    }

    fn prefill_chunk(
        &mut self,
        seq_slot: usize,
        tokens: &[u32],
        media: &[EncodedMediaSpan],
    ) -> Result<ForwardStepOutput, ModelError> {
        ModelBackend::prefill_chunk_with_opts(
            self,
            seq_slot,
            tokens,
            media,
            PrefillChunkOptions {
                want_logits: true,
                want_greedy: false,
                populate_drafter: true,
            },
            &[],
        )
    }

    fn prefill_chunk_with_opts(
        &mut self,
        seq_slot: usize,
        tokens: &[u32],
        media: &[EncodedMediaSpan],
        opts: PrefillChunkOptions,
        banned_tokens: &[u32],
    ) -> Result<ForwardStepOutput, ModelError> {
        self.ensure_not_demoted()?;
        if seq_slot >= MAX_BATCH {
            return Err(ModelError::InvalidConfig(format!(
                "seq_slot {seq_slot} >= {MAX_BATCH}"
            )));
        }
        self.spec_pending[seq_slot] = None;
        self.split_verify_state[seq_slot] = None;
        let greedy_only = !opts.want_logits;
        let populate_mtp = opts.populate_drafter && self.mtp_weights.is_some();
        let (h0, m0) = self.expert_cache_stats();
        let mut no_tap = EagerDebugTap::disabled();
        let (mut outs, mut greedy) = self.prefill_chunk_with_media_spans(
            seq_slot,
            tokens,
            media,
            greedy_only,
            populate_mtp,
            &mut no_tap,
        )?;
        let (h1, m1) = self.expert_cache_stats();
        let expert_hits = h1.saturating_sub(h0);
        let expert_misses = m1.saturating_sub(m0);
        if greedy_only {
            let (argmax_token, p_max) = greedy.pop().unwrap_or((0, 0.0));
            let logits_f32 = if opts.want_greedy && banned_tokens.contains(&argmax_token) {
                Some(self.read_logits_row(0)?)
            } else {
                None
            };
            Ok(ForwardStepOutput {
                logits_f32,
                argmax_token,
                p_max,
                expert_hits,
                expert_misses,
            })
        } else {
            let out = outs.pop().ok_or_else(|| {
                ModelError::InvalidConfig("prefill_chunk_with_opts produced no output".into())
            })?;
            let (argmax_token, p_max) = compute_argmax_and_pmax(&out.logits, banned_tokens);
            Ok(ForwardStepOutput {
                logits_f32: Some(out.logits),
                argmax_token,
                p_max,
                expert_hits,
                expert_misses,
            })
        }
    }

    fn set_defer_prefill_refill(&mut self, defer: bool) {
        self.set_defer_wide_prefill_refill(defer);
    }

    fn finish_deferred_prefill_refill(&mut self) -> Result<(), ModelError> {
        Mistral5Model::finish_deferred_prefill_refill(self)
    }

    fn supports_gpu_sampling(&self) -> bool {
        Mistral5Model::supports_gpu_sampling(self)
    }

    fn decode_one(
        &mut self,
        seq_slot: usize,
        token: u32,
        want_logits: bool,
    ) -> Result<ForwardStepOutput, ModelError> {
        let item = StepBatchItem {
            seq_slot,
            token,
            banned_tokens: &[],
        };
        let mut outs = ModelBackend::decode_batch(self, std::slice::from_ref(&item), want_logits)?;
        Ok(outs.remove(0))
    }

    fn decode_one_sampled(
        &mut self,
        seq_slot: usize,
        token: u32,
        spec: GpuSampleSpec,
        banned_tokens: &[u32],
    ) -> Result<ForwardStepOutput, ModelError> {
        self.ensure_not_demoted()?;
        if seq_slot >= MAX_BATCH {
            return Err(ModelError::InvalidConfig(format!(
                "seq_slot {seq_slot} >= {MAX_BATCH}"
            )));
        }
        if !self.supports_gpu_sampling() {
            return ModelBackend::decode_one(self, seq_slot, token, true);
        }
        self.spec_pending[seq_slot] = None;
        let pos_before = self.seq_states[seq_slot].pos;
        let do_mtp_sync = self.mtp_weights.is_some()
            && pos_before > 0
            && self.seq_states[seq_slot].has_last_h
            && self.seq_states[seq_slot].mtp_pos + 1 == pos_before
            && self.save_seq_last_h_for_k0(seq_slot)?;
        let (h0, m0) = self.expert_cache_stats();
        let mut no_tap = EagerDebugTap::disabled();
        let tok_slice = [token];
        let (_, sampled) = self.decode_verify_batch_inner(
            &[(seq_slot, tok_slice.as_slice())],
            &mut no_tap,
            decode::FullLogitsMode::None,
            false,
            Some(spec),
        )?;
        let (argmax_token, p_max) = sampled[0];
        let logits_f32 = if argmax_token == u32::MAX || banned_tokens.contains(&argmax_token) {
            Some(self.read_logits_row(0)?)
        } else {
            None
        };
        if do_mtp_sync {
            self.commit_mtp_k0_gpu(seq_slot, pos_before, token)?;
        }
        let (h1, m1) = self.expert_cache_stats();
        Ok(ForwardStepOutput {
            logits_f32,
            argmax_token,
            p_max,
            expert_hits: h1.saturating_sub(h0),
            expert_misses: m1.saturating_sub(m0),
        })
    }

    fn rewind_candidates_le(&self, seq_slot: usize, max_len: usize) -> Option<Vec<usize>> {
        Some(self.ckpt_positions_le(seq_slot, max_len))
    }

    fn can_clone_from_busy_slot(&self) -> bool {
        true
    }

    fn slot_has_state(&self, seq_slot: usize) -> bool {
        self.seq_len(seq_slot) > 0 || self.mtp_pos(seq_slot) > 0
    }

    fn graph_capture_count(&self) -> u64 {
        self.graph_capture_count
    }

    fn expert_cache_decode_stats(&self) -> Option<(u64, u64)> {
        let d = self.expert_cache.decode_telemetry();
        Some((d.total_vram_hits, d.total_cpu_misses))
    }

    fn decode_batch(
        &mut self,
        items: &[StepBatchItem<'_>],
        want_logits: bool,
    ) -> Result<Vec<ForwardStepOutput>, ModelError> {
        self.ensure_not_demoted()?;
        if items.is_empty() {
            return Ok(Vec::new());
        }
        if items.len() > MAX_BATCH || (items.len() == 2 && items[0].seq_slot == items[1].seq_slot) {
            let mut outs = Vec::with_capacity(items.len());
            for it in items {
                let single = StepBatchItem {
                    seq_slot: it.seq_slot,
                    token: it.token,
                    banned_tokens: it.banned_tokens,
                };
                let mut v =
                    ModelBackend::decode_batch(self, std::slice::from_ref(&single), want_logits)?;
                outs.push(v.remove(0));
            }
            return Ok(outs);
        }

        let mut mtp_sync_slots: Vec<(usize, usize, u32)> = Vec::new();
        for it in items {
            if it.seq_slot >= MAX_BATCH {
                return Err(ModelError::InvalidConfig(format!(
                    "seq_slot {} >= {MAX_BATCH}",
                    it.seq_slot
                )));
            }
            self.spec_pending[it.seq_slot] = None;
            let pos_before = self.seq_states[it.seq_slot].pos;
            if self.mtp_weights.is_some()
                && pos_before > 0
                && self.seq_states[it.seq_slot].has_last_h
                && self.seq_states[it.seq_slot].mtp_pos + 1 == pos_before
                && self.save_seq_last_h_for_k0(it.seq_slot)?
            {
                mtp_sync_slots.push((it.seq_slot, pos_before, it.token));
            }
        }

        let tok_arrs: Vec<[u32; 1]> = items.iter().map(|it| [it.token]).collect();
        let refs: Vec<(usize, &[u32])> = items
            .iter()
            .zip(tok_arrs.iter())
            .map(|(it, arr)| (it.seq_slot, arr.as_slice()))
            .collect();

        let (h0, m0) = self.expert_cache_stats();
        let mut no_tap = EagerDebugTap::disabled();
        let mode = if want_logits {
            decode::FullLogitsMode::Owned
        } else {
            decode::FullLogitsMode::None
        };
        let (full_outs, greedy) =
            self.decode_verify_batch_inner(&refs, &mut no_tap, mode, false, None)?;

        let mut results = Vec::with_capacity(items.len());
        let mut full_iter = full_outs.into_iter();
        for (idx, it) in items.iter().enumerate() {
            let (mut argmax_token, mut p_max) = greedy[idx];
            let mut logits_opt = if want_logits {
                full_iter.next().map(|o| o.logits)
            } else {
                None
            };
            if want_logits {
                if !it.banned_tokens.is_empty()
                    && let Some(ref mut logits) = logits_opt
                {
                    for &b in it.banned_tokens {
                        if let Some(slot) = logits.get_mut(b as usize) {
                            *slot = f32::NEG_INFINITY;
                        }
                    }
                    let (am, pm) = compute_argmax_and_pmax(logits, &[]);
                    argmax_token = am;
                    p_max = pm;
                }
            } else if !it.banned_tokens.is_empty() && it.banned_tokens.contains(&argmax_token) {
                let mut logits = self.read_logits_row(idx)?;
                for &b in it.banned_tokens {
                    if let Some(slot) = logits.get_mut(b as usize) {
                        *slot = f32::NEG_INFINITY;
                    }
                }
                let (am, pm) = compute_argmax_and_pmax(&logits, &[]);
                argmax_token = am;
                p_max = pm;
            }
            results.push(ForwardStepOutput {
                logits_f32: logits_opt,
                argmax_token,
                p_max,
                expert_hits: 0,
                expert_misses: 0,
            });
        }
        for (slot, target_mtp_len, tok) in mtp_sync_slots {
            self.commit_mtp_k0_gpu(slot, target_mtp_len, tok)?;
        }
        let (h1, m1) = self.expert_cache_stats();
        if let Some(first) = results.first_mut() {
            first.expert_hits = h1.saturating_sub(h0);
            first.expert_misses = m1.saturating_sub(m0);
        }
        Ok(results)
    }

    fn bind_current_thread(&self) -> Result<(), ModelError> {
        self.rt.bind_current_thread()?;
        Ok(())
    }

    fn sync_streams(&self) -> Result<(), ModelError> {
        self.rt.blocking_sync_compute()?;
        self.rt.blocking_sync_copy()?;
        self.rt.blocking_sync_side()?;
        self.promo_stream.synchronize()?;
        Ok(())
    }

    fn expert_cache_stats(&self) -> (u64, u64) {
        let t = self.expert_cache.telemetry();
        (t.total_vram_hits, t.total_cpu_misses)
    }

    fn vram_used_bytes(&self) -> usize {
        self.static_vram_bytes() + self.vram_vmm.mapped_bytes()
    }

    fn host_ram_used_bytes(&self) -> usize {
        self.host_embd.host_bytes()
            + self.expert_store.mapped_bytes()
            + self.vision_host_weights_bytes()
            + self.warm_dense_bundle.shadow_bytes()
            + self.pinned_staging_host_bytes()
    }

    fn as_speculative(&mut self) -> Option<&mut dyn SpeculativeBackend> {
        Some(self)
    }

    fn as_vision(&mut self) -> Option<&mut dyn VisionBackend> {
        if self.vision.is_some() {
            Some(self)
        } else {
            None
        }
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

impl SpeculativeBackend for Mistral5Model {
    fn max_draft_depth(&self) -> usize {
        4
    }

    fn owns_kv_cache(&self) -> bool {
        false
    }

    fn supports_split_verify(&self) -> bool {
        true
    }

    fn has_neural_drafter(&self) -> bool {
        self.mtp_weights.is_some()
    }

    fn can_verify_in_place(&self, seq_slot: usize, verify_tokens_len: usize) -> bool {
        self.can_verify_greedy_in_place(seq_slot, verify_tokens_len)
    }

    fn prepare_lookup_verify(
        &mut self,
        seq_slot: usize,
        tok_0: u32,
        sync_drafter: bool,
    ) -> Result<bool, ModelError> {
        self.ensure_not_demoted()?;
        if seq_slot >= MAX_BATCH {
            return Err(ModelError::InvalidConfig(format!(
                "seq_slot {seq_slot} >= {MAX_BATCH}"
            )));
        }
        self.split_verify_state[seq_slot] = None;
        let mtp_before = self.seq_states[seq_slot].mtp_pos;
        if sync_drafter && self.mtp_weights.is_some() {
            let ok = self.commit_mtp_tok0_from_last_h(seq_slot, mtp_before + 1, tok_0)?;
            if !ok {
                return Ok(false);
            }
        }
        self.split_verify_state[seq_slot] = Some((self.seq_states[seq_slot].pos, mtp_before));
        Ok(true)
    }

    #[allow(clippy::type_complexity)]
    fn draft_adaptive_chain(
        &mut self,
        seq_slot: usize,
        last_token: u32,
        initial_depth: usize,
        max_depth: usize,
        should_extend: &mut dyn FnMut(&[(u32, f32)]) -> bool,
    ) -> Result<(Vec<(u32, f32)>, Option<f64>), ModelError> {
        self.ensure_not_demoted()?;
        if seq_slot >= MAX_BATCH {
            return Err(ModelError::InvalidConfig(format!(
                "seq_slot {seq_slot} >= {MAX_BATCH}"
            )));
        }
        self.split_verify_state[seq_slot] = None;
        let mtp_before = self.seq_states[seq_slot].mtp_pos;
        let eff_max = max_depth.min(self.max_draft_depth());
        let (pairs, step_ms) = self.draft_mtp_adaptive_greedy_with_conf(
            seq_slot,
            last_token,
            initial_depth,
            eff_max,
            |p| should_extend(p),
        )?;
        self.split_verify_state[seq_slot] = Some((self.seq_states[seq_slot].pos, mtp_before));
        Ok((pairs, step_ms))
    }

    fn commit_k0_after_draft(&mut self, seq_slot: usize) {
        if seq_slot < MAX_BATCH
            && let Some((_, mtp_before)) = self.split_verify_state[seq_slot].take()
        {
            self.commit_mtp(seq_slot, mtp_before + 1);
        }
    }

    fn split_verify_eval(
        &mut self,
        seq_slot: usize,
        verify_tokens: &[u32],
        mode: SplitVerifyMode,
        logits_buf: &mut Vec<f32>,
        hidden_buf: &mut Vec<f32>,
    ) -> Result<SplitVerifyEval, ModelError> {
        self.ensure_not_demoted()?;
        if seq_slot >= MAX_BATCH {
            return Err(ModelError::InvalidConfig(format!(
                "seq_slot {seq_slot} >= {MAX_BATCH}"
            )));
        }
        let mtp_before = self.split_verify_state[seq_slot]
            .map(|(_, mb)| mb)
            .unwrap_or_else(|| self.seq_states[seq_slot].mtp_pos);
        let backup = self.verify_backup_ptr_for(seq_slot);
        let snap_pos = self.snapshot_seq_state(seq_slot, backup)?;
        self.split_verify_state[seq_slot] = Some((snap_pos, mtp_before));

        let in_place = self.can_verify_greedy_in_place(seq_slot, verify_tokens.len());
        match mode {
            SplitVerifyMode::GpuGreedy if in_place => {
                let g = self.verify_seq_tokens_greedy(seq_slot, verify_tokens)?;
                Ok(SplitVerifyEval::GpuTokens(g))
            }
            SplitVerifyMode::GpuSampled(spec) if in_place && self.supports_gpu_sampling() => {
                let g = self.verify_seq_tokens_sampled(seq_slot, verify_tokens, spec)?;
                Ok(SplitVerifyEval::GpuTokens(g))
            }
            _ => {
                self.verify_seq_tokens_into(seq_slot, verify_tokens, logits_buf, hidden_buf)?;
                Ok(SplitVerifyEval::LogitsInBuf)
            }
        }
    }

    fn split_verify_read_logits_row(&mut self, row: usize) -> Result<Option<Vec<f32>>, ModelError> {
        self.try_read_verify_logits_row(row)
    }

    fn split_verify_commit(
        &mut self,
        seq_slot: usize,
        verify_tokens: &[u32],
        accepted_drafts: usize,
        sync_drafter: bool,
        need_replay_logits: bool,
        gpu_fast_path: bool,
        hidden_buf: &[f32],
    ) -> Result<SplitVerifyCommit, ModelError> {
        self.ensure_not_demoted()?;
        if seq_slot >= MAX_BATCH {
            return Err(ModelError::InvalidConfig(format!(
                "seq_slot {seq_slot} >= {MAX_BATCH}"
            )));
        }
        if verify_tokens.is_empty() || accepted_drafts >= verify_tokens.len() {
            return Err(ModelError::InvalidConfig(format!(
                "invalid split_verify_commit accepted_drafts={accepted_drafts} for verify_tokens len {}",
                verify_tokens.len()
            )));
        }
        let (snap_pos, mtp_pos_before) =
            self.split_verify_state[seq_slot].take().ok_or_else(|| {
                ModelError::InvalidConfig(
                    "split_verify_commit called without active split_verify_eval".into(),
                )
            })?;
        let drafts_len = verify_tokens.len() - 1;
        let accepted_slice = &verify_tokens[..=accepted_drafts];
        let do_sync_mtp = sync_drafter && self.mtp_weights.is_some();
        let mut no_tap = EagerDebugTap::disabled();
        let mut replay_logits = None;
        let mut replay_ns = 0u64;
        let mut mtp_replayed = false;
        let mut gdp_on_side = false;

        if accepted_drafts == drafts_len {
            if need_replay_logits {
                let t_rep = Instant::now();
                let backup = self.verify_backup_ptr_for(seq_slot);
                self.restore_seq_state(seq_slot, backup, snap_pos)?;
                let replay_out = if do_sync_mtp {
                    mtp_replayed = true;
                    self.prefill_seq_with_mtp(seq_slot, accepted_slice, &mut no_tap)?
                } else {
                    self.prefill_seq(seq_slot, accepted_slice, &mut no_tap)?
                };
                replay_logits = Some(replay_out.logits);
                replay_ns = t_rep.elapsed().as_nanos() as u64;
            }
        } else {
            let t_rep = Instant::now();
            let backup = self.verify_backup_ptr_for(seq_slot);
            let fast_ok = if need_replay_logits {
                false
            } else if do_sync_mtp {
                if self.replay_gdp_only_on_side(seq_slot, backup, snap_pos, accepted_slice.len())? {
                    gdp_on_side = true;
                    true
                } else {
                    self.replay_gdp_only(seq_slot, backup, snap_pos, accepted_slice.len())?
                }
            } else {
                self.replay_gdp_only(seq_slot, backup, snap_pos, accepted_slice.len())?
            };
            if !fast_ok {
                self.restore_seq_state(seq_slot, backup, snap_pos)?;
                if gpu_fast_path && !need_replay_logits {
                    if do_sync_mtp {
                        mtp_replayed = true;
                        let _ = self.prefill_seq_greedy_with_mtp(seq_slot, accepted_slice)?;
                    } else {
                        let _ = self.prefill_seq_greedy(seq_slot, accepted_slice)?;
                    }
                } else {
                    let replay_out = if do_sync_mtp {
                        mtp_replayed = true;
                        self.prefill_seq_with_mtp(seq_slot, accepted_slice, &mut no_tap)?
                    } else {
                        self.prefill_seq(seq_slot, accepted_slice, &mut no_tap)?
                    };
                    replay_logits = Some(replay_out.logits);
                }
            }
            replay_ns = t_rep.elapsed().as_nanos() as u64;
        }

        let t_cm = Instant::now();
        if do_sync_mtp && !mtp_replayed {
            let target_mtp_len = mtp_pos_before + 1 + accepted_drafts;
            let gpu_res = self.commit_mtp_from_verify_gpu(
                seq_slot,
                target_mtp_len,
                mtp_pos_before,
                verify_tokens,
            );
            if gdp_on_side {
                let join_res = self.side_fj.join(self.rt.compute_stream);
                if let Err(e) = gpu_res {
                    let _ = join_res;
                    return Err(e);
                }
                join_res?;
                self.capture_aligned_ckpt_if_boundary(seq_slot)?;
                self.resolve_pending_verify_slot(seq_slot, accepted_slice.len())?;
            }
            let gpu_committed = gpu_res?;
            if !gpu_committed {
                let cur_mtp_pos = self.mtp_pos(seq_slot);
                let hidden_size = self.m5_config.hidden_size;
                if target_mtp_len > cur_mtp_pos && !hidden_buf.is_empty() {
                    let mut tail_pairs: Vec<(u32, &[f32])> =
                        Vec::with_capacity(target_mtp_len - cur_mtp_pos);
                    for p in cur_mtp_pos..target_mtp_len {
                        let rel = p.saturating_sub(mtp_pos_before);
                        let h_end = rel * hidden_size;
                        if rel > 0 && rel < verify_tokens.len() && h_end <= hidden_buf.len() {
                            let h_slice = &hidden_buf[(rel - 1) * hidden_size..h_end];
                            tail_pairs.push((verify_tokens[rel], h_slice));
                        }
                    }
                    if tail_pairs.len() == target_mtp_len - cur_mtp_pos {
                        self.commit_mtp_synced(seq_slot, target_mtp_len, &tail_pairs)?;
                    } else {
                        self.commit_mtp(seq_slot, cur_mtp_pos);
                    }
                } else {
                    self.commit_mtp(seq_slot, cur_mtp_pos.min(target_mtp_len));
                }
            }
        } else {
            self.resolve_pending_verify_slot(seq_slot, accepted_slice.len())?;
        }
        let commit_ns = t_cm.elapsed().as_nanos() as u64;

        Ok(SplitVerifyCommit {
            replay_logits,
            replay_ns,
            commit_ns,
        })
    }

    fn draft_proposal(
        &mut self,
        seq_slot: usize,
        last_token: u32,
        depth: usize,
    ) -> Result<DraftProposal, ModelError> {
        self.ensure_not_demoted()?;
        if seq_slot >= MAX_BATCH {
            return Err(ModelError::InvalidConfig(format!(
                "seq_slot {seq_slot} >= {MAX_BATCH}"
            )));
        }
        let eff_depth = depth.min(self.max_draft_depth());
        let mtp_before = self.seq_states[seq_slot].mtp_pos;
        let pairs = if eff_depth == 0 || self.mtp_weights.is_none() {
            Vec::new()
        } else {
            self.draft_mtp_greedy_with_conf(seq_slot, last_token, eff_depth)?
        };
        self.spec_pending[seq_slot] = Some((last_token, mtp_before));
        let mut tokens = Vec::with_capacity(pairs.len());
        let mut probs = Vec::with_capacity(pairs.len());
        for (t, p) in pairs {
            tokens.push(t);
            probs.push(p);
        }
        Ok(DraftProposal::Chain {
            tokens,
            proposal_probs: Some(probs),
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
        self.ensure_not_demoted()?;
        if seq_slot >= MAX_BATCH {
            return Err(ModelError::InvalidConfig(format!(
                "seq_slot {seq_slot} >= {MAX_BATCH}"
            )));
        }
        let (drafts, prop_probs) = match proposal {
            DraftProposal::Chain {
                tokens,
                proposal_probs,
            } => (tokens.as_slice(), proposal_probs.as_deref()),
            DraftProposal::Tree { .. } => {
                return Err(ModelError::InvalidConfig(
                    "Mistral5 MTP SpeculativeBackend requires DraftProposal::Chain".into(),
                ));
            }
        };
        if drafts.len() > self.max_draft_depth() {
            return Err(ModelError::InvalidConfig(format!(
                "draft length {} exceeds max_draft_depth {}",
                drafts.len(),
                self.max_draft_depth()
            )));
        }
        let (last_token, mtp_before) = self.spec_pending[seq_slot].take().ok_or_else(|| {
            ModelError::InvalidConfig(
                "verify_proposal called without matching draft_proposal on seq_slot".into(),
            )
        })?;

        if drafts.is_empty() {
            let step = ModelBackend::decode_one(
                self,
                seq_slot,
                last_token,
                temperature > 0.0 || !banned_tokens.is_empty(),
            )?;
            let (bonus_token, p_max) = if temperature > 0.0
                && let Some(ref logits) = step.logits_f32
            {
                let (probs, pm) = build_target_probs(logits, temperature, top_p, banned_tokens);
                let u = self.next_spec_rand_f32();
                (sample_categorical(&probs, u), pm)
            } else if !banned_tokens.is_empty()
                && let Some(ref logits) = step.logits_f32
            {
                compute_argmax_and_pmax(logits, banned_tokens)
            } else {
                (step.argmax_token, step.p_max)
            };
            return Ok(VerifyOutcome {
                accepted_tokens: Vec::new(),
                bonus_token,
                p_max_values: vec![p_max],
                expert_hits: step.expert_hits,
                expert_misses: step.expert_misses,
            });
        }

        let mut verify_tokens = Vec::with_capacity(1 + drafts.len());
        verify_tokens.push(last_token);
        verify_tokens.extend_from_slice(drafts);

        let (h0, m0) = self.expert_cache_stats();
        let backup = self.verify_backup_ptr_for(seq_slot);
        let snap_pos = self.snapshot_seq_state(seq_slot, backup)?;

        let mut accepted_tokens = Vec::with_capacity(drafts.len());
        let mut p_max_values = Vec::with_capacity(drafts.len() + 1);
        let bonus_token: u32;

        if temperature <= 0.0 && banned_tokens.is_empty() {
            let greedy = self.verify_seq_tokens_greedy(seq_slot, &verify_tokens)?;
            let mut b_tok = greedy[drafts.len()].0;
            let mut all_accepted = true;
            for (i, &d_tok) in drafts.iter().enumerate() {
                let (pred, pm) = greedy[i];
                p_max_values.push(pm);
                if pred == d_tok {
                    accepted_tokens.push(d_tok);
                } else {
                    b_tok = pred;
                    all_accepted = false;
                    break;
                }
            }
            if all_accepted {
                p_max_values.push(greedy[drafts.len()].1);
            }
            bonus_token = b_tok;
        } else {
            let mut no_tap = EagerDebugTap::disabled();
            let outs = self.verify_seq_tokens(seq_slot, &verify_tokens, &mut no_tap)?;
            if temperature <= 0.0 {
                let mut b_tok = 0u32;
                let mut all_accepted = true;
                for (i, &d_tok) in drafts.iter().enumerate() {
                    let (pred, pm) = compute_argmax_and_pmax(&outs[i].logits, banned_tokens);
                    p_max_values.push(pm);
                    if pred == d_tok {
                        accepted_tokens.push(d_tok);
                    } else {
                        b_tok = pred;
                        all_accepted = false;
                        break;
                    }
                }
                if all_accepted {
                    let (pred, pm) =
                        compute_argmax_and_pmax(&outs[drafts.len()].logits, banned_tokens);
                    b_tok = pred;
                    p_max_values.push(pm);
                }
                bonus_token = b_tok;
            } else {
                let mut b_tok = 0u32;
                let mut all_accepted = true;
                for (i, &d_tok) in drafts.iter().enumerate() {
                    let (p_dist, pm) =
                        build_target_probs(&outs[i].logits, temperature, top_p, banned_tokens);
                    p_max_values.push(pm);
                    let p_d = p_dist.get(d_tok as usize).copied().unwrap_or(0.0);
                    let q_d = prop_probs
                        .and_then(|ps| ps.get(i))
                        .copied()
                        .unwrap_or(1.0)
                        .max(1e-6);
                    let accept_prob = (p_d / q_d).min(1.0);
                    let r = self.next_spec_rand_f32();
                    if r < accept_prob && p_d > 0.0 {
                        accepted_tokens.push(d_tok);
                    } else {
                        let mut resid = p_dist;
                        if let Some(slot) = resid.get_mut(d_tok as usize) {
                            *slot = (*slot - q_d).max(0.0);
                        }
                        let r_sum: f32 = resid.iter().sum();
                        let u = self.next_spec_rand_f32();
                        if r_sum > 1e-8 {
                            let inv = 1.0 / r_sum;
                            for v in &mut resid {
                                *v *= inv;
                            }
                            b_tok = sample_categorical(&resid, u);
                        } else {
                            let (fallback_dist, _) = build_target_probs(
                                &outs[i].logits,
                                temperature,
                                top_p,
                                banned_tokens,
                            );
                            b_tok = sample_categorical(&fallback_dist, u);
                        }
                        all_accepted = false;
                        break;
                    }
                }
                if all_accepted {
                    let (p_dist, pm) = build_target_probs(
                        &outs[drafts.len()].logits,
                        temperature,
                        top_p,
                        banned_tokens,
                    );
                    p_max_values.push(pm);
                    let u = self.next_spec_rand_f32();
                    b_tok = sample_categorical(&p_dist, u);
                }
                bonus_token = b_tok;
            }
        }

        let accepted_chain_len = 1 + accepted_tokens.len();
        let mut used_fallback_prefill = false;
        let mut gdp_on_side = false;
        if accepted_chain_len < verify_tokens.len() {
            let fast_ok = if self.mtp_weights.is_some()
                && self.replay_gdp_only_on_side(seq_slot, backup, snap_pos, accepted_chain_len)?
            {
                gdp_on_side = true;
                true
            } else {
                self.replay_gdp_only(seq_slot, backup, snap_pos, accepted_chain_len)?
            };
            if !fast_ok {
                self.restore_seq_state(seq_slot, backup, snap_pos)?;
                let mut no_tap = EagerDebugTap::disabled();
                let _ = self.prefill_seq_with_mtp(
                    seq_slot,
                    &verify_tokens[..accepted_chain_len],
                    &mut no_tap,
                )?;
                used_fallback_prefill = true;
            }
        }
        if !used_fallback_prefill && self.mtp_weights.is_some() {
            let gpu_res = self.commit_mtp_from_verify_gpu(
                seq_slot,
                mtp_before + accepted_chain_len,
                mtp_before,
                &verify_tokens,
            );
            if gdp_on_side {
                let join_res = self.side_fj.join(self.rt.compute_stream);
                if let Err(e) = gpu_res {
                    let _ = join_res;
                    return Err(e);
                }
                join_res?;
                self.capture_aligned_ckpt_if_boundary(seq_slot)?;
                self.resolve_pending_verify_slot(seq_slot, accepted_chain_len)?;
            }
            let _ = gpu_res?;
        }
        self.flush_pending_verify_routing()?;
        let (h1, m1) = self.expert_cache_stats();

        Ok(VerifyOutcome {
            accepted_tokens,
            bonus_token,
            p_max_values,
            expert_hits: h1.saturating_sub(h0),
            expert_misses: m1.saturating_sub(m0),
        })
    }
}

impl VisionBackend for Mistral5Model {
    fn plan_media(&self, input: &MediaInput) -> Result<PlannedMedia, ModelError> {
        let vst = self
            .vision
            .as_ref()
            .ok_or_else(|| ModelError::InvalidConfig("model has no vision encoder".into()))?;
        match input {
            MediaInput::Image { bytes, .. } => {
                let v_cfg = *vst.encoder.config();
                let content_hash = VisionMediaCache::hash_bytes(bytes);
                let decoded = decode_image_bytes(bytes)?;
                let plan = plan_image(
                    decoded.width,
                    decoded.height,
                    v_cfg.image_size,
                    v_cfg.patch_size,
                    v_cfg.merge_size,
                )?;
                let mut expanded = Vec::with_capacity(plan.block_rows());
                for r in 0..plan.rows {
                    for _ in 0..plan.cols {
                        expanded.push(v_cfg.image_token_id);
                    }
                    if r + 1 < plan.rows {
                        expanded.push(v_cfg.image_break_token_id);
                    } else {
                        expanded.push(v_cfg.image_end_token_id);
                    }
                }
                Ok(PlannedMedia {
                    token_count: plan.merged_count(),
                    grid_thw: [1, plan.rows, plan.cols],
                    content_hash,
                    expanded_placeholder_tokens: expanded,
                })
            }
            MediaInput::VideoFrames { .. } => Err(ModelError::UnsupportedArch(
                "Mistral5 Pixtral vision encoder does not support VideoFrames".into(),
            )),
        }
    }

    fn encode_media(&mut self, input: &MediaInput) -> Result<Arc<EncodedMedia>, ModelError> {
        self.ensure_not_demoted()?;
        if self.vision.is_none() {
            return Err(ModelError::InvalidConfig(
                "model has no vision encoder".into(),
            ));
        }
        match input {
            MediaInput::Image { bytes, .. } => {
                let content_hash = VisionMediaCache::hash_bytes(bytes);
                let (plan, rows_f32, _) = self.encode_image_borrowed_f32(bytes)?;
                Ok(Arc::new(EncodedMedia {
                    embeddings_f32: rows_f32,
                    token_count: plan.merged_count(),
                    hidden_size: self.m5_config.hidden_size,
                    mrope_positions: None,
                    content_hash,
                }))
            }
            MediaInput::VideoFrames { .. } => Err(ModelError::UnsupportedArch(
                "Mistral5 Pixtral vision encoder does not support VideoFrames".into(),
            )),
        }
    }

    fn placeholder_token_id(&self) -> u32 {
        self.vision
            .as_ref()
            .map(|v| v.encoder.config().image_token_id)
            .unwrap_or(10)
    }

    fn media_break_token_id(&self) -> Option<u32> {
        self.vision
            .as_ref()
            .map(|v| v.encoder.config().image_break_token_id)
    }

    fn media_end_token_id(&self) -> Option<u32> {
        self.vision
            .as_ref()
            .map(|v| v.encoder.config().image_end_token_id)
    }
}

impl PrefixParkable for Mistral5Model {
    fn park_schema_hash(&self) -> [u8; 32] {
        self.topology.v3_schema_hash()
    }

    fn park_page_tokens(&self) -> usize {
        MISTRAL5_SDSA_TOKENS_PER_PAGE
    }

    fn export_kv_page(&mut self, seq_slot: usize, page_idx: usize) -> Result<Vec<u8>, ModelError> {
        self.ensure_not_demoted()?;
        let mut pages = self.capture_seq_pages(seq_slot, &[page_idx])?;
        Ok(pages.pop().expect("requested single page").1)
    }

    fn export_running_state(
        &mut self,
        seq_slot: usize,
    ) -> Result<ParkedRunningStateBlob, ModelError> {
        self.ensure_not_demoted()?;
        if seq_slot >= MAX_BATCH {
            return Err(ModelError::InvalidConfig("invalid seq_slot".into()));
        }
        let pos = self.seq_states[seq_slot].pos;
        let page_toks = self.kv_layout.tokens_per_page;
        if pos == 0 {
            return Ok(ParkedRunningStateBlob {
                token_count: 0,
                running_state_bytes: vec![0u8; self.ckpt_bytes],
            });
        }
        if pos.is_multiple_of(page_toks) {
            let arc = self.capture_seq_gdp_ckpt(seq_slot, pos)?;
            return Ok(ParkedRunningStateBlob {
                token_count: pos,
                running_state_bytes: Arc::try_unwrap(arc).unwrap_or_else(|a| (*a).clone()),
            });
        }
        if let Some(ckpt_pos) = self.best_rewind_ckpt_pos(seq_slot, pos) {
            let arc = self.capture_seq_gdp_ckpt(seq_slot, ckpt_pos)?;
            return Ok(ParkedRunningStateBlob {
                token_count: ckpt_pos,
                running_state_bytes: Arc::try_unwrap(arc).unwrap_or_else(|a| (*a).clone()),
            });
        }
        let arc = self.capture_seq_gdp_ckpt(seq_slot, pos)?;
        Ok(ParkedRunningStateBlob {
            token_count: pos,
            running_state_bytes: Arc::try_unwrap(arc).unwrap_or_else(|a| (*a).clone()),
        })
    }

    fn restore_kv_pages_and_state(
        &mut self,
        seq_slot: usize,
        keep_pages: usize,
        pages: &[&[u8]],
        state: &ParkedRunningStateBlob,
    ) -> Result<usize, ModelError> {
        self.ensure_not_demoted()?;
        if seq_slot >= MAX_BATCH {
            return Err(ModelError::InvalidConfig("invalid seq_slot".into()));
        }
        self.spec_pending[seq_slot] = None;
        self.split_verify_state[seq_slot] = None;
        let page_toks = self.kv_layout.tokens_per_page;
        let total_pages = keep_pages + pages.len();
        let expected_pages = state.token_count.div_ceil(page_toks);
        if total_pages != expected_pages {
            return Err(ModelError::ShapeMismatch(format!(
                "restore_kv_pages_and_state page count {total_pages} != expected {expected_pages} for {} tokens",
                state.token_count
            )));
        }
        let _ = self.restore_seq_paged_from_slices(
            seq_slot,
            keep_pages,
            pages,
            &state.running_state_bytes,
        )?;
        self.seq_states[seq_slot].pos = state.token_count;
        if !state.token_count.is_multiple_of(page_toks) {
            self.seq_states[seq_slot].reset_ckpts(None);
        }
        Ok(state.token_count)
    }

    fn align_rewind_on_park(&self) -> bool {
        false
    }

    fn supports_inline_prefill_park(&self) -> bool {
        false
    }

    fn pin_prefill_checkpoint(&mut self, seq_slot: usize) {
        self.pin_prefill_aligned_ckpt(seq_slot);
    }

    fn pinned_extra_checkpoint(&self, seq_slot: usize) -> Option<(usize, Arc<Vec<u8>>)> {
        self.pinned_prefill_ckpt(seq_slot)
    }

    fn parkable_len_le(&self, seq_slot: usize, max_len: usize) -> Option<usize> {
        self.best_rewind_ckpt_pos(seq_slot, max_len)
    }
}

impl VramShrinkable for Mistral5Model {
    fn shrink_vram_bytes(&mut self, target_bytes: usize) -> Result<usize, ModelError> {
        if self.is_demoted.load(Ordering::Acquire) {
            return Ok(0);
        }
        self.shrink_vram_vmm(target_bytes)
    }

    fn regrow_vram_bytes(&mut self, target_bytes: usize) -> Result<usize, ModelError> {
        if self.is_demoted.load(Ordering::Acquire) {
            return Ok(0);
        }
        self.regrow_vram_vmm(target_bytes)
    }

    fn vram_min_resident_bytes(&self) -> usize {
        if self.is_demoted.load(Ordering::Acquire) {
            return 0;
        }
        let slab_bytes = self.vram_vmm.slab_bytes();
        let sbs_per_slab = (slab_bytes / self.arena.superblock_bytes.max(1)).max(1);
        let min_expert_sbs = (4 * sbs_per_slab).min(self.arena.total_blocks / 4);
        let mut pinned_slabs = 0usize;
        for s in 0..self.vram_vmm.slab_count() {
            if !self.vram_vmm.is_slab_mapped(s) {
                continue;
            }
            let sb_lo = s * sbs_per_slab;
            let sb_hi = sb_lo + sbs_per_slab;
            if sb_lo < min_expert_sbs || sb_hi > self.arena.kv_lo {
                pinned_slabs += 1;
            }
        }
        self.static_vram_bytes()
            + pinned_slabs.max(1).min(self.vram_vmm.mapped_slabs()) * slab_bytes
    }

    fn vram_elastic_bytes(&self) -> usize {
        if self.is_demoted.load(Ordering::Acquire) {
            return 0;
        }
        let slab_bytes = self.vram_vmm.slab_bytes();
        let sbs_per_slab = (slab_bytes / self.arena.superblock_bytes.max(1)).max(1);
        let min_expert_sbs = (4 * sbs_per_slab).min(self.arena.total_blocks / 4);
        let mut elastic_slabs = 0usize;
        for s in 0..self.vram_vmm.slab_count() {
            if !self.vram_vmm.is_slab_mapped(s) {
                continue;
            }
            let sb_lo = s * sbs_per_slab;
            let sb_hi = sb_lo + sbs_per_slab;
            if sb_lo >= min_expert_sbs && sb_hi <= self.arena.kv_lo {
                elastic_slabs += 1;
            }
        }
        elastic_slabs * slab_bytes
    }

    fn has_unmapped_elastic_vram(&self) -> bool {
        let snap = self.vram_broker.snapshot();
        let broker_avail_slabs = self
            .vram_broker
            .max_slabs()
            .saturating_sub(snap.total_leased_slabs() + snap.transient_slabs);
        mistral5_has_unmapped_elastic(
            self.is_demoted.load(Ordering::Acquire),
            self.all_on_card,
            self.expert_cache.total_slots(),
            self._n_expert_layers.saturating_mul(self.expert_count),
            self.vram_vmm.mapped_slabs(),
            self.vram_vmm.slab_count(),
            self.vram_vmm.mapped_bytes(),
            self.vram_vmm.reserved_bytes(),
            broker_avail_slabs,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn mistral5_has_unmapped_elastic(
    demoted: bool,
    all_on_card: bool,
    cached_expert_slots: usize,
    total_model_experts: usize,
    mapped_slabs: usize,
    max_arena_slabs: usize,
    mapped_bytes: usize,
    reserved_arena_bytes: usize,
    broker_avail_slabs: usize,
) -> bool {
    if demoted || all_on_card || cached_expert_slots >= total_model_experts {
        return false;
    }
    if mapped_slabs >= max_arena_slabs || mapped_bytes >= reserved_arena_bytes {
        return false;
    }
    broker_avail_slabs > 0
}

impl WarmRamStandby for Mistral5Model {
    fn demote_to_warm_ram(&mut self) -> Result<usize, ModelError> {
        self.demote_to_warm_ram_inner()
    }

    fn promote_from_warm_ram(&mut self) -> Result<usize, ModelError> {
        self.promote_from_warm_ram_inner()
    }

    fn is_demoted(&self) -> bool {
        self.is_demoted.load(Ordering::Acquire)
    }

    fn warm_ram_demote_extra_bytes(&self) -> usize {
        if self.is_demoted.load(Ordering::Acquire) {
            return 0;
        }
        let needed = self.dense_bytes.saturating_add(self.head_proxy_bytes);
        needed.saturating_sub(self.warm_dense_bundle.shadow_bytes())
    }
}

impl Drop for Mistral5Model {
    fn drop(&mut self) {
        let _ = self.wait_host_pinned_idle();
        let _ = self.drain_prefill_banks();
        let _ = self.drain_mtp_promos(true);
        for mut batch in self.in_flight_promotions.drain(..) {
            let _ = batch.event.synchronize();
            batch.leases.clear();
        }
        let _ = self.promo_stream.synchronize();
        let _ = self.rt.blocking_sync_side();
        let _ = self.rt.blocking_sync_copy();
        let _ = self.rt.blocking_sync_compute();
        self.graphs.clear();
        self.draft_chain_graphs.clear();
        self.replay_graphs.clear();
        let _ = self.bell.take();
        if let Some(ref mut v) = self.vision
            && v.splice_in_use
        {
            let _ = v.splice_ev.synchronize();
            v.splice_in_use = false;
        }
        self.vision = None;
        let _ = self.vram_vmm.unmap_all();
        if !self.is_shared_vram_broker {
            let _ = self.vram_broker.release_all_free_slabs();
        }
        self.vram_broker.unregister_owner(self.vram_owner_id);
    }
}

#[allow(dead_code)]
fn _align_helper(v: usize) -> usize {
    align_up(v, TENSOR_ALIGN)
}

#[cfg(test)]
mod tests {
    use super::mistral5_has_unmapped_elastic;

    #[test]
    fn mistral5_elastic_vram_predicate_respects_demote_experts_and_arena_cap() {
        let sb = 256usize << 20;
        assert!(mistral5_has_unmapped_elastic(
            false,
            false,
            1024,
            14_848,
            1,
            2,
            sb,
            2 * sb,
            1,
        ));
        assert!(!mistral5_has_unmapped_elastic(
            true,
            false,
            1024,
            14_848,
            1,
            2,
            sb,
            2 * sb,
            1,
        ));
        assert!(!mistral5_has_unmapped_elastic(
            false,
            true,
            1024,
            14_848,
            1,
            2,
            sb,
            2 * sb,
            1,
        ));
        assert!(!mistral5_has_unmapped_elastic(
            false,
            false,
            14_848,
            14_848,
            1,
            2,
            sb,
            2 * sb,
            1,
        ));
        assert!(!mistral5_has_unmapped_elastic(
            false,
            false,
            1024,
            14_848,
            2,
            2,
            2 * sb,
            2 * sb,
            1,
        ));
        assert!(!mistral5_has_unmapped_elastic(
            false,
            false,
            1024,
            14_848,
            1,
            2,
            2 * sb,
            2 * sb,
            1,
        ));
        assert!(!mistral5_has_unmapped_elastic(
            false,
            false,
            1024,
            14_848,
            1,
            2,
            sb,
            2 * sb,
            0,
        ));
    }
}
