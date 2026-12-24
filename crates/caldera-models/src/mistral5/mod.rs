pub(crate) mod aux_kernels;
mod decode;
mod emit;
mod graph;
mod loader;
mod mtp;
mod prefill;

pub use crate::common::arena_host::{MemAuditSnapshot, capture_mem_audit};
pub use crate::common::vision::{
    CachedVisionEmbedding, CpuVisionRef, DecodedImage, ImagePlan, VisionEncoder,
    VisionEncoderConfig, VisionMediaCache, decode_image_bytes, plan_image, preprocess_mistral5,
};
pub use mtp::MtpDrafter;
pub use prefill::find_mistral_image_blocks;

use crate::common::MatrixWeightPtr;
use crate::common::adapters::{AdapterIdentityHash, RuntimeAdapterSlots};
use crate::common::arena_host::{BasaltUringDiskFallback, HostTokenEmbd, VramQuotaReclaimable};
use crate::common::moe::InFlightPromotionBatch;
use crate::common::spec::{DraftVocabState, PendingVerifyRouting};
use crate::{
    Mistral5BlockSpec, Mistral5Config, Mistral5ForwardOutput, Model, ModelConfig, ModelError,
};
use aux_kernels::AuxKernelLib;
use caldera_cpu::{BellStats, BellTimingStats, MoeBell};
use caldera_cuda::{
    CoarseVmmPool, CuDevicePtr, CuEvent, CuStream, CudaRuntime, HostVmmExpertStore, KernelLibrary,
    MappedBellBuffer, NvrtcGemmBackend, SegmentedCudaGraph, SideStreamForkJoin,
    TwoSidedSuperblockArena,
};
use caldera_formats::{Abl4File, DenseLoraFile};
use caldera_hal::DType;
use caldera_kv::{
    ExpertCacheBank, ExpertCacheTelemetry, GdpCheckpointPool, KvPageHandle, KvPageLayout,
    PagedKvAllocator, PrefixDag,
};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

pub(super) const BASE_SCRATCH_CHUNK: usize = 512;
pub(super) const MAX_PROMPT_CHUNK: usize = 8192;
pub(super) const BELL_PREFILL_BANK_TASKS: usize = 3072;
pub(super) const MAX_BATCH: usize = 2;
pub(super) const MAX_LOGITS_BATCH: usize = 8;
pub(super) const MAX_GRAPH_TOKENS: usize = 8;
pub(super) const MAX_VERIFY_REPLAY: usize = 5;
pub(super) const MAX_DRAFT_CHAIN_DEPTH: usize = 8;

pub(super) const MISTRAL5_CUSTOM_SLOT_WEIGHTS: [u32; 29] = [
    141, 141, 141, 127, 135, 129, 100, 97, 109, 82, 88, 82, 91, 85, 100, 74, 97, 79, 106, 100, 94,
    74, 79, 79, 82, 82, 97, 106, 90,
];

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
pub(super) struct GraphKey {
    pub(super) batch_size: usize,
    pub(super) tokens_per_seq: usize,
    pub(super) kv_bucket: usize,
    pub(super) all_on_card: bool,
    pub(super) record_gdp_replay: bool,
    pub(super) hybrid_cold_split: bool,
    pub(super) single_graph_bell: bool,
    pub(super) use_vhead: bool,
}

#[derive(Clone, Copy)]
pub(super) enum SegmentKind {
    Normal,
    MoERingEnd,
    MoEOverlapEnd,
    MoEHybridMetaEnd { moe_idx: usize },
    MoEHybridOverlapEnd,
}

pub(super) struct CapturedMistral5Graph<'a> {
    pub(super) graph: SegmentedCudaGraph<'a>,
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

#[derive(Debug, Clone)]
pub struct Mistral5LoadOptions {
    pub max_ram_bytes: Option<u64>,
    pub max_vram_arena_bytes: Option<usize>,
    pub expert_cache_slots: Option<usize>,
    pub nvrtc_cache_dir: Option<PathBuf>,
    pub verify_section_checksums: bool,
    pub abl4: Option<(Abl4File, f32)>,
    pub lora: Option<(DenseLoraFile, f32)>,
    pub moe_worker_cores: Option<Vec<usize>>,
    pub io_core: Option<usize>,
    pub kv_dtype: DType,
}

impl Default for Mistral5LoadOptions {
    fn default() -> Self {
        Self {
            max_ram_bytes: None,
            max_vram_arena_bytes: None,
            expert_cache_slots: None,
            nvrtc_cache_dir: None,
            verify_section_checksums: false,
            abl4: None,
            lora: None,
            moe_worker_cores: None,
            io_core: None,
            kv_dtype: DType::Fp8E4m3,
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

pub(super) struct Mistral5VisionState<'a> {
    pub(super) encoder: VisionEncoder<'a>,
    pub(super) cache: VisionMediaCache,
    pub(super) splice_src_host: MappedBellBuffer<'a>,
    pub(super) splice_dst_host: MappedBellBuffer<'a>,
    pub(super) splice_ev: CuEvent,
    pub(super) splice_in_use: bool,
}

pub struct Mistral5Model<'a> {
    pub(super) bell: Option<Box<MoeBell>>,
    pub(super) bell_ctrl: MappedBellBuffer<'a>,
    pub(super) bell_payload: MappedBellBuffer<'a>,
    pub(super) bell_bank_tasks: usize,
    pub(super) in_flight_promotions: Vec<InFlightPromotionBatch>,
    pub(super) expert_store: Box<HostVmmExpertStore<'a>>,
    pub(super) disk_fallback: Arc<BasaltUringDiskFallback>,
    pub(super) host_embd: HostTokenEmbd<'a>,
    pub(super) embd_gather_host: MappedBellBuffer<'a>,
    pub(super) prefill_eids_host: MappedBellBuffer<'a>,
    pub(super) prefill_tail_eids_host: MappedBellBuffer<'a>,
    pub(super) prefill_lat_host: MappedBellBuffer<'a>,
    pub(super) cpu_lat_tids_host: MappedBellBuffer<'a>,
    pub(super) prefill_scatter_tids_host: [MappedBellBuffer<'a>; 2],
    pub(super) prefill_meta_host: [MappedBellBuffer<'a>; 3],
    pub(super) prefill_tab_host: [MappedBellBuffer<'a>; 2],
    pub(super) vram_table_host: [MappedBellBuffer<'a>; 2],
    pub(super) mtp_tab_host: MappedBellBuffer<'a>,
    pub(super) step_scalars_host: MappedBellBuffer<'a>,
    pub(super) s_ptrs_host: MappedBellBuffer<'a>,
    pub(super) mtp_bt_host: MappedBellBuffer<'a>,
    pub(super) mtp_draft_embd_host: MappedBellBuffer<'a>,
    pub(super) mtp_draft_scalars_host: MappedBellBuffer<'a>,
    pub(super) draft_vocab_dyn_host: MappedBellBuffer<'a>,
    pub(super) decode_readback_host: MappedBellBuffer<'a>,
    pub(super) logits_readback_host: MappedBellBuffer<'a>,
    pub(super) h_finals_readback_host: MappedBellBuffer<'a>,
    pub(super) rt: &'a CudaRuntime,
    pub(super) kernels: &'a KernelLibrary<'a>,
    pub(super) gemm: &'a NvrtcGemmBackend<'a>,
    pub(super) aux: AuxKernelLib<'a>,
    pub(super) _basalt_path: PathBuf,
    pub(super) m5_config: Mistral5Config,
    pub(super) model_config: ModelConfig,
    pub(super) dense_slab: CuDevicePtr,
    pub(super) dense_bytes: usize,
    pub(super) output_weight: MatrixWeightPtr,
    pub(super) head_proxy: CuDevicePtr,
    pub(super) output_norm: CuDevicePtr,
    pub(super) readout_weights: CuDevicePtr,
    pub(super) blocks: Vec<BlockWeightPtrs>,
    pub(super) mtp_weights: Option<MtpWeightPtrs>,
    pub(super) adapters: RuntimeAdapterSlots,
    pub(super) vision: Option<Mistral5VisionState<'a>>,
    pub(super) vram_vmm: CoarseVmmPool<'a>,
    pub(super) arena: TwoSidedSuperblockArena,
    pub(super) expert_cache: ExpertCacheBank,
    pub(super) expert_slot_weights: Vec<u32>,
    pub(super) kv_headroom_sbs: usize,
    pub(super) allow_dynamic_lending: bool,
    pub(super) kv_allocator: PagedKvAllocator,
    pub(super) gdp_pool: GdpCheckpointPool,
    pub(super) prefix_dag: PrefixDag,
    pub(super) kv_layout: KvPageLayout,
    pub(super) scratch: ActivationScratch,
    pub(super) step_params: StepParamBuffers,
    pub(super) staging_slab: CuDevicePtr,
    pub(super) staging_slots: Vec<CuDevicePtr>,
    pub(super) seq_states_slab: CuDevicePtr,
    pub(super) seq_states: [SeqRuntimeState; MAX_BATCH],
    pub(super) verify_backup_s_state: [CuDevicePtr; MAX_BATCH],
    pub(super) graphs: HashMap<GraphKey, CapturedMistral5Graph<'a>>,
    pub(super) draft_chain_graphs: HashMap<(usize, usize, usize, bool), SegmentedCudaGraph<'a>>,
    pub(super) replay_graphs: HashMap<(usize, usize, usize, usize), SegmentedCudaGraph<'a>>,
    pub(super) graph_capture_count: u64,
    pub(super) ring_ev: CuEvent,
    pub(super) ring_evs: Vec<CuEvent>,
    pub(super) decode_done_ev: CuEvent,
    pub(super) meta_ev: CuEvent,
    pub(super) cpu_lat_ev: CuEvent,
    pub(super) promo_comp_ev: CuEvent,
    pub(super) promo_stream: CuStream,
    pub(super) side_fj: SideStreamForkJoin<'a>,
    pub(super) draft_vocab: DraftVocabState,
    pub(super) pending_verify_routing: Option<PendingVerifyRouting<MAX_BATCH>>,
    pub(super) prefill_bank_copy_ev: [CuEvent; 2],
    pub(super) prefill_bank_comp_ev: [CuEvent; 2],
    pub(super) prefill_bank_pins: [Vec<usize>; 2],
    pub(super) prefill_bank_in_use: [bool; 2],
    pub(super) prefill_bank_comp_in_use: [bool; 2],
    pub(super) prefill_next_bank: usize,
    pub(super) prefill_hot_meta_ev: CuEvent,
    pub(super) prefill_hot_meta_in_use: bool,
    pub(super) bell_scatter_ev: [CuEvent; 2],
    pub(super) bell_scatter_in_use: [bool; 2],
    pub(super) bell_next_bank: usize,
    pub(super) vram_table_ev: [CuEvent; 2],
    pub(super) vram_table_in_use: [bool; 2],
    pub(super) vram_table_idx: usize,
    pub(super) mtp_promo_ev: CuEvent,
    pub(super) mtp_promo_pins: Vec<usize>,
    pub(super) mtp_promo_in_use: bool,
    pub(super) mtp_tab_dirty: bool,
    pub(super) host_pinned_ev: CuEvent,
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
    pub(super) cold_weights_bytes: u64,
    pub(super) profile_gpu_phases: bool,
    pub(super) phase_profile: Mistral5PhaseProfile,
    pub(super) sub_timers: SubPhaseTimers,
}

unsafe impl Send for Mistral5Model<'_> {}
unsafe impl Sync for Mistral5Model<'_> {}

impl<'a> Mistral5Model<'a> {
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

    pub fn host_vmm_mapped_chunks(&self) -> usize {
        self.expert_store.mapped_chunks()
    }

    pub fn host_vmm_total_chunks(&self) -> usize {
        self.expert_store.total_chunks()
    }

    pub fn adapter_identity_hash(&self) -> AdapterIdentityHash {
        self.adapters.identity_hash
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

    pub fn bell_stats(&self) -> Option<BellStats> {
        self.bell.as_ref().map(|b| b.stats())
    }

    pub fn bell_timing_stats(&self) -> Option<BellTimingStats> {
        self.bell.as_ref().map(|b| b.timing_stats())
    }

    pub fn set_profile_gpu_phases(&mut self, enabled: bool) {
        self.profile_gpu_phases = enabled;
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
        let _ = self.flush_pending_verify_routing();
        self.phase_profile.reset_runtime_counters();
        self.sub_timers.reset();
        self.expert_cache.reset_telemetry();
        if let Some(ref bell) = self.bell {
            bell.reset_timing_stats();
        }
    }
}

impl Model for Mistral5Model<'_> {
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

impl VramQuotaReclaimable for Mistral5Model<'_> {
    fn enforce_vram_quota(&mut self, target_free_bytes: usize) -> Result<usize, ModelError> {
        let need_sbs = target_free_bytes.div_ceil(crate::common::SUPERBLOCK_BYTES);
        let freed_sbs = self.reclaim_expert_sbs_for_kv(need_sbs)?;
        Ok(freed_sbs * crate::common::SUPERBLOCK_BYTES)
    }
}

impl Drop for Mistral5Model<'_> {
    fn drop(&mut self) {
        let _ = self.wait_host_pinned_idle();
        let _ = self.drain_prefill_banks();
        let _ = self.drain_mtp_promos(true);
        for batch in self.in_flight_promotions.drain(..) {
            let _ = self.rt.synchronize_event(batch.event);
            let _ = self.rt.destroy_event(batch.event);
            for cidx in batch.pinned_chunks {
                self.expert_store.unpin_chunk(cidx);
            }
        }
        let _ = self.rt.blocking_sync_stream(self.promo_stream);
        let _ = self.rt.blocking_sync_side();
        let _ = self.rt.blocking_sync_copy();
        let _ = self.rt.blocking_sync_compute();
        self.graphs.clear();
        self.draft_chain_graphs.clear();
        self.replay_graphs.clear();
        let _ = self.bell.take();
        unsafe {
            let _ = (self.rt.api.cu_stream_destroy)(self.promo_stream);
        }
        let _ = self.rt.destroy_event(self.ring_ev);
        for ev in self.ring_evs.drain(..) {
            let _ = self.rt.destroy_event(ev);
        }
        let _ = self.rt.destroy_event(self.decode_done_ev);
        let _ = self.rt.destroy_event(self.meta_ev);
        let _ = self.rt.destroy_event(self.cpu_lat_ev);
        let _ = self.rt.destroy_event(self.promo_comp_ev);
        for ev in self.prefill_bank_copy_ev {
            let _ = self.rt.destroy_event(ev);
        }
        for ev in self.prefill_bank_comp_ev {
            let _ = self.rt.destroy_event(ev);
        }
        let _ = self.rt.destroy_event(self.prefill_hot_meta_ev);
        for ev in self.bell_scatter_ev {
            let _ = self.rt.destroy_event(ev);
        }
        for ev in self.vram_table_ev {
            let _ = self.rt.destroy_event(ev);
        }
        let _ = self.rt.destroy_event(self.mtp_promo_ev);
        let _ = self.rt.destroy_event(self.host_pinned_ev);
        if let Some(ref mut v) = self.vision {
            if v.splice_in_use {
                let _ = self.rt.synchronize_event(v.splice_ev);
                v.splice_in_use = false;
            }
            let _ = self.rt.destroy_event(v.splice_ev);
        }
        self.vision = None;
        let _ = self.rt.free_bytes(self.seq_states_slab);
        let _ = self.rt.free_bytes(self.staging_slab);
        let _ = self.rt.free_bytes(self.step_params.slab_ptr);
        let _ = self.rt.free_bytes(self.scratch.slab_ptr);
        self.adapters.free(self.rt);
        if self.head_proxy != 0 {
            let _ = self.rt.free_bytes(self.head_proxy);
        }
        let _ = self.rt.free_bytes(self.dense_slab);
    }
}
