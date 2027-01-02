use crate::ModelError;
pub use crate::common::profile::{
    GpuPhaseBucket, GpuTimestampProfile, LayerGpuTiming, ModelExpertLayerMap,
    ModelGpuPhaseBreakdown, ModelLayerTiming, ModelProfileDetail, ModelRooflineStats,
    ModelVHeadStats, SubPhaseTiming,
};
use caldera_formats::ExpertLayoutTable;
use caldera_kv::{KvSlotSchema, RunningStateSchema, combined_v3_schema_hash};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PosEncodingKind {
    Linear1D,
    MRoPE3D,
    RelativeTable,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SideTableSchema {
    pub name: String,
    pub entry_bytes: usize,
    pub num_entries: usize,
    pub o_direct_async: bool,
}

impl SideTableSchema {
    pub fn total_bytes(&self) -> Option<usize> {
        self.entry_bytes.checked_mul(self.num_entries)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelTopology {
    pub model_id: String,
    pub num_weight_layers: usize,
    pub num_exec_slots: usize,
    pub residual_streams: usize,
    pub max_batch_slots: usize,
    pub max_context_len: usize,
    pub vocab_size: usize,
    pub pos_encoding: PosEncodingKind,
    pub kv_slots: Vec<KvSlotSchema>,
    pub running_state: RunningStateSchema,
    pub side_tables: Vec<SideTableSchema>,
    pub expert_layout: Option<ExpertLayoutTable>,
}

impl ModelTopology {
    pub fn v3_schema_hash(&self) -> [u8; 32] {
        combined_v3_schema_hash(&self.kv_slots, &self.running_state, &self.model_id)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuSampleSpec {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub min_p: f32,
    pub seed: u64,
    pub base_step: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PrefillChunkOptions {
    pub want_logits: bool,
    pub want_greedy: bool,
    pub populate_drafter: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SplitVerifyMode {
    GpuGreedy,
    GpuSampled(GpuSampleSpec),
    FullLogits,
}

#[derive(Debug, Clone)]
pub enum SplitVerifyEval {
    GpuTokens(Vec<(u32, f32)>),
    LogitsInBuf,
}

#[derive(Debug, Clone, Default)]
pub struct SplitVerifyCommit {
    pub replay_logits: Option<Vec<f32>>,
    pub replay_ns: u64,
    pub commit_ns: u64,
}

#[derive(Debug, Clone)]
pub struct ForwardStepOutput {
    pub logits_f32: Option<Vec<f32>>,
    pub argmax_token: u32,
    pub p_max: f32,
    pub expert_hits: u64,
    pub expert_misses: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct StepBatchItem<'a> {
    pub seq_slot: usize,
    pub token: u32,
    pub banned_tokens: &'a [u32],
}

#[derive(Debug, Clone, PartialEq)]
pub enum DraftProposal {
    Chain {
        tokens: Vec<u32>,
        proposal_probs: Option<Vec<f32>>,
    },
    Tree {
        tokens: Vec<u32>,
        parent_indices: Vec<i32>,
        depths: Vec<u32>,
    },
}

impl DraftProposal {
    pub fn tokens(&self) -> &[u32] {
        match self {
            Self::Chain { tokens, .. } | Self::Tree { tokens, .. } => tokens,
        }
    }

    pub fn len(&self) -> usize {
        self.tokens().len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens().is_empty()
    }
}

#[derive(Debug, Clone)]
pub struct VerifyOutcome {
    pub accepted_tokens: Vec<u32>,
    pub bonus_token: u32,
    pub p_max_values: Vec<f32>,
    pub expert_hits: u64,
    pub expert_misses: u64,
}

#[derive(Debug, Clone)]
pub enum MediaInput {
    Image { bytes: Vec<u8>, media_type: String },
    VideoFrames { frames: Vec<Vec<u8>>, fps: f32 },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlannedMedia {
    pub token_count: usize,
    pub grid_thw: [usize; 3],
    pub content_hash: [u8; 32],
    pub expanded_placeholder_tokens: Vec<u32>,
}

#[derive(Debug, Clone)]
pub struct EncodedMedia {
    pub embeddings_f32: Vec<f32>,
    pub token_count: usize,
    pub hidden_size: usize,
    pub mrope_positions: Option<Vec<[i32; 3]>>,
    pub content_hash: [u8; 32],
}

impl EncodedMedia {
    pub fn byte_len(&self) -> usize {
        self.embeddings_f32.len() * std::mem::size_of::<f32>()
    }
}

#[derive(Debug, Clone)]
pub struct EncodedMediaSpan {
    pub token_start: usize,
    pub token_end: usize,
    pub media: Arc<EncodedMedia>,
}

pub fn find_media_spans(tokens: &[u32], placeholder_id: u32) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut i = 0usize;
    while i < tokens.len() {
        if tokens[i] == placeholder_id {
            let start = i;
            while i < tokens.len() && tokens[i] == placeholder_id {
                i += 1;
            }
            spans.push((start, i));
        } else {
            i += 1;
        }
    }
    spans
}

pub fn find_delimited_media_spans(
    tokens: &[u32],
    placeholder_id: u32,
    break_id: Option<u32>,
    end_id: Option<u32>,
) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut i = 0usize;
    while i < tokens.len() {
        if tokens[i] == placeholder_id {
            let start = i;
            let mut last_end = i + 1;
            i += 1;
            while i < tokens.len() {
                let t = tokens[i];
                if t == placeholder_id || Some(t) == break_id {
                    last_end = i + 1;
                    i += 1;
                } else if Some(t) == end_id {
                    last_end = i + 1;
                    i += 1;
                    break;
                } else {
                    break;
                }
            }
            spans.push((start, last_end));
        } else {
            i += 1;
        }
    }
    spans
}

pub fn compute_argmax_and_pmax(logits: &[f32], banned_tokens: &[u32]) -> (u32, f32) {
    if logits.is_empty() {
        return (0, 0.0);
    }
    let is_banned = |idx: usize| -> bool {
        u32::try_from(idx)
            .ok()
            .is_some_and(|id| banned_tokens.contains(&id))
    };
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &v) in logits.iter().enumerate() {
        if !banned_tokens.is_empty() && is_banned(idx) {
            continue;
        }
        if v > best_val || (best_val == f32::NEG_INFINITY && v.is_nan()) {
            best_val = v;
            best_idx = idx;
        }
    }
    if !best_val.is_finite() {
        return (best_idx as u32, 0.0);
    }
    let mut sum_exp = 0.0f64;
    for (idx, &v) in logits.iter().enumerate() {
        if !banned_tokens.is_empty() && is_banned(idx) {
            continue;
        }
        if v.is_finite() {
            sum_exp += ((v - best_val) as f64).exp();
        }
    }
    let p_max = if sum_exp > 0.0 {
        (1.0 / sum_exp) as f32
    } else {
        0.0
    };
    (best_idx as u32, p_max)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParkedPageBlob {
    pub page_index: usize,
    pub bytes: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParkedRunningStateBlob {
    pub token_count: usize,
    pub running_state_bytes: Vec<u8>,
}

pub trait ModelBackend: Send {
    fn topology(&self) -> &ModelTopology;
    fn seq_len(&self, seq_slot: usize) -> usize;
    fn reset_seq(&mut self, seq_slot: usize) -> Result<(), ModelError>;
    fn rewind_seq(&mut self, seq_slot: usize, target_len: usize) -> Result<bool, ModelError>;
    fn clone_seq_prefix(
        &mut self,
        src_slot: usize,
        dst_slot: usize,
        prefix_len: usize,
    ) -> Result<bool, ModelError>;
    fn prefill_chunk(
        &mut self,
        seq_slot: usize,
        tokens: &[u32],
        media: &[EncodedMediaSpan],
    ) -> Result<ForwardStepOutput, ModelError>;
    fn prefill_chunk_with_opts(
        &mut self,
        seq_slot: usize,
        tokens: &[u32],
        media: &[EncodedMediaSpan],
        _opts: PrefillChunkOptions,
        banned_tokens: &[u32],
    ) -> Result<ForwardStepOutput, ModelError> {
        let mut step = self.prefill_chunk(seq_slot, tokens, media)?;
        if !banned_tokens.is_empty()
            && banned_tokens.contains(&step.argmax_token)
            && let Some(ref logits) = step.logits_f32
        {
            let (argmax, p_max) = compute_argmax_and_pmax(logits, banned_tokens);
            step.argmax_token = argmax;
            step.p_max = p_max;
        }
        Ok(step)
    }
    fn set_defer_prefill_refill(&mut self, _defer: bool) {}
    fn set_cancel_flag(&mut self, _cancel: Option<Arc<AtomicBool>>) {}
    fn finish_deferred_prefill_refill(&mut self) -> Result<(), ModelError> {
        Ok(())
    }
    fn supports_gpu_sampling(&self) -> bool {
        false
    }
    fn decode_one(
        &mut self,
        seq_slot: usize,
        token: u32,
        want_logits: bool,
    ) -> Result<ForwardStepOutput, ModelError>;
    fn decode_one_sampled(
        &mut self,
        seq_slot: usize,
        token: u32,
        _spec: GpuSampleSpec,
        _banned_tokens: &[u32],
    ) -> Result<ForwardStepOutput, ModelError> {
        self.decode_one(seq_slot, token, true)
    }
    fn rewind_candidates_le(&self, _seq_slot: usize, _max_len: usize) -> Option<Vec<usize>> {
        None
    }
    fn can_clone_from_busy_slot(&self) -> bool {
        false
    }
    fn slot_has_state(&self, seq_slot: usize) -> bool {
        self.seq_len(seq_slot) > 0
    }
    fn graph_capture_count(&self) -> u64 {
        0
    }
    fn expert_cache_decode_stats(&self) -> Option<(u64, u64)> {
        None
    }
    fn decode_batch(
        &mut self,
        items: &[StepBatchItem<'_>],
        want_logits: bool,
    ) -> Result<Vec<ForwardStepOutput>, ModelError> {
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
    fn bind_current_thread(&self) -> Result<(), ModelError>;
    fn sync_streams(&self) -> Result<(), ModelError>;
    fn expert_cache_stats(&self) -> (u64, u64) {
        (0, 0)
    }
    fn disk_fallback_stats(&self) -> (u64, u64) {
        (0, 0)
    }
    fn vram_used_bytes(&self) -> usize {
        0
    }
    fn host_ram_used_bytes(&self) -> usize {
        0
    }
    fn set_profile_timestamps(&mut self, _enabled: bool) -> bool {
        false
    }
    fn profile_timestamps_enabled(&self) -> bool {
        false
    }
    fn profile_detail(&self) -> Option<ModelProfileDetail> {
        None
    }
    fn reset_profile_detail(&mut self) {}
    fn as_speculative(&mut self) -> Option<&mut dyn SpeculativeBackend> {
        None
    }
    fn as_vision(&mut self) -> Option<&mut dyn VisionBackend> {
        None
    }
    fn as_prefix_parkable(&mut self) -> Option<&mut dyn PrefixParkable> {
        None
    }
    fn as_vram_shrinkable(&mut self) -> Option<&mut dyn VramShrinkable> {
        None
    }
    fn as_warm_ram_standby(&mut self) -> Option<&mut dyn WarmRamStandby> {
        None
    }
}

pub trait SpeculativeBackend {
    fn max_draft_depth(&self) -> usize;
    fn owns_kv_cache(&self) -> bool;
    fn draft_proposal(
        &mut self,
        seq_slot: usize,
        last_token: u32,
        depth: usize,
    ) -> Result<DraftProposal, ModelError>;
    fn verify_proposal(
        &mut self,
        seq_slot: usize,
        proposal: &DraftProposal,
        temperature: f32,
        top_p: f32,
        banned_tokens: &[u32],
    ) -> Result<VerifyOutcome, ModelError>;
    fn supports_split_verify(&self) -> bool {
        false
    }
    fn has_neural_drafter(&self) -> bool {
        true
    }
    fn can_verify_in_place(&self, _seq_slot: usize, _verify_tokens_len: usize) -> bool {
        true
    }
    fn prepare_lookup_verify(
        &mut self,
        _seq_slot: usize,
        _tok_0: u32,
        _sync_drafter: bool,
    ) -> Result<bool, ModelError> {
        Ok(false)
    }
    #[allow(clippy::type_complexity)]
    fn draft_adaptive_chain(
        &mut self,
        seq_slot: usize,
        last_token: u32,
        _initial_depth: usize,
        max_depth: usize,
        _should_extend: &mut dyn FnMut(&[(u32, f32)]) -> bool,
    ) -> Result<(Vec<(u32, f32)>, Option<f64>), ModelError> {
        let prop = self.draft_proposal(seq_slot, last_token, max_depth)?;
        let pairs = match prop {
            DraftProposal::Chain {
                tokens,
                proposal_probs,
            } => tokens
                .into_iter()
                .enumerate()
                .map(|(i, t)| {
                    let p = proposal_probs
                        .as_ref()
                        .and_then(|ps| ps.get(i).copied())
                        .unwrap_or(1.0);
                    (t, p)
                })
                .collect(),
            DraftProposal::Tree { tokens, .. } => tokens.into_iter().map(|t| (t, 1.0)).collect(),
        };
        Ok((pairs, None))
    }
    fn commit_k0_after_draft(&mut self, _seq_slot: usize) {}
    fn split_verify_eval(
        &mut self,
        _seq_slot: usize,
        _verify_tokens: &[u32],
        _mode: SplitVerifyMode,
        _logits_buf: &mut Vec<f32>,
        _hidden_buf: &mut Vec<f32>,
    ) -> Result<SplitVerifyEval, ModelError> {
        Err(ModelError::UnsupportedArch(
            "split_verify_eval is not supported by this backend".into(),
        ))
    }
    fn split_verify_read_logits_row(
        &mut self,
        _row: usize,
    ) -> Result<Option<Vec<f32>>, ModelError> {
        Ok(None)
    }
    #[allow(clippy::too_many_arguments)]
    fn split_verify_commit(
        &mut self,
        _seq_slot: usize,
        _verify_tokens: &[u32],
        _accepted_drafts: usize,
        _sync_drafter: bool,
        _need_replay_logits: bool,
        _gpu_fast_path: bool,
        _hidden_buf: &[f32],
    ) -> Result<SplitVerifyCommit, ModelError> {
        Err(ModelError::UnsupportedArch(
            "split_verify_commit is not supported by this backend".into(),
        ))
    }
}

pub trait VisionBackend {
    fn plan_media(&self, input: &MediaInput) -> Result<PlannedMedia, ModelError>;
    fn encode_media(&mut self, input: &MediaInput) -> Result<Arc<EncodedMedia>, ModelError>;
    fn placeholder_token_id(&self) -> u32;
    fn media_break_token_id(&self) -> Option<u32> {
        None
    }
    fn media_end_token_id(&self) -> Option<u32> {
        None
    }
    fn hash_media_input(&self, input: &MediaInput) -> [u8; 32] {
        match input {
            MediaInput::Image { bytes, .. } => *blake3::hash(bytes).as_bytes(),
            MediaInput::VideoFrames { frames, fps } => {
                let mut h = blake3::Hasher::new();
                h.update(b"caldera.video_frames.v1");
                h.update(&fps.to_bits().to_le_bytes());
                h.update(&(frames.len() as u64).to_le_bytes());
                for frame in frames {
                    h.update(&(frame.len() as u64).to_le_bytes());
                    h.update(frame);
                }
                *h.finalize().as_bytes()
            }
        }
    }
}

pub trait PrefixParkable {
    fn park_schema_hash(&self) -> [u8; 32];
    fn park_page_tokens(&self) -> usize;
    fn export_kv_page(&mut self, seq_slot: usize, page_idx: usize) -> Result<Vec<u8>, ModelError>;
    fn export_running_state(
        &mut self,
        seq_slot: usize,
    ) -> Result<ParkedRunningStateBlob, ModelError>;
    fn restore_kv_pages_and_state(
        &mut self,
        seq_slot: usize,
        keep_pages: usize,
        pages: &[&[u8]],
        state: &ParkedRunningStateBlob,
    ) -> Result<usize, ModelError>;
    fn align_rewind_on_park(&self) -> bool {
        true
    }
    fn supports_inline_prefill_park(&self) -> bool {
        true
    }
    fn pin_prefill_checkpoint(&mut self, _seq_slot: usize) {}
    fn pinned_extra_checkpoint(&self, _seq_slot: usize) -> Option<(usize, Arc<Vec<u8>>)> {
        None
    }
    fn parkable_len_le(&self, _seq_slot: usize, max_len: usize) -> Option<usize> {
        let pt = self.park_page_tokens();
        (pt > 0 && max_len >= pt).then(|| (max_len / pt) * pt)
    }
}

pub trait VramShrinkable {
    fn shrink_vram_bytes(&mut self, target_bytes: usize) -> Result<usize, ModelError>;
    fn regrow_vram_bytes(&mut self, target_bytes: usize) -> Result<usize, ModelError>;
    fn vram_min_resident_bytes(&self) -> usize;
    fn vram_elastic_bytes(&self) -> usize;
    fn has_unmapped_elastic_vram(&self) -> bool {
        false
    }
}

pub trait WarmRamStandby {
    fn demote_to_warm_ram(&mut self) -> Result<usize, ModelError>;
    fn promote_from_warm_ram(&mut self) -> Result<usize, ModelError>;
    fn is_demoted(&self) -> bool;
    fn warm_ram_demote_extra_bytes(&self) -> usize {
        0
    }
}
