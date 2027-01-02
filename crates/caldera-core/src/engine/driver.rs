use crate::daemon::{DaemonRuntime, SchedulerClass};
use crate::engine::prefix_store::{
    V3_DISK_CKPT_GAP_TOKENS, V3PagedPrefixStore, find_best_parked_v3, park_prefix_v3,
    restore_prefix_v3,
};
use crate::engine::slots::{
    BatchCoordinator, DECODE_INTERLEAVE_BUDGET, DecodeBatchPlan, DecodePhaseGuard, DecodeStepOut,
    DraftChanceCalib, INTERACTIVE_PAIR_WINDOW, InFlightBatchGuard, IncomingShortPrefillGuard,
    MAX_SJF_PREFILL_YIELDS, PendingBatchDecode, PrefillTurnOutcome, PriorityLease,
    SHORT_PREFILL_PREEMPT_TOKENS, SeqSlotLease, SeqSlotTracker, cancel_atomic_ref,
    clamp_prefix_outside_images, extend_chunk_past_images, image_hashes_match_live_prefix,
    image_hashes_match_prefix, is_cancelled, longest_common_token_prefix,
    observe_loop_breaker_step, sample_logits_checked,
};
use crate::engine::{
    CalderaEngine, DebugTapSettings, GpuSamplerStats, LoadedModel, LoopBreakerStats, MtpBenchStats,
    RunResult, StepTokenInfo, SuffixLookupStats, TokenStepDecision, park_backend_slot_v3,
};
use crate::sampler::SamplingParams;
use crate::{CascadeUtilityGate, EngineError, PolicyConfig, RequestPriority};
use caldera_codec::{ConservativeLoopBreaker, ImageAttachment, LoopAction, Ngram4Index};
use caldera_cuda::{EagerDebugTap, GpuBuffer};
use caldera_hal::{log_info, log_warn};
use caldera_models::{
    CapturedTrace, CpuDenseGqaBackend, DeepSeekV4Model, DenseGqaModel, DenseGqaScratch,
    DraftProposal, EncodedMedia, EncodedMediaSpan, ForwardStepOutput, GpuSampleSpec,
    HybridMoeGgufModel, MediaInput, Mistral5Model, Model, ModelBackend, ModelError,
    MuseGlimmerModel, PosEncodingKind, PrefillChunkOptions, Qwen4ImageEmbedSpan, Qwen4Model,
    SpeculativeBackend, SplitVerifyEval, SplitVerifyMode, StepBatchItem, compute_argmax_and_pmax,
    find_delimited_media_spans,
};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

pub const GENERIC_PREFILL_QUANTUM_TOKENS: usize = 512;
pub const MISTRAL5_CHUNK_TOKENS: usize = 384;
pub const MISTRAL5_INTERLEAVE_CHUNK_TOKENS: usize = 8_192;
pub const MISTRAL5_PREFILL_CHUNK_TOKENS: usize = 16_384;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuTokenConstraintCheck {
    Unconstrained,
    Allowed,
    ForceToken(u32),
    NeedLogits,
    Stop,
}

pub trait LogitConstraintProvider {
    fn is_active(&mut self) -> bool;
    fn check_gpu_token(&mut self, token_id: u32) -> Result<GpuTokenConstraintCheck, EngineError>;
    fn check_forced_token(&mut self) -> Result<Option<u32>, EngineError>;
    fn sample_from_logits(
        &mut self,
        logits: &mut [f32],
        history: &[u32],
        params: &SamplingParams,
        step: u64,
    ) -> Result<(u32, f32), EngineError>;
}

pub struct ClosureMaskProvider<A, M> {
    is_mask_active: A,
    mask_logits: M,
}

impl<A, M> ClosureMaskProvider<A, M> {
    pub fn new(is_mask_active: A, mask_logits: M) -> Self {
        Self {
            is_mask_active,
            mask_logits,
        }
    }
}

impl<A, M> LogitConstraintProvider for ClosureMaskProvider<A, M>
where
    A: FnMut() -> bool,
    M: FnMut(&mut [f32]) -> Result<(), EngineError>,
{
    fn is_active(&mut self) -> bool {
        (self.is_mask_active)()
    }

    fn check_gpu_token(&mut self, _token_id: u32) -> Result<GpuTokenConstraintCheck, EngineError> {
        if (self.is_mask_active)() {
            Ok(GpuTokenConstraintCheck::NeedLogits)
        } else {
            Ok(GpuTokenConstraintCheck::Unconstrained)
        }
    }

    fn check_forced_token(&mut self) -> Result<Option<u32>, EngineError> {
        Ok(None)
    }

    fn sample_from_logits(
        &mut self,
        logits: &mut [f32],
        history: &[u32],
        params: &SamplingParams,
        step: u64,
    ) -> Result<(u32, f32), EngineError> {
        if (self.is_mask_active)() {
            (self.mask_logits)(logits)?;
        }
        sample_logits_checked(logits, history, params, step)
    }
}

pub struct BackendRuntimeView<'a, B: ModelBackend> {
    pub backend: &'a mut B,
    pub trackers: &'a mut [SeqSlotTracker],
    pub v3_store: Option<&'a V3PagedPrefixStore>,
    pub mtp_stats: &'a mut MtpBenchStats,
    pub b2_batches_executed: &'a mut u64,
    pub ema_decode1_ms: &'a mut f64,
    pub paired_ema_p: &'a mut f64,
    pub chance_calib: &'a mut DraftChanceCalib,
    pub ngram_index: &'a mut Ngram4Index,
    pub abl4_hash: [u8; 32],
    pub adapter_hash: [u8; 32],
    pub tap_enabled: bool,
    pub debug_taps: DebugTapSettings,
    pub burst_stop_tokens: Vec<u32>,
    pub loop_breaker_events: &'a mut u64,
    pub loop_breaker_stats: &'a mut LoopBreakerStats,
    pub gpu_sampler_stats: &'a mut GpuSamplerStats,
    pub suffix_stats: &'a mut SuffixLookupStats,
    pub utility_gate: &'a mut CascadeUtilityGate,
}

pub trait BackendSlotHost<B: ModelBackend> {
    fn model_id(&self) -> &str;
    fn daemon(&self) -> &Arc<DaemonRuntime>;
    fn batch_coord(&self) -> &BatchCoordinator;
    fn policy(&self) -> PolicyConfig;
    fn acquire_gate(&self, priority: RequestPriority) -> PriorityLease<'_>;
    fn prefill_active_for(&self, priority: RequestPriority) -> bool;
    fn acquire_prefill_turn(
        &self,
        priority: RequestPriority,
        remaining_tokens: usize,
        cancel: Option<&AtomicBool>,
        should_yield_bg: &dyn Fn() -> bool,
    ) -> PrefillTurnOutcome<'_>;
    fn register_incoming_short_prefill(&self, tokens: usize) -> IncomingShortPrefillGuard<'_>;
    fn has_shorter_prefill_waiter(
        &self,
        priority: RequestPriority,
        my_remaining_tokens: usize,
    ) -> bool;
    fn has_other_prefill_pending(&self) -> bool;
    fn has_any_prefill_pending(&self) -> bool;
    fn should_yield_prefill(&self, priority: RequestPriority) -> bool;
    fn wait_while_prefill_active(
        &self,
        priority: RequestPriority,
        cancel: Option<&AtomicBool>,
        should_wake: &dyn Fn() -> bool,
    );
    fn should_yield_bg(&self, priority: RequestPriority) -> bool;
    fn wait_no_interactive(&self, cancel: Option<&AtomicBool>);
    fn poll_vram_pressure(&self, protected_slots: &[bool], priority: RequestPriority);
    fn finish_vram_quota(&self, finished_slot: usize, protected_slots: &[bool]);
    fn with_runtime<R>(
        &self,
        f: impl FnOnce(BackendRuntimeView<'_, B>) -> Result<R, EngineError>,
    ) -> Result<R, EngineError>;

    fn interactive_pair_window(&self) -> Duration {
        INTERACTIVE_PAIR_WINDOW
    }

    fn prefill_quantum_tokens(&self) -> usize {
        GENERIC_PREFILL_QUANTUM_TOKENS
    }

    fn prefill_max_solo_chunk_tokens(&self) -> usize {
        2048
    }

    fn prefill_interleave_chunk_tokens(&self) -> usize {
        self.prefill_max_solo_chunk_tokens()
    }

    fn prefill_solo_chunk_tokens(&self, _has_cancel: bool) -> usize {
        self.prefill_max_solo_chunk_tokens()
    }

    fn allow_lookup_spec_without_mtp(&self) -> bool {
        false
    }

    fn park_force_disk_on_evict(&self) -> bool {
        false
    }

    fn post_decode_park_min_tokens(&self, page_tokens: usize) -> usize {
        page_tokens
    }

    fn min_utility_ratio(&self) -> f64 {
        1.0
    }

    fn effective_spec_depth(&self, policy_spec_depth: usize, max_draft_depth: usize) -> usize {
        policy_spec_depth.min(max_draft_depth)
    }

    fn prefill_trace_override(
        &self,
        _view: &mut BackendRuntimeView<'_, B>,
        _seq_slot: usize,
        _prompt_tokens: &[u32],
        _matched_len: usize,
        _media: &[EncodedMediaSpan],
        _capture_trace: bool,
    ) -> Option<Result<(ForwardStepOutput, Option<CapturedTrace>), EngineError>> {
        None
    }

    fn prefill_intermediate_fast(
        &self,
        _backend: &mut B,
        _seq_slot: usize,
        _slice: &[u32],
        _media: &[EncodedMediaSpan],
    ) -> Option<Result<(), ModelError>> {
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_paired_spec_b2(
        &self,
        _view: &mut BackendRuntimeView<'_, B>,
        _slot_a: usize,
        _tok_a: u32,
        _k_a: usize,
        _banned_a: &[u32],
        _slot_b: usize,
        _tok_b: u32,
        _k_b: usize,
        _banned_b: &[u32],
    ) -> Option<Result<(DecodeStepOut, DecodeStepOut), EngineError>> {
        None
    }

    fn retain_on_complete(
        &self,
        _view: &mut BackendRuntimeView<'_, B>,
        _seq_slot: usize,
        _prompt_len: usize,
        _hashes_unchanged: bool,
        _capture_trace: bool,
        _decode_ok: bool,
    ) {
    }
}

struct LazyMediaBuffer {
    placeholder_id: Option<u32>,
    pending: Vec<(usize, usize, usize, Option<MediaInput>)>,
    encoded: Vec<EncodedMediaSpan>,
}

impl LazyMediaBuffer {
    fn empty() -> Self {
        Self {
            placeholder_id: None,
            pending: Vec::new(),
            encoded: Vec::new(),
        }
    }

    fn has_pending_after(&self, start_pos: usize) -> bool {
        self.pending
            .iter()
            .any(|(_, end, _, opt)| opt.is_some() && *end > start_pos)
    }
}

struct DeferredPrefillRefillGuard<'a, B: ModelBackend, H: BackendSlotHost<B>> {
    host: &'a H,
    armed: bool,
    _marker: std::marker::PhantomData<fn() -> B>,
}

impl<'a, B: ModelBackend, H: BackendSlotHost<B>> DeferredPrefillRefillGuard<'a, B, H> {
    fn new(host: &'a H) -> Self {
        Self {
            host,
            armed: false,
            _marker: std::marker::PhantomData,
        }
    }

    fn flush(&mut self) {
        if !self.armed {
            return;
        }
        self.armed = false;
        if self.host.has_any_prefill_pending() {
            return;
        }
        self.host.daemon().sleep_gate.wait_while_sleeping();
        let refill_cls = SchedulerClass::Interactive {
            model_id: self.host.model_id().to_string(),
        };
        let _quantum = match self
            .host
            .daemon()
            .gpu_scheduler
            .acquire_quantum(refill_cls, None)
        {
            Ok(q) => q,
            Err(e) => {
                log_warn(
                    "prefill",
                    &format!("deferred refill flush could not acquire quantum: {e}"),
                );
                return;
            }
        };
        let _gate = self.host.acquire_gate(RequestPriority::Interactive);
        if let Err(e) = self.host.with_runtime(|view| {
            view.backend.bind_current_thread()?;
            view.backend.finish_deferred_prefill_refill()?;
            Ok(())
        }) {
            log_warn("prefill", &format!("deferred refill flush failed: {e}"));
        }
    }
}

impl<B: ModelBackend, H: BackendSlotHost<B>> Drop for DeferredPrefillRefillGuard<'_, B, H> {
    fn drop(&mut self) {
        self.flush();
    }
}

fn scheduler_class_for(model_id: &str, priority: RequestPriority) -> SchedulerClass {
    match priority {
        RequestPriority::Interactive => SchedulerClass::Interactive {
            model_id: model_id.to_string(),
        },
        RequestPriority::Background => SchedulerClass::Background {
            model_id: model_id.to_string(),
        },
    }
}

fn build_tap_from_settings(settings: &DebugTapSettings, force_all_layers: bool) -> EagerDebugTap {
    if force_all_layers {
        EagerDebugTap::enabled(None)
    } else if settings.enabled {
        let filter = if settings.layers.is_empty() {
            None
        } else {
            Some(settings.layers.clone())
        };
        EagerDebugTap::enabled(filter)
    } else {
        EagerDebugTap::disabled()
    }
}

fn slice_media_for_chunk(
    all_media: &[EncodedMediaSpan],
    full_tokens: &[u32],
    placeholder_id: Option<u32>,
    chunk_start: usize,
    chunk_end: usize,
) -> Vec<EncodedMediaSpan> {
    let mut out = Vec::new();
    for m in all_media {
        if m.token_end <= chunk_start || m.token_start >= chunk_end {
            continue;
        }
        if m.token_start >= chunk_start && m.token_end <= chunk_end {
            out.push(EncodedMediaSpan {
                token_start: m.token_start - chunk_start,
                token_end: m.token_end - chunk_start,
                media: Arc::clone(&m.media),
            });
            continue;
        }
        let ov_start = m.token_start.max(chunk_start);
        let ov_end = m.token_end.min(chunk_end);
        let (skip_rows, take_rows) = if let Some(pid) = placeholder_id {
            let skip = full_tokens[m.token_start..ov_start]
                .iter()
                .filter(|&&t| t == pid)
                .count();
            let take = full_tokens[ov_start..ov_end]
                .iter()
                .filter(|&&t| t == pid)
                .count();
            (skip, take)
        } else {
            (ov_start - m.token_start, ov_end - ov_start)
        };
        if take_rows == 0 {
            continue;
        }
        let h = m.media.hidden_size;
        let start_el = skip_rows.saturating_mul(h);
        let end_el = skip_rows.saturating_add(take_rows).saturating_mul(h);
        if end_el > m.media.embeddings_f32.len() {
            continue;
        }
        let mrope_positions = m.media.mrope_positions.as_ref().and_then(|pos| {
            let end_row = skip_rows.saturating_add(take_rows);
            (end_row <= pos.len()).then(|| pos[skip_rows..end_row].to_vec())
        });
        out.push(EncodedMediaSpan {
            token_start: ov_start - chunk_start,
            token_end: ov_end - chunk_start,
            media: Arc::new(EncodedMedia {
                embeddings_f32: m.media.embeddings_f32[start_el..end_el].to_vec(),
                token_count: take_rows,
                hidden_size: h,
                mrope_positions,
                content_hash: m.media.content_hash,
            }),
        });
    }
    out
}

fn ensure_media_encoded_from<B: ModelBackend, H: BackendSlotHost<B>>(
    host: &H,
    sched_cls: &SchedulerClass,
    priority: RequestPriority,
    cancel: Option<&Arc<AtomicBool>>,
    start_pos: usize,
    media_buf: &mut LazyMediaBuffer,
) -> Result<(), EngineError> {
    if !media_buf.has_pending_after(start_pos) {
        return Ok(());
    }
    host.daemon().sleep_gate.wait_while_sleeping();
    let _quantum = host
        .daemon()
        .gpu_scheduler
        .acquire_quantum(sched_cls.clone(), cancel_atomic_ref(cancel))?;
    let _gate = host.acquire_gate(priority);
    host.with_runtime(|view| {
        view.backend.bind_current_thread()?;
        let vis = view.backend.as_vision().ok_or_else(|| {
            EngineError::Invalid("active model does not have a vision encoder".to_string())
        })?;
        for (start, end, expected_count, opt_input) in &mut media_buf.pending {
            if *end > start_pos
                && let Some(input) = opt_input.take()
            {
                let encoded = vis.encode_media(&input)?;
                if encoded.token_count != *expected_count {
                    return Err(EngineError::Invalid(format!(
                        "media placeholder span [{}..{}) of {} placeholder tokens does not match {} encoded media tokens",
                        start, end, expected_count, encoded.token_count
                    )));
                }
                media_buf.encoded.push(EncodedMediaSpan {
                    token_start: *start,
                    token_end: *end,
                    media: encoded,
                });
            }
        }
        media_buf.encoded.sort_unstable_by_key(|s| s.token_start);
        Ok(())
    })
}

fn slot_rewind_candidates<B: ModelBackend>(
    backend: &B,
    tracker: &SeqSlotTracker,
    slot: usize,
    clamped_max: usize,
    page_tokens: usize,
    req_imgs: &[(usize, usize, [u8; 32])],
    allow_exact_live: bool,
) -> Vec<usize> {
    if clamped_max == 0 {
        return Vec::new();
    }
    let allow_partial_media = backend.topology().pos_encoding == PosEncodingKind::Linear1D;
    if let Some(raw_cands) = backend.rewind_candidates_le(slot, clamped_max) {
        let live_len = backend.seq_len(slot);
        let mut out = Vec::with_capacity(raw_cands.len() + 1);
        let mut push_valid = |p: usize| {
            let media_ok = if allow_partial_media {
                image_hashes_match_live_prefix(&tracker.image_hashes, req_imgs, p)
            } else {
                !req_imgs.iter().any(|&(s, e, _)| s < p && p < e)
                    && image_hashes_match_prefix(&tracker.image_hashes, req_imgs, p)
            };
            if p > 0 && p <= clamped_max && !out.contains(&p) && media_ok {
                out.push(p);
            }
        };
        if allow_exact_live && clamped_max == live_len && live_len > 0 {
            push_valid(clamped_max);
        }
        for p in raw_cands {
            push_valid(p);
        }
        out.sort_unstable_by(|a, b| b.cmp(a));
        out
    } else if allow_partial_media {
        let mut out = Vec::new();
        let mut push_valid = |p: usize| {
            if p > 0
                && p <= clamped_max
                && !out.contains(&p)
                && image_hashes_match_live_prefix(&tracker.image_hashes, req_imgs, p)
            {
                out.push(p);
            }
        };
        push_valid(clamped_max);
        for &cp in tracker.ckpt_positions.iter().rev() {
            push_valid(cp);
        }
        if page_tokens > 0 && clamped_max >= page_tokens {
            let max_pages = clamped_max / page_tokens;
            for k in (1..=max_pages).rev() {
                push_valid(k * page_tokens);
            }
        }
        out.sort_unstable_by(|a, b| b.cmp(a));
        out
    } else {
        tracker.candidate_rewind_positions(clamped_max, page_tokens, req_imgs)
    }
}

fn initial_ver_ms_curve(max_draft_depth: usize) -> Vec<f64> {
    let max_t = max_draft_depth.saturating_add(1).max(2);
    vec![0.0; max_t + 1]
}

fn update_ver_ms_curve(ver_ms: &mut [f64], t_used: usize, obs_ms: f64) {
    if ver_ms.len() <= 1 || obs_ms <= 0.0 {
        return;
    }
    let idx = t_used.clamp(1, ver_ms.len() - 1);
    if ver_ms[idx] <= 0.0 {
        ver_ms[idx] = obs_ms;
    } else {
        ver_ms[idx] = 0.80 * ver_ms[idx] + 0.20 * obs_ms;
    }
}

#[inline]
fn valid_forced_token(
    ft: u32,
    vocab_size: usize,
    active_banned: &[u32],
    persistent_banned: &[u32],
) -> bool {
    (ft as usize) < vocab_size && !active_banned.contains(&ft) && !persistent_banned.contains(&ft)
}

fn cancelled_run_result(prompt_tokens: usize, cached_tokens: usize, ttft_ns: u64) -> RunResult {
    RunResult {
        prompt_tokens,
        cached_tokens,
        generated_tokens: Vec::new(),
        trace: None,
        ttft_ns,
        decode_ns: 0,
        hit_max_tokens: false,
        expert_hit_pct: 100.0,
        mtp_accepted: 0,
        mtp_drafts: 0,
        batch_size: 1,
    }
}

fn maybe_gpu_sample_spec(
    want_greedy: bool,
    mask_active: bool,
    sampling: &SamplingParams,
    capture_trace: bool,
    tap_enabled: bool,
    base_step: u64,
) -> Option<GpuSampleSpec> {
    if !want_greedy
        && !mask_active
        && sampling.temperature > 0.0
        && sampling.top_k <= 1024
        && !sampling.has_penalties()
        && sampling.banned_tokens.is_empty()
        && !capture_trace
        && !tap_enabled
    {
        Some(GpuSampleSpec {
            temperature: sampling.temperature,
            top_p: sampling.top_p,
            top_k: sampling.top_k as u32,
            min_p: sampling.min_p,
            seed: sampling.seed,
            base_step,
        })
    } else {
        None
    }
}

fn park_slot_once_on_evict<B: ModelBackend>(
    backend: &mut B,
    trackers: &mut [SeqSlotTracker],
    v3_store: Option<&V3PagedPrefixStore>,
    seq_slot: usize,
    force_disk: bool,
    evicted_parked: &mut bool,
) {
    if !*evicted_parked && backend.seq_len(seq_slot) > 0 {
        *evicted_parked = true;
        if let Some(store) = v3_store
            && let Err(e) = park_backend_slot_v3(
                backend,
                &mut trackers[seq_slot],
                store,
                seq_slot,
                force_disk,
            )
        {
            log_warn("park", &format!("slot={seq_slot} park failed: {e}"));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn generic_preempt_bg_slot<'a, B: ModelBackend, H: BackendSlotHost<B>>(
    host: &'a H,
    priority: RequestPriority,
    capture_trace: bool,
    allow_bg_batch_2: bool,
    populate_drafter: bool,
    slot_lease: &mut Option<SeqSlotLease<'a>>,
    decode_phase: Option<&mut DecodePhaseGuard<'a>>,
    synced_tokens: &[u32],
    media_buf: &mut LazyMediaBuffer,
    req_image_hashes: &[(usize, usize, [u8; 32])],
    cancel: Option<&Arc<AtomicBool>>,
) -> Result<(), EngineError> {
    if priority != RequestPriority::Background || capture_trace {
        return Ok(());
    }
    let old_slot = slot_lease
        .as_ref()
        .ok_or_else(|| EngineError::Invalid("missing sequence slot lease".to_string()))?
        .slot;
    if !host.should_yield_bg(priority) && !host.batch_coord().should_yield_for_interactive(old_slot)
    {
        return Ok(());
    }
    {
        let _quantum = host.daemon().gpu_scheduler.acquire_quantum(
            SchedulerClass::Interactive {
                model_id: host.model_id().to_string(),
            },
            cancel_atomic_ref(cancel),
        )?;
        let _gate = host.acquire_gate(RequestPriority::Interactive);
        host.with_runtime(|view| {
            view.backend.bind_current_thread()?;
            if view.backend.slot_has_state(old_slot) {
                if view.backend.seq_len(old_slot) > 0
                    && let Some(store) = view.v3_store
                    && let Err(e) = park_backend_slot_v3(
                        view.backend,
                        &mut view.trackers[old_slot],
                        store,
                        old_slot,
                        true,
                    )
                {
                    log_warn("park", &format!("preempt slot={old_slot} park failed: {e}"));
                }
                view.backend.reset_seq(old_slot)?;
                view.trackers[old_slot] = SeqSlotTracker::default();
            }
            Ok(())
        })?;
    }

    if let Some(dp) = decode_phase {
        dp.disarm();
    }
    *slot_lease = None;
    host.wait_no_interactive(cancel_atomic_ref(cancel));
    host.batch_coord()
        .wait_while_interactive(cancel_atomic_ref(cancel));

    let Some(new_lease) = host.batch_coord().acquire_slot_cancellable(
        priority,
        allow_bg_batch_2,
        cancel_atomic_ref(cancel),
    ) else {
        return Err(EngineError::Invalid(
            "request cancelled waiting for slot".to_string(),
        ));
    };
    let new_slot = new_lease.slot;
    *slot_lease = Some(new_lease);

    let need_resync = host.with_runtime(|view| {
        let tr = &view.trackers[new_slot];
        let imgs_ok = if view.backend.topology().pos_encoding == PosEncodingKind::Linear1D {
            image_hashes_match_live_prefix(&tr.image_hashes, req_image_hashes, synced_tokens.len())
        } else {
            image_hashes_match_prefix(&tr.image_hashes, req_image_hashes, synced_tokens.len())
        };
        Ok(tr.abl4_hash != view.abl4_hash
            || tr.adapter_hash != view.adapter_hash
            || tr.tokens != synced_tokens
            || !imgs_ok)
    })?;

    if need_resync {
        let sched_cls = scheduler_class_for(host.model_id(), priority);
        let mut pos = {
            let _quantum = host
                .daemon()
                .gpu_scheduler
                .acquire_quantum(sched_cls.clone(), cancel_atomic_ref(cancel))?;
            let _gate = host.acquire_gate(priority);
            host.with_runtime(|view| {
                view.backend.bind_current_thread()?;
                let abl4_h = view.abl4_hash;
                let adapter_h = view.adapter_hash;
                let mut restored = 0usize;
                if !synced_tokens.is_empty()
                    && let Some(store) = view.v3_store
                {
                    let mut probe = synced_tokens.to_vec();
                    probe.push(0);
                    if let Some(hit) =
                        find_best_parked_v3(store, &probe, req_image_hashes, &adapter_h, &abl4_h, 0)
                        && hit.token_count <= synced_tokens.len()
                        && let Some(parkable) = view.backend.as_prefix_parkable()
                        && let Some(tc) = restore_prefix_v3(
                            parkable,
                            store,
                            new_slot,
                            &view.trackers[new_slot],
                            &hit,
                        )
                    {
                        view.trackers[new_slot].tokens = synced_tokens[..tc].to_vec();
                        view.trackers[new_slot].abl4_hash = abl4_h;
                        view.trackers[new_slot].adapter_hash = adapter_h;
                        view.trackers[new_slot].image_hashes = req_image_hashes
                            .iter()
                            .copied()
                            .filter(|&(s, _, _)| s < tc)
                            .collect();
                        view.trackers[new_slot].ckpt_positions.clear();
                        view.trackers[new_slot].record_ckpt_pos(tc);
                        restored = tc;
                    }
                }
                if restored == 0 {
                    view.backend.reset_seq(new_slot)?;
                    view.trackers[new_slot].reset_with_hashes(abl4_h, adapter_h);
                }
                Ok(restored)
            })?
        };

        if pos < synced_tokens.len() {
            ensure_media_encoded_from(host, &sched_cls, priority, cancel, pos, media_buf)?;
        }

        while pos < synced_tokens.len() {
            let raw_end = (pos + host.prefill_quantum_tokens()).min(synced_tokens.len());
            let end = extend_chunk_past_images(raw_end, req_image_hashes).min(synced_tokens.len());
            let slice = &synced_tokens[pos..end];
            let chunk_media = slice_media_for_chunk(
                &media_buf.encoded,
                synced_tokens,
                media_buf.placeholder_id,
                pos,
                end,
            );
            let _quantum = host
                .daemon()
                .gpu_scheduler
                .acquire_quantum(sched_cls.clone(), cancel_atomic_ref(cancel))?;
            let _gate = host.acquire_gate(priority);
            host.with_runtime(|view| {
                view.backend.bind_current_thread()?;
                let opts = PrefillChunkOptions {
                    want_logits: false,
                    want_greedy: false,
                    populate_drafter,
                };
                view.backend.set_cancel_flag(cancel.cloned());
                let pf_res =
                    view.backend
                        .prefill_chunk_with_opts(new_slot, slice, &chunk_media, opts, &[]);
                view.backend.set_cancel_flag(None);
                if let Err(e) = pf_res {
                    let _ = view.backend.reset_seq(new_slot);
                    view.trackers[new_slot] = SeqSlotTracker::default();
                    return Err(e.into());
                }
                view.trackers[new_slot].tokens.extend_from_slice(slice);
                view.trackers[new_slot].abl4_hash = view.abl4_hash;
                view.trackers[new_slot].adapter_hash = view.adapter_hash;
                view.trackers[new_slot].image_hashes = req_image_hashes
                    .iter()
                    .copied()
                    .filter(|&(s, _, _)| s < end)
                    .collect();
                view.trackers[new_slot].record_ckpt_pos(end);
                Ok(())
            })?;
            pos = end;
        }
    }
    Ok(())
}

fn generic_exec_decode_batch<B: ModelBackend, H: BackendSlotHost<B>>(
    host: &H,
    items: &[PendingBatchDecode],
    guard: InFlightBatchGuard<'_>,
) -> Result<(DecodeStepOut, usize, f64), EngineError> {
    let batch_len = items.len();
    let t0 = Instant::now();
    let res: Result<Vec<DecodeStepOut>, EngineError> = host.with_runtime(|mut view| {
        view.backend.bind_current_thread()?;
        let all_greedy = !view.tap_enabled && items.iter().all(|it| it.want_greedy);
        if batch_len == 2
            && all_greedy
            && items[0].paired_spec_k > 0
            && items[1].paired_spec_k > 0
            && let Some(spec_res) = host.exec_paired_spec_b2(
                &mut view,
                items[0].seq_slot,
                items[0].token,
                items[0].paired_spec_k,
                &items[0].persistent_banned,
                items[1].seq_slot,
                items[1].token,
                items[1].paired_spec_k,
                &items[1].persistent_banned,
            )
        {
            let (oa, ob) = spec_res?;
            return Ok(vec![oa, ob]);
        }

        if batch_len == 1
            && !all_greedy
            && !view.tap_enabled
            && let Some(spec) = items[0].sample_spec
            && view.backend.supports_gpu_sampling()
        {
            let item = &items[0];
            view.gpu_sampler_stats.gpu_sampler_attempts = view
                .gpu_sampler_stats
                .gpu_sampler_attempts
                .saturating_add(1);
            let step = view.backend.decode_one_sampled(
                item.seq_slot,
                item.token,
                spec,
                &item.persistent_banned,
            )?;
            if step.logits_f32.is_some() {
                if step.argmax_token == u32::MAX {
                    view.gpu_sampler_stats.gpu_sampler_fallbacks_sentinel = view
                        .gpu_sampler_stats
                        .gpu_sampler_fallbacks_sentinel
                        .saturating_add(1);
                } else if item.persistent_banned.contains(&step.argmax_token) {
                    view.gpu_sampler_stats.gpu_sampler_fallbacks_banned = view
                        .gpu_sampler_stats
                        .gpu_sampler_fallbacks_banned
                        .saturating_add(1);
                }
            }
            let tr = &mut view.trackers[item.seq_slot];
            tr.tokens.push(item.token);
            tr.abl4_hash = view.abl4_hash;
            tr.adapter_hash = view.adapter_hash;
            view.ngram_index.push(item.token);
            let out = if let Some(logits) = step.logits_f32 {
                DecodeStepOut::Full(logits)
            } else {
                DecodeStepOut::Greedy(step.argmax_token, step.p_max)
            };
            return Ok(vec![out]);
        }

        let step_items: Vec<StepBatchItem<'_>> = items
            .iter()
            .map(|it| StepBatchItem {
                seq_slot: it.seq_slot,
                token: it.token,
                banned_tokens: &it.persistent_banned,
            })
            .collect();
        let outs = view.backend.decode_batch(&step_items, !all_greedy)?;
        if outs.len() != batch_len {
            return Err(EngineError::Invalid(format!(
                "decode_batch returned {} outputs for {} items",
                outs.len(),
                batch_len
            )));
        }
        let mut decoded = Vec::with_capacity(batch_len);
        for (item, step) in items.iter().zip(outs) {
            let tr = &mut view.trackers[item.seq_slot];
            tr.tokens.push(item.token);
            tr.abl4_hash = view.abl4_hash;
            tr.adapter_hash = view.adapter_hash;
            view.ngram_index.push(item.token);
            decoded.push(if all_greedy {
                DecodeStepOut::Greedy(step.argmax_token, step.p_max)
            } else {
                DecodeStepOut::Full(step.logits_f32.unwrap_or_default())
            });
        }
        if batch_len >= 2 {
            *view.b2_batches_executed += 1;
        }
        Ok(decoded)
    });

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    if batch_len == 1 && res.is_ok() {
        let _ = host.with_runtime(|view| {
            if *view.ema_decode1_ms <= 0.0 {
                *view.ema_decode1_ms = elapsed_ms;
            } else {
                *view.ema_decode1_ms = 0.85 * (*view.ema_decode1_ms) + 0.15 * elapsed_ms;
            }
            Ok(())
        });
    }
    match res {
        Ok(mut outputs) => {
            let my_out = outputs.remove(0);
            guard.finish_ok(
                items[1..].iter().map(|p| p.seq_slot).zip(outputs),
                batch_len,
            );
            Ok((my_out, batch_len, elapsed_ms))
        }
        Err(e) => {
            guard.finish_err(e.to_string());
            Err(e)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn coordinate_decode_batch<FExec, FEma>(
    batch_coord: &BatchCoordinator,
    daemon: &DaemonRuntime,
    model_id: &str,
    item: PendingBatchDecode,
    allow_bg_batch_2: bool,
    tap_enabled: bool,
    interactive_pair_window: Duration,
    cancel: Option<&Arc<AtomicBool>>,
    wait_no_interactive: impl FnOnce(Option<&AtomicBool>),
    should_yield_bg: impl Fn(RequestPriority) -> bool,
    exec_batch: FExec,
    read_ema_ms: FEma,
) -> Result<(DecodeStepOut, usize, f64), EngineError>
where
    FExec: FnOnce(
        SchedulerClass,
        RequestPriority,
        Vec<PendingBatchDecode>,
        InFlightBatchGuard<'_>,
    ) -> Result<(DecodeStepOut, usize, f64), EngineError>,
    FEma: FnOnce() -> f64,
{
    let priority = item.priority;
    let max_slots = batch_coord.max_slots();
    let can_coalesce = !tap_enabled
        && max_slots > 1
        && (allow_bg_batch_2 || (priority == RequestPriority::Interactive && max_slots > 2));
    if can_coalesce && priority == RequestPriority::Background {
        wait_no_interactive(cancel_atomic_ref(cancel));
    }
    let max_batch = if can_coalesce { max_slots } else { 1 };
    let plan = batch_coord.try_coalesce_decode_batch(
        item,
        max_batch,
        interactive_pair_window,
        || should_yield_bg(priority) || daemon.gpu_scheduler.should_yield_background(),
        cancel_atomic_ref(cancel),
    );
    match plan {
        DecodeBatchPlan::Completed(res) => {
            let (out, bs) = res.map_err(EngineError::Invalid)?;
            Ok((out, bs, read_ema_ms()))
        }
        DecodeBatchPlan::Execute {
            items,
            batch_priority,
            guard,
        } => {
            let sched_cls = scheduler_class_for(model_id, batch_priority);
            exec_batch(sched_cls, batch_priority, items, guard)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn generic_decode_step_coordinated<B: ModelBackend, H: BackendSlotHost<B>>(
    host: &H,
    seq_slot: usize,
    token: u32,
    priority: RequestPriority,
    allow_bg_batch_2: bool,
    tap_enabled: bool,
    want_greedy: bool,
    sample_spec: Option<GpuSampleSpec>,
    paired_spec_k: usize,
    persistent_banned: &[u32],
    cancel: Option<&Arc<AtomicBool>>,
) -> Result<(DecodeStepOut, usize, f64), EngineError> {
    coordinate_decode_batch(
        host.batch_coord(),
        host.daemon(),
        host.model_id(),
        PendingBatchDecode {
            seq_slot,
            token,
            priority,
            want_greedy,
            sample_spec,
            paired_spec_k,
            persistent_banned: persistent_banned.to_vec(),
        },
        allow_bg_batch_2,
        tap_enabled,
        host.interactive_pair_window(),
        cancel,
        |c| host.wait_no_interactive(c),
        |p| host.should_yield_bg(p),
        |cls, batch_prio, items, guard| {
            let _verify_guard = (items.len() == 2
                && !tap_enabled
                && items[0].want_greedy
                && items[1].want_greedy
                && items[0].paired_spec_k > 0
                && items[1].paired_spec_k > 0)
                .then(|| host.batch_coord().acquire_verify(items[0].seq_slot));
            let _q = match host
                .daemon()
                .gpu_scheduler
                .acquire_quantum(cls, cancel_atomic_ref(cancel))
            {
                Ok(q) => q,
                Err(e) => {
                    if items.len() > 1 {
                        guard.requeue_peers(items.into_iter().skip(1));
                    }
                    return Err(e);
                }
            };
            let _g = host.acquire_gate(batch_prio);
            generic_exec_decode_batch(host, &items, guard)
        },
        || {
            host.with_runtime(|view| {
                Ok(if *view.ema_decode1_ms > 0.0 {
                    *view.ema_decode1_ms
                } else {
                    8.0
                })
            })
            .unwrap_or(8.0)
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn generic_resync_after_rollback<B: ModelBackend, H: BackendSlotHost<B>>(
    host: &H,
    seq_slot: usize,
    priority: RequestPriority,
    populate_drafter: bool,
    keep_target: usize,
    context_tokens: &[u32],
    media_buf: &mut LazyMediaBuffer,
    req_image_hashes: &[(usize, usize, [u8; 32])],
    cancel: Option<&Arc<AtomicBool>>,
) -> Result<Vec<f32>, EngineError> {
    let sched_cls = scheduler_class_for(host.model_id(), priority);
    let mut cursor = {
        let _quantum = host
            .daemon()
            .gpu_scheduler
            .acquire_quantum(sched_cls.clone(), cancel_atomic_ref(cancel))?;
        let _gate = host.acquire_gate(priority);
        host.with_runtime(|view| {
            view.backend.bind_current_thread()?;
            let page_toks = view.v3_store.map_or(0, V3PagedPrefixStore::page_tokens);
            let raw_max = keep_target.min(view.backend.seq_len(seq_slot));
            let max_cand = if view.backend.topology().pos_encoding == PosEncodingKind::Linear1D {
                raw_max
            } else {
                clamp_prefix_outside_images(raw_max, req_image_hashes)
            };
            let candidates = slot_rewind_candidates(
                view.backend,
                &view.trackers[seq_slot],
                seq_slot,
                max_cand,
                page_toks,
                req_image_hashes,
                true,
            );
            for cand in candidates {
                if cand < context_tokens.len()
                    && view.backend.rewind_seq(seq_slot, cand).unwrap_or(false)
                {
                    view.trackers[seq_slot].truncate(cand);
                    return Ok(cand);
                }
            }
            view.backend.reset_seq(seq_slot)?;
            view.trackers[seq_slot].reset_with_hashes(view.abl4_hash, view.adapter_hash);
            Ok(0usize)
        })?
    };

    if cursor < context_tokens.len() {
        ensure_media_encoded_from(host, &sched_cls, priority, cancel, cursor, media_buf)?;
    }

    let mut out_logits = Vec::new();
    while cursor < context_tokens.len() {
        let raw_end = (cursor + host.prefill_quantum_tokens()).min(context_tokens.len());
        let end = extend_chunk_past_images(raw_end, req_image_hashes).min(context_tokens.len());
        let slice = &context_tokens[cursor..end];
        let chunk_media = slice_media_for_chunk(
            &media_buf.encoded,
            context_tokens,
            media_buf.placeholder_id,
            cursor,
            end,
        );
        let is_last = end == context_tokens.len();
        let _quantum = host
            .daemon()
            .gpu_scheduler
            .acquire_quantum(sched_cls.clone(), cancel_atomic_ref(cancel))?;
        let _gate = host.acquire_gate(priority);
        host.with_runtime(|view| {
            view.backend.bind_current_thread()?;
            let opts = PrefillChunkOptions {
                want_logits: is_last,
                want_greedy: false,
                populate_drafter,
            };
            view.backend.set_cancel_flag(cancel.cloned());
            let step_res =
                view.backend
                    .prefill_chunk_with_opts(seq_slot, slice, &chunk_media, opts, &[]);
            view.backend.set_cancel_flag(None);
            let step = match step_res {
                Ok(s) => s,
                Err(e) => {
                    let _ = view.backend.reset_seq(seq_slot);
                    view.trackers[seq_slot] = SeqSlotTracker::default();
                    return Err(e.into());
                }
            };
            view.trackers[seq_slot].tokens.extend_from_slice(slice);
            view.trackers[seq_slot].abl4_hash = view.abl4_hash;
            view.trackers[seq_slot].adapter_hash = view.adapter_hash;
            view.trackers[seq_slot].image_hashes = req_image_hashes
                .iter()
                .copied()
                .filter(|&(s, _, _)| s < end)
                .collect();
            view.trackers[seq_slot].record_ckpt_pos(end);
            for &tok in slice {
                view.ngram_index.push(tok);
            }
            if is_last {
                out_logits = step.logits_f32.unwrap_or_default();
            }
            Ok(())
        })?;
        cursor = end;
    }
    Ok(out_logits)
}

#[allow(clippy::too_many_arguments)]
pub fn run_generation_generic<B, H, A, M, F>(
    host: &H,
    prompt_tokens: &[u32],
    images: &[ImageAttachment],
    max_new_tokens: usize,
    sampling: SamplingParams,
    priority: RequestPriority,
    capture_trace: bool,
    persistent_banned_tokens: &[u32],
    allow_paired_spec: bool,
    cancel: Option<&Arc<AtomicBool>>,
    on_prefill_progress: Option<&mut dyn FnMut(u32, u32, f64)>,
    is_mask_active: A,
    mask_logits: M,
    on_token: F,
) -> Result<RunResult, EngineError>
where
    B: ModelBackend,
    H: BackendSlotHost<B>,
    A: FnMut() -> bool,
    M: FnMut(&mut [f32]) -> Result<(), EngineError>,
    F: FnMut(StepTokenInfo) -> Result<TokenStepDecision, EngineError>,
{
    let mut provider = ClosureMaskProvider::new(is_mask_active, mask_logits);
    run_generation_generic_constrained(
        host,
        prompt_tokens,
        images,
        max_new_tokens,
        sampling,
        priority,
        capture_trace,
        persistent_banned_tokens,
        allow_paired_spec,
        cancel,
        on_prefill_progress,
        None,
        &mut provider,
        on_token,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_generation_generic_constrained<B, H, P, F>(
    host: &H,
    prompt_tokens: &[u32],
    images: &[ImageAttachment],
    max_new_tokens: usize,
    sampling: SamplingParams,
    priority: RequestPriority,
    capture_trace: bool,
    persistent_banned_tokens: &[u32],
    allow_paired_spec: bool,
    cancel: Option<&Arc<AtomicBool>>,
    mut on_prefill_progress: Option<&mut dyn FnMut(u32, u32, f64)>,
    on_prefill_done: Option<&mut dyn FnMut(u32)>,
    constraint: &mut P,
    mut on_token: F,
) -> Result<RunResult, EngineError>
where
    B: ModelBackend,
    H: BackendSlotHost<B>,
    P: LogitConstraintProvider + ?Sized,
    F: FnMut(StepTokenInfo) -> Result<TokenStepDecision, EngineError>,
{
    let policy = host.policy();
    let sched_cls = scheduler_class_for(host.model_id(), priority);

    if policy.ctx_size > 0 && prompt_tokens.len() > policy.ctx_size {
        return Err(EngineError::Invalid(format!(
            "prompt length {} exceeds configured ctx_size {}",
            prompt_tokens.len(),
            policy.ctx_size
        )));
    }
    let Some(initial_lease) = host.batch_coord().acquire_slot_cancellable(
        priority,
        policy.allow_bg_batch_2,
        cancel_atomic_ref(cancel),
    ) else {
        return Ok(cancelled_run_result(prompt_tokens.len(), 0, 0));
    };
    let mut slot_lease = Some(initial_lease);
    let mut seq_slot = slot_lease.as_ref().unwrap().slot;
    let mut incoming_short_guard = if priority == RequestPriority::Interactive
        && prompt_tokens.len() <= SHORT_PREFILL_PREEMPT_TOKENS
    {
        Some(host.register_incoming_short_prefill(prompt_tokens.len()))
    } else {
        None
    };
    let (
        spec_depth,
        use_mtp,
        allow_bg_batch_2,
        start_mtp_acc,
        start_mtp_drafts,
        start_b2,
        start_exp_hits,
        start_exp_misses,
        start_dec_exp,
        prefill_abl4_hash,
        prefill_adapter_hash,
        max_draft_depth,
        page_tokens,
        vocab_size,
        supports_inline_park,
        supports_split_verify,
        chance_calib_init,
        mut media_buf,
        req_image_hashes,
    ) = host.with_runtime(|view| {
        let mut lazy_media = LazyMediaBuffer::empty();
        let mut out_hashes = Vec::new();
        if !images.is_empty() {
            let vis = view.backend.as_vision().ok_or_else(|| {
                EngineError::Invalid("active model does not have a vision encoder".to_string())
            })?;
            let placeholder_id = vis.placeholder_token_id();
            lazy_media.placeholder_id = Some(placeholder_id);
            let break_id = vis.media_break_token_id();
            let end_id = vis.media_end_token_id();
            let spans = find_delimited_media_spans(prompt_tokens, placeholder_id, break_id, end_id);
            if spans.len() != images.len() {
                return Err(EngineError::Invalid(format!(
                    "prompt has {} media placeholder spans but {} images",
                    spans.len(),
                    images.len()
                )));
            }
            lazy_media.pending.reserve(images.len());
            out_hashes.reserve(images.len());
            for (img, (start, end)) in images.iter().zip(spans) {
                let placeholder_count = prompt_tokens[start..end]
                    .iter()
                    .filter(|&&t| t == placeholder_id)
                    .count();
                let input = MediaInput::Image {
                    bytes: img.bytes.clone(),
                    media_type: img.media_type.clone(),
                };
                let hash = vis.hash_media_input(&input);
                out_hashes.push((start, end, hash));
                lazy_media
                    .pending
                    .push((start, end, placeholder_count, Some(input)));
            }
        }
        let (max_df, split_ver) = view.backend.as_speculative().map_or((0, false), |s| {
            (s.max_draft_depth(), s.supports_split_verify())
        });
        let eff_spec = if (policy.use_mtp || host.allow_lookup_spec_without_mtp())
            && policy.spec_depth > 0
            && max_df > 0
        {
            host.effective_spec_depth(policy.spec_depth, max_df)
        } else {
            0
        };
        let (eh, em) = view.backend.expert_cache_stats();
        let dec_exp = view.backend.expert_cache_decode_stats();
        let pt = view
            .v3_store
            .map(V3PagedPrefixStore::page_tokens)
            .or_else(|| {
                view.backend
                    .topology()
                    .kv_slots
                    .first()
                    .map(|s| s.page_tokens)
            })
            .unwrap_or(0);
        let vs = view.backend.topology().vocab_size;
        let inline_park = view
            .backend
            .as_prefix_parkable()
            .is_some_and(|p| p.supports_inline_prefill_park());
        Ok((
            eff_spec,
            policy.use_mtp,
            policy.allow_bg_batch_2,
            view.mtp_stats.total_accepted,
            view.mtp_stats.total_drafts,
            *view.b2_batches_executed,
            eh,
            em,
            dec_exp,
            view.abl4_hash,
            view.adapter_hash,
            max_df,
            pt,
            vs,
            inline_park,
            split_ver,
            view.chance_calib.clone(),
            lazy_media,
            out_hashes,
        ))
    })?;

    let populate_drafter_base = use_mtp && spec_depth > 0 && !capture_trace;

    let t_prefill_start = Instant::now();
    let matched_len = {
        host.daemon().sleep_gate.wait_while_sleeping();
        let _quantum = match host
            .daemon()
            .gpu_scheduler
            .acquire_quantum(sched_cls.clone(), cancel_atomic_ref(cancel))
        {
            Ok(q) => q,
            Err(_e) if is_cancelled(cancel) => {
                return Ok(cancelled_run_result(
                    prompt_tokens.len(),
                    0,
                    t_prefill_start.elapsed().as_nanos() as u64,
                ));
            }
            Err(e) => return Err(e),
        };
        let _gate = host.acquire_gate(priority);
        let busy_slots = host.batch_coord().slot_busy_flags();
        host.with_runtime(|view| {
            view.backend.bind_current_thread()?;
            let abl4_h = view.abl4_hash;
            let adapter_h = view.adapter_hash;
            let max_reuse = prompt_tokens.len().saturating_sub(1);
            if capture_trace || view.tap_enabled || max_reuse == 0 {
                view.backend.reset_seq(seq_slot)?;
                view.trackers[seq_slot].reset_with_hashes(abl4_h, adapter_h);
                return Ok(0usize);
            }

            let can_busy_clone = view.backend.can_clone_from_busy_slot();
            let allow_partial_media =
                view.backend.topology().pos_encoding == PosEncodingKind::Linear1D;
            let self_cands = if view.trackers[seq_slot].abl4_hash == abl4_h
                && view.trackers[seq_slot].adapter_hash == adapter_h
            {
                let live_len = view.backend.seq_len(seq_slot);
                let raw_lcp = longest_common_token_prefix(
                    &view.trackers[seq_slot].tokens,
                    prompt_tokens,
                    max_reuse.min(live_len),
                );
                let clamped = if allow_partial_media {
                    raw_lcp
                } else {
                    clamp_prefix_outside_images(raw_lcp, &req_image_hashes)
                };
                slot_rewind_candidates(
                    view.backend,
                    &view.trackers[seq_slot],
                    seq_slot,
                    clamped,
                    page_tokens,
                    &req_image_hashes,
                    true,
                )
            } else {
                Vec::new()
            };

            let mut best_other: Option<(usize, Vec<usize>)> = None;
            for other_slot in 0..view.trackers.len() {
                if other_slot == seq_slot
                    || (!can_busy_clone && busy_slots.get(other_slot).copied().unwrap_or(false))
                {
                    continue;
                }
                if view.trackers[other_slot].abl4_hash != abl4_h
                    || view.trackers[other_slot].adapter_hash != adapter_h
                {
                    continue;
                }
                let live_other = view.backend.seq_len(other_slot);
                let raw_lcp = longest_common_token_prefix(
                    &view.trackers[other_slot].tokens,
                    prompt_tokens,
                    max_reuse.min(live_other),
                );
                let clamped = if allow_partial_media {
                    raw_lcp
                } else {
                    clamp_prefix_outside_images(raw_lcp, &req_image_hashes)
                };
                let cands = slot_rewind_candidates(
                    view.backend,
                    &view.trackers[other_slot],
                    other_slot,
                    clamped,
                    page_tokens,
                    &req_image_hashes,
                    false,
                );
                let top = cands.first().copied().unwrap_or(0);
                if top
                    > best_other
                        .as_ref()
                        .and_then(|(_, prev)| prev.first().copied())
                        .unwrap_or(0)
                {
                    best_other = Some((other_slot, cands));
                }
            }

            let best_other_top = best_other
                .as_ref()
                .and_then(|(_, c)| c.first().copied())
                .unwrap_or(0);
            let best_live_est = self_cands.first().copied().unwrap_or(0).max(best_other_top);

            let best_v3 = view.v3_store.and_then(|store| {
                find_best_parked_v3(
                    store,
                    prompt_tokens,
                    &req_image_hashes,
                    &adapter_h,
                    &abl4_h,
                    best_live_est,
                )
            });

            let mut evicted_parked = false;
            let force_evict_disk = host.park_force_disk_on_evict();

            if best_v3.is_none() {
                let top_self = self_cands.first().copied().unwrap_or(0);

                if let Some((other_slot, ref other_cands)) = best_other
                    && best_other_top > top_self
                {
                    park_slot_once_on_evict(
                        view.backend,
                        view.trackers,
                        view.v3_store,
                        seq_slot,
                        force_evict_disk,
                        &mut evicted_parked,
                    );
                    for &cand in other_cands {
                        if cand <= top_self {
                            break;
                        }
                        if view
                            .backend
                            .clone_seq_prefix(other_slot, seq_slot, cand)
                            .unwrap_or(false)
                        {
                            view.trackers[seq_slot].tokens = prompt_tokens[..cand].to_vec();
                            view.trackers[seq_slot].abl4_hash = abl4_h;
                            view.trackers[seq_slot].adapter_hash = adapter_h;
                            view.trackers[seq_slot].image_hashes = req_image_hashes
                                .iter()
                                .copied()
                                .filter(|&(s, _, _)| s < cand)
                                .collect();
                            view.trackers[seq_slot].ckpt_positions.clear();
                            view.trackers[seq_slot].record_ckpt_pos(cand);
                            return Ok(cand);
                        }
                    }
                }

                for &cand in &self_cands {
                    if view.backend.rewind_seq(seq_slot, cand).unwrap_or(false) {
                        view.trackers[seq_slot].truncate(cand);
                        view.trackers[seq_slot].record_ckpt_pos(cand);
                        return Ok(cand);
                    }
                }

                if let Some((other_slot, ref other_cands)) = best_other
                    && !other_cands.is_empty()
                {
                    park_slot_once_on_evict(
                        view.backend,
                        view.trackers,
                        view.v3_store,
                        seq_slot,
                        force_evict_disk,
                        &mut evicted_parked,
                    );
                    for &cand in other_cands {
                        if view
                            .backend
                            .clone_seq_prefix(other_slot, seq_slot, cand)
                            .unwrap_or(false)
                        {
                            view.trackers[seq_slot].tokens = prompt_tokens[..cand].to_vec();
                            view.trackers[seq_slot].abl4_hash = abl4_h;
                            view.trackers[seq_slot].adapter_hash = adapter_h;
                            view.trackers[seq_slot].image_hashes = req_image_hashes
                                .iter()
                                .copied()
                                .filter(|&(s, _, _)| s < cand)
                                .collect();
                            view.trackers[seq_slot].ckpt_positions.clear();
                            view.trackers[seq_slot].record_ckpt_pos(cand);
                            return Ok(cand);
                        }
                    }
                }
            }

            park_slot_once_on_evict(
                view.backend,
                view.trackers,
                view.v3_store,
                seq_slot,
                force_evict_disk,
                &mut evicted_parked,
            );

            let fallback_v3 = best_v3.or_else(|| {
                view.v3_store.and_then(|store| {
                    find_best_parked_v3(
                        store,
                        prompt_tokens,
                        &req_image_hashes,
                        &adapter_h,
                        &abl4_h,
                        0,
                    )
                })
            });

            if let (Some(hit), Some(store)) = (fallback_v3, view.v3_store)
                && let Some(parkable) = view.backend.as_prefix_parkable()
                && let Some(tc) =
                    restore_prefix_v3(parkable, store, seq_slot, &view.trackers[seq_slot], &hit)
            {
                view.trackers[seq_slot].tokens = prompt_tokens[..tc].to_vec();
                view.trackers[seq_slot].abl4_hash = abl4_h;
                view.trackers[seq_slot].adapter_hash = adapter_h;
                view.trackers[seq_slot].image_hashes = req_image_hashes
                    .iter()
                    .copied()
                    .filter(|&(s, _, _)| s < tc)
                    .collect();
                view.trackers[seq_slot].ckpt_positions.clear();
                view.trackers[seq_slot].record_ckpt_pos(tc);
                return Ok(tc);
            }

            view.backend.reset_seq(seq_slot)?;
            view.trackers[seq_slot].reset_with_hashes(abl4_h, adapter_h);
            Ok(0usize)
        })?
    };

    let mut captured_trace: Option<CapturedTrace> = None;
    let mut last_logits: Vec<f32> = Vec::new();
    let mut pre_sampled: Option<(u32, f32)> = None;
    let mut active_sampling = sampling;

    let final_park_boundary = if supports_inline_park
        && !capture_trace
        && page_tokens > 0
        && prompt_tokens.len() > page_tokens
    {
        let cand = ((prompt_tokens.len() - 1) / page_tokens) * page_tokens;
        if cand > matched_len
            && !req_image_hashes
                .iter()
                .any(|&(s, e, _)| s < cand && cand < e)
        {
            Some(cand)
        } else {
            None
        }
    } else {
        None
    };

    let need_trace_call = host.with_runtime(|view| Ok(capture_trace || view.tap_enabled))?;
    if need_trace_call {
        match ensure_media_encoded_from(
            host,
            &sched_cls,
            priority,
            cancel,
            matched_len,
            &mut media_buf,
        ) {
            Ok(()) => {}
            Err(_e) if is_cancelled(cancel) => {
                return Ok(cancelled_run_result(
                    prompt_tokens.len(),
                    matched_len,
                    t_prefill_start.elapsed().as_nanos() as u64,
                ));
            }
            Err(e) => return Err(e),
        }
        host.daemon().sleep_gate.wait_while_sleeping();
        let _quantum = match host
            .daemon()
            .gpu_scheduler
            .acquire_quantum(sched_cls.clone(), cancel_atomic_ref(cancel))
        {
            Ok(q) => q,
            Err(_e) if is_cancelled(cancel) => {
                return Ok(cancelled_run_result(
                    prompt_tokens.len(),
                    matched_len,
                    t_prefill_start.elapsed().as_nanos() as u64,
                ));
            }
            Err(e) => return Err(e),
        };
        let _gate = host.acquire_gate(priority);
        let chunk_media = slice_media_for_chunk(
            &media_buf.encoded,
            prompt_tokens,
            media_buf.placeholder_id,
            matched_len,
            prompt_tokens.len(),
        );
        let (step, trace_opt) = host.with_runtime(|mut view| {
            view.backend.bind_current_thread()?;
            let suffix = &prompt_tokens[matched_len..];
            if let Some(res) = host.prefill_trace_override(
                &mut view,
                seq_slot,
                prompt_tokens,
                matched_len,
                &chunk_media,
                capture_trace,
            ) {
                let (st, tr) = res?;
                view.trackers[seq_slot].tokens = prompt_tokens.to_vec();
                view.trackers[seq_slot].abl4_hash = view.abl4_hash;
                view.trackers[seq_slot].adapter_hash = view.adapter_hash;
                view.trackers[seq_slot].image_hashes = req_image_hashes.clone();
                view.trackers[seq_slot].record_ckpt_pos(prompt_tokens.len());
                for &tok in suffix {
                    view.ngram_index.push(tok);
                }
                return Ok((st, tr));
            }
            let st = view.backend.prefill_chunk(seq_slot, suffix, &chunk_media)?;
            view.trackers[seq_slot].tokens = prompt_tokens.to_vec();
            view.trackers[seq_slot].abl4_hash = view.abl4_hash;
            view.trackers[seq_slot].adapter_hash = view.adapter_hash;
            view.trackers[seq_slot].image_hashes = req_image_hashes.clone();
            view.trackers[seq_slot].record_ckpt_pos(prompt_tokens.len());
            for &tok in suffix {
                view.ngram_index.push(tok);
            }
            Ok((st, None))
        })?;
        captured_trace = trace_opt;
        last_logits = step.logits_f32.unwrap_or_default();
    } else if matched_len < prompt_tokens.len() {
        match ensure_media_encoded_from(
            host,
            &sched_cls,
            priority,
            cancel,
            matched_len,
            &mut media_buf,
        ) {
            Ok(()) => {}
            Err(_e) if is_cancelled(cancel) => {
                return Ok(cancelled_run_result(
                    prompt_tokens.len(),
                    matched_len,
                    t_prefill_start.elapsed().as_nanos() as u64,
                ));
            }
            Err(e) => return Err(e),
        }
        let mut cursor = matched_len;
        let mut last_prefill_log = Instant::now();
        let mut prefill_turn = None;
        let mut sjf_yields = 0usize;
        let mut sjf_just_yielded = false;
        let mut t_prefill_compute: Option<Instant> = None;
        let mut deferred_refill_guard: DeferredPrefillRefillGuard<'_, B, H> =
            DeferredPrefillRefillGuard::new(host);
        while cursor < prompt_tokens.len() {
            host.daemon().sleep_gate.wait_while_sleeping();
            if is_cancelled(cancel) {
                drop(prefill_turn);
                drop(deferred_refill_guard);
                return Ok(cancelled_run_result(
                    prompt_tokens.len(),
                    matched_len,
                    t_prefill_start.elapsed().as_nanos() as u64,
                ));
            }
            if prefill_turn.is_some()
                && priority == RequestPriority::Background
                && (host.batch_coord().should_yield_for_interactive(seq_slot)
                    || host.should_yield_prefill(priority))
            {
                prefill_turn = None;
                deferred_refill_guard.flush();
            }
            if prefill_turn.is_none() {
                match generic_preempt_bg_slot(
                    host,
                    priority,
                    capture_trace,
                    allow_bg_batch_2,
                    populate_drafter_base,
                    &mut slot_lease,
                    None,
                    &prompt_tokens[..cursor],
                    &mut media_buf,
                    &req_image_hashes,
                    cancel,
                ) {
                    Ok(()) => {}
                    Err(_e) if is_cancelled(cancel) => {
                        drop(deferred_refill_guard);
                        return Ok(cancelled_run_result(
                            prompt_tokens.len(),
                            matched_len,
                            t_prefill_start.elapsed().as_nanos() as u64,
                        ));
                    }
                    Err(e) => return Err(e),
                }
                seq_slot = slot_lease.as_ref().unwrap().slot;
                let rem_for_turn = if sjf_yields >= MAX_SJF_PREFILL_YIELDS {
                    0
                } else {
                    prompt_tokens.len().saturating_sub(cursor)
                };
                let yield_check = || host.batch_coord().should_yield_for_interactive(seq_slot);
                match host.acquire_prefill_turn(
                    priority,
                    rem_for_turn,
                    cancel_atomic_ref(cancel),
                    &yield_check,
                ) {
                    PrefillTurnOutcome::Acquired(g) => {
                        incoming_short_guard = None;
                        if sjf_just_yielded {
                            sjf_just_yielded = false;
                            if host.batch_coord().any_other_slot_in_decode(seq_slot) {
                                g.run_decode_window(
                                    DECODE_INTERLEAVE_BUDGET,
                                    cancel_atomic_ref(cancel),
                                    || host.batch_coord().any_other_slot_in_decode(seq_slot),
                                );
                            }
                        }
                        prefill_turn = Some(g);
                        if t_prefill_compute.is_none() {
                            t_prefill_compute = Some(Instant::now());
                        }
                    }
                    PrefillTurnOutcome::Cancelled => {
                        drop(deferred_refill_guard);
                        return Ok(cancelled_run_result(
                            prompt_tokens.len(),
                            matched_len,
                            t_prefill_start.elapsed().as_nanos() as u64,
                        ));
                    }
                    PrefillTurnOutcome::YieldForInteractive => continue,
                }
            }
            let mut protected = host.batch_coord().slot_busy_flags();
            if seq_slot < protected.len() {
                protected[seq_slot] = true;
            }
            host.poll_vram_pressure(&protected, priority);

            let co_resident_active = host.daemon().active_vram_engine_count() > 1
                || (priority == RequestPriority::Background
                    && host.batch_coord().has_other_interactive_slot(seq_slot));
            let peer_needs_chunking = host.batch_coord().any_other_slot_busy(seq_slot)
                || host.has_shorter_prefill_waiter(
                    priority,
                    prompt_tokens.len().saturating_sub(cursor),
                );
            let step_chunk = if co_resident_active {
                host.prefill_quantum_tokens()
            } else if peer_needs_chunking {
                host.prefill_interleave_chunk_tokens()
            } else {
                host.prefill_solo_chunk_tokens(cancel.is_some())
            };
            let mut raw_end = cursor.saturating_add(step_chunk).min(prompt_tokens.len());
            if let Some(park_pos) = final_park_boundary
                && cursor < park_pos
                && raw_end > park_pos
            {
                raw_end = park_pos;
            }
            let end = extend_chunk_past_images(raw_end, &req_image_hashes).min(prompt_tokens.len());
            let is_last = end == prompt_tokens.len();
            let slice = &prompt_tokens[cursor..end];
            let chunk_media = slice_media_for_chunk(
                &media_buf.encoded,
                prompt_tokens,
                media_buf.placeholder_id,
                cursor,
                end,
            );
            let mask_last = is_last && constraint.is_active();
            let forced_first = if mask_last {
                constraint.check_forced_token()?.filter(|&ft| {
                    valid_forced_token(
                        ft,
                        vocab_size,
                        &active_sampling.banned_tokens,
                        persistent_banned_tokens,
                    )
                })
            } else {
                None
            };
            let can_fast_greedy_last = is_last
                && !mask_last
                && active_sampling.temperature <= 0.0
                && !active_sampling.has_penalties()
                && active_sampling.banned_tokens.is_empty();

            {
                let _quantum = match host
                    .daemon()
                    .gpu_scheduler
                    .acquire_quantum(sched_cls.clone(), cancel_atomic_ref(cancel))
                {
                    Ok(q) => q,
                    Err(_e) if is_cancelled(cancel) => {
                        drop(deferred_refill_guard);
                        return Ok(cancelled_run_result(
                            prompt_tokens.len(),
                            matched_len,
                            t_prefill_start.elapsed().as_nanos() as u64,
                        ));
                    }
                    Err(e) => return Err(e),
                };
                let _gate = host.acquire_gate(priority);
                let chunk_cancelled = host.with_runtime(|view| {
                    view.backend.bind_current_thread()?;
                    let populate_drafter = populate_drafter_base && !view.tap_enabled;
                    let defer_refill = !is_last || host.has_other_prefill_pending();
                    if defer_refill {
                        deferred_refill_guard.armed = true;
                    }
                    view.backend.set_defer_prefill_refill(defer_refill);
                    view.backend.set_cancel_flag(cancel.cloned());
                    let chunk_res: Result<(), EngineError> = (|| {
                        if !is_last
                            && let Some(fast_res) = host.prefill_intermediate_fast(
                                view.backend,
                                seq_slot,
                                slice,
                                &chunk_media,
                            )
                        {
                            fast_res?;
                        } else {
                            let opts = PrefillChunkOptions {
                                want_logits: is_last
                                    && !can_fast_greedy_last
                                    && forced_first.is_none(),
                                want_greedy: is_last && can_fast_greedy_last,
                                populate_drafter,
                            };
                            let step = view.backend.prefill_chunk_with_opts(
                                seq_slot,
                                slice,
                                &chunk_media,
                                opts,
                                persistent_banned_tokens,
                            )?;
                            if is_last {
                                if let Some(ft) = forced_first {
                                    pre_sampled = Some((ft, 1.0));
                                } else if can_fast_greedy_last
                                    && step.p_max > 0.0
                                    && !persistent_banned_tokens.contains(&step.argmax_token)
                                {
                                    pre_sampled = Some((step.argmax_token, step.p_max));
                                } else if let Some(logits) = step.logits_f32 {
                                    last_logits = logits;
                                } else {
                                    pre_sampled = Some((step.argmax_token, step.p_max));
                                }
                            }
                        }
                        Ok(())
                    })();
                    view.backend.set_cancel_flag(None);
                    if let Err(e) = chunk_res {
                        let cancelled_err = matches!(e, EngineError::Model(ModelError::Cancelled))
                            || is_cancelled(cancel);
                        if let Err(re) = view.backend.finish_deferred_prefill_refill() {
                            log_warn("prefill", &format!("deferred refill cleanup failed: {re}"));
                        }
                        if let Err(re) = view.backend.reset_seq(seq_slot) {
                            log_warn(
                                "prefill",
                                &format!("slot={seq_slot} reset after prefill error failed: {re}"),
                            );
                        }
                        view.trackers[seq_slot] = SeqSlotTracker::default();
                        deferred_refill_guard.armed = false;
                        if cancelled_err {
                            return Ok(true);
                        }
                        return Err(e);
                    }
                    if is_last {
                        deferred_refill_guard.armed = false;
                        if !host.has_other_prefill_pending() {
                            view.backend.finish_deferred_prefill_refill()?;
                        }
                    }
                    view.trackers[seq_slot].tokens.extend_from_slice(slice);
                    view.trackers[seq_slot].abl4_hash = view.abl4_hash;
                    view.trackers[seq_slot].adapter_hash = view.adapter_hash;
                    view.trackers[seq_slot].image_hashes = req_image_hashes
                        .iter()
                        .copied()
                        .filter(|&(s, _, _)| s < end)
                        .collect();
                    view.trackers[seq_slot].record_ckpt_pos(end);
                    for &tok in slice {
                        view.ngram_index.push(tok);
                    }

                    if supports_inline_park
                        && page_tokens > 0
                        && end >= page_tokens
                        && end.is_multiple_of(page_tokens)
                        && (Some(end) == final_park_boundary || is_last)
                        && let (Some(store), Some(parkable)) =
                            (view.v3_store, view.backend.as_prefix_parkable())
                        && let Err(e) = park_prefix_v3(
                            parkable,
                            store,
                            seq_slot,
                            &view.trackers[seq_slot],
                            false,
                        )
                    {
                        log_warn(
                            "park",
                            &format!("inline prefill slot={seq_slot} park failed: {e}"),
                        );
                    } else if is_last
                        && !supports_inline_park
                        && !capture_trace
                        && !view.tap_enabled
                        && page_tokens > 0
                        && prompt_tokens.len() >= page_tokens
                        && let Some(parkable) = view.backend.as_prefix_parkable()
                    {
                        parkable.pin_prefill_checkpoint(seq_slot);
                    }
                    Ok(false)
                })?;
                if chunk_cancelled {
                    drop(deferred_refill_guard);
                    return Ok(cancelled_run_result(
                        prompt_tokens.len(),
                        matched_len,
                        t_prefill_start.elapsed().as_nanos() as u64,
                    ));
                }
            }

            cursor = end;
            let done_new = cursor.saturating_sub(matched_len);
            let total_new = prompt_tokens.len().saturating_sub(matched_len);
            if total_new > 0 {
                let secs = t_prefill_compute
                    .unwrap_or(t_prefill_start)
                    .elapsed()
                    .as_secs_f64()
                    .max(1e-6);
                let tok_s = done_new as f64 / secs;
                if let Some(cb) = on_prefill_progress.as_deref_mut() {
                    cb(done_new as u32, total_new as u32, tok_s);
                }
                if (is_last && total_new >= 512)
                    || (cursor < prompt_tokens.len()
                        && last_prefill_log.elapsed() >= Duration::from_millis(1500))
                {
                    log_info(
                        "prefill",
                        &format!(
                            "done={done_new}/{total_new} tok_s={tok_s:.1} elapsed_s={secs:.2}"
                        ),
                    );
                    last_prefill_log = Instant::now();
                }
            }
            if cursor < prompt_tokens.len() && !is_cancelled(cancel) {
                let remaining_after = prompt_tokens.len().saturating_sub(cursor);
                if priority == RequestPriority::Interactive
                    && sjf_yields < MAX_SJF_PREFILL_YIELDS
                    && host.has_shorter_prefill_waiter(priority, remaining_after)
                {
                    sjf_yields += 1;
                    sjf_just_yielded = true;
                    prefill_turn = None;
                } else if let Some(ref turn) = prefill_turn
                    && host.batch_coord().any_other_slot_in_decode(seq_slot)
                {
                    turn.run_decode_window(
                        DECODE_INTERLEAVE_BUDGET,
                        cancel_atomic_ref(cancel),
                        || host.batch_coord().any_other_slot_in_decode(seq_slot),
                    );
                }
            }
        }
        if max_new_tokens > 0 && !is_cancelled(cancel) {
            host.batch_coord().set_in_decode(seq_slot, true);
        }
        drop(prefill_turn);
        drop(deferred_refill_guard);
    }
    drop(incoming_short_guard);

    let ttft_ns = t_prefill_start.elapsed().as_nanos() as u64;
    if let Some(cb) = on_prefill_done {
        cb(matched_len as u32);
    }
    let mut generated = Vec::with_capacity(max_new_tokens);
    let mut context_tokens = prompt_tokens.to_vec();
    let mut loop_breaker = ConservativeLoopBreaker::new(policy.loop_breaker);
    loop_breaker.max_nudges_before_terminate = 16;
    let mut hit_max_tokens = false;

    let t_decode_start = Instant::now();
    let mut last_decode_log = t_decode_start;
    let mut last_decode_log_tok = 0usize;
    let mut max_batch_seen = 1usize;

    let decode_res: Result<(), EngineError> = (|| {
        if max_new_tokens == 0 {
            return Ok(());
        }
        let mut decode_phase = DecodePhaseGuard::enter(host.batch_coord(), seq_slot);
        let mut req_utility_gate = CascadeUtilityGate {
            min_utility_ratio: host.min_utility_ratio(),
            ..CascadeUtilityGate::default()
        };
        let mut ver_ms = initial_ver_ms_curve(max_draft_depth);
        let mut req_ema_d1 = host
            .with_runtime(|view| Ok(*view.ema_decode1_ms))
            .unwrap_or(0.0);

        let mut ngram_buf: Vec<u32> = Vec::with_capacity(8);
        let mut verify_logits_buf: Vec<f32> = Vec::new();
        let mut verify_h_buf: Vec<f32> = Vec::new();
        const BASE_VER_MS: [f64; 9] = [0.0, 8.10, 9.48, 11.65, 14.80, 18.20, 21.00, 23.60, 25.80];
        let mut ver_ms_est: [f64; 9] = BASE_VER_MS;
        let mut ver_seen: [bool; 9] = [false; 9];
        let mut ver_hi_streak: [u8; 9] = [0; 9];
        let mut draft_step_ms: f64 = 0.80;
        let mut r_ema_tok: f64 = 1.45;
        let mut r_ema_ms: f64 = 10.5;
        let mut chance_calib = chance_calib_init;
        let mut masked_k0_streak: u32 = 0;

        if !host.batch_coord().any_other_slot_busy(seq_slot) {
            let _ = host.with_runtime(|view| {
                *view.utility_gate = req_utility_gate;
                Ok(())
            });
        }

        loop {
            host.daemon().sleep_gate.wait_while_sleeping();
            if is_cancelled(cancel) {
                break;
            }
            let mut protected = host.batch_coord().slot_busy_flags();
            if seq_slot < protected.len() {
                protected[seq_slot] = true;
            }
            host.poll_vram_pressure(&protected, priority);

            if generated.len() >= max_new_tokens {
                hit_max_tokens = true;
                break;
            }

            match generic_preempt_bg_slot(
                host,
                priority,
                capture_trace,
                allow_bg_batch_2,
                populate_drafter_base,
                &mut slot_lease,
                Some(&mut decode_phase),
                &context_tokens,
                &mut media_buf,
                &req_image_hashes,
                cancel,
            ) {
                Ok(()) => {}
                Err(_e) if is_cancelled(cancel) => break,
                Err(e) => return Err(e),
            }
            seq_slot = slot_lease.as_ref().unwrap().slot;
            decode_phase.ensure_active(seq_slot);

            let (tok_0, p_max_0) = if let Some(pair) = pre_sampled.take() {
                pair
            } else if constraint.is_active()
                && let Some(ft) = constraint.check_forced_token()?.filter(|&ft| {
                    valid_forced_token(
                        ft,
                        vocab_size,
                        &active_sampling.banned_tokens,
                        persistent_banned_tokens,
                    )
                })
            {
                active_sampling.banned_tokens.clear();
                (ft, 1.0)
            } else {
                for &bt in persistent_banned_tokens {
                    if let Some(slot) = last_logits.get_mut(bt as usize) {
                        *slot = f32::NEG_INFINITY;
                    }
                }
                let pair = constraint.sample_from_logits(
                    &mut last_logits,
                    &context_tokens,
                    &active_sampling,
                    generated.len() as u64,
                )?;
                active_sampling.banned_tokens.clear();
                pair
            };

            let loop_action = host.with_runtime(|view| {
                Ok(observe_loop_breaker_step(
                    &mut loop_breaker,
                    tok_0,
                    p_max_0,
                    &mut active_sampling,
                    view.loop_breaker_events,
                    view.loop_breaker_stats,
                ))
            })?;

            generated.push(tok_0);
            context_tokens.push(tok_0);
            if generated.len() >= 32 && last_decode_log.elapsed() >= Duration::from_secs(2) {
                let now_log = Instant::now();
                let secs = t_decode_start.elapsed().as_secs_f64().max(1e-6);
                let win_secs = now_log
                    .saturating_duration_since(last_decode_log)
                    .as_secs_f64()
                    .max(1e-6);
                let win_toks = generated.len().saturating_sub(last_decode_log_tok);
                log_info(
                    "decode",
                    &format!(
                        "out_tok={} win_tok_s={:.1} avg_tok_s={:.1} elapsed_s={secs:.2} batch={}",
                        generated.len(),
                        win_toks as f64 / win_secs,
                        generated.len() as f64 / secs,
                        host.batch_coord().active_slot_count().max(1),
                    ),
                );
                last_decode_log = now_log;
                last_decode_log_tok = generated.len();
            }

            match on_token(StepTokenInfo {
                step: generated.len() - 1,
                token_id: tok_0,
                p_max: p_max_0,
                loop_action,
            })? {
                TokenStepDecision::Stop => break,
                TokenStepDecision::RollbackAndInject {
                    rollback_tokens,
                    inject_tokens,
                } => {
                    let rb = rollback_tokens.min(generated.len());
                    generated.truncate(generated.len() - rb);
                    context_tokens.truncate(context_tokens.len() - rb);
                    let keep_target = context_tokens.len();
                    context_tokens.extend_from_slice(&inject_tokens);
                    generated.extend_from_slice(&inject_tokens);
                    pre_sampled = None;
                    if context_tokens.is_empty() {
                        break;
                    }
                    last_logits = match generic_resync_after_rollback(
                        host,
                        seq_slot,
                        priority,
                        populate_drafter_base,
                        keep_target,
                        &context_tokens,
                        &mut media_buf,
                        &req_image_hashes,
                        cancel,
                    ) {
                        Ok(l) => l,
                        Err(_e) if is_cancelled(cancel) => break,
                        Err(e) => return Err(e),
                    };
                    loop_breaker.reset();
                    continue;
                }
                TokenStepDecision::Continue => {}
            }
            if loop_action == LoopAction::Terminate {
                break;
            }

            if generated.len() >= max_new_tokens {
                hit_max_tokens = true;
                break;
            }

            let mut cancel_in_prefill_pause = false;
            while host.prefill_active_for(priority) {
                if is_cancelled(cancel) {
                    cancel_in_prefill_pause = true;
                    break;
                }
                if priority == RequestPriority::Background
                    && host.batch_coord().should_yield_for_interactive(seq_slot)
                {
                    let synced_len = context_tokens.len().saturating_sub(1);
                    match generic_preempt_bg_slot(
                        host,
                        priority,
                        capture_trace,
                        allow_bg_batch_2,
                        populate_drafter_base,
                        &mut slot_lease,
                        Some(&mut decode_phase),
                        &context_tokens[..synced_len],
                        &mut media_buf,
                        &req_image_hashes,
                        cancel,
                    ) {
                        Ok(()) => {}
                        Err(_e) if is_cancelled(cancel) => {
                            cancel_in_prefill_pause = true;
                            break;
                        }
                        Err(e) => return Err(e),
                    }
                    seq_slot = slot_lease.as_ref().unwrap().slot;
                    decode_phase.ensure_active(seq_slot);
                    continue;
                }
                let wake_check = || {
                    priority == RequestPriority::Background
                        && host.batch_coord().should_yield_for_interactive(seq_slot)
                };
                host.wait_while_prefill_active(priority, cancel_atomic_ref(cancel), &wake_check);
            }
            if cancel_in_prefill_pause || is_cancelled(cancel) {
                break;
            }

            let remaining = max_new_tokens - generated.len();
            let mask_now = constraint.is_active();
            if !mask_now {
                masked_k0_streak = 0;
            }
            let (tap_enabled, burst_stop) =
                host.with_runtime(|view| Ok((view.tap_enabled, view.burst_stop_tokens.clone())))?;

            let can_spec = if supports_split_verify {
                spec_depth > 0
                    && remaining > 0
                    && !capture_trace
                    && !tap_enabled
                    && !host.batch_coord().any_other_slot_busy(seq_slot)
            } else {
                use_mtp
                    && spec_depth > 0
                    && max_draft_depth > 0
                    && remaining > 0
                    && !mask_now
                    && !active_sampling.has_penalties()
                    && active_sampling.top_k == 0
                    && active_sampling.min_p <= 0.0
                    && !capture_trace
                    && !tap_enabled
                    && !host.batch_coord().any_other_slot_in_decode(seq_slot)
            };
            let want_draft = can_spec && req_utility_gate.should_draft();

            if !want_draft {
                let t_sd = Instant::now();
                let forced_next = if mask_now && !capture_trace && !tap_enabled {
                    constraint.check_forced_token()?.filter(|&ft| {
                        valid_forced_token(
                            ft,
                            vocab_size,
                            &active_sampling.banned_tokens,
                            persistent_banned_tokens,
                        )
                    })
                } else {
                    None
                };
                let want_greedy = forced_next.is_some()
                    || (!mask_now
                        && active_sampling.temperature <= 0.0
                        && !active_sampling.has_penalties()
                        && active_sampling.banned_tokens.is_empty()
                        && !capture_trace
                        && !tap_enabled);
                let sample_spec = if forced_next.is_some() {
                    None
                } else {
                    maybe_gpu_sample_spec(
                        want_greedy,
                        mask_now,
                        &active_sampling,
                        capture_trace,
                        tap_enabled,
                        generated.len() as u64,
                    )
                };
                let paired_spec_k = if forced_next.is_none()
                    && want_greedy
                    && allow_paired_spec
                    && use_mtp
                    && spec_depth > 0
                    && remaining >= 2
                {
                    spec_depth.min(remaining.saturating_sub(1))
                } else {
                    0
                };
                let (step_out, step_batch, d1_ms) = match generic_decode_step_coordinated(
                    host,
                    seq_slot,
                    tok_0,
                    priority,
                    allow_bg_batch_2,
                    tap_enabled,
                    want_greedy,
                    sample_spec,
                    paired_spec_k,
                    persistent_banned_tokens,
                    cancel,
                ) {
                    Ok(out) => out,
                    Err(_e) if is_cancelled(cancel) => break,
                    Err(e) => return Err(e),
                };
                max_batch_seen = max_batch_seen.max(step_batch);
                let sd_ns = t_sd.elapsed().as_nanos() as u64;
                let mut burst_stopped = false;
                let mut did_burst = false;
                let mut did_rollback = false;

                if let Some(ft) = forced_next {
                    active_sampling.banned_tokens.clear();
                    pre_sampled = Some((ft, 1.0));
                    last_logits.clear();
                } else {
                    match step_out {
                        DecodeStepOut::Greedy(tok, pm) => {
                            pre_sampled = Some((tok, pm));
                        }
                        DecodeStepOut::Full(logits) => {
                            last_logits = logits;
                        }
                        DecodeStepOut::GreedyBurst { extra_tokens, next } => {
                            did_burst = true;
                            for (dtok, dpmax) in extra_tokens {
                                let d_act = host.with_runtime(|view| {
                                    Ok(observe_loop_breaker_step(
                                        &mut loop_breaker,
                                        dtok,
                                        dpmax,
                                        &mut active_sampling,
                                        view.loop_breaker_events,
                                        view.loop_breaker_stats,
                                    ))
                                })?;
                                generated.push(dtok);
                                context_tokens.push(dtok);
                                match on_token(StepTokenInfo {
                                    step: generated.len() - 1,
                                    token_id: dtok,
                                    p_max: dpmax,
                                    loop_action: d_act,
                                })? {
                                    TokenStepDecision::Stop => {
                                        burst_stopped = true;
                                        break;
                                    }
                                    TokenStepDecision::RollbackAndInject {
                                        rollback_tokens,
                                        inject_tokens,
                                    } => {
                                        let rb = rollback_tokens.min(generated.len());
                                        generated.truncate(generated.len() - rb);
                                        context_tokens.truncate(context_tokens.len() - rb);
                                        let keep_target = context_tokens.len();
                                        context_tokens.extend_from_slice(&inject_tokens);
                                        generated.extend_from_slice(&inject_tokens);
                                        pre_sampled = None;
                                        last_logits = match generic_resync_after_rollback(
                                            host,
                                            seq_slot,
                                            priority,
                                            populate_drafter_base,
                                            keep_target,
                                            &context_tokens,
                                            &mut media_buf,
                                            &req_image_hashes,
                                            cancel,
                                        ) {
                                            Ok(l) => l,
                                            Err(_e) if is_cancelled(cancel) => {
                                                burst_stopped = true;
                                                break;
                                            }
                                            Err(e) => return Err(e),
                                        };
                                        loop_breaker.reset();
                                        did_rollback = true;
                                        break;
                                    }
                                    TokenStepDecision::Continue => {}
                                }
                                if d_act == LoopAction::Terminate {
                                    burst_stopped = true;
                                    break;
                                }
                                if generated.len() >= max_new_tokens {
                                    hit_max_tokens = true;
                                    burst_stopped = true;
                                    break;
                                }
                            }
                            if !burst_stopped && !did_rollback {
                                match *next {
                                    DecodeStepOut::Greedy(tok, pm) => pre_sampled = Some((tok, pm)),
                                    DecodeStepOut::Full(logits) => last_logits = logits,
                                    DecodeStepOut::GreedyBurst { .. } => {}
                                }
                            }
                        }
                    }
                }

                if !did_burst {
                    if d1_ms > 0.0 {
                        req_ema_d1 = if req_ema_d1 <= 0.0 {
                            d1_ms
                        } else {
                            0.85 * req_ema_d1 + 0.15 * d1_ms
                        };
                        update_ver_ms_curve(&mut ver_ms, 1, d1_ms);
                    }
                    let _ = host.with_runtime(|view| {
                        if can_spec {
                            req_utility_gate.record_k0_step();
                            *view.utility_gate = req_utility_gate;
                        }
                        view.mtp_stats.k0_steps += 1;
                        view.mtp_stats.single_decode_ns += sd_ns;
                        Ok(())
                    });
                }
                if burst_stopped {
                    break;
                }
                if did_rollback {
                    continue;
                }
                continue;
            }

            if supports_split_verify {
                let spec_t0 = Instant::now();
                let max_k = spec_depth.min(remaining).min(4);
                let lookup_k = remaining.min(7);
                let r_rate = (r_ema_tok / r_ema_ms.max(0.1))
                    .max(1.0 / (ver_ms_est[1] + 0.5 * draft_step_ms));
                let _verify_guard = host.batch_coord().acquire_verify(seq_slot);
                let _quantum_spec = match host
                    .daemon()
                    .gpu_scheduler
                    .acquire_quantum(sched_cls.clone(), cancel_atomic_ref(cancel))
                {
                    Ok(q) => q,
                    Err(_e) if is_cancelled(cancel) => break,
                    Err(e) => return Err(e),
                };
                let min_k = usize::from(!mask_now);
                let prefuse_k = chance_calib.prefuse_depth_with_floor(
                    max_k,
                    &ver_ms_est,
                    draft_step_ms,
                    r_rate,
                    min_k,
                );
                let skip_draft_for_low_accept = mask_now && prefuse_k == 0 && masked_k0_streak < 15;
                if skip_draft_for_low_accept {
                    masked_k0_streak = masked_k0_streak.saturating_add(1);
                } else if mask_now && prefuse_k == 0 {
                    masked_k0_streak = 0;
                }
                let t_dr = Instant::now();
                let (
                    draft_pairs,
                    neural_draft_count,
                    used_mtp,
                    sync_drafter,
                    used_lookup,
                    caps_before,
                    cont_step_ms,
                ) = {
                    let _gate = host.acquire_gate(priority);
                    host.with_runtime(|view| {
                        view.backend.bind_current_thread()?;
                        let caps_0 = view.backend.graph_capture_count();
                        if skip_draft_for_low_accept {
                            return Ok((Vec::new(), 0usize, false, false, false, caps_0, None));
                        }
                        view.suffix_stats.probes = view.suffix_stats.probes.saturating_add(1);
                        let match_len = view.ngram_index.draft_with_match(
                            &context_tokens,
                            4,
                            lookup_k,
                            &mut ngram_buf,
                        );
                        let lookup_ready = match_len >= 4 && ngram_buf.len() >= 2;
                        let spec = view.backend.as_speculative().ok_or_else(|| {
                            EngineError::Invalid("model lost speculative backend".to_string())
                        })?;
                        let can_lookup =
                            lookup_ready && spec.can_verify_in_place(seq_slot, 1 + ngram_buf.len());
                        let lookup_ok = if can_lookup {
                            match spec.prepare_lookup_verify(seq_slot, tok_0, use_mtp) {
                                Ok(ok) => ok,
                                Err(e) => {
                                    log_warn(
                                        "spec",
                                        &format!(
                                            "prepare_lookup_verify failed on slot={seq_slot}: {e}"
                                        ),
                                    );
                                    false
                                }
                            }
                        } else {
                            false
                        };
                        if lookup_ok {
                            view.suffix_stats.pure_hits =
                                view.suffix_stats.pure_hits.saturating_add(1);
                            return Ok((
                                ngram_buf.iter().map(|&t| (t, 1.0f32)).collect::<Vec<_>>(),
                                0usize,
                                false,
                                use_mtp,
                                true,
                                caps_0,
                                None,
                            ));
                        }
                        if use_mtp && max_k >= 1 && spec.has_neural_drafter() {
                            let initial_depth = prefuse_k.max(1);
                            let mut extend_cb = |pairs: &[(u32, f32)]| {
                                chance_calib.should_extend(
                                    pairs,
                                    max_k,
                                    &ver_ms_est,
                                    draft_step_ms,
                                    r_rate,
                                )
                            };
                            match spec.draft_adaptive_chain(
                                seq_slot,
                                tok_0,
                                initial_depth,
                                max_k,
                                &mut extend_cb,
                            ) {
                                Ok((mut pairs, cont_avg)) => {
                                    let neural_n = pairs.len();
                                    if neural_n >= 3 && neural_n < lookup_k {
                                        let mut joint = 1.0f64;
                                        for &(_, c) in &pairs {
                                            joint *= c as f64;
                                        }
                                        if joint >= 0.60 {
                                            let tail_keep = context_tokens.len().min(64);
                                            let mut ext_ctx =
                                                Vec::with_capacity(tail_keep + pairs.len());
                                            ext_ctx.extend_from_slice(
                                                &context_tokens[context_tokens.len() - tail_keep..],
                                            );
                                            for &(t, _) in &pairs {
                                                ext_ctx.push(t);
                                            }
                                            let ext_room = lookup_k - pairs.len();
                                            view.suffix_stats.probes =
                                                view.suffix_stats.probes.saturating_add(1);
                                            let ext_match = view.ngram_index.draft_with_match(
                                                &ext_ctx,
                                                4,
                                                ext_room,
                                                &mut ngram_buf,
                                            );
                                            if ext_match >= 4
                                                && !ngram_buf.is_empty()
                                                && spec.can_verify_in_place(
                                                    seq_slot,
                                                    1 + pairs.len() + ngram_buf.len(),
                                                )
                                            {
                                                view.suffix_stats.tail_ext_hits = view
                                                    .suffix_stats
                                                    .tail_ext_hits
                                                    .saturating_add(1);
                                                for &t in &ngram_buf {
                                                    pairs.push((t, 0.94));
                                                }
                                            }
                                        }
                                    }
                                    return Ok((
                                        pairs, neural_n, true, true, false, caps_0, cont_avg,
                                    ));
                                }
                                Err(e) => {
                                    log_warn(
                                        "spec",
                                        &format!(
                                            "draft_adaptive_chain failed on slot={seq_slot}: {e}"
                                        ),
                                    );
                                }
                            }
                        }
                        view.ngram_index
                            .draft(&context_tokens, max_k.max(1), &mut ngram_buf);
                        if !ngram_buf.is_empty() {
                            view.suffix_stats.pure_hits =
                                view.suffix_stats.pure_hits.saturating_add(1);
                        }
                        Ok((
                            ngram_buf.iter().map(|&t| (t, 1.0f32)).collect::<Vec<_>>(),
                            0usize,
                            false,
                            false,
                            false,
                            caps_0,
                            None,
                        ))
                    })?
                };
                let draft_ns = t_dr.elapsed().as_nanos() as u64;
                if let Some(c_ms) = cont_step_ms
                    && c_ms > 0.05
                    && c_ms < 5.0
                {
                    draft_step_ms = 0.80 * draft_step_ms + 0.20 * c_ms;
                }

                let chosen_t = if used_mtp {
                    chance_calib.choose_window(&draft_pairs, &ver_ms_est, r_rate)
                } else {
                    1 + draft_pairs.len()
                };

                if chosen_t <= 1 {
                    let t_ver = Instant::now();
                    let mask_step = constraint.is_active();
                    let forced_next = if mask_step && !capture_trace && !tap_enabled {
                        constraint.check_forced_token()?.filter(|&ft| {
                            valid_forced_token(
                                ft,
                                vocab_size,
                                &active_sampling.banned_tokens,
                                persistent_banned_tokens,
                            )
                        })
                    } else {
                        None
                    };
                    let want_greedy = forced_next.is_some()
                        || (!mask_step
                            && active_sampling.temperature <= 0.0
                            && !active_sampling.has_penalties()
                            && active_sampling.banned_tokens.is_empty()
                            && !capture_trace
                            && !tap_enabled);
                    let want_sampled_spec = if forced_next.is_some() {
                        None
                    } else {
                        maybe_gpu_sample_spec(
                            want_greedy,
                            mask_step,
                            &active_sampling,
                            capture_trace,
                            tap_enabled,
                            generated.len() as u64,
                        )
                    };
                    let (step_out, did_capture) = {
                        let _gate = host.acquire_gate(priority);
                        host.with_runtime(|view| {
                            view.backend.bind_current_thread()?;
                            if used_mtp && let Some(spec) = view.backend.as_speculative() {
                                spec.commit_k0_after_draft(seq_slot);
                            }
                            let step_out = if want_greedy {
                                let item = StepBatchItem {
                                    seq_slot,
                                    token: tok_0,
                                    banned_tokens: persistent_banned_tokens,
                                };
                                let mut outs = view
                                    .backend
                                    .decode_batch(std::slice::from_ref(&item), false)?;
                                let step = outs.remove(0);
                                DecodeStepOut::Greedy(step.argmax_token, step.p_max)
                            } else if let Some(s_spec) = want_sampled_spec
                                && view.backend.supports_gpu_sampling()
                            {
                                view.gpu_sampler_stats.gpu_sampler_attempts = view
                                    .gpu_sampler_stats
                                    .gpu_sampler_attempts
                                    .saturating_add(1);
                                let step = view.backend.decode_one_sampled(
                                    seq_slot,
                                    tok_0,
                                    s_spec,
                                    persistent_banned_tokens,
                                )?;
                                if step.logits_f32.is_some() {
                                    if step.argmax_token == u32::MAX {
                                        view.gpu_sampler_stats.gpu_sampler_fallbacks_sentinel =
                                            view.gpu_sampler_stats
                                                .gpu_sampler_fallbacks_sentinel
                                                .saturating_add(1);
                                    } else if persistent_banned_tokens.contains(&step.argmax_token)
                                    {
                                        view.gpu_sampler_stats.gpu_sampler_fallbacks_banned = view
                                            .gpu_sampler_stats
                                            .gpu_sampler_fallbacks_banned
                                            .saturating_add(1);
                                    }
                                }
                                if let Some(logits) = step.logits_f32 {
                                    DecodeStepOut::Full(logits)
                                } else {
                                    DecodeStepOut::Greedy(step.argmax_token, step.p_max)
                                }
                            } else {
                                let step = view.backend.decode_one(seq_slot, tok_0, true)?;
                                DecodeStepOut::Full(step.logits_f32.unwrap_or_default())
                            };
                            view.trackers[seq_slot].tokens.push(tok_0);
                            view.trackers[seq_slot].abl4_hash = view.abl4_hash;
                            view.trackers[seq_slot].adapter_hash = view.adapter_hash;
                            view.ngram_index.push(tok_0);
                            let ver_ns = t_ver.elapsed().as_nanos() as u64;
                            view.mtp_stats.spec_steps += 1;
                            view.mtp_stats.draft_ns += draft_ns;
                            view.mtp_stats.verify_ns += ver_ns;
                            let did_cap = view.backend.graph_capture_count() != caps_before;
                            Ok((step_out, did_cap))
                        })?
                    };
                    drop(_quantum_spec);
                    drop(_verify_guard);
                    if let Some(ft) = forced_next {
                        active_sampling.banned_tokens.clear();
                        pre_sampled = Some((ft, 1.0));
                        last_logits.clear();
                    } else {
                        match step_out {
                            DecodeStepOut::Greedy(tok, pm) => {
                                pre_sampled = Some((tok, pm));
                                last_logits.clear();
                            }
                            DecodeStepOut::Full(logits) => {
                                last_logits = logits;
                            }
                            DecodeStepOut::GreedyBurst { .. } => {}
                        }
                    }
                    let v1_ms = t_ver.elapsed().as_secs_f64() * 1000.0;
                    let tot_ms = spec_t0.elapsed().as_secs_f64() * 1000.0;
                    if !did_capture {
                        req_ema_d1 = if req_ema_d1 <= 0.0 {
                            v1_ms
                        } else {
                            0.85 * req_ema_d1 + 0.15 * v1_ms
                        };
                        let is_spike = v1_ms > ver_ms_est[1] * 1.45;
                        let accept_ms = if is_spike {
                            ver_hi_streak[1] = ver_hi_streak[1].saturating_add(1);
                            ver_hi_streak[1] >= 2
                        } else {
                            ver_hi_streak[1] = 0;
                            true
                        };
                        if accept_ms {
                            if !ver_seen[1] {
                                ver_ms_est[1] = v1_ms;
                                ver_seen[1] = true;
                            } else {
                                ver_ms_est[1] = 0.75 * ver_ms_est[1] + 0.25 * v1_ms;
                            }
                            for j in 2..=8 {
                                let implied =
                                    (ver_ms_est[1] + (BASE_VER_MS[j] - BASE_VER_MS[1])).max(1.0);
                                if !ver_seen[j] {
                                    ver_ms_est[j] = implied;
                                } else {
                                    ver_ms_est[j] = 0.90 * ver_ms_est[j] + 0.10 * implied;
                                }
                            }
                        }
                        r_ema_tok = 0.90 * r_ema_tok + 0.10 * 1.0;
                        r_ema_ms = 0.90 * r_ema_ms + 0.10 * tot_ms;
                    }
                    continue;
                }

                let mask_verify = constraint.is_active();
                let mut verify_k = (chosen_t - 1).min(draft_pairs.len());
                if mask_verify && active_sampling.temperature > 0.0 && verify_k > 2 {
                    verify_k = 2;
                }
                let drafts: Vec<u32> = draft_pairs.iter().take(verify_k).map(|&(t, _)| t).collect();
                let draft_confs: Vec<f32> =
                    draft_pairs.iter().take(verify_k).map(|&(_, c)| c).collect();

                let mut verify_tokens = Vec::with_capacity(1 + drafts.len());
                verify_tokens.push(tok_0);
                verify_tokens.extend_from_slice(&drafts);

                let can_gpu_greedy_verify = active_sampling.temperature <= 0.0
                    && !active_sampling.has_penalties()
                    && active_sampling.banned_tokens.is_empty()
                    && !capture_trace
                    && !tap_enabled
                    && verify_tokens.len() <= 8;
                let gpu_sampled_verify_spec = (verify_tokens.len() <= 8)
                    .then(|| {
                        maybe_gpu_sample_spec(
                            can_gpu_greedy_verify,
                            mask_verify,
                            &active_sampling,
                            capture_trace,
                            tap_enabled,
                            generated.len() as u64,
                        )
                    })
                    .flatten();
                let eval_mode = if can_gpu_greedy_verify {
                    SplitVerifyMode::GpuGreedy
                } else if let Some(s_spec) = gpu_sampled_verify_spec {
                    SplitVerifyMode::GpuSampled(s_spec)
                } else {
                    SplitVerifyMode::FullLogits
                };
                let is_greedy_eval = matches!(eval_mode, SplitVerifyMode::GpuGreedy);

                let t_ver = Instant::now();
                let eval_out = {
                    let _gate = host.acquire_gate(priority);
                    host.with_runtime(|view| {
                        view.backend.bind_current_thread()?;
                        let spec = view.backend.as_speculative().ok_or_else(|| {
                            EngineError::Invalid("model lost speculative backend".to_string())
                        })?;
                        Ok(spec.split_verify_eval(
                            seq_slot,
                            &verify_tokens,
                            eval_mode,
                            &mut verify_logits_buf,
                            &mut verify_h_buf,
                        )?)
                    })?
                };
                let verify_ns = t_ver.elapsed().as_nanos() as u64;
                drop(_quantum_spec);

                let gpu_tokens_opt = match eval_out {
                    SplitVerifyEval::GpuTokens(g) => Some(g),
                    SplitVerifyEval::LogitsInBuf => None,
                };
                let gpu_fast_path = gpu_tokens_opt.is_some();

                let mut accepted_drafts = 0usize;
                let mut stopped = false;
                let mut need_replay_logits = false;
                let mut pending_rollback: Option<(usize, Vec<u32>)> = None;
                let mut step_gpu_attempts = 0u64;
                let mut step_gpu_fb_sentinel = 0u64;
                let mut step_gpu_fb_banned = 0u64;
                let mut step_gpu_fb_verify_replay = 0u64;

                let t_samp = Instant::now();
                for (idx, &draft_tok) in drafts.iter().enumerate() {
                    let (target, p_max) = if let Some(ref g_outs) = gpu_tokens_opt {
                        let g_pair = g_outs[idx];
                        step_gpu_attempts = step_gpu_attempts.saturating_add(1);
                        let mask_step = constraint.is_active();
                        if g_pair.0 == u32::MAX {
                            step_gpu_fb_sentinel = step_gpu_fb_sentinel.saturating_add(1);
                        } else if !active_sampling.banned_tokens.is_empty()
                            || persistent_banned_tokens.contains(&g_pair.0)
                        {
                            step_gpu_fb_banned = step_gpu_fb_banned.saturating_add(1);
                        }
                        let gpu_eligible = g_pair.0 != u32::MAX
                            && active_sampling.banned_tokens.is_empty()
                            && !persistent_banned_tokens.contains(&g_pair.0);
                        let fast_pair = if !mask_step {
                            gpu_eligible.then_some(g_pair)
                        } else if is_greedy_eval && gpu_eligible {
                            match constraint.check_gpu_token(g_pair.0)? {
                                GpuTokenConstraintCheck::Unconstrained
                                | GpuTokenConstraintCheck::Allowed => Some(g_pair),
                                GpuTokenConstraintCheck::ForceToken(ft)
                                    if valid_forced_token(
                                        ft,
                                        vocab_size,
                                        &active_sampling.banned_tokens,
                                        persistent_banned_tokens,
                                    ) =>
                                {
                                    Some((ft, 1.0))
                                }
                                GpuTokenConstraintCheck::Stop => {
                                    active_sampling.eos_fallback_token.map(|eos| (eos, 1.0))
                                }
                                GpuTokenConstraintCheck::ForceToken(_)
                                | GpuTokenConstraintCheck::NeedLogits => None,
                            }
                        } else {
                            constraint
                                .check_forced_token()?
                                .filter(|&ft| {
                                    valid_forced_token(
                                        ft,
                                        vocab_size,
                                        &active_sampling.banned_tokens,
                                        persistent_banned_tokens,
                                    )
                                })
                                .map(|ft| (ft, 1.0))
                        };

                        if let Some(pair) = fast_pair {
                            active_sampling.banned_tokens.clear();
                            pair
                        } else {
                            let row_opt = {
                                let _gate = host.acquire_gate(priority);
                                host.with_runtime(|view| {
                                    view.backend.bind_current_thread()?;
                                    let spec = view.backend.as_speculative().ok_or_else(|| {
                                        EngineError::Invalid(
                                            "model lost speculative backend".to_string(),
                                        )
                                    })?;
                                    Ok(spec.split_verify_read_logits_row(idx)?)
                                })?
                            };
                            let Some(mut row_logits) = row_opt else {
                                step_gpu_fb_verify_replay =
                                    step_gpu_fb_verify_replay.saturating_add(1);
                                need_replay_logits = true;
                                break;
                            };
                            for &bt in persistent_banned_tokens {
                                if let Some(slot) = row_logits.get_mut(bt as usize) {
                                    *slot = f32::NEG_INFINITY;
                                }
                            }
                            let pair = constraint.sample_from_logits(
                                &mut row_logits,
                                &context_tokens,
                                &active_sampling,
                                generated.len() as u64,
                            )?;
                            active_sampling.banned_tokens.clear();
                            pair
                        }
                    } else {
                        let forced = if constraint.is_active() {
                            constraint.check_forced_token()?.filter(|&ft| {
                                valid_forced_token(
                                    ft,
                                    vocab_size,
                                    &active_sampling.banned_tokens,
                                    persistent_banned_tokens,
                                )
                            })
                        } else {
                            None
                        };
                        if let Some(ft) = forced {
                            active_sampling.banned_tokens.clear();
                            (ft, 1.0)
                        } else {
                            let row =
                                &mut verify_logits_buf[idx * vocab_size..(idx + 1) * vocab_size];
                            for &bt in persistent_banned_tokens {
                                if let Some(slot) = row.get_mut(bt as usize) {
                                    *slot = f32::NEG_INFINITY;
                                }
                            }
                            let pair = constraint.sample_from_logits(
                                row,
                                &context_tokens,
                                &active_sampling,
                                generated.len() as u64,
                            )?;
                            active_sampling.banned_tokens.clear();
                            pair
                        }
                    };

                    if target == draft_tok {
                        accepted_drafts += 1;
                        let la = host.with_runtime(|view| {
                            Ok(observe_loop_breaker_step(
                                &mut loop_breaker,
                                draft_tok,
                                p_max,
                                &mut active_sampling,
                                view.loop_breaker_events,
                                view.loop_breaker_stats,
                            ))
                        })?;
                        generated.push(draft_tok);
                        context_tokens.push(draft_tok);
                        match on_token(StepTokenInfo {
                            step: generated.len() - 1,
                            token_id: draft_tok,
                            p_max,
                            loop_action: la,
                        })? {
                            TokenStepDecision::Stop => {
                                stopped = true;
                                break;
                            }
                            TokenStepDecision::RollbackAndInject {
                                rollback_tokens,
                                inject_tokens,
                            } => {
                                pending_rollback = Some((rollback_tokens, inject_tokens));
                                break;
                            }
                            TokenStepDecision::Continue => {}
                        }
                        if la == LoopAction::Terminate {
                            stopped = true;
                            break;
                        }
                        if generated.len() >= max_new_tokens {
                            hit_max_tokens = true;
                            stopped = true;
                            break;
                        }
                    } else {
                        pre_sampled = Some((target, p_max));
                        break;
                    }
                }
                let sample_ns = t_samp.elapsed().as_nanos() as u64;

                let bonus_fast: Option<(u32, f32)> =
                    if !stopped && pending_rollback.is_none() && accepted_drafts == drafts.len() {
                        let mask_bonus = constraint.is_active();
                        if let Some(ref g_outs) = gpu_tokens_opt {
                            let g_last = g_outs[accepted_drafts];
                            step_gpu_attempts = step_gpu_attempts.saturating_add(1);
                            if g_last.0 == u32::MAX {
                                step_gpu_fb_sentinel = step_gpu_fb_sentinel.saturating_add(1);
                            } else if !active_sampling.banned_tokens.is_empty()
                                || persistent_banned_tokens.contains(&g_last.0)
                            {
                                step_gpu_fb_banned = step_gpu_fb_banned.saturating_add(1);
                            }
                            let gpu_eligible = g_last.0 != u32::MAX
                                && active_sampling.banned_tokens.is_empty()
                                && !persistent_banned_tokens.contains(&g_last.0);
                            if !mask_bonus {
                                gpu_eligible.then_some(g_last)
                            } else if is_greedy_eval && gpu_eligible {
                                match constraint.check_gpu_token(g_last.0)? {
                                    GpuTokenConstraintCheck::Unconstrained
                                    | GpuTokenConstraintCheck::Allowed => Some(g_last),
                                    GpuTokenConstraintCheck::ForceToken(ft)
                                        if valid_forced_token(
                                            ft,
                                            vocab_size,
                                            &active_sampling.banned_tokens,
                                            persistent_banned_tokens,
                                        ) =>
                                    {
                                        Some((ft, 1.0))
                                    }
                                    GpuTokenConstraintCheck::Stop => {
                                        active_sampling.eos_fallback_token.map(|eos| (eos, 1.0))
                                    }
                                    GpuTokenConstraintCheck::ForceToken(_)
                                    | GpuTokenConstraintCheck::NeedLogits => None,
                                }
                            } else {
                                constraint
                                    .check_forced_token()?
                                    .filter(|&ft| {
                                        valid_forced_token(
                                            ft,
                                            vocab_size,
                                            &active_sampling.banned_tokens,
                                            persistent_banned_tokens,
                                        )
                                    })
                                    .map(|ft| (ft, 1.0))
                            }
                        } else if mask_bonus {
                            constraint
                                .check_forced_token()?
                                .filter(|&ft| {
                                    valid_forced_token(
                                        ft,
                                        vocab_size,
                                        &active_sampling.banned_tokens,
                                        persistent_banned_tokens,
                                    )
                                })
                                .map(|ft| (ft, 1.0))
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                if bonus_fast.is_some() {
                    active_sampling.banned_tokens.clear();
                }

                {
                    let _quantum_commit = host
                        .daemon()
                        .gpu_scheduler
                        .acquire_quantum(sched_cls.clone(), None)?;
                    let _gate = host.acquire_gate(priority);
                    host.with_runtime(|view| {
                        view.backend.bind_current_thread()?;
                        let abl4_h = view.abl4_hash;
                        let adapter_h = view.adapter_hash;
                        let accepted_slice = &verify_tokens[..=accepted_drafts];
                        let spec = view.backend.as_speculative().ok_or_else(|| {
                            EngineError::Invalid("model lost speculative backend".to_string())
                        })?;

                        if accepted_drafts == drafts.len() && !stopped && pending_rollback.is_none()
                        {
                            if let Some(pair) = bonus_fast {
                                pre_sampled = Some(pair);
                                last_logits.clear();
                            } else if gpu_tokens_opt.is_some() {
                                if let Some(row) =
                                    spec.split_verify_read_logits_row(accepted_drafts)?
                                {
                                    last_logits = row;
                                } else {
                                    step_gpu_fb_verify_replay =
                                        step_gpu_fb_verify_replay.saturating_add(1);
                                    need_replay_logits = true;
                                }
                            } else {
                                last_logits.clear();
                                last_logits.extend_from_slice(
                                    &verify_logits_buf[accepted_drafts * vocab_size
                                        ..(accepted_drafts + 1) * vocab_size],
                                );
                            }
                        }

                        view.gpu_sampler_stats.gpu_sampler_attempts = view
                            .gpu_sampler_stats
                            .gpu_sampler_attempts
                            .saturating_add(step_gpu_attempts);
                        view.gpu_sampler_stats.gpu_sampler_fallbacks_sentinel = view
                            .gpu_sampler_stats
                            .gpu_sampler_fallbacks_sentinel
                            .saturating_add(step_gpu_fb_sentinel);
                        view.gpu_sampler_stats.gpu_sampler_fallbacks_banned = view
                            .gpu_sampler_stats
                            .gpu_sampler_fallbacks_banned
                            .saturating_add(step_gpu_fb_banned);
                        view.gpu_sampler_stats.gpu_sampler_fallbacks_verify_replay = view
                            .gpu_sampler_stats
                            .gpu_sampler_fallbacks_verify_replay
                            .saturating_add(step_gpu_fb_verify_replay);

                        if used_lookup || (!used_mtp && !drafts.is_empty()) {
                            view.suffix_stats.draft_tokens = view
                                .suffix_stats
                                .draft_tokens
                                .saturating_add(drafts.len() as u64);
                            view.suffix_stats.accepted_tokens = view
                                .suffix_stats
                                .accepted_tokens
                                .saturating_add(accepted_drafts as u64);
                        } else if used_mtp {
                            let tail_drafts = drafts.len().saturating_sub(neural_draft_count);
                            if tail_drafts > 0 {
                                let _neural_accepted = accepted_drafts.min(neural_draft_count);
                                let tail_accepted =
                                    accepted_drafts.saturating_sub(neural_draft_count);
                                view.suffix_stats.draft_tokens = view
                                    .suffix_stats
                                    .draft_tokens
                                    .saturating_add(tail_drafts as u64);
                                view.suffix_stats.accepted_tokens = view
                                    .suffix_stats
                                    .accepted_tokens
                                    .saturating_add(tail_accepted as u64);
                            }
                        }

                        let commit_out = spec.split_verify_commit(
                            seq_slot,
                            &verify_tokens,
                            accepted_drafts,
                            sync_drafter,
                            need_replay_logits,
                            gpu_fast_path,
                            &verify_h_buf,
                        )?;
                        if let Some(rep_logits) = commit_out.replay_logits {
                            last_logits = rep_logits;
                        } else if accepted_drafts < drafts.len() {
                            last_logits.clear();
                        }

                        view.trackers[seq_slot]
                            .tokens
                            .extend_from_slice(accepted_slice);
                        view.trackers[seq_slot].abl4_hash = abl4_h;
                        view.trackers[seq_slot].adapter_hash = adapter_h;
                        for &tok in accepted_slice {
                            view.ngram_index.push(tok);
                        }

                        view.mtp_stats.spec_steps += 1;
                        view.mtp_stats.total_drafts += drafts.len() as u64;
                        view.mtp_stats.total_accepted += accepted_drafts as u64;
                        if used_mtp {
                            view.mtp_stats.neural_spec_steps += 1;
                            view.mtp_stats.neural_drafts += neural_draft_count as u64;
                            view.mtp_stats.neural_accepted +=
                                accepted_drafts.min(neural_draft_count) as u64;
                        }
                        if accepted_drafts == drafts.len() {
                            view.mtp_stats.full_accepts += 1;
                        } else {
                            view.mtp_stats.partial_replays += 1;
                        }
                        view.mtp_stats.draft_ns += draft_ns;
                        view.mtp_stats.verify_ns += verify_ns;
                        view.mtp_stats.replay_ns += commit_out.replay_ns;
                        view.mtp_stats.commit_ns += commit_out.commit_ns;
                        view.mtp_stats.sample_ns += sample_ns;

                        let total_step_ms = spec_t0.elapsed().as_secs_f64() * 1000.0;
                        let did_capture = view.backend.graph_capture_count() != caps_before;
                        if !did_capture {
                            let t_used = (1 + drafts.len()).min(8);
                            if used_mtp && neural_draft_count > 0 {
                                let n_cal = neural_draft_count.min(draft_confs.len());
                                chance_calib.observe(
                                    &draft_confs[..n_cal],
                                    (1 + n_cal).min(t_used),
                                    accepted_drafts.min(n_cal),
                                );
                            }
                            let async_tail_ms = if accepted_drafts < drafts.len() {
                                0.22
                            } else if accepted_drafts > 0 {
                                0.14
                            } else {
                                0.0
                            };
                            let ver_obs_ms =
                                ((verify_ns + commit_out.replay_ns) as f64) * 1e-6 + async_tail_ms;
                            let is_spike = ver_obs_ms > ver_ms_est[t_used] * 1.45;
                            let accept_ms = if is_spike {
                                ver_hi_streak[t_used] = ver_hi_streak[t_used].saturating_add(1);
                                ver_hi_streak[t_used] >= 2
                            } else {
                                ver_hi_streak[t_used] = 0;
                                true
                            };
                            if accept_ms {
                                if !ver_seen[t_used] {
                                    ver_ms_est[t_used] = ver_obs_ms;
                                    ver_seen[t_used] = true;
                                } else {
                                    ver_ms_est[t_used] =
                                        0.75 * ver_ms_est[t_used] + 0.25 * ver_obs_ms;
                                }
                                for j in 1..=8 {
                                    if j != t_used {
                                        let implied = (ver_ms_est[t_used]
                                            + (BASE_VER_MS[j] - BASE_VER_MS[t_used]))
                                            .max(1.0);
                                        if !ver_seen[j] {
                                            ver_ms_est[j] = implied;
                                        } else {
                                            ver_ms_est[j] = 0.90 * ver_ms_est[j] + 0.10 * implied;
                                        }
                                    }
                                }
                            }
                            r_ema_tok = 0.90 * r_ema_tok + 0.10 * ((1 + accepted_drafts) as f64);
                            r_ema_ms = 0.90 * r_ema_ms + 0.10 * total_step_ms;
                            if !used_mtp && !used_lookup {
                                req_utility_gate.record(
                                    (1 + accepted_drafts) as f64,
                                    total_step_ms,
                                    req_ema_d1,
                                );
                            }
                            *view.utility_gate = req_utility_gate;
                            *view.chance_calib = chance_calib.clone();
                        }
                        Ok(())
                    })?;
                }

                drop(_verify_guard);

                if let Some((rollback_tokens, inject_tokens)) = pending_rollback {
                    let rb = rollback_tokens.min(generated.len());
                    generated.truncate(generated.len() - rb);
                    context_tokens.truncate(context_tokens.len() - rb);
                    let keep_target = context_tokens.len();
                    context_tokens.extend_from_slice(&inject_tokens);
                    generated.extend_from_slice(&inject_tokens);
                    pre_sampled = None;
                    last_logits = match generic_resync_after_rollback(
                        host,
                        seq_slot,
                        priority,
                        populate_drafter_base,
                        keep_target,
                        &context_tokens,
                        &mut media_buf,
                        &req_image_hashes,
                        cancel,
                    ) {
                        Ok(l) => l,
                        Err(_e) if is_cancelled(cancel) => break,
                        Err(e) => return Err(e),
                    };
                    loop_breaker.reset();
                    continue;
                }

                if stopped {
                    break;
                }
                continue;
            }

            let spec_t0 = Instant::now();
            let max_k = spec_depth.min(remaining);
            let mut combined_banned = persistent_banned_tokens.to_vec();
            for &b in &active_sampling.banned_tokens {
                if !combined_banned.contains(&b) {
                    combined_banned.push(b);
                }
            }

            let _verify_guard = host.batch_coord().acquire_verify(seq_slot);
            let spec_step_res = {
                let _quantum = match host
                    .daemon()
                    .gpu_scheduler
                    .acquire_quantum(sched_cls.clone(), cancel_atomic_ref(cancel))
                {
                    Ok(q) => q,
                    Err(_e) if is_cancelled(cancel) => break,
                    Err(e) => return Err(e),
                };
                let _gate = host.acquire_gate(priority);
                host.with_runtime(|view| {
                    view.backend.bind_current_thread()?;
                    let abl4_h = view.abl4_hash;
                    let adapter_h = view.adapter_hash;
                    let spec = view.backend.as_speculative().ok_or_else(|| {
                        EngineError::Invalid("model lost speculative backend".to_string())
                    })?;
                    let t_dr = Instant::now();
                    let proposal = spec.draft_proposal(seq_slot, tok_0, max_k)?;
                    let draft_ns = t_dr.elapsed().as_nanos() as u64;

                    let drafted_count = match &proposal {
                        DraftProposal::Chain { tokens, .. } => tokens.len(),
                        DraftProposal::Tree { tokens, depths, .. } => {
                            if depths.first() == Some(&0) {
                                tokens.len().saturating_sub(1)
                            } else {
                                tokens.len()
                            }
                        }
                    };

                    if drafted_count == 0 {
                        let t_v = Instant::now();
                        let outcome = spec.verify_proposal(
                            seq_slot,
                            &proposal,
                            active_sampling.temperature,
                            active_sampling.top_p,
                            &combined_banned,
                        )?;
                        let verify_ns = t_v.elapsed().as_nanos() as u64;
                        view.trackers[seq_slot].tokens.push(tok_0);
                        view.trackers[seq_slot].abl4_hash = abl4_h;
                        view.trackers[seq_slot].adapter_hash = adapter_h;
                        view.ngram_index.push(tok_0);
                        view.mtp_stats.k0_steps += 1;
                        view.mtp_stats.single_decode_ns += verify_ns;
                        return Ok((0usize, outcome, draft_ns, verify_ns));
                    }

                    let t_v = Instant::now();
                    let outcome = spec.verify_proposal(
                        seq_slot,
                        &proposal,
                        active_sampling.temperature,
                        active_sampling.top_p,
                        &combined_banned,
                    )?;
                    let verify_ns = t_v.elapsed().as_nanos() as u64;
                    view.trackers[seq_slot].tokens.push(tok_0);
                    view.trackers[seq_slot]
                        .tokens
                        .extend_from_slice(&outcome.accepted_tokens);
                    view.trackers[seq_slot].abl4_hash = abl4_h;
                    view.trackers[seq_slot].adapter_hash = adapter_h;
                    view.ngram_index.push(tok_0);
                    for &tok in &outcome.accepted_tokens {
                        view.ngram_index.push(tok);
                    }

                    view.mtp_stats.spec_steps += 1;
                    view.mtp_stats.total_drafts += drafted_count as u64;
                    view.mtp_stats.total_accepted += outcome.accepted_tokens.len() as u64;
                    view.mtp_stats.neural_spec_steps += 1;
                    view.mtp_stats.neural_drafts += drafted_count as u64;
                    view.mtp_stats.neural_accepted += outcome.accepted_tokens.len() as u64;
                    if outcome.accepted_tokens.len() >= drafted_count {
                        view.mtp_stats.full_accepts += 1;
                    } else {
                        view.mtp_stats.partial_replays += 1;
                    }
                    view.mtp_stats.draft_ns += draft_ns;
                    view.mtp_stats.verify_ns += verify_ns;

                    Ok((drafted_count, outcome, draft_ns, verify_ns))
                })?
            };
            drop(_verify_guard);

            let (drafted_count, outcome, _draft_ns, verify_ns) = spec_step_res;
            let total_step_ms = spec_t0.elapsed().as_secs_f64() * 1000.0;
            if drafted_count == 0 {
                if total_step_ms > 0.0 {
                    req_ema_d1 = if req_ema_d1 <= 0.0 {
                        total_step_ms
                    } else {
                        0.85 * req_ema_d1 + 0.15 * total_step_ms
                    };
                    update_ver_ms_curve(&mut ver_ms, 1, total_step_ms);
                }
                let _ = host.with_runtime(|view| {
                    req_utility_gate.record_k0_step();
                    *view.utility_gate = req_utility_gate;
                    Ok(())
                });
                let pm = outcome.p_max_values.first().copied().unwrap_or(1.0);
                pre_sampled = Some((outcome.bonus_token, pm));
                continue;
            }

            update_ver_ms_curve(&mut ver_ms, 1 + drafted_count, (verify_ns as f64) * 1e-6);
            let _ = host.with_runtime(|view| {
                req_utility_gate.record(
                    (1 + outcome.accepted_tokens.len()) as f64,
                    total_step_ms,
                    req_ema_d1,
                );
                *view.utility_gate = req_utility_gate;
                Ok(())
            });

            let mut stopped = false;
            let mut pending_rollback: Option<(usize, Vec<u32>)> = None;
            let mut hit_burst_stop_at: Option<usize> = None;

            for (idx, &dtok) in outcome.accepted_tokens.iter().enumerate() {
                if burst_stop.contains(&dtok) {
                    hit_burst_stop_at = Some(idx);
                }
                let pm = outcome.p_max_values.get(idx).copied().unwrap_or(1.0);
                let la = host.with_runtime(|view| {
                    Ok(observe_loop_breaker_step(
                        &mut loop_breaker,
                        dtok,
                        pm,
                        &mut active_sampling,
                        view.loop_breaker_events,
                        view.loop_breaker_stats,
                    ))
                })?;
                generated.push(dtok);
                context_tokens.push(dtok);
                match on_token(StepTokenInfo {
                    step: generated.len() - 1,
                    token_id: dtok,
                    p_max: pm,
                    loop_action: la,
                })? {
                    TokenStepDecision::Stop => {
                        stopped = true;
                        break;
                    }
                    TokenStepDecision::RollbackAndInject {
                        rollback_tokens,
                        inject_tokens,
                    } => {
                        pending_rollback = Some((rollback_tokens, inject_tokens));
                        break;
                    }
                    TokenStepDecision::Continue => {}
                }
                if la == LoopAction::Terminate {
                    stopped = true;
                    break;
                }
                if generated.len() >= max_new_tokens {
                    hit_max_tokens = true;
                    stopped = true;
                    break;
                }
                if hit_burst_stop_at.is_some() {
                    break;
                }
            }

            if let Some((rollback_tokens, inject_tokens)) = pending_rollback {
                let rb = rollback_tokens.min(generated.len());
                generated.truncate(generated.len() - rb);
                context_tokens.truncate(context_tokens.len() - rb);
                let keep_target = context_tokens.len();
                context_tokens.extend_from_slice(&inject_tokens);
                generated.extend_from_slice(&inject_tokens);
                pre_sampled = None;
                last_logits = match generic_resync_after_rollback(
                    host,
                    seq_slot,
                    priority,
                    populate_drafter_base,
                    keep_target,
                    &context_tokens,
                    &mut media_buf,
                    &req_image_hashes,
                    cancel,
                ) {
                    Ok(l) => l,
                    Err(_e) if is_cancelled(cancel) => break,
                    Err(e) => return Err(e),
                };
                loop_breaker.reset();
                continue;
            }

            if stopped {
                let _ = host.with_runtime(|view| {
                    if view.backend.seq_len(seq_slot) > context_tokens.len()
                        && view
                            .backend
                            .rewind_seq(seq_slot, context_tokens.len())
                            .unwrap_or(false)
                    {
                        view.trackers[seq_slot].truncate(context_tokens.len());
                    }
                    Ok(())
                });
                break;
            }

            if hit_burst_stop_at.is_some()
                || constraint.is_active()
                || !active_sampling.banned_tokens.is_empty()
            {
                let target_ctx = context_tokens.len();
                let rewound_for_logits = {
                    let _quantum = match host
                        .daemon()
                        .gpu_scheduler
                        .acquire_quantum(sched_cls.clone(), cancel_atomic_ref(cancel))
                    {
                        Ok(q) => q,
                        Err(_e) if is_cancelled(cancel) => break,
                        Err(e) => return Err(e),
                    };
                    let _gate = host.acquire_gate(priority);
                    host.with_runtime(|view| {
                        view.backend.bind_current_thread()?;
                        if target_ctx > 0
                            && view
                                .backend
                                .rewind_seq(seq_slot, target_ctx - 1)
                                .unwrap_or(false)
                        {
                            view.trackers[seq_slot].truncate(target_ctx - 1);
                            let last_t = context_tokens[target_ctx - 1];
                            let step = view.backend.decode_one(seq_slot, last_t, true)?;
                            view.trackers[seq_slot].tokens.push(last_t);
                            return Ok(Some(step.logits_f32.unwrap_or_default()));
                        }
                        Ok(None)
                    })?
                };
                if let Some(fresh_logits) = rewound_for_logits {
                    last_logits = fresh_logits;
                    pre_sampled = None;
                } else {
                    last_logits = match generic_resync_after_rollback(
                        host,
                        seq_slot,
                        priority,
                        populate_drafter_base,
                        target_ctx.saturating_sub(1),
                        &context_tokens,
                        &mut media_buf,
                        &req_image_hashes,
                        cancel,
                    ) {
                        Ok(l) => l,
                        Err(_e) if is_cancelled(cancel) => break,
                        Err(e) => return Err(e),
                    };
                    pre_sampled = None;
                }
                continue;
            }

            let bonus_pm = outcome
                .p_max_values
                .get(outcome.accepted_tokens.len())
                .or_else(|| outcome.p_max_values.last())
                .copied()
                .unwrap_or(1.0);
            pre_sampled = Some((outcome.bonus_token, bonus_pm));
        }
        Ok(())
    })();

    let decode_ns = t_decode_start.elapsed().as_nanos() as u64;

    let (expert_hit_pct, mtp_accepted, mtp_drafts, batch_size) = {
        let _quantum = host.daemon().gpu_scheduler.acquire_quantum(
            SchedulerClass::Interactive {
                model_id: host.model_id().to_string(),
            },
            None,
        )?;
        let owned_slot = slot_lease.as_ref().map(|l| l.slot);
        let _gate = host.acquire_gate(RequestPriority::Interactive);
        let metrics = host.with_runtime(|mut view| {
            let _ = view.backend.bind_current_thread();
            let hashes_unchanged =
                view.abl4_hash == prefill_abl4_hash && view.adapter_hash == prefill_adapter_hash;
            if decode_res.is_err() {
                if let Some(s) = owned_slot {
                    let _ = view.backend.reset_seq(s);
                    view.trackers[s] = SeqSlotTracker::default();
                }
            } else if let Some(s) = owned_slot {
                host.retain_on_complete(
                    &mut view,
                    s,
                    prompt_tokens.len(),
                    hashes_unchanged,
                    capture_trace,
                    true,
                );
                let cur_len = view.backend.seq_len(s);
                let min_park_toks = host
                    .post_decode_park_min_tokens(page_tokens)
                    .max(page_tokens);
                if hashes_unchanged
                    && !capture_trace
                    && !view.tap_enabled
                    && !host.batch_coord().any_other_slot_busy(s)
                    && page_tokens > 0
                    && view.trackers[s].tokens.len() >= min_park_toks
                    && cur_len >= min_park_toks
                    && let Some(store) = view.v3_store
                {
                    let park_check = view.backend.as_prefix_parkable().map(|p| {
                        (
                            p.align_rewind_on_park(),
                            p.parkable_len_le(s, cur_len.min(view.trackers[s].tokens.len())),
                        )
                    });
                    if let Some((align_rewind, Some(p_pos))) = park_check
                        && (!align_rewind || cur_len.is_multiple_of(page_tokens))
                        && p_pos >= min_park_toks
                        && !view.trackers[s]
                            .image_hashes
                            .iter()
                            .any(|&(st, en, _)| st < p_pos && p_pos < en)
                        && let Err(e) = park_backend_slot_v3(
                            view.backend,
                            &mut view.trackers[s],
                            store,
                            s,
                            false,
                        )
                    {
                        log_warn("park", &format!("post-decode slot={s} park failed: {e}"));
                    }
                }
            }

            let hit_pct = if let (Some((dh0, dm0)), Some((dh1, dm1))) =
                (start_dec_exp, view.backend.expert_cache_decode_stats())
                && (dh1.saturating_sub(dh0) + dm1.saturating_sub(dm0)) > 0
            {
                let dh = dh1.saturating_sub(dh0);
                let dm = dm1.saturating_sub(dm0);
                (dh as f64 / (dh + dm) as f64 * 100.0) as f32
            } else {
                let (eh1, em1) = view.backend.expert_cache_stats();
                let dh = eh1.saturating_sub(start_exp_hits);
                let dm = em1.saturating_sub(start_exp_misses);
                if dh + dm > 0 {
                    (dh as f64 / (dh + dm) as f64 * 100.0) as f32
                } else {
                    100.0
                }
            };
            let ma = view.mtp_stats.total_accepted.saturating_sub(start_mtp_acc);
            let md = view.mtp_stats.total_drafts.saturating_sub(start_mtp_drafts);
            let bs = if max_batch_seen >= 2 {
                max_batch_seen
            } else if *view.b2_batches_executed > start_b2 {
                2
            } else {
                1
            };
            Ok((hit_pct, ma, md, bs))
        })?;

        let mut protected = host.batch_coord().slot_busy_flags();
        if let Some(s) = owned_slot
            && s < protected.len()
        {
            protected[s] = true;
        }
        let finished_slot = owned_slot.unwrap_or(usize::MAX);
        host.finish_vram_quota(finished_slot, &protected);
        metrics
    };
    drop(slot_lease);

    decode_res?;
    Ok(RunResult {
        prompt_tokens: prompt_tokens.len(),
        cached_tokens: matched_len,
        generated_tokens: generated,
        trace: captured_trace,
        ttft_ns,
        decode_ns,
        hit_max_tokens,
        expert_hit_pct,
        mtp_accepted,
        mtp_drafts,
        batch_size,
    })
}

macro_rules! impl_engine_host_common {
    ($protect_mode:ident) => {
        fn model_id(&self) -> &str {
            &self.0.model_config.model_id
        }
        fn daemon(&self) -> &Arc<DaemonRuntime> {
            &self.0.daemon
        }
        fn batch_coord(&self) -> &BatchCoordinator {
            &self.0.batch_coord
        }
        fn policy(&self) -> PolicyConfig {
            self.0.policy.clone()
        }
        fn acquire_gate(&self, priority: RequestPriority) -> PriorityLease<'_> {
            self.0.gate.acquire(priority)
        }
        fn prefill_active_for(&self, priority: RequestPriority) -> bool {
            self.0.gate.prefill_active_for(priority)
        }
        fn acquire_prefill_turn(
            &self,
            priority: RequestPriority,
            remaining_tokens: usize,
            cancel: Option<&AtomicBool>,
            should_yield_bg: &dyn Fn() -> bool,
        ) -> PrefillTurnOutcome<'_> {
            self.0.gate.acquire_prefill_turn_with_tokens(
                priority,
                remaining_tokens,
                cancel,
                should_yield_bg,
            )
        }
        fn register_incoming_short_prefill(&self, tokens: usize) -> IncomingShortPrefillGuard<'_> {
            self.0.gate.register_incoming_short_prefill(tokens)
        }
        fn has_shorter_prefill_waiter(
            &self,
            priority: RequestPriority,
            my_remaining_tokens: usize,
        ) -> bool {
            self.0
                .gate
                .has_shorter_prefill_waiter(priority, my_remaining_tokens)
        }
        fn has_other_prefill_pending(&self) -> bool {
            self.0.gate.has_other_prefill_pending()
        }
        fn has_any_prefill_pending(&self) -> bool {
            self.0.gate.has_any_prefill_pending()
        }
        fn should_yield_prefill(&self, priority: RequestPriority) -> bool {
            self.0.gate.should_yield_prefill(priority)
        }
        fn wait_while_prefill_active(
            &self,
            priority: RequestPriority,
            cancel: Option<&AtomicBool>,
            should_wake: &dyn Fn() -> bool,
        ) {
            self.0
                .gate
                .wait_while_prefill_active(priority, cancel, should_wake);
        }
        fn should_yield_bg(&self, priority: RequestPriority) -> bool {
            self.0.gate.should_yield(priority)
                || (priority == RequestPriority::Background
                    && self.0.daemon.gpu_scheduler.should_yield_background())
        }
        fn wait_no_interactive(&self, cancel: Option<&AtomicBool>) {
            self.0.gate.wait_until_no_interactive(cancel);
            self.0
                .daemon
                .gpu_scheduler
                .wait_until_no_interactive_or_aux(cancel);
        }
        impl_engine_host_common!(@vram $protect_mode);
    };
    (@vram cpu) => {
        fn poll_vram_pressure(&self, _protected_slots: &[bool], _priority: RequestPriority) {}
        fn finish_vram_quota(&self, _finished_slot: usize, _protected_slots: &[bool]) {}
    };
    (@vram clear) => {
        fn poll_vram_pressure(&self, protected_slots: &[bool], priority: RequestPriority) {
            self.0
                .poll_pending_vram_if_needed(protected_slots, priority);
        }
        fn finish_vram_quota(&self, finished_slot: usize, protected_slots: &[bool]) {
            let mut eff = protected_slots.to_vec();
            if finished_slot < eff.len() {
                eff[finished_slot] = false;
            }
            let mut guard = self.0.inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Err(e) = guard.bind_ctx() {
                log_warn("vram", &format!("finish_vram_quota bind_ctx failed: {e}"));
            }
            guard.update_vram_peak();
            guard.apply_pending_vram_pressure(&eff, &self.0.pending_vram, &self.0.daemon);
            if let Err(e) = guard.enforce_vram_quota(&eff) {
                log_warn("vram", &format!("finish_vram_quota enforce failed: {e}"));
            }
        }
    };
    (@vram keep) => {
        fn poll_vram_pressure(&self, protected_slots: &[bool], priority: RequestPriority) {
            self.0
                .poll_pending_vram_if_needed(protected_slots, priority);
        }
        fn finish_vram_quota(&self, _finished_slot: usize, protected_slots: &[bool]) {
            let mut guard = self.0.inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Err(e) = guard.bind_ctx() {
                log_warn("vram", &format!("finish_vram_quota bind_ctx failed: {e}"));
            }
            guard.update_vram_peak();
            guard.apply_pending_vram_pressure(protected_slots, &self.0.pending_vram, &self.0.daemon);
            if let Err(e) = guard.enforce_vram_quota(protected_slots) {
                log_warn("vram", &format!("finish_vram_quota enforce failed: {e}"));
            }
        }
    };
}

macro_rules! impl_gpu_with_runtime {
    ($model:ty, $variant:ident) => {
        fn with_runtime<R>(
            &self,
            f: impl FnOnce(BackendRuntimeView<'_, $model>) -> Result<R, EngineError>,
        ) -> Result<R, EngineError> {
            let mut guard = self.0.inner.lock().unwrap_or_else(|e| e.into_inner());
            let inner = &mut *guard;
            if !inner
                .model_resident
                .load(std::sync::atomic::Ordering::Acquire)
            {
                inner.ensure_loaded()?;
            }
            let abl4_hash = inner.abl4_hash;
            let adapter_hash = inner.adapter_hash;
            let tap_enabled = inner.debug_taps.enabled;
            let debug_taps = inner.debug_taps.clone();
            let burst_stop_tokens = inner.paired_burst_stop_tokens.clone();
            let Some(crate::engine::ActiveModelContext::Gpu(ref mut gpu)) = inner.active else {
                return Err(EngineError::Invalid("gpu context is released".to_string()));
            };
            let LoadedModel::$variant(ref mut rt) = gpu.loaded else {
                return Err(EngineError::Invalid("unexpected model variant".to_string()));
            };
            let res = f(BackendRuntimeView {
                backend: &mut rt.model,
                trackers: &mut rt.slots.seq_trackers,
                v3_store: rt.slots.v3_store.as_ref(),
                mtp_stats: &mut rt.slots.mtp_stats,
                b2_batches_executed: &mut rt.slots.b2_batches_executed,
                ema_decode1_ms: &mut rt.slots.ema_decode1_ms,
                paired_ema_p: &mut rt.slots.paired_ema_p,
                chance_calib: &mut rt.slots.chance_calib,
                ngram_index: &mut inner.ngram_index,
                abl4_hash,
                adapter_hash,
                tap_enabled,
                debug_taps,
                burst_stop_tokens,
                loop_breaker_events: &mut inner.loop_breaker_events,
                loop_breaker_stats: &mut inner.loop_breaker_stats,
                gpu_sampler_stats: &mut inner.gpu_sampler_stats,
                suffix_stats: &mut inner.suffix_stats,
                utility_gate: &mut inner.utility_gate,
            });
            inner.update_vram_peak();
            res
        }
    };
}

pub(crate) struct CpuDenseGqaHost<'a>(pub(crate) &'a CalderaEngine);

impl BackendSlotHost<CpuDenseGqaBackend> for CpuDenseGqaHost<'_> {
    impl_engine_host_common!(cpu);

    fn prefill_quantum_tokens(&self) -> usize {
        32
    }

    fn prefill_max_solo_chunk_tokens(&self) -> usize {
        64
    }

    fn with_runtime<R>(
        &self,
        f: impl FnOnce(BackendRuntimeView<'_, CpuDenseGqaBackend>) -> Result<R, EngineError>,
    ) -> Result<R, EngineError> {
        let mut guard = self.0.inner.lock().unwrap_or_else(|e| e.into_inner());
        let inner = &mut *guard;
        if !inner
            .model_resident
            .load(std::sync::atomic::Ordering::Acquire)
        {
            inner.ensure_loaded()?;
        }
        let abl4_hash = inner.abl4_hash;
        let adapter_hash = inner.adapter_hash;
        let tap_enabled = inner.debug_taps.enabled;
        let debug_taps = inner.debug_taps.clone();
        let burst_stop_tokens = inner.paired_burst_stop_tokens.clone();
        let Some(LoadedModel::CpuDenseGqa(cpu)) = inner.active.as_mut().map(|a| match a {
            crate::engine::ActiveModelContext::Gpu(g) => &mut g.loaded,
            crate::engine::ActiveModelContext::Cpu(c) => c,
        }) else {
            return Err(EngineError::Invalid(
                "cpu model context is released".to_string(),
            ));
        };
        f(BackendRuntimeView {
            backend: &mut cpu.model,
            trackers: &mut cpu.slots.seq_trackers,
            v3_store: cpu.slots.v3_store.as_ref(),
            mtp_stats: &mut cpu.slots.mtp_stats,
            b2_batches_executed: &mut cpu.slots.b2_batches_executed,
            ema_decode1_ms: &mut cpu.slots.ema_decode1_ms,
            paired_ema_p: &mut cpu.slots.paired_ema_p,
            chance_calib: &mut cpu.slots.chance_calib,
            ngram_index: &mut inner.ngram_index,
            abl4_hash,
            adapter_hash,
            tap_enabled,
            debug_taps,
            burst_stop_tokens,
            loop_breaker_events: &mut inner.loop_breaker_events,
            loop_breaker_stats: &mut inner.loop_breaker_stats,
            gpu_sampler_stats: &mut inner.gpu_sampler_stats,
            suffix_stats: &mut inner.suffix_stats,
            utility_gate: &mut inner.utility_gate,
        })
    }

    fn retain_on_complete(
        &self,
        view: &mut BackendRuntimeView<'_, CpuDenseGqaBackend>,
        seq_slot: usize,
        _prompt_len: usize,
        hashes_unchanged: bool,
        capture_trace: bool,
        decode_ok: bool,
    ) {
        if decode_ok && hashes_unchanged && !capture_trace && !view.tap_enabled {
            let cur = view.backend.seq_len(seq_slot);
            view.trackers[seq_slot].truncate(cur);
            return;
        }
        let _ = view.backend.reset_seq(seq_slot);
        view.trackers[seq_slot] = SeqSlotTracker::default();
    }
}

pub(crate) struct DenseGqaHost<'a>(pub(crate) &'a CalderaEngine);

impl BackendSlotHost<DenseGqaModel> for DenseGqaHost<'_> {
    impl_engine_host_common!(clear);
    impl_gpu_with_runtime!(DenseGqaModel, DenseGqa);

    fn effective_spec_depth(&self, policy_spec_depth: usize, max_draft_depth: usize) -> usize {
        if policy_spec_depth == 3 && max_draft_depth > 3 {
            max_draft_depth
        } else {
            policy_spec_depth.min(max_draft_depth)
        }
    }

    fn prefill_trace_override(
        &self,
        view: &mut BackendRuntimeView<'_, DenseGqaModel>,
        seq_slot: usize,
        prompt_tokens: &[u32],
        _matched_len: usize,
        _media: &[EncodedMediaSpan],
        capture_trace: bool,
    ) -> Option<Result<(ForwardStepOutput, Option<CapturedTrace>), EngineError>> {
        let run =
            (|| -> Result<(ForwardStepOutput, Option<CapturedTrace>), EngineError> {
                view.backend.reset_seq(seq_slot)?;
                let rt = Arc::clone(view.backend.runtime());
                let sm89 = view.backend.sm89_kernels().map(Arc::clone);
                let kernels = view.backend.kernels().map(Arc::clone);
                let gemm = Arc::clone(view.backend.gemm().ok_or_else(|| {
                    EngineError::Invalid("DenseGqa missing gemm backend".to_string())
                })?);
                let cfg = view.backend.config().clone();
                let kv_slot =
                    view.backend.topology().kv_slots.first().ok_or_else(|| {
                        EngineError::Invalid("DenseGqa missing kv slot".to_string())
                    })?;
                let page_tokens = kv_slot.page_tokens.max(1);
                let page_bytes = kv_slot.page_bytes()? / 2;
                let pages_per_layer = prompt_tokens.len().div_ceil(page_tokens).max(1);
                let total_pages = pages_per_layer * cfg.num_layers.max(1);
                let half_bytes = (total_pages * page_bytes).max(65536);
                let kv_tmp = GpuBuffer::alloc(&rt, half_bytes * 2)?;
                let k_base = kv_tmp.dev_ptr();
                let v_base = k_base + half_bytes as u64;
                let mut layer_tables = Vec::with_capacity(cfg.num_layers);
                for l in 0..cfg.num_layers {
                    let mut bt = Vec::with_capacity(pages_per_layer);
                    for p in 0..pages_per_layer {
                        bt.push((l * pages_per_layer + p) as u32);
                    }
                    layer_tables.push(bt);
                }
                let max_chunk = if cfg.hidden_size >= 2048 { 128 } else { 256 };
                let scratch = DenseGqaScratch::alloc(
                    &rt,
                    &cfg,
                    view.backend.compute_dtype(),
                    max_chunk,
                    pages_per_layer,
                )?;
                let mut tap = build_tap_from_settings(&view.debug_taps, capture_trace);
                let fwd = if let Some(ref sm89_k) = sm89 {
                    view.backend.forward_tokens_sm89(
                        &rt,
                        sm89_k,
                        &gemm,
                        &scratch,
                        prompt_tokens,
                        0,
                        k_base,
                        v_base,
                        &layer_tables,
                        page_tokens,
                        cfg.kv_dtype,
                        &mut tap,
                    )?
                } else {
                    let kl = kernels.as_ref().ok_or_else(|| {
                        EngineError::Invalid("DenseGqa missing kernel library".to_string())
                    })?;
                    view.backend.forward_tokens(
                        &rt,
                        kl,
                        &gemm,
                        &scratch,
                        prompt_tokens,
                        0,
                        k_base,
                        v_base,
                        &layer_tables,
                        page_tokens,
                        cfg.kv_dtype,
                        &mut tap,
                    )?
                };
                drop(scratch);
                drop(kv_tmp);
                let step = view.backend.prefill_chunk(seq_slot, prompt_tokens, &[])?;
                let trace = CapturedTrace {
                    model_id: cfg.model_id,
                    prompt_tokens: prompt_tokens.to_vec(),
                    hidden_size: cfg.hidden_size as u32,
                    vocab_size: cfg.vocab_size as u32,
                    layers: fwd.layers,
                    final_logits: fwd.logits.clone(),
                };
                let (argmax_token, p_max) = compute_argmax_and_pmax(&fwd.logits, &[]);
                Ok((
                    ForwardStepOutput {
                        logits_f32: Some(step.logits_f32.unwrap_or(fwd.logits)),
                        argmax_token,
                        p_max,
                        expert_hits: 0,
                        expert_misses: 0,
                    },
                    Some(trace),
                ))
            })();
        Some(run)
    }

    fn retain_on_complete(
        &self,
        view: &mut BackendRuntimeView<'_, DenseGqaModel>,
        seq_slot: usize,
        prompt_len: usize,
        hashes_unchanged: bool,
        capture_trace: bool,
        decode_ok: bool,
    ) {
        let page_tokens = view
            .backend
            .topology()
            .kv_slots
            .first()
            .map_or(1, |s| s.page_tokens.max(1));
        let full_pages = prompt_len / page_tokens;
        if decode_ok && hashes_unchanged && !capture_trace && !view.tap_enabled && full_pages > 0 {
            let keep_toks = full_pages * page_tokens;
            if view
                .backend
                .rewind_seq(seq_slot, keep_toks)
                .unwrap_or(false)
            {
                view.trackers[seq_slot].truncate(keep_toks);
                return;
            }
        }
        let _ = view.backend.reset_seq(seq_slot);
        view.trackers[seq_slot] = SeqSlotTracker::default();
    }
}

pub(crate) struct HybridMoeHost<'a>(pub(crate) &'a CalderaEngine);

impl BackendSlotHost<HybridMoeGgufModel> for HybridMoeHost<'_> {
    impl_engine_host_common!(keep);
    impl_gpu_with_runtime!(HybridMoeGgufModel, HybridMoe);

    fn retain_on_complete(
        &self,
        view: &mut BackendRuntimeView<'_, HybridMoeGgufModel>,
        seq_slot: usize,
        _prompt_len: usize,
        hashes_unchanged: bool,
        capture_trace: bool,
        decode_ok: bool,
    ) {
        if decode_ok && hashes_unchanged && !capture_trace && !view.tap_enabled {
            let cur = view.backend.seq_len(seq_slot);
            view.trackers[seq_slot].truncate(cur);
            return;
        }
        let _ = view.backend.reset_seq(seq_slot);
        view.trackers[seq_slot] = SeqSlotTracker::default();
    }
}

pub(crate) struct DeepSeekV4Host<'a>(pub(crate) &'a CalderaEngine);

impl BackendSlotHost<DeepSeekV4Model> for DeepSeekV4Host<'_> {
    impl_engine_host_common!(keep);
    impl_gpu_with_runtime!(DeepSeekV4Model, DeepSeekV4);

    fn interactive_pair_window(&self) -> Duration {
        Duration::from_millis(25)
    }

    fn prefill_quantum_tokens(&self) -> usize {
        caldera_models::deepseek_v4::forward::DS41_MAX_PREFILL_CHUNK
    }

    fn prefill_max_solo_chunk_tokens(&self) -> usize {
        caldera_models::deepseek_v4::forward::DS41_MAX_PREFILL_CHUNK
    }

    fn min_utility_ratio(&self) -> f64 {
        0.60
    }

    fn effective_spec_depth(&self, policy_spec_depth: usize, max_draft_depth: usize) -> usize {
        if policy_spec_depth == 3 && max_draft_depth > 3 {
            max_draft_depth
        } else {
            policy_spec_depth.min(max_draft_depth)
        }
    }

    fn prefill_trace_override(
        &self,
        view: &mut BackendRuntimeView<'_, DeepSeekV4Model>,
        seq_slot: usize,
        prompt_tokens: &[u32],
        matched_len: usize,
        media: &[EncodedMediaSpan],
        capture_trace: bool,
    ) -> Option<Result<(ForwardStepOutput, Option<CapturedTrace>), EngineError>> {
        let mut tap = build_tap_from_settings(&view.debug_taps, capture_trace);
        let run = (|| -> Result<(ForwardStepOutput, Option<CapturedTrace>), EngineError> {
            let suffix = &prompt_tokens[matched_len..];
            if matched_len == 0 {
                view.backend.reset_seq(seq_slot)?;
            }
            let out = view
                .backend
                .forward_with_tap(seq_slot, suffix, media, &mut tap)?;
            let n = suffix.len();
            let v = view.backend.meta().vocab_size;
            let final_logits = out.logits[(n - 1) * v..n * v].to_vec();
            let trace = CapturedTrace {
                model_id: view.backend.topology().model_id.clone(),
                prompt_tokens: prompt_tokens.to_vec(),
                hidden_size: view.backend.meta().hidden_size as u32,
                vocab_size: v as u32,
                layers: out.layers,
                final_logits: final_logits.clone(),
            };
            Ok((
                ForwardStepOutput {
                    logits_f32: Some(final_logits),
                    argmax_token: out.argmax_token,
                    p_max: out.p_max,
                    expert_hits: out.expert_hits,
                    expert_misses: out.expert_misses,
                },
                Some(trace),
            ))
        })();
        Some(run)
    }

    fn exec_paired_spec_b2(
        &self,
        view: &mut BackendRuntimeView<'_, DeepSeekV4Model>,
        slot_a: usize,
        tok_a: u32,
        k_a: usize,
        banned_a: &[u32],
        slot_b: usize,
        tok_b: u32,
        k_b: usize,
        banned_b: &[u32],
    ) -> Option<Result<(DecodeStepOut, DecodeStepOut), EngineError>> {
        if slot_a == slot_b || !view.backend.has_neural_drafter() {
            return None;
        }
        let run = (|| -> Result<(DecodeStepOut, DecodeStepOut), EngineError> {
            let t_pair = Instant::now();
            let max_a = k_a.min(3) + 1;
            let max_b = k_b.min(3) + 1;
            let (step_a, step_b) = view.backend.speculative_pair_b2_greedy_with_stops(
                slot_a,
                tok_a,
                max_a,
                banned_a,
                &view.burst_stop_tokens,
                slot_b,
                tok_b,
                max_b,
                banned_b,
                &view.burst_stop_tokens,
            )?;
            let n_a = step_a.emitted_tokens.len();
            let n_b = step_b.emitted_tokens.len();
            if n_a == 0 || n_b == 0 {
                return Err(EngineError::Invalid(
                    "DeepSeek-V4 paired speculative step emitted no tokens".to_string(),
                ));
            }
            view.trackers[slot_a].tokens.push(tok_a);
            view.trackers[slot_a]
                .tokens
                .extend_from_slice(&step_a.emitted_tokens[..n_a - 1]);
            view.trackers[slot_a].abl4_hash = view.abl4_hash;
            view.trackers[slot_a].adapter_hash = view.adapter_hash;
            view.trackers[slot_b].tokens.push(tok_b);
            view.trackers[slot_b]
                .tokens
                .extend_from_slice(&step_b.emitted_tokens[..n_b - 1]);
            view.trackers[slot_b].abl4_hash = view.abl4_hash;
            view.trackers[slot_b].adapter_hash = view.adapter_hash;

            view.ngram_index.push(tok_a);
            for &t in &step_a.emitted_tokens[..n_a - 1] {
                view.ngram_index.push(t);
            }
            view.ngram_index.push(tok_b);
            for &t in &step_b.emitted_tokens[..n_b - 1] {
                view.ngram_index.push(t);
            }

            for st in [&step_a, &step_b] {
                view.mtp_stats.spec_steps += 1;
                view.mtp_stats.total_drafts += st.drafted_count as u64;
                view.mtp_stats.total_accepted += st.accepted_draft_count as u64;
                view.mtp_stats.neural_spec_steps += 1;
                view.mtp_stats.neural_drafts += st.drafted_count as u64;
                view.mtp_stats.neural_accepted += st.accepted_draft_count as u64;
                if st.drafted_count > 0 && st.accepted_draft_count == st.drafted_count {
                    view.mtp_stats.full_accepts += 1;
                } else if st.drafted_count > 0 {
                    view.mtp_stats.partial_replays += 1;
                }
            }
            view.mtp_stats.verify_ns += t_pair.elapsed().as_nanos() as u64;
            *view.b2_batches_executed += 1;

            let out_a = DecodeStepOut::GreedyBurst {
                extra_tokens: step_a.emitted_tokens[..n_a - 1]
                    .iter()
                    .enumerate()
                    .map(|(i, &t)| (t, step_a.emitted_pmax.get(i).copied().unwrap_or(1.0)))
                    .collect(),
                next: Box::new(DecodeStepOut::Greedy(
                    step_a.next_anchor,
                    step_a.emitted_pmax.get(n_a - 1).copied().unwrap_or(1.0),
                )),
            };
            let out_b = DecodeStepOut::GreedyBurst {
                extra_tokens: step_b.emitted_tokens[..n_b - 1]
                    .iter()
                    .enumerate()
                    .map(|(i, &t)| (t, step_b.emitted_pmax.get(i).copied().unwrap_or(1.0)))
                    .collect(),
                next: Box::new(DecodeStepOut::Greedy(
                    step_b.next_anchor,
                    step_b.emitted_pmax.get(n_b - 1).copied().unwrap_or(1.0),
                )),
            };
            Ok((out_a, out_b))
        })();
        Some(run)
    }

    fn retain_on_complete(
        &self,
        view: &mut BackendRuntimeView<'_, DeepSeekV4Model>,
        seq_slot: usize,
        _prompt_len: usize,
        hashes_unchanged: bool,
        capture_trace: bool,
        decode_ok: bool,
    ) {
        if decode_ok && hashes_unchanged && !capture_trace && !view.tap_enabled {
            let cur = view.backend.seq_len(seq_slot);
            view.trackers[seq_slot].truncate(cur);
            return;
        }
        let _ = view.backend.reset_seq(seq_slot);
        view.trackers[seq_slot] = SeqSlotTracker::default();
    }
}

pub(crate) struct Qwen4Host<'a>(pub(crate) &'a CalderaEngine);

impl BackendSlotHost<Qwen4Model> for Qwen4Host<'_> {
    impl_engine_host_common!(keep);
    impl_gpu_with_runtime!(Qwen4Model, Qwen4);

    fn interactive_pair_window(&self) -> Duration {
        Duration::from_millis(25)
    }

    fn min_utility_ratio(&self) -> f64 {
        0.50
    }

    fn effective_spec_depth(&self, policy_spec_depth: usize, max_draft_depth: usize) -> usize {
        if policy_spec_depth == 3 && max_draft_depth > 3 {
            max_draft_depth
        } else {
            policy_spec_depth.min(max_draft_depth)
        }
    }

    fn prefill_trace_override(
        &self,
        view: &mut BackendRuntimeView<'_, Qwen4Model>,
        seq_slot: usize,
        prompt_tokens: &[u32],
        matched_len: usize,
        media: &[EncodedMediaSpan],
        _capture_trace: bool,
    ) -> Option<Result<(ForwardStepOutput, Option<CapturedTrace>), EngineError>> {
        let run = (|| -> Result<(ForwardStepOutput, Option<CapturedTrace>), EngineError> {
            let mut spans = Vec::with_capacity(media.len());
            for span in media {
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
                spans.push(Qwen4ImageEmbedSpan {
                    token_start: span.token_start,
                    cols,
                    rows,
                    embeddings_f32: span.media.embeddings_f32.clone(),
                });
            }
            let suffix = &prompt_tokens[matched_len..];
            let (logits, layers) = view.backend.prefill_traced(seq_slot, suffix, &spans)?;
            let _ = view.backend.save_slot_checkpoint(seq_slot);
            let trace = CapturedTrace {
                model_id: view.backend.config().model_id.clone(),
                prompt_tokens: prompt_tokens.to_vec(),
                hidden_size: view.backend.config().hidden_size as u32,
                vocab_size: view.backend.config().vocab_size as u32,
                layers,
                final_logits: logits.clone(),
            };
            let (argmax_token, p_max) = compute_argmax_and_pmax(&logits, &[]);
            Ok((
                ForwardStepOutput {
                    logits_f32: Some(logits),
                    argmax_token,
                    p_max,
                    expert_hits: 0,
                    expert_misses: 0,
                },
                Some(trace),
            ))
        })();
        Some(run)
    }

    fn exec_paired_spec_b2(
        &self,
        view: &mut BackendRuntimeView<'_, Qwen4Model>,
        slot_a: usize,
        tok_a: u32,
        k_a: usize,
        banned_a: &[u32],
        _slot_b: usize,
        tok_b: u32,
        k_b: usize,
        banned_b: &[u32],
    ) -> Option<Result<(DecodeStepOut, DecodeStepOut), EngineError>> {
        if !banned_a.is_empty() || !banned_b.is_empty() || !view.backend.has_dflash2() {
            return None;
        }
        let run = (|| -> Result<(DecodeStepOut, DecodeStepOut), EngineError> {
            let t_pair = Instant::now();
            let (tok0, max0, tok1, max1) = if slot_a == 0 {
                (tok_a, k_a + 1, tok_b, k_b + 1)
            } else {
                (tok_b, k_b + 1, tok_a, k_a + 1)
            };
            let (step0, step1) = view.backend.speculative_pair_b2_greedy_with_stops(
                tok0,
                tok1,
                max0,
                max1,
                &view.burst_stop_tokens,
                &view.burst_stop_tokens,
            )?;
            let n0 = step0.emitted_tokens.len();
            let n1 = step1.emitted_tokens.len();
            if n0 == 0 || n1 == 0 {
                return Err(EngineError::Invalid(
                    "Qwen4 paired speculative step emitted no tokens".to_string(),
                ));
            }
            view.trackers[0].tokens.push(tok0);
            view.trackers[0]
                .tokens
                .extend_from_slice(&step0.emitted_tokens[..n0 - 1]);
            view.trackers[0].abl4_hash = view.abl4_hash;
            view.trackers[0].adapter_hash = view.adapter_hash;
            view.trackers[1].tokens.push(tok1);
            view.trackers[1]
                .tokens
                .extend_from_slice(&step1.emitted_tokens[..n1 - 1]);
            view.trackers[1].abl4_hash = view.abl4_hash;
            view.trackers[1].adapter_hash = view.adapter_hash;

            view.ngram_index.push(tok0);
            for &t in &step0.emitted_tokens[..n0 - 1] {
                view.ngram_index.push(t);
            }
            view.ngram_index.push(tok1);
            for &t in &step1.emitted_tokens[..n1 - 1] {
                view.ngram_index.push(t);
            }

            for st in [&step0, &step1] {
                view.mtp_stats.spec_steps += 1;
                view.mtp_stats.total_drafts += st.drafted_count as u64;
                view.mtp_stats.total_accepted += st.accepted_draft_count as u64;
                view.mtp_stats.neural_spec_steps += 1;
                view.mtp_stats.neural_drafts += st.drafted_count as u64;
                view.mtp_stats.neural_accepted += st.accepted_draft_count as u64;
                if st.drafted_count > 0 && st.accepted_draft_count == st.drafted_count {
                    view.mtp_stats.full_accepts += 1;
                } else if st.drafted_count > 0 {
                    view.mtp_stats.partial_replays += 1;
                }
            }
            view.mtp_stats.verify_ns += t_pair.elapsed().as_nanos() as u64;
            *view.b2_batches_executed += 1;

            let out0 = DecodeStepOut::GreedyBurst {
                extra_tokens: step0.emitted_tokens[..n0 - 1]
                    .iter()
                    .enumerate()
                    .map(|(i, &t)| (t, step0.emitted_pmax.get(i).copied().unwrap_or(1.0)))
                    .collect(),
                next: Box::new(DecodeStepOut::Greedy(
                    step0.next_anchor,
                    step0.emitted_pmax.get(n0 - 1).copied().unwrap_or(1.0),
                )),
            };
            let out1 = DecodeStepOut::GreedyBurst {
                extra_tokens: step1.emitted_tokens[..n1 - 1]
                    .iter()
                    .enumerate()
                    .map(|(i, &t)| (t, step1.emitted_pmax.get(i).copied().unwrap_or(1.0)))
                    .collect(),
                next: Box::new(DecodeStepOut::Greedy(
                    step1.next_anchor,
                    step1.emitted_pmax.get(n1 - 1).copied().unwrap_or(1.0),
                )),
            };
            Ok(if slot_a == 0 {
                (out0, out1)
            } else {
                (out1, out0)
            })
        })();
        Some(run)
    }

    fn retain_on_complete(
        &self,
        view: &mut BackendRuntimeView<'_, Qwen4Model>,
        seq_slot: usize,
        _prompt_len: usize,
        hashes_unchanged: bool,
        capture_trace: bool,
        decode_ok: bool,
    ) {
        if decode_ok && hashes_unchanged && !capture_trace && !view.tap_enabled {
            let cur = view.backend.slot_seq_len(seq_slot);
            if cur > 0 && view.backend.save_slot_checkpoint(seq_slot).is_ok() {
                view.trackers[seq_slot].record_ckpt_pos(cur);
            }
        }
    }
}

pub(crate) struct MuseGlimmerHost<'a>(pub(crate) &'a CalderaEngine);

impl BackendSlotHost<MuseGlimmerModel> for MuseGlimmerHost<'_> {
    impl_engine_host_common!(keep);
    impl_gpu_with_runtime!(MuseGlimmerModel, MuseGlimmer);

    fn min_utility_ratio(&self) -> f64 {
        0.60
    }

    fn effective_spec_depth(&self, policy_spec_depth: usize, max_draft_depth: usize) -> usize {
        if policy_spec_depth == 3 && max_draft_depth > 3 {
            max_draft_depth
        } else {
            policy_spec_depth.min(max_draft_depth)
        }
    }

    fn prefill_trace_override(
        &self,
        view: &mut BackendRuntimeView<'_, MuseGlimmerModel>,
        seq_slot: usize,
        prompt_tokens: &[u32],
        matched_len: usize,
        _media: &[EncodedMediaSpan],
        capture_trace: bool,
    ) -> Option<Result<(ForwardStepOutput, Option<CapturedTrace>), EngineError>> {
        if matched_len != 0 {
            return None;
        }
        let tap = build_tap_from_settings(&view.debug_taps, capture_trace);
        let run = (|| -> Result<(ForwardStepOutput, Option<CapturedTrace>), EngineError> {
            let pf = view
                .backend
                .prefill_tokens(seq_slot, prompt_tokens, &[], &[], true, &tap)?;
            Ok((
                ForwardStepOutput {
                    logits_f32: pf.logits,
                    argmax_token: pf.greedy_token,
                    p_max: pf.greedy_pmax,
                    expert_hits: 0,
                    expert_misses: 0,
                },
                pf.trace,
            ))
        })();
        Some(run)
    }

    fn prefill_intermediate_fast(
        &self,
        backend: &mut MuseGlimmerModel,
        seq_slot: usize,
        slice: &[u32],
        media: &[EncodedMediaSpan],
    ) -> Option<Result<(), ModelError>> {
        if !media.is_empty() {
            return None;
        }
        let tap = EagerDebugTap::disabled();
        Some(
            backend
                .prefill_tokens(seq_slot, slice, &[], &[], false, &tap)
                .map(|_| ()),
        )
    }

    fn exec_paired_spec_b2(
        &self,
        view: &mut BackendRuntimeView<'_, MuseGlimmerModel>,
        slot_a: usize,
        tok_a: u32,
        k_a: usize,
        banned_a: &[u32],
        slot_b: usize,
        tok_b: u32,
        k_b: usize,
        banned_b: &[u32],
    ) -> Option<Result<(DecodeStepOut, DecodeStepOut), EngineError>> {
        if banned_a.len() > 16
            || banned_b.len() > 16
            || slot_a >= caldera_models::muse_glimmer::GLIMMER_MAX_BATCH
            || slot_b >= caldera_models::muse_glimmer::GLIMMER_MAX_BATCH
            || !view.backend.has_dflash()
        {
            return None;
        }
        let paired_k = k_a.min(k_b).min(view.backend.dflash_max_depth()).min(15);
        if paired_k == 0 {
            return None;
        }
        let run = (|| -> Result<Option<(DecodeStepOut, DecodeStepOut)>, EngineError> {
            let t_dr = Instant::now();
            let pairs_a = view.backend.draft_dflash2_slot(slot_a, tok_a, paired_k)?;
            let pairs_b = view.backend.draft_dflash2_slot(slot_b, tok_b, paired_k)?;
            let draft_ns = t_dr.elapsed().as_nanos() as u64;
            if pairs_a.is_empty() || pairs_b.is_empty() {
                return Ok(None);
            }
            let drafts_a: Vec<u32> = pairs_a.iter().map(|&(t, _)| t).collect();
            let drafts_b: Vec<u32> = pairs_b.iter().map(|&(t, _)| t).collect();
            let mut ver_a = Vec::with_capacity(1 + drafts_a.len());
            ver_a.push(tok_a);
            ver_a.extend_from_slice(&drafts_a);
            let mut ver_b = Vec::with_capacity(1 + drafts_b.len());
            ver_b.push(tok_b);
            ver_b.extend_from_slice(&drafts_b);

            let mut banned_vec: Vec<&[u32]> = vec![&[]; slot_a.max(slot_b) + 1];
            banned_vec[slot_a] = banned_a;
            banned_vec[slot_b] = banned_b;
            let banned_per_slot: [&[u32]; caldera_models::muse_glimmer::GLIMMER_MAX_BATCH] =
                std::array::from_fn(|i| banned_vec.get(i).copied().unwrap_or(&[]));

            let t_ver = Instant::now();
            let seg_outs = view.backend.forward_decode_segments_per_slot(
                &[(slot_a, ver_a.as_slice()), (slot_b, ver_b.as_slice())],
                banned_per_slot,
                false,
                false,
            )?;
            let verify_ns = t_ver.elapsed().as_nanos() as u64;

            let mut acc_a = 0usize;
            let mut extra_a = Vec::with_capacity(drafts_a.len());
            for (idx, &dt) in drafts_a.iter().enumerate() {
                let gt = seg_outs[0].greedy_tokens[idx];
                let gp = seg_outs[0].greedy_pmax[idx];
                if gt == dt && !banned_a.contains(&gt) && !view.burst_stop_tokens.contains(&gt) {
                    extra_a.push((gt, gp));
                    acc_a += 1;
                } else {
                    break;
                }
            }
            let next_a = DecodeStepOut::Greedy(
                seg_outs[0].greedy_tokens[acc_a],
                seg_outs[0].greedy_pmax[acc_a],
            );

            let mut acc_b = 0usize;
            let mut extra_b = Vec::with_capacity(drafts_b.len());
            for (idx, &dt) in drafts_b.iter().enumerate() {
                let gt = seg_outs[1].greedy_tokens[idx];
                let gp = seg_outs[1].greedy_pmax[idx];
                if gt == dt && !banned_b.contains(&gt) && !view.burst_stop_tokens.contains(&gt) {
                    extra_b.push((gt, gp));
                    acc_b += 1;
                } else {
                    break;
                }
            }
            let next_b = DecodeStepOut::Greedy(
                seg_outs[1].greedy_tokens[acc_b],
                seg_outs[1].greedy_pmax[acc_b],
            );

            let t_cm = Instant::now();
            view.backend.commit_verified_segment(slot_a, 0, 1 + acc_a)?;
            view.backend
                .commit_verified_segment(slot_b, ver_a.len(), 1 + acc_b)?;
            let commit_ns = t_cm.elapsed().as_nanos() as u64;

            view.trackers[slot_a]
                .tokens
                .extend_from_slice(&ver_a[..1 + acc_a]);
            view.trackers[slot_a].abl4_hash = view.abl4_hash;
            view.trackers[slot_a].adapter_hash = view.adapter_hash;
            view.trackers[slot_b]
                .tokens
                .extend_from_slice(&ver_b[..1 + acc_b]);
            view.trackers[slot_b].abl4_hash = view.abl4_hash;
            view.trackers[slot_b].adapter_hash = view.adapter_hash;

            for &t in &ver_a[..1 + acc_a] {
                view.ngram_index.push(t);
            }
            for &t in &ver_b[..1 + acc_b] {
                view.ngram_index.push(t);
            }

            *view.b2_batches_executed += 1;
            view.mtp_stats.spec_steps += 1;
            view.mtp_stats.total_drafts += (drafts_a.len() + drafts_b.len()) as u64;
            view.mtp_stats.total_accepted += (acc_a + acc_b) as u64;
            view.mtp_stats.neural_spec_steps += 1;
            view.mtp_stats.neural_drafts += (drafts_a.len() + drafts_b.len()) as u64;
            view.mtp_stats.neural_accepted += (acc_a + acc_b) as u64;
            view.mtp_stats.draft_ns += draft_ns;
            view.mtp_stats.verify_ns += verify_ns;
            view.mtp_stats.commit_ns += commit_ns;

            Ok(Some((
                DecodeStepOut::GreedyBurst {
                    extra_tokens: extra_a,
                    next: Box::new(next_a),
                },
                DecodeStepOut::GreedyBurst {
                    extra_tokens: extra_b,
                    next: Box::new(next_b),
                },
            )))
        })();
        match run {
            Ok(Some(pair)) => Some(Ok(pair)),
            Ok(None) => None,
            Err(e) => Some(Err(e)),
        }
    }
}

pub(crate) struct Mistral5Host<'a>(pub(crate) &'a CalderaEngine);

impl BackendSlotHost<Mistral5Model> for Mistral5Host<'_> {
    impl_engine_host_common!(keep);
    impl_gpu_with_runtime!(Mistral5Model, Mistral5);

    fn prefill_quantum_tokens(&self) -> usize {
        MISTRAL5_CHUNK_TOKENS
    }

    fn prefill_interleave_chunk_tokens(&self) -> usize {
        MISTRAL5_INTERLEAVE_CHUNK_TOKENS
    }

    fn prefill_solo_chunk_tokens(&self, has_cancel: bool) -> usize {
        if has_cancel {
            MISTRAL5_PREFILL_CHUNK_TOKENS
        } else {
            usize::MAX
        }
    }

    fn allow_lookup_spec_without_mtp(&self) -> bool {
        true
    }

    fn park_force_disk_on_evict(&self) -> bool {
        true
    }

    fn post_decode_park_min_tokens(&self, _page_tokens: usize) -> usize {
        V3_DISK_CKPT_GAP_TOKENS
    }

    fn prefill_trace_override(
        &self,
        view: &mut BackendRuntimeView<'_, Mistral5Model>,
        seq_slot: usize,
        prompt_tokens: &[u32],
        matched_len: usize,
        media: &[EncodedMediaSpan],
        capture_trace: bool,
    ) -> Option<Result<(ForwardStepOutput, Option<CapturedTrace>), EngineError>> {
        let model_id = self.model_id().to_string();
        let mut tap = build_tap_from_settings(&view.debug_taps, capture_trace);
        let run = (|| -> Result<(ForwardStepOutput, Option<CapturedTrace>), EngineError> {
            let suffix = &prompt_tokens[matched_len..];
            let (mut outs, _) = view
                .backend
                .prefill_chunk_with_media_spans(seq_slot, suffix, media, false, false, &mut tap)?;
            let fwd = outs.pop().ok_or_else(|| {
                EngineError::Invalid("Mistral5 traced prefill produced no output".to_string())
            })?;
            let cfg = view.backend.mistral5_config();
            let trace = CapturedTrace {
                model_id,
                prompt_tokens: prompt_tokens.to_vec(),
                hidden_size: (cfg.hidden_size * cfg.residual_stream_count) as u32,
                vocab_size: cfg.vocab_size as u32,
                layers: fwd.layers,
                final_logits: fwd.logits.clone(),
            };
            let (argmax_token, p_max) = compute_argmax_and_pmax(&fwd.logits, &[]);
            Ok((
                ForwardStepOutput {
                    logits_f32: Some(fwd.logits),
                    argmax_token,
                    p_max,
                    expert_hits: 0,
                    expert_misses: 0,
                },
                Some(trace),
            ))
        })();
        Some(run)
    }

    fn exec_paired_spec_b2(
        &self,
        view: &mut BackendRuntimeView<'_, Mistral5Model>,
        slot_a: usize,
        tok_a: u32,
        k_a: usize,
        banned_a: &[u32],
        slot_b: usize,
        tok_b: u32,
        k_b: usize,
        banned_b: &[u32],
    ) -> Option<Result<(DecodeStepOut, DecodeStepOut), EngineError>> {
        if !SpeculativeBackend::has_neural_drafter(view.backend)
            || !view.backend.has_seq_last_h(slot_a)
            || !view.backend.has_seq_last_h(slot_b)
        {
            return None;
        }
        let adaptive_cap = if *view.paired_ema_p >= 0.88 {
            3
        } else if *view.paired_ema_p >= 0.78 {
            2
        } else {
            1
        };
        let mut paired_k = k_a.min(k_b).min(adaptive_cap);
        while paired_k > 0
            && (!view
                .backend
                .can_verify_greedy_in_place(slot_a, 1 + paired_k)
                || !view
                    .backend
                    .can_verify_greedy_in_place(slot_b, 1 + paired_k))
        {
            paired_k -= 1;
        }
        if paired_k == 0 {
            return None;
        }
        let run = (|| -> Result<(DecodeStepOut, DecodeStepOut), EngineError> {
            let mtp_before_a = view.backend.mtp_pos(slot_a);
            let mtp_before_b = view.backend.mtp_pos(slot_b);
            let t_dr = Instant::now();
            let drafts = view
                .backend
                .draft_mtp_batch_greedy(&[(slot_a, tok_a), (slot_b, tok_b)], paired_k)?;
            let draft_ns = t_dr.elapsed().as_nanos() as u64;
            let mut ver_a = Vec::with_capacity(1 + paired_k);
            ver_a.push(tok_a);
            ver_a.extend_from_slice(&drafts[0]);
            let mut ver_b = Vec::with_capacity(1 + paired_k);
            ver_b.push(tok_b);
            ver_b.extend_from_slice(&drafts[1]);

            let t_ver = Instant::now();
            let bak_a = view.backend.verify_backup_ptr_for(slot_a);
            let snap_a = view.backend.snapshot_seq_state(slot_a, bak_a)?;
            let bak_b = view.backend.verify_backup_ptr_for(slot_b);
            let snap_b = view.backend.snapshot_seq_state(slot_b, bak_b)?;
            let g_all = view
                .backend
                .verify_batch_greedy(&[(slot_a, ver_a.as_slice()), (slot_b, ver_b.as_slice())])?;
            let verify_ns = t_ver.elapsed().as_nanos() as u64;

            let t_rep = Instant::now();
            let mut acc_a = 0usize;
            let mut extra_a = Vec::with_capacity(paired_k);
            for (idx, &dt) in drafts[0].iter().enumerate() {
                let (gt, gp) = g_all[0][idx];
                if gt == dt && !banned_a.contains(&gt) && !view.burst_stop_tokens.contains(&gt) {
                    extra_a.push((gt, gp));
                    acc_a += 1;
                } else {
                    break;
                }
            }
            let mut acc_b = 0usize;
            let mut extra_b = Vec::with_capacity(paired_k);
            for (idx, &dt) in drafts[1].iter().enumerate() {
                let (gt, gp) = g_all[1][idx];
                if gt == dt && !banned_b.contains(&gt) && !view.burst_stop_tokens.contains(&gt) {
                    extra_b.push((gt, gp));
                    acc_b += 1;
                } else {
                    break;
                }
            }
            let next_a = {
                let (gt, gp) = g_all[0][acc_a];
                view.gpu_sampler_stats.gpu_sampler_attempts = view
                    .gpu_sampler_stats
                    .gpu_sampler_attempts
                    .saturating_add((acc_a + 1) as u64);
                if gt == u32::MAX {
                    view.gpu_sampler_stats.gpu_sampler_fallbacks_sentinel = view
                        .gpu_sampler_stats
                        .gpu_sampler_fallbacks_sentinel
                        .saturating_add(1);
                    DecodeStepOut::Full(view.backend.read_logits_row(acc_a)?)
                } else if banned_a.contains(&gt) {
                    view.gpu_sampler_stats.gpu_sampler_fallbacks_banned = view
                        .gpu_sampler_stats
                        .gpu_sampler_fallbacks_banned
                        .saturating_add(1);
                    DecodeStepOut::Full(view.backend.read_logits_row(acc_a)?)
                } else {
                    DecodeStepOut::Greedy(gt, gp)
                }
            };
            let next_b = {
                let (gt, gp) = g_all[1][acc_b];
                view.gpu_sampler_stats.gpu_sampler_attempts = view
                    .gpu_sampler_stats
                    .gpu_sampler_attempts
                    .saturating_add((acc_b + 1) as u64);
                if gt == u32::MAX {
                    view.gpu_sampler_stats.gpu_sampler_fallbacks_sentinel = view
                        .gpu_sampler_stats
                        .gpu_sampler_fallbacks_sentinel
                        .saturating_add(1);
                    DecodeStepOut::Full(view.backend.read_logits_row(1 + paired_k + acc_b)?)
                } else if banned_b.contains(&gt) {
                    view.gpu_sampler_stats.gpu_sampler_fallbacks_banned = view
                        .gpu_sampler_stats
                        .gpu_sampler_fallbacks_banned
                        .saturating_add(1);
                    DecodeStepOut::Full(view.backend.read_logits_row(1 + paired_k + acc_b)?)
                } else {
                    DecodeStepOut::Greedy(gt, gp)
                }
            };
            if acc_a < paired_k
                && !view
                    .backend
                    .replay_gdp_only(slot_a, bak_a, snap_a, 1 + acc_a)?
            {
                view.backend.restore_seq_state(slot_a, bak_a, snap_a)?;
                let _ = view
                    .backend
                    .prefill_seq_greedy(slot_a, &ver_a[..1 + acc_a])?;
            }
            if acc_b < paired_k
                && !view
                    .backend
                    .replay_gdp_only(slot_b, bak_b, snap_b, 1 + acc_b)?
            {
                view.backend.restore_seq_state(slot_b, bak_b, snap_b)?;
                let _ = view
                    .backend
                    .prefill_seq_greedy(slot_b, &ver_b[..1 + acc_b])?;
            }
            let replay_ns = t_rep.elapsed().as_nanos() as u64;

            let t_cm = Instant::now();
            let target_mtp_a = mtp_before_a + 1 + acc_a;
            if !view.backend.commit_mtp_from_verify_gpu(
                slot_a,
                target_mtp_a,
                mtp_before_a,
                &ver_a,
            )? {
                let cur = view.backend.mtp_pos(slot_a);
                view.backend.commit_mtp(slot_a, cur.min(target_mtp_a));
            }
            let target_mtp_b = mtp_before_b + 1 + acc_b;
            if !view.backend.commit_mtp_from_verify_gpu(
                slot_b,
                target_mtp_b,
                mtp_before_b,
                &ver_b,
            )? {
                let cur = view.backend.mtp_pos(slot_b);
                view.backend.commit_mtp(slot_b, cur.min(target_mtp_b));
            }
            let commit_ns = t_cm.elapsed().as_nanos() as u64;

            view.trackers[slot_a]
                .tokens
                .extend_from_slice(&ver_a[..1 + acc_a]);
            view.trackers[slot_a].abl4_hash = view.abl4_hash;
            view.trackers[slot_a].adapter_hash = view.adapter_hash;
            view.trackers[slot_b]
                .tokens
                .extend_from_slice(&ver_b[..1 + acc_b]);
            view.trackers[slot_b].abl4_hash = view.abl4_hash;
            view.trackers[slot_b].adapter_hash = view.adapter_hash;

            for &t in &ver_a[..1 + acc_a] {
                view.ngram_index.push(t);
            }
            for &t in &ver_b[..1 + acc_b] {
                view.ngram_index.push(t);
            }

            *view.b2_batches_executed += 1;
            let trials = ((acc_a + 1).min(paired_k) + (acc_b + 1).min(paired_k)).max(1) as f64;
            let step_p = ((acc_a + acc_b) as f64) / trials;
            *view.paired_ema_p = 0.75 * (*view.paired_ema_p) + 0.25 * step_p;
            view.mtp_stats.spec_steps += 1;
            view.mtp_stats.total_drafts += (2 * paired_k) as u64;
            view.mtp_stats.total_accepted += (acc_a + acc_b) as u64;
            view.mtp_stats.neural_spec_steps += 1;
            view.mtp_stats.neural_drafts += (2 * paired_k) as u64;
            view.mtp_stats.neural_accepted += (acc_a + acc_b) as u64;
            view.mtp_stats.draft_ns += draft_ns;
            view.mtp_stats.verify_ns += verify_ns;
            view.mtp_stats.replay_ns += replay_ns;
            view.mtp_stats.commit_ns += commit_ns;

            Ok((
                DecodeStepOut::GreedyBurst {
                    extra_tokens: extra_a,
                    next: Box::new(next_a),
                },
                DecodeStepOut::GreedyBurst {
                    extra_tokens: extra_b,
                    next: Box::new(next_b),
                },
            ))
        })();
        Some(run)
    }
}

#[cfg(test)]
mod driver_unit_tests {
    use super::*;

    #[test]
    fn slice_media_for_chunk_partial_overlap_with_delimiters() {
        let pid = 10u32;
        let brk = 12u32;
        let end = 13u32;
        let mut full_tokens = vec![1u32, 2, 3];
        let span_start = full_tokens.len();
        full_tokens.extend_from_slice(&[pid, pid, brk, pid, pid, end]);
        let span_end = full_tokens.len();
        full_tokens.extend_from_slice(&[4, 5]);

        let hidden = 4usize;
        let mut emb = Vec::with_capacity(4 * hidden);
        for r in 0..4 {
            for c in 0..hidden {
                emb.push((r * 10 + c) as f32);
            }
        }
        let span = EncodedMediaSpan {
            token_start: span_start,
            token_end: span_end,
            media: Arc::new(EncodedMedia {
                embeddings_f32: emb,
                token_count: 4,
                hidden_size: hidden,
                mrope_positions: None,
                content_hash: [0xAB; 32],
            }),
        };

        let sliced =
            slice_media_for_chunk(std::slice::from_ref(&span), &full_tokens, Some(pid), 5, 11);
        assert_eq!(sliced.len(), 1);
        assert_eq!(sliced[0].token_start, 0);
        assert_eq!(sliced[0].token_end, 4);
        assert_eq!(sliced[0].media.token_count, 2);
        assert_eq!(
            sliced[0].media.embeddings_f32,
            vec![20.0, 21.0, 22.0, 23.0, 30.0, 31.0, 32.0, 33.0]
        );

        let only_end =
            slice_media_for_chunk(std::slice::from_ref(&span), &full_tokens, Some(pid), 8, 11);
        assert!(only_end.is_empty());
    }

    struct MockSplitVerifyBackend {
        topo: caldera_models::ModelTopology,
        slot_lens: Vec<usize>,
        slot_ckpts: Vec<Vec<usize>>,
        checkpoint_stride: usize,
        draft_seq: Vec<(u32, f32)>,
        gpu_verify_rows: Vec<(u32, f32)>,
        row_logits_fn: Box<dyn Fn(usize, usize) -> Vec<f32> + Send>,
        lazy_logits_reads: usize,
        draft_calls: usize,
        eval_modes: Vec<SplitVerifyMode>,
        decode_one_calls: usize,
        last_verify_len: usize,
    }

    impl MockSplitVerifyBackend {
        fn new(
            vocab_size: usize,
            checkpoint_stride: usize,
            draft_seq: Vec<(u32, f32)>,
            gpu_verify_rows: Vec<(u32, f32)>,
            row_logits_fn: Box<dyn Fn(usize, usize) -> Vec<f32> + Send>,
        ) -> Self {
            Self {
                topo: caldera_models::ModelTopology {
                    model_id: "mock-split".to_string(),
                    num_weight_layers: 1,
                    num_exec_slots: 1,
                    residual_streams: 1,
                    max_batch_slots: 2,
                    max_context_len: 4096,
                    vocab_size,
                    pos_encoding: PosEncodingKind::Linear1D,
                    kv_slots: Vec::new(),
                    running_state: caldera_kv::RunningStateSchema::default(),
                    side_tables: Vec::new(),
                    expert_layout: None,
                },
                slot_lens: vec![0; 2],
                slot_ckpts: vec![Vec::new(); 2],
                checkpoint_stride,
                draft_seq,
                gpu_verify_rows,
                row_logits_fn,
                lazy_logits_reads: 0,
                draft_calls: 0,
                eval_modes: Vec::new(),
                decode_one_calls: 0,
                last_verify_len: 0,
            }
        }

        fn record_checkpoints(&mut self, seq_slot: usize, old_len: usize, new_len: usize) {
            if self.checkpoint_stride == 0 {
                return;
            }
            let first_mult = (old_len / self.checkpoint_stride + 1) * self.checkpoint_stride;
            let mut pos = first_mult;
            while pos <= new_len {
                if !self.slot_ckpts[seq_slot].contains(&pos) {
                    self.slot_ckpts[seq_slot].push(pos);
                }
                pos += self.checkpoint_stride;
            }
        }
    }

    impl ModelBackend for MockSplitVerifyBackend {
        fn topology(&self) -> &caldera_models::ModelTopology {
            &self.topo
        }

        fn seq_len(&self, seq_slot: usize) -> usize {
            self.slot_lens[seq_slot]
        }

        fn reset_seq(&mut self, seq_slot: usize) -> Result<(), ModelError> {
            self.slot_lens[seq_slot] = 0;
            self.slot_ckpts[seq_slot].clear();
            Ok(())
        }

        fn rewind_seq(&mut self, seq_slot: usize, target_len: usize) -> Result<bool, ModelError> {
            if target_len == 0 {
                self.reset_seq(seq_slot)?;
                return Ok(true);
            }
            if target_len == self.slot_lens[seq_slot] {
                return Ok(true);
            }
            if self.slot_ckpts[seq_slot].contains(&target_len) {
                self.slot_lens[seq_slot] = target_len;
                self.slot_ckpts[seq_slot].retain(|&p| p <= target_len);
                return Ok(true);
            }
            Ok(false)
        }

        fn rewind_candidates_le(&self, seq_slot: usize, max_len: usize) -> Option<Vec<usize>> {
            let mut out: Vec<usize> = self.slot_ckpts[seq_slot]
                .iter()
                .copied()
                .filter(|&p| p <= max_len)
                .collect();
            out.sort_unstable_by(|a, b| b.cmp(a));
            Some(out)
        }

        fn clone_seq_prefix(
            &mut self,
            _src_slot: usize,
            _dst_slot: usize,
            _prefix_len: usize,
        ) -> Result<bool, ModelError> {
            Ok(false)
        }

        fn prefill_chunk(
            &mut self,
            seq_slot: usize,
            tokens: &[u32],
            _media: &[EncodedMediaSpan],
        ) -> Result<ForwardStepOutput, ModelError> {
            let old = self.slot_lens[seq_slot];
            let new = old + tokens.len();
            self.slot_lens[seq_slot] = new;
            self.record_checkpoints(seq_slot, old, new);
            let logits = (self.row_logits_fn)(0, self.topo.vocab_size);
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
            _token: u32,
            want_logits: bool,
        ) -> Result<ForwardStepOutput, ModelError> {
            self.decode_one_calls += 1;
            let old = self.slot_lens[seq_slot];
            let new = old + 1;
            self.slot_lens[seq_slot] = new;
            self.record_checkpoints(seq_slot, old, new);
            let logits = (self.row_logits_fn)(0, self.topo.vocab_size);
            let (argmax_token, p_max) = compute_argmax_and_pmax(&logits, &[]);
            Ok(ForwardStepOutput {
                logits_f32: want_logits.then_some(logits),
                argmax_token,
                p_max,
                expert_hits: 0,
                expert_misses: 0,
            })
        }

        fn bind_current_thread(&self) -> Result<(), ModelError> {
            Ok(())
        }

        fn sync_streams(&self) -> Result<(), ModelError> {
            Ok(())
        }

        fn as_speculative(&mut self) -> Option<&mut dyn SpeculativeBackend> {
            Some(self)
        }
    }

    impl SpeculativeBackend for MockSplitVerifyBackend {
        fn max_draft_depth(&self) -> usize {
            4
        }

        fn owns_kv_cache(&self) -> bool {
            true
        }

        fn draft_proposal(
            &mut self,
            _seq_slot: usize,
            _last_token: u32,
            depth: usize,
        ) -> Result<DraftProposal, ModelError> {
            let k = depth.min(self.draft_seq.len());
            Ok(DraftProposal::Chain {
                tokens: self.draft_seq.iter().take(k).map(|&(t, _)| t).collect(),
                proposal_probs: Some(self.draft_seq.iter().take(k).map(|&(_, p)| p).collect()),
            })
        }

        fn verify_proposal(
            &mut self,
            _seq_slot: usize,
            _proposal: &DraftProposal,
            _temperature: f32,
            _top_p: f32,
            _banned_tokens: &[u32],
        ) -> Result<caldera_models::VerifyOutcome, ModelError> {
            Err(ModelError::UnsupportedArch("mock uses split verify".into()))
        }

        fn supports_split_verify(&self) -> bool {
            true
        }

        fn draft_adaptive_chain(
            &mut self,
            _seq_slot: usize,
            _last_token: u32,
            _initial_depth: usize,
            max_depth: usize,
            _should_extend: &mut dyn FnMut(&[(u32, f32)]) -> bool,
        ) -> Result<(Vec<(u32, f32)>, Option<f64>), ModelError> {
            self.draft_calls += 1;
            let k = max_depth.min(self.draft_seq.len());
            Ok((self.draft_seq[..k].to_vec(), Some(0.5)))
        }

        fn split_verify_eval(
            &mut self,
            _seq_slot: usize,
            verify_tokens: &[u32],
            mode: SplitVerifyMode,
            logits_buf: &mut Vec<f32>,
            _hidden_buf: &mut Vec<f32>,
        ) -> Result<SplitVerifyEval, ModelError> {
            self.eval_modes.push(mode);
            self.last_verify_len = verify_tokens.len();
            match mode {
                SplitVerifyMode::GpuGreedy => {
                    let mut out = Vec::with_capacity(verify_tokens.len());
                    for i in 0..verify_tokens.len() {
                        out.push(self.gpu_verify_rows.get(i).copied().unwrap_or((1, 0.9)));
                    }
                    Ok(SplitVerifyEval::GpuTokens(out))
                }
                SplitVerifyMode::FullLogits | SplitVerifyMode::GpuSampled(_) => {
                    logits_buf.clear();
                    for i in 0..verify_tokens.len() {
                        logits_buf
                            .extend_from_slice(&(self.row_logits_fn)(i, self.topo.vocab_size));
                    }
                    Ok(SplitVerifyEval::LogitsInBuf)
                }
            }
        }

        fn split_verify_read_logits_row(
            &mut self,
            row: usize,
        ) -> Result<Option<Vec<f32>>, ModelError> {
            self.lazy_logits_reads += 1;
            if row < self.last_verify_len {
                Ok(Some((self.row_logits_fn)(row, self.topo.vocab_size)))
            } else {
                Ok(None)
            }
        }

        fn split_verify_commit(
            &mut self,
            seq_slot: usize,
            _verify_tokens: &[u32],
            accepted_drafts: usize,
            _sync_drafter: bool,
            _need_replay_logits: bool,
            _gpu_fast_path: bool,
            _hidden_buf: &[f32],
        ) -> Result<caldera_models::SplitVerifyCommit, ModelError> {
            let old = self.slot_lens[seq_slot];
            let new = old + 1 + accepted_drafts;
            self.slot_lens[seq_slot] = new;
            self.record_checkpoints(seq_slot, old, new);
            Ok(caldera_models::SplitVerifyCommit::default())
        }
    }

    struct MockHostState {
        backend: MockSplitVerifyBackend,
        trackers: Vec<SeqSlotTracker>,
        mtp_stats: MtpBenchStats,
        b2_batches_executed: u64,
        ema_decode1_ms: f64,
        paired_ema_p: f64,
        chance_calib: DraftChanceCalib,
        ngram_index: Ngram4Index,
        loop_breaker_events: u64,
        loop_breaker_stats: LoopBreakerStats,
        gpu_sampler_stats: GpuSamplerStats,
        suffix_stats: SuffixLookupStats,
        utility_gate: CascadeUtilityGate,
    }

    struct MockSlotHost {
        daemon: Arc<DaemonRuntime>,
        batch_coord: BatchCoordinator,
        gate: crate::engine::slots::PriorityGate,
        policy: PolicyConfig,
        state: std::sync::Mutex<MockHostState>,
    }

    impl MockSlotHost {
        fn new(backend: MockSplitVerifyBackend, spec_depth: usize) -> Self {
            let daemon = DaemonRuntime::new(crate::daemon::DaemonRuntimeConfig {
                backend: crate::daemon::BackendMode::Cpu,
                host_memory_broker: caldera_hal::HostMemoryBrokerConfig::manual(),
                spawn_nvml_watcher: false,
                spawn_sleep_monitor: false,
                ..crate::daemon::DaemonRuntimeConfig::default()
            })
            .unwrap();
            let mut policy = PolicyConfig::default_for(std::path::PathBuf::from("mock.basalt"));
            policy.ctx_size = 4096;
            policy.spec_depth = spec_depth;
            policy.use_mtp = spec_depth > 0;
            policy.loop_breaker = caldera_codec::LoopBreakerMode::Off;
            Self {
                daemon,
                batch_coord: BatchCoordinator::with_max_slots(2),
                gate: crate::engine::slots::PriorityGate::new(),
                policy,
                state: std::sync::Mutex::new(MockHostState {
                    backend,
                    trackers: vec![SeqSlotTracker::default(); 2],
                    mtp_stats: MtpBenchStats::default(),
                    b2_batches_executed: 0,
                    ema_decode1_ms: 8.0,
                    paired_ema_p: 0.6,
                    chance_calib: DraftChanceCalib::default(),
                    ngram_index: Ngram4Index::new(12, 4096),
                    loop_breaker_events: 0,
                    loop_breaker_stats: LoopBreakerStats::default(),
                    gpu_sampler_stats: GpuSamplerStats::default(),
                    suffix_stats: SuffixLookupStats::default(),
                    utility_gate: CascadeUtilityGate::default(),
                }),
            }
        }
    }

    impl BackendSlotHost<MockSplitVerifyBackend> for MockSlotHost {
        fn model_id(&self) -> &str {
            "mock-split"
        }

        fn daemon(&self) -> &Arc<DaemonRuntime> {
            &self.daemon
        }

        fn batch_coord(&self) -> &BatchCoordinator {
            &self.batch_coord
        }

        fn policy(&self) -> PolicyConfig {
            self.policy.clone()
        }

        fn acquire_gate(&self, priority: RequestPriority) -> PriorityLease<'_> {
            self.gate.acquire(priority)
        }

        fn prefill_active_for(&self, priority: RequestPriority) -> bool {
            self.gate.prefill_active_for(priority)
        }

        fn acquire_prefill_turn(
            &self,
            priority: RequestPriority,
            remaining_tokens: usize,
            cancel: Option<&AtomicBool>,
            should_yield_bg: &dyn Fn() -> bool,
        ) -> PrefillTurnOutcome<'_> {
            self.gate.acquire_prefill_turn_with_tokens(
                priority,
                remaining_tokens,
                cancel,
                should_yield_bg,
            )
        }

        fn register_incoming_short_prefill(&self, tokens: usize) -> IncomingShortPrefillGuard<'_> {
            self.gate.register_incoming_short_prefill(tokens)
        }

        fn has_shorter_prefill_waiter(
            &self,
            priority: RequestPriority,
            my_remaining_tokens: usize,
        ) -> bool {
            self.gate
                .has_shorter_prefill_waiter(priority, my_remaining_tokens)
        }

        fn has_other_prefill_pending(&self) -> bool {
            self.gate.has_other_prefill_pending()
        }

        fn has_any_prefill_pending(&self) -> bool {
            self.gate.has_any_prefill_pending()
        }

        fn should_yield_prefill(&self, priority: RequestPriority) -> bool {
            self.gate.should_yield_prefill(priority)
        }

        fn wait_while_prefill_active(
            &self,
            priority: RequestPriority,
            cancel: Option<&AtomicBool>,
            should_wake: &dyn Fn() -> bool,
        ) {
            self.gate
                .wait_while_prefill_active(priority, cancel, should_wake);
        }

        fn should_yield_bg(&self, _priority: RequestPriority) -> bool {
            false
        }

        fn wait_no_interactive(&self, _cancel: Option<&AtomicBool>) {}

        fn poll_vram_pressure(&self, _protected_slots: &[bool], _priority: RequestPriority) {}

        fn finish_vram_quota(&self, _finished_slot: usize, _protected_slots: &[bool]) {}

        fn with_runtime<R>(
            &self,
            f: impl FnOnce(BackendRuntimeView<'_, MockSplitVerifyBackend>) -> Result<R, EngineError>,
        ) -> Result<R, EngineError> {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let inner = &mut *st;
            f(BackendRuntimeView {
                backend: &mut inner.backend,
                trackers: &mut inner.trackers,
                v3_store: None,
                mtp_stats: &mut inner.mtp_stats,
                b2_batches_executed: &mut inner.b2_batches_executed,
                ema_decode1_ms: &mut inner.ema_decode1_ms,
                paired_ema_p: &mut inner.paired_ema_p,
                chance_calib: &mut inner.chance_calib,
                ngram_index: &mut inner.ngram_index,
                abl4_hash: [0u8; 32],
                adapter_hash: [0u8; 32],
                tap_enabled: false,
                debug_taps: DebugTapSettings::default(),
                burst_stop_tokens: Vec::new(),
                loop_breaker_events: &mut inner.loop_breaker_events,
                loop_breaker_stats: &mut inner.loop_breaker_stats,
                gpu_sampler_stats: &mut inner.gpu_sampler_stats,
                suffix_stats: &mut inner.suffix_stats,
                utility_gate: &mut inner.utility_gate,
            })
        }
    }

    struct ScriptedConstraintProvider {
        active: bool,
        forced: Option<u32>,
        allowed_tokens: Vec<u32>,
        sample_calls: usize,
        gpu_checks: usize,
    }

    impl LogitConstraintProvider for ScriptedConstraintProvider {
        fn is_active(&mut self) -> bool {
            self.active
        }

        fn check_gpu_token(
            &mut self,
            token_id: u32,
        ) -> Result<GpuTokenConstraintCheck, EngineError> {
            self.gpu_checks += 1;
            if !self.active {
                return Ok(GpuTokenConstraintCheck::Unconstrained);
            }
            if let Some(ft) = self.forced {
                return Ok(GpuTokenConstraintCheck::ForceToken(ft));
            }
            if self.allowed_tokens.contains(&token_id) {
                Ok(GpuTokenConstraintCheck::Allowed)
            } else {
                Ok(GpuTokenConstraintCheck::NeedLogits)
            }
        }

        fn check_forced_token(&mut self) -> Result<Option<u32>, EngineError> {
            if self.active {
                Ok(self.forced)
            } else {
                Ok(None)
            }
        }

        fn sample_from_logits(
            &mut self,
            logits: &mut [f32],
            history: &[u32],
            params: &SamplingParams,
            step: u64,
        ) -> Result<(u32, f32), EngineError> {
            self.sample_calls += 1;
            let constraint = if !self.active {
                crate::sampler::TokenConstraint::Unconstrained
            } else if let Some(ft) = self.forced {
                crate::sampler::TokenConstraint::ForceToken(ft)
            } else {
                crate::sampler::TokenConstraint::AllowedList {
                    tokens: &self.allowed_tokens,
                    banned: &[],
                }
            };
            crate::engine::slots::sample_logits_constrained(
                logits, history, constraint, params, step,
            )
        }
    }

    #[test]
    fn exact_prompt_retry_preserves_384_aligned_checkpoint_and_reports_prefill_done() {
        let vocab = 64usize;
        let backend = MockSplitVerifyBackend::new(
            vocab,
            384,
            Vec::new(),
            Vec::new(),
            Box::new(|_, v| {
                let mut l = vec![0.0f32; v];
                l[7] = 5.0;
                l
            }),
        );
        let host = MockSlotHost::new(backend, 0);
        let prompt: Vec<u32> = (0..800u32).map(|i| (i % 50) + 1).collect();

        let mut unmasked = ScriptedConstraintProvider {
            active: false,
            forced: None,
            allowed_tokens: Vec::new(),
            sample_calls: 0,
            gpu_checks: 0,
        };
        let r1 = run_generation_generic_constrained(
            &host,
            &prompt,
            &[],
            0,
            SamplingParams::greedy(),
            RequestPriority::Interactive,
            false,
            &[],
            false,
            None,
            None,
            None,
            &mut unmasked,
            |_| Ok(TokenStepDecision::Continue),
        )
        .unwrap();
        assert_eq!(r1.cached_tokens, 0);
        assert_eq!(host.state.lock().unwrap().backend.seq_len(0), 800);

        let events: std::cell::RefCell<Vec<&'static str>> = std::cell::RefCell::new(Vec::new());
        let mut observed_cached = None;
        let mut on_prefill_done = |cached: u32| {
            observed_cached = Some(cached);
            events.borrow_mut().push("prefill_done");
        };
        let r2 = run_generation_generic_constrained(
            &host,
            &prompt,
            &[],
            2,
            SamplingParams::greedy(),
            RequestPriority::Interactive,
            false,
            &[],
            false,
            None,
            None,
            Some(&mut on_prefill_done),
            &mut unmasked,
            |_| {
                events.borrow_mut().push("token");
                Ok(TokenStepDecision::Continue)
            },
        )
        .unwrap();
        assert_eq!(r2.cached_tokens, 768);
        assert_eq!(observed_cached, Some(768));
        assert_eq!(*events.borrow(), vec!["prefill_done", "token", "token"]);
    }

    #[test]
    fn split_verify_gpu_greedy_masked_fast_path_and_adversarial_k0_drop() {
        let vocab = 64usize;
        let prompt = vec![1u32, 2, 3, 4];

        let backend_allow = MockSplitVerifyBackend::new(
            vocab,
            384,
            vec![(11, 0.99), (12, 0.99)],
            vec![(11, 0.99), (12, 0.99), (13, 0.99)],
            Box::new(|_, v| {
                let mut l = vec![0.0f32; v];
                l[10] = 6.0;
                l
            }),
        );
        let host_allow = MockSlotHost::new(backend_allow, 2);
        let mut prov_allow = ScriptedConstraintProvider {
            active: true,
            forced: None,
            allowed_tokens: vec![10, 11, 12, 13],
            sample_calls: 0,
            gpu_checks: 0,
        };
        let r_allow = run_generation_generic_constrained(
            &host_allow,
            &prompt,
            &[],
            4,
            SamplingParams::greedy(),
            RequestPriority::Interactive,
            false,
            &[],
            false,
            None,
            None,
            None,
            &mut prov_allow,
            |_| Ok(TokenStepDecision::Continue),
        )
        .unwrap();
        assert_eq!(r_allow.generated_tokens, vec![10, 11, 12, 13]);
        assert!(prov_allow.gpu_checks >= 3);
        let st_allow = host_allow.state.lock().unwrap();
        assert_eq!(st_allow.backend.lazy_logits_reads, 0);
        assert_eq!(
            st_allow.backend.eval_modes,
            vec![SplitVerifyMode::GpuGreedy]
        );

        let backend_force = MockSplitVerifyBackend::new(
            vocab,
            384,
            vec![(22, 0.99)],
            vec![(5, 0.99), (5, 0.99)],
            Box::new(|_, v| {
                let mut l = vec![0.0f32; v];
                l[5] = 6.0;
                l
            }),
        );
        let host_force = MockSlotHost::new(backend_force, 1);
        let mut prov_force = ScriptedConstraintProvider {
            active: true,
            forced: Some(22),
            allowed_tokens: vec![22],
            sample_calls: 0,
            gpu_checks: 0,
        };
        let r_force = run_generation_generic_constrained(
            &host_force,
            &prompt,
            &[],
            3,
            SamplingParams::greedy(),
            RequestPriority::Interactive,
            false,
            &[],
            false,
            None,
            None,
            None,
            &mut prov_force,
            |_| Ok(TokenStepDecision::Continue),
        )
        .unwrap();
        assert_eq!(r_force.generated_tokens, vec![22, 22, 22]);
        assert_eq!(prov_force.sample_calls, 0);
        assert_eq!(
            host_force.state.lock().unwrap().backend.lazy_logits_reads,
            0
        );

        let backend_need = MockSplitVerifyBackend::new(
            vocab,
            384,
            vec![(30, 0.99), (31, 0.99)],
            vec![(9, 0.99), (31, 0.99), (32, 0.99)],
            Box::new(|_, v| {
                let mut l = vec![0.0f32; v];
                l[9] = 8.0;
                l[25] = 6.0;
                l
            }),
        );
        let host_need = MockSlotHost::new(backend_need, 2);
        let mut prov_need = ScriptedConstraintProvider {
            active: true,
            forced: None,
            allowed_tokens: vec![25],
            sample_calls: 0,
            gpu_checks: 0,
        };
        let r_need = run_generation_generic_constrained(
            &host_need,
            &prompt,
            &[],
            2,
            SamplingParams::greedy(),
            RequestPriority::Interactive,
            false,
            &[],
            false,
            None,
            None,
            None,
            &mut prov_need,
            |_| Ok(TokenStepDecision::Continue),
        )
        .unwrap();
        assert_eq!(r_need.generated_tokens, vec![25, 25]);
        assert_eq!(host_need.state.lock().unwrap().backend.lazy_logits_reads, 1);

        let backend_stoch_force = MockSplitVerifyBackend::new(
            vocab,
            384,
            vec![(18, 0.99)],
            vec![(5, 0.99), (5, 0.99)],
            Box::new(|_, v| {
                let mut l = vec![0.0f32; v];
                l[5] = 6.0;
                l
            }),
        );
        let host_stoch = MockSlotHost::new(backend_stoch_force, 1);
        let mut prov_stoch = ScriptedConstraintProvider {
            active: true,
            forced: Some(18),
            allowed_tokens: vec![18],
            sample_calls: 0,
            gpu_checks: 0,
        };
        let stoch = SamplingParams {
            temperature: 0.7,
            top_p: 0.9,
            seed: 42,
            ..SamplingParams::greedy()
        };
        let r_stoch = run_generation_generic_constrained(
            &host_stoch,
            &prompt,
            &[],
            3,
            stoch,
            RequestPriority::Interactive,
            false,
            &[],
            false,
            None,
            None,
            None,
            &mut prov_stoch,
            |_| Ok(TokenStepDecision::Continue),
        )
        .unwrap();
        assert_eq!(r_stoch.generated_tokens, vec![18, 18, 18]);
        assert_eq!(prov_stoch.sample_calls, 0);
        assert_eq!(
            host_stoch.state.lock().unwrap().backend.eval_modes,
            vec![SplitVerifyMode::FullLogits]
        );

        let backend_adv = MockSplitVerifyBackend::new(
            vocab,
            384,
            vec![(40, 0.95)],
            vec![(41, 0.95), (41, 0.95)],
            Box::new(|_, v| {
                let mut l = vec![0.0f32; v];
                l[41] = 6.0;
                l
            }),
        );
        let host_adv = MockSlotHost::new(backend_adv, 2);
        let mut prov_adv = ScriptedConstraintProvider {
            active: true,
            forced: None,
            allowed_tokens: vec![41],
            sample_calls: 0,
            gpu_checks: 0,
        };
        let r_adv = run_generation_generic_constrained(
            &host_adv,
            &prompt,
            &[],
            10,
            SamplingParams::greedy(),
            RequestPriority::Interactive,
            false,
            &[],
            false,
            None,
            None,
            None,
            &mut prov_adv,
            |_| Ok(TokenStepDecision::Continue),
        )
        .unwrap();
        assert_eq!(r_adv.generated_tokens.len(), 10);
        let st_adv = host_adv.state.lock().unwrap();
        assert_eq!(st_adv.backend.draft_calls, 4);
        assert_eq!(st_adv.backend.decode_one_calls, 5);
    }

    #[test]
    fn gpu_sampler_fallbacks_and_suffix_lookup_counters_tracked() {
        let vocab = 64usize;
        let prompt = vec![1u32, 2, 3, 4];

        let backend_fb = MockSplitVerifyBackend::new(
            vocab,
            384,
            vec![(11, 0.99), (12, 0.99)],
            vec![(u32::MAX, 0.0), (15, 0.99), (13, 0.99)],
            Box::new(|row, v| {
                let mut l = vec![0.0f32; v];
                let pick = if row == 0 { 11 } else { 20 };
                l[pick] = 8.0;
                l
            }),
        );
        let host_fb = MockSlotHost::new(backend_fb, 2);
        let mut unmasked = ScriptedConstraintProvider {
            active: false,
            forced: None,
            allowed_tokens: Vec::new(),
            sample_calls: 0,
            gpu_checks: 0,
        };
        let r_fb = run_generation_generic_constrained(
            &host_fb,
            &prompt,
            &[],
            3,
            SamplingParams::greedy(),
            RequestPriority::Interactive,
            false,
            &[15],
            false,
            None,
            None,
            None,
            &mut unmasked,
            |_| Ok(TokenStepDecision::Continue),
        )
        .unwrap();
        assert_eq!(r_fb.generated_tokens, vec![11, 11, 20]);
        let st_fb = host_fb.state.lock().unwrap();
        assert_eq!(st_fb.gpu_sampler_stats.gpu_sampler_attempts, 2);
        assert_eq!(st_fb.gpu_sampler_stats.gpu_sampler_fallbacks_sentinel, 1);
        assert_eq!(st_fb.gpu_sampler_stats.gpu_sampler_fallbacks_banned, 1);
        assert_eq!(
            st_fb.gpu_sampler_stats.gpu_sampler_fallbacks_verify_replay,
            0
        );
        assert!(st_fb.suffix_stats.probes >= 1);
    }
}
