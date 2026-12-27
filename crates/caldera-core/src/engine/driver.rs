use crate::daemon::{DaemonRuntime, SchedulerClass};
use crate::engine::prefix_store::{
    V3_DISK_CKPT_GAP_TOKENS, V3PagedPrefixStore, find_best_parked_v3, park_prefix_v3,
    restore_prefix_v3,
};
use crate::engine::slots::{
    BatchCoordinator, DecodeBatchPlan, DecodePhaseGuard, DecodeStepOut, DraftChanceCalib,
    INTERACTIVE_PAIR_WINDOW, InFlightBatchGuard, PendingBatchDecode, PrefillTurnOutcome,
    PriorityLease, SeqSlotLease, SeqSlotTracker, cancel_atomic_ref, clamp_prefix_outside_images,
    extend_chunk_past_images, image_hashes_match_live_prefix, image_hashes_match_prefix,
    is_cancelled, longest_common_token_prefix, mtp_k0_sync_target, observe_loop_breaker_step,
    sample_logits_checked,
};
use crate::engine::{
    CalderaEngine, DebugTapSettings, LoadedModel, Mistral5Runtime, MtpBenchStats, RunResult,
    StepTokenInfo, TokenStepDecision, park_backend_slot_v3,
};
use crate::sampler::SamplingParams;
use crate::{CascadeUtilityGate, EngineError, PolicyConfig, RequestPriority};
use caldera_codec::{ConservativeLoopBreaker, ImageAttachment, LoopAction};
use caldera_cuda::{EagerDebugTap, GpuBuffer};
use caldera_hal::{log_info, log_warn};
use caldera_kv::MISTRAL5_SDSA_TOKENS_PER_PAGE;
use caldera_models::{
    CapturedTrace, CpuDenseGqaBackend, DenseGqaModel, DenseGqaScratch, DraftProposal,
    EncodedMediaSpan, ForwardStepOutput, GpuSampleSpec, HybridMoeGgufModel, MediaInput,
    Mistral5Model, Model, ModelBackend, ModelError, MuseGlimmerModel, Qwen4ImageEmbedSpan,
    Qwen4Model, StepBatchItem, compute_argmax_and_pmax, find_media_spans,
};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

pub const GENERIC_PREFILL_QUANTUM_TOKENS: usize = 512;
pub const MISTRAL5_CHUNK_TOKENS: usize = 384;
pub const MISTRAL5_PREFILL_CHUNK_TOKENS: usize = 8_192;

pub struct BackendRuntimeView<'a, B: ModelBackend> {
    pub backend: &'a mut B,
    pub trackers: &'a mut [SeqSlotTracker],
    pub v3_store: Option<&'a V3PagedPrefixStore>,
    pub mtp_stats: &'a mut MtpBenchStats,
    pub b2_batches_executed: &'a mut u64,
    pub ema_decode1_ms: &'a mut f64,
    pub abl4_hash: [u8; 32],
    pub adapter_hash: [u8; 32],
    pub tap_enabled: bool,
    pub debug_taps: DebugTapSettings,
    pub burst_stop_tokens: Vec<u32>,
    pub loop_breaker_events: &'a mut u64,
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
        cancel: Option<&AtomicBool>,
        should_yield_bg: &dyn Fn() -> bool,
    ) -> PrefillTurnOutcome<'_>;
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
    chunk_start: usize,
    chunk_end: usize,
) -> Vec<EncodedMediaSpan> {
    all_media
        .iter()
        .filter(|m| m.token_start >= chunk_start && m.token_end <= chunk_end)
        .map(|m| EncodedMediaSpan {
            token_start: m.token_start - chunk_start,
            token_end: m.token_end - chunk_start,
            media: Arc::clone(&m.media),
        })
        .collect()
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

#[allow(clippy::too_many_arguments)]
fn generic_preempt_bg_slot<'a, B: ModelBackend, H: BackendSlotHost<B>>(
    host: &'a H,
    priority: RequestPriority,
    capture_trace: bool,
    allow_bg_batch_2: bool,
    slot_lease: &mut Option<SeqSlotLease<'a>>,
    decode_phase: Option<&mut DecodePhaseGuard<'a>>,
    synced_tokens: &[u32],
    encoded_media: &[EncodedMediaSpan],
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
            if view.backend.seq_len(old_slot) > 0 {
                if let Some(store) = view.v3_store {
                    let _ = park_backend_slot_v3(
                        view.backend,
                        &mut view.trackers[old_slot],
                        store,
                        old_slot,
                        true,
                        true,
                    );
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
        Ok(tr.abl4_hash != view.abl4_hash
            || tr.adapter_hash != view.adapter_hash
            || tr.tokens != synced_tokens
            || !image_hashes_match_prefix(&tr.image_hashes, req_image_hashes, synced_tokens.len()))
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

        while pos < synced_tokens.len() {
            let raw_end = (pos + host.prefill_quantum_tokens()).min(synced_tokens.len());
            let end = extend_chunk_past_images(raw_end, req_image_hashes).min(synced_tokens.len());
            let slice = &synced_tokens[pos..end];
            let chunk_media = slice_media_for_chunk(encoded_media, pos, end);
            let _quantum = host
                .daemon()
                .gpu_scheduler
                .acquire_quantum(sched_cls.clone(), cancel_atomic_ref(cancel))?;
            let _gate = host.acquire_gate(priority);
            host.with_runtime(|view| {
                view.backend.bind_current_thread()?;
                if let Err(e) = view.backend.prefill_chunk(new_slot, slice, &chunk_media) {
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
            sample_spec: None,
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
    keep_target: usize,
    context_tokens: &[u32],
    encoded_media: &[EncodedMediaSpan],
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
            let candidates = view.trackers[seq_slot].candidate_rewind_positions(
                keep_target.min(view.backend.seq_len(seq_slot)),
                page_toks,
                req_image_hashes,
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

    let mut out_logits = Vec::new();
    while cursor < context_tokens.len() {
        let raw_end = (cursor + host.prefill_quantum_tokens()).min(context_tokens.len());
        let end = extend_chunk_past_images(raw_end, req_image_hashes).min(context_tokens.len());
        let slice = &context_tokens[cursor..end];
        let chunk_media = slice_media_for_chunk(encoded_media, cursor, end);
        let is_last = end == context_tokens.len();
        let _quantum = host
            .daemon()
            .gpu_scheduler
            .acquire_quantum(sched_cls.clone(), cancel_atomic_ref(cancel))?;
        let _gate = host.acquire_gate(priority);
        host.with_runtime(|view| {
            view.backend.bind_current_thread()?;
            let step = view.backend.prefill_chunk(seq_slot, slice, &chunk_media)?;
            view.trackers[seq_slot].tokens.extend_from_slice(slice);
            view.trackers[seq_slot].abl4_hash = view.abl4_hash;
            view.trackers[seq_slot].adapter_hash = view.adapter_hash;
            view.trackers[seq_slot].image_hashes = req_image_hashes
                .iter()
                .copied()
                .filter(|&(s, _, _)| s < end)
                .collect();
            view.trackers[seq_slot].record_ckpt_pos(end);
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
    mut on_prefill_progress: Option<&mut dyn FnMut(u32, u32, f64)>,
    mut is_mask_active: A,
    mut mask_logits: M,
    mut on_token: F,
) -> Result<RunResult, EngineError>
where
    B: ModelBackend,
    H: BackendSlotHost<B>,
    A: FnMut() -> bool,
    M: FnMut(&mut [f32]) -> Result<(), EngineError>,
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
    let (
        spec_depth,
        use_mtp,
        allow_bg_batch_2,
        start_mtp_acc,
        start_mtp_drafts,
        start_b2,
        start_exp_hits,
        start_exp_misses,
        prefill_abl4_hash,
        prefill_adapter_hash,
        max_draft_depth,
        page_tokens,
    ) = host.with_runtime(|view| {
        if !images.is_empty() && view.backend.as_vision().is_none() {
            return Err(EngineError::Invalid(
                "active model does not have a vision encoder".to_string(),
            ));
        }
        let max_df = view
            .backend
            .as_speculative()
            .map_or(0, |s| s.max_draft_depth());
        let eff_spec = if policy.use_mtp && policy.spec_depth > 0 && max_df > 0 {
            host.effective_spec_depth(policy.spec_depth, max_df)
        } else {
            0
        };
        let (eh, em) = view.backend.expert_cache_stats();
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
        Ok((
            eff_spec,
            policy.use_mtp,
            policy.allow_bg_batch_2,
            view.mtp_stats.total_accepted,
            view.mtp_stats.total_drafts,
            *view.b2_batches_executed,
            eh,
            em,
            view.abl4_hash,
            view.adapter_hash,
            max_df,
            pt,
        ))
    })?;

    let Some(initial_lease) = host.batch_coord().acquire_slot_cancellable(
        priority,
        allow_bg_batch_2,
        cancel_atomic_ref(cancel),
    ) else {
        return Ok(RunResult {
            prompt_tokens: prompt_tokens.len(),
            cached_tokens: 0,
            generated_tokens: Vec::new(),
            trace: None,
            ttft_ns: 0,
            decode_ns: 0,
            hit_max_tokens: false,
            expert_hit_pct: 100.0,
            mtp_accepted: 0,
            mtp_drafts: 0,
            batch_size: 1,
        });
    };
    let mut slot_lease = Some(initial_lease);
    let mut seq_slot = slot_lease.as_ref().unwrap().slot;

    let (encoded_media, req_image_hashes) = if images.is_empty() {
        (Vec::new(), Vec::new())
    } else {
        let _quantum = match host
            .daemon()
            .gpu_scheduler
            .acquire_quantum(sched_cls.clone(), cancel_atomic_ref(cancel))
        {
            Ok(q) => q,
            Err(_) if is_cancelled(cancel) => {
                return Ok(RunResult {
                    prompt_tokens: prompt_tokens.len(),
                    cached_tokens: 0,
                    generated_tokens: Vec::new(),
                    trace: None,
                    ttft_ns: 0,
                    decode_ns: 0,
                    hit_max_tokens: false,
                    expert_hit_pct: 100.0,
                    mtp_accepted: 0,
                    mtp_drafts: 0,
                    batch_size: 1,
                });
            }
            Err(e) => return Err(e),
        };
        let _gate = host.acquire_gate(priority);
        host.with_runtime(|view| {
            view.backend.bind_current_thread()?;
            let vis = view.backend.as_vision().ok_or_else(|| {
                EngineError::Invalid("active model does not have a vision encoder".to_string())
            })?;
            let placeholder_id = vis.placeholder_token_id();
            let spans = find_media_spans(prompt_tokens, placeholder_id);
            if spans.len() != images.len() {
                return Err(EngineError::Invalid(format!(
                    "prompt has {} media placeholder spans but {} images",
                    spans.len(),
                    images.len()
                )));
            }
            let mut out_media = Vec::with_capacity(images.len());
            let mut out_hashes = Vec::with_capacity(images.len());
            for (img, (start, end)) in images.iter().zip(spans) {
                let encoded = vis.encode_media(&MediaInput::Image {
                    bytes: img.bytes.clone(),
                    media_type: img.media_type.clone(),
                })?;
                if encoded.token_count != end - start {
                    return Err(EngineError::Invalid(format!(
                        "media placeholder span [{}..{}) of {} tokens does not match {} encoded media tokens",
                        start,
                        end,
                        end - start,
                        encoded.token_count
                    )));
                }
                out_hashes.push((start, end, encoded.content_hash));
                out_media.push(EncodedMediaSpan {
                    token_start: start,
                    token_end: end,
                    media: encoded,
                });
            }
            Ok((out_media, out_hashes))
        })?
    };

    let t_prefill_start = Instant::now();
    let matched_len = {
        host.daemon().sleep_gate.wait_while_sleeping();
        let _quantum = match host
            .daemon()
            .gpu_scheduler
            .acquire_quantum(sched_cls.clone(), cancel_atomic_ref(cancel))
        {
            Ok(q) => q,
            Err(_) if is_cancelled(cancel) => {
                return Ok(RunResult {
                    prompt_tokens: prompt_tokens.len(),
                    cached_tokens: 0,
                    generated_tokens: Vec::new(),
                    trace: None,
                    ttft_ns: t_prefill_start.elapsed().as_nanos() as u64,
                    decode_ns: 0,
                    hit_max_tokens: false,
                    expert_hit_pct: 100.0,
                    mtp_accepted: 0,
                    mtp_drafts: 0,
                    batch_size: 1,
                });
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

            let self_cands = if view.trackers[seq_slot].abl4_hash == abl4_h
                && view.trackers[seq_slot].adapter_hash == adapter_h
            {
                let live_len = view.backend.seq_len(seq_slot);
                let raw_lcp = longest_common_token_prefix(
                    &view.trackers[seq_slot].tokens,
                    prompt_tokens,
                    max_reuse.min(live_len),
                );
                let clamped = clamp_prefix_outside_images(raw_lcp, &req_image_hashes);
                view.trackers[seq_slot].candidate_rewind_positions(
                    clamped,
                    page_tokens,
                    &req_image_hashes,
                )
            } else {
                Vec::new()
            };

            let mut best_other: Option<(usize, Vec<usize>)> = None;
            for other_slot in 0..view.trackers.len() {
                if other_slot == seq_slot || busy_slots.get(other_slot).copied().unwrap_or(false) {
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
                let clamped = clamp_prefix_outside_images(raw_lcp, &req_image_hashes);
                let cands = view.trackers[other_slot].candidate_rewind_positions(
                    clamped,
                    page_tokens,
                    &req_image_hashes,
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

            if best_v3.is_none() {
                let top_self = self_cands.first().copied().unwrap_or(0);

                if let Some((other_slot, ref other_cands)) = best_other
                    && best_other_top > top_self
                {
                    for cand in other_cands {
                        if *cand <= top_self {
                            break;
                        }
                        if view.backend.seq_len(seq_slot) > 0
                            && let (Some(store), Some(parkable)) =
                                (view.v3_store, view.backend.as_prefix_parkable())
                        {
                            let _ = park_prefix_v3(
                                parkable,
                                store,
                                seq_slot,
                                &view.trackers[seq_slot],
                                false,
                            );
                        }
                        if view
                            .backend
                            .clone_seq_prefix(other_slot, seq_slot, *cand)
                            .unwrap_or(false)
                        {
                            view.trackers[seq_slot].tokens = prompt_tokens[..*cand].to_vec();
                            view.trackers[seq_slot].abl4_hash = abl4_h;
                            view.trackers[seq_slot].adapter_hash = adapter_h;
                            view.trackers[seq_slot].image_hashes = req_image_hashes
                                .iter()
                                .copied()
                                .filter(|&(s, _, _)| s < *cand)
                                .collect();
                            view.trackers[seq_slot].ckpt_positions.clear();
                            view.trackers[seq_slot].record_ckpt_pos(*cand);
                            return Ok(*cand);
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

                if let Some((other_slot, ref other_cands)) = best_other {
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

            if let (Some(hit), Some(store)) = (fallback_v3, view.v3_store) {
                if view.backend.seq_len(seq_slot) > 0
                    && let Some(parkable) = view.backend.as_prefix_parkable()
                {
                    let _ =
                        park_prefix_v3(parkable, store, seq_slot, &view.trackers[seq_slot], false);
                }
                if let Some(parkable) = view.backend.as_prefix_parkable()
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

    let final_park_boundary =
        if !capture_trace && page_tokens > 0 && prompt_tokens.len() > page_tokens {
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
        host.daemon().sleep_gate.wait_while_sleeping();
        let _quantum = match host
            .daemon()
            .gpu_scheduler
            .acquire_quantum(sched_cls.clone(), cancel_atomic_ref(cancel))
        {
            Ok(q) => q,
            Err(_) if is_cancelled(cancel) => {
                return Ok(RunResult {
                    prompt_tokens: prompt_tokens.len(),
                    cached_tokens: matched_len,
                    generated_tokens: Vec::new(),
                    trace: None,
                    ttft_ns: t_prefill_start.elapsed().as_nanos() as u64,
                    decode_ns: 0,
                    hit_max_tokens: false,
                    expert_hit_pct: 100.0,
                    mtp_accepted: 0,
                    mtp_drafts: 0,
                    batch_size: 1,
                });
            }
            Err(e) => return Err(e),
        };
        let _gate = host.acquire_gate(priority);
        let chunk_media = slice_media_for_chunk(&encoded_media, matched_len, prompt_tokens.len());
        let (step, trace_opt) = host.with_runtime(|mut view| {
            view.backend.bind_current_thread()?;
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
                return Ok((st, tr));
            }
            let st = view.backend.prefill_chunk(
                seq_slot,
                &prompt_tokens[matched_len..],
                &chunk_media,
            )?;
            view.trackers[seq_slot].tokens = prompt_tokens.to_vec();
            view.trackers[seq_slot].abl4_hash = view.abl4_hash;
            view.trackers[seq_slot].adapter_hash = view.adapter_hash;
            view.trackers[seq_slot].image_hashes = req_image_hashes.clone();
            view.trackers[seq_slot].record_ckpt_pos(prompt_tokens.len());
            Ok((st, None))
        })?;
        captured_trace = trace_opt;
        last_logits = step.logits_f32.unwrap_or_default();
    } else if matched_len < prompt_tokens.len() {
        let mut cursor = matched_len;
        let mut last_prefill_log = Instant::now();
        let mut prefill_turn = None;
        let mut t_prefill_compute: Option<Instant> = None;
        while cursor < prompt_tokens.len() {
            host.daemon().sleep_gate.wait_while_sleeping();
            if is_cancelled(cancel) {
                drop(prefill_turn);
                return Ok(RunResult {
                    prompt_tokens: prompt_tokens.len(),
                    cached_tokens: matched_len,
                    generated_tokens: Vec::new(),
                    trace: None,
                    ttft_ns: t_prefill_start.elapsed().as_nanos() as u64,
                    decode_ns: 0,
                    hit_max_tokens: false,
                    expert_hit_pct: 100.0,
                    mtp_accepted: 0,
                    mtp_drafts: 0,
                    batch_size: 1,
                });
            }
            if prefill_turn.is_some()
                && priority == RequestPriority::Background
                && (host.batch_coord().should_yield_for_interactive(seq_slot)
                    || host.should_yield_prefill(priority))
            {
                prefill_turn = None;
            }
            if prefill_turn.is_none() {
                match generic_preempt_bg_slot(
                    host,
                    priority,
                    capture_trace,
                    allow_bg_batch_2,
                    &mut slot_lease,
                    None,
                    &prompt_tokens[..cursor],
                    &encoded_media,
                    &req_image_hashes,
                    cancel,
                ) {
                    Ok(()) => {}
                    Err(_) if is_cancelled(cancel) => {
                        return Ok(RunResult {
                            prompt_tokens: prompt_tokens.len(),
                            cached_tokens: matched_len,
                            generated_tokens: Vec::new(),
                            trace: None,
                            ttft_ns: t_prefill_start.elapsed().as_nanos() as u64,
                            decode_ns: 0,
                            hit_max_tokens: false,
                            expert_hit_pct: 100.0,
                            mtp_accepted: 0,
                            mtp_drafts: 0,
                            batch_size: 1,
                        });
                    }
                    Err(e) => return Err(e),
                }
                seq_slot = slot_lease.as_ref().unwrap().slot;
                let yield_check = || host.batch_coord().should_yield_for_interactive(seq_slot);
                match host.acquire_prefill_turn(priority, cancel_atomic_ref(cancel), &yield_check) {
                    PrefillTurnOutcome::Acquired(g) => {
                        prefill_turn = Some(g);
                        if t_prefill_compute.is_none() {
                            t_prefill_compute = Some(Instant::now());
                        }
                    }
                    PrefillTurnOutcome::Cancelled => {
                        return Ok(RunResult {
                            prompt_tokens: prompt_tokens.len(),
                            cached_tokens: matched_len,
                            generated_tokens: Vec::new(),
                            trace: None,
                            ttft_ns: t_prefill_start.elapsed().as_nanos() as u64,
                            decode_ns: 0,
                            hit_max_tokens: false,
                            expert_hit_pct: 100.0,
                            mtp_accepted: 0,
                            mtp_drafts: 0,
                            batch_size: 1,
                        });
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
            let step_chunk = if co_resident_active {
                host.prefill_quantum_tokens()
            } else {
                host.prefill_max_solo_chunk_tokens()
            };
            let mut raw_end = (cursor + step_chunk).min(prompt_tokens.len());
            if let Some(park_pos) = final_park_boundary
                && cursor < park_pos
                && raw_end > park_pos
            {
                raw_end = park_pos;
            }
            let end = extend_chunk_past_images(raw_end, &req_image_hashes).min(prompt_tokens.len());
            let is_last = end == prompt_tokens.len();
            let slice = &prompt_tokens[cursor..end];
            let chunk_media = slice_media_for_chunk(&encoded_media, cursor, end);
            let can_fast_greedy_last = is_last
                && !is_mask_active()
                && active_sampling.temperature <= 0.0
                && !active_sampling.has_penalties()
                && active_sampling.banned_tokens.is_empty()
                && persistent_banned_tokens.is_empty();

            {
                let _quantum = match host
                    .daemon()
                    .gpu_scheduler
                    .acquire_quantum(sched_cls.clone(), cancel_atomic_ref(cancel))
                {
                    Ok(q) => q,
                    Err(_) if is_cancelled(cancel) => {
                        return Ok(RunResult {
                            prompt_tokens: prompt_tokens.len(),
                            cached_tokens: matched_len,
                            generated_tokens: Vec::new(),
                            trace: None,
                            ttft_ns: t_prefill_start.elapsed().as_nanos() as u64,
                            decode_ns: 0,
                            hit_max_tokens: false,
                            expert_hit_pct: 100.0,
                            mtp_accepted: 0,
                            mtp_drafts: 0,
                            batch_size: 1,
                        });
                    }
                    Err(e) => return Err(e),
                };
                let _gate = host.acquire_gate(priority);
                host.with_runtime(|view| {
                    view.backend.bind_current_thread()?;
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
                            let step = view.backend.prefill_chunk(seq_slot, slice, &chunk_media)?;
                            if is_last {
                                if can_fast_greedy_last && step.p_max > 0.0 {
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
                    if let Err(e) = chunk_res {
                        let _ = view.backend.reset_seq(seq_slot);
                        view.trackers[seq_slot] = SeqSlotTracker::default();
                        return Err(e);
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

                    if page_tokens > 0
                        && end >= page_tokens
                        && end.is_multiple_of(page_tokens)
                        && (Some(end) == final_park_boundary || is_last)
                        && let (Some(store), Some(parkable)) =
                            (view.v3_store, view.backend.as_prefix_parkable())
                    {
                        let _ = park_prefix_v3(
                            parkable,
                            store,
                            seq_slot,
                            &view.trackers[seq_slot],
                            false,
                        );
                    }
                    Ok(())
                })?;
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
        }
        drop(prefill_turn);
    }

    let ttft_ns = t_prefill_start.elapsed().as_nanos() as u64;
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
                &mut slot_lease,
                Some(&mut decode_phase),
                &context_tokens,
                &encoded_media,
                &req_image_hashes,
                cancel,
            ) {
                Ok(()) => {}
                Err(_) if is_cancelled(cancel) => break,
                Err(e) => return Err(e),
            }
            seq_slot = slot_lease.as_ref().unwrap().slot;
            decode_phase.ensure_active(seq_slot);

            let (tok_0, p_max_0) = if let Some(pair) = pre_sampled.take() {
                pair
            } else {
                for &bt in persistent_banned_tokens {
                    if let Some(slot) = last_logits.get_mut(bt as usize) {
                        *slot = f32::NEG_INFINITY;
                    }
                }
                if is_mask_active() {
                    mask_logits(&mut last_logits)?;
                }
                let pair = sample_logits_checked(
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
                        keep_target,
                        &context_tokens,
                        &encoded_media,
                        &req_image_hashes,
                        cancel,
                    ) {
                        Ok(l) => l,
                        Err(_) if is_cancelled(cancel) => break,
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
                        &mut slot_lease,
                        Some(&mut decode_phase),
                        &context_tokens[..synced_len],
                        &encoded_media,
                        &req_image_hashes,
                        cancel,
                    ) {
                        Ok(()) => {}
                        Err(_) if is_cancelled(cancel) => {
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
            let mask_now = is_mask_active();
            let (tap_enabled, burst_stop) =
                host.with_runtime(|view| Ok((view.tap_enabled, view.burst_stop_tokens.clone())))?;

            let can_spec = use_mtp
                && spec_depth > 0
                && max_draft_depth > 0
                && remaining > 0
                && !mask_now
                && !active_sampling.has_penalties()
                && active_sampling.top_k == 0
                && active_sampling.min_p <= 0.0
                && !capture_trace
                && !tap_enabled
                && !host.batch_coord().any_other_slot_in_decode(seq_slot);
            let want_draft = can_spec && req_utility_gate.should_draft();

            if !want_draft {
                let t_sd = Instant::now();
                let want_greedy = !mask_now
                    && active_sampling.temperature <= 0.0
                    && !active_sampling.has_penalties()
                    && active_sampling.banned_tokens.is_empty()
                    && !capture_trace
                    && !tap_enabled;
                let paired_spec_k = if want_greedy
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
                    paired_spec_k,
                    persistent_banned_tokens,
                    cancel,
                ) {
                    Ok(out) => out,
                    Err(_) if is_cancelled(cancel) => break,
                    Err(e) => return Err(e),
                };
                max_batch_seen = max_batch_seen.max(step_batch);
                let sd_ns = t_sd.elapsed().as_nanos() as u64;
                let mut burst_stopped = false;
                let mut did_burst = false;
                let mut did_rollback = false;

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
                                        keep_target,
                                        &context_tokens,
                                        &encoded_media,
                                        &req_image_hashes,
                                        cancel,
                                    ) {
                                        Ok(l) => l,
                                        Err(_) if is_cancelled(cancel) => {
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
                    Err(_) if is_cancelled(cancel) => break,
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

                    view.mtp_stats.spec_steps += 1;
                    view.mtp_stats.total_drafts += drafted_count as u64;
                    view.mtp_stats.total_accepted += outcome.accepted_tokens.len() as u64;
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
                    keep_target,
                    &context_tokens,
                    &encoded_media,
                    &req_image_hashes,
                    cancel,
                ) {
                    Ok(l) => l,
                    Err(_) if is_cancelled(cancel) => break,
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
                || is_mask_active()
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
                        Err(_) if is_cancelled(cancel) => break,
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
                        target_ctx.saturating_sub(1),
                        &context_tokens,
                        &encoded_media,
                        &req_image_hashes,
                        cancel,
                    ) {
                        Ok(l) => l,
                        Err(_) if is_cancelled(cancel) => break,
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
                if hashes_unchanged
                    && !capture_trace
                    && !view.tap_enabled
                    && !host.batch_coord().any_other_slot_busy(s)
                    && page_tokens > 0
                    && view.trackers[s].tokens.len() >= page_tokens
                    && cur_len >= page_tokens
                    && cur_len.is_multiple_of(page_tokens)
                    && let (Some(store), Some(parkable)) =
                        (view.v3_store, view.backend.as_prefix_parkable())
                {
                    let _ = park_prefix_v3(parkable, store, s, &view.trackers[s], false);
                }
            }

            let (eh1, em1) = view.backend.expert_cache_stats();
            let dh = eh1.saturating_sub(start_exp_hits);
            let dm = em1.saturating_sub(start_exp_misses);
            let hit_pct = if dh + dm > 0 {
                (dh as f64 / (dh + dm) as f64 * 100.0) as f32
            } else {
                100.0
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
            self.0
                .inner
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .policy
                .clone()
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
            cancel: Option<&AtomicBool>,
            should_yield_bg: &dyn Fn() -> bool,
        ) -> PrefillTurnOutcome<'_> {
            self.0
                .gate
                .acquire_prefill_turn(priority, cancel, should_yield_bg)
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
            guard.update_vram_peak();
            guard.apply_pending_vram_pressure(&eff, &self.0.pending_vram, &self.0.daemon);
            let _ = guard.enforce_vram_quota(&eff);
        }
    };
    (@vram keep) => {
        fn poll_vram_pressure(&self, protected_slots: &[bool], priority: RequestPriority) {
            self.0
                .poll_pending_vram_if_needed(protected_slots, priority);
        }
        fn finish_vram_quota(&self, _finished_slot: usize, protected_slots: &[bool]) {
            let mut guard = self.0.inner.lock().unwrap_or_else(|e| e.into_inner());
            guard.update_vram_peak();
            guard.apply_pending_vram_pressure(protected_slots, &self.0.pending_vram, &self.0.daemon);
            let _ = guard.enforce_vram_quota(protected_slots);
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
                abl4_hash,
                adapter_hash,
                tap_enabled,
                debug_taps,
                burst_stop_tokens,
                loop_breaker_events: &mut inner.loop_breaker_events,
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
            abl4_hash,
            adapter_hash,
            tap_enabled,
            debug_taps,
            burst_stop_tokens,
            loop_breaker_events: &mut inner.loop_breaker_events,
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

            for st in [&step0, &step1] {
                view.mtp_stats.spec_steps += 1;
                view.mtp_stats.total_drafts += st.drafted_count as u64;
                view.mtp_stats.total_accepted += st.accepted_draft_count as u64;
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

            *view.b2_batches_executed += 1;
            view.mtp_stats.spec_steps += 1;
            view.mtp_stats.total_drafts += (drafts_a.len() + drafts_b.len()) as u64;
            view.mtp_stats.total_accepted += (acc_a + acc_b) as u64;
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

fn compute_mistral5_image_hashes(
    model: &Mistral5Model,
    prompt_tokens: &[u32],
    images: &[ImageAttachment],
) -> Vec<(usize, usize, [u8; 32])> {
    if images.is_empty() {
        return Vec::new();
    }
    let Some(v_cfg) = model.vision_config() else {
        return Vec::new();
    };
    let blocks = caldera_models::mistral5::find_mistral_image_blocks(
        prompt_tokens,
        v_cfg.image_token_id,
        v_cfg.image_break_token_id,
        v_cfg.image_end_token_id,
    );
    blocks
        .iter()
        .zip(images.iter())
        .filter_map(|(pos, img)| {
            let start = *pos.first()?;
            let end = pos.last().copied()? + 1;
            Some((
                start,
                end,
                caldera_models::mistral5::VisionMediaCache::hash_bytes(&img.bytes),
            ))
        })
        .collect()
}

pub(crate) fn park_mistral5_slot_v3(
    m5: &mut Mistral5Runtime,
    seq_slot: usize,
    force_disk: bool,
) -> Result<(), EngineError> {
    if let Some(store) = m5.slots.v3_store.as_ref() {
        let pinned_pre = m5.model.pinned_prefill_ckpt(seq_slot);
        if let Some((_, tip_len)) = park_backend_slot_v3(
            &mut m5.model,
            &mut m5.slots.seq_trackers[seq_slot],
            store,
            seq_slot,
            force_disk,
            false,
        )? && let Some((ckpt_pos, ckpt_buf)) = pinned_pre
            && ckpt_pos < tip_len
        {
            let _ = crate::engine::park_extra_ckpt_v3(
                store,
                &m5.slots.seq_trackers[seq_slot],
                ckpt_pos,
                ckpt_buf,
                force_disk,
            );
        }
    }
    Ok(())
}

impl CalderaEngine {
    #[allow(clippy::too_many_arguments)]
    fn resync_mistral5_rollback(
        &self,
        seq_slot: usize,
        priority: RequestPriority,
        sched_cls: &SchedulerClass,
        keep_target: usize,
        context_tokens: &[u32],
        image_slices: &[&[u8]],
        req_image_hashes: &[(usize, usize, [u8; 32])],
        cancel: Option<&Arc<AtomicBool>>,
    ) -> Result<Vec<f32>, EngineError> {
        let _quantum = self
            .daemon
            .gpu_scheduler
            .acquire_quantum(sched_cls.clone(), cancel_atomic_ref(cancel))?;
        let _lease = self.gate.acquire(priority);
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let inner = &mut *guard;
        inner.bind_ctx()?;
        let abl4_h = inner.abl4_hash;
        let adapter_h = inner.adapter_hash;
        let mut tap = EagerDebugTap::disabled();
        let Some(LoadedModel::Mistral5(m5)) = inner.loaded_mut() else {
            return Err(EngineError::Invalid("unexpected model variant".to_string()));
        };
        let rewound = m5
            .model
            .ckpt_positions_le(seq_slot, keep_target)
            .into_iter()
            .find(|&p| {
                !req_image_hashes.iter().any(|&(s, e, _)| s < p && e > p)
                    && m5.model.rewind_seq_to_ckpt(seq_slot, p).unwrap_or(false)
            })
            .unwrap_or(0);
        if rewound == 0 {
            m5.model.reset_seq(seq_slot)?;
        }
        let mut p_cur = rewound;
        let mut rb_logits = Vec::new();
        while p_cur < context_tokens.len() {
            let mut p_end = (p_cur + MISTRAL5_CHUNK_TOKENS).min(context_tokens.len());
            if p_end < context_tokens.len()
                && let Some(&(_, ie, _)) = req_image_hashes
                    .iter()
                    .find(|&&(s, e, _)| s < p_end && e > p_end)
            {
                p_end = ie.min(context_tokens.len());
            }
            let fwd = if image_slices.is_empty() {
                m5.model
                    .prefill_seq(seq_slot, &context_tokens[p_cur..p_end], &mut tap)?
            } else {
                let (f_opt, _) = m5.model.prefill_seq_multimodal_window(
                    seq_slot,
                    context_tokens,
                    p_cur,
                    p_end,
                    image_slices,
                    false,
                    false,
                    &mut tap,
                )?;
                f_opt.unwrap()
            };
            if p_end == context_tokens.len() {
                rb_logits = fwd.logits;
            }
            p_cur = p_end;
        }
        m5.slots.seq_trackers[seq_slot] = SeqSlotTracker {
            tokens: context_tokens.to_vec(),
            abl4_hash: abl4_h,
            adapter_hash: adapter_h,
            image_hashes: req_image_hashes.to_vec(),
            ckpt_positions: Vec::new(),
        };
        Ok(rb_logits)
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_step_mistral5(
        &self,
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
            &self.batch_coord,
            &self.daemon,
            &self.model_config.model_id,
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
            INTERACTIVE_PAIR_WINDOW,
            cancel,
            |c| {
                self.gate.wait_until_no_interactive(c);
                self.daemon
                    .gpu_scheduler
                    .wait_until_no_interactive_or_aux(c);
            },
            |p| self.gate.should_yield(p),
            |cls, batch_prio, items, guard| {
                let _verify_guard = (items.len() == 2
                    && !tap_enabled
                    && items[0].want_greedy
                    && items[1].want_greedy
                    && items[0].paired_spec_k > 0
                    && items[1].paired_spec_k > 0)
                    .then(|| self.batch_coord.acquire_verify(items[0].seq_slot));
                let _q = match self
                    .daemon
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
                let _l = self.gate.acquire(batch_prio);
                if items.len() == 2 {
                    let a = &items[0];
                    let b = &items[1];
                    self.exec_paired_decode_m5(
                        a.seq_slot,
                        a.token,
                        a.want_greedy,
                        a.paired_spec_k,
                        &a.persistent_banned,
                        b.seq_slot,
                        b.token,
                        b.want_greedy,
                        b.paired_spec_k,
                        &b.persistent_banned,
                        guard,
                    )
                } else {
                    let a = &items[0];
                    let res = self.exec_single_decode_m5(
                        a.seq_slot,
                        a.token,
                        a.want_greedy,
                        a.sample_spec,
                        &a.persistent_banned,
                    );
                    match res {
                        Ok((out, ms)) => {
                            guard.finish_ok(Vec::new(), 1);
                            Ok((out, 1, ms))
                        }
                        Err(e) => {
                            guard.finish_err(e.to_string());
                            Err(e)
                        }
                    }
                }
            },
            || {
                let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(LoadedModel::Mistral5(m5)) = guard.loaded_ref() {
                    m5.slots.ema_decode1_ms.max(0.1)
                } else {
                    1.0
                }
            },
        )
    }

    fn exec_single_decode_m5(
        &self,
        seq_slot: usize,
        token: u32,
        want_greedy: bool,
        sample_spec: Option<GpuSampleSpec>,
        persistent_banned: &[u32],
    ) -> Result<(DecodeStepOut, f64), EngineError> {
        let t0 = Instant::now();
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let inner = &mut *guard;
        inner.bind_ctx()?;
        let mut tap = inner.build_tap(false);
        let abl4_h = inner.abl4_hash;
        let adapter_h = inner.adapter_hash;
        let use_greedy = want_greedy && !tap.is_enabled();
        let out = {
            let Some(LoadedModel::Mistral5(m5)) = inner.loaded_mut() else {
                return Err(EngineError::Invalid("unexpected model variant".to_string()));
            };
            let prev_mtp = mtp_k0_sync_target(
                m5.model.mistral5_config().nextn_depth > 0,
                m5.model.mtp_pos(seq_slot),
            )
            .and_then(|target_len| {
                m5.model
                    .save_seq_last_h_for_k0(seq_slot)
                    .map(|ok| ok.then_some(target_len))
                    .transpose()
            })
            .transpose()?;
            let use_sampled = !use_greedy
                && !tap.is_enabled()
                && sample_spec.is_some()
                && m5.model.supports_gpu_sampling();
            let step_out = if use_greedy {
                let mut g = m5.model.decode_batch_greedy(&[(seq_slot, token)])?;
                let (tok, p_max) = g.remove(0);
                if persistent_banned.contains(&tok) {
                    DecodeStepOut::Full(m5.model.read_logits_row(0)?)
                } else {
                    DecodeStepOut::Greedy(tok, p_max)
                }
            } else if use_sampled {
                let mut g = m5
                    .model
                    .decode_batch_sampled(&[(seq_slot, token)], sample_spec.unwrap())?;
                let (tok, p_max) = g.remove(0);
                if tok == u32::MAX || persistent_banned.contains(&tok) {
                    DecodeStepOut::Full(m5.model.read_logits_row(0)?)
                } else {
                    DecodeStepOut::Greedy(tok, p_max)
                }
            } else {
                let mut outs = m5.model.decode_batch(&[(seq_slot, token)], &mut tap)?;
                DecodeStepOut::Full(outs.remove(0).logits)
            };
            m5.slots.seq_trackers[seq_slot].tokens.push(token);
            m5.slots.seq_trackers[seq_slot].abl4_hash = abl4_h;
            m5.slots.seq_trackers[seq_slot].adapter_hash = adapter_h;
            if let Some(target_len) = prev_mtp {
                m5.model.commit_mtp_k0_gpu(seq_slot, target_len, token)?;
            }
            step_out
        };
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if let Some(LoadedModel::Mistral5(m5)) = inner.loaded_mut() {
            if m5.slots.ema_decode1_ms <= 0.0 {
                m5.slots.ema_decode1_ms = elapsed_ms;
            } else {
                m5.slots.ema_decode1_ms = 0.85 * m5.slots.ema_decode1_ms + 0.15 * elapsed_ms;
            }
        }
        inner.ngram_index.push(token);
        inner.update_vram_peak();
        Ok((out, elapsed_ms))
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_paired_decode_m5(
        &self,
        slot_a: usize,
        tok_a: u32,
        greedy_a: bool,
        spec_k_a: usize,
        banned_a: &[u32],
        slot_b: usize,
        tok_b: u32,
        greedy_b: bool,
        spec_k_b: usize,
        banned_b: &[u32],
        batch_guard: InFlightBatchGuard<'_>,
    ) -> Result<(DecodeStepOut, usize, f64), EngineError> {
        let t0 = Instant::now();
        let res = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let inner = &mut *guard;
            match inner.bind_ctx() {
                Err(e) => Err(e),
                Ok(()) => {
                    let mut tap = inner.build_tap(false);
                    let abl4_h = inner.abl4_hash;
                    let adapter_h = inner.adapter_hash;
                    let burst_stop = inner.paired_burst_stop_tokens.clone();
                    let use_greedy = greedy_a && greedy_b && !tap.is_enabled();
                    let call_res: Result<(DecodeStepOut, DecodeStepOut), EngineError> = (|| {
                        let Some(LoadedModel::Mistral5(m5)) = inner.loaded_mut() else {
                            return Err(EngineError::Invalid(
                                "unexpected model variant".to_string(),
                            ));
                        };
                        let has_mtp = m5.model.mistral5_config().nextn_depth > 0;
                        let adaptive_cap = if m5.paired_ema_p >= 0.88 {
                            3
                        } else if m5.paired_ema_p >= 0.78 {
                            2
                        } else {
                            1
                        };
                        let mut paired_k = spec_k_a.min(spec_k_b).min(adaptive_cap);
                        while paired_k > 0
                            && (!m5.model.can_verify_greedy_in_place(slot_a, 1 + paired_k)
                                || !m5.model.can_verify_greedy_in_place(slot_b, 1 + paired_k))
                        {
                            paired_k -= 1;
                        }
                        if use_greedy && paired_k > 0 && has_mtp {
                            let mtp_before_a = m5.model.mtp_pos(slot_a);
                            let mtp_before_b = m5.model.mtp_pos(slot_b);
                            let t_dr = Instant::now();
                            let drafts = m5.model.draft_mtp_batch_greedy(
                                &[(slot_a, tok_a), (slot_b, tok_b)],
                                paired_k,
                            )?;
                            let draft_ns = t_dr.elapsed().as_nanos() as u64;
                            let mut ver_a = Vec::with_capacity(1 + paired_k);
                            ver_a.push(tok_a);
                            ver_a.extend_from_slice(&drafts[0]);
                            let mut ver_b = Vec::with_capacity(1 + paired_k);
                            ver_b.push(tok_b);
                            ver_b.extend_from_slice(&drafts[1]);

                            let t_ver = Instant::now();
                            let bak_a = m5.model.verify_backup_ptr_for(slot_a);
                            let snap_a = m5.model.snapshot_seq_state(slot_a, bak_a)?;
                            let bak_b = m5.model.verify_backup_ptr_for(slot_b);
                            let snap_b = m5.model.snapshot_seq_state(slot_b, bak_b)?;
                            let g_all = m5.model.verify_batch_greedy(&[
                                (slot_a, ver_a.as_slice()),
                                (slot_b, ver_b.as_slice()),
                            ])?;
                            let verify_ns = t_ver.elapsed().as_nanos() as u64;

                            let t_rep = Instant::now();
                            let mut acc_a = 0usize;
                            let mut extra_a = Vec::with_capacity(paired_k);
                            for (idx, &dt) in drafts[0].iter().enumerate() {
                                let (gt, gp) = g_all[0][idx];
                                if gt == dt && !banned_a.contains(&gt) && !burst_stop.contains(&gt)
                                {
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
                                if gt == dt && !banned_b.contains(&gt) && !burst_stop.contains(&gt)
                                {
                                    extra_b.push((gt, gp));
                                    acc_b += 1;
                                } else {
                                    break;
                                }
                            }
                            let next_a = {
                                let (gt, gp) = g_all[0][acc_a];
                                if banned_a.contains(&gt) {
                                    DecodeStepOut::Full(m5.model.read_logits_row(acc_a)?)
                                } else {
                                    DecodeStepOut::Greedy(gt, gp)
                                }
                            };
                            let next_b = {
                                let (gt, gp) = g_all[1][acc_b];
                                if banned_b.contains(&gt) {
                                    DecodeStepOut::Full(
                                        m5.model.read_logits_row(1 + paired_k + acc_b)?,
                                    )
                                } else {
                                    DecodeStepOut::Greedy(gt, gp)
                                }
                            };
                            if acc_a < paired_k
                                && !m5.model.replay_gdp_only(slot_a, bak_a, snap_a, 1 + acc_a)?
                            {
                                m5.model.restore_seq_state(slot_a, bak_a, snap_a)?;
                                let _ = m5.model.prefill_seq_greedy(slot_a, &ver_a[..1 + acc_a])?;
                            }
                            if acc_b < paired_k
                                && !m5.model.replay_gdp_only(slot_b, bak_b, snap_b, 1 + acc_b)?
                            {
                                m5.model.restore_seq_state(slot_b, bak_b, snap_b)?;
                                let _ = m5.model.prefill_seq_greedy(slot_b, &ver_b[..1 + acc_b])?;
                            }
                            let replay_ns = t_rep.elapsed().as_nanos() as u64;

                            let t_cm = Instant::now();
                            let target_mtp_a = mtp_before_a + 1 + acc_a;
                            if !m5.model.commit_mtp_from_verify_gpu(
                                slot_a,
                                target_mtp_a,
                                mtp_before_a,
                                &ver_a,
                            )? {
                                let cur = m5.model.mtp_pos(slot_a);
                                m5.model.commit_mtp(slot_a, cur.min(target_mtp_a));
                            }
                            let target_mtp_b = mtp_before_b + 1 + acc_b;
                            if !m5.model.commit_mtp_from_verify_gpu(
                                slot_b,
                                target_mtp_b,
                                mtp_before_b,
                                &ver_b,
                            )? {
                                let cur = m5.model.mtp_pos(slot_b);
                                m5.model.commit_mtp(slot_b, cur.min(target_mtp_b));
                            }
                            let commit_ns = t_cm.elapsed().as_nanos() as u64;

                            m5.slots.seq_trackers[slot_a]
                                .tokens
                                .extend_from_slice(&ver_a[..1 + acc_a]);
                            m5.slots.seq_trackers[slot_a].abl4_hash = abl4_h;
                            m5.slots.seq_trackers[slot_a].adapter_hash = adapter_h;
                            m5.slots.seq_trackers[slot_b]
                                .tokens
                                .extend_from_slice(&ver_b[..1 + acc_b]);
                            m5.slots.seq_trackers[slot_b].abl4_hash = abl4_h;
                            m5.slots.seq_trackers[slot_b].adapter_hash = adapter_h;

                            m5.slots.b2_batches_executed += 1;
                            let trials = ((acc_a + 1).min(paired_k) + (acc_b + 1).min(paired_k))
                                .max(1) as f64;
                            let step_p = ((acc_a + acc_b) as f64) / trials;
                            m5.paired_ema_p = 0.75 * m5.paired_ema_p + 0.25 * step_p;
                            m5.slots.mtp_stats.spec_steps += 1;
                            m5.slots.mtp_stats.total_drafts += (2 * paired_k) as u64;
                            m5.slots.mtp_stats.total_accepted += (acc_a + acc_b) as u64;
                            m5.slots.mtp_stats.draft_ns += draft_ns;
                            m5.slots.mtp_stats.verify_ns += verify_ns;
                            m5.slots.mtp_stats.replay_ns += replay_ns;
                            m5.slots.mtp_stats.commit_ns += commit_ns;

                            return Ok((
                                DecodeStepOut::GreedyBurst {
                                    extra_tokens: extra_a,
                                    next: Box::new(next_a),
                                },
                                DecodeStepOut::GreedyBurst {
                                    extra_tokens: extra_b,
                                    next: Box::new(next_b),
                                },
                            ));
                        }

                        let prev_mtp_a = mtp_k0_sync_target(has_mtp, m5.model.mtp_pos(slot_a))
                            .and_then(|target_len| {
                                m5.model
                                    .save_seq_last_h_for_k0(slot_a)
                                    .map(|ok| ok.then_some(target_len))
                                    .transpose()
                            })
                            .transpose()?;
                        let prev_mtp_b = mtp_k0_sync_target(has_mtp, m5.model.mtp_pos(slot_b))
                            .and_then(|target_len| {
                                m5.model
                                    .save_seq_last_h_for_k0(slot_b)
                                    .map(|ok| ok.then_some(target_len))
                                    .transpose()
                            })
                            .transpose()?;
                        let (out_a, out_b) = if use_greedy {
                            let mut g = m5
                                .model
                                .decode_batch_greedy(&[(slot_a, tok_a), (slot_b, tok_b)])?;
                            let (tb, pb) = g.remove(1);
                            let (ta, pa) = g.remove(0);
                            let oa = if banned_a.contains(&ta) {
                                DecodeStepOut::Full(m5.model.read_logits_row(0)?)
                            } else {
                                DecodeStepOut::Greedy(ta, pa)
                            };
                            let ob = if banned_b.contains(&tb) {
                                DecodeStepOut::Full(m5.model.read_logits_row(1)?)
                            } else {
                                DecodeStepOut::Greedy(tb, pb)
                            };
                            (oa, ob)
                        } else {
                            let mut outs = m5
                                .model
                                .decode_batch(&[(slot_a, tok_a), (slot_b, tok_b)], &mut tap)?;
                            let ob = DecodeStepOut::Full(outs.remove(1).logits);
                            let oa = DecodeStepOut::Full(outs.remove(0).logits);
                            (oa, ob)
                        };
                        m5.slots.seq_trackers[slot_a].tokens.push(tok_a);
                        m5.slots.seq_trackers[slot_a].abl4_hash = abl4_h;
                        m5.slots.seq_trackers[slot_a].adapter_hash = adapter_h;
                        m5.slots.seq_trackers[slot_b].tokens.push(tok_b);
                        m5.slots.seq_trackers[slot_b].abl4_hash = abl4_h;
                        m5.slots.seq_trackers[slot_b].adapter_hash = adapter_h;
                        if let Some(target_len) = prev_mtp_a {
                            m5.model.commit_mtp_k0_gpu(slot_a, target_len, tok_a)?;
                        }
                        if let Some(target_len) = prev_mtp_b {
                            m5.model.commit_mtp_k0_gpu(slot_b, target_len, tok_b)?;
                        }
                        m5.slots.b2_batches_executed += 1;
                        Ok((out_a, out_b))
                    })(
                    );
                    if call_res.is_ok() {
                        inner.ngram_index.push(tok_a);
                        inner.ngram_index.push(tok_b);
                        inner.update_vram_peak();
                    }
                    call_res
                }
            }
        };

        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        match res {
            Ok((out_a, out_b)) => {
                batch_guard.finish_ok([(slot_b, out_b)], 2);
                Ok((out_a, 2, elapsed_ms))
            }
            Err(e) => {
                batch_guard.finish_err(e.to_string());
                Err(e)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn maybe_preempt_bg_slot_m5<'a>(
        &'a self,
        priority: RequestPriority,
        capture_trace: bool,
        allow_bg_batch_2: bool,
        slot_lease: &mut Option<SeqSlotLease<'a>>,
        decode_phase: Option<&mut DecodePhaseGuard<'a>>,
        synced_tokens: &[u32],
        image_slices: &[&[u8]],
        req_image_hashes: &[(usize, usize, [u8; 32])],
        cancel: Option<&Arc<AtomicBool>>,
    ) -> Result<(), EngineError> {
        if priority != RequestPriority::Background || capture_trace {
            return Ok(());
        }
        let old_slot = slot_lease
            .as_ref()
            .ok_or_else(|| EngineError::Invalid("missing seq slot lease".to_string()))?
            .slot;
        if !self.gate.should_yield(priority)
            && !self.batch_coord.should_yield_for_interactive(old_slot)
            && !self.daemon.gpu_scheduler.should_yield_background()
        {
            return Ok(());
        }
        {
            let _quantum = self.daemon.gpu_scheduler.acquire_quantum(
                SchedulerClass::Interactive {
                    model_id: self.model_config.model_id.clone(),
                },
                cancel_atomic_ref(cancel),
            )?;
            let _lease = self.gate.acquire(RequestPriority::Interactive);
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let inner = &mut *guard;
            inner.bind_ctx()?;
            if let Some(LoadedModel::Mistral5(m5)) = inner.loaded_mut()
                && m5.model.seq_len(old_slot) > 0
            {
                let _ = park_mistral5_slot_v3(m5, old_slot, true);
                m5.model.reset_seq(old_slot)?;
                m5.slots.seq_trackers[old_slot] = SeqSlotTracker::default();
            }
        }
        if let Some(dp) = decode_phase {
            dp.disarm();
        }
        *slot_lease = None;
        self.gate
            .wait_until_no_interactive(cancel_atomic_ref(cancel));
        self.daemon
            .gpu_scheduler
            .wait_until_no_interactive_or_aux(cancel_atomic_ref(cancel));
        self.batch_coord
            .wait_while_interactive(cancel_atomic_ref(cancel));

        let Some(new_lease) = self.batch_coord.acquire_slot_cancellable(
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

        let need_resync = {
            let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(LoadedModel::Mistral5(m5)) = guard.loaded_ref() {
                m5.slots.seq_trackers[new_slot].abl4_hash != guard.abl4_hash
                    || m5.slots.seq_trackers[new_slot].adapter_hash != guard.adapter_hash
                    || m5.slots.seq_trackers[new_slot].tokens != synced_tokens
                    || !image_hashes_match_prefix(
                        &m5.slots.seq_trackers[new_slot].image_hashes,
                        req_image_hashes,
                        synced_tokens.len(),
                    )
            } else {
                false
            }
        };
        if need_resync {
            let sched_cls = scheduler_class_for(&self.model_config.model_id, priority);
            let mut pos = {
                let _quantum = self
                    .daemon
                    .gpu_scheduler
                    .acquire_quantum(sched_cls.clone(), cancel_atomic_ref(cancel))?;
                let _lease = self.gate.acquire(priority);
                let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                let inner = &mut *guard;
                inner.bind_ctx()?;
                let abl4_h = inner.abl4_hash;
                let adapter_h = inner.adapter_hash;
                let mut restored = 0usize;
                if let Some(LoadedModel::Mistral5(m5)) = inner.loaded_mut() {
                    if !synced_tokens.is_empty()
                        && let Some(store) = m5.slots.v3_store.as_ref()
                    {
                        let mut probe = synced_tokens.to_vec();
                        probe.push(0);
                        if let Some(hit) = find_best_parked_v3(
                            store,
                            &probe,
                            req_image_hashes,
                            &adapter_h,
                            &abl4_h,
                            0,
                        ) && hit.token_count <= synced_tokens.len()
                            && let Some(tc) = restore_prefix_v3(
                                &mut m5.model,
                                store,
                                new_slot,
                                &m5.slots.seq_trackers[new_slot],
                                &hit,
                            )
                        {
                            m5.slots.seq_trackers[new_slot].tokens = synced_tokens[..tc].to_vec();
                            m5.slots.seq_trackers[new_slot].abl4_hash = abl4_h;
                            m5.slots.seq_trackers[new_slot].adapter_hash = adapter_h;
                            m5.slots.seq_trackers[new_slot].image_hashes = req_image_hashes
                                .iter()
                                .copied()
                                .filter(|&(s, _, _)| s < tc)
                                .collect();
                            restored = tc;
                        }
                    }
                    if restored == 0 {
                        m5.model.reset_seq(new_slot)?;
                        m5.slots.seq_trackers[new_slot].reset_with_hashes(abl4_h, adapter_h);
                    }
                }
                restored
            };
            let synced_imgs: Vec<&[u8]> = req_image_hashes
                .iter()
                .enumerate()
                .filter_map(|(idx, &(_, e, _))| {
                    if e <= synced_tokens.len() {
                        image_slices.get(idx).copied()
                    } else {
                        None
                    }
                })
                .collect();
            while pos < synced_tokens.len() {
                let mut end = (pos + MISTRAL5_CHUNK_TOKENS).min(synced_tokens.len());
                if end < synced_tokens.len()
                    && let Some(&(_, img_end, _)) = req_image_hashes
                        .iter()
                        .find(|&&(s, e, _)| s < end && e > end)
                {
                    end = img_end.min(synced_tokens.len());
                }
                let slice = &synced_tokens[pos..end];
                let _quantum = self
                    .daemon
                    .gpu_scheduler
                    .acquire_quantum(sched_cls.clone(), cancel_atomic_ref(cancel))?;
                let _lease = self.gate.acquire(priority);
                let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                let inner = &mut *guard;
                inner.bind_ctx()?;
                let abl4_h = inner.abl4_hash;
                let adapter_h = inner.adapter_hash;
                let mut tap = EagerDebugTap::disabled();
                if let Some(LoadedModel::Mistral5(m5)) = inner.loaded_mut() {
                    let res = if synced_imgs.is_empty() {
                        m5.model.prefill_seq(new_slot, slice, &mut tap).map(|_| ())
                    } else {
                        m5.model
                            .prefill_seq_multimodal_window(
                                new_slot,
                                synced_tokens,
                                pos,
                                end,
                                &synced_imgs,
                                true,
                                false,
                                &mut tap,
                            )
                            .map(|_| ())
                    };
                    if let Err(e) = res {
                        let _ = m5.model.reset_seq(new_slot);
                        m5.slots.seq_trackers[new_slot] = SeqSlotTracker::default();
                        return Err(e.into());
                    }
                    m5.slots.seq_trackers[new_slot]
                        .tokens
                        .extend_from_slice(slice);
                    m5.slots.seq_trackers[new_slot].abl4_hash = abl4_h;
                    m5.slots.seq_trackers[new_slot].adapter_hash = adapter_h;
                    m5.slots.seq_trackers[new_slot].image_hashes = req_image_hashes
                        .iter()
                        .copied()
                        .filter(|&(s, _, _)| s < end)
                        .collect();
                }
                pos = end;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_generation_mistral5<A, M, F>(
        &self,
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
        mut is_mask_active: A,
        mut mask_logits: M,
        mut on_token: F,
    ) -> Result<RunResult, EngineError>
    where
        A: FnMut() -> bool,
        M: FnMut(&mut [f32]) -> Result<(), EngineError>,
        F: FnMut(StepTokenInfo) -> Result<TokenStepDecision, EngineError>,
    {
        let sched_cls = scheduler_class_for(&self.model_config.model_id, priority);
        let image_slices: Vec<&[u8]> = images.iter().map(|img| img.bytes.as_slice()).collect();
        let (
            loop_mode,
            spec_depth,
            use_mtp,
            allow_bg_batch_2,
            start_expert_stats,
            start_mtp_acc,
            start_mtp_drafts,
            start_b2,
        ) = {
            let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if guard.policy.ctx_size > 0 && prompt_tokens.len() > guard.policy.ctx_size {
                return Err(EngineError::Invalid(format!(
                    "prompt length {} exceeds configured ctx_size {}",
                    prompt_tokens.len(),
                    guard.policy.ctx_size
                )));
            }
            let (exp_s, ma, md, b2) = if let Some(LoadedModel::Mistral5(m5)) = guard.loaded_ref() {
                if !images.is_empty() && !m5.model.has_vision() {
                    return Err(EngineError::Invalid(
                        "active model does not have a vision encoder".to_string(),
                    ));
                }
                (
                    m5.model.expert_cache_telemetry(),
                    m5.slots.mtp_stats.total_accepted,
                    m5.slots.mtp_stats.total_drafts,
                    m5.slots.b2_batches_executed,
                )
            } else {
                (Default::default(), 0, 0, 0)
            };
            (
                guard.policy.loop_breaker,
                guard.policy.spec_depth.min(4),
                guard.policy.use_mtp,
                guard.policy.allow_bg_batch_2,
                exp_s,
                ma,
                md,
                b2,
            )
        };
        let Some(initial_lease) = self.batch_coord.acquire_slot_cancellable(
            priority,
            allow_bg_batch_2,
            cancel_atomic_ref(cancel),
        ) else {
            return Ok(RunResult {
                prompt_tokens: prompt_tokens.len(),
                cached_tokens: 0,
                generated_tokens: Vec::new(),
                trace: None,
                ttft_ns: 0,
                decode_ns: 0,
                hit_max_tokens: false,
                expert_hit_pct: 100.0,
                mtp_accepted: 0,
                mtp_drafts: 0,
                batch_size: 1,
            });
        };
        let mut slot_lease = Some(initial_lease);
        let mut seq_slot = slot_lease.as_ref().unwrap().slot;

        let mut generated = Vec::with_capacity(max_new_tokens);
        let mut context_tokens = prompt_tokens.to_vec();
        let mut loop_breaker = ConservativeLoopBreaker::new(loop_mode);
        loop_breaker.max_nudges_before_terminate = 16;
        let mut active_sampling = sampling;
        let mut hit_max_tokens = false;
        let mut captured_trace: Option<CapturedTrace> = None;
        let mut pre_sampled: Option<(u32, f32)> = None;

        let t_prefill_start = Instant::now();
        let mut last_logits: Vec<f32> = Vec::new();
        let (mut matched_len, req_image_hashes) = {
            self.daemon.sleep_gate.wait_while_sleeping();
            let _quantum = match self
                .daemon
                .gpu_scheduler
                .acquire_quantum(sched_cls.clone(), cancel_atomic_ref(cancel))
            {
                Ok(q) => q,
                Err(_) if is_cancelled(cancel) => {
                    return Ok(RunResult {
                        prompt_tokens: prompt_tokens.len(),
                        cached_tokens: 0,
                        generated_tokens: Vec::new(),
                        trace: None,
                        ttft_ns: t_prefill_start.elapsed().as_nanos() as u64,
                        decode_ns: 0,
                        hit_max_tokens: false,
                        expert_hit_pct: 100.0,
                        mtp_accepted: 0,
                        mtp_drafts: 0,
                        batch_size: 1,
                    });
                }
                Err(e) => return Err(e),
            };
            let _lease = self.gate.acquire(priority);
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let inner = &mut *guard;
            inner.bind_ctx()?;
            let abl4_h = inner.abl4_hash;
            let adapter_h = inner.adapter_hash;
            let tap_enabled = inner.debug_taps.enabled;
            let Some(LoadedModel::Mistral5(m5)) = inner.loaded_mut() else {
                return Err(EngineError::Invalid("unexpected model variant".to_string()));
            };
            let req_imgs = compute_mistral5_image_hashes(&m5.model, prompt_tokens, images);

            let prev_len = m5.slots.seq_trackers[seq_slot].tokens.len();
            let candidate_len = if prev_len == prompt_tokens.len() {
                prev_len.saturating_sub(1)
            } else {
                prev_len
            };
            let can_reuse = !capture_trace
                && !tap_enabled
                && m5.slots.seq_trackers[seq_slot].abl4_hash == abl4_h
                && m5.slots.seq_trackers[seq_slot].adapter_hash == adapter_h
                && candidate_len > 0
                && prompt_tokens.starts_with(&m5.slots.seq_trackers[seq_slot].tokens)
                && image_hashes_match_prefix(
                    &m5.slots.seq_trackers[seq_slot].image_hashes,
                    &req_imgs,
                    candidate_len,
                );

            let matched = if can_reuse {
                candidate_len
            } else {
                let mut miss_lcp = 0usize;
                let live_rewind_target = if !capture_trace
                    && !tap_enabled
                    && m5.slots.seq_trackers[seq_slot].abl4_hash == abl4_h
                    && m5.slots.seq_trackers[seq_slot].adapter_hash == adapter_h
                    && prev_len >= MISTRAL5_SDSA_TOKENS_PER_PAGE
                    && prompt_tokens.len() > MISTRAL5_SDSA_TOKENS_PER_PAGE
                {
                    let prev_toks = &m5.slots.seq_trackers[seq_slot].tokens;
                    let max_cmp = prev_toks.len().min(prompt_tokens.len() - 1);
                    let mut lcp = 0usize;
                    while lcp < max_cmp && prev_toks[lcp] == prompt_tokens[lcp] {
                        lcp += 1;
                    }
                    miss_lcp = lcp;
                    m5.model
                        .ckpt_positions_le(seq_slot, lcp)
                        .into_iter()
                        .find(|&p| {
                            image_hashes_match_live_prefix(
                                &m5.slots.seq_trackers[seq_slot].image_hashes,
                                &req_imgs,
                                p,
                            )
                        })
                } else {
                    None
                };

                let other_slot = if m5.slots.seq_trackers.len() >= 2 && seq_slot < 2 {
                    Some(1 - seq_slot)
                } else {
                    None
                };
                let sibling_clone_target = if let Some(os) = other_slot
                    && !capture_trace
                    && !tap_enabled
                    && m5.slots.seq_trackers[os].abl4_hash == abl4_h
                    && m5.slots.seq_trackers[os].adapter_hash == adapter_h
                    && m5.slots.seq_trackers[os].tokens.len() >= MISTRAL5_SDSA_TOKENS_PER_PAGE
                    && prompt_tokens.len() > MISTRAL5_SDSA_TOKENS_PER_PAGE
                {
                    let other_toks = &m5.slots.seq_trackers[os].tokens;
                    let max_cmp = other_toks.len().min(prompt_tokens.len() - 1);
                    let mut lcp = 0usize;
                    while lcp < max_cmp && other_toks[lcp] == prompt_tokens[lcp] {
                        lcp += 1;
                    }
                    m5.model.ckpt_positions_le(os, lcp).into_iter().find(|&p| {
                        p > live_rewind_target.unwrap_or(0)
                            && image_hashes_match_live_prefix(
                                &m5.slots.seq_trackers[os].image_hashes,
                                &req_imgs,
                                p,
                            )
                    })
                } else {
                    None
                };

                let best_live_len = live_rewind_target
                    .unwrap_or(0)
                    .max(sibling_clone_target.unwrap_or(0));
                let best_parked = if !capture_trace && !tap_enabled {
                    m5.slots.v3_store.as_ref().and_then(|store| {
                        find_best_parked_v3(
                            store,
                            prompt_tokens,
                            &req_imgs,
                            &adapter_h,
                            &abl4_h,
                            best_live_len,
                        )
                    })
                } else {
                    None
                };

                let mut restored_len = 0usize;
                if best_parked.is_none()
                    && let (Some(os), Some(target_pos)) = (other_slot, sibling_clone_target)
                {
                    if m5.model.seq_len(seq_slot) > 0
                        && let Err(e) = park_mistral5_slot_v3(m5, seq_slot, true)
                    {
                        log_warn("park", &format!("slot={seq_slot} park failed: {e}"));
                    }
                    if m5
                        .model
                        .clone_seq_prefix_from_slot(seq_slot, os, target_pos)?
                    {
                        m5.slots.seq_trackers[seq_slot].tokens =
                            prompt_tokens[..target_pos].to_vec();
                        m5.slots.seq_trackers[seq_slot].abl4_hash = abl4_h;
                        m5.slots.seq_trackers[seq_slot].adapter_hash = adapter_h;
                        m5.slots.seq_trackers[seq_slot].image_hashes = req_imgs
                            .iter()
                            .copied()
                            .filter(|&(s, _, _)| s < target_pos)
                            .collect();
                        restored_len = target_pos;
                        log_info(
                            "cache",
                            &format!(
                                "slot={seq_slot} cloned_from={os} matched={target_pos} in_tok={}",
                                prompt_tokens.len(),
                            ),
                        );
                    }
                }
                if restored_len == 0
                    && best_parked.is_none()
                    && let Some(target_pos) = live_rewind_target
                    && m5.model.rewind_seq_to_ckpt(seq_slot, target_pos)?
                {
                    m5.slots.seq_trackers[seq_slot].truncate(target_pos);
                    restored_len = target_pos;
                }
                if restored_len == 0 {
                    let fallback_parked = best_parked.or_else(|| {
                        if !capture_trace && !tap_enabled {
                            m5.slots.v3_store.as_ref().and_then(|store| {
                                find_best_parked_v3(
                                    store,
                                    prompt_tokens,
                                    &req_imgs,
                                    &adapter_h,
                                    &abl4_h,
                                    0,
                                )
                            })
                        } else {
                            None
                        }
                    });
                    if m5.model.seq_len(seq_slot) > 0
                        && let Err(e) = park_mistral5_slot_v3(m5, seq_slot, true)
                    {
                        log_warn("park", &format!("slot={seq_slot} park failed: {e}"));
                    }
                    if let (Some(hit), Some(store)) =
                        (fallback_parked.as_ref(), m5.slots.v3_store.as_ref())
                        && let Some(token_count) = restore_prefix_v3(
                            &mut m5.model,
                            store,
                            seq_slot,
                            &m5.slots.seq_trackers[seq_slot],
                            hit,
                        )
                    {
                        m5.slots.seq_trackers[seq_slot].tokens =
                            prompt_tokens[..token_count].to_vec();
                        m5.slots.seq_trackers[seq_slot].abl4_hash = abl4_h;
                        m5.slots.seq_trackers[seq_slot].adapter_hash = adapter_h;
                        m5.slots.seq_trackers[seq_slot].image_hashes = req_imgs
                            .iter()
                            .copied()
                            .filter(|&(s, _, _)| s < token_count)
                            .collect();
                        restored_len = token_count;
                    }
                    if restored_len == 0 {
                        m5.model.reset_seq(seq_slot)?;
                        m5.slots.seq_trackers[seq_slot].reset_with_hashes(abl4_h, adapter_h);
                    }
                }
                if prompt_tokens.len().saturating_sub(restored_len) >= 4096 {
                    log_info(
                        "cache",
                        &format!(
                            "slot={seq_slot} in_tok={} prev_len={prev_len} lcp={miss_lcp} matched={restored_len} live_rewind={live_rewind_target:?} sibling={sibling_clone_target:?} imgs={}",
                            prompt_tokens.len(),
                            req_imgs.len(),
                        ),
                    );
                }
                restored_len
            };
            (matched, req_imgs)
        };

        if matched_len < prompt_tokens.len() {
            let mut cursor = matched_len;
            if cursor > 0 {
                let _quantum = match self
                    .daemon
                    .gpu_scheduler
                    .acquire_quantum(sched_cls.clone(), cancel_atomic_ref(cancel))
                {
                    Ok(q) => q,
                    Err(_) if is_cancelled(cancel) => {
                        return Ok(RunResult {
                            prompt_tokens: prompt_tokens.len(),
                            cached_tokens: matched_len,
                            generated_tokens: Vec::new(),
                            trace: None,
                            ttft_ns: t_prefill_start.elapsed().as_nanos() as u64,
                            decode_ns: 0,
                            hit_max_tokens: false,
                            expert_hit_pct: 100.0,
                            mtp_accepted: 0,
                            mtp_drafts: 0,
                            batch_size: 1,
                        });
                    }
                    Err(e) => return Err(e),
                };
                let _lease = self.gate.acquire(priority);
                let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                let inner = &mut *guard;
                inner.bind_ctx()?;
                if let Some(LoadedModel::Mistral5(m5)) = inner.loaded_mut()
                    && m5.model.seq_len(seq_slot) > cursor
                {
                    let backup = m5.model.verify_backup_ptr_for(seq_slot);
                    let cur_pos = m5.model.snapshot_seq_state(seq_slot, backup)?;
                    if cur_pos > cursor {
                        m5.model.reset_seq(seq_slot)?;
                        m5.slots.seq_trackers[seq_slot].tokens.clear();
                        m5.slots.seq_trackers[seq_slot].image_hashes.clear();
                        cursor = 0;
                        matched_len = 0;
                    }
                }
            }

            struct DeferredPrefillRefillGuard<'a> {
                engine: &'a CalderaEngine,
                armed: bool,
            }
            impl DeferredPrefillRefillGuard<'_> {
                fn flush(&mut self) {
                    if !self.armed {
                        return;
                    }
                    self.armed = false;
                    self.engine.daemon.sleep_gate.wait_while_sleeping();
                    let refill_cls = SchedulerClass::Interactive {
                        model_id: self.engine.model_config.model_id.clone(),
                    };
                    let Ok(_quantum) = self
                        .engine
                        .daemon
                        .gpu_scheduler
                        .acquire_quantum(refill_cls, None)
                    else {
                        return;
                    };
                    let _lease = self.engine.gate.acquire(RequestPriority::Interactive);
                    let mut guard = self.engine.inner.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(LoadedModel::Mistral5(m5)) = guard.loaded_mut() {
                        let _ = m5.model.finish_deferred_prefill_refill();
                    }
                }
            }
            impl Drop for DeferredPrefillRefillGuard<'_> {
                fn drop(&mut self) {
                    self.flush();
                }
            }
            let mut last_outer_prefill_log = Instant::now();
            let mut prefill_turn = None;
            let mut t_prefill_compute: Option<Instant> = None;
            let mut deferred_refill_guard = DeferredPrefillRefillGuard {
                engine: self,
                armed: false,
            };
            while cursor < prompt_tokens.len() {
                self.daemon.sleep_gate.wait_while_sleeping();
                if is_cancelled(cancel) {
                    drop(deferred_refill_guard);
                    drop(prefill_turn);
                    return Ok(RunResult {
                        prompt_tokens: prompt_tokens.len(),
                        cached_tokens: matched_len,
                        generated_tokens: Vec::new(),
                        trace: None,
                        ttft_ns: t_prefill_start.elapsed().as_nanos() as u64,
                        decode_ns: 0,
                        hit_max_tokens: false,
                        expert_hit_pct: 100.0,
                        mtp_accepted: 0,
                        mtp_drafts: 0,
                        batch_size: 1,
                    });
                }
                if prefill_turn.is_some()
                    && priority == RequestPriority::Background
                    && (self.batch_coord.should_yield_for_interactive(seq_slot)
                        || self.gate.should_yield_prefill(priority))
                {
                    deferred_refill_guard.flush();
                    prefill_turn = None;
                }
                if prefill_turn.is_none() {
                    match self.maybe_preempt_bg_slot_m5(
                        priority,
                        capture_trace,
                        allow_bg_batch_2,
                        &mut slot_lease,
                        None,
                        &prompt_tokens[..cursor],
                        &image_slices,
                        &req_image_hashes,
                        cancel,
                    ) {
                        Ok(()) => {}
                        Err(_) if is_cancelled(cancel) => {
                            drop(deferred_refill_guard);
                            return Ok(RunResult {
                                prompt_tokens: prompt_tokens.len(),
                                cached_tokens: matched_len,
                                generated_tokens: Vec::new(),
                                trace: None,
                                ttft_ns: t_prefill_start.elapsed().as_nanos() as u64,
                                decode_ns: 0,
                                hit_max_tokens: false,
                                expert_hit_pct: 100.0,
                                mtp_accepted: 0,
                                mtp_drafts: 0,
                                batch_size: 1,
                            });
                        }
                        Err(e) => return Err(e),
                    }
                    seq_slot = slot_lease.as_ref().unwrap().slot;
                    match self.gate.acquire_prefill_turn(
                        priority,
                        cancel_atomic_ref(cancel),
                        || self.batch_coord.should_yield_for_interactive(seq_slot),
                    ) {
                        PrefillTurnOutcome::Acquired(g) => {
                            prefill_turn = Some(g);
                            if t_prefill_compute.is_none() {
                                t_prefill_compute = Some(Instant::now());
                            }
                        }
                        PrefillTurnOutcome::Cancelled => {
                            drop(deferred_refill_guard);
                            return Ok(RunResult {
                                prompt_tokens: prompt_tokens.len(),
                                cached_tokens: matched_len,
                                generated_tokens: Vec::new(),
                                trace: None,
                                ttft_ns: t_prefill_start.elapsed().as_nanos() as u64,
                                decode_ns: 0,
                                hit_max_tokens: false,
                                expert_hit_pct: 100.0,
                                mtp_accepted: 0,
                                mtp_drafts: 0,
                                batch_size: 1,
                            });
                        }
                        PrefillTurnOutcome::YieldForInteractive => continue,
                    }
                }
                let mut protected = self.batch_coord.slot_busy_flags();
                if seq_slot < protected.len() {
                    protected[seq_slot] = true;
                }
                self.poll_pending_vram_if_needed(&protected, priority);

                let co_resident = self.daemon.active_vram_engine_count() > 1
                    || (priority == RequestPriority::Background
                        && self.batch_coord.has_other_interactive_slot(seq_slot));
                let step_chunk = if co_resident && !capture_trace {
                    MISTRAL5_CHUNK_TOKENS
                } else if cancel.is_some() && !capture_trace {
                    MISTRAL5_PREFILL_CHUNK_TOKENS
                } else {
                    prompt_tokens.len() - cursor
                };
                let mut end = (cursor + step_chunk).min(prompt_tokens.len());
                if end < prompt_tokens.len()
                    && let Some(&(_, img_end, _)) = req_image_hashes
                        .iter()
                        .find(|&&(s, e, _)| s < end && e > end)
                {
                    end = img_end.min(prompt_tokens.len());
                }
                let is_last = end == prompt_tokens.len();
                let slice = &prompt_tokens[cursor..end];

                {
                    let _quantum = match self
                        .daemon
                        .gpu_scheduler
                        .acquire_quantum(sched_cls.clone(), cancel_atomic_ref(cancel))
                    {
                        Ok(q) => q,
                        Err(_) if is_cancelled(cancel) => {
                            drop(deferred_refill_guard);
                            return Ok(RunResult {
                                prompt_tokens: prompt_tokens.len(),
                                cached_tokens: matched_len,
                                generated_tokens: Vec::new(),
                                trace: None,
                                ttft_ns: t_prefill_start.elapsed().as_nanos() as u64,
                                decode_ns: 0,
                                hit_max_tokens: false,
                                expert_hit_pct: 100.0,
                                mtp_accepted: 0,
                                mtp_drafts: 0,
                                batch_size: 1,
                            });
                        }
                        Err(e) => return Err(e),
                    };
                    let _lease = self.gate.acquire(priority);
                    let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                    let inner = &mut *guard;
                    inner.bind_ctx()?;
                    let tap_enabled = inner.debug_taps.enabled;
                    let mut tap = if is_last {
                        inner.build_tap(capture_trace)
                    } else {
                        EagerDebugTap::disabled()
                    };
                    let abl4_h = inner.abl4_hash;
                    let adapter_h = inner.adapter_hash;
                    let prefill_gpu_greedy = !is_mask_active()
                        && active_sampling.temperature <= 0.0
                        && !active_sampling.has_penalties()
                        && active_sampling.banned_tokens.is_empty()
                        && !capture_trace
                        && !tap_enabled;
                    let populate_mtp = use_mtp && spec_depth > 0 && !capture_trace && !tap_enabled;
                    if !is_last {
                        deferred_refill_guard.armed = true;
                    }
                    if prefill_gpu_greedy {
                        let (greedy_res, fallback_logits) = {
                            let Some(LoadedModel::Mistral5(m5)) = inner.loaded_mut() else {
                                return Err(EngineError::Invalid(
                                    "unexpected model variant".to_string(),
                                ));
                            };
                            m5.model.set_defer_wide_prefill_refill(!is_last);
                            let res = if image_slices.is_empty() {
                                if populate_mtp {
                                    m5.model.prefill_seq_greedy_with_mtp(seq_slot, slice)
                                } else {
                                    m5.model.prefill_seq_greedy(seq_slot, slice)
                                }
                            } else {
                                m5.model
                                    .prefill_seq_multimodal_window(
                                        seq_slot,
                                        prompt_tokens,
                                        cursor,
                                        end,
                                        &image_slices,
                                        true,
                                        populate_mtp,
                                        &mut tap,
                                    )
                                    .map(|(_, g_opt)| g_opt.unwrap())
                            };
                            let g = match res {
                                Ok(g) => g,
                                Err(e) => {
                                    let _ = m5.model.finish_deferred_prefill_refill();
                                    let _ = m5.model.reset_seq(seq_slot);
                                    m5.slots.seq_trackers[seq_slot] = SeqSlotTracker::default();
                                    deferred_refill_guard.armed = false;
                                    return Err(e.into());
                                }
                            };
                            if is_last {
                                deferred_refill_guard.armed = false;
                                m5.model.finish_deferred_prefill_refill()?;
                            }
                            m5.slots.seq_trackers[seq_slot]
                                .tokens
                                .extend_from_slice(slice);
                            m5.slots.seq_trackers[seq_slot].abl4_hash = abl4_h;
                            m5.slots.seq_trackers[seq_slot].adapter_hash = adapter_h;
                            m5.slots.seq_trackers[seq_slot].image_hashes = req_image_hashes
                                .iter()
                                .copied()
                                .filter(|&(s, _, _)| s < end)
                                .collect();
                            let fb = if is_last && persistent_banned_tokens.contains(&g.0) {
                                Some(m5.model.read_logits_row(0)?)
                            } else {
                                None
                            };
                            (g, fb)
                        };
                        for &tok in slice {
                            inner.ngram_index.push(tok);
                        }
                        if is_last {
                            if let Some(fb) = fallback_logits {
                                last_logits = fb;
                            } else {
                                pre_sampled = Some(greedy_res);
                            }
                        }
                    } else {
                        let fwd = {
                            let Some(LoadedModel::Mistral5(m5)) = inner.loaded_mut() else {
                                return Err(EngineError::Invalid(
                                    "unexpected model variant".to_string(),
                                ));
                            };
                            m5.model.set_defer_wide_prefill_refill(!is_last);
                            let res = if image_slices.is_empty() {
                                if populate_mtp {
                                    m5.model.prefill_seq_with_mtp(seq_slot, slice, &mut tap)
                                } else {
                                    m5.model.prefill_seq(seq_slot, slice, &mut tap)
                                }
                            } else {
                                m5.model
                                    .prefill_seq_multimodal_window(
                                        seq_slot,
                                        prompt_tokens,
                                        cursor,
                                        end,
                                        &image_slices,
                                        false,
                                        populate_mtp,
                                        &mut tap,
                                    )
                                    .map(|(f_opt, _)| f_opt.unwrap())
                            };
                            let fwd = match res {
                                Ok(fwd) => fwd,
                                Err(e) => {
                                    let _ = m5.model.finish_deferred_prefill_refill();
                                    let _ = m5.model.reset_seq(seq_slot);
                                    m5.slots.seq_trackers[seq_slot] = SeqSlotTracker::default();
                                    deferred_refill_guard.armed = false;
                                    return Err(e.into());
                                }
                            };
                            if is_last {
                                deferred_refill_guard.armed = false;
                                m5.model.finish_deferred_prefill_refill()?;
                            }
                            m5.slots.seq_trackers[seq_slot]
                                .tokens
                                .extend_from_slice(slice);
                            m5.slots.seq_trackers[seq_slot].abl4_hash = abl4_h;
                            m5.slots.seq_trackers[seq_slot].adapter_hash = adapter_h;
                            m5.slots.seq_trackers[seq_slot].image_hashes = req_image_hashes
                                .iter()
                                .copied()
                                .filter(|&(s, _, _)| s < end)
                                .collect();
                            fwd
                        };
                        for &tok in slice {
                            inner.ngram_index.push(tok);
                        }
                        if is_last {
                            if capture_trace || tap_enabled {
                                captured_trace = Some(CapturedTrace {
                                    model_id: self.model_config.model_id.clone(),
                                    prompt_tokens: prompt_tokens.to_vec(),
                                    hidden_size: (self.model_config.hidden_size * 3) as u32,
                                    vocab_size: self.model_config.vocab_size as u32,
                                    layers: fwd.layers,
                                    final_logits: fwd.logits.clone(),
                                });
                            }
                            last_logits = fwd.logits;
                        }
                    }
                    inner.update_vram_peak();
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
                    if cursor < prompt_tokens.len()
                        && last_outer_prefill_log.elapsed() >= Duration::from_millis(1500)
                    {
                        log_info(
                            "prefill",
                            &format!(
                                "done={done_new}/{total_new} tok_s={tok_s:.1} elapsed_s={secs:.2} chunk={step_chunk}"
                            ),
                        );
                        last_outer_prefill_log = Instant::now();
                    }
                }
            }
            drop(deferred_refill_guard);
            drop(prefill_turn);
            if !capture_trace
                && prompt_tokens.len() >= MISTRAL5_SDSA_TOKENS_PER_PAGE
                && !is_cancelled(cancel)
                && let Ok(_quantum) = self
                    .daemon
                    .gpu_scheduler
                    .acquire_quantum(sched_cls.clone(), cancel_atomic_ref(cancel))
            {
                let _lease = self.gate.acquire(priority);
                let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                let inner = &mut *guard;
                if !inner.debug_taps.enabled
                    && let Some(LoadedModel::Mistral5(m5)) = inner.loaded_mut()
                {
                    m5.model.pin_prefill_aligned_ckpt(seq_slot);
                }
            }
        }
        let ttft_ns = t_prefill_start.elapsed().as_nanos() as u64;

        let t_decode_start = Instant::now();
        let mut last_decode_log = t_decode_start;
        let mut last_decode_log_tok = 0usize;
        let decode_res: Result<(), EngineError> = (|| {
            if max_new_tokens == 0 {
                return Ok(());
            }

            let mut decode_phase = DecodePhaseGuard::enter(&self.batch_coord, seq_slot);
            let mut ngram_buf = Vec::with_capacity(8);
            let mut verify_logits_buf: Vec<f32> = Vec::new();
            let mut verify_h_buf: Vec<f32> = Vec::new();
            let vocab_size = self.model_config.vocab_size;
            let hidden_size = self.model_config.hidden_size;
            let mut req_utility_gate = CascadeUtilityGate::default();
            let mut req_ema_d1 = 0.0f64;
            const BASE_VER_MS: [f64; 9] =
                [0.0, 8.10, 9.48, 11.65, 14.80, 18.20, 21.00, 23.60, 25.80];
            let mut ver_ms_est: [f64; 9] = BASE_VER_MS;
            let mut ver_seen: [bool; 9] = [false; 9];
            let mut ver_hi_streak: [u8; 9] = [0; 9];
            let mut draft_step_ms: f64 = 0.80;
            let mut r_ema_tok: f64 = 1.45;
            let mut r_ema_ms: f64 = 10.5;
            let mut chance_calib = {
                let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(LoadedModel::Mistral5(m5)) = guard.loaded_ref() {
                    m5.chance_calib.clone()
                } else {
                    DraftChanceCalib::default()
                }
            };
            if !self.batch_coord.other_slot_busy(seq_slot) {
                let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                guard.utility_gate.reset();
            }

            loop {
                self.daemon.sleep_gate.wait_while_sleeping();
                if is_cancelled(cancel) {
                    break;
                }
                let mut protected = self.batch_coord.slot_busy_flags();
                if seq_slot < protected.len() {
                    protected[seq_slot] = true;
                }
                self.poll_pending_vram_if_needed(&protected, priority);

                if generated.len() >= max_new_tokens {
                    hit_max_tokens = true;
                    break;
                }
                match self.maybe_preempt_bg_slot_m5(
                    priority,
                    capture_trace,
                    allow_bg_batch_2,
                    &mut slot_lease,
                    Some(&mut decode_phase),
                    &context_tokens,
                    &image_slices,
                    &req_image_hashes,
                    cancel,
                ) {
                    Ok(()) => {}
                    Err(_) if is_cancelled(cancel) => break,
                    Err(e) => return Err(e),
                }
                seq_slot = slot_lease.as_ref().unwrap().slot;
                decode_phase.ensure_active(seq_slot);

                let (tok_0, p_max_0) = if let Some((t, p)) = pre_sampled.take() {
                    (t, p)
                } else {
                    for &bt in persistent_banned_tokens {
                        let idx = bt as usize;
                        if idx < last_logits.len() {
                            last_logits[idx] = f32::NEG_INFINITY;
                        }
                    }
                    if is_mask_active() {
                        mask_logits(&mut last_logits)?;
                    }
                    let (t, p) = sample_logits_checked(
                        &mut last_logits,
                        &context_tokens,
                        &active_sampling,
                        generated.len() as u64,
                    )?;
                    active_sampling.banned_tokens.clear();
                    (t, p)
                };

                let loop_action = {
                    let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                    observe_loop_breaker_step(
                        &mut loop_breaker,
                        tok_0,
                        p_max_0,
                        &mut active_sampling,
                        &mut inner.loop_breaker_events,
                    )
                };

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
                            if self.batch_coord.other_slot_busy(seq_slot) {
                                2
                            } else {
                                1
                            },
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
                        last_logits = match self.resync_mistral5_rollback(
                            seq_slot,
                            priority,
                            &sched_cls,
                            keep_target,
                            &context_tokens,
                            &image_slices,
                            &req_image_hashes,
                            cancel,
                        ) {
                            Ok(l) => l,
                            Err(_) if is_cancelled(cancel) => break,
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
                while self.gate.prefill_active_for(priority) {
                    if is_cancelled(cancel) {
                        cancel_in_prefill_pause = true;
                        break;
                    }
                    if priority == RequestPriority::Background
                        && self.batch_coord.should_yield_for_interactive(seq_slot)
                    {
                        let synced_len = context_tokens.len().saturating_sub(1);
                        match self.maybe_preempt_bg_slot_m5(
                            priority,
                            capture_trace,
                            allow_bg_batch_2,
                            &mut slot_lease,
                            Some(&mut decode_phase),
                            &context_tokens[..synced_len],
                            &image_slices,
                            &req_image_hashes,
                            cancel,
                        ) {
                            Ok(()) => {}
                            Err(_) if is_cancelled(cancel) => {
                                cancel_in_prefill_pause = true;
                                break;
                            }
                            Err(e) => return Err(e),
                        }
                        seq_slot = slot_lease.as_ref().unwrap().slot;
                        decode_phase.ensure_active(seq_slot);
                        continue;
                    }
                    self.gate.wait_while_prefill_active(
                        priority,
                        cancel_atomic_ref(cancel),
                        || {
                            priority == RequestPriority::Background
                                && self.batch_coord.should_yield_for_interactive(seq_slot)
                        },
                    );
                }
                if cancel_in_prefill_pause || is_cancelled(cancel) {
                    break;
                }

                let remaining = max_new_tokens - generated.len();
                let (tap_enabled, can_spec, want_draft) = {
                    let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                    let tap_en = guard.debug_taps.enabled;
                    let can_spec = spec_depth > 0
                        && remaining > 0
                        && !capture_trace
                        && !tap_en
                        && !self.batch_coord.other_slot_busy(seq_slot);
                    (
                        tap_en,
                        can_spec,
                        can_spec && req_utility_gate.should_draft(),
                    )
                };

                if !want_draft {
                    let t_sd = Instant::now();
                    let want_greedy = !is_mask_active()
                        && active_sampling.temperature <= 0.0
                        && !active_sampling.has_penalties()
                        && active_sampling.banned_tokens.is_empty()
                        && !capture_trace
                        && !tap_enabled;
                    let sample_spec = if !want_greedy
                        && !is_mask_active()
                        && active_sampling.temperature > 0.0
                        && active_sampling.top_k <= 1024
                        && !active_sampling.has_penalties()
                        && active_sampling.banned_tokens.is_empty()
                        && !capture_trace
                        && !tap_enabled
                    {
                        Some(GpuSampleSpec {
                            temperature: active_sampling.temperature,
                            top_p: active_sampling.top_p,
                            top_k: active_sampling.top_k as u32,
                            min_p: active_sampling.min_p,
                            seed: active_sampling.seed,
                            base_step: generated.len() as u64,
                        })
                    } else {
                        None
                    };
                    let paired_spec_k = if want_greedy
                        && allow_paired_spec
                        && use_mtp
                        && spec_depth > 0
                        && remaining >= 2
                    {
                        spec_depth.min(remaining.saturating_sub(1)).min(4)
                    } else {
                        0
                    };
                    let (step_out, _step_batch, d1_ms) = match self.decode_step_mistral5(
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
                        Err(_) if is_cancelled(cancel) => break,
                        Err(e) => return Err(e),
                    };
                    let sd_ns = t_sd.elapsed().as_nanos() as u64;
                    let mut burst_stopped = false;
                    let mut did_burst = false;
                    let mut did_rollback = false;
                    match step_out {
                        DecodeStepOut::Greedy(tok, p_max) => {
                            pre_sampled = Some((tok, p_max));
                        }
                        DecodeStepOut::Full(logits) => {
                            last_logits = logits;
                        }
                        DecodeStepOut::GreedyBurst { extra_tokens, next } => {
                            did_burst = true;
                            for (dtok, dpmax) in extra_tokens {
                                let d_action = {
                                    let mut inner =
                                        self.inner.lock().unwrap_or_else(|e| e.into_inner());
                                    observe_loop_breaker_step(
                                        &mut loop_breaker,
                                        dtok,
                                        dpmax,
                                        &mut active_sampling,
                                        &mut inner.loop_breaker_events,
                                    )
                                };
                                generated.push(dtok);
                                context_tokens.push(dtok);
                                match on_token(StepTokenInfo {
                                    step: generated.len() - 1,
                                    token_id: dtok,
                                    p_max: dpmax,
                                    loop_action: d_action,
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
                                        last_logits = match self.resync_mistral5_rollback(
                                            seq_slot,
                                            priority,
                                            &sched_cls,
                                            keep_target,
                                            &context_tokens,
                                            &image_slices,
                                            &req_image_hashes,
                                            cancel,
                                        ) {
                                            Ok(l) => l,
                                            Err(_) if is_cancelled(cancel) => {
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
                                if d_action == LoopAction::Terminate {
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
                                    DecodeStepOut::Greedy(tok, p_max) => {
                                        pre_sampled = Some((tok, p_max));
                                    }
                                    DecodeStepOut::Full(logits) => {
                                        last_logits = logits;
                                    }
                                    DecodeStepOut::GreedyBurst { .. } => {}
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
                        }
                        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                        if can_spec {
                            req_utility_gate.record_k0_step();
                            guard.utility_gate = req_utility_gate;
                        }
                        if let Some(LoadedModel::Mistral5(m5)) = guard.loaded_mut() {
                            m5.slots.mtp_stats.k0_steps += 1;
                            m5.slots.mtp_stats.single_decode_ns += sd_ns;
                        }
                    }
                    if burst_stopped {
                        break;
                    }
                    if did_rollback {
                        continue;
                    }
                    continue;
                }

                let spec_t0 = Instant::now();
                let max_k = spec_depth.min(remaining).min(4);
                let lookup_k = remaining.min(7);
                let r_rate = (r_ema_tok / r_ema_ms.max(0.1))
                    .max(1.0 / (ver_ms_est[1] + 0.5 * draft_step_ms));
                let _verify_guard = self.batch_coord.acquire_verify(seq_slot);
                let _quantum_spec = match self
                    .daemon
                    .gpu_scheduler
                    .acquire_quantum(sched_cls.clone(), cancel_atomic_ref(cancel))
                {
                    Ok(q) => q,
                    Err(_) if is_cancelled(cancel) => break,
                    Err(e) => return Err(e),
                };
                let t_dr = Instant::now();
                let (
                    draft_pairs,
                    neural_draft_count,
                    mtp_pos_before,
                    used_mtp,
                    sync_mtp,
                    used_lookup,
                    caps_before,
                    cont_step_ms,
                ) = {
                    let _lease = self.gate.acquire(priority);
                    let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                    let inner = &mut *guard;
                    inner.bind_ctx()?;
                    let match_len = inner.ngram_index.draft_with_match(
                        &context_tokens,
                        5,
                        lookup_k,
                        &mut ngram_buf,
                    );
                    let lookup_ready = match_len >= 6 && ngram_buf.len() >= 4;
                    let (caps_0, mtp_before, lookup_accepted, mtp_outcome) = {
                        let Some(LoadedModel::Mistral5(m5)) = inner.loaded_mut() else {
                            return Err(EngineError::Invalid(
                                "unexpected model variant".to_string(),
                            ));
                        };
                        let caps_0 = m5.model.graph_capture_count();
                        let mtp_before = m5.model.mtp_pos(seq_slot);
                        let can_lookup = lookup_ready
                            && m5
                                .model
                                .can_verify_greedy_in_place(seq_slot, 1 + ngram_buf.len());
                        let lookup_ok = if can_lookup {
                            if use_mtp {
                                m5.model
                                    .commit_mtp_tok0_from_last_h(seq_slot, mtp_before + 1, tok_0)
                                    .unwrap_or(false)
                            } else {
                                true
                            }
                        } else {
                            false
                        };
                        if lookup_ok {
                            (caps_0, mtp_before, true, None)
                        } else {
                            let res = if use_mtp && max_k >= 1 {
                                let initial_depth = chance_calib.prefuse_depth(
                                    max_k,
                                    &ver_ms_est,
                                    draft_step_ms,
                                    r_rate,
                                );
                                Some(m5.model.draft_mtp_adaptive_greedy_with_conf(
                                    seq_slot,
                                    tok_0,
                                    initial_depth,
                                    max_k,
                                    |pairs| {
                                        chance_calib.should_extend(
                                            pairs,
                                            max_k,
                                            &ver_ms_est,
                                            draft_step_ms,
                                            r_rate,
                                        )
                                    },
                                ))
                            } else {
                                None
                            };
                            (caps_0, mtp_before, false, res)
                        }
                    };
                    if lookup_accepted {
                        (
                            ngram_buf.iter().map(|&t| (t, 1.0f32)).collect(),
                            0usize,
                            mtp_before,
                            false,
                            use_mtp,
                            true,
                            caps_0,
                            None,
                        )
                    } else {
                        match mtp_outcome {
                            Some(Ok((mut pairs, cont_avg))) => {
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
                                        let ext_match = inner.ngram_index.draft_with_match(
                                            &ext_ctx,
                                            6,
                                            ext_room,
                                            &mut ngram_buf,
                                        );
                                        if ext_match >= 6 && !ngram_buf.is_empty() {
                                            let can_ext = matches!(
                                                inner.loaded_ref(),
                                                Some(LoadedModel::Mistral5(m5))
                                                    if m5.model.can_verify_greedy_in_place(
                                                        seq_slot,
                                                        1 + pairs.len() + ngram_buf.len(),
                                                    )
                                            );
                                            if can_ext {
                                                for &t in &ngram_buf {
                                                    pairs.push((t, 0.94));
                                                }
                                            }
                                        }
                                    }
                                }
                                (
                                    pairs, neural_n, mtp_before, true, true, false, caps_0,
                                    cont_avg,
                                )
                            }
                            Some(Err(_)) | None => {
                                inner.ngram_index.draft(
                                    &context_tokens,
                                    max_k.max(1),
                                    &mut ngram_buf,
                                );
                                (
                                    ngram_buf.iter().map(|&t| (t, 1.0f32)).collect(),
                                    0usize,
                                    mtp_before,
                                    false,
                                    false,
                                    false,
                                    caps_0,
                                    None,
                                )
                            }
                        }
                    }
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
                    let want_greedy = !is_mask_active()
                        && active_sampling.temperature <= 0.0
                        && !active_sampling.has_penalties()
                        && active_sampling.banned_tokens.is_empty()
                        && !capture_trace
                        && !tap_enabled;
                    let want_sampled_spec = if !want_greedy
                        && !is_mask_active()
                        && active_sampling.temperature > 0.0
                        && active_sampling.top_k <= 1024
                        && !active_sampling.has_penalties()
                        && active_sampling.banned_tokens.is_empty()
                        && !capture_trace
                        && !tap_enabled
                    {
                        Some(GpuSampleSpec {
                            temperature: active_sampling.temperature,
                            top_p: active_sampling.top_p,
                            top_k: active_sampling.top_k as u32,
                            min_p: active_sampling.min_p,
                            seed: active_sampling.seed,
                            base_step: generated.len() as u64,
                        })
                    } else {
                        None
                    };
                    let (step_out, did_capture) = {
                        let _lease = self.gate.acquire(priority);
                        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                        let inner = &mut *guard;
                        inner.bind_ctx()?;
                        let mut tap = inner.build_tap(false);
                        let abl4_h = inner.abl4_hash;
                        let adapter_h = inner.adapter_hash;
                        let use_greedy = want_greedy && !tap.is_enabled();
                        let Some(LoadedModel::Mistral5(m5)) = inner.loaded_mut() else {
                            return Err(EngineError::Invalid(
                                "unexpected model variant".to_string(),
                            ));
                        };
                        let use_sampled = !use_greedy
                            && !tap.is_enabled()
                            && want_sampled_spec.is_some()
                            && m5.model.supports_gpu_sampling();
                        let step_out = if use_greedy {
                            let mut g = m5.model.decode_batch_greedy(&[(seq_slot, tok_0)])?;
                            let (tok, p_max) = g.remove(0);
                            if persistent_banned_tokens.contains(&tok) {
                                Some(DecodeStepOut::Full(m5.model.read_logits_row(0)?))
                            } else {
                                Some(DecodeStepOut::Greedy(tok, p_max))
                            }
                        } else if use_sampled {
                            let mut g = m5.model.decode_batch_sampled(
                                &[(seq_slot, tok_0)],
                                want_sampled_spec.unwrap(),
                            )?;
                            let (tok, p_max) = g.remove(0);
                            if tok == u32::MAX || persistent_banned_tokens.contains(&tok) {
                                Some(DecodeStepOut::Full(m5.model.read_logits_row(0)?))
                            } else {
                                Some(DecodeStepOut::Greedy(tok, p_max))
                            }
                        } else if !tap.is_enabled() {
                            m5.model
                                .decode_single_into(seq_slot, tok_0, &mut last_logits)?;
                            None
                        } else {
                            let mut outs = m5.model.decode_batch(&[(seq_slot, tok_0)], &mut tap)?;
                            Some(DecodeStepOut::Full(outs.remove(0).logits))
                        };
                        m5.slots.seq_trackers[seq_slot].tokens.push(tok_0);
                        m5.slots.seq_trackers[seq_slot].abl4_hash = abl4_h;
                        m5.slots.seq_trackers[seq_slot].adapter_hash = adapter_h;
                        if used_mtp {
                            m5.model.commit_mtp(seq_slot, mtp_pos_before + 1);
                        }
                        let ver_ns = t_ver.elapsed().as_nanos() as u64;
                        m5.slots.mtp_stats.spec_steps += 1;
                        m5.slots.mtp_stats.draft_ns += draft_ns;
                        m5.slots.mtp_stats.verify_ns += ver_ns;
                        let did_cap = m5.model.graph_capture_count() != caps_before;
                        inner.ngram_index.push(tok_0);
                        inner.update_vram_peak();
                        (step_out, did_cap)
                    };
                    drop(_quantum_spec);
                    drop(_verify_guard);
                    match step_out {
                        None => {}
                        Some(DecodeStepOut::Greedy(tok, p_max)) => {
                            pre_sampled = Some((tok, p_max));
                            last_logits.clear();
                        }
                        Some(DecodeStepOut::Full(logits)) => {
                            last_logits = logits;
                        }
                        Some(DecodeStepOut::GreedyBurst { .. }) => {}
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

                let verify_k = (chosen_t - 1).min(draft_pairs.len());
                let drafts: Vec<u32> = draft_pairs.iter().take(verify_k).map(|&(t, _)| t).collect();
                let draft_confs: Vec<f32> =
                    draft_pairs.iter().take(verify_k).map(|&(_, c)| c).collect();

                let mut verify_tokens = Vec::with_capacity(1 + drafts.len());
                verify_tokens.push(tok_0);
                verify_tokens.extend_from_slice(&drafts);

                let can_gpu_greedy_verify = !is_mask_active()
                    && active_sampling.temperature <= 0.0
                    && !active_sampling.has_penalties()
                    && active_sampling.banned_tokens.is_empty()
                    && !capture_trace
                    && !tap_enabled
                    && verify_tokens.len() <= 8;
                let gpu_sampled_verify_spec = if !can_gpu_greedy_verify
                    && !is_mask_active()
                    && active_sampling.temperature > 0.0
                    && active_sampling.top_k <= 1024
                    && !active_sampling.has_penalties()
                    && active_sampling.banned_tokens.is_empty()
                    && !capture_trace
                    && !tap_enabled
                    && verify_tokens.len() <= 8
                {
                    Some(GpuSampleSpec {
                        temperature: active_sampling.temperature,
                        top_p: active_sampling.top_p,
                        top_k: active_sampling.top_k as u32,
                        min_p: active_sampling.min_p,
                        seed: active_sampling.seed,
                        base_step: generated.len() as u64,
                    })
                } else {
                    None
                };

                let t_ver = Instant::now();
                let (
                    snap_pos,
                    use_gpu_greedy_verify,
                    use_pinned_bufs,
                    full_outputs,
                    greedy_outputs,
                ) = {
                    let _lease = self.gate.acquire(priority);
                    let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                    let inner = &mut *guard;
                    inner.bind_ctx()?;
                    let mut tap = inner.build_tap(false);
                    let Some(LoadedModel::Mistral5(m5)) = inner.loaded_mut() else {
                        return Err(EngineError::Invalid("unexpected model variant".to_string()));
                    };
                    let backup = m5.model.verify_backup_ptr_for(seq_slot);
                    let snap_pos = m5.model.snapshot_seq_state(seq_slot, backup)?;
                    let in_place = m5
                        .model
                        .can_verify_greedy_in_place(seq_slot, verify_tokens.len());
                    let use_gpu_greedy = can_gpu_greedy_verify && in_place;
                    let use_gpu_sampled = !use_gpu_greedy
                        && in_place
                        && gpu_sampled_verify_spec.is_some()
                        && m5.model.supports_gpu_sampling();
                    if use_gpu_greedy {
                        let g = m5
                            .model
                            .verify_seq_tokens_greedy(seq_slot, &verify_tokens)?;
                        (snap_pos, true, false, Vec::new(), g)
                    } else if use_gpu_sampled {
                        let g = m5.model.verify_seq_tokens_sampled(
                            seq_slot,
                            &verify_tokens,
                            gpu_sampled_verify_spec.unwrap(),
                        )?;
                        (snap_pos, true, false, Vec::new(), g)
                    } else if !tap.is_enabled() {
                        m5.model.verify_seq_tokens_into(
                            seq_slot,
                            &verify_tokens,
                            &mut verify_logits_buf,
                            &mut verify_h_buf,
                        )?;
                        (snap_pos, false, true, Vec::new(), Vec::new())
                    } else {
                        let outputs =
                            m5.model
                                .verify_seq_tokens(seq_slot, &verify_tokens, &mut tap)?;
                        (snap_pos, false, false, outputs, Vec::new())
                    }
                };
                let verify_ns = t_ver.elapsed().as_nanos() as u64;
                drop(_quantum_spec);

                let mut accepted_drafts = 0usize;
                let mut stopped = false;
                let mut need_replay_logits = false;
                let mut pending_rollback: Option<(usize, Vec<u32>)> = None;

                let t_samp = Instant::now();
                for (idx, &draft_tok) in drafts.iter().enumerate() {
                    let (target, p_max) = if use_gpu_greedy_verify {
                        let g_pair = greedy_outputs[idx];
                        let mask_now = is_mask_active();
                        if g_pair.0 != u32::MAX
                            && !mask_now
                            && active_sampling.banned_tokens.is_empty()
                            && !persistent_banned_tokens.contains(&g_pair.0)
                        {
                            g_pair
                        } else {
                            let row_opt = {
                                let _lease = self.gate.acquire(priority);
                                let mut guard =
                                    self.inner.lock().unwrap_or_else(|e| e.into_inner());
                                let inner = &mut *guard;
                                inner.bind_ctx()?;
                                let Some(LoadedModel::Mistral5(m5)) = inner.loaded_ref() else {
                                    return Err(EngineError::Invalid(
                                        "unexpected model variant".to_string(),
                                    ));
                                };
                                m5.model.try_read_verify_logits_row(idx)?
                            };
                            let Some(mut row_logits) = row_opt else {
                                need_replay_logits = true;
                                break;
                            };
                            for &bt in persistent_banned_tokens {
                                let bi = bt as usize;
                                if bi < row_logits.len() {
                                    row_logits[bi] = f32::NEG_INFINITY;
                                }
                            }
                            if mask_now {
                                mask_logits(&mut row_logits)?;
                            }
                            let pair = sample_logits_checked(
                                &mut row_logits,
                                &context_tokens,
                                &active_sampling,
                                generated.len() as u64,
                            )?;
                            active_sampling.banned_tokens.clear();
                            pair
                        }
                    } else if use_pinned_bufs {
                        let row = &mut verify_logits_buf[idx * vocab_size..(idx + 1) * vocab_size];
                        for &bt in persistent_banned_tokens {
                            let bi = bt as usize;
                            if bi < row.len() {
                                row[bi] = f32::NEG_INFINITY;
                            }
                        }
                        if is_mask_active() {
                            mask_logits(row)?;
                        }
                        let pair = sample_logits_checked(
                            row,
                            &context_tokens,
                            &active_sampling,
                            generated.len() as u64,
                        )?;
                        active_sampling.banned_tokens.clear();
                        pair
                    } else {
                        let mut logits_i = full_outputs[idx].logits.clone();
                        for &bt in persistent_banned_tokens {
                            let bi = bt as usize;
                            if bi < logits_i.len() {
                                logits_i[bi] = f32::NEG_INFINITY;
                            }
                        }
                        if is_mask_active() {
                            mask_logits(&mut logits_i)?;
                        }
                        let pair = sample_logits_checked(
                            &mut logits_i,
                            &context_tokens,
                            &active_sampling,
                            generated.len() as u64,
                        )?;
                        active_sampling.banned_tokens.clear();
                        pair
                    };

                    if target == draft_tok {
                        accepted_drafts += 1;
                        let la = {
                            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                            observe_loop_breaker_step(
                                &mut loop_breaker,
                                draft_tok,
                                p_max,
                                &mut active_sampling,
                                &mut inner.loop_breaker_events,
                            )
                        };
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

                let mut replay_ns = 0u64;
                {
                    let _quantum_commit = self
                        .daemon
                        .gpu_scheduler
                        .acquire_quantum(sched_cls.clone(), None)?;
                    let _lease = self.gate.acquire(priority);
                    let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                    let inner = &mut *guard;
                    inner.bind_ctx()?;
                    let abl4_h = inner.abl4_hash;
                    let adapter_h = inner.adapter_hash;
                    let mut tap = inner.build_tap(false);
                    let Some(LoadedModel::Mistral5(m5)) = inner.loaded_mut() else {
                        return Err(EngineError::Invalid("unexpected model variant".to_string()));
                    };
                    let accepted_slice = &verify_tokens[..=accepted_drafts];
                    let mut mtp_replayed = false;
                    if accepted_drafts == drafts.len() {
                        if use_gpu_greedy_verify {
                            let g_last = greedy_outputs[accepted_drafts];
                            if g_last.0 != u32::MAX
                                && !is_mask_active()
                                && active_sampling.banned_tokens.is_empty()
                                && !persistent_banned_tokens.contains(&g_last.0)
                            {
                                pre_sampled = Some(g_last);
                                last_logits.clear();
                            } else if let Some(row) =
                                m5.model.try_read_verify_logits_row(accepted_drafts)?
                            {
                                last_logits = row;
                            } else {
                                let backup = m5.model.verify_backup_ptr_for(seq_slot);
                                m5.model.restore_seq_state(seq_slot, backup, snap_pos)?;
                                let replay_out = if sync_mtp {
                                    mtp_replayed = true;
                                    m5.model.prefill_seq_with_mtp(
                                        seq_slot,
                                        accepted_slice,
                                        &mut tap,
                                    )?
                                } else {
                                    m5.model.prefill_seq(seq_slot, accepted_slice, &mut tap)?
                                };
                                last_logits = replay_out.logits;
                            }
                        } else if use_pinned_bufs {
                            last_logits.clear();
                            last_logits.extend_from_slice(
                                &verify_logits_buf[accepted_drafts * vocab_size
                                    ..(accepted_drafts + 1) * vocab_size],
                            );
                        } else {
                            last_logits.clear();
                            last_logits.extend_from_slice(&full_outputs[accepted_drafts].logits);
                        }
                    } else {
                        let t_rep = Instant::now();
                        let backup = m5.model.verify_backup_ptr_for(seq_slot);
                        let fast_ok = if need_replay_logits {
                            false
                        } else {
                            m5.model.replay_gdp_only(
                                seq_slot,
                                backup,
                                snap_pos,
                                accepted_slice.len(),
                            )?
                        };
                        if fast_ok {
                            last_logits.clear();
                        } else {
                            m5.model.restore_seq_state(seq_slot, backup, snap_pos)?;
                            if use_gpu_greedy_verify && !need_replay_logits {
                                if sync_mtp {
                                    mtp_replayed = true;
                                    let _ = m5
                                        .model
                                        .prefill_seq_greedy_with_mtp(seq_slot, accepted_slice)?;
                                } else {
                                    let _ =
                                        m5.model.prefill_seq_greedy(seq_slot, accepted_slice)?;
                                }
                                last_logits.clear();
                            } else {
                                let replay_out = if sync_mtp {
                                    mtp_replayed = true;
                                    m5.model.prefill_seq_with_mtp(
                                        seq_slot,
                                        accepted_slice,
                                        &mut tap,
                                    )?
                                } else {
                                    m5.model.prefill_seq(seq_slot, accepted_slice, &mut tap)?
                                };
                                last_logits = replay_out.logits;
                            }
                        }
                        replay_ns = t_rep.elapsed().as_nanos() as u64;
                    }
                    m5.slots.seq_trackers[seq_slot]
                        .tokens
                        .extend_from_slice(accepted_slice);
                    m5.slots.seq_trackers[seq_slot].abl4_hash = abl4_h;
                    m5.slots.seq_trackers[seq_slot].adapter_hash = adapter_h;

                    let t_cm = Instant::now();
                    if sync_mtp && !mtp_replayed {
                        let target_mtp_len = mtp_pos_before + 1 + accepted_drafts;
                        let gpu_committed = m5.model.commit_mtp_from_verify_gpu(
                            seq_slot,
                            target_mtp_len,
                            mtp_pos_before,
                            &verify_tokens,
                        )?;
                        if !gpu_committed {
                            let cur_mtp_pos = m5.model.mtp_pos(seq_slot);
                            let have_h = (use_pinned_bufs && !verify_h_buf.is_empty())
                                || !full_outputs.is_empty();
                            if target_mtp_len > cur_mtp_pos && have_h {
                                let mut tail_pairs: Vec<(u32, &[f32])> =
                                    Vec::with_capacity(target_mtp_len - cur_mtp_pos);
                                for p in cur_mtp_pos..target_mtp_len {
                                    let rel = p.saturating_sub(mtp_pos_before);
                                    if rel > 0 && rel < verify_tokens.len() {
                                        let h_slice = if use_pinned_bufs {
                                            &verify_h_buf
                                                [(rel - 1) * hidden_size..rel * hidden_size]
                                        } else {
                                            full_outputs[rel - 1].h_final.as_slice()
                                        };
                                        tail_pairs.push((verify_tokens[rel], h_slice));
                                    }
                                }
                                if tail_pairs.len() == target_mtp_len - cur_mtp_pos {
                                    m5.model.commit_mtp_synced(
                                        seq_slot,
                                        target_mtp_len,
                                        &tail_pairs,
                                    )?;
                                } else {
                                    m5.model.commit_mtp(seq_slot, cur_mtp_pos);
                                }
                            } else {
                                m5.model
                                    .commit_mtp(seq_slot, cur_mtp_pos.min(target_mtp_len));
                            }
                        }
                    }
                    let commit_ns = t_cm.elapsed().as_nanos() as u64;

                    m5.slots.mtp_stats.spec_steps += 1;
                    m5.slots.mtp_stats.total_drafts += drafts.len() as u64;
                    m5.slots.mtp_stats.total_accepted += accepted_drafts as u64;
                    if accepted_drafts == drafts.len() {
                        m5.slots.mtp_stats.full_accepts += 1;
                    } else {
                        m5.slots.mtp_stats.partial_replays += 1;
                    }
                    m5.slots.mtp_stats.draft_ns += draft_ns;
                    m5.slots.mtp_stats.verify_ns += verify_ns;
                    m5.slots.mtp_stats.replay_ns += replay_ns;
                    m5.slots.mtp_stats.commit_ns += commit_ns;
                    m5.slots.mtp_stats.sample_ns += sample_ns;

                    for &tok in accepted_slice {
                        inner.ngram_index.push(tok);
                    }
                    inner.update_vram_peak();
                }

                drop(_verify_guard);
                let total_step_ms = spec_t0.elapsed().as_secs_f64() * 1000.0;
                {
                    let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                    let did_capture = if let Some(LoadedModel::Mistral5(m5)) = guard.loaded_ref() {
                        m5.model.graph_capture_count() != caps_before
                    } else {
                        false
                    };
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
                        let ver_obs_ms = ((verify_ns + replay_ns) as f64) * 1e-6 + async_tail_ms;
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
                                ver_ms_est[t_used] = 0.75 * ver_ms_est[t_used] + 0.25 * ver_obs_ms;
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
                        guard.utility_gate = req_utility_gate;
                        if let Some(LoadedModel::Mistral5(m5)) = guard.loaded_mut() {
                            m5.chance_calib = chance_calib.clone();
                        }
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
                    last_logits = match self.resync_mistral5_rollback(
                        seq_slot,
                        priority,
                        &sched_cls,
                        keep_target,
                        &context_tokens,
                        &image_slices,
                        &req_image_hashes,
                        cancel,
                    ) {
                        Ok(l) => l,
                        Err(_) if is_cancelled(cancel) => break,
                        Err(e) => return Err(e),
                    };
                    loop_breaker.reset();
                    continue;
                }

                if stopped {
                    break;
                }
            }
            Ok(())
        })();

        let decode_ns = t_decode_start.elapsed().as_nanos() as u64;
        let owned_slot = slot_lease.as_ref().map(|l| l.slot);

        if decode_res.is_ok()
            && let Some(s) = owned_slot
            && !capture_trace
            && !self.batch_coord.other_slot_busy(s)
        {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let inner = &mut *guard;
            if !inner.debug_taps.enabled
                && let Some(LoadedModel::Mistral5(m5)) = inner.loaded_mut()
            {
                let tracker_len = m5.slots.seq_trackers[s].tokens.len();
                if tracker_len >= MISTRAL5_SDSA_TOKENS_PER_PAGE
                    && let Some(park_pos) = m5
                        .model
                        .ckpt_positions_le(s, tracker_len)
                        .into_iter()
                        .find(|&p| {
                            !m5.slots.seq_trackers[s]
                                .image_hashes
                                .iter()
                                .any(|&(st, en, _)| st < p && en > p)
                        })
                    && park_pos >= V3_DISK_CKPT_GAP_TOKENS
                    && let Err(e) = park_mistral5_slot_v3(m5, s, false)
                {
                    log_warn("park", &format!("post-decode slot={s} park failed: {e}"));
                }
            }
        }

        let (expert_hit_pct, mtp_accepted, mtp_drafts, batch_size) = {
            let _quantum = self.daemon.gpu_scheduler.acquire_quantum(
                SchedulerClass::Interactive {
                    model_id: self.model_config.model_id.clone(),
                },
                None,
            )?;
            let _lease = self.gate.acquire(RequestPriority::Interactive);
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let inner = &mut *guard;
            if decode_res.is_err()
                && let Some(s) = owned_slot
                && let Some(LoadedModel::Mistral5(m5)) = inner.loaded_mut()
            {
                let _ = m5.model.reset_seq(s);
                m5.slots.seq_trackers[s] = SeqSlotTracker::default();
            }
            let metrics = if let Some(LoadedModel::Mistral5(m5)) = inner.loaded_ref() {
                let end_exp = m5.model.expert_cache_telemetry();
                let dl = end_exp
                    .total_lookups
                    .saturating_sub(start_expert_stats.total_lookups);
                let dh = end_exp
                    .total_vram_hits
                    .saturating_sub(start_expert_stats.total_vram_hits);
                let hit_pct = if dl > 0 {
                    (dh as f64 / dl as f64 * 100.0) as f32
                } else if end_exp.total_lookups > 0 {
                    end_exp.hit_rate_pct as f32
                } else {
                    100.0
                };
                let ma = m5
                    .slots
                    .mtp_stats
                    .total_accepted
                    .saturating_sub(start_mtp_acc);
                let md = m5
                    .slots
                    .mtp_stats
                    .total_drafts
                    .saturating_sub(start_mtp_drafts);
                let bs = if m5.slots.b2_batches_executed > start_b2 {
                    2
                } else {
                    1
                };
                (hit_pct, ma, md, bs)
            } else {
                (100.0, 0, 0, 1)
            };
            let mut protected = self.batch_coord.slot_busy_flags();
            if let Some(s) = owned_slot
                && s < protected.len()
            {
                protected[s] = true;
            }
            inner.update_vram_peak();
            inner.apply_pending_vram_pressure(&protected, &self.pending_vram, &self.daemon);
            let _ = inner.enforce_vram_quota(&protected);
            metrics
        };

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
}
