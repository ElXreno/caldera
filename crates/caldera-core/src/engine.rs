use crate::sampler::{SamplingParams, apply_token_penalties, sample_next_token_checked};
use crate::{CascadeUtilityGate, EngineError, PolicyConfig, RequestPriority, is_basalt_path};
use caldera_codec::{
    ConservativeLoopBreaker, ImageAttachment, LoopAction, Ngram4Index,
    take_pending_images_for_tokens,
};
use caldera_cuda::{
    CoarseVmmPool, CuDevicePtr, CudaRuntime, EagerDebugTap, KernelLibrary, NvrtcGemmBackend,
    TwoSidedSuperblockArena,
};
use caldera_formats::{Abl4File, BasaltFile, DenseLoraFile, SafetensorsModel};
use caldera_hal::{
    DType, FsKind, HardwareCaps, NvmlVramWatcher, PsiMemoryMonitor, RamAction, RamBudgetController,
    SleepMonitor, VramAction, VramSnapshot, detect_fs_kind, log_debug, log_info, log_warn,
    read_mem_snapshot,
};
use caldera_io::{
    DirectUringReader, MISTRAL5_GDP_CHECKPOINT_BYTES, PrefixParkReader, park_bundle_path,
};
use caldera_kv::{
    BlockHash, ExpertCacheBank, KvPageHandle, MAX_KV_PAGE_BYTES, MIN_KV_PAGE_BYTES,
    MISTRAL5_SDSA_TOKENS_PER_PAGE, PagedKvAllocator, PrefixDag, PrefixNode,
};
use caldera_models::common::adapters::load_abliteration_adapter;
use caldera_models::{
    CapturedTrace, CpuDenseGqaRef, CpuMistral5Ref, CpuMuseGlimmerRef, CpuQwen4Ref, DenseGqaModel,
    DenseGqaScratch, MemAuditSnapshot, Mistral5LoadOptions, Mistral5Model, Mistral5PhaseProfile,
    Model, ModelArch, ModelConfig, ModelError, MuseGlimmerLoadOptions, MuseGlimmerModel,
    Qwen4ImageEmbedSpan, Qwen4LoadOptions, Qwen4Model, capture_mem_audit,
};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::mem::ManuallyDrop;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime};

static V2_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

const COARSE_VMM_SLAB_BYTES: usize = 256 << 20;
const SUPERBLOCK_BYTES: usize = 4 << 20;
const VRAM_QUOTA_PCT: u128 = 85;
const BG_BATCH_WINDOW: Duration = Duration::from_millis(55);
const INTERACTIVE_PAIR_WINDOW: Duration = Duration::from_millis(4);
const RAM_POLL_INTERVAL: Duration = Duration::from_millis(100);
const VRAM_POLL_INTERVAL: Duration = Duration::from_millis(300);
const VRAM_SHRINK_COOLDOWN: Duration = Duration::from_secs(5);
const IDLE_POLL_INTERVAL: Duration = Duration::from_millis(500);
const MISTRAL5_CHUNK_TOKENS: usize = 384;
const MAX_PARKED_PREFIX_BUNDLES: usize = 64;
const V2_RAM_PAGES_MAX_BYTES: usize = 6 << 30;
const V2_RAM_CKPTS_MAX: usize = 32;
const V2_DISK_CKPT_GAP_TOKENS: usize = 8_192;
const V2_CKPT_MAGIC: &[u8; 8] = b"CLDGDP01";
const B2_PREFILL_INTERLEAVE_CHUNK: usize = 2048;

#[derive(Debug, Clone)]
struct DraftChanceCalib {
    c_ok: [f64; 9],
    c_n: [f64; 9],
    mean_ok: f64,
    mean_n: f64,
}

impl Default for DraftChanceCalib {
    fn default() -> Self {
        Self {
            c_ok: [0.0; 9],
            c_n: [0.0; 9],
            mean_ok: 0.0,
            mean_n: 0.0,
        }
    }
}

impl DraftChanceCalib {
    const EDGES: [f32; 8] = [0.20, 0.35, 0.50, 0.65, 0.80, 0.90, 0.95, 0.98];
    const TOPS: [f64; 9] = [0.20, 0.35, 0.50, 0.65, 0.80, 0.90, 0.95, 0.98, 1.00];
    const PRIOR_N: f64 = 8.0;
    const DECAY: f64 = 0.98;

    fn bin(conf: f32) -> usize {
        let mut b = 0usize;
        while b < Self::EDGES.len() && conf >= Self::EDGES[b] {
            b += 1;
        }
        b
    }

    fn rate(&self, conf: f32) -> f64 {
        let b = Self::bin(conf);
        let c = (conf as f64).clamp(0.0, 1.0);
        (self.c_ok[b] + Self::PRIOR_N * c) / (self.c_n[b] + Self::PRIOR_N)
    }

    fn best_rate(&self) -> f64 {
        let mut hi = 0.0f64;
        for b in 0..9 {
            let r = (self.c_ok[b] + Self::PRIOR_N * Self::TOPS[b]) / (self.c_n[b] + Self::PRIOR_N);
            if r > hi {
                hi = r;
            }
        }
        hi.clamp(0.5, 0.96)
    }

    fn next_rate(&self) -> f64 {
        let mean = (self.mean_ok + 2.0) / (self.mean_n + 4.0);
        let best = self.best_rate();
        (0.25 * mean + 0.75 * best).clamp(0.50, 0.96)
    }

    fn should_extend(
        &self,
        pairs: &[(u32, f32)],
        max_k: usize,
        ver_ms: &[f64],
        draft_step_ms: f64,
        r_rate: f64,
    ) -> bool {
        let k = pairs.len();
        if k == 0 || k >= max_k || ver_ms.len() <= 1 {
            return false;
        }
        let max_t = ver_ms.len() - 1;
        let mut e = 1.0f64;
        let mut joint = 1.0f64;
        let mut best_val = 1.0 - r_rate * ver_ms[1];
        for (i, &(_, c)) in pairs.iter().enumerate() {
            joint *= self.rate(c);
            e += joint;
            let t = (i + 2).min(max_t);
            let v = e - r_rate * ver_ms[t];
            if v > best_val {
                best_val = v;
            }
        }
        let nq = self.next_rate();
        let mut opt_e = e;
        let mut opt_joint = joint;
        for extra in 1..=(max_k - k) {
            opt_joint *= nq;
            opt_e += opt_joint;
            let t = (k + 1 + extra).min(max_t);
            let v = opt_e - r_rate * (ver_ms[t] + (extra as f64) * draft_step_ms);
            if v > best_val {
                return true;
            }
        }
        false
    }

    fn choose_window(&self, pairs: &[(u32, f32)], ver_ms: &[f64], r_rate: f64) -> usize {
        if ver_ms.len() <= 1 {
            return 1;
        }
        let max_t = ver_ms.len() - 1;
        let mut best_t = 1usize;
        let mut best_val = 1.0 - r_rate * ver_ms[1];
        let mut e = 1.0f64;
        let mut joint = 1.0f64;
        for (i, &(_, c)) in pairs.iter().enumerate() {
            let t = i + 2;
            if t > max_t {
                break;
            }
            joint *= self.rate(c);
            e += joint;
            let v = e - r_rate * ver_ms[t];
            if v > best_val {
                best_val = v;
                best_t = t;
            }
        }
        best_t
    }

    fn observe(&mut self, confs: &[f32], t: usize, accepted: usize) {
        let tested = t.saturating_sub(1).min(accepted + 1).min(confs.len());
        for (i, &c) in confs.iter().take(tested).enumerate() {
            let hit = if i < accepted { 1.0 } else { 0.0 };
            let b = Self::bin(c);
            self.c_ok[b] = Self::DECAY * self.c_ok[b] + hit;
            self.c_n[b] = Self::DECAY * self.c_n[b] + 1.0;
            self.mean_ok = 0.97 * self.mean_ok + hit;
            self.mean_n = 0.97 * self.mean_n + 1.0;
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DebugTapSettings {
    pub enabled: bool,
    pub layers: Vec<usize>,
    pub capture_hidden: bool,
    pub capture_router_logits: bool,
    pub capture_final_logits: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Abl4State {
    pub path: Option<String>,
    pub scale: f32,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LoraState {
    pub path: Option<String>,
    pub scale: f32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MtpBenchStats {
    pub spec_steps: u64,
    pub k0_steps: u64,
    pub total_drafts: u64,
    pub total_accepted: u64,
    pub full_accepts: u64,
    pub partial_replays: u64,
    pub draft_ns: u64,
    pub verify_ns: u64,
    pub replay_ns: u64,
    pub commit_ns: u64,
    pub single_decode_ns: u64,
    pub sample_ns: u64,
    pub utility_ema_accepted: f64,
    pub utility_ema_cost_ratio: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Mistral5EngineProfile {
    pub phase: Mistral5PhaseProfile,
    pub mtp: MtpBenchStats,
    pub bell_dispatches: u64,
    pub bell_tasks: u64,
    pub bell_bytes: u64,
    pub bell_busy_ns: u64,
    pub bell_acquire_ns: u64,
    pub bell_phase1_ns: u64,
    pub bell_pack_ns: u64,
    pub bell_phase2_ns: u64,
    pub expert_cache: caldera_kv::ExpertCacheTelemetry,
    pub end_mem: MemAuditSnapshot,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EngineTelemetry {
    pub active_model: String,
    pub device: String,
    pub cc: String,
    pub vram_used_mib: u64,
    pub vram_free_mib: u64,
    pub vram_peak_mib: u64,
    pub ram_pool_mib: u64,
    pub expert_hit_pct: f32,
    pub active_requests: usize,
    pub loop_breaker_events: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenStepDecision {
    Continue,
    Stop,
    RollbackAndInject {
        rollback_tokens: usize,
        inject_tokens: Vec<u32>,
    },
}

#[derive(Debug, Clone)]
pub struct EngineSlotSnapshot {
    pub id: usize,
    pub busy: bool,
    pub in_decode: bool,
    pub tokens: usize,
    pub ctx_size: usize,
}

#[derive(Debug, Clone)]
pub struct EngineUiSnapshot {
    pub telemetry: EngineTelemetry,
    pub vram_total_mib: u64,
    pub vram_weights_mib: u64,
    pub vram_experts_mib: u64,
    pub vram_kv_mib: u64,
    pub ram_total_mib: u64,
    pub ram_available_mib: u64,
    pub cgroup_limit_mib: Option<u64>,
    pub zfs_arc_mib: Option<u64>,
    pub ctx_size: usize,
    pub kv_dtype: DType,
    pub slots: Vec<EngineSlotSnapshot>,
}

fn sample_logits_checked(
    logits: &mut [f32],
    history: &[u32],
    params: &SamplingParams,
    step: u64,
) -> Result<(u32, f32), EngineError> {
    if params.has_penalties() {
        apply_token_penalties(logits, history, params);
    }
    if let Some(pair) = sample_next_token_checked(logits, params, step) {
        Ok(pair)
    } else if let Some(eos) = params.eos_fallback_token {
        Ok((eos, 1.0))
    } else {
        Err(EngineError::Invalid(
            "all candidate logits are masked or non-finite".to_string(),
        ))
    }
}

fn is_cancelled(cancel: Option<&Arc<AtomicBool>>) -> bool {
    cancel.is_some_and(|c| c.load(Ordering::Acquire))
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepTokenInfo {
    pub step: usize,
    pub token_id: u32,
    pub p_max: f32,
    pub loop_action: LoopAction,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineStartupInfo {
    pub device_name: String,
    pub device_cc: String,
    pub vram_total_mib: u64,
    pub vram_weights_mib: u64,
    pub vram_experts_mib: u64,
    pub vram_kv_mib: u64,
    pub vram_free_mib: u64,
    pub load_ms: f64,
    pub load_gb_s: f64,
    pub load_bytes: u64,
    pub model_id: String,
    pub model_path: PathBuf,
    pub abl4: Option<String>,
    pub lora: Option<String>,
    pub ctx_size: usize,
    pub kv_dtype: DType,
    pub allow_bg_batch_2: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct IdleReleaseResult {
    pub released: bool,
    pub already_released: bool,
    pub active_requests: usize,
    pub vram_used_mib: u64,
}

#[derive(Debug, Clone)]
pub struct RunResult {
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub generated_tokens: Vec<u32>,
    pub trace: Option<CapturedTrace>,
    pub ttft_ns: u64,
    pub decode_ns: u64,
    pub hit_max_tokens: bool,
    pub expert_hit_pct: f32,
    pub mtp_accepted: u64,
    pub mtp_drafts: u64,
    pub batch_size: usize,
}

pub struct SleepGate {
    sleeping: Mutex<bool>,
    cv: Condvar,
}

impl Default for SleepGate {
    fn default() -> Self {
        Self::new()
    }
}

impl SleepGate {
    pub fn new() -> Self {
        Self {
            sleeping: Mutex::new(false),
            cv: Condvar::new(),
        }
    }

    pub fn is_sleeping(&self) -> bool {
        *self.sleeping.lock().unwrap()
    }

    pub fn set_sleeping(&self, sleeping: bool) {
        let mut guard = self.sleeping.lock().unwrap();
        *guard = sleeping;
        self.cv.notify_all();
    }

    pub fn wait_while_sleeping(&self) {
        let mut guard = self.sleeping.lock().unwrap();
        while *guard {
            guard = self.cv.wait(guard).unwrap();
        }
    }
}

struct PriorityGate {
    busy: Mutex<bool>,
    cv: Condvar,
    interactive_waiting: AtomicUsize,
    active_requests: AtomicUsize,
}

impl PriorityGate {
    fn new() -> Self {
        Self {
            busy: Mutex::new(false),
            cv: Condvar::new(),
            interactive_waiting: AtomicUsize::new(0),
            active_requests: AtomicUsize::new(0),
        }
    }

    fn acquire(&self, priority: RequestPriority) -> PriorityLease<'_> {
        if priority == RequestPriority::Interactive {
            self.interactive_waiting.fetch_add(1, Ordering::AcqRel);
        }
        let mut busy = self.busy.lock().unwrap();
        while *busy
            || (priority == RequestPriority::Background
                && self.interactive_waiting.load(Ordering::Acquire) > 0)
        {
            busy = self.cv.wait(busy).unwrap();
        }
        *busy = true;
        if priority == RequestPriority::Interactive {
            self.interactive_waiting.fetch_sub(1, Ordering::AcqRel);
        }
        PriorityLease { gate: self }
    }

    fn should_yield(&self, priority: RequestPriority) -> bool {
        priority == RequestPriority::Background
            && self.interactive_waiting.load(Ordering::Acquire) > 0
    }

    fn wait_until_no_interactive(&self) {
        if self.interactive_waiting.load(Ordering::Acquire) == 0 {
            return;
        }
        let mut busy = self.busy.lock().unwrap();
        while *busy || self.interactive_waiting.load(Ordering::Acquire) > 0 {
            busy = self.cv.wait(busy).unwrap();
        }
    }
}

struct PriorityLease<'a> {
    gate: &'a PriorityGate,
}

impl Drop for PriorityLease<'_> {
    fn drop(&mut self) {
        let mut busy = self.gate.busy.lock().unwrap();
        *busy = false;
        self.gate.cv.notify_all();
    }
}

struct ActiveRequestGuard<'a>(&'a AtomicUsize);

impl Drop for ActiveRequestGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

enum DecodeStepOut {
    Greedy(u32, f32),
    Full(Vec<f32>),
    GreedyBurst {
        extra_tokens: Vec<(u32, f32)>,
        next: Box<DecodeStepOut>,
    },
}

struct PendingBatchDecode {
    seq_slot: usize,
    token: u32,
    want_greedy: bool,
    paired_spec_k: usize,
    persistent_banned: Vec<u32>,
}

struct BatchState {
    slot_owners: [Option<RequestPriority>; 2],
    in_decode: [bool; 2],
    interactive_waiting: usize,
    pending: Option<PendingBatchDecode>,
    in_flight: [bool; 2],
    completed: [Option<Result<DecodeStepOut, String>>; 2],
    verify_owner: Option<usize>,
}

struct BatchCoordinator {
    state: Mutex<BatchState>,
    cv: Condvar,
}

impl BatchCoordinator {
    fn new() -> Self {
        Self {
            state: Mutex::new(BatchState {
                slot_owners: [None, None],
                in_decode: [false, false],
                interactive_waiting: 0,
                pending: None,
                in_flight: [false, false],
                completed: [None, None],
                verify_owner: None,
            }),
            cv: Condvar::new(),
        }
    }

    fn acquire_verify(&self, slot: usize) -> VerifySessionGuard<'_> {
        let mut st = self.state.lock().unwrap();
        while st.verify_owner.is_some() {
            st = self.cv.wait(st).unwrap();
        }
        st.verify_owner = Some(slot);
        VerifySessionGuard { coord: self, slot }
    }

    fn acquire_slot(&self, priority: RequestPriority, allow_bg_batch_2: bool) -> SeqSlotLease<'_> {
        let mut st = self.state.lock().unwrap();
        let mut waited_as_interactive = false;
        loop {
            if priority == RequestPriority::Interactive {
                if st.slot_owners[0].is_none() {
                    if waited_as_interactive {
                        st.interactive_waiting -= 1;
                    }
                    st.slot_owners[0] = Some(priority);
                    self.cv.notify_all();
                    return SeqSlotLease {
                        coord: self,
                        slot: 0,
                    };
                }
                if st.slot_owners[1].is_none() {
                    if waited_as_interactive {
                        st.interactive_waiting -= 1;
                    }
                    st.slot_owners[1] = Some(priority);
                    self.cv.notify_all();
                    return SeqSlotLease {
                        coord: self,
                        slot: 1,
                    };
                }
                if !waited_as_interactive {
                    st.interactive_waiting += 1;
                    waited_as_interactive = true;
                    self.cv.notify_all();
                }
            } else if st.interactive_waiting == 0 {
                if allow_bg_batch_2 {
                    if st.slot_owners[1].is_none() {
                        st.slot_owners[1] = Some(priority);
                        return SeqSlotLease {
                            coord: self,
                            slot: 1,
                        };
                    }
                    if st.slot_owners[0].is_none() {
                        st.slot_owners[0] = Some(priority);
                        return SeqSlotLease {
                            coord: self,
                            slot: 0,
                        };
                    }
                } else if st.slot_owners[0].is_none() {
                    st.slot_owners[0] = Some(priority);
                    return SeqSlotLease {
                        coord: self,
                        slot: 0,
                    };
                }
            }
            st = self.cv.wait(st).unwrap();
        }
    }

    fn interactive_waiting(&self) -> bool {
        let st = self.state.lock().unwrap();
        st.interactive_waiting > 0
    }

    fn wait_while_interactive(&self) {
        let mut st = self.state.lock().unwrap();
        while st.interactive_waiting > 0 {
            st = self.cv.wait(st).unwrap();
        }
    }

    fn other_slot_busy(&self, my_slot: usize) -> bool {
        let st = self.state.lock().unwrap();
        st.slot_owners[1 - my_slot].is_some()
    }

    fn set_in_decode(&self, slot: usize, active: bool) {
        let mut st = self.state.lock().unwrap();
        st.in_decode[slot] = active;
        self.cv.notify_all();
    }
}

struct SeqSlotLease<'a> {
    coord: &'a BatchCoordinator,
    slot: usize,
}

impl Drop for SeqSlotLease<'_> {
    fn drop(&mut self) {
        let mut st = self.coord.state.lock().unwrap();
        st.slot_owners[self.slot] = None;
        st.in_decode[self.slot] = false;
        st.in_flight[self.slot] = false;
        st.completed[self.slot] = None;
        if st.pending.as_ref().is_some_and(|p| p.seq_slot == self.slot) {
            st.pending = None;
        }
        if st.verify_owner == Some(self.slot) {
            st.verify_owner = None;
        }
        self.coord.cv.notify_all();
    }
}

struct VerifySessionGuard<'a> {
    coord: &'a BatchCoordinator,
    slot: usize,
}

impl Drop for VerifySessionGuard<'_> {
    fn drop(&mut self) {
        let mut st = self.coord.state.lock().unwrap();
        if st.verify_owner == Some(self.slot) {
            st.verify_owner = None;
            self.coord.cv.notify_all();
        }
    }
}

struct DecodePhaseGuard<'a> {
    coord: &'a BatchCoordinator,
    slot: usize,
}

impl<'a> DecodePhaseGuard<'a> {
    fn enter(coord: &'a BatchCoordinator, slot: usize) -> Self {
        coord.set_in_decode(slot, true);
        Self { coord, slot }
    }

    fn ensure_active(&mut self, new_slot: usize) {
        let mut st = self.coord.state.lock().unwrap();
        let mut changed = false;
        if self.slot != new_slot {
            if st.in_decode[self.slot] {
                st.in_decode[self.slot] = false;
                changed = true;
            }
            self.slot = new_slot;
        }
        if !st.in_decode[self.slot] {
            st.in_decode[self.slot] = true;
            changed = true;
        }
        if changed {
            self.coord.cv.notify_all();
        }
    }
}

impl Drop for DecodePhaseGuard<'_> {
    fn drop(&mut self) {
        self.coord.set_in_decode(self.slot, false);
    }
}

struct RamMonitorStop {
    stop: Mutex<bool>,
    cv: Condvar,
    psi: Option<Arc<PsiMemoryMonitor>>,
}

struct RamMonitorGuard {
    signal: Arc<RamMonitorStop>,
    handle: Option<JoinHandle<()>>,
}

impl Drop for RamMonitorGuard {
    fn drop(&mut self) {
        {
            let mut stop = self.signal.stop.lock().unwrap();
            *stop = true;
            self.signal.cv.notify_all();
        }
        if let Some(ref psi) = self.signal.psi {
            psi.wake();
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

#[derive(Default)]
struct PrefixKvCache {
    dag: PrefixDag,
    layer_pages: HashMap<BlockHash, Vec<KvPageHandle>>,
    cache_tips: Vec<BlockHash>,
    cache_eligible: HashSet<BlockHash>,
}

impl PrefixKvCache {
    fn eligible_len(&self) -> usize {
        self.cache_eligible.len()
    }

    fn dag_len(&self) -> usize {
        self.dag.len()
    }

    fn is_eligible(&self, hash: BlockHash) -> bool {
        self.cache_eligible.contains(&hash)
    }

    #[allow(clippy::too_many_arguments)]
    fn match_and_pin(
        &mut self,
        prompt_tokens: &[u32],
        page_tokens: usize,
        nl: usize,
        model_id: &str,
        adapter_hash: &[u8; 32],
        abl4_hash: &[u8; 32],
    ) -> (BlockHash, usize, Vec<Vec<KvPageHandle>>) {
        let mut cached_layer_handles: Vec<Vec<KvPageHandle>> = vec![Vec::new(); nl];
        let mut forked_tip = BlockHash::ROOT;
        let mut matched_prefix_pages = 0usize;
        if prompt_tokens.len() > page_tokens {
            let max_matchable = (prompt_tokens.len() - 1) / page_tokens;
            let mut parent = BlockHash::ROOT;
            for p in 0..max_matchable {
                let chunk = &prompt_tokens[p * page_tokens..(p + 1) * page_tokens];
                let hash = BlockHash::compute(parent, chunk, model_id, adapter_hash, abl4_hash);
                if self.cache_eligible.contains(&hash)
                    && let Some(per_layer) = self.layer_pages.get(&hash)
                    && self.dag.get(hash).is_some()
                    && per_layer.len() == nl
                {
                    for l in 0..nl {
                        cached_layer_handles[l].push(per_layer[l]);
                    }
                    forked_tip = hash;
                    matched_prefix_pages += 1;
                    parent = hash;
                } else {
                    break;
                }
            }
            if forked_tip != BlockHash::ROOT {
                let _ = self.dag.fork_chain(forked_tip);
            }
        }
        (forked_tip, matched_prefix_pages, cached_layer_handles)
    }

    fn release_pin(
        &mut self,
        forked_tip: BlockHash,
        kv_allocator: &mut PagedKvAllocator,
        kv_arena: &mut TwoSidedSuperblockArena,
    ) {
        if forked_tip != BlockHash::ROOT {
            let freed = self.dag.release_chain(forked_tip);
            for node in freed {
                self.cache_eligible.remove(&node.hash);
                if let Some(pages) = self.layer_pages.remove(&node.hash) {
                    for h in pages {
                        let _ = kv_allocator.free_page(h);
                    }
                }
            }
        }
        kv_allocator.reclaim_empty_superblocks(kv_arena);
    }

    fn evict_lru_leaf(
        &mut self,
        kv_allocator: &mut PagedKvAllocator,
        kv_arena: &mut TwoSidedSuperblockArena,
    ) -> bool {
        if self.cache_tips.is_empty() {
            return false;
        }
        let tip = self.cache_tips.remove(0);
        self.cache_eligible.remove(&tip);
        let freed = self.dag.release_chain(tip);
        let freed_any = !freed.is_empty();
        for node in freed {
            self.cache_eligible.remove(&node.hash);
            if let Some(pages) = self.layer_pages.remove(&node.hash) {
                for h in pages {
                    let _ = kv_allocator.free_page(h);
                }
            }
        }
        kv_allocator.reclaim_empty_superblocks(kv_arena);
        freed_any
    }

    fn evict_all(
        &mut self,
        kv_allocator: &mut PagedKvAllocator,
        kv_arena: &mut TwoSidedSuperblockArena,
    ) {
        self.cache_eligible.clear();
        let tips = std::mem::take(&mut self.cache_tips);
        for tip in tips {
            let freed = self.dag.release_chain(tip);
            for node in freed {
                if let Some(pages) = self.layer_pages.remove(&node.hash) {
                    for h in pages {
                        let _ = kv_allocator.free_page(h);
                    }
                }
            }
        }
        kv_allocator.reclaim_empty_superblocks(kv_arena);
    }

    #[allow(clippy::too_many_arguments)]
    fn retain_suffix(
        &mut self,
        forked_tip: BlockHash,
        matched_prefix_pages: usize,
        new_full_pages: usize,
        prompt_tokens: &[u32],
        page_tokens: usize,
        model_id: &str,
        adapter_hash: &[u8; 32],
        abl4_hash: &[u8; 32],
        owned_suffix_pages: &[Vec<KvPageHandle>],
        kv_allocator: &mut PagedKvAllocator,
    ) {
        let mut entries = Vec::with_capacity(new_full_pages);
        let mut parent = forked_tip;
        for rel_p in 0..new_full_pages {
            let abs_p = matched_prefix_pages + rel_p;
            let chunk = &prompt_tokens[abs_p * page_tokens..(abs_p + 1) * page_tokens];
            let hash = BlockHash::compute(parent, chunk, model_id, adapter_hash, abl4_hash);
            entries.push((rel_p, parent, hash));
            parent = hash;
        }

        let mut first_uncached = 0usize;
        while first_uncached < entries.len()
            && self.cache_eligible.contains(&entries[first_uncached].2)
        {
            let rel_p = entries[first_uncached].0;
            for layer_vec in owned_suffix_pages {
                let _ = kv_allocator.free_page(layer_vec[rel_p]);
            }
            first_uncached += 1;
        }

        if first_uncached < entries.len() {
            let attach_parent = entries[first_uncached].1;
            let existing_tip_pos = if attach_parent != BlockHash::ROOT {
                self.cache_tips.iter().position(|&t| t == attach_parent)
            } else {
                None
            };
            if existing_tip_pos.is_none() && attach_parent != BlockHash::ROOT {
                let _ = self.dag.fork_chain(attach_parent);
            }
            for &(rel_p, p_hash, hash) in &entries[first_uncached..] {
                if let Some(existing) = self.dag.get_mut(hash) {
                    existing.refcount += 1;
                    for layer_vec in owned_suffix_pages {
                        let _ = kv_allocator.free_page(layer_vec[rel_p]);
                    }
                } else {
                    let mut per_layer = Vec::with_capacity(owned_suffix_pages.len());
                    for layer_vec in owned_suffix_pages {
                        per_layer.push(layer_vec[rel_p]);
                    }
                    let root_page = per_layer[0];
                    self.dag.insert(PrefixNode {
                        hash,
                        parent: p_hash,
                        token_count: page_tokens,
                        kv_page: Some(root_page),
                        gdp_checkpoint: None,
                        refcount: 1,
                    });
                    self.layer_pages.insert(hash, per_layer);
                }
                self.cache_eligible.insert(hash);
            }
            let new_tip = entries[entries.len() - 1].2;
            if let Some(pos) = existing_tip_pos {
                self.cache_tips[pos] = new_tip;
            } else {
                self.cache_tips.push(new_tip);
            }
        }

        for layer_vec in owned_suffix_pages {
            for &h in &layer_vec[new_full_pages..] {
                let _ = kv_allocator.free_page(h);
            }
        }
    }
}

struct DenseGqaRuntime {
    vram_vmm: ManuallyDrop<CoarseVmmPool<'static>>,
    model: DenseGqaModel,
    scratch: DenseGqaScratch,
    kv_arena: TwoSidedSuperblockArena,
    kv_allocator: PagedKvAllocator,
    k_cache_base: CuDevicePtr,
    v_cache_base: CuDevicePtr,
    kv_page_tokens: usize,
    kv_dtype: DType,
    prefix_cache: PrefixKvCache,
}

impl DenseGqaRuntime {
    fn free_gpu(&mut self, rt: &CudaRuntime) {
        self.scratch.free(rt);
        self.model.free_weights(rt);
        unsafe {
            ManuallyDrop::drop(&mut self.vram_vmm);
        }
    }
}

#[derive(Clone)]
struct ParkedMistral5Entry {
    bundle_path: PathBuf,
    hash: BlockHash,
    token_count: usize,
    last_used: u64,
}

struct V2RamPage {
    bytes: Arc<Vec<u8>>,
    last_used: u64,
}

struct V2RamCkpt {
    page_hashes: Vec<BlockHash>,
    gdp_buf: Arc<Vec<u8>>,
    last_used: u64,
}

#[derive(Clone)]
struct V2DiskCkpt {
    path: PathBuf,
    page_hashes: Vec<BlockHash>,
    last_used: u64,
}

enum V2ParkWriteOp {
    WritePage {
        park_dir: PathBuf,
        hash: BlockHash,
        bytes: Arc<Vec<u8>>,
    },
    WriteCkpt {
        park_dir: PathBuf,
        tip_hash: BlockHash,
        token_count: u32,
        page_bundle_bytes: u32,
        page_hashes: Vec<BlockHash>,
        gdp_buf: Arc<Vec<u8>>,
    },
    RemoveFile(PathBuf),
    Flush(mpsc::SyncSender<()>),
}

fn hex_hash(h: &[u8; 32]) -> String {
    let mut s = String::with_capacity(64);
    for &b in h {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn v2_page_path(park_dir: &Path, hash: &BlockHash) -> PathBuf {
    let hex = hex_hash(&hash.0);
    park_dir
        .join("v2")
        .join("pages")
        .join(&hex[..2])
        .join(format!("{hex}.kvp"))
}

fn v2_ckpt_path(park_dir: &Path, tip_hash: &BlockHash) -> PathBuf {
    let hex = hex_hash(&tip_hash.0);
    park_dir.join("v2").join("ckpts").join(format!("{hex}.gdp"))
}

fn encode_v2_ckpt_bytes(
    token_count: u32,
    page_bundle_bytes: u32,
    page_hashes: &[BlockHash],
    gdp_buf: &[u8],
) -> Vec<u8> {
    let num_pages = page_hashes.len() as u32;
    let total = 24 + page_hashes.len() * 32 + gdp_buf.len() + 32;
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(V2_CKPT_MAGIC);
    out.extend_from_slice(&token_count.to_le_bytes());
    out.extend_from_slice(&num_pages.to_le_bytes());
    out.extend_from_slice(&(gdp_buf.len() as u32).to_le_bytes());
    out.extend_from_slice(&page_bundle_bytes.to_le_bytes());
    for h in page_hashes {
        out.extend_from_slice(&h.0);
    }
    out.extend_from_slice(gdp_buf);
    let checksum = BlockHash::hash_bytes(&out);
    out.extend_from_slice(&checksum);
    out
}

fn read_v2_ckpt_header(path: &Path) -> Option<(usize, usize, usize, Vec<BlockHash>)> {
    let data = std::fs::read(path).ok()?;
    if data.len() < 56 || &data[0..8] != V2_CKPT_MAGIC {
        return None;
    }
    let payload_end = data.len() - 32;
    let expected = BlockHash::hash_bytes(&data[..payload_end]);
    if expected.as_slice() != &data[payload_end..] {
        return None;
    }
    let token_count = u32::from_le_bytes(data[8..12].try_into().ok()?) as usize;
    let num_pages = u32::from_le_bytes(data[12..16].try_into().ok()?) as usize;
    let gdp_bytes = u32::from_le_bytes(data[16..20].try_into().ok()?) as usize;
    let page_bundle_bytes = u32::from_le_bytes(data[20..24].try_into().ok()?) as usize;
    let hashes_end = 24usize.checked_add(num_pages.checked_mul(32)?)?;
    if hashes_end.checked_add(gdp_bytes)? != payload_end
        || num_pages == 0
        || page_bundle_bytes == 0
        || token_count != num_pages.checked_mul(MISTRAL5_SDSA_TOKENS_PER_PAGE)?
    {
        return None;
    }
    let mut hashes = Vec::with_capacity(num_pages);
    for &arr in data[24..hashes_end].as_chunks::<32>().0 {
        hashes.push(BlockHash(arr));
    }
    Some((token_count, gdp_bytes, page_bundle_bytes, hashes))
}

fn read_v2_ckpt_gdp(path: &Path) -> Option<(usize, Vec<BlockHash>, Vec<u8>)> {
    let data = std::fs::read(path).ok()?;
    if data.len() < 56 || &data[0..8] != V2_CKPT_MAGIC {
        return None;
    }
    let payload_end = data.len() - 32;
    let expected = BlockHash::hash_bytes(&data[..payload_end]);
    if expected.as_slice() != &data[payload_end..] {
        return None;
    }
    let token_count = u32::from_le_bytes(data[8..12].try_into().ok()?) as usize;
    let num_pages = u32::from_le_bytes(data[12..16].try_into().ok()?) as usize;
    let gdp_bytes = u32::from_le_bytes(data[16..20].try_into().ok()?) as usize;
    let hashes_end = 24usize.checked_add(num_pages.checked_mul(32)?)?;
    if hashes_end.checked_add(gdp_bytes)? != payload_end || num_pages == 0 {
        return None;
    }
    let mut hashes = Vec::with_capacity(num_pages);
    for &arr in data[24..hashes_end].as_chunks::<32>().0 {
        hashes.push(BlockHash(arr));
    }
    let gdp = data[hashes_end..payload_end].to_vec();
    Some((token_count, hashes, gdp))
}

fn write_file_atomic_synced(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    let parent = path.parent().ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, "missing parent directory")
    })?;
    std::fs::create_dir_all(parent)?;
    let file_name = path.file_name().and_then(|s| s.to_str()).unwrap_or("v2");
    let seq = V2_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = parent.join(format!("{file_name}.{}.{seq}.tmp", std::process::id()));
    let write_res = (|| -> std::io::Result<()> {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        Ok(())
    })();
    if let Err(e) = write_res {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    if let Err(e) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    if let Ok(dir_fd) = std::fs::File::open(parent) {
        let _ = dir_fd.sync_all();
    }
    Ok(())
}

struct V2ParkWriter {
    tx: Option<mpsc::Sender<V2ParkWriteOp>>,
    thread: Option<JoinHandle<()>>,
}

impl V2ParkWriter {
    fn start() -> Self {
        let (tx, rx) = mpsc::channel::<V2ParkWriteOp>();
        let thread = thread::spawn(move || {
            while let Ok(op) = rx.recv() {
                match op {
                    V2ParkWriteOp::WritePage {
                        park_dir,
                        hash,
                        bytes,
                    } => {
                        let path = v2_page_path(&park_dir, &hash);
                        if path.is_file() {
                            continue;
                        }
                        if let Err(e) = write_file_atomic_synced(&path, bytes.as_slice()) {
                            log_warn(
                                "park",
                                &format!("v2 page write failed {}: {e}", path.display()),
                            );
                        }
                    }
                    V2ParkWriteOp::WriteCkpt {
                        park_dir,
                        tip_hash,
                        token_count,
                        page_bundle_bytes,
                        page_hashes,
                        gdp_buf,
                    } => {
                        let path = v2_ckpt_path(&park_dir, &tip_hash);
                        let payload = encode_v2_ckpt_bytes(
                            token_count,
                            page_bundle_bytes,
                            &page_hashes,
                            &gdp_buf,
                        );
                        if let Err(e) = write_file_atomic_synced(&path, &payload) {
                            log_warn(
                                "park",
                                &format!("v2 ckpt write failed {}: {e}", path.display()),
                            );
                        }
                    }
                    V2ParkWriteOp::RemoveFile(path) => {
                        if let Err(e) = std::fs::remove_file(&path)
                            && e.kind() != std::io::ErrorKind::NotFound
                        {
                            log_warn("park", &format!("v2 remove failed {}: {e}", path.display()));
                        }
                    }
                    V2ParkWriteOp::Flush(done) => {
                        let _ = done.send(());
                    }
                }
            }
        });
        Self {
            tx: Some(tx),
            thread: Some(thread),
        }
    }

    fn enqueue(&self, op: V2ParkWriteOp) {
        if let Some(ref tx) = self.tx {
            let _ = tx.send(op);
        }
    }

    fn flush(&self) {
        if let Some(ref tx) = self.tx {
            let (done_tx, done_rx) = mpsc::sync_channel(1);
            if tx.send(V2ParkWriteOp::Flush(done_tx)).is_ok() {
                let _ = done_rx.recv();
            }
        }
    }
}

impl Drop for V2ParkWriter {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

struct V2PagedPrefixStore {
    ram_pages: HashMap<BlockHash, V2RamPage>,
    ram_pages_bytes: usize,
    ram_ckpts: HashMap<BlockHash, V2RamCkpt>,
    disk_ckpts: HashMap<BlockHash, V2DiskCkpt>,
    disk_page_refs: HashMap<BlockHash, usize>,
    lru_clock: u64,
}

impl V2PagedPrefixStore {
    fn empty() -> Self {
        Self {
            ram_pages: HashMap::new(),
            ram_pages_bytes: 0,
            ram_ckpts: HashMap::new(),
            disk_ckpts: HashMap::new(),
            disk_page_refs: HashMap::new(),
            lru_clock: 0,
        }
    }

    fn scan_dir(park_dir: &Path) -> Self {
        let mut store = Self::empty();
        let ckpts_dir = park_dir.join("v2").join("ckpts");
        let Ok(rd) = std::fs::read_dir(&ckpts_dir) else {
            return store;
        };
        let mut candidates: Vec<(SystemTime, PathBuf)> = Vec::new();
        for entry in rd.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) == Some("tmp") {
                let _ = std::fs::remove_file(&path);
                continue;
            }
            if path.extension().and_then(|e| e.to_str()) != Some("gdp") {
                continue;
            }
            let Ok(meta) = entry.metadata() else {
                continue;
            };
            if !meta.is_file() {
                continue;
            }
            let mtime = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
            candidates.push((mtime, path));
        }
        candidates.sort_by_key(|a| std::cmp::Reverse(a.0));

        let mut valid: Vec<(BlockHash, PathBuf, Vec<BlockHash>)> = Vec::new();
        for (_, path) in candidates {
            if valid.len() >= MAX_PARKED_PREFIX_BUNDLES {
                let _ = std::fs::remove_file(&path);
                continue;
            }
            let Some((_token_count, _gdp_bytes, page_bundle_bytes, page_hashes)) =
                read_v2_ckpt_header(&path)
            else {
                let _ = std::fs::remove_file(&path);
                continue;
            };
            let Some(&tip_hash) = page_hashes.last() else {
                let _ = std::fs::remove_file(&path);
                continue;
            };
            if v2_ckpt_path(park_dir, &tip_hash) != path {
                let _ = std::fs::remove_file(&path);
                continue;
            }
            let all_pages_exist = page_hashes.iter().all(|ph| {
                std::fs::metadata(v2_page_path(park_dir, ph))
                    .ok()
                    .is_some_and(|m| m.is_file() && m.len() == page_bundle_bytes as u64)
            });
            if !all_pages_exist {
                let _ = std::fs::remove_file(&path);
                continue;
            }
            valid.push((tip_hash, path, page_hashes));
        }

        for (tip_hash, path, page_hashes) in valid.into_iter().rev() {
            store.lru_clock += 1;
            for &ph in &page_hashes {
                *store.disk_page_refs.entry(ph).or_insert(0) += 1;
            }
            store.disk_ckpts.insert(
                tip_hash,
                V2DiskCkpt {
                    path,
                    page_hashes,
                    last_used: store.lru_clock,
                },
            );
        }

        let pages_root = park_dir.join("v2").join("pages");
        if let Ok(buckets) = std::fs::read_dir(&pages_root) {
            for b in buckets.flatten() {
                let bpath = b.path();
                if !bpath.is_dir() {
                    continue;
                }
                if let Ok(files) = std::fs::read_dir(&bpath) {
                    for f in files.flatten() {
                        let fpath = f.path();
                        let ext = fpath.extension().and_then(|e| e.to_str());
                        if ext == Some("tmp") {
                            let _ = std::fs::remove_file(&fpath);
                            continue;
                        }
                        if ext != Some("kvp") {
                            continue;
                        }
                        let keep = fpath
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .and_then(parse_hex_hash)
                            .is_some_and(|h| store.disk_page_refs.contains_key(&h));
                        if !keep {
                            let _ = std::fs::remove_file(&fpath);
                        }
                    }
                }
            }
        }
        store
    }

    fn insert_ram_page_protected(
        &mut self,
        hash: BlockHash,
        bytes: Arc<Vec<u8>>,
        clock: u64,
        protected: Option<&HashSet<BlockHash>>,
    ) {
        if let Some(existing) = self.ram_pages.get_mut(&hash) {
            existing.last_used = clock;
            return;
        }
        let sz = bytes.len();
        let mut evicted_keys: Vec<BlockHash> = Vec::new();
        while self.ram_pages_bytes.saturating_add(sz) > V2_RAM_PAGES_MAX_BYTES
            && !self.ram_pages.is_empty()
        {
            let candidate = self
                .ram_pages
                .iter()
                .filter(|(k, _)| protected.is_none_or(|p| !p.contains(*k)))
                .min_by_key(|(_, e)| e.last_used)
                .map(|(k, _)| *k);
            if let Some(evict_key) = candidate
                && let Some(old) = self.ram_pages.remove(&evict_key)
            {
                self.ram_pages_bytes = self.ram_pages_bytes.saturating_sub(old.bytes.len());
                evicted_keys.push(evict_key);
            } else {
                break;
            }
        }
        if !evicted_keys.is_empty() {
            self.prune_orphaned_ram_ckpts(&evicted_keys);
        }
        if self.ram_pages_bytes.saturating_add(sz) <= V2_RAM_PAGES_MAX_BYTES {
            self.ram_pages_bytes += sz;
            self.ram_pages.insert(
                hash,
                V2RamPage {
                    bytes,
                    last_used: clock,
                },
            );
        }
    }

    fn prune_orphaned_ram_ckpts(&mut self, evicted: &[BlockHash]) {
        self.ram_ckpts.retain(|_, ckpt| {
            !ckpt
                .page_hashes
                .iter()
                .any(|ph| evicted.contains(ph) && !self.disk_page_refs.contains_key(ph))
        });
    }

    fn evict_ram_pages_bytes(&mut self, target_bytes: usize) -> usize {
        if target_bytes == 0 || self.ram_pages.is_empty() {
            return 0;
        }
        let mut freed = 0usize;
        let mut evicted_keys = Vec::new();
        while freed < target_bytes && !self.ram_pages.is_empty() {
            if let Some(evict_key) = self
                .ram_pages
                .iter()
                .min_by_key(|(_, e)| e.last_used)
                .map(|(k, _)| *k)
                && let Some(old) = self.ram_pages.remove(&evict_key)
            {
                let sz = old.bytes.len();
                self.ram_pages_bytes = self.ram_pages_bytes.saturating_sub(sz);
                freed = freed.saturating_add(sz);
                evicted_keys.push(evict_key);
            } else {
                break;
            }
        }
        if !evicted_keys.is_empty() {
            self.prune_orphaned_ram_ckpts(&evicted_keys);
        }
        freed
    }

    fn remove_corrupt_ckpt(
        &mut self,
        tip_hash: &BlockHash,
        park_dir: Option<&Path>,
        writer: Option<&V2ParkWriter>,
    ) {
        self.ram_ckpts.remove(tip_hash);
        if let Some(old) = self.disk_ckpts.remove(tip_hash) {
            if let Some(w) = writer {
                w.enqueue(V2ParkWriteOp::RemoveFile(old.path));
            } else {
                let _ = std::fs::remove_file(&old.path);
            }
            for ph in old.page_hashes {
                let drop_page = if let Some(rc) = self.disk_page_refs.get_mut(&ph) {
                    *rc = rc.saturating_sub(1);
                    *rc == 0
                } else {
                    false
                };
                if drop_page {
                    self.disk_page_refs.remove(&ph);
                    if let Some(dir) = park_dir {
                        let ppath = v2_page_path(dir, &ph);
                        if let Some(w) = writer {
                            w.enqueue(V2ParkWriteOp::RemoveFile(ppath));
                        } else {
                            let _ = std::fs::remove_file(ppath);
                        }
                    }
                }
            }
        }
    }

    fn unique_ckpt_count(&self) -> usize {
        let mut tips: HashSet<BlockHash> =
            HashSet::with_capacity(self.ram_ckpts.len().saturating_add(self.disk_ckpts.len()));
        tips.extend(self.ram_ckpts.keys().copied());
        tips.extend(self.disk_ckpts.keys().copied());
        tips.len()
    }

    fn insert_ram_ckpt(
        &mut self,
        tip_hash: BlockHash,
        page_hashes: Vec<BlockHash>,
        gdp_buf: Arc<Vec<u8>>,
        clock: u64,
    ) {
        if let Some(existing) = self.ram_ckpts.get_mut(&tip_hash) {
            existing.last_used = clock;
            return;
        }
        while self.ram_ckpts.len() >= V2_RAM_CKPTS_MAX {
            if let Some(evict_key) = self
                .ram_ckpts
                .iter()
                .min_by_key(|(_, e)| e.last_used)
                .map(|(k, _)| *k)
            {
                self.ram_ckpts.remove(&evict_key);
            } else {
                break;
            }
        }
        self.ram_ckpts.insert(
            tip_hash,
            V2RamCkpt {
                page_hashes,
                gdp_buf,
                last_used: clock,
            },
        );
    }

    fn has_page_available(&self, hash: &BlockHash, park_dir: Option<&Path>) -> bool {
        if self.ram_pages.contains_key(hash) {
            return true;
        }
        self.disk_page_refs.contains_key(hash)
            && park_dir.is_some_and(|dir| v2_page_path(dir, hash).is_file())
    }

    fn has_ckpt_available(&self, tip_hash: &BlockHash, park_dir: Option<&Path>) -> bool {
        if let Some(rc) = self.ram_ckpts.get(tip_hash) {
            return rc
                .page_hashes
                .iter()
                .all(|ph| self.has_page_available(ph, park_dir));
        }
        if let Some(dc) = self.disk_ckpts.get(tip_hash) {
            return dc.path.is_file()
                && dc
                    .page_hashes
                    .iter()
                    .all(|ph| self.has_page_available(ph, park_dir));
        }
        false
    }
}

fn parse_hex_hash(hex: &str) -> Option<BlockHash> {
    if hex.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    for i in 0..32 {
        out[i] = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).ok()?;
    }
    Some(BlockHash(out))
}

#[derive(Clone, Default)]
struct Mistral5SeqTracker {
    tokens: Vec<u32>,
    abl4_hash: [u8; 32],
    adapter_hash: [u8; 32],
    image_hashes: Vec<(usize, usize, [u8; 32])>,
}

struct Mistral5Runtime {
    model: Mistral5Model<'static>,
    desired_host_bytes: u64,
    seq_trackers: [Mistral5SeqTracker; 2],
    parked_s_states: HashMap<BlockHash, ParkedMistral5Entry>,
    v2_store: V2PagedPrefixStore,
    park_lru_clock: u64,
    last_disk_park_len: [usize; 2],
    park_dir: Option<(PathBuf, bool)>,
    park_writer: Option<V2ParkWriter>,
    ema_decode1_ms: f64,
    paired_ema_p: f64,
    chance_calib: DraftChanceCalib,
    b2_batches_executed: u64,
    mtp_stats: MtpBenchStats,
}

struct MuseGlimmerRuntime {
    model: MuseGlimmerModel<'static>,
    seq_trackers: [Mistral5SeqTracker; 2],
    ema_decode1_ms: f64,
    b2_batches_executed: u64,
    mtp_stats: MtpBenchStats,
}

#[derive(Clone, Default)]
struct Qwen4SeqTracker {
    tokens: Vec<u32>,
    abl4_hash: [u8; 32],
    image_hashes: Vec<[u8; 32]>,
}

struct Qwen4Runtime {
    model: Qwen4Model<'static>,
    seq_trackers: [Qwen4SeqTracker; 2],
    ema_decode1_ms: f64,
    b2_batches_executed: u64,
    mtp_stats: MtpBenchStats,
}

enum LoadedModel {
    DenseGqa(Box<DenseGqaRuntime>),
    Mistral5(Box<Mistral5Runtime>),
    MuseGlimmer(Box<MuseGlimmerRuntime>),
    Qwen4(Box<Qwen4Runtime>),
}

fn is_qwen4_basalt(path: &Path) -> bool {
    is_basalt_path(path)
        && BasaltFile::open(path)
            .ok()
            .and_then(|b| b.meta.as_ref().map(|m| m.architecture() == "qwen4exp"))
            .unwrap_or(false)
}

fn open_abl_adapter(path: &Path) -> Result<Abl4File, EngineError> {
    Ok(load_abliteration_adapter(path, None)?.abl4)
}

struct GpuContext {
    rt_ptr: *mut CudaRuntime,
    kernels: ManuallyDrop<Box<KernelLibrary<'static>>>,
    gemm: ManuallyDrop<Box<NvrtcGemmBackend<'static>>>,
    loaded: ManuallyDrop<LoadedModel>,
}

unsafe impl Send for GpuContext {}
unsafe impl Sync for GpuContext {}

impl GpuContext {
    fn rt(&self) -> &CudaRuntime {
        unsafe { &*self.rt_ptr }
    }

    fn bind_ctx(&self) -> Result<(), EngineError> {
        self.rt().bind_current_thread()?;
        Ok(())
    }

    fn sync_all_streams(&self) {
        let _ = self.bind_ctx();
        let rt = self.rt();
        let _ = rt.blocking_sync_compute();
        let _ = rt.blocking_sync_copy();
        let _ = rt.blocking_sync_side();
    }
}

impl Drop for GpuContext {
    fn drop(&mut self) {
        self.sync_all_streams();
        if let LoadedModel::Mistral5(m5) = &mut *self.loaded {
            for slot in 0..m5.seq_trackers.len() {
                if m5.model.seq_len(slot) > 0
                    && let Err(e) = park_seq_s_state(m5, slot, true)
                {
                    log_warn("park", &format!("shutdown slot={slot} park failed: {e}"));
                }
            }
        }
        let rt = unsafe { &*self.rt_ptr };
        if let LoadedModel::DenseGqa(dg) = &mut *self.loaded {
            dg.free_gpu(rt);
        }
        unsafe {
            ManuallyDrop::drop(&mut self.loaded);
            ManuallyDrop::drop(&mut self.gemm);
            ManuallyDrop::drop(&mut self.kernels);
            drop(Box::from_raw(self.rt_ptr));
        }
    }
}

struct EngineInner {
    policy: PolicyConfig,
    caps: HardwareCaps,
    gpu: Option<GpuContext>,
    startup_info: EngineStartupInfo,
    ram_budget: RamBudgetController,
    last_ram_poll: Instant,
    ram_watch_errors: AtomicU64,
    ngram_index: Ngram4Index,
    utility_gate: CascadeUtilityGate,
    abl4_state: Abl4State,
    lora_state: LoraState,
    abl4_hash: [u8; 32],
    adapter_hash: [u8; 32],
    debug_taps: DebugTapSettings,
    vram_peak_mib: u64,
    loop_breaker_events: u64,
    vram_shrink_exhausted: bool,
    vram_shrink_backoff_until: Option<Instant>,
    vram_shrink_backoff_secs: u64,
    last_vram_shrink_at: Option<Instant>,
    last_vram_shrink_release_at: Option<Instant>,
    paired_burst_stop_tokens: Vec<u32>,
}

unsafe impl Send for EngineInner {}
unsafe impl Sync for EngineInner {}

impl EngineInner {
    fn rt(&self) -> Result<&CudaRuntime, EngineError> {
        self.gpu
            .as_ref()
            .map(GpuContext::rt)
            .ok_or_else(|| EngineError::Invalid("gpu context is released".to_string()))
    }

    fn bind_ctx(&self) -> Result<(), EngineError> {
        self.gpu
            .as_ref()
            .ok_or_else(|| EngineError::Invalid("gpu context is released".to_string()))?
            .bind_ctx()
    }

    fn loaded_ref(&self) -> Option<&LoadedModel> {
        self.gpu.as_ref().map(|g| &*g.loaded)
    }

    fn loaded_mut(&mut self) -> Option<&mut LoadedModel> {
        self.gpu.as_mut().map(|g| &mut *g.loaded)
    }

    fn ensure_gpu_loaded(&mut self) -> Result<(), EngineError> {
        if self.gpu.is_some() {
            return Ok(());
        }
        let (gpu, _cfg, info) = load_gpu_context(
            &self.policy,
            &self.caps,
            &self.ram_budget,
            &self.abl4_state,
            &self.lora_state,
        )?;
        self.startup_info = info;
        self.gpu = Some(gpu);
        self.vram_shrink_exhausted = false;
        self.vram_shrink_backoff_until = None;
        self.vram_shrink_backoff_secs = 0;
        self.last_vram_shrink_at = None;
        self.last_vram_shrink_release_at = None;
        self.update_vram_peak();
        log_info(
            "elastic",
            &format!(
                "gpu context reloaded model={} load_s={:.2} vram_free_mib={}",
                self.startup_info.model_id,
                self.startup_info.load_ms / 1000.0,
                self.startup_info.vram_free_mib
            ),
        );
        Ok(())
    }

    fn update_vram_peak(&mut self) {
        if let Some(ref gpu) = self.gpu
            && let Ok((free, total)) = gpu.rt().free_vram()
        {
            let used_mib = total.saturating_sub(free) as u64 / (1 << 20);
            self.vram_peak_mib = self.vram_peak_mib.max(used_mib);
        }
    }

    fn build_tap(&self, force_all_layers: bool) -> EagerDebugTap {
        if force_all_layers {
            EagerDebugTap::enabled(None)
        } else if self.debug_taps.enabled {
            let filter = if self.debug_taps.layers.is_empty() {
                None
            } else {
                Some(self.debug_taps.layers.clone())
            };
            EagerDebugTap::enabled(filter)
        } else {
            EagerDebugTap::disabled()
        }
    }

    fn poll_ram_budget(&mut self) -> Result<RamAction, EngineError> {
        if self.gpu.is_none() {
            return Ok(RamAction::Hold);
        }
        self.bind_ctx()?;
        let now = Instant::now();
        self.last_ram_poll = now;
        let Some(LoadedModel::Mistral5(m5)) = self.gpu.as_mut().map(|g| &mut *g.loaded) else {
            return Ok(RamAction::Hold);
        };
        let snap = read_mem_snapshot();
        let current_bytes = (m5.model.host_vmm_mapped_bytes() + m5.v2_store.ram_pages_bytes) as u64;
        let action = self
            .ram_budget
            .evaluate(&snap, current_bytes, m5.desired_host_bytes, now);
        match action {
            RamAction::Hold => {}
            RamAction::Shrink {
                target_release_bytes,
            } => {
                let target = target_release_bytes as usize;
                let tier1_freed = m5.v2_store.evict_ram_pages_bytes(target);
                let rem = target.saturating_sub(tier1_freed);
                let tier3_freed = if rem > 0 {
                    m5.model.shrink_host_vmm(rem)?
                } else {
                    0
                };
                if tier1_freed > 0 || tier3_freed > 0 {
                    log_info(
                        "ram",
                        &format!(
                            "adaptive shrink avail_mib={} psi_avg10={:.2} tier1_mib={} tier3_mib={}",
                            snap.effective_available_bytes() / (1 << 20),
                            snap.psi_some_avg10.unwrap_or(0.0),
                            tier1_freed / (1 << 20),
                            tier3_freed / (1 << 20),
                        ),
                    );
                }
            }
            RamAction::Regrow { target_add_bytes } => {
                let added = m5.model.regrow_host_vmm(target_add_bytes as usize)?;
                if added > 0 {
                    log_info(
                        "ram",
                        &format!(
                            "adaptive regrow avail_mib={} added_mib={}",
                            snap.effective_available_bytes() / (1 << 20),
                            added / (1 << 20),
                        ),
                    );
                }
            }
        }
        Ok(action)
    }

    fn vram_exceeds_quota(&self) -> bool {
        let Some(ref gpu) = self.gpu else {
            return false;
        };
        let Ok((free, total)) = gpu.rt().free_vram() else {
            return false;
        };
        if total == 0 {
            return false;
        }
        let used = total.saturating_sub(free) as u128;
        used.saturating_mul(100) > (total as u128).saturating_mul(VRAM_QUOTA_PCT)
    }

    fn enforce_vram_quota(&mut self, protected_slots: [bool; 2]) -> Result<(), EngineError> {
        if !self.vram_exceeds_quota() {
            return Ok(());
        }
        self.enforce_vram_quota_inner(protected_slots, 0)?;
        Ok(())
    }

    fn enforce_vram_quota_inner(
        &mut self,
        protected_slots: [bool; 2],
        target_release_bytes: u64,
    ) -> Result<u64, EngineError> {
        let Some(ref mut gpu) = self.gpu else {
            return Ok(0);
        };
        let _ = gpu.bind_ctx();
        let mut released_bytes = 0u64;
        match &mut *gpu.loaded {
            LoadedModel::DenseGqa(dg) => {
                dg.prefix_cache
                    .evict_all(&mut dg.kv_allocator, &mut dg.kv_arena);
                if target_release_bytes > 0
                    && dg.kv_allocator.allocated_pages() == 0
                    && let Ok(freed) = dg
                        .vram_vmm
                        .shrink_slabs_excluding(target_release_bytes as usize, |_| false)
                {
                    released_bytes = freed as u64;
                }
            }
            LoadedModel::Mistral5(m5) => {
                for (slot, &is_protected) in protected_slots.iter().enumerate() {
                    if is_protected {
                        continue;
                    }
                    if m5.model.seq_len(slot) > 0 {
                        let _ = park_seq_s_state(m5, slot, true);
                        m5.model.reset_seq(slot)?;
                        m5.seq_trackers[slot] = Mistral5SeqTracker::default();
                    } else if m5.model.mtp_pos(slot) > 0 {
                        m5.model.commit_mtp(slot, 0);
                    }
                }
                if target_release_bytes > 0 {
                    released_bytes =
                        m5.model.shrink_vram_vmm(target_release_bytes as usize)? as u64;
                }
            }
            LoadedModel::MuseGlimmer(mg) => {
                for (slot, &is_protected) in protected_slots.iter().enumerate() {
                    if is_protected {
                        continue;
                    }
                    if mg.model.seq_len(slot) > 0 {
                        mg.model.reset_seq(slot)?;
                        mg.seq_trackers[slot] = Mistral5SeqTracker::default();
                    }
                }
            }
            LoadedModel::Qwen4(q4) => {
                for (slot, &is_protected) in protected_slots.iter().enumerate() {
                    if !is_protected && q4.model.slot_seq_len(slot) > 0 {
                        q4.model.reset_slot(slot)?;
                        q4.seq_trackers[slot] = Qwen4SeqTracker::default();
                    }
                }
            }
        }
        Ok(released_bytes)
    }

    fn regrow_vram_slabs(&mut self, target_add_bytes: u64) -> Result<u64, EngineError> {
        let Some(ref mut gpu) = self.gpu else {
            return Ok(0);
        };
        let _ = gpu.bind_ctx();
        match &mut *gpu.loaded {
            LoadedModel::DenseGqa(dg) => {
                let added = dg.vram_vmm.regrow_slabs(target_add_bytes as usize)?;
                Ok(added as u64)
            }
            LoadedModel::Mistral5(m5) => {
                let added = m5.model.regrow_vram_vmm(target_add_bytes as usize)?;
                Ok(added as u64)
            }
            LoadedModel::MuseGlimmer(_) | LoadedModel::Qwen4(_) => Ok(0),
        }
    }

    fn apply_pending_vram_pressure(
        &mut self,
        protected_slots: [bool; 2],
        pending_vram: &Mutex<Option<(VramAction, VramSnapshot)>>,
        vram_shrunk_bytes: &AtomicU64,
    ) {
        let Some((action, snap)) = pending_vram.lock().unwrap().take() else {
            return;
        };
        if self.gpu.is_none() {
            return;
        }
        let headroom_mib = self.policy.vram_headroom_mib;
        let free_mib = snap.free_bytes / (1 << 20);
        match action {
            VramAction::Hold => {}
            VramAction::Shrink {
                target_release_bytes,
            } => {
                let target_mib = target_release_bytes / (1 << 20);
                let now = Instant::now();
                if self
                    .last_vram_shrink_release_at
                    .is_some_and(|t| now.saturating_duration_since(t) < VRAM_SHRINK_COOLDOWN)
                {
                    return;
                }
                if self
                    .vram_shrink_backoff_until
                    .is_some_and(|until| now < until)
                {
                    return;
                }
                let new_episode = self
                    .last_vram_shrink_at
                    .is_none_or(|t| now.saturating_duration_since(t) > Duration::from_secs(60));
                self.last_vram_shrink_at = Some(now);
                if new_episode {
                    self.vram_shrink_exhausted = false;
                    self.vram_shrink_backoff_secs = 0;
                }
                match self.enforce_vram_quota_inner(protected_slots, target_release_bytes) {
                    Ok(released) => {
                        if released > 0 {
                            self.vram_shrink_exhausted = false;
                            self.vram_shrink_backoff_until = None;
                            self.vram_shrink_backoff_secs = 0;
                            self.last_vram_shrink_release_at = Some(now);
                            let prev = vram_shrunk_bytes.load(Ordering::Acquire);
                            let next = prev.saturating_add(released);
                            vram_shrunk_bytes.store(next, Ordering::Release);
                            log_warn(
                                "vram",
                                &format!(
                                    "nvml shrink free_mib={free_mib} headroom_mib={headroom_mib} target_mib={target_mib} released_mib={}",
                                    released / (1 << 20)
                                ),
                            );
                        } else {
                            let next_backoff = if self.vram_shrink_backoff_secs == 0 {
                                2
                            } else {
                                (self.vram_shrink_backoff_secs.saturating_mul(2)).min(30)
                            };
                            self.vram_shrink_backoff_secs = next_backoff;
                            self.vram_shrink_backoff_until =
                                Some(now + Duration::from_secs(next_backoff));
                            if !self.vram_shrink_exhausted {
                                self.vram_shrink_exhausted = true;
                                log_warn(
                                    "vram",
                                    &format!(
                                        "nvml shrink exhausted free_mib={free_mib} headroom_mib={headroom_mib} target_mib={target_mib} released_mib=0"
                                    ),
                                );
                            }
                        }
                    }
                    Err(e) => {
                        log_warn("vram", &format!("nvml shrink error: {e}"));
                    }
                }
            }
            VramAction::Regrow { target_add_bytes } => {
                self.vram_shrink_exhausted = false;
                self.vram_shrink_backoff_until = None;
                self.vram_shrink_backoff_secs = 0;
                self.last_vram_shrink_at = None;
                self.last_vram_shrink_release_at = None;
                match self.regrow_vram_slabs(target_add_bytes) {
                    Ok(added) => {
                        let prev = vram_shrunk_bytes.load(Ordering::Acquire);
                        let next = prev.saturating_sub(added);
                        vram_shrunk_bytes.store(next, Ordering::Release);
                        if added > 0 {
                            log_info(
                                "vram",
                                &format!(
                                    "nvml regrow free_mib={free_mib} headroom_mib={headroom_mib} regrown_mib={}",
                                    added / (1 << 20)
                                ),
                            );
                        }
                    }
                    Err(e) => {
                        log_warn("vram", &format!("nvml regrow error: {e}"));
                    }
                }
            }
        }
    }

    fn release_gpu_context(&mut self) -> bool {
        if self.gpu.is_none() {
            return false;
        }
        if let Some(ref mut gpu) = self.gpu {
            let _ = gpu.bind_ctx();
            gpu.sync_all_streams();
            if let LoadedModel::Mistral5(m5) = &mut *gpu.loaded {
                for slot in 0..2 {
                    if m5.model.seq_len(slot) > 0 {
                        let _ = park_seq_s_state(m5, slot, true);
                    }
                }
            }
        }
        let _ = self.gpu.take();
        true
    }
}

fn mix_image_hashes_into_adapter(
    adapter_hash: &[u8; 32],
    image_hashes: &[(usize, usize, [u8; 32])],
    prefix_len: usize,
) -> [u8; 32] {
    let mut active = false;
    let mut buf = Vec::new();
    for &(start, end, h) in image_hashes {
        if start < prefix_len {
            if !active {
                buf.extend_from_slice(adapter_hash);
                active = true;
            }
            buf.extend_from_slice(&(start as u64).to_le_bytes());
            buf.extend_from_slice(&(end as u64).to_le_bytes());
            buf.extend_from_slice(&h);
        }
    }
    if active {
        caldera_models::mistral5::VisionMediaCache::hash_bytes(&buf)
    } else {
        *adapter_hash
    }
}

fn compute_prompt_image_hashes(
    model: &Mistral5Model<'_>,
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

fn compute_glimmer_prompt_image_hashes(
    model: &MuseGlimmerModel<'_>,
    prompt_tokens: &[u32],
    images: &[ImageAttachment],
) -> Vec<(usize, usize, [u8; 32])> {
    if images.is_empty() {
        return Vec::new();
    }
    let runs = caldera_models::muse_glimmer::find_glimmer_patch_runs(
        prompt_tokens,
        model.patch_token_id(),
    );
    runs.into_iter()
        .zip(images.iter())
        .map(|((start, end), img)| {
            (
                start,
                end,
                caldera_models::mistral5::VisionMediaCache::hash_bytes(&img.bytes),
            )
        })
        .collect()
}

fn clamp_glimmer_prefix_outside_images(
    mut prefix_len: usize,
    req_imgs: &[(usize, usize, [u8; 32])],
) -> usize {
    for &(start, end, _) in req_imgs {
        if start < prefix_len && prefix_len < end {
            prefix_len = start;
            break;
        }
    }
    prefix_len
}

fn extend_glimmer_chunk_past_images(
    mut end: usize,
    req_imgs: &[(usize, usize, [u8; 32])],
) -> usize {
    for &(start, span_end, _) in req_imgs {
        if start < end && end < span_end {
            end = span_end;
            break;
        }
    }
    end
}

fn longest_common_token_prefix(a: &[u32], b: &[u32], max_len: usize) -> usize {
    a.iter()
        .zip(b.iter())
        .take(max_len)
        .take_while(|(x, y)| x == y)
        .count()
}

fn image_hashes_match_prefix(
    tracker_imgs: &[(usize, usize, [u8; 32])],
    req_imgs: &[(usize, usize, [u8; 32])],
    prefix_len: usize,
) -> bool {
    let mut t_it = tracker_imgs.iter().filter(|&&(s, _, _)| s < prefix_len);
    let mut r_it = req_imgs.iter().filter(|&&(s, _, _)| s < prefix_len);
    loop {
        match (t_it.next(), r_it.next()) {
            (None, None) => return true,
            (Some(&(ts, te, th)), Some(&(rs, re, rh))) => {
                if ts != rs || te != re || th != rh || te > prefix_len {
                    return false;
                }
            }
            _ => return false,
        }
    }
}

fn image_hashes_match_live_prefix(
    tracker_imgs: &[(usize, usize, [u8; 32])],
    req_imgs: &[(usize, usize, [u8; 32])],
    prefix_len: usize,
) -> bool {
    let mut t_it = tracker_imgs.iter().filter(|&&(s, _, _)| s < prefix_len);
    let mut r_it = req_imgs.iter().filter(|&&(s, _, _)| s < prefix_len);
    loop {
        match (t_it.next(), r_it.next()) {
            (None, None) => return true,
            (Some(&(ts, te, th)), Some(&(rs, re, rh))) => {
                if ts != rs || te != re || th != rh {
                    return false;
                }
            }
            _ => return false,
        }
    }
}

#[cfg(test)]
fn compute_tracker_block_hash(
    model_id: &str,
    tracker: &Mistral5SeqTracker,
    aligned_len: usize,
) -> BlockHash {
    let eff_adapter =
        mix_image_hashes_into_adapter(&tracker.adapter_hash, &tracker.image_hashes, aligned_len);
    BlockHash::compute(
        BlockHash::ROOT,
        &tracker.tokens[..aligned_len],
        model_id,
        &eff_adapter,
        &tracker.abl4_hash,
    )
}

fn mtp_k0_sync_target(has_mtp: bool, mtp_before: usize) -> Option<usize> {
    if has_mtp && mtp_before > 0 {
        Some(mtp_before + 1)
    } else {
        None
    }
}

fn scan_park_dir(park_dir: &Path) -> (HashMap<BlockHash, ParkedMistral5Entry>, u64) {
    let Ok(rd) = std::fs::read_dir(park_dir) else {
        return (HashMap::new(), 0);
    };
    let mut candidates: Vec<(SystemTime, PathBuf)> = Vec::new();
    for entry in rd.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("fc") {
            continue;
        }
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if !meta.is_file() {
            continue;
        }
        let mtime = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
        candidates.push((mtime, path));
    }
    if candidates.is_empty() {
        return (HashMap::new(), 0);
    }
    candidates.sort_by_key(|a| std::cmp::Reverse(a.0));

    let Ok(mut ring) = DirectUringReader::new(8, 1 << 20) else {
        return (HashMap::new(), 0);
    };

    let mut valid: Vec<(BlockHash, PathBuf, usize)> = Vec::new();
    for (_, path) in candidates {
        if valid.len() >= MAX_PARKED_PREFIX_BUNDLES {
            break;
        }
        let Ok(reader) = PrefixParkReader::open(&path, &mut ring) else {
            continue;
        };
        let recs = reader.records();
        if recs.len() != 1 {
            continue;
        }
        let rec = recs[0];
        let token_count = rec.token_count as usize;
        if token_count == 0
            || !token_count.is_multiple_of(MISTRAL5_SDSA_TOKENS_PER_PAGE)
            || rec.kv_bytes == 0
            || rec.gdp_bytes as usize != MISTRAL5_GDP_CHECKPOINT_BYTES
        {
            continue;
        }
        if park_bundle_path(park_dir, &rec.block_hash) != path {
            continue;
        }
        valid.push((BlockHash(rec.block_hash), path, token_count));
    }

    let mut out = HashMap::with_capacity(valid.len());
    let mut clock = 0u64;
    for (hash, bundle_path, token_count) in valid.into_iter().rev() {
        clock += 1;
        out.insert(
            hash,
            ParkedMistral5Entry {
                bundle_path,
                hash,
                token_count,
                last_used: clock,
            },
        );
    }
    (out, clock)
}

fn park_seq_s_state(
    m5: &mut Mistral5Runtime,
    seq_slot: usize,
    force_disk: bool,
) -> Result<(), EngineError> {
    let tracker = &m5.seq_trackers[seq_slot];
    if tracker.tokens.len() < MISTRAL5_SDSA_TOKENS_PER_PAGE {
        return Ok(());
    }
    let Some(aligned_len) = m5
        .model
        .ckpt_positions_le(seq_slot, tracker.tokens.len())
        .into_iter()
        .find(|&p| !tracker.image_hashes.iter().any(|&(s, e, _)| s < p && e > p))
    else {
        return Ok(());
    };
    let model_id = m5.model.config().model_id.clone();
    let page_hashes = BlockHash::compute_page_chain(
        &tracker.tokens[..aligned_len],
        MISTRAL5_SDSA_TOKENS_PER_PAGE,
        &tracker.image_hashes,
        &model_id,
        &tracker.adapter_hash,
        &tracker.abl4_hash,
    );
    let Some(&tip_hash) = page_hashes.last() else {
        return Ok(());
    };
    let need_disk = force_disk
        || aligned_len.abs_diff(m5.last_disk_park_len[seq_slot]) >= V2_DISK_CKPT_GAP_TOKENS;
    let park_dir_ref = m5.park_dir.as_ref().map(|(d, _)| d.as_path());
    let has_ram_ckpt = m5.v2_store.ram_ckpts.contains_key(&tip_hash);
    let has_disk_ckpt = m5.v2_store.disk_ckpts.contains_key(&tip_hash);
    if has_ram_ckpt
        && (!need_disk || has_disk_ckpt)
        && page_hashes
            .iter()
            .all(|ph| m5.v2_store.has_page_available(ph, park_dir_ref))
    {
        m5.v2_store.lru_clock += 1;
        let clock = m5.v2_store.lru_clock;
        for &ph in &page_hashes {
            if let Some(p) = m5.v2_store.ram_pages.get_mut(&ph) {
                p.last_used = clock;
            }
        }
        if let Some(rc) = m5.v2_store.ram_ckpts.get_mut(&tip_hash) {
            rc.last_used = clock;
        }
        if let Some(dc) = m5.v2_store.disk_ckpts.get_mut(&tip_hash) {
            dc.last_used = clock;
        }
        return Ok(());
    }

    let missing_indices: Vec<usize> = page_hashes
        .iter()
        .enumerate()
        .filter_map(|(idx, ph)| {
            let in_ram = m5.v2_store.ram_pages.contains_key(ph);
            let on_disk = m5.v2_store.disk_page_refs.contains_key(ph);
            if !in_ram && (!on_disk || !need_disk) {
                Some(idx)
            } else {
                None
            }
        })
        .collect();
    let captured_pages = m5.model.capture_seq_pages(seq_slot, &missing_indices)?;
    let gdp_arc = if let Some(existing) = m5.v2_store.ram_ckpts.get(&tip_hash) {
        Arc::clone(&existing.gdp_buf)
    } else {
        m5.model.capture_seq_gdp_ckpt(seq_slot, aligned_len)?
    };
    let page_bundle_bytes = m5.model.sdsa_page_bundle_bytes() as u32;

    m5.v2_store.lru_clock += 1;
    let clock = m5.v2_store.lru_clock;
    let protected_set: HashSet<BlockHash> = page_hashes.iter().copied().collect();
    for &ph in &page_hashes {
        if let Some(p) = m5.v2_store.ram_pages.get_mut(&ph) {
            p.last_used = clock;
        }
    }
    let mut newly_captured: HashMap<BlockHash, Arc<Vec<u8>>> =
        HashMap::with_capacity(captured_pages.len());
    for (p_idx, buf) in captured_pages {
        let ph = page_hashes[p_idx];
        let arc = Arc::new(buf);
        newly_captured.insert(ph, Arc::clone(&arc));
        m5.v2_store
            .insert_ram_page_protected(ph, arc, clock, Some(&protected_set));
    }
    let all_in_ram_or_disk = page_hashes.iter().all(|ph| {
        m5.v2_store.ram_pages.contains_key(ph) || m5.v2_store.disk_page_refs.contains_key(ph)
    });
    if all_in_ram_or_disk {
        m5.v2_store
            .insert_ram_ckpt(tip_hash, page_hashes.clone(), Arc::clone(&gdp_arc), clock);
    }

    if need_disk
        && !has_disk_ckpt
        && let Some((ref park_dir, _)) = m5.park_dir
        && let Some(ref writer) = m5.park_writer
    {
        let mut pages_to_write: Vec<(BlockHash, Arc<Vec<u8>>)> = Vec::new();
        let mut all_pages_ready = true;
        for &ph in &page_hashes {
            if !m5.v2_store.disk_page_refs.contains_key(&ph) {
                if let Some(page_arc) = newly_captured
                    .get(&ph)
                    .or_else(|| m5.v2_store.ram_pages.get(&ph).map(|p| &p.bytes))
                {
                    pages_to_write.push((ph, Arc::clone(page_arc)));
                } else {
                    all_pages_ready = false;
                    break;
                }
            }
        }
        if all_pages_ready {
            for (ph, page_arc) in pages_to_write {
                writer.enqueue(V2ParkWriteOp::WritePage {
                    park_dir: park_dir.clone(),
                    hash: ph,
                    bytes: page_arc,
                });
            }
            for &ph in &page_hashes {
                *m5.v2_store.disk_page_refs.entry(ph).or_insert(0) += 1;
            }
            writer.enqueue(V2ParkWriteOp::WriteCkpt {
                park_dir: park_dir.clone(),
                tip_hash,
                token_count: aligned_len as u32,
                page_bundle_bytes,
                page_hashes: page_hashes.clone(),
                gdp_buf: gdp_arc,
            });
            let ckpt_path = v2_ckpt_path(park_dir, &tip_hash);
            m5.v2_store.disk_ckpts.insert(
                tip_hash,
                V2DiskCkpt {
                    path: ckpt_path,
                    page_hashes,
                    last_used: clock,
                },
            );
            while m5.v2_store.disk_ckpts.len() > MAX_PARKED_PREFIX_BUNDLES {
                let Some(evict_tip) = m5
                    .v2_store
                    .disk_ckpts
                    .iter()
                    .filter(|(k, _)| **k != tip_hash)
                    .min_by_key(|(_, e)| e.last_used)
                    .map(|(k, _)| *k)
                else {
                    break;
                };
                if let Some(old) = m5.v2_store.disk_ckpts.remove(&evict_tip) {
                    writer.enqueue(V2ParkWriteOp::RemoveFile(old.path));
                    for ph in old.page_hashes {
                        let drop_page = if let Some(rc) = m5.v2_store.disk_page_refs.get_mut(&ph) {
                            *rc = rc.saturating_sub(1);
                            *rc == 0
                        } else {
                            false
                        };
                        if drop_page {
                            m5.v2_store.disk_page_refs.remove(&ph);
                            writer.enqueue(V2ParkWriteOp::RemoveFile(v2_page_path(park_dir, &ph)));
                        }
                    }
                }
            }
            m5.last_disk_park_len[seq_slot] = aligned_len;
        }
    }
    Ok(())
}

enum ParkedMistral5Hit {
    V2 {
        tip_hash: BlockHash,
        token_count: usize,
        page_hashes: Vec<BlockHash>,
    },
    Legacy {
        hash: BlockHash,
        token_count: usize,
    },
}

impl ParkedMistral5Hit {
    fn token_count(&self) -> usize {
        match self {
            Self::V2 { token_count, .. } | Self::Legacy { token_count, .. } => *token_count,
        }
    }
}

fn find_best_parked_mistral5(
    m5: &Mistral5Runtime,
    tokens: &[u32],
    req_imgs: &[(usize, usize, [u8; 32])],
    adapter_h: &[u8; 32],
    abl4_h: &[u8; 32],
    min_len_exclusive: usize,
) -> Option<ParkedMistral5Hit> {
    if tokens.len() <= MISTRAL5_SDSA_TOKENS_PER_PAGE {
        return None;
    }
    let max_aligned =
        ((tokens.len() - 1) / MISTRAL5_SDSA_TOKENS_PER_PAGE) * MISTRAL5_SDSA_TOKENS_PER_PAGE;
    if max_aligned <= min_len_exclusive {
        return None;
    }
    let model_id = m5.model.config().model_id.as_str();
    let park_dir_ref = m5.park_dir.as_ref().map(|(d, _)| d.as_path());

    let mut best_v2: Option<ParkedMistral5Hit> = None;
    if !m5.v2_store.ram_ckpts.is_empty() || !m5.v2_store.disk_ckpts.is_empty() {
        let page_hashes = BlockHash::compute_page_chain(
            &tokens[..max_aligned],
            MISTRAL5_SDSA_TOKENS_PER_PAGE,
            req_imgs,
            model_id,
            adapter_h,
            abl4_h,
        );
        for p in (1..=page_hashes.len()).rev() {
            let tok_len = p * MISTRAL5_SDSA_TOKENS_PER_PAGE;
            if tok_len <= min_len_exclusive {
                break;
            }
            if req_imgs.iter().any(|&(s, e, _)| s < tok_len && e > tok_len) {
                continue;
            }
            let tip = page_hashes[p - 1];
            if m5.v2_store.has_ckpt_available(&tip, park_dir_ref) {
                best_v2 = Some(ParkedMistral5Hit::V2 {
                    tip_hash: tip,
                    token_count: tok_len,
                    page_hashes: page_hashes[..p].to_vec(),
                });
                break;
            }
        }
    }

    let legacy_min = best_v2
        .as_ref()
        .map_or(min_len_exclusive, ParkedMistral5Hit::token_count);
    let mut lens: Vec<usize> = m5
        .parked_s_states
        .values()
        .map(|e| e.token_count)
        .filter(|&p| {
            p >= MISTRAL5_SDSA_TOKENS_PER_PAGE
                && p <= max_aligned
                && p > legacy_min
                && !req_imgs.iter().any(|&(s, e, _)| s < p && e > p)
        })
        .collect();
    if !lens.is_empty() {
        lens.sort_unstable();
        lens.dedup();
        let has_legacy = |hash: &BlockHash| -> bool {
            m5.parked_s_states
                .get(hash)
                .is_some_and(|e| e.bundle_path.exists())
        };
        if req_imgs.is_empty() {
            let hashes = BlockHash::compute_prefixes(
                BlockHash::ROOT,
                tokens,
                &lens,
                model_id,
                adapter_h,
                abl4_h,
            );
            for (p, hash) in hashes.into_iter().rev() {
                if has_legacy(&hash) {
                    return Some(ParkedMistral5Hit::Legacy {
                        hash,
                        token_count: p,
                    });
                }
            }
        } else {
            for &p in lens.iter().rev() {
                let eff_adapter = mix_image_hashes_into_adapter(adapter_h, req_imgs, p);
                let hash = BlockHash::compute(
                    BlockHash::ROOT,
                    &tokens[..p],
                    model_id,
                    &eff_adapter,
                    abl4_h,
                );
                if has_legacy(&hash) {
                    return Some(ParkedMistral5Hit::Legacy {
                        hash,
                        token_count: p,
                    });
                }
            }
        }
    }
    best_v2
}

struct PrefetchedV2Data {
    gdp_buf: Option<Arc<Vec<u8>>>,
    pages: HashMap<BlockHash, Arc<Vec<u8>>>,
}

fn prefetch_v2_hit(m5: &Mistral5Runtime, hit: &ParkedMistral5Hit) -> Option<PrefetchedV2Data> {
    let ParkedMistral5Hit::V2 {
        tip_hash,
        page_hashes,
        ..
    } = hit
    else {
        return None;
    };
    let gdp_buf = m5
        .v2_store
        .ram_ckpts
        .get(tip_hash)
        .map(|c| Arc::clone(&c.gdp_buf));
    let mut pages = HashMap::new();
    for &ph in page_hashes {
        if let Some(p) = m5.v2_store.ram_pages.get(&ph) {
            pages.insert(ph, Arc::clone(&p.bytes));
        }
    }
    Some(PrefetchedV2Data { gdp_buf, pages })
}

fn try_restore_parked_mistral5_hit(
    m5: &mut Mistral5Runtime,
    seq_slot: usize,
    hit: &ParkedMistral5Hit,
    prefetched: Option<PrefetchedV2Data>,
) -> Option<usize> {
    match hit {
        ParkedMistral5Hit::V2 {
            tip_hash,
            token_count,
            page_hashes,
        } => {
            let park_dir_opt = m5.park_dir.as_ref().map(|(d, _)| d.clone());
            let tracker = &m5.seq_trackers[seq_slot];
            let live_full_pages =
                (m5.model.seq_len(seq_slot) / MISTRAL5_SDSA_TOKENS_PER_PAGE).min(page_hashes.len());
            let keep_pages = if live_full_pages > 0
                && tracker.tokens.len() >= live_full_pages * MISTRAL5_SDSA_TOKENS_PER_PAGE
            {
                let model_id = m5.model.config().model_id.as_str();
                let live_hashes = BlockHash::compute_page_chain(
                    &tracker.tokens[..live_full_pages * MISTRAL5_SDSA_TOKENS_PER_PAGE],
                    MISTRAL5_SDSA_TOKENS_PER_PAGE,
                    &tracker.image_hashes,
                    model_id,
                    &tracker.adapter_hash,
                    &tracker.abl4_hash,
                );
                live_hashes
                    .iter()
                    .zip(page_hashes.iter())
                    .take_while(|(a, b)| a == b)
                    .count()
            } else {
                0
            };

            let Some(gdp_arc) = prefetched
                .as_ref()
                .and_then(|pf| pf.gdp_buf.clone())
                .or_else(|| {
                    m5.v2_store
                        .ram_ckpts
                        .get(tip_hash)
                        .map(|c| Arc::clone(&c.gdp_buf))
                })
                .or_else(|| {
                    let path = m5.v2_store.disk_ckpts.get(tip_hash)?.path.clone();
                    let (_tc, _hashes, gdp) = read_v2_ckpt_gdp(&path)?;
                    Some(Arc::new(gdp))
                })
            else {
                m5.v2_store.remove_corrupt_ckpt(
                    tip_hash,
                    park_dir_opt.as_deref(),
                    m5.park_writer.as_ref(),
                );
                return None;
            };

            m5.v2_store.lru_clock += 1;
            let clock = m5.v2_store.lru_clock;
            let protected_set: HashSet<BlockHash> = page_hashes.iter().copied().collect();
            for &ph in page_hashes {
                if let Some(p) = m5.v2_store.ram_pages.get_mut(&ph) {
                    p.last_used = clock;
                }
            }
            let expected_page_bytes = m5.model.sdsa_page_bundle_bytes();
            let mut loaded_pages: Vec<Arc<Vec<u8>>> =
                Vec::with_capacity(page_hashes.len() - keep_pages);
            for &ph in &page_hashes[keep_pages..] {
                let page_opt = prefetched
                    .as_ref()
                    .and_then(|pf| pf.pages.get(&ph).cloned())
                    .or_else(|| {
                        m5.v2_store.ram_pages.get_mut(&ph).map(|p| {
                            p.last_used = clock;
                            Arc::clone(&p.bytes)
                        })
                    })
                    .or_else(|| {
                        let dir = park_dir_opt.as_ref()?;
                        let bytes = std::fs::read(v2_page_path(dir, &ph)).ok()?;
                        if expected_page_bytes > 0 && bytes.len() != expected_page_bytes {
                            return None;
                        }
                        let arc = Arc::new(bytes);
                        m5.v2_store.insert_ram_page_protected(
                            ph,
                            Arc::clone(&arc),
                            clock,
                            Some(&protected_set),
                        );
                        Some(arc)
                    });
                let Some(page_arc) = page_opt else {
                    m5.v2_store.remove_corrupt_ckpt(
                        tip_hash,
                        park_dir_opt.as_deref(),
                        m5.park_writer.as_ref(),
                    );
                    return None;
                };
                loaded_pages.push(page_arc);
            }
            let slice_refs: Vec<&[u8]> = loaded_pages.iter().map(|b| b.as_slice()).collect();
            let Ok(restored) =
                m5.model
                    .restore_seq_paged_from_slices(seq_slot, keep_pages, &slice_refs, &gdp_arc)
            else {
                m5.v2_store.remove_corrupt_ckpt(
                    tip_hash,
                    park_dir_opt.as_deref(),
                    m5.park_writer.as_ref(),
                );
                return None;
            };
            if restored != *token_count {
                m5.v2_store.remove_corrupt_ckpt(
                    tip_hash,
                    park_dir_opt.as_deref(),
                    m5.park_writer.as_ref(),
                );
                return None;
            }
            m5.v2_store
                .insert_ram_ckpt(*tip_hash, page_hashes.clone(), gdp_arc, clock);
            if let Some(dc) = m5.v2_store.disk_ckpts.get_mut(tip_hash) {
                dc.last_used = clock;
            }
            Some(restored)
        }
        ParkedMistral5Hit::Legacy { hash, .. } => {
            if let Some(entry) = m5.parked_s_states.get(hash).cloned()
                && entry.bundle_path.exists()
                && let Ok((kv_bytes, gdp_bytes)) = m5.model.restore_seq_prefix_bundle(
                    seq_slot,
                    &entry.bundle_path,
                    entry.hash,
                    entry.token_count,
                )
                && kv_bytes > 0
                && gdp_bytes > 0
            {
                m5.park_lru_clock += 1;
                if let Some(slot_entry) = m5.parked_s_states.get_mut(hash) {
                    slot_entry.last_used = m5.park_lru_clock;
                }
                return Some(entry.token_count);
            }
            None
        }
    }
}

fn alloc_dense_layer_pages(
    dg: &mut DenseGqaRuntime,
    pages: usize,
) -> Result<Vec<Vec<KvPageHandle>>, EngineError> {
    let nl = dg.model.config().num_layers;
    let mut out = vec![Vec::with_capacity(pages); nl];
    for _ in 0..pages {
        for layer_vec in &mut out {
            match dg.kv_allocator.alloc_page(&mut dg.kv_arena) {
                Ok(h) => layer_vec.push(h),
                Err(e) => {
                    for v in &out {
                        for &ph in v {
                            let _ = dg.kv_allocator.free_page(ph);
                        }
                    }
                    dg.kv_allocator.reclaim_empty_superblocks(&mut dg.kv_arena);
                    return Err(EngineError::Kv(e));
                }
            }
        }
    }
    Ok(out)
}

fn free_dense_layer_pages(dg: &mut DenseGqaRuntime, layer_pages: &[Vec<KvPageHandle>]) {
    for layer_vec in layer_pages {
        for &h in layer_vec {
            let _ = dg.kv_allocator.free_page(h);
        }
    }
    dg.kv_allocator.reclaim_empty_superblocks(&mut dg.kv_arena);
}

fn resolve_park_dir(policy: &PolicyConfig) -> Option<(PathBuf, bool)> {
    let custom = policy.park_dir.as_ref()?;
    let req_xfs = detect_fs_kind(custom) == FsKind::Xfs;
    Some((custom.clone(), req_xfs))
}

fn choose_kv_page_bytes(
    config: &ModelConfig,
    kv_dtype: DType,
) -> Result<(usize, usize), EngineError> {
    let kv_elem = match kv_dtype {
        DType::Fp8E4m3 => 1usize,
        DType::Bf16 => 2usize,
        other => {
            return Err(EngineError::Invalid(format!(
                "unsupported kv_dtype {other:?} (use bf16 or fp8)"
            )));
        }
    };
    let tok_bytes = config.kv_dim() * kv_elem;
    for page_bytes in [MIN_KV_PAGE_BYTES, 128 * 1024, MAX_KV_PAGE_BYTES] {
        if tok_bytes > 0 && page_bytes >= tok_bytes && page_bytes.is_multiple_of(tok_bytes) {
            return Ok((page_bytes, page_bytes / tok_bytes));
        }
    }
    Err(EngineError::Invalid(format!(
        "kv token byte size {tok_bytes} does not divide 64-256 KiB KV page"
    )))
}

fn hash_adapter_key(path: &Path, scale: f32) -> [u8; 32] {
    BlockHash::compute(
        BlockHash::ROOT,
        &[scale.to_bits()],
        &path.to_string_lossy(),
        &[0; 32],
        &[0; 32],
    )
    .0
}

pub fn capture_cpu_golden_trace(
    model_path: &Path,
    tokens: &[u32],
    abl_proj: Option<&Path>,
    lora: Option<&Path>,
) -> Result<CapturedTrace, EngineError> {
    if is_qwen4_basalt(model_path) {
        let mut cpu = CpuQwen4Ref::open(model_path)?;
        if let Some(ap) = abl_proj {
            cpu.set_abl4(Some(open_abl_adapter(ap)?), 1.0);
        }
        return Ok(cpu.capture_trace(tokens)?);
    }
    if is_basalt_path(model_path) {
        let is_glimmer = BasaltFile::open(model_path)
            .ok()
            .and_then(|b| b.meta)
            .is_some_and(|m| m.arch == "museglimmer");
        if is_glimmer {
            let mut cpu = CpuMuseGlimmerRef::open(model_path)?;
            if let Some(ap) = abl_proj {
                let loaded = load_abliteration_adapter(ap, Some(cpu.config().hidden_size))?;
                cpu.set_abl4(Some(loaded.abl4), 1.0);
            }
            return Ok(cpu.capture_trace(tokens)?);
        }
        let mut cpu = CpuMistral5Ref::open(model_path)?;
        if let Some(ap) = abl_proj {
            let loaded = load_abliteration_adapter(ap, Some(cpu.config().hidden_size))?;
            cpu.set_abl4(Some(loaded.abl4), 1.0);
        }
        if let Some(lp) = lora {
            cpu.set_lora(Some(DenseLoraFile::open(lp)?), 1.0);
        }
        return Ok(cpu.capture_trace(tokens)?);
    }

    let st = SafetensorsModel::open(model_path)?;
    let cfg = ModelConfig::load_for_path(model_path, &st, DType::Bf16)?;
    let mut cpu = CpuDenseGqaRef::load(&st, cfg.clone(), None)?;
    if let Some(ap) = abl_proj {
        let loaded = load_abliteration_adapter(ap, Some(cfg.hidden_size))?;
        cpu.set_abl4(&loaded.abl4, 1.0);
    }
    let out = cpu.forward_tokens(tokens);
    Ok(CapturedTrace {
        model_id: cfg.model_id,
        prompt_tokens: tokens.to_vec(),
        hidden_size: cfg.hidden_size as u32,
        vocab_size: cfg.vocab_size as u32,
        layers: out.layers,
        final_logits: out.logits,
    })
}

fn load_gpu_context(
    policy: &PolicyConfig,
    caps: &HardwareCaps,
    ram_budget: &RamBudgetController,
    abl4_state: &Abl4State,
    lora_state: &LoraState,
) -> Result<(GpuContext, ModelConfig, EngineStartupInfo), EngineError> {
    let t_load = Instant::now();
    let is_qwen4 = is_qwen4_basalt(&policy.model_path);
    let kv_dtype = match policy.kv_dtype {
        _ if is_qwen4 => DType::Q8_0,
        DType::Fp8E4m3 => DType::Fp8E4m3,
        _ => DType::Bf16,
    };
    let is_basalt = is_basalt_path(&policy.model_path);

    let rt = CudaRuntime::new(0)?;
    let device_name = rt.info.name.clone();
    let device_cc = format!("{}.{}", rt.info.cc_major, rt.info.cc_minor);
    let rt_ptr = Box::into_raw(Box::new(rt));

    let init_res = (|| -> Result<(GpuContext, ModelConfig, EngineStartupInfo), EngineError> {
        let rt_ref: &'static CudaRuntime = unsafe { &*rt_ptr };
        let cache_dir = std::env::var_os("XDG_CACHE_HOME")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
            .map(|p| p.join("caldera").join("cubin"));
        let kernels = KernelLibrary::load(rt_ref, cache_dir.as_deref())?;

        let abl_file: Option<(Abl4File, f32)> = if let Some(ref abl_path) = abl4_state.path {
            let loaded = load_abliteration_adapter(Path::new(abl_path), None)?;
            Some((loaded.abl4, abl4_state.scale))
        } else {
            None
        };
        let lora_file = if let Some(ref lora_path) = lora_state.path {
            Some((DenseLoraFile::open(Path::new(lora_path))?, lora_state.scale))
        } else {
            None
        };

        let gemm_box = Box::new(NvrtcGemmBackend::new(rt_ref, cache_dir.as_deref())?);
        let gemm_static: &'static NvrtcGemmBackend<'static> =
            unsafe { &*(&*gemm_box as *const NvrtcGemmBackend<'static>) };

        let (
            loaded,
            config,
            kernels_box,
            weights_mib,
            experts_mib,
            kv_mib,
            load_bytes,
            load_ms,
            load_gb_s,
        ) = if is_qwen4 {
            if lora_file.is_some() {
                return Err(EngineError::Invalid(
                    "dense LoRA is not supported for Qwen4 packs".to_string(),
                ));
            }
            let kernels_box = Box::new(kernels);
            let kernels_static: &'static KernelLibrary<'static> =
                unsafe { &*(&*kernels_box as *const KernelLibrary<'static>) };
            let opts = Qwen4LoadOptions {
                max_ram_bytes: policy.max_ram_gib.map(|g| g << 30),
                nvrtc_cache_dir: cache_dir,
                verify_section_checksums: false,
                abl4: abl_file,
                kv_dtype: DType::Q8_0,
                max_context_len: policy.ctx_size,
            };
            let model = Qwen4Model::open_with_shared(
                rt_ref,
                kernels_static,
                gemm_static,
                &policy.model_path,
                opts,
            )?;
            let config = model.config().clone();
            let prof = model.phase_profile().clone();
            let mib = 1u64 << 20;
            let q4_rt = Qwen4Runtime {
                model,
                seq_trackers: [Qwen4SeqTracker::default(), Qwen4SeqTracker::default()],
                ema_decode1_ms: 0.0,
                b2_batches_executed: 0,
                mtp_stats: MtpBenchStats::default(),
            };
            (
                LoadedModel::Qwen4(Box::new(q4_rt)),
                config,
                kernels_box,
                (prof.dense_bytes as u64) / mib,
                (prof.experts_bytes as u64) / mib,
                ((prof.seq_states_bytes + prof.scratch_bytes) as u64) / mib,
                prof.load_bytes,
                prof.load_ms,
                prof.load_gb_s,
            )
        } else if is_basalt {
            let kernels_box = Box::new(kernels);
            let kernels_static: &'static KernelLibrary<'static> =
                unsafe { &*(&*kernels_box as *const KernelLibrary<'static>) };
            let is_glimmer = BasaltFile::open(&policy.model_path)
                .ok()
                .and_then(|b| b.meta)
                .is_some_and(|m| m.arch == "museglimmer");

            if is_glimmer {
                if lora_file.is_some() {
                    return Err(EngineError::Invalid(
                        "dense LoRA is not supported for MuseGlimmer packs".to_string(),
                    ));
                }
                let mg_kv_dtype = match policy.kv_dtype {
                    DType::F16 | DType::Bf16 => policy.kv_dtype,
                    _ => DType::NvFp4,
                };
                let opts = MuseGlimmerLoadOptions {
                    ctx_size: policy.ctx_size,
                    near_kv_cells: None,
                    farkv_chunk_cells: None,
                    nvrtc_cache_dir: cache_dir,
                    abl4: abl_file,
                    kv_dtype: mg_kv_dtype,
                };
                let model = MuseGlimmerModel::open(
                    rt_ref,
                    kernels_static,
                    gemm_static,
                    &policy.model_path,
                    opts,
                )?;
                let config = model.config().clone();
                let prof = model.phase_profile();
                let l_ms = if prof.load_ms > 0.0 {
                    prof.load_ms
                } else {
                    t_load.elapsed().as_secs_f64() * 1000.0
                };
                let l_bytes = prof.load_bytes;
                let l_gbs = if prof.load_gb_s > 0.0 {
                    prof.load_gb_s
                } else if l_ms > 0.0 {
                    (l_bytes as f64) / (l_ms * 1e6)
                } else {
                    0.0
                };
                let weights_mib = (prof.dense_vram_bytes as u64) / (1 << 20);
                let kv_mib = ((prof.kv_vram_bytes + prof.scratch_vram_bytes) as u64) / (1 << 20);
                let mg_rt = MuseGlimmerRuntime {
                    model,
                    seq_trackers: [Mistral5SeqTracker::default(), Mistral5SeqTracker::default()],
                    ema_decode1_ms: 0.0,
                    b2_batches_executed: 0,
                    mtp_stats: MtpBenchStats::default(),
                };
                (
                    LoadedModel::MuseGlimmer(Box::new(mg_rt)),
                    config,
                    kernels_box,
                    weights_mib,
                    0u64,
                    kv_mib,
                    l_bytes,
                    l_ms,
                    l_gbs,
                )
            } else {
                let mut worker_cores: Vec<usize> =
                    if caps.cpu.p_cores.len() > 2 && !caps.cpu.e_cores.is_empty() {
                        caps.cpu.p_cores[2..]
                            .iter()
                            .chain(caps.cpu.e_cores.iter())
                            .copied()
                            .collect()
                    } else {
                        caps.cpu.moe_worker_cores()
                    };
                if worker_cores.is_empty() {
                    worker_cores = caps.cpu.moe_worker_cores();
                }
                let opts = Mistral5LoadOptions {
                    max_ram_bytes: policy.max_ram_gib.map(|g| g << 30),
                    max_vram_arena_bytes: None,
                    expert_cache_slots: None,
                    nvrtc_cache_dir: cache_dir,
                    verify_section_checksums: false,
                    abl4: abl_file,
                    lora: lora_file,
                    moe_worker_cores: Some(worker_cores),
                    io_core: Some(caps.cpu.host_core()),
                    kv_dtype,
                };

                let model = Mistral5Model::open(
                    rt_ref,
                    kernels_static,
                    gemm_static,
                    &policy.model_path,
                    opts,
                )?;
                let config = model.config().clone();
                let prof = model.phase_profile();
                let mem = read_mem_snapshot();
                let desired_host_bytes =
                    ram_budget.initial_budget_bytes(&mem, model.estimated_cold_weights_bytes());
                let park_dir = resolve_park_dir(policy);
                let elapsed_ms = t_load.elapsed().as_secs_f64() * 1000.0;
                let l_ms = if prof.load_ms > 0.0 {
                    prof.load_ms
                } else {
                    elapsed_ms
                };
                let l_bytes = prof.load_bytes;
                let l_gbs = if prof.load_gb_s > 0.0 {
                    prof.load_gb_s
                } else if l_ms > 0.0 {
                    (l_bytes as f64) / (l_ms * 1e6)
                } else {
                    0.0
                };
                let weights_mib = (prof.dense_bytes as u64) / (1 << 20);
                let experts_mib = (prof.arena_bytes as u64) / (1 << 20);
                let kv_mib = ((prof.seq_states_bytes + prof.scratch_bytes + prof.staging_bytes)
                    as u64)
                    / (1 << 20);
                let (parked_s_states, park_lru_clock) = park_dir
                    .as_ref()
                    .map(|(dir, _)| scan_park_dir(dir))
                    .unwrap_or_else(|| (HashMap::new(), 0));
                let v2_store = park_dir
                    .as_ref()
                    .map(|(dir, _)| V2PagedPrefixStore::scan_dir(dir))
                    .unwrap_or_else(V2PagedPrefixStore::empty);
                if (!v2_store.disk_ckpts.is_empty() || !parked_s_states.is_empty())
                    && let Some((ref dir, _)) = park_dir
                {
                    log_info(
                        "park",
                        &format!(
                            "indexed {} v2 paged checkpoints ({} unique pages) + {} legacy bundles from {}",
                            v2_store.disk_ckpts.len(),
                            v2_store.disk_page_refs.len(),
                            parked_s_states.len(),
                            dir.display()
                        ),
                    );
                }
                let park_writer = park_dir.as_ref().map(|_| V2ParkWriter::start());
                let m5_rt = Mistral5Runtime {
                    model,
                    desired_host_bytes,
                    seq_trackers: [Mistral5SeqTracker::default(), Mistral5SeqTracker::default()],
                    parked_s_states,
                    v2_store,
                    park_lru_clock,
                    last_disk_park_len: [0; 2],
                    park_dir,
                    park_writer,
                    ema_decode1_ms: 0.0,
                    paired_ema_p: 0.60,
                    chance_calib: DraftChanceCalib::default(),
                    b2_batches_executed: 0,
                    mtp_stats: MtpBenchStats::default(),
                };
                (
                    LoadedModel::Mistral5(Box::new(m5_rt)),
                    config,
                    kernels_box,
                    weights_mib,
                    experts_mib,
                    kv_mib,
                    l_bytes,
                    l_ms,
                    l_gbs,
                )
            }
        } else {
            let st = SafetensorsModel::open(&policy.model_path)?;
            let config = ModelConfig::load_for_path(&policy.model_path, &st, kv_dtype)?;
            let (kv_page_bytes, kv_page_tokens) = choose_kv_page_bytes(&config, kv_dtype)?;

            let mut model = DenseGqaModel::load_safetensors(rt_ref, &st, config.clone())?;

            if let Some((ref abl, scale)) = abl_file {
                model.load_abl4(rt_ref, abl, scale)?;
            }

            let (free_vram, _) = rt_ref.free_vram()?;
            let headroom_bytes = policy.vram_headroom_mib * (1 << 20);
            let avail_for_kv = free_vram.saturating_sub(headroom_bytes);
            let desired_pages = policy.ctx_size.div_ceil(kv_page_tokens) * config.num_layers;
            let desired_half_bytes = desired_pages * kv_page_bytes;
            let max_half_slabs = (avail_for_kv / (2 * COARSE_VMM_SLAB_BYTES)).max(1);
            let desired_half_slabs = desired_half_bytes.div_ceil(COARSE_VMM_SLAB_BYTES).max(1);
            let half_slabs = desired_half_slabs.min(max_half_slabs).min(8);
            let total_vmm_bytes = half_slabs * 2 * COARSE_VMM_SLAB_BYTES;

            let mut vram_vmm =
                CoarseVmmPool::new_vram(rt_ref, total_vmm_bytes, COARSE_VMM_SLAB_BYTES)?;
            for idx in 0..(half_slabs * 2) {
                vram_vmm.map_slab(idx)?;
            }
            let kv_half_bytes = half_slabs * COARSE_VMM_SLAB_BYTES;
            let k_cache_base = vram_vmm.base_ptr();
            let v_cache_base = k_cache_base + kv_half_bytes as u64;
            let kv_arena =
                TwoSidedSuperblockArena::new(k_cache_base, kv_half_bytes, SUPERBLOCK_BYTES);
            let kv_allocator = PagedKvAllocator::for_arena(&kv_arena, kv_page_bytes)?;

            let max_pages_per_layer = (kv_half_bytes / kv_page_bytes) / config.num_layers.max(1);
            let max_chunk_tokens = if config.hidden_size >= 2048 { 128 } else { 256 };
            let scratch = DenseGqaScratch::alloc(
                rt_ref,
                &config,
                model.compute_dtype(),
                max_chunk_tokens,
                max_pages_per_layer.max(1),
            )?;

            let kv_mib = (vram_vmm.mapped_bytes() as u64) / (1 << 20);
            let l_bytes = model.estimated_cold_weights_bytes();
            let l_ms = t_load.elapsed().as_secs_f64() * 1000.0;
            let l_gbs = if l_ms > 0.0 {
                (l_bytes as f64) / (l_ms * 1e6)
            } else {
                0.0
            };
            let (post_free_dg, total_dg) = rt_ref.free_vram()?;
            let used_dg_mib = total_dg.saturating_sub(post_free_dg) as u64 / (1 << 20);
            let weights_mib = used_dg_mib.saturating_sub(kv_mib);

            let dg_rt = DenseGqaRuntime {
                vram_vmm: ManuallyDrop::new(vram_vmm),
                model,
                scratch,
                kv_arena,
                kv_allocator,
                k_cache_base,
                v_cache_base,
                kv_page_tokens,
                kv_dtype,
                prefix_cache: PrefixKvCache::default(),
            };
            (
                LoadedModel::DenseGqa(Box::new(dg_rt)),
                config,
                Box::new(kernels),
                weights_mib,
                0u64,
                kv_mib,
                l_bytes,
                l_ms,
                l_gbs,
            )
        };

        let (post_free, total_vram) = rt_ref.free_vram()?;
        let info = EngineStartupInfo {
            device_name: device_name.clone(),
            device_cc: device_cc.clone(),
            vram_total_mib: (total_vram as u64) / (1 << 20),
            vram_weights_mib: weights_mib,
            vram_experts_mib: experts_mib,
            vram_kv_mib: kv_mib,
            vram_free_mib: (post_free as u64) / (1 << 20),
            load_ms,
            load_gb_s,
            load_bytes,
            model_id: config.model_id.clone(),
            model_path: policy.model_path.clone(),
            abl4: abl4_state.path.clone(),
            lora: lora_state.path.clone(),
            ctx_size: policy.ctx_size,
            kv_dtype: config.kv_dtype,
            allow_bg_batch_2: policy.allow_bg_batch_2,
        };
        let gpu = GpuContext {
            rt_ptr,
            kernels: ManuallyDrop::new(kernels_box),
            gemm: ManuallyDrop::new(gemm_box),
            loaded: ManuallyDrop::new(loaded),
        };
        Ok((gpu, config, info))
    })();

    match init_res {
        Ok(res) => Ok(res),
        Err(e) => {
            unsafe {
                drop(Box::from_raw(rt_ptr));
            }
            Err(e)
        }
    }
}

fn handle_prepare_for_sleep_shared(
    going_to_sleep: bool,
    sleep_gate: &SleepGate,
    gate: &PriorityGate,
    inner: &Mutex<EngineInner>,
) {
    if going_to_sleep {
        sleep_gate.set_sleeping(true);
        let _lease = gate.acquire(RequestPriority::Interactive);
        let mut guard = inner.lock().unwrap();
        if let Some(ref mut gpu) = guard.gpu {
            gpu.sync_all_streams();
            if let LoadedModel::Mistral5(m5) = &mut *gpu.loaded {
                for slot in 0..2 {
                    if m5.model.seq_len(slot) > 0 {
                        let _ = park_seq_s_state(m5, slot, true);
                    }
                }
            }
        }
        log_info(
            "sleep",
            "PrepareForSleep(true): drained active step and synchronized GPU streams",
        );
    } else {
        {
            let _lease = gate.acquire(RequestPriority::Interactive);
            let mut guard = inner.lock().unwrap();
            if let Some(ref gpu) = guard.gpu {
                let healthy = gpu.bind_ctx().is_ok()
                    && gpu.rt().blocking_sync_compute().is_ok()
                    && gpu.rt().free_vram().is_ok();
                if !healthy {
                    log_warn(
                        "sleep",
                        "PrepareForSleep(false): CUDA context unhealthy after wake, reloading",
                    );
                    let _ = guard.gpu.take();
                    if let Err(e) = guard.ensure_gpu_loaded() {
                        log_warn("sleep", &format!("CUDA reload after wake failed: {e}"));
                    }
                }
            }
        }
        sleep_gate.set_sleeping(false);
        log_info("sleep", "PrepareForSleep(false): resumed after wake");
    }
}

pub struct CalderaEngine {
    ram_monitor: Option<RamMonitorGuard>,
    vram_watcher: Option<NvmlVramWatcher>,
    sleep_monitor: Option<SleepMonitor>,
    gate: Arc<PriorityGate>,
    sleep_gate: Arc<SleepGate>,
    batch_coord: BatchCoordinator,
    inner: Arc<Mutex<EngineInner>>,
    pending_vram: Arc<Mutex<Option<(VramAction, VramSnapshot)>>>,
    vram_shrunk_bytes: Arc<AtomicU64>,
    epoch: Instant,
    last_activity_ms: Arc<AtomicU64>,
    model_config: ModelConfig,
    caps: HardwareCaps,
    device_name: String,
    device_cc: String,
    is_mistral5: bool,
    is_muse_glimmer: bool,
    is_qwen4: bool,
}

impl CalderaEngine {
    pub fn load(policy: PolicyConfig) -> Result<Self, EngineError> {
        let caps = HardwareCaps::detect();
        let ram_budget = RamBudgetController::new(policy.max_ram_gib.map(|g| g << 30));
        let is_basalt = is_basalt_path(&policy.model_path);
        let is_qwen4 = is_qwen4_basalt(&policy.model_path);

        let mut abl4_state = Abl4State::default();
        let mut abl4_hash = [0u8; 32];
        if let Some(ref abl_path) = policy.abl_proj {
            abl4_state = Abl4State {
                path: Some(abl_path.display().to_string()),
                scale: 1.0,
            };
            abl4_hash = hash_adapter_key(abl_path, 1.0);
        }

        let mut lora_state = LoraState::default();
        let mut adapter_hash = [0u8; 32];
        if let Some(ref lora_path) = policy.lora {
            lora_state = LoraState {
                path: Some(lora_path.display().to_string()),
                scale: 1.0,
            };
            adapter_hash = hash_adapter_key(lora_path, 1.0);
        }

        let (gpu, config, startup_info) =
            load_gpu_context(&policy, &caps, &ram_budget, &abl4_state, &lora_state)?;
        let device_name = startup_info.device_name.clone();
        let device_cc = startup_info.device_cc.clone();
        let vram_peak_mib = startup_info
            .vram_total_mib
            .saturating_sub(startup_info.vram_free_mib);
        let headroom_bytes = (policy.vram_headroom_mib as u64) * (1 << 20);
        let idle_unload_secs = policy.idle_unload_secs;

        let inner = EngineInner {
            policy,
            caps: caps.clone(),
            gpu: Some(gpu),
            startup_info,
            ram_budget,
            last_ram_poll: Instant::now(),
            ram_watch_errors: AtomicU64::new(0),
            ngram_index: Ngram4Index::new(22, 1 << 20),
            utility_gate: CascadeUtilityGate::default(),
            abl4_state,
            lora_state,
            abl4_hash,
            adapter_hash,
            debug_taps: DebugTapSettings::default(),
            vram_peak_mib,
            loop_breaker_events: 0,
            vram_shrink_exhausted: false,
            vram_shrink_backoff_until: None,
            vram_shrink_backoff_secs: 0,
            last_vram_shrink_at: None,
            last_vram_shrink_release_at: None,
            paired_burst_stop_tokens: Vec::new(),
        };

        let inner_arc = Arc::new(Mutex::new(inner));
        let gate = Arc::new(PriorityGate::new());
        let sleep_gate = Arc::new(SleepGate::new());
        let pending_vram: Arc<Mutex<Option<(VramAction, VramSnapshot)>>> =
            Arc::new(Mutex::new(None));
        let vram_shrunk_bytes = Arc::new(AtomicU64::new(0));
        let epoch = Instant::now();
        let last_activity_ms = Arc::new(AtomicU64::new(0));

        let ram_monitor = if is_basalt || idle_unload_secs > 0 {
            let psi_mon = if is_basalt {
                Some(Arc::new(PsiMemoryMonitor::open()))
            } else {
                None
            };
            let signal = Arc::new(RamMonitorStop {
                stop: Mutex::new(false),
                cv: Condvar::new(),
                psi: psi_mon.clone(),
            });
            let sig_clone = Arc::clone(&signal);
            let inner_clone = Arc::clone(&inner_arc);
            let gate_clone = Arc::clone(&gate);
            let pending_clone = Arc::clone(&pending_vram);
            let shrunk_clone = Arc::clone(&vram_shrunk_bytes);
            let last_act_clone = Arc::clone(&last_activity_ms);
            let poll_dur = if is_basalt {
                RAM_POLL_INTERVAL
            } else {
                IDLE_POLL_INTERVAL
            };
            let handle = thread::Builder::new()
                .name("caldera-ram-watch".to_string())
                .spawn(move || {
                    loop {
                        if *sig_clone.stop.lock().unwrap() {
                            break;
                        }
                        if let Some(ref psi) = psi_mon {
                            let _ = psi.poll_triggered(poll_dur);
                            if *sig_clone.stop.lock().unwrap() {
                                break;
                            }
                        } else {
                            let guard = sig_clone.stop.lock().unwrap();
                            if *guard {
                                break;
                            }
                            let (guard, _) = sig_clone.cv.wait_timeout(guard, poll_dur).unwrap();
                            if *guard {
                                break;
                            }
                        }
                        if let Ok(mut inner_guard) = inner_clone.try_lock() {
                            if is_basalt && let Err(e) = inner_guard.poll_ram_budget() {
                                inner_guard.ram_watch_errors.fetch_add(1, Ordering::AcqRel);
                                log_warn("ram", &format!("ram budget poll error: {e}"));
                            }
                            if gate_clone.active_requests.load(Ordering::Acquire) == 0 {
                                inner_guard.apply_pending_vram_pressure(
                                    [false, false],
                                    &pending_clone,
                                    &shrunk_clone,
                                );
                                if idle_unload_secs > 0 && inner_guard.gpu.is_some() {
                                    let now_ms = epoch.elapsed().as_millis() as u64;
                                    let last_ms = last_act_clone.load(Ordering::Acquire);
                                    let idle_ms = now_ms.saturating_sub(last_ms);
                                    if idle_ms >= idle_unload_secs.saturating_mul(1000)
                                        && inner_guard.release_gpu_context()
                                    {
                                        shrunk_clone.store(0, Ordering::Release);
                                        log_info(
                                            "elastic",
                                            &format!(
                                                "idle unload after {idle_unload_secs}s: released gpu context and host weight mappings"
                                            ),
                                        );
                                    }
                                }
                            }
                        }
                    }
                })
                .ok();
            Some(RamMonitorGuard { signal, handle })
        } else {
            None
        };

        let vram_watcher = if headroom_bytes > 0 {
            let pending_v = Arc::clone(&pending_vram);
            let shrunk_v = Arc::clone(&vram_shrunk_bytes);
            let gate_v = Arc::clone(&gate);
            let inner_v = Arc::clone(&inner_arc);
            match NvmlVramWatcher::start_with_shared_shrunk(
                0,
                headroom_bytes,
                VRAM_POLL_INTERVAL,
                Arc::clone(&vram_shrunk_bytes),
                move |act, snap| {
                    *pending_v.lock().unwrap() = Some((act, snap));
                    if gate_v.active_requests.load(Ordering::Acquire) == 0
                        && let Ok(mut guard) = inner_v.try_lock()
                    {
                        guard.apply_pending_vram_pressure([false, false], &pending_v, &shrunk_v);
                    }
                },
            ) {
                Ok(w) => Some(w),
                Err(e) => {
                    log_debug("vram", &format!("nvml watcher unavailable: {e}"));
                    None
                }
            }
        } else {
            None
        };

        let sleep_monitor = {
            let sg = Arc::clone(&sleep_gate);
            let gt = Arc::clone(&gate);
            let inn = Arc::clone(&inner_arc);
            SleepMonitor::start_system(move |going_to_sleep| {
                handle_prepare_for_sleep_shared(going_to_sleep, &sg, &gt, &inn);
            })
        };
        if sleep_monitor.is_none() {
            log_debug(
                "sleep",
                "system dbus socket unavailable; PrepareForSleep listener disabled",
            );
        }

        let is_muse_glimmer = config.arch == ModelArch::MuseGlimmerHybrid;
        let is_m5_only = is_basalt && !is_muse_glimmer && !is_qwen4;
        Ok(Self {
            ram_monitor,
            vram_watcher,
            sleep_monitor,
            gate,
            sleep_gate,
            batch_coord: BatchCoordinator::new(),
            inner: inner_arc,
            pending_vram,
            vram_shrunk_bytes,
            epoch,
            last_activity_ms,
            model_config: config,
            caps,
            device_name,
            device_cc,
            is_mistral5: is_m5_only,
            is_muse_glimmer,
            is_qwen4,
        })
    }

    pub fn startup_info(&self) -> EngineStartupInfo {
        self.inner.lock().unwrap().startup_info.clone()
    }

    pub fn is_gpu_resident(&self) -> bool {
        self.inner.lock().unwrap().gpu.is_some()
    }

    pub fn handle_prepare_for_sleep(&self, going_to_sleep: bool) {
        handle_prepare_for_sleep_shared(going_to_sleep, &self.sleep_gate, &self.gate, &self.inner);
    }

    pub fn idle_release(&self) -> IdleReleaseResult {
        let active = self.gate.active_requests.load(Ordering::Acquire);
        if active > 0 {
            let used_mib = self.telemetry().vram_used_mib;
            return IdleReleaseResult {
                released: false,
                already_released: false,
                active_requests: active,
                vram_used_mib: used_mib,
            };
        }
        let _lease = self.gate.acquire(RequestPriority::Interactive);
        let active_now = self.gate.active_requests.load(Ordering::Acquire);
        if active_now > 0 {
            let used_mib = self.telemetry().vram_used_mib;
            return IdleReleaseResult {
                released: false,
                already_released: false,
                active_requests: active_now,
                vram_used_mib: used_mib,
            };
        }
        let mut guard = self.inner.lock().unwrap();
        if guard.gpu.is_none() {
            return IdleReleaseResult {
                released: false,
                already_released: true,
                active_requests: 0,
                vram_used_mib: 0,
            };
        }
        let released = guard.release_gpu_context();
        self.vram_shrunk_bytes.store(0, Ordering::Release);
        if released {
            log_info(
                "elastic",
                "idle-release completed: gpu context and host weight mappings released",
            );
        }
        IdleReleaseResult {
            released,
            already_released: !released,
            active_requests: 0,
            vram_used_mib: 0,
        }
    }

    fn touch_activity(&self) {
        let now_ms = self.epoch.elapsed().as_millis() as u64;
        self.last_activity_ms.store(now_ms, Ordering::Release);
    }

    pub fn config(&self) -> &ModelConfig {
        &self.model_config
    }

    pub fn caps(&self) -> &HardwareCaps {
        &self.caps
    }

    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    pub fn device_cc(&self) -> &str {
        &self.device_cc
    }

    pub fn is_mistral5(&self) -> bool {
        self.is_mistral5
    }

    pub fn is_muse_glimmer(&self) -> bool {
        self.is_muse_glimmer
    }

    pub fn kv_allocated_pages(&self) -> usize {
        let guard = self.inner.lock().unwrap();
        match guard.loaded_ref() {
            Some(LoadedModel::DenseGqa(dg)) => dg.kv_allocator.allocated_pages(),
            _ => 0,
        }
    }

    pub fn prefix_cache_len(&self) -> usize {
        let guard = self.inner.lock().unwrap();
        match guard.loaded_ref() {
            Some(LoadedModel::DenseGqa(dg)) => dg.prefix_cache.eligible_len(),
            Some(LoadedModel::Mistral5(m5)) => {
                m5.v2_store.unique_ckpt_count() + m5.parked_s_states.len()
            }
            Some(LoadedModel::MuseGlimmer(mg)) => mg
                .seq_trackers
                .iter()
                .filter(|t| !t.tokens.is_empty())
                .count(),
            Some(LoadedModel::Qwen4(q4)) => q4
                .seq_trackers
                .iter()
                .filter(|t| !t.tokens.is_empty())
                .count(),
            None => 0,
        }
    }

    pub fn host_vmm_mapped_bytes(&self) -> usize {
        let guard = self.inner.lock().unwrap();
        match guard.loaded_ref() {
            Some(LoadedModel::Mistral5(m5)) => m5.model.host_vmm_mapped_bytes(),
            Some(LoadedModel::MuseGlimmer(mg)) => mg.model.pinned_embed_bytes(),
            Some(LoadedModel::Qwen4(q4)) => q4.model.host_pinned_bytes(),
            _ => 0,
        }
    }

    pub fn b2_batch_count(&self) -> u64 {
        let guard = self.inner.lock().unwrap();
        match guard.loaded_ref() {
            Some(LoadedModel::Mistral5(m5)) => m5.b2_batches_executed,
            Some(LoadedModel::MuseGlimmer(mg)) => mg.b2_batches_executed,
            Some(LoadedModel::Qwen4(q4)) => q4.b2_batches_executed,
            _ => 0,
        }
    }

    pub fn set_profile_gpu_phases(&self, enabled: bool) {
        let mut guard = self.inner.lock().unwrap();
        if let Some(LoadedModel::Mistral5(m5)) = guard.loaded_mut() {
            m5.model.set_profile_gpu_phases(enabled);
        }
    }

    pub fn reset_profile(&self) {
        let mut guard = self.inner.lock().unwrap();
        match guard.loaded_mut() {
            Some(LoadedModel::Mistral5(m5)) => {
                m5.model.reset_phase_profile();
                m5.mtp_stats = MtpBenchStats::default();
            }
            Some(LoadedModel::MuseGlimmer(mg)) => {
                mg.model.reset_phase_profile();
                mg.mtp_stats = MtpBenchStats::default();
            }
            Some(LoadedModel::Qwen4(q4)) => {
                q4.mtp_stats = MtpBenchStats::default();
            }
            _ => {}
        }
    }

    pub fn mistral5_profile(&self) -> Option<Mistral5EngineProfile> {
        let mut guard = self.inner.lock().unwrap();
        let inner = &mut *guard;
        let _ = inner.bind_ctx();
        let utility_acc = inner.utility_gate.ema_accepted;
        let utility_ratio = inner.utility_gate.ema_verify_cost_ratio;
        let gpu = inner.gpu.as_ref()?;
        let rt = gpu.rt();
        let LoadedModel::Mistral5(m5) = &*gpu.loaded else {
            return None;
        };
        let mut mtp = m5.mtp_stats.clone();
        mtp.utility_ema_accepted = utility_acc;
        mtp.utility_ema_cost_ratio = utility_ratio;
        let bt = m5.model.bell_timing_stats().unwrap_or_default();
        Some(Mistral5EngineProfile {
            phase: m5.model.phase_profile(),
            mtp,
            bell_dispatches: bt.dispatches,
            bell_tasks: bt.executed_cpu_tasks,
            bell_bytes: bt.total_bytes_processed,
            bell_busy_ns: bt.total_busy_ns,
            bell_acquire_ns: bt.acquire_ns,
            bell_phase1_ns: bt.phase1_ns,
            bell_pack_ns: bt.pack_ns,
            bell_phase2_ns: bt.phase2_ns,
            expert_cache: m5.model.expert_cache_telemetry(),
            end_mem: capture_mem_audit("end_bench", Some(rt)),
        })
    }

    pub fn poll_ram_budget(&self) -> Result<RamAction, EngineError> {
        let mut guard = self.inner.lock().unwrap();
        guard.poll_ram_budget()
    }

    pub fn ram_watch_error_count(&self) -> u64 {
        let guard = self.inner.lock().unwrap();
        guard.ram_watch_errors.load(Ordering::Acquire)
    }

    pub fn set_paired_burst_stop_tokens(&self, tokens: Vec<u32>) {
        let mut guard = self.inner.lock().unwrap();
        guard.paired_burst_stop_tokens = tokens;
    }

    pub fn park_s_state_now(&self, seq_slot: usize) -> Result<usize, EngineError> {
        let _lease = self.gate.acquire(RequestPriority::Interactive);
        let mut guard = self.inner.lock().unwrap();
        let inner = &mut *guard;
        if let Some(LoadedModel::Mistral5(m5)) = inner.loaded_mut() {
            park_seq_s_state(m5, seq_slot, true)?;
            if let Some(writer) = &m5.park_writer {
                writer.flush();
            }
            return Ok(m5.v2_store.disk_ckpts.len() + m5.parked_s_states.len());
        }
        Ok(0)
    }

    pub fn restore_parked_prefix_bundle(
        &self,
        bundle_path: &Path,
        hash: BlockHash,
        token_count: usize,
    ) -> Result<(usize, usize), EngineError> {
        let _lease = self.gate.acquire(RequestPriority::Interactive);
        let mut guard = self.inner.lock().unwrap();
        let inner = &mut *guard;
        inner.ensure_gpu_loaded()?;
        inner.bind_ctx()?;
        if let Some(LoadedModel::Mistral5(m5)) = inner.loaded_mut() {
            let is_v2 = bundle_path.extension().and_then(|e| e.to_str()) == Some("gdp")
                || m5.v2_store.disk_ckpts.contains_key(&hash)
                || m5.v2_store.ram_ckpts.contains_key(&hash);
            if is_v2 {
                if let Some(writer) = &m5.park_writer {
                    writer.flush();
                }
                let (tc, page_hashes) = if let Some(rc) = m5.v2_store.ram_ckpts.get(&hash) {
                    (
                        rc.page_hashes.len() * MISTRAL5_SDSA_TOKENS_PER_PAGE,
                        rc.page_hashes.clone(),
                    )
                } else if let Some(dc) = m5.v2_store.disk_ckpts.get(&hash) {
                    (token_count, dc.page_hashes.clone())
                } else if let Some((tc, hashes, _)) = read_v2_ckpt_gdp(bundle_path) {
                    (tc, hashes)
                } else {
                    return Err(EngineError::Kv(caldera_kv::KvError::MissingPrefixNode));
                };
                let hit = ParkedMistral5Hit::V2 {
                    tip_hash: hash,
                    token_count: tc,
                    page_hashes: page_hashes.clone(),
                };
                if try_restore_parked_mistral5_hit(m5, 0, &hit, None).is_none() {
                    return Err(EngineError::Kv(caldera_kv::KvError::MissingPrefixNode));
                }
                m5.seq_trackers[0] = Mistral5SeqTracker::default();
                let kv_bytes = page_hashes.len() * m5.model.sdsa_page_bundle_bytes();
                return Ok((kv_bytes, MISTRAL5_GDP_CHECKPOINT_BYTES));
            }
            let (kv_bytes, gdp_bytes) =
                m5.model
                    .restore_seq_prefix_bundle(0, bundle_path, hash, token_count)?;
            m5.seq_trackers[0] = Mistral5SeqTracker::default();
            return Ok((kv_bytes, gdp_bytes));
        }
        Ok((0, 0))
    }

    pub fn restore_parked_s_state(
        &self,
        bundle_path: &Path,
        hash: BlockHash,
    ) -> Result<usize, EngineError> {
        let _lease = self.gate.acquire(RequestPriority::Interactive);
        let mut guard = self.inner.lock().unwrap();
        let inner = &mut *guard;
        inner.ensure_gpu_loaded()?;
        inner.bind_ctx()?;
        if let Some(LoadedModel::Mistral5(m5)) = inner.loaded_mut() {
            let is_v2 = bundle_path.extension().and_then(|e| e.to_str()) == Some("gdp")
                || m5.v2_store.disk_ckpts.contains_key(&hash)
                || m5.v2_store.ram_ckpts.contains_key(&hash);
            if is_v2 {
                if let Some(writer) = &m5.park_writer {
                    writer.flush();
                }
                let (tc, page_hashes) = if let Some(rc) = m5.v2_store.ram_ckpts.get(&hash) {
                    (
                        rc.page_hashes.len() * MISTRAL5_SDSA_TOKENS_PER_PAGE,
                        rc.page_hashes.clone(),
                    )
                } else if let Some((tc, hashes, _)) = read_v2_ckpt_gdp(bundle_path) {
                    (tc, hashes)
                } else {
                    return Err(EngineError::Kv(caldera_kv::KvError::MissingPrefixNode));
                };
                let hit = ParkedMistral5Hit::V2 {
                    tip_hash: hash,
                    token_count: tc,
                    page_hashes,
                };
                if try_restore_parked_mistral5_hit(m5, 0, &hit, None).is_none() {
                    return Err(EngineError::Kv(caldera_kv::KvError::MissingPrefixNode));
                }
                m5.seq_trackers[0] = Mistral5SeqTracker::default();
                return Ok(MISTRAL5_GDP_CHECKPOINT_BYTES);
            }
        }
        let mut ring = DirectUringReader::new(32, 8 << 20)?;
        let reader = PrefixParkReader::open(bundle_path, &mut ring)?;
        let rec = reader
            .find_record(&hash.0)
            .copied()
            .ok_or(EngineError::Kv(caldera_kv::KvError::MissingPrefixNode))?;
        let token_count = rec.token_count as usize;
        drop(reader);
        drop(ring);
        if let Some(LoadedModel::Mistral5(m5)) = inner.loaded_mut() {
            let (_kv_bytes, gdp_bytes) =
                m5.model
                    .restore_seq_prefix_bundle(0, bundle_path, hash, token_count)?;
            m5.seq_trackers[0] = Mistral5SeqTracker::default();
            return Ok(gdp_bytes);
        }
        Ok(0)
    }

    pub fn lookup_parked_s_state(
        &self,
        prefix_tokens: &[u32],
    ) -> Option<(PathBuf, BlockHash, usize)> {
        let guard = self.inner.lock().unwrap();
        let Some(LoadedModel::Mistral5(m5)) = guard.loaded_ref() else {
            return None;
        };
        if prefix_tokens.len() < MISTRAL5_SDSA_TOKENS_PER_PAGE {
            return None;
        }
        let aligned_len =
            (prefix_tokens.len() / MISTRAL5_SDSA_TOKENS_PER_PAGE) * MISTRAL5_SDSA_TOKENS_PER_PAGE;
        let model_id = m5.model.config().model_id.as_str();
        let page_hashes = BlockHash::compute_page_chain(
            &prefix_tokens[..aligned_len],
            MISTRAL5_SDSA_TOKENS_PER_PAGE,
            &[],
            model_id,
            &guard.adapter_hash,
            &guard.abl4_hash,
        );
        if let Some(&tip_hash) = page_hashes.last() {
            let park_dir_ref = m5.park_dir.as_ref().map(|(d, _)| d.as_path());
            if m5.v2_store.has_ckpt_available(&tip_hash, park_dir_ref) {
                let path = m5
                    .v2_store
                    .disk_ckpts
                    .get(&tip_hash)
                    .map(|dc| dc.path.clone())
                    .or_else(|| park_dir_ref.map(|dir| v2_ckpt_path(dir, &tip_hash)))
                    .unwrap_or_default();
                return Some((path, tip_hash, aligned_len));
            }
        }
        let hash = BlockHash::compute(
            BlockHash::ROOT,
            &prefix_tokens[..aligned_len],
            model_id,
            &guard.adapter_hash,
            &guard.abl4_hash,
        );
        m5.parked_s_states.get(&hash).and_then(|e| {
            e.bundle_path
                .exists()
                .then(|| (e.bundle_path.clone(), e.hash, e.token_count))
        })
    }

    pub fn swap_abl4(&self, path: Option<&Path>, scale: f32) -> Result<Abl4State, EngineError> {
        self.touch_activity();
        let _lease = self.gate.acquire(RequestPriority::Interactive);
        let mut guard = self.inner.lock().unwrap();
        let inner = &mut *guard;
        inner.ensure_gpu_loaded()?;
        inner.bind_ctx()?;
        let gpu = inner.gpu.as_mut().unwrap();
        let rt_ptr = gpu.rt_ptr;
        let rt = unsafe { &*rt_ptr };

        match path {
            Some(p) => {
                let abl = load_abliteration_adapter(p, None)?.abl4;
                match &mut *gpu.loaded {
                    LoadedModel::DenseGqa(dg) => dg.model.load_abl4(rt, &abl, scale)?,
                    LoadedModel::Mistral5(m5) => m5.model.swap_abl4(Some(&abl), scale)?,
                    LoadedModel::MuseGlimmer(mg) => mg.model.swap_abl4(Some(&abl), scale)?,
                    LoadedModel::Qwen4(q4) => {
                        let _ = q4.model.swap_abl4(Some(&abl), scale)?;
                    }
                }
                inner.abl4_state = Abl4State {
                    path: Some(p.display().to_string()),
                    scale,
                };
                inner.abl4_hash = hash_adapter_key(p, scale);
            }
            None => {
                match &mut *gpu.loaded {
                    LoadedModel::DenseGqa(dg) => dg.model.clear_abl4(rt),
                    LoadedModel::Mistral5(m5) => m5.model.swap_abl4(None, scale)?,
                    LoadedModel::MuseGlimmer(mg) => mg.model.swap_abl4(None, scale)?,
                    LoadedModel::Qwen4(q4) => {
                        let _ = q4.model.swap_abl4(None, scale)?;
                    }
                }
                inner.abl4_state = Abl4State { path: None, scale };
                inner.abl4_hash = [0u8; 32];
            }
        }
        if let Some(LoadedModel::DenseGqa(dg)) = inner.loaded_mut() {
            dg.prefix_cache
                .evict_all(&mut dg.kv_allocator, &mut dg.kv_arena);
        }
        inner.startup_info.abl4 = inner.abl4_state.path.clone();
        log_info(
            "adapter",
            &format!(
                "abl4 swap path={} scale={:.3}",
                inner.abl4_state.path.as_deref().unwrap_or("none"),
                scale
            ),
        );
        Ok(inner.abl4_state.clone())
    }

    pub fn swap_lora(&self, path: Option<&Path>, scale: f32) -> Result<LoraState, EngineError> {
        self.touch_activity();
        let _lease = self.gate.acquire(RequestPriority::Interactive);
        let mut guard = self.inner.lock().unwrap();
        let inner = &mut *guard;
        inner.ensure_gpu_loaded()?;
        inner.bind_ctx()?;

        match path {
            Some(p) => {
                let lora = DenseLoraFile::open(p)?;
                match inner.loaded_mut() {
                    Some(LoadedModel::DenseGqa(_)) | Some(LoadedModel::MuseGlimmer(_)) => {
                        return Err(EngineError::Invalid(
                            "dense LoRA hot-swap requires Mistral5 model".to_string(),
                        ));
                    }
                    Some(LoadedModel::Mistral5(m5)) => m5.model.swap_lora(Some(&lora), scale)?,
                    Some(LoadedModel::Qwen4(_)) => {
                        return Err(EngineError::Invalid(
                            "dense LoRA hot-swap requires Mistral5 model".to_string(),
                        ));
                    }
                    None => {
                        return Err(EngineError::Invalid("gpu context is released".to_string()));
                    }
                }
                inner.lora_state = LoraState {
                    path: Some(p.display().to_string()),
                    scale,
                };
                inner.adapter_hash = hash_adapter_key(p, scale);
            }
            None => {
                if let Some(LoadedModel::Mistral5(m5)) = inner.loaded_mut() {
                    m5.model.swap_lora(None, scale)?;
                }
                inner.lora_state = LoraState { path: None, scale };
                inner.adapter_hash = [0u8; 32];
            }
        }
        inner.startup_info.lora = inner.lora_state.path.clone();
        log_info(
            "adapter",
            &format!(
                "lora swap path={} scale={:.3}",
                inner.lora_state.path.as_deref().unwrap_or("none"),
                scale
            ),
        );
        Ok(inner.lora_state.clone())
    }

    pub fn set_debug_taps(&self, settings: DebugTapSettings) -> DebugTapSettings {
        let mut inner = self.inner.lock().unwrap();
        inner.debug_taps = settings.clone();
        settings
    }

    pub fn get_debug_taps(&self) -> DebugTapSettings {
        self.inner.lock().unwrap().debug_taps.clone()
    }

    pub fn telemetry(&self) -> EngineTelemetry {
        let mut guard = self.inner.lock().unwrap();
        let inner = &mut *guard;
        if inner.gpu.is_none() {
            let free_mib = self
                .vram_watcher
                .as_ref()
                .map(|w| w.latest_snapshot().free_bytes / (1 << 20))
                .unwrap_or(0);
            return EngineTelemetry {
                active_model: self.model_config.model_id.clone(),
                device: self.device_name.clone(),
                cc: self.device_cc.clone(),
                vram_used_mib: 0,
                vram_free_mib: free_mib,
                vram_peak_mib: inner.vram_peak_mib,
                ram_pool_mib: 0,
                expert_hit_pct: 100.0,
                active_requests: self.gate.active_requests.load(Ordering::Acquire),
                loop_breaker_events: inner.loop_breaker_events,
            };
        }
        let _ = inner.bind_ctx();
        let _ = inner.poll_ram_budget();
        inner.update_vram_peak();
        let (free, total) = inner
            .rt()
            .ok()
            .and_then(|rt| rt.free_vram().ok())
            .unwrap_or((0, 0));
        let used_mib = total.saturating_sub(free) as u64 / (1 << 20);
        let free_mib = free as u64 / (1 << 20);
        let mem = read_mem_snapshot();
        let (active_model, ram_pool_mib, expert_hit_pct) = match inner.loaded_ref() {
            Some(LoadedModel::DenseGqa(dg)) => (
                dg.model.config().model_id.clone(),
                inner
                    .ram_budget
                    .initial_budget_bytes(&mem, dg.model.estimated_cold_weights_bytes())
                    / (1 << 20),
                100.0f32,
            ),
            Some(LoadedModel::Mistral5(m5)) => {
                let stats = m5.model.expert_cache_telemetry();
                let hit_pct = if stats.total_lookups > 0 {
                    stats.hit_rate_pct as f32
                } else {
                    100.0
                };
                (
                    m5.model.config().model_id.clone(),
                    (m5.model.host_vmm_mapped_bytes() as u64) / (1 << 20),
                    hit_pct,
                )
            }
            Some(LoadedModel::MuseGlimmer(mg)) => (
                mg.model.config().model_id.clone(),
                (mg.model.pinned_embed_bytes() as u64) / (1 << 20),
                100.0f32,
            ),
            Some(LoadedModel::Qwen4(q4)) => (
                q4.model.config().model_id.clone(),
                (q4.model.host_pinned_bytes() as u64) / (1 << 20),
                100.0f32,
            ),
            None => (self.model_config.model_id.clone(), 0, 100.0),
        };
        EngineTelemetry {
            active_model,
            device: self.device_name.clone(),
            cc: self.device_cc.clone(),
            vram_used_mib: used_mib,
            vram_free_mib: free_mib,
            vram_peak_mib: inner.vram_peak_mib,
            ram_pool_mib,
            expert_hit_pct,
            active_requests: self.gate.active_requests.load(Ordering::Acquire),
            loop_breaker_events: inner.loop_breaker_events,
        }
    }

    pub fn ui_snapshot(&self) -> EngineUiSnapshot {
        let telemetry = self.telemetry();
        let mem = read_mem_snapshot();
        let (slot_owners, in_decode) = {
            let st = self.batch_coord.state.lock().unwrap();
            (st.slot_owners, st.in_decode)
        };
        let guard = self.inner.lock().unwrap();
        let info = &guard.startup_info;
        let ctx_size = guard.policy.ctx_size;
        let kv_dtype = info.kv_dtype;
        let slots = match guard.loaded_ref() {
            Some(LoadedModel::Mistral5(m5)) => (0..2)
                .map(|id| EngineSlotSnapshot {
                    id,
                    busy: slot_owners[id].is_some(),
                    in_decode: in_decode[id],
                    tokens: m5.seq_trackers[id].tokens.len(),
                    ctx_size,
                })
                .collect(),
            Some(LoadedModel::MuseGlimmer(mg)) => (0..2)
                .map(|id| EngineSlotSnapshot {
                    id,
                    busy: slot_owners[id].is_some(),
                    in_decode: in_decode[id],
                    tokens: mg.seq_trackers[id].tokens.len(),
                    ctx_size,
                })
                .collect(),
            Some(LoadedModel::Qwen4(q4)) => (0..2)
                .map(|id| EngineSlotSnapshot {
                    id,
                    busy: slot_owners[id].is_some(),
                    in_decode: in_decode[id],
                    tokens: q4.seq_trackers[id].tokens.len(),
                    ctx_size,
                })
                .collect(),
            Some(LoadedModel::DenseGqa(_)) => vec![EngineSlotSnapshot {
                id: 0,
                busy: telemetry.active_requests > 0,
                in_decode: telemetry.active_requests > 0,
                tokens: 0,
                ctx_size,
            }],
            None => Vec::new(),
        };
        EngineUiSnapshot {
            telemetry,
            vram_total_mib: info.vram_total_mib,
            vram_weights_mib: info.vram_weights_mib,
            vram_experts_mib: info.vram_experts_mib,
            vram_kv_mib: info.vram_kv_mib,
            ram_total_mib: mem.mem_total_bytes / (1 << 20),
            ram_available_mib: mem.effective_available_bytes() / (1 << 20),
            cgroup_limit_mib: mem.cgroup_memory_max.map(|v| v / (1 << 20)),
            zfs_arc_mib: mem.zfs_arc_size_bytes.map(|v| v / (1 << 20)),
            ctx_size,
            kv_dtype,
            slots,
        }
    }

    pub fn run_aux_coordinated<T, F>(&self, f: F) -> Result<T, EngineError>
    where
        F: FnOnce(
            Option<(
                &mut TwoSidedSuperblockArena,
                &mut ExpertCacheBank,
                usize,
                &[u32],
            )>,
        ) -> Result<T, ModelError>,
    {
        self.sleep_gate.wait_while_sleeping();
        let _lease = self.gate.acquire(RequestPriority::Interactive);
        let mut guard = self.inner.lock().unwrap();
        let inner = &mut *guard;
        if let Some(ref mut gpu) = inner.gpu {
            let _ = gpu.bind_ctx();
            gpu.sync_all_streams();
            if let LoadedModel::Mistral5(m5) = &mut *gpu.loaded {
                let res =
                    m5.model
                        .run_with_borrowed_arena(|arena, cache, max_shrink, weights| {
                            f(Some((arena, cache, max_shrink, weights)))
                        })?;
                return Ok(res);
            }
        }
        Ok(f(None)?)
    }

    pub fn capture_prefill_trace(
        &self,
        prompt_tokens: &[u32],
    ) -> Result<CapturedTrace, EngineError> {
        let res = self.run_generation(
            prompt_tokens,
            0,
            SamplingParams::greedy(),
            RequestPriority::Interactive,
            true,
            |_| Ok(()),
            |_| Ok(false),
        )?;
        res.trace
            .ok_or_else(|| EngineError::Invalid("failed to capture prefill trace".to_string()))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_generation_unmasked<F>(
        &self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        sampling: SamplingParams,
        priority: RequestPriority,
        capture_trace: bool,
        on_token: F,
    ) -> Result<RunResult, EngineError>
    where
        F: FnMut(StepTokenInfo) -> Result<bool, EngineError>,
    {
        self.run_generation_lazy_mask(
            prompt_tokens,
            max_new_tokens,
            sampling,
            priority,
            capture_trace,
            &[],
            true,
            || false,
            |_| Ok(()),
            on_token,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_generation<M, F>(
        &self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        sampling: SamplingParams,
        priority: RequestPriority,
        capture_trace: bool,
        mask_logits: M,
        on_token: F,
    ) -> Result<RunResult, EngineError>
    where
        M: FnMut(&mut [f32]) -> Result<(), EngineError>,
        F: FnMut(StepTokenInfo) -> Result<bool, EngineError>,
    {
        self.run_generation_lazy_mask(
            prompt_tokens,
            max_new_tokens,
            sampling,
            priority,
            capture_trace,
            &[],
            false,
            || true,
            mask_logits,
            on_token,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_generation_lazy_mask<A, M, F>(
        &self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        sampling: SamplingParams,
        priority: RequestPriority,
        capture_trace: bool,
        persistent_banned_tokens: &[u32],
        allow_paired_spec: bool,
        is_mask_active: A,
        mask_logits: M,
        on_token: F,
    ) -> Result<RunResult, EngineError>
    where
        A: FnMut() -> bool,
        M: FnMut(&mut [f32]) -> Result<(), EngineError>,
        F: FnMut(StepTokenInfo) -> Result<bool, EngineError>,
    {
        let pending_images: Vec<ImageAttachment> = take_pending_images_for_tokens(prompt_tokens)
            .map(|entries| entries.into_iter().map(|e| e.image).collect())
            .unwrap_or_default();
        self.run_generation_lazy_mask_with_images(
            prompt_tokens,
            &pending_images,
            max_new_tokens,
            sampling,
            priority,
            capture_trace,
            persistent_banned_tokens,
            allow_paired_spec,
            is_mask_active,
            mask_logits,
            on_token,
        )
    }

    pub fn has_vision(&self) -> bool {
        let guard = self.inner.lock().unwrap();
        match guard.loaded_ref() {
            Some(LoadedModel::Mistral5(m5)) => m5.model.has_vision(),
            Some(LoadedModel::MuseGlimmer(mg)) => mg.model.has_vision(),
            Some(LoadedModel::Qwen4(q4)) => q4.model.has_vision(),
            _ => false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_generation_lazy_mask_with_images<A, M, F>(
        &self,
        prompt_tokens: &[u32],
        images: &[ImageAttachment],
        max_new_tokens: usize,
        sampling: SamplingParams,
        priority: RequestPriority,
        capture_trace: bool,
        persistent_banned_tokens: &[u32],
        allow_paired_spec: bool,
        is_mask_active: A,
        mask_logits: M,
        mut on_token: F,
    ) -> Result<RunResult, EngineError>
    where
        A: FnMut() -> bool,
        M: FnMut(&mut [f32]) -> Result<(), EngineError>,
        F: FnMut(StepTokenInfo) -> Result<bool, EngineError>,
    {
        self.run_generation_controlled(
            prompt_tokens,
            images,
            max_new_tokens,
            sampling,
            priority,
            capture_trace,
            persistent_banned_tokens,
            allow_paired_spec,
            None,
            None,
            is_mask_active,
            mask_logits,
            |info| {
                if on_token(info)? {
                    Ok(TokenStepDecision::Continue)
                } else {
                    Ok(TokenStepDecision::Stop)
                }
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_generation_controlled<A, M, F>(
        &self,
        prompt_tokens: &[u32],
        images: &[ImageAttachment],
        max_new_tokens: usize,
        sampling: SamplingParams,
        priority: RequestPriority,
        capture_trace: bool,
        persistent_banned_tokens: &[u32],
        allow_paired_spec: bool,
        cancel: Option<Arc<AtomicBool>>,
        on_prefill_progress: Option<&mut dyn FnMut(u32, u32, f64)>,
        mut is_mask_active: A,
        mut mask_logits: M,
        on_token: F,
    ) -> Result<RunResult, EngineError>
    where
        A: FnMut() -> bool,
        M: FnMut(&mut [f32]) -> Result<(), EngineError>,
        F: FnMut(StepTokenInfo) -> Result<TokenStepDecision, EngineError>,
    {
        if prompt_tokens.is_empty() {
            return Err(EngineError::Invalid(
                "prompt_tokens must not be empty".to_string(),
            ));
        }
        if is_cancelled(cancel.as_ref()) {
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
        self.sleep_gate.wait_while_sleeping();
        self.touch_activity();
        self.gate.active_requests.fetch_add(1, Ordering::AcqRel);
        let _active_guard = ActiveRequestGuard(&self.gate.active_requests);
        {
            let _lease = self.gate.acquire(priority);
            let mut guard = self.inner.lock().unwrap();
            guard.ensure_gpu_loaded()?;
        }
        let _keep_monitor = (&self.ram_monitor, &self.vram_watcher, &self.sleep_monitor);

        let res = if self.is_qwen4 {
            self.run_generation_qwen4(
                prompt_tokens,
                images,
                max_new_tokens,
                sampling,
                priority,
                capture_trace,
                persistent_banned_tokens,
                cancel.as_ref(),
                on_prefill_progress,
                is_mask_active,
                mask_logits,
                on_token,
            )
        } else if self.is_muse_glimmer {
            self.run_generation_muse_glimmer(
                prompt_tokens,
                images,
                max_new_tokens,
                sampling,
                priority,
                capture_trace,
                persistent_banned_tokens,
                allow_paired_spec,
                cancel.as_ref(),
                on_prefill_progress,
                is_mask_active,
                mask_logits,
                on_token,
            )
        } else if self.is_mistral5 {
            self.run_generation_mistral5(
                prompt_tokens,
                images,
                max_new_tokens,
                sampling,
                priority,
                capture_trace,
                persistent_banned_tokens,
                allow_paired_spec,
                cancel.as_ref(),
                on_prefill_progress,
                is_mask_active,
                mask_logits,
                on_token,
            )
        } else {
            if !images.is_empty() {
                return Err(EngineError::Invalid(
                    "active dense model does not support image inputs".to_string(),
                ));
            }
            self.run_generation_dense_gqa(
                prompt_tokens,
                max_new_tokens,
                sampling,
                priority,
                capture_trace,
                cancel.as_ref(),
                on_prefill_progress,
                |logits| {
                    for &tok in persistent_banned_tokens {
                        let idx = tok as usize;
                        if idx < logits.len() {
                            logits[idx] = f32::NEG_INFINITY;
                        }
                    }
                    if is_mask_active() {
                        mask_logits(logits)?;
                    }
                    Ok(())
                },
                on_token,
            )
        };
        self.touch_activity();
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn run_generation_dense_gqa<M, F>(
        &self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        sampling: SamplingParams,
        priority: RequestPriority,
        capture_trace: bool,
        cancel: Option<&Arc<AtomicBool>>,
        on_prefill_progress: Option<&mut dyn FnMut(u32, u32, f64)>,
        mut mask_logits: M,
        mut on_token: F,
    ) -> Result<RunResult, EngineError>
    where
        M: FnMut(&mut [f32]) -> Result<(), EngineError>,
        F: FnMut(StepTokenInfo) -> Result<TokenStepDecision, EngineError>,
    {
        let total_max_len = prompt_tokens.len() + max_new_tokens;
        let nl = self.model_config.num_layers;
        let mut owned_suffix_pages: Vec<Vec<KvPageHandle>> = vec![Vec::new(); nl];
        let mut layer_tables: Vec<Vec<u32>> = vec![Vec::new(); nl];
        let mut forked_tip = BlockHash::ROOT;
        let mut matched_prefix_pages = 0usize;
        let mut cached_tokens = 0usize;
        let prefill_abl4_hash: [u8; 32];
        let prefill_adapter_hash: [u8; 32];
        let mut seq_len = prompt_tokens.len();
        let mut generated = Vec::with_capacity(max_new_tokens);
        let mut context_tokens = prompt_tokens.to_vec();
        let mut loop_breaker =
            ConservativeLoopBreaker::new(self.inner.lock().unwrap().policy.loop_breaker);
        let mut active_sampling = sampling;
        let mut hit_max_tokens = false;
        let mut captured_trace: Option<CapturedTrace> = None;

        let t_prefill_start = Instant::now();
        let mut last_logits: Vec<f32>;
        {
            self.sleep_gate.wait_while_sleeping();
            let _lease = self.gate.acquire(priority);
            let mut guard = self.inner.lock().unwrap();
            let inner = &mut *guard;
            inner.bind_ctx()?;
            prefill_abl4_hash = inner.abl4_hash;
            prefill_adapter_hash = inner.adapter_hash;

            let tap_enabled = inner.debug_taps.enabled;
            let mut tap = inner.build_tap(capture_trace);
            let gpu = inner.gpu.as_mut().unwrap();
            let rt_ptr = gpu.rt_ptr;
            let rt = unsafe { &*rt_ptr };

            let LoadedModel::DenseGqa(dg) = &mut *gpu.loaded else {
                return Err(EngineError::Invalid("unexpected model variant".to_string()));
            };
            let _ = dg.vram_vmm.regrow_slabs(usize::MAX)?;
            if dg.vram_vmm.mapped_bytes() != dg.vram_vmm.reserved_bytes() {
                return Err(EngineError::Invalid(format!(
                    "DenseGqa VMM incomplete after regrow: mapped={} reserved={}",
                    dg.vram_vmm.mapped_bytes(),
                    dg.vram_vmm.reserved_bytes()
                )));
            }
            self.vram_shrunk_bytes.store(0, Ordering::Release);

            let page_tokens = dg.kv_page_tokens;
            let needed_pages = total_max_len.div_ceil(page_tokens);

            let cached_layer_handles = if !capture_trace {
                let model_id = dg.model.config().model_id.clone();
                let (tip, matched, handles) = dg.prefix_cache.match_and_pin(
                    prompt_tokens,
                    page_tokens,
                    nl,
                    &model_id,
                    &prefill_adapter_hash,
                    &prefill_abl4_hash,
                );
                forked_tip = tip;
                matched_prefix_pages = matched;
                cached_tokens = matched * page_tokens;
                handles
            } else {
                vec![Vec::new(); nl]
            };

            let suffix_pages = needed_pages.saturating_sub(matched_prefix_pages);
            let alloc_pages = match alloc_dense_layer_pages(dg, suffix_pages) {
                Ok(p) => p,
                Err(_) => {
                    let mut retry_res = Err(EngineError::Invalid("kv alloc retry".to_string()));
                    while dg
                        .prefix_cache
                        .evict_lru_leaf(&mut dg.kv_allocator, &mut dg.kv_arena)
                    {
                        match alloc_dense_layer_pages(dg, suffix_pages) {
                            Ok(p) => {
                                retry_res = Ok(p);
                                break;
                            }
                            Err(e) => {
                                retry_res = Err(e);
                            }
                        }
                    }
                    match retry_res {
                        Ok(p) => p,
                        Err(_) => {
                            dg.prefix_cache
                                .evict_all(&mut dg.kv_allocator, &mut dg.kv_arena);
                            match alloc_dense_layer_pages(dg, suffix_pages) {
                                Ok(p) => p,
                                Err(e) => {
                                    dg.prefix_cache.release_pin(
                                        forked_tip,
                                        &mut dg.kv_allocator,
                                        &mut dg.kv_arena,
                                    );
                                    return Err(e);
                                }
                            }
                        }
                    }
                }
            };
            for l in 0..nl {
                let mut all_handles =
                    Vec::with_capacity(matched_prefix_pages + alloc_pages[l].len());
                all_handles.extend_from_slice(&cached_layer_handles[l]);
                all_handles.extend_from_slice(&alloc_pages[l]);
                match dg.kv_allocator.block_table_from_handles(&all_handles) {
                    Ok(bt) => layer_tables[l] = bt,
                    Err(e) => {
                        free_dense_layer_pages(dg, &alloc_pages);
                        dg.prefix_cache.release_pin(
                            forked_tip,
                            &mut dg.kv_allocator,
                            &mut dg.kv_arena,
                        );
                        return Err(EngineError::Kv(e));
                    }
                }
            }
            owned_suffix_pages = alloc_pages;

            let past_len = matched_prefix_pages * page_tokens;
            let prefill_slice = &prompt_tokens[past_len..];
            let fwd_res = dg.model.forward_tokens(
                rt,
                &gpu.kernels,
                &gpu.gemm,
                &dg.scratch,
                prefill_slice,
                past_len,
                dg.k_cache_base,
                dg.v_cache_base,
                &layer_tables,
                page_tokens,
                dg.kv_dtype,
                &mut tap,
            );
            match fwd_res {
                Ok(fwd) => {
                    if capture_trace || tap_enabled {
                        captured_trace = Some(CapturedTrace {
                            model_id: dg.model.config().model_id.clone(),
                            prompt_tokens: prompt_tokens.to_vec(),
                            hidden_size: dg.model.config().hidden_size as u32,
                            vocab_size: dg.model.config().vocab_size as u32,
                            layers: fwd.layers,
                            final_logits: fwd.logits.clone(),
                        });
                    }
                    last_logits = fwd.logits;
                }
                Err(e) => {
                    free_dense_layer_pages(dg, &owned_suffix_pages);
                    dg.prefix_cache
                        .release_pin(forked_tip, &mut dg.kv_allocator, &mut dg.kv_arena);
                    return Err(EngineError::Model(e));
                }
            }
            for &tok in prompt_tokens {
                inner.ngram_index.push(tok);
            }
            inner.update_vram_peak();
        }
        let ttft_ns = t_prefill_start.elapsed().as_nanos() as u64;
        if let Some(cb) = on_prefill_progress {
            let new_toks = prompt_tokens.len().saturating_sub(cached_tokens) as u32;
            let secs = (ttft_ns as f64 / 1e9).max(1e-6);
            cb(new_toks, new_toks, (new_toks as f64) / secs);
        }

        let t_decode_start = Instant::now();
        let decode_res: Result<(), EngineError> = (|| {
            for step in 0..max_new_tokens {
                if is_cancelled(cancel) {
                    break;
                }
                if self.gate.should_yield(priority) {
                    let _yield_lease = self.gate.acquire(priority);
                }

                mask_logits(&mut last_logits)?;
                let (next_tok, p_max) = sample_logits_checked(
                    &mut last_logits,
                    &context_tokens,
                    &active_sampling,
                    step as u64,
                )?;
                active_sampling.banned_tokens.clear();

                let loop_action = loop_breaker.observe_generated(next_tok, p_max, false);
                if loop_action != LoopAction::None {
                    let mut inner = self.inner.lock().unwrap();
                    inner.loop_breaker_events += 1;
                    if let LoopAction::NudgeBanToken(ban) = loop_action {
                        active_sampling.banned_tokens.push(ban);
                    }
                }

                generated.push(next_tok);
                context_tokens.push(next_tok);
                let decision = on_token(StepTokenInfo {
                    step,
                    token_id: next_tok,
                    p_max,
                    loop_action,
                })?;

                match decision {
                    TokenStepDecision::Stop => break,
                    TokenStepDecision::RollbackAndInject {
                        rollback_tokens,
                        inject_tokens,
                    } => {
                        let rb = rollback_tokens.min(generated.len());
                        generated.truncate(generated.len() - rb);
                        context_tokens.truncate(context_tokens.len() - rb);
                        seq_len = prompt_tokens.len() + generated.len();
                        if inject_tokens.is_empty() {
                            break;
                        }
                        self.sleep_gate.wait_while_sleeping();
                        let _lease = self.gate.acquire(priority);
                        let mut guard = self.inner.lock().unwrap();
                        let inner = &mut *guard;
                        inner.bind_ctx()?;
                        let mut tap = inner.build_tap(false);
                        let fwd = {
                            let gpu = inner.gpu.as_mut().unwrap();
                            let rt_ptr = gpu.rt_ptr;
                            let rt = unsafe { &*rt_ptr };
                            let LoadedModel::DenseGqa(dg) = &mut *gpu.loaded else {
                                return Err(EngineError::Invalid(
                                    "unexpected model variant".to_string(),
                                ));
                            };
                            let page_tokens = dg.kv_page_tokens;
                            dg.model.forward_tokens(
                                rt,
                                &gpu.kernels,
                                &gpu.gemm,
                                &dg.scratch,
                                &inject_tokens,
                                seq_len,
                                dg.k_cache_base,
                                dg.v_cache_base,
                                &layer_tables,
                                page_tokens,
                                dg.kv_dtype,
                                &mut tap,
                            )?
                        };
                        seq_len += inject_tokens.len();
                        generated.extend_from_slice(&inject_tokens);
                        context_tokens.extend_from_slice(&inject_tokens);
                        last_logits = fwd.logits;
                        continue;
                    }
                    TokenStepDecision::Continue => {}
                }
                if generated.len() >= max_new_tokens {
                    hit_max_tokens = true;
                    break;
                }

                let step_t0 = Instant::now();
                self.sleep_gate.wait_while_sleeping();
                let _lease = self.gate.acquire(priority);
                let mut guard = self.inner.lock().unwrap();
                let inner = &mut *guard;
                inner.bind_ctx()?;
                inner.apply_pending_vram_pressure(
                    [true, true],
                    &self.pending_vram,
                    &self.vram_shrunk_bytes,
                );
                let mut tap = inner.build_tap(false);
                let fwd = {
                    let gpu = inner.gpu.as_mut().unwrap();
                    let rt_ptr = gpu.rt_ptr;
                    let rt = unsafe { &*rt_ptr };
                    let LoadedModel::DenseGqa(dg) = &mut *gpu.loaded else {
                        return Err(EngineError::Invalid("unexpected model variant".to_string()));
                    };
                    let page_tokens = dg.kv_page_tokens;
                    dg.model.forward_tokens(
                        rt,
                        &gpu.kernels,
                        &gpu.gemm,
                        &dg.scratch,
                        &[next_tok],
                        seq_len,
                        dg.k_cache_base,
                        dg.v_cache_base,
                        &layer_tables,
                        page_tokens,
                        dg.kv_dtype,
                        &mut tap,
                    )?
                };
                seq_len += 1;
                inner.ngram_index.push(next_tok);
                let step_ms = step_t0.elapsed().as_secs_f64() * 1000.0;
                inner.utility_gate.record(1.0, step_ms, step_ms);
                inner.update_vram_peak();
                last_logits = fwd.logits;
            }
            Ok(())
        })();

        let decode_ns = t_decode_start.elapsed().as_nanos() as u64;

        {
            let _lease = self.gate.acquire(RequestPriority::Interactive);
            let mut guard = self.inner.lock().unwrap();
            let inner = &mut *guard;
            let hashes_unchanged =
                inner.abl4_hash == prefill_abl4_hash && inner.adapter_hash == prefill_adapter_hash;
            if let Some(LoadedModel::DenseGqa(dg)) = inner.loaded_mut() {
                let page_tokens = dg.kv_page_tokens;
                let total_full_pages = prompt_tokens.len() / page_tokens;
                let new_full_pages = total_full_pages.saturating_sub(matched_prefix_pages);
                let retain_limit = (dg.kv_allocator.capacity_pages() / 2) / nl.max(1);
                let parent_still_cached =
                    forked_tip == BlockHash::ROOT || dg.prefix_cache.is_eligible(forked_tip);
                let can_retain = decode_res.is_ok()
                    && new_full_pages > 0
                    && !capture_trace
                    && hashes_unchanged
                    && parent_still_cached
                    && dg.prefix_cache.dag_len() + new_full_pages <= retain_limit;
                if can_retain {
                    let model_id = dg.model.config().model_id.clone();
                    dg.prefix_cache.retain_suffix(
                        forked_tip,
                        matched_prefix_pages,
                        new_full_pages,
                        prompt_tokens,
                        page_tokens,
                        &model_id,
                        &prefill_adapter_hash,
                        &prefill_abl4_hash,
                        &owned_suffix_pages,
                        &mut dg.kv_allocator,
                    );
                } else {
                    free_dense_layer_pages(dg, &owned_suffix_pages);
                }
                dg.prefix_cache
                    .release_pin(forked_tip, &mut dg.kv_allocator, &mut dg.kv_arena);
            }
            inner.apply_pending_vram_pressure(
                [false, false],
                &self.pending_vram,
                &self.vram_shrunk_bytes,
            );
            let _ = inner.enforce_vram_quota([false, false]);
        }

        decode_res?;
        Ok(RunResult {
            prompt_tokens: prompt_tokens.len(),
            cached_tokens,
            generated_tokens: generated,
            trace: captured_trace,
            ttft_ns,
            decode_ns,
            hit_max_tokens,
            expert_hit_pct: 100.0,
            mtp_accepted: 0,
            mtp_drafts: 0,
            batch_size: 1,
        })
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
        paired_spec_k: usize,
        persistent_banned: &[u32],
    ) -> Result<(DecodeStepOut, f64), EngineError> {
        if !allow_bg_batch_2 || tap_enabled {
            let _lease = self.gate.acquire(priority);
            return self.exec_single_decode_m5(
                seq_slot,
                token,
                want_greedy,
                paired_spec_k,
                persistent_banned,
            );
        }

        if priority == RequestPriority::Background {
            self.gate.wait_until_no_interactive();
        }

        enum PairPlan {
            PairWith {
                slot: usize,
                token: u32,
                want_greedy: bool,
                paired_spec_k: usize,
                persistent_banned: Vec<u32>,
            },
            WaitAsPending,
            RunSolo,
        }

        let plan = {
            let mut st = self.batch_coord.state.lock().unwrap();
            if st.pending.as_ref().is_some_and(|p| p.seq_slot != seq_slot) {
                let p = st.pending.take().unwrap();
                st.in_flight[p.seq_slot] = true;
                st.completed[p.seq_slot] = None;
                self.batch_coord.cv.notify_all();
                PairPlan::PairWith {
                    slot: p.seq_slot,
                    token: p.token,
                    want_greedy: p.want_greedy,
                    paired_spec_k: p.paired_spec_k,
                    persistent_banned: p.persistent_banned,
                }
            } else if st.pending.is_none()
                && (priority == RequestPriority::Background || st.in_decode[1 - seq_slot])
            {
                st.in_flight[seq_slot] = false;
                st.completed[seq_slot] = None;
                st.pending = Some(PendingBatchDecode {
                    seq_slot,
                    token,
                    want_greedy,
                    paired_spec_k,
                    persistent_banned: persistent_banned.to_vec(),
                });
                self.batch_coord.cv.notify_all();
                PairPlan::WaitAsPending
            } else {
                PairPlan::RunSolo
            }
        };

        match plan {
            PairPlan::PairWith {
                slot: p_slot,
                token: p_tok,
                want_greedy: p_greedy,
                paired_spec_k: p_spec_k,
                persistent_banned: p_banned,
            } => {
                let _lease = self.gate.acquire(priority);
                self.exec_paired_decode_m5(
                    seq_slot,
                    token,
                    want_greedy,
                    paired_spec_k,
                    persistent_banned,
                    p_slot,
                    p_tok,
                    p_greedy,
                    p_spec_k,
                    &p_banned,
                )
            }
            PairPlan::WaitAsPending => {
                let window = if priority == RequestPriority::Interactive {
                    if self.is_qwen4 {
                        Duration::from_millis(25)
                    } else {
                        INTERACTIVE_PAIR_WINDOW
                    }
                } else {
                    BG_BATCH_WINDOW
                };
                let deadline = Instant::now() + window;
                let mut paired_result: Option<Result<DecodeStepOut, String>> = None;
                {
                    let mut st = self.batch_coord.state.lock().unwrap();
                    loop {
                        if let Some(res) = st.completed[seq_slot].take() {
                            paired_result = Some(res);
                            self.batch_coord.cv.notify_all();
                            break;
                        }
                        if st.in_flight[seq_slot] {
                            st = self.batch_coord.cv.wait(st).unwrap();
                            continue;
                        }
                        let still_pending =
                            st.pending.as_ref().is_some_and(|p| p.seq_slot == seq_slot);
                        if !still_pending {
                            break;
                        }
                        if priority == RequestPriority::Background
                            && (st.interactive_waiting > 0
                                || self.gate.should_yield(RequestPriority::Background))
                        {
                            st.pending = None;
                            self.batch_coord.cv.notify_all();
                            break;
                        }
                        if priority == RequestPriority::Interactive && !st.in_decode[1 - seq_slot] {
                            st.pending = None;
                            self.batch_coord.cv.notify_all();
                            break;
                        }
                        let now = Instant::now();
                        if now >= deadline {
                            st.pending = None;
                            self.batch_coord.cv.notify_all();
                            break;
                        }
                        let wait_dur = deadline - now;
                        let (next_st, _) = self.batch_coord.cv.wait_timeout(st, wait_dur).unwrap();
                        st = next_st;
                    }
                }
                if let Some(res) = paired_result {
                    let out = res.map_err(EngineError::Invalid)?;
                    let ms = {
                        let guard = self.inner.lock().unwrap();
                        if let Some(LoadedModel::Mistral5(m5)) = guard.loaded_ref() {
                            m5.ema_decode1_ms.max(0.1)
                        } else {
                            1.0
                        }
                    };
                    return Ok((out, ms));
                }
                let _lease = self.gate.acquire(priority);
                self.exec_single_decode_m5(
                    seq_slot,
                    token,
                    want_greedy,
                    paired_spec_k,
                    persistent_banned,
                )
            }
            PairPlan::RunSolo => {
                let _lease = self.gate.acquire(priority);
                self.exec_single_decode_m5(
                    seq_slot,
                    token,
                    want_greedy,
                    paired_spec_k,
                    persistent_banned,
                )
            }
        }
    }

    fn exec_single_decode_m5(
        &self,
        seq_slot: usize,
        token: u32,
        want_greedy: bool,
        spec_k: usize,
        persistent_banned: &[u32],
    ) -> Result<(DecodeStepOut, f64), EngineError> {
        if self.is_qwen4 {
            return self.exec_single_decode_q4(
                seq_slot,
                token,
                want_greedy,
                spec_k,
                persistent_banned,
            );
        }
        let t0 = Instant::now();
        let mut guard = self.inner.lock().unwrap();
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
            let step_out = if use_greedy {
                let mut g = m5.model.decode_batch_greedy(&[(seq_slot, token)])?;
                let (tok, p_max) = g.remove(0);
                if persistent_banned.contains(&tok) {
                    DecodeStepOut::Full(m5.model.read_logits_row(0)?)
                } else {
                    DecodeStepOut::Greedy(tok, p_max)
                }
            } else {
                let mut outs = m5.model.decode_batch(&[(seq_slot, token)], &mut tap)?;
                DecodeStepOut::Full(outs.remove(0).logits)
            };
            m5.seq_trackers[seq_slot].tokens.push(token);
            m5.seq_trackers[seq_slot].abl4_hash = abl4_h;
            m5.seq_trackers[seq_slot].adapter_hash = adapter_h;
            if let Some(target_len) = prev_mtp {
                m5.model.commit_mtp_k0_gpu(seq_slot, target_len, token)?;
            }
            step_out
        };
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if let Some(LoadedModel::Mistral5(m5)) = inner.loaded_mut() {
            if m5.ema_decode1_ms <= 0.0 {
                m5.ema_decode1_ms = elapsed_ms;
            } else {
                m5.ema_decode1_ms = 0.85 * m5.ema_decode1_ms + 0.15 * elapsed_ms;
            }
        }
        inner.ngram_index.push(token);
        if inner.last_ram_poll.elapsed() >= RAM_POLL_INTERVAL {
            if let Err(e) = inner.poll_ram_budget() {
                inner.ram_watch_errors.fetch_add(1, Ordering::AcqRel);
                log_warn("ram", &format!("ram budget poll error: {e}"));
            }
            inner.update_vram_peak();
        }
        Ok((out, elapsed_ms))
    }

    #[allow(clippy::too_many_arguments)]
    fn maybe_preempt_bg_slot<'a>(
        &'a self,
        priority: RequestPriority,
        capture_trace: bool,
        allow_bg_batch_2: bool,
        slot_lease: &mut Option<SeqSlotLease<'a>>,
        synced_tokens: &[u32],
        image_slices: &[&[u8]],
        req_image_hashes: &[(usize, usize, [u8; 32])],
    ) -> Result<(), EngineError> {
        if priority != RequestPriority::Background || capture_trace {
            return Ok(());
        }
        if !self.gate.should_yield(priority) && !self.batch_coord.interactive_waiting() {
            return Ok(());
        }
        let old_slot = slot_lease
            .as_ref()
            .ok_or_else(|| EngineError::Invalid("missing seq slot lease".to_string()))?
            .slot;
        {
            let _lease = self.gate.acquire(RequestPriority::Interactive);
            let mut guard = self.inner.lock().unwrap();
            let inner = &mut *guard;
            inner.bind_ctx()?;
            if let Some(LoadedModel::Mistral5(m5)) = inner.loaded_mut()
                && m5.model.seq_len(old_slot) > 0
            {
                let _ = park_seq_s_state(m5, old_slot, true);
                m5.model.reset_seq(old_slot)?;
                m5.seq_trackers[old_slot] = Mistral5SeqTracker::default();
            }
        }
        *slot_lease = None;
        self.gate.wait_until_no_interactive();
        self.batch_coord.wait_while_interactive();

        let new_lease = self.batch_coord.acquire_slot(priority, allow_bg_batch_2);
        let new_slot = new_lease.slot;
        *slot_lease = Some(new_lease);

        let need_resync = {
            let guard = self.inner.lock().unwrap();
            if let Some(LoadedModel::Mistral5(m5)) = guard.loaded_ref() {
                m5.seq_trackers[new_slot].abl4_hash != guard.abl4_hash
                    || m5.seq_trackers[new_slot].adapter_hash != guard.adapter_hash
                    || m5.seq_trackers[new_slot].tokens != synced_tokens
                    || !image_hashes_match_prefix(
                        &m5.seq_trackers[new_slot].image_hashes,
                        req_image_hashes,
                        synced_tokens.len(),
                    )
            } else {
                false
            }
        };
        if need_resync && !synced_tokens.is_empty() {
            let mut pos = {
                let _lease = self.gate.acquire(priority);
                let mut guard = self.inner.lock().unwrap();
                let inner = &mut *guard;
                inner.bind_ctx()?;
                let abl4_h = inner.abl4_hash;
                let adapter_h = inner.adapter_hash;
                let mut restored = 0usize;
                if let Some(LoadedModel::Mistral5(m5)) = inner.loaded_mut() {
                    if let Some(hit) = find_best_parked_mistral5(
                        m5,
                        synced_tokens,
                        req_image_hashes,
                        &adapter_h,
                        &abl4_h,
                        0,
                    ) && let Some(token_count) =
                        try_restore_parked_mistral5_hit(m5, new_slot, &hit, None)
                    {
                        m5.seq_trackers[new_slot].tokens = synced_tokens[..token_count].to_vec();
                        m5.seq_trackers[new_slot].abl4_hash = abl4_h;
                        m5.seq_trackers[new_slot].adapter_hash = adapter_h;
                        m5.seq_trackers[new_slot].image_hashes = req_image_hashes
                            .iter()
                            .copied()
                            .filter(|&(s, _, _)| s < token_count)
                            .collect();
                        restored = token_count;
                    }
                    if restored == 0 {
                        m5.model.reset_seq(new_slot)?;
                        m5.seq_trackers[new_slot] = Mistral5SeqTracker {
                            tokens: Vec::new(),
                            abl4_hash: abl4_h,
                            adapter_hash: adapter_h,
                            image_hashes: Vec::new(),
                        };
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
                let _lease = self.gate.acquire(priority);
                let mut guard = self.inner.lock().unwrap();
                let inner = &mut *guard;
                inner.bind_ctx()?;
                let abl4_h = inner.abl4_hash;
                let adapter_h = inner.adapter_hash;
                let mut tap = EagerDebugTap::disabled();
                if let Some(LoadedModel::Mistral5(m5)) = inner.loaded_mut() {
                    if synced_imgs.is_empty() {
                        let _ = m5.model.prefill_seq(new_slot, slice, &mut tap)?;
                    } else {
                        let _ = m5.model.prefill_seq_multimodal_window(
                            new_slot,
                            synced_tokens,
                            pos,
                            end,
                            &synced_imgs,
                            true,
                            false,
                            &mut tap,
                        )?;
                    }
                    m5.seq_trackers[new_slot].tokens.extend_from_slice(slice);
                    m5.seq_trackers[new_slot].abl4_hash = abl4_h;
                    m5.seq_trackers[new_slot].adapter_hash = adapter_h;
                    m5.seq_trackers[new_slot].image_hashes = req_image_hashes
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
    ) -> Result<(DecodeStepOut, f64), EngineError> {
        let t0 = Instant::now();
        if self.is_qwen4 {
            let res = self.exec_paired_decode_q4(
                slot_a, tok_a, greedy_a, spec_k_a, banned_a, slot_b, tok_b, greedy_b, spec_k_b,
                banned_b,
            );
            return self.finish_paired_decode(slot_b, res, t0);
        }
        let res = {
            let mut guard = self.inner.lock().unwrap();
            let inner = &mut *guard;
            let bind_res = inner.bind_ctx();
            match bind_res {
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
                        let can_paired_mtp = use_greedy && paired_k > 0 && has_mtp;
                        if can_paired_mtp {
                            let _verify_guard = self.batch_coord.acquire_verify(slot_a);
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
                            let next_a = {
                                let (gt, gp) = g_all[0][acc_a];
                                if banned_a.contains(&gt) {
                                    DecodeStepOut::Full(m5.model.read_logits_row(acc_a)?)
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

                            m5.seq_trackers[slot_a]
                                .tokens
                                .extend_from_slice(&ver_a[..1 + acc_a]);
                            m5.seq_trackers[slot_a].abl4_hash = abl4_h;
                            m5.seq_trackers[slot_a].adapter_hash = adapter_h;
                            m5.seq_trackers[slot_b]
                                .tokens
                                .extend_from_slice(&ver_b[..1 + acc_b]);
                            m5.seq_trackers[slot_b].abl4_hash = abl4_h;
                            m5.seq_trackers[slot_b].adapter_hash = adapter_h;

                            m5.b2_batches_executed += 1;
                            let trials = ((acc_a + 1).min(paired_k) + (acc_b + 1).min(paired_k))
                                .max(1) as f64;
                            let step_p = ((acc_a + acc_b) as f64) / trials;
                            m5.paired_ema_p = 0.75 * m5.paired_ema_p + 0.25 * step_p;
                            m5.mtp_stats.spec_steps += 1;
                            m5.mtp_stats.total_drafts += (2 * paired_k) as u64;
                            m5.mtp_stats.total_accepted += (acc_a + acc_b) as u64;
                            m5.mtp_stats.draft_ns += draft_ns;
                            m5.mtp_stats.verify_ns += verify_ns;
                            m5.mtp_stats.replay_ns += replay_ns;
                            m5.mtp_stats.commit_ns += commit_ns;

                            let oa = DecodeStepOut::GreedyBurst {
                                extra_tokens: extra_a,
                                next: Box::new(next_a),
                            };
                            let ob = DecodeStepOut::GreedyBurst {
                                extra_tokens: extra_b,
                                next: Box::new(next_b),
                            };
                            return Ok((oa, ob));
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
                        m5.seq_trackers[slot_a].tokens.push(tok_a);
                        m5.seq_trackers[slot_a].abl4_hash = abl4_h;
                        m5.seq_trackers[slot_a].adapter_hash = adapter_h;
                        m5.seq_trackers[slot_b].tokens.push(tok_b);
                        m5.seq_trackers[slot_b].abl4_hash = abl4_h;
                        m5.seq_trackers[slot_b].adapter_hash = adapter_h;
                        if let Some(target_len) = prev_mtp_a {
                            m5.model.commit_mtp_k0_gpu(slot_a, target_len, tok_a)?;
                        }
                        if let Some(target_len) = prev_mtp_b {
                            m5.model.commit_mtp_k0_gpu(slot_b, target_len, tok_b)?;
                        }
                        m5.b2_batches_executed += 1;
                        Ok((out_a, out_b))
                    })(
                    );
                    match call_res {
                        Ok((out_a, out_b)) => {
                            inner.ngram_index.push(tok_a);
                            inner.ngram_index.push(tok_b);
                            if inner.last_ram_poll.elapsed() >= RAM_POLL_INTERVAL {
                                if let Err(e) = inner.poll_ram_budget() {
                                    inner.ram_watch_errors.fetch_add(1, Ordering::AcqRel);
                                    log_warn("ram", &format!("ram budget poll error: {e}"));
                                }
                                inner.update_vram_peak();
                            }
                            Ok((out_a, out_b))
                        }
                        Err(e) => Err(e),
                    }
                }
            }
        };

        self.finish_paired_decode(slot_b, res, t0)
    }

    fn finish_paired_decode(
        &self,
        slot_b: usize,
        res: Result<(DecodeStepOut, DecodeStepOut), EngineError>,
        t0: Instant,
    ) -> Result<(DecodeStepOut, f64), EngineError> {
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        match res {
            Ok((out_a, out_b)) => {
                {
                    let mut st = self.batch_coord.state.lock().unwrap();
                    st.in_flight[slot_b] = false;
                    st.completed[slot_b] = Some(Ok(out_b));
                    self.batch_coord.cv.notify_all();
                }
                Ok((out_a, elapsed_ms))
            }
            Err(e) => {
                let msg = e.to_string();
                {
                    let mut st = self.batch_coord.state.lock().unwrap();
                    st.in_flight[slot_b] = false;
                    st.completed[slot_b] = Some(Err(msg));
                    self.batch_coord.cv.notify_all();
                }
                Err(e)
            }
        }
    }

    fn exec_single_decode_q4(
        &self,
        seq_slot: usize,
        token: u32,
        want_greedy: bool,
        spec_k: usize,
        persistent_banned: &[u32],
    ) -> Result<(DecodeStepOut, f64), EngineError> {
        let t0 = Instant::now();
        let mut guard = self.inner.lock().unwrap();
        let inner = &mut *guard;
        inner.bind_ctx()?;
        let abl4_h = inner.abl4_hash;
        let burst_stop = inner.paired_burst_stop_tokens.clone();
        let Some(LoadedModel::Qwen4(q4)) = inner.loaded_mut() else {
            return Err(EngineError::Invalid("unexpected model variant".to_string()));
        };
        if want_greedy && spec_k > 0 && persistent_banned.is_empty() && q4.model.has_dflash2() {
            let step =
                q4.model
                    .speculative_step_greedy(seq_slot, token, spec_k + 1, &burst_stop)?;
            let n = step.emitted_tokens.len();
            if n == 0 {
                return Err(EngineError::Invalid(
                    "Qwen4 speculative step emitted no tokens".to_string(),
                ));
            }
            let tr = &mut q4.seq_trackers[seq_slot];
            tr.tokens.push(token);
            tr.tokens
                .extend_from_slice(&step.emitted_tokens[..n.saturating_sub(1)]);
            tr.abl4_hash = abl4_h;
            q4.mtp_stats.spec_steps += 1;
            q4.mtp_stats.total_drafts += step.drafted_count as u64;
            q4.mtp_stats.total_accepted += step.accepted_draft_count as u64;
            if step.drafted_count > 0 && step.accepted_draft_count == step.drafted_count {
                q4.mtp_stats.full_accepts += 1;
            } else if step.drafted_count > 0 {
                q4.mtp_stats.partial_replays += 1;
            }
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            q4.mtp_stats.verify_ns += (elapsed_ms * 1e6) as u64;
            inner.update_vram_peak();
            let extra_tokens = step.emitted_tokens[..n - 1]
                .iter()
                .enumerate()
                .map(|(i, &t)| (t, step.emitted_pmax.get(i).copied().unwrap_or(1.0)))
                .collect();
            let anchor_pmax = step.emitted_pmax.get(n - 1).copied().unwrap_or(1.0);
            return Ok((
                DecodeStepOut::GreedyBurst {
                    extra_tokens,
                    next: Box::new(DecodeStepOut::Greedy(step.next_anchor, anchor_pmax)),
                },
                elapsed_ms,
            ));
        }
        let out = if want_greedy {
            let (tok, pmax) = q4.model.decode_one_greedy_with_pmax(seq_slot, token)?;
            DecodeStepOut::Greedy(tok, pmax)
        } else {
            DecodeStepOut::Full(q4.model.decode_one_logits(seq_slot, token)?)
        };
        q4.seq_trackers[seq_slot].tokens.push(token);
        q4.seq_trackers[seq_slot].abl4_hash = abl4_h;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        q4.ema_decode1_ms = if q4.ema_decode1_ms <= 0.0 {
            elapsed_ms
        } else {
            0.85 * q4.ema_decode1_ms + 0.15 * elapsed_ms
        };
        q4.mtp_stats.k0_steps += 1;
        q4.mtp_stats.single_decode_ns += (elapsed_ms * 1e6) as u64;
        inner.update_vram_peak();
        Ok((out, elapsed_ms))
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_paired_decode_q4(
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
    ) -> Result<(DecodeStepOut, DecodeStepOut), EngineError> {
        let t_pair = Instant::now();
        let mut guard = self.inner.lock().unwrap();
        let inner = &mut *guard;
        inner.bind_ctx()?;
        let abl4_h = inner.abl4_hash;
        let burst_stop = inner.paired_burst_stop_tokens.clone();
        let Some(LoadedModel::Qwen4(q4)) = inner.loaded_mut() else {
            return Err(EngineError::Invalid("unexpected model variant".to_string()));
        };
        let (tok0, max0, tok1, max1) = if slot_a == 0 {
            (tok_a, spec_k_a + 1, tok_b, spec_k_b + 1)
        } else {
            (tok_b, spec_k_b + 1, tok_a, spec_k_a + 1)
        };
        if greedy_a
            && greedy_b
            && spec_k_a > 0
            && spec_k_b > 0
            && banned_a.is_empty()
            && banned_b.is_empty()
            && q4.model.has_dflash2()
        {
            let (step0, step1) = q4.model.speculative_pair_b2_greedy_with_stops(
                tok0,
                tok1,
                max0,
                max1,
                &burst_stop,
                &burst_stop,
            )?;
            let n0 = step0.emitted_tokens.len();
            let n1 = step1.emitted_tokens.len();
            if n0 == 0 || n1 == 0 {
                return Err(EngineError::Invalid(
                    "Qwen4 paired speculative step emitted no tokens".to_string(),
                ));
            }
            q4.seq_trackers[0].tokens.push(tok0);
            q4.seq_trackers[0]
                .tokens
                .extend_from_slice(&step0.emitted_tokens[..n0 - 1]);
            q4.seq_trackers[0].abl4_hash = abl4_h;
            q4.seq_trackers[1].tokens.push(tok1);
            q4.seq_trackers[1]
                .tokens
                .extend_from_slice(&step1.emitted_tokens[..n1 - 1]);
            q4.seq_trackers[1].abl4_hash = abl4_h;

            for st in [&step0, &step1] {
                q4.mtp_stats.spec_steps += 1;
                q4.mtp_stats.total_drafts += st.drafted_count as u64;
                q4.mtp_stats.total_accepted += st.accepted_draft_count as u64;
                if st.drafted_count > 0 && st.accepted_draft_count == st.drafted_count {
                    q4.mtp_stats.full_accepts += 1;
                } else if st.drafted_count > 0 {
                    q4.mtp_stats.partial_replays += 1;
                }
            }
            q4.mtp_stats.verify_ns += t_pair.elapsed().as_nanos() as u64;
            q4.b2_batches_executed += 1;
            inner.update_vram_peak();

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
            return if slot_a == 0 {
                Ok((out0, out1))
            } else {
                Ok((out1, out0))
            };
        }

        let (out0, out1) = if greedy_a && greedy_b {
            let ((g0, p0), (g1, p1)) = q4.model.decode_pair_b2_greedy_with_pmax(tok0, tok1)?;
            (DecodeStepOut::Greedy(g0, p0), DecodeStepOut::Greedy(g1, p1))
        } else {
            let (l0, l1) = q4.model.decode_pair_b2_logits(tok0, tok1)?;
            (DecodeStepOut::Full(l0), DecodeStepOut::Full(l1))
        };
        q4.seq_trackers[slot_a].tokens.push(tok_a);
        q4.seq_trackers[slot_a].abl4_hash = abl4_h;
        q4.seq_trackers[slot_b].tokens.push(tok_b);
        q4.seq_trackers[slot_b].abl4_hash = abl4_h;
        q4.b2_batches_executed += 1;
        inner.update_vram_peak();
        if slot_a == 0 {
            Ok((out0, out1))
        } else {
            Ok((out1, out0))
        }
    }

    fn qwen4_image_runs(
        prompt_tokens: &[u32],
        image_tok: u32,
        image_count: usize,
    ) -> Result<Vec<(usize, usize)>, EngineError> {
        let mut runs = Vec::new();
        let mut t = 0usize;
        while t < prompt_tokens.len() {
            if prompt_tokens[t] == image_tok {
                let start = t;
                while t < prompt_tokens.len() && prompt_tokens[t] == image_tok {
                    t += 1;
                }
                runs.push((start, t - start));
            } else {
                t += 1;
            }
        }
        if runs.len() != image_count {
            return Err(EngineError::Invalid(format!(
                "prompt has {} image placeholder runs but {} images",
                runs.len(),
                image_count
            )));
        }
        Ok(runs)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_generation_qwen4<A, M, F>(
        &self,
        prompt_tokens: &[u32],
        images: &[ImageAttachment],
        max_new_tokens: usize,
        sampling: SamplingParams,
        priority: RequestPriority,
        capture_trace: bool,
        persistent_banned_tokens: &[u32],
        cancel: Option<&Arc<AtomicBool>>,
        on_prefill_progress: Option<&mut dyn FnMut(u32, u32, f64)>,
        mut is_mask_active: A,
        mut mask_logits: M,
        mut on_token: F,
    ) -> Result<RunResult, EngineError>
    where
        A: FnMut() -> bool,
        M: FnMut(&mut [f32]) -> Result<(), EngineError>,
        F: FnMut(StepTokenInfo) -> Result<TokenStepDecision, EngineError>,
    {
        let (loop_mode, spec_on, allow_bg_batch_2, start_acc, start_drafts, start_b2) = {
            let guard = self.inner.lock().unwrap();
            let Some(LoadedModel::Qwen4(q4)) = guard.loaded_ref() else {
                return Err(EngineError::Invalid("unexpected model variant".to_string()));
            };
            if !images.is_empty() && !q4.model.has_vision() {
                return Err(EngineError::Invalid(
                    "active model does not have a vision encoder".to_string(),
                ));
            }
            (
                guard.policy.loop_breaker,
                guard.policy.use_mtp && guard.policy.spec_depth > 0 && q4.model.has_dflash2(),
                guard.policy.allow_bg_batch_2,
                q4.mtp_stats.total_accepted,
                q4.mtp_stats.total_drafts,
                q4.b2_batches_executed,
            )
        };
        let slot_lease = self.batch_coord.acquire_slot(priority, allow_bg_batch_2);
        let seq_slot = slot_lease.slot;
        let req_image_hashes: Vec<[u8; 32]> = images
            .iter()
            .map(|img| caldera_models::mistral5::VisionMediaCache::hash_bytes(&img.bytes))
            .collect();

        let t_prefill_start = Instant::now();
        let mut captured_trace: Option<CapturedTrace> = None;
        let (matched_len, mut last_logits) = {
            self.sleep_gate.wait_while_sleeping();
            if is_cancelled(cancel) {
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
            let _lease = self.gate.acquire(priority);
            let mut guard = self.inner.lock().unwrap();
            let inner = &mut *guard;
            inner.bind_ctx()?;
            let abl4_h = inner.abl4_hash;
            let Some(LoadedModel::Qwen4(q4)) = inner.loaded_mut() else {
                return Err(EngineError::Invalid("unexpected model variant".to_string()));
            };
            let image_runs = if images.is_empty() {
                Vec::new()
            } else {
                Self::qwen4_image_runs(
                    prompt_tokens,
                    q4.model.qwen4_config().ple_image_token_id,
                    images.len(),
                )?
            };
            let tracker = &q4.seq_trackers[seq_slot];
            let prev_len = tracker.tokens.len();
            let spans_clean = image_runs
                .iter()
                .all(|&(start, len)| start >= prev_len || start + len <= prev_len);
            let imgs_before: Vec<[u8; 32]> = image_runs
                .iter()
                .zip(req_image_hashes.iter())
                .filter(|&(&(start, _), _)| start < prev_len)
                .map(|(_, h)| *h)
                .collect();
            let can_reuse = !capture_trace
                && prev_len > 0
                && prev_len < prompt_tokens.len()
                && tracker.abl4_hash == abl4_h
                && q4.model.slot_seq_len(seq_slot) == prev_len
                && prompt_tokens.starts_with(&tracker.tokens)
                && spans_clean
                && imgs_before == tracker.image_hashes;
            let matched = if can_reuse { prev_len } else { 0 };
            if matched == 0 {
                q4.model.reset_slot(seq_slot)?;
                q4.seq_trackers[seq_slot] = Qwen4SeqTracker::default();
            }
            let mut spans = Vec::new();
            for (&(start, len), img) in image_runs.iter().zip(images.iter()) {
                if start < matched {
                    continue;
                }
                let cached_vis = q4.model.encode_vision_image_cached(&img.bytes)?;
                if cached_vis.plan.cols * cached_vis.plan.rows != len {
                    return Err(EngineError::Invalid(format!(
                        "image placeholder run of {len} tokens does not match {}x{} vision grid",
                        cached_vis.plan.cols, cached_vis.plan.rows
                    )));
                }
                spans.push(Qwen4ImageEmbedSpan {
                    token_start: start - matched,
                    cols: cached_vis.plan.cols,
                    rows: cached_vis.plan.rows,
                    embeddings_f32: cached_vis.rows_f32.clone(),
                });
            }
            let suffix = &prompt_tokens[matched..];
            let mut traced_layers = Vec::new();
            let logits = if capture_trace {
                q4.model
                    .prefill_traced(seq_slot, suffix, &spans)
                    .map(|(l, ly)| {
                        traced_layers = ly;
                        l
                    })
            } else if spans.is_empty() {
                q4.model.prefill(seq_slot, suffix)
            } else {
                q4.model.prefill_with_images(seq_slot, suffix, &spans)
            };
            let logits = match logits {
                Ok(l) => l,
                Err(e) => {
                    let _ = q4.model.reset_slot(seq_slot);
                    q4.seq_trackers[seq_slot] = Qwen4SeqTracker::default();
                    return Err(EngineError::Model(e));
                }
            };
            q4.seq_trackers[seq_slot] = Qwen4SeqTracker {
                tokens: prompt_tokens.to_vec(),
                abl4_hash: abl4_h,
                image_hashes: req_image_hashes.clone(),
            };
            if capture_trace {
                captured_trace = Some(CapturedTrace {
                    model_id: self.model_config.model_id.clone(),
                    prompt_tokens: prompt_tokens.to_vec(),
                    hidden_size: self.model_config.hidden_size as u32,
                    vocab_size: self.model_config.vocab_size as u32,
                    layers: traced_layers,
                    final_logits: logits.clone(),
                });
            }
            inner.update_vram_peak();
            (matched, logits)
        };
        let ttft_ns = t_prefill_start.elapsed().as_nanos() as u64;
        let new_prefill_toks = prompt_tokens.len().saturating_sub(matched_len);
        if new_prefill_toks > 0 {
            let secs = (ttft_ns as f64 / 1e9).max(1e-6);
            let tok_s = new_prefill_toks as f64 / secs;
            if new_prefill_toks >= 512 {
                log_info(
                    "prefill",
                    &format!(
                        "done={new_prefill_toks}/{new_prefill_toks} tok_s={tok_s:.1} elapsed_s={secs:.2}"
                    ),
                );
            }
            if let Some(cb) = on_prefill_progress {
                cb(new_prefill_toks as u32, new_prefill_toks as u32, tok_s);
            }
        }

        let mut generated: Vec<u32> = Vec::with_capacity(max_new_tokens);
        let mut context_tokens = prompt_tokens.to_vec();
        let mut loop_breaker = ConservativeLoopBreaker::new(loop_mode);
        let mut active_sampling = sampling;
        let mut hit_max_tokens = false;
        let mut pre_sampled: Option<(u32, f32)> = None;
        let t_decode_start = Instant::now();
        let mut last_decode_log = t_decode_start;
        let mut last_decode_log_tok = 0usize;
        let decode_res: Result<(), EngineError> = (|| {
            if max_new_tokens == 0 {
                return Ok(());
            }
            let mut decode_phase = DecodePhaseGuard::enter(&self.batch_coord, seq_slot);
            let mut emit = |tok: u32,
                            p_max: f32,
                            generated: &mut Vec<u32>,
                            context_tokens: &mut Vec<u32>,
                            active_sampling: &mut SamplingParams|
             -> Result<TokenStepDecision, EngineError> {
                let loop_action = loop_breaker.observe_generated(tok, p_max, false);
                if loop_action != LoopAction::None {
                    let mut inner = self.inner.lock().unwrap();
                    inner.loop_breaker_events += 1;
                    if let LoopAction::NudgeBanToken(ban) = loop_action {
                        active_sampling.banned_tokens.push(ban);
                    }
                }
                generated.push(tok);
                context_tokens.push(tok);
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
                on_token(StepTokenInfo {
                    step: generated.len() - 1,
                    token_id: tok,
                    p_max,
                    loop_action,
                })
            };
            loop {
                self.sleep_gate.wait_while_sleeping();
                if is_cancelled(cancel) {
                    break;
                }
                if self.pending_vram.lock().unwrap().is_some() {
                    let mut protected = [false; 2];
                    {
                        let st = self.batch_coord.state.lock().unwrap();
                        for (s, p) in protected.iter_mut().enumerate() {
                            *p = st.slot_owners[s].is_some();
                        }
                    }
                    protected[seq_slot] = true;
                    let _lease = self.gate.acquire(priority);
                    let mut guard = self.inner.lock().unwrap();
                    guard.apply_pending_vram_pressure(
                        protected,
                        &self.pending_vram,
                        &self.vram_shrunk_bytes,
                    );
                }
                if generated.len() >= max_new_tokens {
                    hit_max_tokens = true;
                    break;
                }
                decode_phase.ensure_active(seq_slot);
                let (tok_0, p_max_0) = if let Some(p) = pre_sampled.take() {
                    p
                } else {
                    for &bt in persistent_banned_tokens {
                        if let Some(v) = last_logits.get_mut(bt as usize) {
                            *v = f32::NEG_INFINITY;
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
                match emit(
                    tok_0,
                    p_max_0,
                    &mut generated,
                    &mut context_tokens,
                    &mut active_sampling,
                )? {
                    TokenStepDecision::Stop => break,
                    TokenStepDecision::RollbackAndInject {
                        rollback_tokens,
                        inject_tokens,
                    } => {
                        let rb = rollback_tokens.min(generated.len());
                        generated.truncate(generated.len() - rb);
                        context_tokens.truncate(context_tokens.len() - rb);
                        context_tokens.extend_from_slice(&inject_tokens);
                        generated.extend_from_slice(&inject_tokens);
                        pre_sampled = None;
                        let _lease = self.gate.acquire(priority);
                        let mut guard = self.inner.lock().unwrap();
                        let inner = &mut *guard;
                        inner.bind_ctx()?;
                        let abl4_h = inner.abl4_hash;
                        let Some(LoadedModel::Qwen4(q4)) = inner.loaded_mut() else {
                            return Err(EngineError::Invalid(
                                "unexpected model variant".to_string(),
                            ));
                        };
                        q4.model.reset_slot(seq_slot)?;
                        q4.seq_trackers[seq_slot] = Qwen4SeqTracker::default();
                        let mut spans = Vec::new();
                        if !images.is_empty() {
                            let image_runs = Self::qwen4_image_runs(
                                &context_tokens,
                                q4.model.qwen4_config().ple_image_token_id,
                                images.len(),
                            )?;
                            for (&(start, len), img) in image_runs.iter().zip(images.iter()) {
                                let cached_vis = q4.model.encode_vision_image_cached(&img.bytes)?;
                                if cached_vis.plan.cols * cached_vis.plan.rows == len {
                                    spans.push(Qwen4ImageEmbedSpan {
                                        token_start: start,
                                        cols: cached_vis.plan.cols,
                                        rows: cached_vis.plan.rows,
                                        embeddings_f32: cached_vis.rows_f32.clone(),
                                    });
                                }
                            }
                        }
                        last_logits = if spans.is_empty() {
                            q4.model.prefill(seq_slot, &context_tokens)?
                        } else {
                            q4.model
                                .prefill_with_images(seq_slot, &context_tokens, &spans)?
                        };
                        q4.seq_trackers[seq_slot] = Qwen4SeqTracker {
                            tokens: context_tokens.clone(),
                            abl4_hash: abl4_h,
                            image_hashes: req_image_hashes.clone(),
                        };
                        continue;
                    }
                    TokenStepDecision::Continue => {}
                }
                if generated.len() >= max_new_tokens {
                    hit_max_tokens = true;
                    break;
                }
                let remaining = max_new_tokens - generated.len();
                let mask_now = is_mask_active();
                let unbanned =
                    active_sampling.banned_tokens.is_empty() && persistent_banned_tokens.is_empty();
                let want_greedy = !mask_now
                    && active_sampling.temperature <= 0.0
                    && !active_sampling.has_penalties()
                    && unbanned;
                let can_spec = spec_on
                    && !capture_trace
                    && !mask_now
                    && active_sampling.banned_tokens.is_empty()
                    && !active_sampling.has_penalties()
                    && !self.batch_coord.other_slot_busy(seq_slot);
                if !can_spec {
                    let paired_spec_k =
                        if spec_on && !capture_trace && want_greedy && remaining >= 2 {
                            remaining.saturating_sub(1).min(7)
                        } else {
                            0
                        };
                    let (step_out, _) = self.decode_step_mistral5(
                        seq_slot,
                        tok_0,
                        priority,
                        allow_bg_batch_2,
                        false,
                        want_greedy,
                        paired_spec_k,
                        persistent_banned_tokens,
                    )?;
                    match step_out {
                        DecodeStepOut::Greedy(tok, p) => pre_sampled = Some((tok, p)),
                        DecodeStepOut::Full(logits) => last_logits = logits,
                        DecodeStepOut::GreedyBurst { extra_tokens, next } => {
                            let mut burst_stopped = false;
                            let mut did_rollback = false;
                            for (dtok, dpmax) in extra_tokens {
                                match emit(
                                    dtok,
                                    dpmax,
                                    &mut generated,
                                    &mut context_tokens,
                                    &mut active_sampling,
                                )? {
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
                                        context_tokens.extend_from_slice(&inject_tokens);
                                        generated.extend_from_slice(&inject_tokens);
                                        pre_sampled = None;
                                        let _lease = self.gate.acquire(priority);
                                        let mut guard = self.inner.lock().unwrap();
                                        let inner = &mut *guard;
                                        inner.bind_ctx()?;
                                        let abl4_h = inner.abl4_hash;
                                        let Some(LoadedModel::Qwen4(q4)) = inner.loaded_mut()
                                        else {
                                            return Err(EngineError::Invalid(
                                                "unexpected model variant".to_string(),
                                            ));
                                        };
                                        q4.model.reset_slot(seq_slot)?;
                                        last_logits =
                                            q4.model.prefill(seq_slot, &context_tokens)?;
                                        q4.seq_trackers[seq_slot] = Qwen4SeqTracker {
                                            tokens: context_tokens.clone(),
                                            abl4_hash: abl4_h,
                                            image_hashes: req_image_hashes.clone(),
                                        };
                                        did_rollback = true;
                                        break;
                                    }
                                    TokenStepDecision::Continue => {}
                                }
                                if generated.len() >= max_new_tokens {
                                    hit_max_tokens = true;
                                    burst_stopped = true;
                                    break;
                                }
                            }
                            if burst_stopped {
                                break;
                            }
                            if did_rollback {
                                continue;
                            }
                            match *next {
                                DecodeStepOut::Greedy(tok, p) => pre_sampled = Some((tok, p)),
                                DecodeStepOut::Full(logits) => last_logits = logits,
                                DecodeStepOut::GreedyBurst { .. } => {
                                    return Err(EngineError::Invalid(
                                        "nested burst output for Qwen4".to_string(),
                                    ));
                                }
                            }
                        }
                    }
                    continue;
                }

                let t_spec = Instant::now();
                let step = {
                    let _lease = self.gate.acquire(priority);
                    let mut guard = self.inner.lock().unwrap();
                    let inner = &mut *guard;
                    inner.bind_ctx()?;
                    let abl4_h = inner.abl4_hash;
                    let burst_stop = inner.paired_burst_stop_tokens.clone();
                    let Some(LoadedModel::Qwen4(q4)) = inner.loaded_mut() else {
                        return Err(EngineError::Invalid("unexpected model variant".to_string()));
                    };
                    let step = if want_greedy {
                        q4.model
                            .speculative_step_greedy(seq_slot, tok_0, remaining, &burst_stop)?
                    } else {
                        let base_step = generated.len() as u64;
                        let samp = &active_sampling;
                        q4.model.speculative_step_with_sampler(
                            seq_slot,
                            tok_0,
                            remaining,
                            &burst_stop,
                            |k, row, draft| {
                                for &bt in persistent_banned_tokens {
                                    if let Some(v) = row.get_mut(bt as usize) {
                                        *v = f32::NEG_INFINITY;
                                    }
                                }
                                let (t, pmax) =
                                    sample_next_token_checked(row, samp, base_step + k as u64)
                                        .unwrap_or((samp.eos_fallback_token.unwrap_or(0), 1.0));
                                (t, pmax, Some(t) == draft)
                            },
                        )?
                    };
                    let tr = &mut q4.seq_trackers[seq_slot];
                    tr.tokens.push(tok_0);
                    let n = step.emitted_tokens.len();
                    tr.tokens
                        .extend_from_slice(&step.emitted_tokens[..n.saturating_sub(1)]);
                    tr.abl4_hash = abl4_h;
                    q4.mtp_stats.spec_steps += 1;
                    q4.mtp_stats.total_drafts += step.drafted_count as u64;
                    q4.mtp_stats.total_accepted += step.accepted_draft_count as u64;
                    if step.drafted_count > 0 && step.accepted_draft_count == step.drafted_count {
                        q4.mtp_stats.full_accepts += 1;
                    } else if step.drafted_count > 0 {
                        q4.mtp_stats.partial_replays += 1;
                    }
                    q4.mtp_stats.verify_ns += t_spec.elapsed().as_nanos() as u64;
                    inner.update_vram_peak();
                    step
                };
                let n = step.emitted_tokens.len();
                if n == 0 {
                    return Err(EngineError::Invalid(
                        "Qwen4 speculative step emitted no tokens".to_string(),
                    ));
                }
                let mut stopped = false;
                let mut did_rollback = false;
                for (i, &tok) in step.emitted_tokens[..n - 1].iter().enumerate() {
                    let pm = step.emitted_pmax.get(i).copied().unwrap_or(1.0);
                    match emit(
                        tok,
                        pm,
                        &mut generated,
                        &mut context_tokens,
                        &mut active_sampling,
                    )? {
                        TokenStepDecision::Stop => {
                            stopped = true;
                            break;
                        }
                        TokenStepDecision::RollbackAndInject {
                            rollback_tokens,
                            inject_tokens,
                        } => {
                            let rb = rollback_tokens.min(generated.len());
                            generated.truncate(generated.len() - rb);
                            context_tokens.truncate(context_tokens.len() - rb);
                            context_tokens.extend_from_slice(&inject_tokens);
                            generated.extend_from_slice(&inject_tokens);
                            pre_sampled = None;
                            let _lease = self.gate.acquire(priority);
                            let mut guard = self.inner.lock().unwrap();
                            let inner = &mut *guard;
                            inner.bind_ctx()?;
                            let abl4_h = inner.abl4_hash;
                            let Some(LoadedModel::Qwen4(q4)) = inner.loaded_mut() else {
                                return Err(EngineError::Invalid(
                                    "unexpected model variant".to_string(),
                                ));
                            };
                            q4.model.reset_slot(seq_slot)?;
                            last_logits = q4.model.prefill(seq_slot, &context_tokens)?;
                            q4.seq_trackers[seq_slot] = Qwen4SeqTracker {
                                tokens: context_tokens.clone(),
                                abl4_hash: abl4_h,
                                image_hashes: req_image_hashes.clone(),
                            };
                            did_rollback = true;
                            break;
                        }
                        TokenStepDecision::Continue => {}
                    }
                }
                if stopped {
                    break;
                }
                if did_rollback {
                    continue;
                }
                let anchor_pmax = step.emitted_pmax.get(n - 1).copied().unwrap_or(1.0);
                pre_sampled = Some((step.next_anchor, anchor_pmax));
            }
            Ok(())
        })();
        let decode_ns = t_decode_start.elapsed().as_nanos() as u64;

        let (mtp_accepted, mtp_drafts, batch_size) = {
            let _lease = self.gate.acquire(RequestPriority::Interactive);
            let mut guard = self.inner.lock().unwrap();
            let inner = &mut *guard;
            let _ = inner.bind_ctx();
            let metrics = match inner.loaded_mut() {
                Some(LoadedModel::Qwen4(q4)) => {
                    if decode_res.is_err() {
                        let _ = q4.model.reset_slot(seq_slot);
                        q4.seq_trackers[seq_slot] = Qwen4SeqTracker::default();
                    }
                    let bs = if q4.b2_batches_executed > start_b2 {
                        2
                    } else {
                        1
                    };
                    (
                        q4.mtp_stats.total_accepted.saturating_sub(start_acc),
                        q4.mtp_stats.total_drafts.saturating_sub(start_drafts),
                        bs,
                    )
                }
                _ => (0, 0, 1),
            };
            let mut protected = [false; 2];
            {
                let st = self.batch_coord.state.lock().unwrap();
                for (s, p) in protected.iter_mut().enumerate() {
                    *p = st.slot_owners[s].is_some();
                }
            }
            protected[seq_slot] = true;
            inner.update_vram_peak();
            inner.apply_pending_vram_pressure(
                protected,
                &self.pending_vram,
                &self.vram_shrunk_bytes,
            );
            let _ = inner.enforce_vram_quota(protected);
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
            expert_hit_pct: 100.0,
            mtp_accepted,
            mtp_drafts,
            batch_size,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_generation_mistral5<A, M, F>(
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
            let guard = self.inner.lock().unwrap();
            let (exp_s, ma, md, b2) = if let Some(LoadedModel::Mistral5(m5)) = guard.loaded_ref() {
                if !images.is_empty() && !m5.model.has_vision() {
                    return Err(EngineError::Invalid(
                        "active model does not have a vision encoder".to_string(),
                    ));
                }
                (
                    m5.model.expert_cache_telemetry(),
                    m5.mtp_stats.total_accepted,
                    m5.mtp_stats.total_drafts,
                    m5.b2_batches_executed,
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
        let mut slot_lease = Some(self.batch_coord.acquire_slot(priority, allow_bg_batch_2));
        let mut seq_slot = slot_lease.as_ref().unwrap().slot;

        let mut generated = Vec::with_capacity(max_new_tokens);
        let mut context_tokens = prompt_tokens.to_vec();
        let mut loop_breaker = ConservativeLoopBreaker::new(loop_mode);
        let mut active_sampling = sampling;
        let mut hit_max_tokens = false;
        let mut captured_trace: Option<CapturedTrace> = None;
        let mut pre_sampled: Option<(u32, f32)> = None;

        let t_prefill_start = Instant::now();
        let mut last_logits: Vec<f32> = Vec::new();
        let (mut matched_len, req_image_hashes) = {
            self.sleep_gate.wait_while_sleeping();
            let _lease = self.gate.acquire(priority);
            let mut guard = self.inner.lock().unwrap();
            let inner = &mut *guard;
            inner.bind_ctx()?;
            let abl4_h = inner.abl4_hash;
            let adapter_h = inner.adapter_hash;
            let tap_enabled = inner.debug_taps.enabled;
            let Some(LoadedModel::Mistral5(m5)) = inner.loaded_mut() else {
                return Err(EngineError::Invalid("unexpected model variant".to_string()));
            };
            let req_imgs = compute_prompt_image_hashes(&m5.model, prompt_tokens, images);

            let prev_len = m5.seq_trackers[seq_slot].tokens.len();
            let candidate_len = if prev_len == prompt_tokens.len() {
                prev_len.saturating_sub(1)
            } else {
                prev_len
            };
            let can_reuse = !capture_trace
                && !tap_enabled
                && m5.seq_trackers[seq_slot].abl4_hash == abl4_h
                && m5.seq_trackers[seq_slot].adapter_hash == adapter_h
                && candidate_len > 0
                && prompt_tokens.starts_with(&m5.seq_trackers[seq_slot].tokens)
                && image_hashes_match_prefix(
                    &m5.seq_trackers[seq_slot].image_hashes,
                    &req_imgs,
                    candidate_len,
                );

            let matched = if can_reuse {
                candidate_len
            } else {
                let mut miss_lcp = 0usize;
                let live_rewind_target = if !capture_trace
                    && !tap_enabled
                    && m5.seq_trackers[seq_slot].abl4_hash == abl4_h
                    && m5.seq_trackers[seq_slot].adapter_hash == adapter_h
                    && prev_len >= MISTRAL5_SDSA_TOKENS_PER_PAGE
                    && prompt_tokens.len() > MISTRAL5_SDSA_TOKENS_PER_PAGE
                {
                    let prev_toks = &m5.seq_trackers[seq_slot].tokens;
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
                                &m5.seq_trackers[seq_slot].image_hashes,
                                &req_imgs,
                                p,
                            )
                        })
                } else {
                    None
                };

                let other_slot = 1 - seq_slot;
                let sibling_clone_target = if !capture_trace
                    && !tap_enabled
                    && m5.seq_trackers[other_slot].abl4_hash == abl4_h
                    && m5.seq_trackers[other_slot].adapter_hash == adapter_h
                    && m5.seq_trackers[other_slot].tokens.len() >= MISTRAL5_SDSA_TOKENS_PER_PAGE
                    && prompt_tokens.len() > MISTRAL5_SDSA_TOKENS_PER_PAGE
                {
                    let other_toks = &m5.seq_trackers[other_slot].tokens;
                    let max_cmp = other_toks.len().min(prompt_tokens.len() - 1);
                    let mut lcp = 0usize;
                    while lcp < max_cmp && other_toks[lcp] == prompt_tokens[lcp] {
                        lcp += 1;
                    }
                    m5.model
                        .ckpt_positions_le(other_slot, lcp)
                        .into_iter()
                        .find(|&p| {
                            p > live_rewind_target.unwrap_or(0)
                                && image_hashes_match_live_prefix(
                                    &m5.seq_trackers[other_slot].image_hashes,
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
                    find_best_parked_mistral5(
                        m5,
                        prompt_tokens,
                        &req_imgs,
                        &adapter_h,
                        &abl4_h,
                        best_live_len,
                    )
                } else {
                    None
                };

                let mut restored_len = 0usize;
                if best_parked.is_none()
                    && let Some(target_pos) = sibling_clone_target
                {
                    if m5.model.seq_len(seq_slot) > 0
                        && let Err(e) = park_seq_s_state(m5, seq_slot, true)
                    {
                        log_warn("park", &format!("slot={seq_slot} park failed: {e}"));
                    }
                    if m5
                        .model
                        .clone_seq_prefix_from_slot(seq_slot, other_slot, target_pos)?
                    {
                        m5.seq_trackers[seq_slot].tokens = prompt_tokens[..target_pos].to_vec();
                        m5.seq_trackers[seq_slot].abl4_hash = abl4_h;
                        m5.seq_trackers[seq_slot].adapter_hash = adapter_h;
                        m5.seq_trackers[seq_slot].image_hashes = req_imgs
                            .iter()
                            .copied()
                            .filter(|&(s, _, _)| s < target_pos)
                            .collect();
                        restored_len = target_pos;
                        log_info(
                            "cache",
                            &format!(
                                "slot={seq_slot} cloned_from={other_slot} matched={target_pos} in_tok={}",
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
                    m5.seq_trackers[seq_slot].tokens.truncate(target_pos);
                    m5.seq_trackers[seq_slot]
                        .image_hashes
                        .retain(|&(s, _, _)| s < target_pos);
                    restored_len = target_pos;
                }
                if restored_len == 0 {
                    let fallback_parked = best_parked.or_else(|| {
                        if !capture_trace && !tap_enabled {
                            find_best_parked_mistral5(
                                m5,
                                prompt_tokens,
                                &req_imgs,
                                &adapter_h,
                                &abl4_h,
                                0,
                            )
                        } else {
                            None
                        }
                    });
                    let prefetched = fallback_parked
                        .as_ref()
                        .and_then(|h| prefetch_v2_hit(m5, h));
                    if m5.model.seq_len(seq_slot) > 0
                        && let Err(e) = park_seq_s_state(m5, seq_slot, true)
                    {
                        log_warn("park", &format!("slot={seq_slot} park failed: {e}"));
                    }
                    if let Some(ref hit) = fallback_parked
                        && let Some(token_count) =
                            try_restore_parked_mistral5_hit(m5, seq_slot, hit, prefetched)
                    {
                        m5.seq_trackers[seq_slot].tokens = prompt_tokens[..token_count].to_vec();
                        m5.seq_trackers[seq_slot].abl4_hash = abl4_h;
                        m5.seq_trackers[seq_slot].adapter_hash = adapter_h;
                        m5.seq_trackers[seq_slot].image_hashes = req_imgs
                            .iter()
                            .copied()
                            .filter(|&(s, _, _)| s < token_count)
                            .collect();
                        restored_len = token_count;
                    }
                    if restored_len == 0 {
                        m5.model.reset_seq(seq_slot)?;
                        m5.seq_trackers[seq_slot] = Mistral5SeqTracker {
                            tokens: Vec::new(),
                            abl4_hash: abl4_h,
                            adapter_hash: adapter_h,
                            image_hashes: Vec::new(),
                        };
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
                let _lease = self.gate.acquire(priority);
                let mut guard = self.inner.lock().unwrap();
                let inner = &mut *guard;
                inner.bind_ctx()?;
                if let Some(LoadedModel::Mistral5(m5)) = inner.loaded_mut()
                    && m5.model.seq_len(seq_slot) > cursor
                {
                    let backup = m5.model.verify_backup_ptr_for(seq_slot);
                    let cur_pos = m5.model.snapshot_seq_state(seq_slot, backup)?;
                    if cur_pos > cursor {
                        m5.model.reset_seq(seq_slot)?;
                        m5.seq_trackers[seq_slot].tokens.clear();
                        m5.seq_trackers[seq_slot].image_hashes.clear();
                        cursor = 0;
                        matched_len = 0;
                    }
                }
            }

            let mut last_outer_prefill_log = Instant::now();
            while cursor < prompt_tokens.len() {
                if is_cancelled(cancel) {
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
                if self.pending_vram.lock().unwrap().is_some() {
                    let mut protected = [false; 2];
                    {
                        let st = self.batch_coord.state.lock().unwrap();
                        for (s, p) in protected.iter_mut().enumerate() {
                            *p = st.slot_owners[s].is_some();
                        }
                    }
                    protected[seq_slot] = true;
                    let _lease = self.gate.acquire(priority);
                    let mut guard = self.inner.lock().unwrap();
                    guard.apply_pending_vram_pressure(
                        protected,
                        &self.pending_vram,
                        &self.vram_shrunk_bytes,
                    );
                }
                self.maybe_preempt_bg_slot(
                    priority,
                    capture_trace,
                    allow_bg_batch_2,
                    &mut slot_lease,
                    &prompt_tokens[..cursor],
                    &image_slices,
                    &req_image_hashes,
                )?;
                seq_slot = slot_lease.as_ref().unwrap().slot;
                let other_busy = self.batch_coord.other_slot_busy(seq_slot);
                let step_chunk = if priority == RequestPriority::Background && !capture_trace {
                    MISTRAL5_CHUNK_TOKENS
                } else if other_busy && !capture_trace {
                    B2_PREFILL_INTERLEAVE_CHUNK
                } else if cancel.is_some() && !capture_trace {
                    2048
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
                    let _lease = self.gate.acquire(priority);
                    let mut guard = self.inner.lock().unwrap();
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
                    if prefill_gpu_greedy {
                        let (greedy_res, fallback_logits) = {
                            let Some(LoadedModel::Mistral5(m5)) = inner.loaded_mut() else {
                                return Err(EngineError::Invalid(
                                    "unexpected model variant".to_string(),
                                ));
                            };
                            let g = if image_slices.is_empty() {
                                if populate_mtp {
                                    m5.model.prefill_seq_greedy_with_mtp(seq_slot, slice)?
                                } else {
                                    m5.model.prefill_seq_greedy(seq_slot, slice)?
                                }
                            } else {
                                let (_, g_opt) = m5.model.prefill_seq_multimodal_window(
                                    seq_slot,
                                    prompt_tokens,
                                    cursor,
                                    end,
                                    &image_slices,
                                    true,
                                    populate_mtp,
                                    &mut tap,
                                )?;
                                g_opt.unwrap()
                            };
                            m5.seq_trackers[seq_slot].tokens.extend_from_slice(slice);
                            m5.seq_trackers[seq_slot].abl4_hash = abl4_h;
                            m5.seq_trackers[seq_slot].adapter_hash = adapter_h;
                            m5.seq_trackers[seq_slot].image_hashes = req_image_hashes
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
                            let fwd = if image_slices.is_empty() {
                                if populate_mtp {
                                    m5.model.prefill_seq_with_mtp(seq_slot, slice, &mut tap)?
                                } else {
                                    m5.model.prefill_seq(seq_slot, slice, &mut tap)?
                                }
                            } else {
                                let (f_opt, _) = m5.model.prefill_seq_multimodal_window(
                                    seq_slot,
                                    prompt_tokens,
                                    cursor,
                                    end,
                                    &image_slices,
                                    false,
                                    populate_mtp,
                                    &mut tap,
                                )?;
                                f_opt.unwrap()
                            };
                            m5.seq_trackers[seq_slot].tokens.extend_from_slice(slice);
                            m5.seq_trackers[seq_slot].abl4_hash = abl4_h;
                            m5.seq_trackers[seq_slot].adapter_hash = adapter_h;
                            m5.seq_trackers[seq_slot].image_hashes = req_image_hashes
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
                    if inner.last_ram_poll.elapsed() >= RAM_POLL_INTERVAL
                        && let Err(e) = inner.poll_ram_budget()
                    {
                        inner.ram_watch_errors.fetch_add(1, Ordering::AcqRel);
                        log_warn("ram", &format!("ram budget poll error: {e}"));
                    }
                    inner.update_vram_peak();
                }
                cursor = end;
                let done_new = cursor.saturating_sub(matched_len);
                let total_new = prompt_tokens.len().saturating_sub(matched_len);
                if total_new > 0 {
                    let secs = t_prefill_start.elapsed().as_secs_f64().max(1e-6);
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
                                "done={done_new}/{total_new} tok_s={tok_s:.1} elapsed_s={secs:.2} interleave={}",
                                if other_busy { 1 } else { 0 }
                            ),
                        );
                        last_outer_prefill_log = Instant::now();
                    }
                }
                if cursor < prompt_tokens.len() && other_busy {
                    thread::sleep(Duration::from_millis(12));
                }
            }
            if !capture_trace && prompt_tokens.len() >= MISTRAL5_SDSA_TOKENS_PER_PAGE {
                let _lease = self.gate.acquire(priority);
                let mut guard = self.inner.lock().unwrap();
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
            let mut ngram_buf = Vec::with_capacity(4);
            let mut verify_logits_buf: Vec<f32> = Vec::new();
            let mut verify_h_buf: Vec<f32> = Vec::new();
            let vocab_size = self.model_config.vocab_size;
            let hidden_size = self.model_config.hidden_size;
            let mut req_utility_gate = CascadeUtilityGate::default();
            let mut req_ema_d1 = 0.0f64;
            const BASE_VER_MS: [f64; 6] = [0.0, 8.10, 9.48, 11.65, 15.20, 19.40];
            let mut ver_ms_est: [f64; 6] = BASE_VER_MS;
            let mut ver_seen: [bool; 6] = [false; 6];
            let mut ver_hi_streak: [u8; 6] = [0; 6];
            let mut draft_step_ms: f64 = 0.85;
            let mut r_ema_tok: f64 = 1.45;
            let mut r_ema_ms: f64 = 10.5;
            let mut chance_calib = {
                let guard = self.inner.lock().unwrap();
                if let Some(LoadedModel::Mistral5(m5)) = guard.loaded_ref() {
                    m5.chance_calib.clone()
                } else {
                    DraftChanceCalib::default()
                }
            };
            if !self.batch_coord.other_slot_busy(seq_slot) {
                let mut guard = self.inner.lock().unwrap();
                guard.utility_gate.reset();
            }

            loop {
                self.sleep_gate.wait_while_sleeping();
                if is_cancelled(cancel) {
                    break;
                }
                if self.pending_vram.lock().unwrap().is_some() {
                    let mut protected = [false; 2];
                    {
                        let st = self.batch_coord.state.lock().unwrap();
                        for (s, p) in protected.iter_mut().enumerate() {
                            *p = st.slot_owners[s].is_some();
                        }
                    }
                    protected[seq_slot] = true;
                    let _lease = self.gate.acquire(priority);
                    let mut guard = self.inner.lock().unwrap();
                    guard.apply_pending_vram_pressure(
                        protected,
                        &self.pending_vram,
                        &self.vram_shrunk_bytes,
                    );
                }
                if generated.len() >= max_new_tokens {
                    hit_max_tokens = true;
                    break;
                }
                self.maybe_preempt_bg_slot(
                    priority,
                    capture_trace,
                    allow_bg_batch_2,
                    &mut slot_lease,
                    &context_tokens,
                    &image_slices,
                    &req_image_hashes,
                )?;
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

                let loop_action = loop_breaker.observe_generated(tok_0, p_max_0, false);
                if loop_action != LoopAction::None {
                    let mut inner = self.inner.lock().unwrap();
                    inner.loop_breaker_events += 1;
                    if let LoopAction::NudgeBanToken(ban) = loop_action {
                        active_sampling.banned_tokens.push(ban);
                    }
                }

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
                let step_idx = generated.len() - 1;
                match on_token(StepTokenInfo {
                    step: step_idx,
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
                        context_tokens.extend_from_slice(&inject_tokens);
                        generated.extend_from_slice(&inject_tokens);
                        pre_sampled = None;
                        let _lease = self.gate.acquire(priority);
                        let mut guard = self.inner.lock().unwrap();
                        let inner = &mut *guard;
                        inner.bind_ctx()?;
                        let abl4_h = inner.abl4_hash;
                        let adapter_h = inner.adapter_hash;
                        let mut tap = EagerDebugTap::disabled();
                        let Some(LoadedModel::Mistral5(m5)) = inner.loaded_mut() else {
                            return Err(EngineError::Invalid(
                                "unexpected model variant".to_string(),
                            ));
                        };
                        let keep_target = context_tokens.len().saturating_sub(inject_tokens.len());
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
                            let mut p_end =
                                (p_cur + MISTRAL5_CHUNK_TOKENS).min(context_tokens.len());
                            if p_end < context_tokens.len()
                                && let Some(&(_, ie, _)) = req_image_hashes
                                    .iter()
                                    .find(|&&(s, e, _)| s < p_end && e > p_end)
                            {
                                p_end = ie.min(context_tokens.len());
                            }
                            let fwd = if image_slices.is_empty() {
                                m5.model.prefill_seq(
                                    seq_slot,
                                    &context_tokens[p_cur..p_end],
                                    &mut tap,
                                )?
                            } else {
                                let (f_opt, _) = m5.model.prefill_seq_multimodal_window(
                                    seq_slot,
                                    &context_tokens,
                                    p_cur,
                                    p_end,
                                    &image_slices,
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
                        m5.seq_trackers[seq_slot] = Mistral5SeqTracker {
                            tokens: context_tokens.clone(),
                            abl4_hash: abl4_h,
                            adapter_hash: adapter_h,
                            image_hashes: req_image_hashes.clone(),
                        };
                        last_logits = rb_logits;
                        continue;
                    }
                    TokenStepDecision::Continue => {}
                }
                if generated.len() >= max_new_tokens {
                    hit_max_tokens = true;
                    break;
                }

                let remaining = max_new_tokens - generated.len();
                let (tap_enabled, can_spec, want_draft) = {
                    let guard = self.inner.lock().unwrap();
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
                    let (step_out, d1_ms) = self.decode_step_mistral5(
                        seq_slot,
                        tok_0,
                        priority,
                        allow_bg_batch_2,
                        tap_enabled,
                        want_greedy,
                        paired_spec_k,
                        persistent_banned_tokens,
                    )?;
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
                                let d_action = loop_breaker.observe_generated(dtok, dpmax, false);
                                if d_action != LoopAction::None {
                                    let mut inner = self.inner.lock().unwrap();
                                    inner.loop_breaker_events += 1;
                                    if let LoopAction::NudgeBanToken(ban) = d_action {
                                        active_sampling.banned_tokens.push(ban);
                                    }
                                }
                                generated.push(dtok);
                                context_tokens.push(dtok);
                                let step_i = generated.len() - 1;
                                match on_token(StepTokenInfo {
                                    step: step_i,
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
                                        context_tokens.extend_from_slice(&inject_tokens);
                                        generated.extend_from_slice(&inject_tokens);
                                        pre_sampled = None;
                                        let _lease = self.gate.acquire(priority);
                                        let mut guard = self.inner.lock().unwrap();
                                        let inner = &mut *guard;
                                        inner.bind_ctx()?;
                                        let abl4_h = inner.abl4_hash;
                                        let adapter_h = inner.adapter_hash;
                                        let mut tap = EagerDebugTap::disabled();
                                        let Some(LoadedModel::Mistral5(m5)) = inner.loaded_mut()
                                        else {
                                            return Err(EngineError::Invalid(
                                                "unexpected model variant".to_string(),
                                            ));
                                        };
                                        m5.model.reset_seq(seq_slot)?;
                                        let fwd = m5.model.prefill_seq(
                                            seq_slot,
                                            &context_tokens,
                                            &mut tap,
                                        )?;
                                        m5.seq_trackers[seq_slot] = Mistral5SeqTracker {
                                            tokens: context_tokens.clone(),
                                            abl4_hash: abl4_h,
                                            adapter_hash: adapter_h,
                                            image_hashes: req_image_hashes.clone(),
                                        };
                                        last_logits = fwd.logits;
                                        did_rollback = true;
                                        break;
                                    }
                                    TokenStepDecision::Continue => {}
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
                        let mut guard = self.inner.lock().unwrap();
                        if can_spec {
                            req_utility_gate.record_k0_step();
                            guard.utility_gate = req_utility_gate;
                        }
                        if let Some(LoadedModel::Mistral5(m5)) = guard.loaded_mut() {
                            m5.mtp_stats.k0_steps += 1;
                            m5.mtp_stats.single_decode_ns += sd_ns;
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
                let r_rate = (r_ema_tok / r_ema_ms.max(0.1))
                    .max(1.0 / (ver_ms_est[1] + 0.5 * draft_step_ms));
                let t_dr = Instant::now();
                let (draft_pairs, mtp_pos_before, used_mtp, caps_before, cont_step_ms) = {
                    let _lease = self.gate.acquire(priority);
                    let mut guard = self.inner.lock().unwrap();
                    let inner = &mut *guard;
                    inner.bind_ctx()?;
                    inner
                        .ngram_index
                        .draft(&context_tokens, max_k.max(1), &mut ngram_buf);
                    let Some(LoadedModel::Mistral5(m5)) = inner.loaded_mut() else {
                        return Err(EngineError::Invalid("unexpected model variant".to_string()));
                    };
                    let caps_0 = m5.model.graph_capture_count();
                    let mtp_before = m5.model.mtp_pos(seq_slot);
                    if use_mtp && max_k >= 1 {
                        match m5.model.draft_mtp_greedy_with_conf(seq_slot, tok_0, 1) {
                            Ok(mut pairs) => {
                                let mut cont_ms_sum = 0.0f64;
                                let mut cont_cnt = 0u32;
                                while pairs.len() < max_k
                                    && chance_calib.should_extend(
                                        &pairs,
                                        max_k,
                                        &ver_ms_est,
                                        draft_step_ms,
                                        r_rate,
                                    )
                                {
                                    let prev_tok = pairs.last().unwrap().0;
                                    let t_c = Instant::now();
                                    match m5
                                        .model
                                        .draft_mtp_continue_greedy_with_conf(seq_slot, prev_tok)
                                    {
                                        Ok(next_pair) => {
                                            cont_ms_sum += t_c.elapsed().as_secs_f64() * 1000.0;
                                            cont_cnt += 1;
                                            pairs.push(next_pair);
                                        }
                                        Err(_) => break,
                                    }
                                }
                                let cont_avg = if cont_cnt > 0 {
                                    Some(cont_ms_sum / (cont_cnt as f64))
                                } else {
                                    None
                                };
                                (pairs, mtp_before, true, caps_0, cont_avg)
                            }
                            Err(_) => (
                                ngram_buf.iter().map(|&t| (t, 1.0f32)).collect(),
                                mtp_before,
                                false,
                                caps_0,
                                None,
                            ),
                        }
                    } else {
                        (
                            ngram_buf.iter().map(|&t| (t, 1.0f32)).collect(),
                            mtp_before,
                            false,
                            caps_0,
                            None,
                        )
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
                    let (step_out, did_capture) = {
                        let _lease = self.gate.acquire(priority);
                        let mut guard = self.inner.lock().unwrap();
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
                        let step_out = if use_greedy {
                            let mut g = m5.model.decode_batch_greedy(&[(seq_slot, tok_0)])?;
                            let (tok, p_max) = g.remove(0);
                            if persistent_banned_tokens.contains(&tok) {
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
                        m5.seq_trackers[seq_slot].tokens.push(tok_0);
                        m5.seq_trackers[seq_slot].abl4_hash = abl4_h;
                        m5.seq_trackers[seq_slot].adapter_hash = adapter_h;
                        if used_mtp {
                            m5.model.commit_mtp(seq_slot, mtp_pos_before + 1);
                        }
                        let ver_ns = t_ver.elapsed().as_nanos() as u64;
                        m5.mtp_stats.spec_steps += 1;
                        m5.mtp_stats.draft_ns += draft_ns;
                        m5.mtp_stats.verify_ns += ver_ns;
                        let did_cap = m5.model.graph_capture_count() != caps_before;
                        inner.ngram_index.push(tok_0);
                        if inner.last_ram_poll.elapsed() >= RAM_POLL_INTERVAL {
                            if let Err(e) = inner.poll_ram_budget() {
                                inner.ram_watch_errors.fetch_add(1, Ordering::AcqRel);
                                log_warn("ram", &format!("ram budget poll error: {e}"));
                            }
                            inner.update_vram_peak();
                        }
                        (step_out, did_cap)
                    };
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
                            let scale = ver_ms_est[1] / BASE_VER_MS[1];
                            for j in 2..=5 {
                                let implied = BASE_VER_MS[j] * scale;
                                if !ver_seen[j] {
                                    ver_ms_est[j] = implied;
                                } else {
                                    ver_ms_est[j] = 0.88 * ver_ms_est[j] + 0.12 * implied;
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
                    && verify_tokens.len() <= 5;

                let _verify_guard = self.batch_coord.acquire_verify(seq_slot);
                let t_ver = Instant::now();
                let (
                    snap_pos,
                    use_gpu_greedy_verify,
                    use_pinned_bufs,
                    full_outputs,
                    greedy_outputs,
                ) = {
                    let _lease = self.gate.acquire(priority);
                    let mut guard = self.inner.lock().unwrap();
                    let inner = &mut *guard;
                    inner.bind_ctx()?;
                    let mut tap = inner.build_tap(false);
                    let Some(LoadedModel::Mistral5(m5)) = inner.loaded_mut() else {
                        return Err(EngineError::Invalid("unexpected model variant".to_string()));
                    };
                    let backup = m5.model.verify_backup_ptr_for(seq_slot);
                    let snap_pos = m5.model.snapshot_seq_state(seq_slot, backup)?;
                    let use_gpu_greedy = can_gpu_greedy_verify
                        && m5
                            .model
                            .can_verify_greedy_in_place(seq_slot, verify_tokens.len());
                    if use_gpu_greedy {
                        let g = m5
                            .model
                            .verify_seq_tokens_greedy(seq_slot, &verify_tokens)?;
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

                let mut accepted_drafts = 0usize;
                let mut stopped = false;
                let mut need_replay_logits = false;
                let mut pending_rollback: Option<(usize, Vec<u32>)> = None;

                let t_samp = Instant::now();
                for (idx, &draft_tok) in drafts.iter().enumerate() {
                    let (target, p_max) = if use_gpu_greedy_verify {
                        let g_pair = greedy_outputs[idx];
                        let mask_now = is_mask_active();
                        if !mask_now
                            && active_sampling.banned_tokens.is_empty()
                            && !persistent_banned_tokens.contains(&g_pair.0)
                        {
                            g_pair
                        } else {
                            let row_opt = {
                                let _lease = self.gate.acquire(priority);
                                let mut guard = self.inner.lock().unwrap();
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
                        let la = loop_breaker.observe_generated(draft_tok, p_max, false);
                        if la != LoopAction::None {
                            let mut inner = self.inner.lock().unwrap();
                            inner.loop_breaker_events += 1;
                            if let LoopAction::NudgeBanToken(ban) = la {
                                active_sampling.banned_tokens.push(ban);
                            }
                        }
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
                    let _lease = self.gate.acquire(priority);
                    let mut guard = self.inner.lock().unwrap();
                    let inner = &mut *guard;
                    inner.bind_ctx()?;
                    let abl4_h = inner.abl4_hash;
                    let adapter_h = inner.adapter_hash;
                    let mut tap = inner.build_tap(false);
                    let Some(LoadedModel::Mistral5(m5)) = inner.loaded_mut() else {
                        return Err(EngineError::Invalid("unexpected model variant".to_string()));
                    };
                    let accepted_slice = &verify_tokens[..=accepted_drafts];
                    if accepted_drafts == drafts.len() {
                        if use_gpu_greedy_verify {
                            let g_last = greedy_outputs[accepted_drafts];
                            if !is_mask_active()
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
                                let replay_out =
                                    m5.model.prefill_seq(seq_slot, accepted_slice, &mut tap)?;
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
                                let _ = m5.model.prefill_seq_greedy(seq_slot, accepted_slice)?;
                                last_logits.clear();
                            } else {
                                let replay_out =
                                    m5.model.prefill_seq(seq_slot, accepted_slice, &mut tap)?;
                                last_logits = replay_out.logits;
                            }
                        }
                        replay_ns = t_rep.elapsed().as_nanos() as u64;
                    }
                    m5.seq_trackers[seq_slot]
                        .tokens
                        .extend_from_slice(accepted_slice);
                    m5.seq_trackers[seq_slot].abl4_hash = abl4_h;
                    m5.seq_trackers[seq_slot].adapter_hash = adapter_h;

                    let t_cm = Instant::now();
                    if used_mtp {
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

                    m5.mtp_stats.spec_steps += 1;
                    m5.mtp_stats.total_drafts += drafts.len() as u64;
                    m5.mtp_stats.total_accepted += accepted_drafts as u64;
                    if accepted_drafts == drafts.len() {
                        m5.mtp_stats.full_accepts += 1;
                    } else {
                        m5.mtp_stats.partial_replays += 1;
                    }
                    m5.mtp_stats.draft_ns += draft_ns;
                    m5.mtp_stats.verify_ns += verify_ns;
                    m5.mtp_stats.replay_ns += replay_ns;
                    m5.mtp_stats.commit_ns += commit_ns;
                    m5.mtp_stats.sample_ns += sample_ns;

                    for &tok in accepted_slice {
                        inner.ngram_index.push(tok);
                    }
                    if inner.last_ram_poll.elapsed() >= RAM_POLL_INTERVAL {
                        if let Err(e) = inner.poll_ram_budget() {
                            inner.ram_watch_errors.fetch_add(1, Ordering::AcqRel);
                            log_warn("ram", &format!("ram budget poll error: {e}"));
                        }
                        inner.update_vram_peak();
                    }
                };

                drop(_verify_guard);
                let total_step_ms = spec_t0.elapsed().as_secs_f64() * 1000.0;
                {
                    let mut guard = self.inner.lock().unwrap();
                    let did_capture = if let Some(LoadedModel::Mistral5(m5)) = guard.loaded_ref() {
                        m5.model.graph_capture_count() != caps_before
                    } else {
                        false
                    };
                    if !did_capture {
                        let t_used = (1 + drafts.len()).min(5);
                        if used_mtp {
                            chance_calib.observe(&draft_confs, t_used, accepted_drafts);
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
                            let scale = ver_ms_est[t_used] / BASE_VER_MS[t_used];
                            for j in 1..=5 {
                                if j != t_used {
                                    let implied = BASE_VER_MS[j] * scale;
                                    if !ver_seen[j] {
                                        ver_ms_est[j] = implied;
                                    } else {
                                        ver_ms_est[j] = 0.88 * ver_ms_est[j] + 0.12 * implied;
                                    }
                                }
                            }
                        }
                        r_ema_tok = 0.90 * r_ema_tok + 0.10 * ((1 + accepted_drafts) as f64);
                        r_ema_ms = 0.90 * r_ema_ms + 0.10 * total_step_ms;
                        if !used_mtp {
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
                    context_tokens.extend_from_slice(&inject_tokens);
                    generated.extend_from_slice(&inject_tokens);
                    pre_sampled = None;
                    let _lease = self.gate.acquire(priority);
                    let mut guard = self.inner.lock().unwrap();
                    let inner = &mut *guard;
                    inner.bind_ctx()?;
                    let abl4_h = inner.abl4_hash;
                    let adapter_h = inner.adapter_hash;
                    let mut tap = EagerDebugTap::disabled();
                    let Some(LoadedModel::Mistral5(m5)) = inner.loaded_mut() else {
                        return Err(EngineError::Invalid("unexpected model variant".to_string()));
                    };
                    m5.model.reset_seq(seq_slot)?;
                    let fwd = m5.model.prefill_seq(seq_slot, &context_tokens, &mut tap)?;
                    m5.seq_trackers[seq_slot] = Mistral5SeqTracker {
                        tokens: context_tokens.clone(),
                        abl4_hash: abl4_h,
                        adapter_hash: adapter_h,
                        image_hashes: req_image_hashes.clone(),
                    };
                    last_logits = fwd.logits;
                    continue;
                }

                if stopped {
                    break;
                }
            }
            Ok(())
        })();

        let decode_ns = t_decode_start.elapsed().as_nanos() as u64;

        if decode_res.is_ok() && !capture_trace && !self.batch_coord.other_slot_busy(seq_slot) {
            let mut guard = self.inner.lock().unwrap();
            let inner = &mut *guard;
            if !inner.debug_taps.enabled
                && let Some(LoadedModel::Mistral5(m5)) = inner.loaded_mut()
            {
                let tracker_len = m5.seq_trackers[seq_slot].tokens.len();
                if tracker_len >= MISTRAL5_SDSA_TOKENS_PER_PAGE
                    && let Some(park_pos) = m5
                        .model
                        .ckpt_positions_le(seq_slot, tracker_len)
                        .into_iter()
                        .find(|&p| {
                            !m5.seq_trackers[seq_slot]
                                .image_hashes
                                .iter()
                                .any(|&(s, e, _)| s < p && e > p)
                        })
                    && park_pos.abs_diff(m5.last_disk_park_len[seq_slot]) >= V2_DISK_CKPT_GAP_TOKENS
                    && let Err(e) = park_seq_s_state(m5, seq_slot, false)
                {
                    log_warn(
                        "park",
                        &format!("post-decode slot={seq_slot} park failed: {e}"),
                    );
                }
            }
        }

        let (expert_hit_pct, mtp_accepted, mtp_drafts, batch_size) = {
            let _lease = self.gate.acquire(RequestPriority::Interactive);
            let mut guard = self.inner.lock().unwrap();
            let inner = &mut *guard;
            if let Err(ref _e) = decode_res
                && let Some(LoadedModel::Mistral5(m5)) = inner.loaded_mut()
            {
                let _ = m5.model.reset_seq(seq_slot);
                m5.seq_trackers[seq_slot] = Mistral5SeqTracker::default();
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
                let ma = m5.mtp_stats.total_accepted.saturating_sub(start_mtp_acc);
                let md = m5.mtp_stats.total_drafts.saturating_sub(start_mtp_drafts);
                let bs = if m5.b2_batches_executed > start_b2 {
                    2
                } else {
                    1
                };
                (hit_pct, ma, md, bs)
            } else {
                (100.0, 0, 0, 1)
            };
            let mut protected = [false; 2];
            {
                let st = self.batch_coord.state.lock().unwrap();
                for (s, p) in protected.iter_mut().enumerate() {
                    *p = st.slot_owners[s].is_some();
                }
            }
            protected[seq_slot] = true;
            inner.update_vram_peak();
            inner.apply_pending_vram_pressure(
                protected,
                &self.pending_vram,
                &self.vram_shrunk_bytes,
            );
            let _ = inner.enforce_vram_quota(protected);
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

    #[allow(clippy::too_many_arguments)]
    fn decode_step_muse_glimmer(
        &self,
        seq_slot: usize,
        token: u32,
        priority: RequestPriority,
        allow_bg_batch_2: bool,
        tap_enabled: bool,
        want_greedy: bool,
        paired_spec_k: usize,
        persistent_banned: &[u32],
    ) -> Result<(DecodeStepOut, f64), EngineError> {
        if !allow_bg_batch_2 || tap_enabled {
            let _lease = self.gate.acquire(priority);
            return self.exec_single_decode_mg(seq_slot, token, want_greedy, persistent_banned);
        }

        if priority == RequestPriority::Background {
            self.gate.wait_until_no_interactive();
        }

        enum PairPlanMg {
            PairWith {
                slot: usize,
                token: u32,
                want_greedy: bool,
                paired_spec_k: usize,
                persistent_banned: Vec<u32>,
            },
            WaitAsPending,
            RunSolo,
        }

        let plan = {
            let mut st = self.batch_coord.state.lock().unwrap();
            if st.pending.as_ref().is_some_and(|p| p.seq_slot != seq_slot) {
                let p = st.pending.take().unwrap();
                st.in_flight[p.seq_slot] = true;
                st.completed[p.seq_slot] = None;
                self.batch_coord.cv.notify_all();
                PairPlanMg::PairWith {
                    slot: p.seq_slot,
                    token: p.token,
                    want_greedy: p.want_greedy,
                    paired_spec_k: p.paired_spec_k,
                    persistent_banned: p.persistent_banned,
                }
            } else if st.pending.is_none()
                && (priority == RequestPriority::Background || st.in_decode[1 - seq_slot])
            {
                st.in_flight[seq_slot] = false;
                st.completed[seq_slot] = None;
                st.pending = Some(PendingBatchDecode {
                    seq_slot,
                    token,
                    want_greedy,
                    paired_spec_k,
                    persistent_banned: persistent_banned.to_vec(),
                });
                self.batch_coord.cv.notify_all();
                PairPlanMg::WaitAsPending
            } else {
                PairPlanMg::RunSolo
            }
        };

        match plan {
            PairPlanMg::PairWith {
                slot: p_slot,
                token: p_tok,
                want_greedy: p_greedy,
                paired_spec_k: p_spec_k,
                persistent_banned: p_banned,
            } => {
                let _lease = self.gate.acquire(priority);
                self.exec_paired_decode_mg(
                    seq_slot,
                    token,
                    want_greedy,
                    paired_spec_k,
                    persistent_banned,
                    p_slot,
                    p_tok,
                    p_greedy,
                    p_spec_k,
                    &p_banned,
                )
            }
            PairPlanMg::WaitAsPending => {
                let window = if priority == RequestPriority::Interactive {
                    INTERACTIVE_PAIR_WINDOW
                } else {
                    BG_BATCH_WINDOW
                };
                let deadline = Instant::now() + window;
                let mut paired_result: Option<Result<DecodeStepOut, String>> = None;
                {
                    let mut st = self.batch_coord.state.lock().unwrap();
                    loop {
                        if let Some(res) = st.completed[seq_slot].take() {
                            paired_result = Some(res);
                            self.batch_coord.cv.notify_all();
                            break;
                        }
                        if st.in_flight[seq_slot] {
                            st = self.batch_coord.cv.wait(st).unwrap();
                            continue;
                        }
                        let still_pending =
                            st.pending.as_ref().is_some_and(|p| p.seq_slot == seq_slot);
                        if !still_pending {
                            break;
                        }
                        if priority == RequestPriority::Background
                            && (st.interactive_waiting > 0
                                || self.gate.should_yield(RequestPriority::Background))
                        {
                            st.pending = None;
                            self.batch_coord.cv.notify_all();
                            break;
                        }
                        if priority == RequestPriority::Interactive && !st.in_decode[1 - seq_slot] {
                            st.pending = None;
                            self.batch_coord.cv.notify_all();
                            break;
                        }
                        let now = Instant::now();
                        if now >= deadline {
                            st.pending = None;
                            self.batch_coord.cv.notify_all();
                            break;
                        }
                        let wait_dur = deadline - now;
                        let (next_st, _) = self.batch_coord.cv.wait_timeout(st, wait_dur).unwrap();
                        st = next_st;
                    }
                }
                if let Some(res) = paired_result {
                    let out = res.map_err(EngineError::Invalid)?;
                    let ms = {
                        let guard = self.inner.lock().unwrap();
                        if let Some(LoadedModel::MuseGlimmer(mg)) = guard.loaded_ref() {
                            mg.ema_decode1_ms.max(0.1)
                        } else {
                            1.0
                        }
                    };
                    return Ok((out, ms));
                }
                let _lease = self.gate.acquire(priority);
                self.exec_single_decode_mg(seq_slot, token, want_greedy, persistent_banned)
            }
            PairPlanMg::RunSolo => {
                let _lease = self.gate.acquire(priority);
                self.exec_single_decode_mg(seq_slot, token, want_greedy, persistent_banned)
            }
        }
    }

    fn exec_single_decode_mg(
        &self,
        seq_slot: usize,
        token: u32,
        want_greedy: bool,
        persistent_banned: &[u32],
    ) -> Result<(DecodeStepOut, f64), EngineError> {
        let t0 = Instant::now();
        let mut guard = self.inner.lock().unwrap();
        let inner = &mut *guard;
        inner.bind_ctx()?;
        let tap = inner.build_tap(false);
        let abl4_h = inner.abl4_hash;
        let adapter_h = inner.adapter_hash;
        let use_greedy = want_greedy && !tap.is_enabled() && persistent_banned.len() <= 16;
        let out = {
            let Some(LoadedModel::MuseGlimmer(mg)) = inner.loaded_mut() else {
                return Err(EngineError::Invalid("unexpected model variant".to_string()));
            };
            let step_out = if use_greedy {
                let (tok, p_max) =
                    mg.model
                        .decode_one_greedy(seq_slot, token, persistent_banned)?;
                DecodeStepOut::Greedy(tok, p_max)
            } else {
                let logits = mg.model.decode_one_logits(seq_slot, token)?;
                DecodeStepOut::Full(logits)
            };
            mg.seq_trackers[seq_slot].tokens.push(token);
            mg.seq_trackers[seq_slot].abl4_hash = abl4_h;
            mg.seq_trackers[seq_slot].adapter_hash = adapter_h;
            step_out
        };
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if let Some(LoadedModel::MuseGlimmer(mg)) = inner.loaded_mut() {
            if mg.ema_decode1_ms <= 0.0 {
                mg.ema_decode1_ms = elapsed_ms;
            } else {
                mg.ema_decode1_ms = 0.85 * mg.ema_decode1_ms + 0.15 * elapsed_ms;
            }
        }
        inner.ngram_index.push(token);
        if inner.last_ram_poll.elapsed() >= RAM_POLL_INTERVAL {
            if let Err(e) = inner.poll_ram_budget() {
                inner.ram_watch_errors.fetch_add(1, Ordering::AcqRel);
                log_warn("ram", &format!("ram budget poll error: {e}"));
            }
            inner.update_vram_peak();
        }
        Ok((out, elapsed_ms))
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_paired_decode_mg(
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
    ) -> Result<(DecodeStepOut, f64), EngineError> {
        let t0 = Instant::now();
        let res = {
            let mut guard = self.inner.lock().unwrap();
            let inner = &mut *guard;
            match inner.bind_ctx() {
                Err(e) => Err(e),
                Ok(()) => {
                    let tap = inner.build_tap(false);
                    let abl4_h = inner.abl4_hash;
                    let adapter_h = inner.adapter_hash;
                    let short_banned = banned_a.len() <= 16 && banned_b.len() <= 16;
                    let use_greedy = greedy_a && greedy_b && !tap.is_enabled() && short_banned;
                    let mut banned_per_slot: [&[u32]; 2] = [&[], &[]];
                    banned_per_slot[slot_a] = banned_a;
                    banned_per_slot[slot_b] = banned_b;
                    let call_res: Result<(DecodeStepOut, DecodeStepOut), EngineError> = (|| {
                        let Some(LoadedModel::MuseGlimmer(mg)) = inner.loaded_mut() else {
                            return Err(EngineError::Invalid(
                                "unexpected model variant".to_string(),
                            ));
                        };
                        let max_df = mg.model.dflash_max_depth();
                        let paired_k = spec_k_a.min(spec_k_b).min(max_df).min(15);
                        if use_greedy && paired_k > 0 && mg.model.has_dflash() {
                            let _verify_guard = self.batch_coord.acquire_verify(slot_a);
                            let t_dr = Instant::now();
                            let pairs_a = mg.model.draft_dflash2_slot(slot_a, tok_a, paired_k)?;
                            let pairs_b = mg.model.draft_dflash2_slot(slot_b, tok_b, paired_k)?;
                            let draft_ns = t_dr.elapsed().as_nanos() as u64;
                            if !pairs_a.is_empty() && !pairs_b.is_empty() {
                                let drafts_a: Vec<u32> = pairs_a.iter().map(|&(t, _)| t).collect();
                                let drafts_b: Vec<u32> = pairs_b.iter().map(|&(t, _)| t).collect();
                                let mut ver_a = Vec::with_capacity(1 + drafts_a.len());
                                ver_a.push(tok_a);
                                ver_a.extend_from_slice(&drafts_a);
                                let mut ver_b = Vec::with_capacity(1 + drafts_b.len());
                                ver_b.push(tok_b);
                                ver_b.extend_from_slice(&drafts_b);

                                let t_ver = Instant::now();
                                let seg_outs = mg.model.forward_decode_segments_per_slot(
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
                                    if gt == dt && !banned_a.contains(&gt) {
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
                                    if gt == dt && !banned_b.contains(&gt) {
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
                                mg.model.commit_verified_segment(slot_a, 0, 1 + acc_a)?;
                                mg.model
                                    .commit_verified_segment(slot_b, ver_a.len(), 1 + acc_b)?;
                                let commit_ns = t_cm.elapsed().as_nanos() as u64;

                                mg.seq_trackers[slot_a]
                                    .tokens
                                    .extend_from_slice(&ver_a[..1 + acc_a]);
                                mg.seq_trackers[slot_a].abl4_hash = abl4_h;
                                mg.seq_trackers[slot_a].adapter_hash = adapter_h;
                                mg.seq_trackers[slot_b]
                                    .tokens
                                    .extend_from_slice(&ver_b[..1 + acc_b]);
                                mg.seq_trackers[slot_b].abl4_hash = abl4_h;
                                mg.seq_trackers[slot_b].adapter_hash = adapter_h;

                                mg.b2_batches_executed += 1;
                                mg.mtp_stats.spec_steps += 1;
                                mg.mtp_stats.total_drafts +=
                                    (drafts_a.len() + drafts_b.len()) as u64;
                                mg.mtp_stats.total_accepted += (acc_a + acc_b) as u64;
                                mg.mtp_stats.draft_ns += draft_ns;
                                mg.mtp_stats.verify_ns += verify_ns;
                                mg.mtp_stats.commit_ns += commit_ns;

                                let oa = DecodeStepOut::GreedyBurst {
                                    extra_tokens: extra_a,
                                    next: Box::new(next_a),
                                };
                                let ob = DecodeStepOut::GreedyBurst {
                                    extra_tokens: extra_b,
                                    next: Box::new(next_b),
                                };
                                return Ok((oa, ob));
                            }
                        }

                        let slice_a = [tok_a];
                        let slice_b = [tok_b];
                        let (out_a, out_b) = if use_greedy {
                            let seg_outs = mg.model.forward_decode_segments_per_slot(
                                &[(slot_a, &slice_a), (slot_b, &slice_b)],
                                banned_per_slot,
                                false,
                                true,
                            )?;
                            (
                                DecodeStepOut::Greedy(
                                    seg_outs[0].greedy_tokens[0],
                                    seg_outs[0].greedy_pmax[0],
                                ),
                                DecodeStepOut::Greedy(
                                    seg_outs[1].greedy_tokens[0],
                                    seg_outs[1].greedy_pmax[0],
                                ),
                            )
                        } else {
                            let mut seg_outs = mg.model.forward_decode_segments(
                                &[(slot_a, &slice_a), (slot_b, &slice_b)],
                                &[],
                                true,
                                true,
                            )?;
                            let ob = DecodeStepOut::Full(
                                seg_outs.remove(1).full_logits.unwrap_or_default(),
                            );
                            let oa = DecodeStepOut::Full(
                                seg_outs.remove(0).full_logits.unwrap_or_default(),
                            );
                            (oa, ob)
                        };
                        mg.seq_trackers[slot_a].tokens.push(tok_a);
                        mg.seq_trackers[slot_a].abl4_hash = abl4_h;
                        mg.seq_trackers[slot_a].adapter_hash = adapter_h;
                        mg.seq_trackers[slot_b].tokens.push(tok_b);
                        mg.seq_trackers[slot_b].abl4_hash = abl4_h;
                        mg.seq_trackers[slot_b].adapter_hash = adapter_h;
                        mg.b2_batches_executed += 1;
                        Ok((out_a, out_b))
                    })(
                    );
                    match call_res {
                        Ok((out_a, out_b)) => {
                            inner.ngram_index.push(tok_a);
                            inner.ngram_index.push(tok_b);
                            if inner.last_ram_poll.elapsed() >= RAM_POLL_INTERVAL {
                                if let Err(e) = inner.poll_ram_budget() {
                                    inner.ram_watch_errors.fetch_add(1, Ordering::AcqRel);
                                    log_warn("ram", &format!("ram budget poll error: {e}"));
                                }
                                inner.update_vram_peak();
                            }
                            Ok((out_a, out_b))
                        }
                        Err(e) => Err(e),
                    }
                }
            }
        };

        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        match res {
            Ok((out_a, out_b)) => {
                {
                    let mut st = self.batch_coord.state.lock().unwrap();
                    st.in_flight[slot_b] = false;
                    st.completed[slot_b] = Some(Ok(out_b));
                    self.batch_coord.cv.notify_all();
                }
                Ok((out_a, elapsed_ms))
            }
            Err(e) => {
                let msg = e.to_string();
                {
                    let mut st = self.batch_coord.state.lock().unwrap();
                    st.in_flight[slot_b] = false;
                    st.completed[slot_b] = Some(Err(msg));
                    self.batch_coord.cv.notify_all();
                }
                Err(e)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn maybe_preempt_bg_slot_mg<'a>(
        &'a self,
        priority: RequestPriority,
        capture_trace: bool,
        allow_bg_batch_2: bool,
        slot_lease: &mut Option<SeqSlotLease<'a>>,
        synced_tokens: &[u32],
        image_slices: &[&[u8]],
        req_image_hashes: &[(usize, usize, [u8; 32])],
    ) -> Result<(), EngineError> {
        if priority != RequestPriority::Background || capture_trace {
            return Ok(());
        }
        if !self.gate.should_yield(priority) && !self.batch_coord.interactive_waiting() {
            return Ok(());
        }
        let old_slot = slot_lease
            .as_ref()
            .ok_or_else(|| EngineError::Invalid("missing seq slot lease".to_string()))?
            .slot;
        {
            let _lease = self.gate.acquire(RequestPriority::Interactive);
            let mut guard = self.inner.lock().unwrap();
            let inner = &mut *guard;
            inner.bind_ctx()?;
            if let Some(LoadedModel::MuseGlimmer(mg)) = inner.loaded_mut()
                && mg.model.seq_len(old_slot) > 0
            {
                mg.model.reset_seq(old_slot)?;
                mg.seq_trackers[old_slot] = Mistral5SeqTracker::default();
            }
        }
        *slot_lease = None;
        self.gate.wait_until_no_interactive();
        self.batch_coord.wait_while_interactive();

        let new_lease = self.batch_coord.acquire_slot(priority, allow_bg_batch_2);
        let new_slot = new_lease.slot;
        *slot_lease = Some(new_lease);

        let need_resync = {
            let guard = self.inner.lock().unwrap();
            if let Some(LoadedModel::MuseGlimmer(mg)) = guard.loaded_ref() {
                mg.seq_trackers[new_slot].abl4_hash != guard.abl4_hash
                    || mg.seq_trackers[new_slot].adapter_hash != guard.adapter_hash
                    || mg.seq_trackers[new_slot].tokens != synced_tokens
                    || !image_hashes_match_prefix(
                        &mg.seq_trackers[new_slot].image_hashes,
                        req_image_hashes,
                        synced_tokens.len(),
                    )
            } else {
                false
            }
        };
        if need_resync && !synced_tokens.is_empty() {
            {
                let _lease = self.gate.acquire(priority);
                let mut guard = self.inner.lock().unwrap();
                let inner = &mut *guard;
                inner.bind_ctx()?;
                let abl4_h = inner.abl4_hash;
                let adapter_h = inner.adapter_hash;
                if let Some(LoadedModel::MuseGlimmer(mg)) = inner.loaded_mut() {
                    mg.model.reset_seq(new_slot)?;
                    mg.seq_trackers[new_slot] = Mistral5SeqTracker {
                        tokens: Vec::new(),
                        abl4_hash: abl4_h,
                        adapter_hash: adapter_h,
                        image_hashes: Vec::new(),
                    };
                }
            }
            let mut pos = 0usize;
            while pos < synced_tokens.len() {
                let raw_end = (pos + MISTRAL5_CHUNK_TOKENS).min(synced_tokens.len());
                let end = extend_glimmer_chunk_past_images(raw_end, req_image_hashes)
                    .min(synced_tokens.len());
                let slice = &synced_tokens[pos..end];
                let chunk_imgs: Vec<&[u8]> = req_image_hashes
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, &(s, e, _))| {
                        if s >= pos && e <= end {
                            image_slices.get(idx).copied()
                        } else {
                            None
                        }
                    })
                    .collect();
                let _lease = self.gate.acquire(priority);
                let mut guard = self.inner.lock().unwrap();
                let inner = &mut *guard;
                inner.bind_ctx()?;
                let abl4_h = inner.abl4_hash;
                let adapter_h = inner.adapter_hash;
                let tap = EagerDebugTap::disabled();
                if let Some(LoadedModel::MuseGlimmer(mg)) = inner.loaded_mut() {
                    let _ =
                        mg.model
                            .prefill_tokens(new_slot, slice, &chunk_imgs, &[], false, &tap)?;
                    mg.seq_trackers[new_slot].tokens.extend_from_slice(slice);
                    mg.seq_trackers[new_slot].abl4_hash = abl4_h;
                    mg.seq_trackers[new_slot].adapter_hash = adapter_h;
                    mg.seq_trackers[new_slot].image_hashes = req_image_hashes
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
    fn run_generation_muse_glimmer<A, M, F>(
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
        let image_slices: Vec<&[u8]> = images.iter().map(|img| img.bytes.as_slice()).collect();
        let (
            loop_mode,
            spec_depth,
            use_mtp,
            allow_bg_batch_2,
            start_mtp_acc,
            start_mtp_drafts,
            start_b2,
        ) = {
            let guard = self.inner.lock().unwrap();
            let (max_df, ma, md, b2) =
                if let Some(LoadedModel::MuseGlimmer(mg)) = guard.loaded_ref() {
                    if !images.is_empty() && !mg.model.has_vision() {
                        return Err(EngineError::Invalid(
                            "active model does not have a vision encoder".to_string(),
                        ));
                    }
                    (
                        mg.model.dflash_max_depth(),
                        mg.mtp_stats.total_accepted,
                        mg.mtp_stats.total_drafts,
                        mg.b2_batches_executed,
                    )
                } else {
                    (0, 0, 0, 0)
                };
            let eff_spec = if guard.policy.use_mtp && guard.policy.spec_depth > 0 {
                if guard.policy.spec_depth == 3 && max_df > 3 {
                    max_df
                } else {
                    guard.policy.spec_depth.min(max_df)
                }
            } else {
                0
            };
            (
                guard.policy.loop_breaker,
                eff_spec,
                guard.policy.use_mtp,
                guard.policy.allow_bg_batch_2,
                ma,
                md,
                b2,
            )
        };

        let mut slot_lease = Some(self.batch_coord.acquire_slot(priority, allow_bg_batch_2));
        let mut seq_slot = slot_lease.as_ref().unwrap().slot;

        let mut generated = Vec::with_capacity(max_new_tokens);
        let mut context_tokens = prompt_tokens.to_vec();
        let mut loop_breaker = ConservativeLoopBreaker::new(loop_mode);
        let mut active_sampling = sampling;
        let mut hit_max_tokens = false;
        let mut captured_trace: Option<CapturedTrace> = None;
        let mut pre_sampled: Option<(u32, f32)> = None;

        let t_prefill_start = Instant::now();
        let mut last_logits: Vec<f32> = Vec::new();
        let (matched_len, req_image_hashes) = {
            self.sleep_gate.wait_while_sleeping();
            let _lease = self.gate.acquire(priority);
            let mut guard = self.inner.lock().unwrap();
            let inner = &mut *guard;
            inner.bind_ctx()?;
            let abl4_h = inner.abl4_hash;
            let adapter_h = inner.adapter_hash;
            let tap_enabled = inner.debug_taps.enabled;
            let other_busy = self.batch_coord.other_slot_busy(seq_slot);
            let Some(LoadedModel::MuseGlimmer(mg)) = inner.loaded_mut() else {
                return Err(EngineError::Invalid("unexpected model variant".to_string()));
            };
            let req_imgs = compute_glimmer_prompt_image_hashes(&mg.model, prompt_tokens, images);
            let max_reuse = prompt_tokens.len().saturating_sub(1);

            let matched = if !capture_trace && !tap_enabled && max_reuse > 0 {
                let mut lcp_self = 0usize;
                if mg.seq_trackers[seq_slot].abl4_hash == abl4_h
                    && mg.seq_trackers[seq_slot].adapter_hash == adapter_h
                {
                    let raw = longest_common_token_prefix(
                        &mg.seq_trackers[seq_slot].tokens,
                        prompt_tokens,
                        max_reuse.min(mg.model.seq_len(seq_slot)),
                    );
                    let clamped = clamp_glimmer_prefix_outside_images(raw, &req_imgs);
                    if clamped > 0
                        && clamped >= mg.model.near_kv_base_pos(seq_slot)
                        && image_hashes_match_prefix(
                            &mg.seq_trackers[seq_slot].image_hashes,
                            &req_imgs,
                            clamped,
                        )
                    {
                        lcp_self = clamped;
                    }
                }

                let mut lcp_other = 0usize;
                let other_slot = 1 - seq_slot;
                if !other_busy
                    && mg.seq_trackers[other_slot].abl4_hash == abl4_h
                    && mg.seq_trackers[other_slot].adapter_hash == adapter_h
                {
                    let raw = longest_common_token_prefix(
                        &mg.seq_trackers[other_slot].tokens,
                        prompt_tokens,
                        max_reuse.min(mg.model.seq_len(other_slot)),
                    );
                    let clamped = clamp_glimmer_prefix_outside_images(raw, &req_imgs);
                    if clamped > 0
                        && clamped >= mg.model.near_kv_base_pos(other_slot)
                        && image_hashes_match_prefix(
                            &mg.seq_trackers[other_slot].image_hashes,
                            &req_imgs,
                            clamped,
                        )
                    {
                        lcp_other = clamped;
                    }
                }

                if lcp_other > lcp_self
                    && lcp_other > 0
                    && mg
                        .model
                        .copy_seq_prefix(other_slot, seq_slot, lcp_other)
                        .is_ok()
                {
                    mg.seq_trackers[seq_slot] = Mistral5SeqTracker {
                        tokens: prompt_tokens[..lcp_other].to_vec(),
                        abl4_hash: abl4_h,
                        adapter_hash: adapter_h,
                        image_hashes: req_imgs
                            .iter()
                            .copied()
                            .filter(|&(s, _, _)| s < lcp_other)
                            .collect(),
                    };
                    lcp_other
                } else if lcp_self > 0 && mg.model.truncate_seq(seq_slot, lcp_self).is_ok() {
                    mg.seq_trackers[seq_slot].tokens.truncate(lcp_self);
                    mg.seq_trackers[seq_slot]
                        .image_hashes
                        .retain(|&(s, _, _)| s < lcp_self);
                    lcp_self
                } else {
                    mg.model.reset_seq(seq_slot)?;
                    mg.seq_trackers[seq_slot] = Mistral5SeqTracker {
                        tokens: Vec::new(),
                        abl4_hash: abl4_h,
                        adapter_hash: adapter_h,
                        image_hashes: Vec::new(),
                    };
                    0
                }
            } else {
                mg.model.reset_seq(seq_slot)?;
                mg.seq_trackers[seq_slot] = Mistral5SeqTracker {
                    tokens: Vec::new(),
                    abl4_hash: abl4_h,
                    adapter_hash: adapter_h,
                    image_hashes: Vec::new(),
                };
                0
            };
            (matched, req_imgs)
        };

        if matched_len < prompt_tokens.len() {
            let mut cursor = matched_len;
            let chunk_size = if priority == RequestPriority::Background && !capture_trace {
                MISTRAL5_CHUNK_TOKENS
            } else if cancel.is_some() && !capture_trace {
                2048
            } else {
                prompt_tokens.len() - cursor
            };
            let mut last_mg_prefill_log = Instant::now();

            while cursor < prompt_tokens.len() {
                if is_cancelled(cancel) {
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
                if self.pending_vram.lock().unwrap().is_some() {
                    let mut protected = [false; 2];
                    {
                        let st = self.batch_coord.state.lock().unwrap();
                        for (s, p) in protected.iter_mut().enumerate() {
                            *p = st.slot_owners[s].is_some();
                        }
                    }
                    protected[seq_slot] = true;
                    let _lease = self.gate.acquire(priority);
                    let mut guard = self.inner.lock().unwrap();
                    guard.apply_pending_vram_pressure(
                        protected,
                        &self.pending_vram,
                        &self.vram_shrunk_bytes,
                    );
                }
                self.maybe_preempt_bg_slot_mg(
                    priority,
                    capture_trace,
                    allow_bg_batch_2,
                    &mut slot_lease,
                    &prompt_tokens[..cursor],
                    &image_slices,
                    &req_image_hashes,
                )?;
                seq_slot = slot_lease.as_ref().unwrap().slot;
                let raw_end = (cursor + chunk_size).min(prompt_tokens.len());
                let end = extend_glimmer_chunk_past_images(raw_end, &req_image_hashes)
                    .min(prompt_tokens.len());
                let is_last = end == prompt_tokens.len();
                let slice = &prompt_tokens[cursor..end];
                let chunk_imgs: Vec<&[u8]> = req_image_hashes
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, &(s, e, _))| {
                        if s >= cursor && e <= end {
                            image_slices.get(idx).copied()
                        } else {
                            None
                        }
                    })
                    .collect();

                let _lease = self.gate.acquire(priority);
                let mut guard = self.inner.lock().unwrap();
                let inner = &mut *guard;
                inner.bind_ctx()?;
                let tap_enabled = inner.debug_taps.enabled;
                let tap = if is_last {
                    inner.build_tap(capture_trace)
                } else {
                    EagerDebugTap::disabled()
                };
                let abl4_h = inner.abl4_hash;
                let adapter_h = inner.adapter_hash;
                let prefill_gpu_greedy = is_last
                    && !is_mask_active()
                    && active_sampling.temperature <= 0.0
                    && !active_sampling.has_penalties()
                    && active_sampling.banned_tokens.is_empty()
                    && !capture_trace
                    && !tap_enabled
                    && persistent_banned_tokens.len() <= 16;
                let want_logits = is_last && !prefill_gpu_greedy;

                let pf_out = {
                    let Some(LoadedModel::MuseGlimmer(mg)) = inner.loaded_mut() else {
                        return Err(EngineError::Invalid("unexpected model variant".to_string()));
                    };
                    let out = mg.model.prefill_tokens(
                        seq_slot,
                        slice,
                        &chunk_imgs,
                        if prefill_gpu_greedy {
                            persistent_banned_tokens
                        } else {
                            &[]
                        },
                        want_logits,
                        &tap,
                    )?;
                    mg.seq_trackers[seq_slot].tokens.extend_from_slice(slice);
                    mg.seq_trackers[seq_slot].abl4_hash = abl4_h;
                    mg.seq_trackers[seq_slot].adapter_hash = adapter_h;
                    mg.seq_trackers[seq_slot].image_hashes = req_image_hashes
                        .iter()
                        .copied()
                        .filter(|&(s, _, _)| s < end)
                        .collect();
                    out
                };

                for &tok in slice {
                    inner.ngram_index.push(tok);
                }
                if is_last {
                    if let Some(tr) = pf_out.trace {
                        captured_trace = Some(tr);
                    }
                    if prefill_gpu_greedy {
                        pre_sampled = Some((pf_out.greedy_token, pf_out.greedy_pmax));
                    } else {
                        last_logits = pf_out.logits.unwrap_or_default();
                    }
                }
                if inner.last_ram_poll.elapsed() >= RAM_POLL_INTERVAL
                    && let Err(e) = inner.poll_ram_budget()
                {
                    inner.ram_watch_errors.fetch_add(1, Ordering::AcqRel);
                    log_warn("ram", &format!("ram budget poll error: {e}"));
                }
                inner.update_vram_peak();
                cursor = end;
                let done_new = cursor.saturating_sub(matched_len);
                let total_new = prompt_tokens.len().saturating_sub(matched_len);
                if total_new > 0 {
                    let secs = t_prefill_start.elapsed().as_secs_f64().max(1e-6);
                    let tok_s = done_new as f64 / secs;
                    if let Some(cb) = on_prefill_progress.as_deref_mut() {
                        cb(done_new as u32, total_new as u32, tok_s);
                    }
                    if (is_last && total_new >= 512)
                        || (cursor < prompt_tokens.len()
                            && last_mg_prefill_log.elapsed() >= Duration::from_millis(1500))
                    {
                        log_info(
                            "prefill",
                            &format!(
                                "done={done_new}/{total_new} tok_s={tok_s:.1} elapsed_s={secs:.2}"
                            ),
                        );
                        last_mg_prefill_log = Instant::now();
                    }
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
            let mut req_utility_gate = CascadeUtilityGate {
                min_utility_ratio: 0.60,
                ..CascadeUtilityGate::default()
            };
            let mut req_ema_d1 = {
                let guard = self.inner.lock().unwrap();
                if let Some(LoadedModel::MuseGlimmer(mg)) = guard.loaded_ref()
                    && mg.ema_decode1_ms > 0.0
                {
                    mg.ema_decode1_ms
                } else {
                    0.0f64
                }
            };
            if !self.batch_coord.other_slot_busy(seq_slot) {
                let mut guard = self.inner.lock().unwrap();
                guard.utility_gate = req_utility_gate;
            }

            loop {
                self.sleep_gate.wait_while_sleeping();
                if is_cancelled(cancel) {
                    break;
                }
                if self.pending_vram.lock().unwrap().is_some() {
                    let mut protected = [false; 2];
                    {
                        let st = self.batch_coord.state.lock().unwrap();
                        for (s, p) in protected.iter_mut().enumerate() {
                            *p = st.slot_owners[s].is_some();
                        }
                    }
                    protected[seq_slot] = true;
                    let _lease = self.gate.acquire(priority);
                    let mut guard = self.inner.lock().unwrap();
                    guard.apply_pending_vram_pressure(
                        protected,
                        &self.pending_vram,
                        &self.vram_shrunk_bytes,
                    );
                }
                if generated.len() >= max_new_tokens {
                    hit_max_tokens = true;
                    break;
                }
                self.maybe_preempt_bg_slot_mg(
                    priority,
                    capture_trace,
                    allow_bg_batch_2,
                    &mut slot_lease,
                    &context_tokens,
                    &image_slices,
                    &req_image_hashes,
                )?;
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

                let loop_action = loop_breaker.observe_generated(tok_0, p_max_0, false);
                if loop_action != LoopAction::None {
                    let mut inner = self.inner.lock().unwrap();
                    inner.loop_breaker_events += 1;
                    if let LoopAction::NudgeBanToken(ban) = loop_action {
                        active_sampling.banned_tokens.push(ban);
                    }
                }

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
                let step_idx = generated.len() - 1;
                match on_token(StepTokenInfo {
                    step: step_idx,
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
                        let _lease = self.gate.acquire(priority);
                        let mut guard = self.inner.lock().unwrap();
                        let inner = &mut *guard;
                        inner.bind_ctx()?;
                        let abl4_h = inner.abl4_hash;
                        let adapter_h = inner.adapter_hash;
                        let tap = EagerDebugTap::disabled();
                        let Some(LoadedModel::MuseGlimmer(mg)) = inner.loaded_mut() else {
                            return Err(EngineError::Invalid(
                                "unexpected model variant".to_string(),
                            ));
                        };
                        let trunc_ok = keep_target >= mg.model.near_kv_base_pos(seq_slot)
                            && mg.model.truncate_seq(seq_slot, keep_target).is_ok();
                        let pf = if trunc_ok && !inject_tokens.is_empty() {
                            mg.model.prefill_tokens(
                                seq_slot,
                                &inject_tokens,
                                &[],
                                &[],
                                true,
                                &tap,
                            )?
                        } else {
                            mg.model.reset_seq(seq_slot)?;
                            mg.model.prefill_tokens(
                                seq_slot,
                                &context_tokens,
                                &image_slices,
                                &[],
                                true,
                                &tap,
                            )?
                        };
                        mg.seq_trackers[seq_slot] = Mistral5SeqTracker {
                            tokens: context_tokens.clone(),
                            abl4_hash: abl4_h,
                            adapter_hash: adapter_h,
                            image_hashes: req_image_hashes.clone(),
                        };
                        last_logits = pf.logits.unwrap_or_default();
                        continue;
                    }
                    TokenStepDecision::Continue => {}
                }
                if generated.len() >= max_new_tokens {
                    hit_max_tokens = true;
                    break;
                }

                let remaining = max_new_tokens - generated.len();
                let mask_active_now = is_mask_active();
                let (tap_enabled, can_spec, want_draft) = {
                    let guard = self.inner.lock().unwrap();
                    let tap_en = guard.debug_taps.enabled;
                    let has_df = if let Some(LoadedModel::MuseGlimmer(mg)) = guard.loaded_ref() {
                        mg.model.has_dflash()
                    } else {
                        false
                    };
                    let can_spec = use_mtp
                        && spec_depth > 0
                        && has_df
                        && remaining > 0
                        && !mask_active_now
                        && !active_sampling.has_penalties()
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
                    let want_greedy = !mask_active_now
                        && active_sampling.temperature <= 0.0
                        && !active_sampling.has_penalties()
                        && active_sampling.banned_tokens.is_empty()
                        && !capture_trace
                        && !tap_enabled
                        && persistent_banned_tokens.len() <= 16;
                    let paired_spec_k = if want_greedy
                        && allow_paired_spec
                        && use_mtp
                        && spec_depth > 0
                        && remaining >= 2
                    {
                        spec_depth.min(remaining.saturating_sub(1)).min(15)
                    } else {
                        0
                    };
                    let (step_out, d1_ms) = self.decode_step_muse_glimmer(
                        seq_slot,
                        tok_0,
                        priority,
                        allow_bg_batch_2,
                        tap_enabled,
                        want_greedy,
                        paired_spec_k,
                        persistent_banned_tokens,
                    )?;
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
                                let d_action = loop_breaker.observe_generated(dtok, dpmax, false);
                                if d_action != LoopAction::None {
                                    let mut inner = self.inner.lock().unwrap();
                                    inner.loop_breaker_events += 1;
                                    if let LoopAction::NudgeBanToken(ban) = d_action {
                                        active_sampling.banned_tokens.push(ban);
                                    }
                                }
                                generated.push(dtok);
                                context_tokens.push(dtok);
                                let step_i = generated.len() - 1;
                                match on_token(StepTokenInfo {
                                    step: step_i,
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
                                        context_tokens.extend_from_slice(&inject_tokens);
                                        generated.extend_from_slice(&inject_tokens);
                                        pre_sampled = None;
                                        let _lease = self.gate.acquire(priority);
                                        let mut guard = self.inner.lock().unwrap();
                                        let inner = &mut *guard;
                                        inner.bind_ctx()?;
                                        let abl4_h = inner.abl4_hash;
                                        let adapter_h = inner.adapter_hash;
                                        let tap = EagerDebugTap::disabled();
                                        let Some(LoadedModel::MuseGlimmer(mg)) = inner.loaded_mut()
                                        else {
                                            return Err(EngineError::Invalid(
                                                "unexpected model variant".to_string(),
                                            ));
                                        };
                                        mg.model.reset_seq(seq_slot)?;
                                        let pf = mg.model.prefill_tokens(
                                            seq_slot,
                                            &context_tokens,
                                            &image_slices,
                                            &[],
                                            true,
                                            &tap,
                                        )?;
                                        mg.seq_trackers[seq_slot] = Mistral5SeqTracker {
                                            tokens: context_tokens.clone(),
                                            abl4_hash: abl4_h,
                                            adapter_hash: adapter_h,
                                            image_hashes: req_image_hashes.clone(),
                                        };
                                        last_logits = pf.logits.unwrap_or_default();
                                        did_rollback = true;
                                        break;
                                    }
                                    TokenStepDecision::Continue => {}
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
                        let mut guard = self.inner.lock().unwrap();
                        if can_spec {
                            req_utility_gate.record_k0_step();
                            guard.utility_gate = req_utility_gate;
                        }
                        if let Some(LoadedModel::MuseGlimmer(mg)) = guard.loaded_mut() {
                            mg.mtp_stats.k0_steps += 1;
                            mg.mtp_stats.single_decode_ns += sd_ns;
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
                let use_gpu_greedy_verify = !is_mask_active()
                    && active_sampling.temperature <= 0.0
                    && !active_sampling.has_penalties()
                    && active_sampling.banned_tokens.is_empty()
                    && persistent_banned_tokens.len() <= 16;
                let max_k = spec_depth.min(remaining).min(15);
                let t_dr = Instant::now();
                let draft_pairs = {
                    let _lease = self.gate.acquire(priority);
                    let mut guard = self.inner.lock().unwrap();
                    let inner = &mut *guard;
                    inner.bind_ctx()?;
                    let Some(LoadedModel::MuseGlimmer(mg)) = inner.loaded_mut() else {
                        return Err(EngineError::Invalid("unexpected model variant".to_string()));
                    };
                    mg.model.draft_dflash2_slot(seq_slot, tok_0, max_k)?
                };
                let draft_ns = t_dr.elapsed().as_nanos() as u64;

                if draft_pairs.is_empty() {
                    let want_greedy = !is_mask_active()
                        && active_sampling.temperature <= 0.0
                        && !active_sampling.has_penalties()
                        && active_sampling.banned_tokens.is_empty()
                        && persistent_banned_tokens.len() <= 16;
                    let _lease = self.gate.acquire(priority);
                    let (step_out, d1_ms) = self.exec_single_decode_mg(
                        seq_slot,
                        tok_0,
                        want_greedy,
                        persistent_banned_tokens,
                    )?;
                    if d1_ms > 0.0 {
                        req_ema_d1 = if req_ema_d1 <= 0.0 {
                            d1_ms
                        } else {
                            0.85 * req_ema_d1 + 0.15 * d1_ms
                        };
                    }
                    {
                        let mut guard = self.inner.lock().unwrap();
                        req_utility_gate.record_k0_step();
                        guard.utility_gate = req_utility_gate;
                    }
                    match step_out {
                        DecodeStepOut::Greedy(tok, p_max) => {
                            pre_sampled = Some((tok, p_max));
                            last_logits.clear();
                        }
                        DecodeStepOut::Full(logits) => {
                            last_logits = logits;
                        }
                        DecodeStepOut::GreedyBurst { .. } => {}
                    }
                    continue;
                }

                let drafts: Vec<u32> = draft_pairs.iter().map(|&(t, _)| t).collect();
                let mut verify_tokens = Vec::with_capacity(1 + drafts.len());
                verify_tokens.push(tok_0);
                verify_tokens.extend_from_slice(&drafts);

                let _verify_guard = self.batch_coord.acquire_verify(seq_slot);
                let vocab_size = self.model_config.vocab_size;
                let t_ver = Instant::now();
                let verify_ns: u64;
                let mut sample_ns = 0u64;
                let (seg_res_opt, stoch_sampled, stoch_bonus_logits) = if use_gpu_greedy_verify {
                    let seg_res = {
                        let _lease = self.gate.acquire(priority);
                        let mut guard = self.inner.lock().unwrap();
                        let inner = &mut *guard;
                        inner.bind_ctx()?;
                        let Some(LoadedModel::MuseGlimmer(mg)) = inner.loaded_mut() else {
                            return Err(EngineError::Invalid(
                                "unexpected model variant".to_string(),
                            ));
                        };
                        let mut outs = mg.model.forward_decode_segments(
                            &[(seq_slot, verify_tokens.as_slice())],
                            persistent_banned_tokens,
                            false,
                            false,
                        )?;
                        outs.remove(0)
                    };
                    verify_ns = t_ver.elapsed().as_nanos() as u64;
                    (Some(seg_res), Vec::new(), Vec::new())
                } else {
                    let _lease = self.gate.acquire(priority);
                    let mut guard = self.inner.lock().unwrap();
                    let inner = &mut *guard;
                    inner.bind_ctx()?;
                    let burst_stop = inner.paired_burst_stop_tokens.clone();
                    let Some(LoadedModel::MuseGlimmer(mg)) = inner.loaded_mut() else {
                        return Err(EngineError::Invalid("unexpected model variant".to_string()));
                    };
                    let all_pinned = mg
                        .model
                        .forward_decode_single_pinned_logits(seq_slot, verify_tokens.as_slice())?;
                    verify_ns = t_ver.elapsed().as_nanos() as u64;
                    let t_s0 = Instant::now();
                    let mut sampled: Vec<(u32, f32)> = Vec::with_capacity(drafts.len());
                    let mut all_matched = true;
                    let base_gen = generated.len() as u64;
                    for (idx, &draft_tok) in drafts.iter().enumerate() {
                        let row = &mut all_pinned[idx * vocab_size..(idx + 1) * vocab_size];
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
                            base_gen + idx as u64,
                        )?;
                        active_sampling.banned_tokens.clear();
                        sampled.push(pair);
                        if pair.0 != draft_tok || burst_stop.contains(&draft_tok) {
                            all_matched = false;
                            break;
                        }
                    }
                    let bonus = if all_matched {
                        all_pinned[drafts.len() * vocab_size..(drafts.len() + 1) * vocab_size]
                            .to_vec()
                    } else {
                        Vec::new()
                    };
                    sample_ns = t_s0.elapsed().as_nanos() as u64;
                    (None, sampled, bonus)
                };

                let mut accepted_drafts = 0usize;
                let mut stopped = false;
                let mut need_fresh_logits_for_tail = false;
                let mut pending_rollback: Option<(usize, Vec<u32>)> = None;

                let t_samp = Instant::now();
                for (idx, &draft_tok) in drafts.iter().enumerate() {
                    let (target, p_max) = if let Some(ref seg_res) = seg_res_opt {
                        if !is_mask_active() && active_sampling.banned_tokens.is_empty() {
                            (seg_res.greedy_tokens[idx], seg_res.greedy_pmax[idx])
                        } else {
                            need_fresh_logits_for_tail = true;
                            break;
                        }
                    } else if let Some(&pair) = stoch_sampled.get(idx) {
                        if is_mask_active() || !active_sampling.banned_tokens.is_empty() {
                            need_fresh_logits_for_tail = true;
                            break;
                        }
                        pair
                    } else {
                        need_fresh_logits_for_tail = true;
                        break;
                    };

                    if target == draft_tok {
                        accepted_drafts += 1;
                        let la = loop_breaker.observe_generated(draft_tok, p_max, false);
                        if la != LoopAction::None {
                            let mut inner = self.inner.lock().unwrap();
                            inner.loop_breaker_events += 1;
                            if let LoopAction::NudgeBanToken(ban) = la {
                                active_sampling.banned_tokens.push(ban);
                            }
                        }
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
                sample_ns += t_samp.elapsed().as_nanos() as u64;

                if !stopped
                    && pending_rollback.is_none()
                    && !need_fresh_logits_for_tail
                    && accepted_drafts == drafts.len()
                    && use_gpu_greedy_verify
                    && (is_mask_active() || !active_sampling.banned_tokens.is_empty())
                {
                    need_fresh_logits_for_tail = true;
                }

                let cur_logits = {
                    let _lease = self.gate.acquire(priority);
                    let mut guard = self.inner.lock().unwrap();
                    let inner = &mut *guard;
                    inner.bind_ctx()?;
                    let abl4_h = inner.abl4_hash;
                    let adapter_h = inner.adapter_hash;
                    let Some(LoadedModel::MuseGlimmer(mg)) = inner.loaded_mut() else {
                        return Err(EngineError::Invalid("unexpected model variant".to_string()));
                    };

                    let t_cm = Instant::now();
                    let next_logits = if need_fresh_logits_for_tail {
                        if accepted_drafts > 0 {
                            mg.model
                                .commit_verified_segment(seq_slot, 0, accepted_drafts)?;
                        }
                        let mut buf = std::mem::take(&mut last_logits);
                        mg.model.decode_one_logits_into(
                            seq_slot,
                            verify_tokens[accepted_drafts],
                            &mut buf,
                        )?;
                        buf
                    } else {
                        mg.model
                            .commit_verified_segment(seq_slot, 0, 1 + accepted_drafts)?;
                        if stopped || pending_rollback.is_some() || accepted_drafts < drafts.len() {
                            Vec::new()
                        } else if let Some(ref seg_res) = seg_res_opt {
                            pre_sampled = Some((
                                seg_res.greedy_tokens[accepted_drafts],
                                seg_res.greedy_pmax[accepted_drafts],
                            ));
                            Vec::new()
                        } else {
                            stoch_bonus_logits
                        }
                    };
                    let commit_ns = t_cm.elapsed().as_nanos() as u64;

                    let accepted_slice = &verify_tokens[..=accepted_drafts];
                    mg.seq_trackers[seq_slot]
                        .tokens
                        .extend_from_slice(accepted_slice);
                    mg.seq_trackers[seq_slot].abl4_hash = abl4_h;
                    mg.seq_trackers[seq_slot].adapter_hash = adapter_h;

                    mg.mtp_stats.spec_steps += 1;
                    mg.mtp_stats.total_drafts += drafts.len() as u64;
                    mg.mtp_stats.total_accepted += accepted_drafts as u64;
                    if accepted_drafts == drafts.len() {
                        mg.mtp_stats.full_accepts += 1;
                    } else {
                        mg.mtp_stats.partial_replays += 1;
                    }
                    mg.mtp_stats.draft_ns += draft_ns;
                    mg.mtp_stats.verify_ns += verify_ns;
                    mg.mtp_stats.commit_ns += commit_ns;
                    mg.mtp_stats.sample_ns += sample_ns;

                    for &tok in accepted_slice {
                        inner.ngram_index.push(tok);
                    }
                    if inner.last_ram_poll.elapsed() >= RAM_POLL_INTERVAL {
                        if let Err(e) = inner.poll_ram_budget() {
                            inner.ram_watch_errors.fetch_add(1, Ordering::AcqRel);
                            log_warn("ram", &format!("ram budget poll error: {e}"));
                        }
                        inner.update_vram_peak();
                    }
                    next_logits
                };
                drop(_verify_guard);

                let total_step_ms = spec_t0.elapsed().as_secs_f64() * 1000.0;
                {
                    let mut guard = self.inner.lock().unwrap();
                    req_utility_gate.record(
                        (1 + accepted_drafts) as f64,
                        total_step_ms,
                        req_ema_d1,
                    );
                    guard.utility_gate = req_utility_gate;
                }

                last_logits = cur_logits;
                if let Some((rollback_tokens, inject_tokens)) = pending_rollback {
                    let rb = rollback_tokens.min(generated.len());
                    generated.truncate(generated.len() - rb);
                    context_tokens.truncate(context_tokens.len() - rb);
                    context_tokens.extend_from_slice(&inject_tokens);
                    generated.extend_from_slice(&inject_tokens);
                    pre_sampled = None;
                    let _lease = self.gate.acquire(priority);
                    let mut guard = self.inner.lock().unwrap();
                    let inner = &mut *guard;
                    inner.bind_ctx()?;
                    let abl4_h = inner.abl4_hash;
                    let adapter_h = inner.adapter_hash;
                    let tap = EagerDebugTap::disabled();
                    let Some(LoadedModel::MuseGlimmer(mg)) = inner.loaded_mut() else {
                        return Err(EngineError::Invalid("unexpected model variant".to_string()));
                    };
                    mg.model.reset_seq(seq_slot)?;
                    let pf = mg.model.prefill_tokens(
                        seq_slot,
                        &context_tokens,
                        &image_slices,
                        &[],
                        true,
                        &tap,
                    )?;
                    mg.seq_trackers[seq_slot] = Mistral5SeqTracker {
                        tokens: context_tokens.clone(),
                        abl4_hash: abl4_h,
                        adapter_hash: adapter_h,
                        image_hashes: req_image_hashes.clone(),
                    };
                    last_logits = pf.logits.unwrap_or_default();
                    continue;
                }
                if stopped {
                    break;
                }
            }
            Ok(())
        })();

        let decode_ns = t_decode_start.elapsed().as_nanos() as u64;

        let (mtp_accepted, mtp_drafts, batch_size) = {
            let _lease = self.gate.acquire(RequestPriority::Interactive);
            let mut guard = self.inner.lock().unwrap();
            let inner = &mut *guard;
            if decode_res.is_err()
                && let Some(LoadedModel::MuseGlimmer(mg)) = inner.loaded_mut()
            {
                let _ = mg.model.reset_seq(seq_slot);
                mg.seq_trackers[seq_slot] = Mistral5SeqTracker::default();
            }
            let metrics = if let Some(LoadedModel::MuseGlimmer(mg)) = inner.loaded_ref() {
                let ma = mg.mtp_stats.total_accepted.saturating_sub(start_mtp_acc);
                let md = mg.mtp_stats.total_drafts.saturating_sub(start_mtp_drafts);
                let bs = if mg.b2_batches_executed > start_b2 {
                    2
                } else {
                    1
                };
                (ma, md, bs)
            } else {
                (0, 0, 1)
            };
            let mut protected = [false; 2];
            {
                let st = self.batch_coord.state.lock().unwrap();
                for (s, p) in protected.iter_mut().enumerate() {
                    *p = st.slot_owners[s].is_some();
                }
            }
            protected[seq_slot] = true;
            inner.update_vram_peak();
            inner.apply_pending_vram_pressure(
                protected,
                &self.pending_vram,
                &self.vram_shrunk_bytes,
            );
            let _ = inner.enforce_vram_quota(protected);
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
            expert_hit_pct: 100.0,
            mtp_accepted,
            mtp_drafts,
            batch_size,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn alloc_pages(
        alloc: &mut PagedKvAllocator,
        arena: &mut TwoSidedSuperblockArena,
        nl: usize,
        pages: usize,
    ) -> Vec<Vec<KvPageHandle>> {
        let mut out = vec![Vec::with_capacity(pages); nl];
        for _ in 0..pages {
            for layer_vec in &mut out {
                layer_vec.push(alloc.alloc_page(arena).unwrap());
            }
        }
        out
    }

    #[test]
    fn prefix_cache_eviction_preserves_pinned_pages_and_frees_on_release() {
        let mut arena = TwoSidedSuperblockArena::new(0x1000_0000, 16 << 20, SUPERBLOCK_BYTES);
        let mut alloc = PagedKvAllocator::for_arena(&arena, MIN_KV_PAGE_BYTES).unwrap();
        let mut cache = PrefixKvCache::default();
        let nl = 2usize;
        let page_tokens = 4usize;
        let model = "test-model";
        let adapter = [0u8; 32];
        let abl = [1u8; 32];

        let p1_tokens: Vec<u32> = (0..10).collect();
        let p1_pages = alloc_pages(&mut alloc, &mut arena, nl, 3);
        cache.retain_suffix(
            BlockHash::ROOT,
            0,
            2,
            &p1_tokens,
            page_tokens,
            model,
            &adapter,
            &abl,
            &p1_pages,
            &mut alloc,
        );
        assert_eq!(cache.eligible_len(), 2);
        assert_eq!(cache.dag_len(), 2);
        assert_eq!(alloc.allocated_pages(), 4);

        let probe_short: Vec<u32> = vec![0, 1, 2, 3, 99];
        let (tip_a, matched_a, handles_a) =
            cache.match_and_pin(&probe_short, page_tokens, nl, model, &adapter, &abl);
        assert_ne!(tip_a, BlockHash::ROOT);
        assert_eq!(matched_a, 1);

        cache.evict_all(&mut alloc, &mut arena);
        assert_eq!(cache.eligible_len(), 0);
        assert_eq!(cache.dag_len(), 1);
        assert_eq!(alloc.allocated_pages(), 2);
        assert!(alloc.block_table_from_handles(&handles_a[0]).is_ok());
        assert!(alloc.block_table_from_handles(&handles_a[1]).is_ok());

        cache.evict_all(&mut alloc, &mut arena);
        assert_eq!(cache.dag_len(), 1);
        assert_eq!(alloc.allocated_pages(), 2);

        let (tip_miss, matched_miss, _) =
            cache.match_and_pin(&p1_tokens, page_tokens, nl, model, &adapter, &abl);
        assert_eq!(tip_miss, BlockHash::ROOT);
        assert_eq!(matched_miss, 0);

        let p2_tokens: Vec<u32> = vec![0, 1, 2, 3, 20, 21, 22, 23, 24];
        let p2_pages = alloc_pages(&mut alloc, &mut arena, nl, 3);
        cache.retain_suffix(
            BlockHash::ROOT,
            0,
            2,
            &p2_tokens,
            page_tokens,
            model,
            &adapter,
            &abl,
            &p2_pages,
            &mut alloc,
        );
        assert_eq!(cache.eligible_len(), 2);
        assert_eq!(cache.dag_len(), 2);
        assert_eq!(alloc.allocated_pages(), 4);

        cache.release_pin(tip_a, &mut alloc, &mut arena);
        assert_eq!(cache.dag_len(), 2);
        assert_eq!(alloc.allocated_pages(), 4);

        cache.evict_all(&mut alloc, &mut arena);
        assert_eq!(cache.eligible_len(), 0);
        assert_eq!(cache.dag_len(), 0);
        assert_eq!(alloc.allocated_pages(), 0);
    }

    #[test]
    fn prefix_cache_branching_and_duplicate_retention_refcounts() {
        let mut arena = TwoSidedSuperblockArena::new(0x2000_0000, 16 << 20, SUPERBLOCK_BYTES);
        let mut alloc = PagedKvAllocator::for_arena(&arena, MIN_KV_PAGE_BYTES).unwrap();
        let mut cache = PrefixKvCache::default();
        let nl = 2usize;
        let page_tokens = 4usize;
        let model = "branch-model";
        let adapter = [0u8; 32];
        let abl = [2u8; 32];

        let branch1: Vec<u32> = vec![1, 2, 3, 4, 10, 11, 12, 13, 99];
        let pages1 = alloc_pages(&mut alloc, &mut arena, nl, 3);
        cache.retain_suffix(
            BlockHash::ROOT,
            0,
            2,
            &branch1,
            page_tokens,
            model,
            &adapter,
            &abl,
            &pages1,
            &mut alloc,
        );

        let branch2: Vec<u32> = vec![1, 2, 3, 4, 20, 21, 22, 23, 99];
        let pages2 = alloc_pages(&mut alloc, &mut arena, nl, 3);
        cache.retain_suffix(
            BlockHash::ROOT,
            0,
            2,
            &branch2,
            page_tokens,
            model,
            &adapter,
            &abl,
            &pages2,
            &mut alloc,
        );

        let dup_pages = alloc_pages(&mut alloc, &mut arena, nl, 3);
        cache.retain_suffix(
            BlockHash::ROOT,
            0,
            2,
            &branch1,
            page_tokens,
            model,
            &adapter,
            &abl,
            &dup_pages,
            &mut alloc,
        );

        let ext_branch1: Vec<u32> = vec![1, 2, 3, 4, 10, 11, 12, 13, 30, 31, 32, 33, 99];
        let (tip1, matched1, _) =
            cache.match_and_pin(&ext_branch1, page_tokens, nl, model, &adapter, &abl);
        assert_eq!(matched1, 2);
        let ext_pages = alloc_pages(&mut alloc, &mut arena, nl, 2);
        cache.retain_suffix(
            tip1,
            matched1,
            1,
            &ext_branch1,
            page_tokens,
            model,
            &adapter,
            &abl,
            &ext_pages,
            &mut alloc,
        );
        cache.release_pin(tip1, &mut alloc, &mut arena);

        assert_eq!(cache.eligible_len(), 4);
        assert_eq!(cache.dag_len(), 4);
        assert_eq!(alloc.allocated_pages(), 8);

        let (tip2, matched2, handles2) =
            cache.match_and_pin(&branch2, page_tokens, nl, model, &adapter, &abl);
        assert_eq!(matched2, 2);

        cache.evict_all(&mut alloc, &mut arena);
        assert_eq!(cache.eligible_len(), 0);
        assert_eq!(cache.dag_len(), 2);
        assert_eq!(alloc.allocated_pages(), 4);
        assert!(alloc.block_table_from_handles(&handles2[0]).is_ok());
        assert!(alloc.block_table_from_handles(&handles2[1]).is_ok());

        cache.release_pin(tip2, &mut alloc, &mut arena);
        assert_eq!(cache.dag_len(), 0);
        assert_eq!(alloc.allocated_pages(), 0);
    }

    #[test]
    fn cascade_utility_gate_auto_drops_to_k0_and_ngram4_20mib() {
        let mut gate = CascadeUtilityGate::default();
        assert!(gate.should_draft());
        for _ in 0..32 {
            gate.record(1.0, 2.5, 1.0);
        }
        assert!(!gate.should_draft());
        let interval = gate.probe_interval();
        assert_eq!(interval, 16);
        for _ in 0..(interval - 1) {
            gate.record_k0_step();
            assert!(!gate.should_draft());
        }
        gate.record_k0_step();
        assert!(gate.should_draft());

        gate.record(1.0, 2.5, 1.0);
        assert!(!gate.should_draft());
        for _ in 0..(interval - 1) {
            gate.record_k0_step();
            assert!(!gate.should_draft());
        }
        gate.record_k0_step();
        assert!(gate.should_draft());
        gate.record(2.5, 2.0, 1.0);
        assert!(gate.should_draft());

        let mut idx = Ngram4Index::new(22, 1 << 20);
        for tok in [10u32, 20, 30, 40, 50, 60] {
            idx.push(tok);
        }
        let mut out = Vec::new();
        idx.draft(&[10, 20, 30, 40], 3, &mut out);
        assert_eq!(out, vec![50, 60]);
    }

    #[test]
    fn cascade_utility_gate_reset_and_no_false_shutoff_when_mtp_wins() {
        let mut gate = CascadeUtilityGate::default();
        for _ in 0..64 {
            gate.record(2.3, 26.0, 0.0);
            assert!(gate.should_draft());
        }
        assert!(!gate.has_real_decode1_baseline());

        for step in 0..64 {
            let acc = if step % 7 == 0 { 1.0 } else { 2.4 };
            gate.record(acc, 26.2, 13.5);
            assert!(
                gate.should_draft(),
                "false MTP shutoff at step {step}: ema_acc={} ema_ratio={}",
                gate.ema_accepted,
                gate.ema_verify_cost_ratio
            );
        }
        assert!(gate.has_real_decode1_baseline());

        for _ in 0..48 {
            gate.record(1.75, 19.0, 11.5);
            assert!(gate.should_draft());
        }

        let mut poisoned = CascadeUtilityGate::default();
        for _ in 0..20 {
            poisoned.record(1.0, 28.0, 13.0);
        }
        assert!(!poisoned.should_draft());
        poisoned.reset();
        assert!(poisoned.should_draft());
        assert!(!poisoned.has_real_decode1_baseline());
        poisoned.record(2.0, 25.0, 13.5);
        assert!(poisoned.should_draft());
    }

    #[test]
    fn policy_defaults_and_batch_coordinator_slots() {
        let basalt_pol = PolicyConfig::default_for(PathBuf::from("/path/to/test.basalt"));
        assert_eq!(basalt_pol.kv_dtype, DType::Fp8E4m3);
        assert_eq!(
            basalt_pol.loop_breaker,
            caldera_codec::LoopBreakerMode::Nudge
        );
        assert_eq!(basalt_pol.spec_depth, 3);
        assert!(basalt_pol.use_mtp);
        assert!(basalt_pol.allow_bg_batch_2);

        let st_pol = PolicyConfig::default_for(PathBuf::from("/tmp/qwen.safetensors"));
        assert_eq!(st_pol.loop_breaker, caldera_codec::LoopBreakerMode::Observe);
        assert_eq!(st_pol.spec_depth, 0);
        assert!(!st_pol.use_mtp);

        let coord = BatchCoordinator::new();
        let s_int = coord.acquire_slot(RequestPriority::Interactive, true);
        assert_eq!(s_int.slot, 0);
        assert!(!coord.other_slot_busy(0));
        let s_bg = coord.acquire_slot(RequestPriority::Background, true);
        assert_eq!(s_bg.slot, 1);
        assert!(coord.other_slot_busy(0));
        assert!(coord.other_slot_busy(1));
        drop(s_bg);
        drop(s_int);
    }

    #[test]
    fn batch_coordinator_preempts_two_bg_slots_for_interactive() {
        use std::sync::atomic::AtomicBool;
        let coord = Arc::new(BatchCoordinator::new());
        let bg1_ready = Arc::new(AtomicBool::new(false));
        let bg2_ready = Arc::new(AtomicBool::new(false));
        let int_acquired = Arc::new(AtomicBool::new(false));
        let bg1_yielded = Arc::new(AtomicBool::new(false));

        let c1 = Arc::clone(&coord);
        let r1 = Arc::clone(&bg1_ready);
        let y1 = Arc::clone(&bg1_yielded);
        let t1 = thread::spawn(move || {
            let lease = c1.acquire_slot(RequestPriority::Background, true);
            r1.store(true, Ordering::Release);
            while !c1.interactive_waiting() {
                thread::yield_now();
            }
            y1.store(true, Ordering::Release);
            drop(lease);
            c1.wait_while_interactive();
            let resumed = c1.acquire_slot(RequestPriority::Background, true);
            assert!(resumed.slot <= 1);
            drop(resumed);
        });

        let c2 = Arc::clone(&coord);
        let r2 = Arc::clone(&bg2_ready);
        let ia2 = Arc::clone(&int_acquired);
        let t2 = thread::spawn(move || {
            let lease = c2.acquire_slot(RequestPriority::Background, true);
            r2.store(true, Ordering::Release);
            while !ia2.load(Ordering::Acquire) {
                thread::yield_now();
            }
            drop(lease);
        });

        while !bg1_ready.load(Ordering::Acquire) || !bg2_ready.load(Ordering::Acquire) {
            thread::yield_now();
        }
        let s_int = coord.acquire_slot(RequestPriority::Interactive, true);
        assert!(bg1_yielded.load(Ordering::Acquire));
        int_acquired.store(true, Ordering::Release);
        drop(s_int);

        t1.join().unwrap();
        t2.join().unwrap();
        assert!(!coord.interactive_waiting());
    }

    #[test]
    fn ram_watch_context_bind_and_drop_order_safe() {
        let rt = match CudaRuntime::new(0) {
            Ok(r) => Box::new(r),
            Err(_) => return,
        };
        let rt_ptr = Box::into_raw(rt);
        let err_count = Arc::new(AtomicU64::new(0));
        let ec = Arc::clone(&err_count);
        let addr = rt_ptr as usize;
        let handle = thread::spawn(move || {
            let rt = unsafe { &*(addr as *const CudaRuntime) };
            if rt.bind_current_thread().is_err() {
                ec.fetch_add(1, Ordering::AcqRel);
            }
        });
        handle.join().unwrap();
        assert_eq!(err_count.load(Ordering::Acquire), 0);
        unsafe {
            drop(Box::from_raw(rt_ptr));
        }
    }

    #[test]
    fn tracker_block_hash_uses_tracker_adapters_and_mtp_k0_sync_target() {
        let tokens: Vec<u32> = (0..384).collect();
        let old_abl4 = [0x11u8; 32];
        let old_lora = [0x22u8; 32];
        let new_abl4 = [0x33u8; 32];
        let new_lora = [0x44u8; 32];
        let tracker = Mistral5SeqTracker {
            tokens: tokens.clone(),
            abl4_hash: old_abl4,
            adapter_hash: old_lora,
            image_hashes: Vec::new(),
        };
        let parked_hash = compute_tracker_block_hash("m5", &tracker, 384);
        let expected_old = BlockHash::compute(BlockHash::ROOT, &tokens, "m5", &old_lora, &old_abl4);
        let wrong_new = BlockHash::compute(BlockHash::ROOT, &tokens, "m5", &new_lora, &new_abl4);
        assert_eq!(parked_hash, expected_old);
        assert_ne!(parked_hash, wrong_new);

        assert_eq!(mtp_k0_sync_target(false, 5), None);
        assert_eq!(mtp_k0_sync_target(true, 0), None);
        assert_eq!(mtp_k0_sync_target(true, 12), Some(13));
    }

    #[test]
    fn sleep_gate_pauses_and_resumes_cleanly_on_prepare_for_sleep() {
        use std::sync::atomic::AtomicBool;

        let sleep_gate = Arc::new(SleepGate::new());
        let gate = Arc::new(PriorityGate::new());
        let entered_step2 = Arc::new(AtomicBool::new(false));
        let finished_step1 = Arc::new(AtomicBool::new(false));

        let sg_w = Arc::clone(&sleep_gate);
        let g_w = Arc::clone(&gate);
        let e2 = Arc::clone(&entered_step2);
        let f1 = Arc::clone(&finished_step1);

        let worker = thread::spawn(move || {
            {
                let _lease = g_w.acquire(RequestPriority::Interactive);
                thread::sleep(Duration::from_millis(30));
                f1.store(true, Ordering::Release);
            }
            sg_w.wait_while_sleeping();
            let _lease = g_w.acquire(RequestPriority::Interactive);
            e2.store(true, Ordering::Release);
        });

        thread::sleep(Duration::from_millis(5));
        sleep_gate.set_sleeping(true);
        {
            let _drain = gate.acquire(RequestPriority::Interactive);
            assert!(finished_step1.load(Ordering::Acquire));
        }
        thread::sleep(Duration::from_millis(30));
        assert!(!entered_step2.load(Ordering::Acquire));
        assert!(sleep_gate.is_sleeping());

        sleep_gate.set_sleeping(false);
        worker.join().unwrap();
        assert!(entered_step2.load(Ordering::Acquire));
        assert!(!sleep_gate.is_sleeping());
    }

    #[test]
    fn scan_park_dir_recovers_valid_bundles_and_skips_corrupt_files() {
        use caldera_io::{MISTRAL5_SDSA_KV_EXTENT_BYTES, PrefixParkPolicy, PrefixParkWriter};

        let dir = std::env::temp_dir().join(format!(
            "caldera-park-scan-test-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let mut ring = DirectUringReader::new(16, 4 << 20).unwrap();
        let policy = PrefixParkPolicy::mistral5(false);
        let kv_buf = vec![0x5Au8; MISTRAL5_SDSA_KV_EXTENT_BYTES];
        let gdp_buf = vec![0xA5u8; MISTRAL5_GDP_CHECKPOINT_BYTES];

        let hash_a = BlockHash([0x11u8; 32]);
        let path_a = park_bundle_path(&dir, &hash_a.0);
        let mut w_a = PrefixParkWriter::create(&path_a, policy).unwrap();
        w_a.park_block(
            &mut ring,
            hash_a.0,
            BlockHash::ROOT.0,
            MISTRAL5_SDSA_TOKENS_PER_PAGE as u32,
            Some(&kv_buf),
            Some(&gdp_buf),
        )
        .unwrap();
        w_a.finish(&mut ring).unwrap();

        let hash_b = BlockHash([0x22u8; 32]);
        let path_b = park_bundle_path(&dir, &hash_b.0);
        let mut w_b = PrefixParkWriter::create(&path_b, policy).unwrap();
        w_b.park_block(
            &mut ring,
            hash_b.0,
            BlockHash::ROOT.0,
            (MISTRAL5_SDSA_TOKENS_PER_PAGE * 2) as u32,
            Some(&kv_buf),
            Some(&gdp_buf),
        )
        .unwrap();
        w_b.finish(&mut ring).unwrap();

        std::fs::write(dir.join("corrupt.fc"), b"not a valid flatcake bundle").unwrap();
        std::fs::write(dir.join("ignore.txt"), b"ignored").unwrap();

        let (recovered, clock) = scan_park_dir(&dir);
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(recovered.len(), 2);
        assert_eq!(clock, 2);
        assert_eq!(
            recovered.get(&hash_a).unwrap().token_count,
            MISTRAL5_SDSA_TOKENS_PER_PAGE
        );
        assert_eq!(
            recovered.get(&hash_b).unwrap().token_count,
            MISTRAL5_SDSA_TOKENS_PER_PAGE * 2
        );
    }

    #[test]
    fn v2_paged_prefix_store_recovers_valid_ckpts_and_sweeps_orphans() {
        let dir = std::env::temp_dir().join(format!(
            "caldera-v2-park-test-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let tokens: Vec<u32> = (0..(MISTRAL5_SDSA_TOKENS_PER_PAGE * 2) as u32).collect();
        let page_hashes = BlockHash::compute_page_chain(
            &tokens,
            MISTRAL5_SDSA_TOKENS_PER_PAGE,
            &[],
            "mistral-5-nano",
            &[0u8; 32],
            &[1u8; 32],
        );
        assert_eq!(page_hashes.len(), 2);

        {
            let writer = V2ParkWriter::start();
            for &ph in &page_hashes {
                writer.enqueue(V2ParkWriteOp::WritePage {
                    park_dir: dir.clone(),
                    hash: ph,
                    bytes: Arc::new(vec![0x33u8; 64]),
                });
            }
            writer.enqueue(V2ParkWriteOp::WriteCkpt {
                park_dir: dir.clone(),
                tip_hash: page_hashes[1],
                token_count: (MISTRAL5_SDSA_TOKENS_PER_PAGE * 2) as u32,
                page_bundle_bytes: 64,
                page_hashes: page_hashes.clone(),
                gdp_buf: Arc::new(vec![0x77u8; 128]),
            });
            let orphan = BlockHash([0xeeu8; 32]);
            writer.enqueue(V2ParkWriteOp::WritePage {
                park_dir: dir.clone(),
                hash: orphan,
                bytes: Arc::new(vec![0x99u8; 64]),
            });
        }
        std::fs::write(dir.join("v2").join("ckpts").join("bad.gdp"), b"corrupt").unwrap();

        let store = V2PagedPrefixStore::scan_dir(&dir);
        assert_eq!(store.disk_ckpts.len(), 1);
        assert_eq!(store.disk_page_refs.len(), 2);
        assert!(store.has_ckpt_available(&page_hashes[1], Some(&dir)));
        let (tc, hashes, gdp) = read_v2_ckpt_gdp(&v2_ckpt_path(&dir, &page_hashes[1])).unwrap();
        assert_eq!(tc, MISTRAL5_SDSA_TOKENS_PER_PAGE * 2);
        assert_eq!(hashes, page_hashes);
        assert_eq!(gdp, vec![0x77u8; 128]);
        assert!(!v2_page_path(&dir, &BlockHash([0xeeu8; 32])).exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn v2_prefix_store_chaos_corruption_eviction_and_refcount_invariants() {
        let base_dir = std::env::temp_dir().join(format!(
            "caldera-v2-chaos-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let page_bytes = 64usize;
        let check_invariants = |store: &V2PagedPrefixStore, dir: &Path| {
            let sum_ram: usize = store.ram_pages.values().map(|p| p.bytes.len()).sum();
            assert_eq!(store.ram_pages_bytes, sum_ram);
            let mut expected_refs: HashMap<BlockHash, usize> = HashMap::new();
            for dc in store.disk_ckpts.values() {
                for &ph in &dc.page_hashes {
                    *expected_refs.entry(ph).or_insert(0) += 1;
                }
            }
            assert_eq!(store.disk_page_refs, expected_refs);
            for rc in store.ram_ckpts.values() {
                for ph in &rc.page_hashes {
                    assert!(
                        store.ram_pages.contains_key(ph) || store.disk_page_refs.contains_key(ph),
                        "dangling ram_ckpt page"
                    );
                }
            }
            for tip in store.disk_ckpts.keys() {
                let _ = store.has_ckpt_available(tip, Some(dir));
            }
        };

        let mut runner =
            proptest::test_runner::TestRunner::new(proptest::test_runner::Config::with_cases(32));
        let strat = proptest::collection::vec((0u8..7u8, 0u8..8u8, 1u8..=3u8), 20..50);
        runner
            .run(&strat, |ops| {
                let case_id = V2_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
                let dir = base_dir.join(format!("c-{case_id}"));
                let _ = std::fs::remove_dir_all(&dir);
                let mut store = V2PagedPrefixStore::empty();
                for (op, branch, n_pages) in ops {
                    let tokens: Vec<u32> = (0..(n_pages as usize * MISTRAL5_SDSA_TOKENS_PER_PAGE))
                        .map(|i| (branch as u32) * 100_000 + i as u32)
                        .collect();
                    let hashes = BlockHash::compute_page_chain(
                        &tokens,
                        MISTRAL5_SDSA_TOKENS_PER_PAGE,
                        &[],
                        "chaos-model",
                        &[0u8; 32],
                        &[0u8; 32],
                    );
                    let tip = *hashes.last().unwrap();
                    store.lru_clock += 1;
                    let clk = store.lru_clock;
                    match op {
                        0 | 1 => {
                            let prot: HashSet<BlockHash> = hashes.iter().copied().collect();
                            for &ph in &hashes {
                                store.insert_ram_page_protected(
                                    ph,
                                    Arc::new(vec![branch; page_bytes]),
                                    clk,
                                    Some(&prot),
                                );
                                let ppath = v2_page_path(&dir, &ph);
                                write_file_atomic_synced(&ppath, &vec![branch; page_bytes])
                                    .unwrap();
                            }
                            store.insert_ram_ckpt(
                                tip,
                                hashes.clone(),
                                Arc::new(vec![0x55; 96]),
                                clk,
                            );
                            let cpath = v2_ckpt_path(&dir, &tip);
                            let payload = encode_v2_ckpt_bytes(
                                tokens.len() as u32,
                                page_bytes as u32,
                                &hashes,
                                &[0x55; 96],
                            );
                            write_file_atomic_synced(&cpath, &payload).unwrap();
                            if !store.disk_ckpts.contains_key(&tip) {
                                for &ph in &hashes {
                                    *store.disk_page_refs.entry(ph).or_insert(0) += 1;
                                }
                                store.disk_ckpts.insert(
                                    tip,
                                    V2DiskCkpt {
                                        path: cpath,
                                        page_hashes: hashes.clone(),
                                        last_used: clk,
                                    },
                                );
                            }
                        }
                        2 => {
                            let _ = store.evict_ram_pages_bytes(page_bytes * 2);
                        }
                        3 => {
                            let cpath = v2_ckpt_path(&dir, &tip);
                            if cpath.is_file() {
                                let _ = std::fs::write(&cpath, b"corrupt-gdp-bytes");
                            }
                            store.remove_corrupt_ckpt(&tip, Some(&dir), None);
                        }
                        4 => {
                            let ppath = v2_page_path(&dir, &hashes[0]);
                            if ppath.is_file() {
                                let _ = std::fs::write(&ppath, vec![0u8; page_bytes / 2]);
                            }
                        }
                        5 => {
                            let _ = std::fs::create_dir_all(dir.join("v2").join("ckpts"));
                            let _ = std::fs::write(
                                dir.join("v2").join("ckpts").join("dangling.gdp.tmp"),
                                b"partial",
                            );
                        }
                        _ => {
                            store = V2PagedPrefixStore::scan_dir(&dir);
                        }
                    }
                    check_invariants(&store, &dir);
                }
                let final_store = V2PagedPrefixStore::scan_dir(&dir);
                check_invariants(&final_store, &dir);
                let _ = std::fs::remove_dir_all(&dir);
                Ok(())
            })
            .unwrap();
        let _ = std::fs::remove_dir_all(&base_dir);
    }

    #[test]
    fn batch_coordinator_verify_session_and_sleep_gate_concurrency_stress() {
        let coord = Arc::new(BatchCoordinator::new());
        let sleep_gate = Arc::new(SleepGate::new());
        let gate = Arc::new(PriorityGate::new());
        let active_verifiers = Arc::new(AtomicUsize::new(0));
        let max_verifiers = Arc::new(AtomicUsize::new(0));
        let stop = Arc::new(AtomicBool::new(false));

        let mut handles = Vec::new();
        for tid in 0..4usize {
            let c = Arc::clone(&coord);
            let sg = Arc::clone(&sleep_gate);
            let gt = Arc::clone(&gate);
            let av = Arc::clone(&active_verifiers);
            let mv = Arc::clone(&max_verifiers);
            handles.push(thread::spawn(move || {
                let prio = if tid % 2 == 0 {
                    RequestPriority::Interactive
                } else {
                    RequestPriority::Background
                };
                for _ in 0..40 {
                    sg.wait_while_sleeping();
                    let lease = c.acquire_slot(prio, true);
                    let _vg = c.acquire_verify(lease.slot);
                    let cur = av.fetch_add(1, Ordering::AcqRel) + 1;
                    mv.fetch_max(cur, Ordering::AcqRel);
                    let _pl = gt.acquire(prio);
                    thread::yield_now();
                    av.fetch_sub(1, Ordering::AcqRel);
                }
            }));
        }

        let sg_t = Arc::clone(&sleep_gate);
        let st_t = Arc::clone(&stop);
        let sleeper = thread::spawn(move || {
            while !st_t.load(Ordering::Acquire) {
                sg_t.set_sleeping(true);
                thread::sleep(Duration::from_millis(2));
                sg_t.set_sleeping(false);
                thread::sleep(Duration::from_millis(3));
            }
        });

        for h in handles {
            h.join().unwrap();
        }
        stop.store(true, Ordering::Release);
        sleeper.join().unwrap();
        assert_eq!(max_verifiers.load(Ordering::Acquire), 1);
        assert_eq!(active_verifiers.load(Ordering::Acquire), 0);
    }
}
