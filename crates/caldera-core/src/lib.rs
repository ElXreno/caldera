#![forbid(unsafe_code)]

pub mod daemon;
pub mod engine;
pub mod sampler;

use caldera_codec::LoopBreakerMode;
use caldera_hal::{DType, HardwareCaps};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use thiserror::Error;

pub use caldera_hal::{LogLevel, log_debug, log_info, log_warn, set_log_level};
pub use caldera_models::deepseek_v4::DeepSeekV4PhaseProfile;
pub use caldera_models::{
    CapturedTrace, MediaInput, Mistral5ProfileDetail, ModelExpertLayerMap, ModelGpuPhaseBreakdown,
    ModelLayerTiming, ModelProfileDetail, ModelRooflineStats, ModelTopology, ModelVHeadStats,
    PlannedMedia,
};
pub use daemon::{
    AUX_PROMOTION_WAIT, BackendMode, DaemonRuntime, DaemonRuntimeConfig, DaemonRuntimeSnapshot,
    GpuQuantumLease, GpuScheduler, GpuSchedulerSnapshot, SchedulerClass, SleepGate,
    default_nvrtc_cache_dir,
};
pub use engine::{
    Abl4State, BackendRuntimeView, BackendSlotHost, BatchCoordinator, CalderaEngine,
    ClosureMaskProvider, DebugTapSettings, DecodeStepOut, DraftChanceCalib, EngineFastPathStats,
    EngineProfileDetail, EngineSlotSnapshot, EngineStartupInfo, EngineTelemetry, EngineUiSnapshot,
    GpuSamplerStats, GpuTokenConstraintCheck, IdleReleaseResult, LogitConstraintProvider,
    LoopBreakerStats, LoraState, Mistral5EngineProfile, MtpBenchStats, NvmlPendingShrink,
    ParkedLegacyEntry, ParkedV3Hit, PriorityGate, PriorityLease, RunResult, SeqSlotLease,
    SeqSlotTracker, StepTokenInfo, SuffixLookupStats, TokenStepDecision, V3_CKPT_MAGIC,
    V3_PAGE_MAGIC, V3CheckpointHeader, V3DiskCkpt, V3PagedPrefixStore, V3ParkWriteOp, V3ParkWriter,
    VerifySessionGuard, VramPressureState, capture_cpu_golden_trace,
    capture_cpu_golden_trace_with_sidecars, decode_v3_ckpt_bytes, decode_v3_page_bytes,
    encode_v3_ckpt_bytes, encode_v3_page_bytes, find_best_parked_v3, park_prefix_v3,
    poll_vram_pressure_for_model, resolved_kv_dtype_for_policy, restore_prefix_v3,
    run_generation_generic, run_generation_generic_constrained, sample_logits_constrained,
    sanitize_model_id, v3_ckpt_path, v3_model_root, v3_page_path, vram_exceeds_quota,
};
pub use sampler::{
    SamplingParams, TokenConstraint, apply_token_penalties, sample_next_token,
    sample_next_token_checked, sample_next_token_constrained,
};

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("hal error: {0}")]
    Hal(#[from] caldera_hal::HalError),
    #[error("cuda error: {0}")]
    Cuda(#[from] caldera_cuda::CudaError),
    #[error("io error: {0}")]
    Io(#[from] caldera_io::IoError),
    #[error("format error: {0}")]
    Format(#[from] caldera_formats::FormatError),
    #[error("model error: {0}")]
    Model(#[from] caldera_models::ModelError),
    #[error("codec error: {0}")]
    Codec(#[from] caldera_codec::CodecError),
    #[error("kv error: {0}")]
    Kv(#[from] caldera_kv::KvError),
    #[error("cpu error: {0}")]
    Cpu(#[from] caldera_cpu::CpuError),
    #[error("invalid engine state: {0}")]
    Invalid(String),
}

pub fn is_basalt_path(path: &Path) -> bool {
    if path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("basalt"))
    {
        return true;
    }
    if path.is_file()
        && let Ok(mut f) = std::fs::File::open(path)
    {
        use std::io::Read;
        let mut magic = [0u8; 8];
        if f.read_exact(&mut magic).is_ok() && &magic == b"BASALTMF" {
            return true;
        }
    }
    false
}

pub fn is_gguf_path(path: &Path) -> bool {
    if path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
    {
        return true;
    }
    if path.is_file()
        && let Ok(mut f) = std::fs::File::open(path)
    {
        use std::io::Read;
        let mut magic = [0u8; 4];
        if f.read_exact(&mut magic).is_ok() && &magic == b"GGUF" {
            return true;
        }
    }
    false
}

pub fn is_deepseek_v4_arch(arch: &str) -> bool {
    arch.eq_ignore_ascii_case("deepseek41")
        || arch.eq_ignore_ascii_case("deepseek_v4")
        || arch.eq_ignore_ascii_case("deepseek_v41")
}

pub fn is_deepseek_v4_gguf(gguf: &caldera_formats::GgufFile) -> bool {
    gguf.architecture().is_some_and(is_deepseek_v4_arch)
}

pub fn is_deepseek_v4_path(path: &Path) -> bool {
    is_gguf_path(path)
        && caldera_formats::GgufFile::open(path)
            .ok()
            .is_some_and(|g| is_deepseek_v4_gguf(&g))
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct DeepSeekV4Sidecars {
    #[serde(default)]
    pub exl3_experts: Option<PathBuf>,
    #[serde(default)]
    pub exl3_mirror: Option<PathBuf>,
    #[serde(default)]
    pub rank: Option<PathBuf>,
    #[serde(default)]
    pub engram: Vec<PathBuf>,
    #[serde(default)]
    pub dspark: Option<PathBuf>,
    #[serde(default)]
    pub dspark_exl3: Option<PathBuf>,
    #[serde(default)]
    pub mmproj: Option<PathBuf>,
    #[serde(default)]
    pub dense_requant: Option<String>,
    #[serde(default)]
    pub route_bias: Option<f32>,
    #[serde(default)]
    pub route_bias_file: Option<f32>,
}

impl DeepSeekV4Sidecars {
    pub fn resolve_dense_requant_q6k(&self) -> Result<bool, EngineError> {
        match self.dense_requant.as_deref().map(str::trim) {
            None | Some("") => Ok(false),
            Some(s) if s.eq_ignore_ascii_case("none") => Ok(false),
            Some(s) if s.eq_ignore_ascii_case("q6_k") || s.eq_ignore_ascii_case("q6k") => Ok(true),
            Some(other) => Err(EngineError::Invalid(format!(
                "unsupported dense_requant '{other}' (expected q6_k or none)"
            ))),
        }
    }
}

fn default_max_running() -> usize {
    2
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolicyConfig {
    pub model_path: PathBuf,
    pub ctx_size: usize,
    pub kv_dtype: DType,
    pub abl_proj: Option<PathBuf>,
    pub lora: Option<PathBuf>,
    #[serde(default)]
    pub trunk_overlays: Vec<PathBuf>,
    pub loop_breaker: LoopBreakerMode,
    pub allow_bg_batch_2: bool,
    #[serde(default = "default_max_running")]
    pub max_running: usize,
    pub spec_depth: usize,
    pub use_mtp: bool,
    pub park_dir: Option<PathBuf>,
    pub max_ram_gib: Option<u64>,
    pub vram_headroom_mib: usize,
    #[serde(default)]
    pub vram_headroom_explicit: bool,
    #[serde(default)]
    pub idle_unload_secs: u64,
    #[serde(default)]
    pub backend: BackendMode,
    #[serde(default)]
    pub deepseek_v4: DeepSeekV4Sidecars,
}

impl PolicyConfig {
    pub fn default_for(model_path: PathBuf) -> Self {
        let is_basalt = is_basalt_path(&model_path);
        let basalt_arch = if is_basalt {
            caldera_formats::BasaltFile::open(&model_path)
                .ok()
                .and_then(|bf| bf.meta.map(|m| m.architecture().to_string()))
        } else {
            None
        };
        let is_glimmer = basalt_arch.as_deref() == Some("museglimmer");
        let is_qwen4 = basalt_arch.as_deref() == Some("qwen4exp");
        let is_deepseek_v4 = !is_basalt && is_deepseek_v4_path(&model_path);
        Self {
            model_path,
            ctx_size: if is_qwen4 || is_deepseek_v4 {
                262_144
            } else if is_glimmer {
                524_288
            } else if is_basalt {
                1_048_576
            } else {
                131_072
            },
            kv_dtype: if is_qwen4 {
                DType::Q8_0
            } else if is_glimmer || is_deepseek_v4 {
                DType::NvFp4
            } else {
                DType::Fp8E4m3
            },
            abl_proj: None,
            lora: None,
            trunk_overlays: Vec::new(),
            loop_breaker: if is_basalt || is_deepseek_v4 {
                LoopBreakerMode::Nudge
            } else {
                LoopBreakerMode::Observe
            },
            allow_bg_batch_2: true,
            max_running: default_max_running(),
            spec_depth: if is_qwen4 {
                7
            } else if is_glimmer {
                15
            } else if is_deepseek_v4 {
                5
            } else if is_basalt {
                3
            } else {
                0
            },
            use_mtp: is_basalt || is_deepseek_v4,
            park_dir: None,
            max_ram_gib: None,
            vram_headroom_mib: 768,
            vram_headroom_explicit: false,
            idle_unload_secs: 0,
            backend: BackendMode::Auto,
            deepseek_v4: DeepSeekV4Sidecars::default(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum RequestPriority {
    Background = 0,
    Interactive = 1,
}

#[derive(Debug, Clone, Copy)]
pub struct CascadeUtilityGate {
    pub min_utility_ratio: f64,
    pub ema_accepted: f64,
    pub ema_verify_cost_ratio: f64,
    disabled_steps: u64,
    probe_interval: u64,
    spec_samples: u64,
    has_real_d1: bool,
    consecutive_low: u32,
}

impl Default for CascadeUtilityGate {
    fn default() -> Self {
        Self {
            min_utility_ratio: 1.0,
            ema_accepted: 2.2,
            ema_verify_cost_ratio: 1.5,
            disabled_steps: 0,
            probe_interval: 16,
            spec_samples: 0,
            has_real_d1: false,
            consecutive_low: 0,
        }
    }
}

impl CascadeUtilityGate {
    const WARMUP_SAMPLES: u64 = 4;
    const HYSTERESIS_STEPS: u32 = 3;

    pub fn reset(&mut self) {
        let min_utility_ratio = self.min_utility_ratio;
        let probe_interval = self.probe_interval;
        *self = Self {
            min_utility_ratio,
            probe_interval,
            ..Self::default()
        };
    }

    pub fn reset_for_k2(&mut self) {
        let min_utility_ratio = self.min_utility_ratio;
        let probe_interval = self.probe_interval;
        *self = Self {
            min_utility_ratio,
            ema_accepted: 1.70,
            ema_verify_cost_ratio: 1.35,
            disabled_steps: 0,
            probe_interval,
            spec_samples: 0,
            has_real_d1: false,
            consecutive_low: 0,
        };
    }

    pub fn reset_for_k1(&mut self) {
        let min_utility_ratio = self.min_utility_ratio;
        let probe_interval = self.probe_interval;
        *self = Self {
            min_utility_ratio,
            ema_accepted: 1.40,
            ema_verify_cost_ratio: 1.12,
            disabled_steps: 0,
            probe_interval,
            spec_samples: 0,
            has_real_d1: false,
            consecutive_low: 0,
        };
    }

    pub fn probe_interval(&self) -> u64 {
        self.probe_interval
    }

    pub fn has_real_decode1_baseline(&self) -> bool {
        self.has_real_d1
    }

    pub fn is_disabled(&self) -> bool {
        self.spec_samples >= Self::WARMUP_SAMPLES
            && self.consecutive_low >= Self::HYSTERESIS_STEPS
            && !self.is_utility_met()
    }

    pub fn record(&mut self, accepted: f64, verify_ms: f64, decode1_ms: f64) {
        let was_probing = self.is_disabled() && self.disabled_steps > 0;
        self.spec_samples = self.spec_samples.saturating_add(1);
        self.ema_accepted = 0.80 * self.ema_accepted + 0.20 * accepted;
        let step_ratio = if decode1_ms > 0.0 && verify_ms > 0.0 {
            let ratio = (verify_ms / decode1_ms).clamp(0.5, 4.0);
            if !self.has_real_d1 {
                self.ema_verify_cost_ratio = ratio;
                self.has_real_d1 = true;
            } else {
                self.ema_verify_cost_ratio = 0.80 * self.ema_verify_cost_ratio + 0.20 * ratio;
            }
            ratio
        } else {
            self.ema_verify_cost_ratio
        };

        if was_probing && (accepted / step_ratio.max(0.1)) >= self.min_utility_ratio {
            self.ema_accepted = self.ema_accepted.max(accepted);
            self.ema_verify_cost_ratio = step_ratio;
            self.disabled_steps = 0;
            self.consecutive_low = 0;
            return;
        }

        if self.is_utility_met() {
            self.disabled_steps = 0;
            self.consecutive_low = 0;
        } else {
            self.consecutive_low = self.consecutive_low.saturating_add(1);
            if was_probing {
                self.disabled_steps = 0;
            }
        }
    }

    pub fn record_k0_step(&mut self) {
        self.disabled_steps = self.disabled_steps.saturating_add(1);
    }

    fn is_utility_met(&self) -> bool {
        (self.ema_accepted / self.ema_verify_cost_ratio.max(0.1)) >= self.min_utility_ratio
    }

    pub fn should_draft(&self) -> bool {
        if !self.is_disabled() {
            return true;
        }
        self.probe_interval > 0
            && self.disabled_steps > 0
            && self.disabled_steps.is_multiple_of(self.probe_interval)
    }
}

pub struct EngineState {
    pub caps: HardwareCaps,
    pub policy: PolicyConfig,
    pub utility_gate: CascadeUtilityGate,
}

impl EngineState {
    pub fn init(policy: PolicyConfig) -> Self {
        Self {
            caps: HardwareCaps::detect(),
            policy,
            utility_gate: CascadeUtilityGate::default(),
        }
    }
}
