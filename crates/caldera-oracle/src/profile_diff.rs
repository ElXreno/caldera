use crate::{BenchReport, OracleError};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

pub const PROFILE_SCHEMA_VERSION: u32 = 1;

pub const ACTIVE_THROTTLE_REASONS: &[&str] = &[
    "sw_power_cap",
    "hw_slowdown",
    "sw_thermal_slowdown",
    "hw_thermal_slowdown",
    "hw_power_brake_slowdown",
];

const NVML_THROTTLE_GPU_IDLE: u64 = 0x0000_0000_0000_0001;
const NVML_THROTTLE_SW_POWER_CAP: u64 = 0x0000_0000_0000_0004;
const NVML_THROTTLE_HW_SLOWDOWN: u64 = 0x0000_0000_0000_0008;
const NVML_THROTTLE_SW_THERMAL_SLOWDOWN: u64 = 0x0000_0000_0000_0020;
const NVML_THROTTLE_HW_THERMAL_SLOWDOWN: u64 = 0x0000_0000_0000_0040;
const NVML_THROTTLE_HW_POWER_BRAKE_SLOWDOWN: u64 = 0x0000_0000_0000_0080;

const NVML_SM_CLOCK_CONFOUNDER_DROP_PCT: f64 = 5.0;

fn default_schema_version() -> u32 {
    PROFILE_SCHEMA_VERSION
}

fn normalize_f64(v: f64) -> f64 {
    if !v.is_finite() || v == 0.0 { 0.0 } else { v }
}

pub fn sanitize_model_id(raw: &str) -> String {
    let trimmed = raw.trim().trim_end_matches(['/', '\\']);
    let base = trimmed
        .rsplit(['/', '\\'])
        .find(|seg| !seg.is_empty() && *seg != ".")
        .unwrap_or("");
    if base.is_empty() || base == ".." || base.ends_with(':') {
        "unknown".to_string()
    } else {
        base.to_string()
    }
}

pub fn compute_vram_roofline_gb_s(mem_clock_khz: i32, mem_bus_width_bits: i32) -> f64 {
    if mem_clock_khz <= 0 || mem_bus_width_bits <= 0 {
        return 0.0;
    }
    normalize_f64(2.0 * (mem_clock_khz as f64 * 1e3) * (mem_bus_width_bits as f64 / 8.0) / 1e9)
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct BenchRunConfig {
    pub model_id: String,
    pub arch: String,
    pub prompt_len: usize,
    pub gen_len: usize,
    pub ctx_size: usize,
    pub kv_dtype: String,
    pub spec_depth: usize,
    pub use_mtp: bool,
    pub profile_timestamps_enabled: bool,
}

impl BenchRunConfig {
    pub fn sanitized(mut self) -> Self {
        self.model_id = sanitize_model_id(&self.model_id);
        self
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GpuPhasesUsPerStep {
    pub decode_k1_steps: u64,
    pub verify_steps: u64,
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
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LayerGpuTimingEntry {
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
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ExpertLayerMapEntry {
    pub expert_layer: usize,
    pub block_idx: usize,
    pub role: String,
    pub vram_slots: usize,
    pub total_experts: usize,
    pub ram_mapped_experts: usize,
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
#[serde(default)]
pub struct RooflineReport {
    pub mem_clock_khz: i32,
    pub mem_bus_width_bits: i32,
    pub vram_roofline_gb_s: f64,
    pub achieved_vram_gb_s_gpu_active: f64,
    pub achieved_vram_gb_s_wall: f64,
    pub vram_roofline_util_pct: f64,
    pub achieved_cpu_bell_gb_s: f64,
    pub avg_gpu_bytes_per_step: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct NvmlSnapshotReport {
    pub power_w: Option<f64>,
    pub sm_clock_mhz: Option<u32>,
    pub max_sm_clock_mhz: Option<u32>,
    pub mem_clock_mhz: Option<u32>,
    pub max_mem_clock_mhz: Option<u32>,
    pub temp_c: Option<u32>,
    pub vram_used_mib: Option<u64>,
    pub vram_total_mib: Option<u64>,
    pub throttle_reasons_mask: Option<u64>,
    pub throttle_reasons: Vec<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct NvmlBenchSummary {
    pub power_w: Option<f64>,
    pub decode_avg_power_w: Option<f64>,
    pub sm_clock_mhz: Option<u32>,
    pub max_sm_clock_mhz: Option<u32>,
    pub mem_clock_mhz: Option<u32>,
    pub max_mem_clock_mhz: Option<u32>,
    pub temp_c: Option<u32>,
    pub peak_temp_c: Option<u32>,
    pub vram_used_mib: Option<u64>,
    pub vram_total_mib: Option<u64>,
    pub throttle_reasons_mask: Option<u64>,
    pub throttle_reasons: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub post_prefill: Option<NvmlSnapshotReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub post_decode: Option<NvmlSnapshotReport>,
}

impl NvmlBenchSummary {
    pub fn from_snapshots(
        post_prefill: Option<NvmlSnapshotReport>,
        post_decode: Option<NvmlSnapshotReport>,
        decode_avg_power_w: Option<f64>,
    ) -> Option<Self> {
        if post_prefill.is_none() && post_decode.is_none() && decode_avg_power_w.is_none() {
            return None;
        }
        let primary = post_decode.as_ref().or(post_prefill.as_ref());
        let secondary = if post_decode.is_some() {
            post_prefill.as_ref()
        } else {
            None
        };
        let pick_u32 = |f: fn(&NvmlSnapshotReport) -> Option<u32>| {
            primary.and_then(f).or_else(|| secondary.and_then(f))
        };
        let pick_u64 = |f: fn(&NvmlSnapshotReport) -> Option<u64>| {
            primary.and_then(f).or_else(|| secondary.and_then(f))
        };
        let power_w = primary
            .and_then(|s| s.power_w)
            .or_else(|| secondary.and_then(|s| s.power_w));
        let temp_c = pick_u32(|s| s.temp_c);
        let peak_temp_c = match (
            post_prefill.as_ref().and_then(|s| s.temp_c),
            post_decode.as_ref().and_then(|s| s.temp_c),
        ) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        };
        let vram_used_mib = match (
            post_prefill.as_ref().and_then(|s| s.vram_used_mib),
            post_decode.as_ref().and_then(|s| s.vram_used_mib),
        ) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        };
        let throttle_reasons_mask = match (
            post_prefill.as_ref().and_then(|s| s.throttle_reasons_mask),
            post_decode.as_ref().and_then(|s| s.throttle_reasons_mask),
        ) {
            (Some(a), Some(b)) => Some((a | b) & !NVML_THROTTLE_GPU_IDLE),
            (Some(a), None) | (None, Some(a)) => Some(a & !NVML_THROTTLE_GPU_IDLE),
            (None, None) => None,
        };
        let mut reason_set = BTreeSet::new();
        for snap in [post_prefill.as_ref(), post_decode.as_ref()]
            .into_iter()
            .flatten()
        {
            for r in &snap.throttle_reasons {
                if r != "gpu_idle" {
                    reason_set.insert(r.clone());
                }
            }
        }
        Some(Self {
            power_w,
            decode_avg_power_w: decode_avg_power_w.or(power_w),
            sm_clock_mhz: pick_u32(|s| s.sm_clock_mhz),
            max_sm_clock_mhz: pick_u32(|s| s.max_sm_clock_mhz),
            mem_clock_mhz: pick_u32(|s| s.mem_clock_mhz),
            max_mem_clock_mhz: pick_u32(|s| s.max_mem_clock_mhz),
            temp_c,
            peak_temp_c,
            vram_used_mib,
            vram_total_mib: pick_u64(|s| s.vram_total_mib),
            throttle_reasons_mask,
            throttle_reasons: reason_set.into_iter().collect(),
            post_prefill,
            post_decode,
        })
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct VheadStatsReport {
    pub vhead_steps: u64,
    pub vhead_cols: u64,
    pub vhead_fallback_steps: u64,
    pub vhead_fallback_cols: u64,
    pub vhead_avg_rescored_rows: f64,
}

impl VheadStatsReport {
    pub fn fallback_col_rate_pct(&self) -> f64 {
        if self.vhead_cols == 0 {
            0.0
        } else {
            normalize_f64((self.vhead_fallback_cols as f64 / self.vhead_cols as f64) * 100.0)
        }
    }

    pub fn fallback_step_rate_pct(&self) -> f64 {
        if self.vhead_steps == 0 {
            0.0
        } else {
            normalize_f64((self.vhead_fallback_steps as f64 / self.vhead_steps as f64) * 100.0)
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct GpuSamplerStatsReport {
    pub gpu_sampler_attempts: u64,
    pub gpu_sampler_fallbacks_sentinel: u64,
    pub gpu_sampler_fallbacks_banned: u64,
    pub gpu_sampler_fallbacks_verify_replay: u64,
}

impl GpuSamplerStatsReport {
    pub fn total_fallbacks(&self) -> u64 {
        self.gpu_sampler_fallbacks_sentinel
            .saturating_add(self.gpu_sampler_fallbacks_banned)
            .saturating_add(self.gpu_sampler_fallbacks_verify_replay)
    }

    pub fn fallback_rate_pct(&self) -> f64 {
        if self.gpu_sampler_attempts == 0 {
            0.0
        } else {
            normalize_f64(
                (self.total_fallbacks() as f64 / self.gpu_sampler_attempts as f64) * 100.0,
            )
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GrammarStatsReport {
    pub unconstrained_steps: u64,
    pub constrained_steps: u64,
    pub activations: u64,
    pub rollbacks: u64,
    pub total_mask_ms: f64,
    pub avg_constrained_mask_us: f64,
}

impl GrammarStatsReport {
    pub fn from_counts(
        unconstrained_steps: u64,
        constrained_steps: u64,
        activations: u64,
        rollbacks: u64,
        total_constrained_mask_ns: u64,
    ) -> Self {
        let total_mask_ms = normalize_f64(total_constrained_mask_ns as f64 / 1_000_000.0);
        let avg_constrained_mask_us = if constrained_steps == 0 {
            0.0
        } else {
            normalize_f64((total_constrained_mask_ns as f64) / (constrained_steps as f64) / 1000.0)
        };
        Self {
            unconstrained_steps,
            constrained_steps,
            activations,
            rollbacks,
            total_mask_ms,
            avg_constrained_mask_us,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct SuffixLookupStatsReport {
    pub probes: u64,
    pub pure_hits: u64,
    pub tail_ext_hits: u64,
    pub draft_tokens: u64,
    pub accepted_tokens: u64,
}

impl SuffixLookupStatsReport {
    pub fn hit_rate_pct(&self) -> f64 {
        if self.probes == 0 {
            0.0
        } else {
            let hits = self.pure_hits.saturating_add(self.tail_ext_hits);
            normalize_f64((hits as f64 / self.probes as f64) * 100.0)
        }
    }

    pub fn accept_rate_pct(&self) -> f64 {
        if self.draft_tokens == 0 {
            0.0
        } else {
            normalize_f64((self.accepted_tokens as f64 / self.draft_tokens as f64) * 100.0)
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MtpStatsReport {
    pub spec_steps: u64,
    pub total_drafts: u64,
    pub total_accepted: u64,
    pub accept_rate: f64,
    pub calib_next_rate: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calib_mean_obs: Option<f64>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct LoopBreakerStatsReport {
    pub total: u64,
    pub observed: u64,
    pub nudge_bans: u64,
    pub force_close_rollbacks: u64,
    pub terminates: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FastPathsReport {
    #[serde(flatten)]
    pub vhead: VheadStatsReport,
    #[serde(flatten)]
    pub gpu_sampler: GpuSamplerStatsReport,
    pub grammar: GrammarStatsReport,
    pub suffix_lookup: SuffixLookupStatsReport,
    pub mtp: MtpStatsReport,
    pub loop_breaker: LoopBreakerStatsReport,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ProfileDetailReport {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    pub gpu_phases_us_per_step: GpuPhasesUsPerStep,
    pub layers: Vec<LayerGpuTimingEntry>,
    pub expert_map: Vec<ExpertLayerMapEntry>,
    pub roofline: RooflineReport,
    pub nvml: Option<NvmlBenchSummary>,
    pub fast_paths: FastPathsReport,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deepseek_v4_phase: Option<caldera_core::DeepSeekV4PhaseProfile>,
}

impl Default for ProfileDetailReport {
    fn default() -> Self {
        Self {
            schema_version: PROFILE_SCHEMA_VERSION,
            gpu_phases_us_per_step: GpuPhasesUsPerStep::default(),
            layers: Vec::new(),
            expert_map: Vec::new(),
            roofline: RooflineReport::default(),
            nvml: None,
            fast_paths: FastPathsReport::default(),
            deepseek_v4_phase: None,
        }
    }
}

impl ProfileDetailReport {
    pub fn to_json(&self) -> Result<String, OracleError> {
        Ok(serde_json::to_string(self)?)
    }

    pub fn to_json_pretty(&self) -> Result<String, OracleError> {
        Ok(serde_json::to_string_pretty(self)?)
    }
}

pub fn build_profile_detail_report(
    engine: &caldera_core::EngineProfileDetail,
    nvml: Option<NvmlBenchSummary>,
    decode_wall_s: f64,
) -> ProfileDetailReport {
    let (gpu_phases_us_per_step, layers, expert_map, roofline, vhead) = if let Some(ref md) =
        engine.model_detail
    {
        let gpu_phases = GpuPhasesUsPerStep {
            decode_k1_steps: md.gpu_phases.decode_k1_steps,
            verify_steps: md.gpu_phases.verify_steps,
            gdp_linear_us: normalize_f64(md.gpu_phases.gdp_linear_us),
            gdp_scan_us: normalize_f64(md.gpu_phases.gdp_scan_us),
            sdsa_us: normalize_f64(md.gpu_phases.sdsa_us),
            shexp_us: normalize_f64(md.gpu_phases.shexp_us),
            mlp_us: normalize_f64(md.gpu_phases.mlp_us),
            moe_router_us: normalize_f64(md.gpu_phases.moe_router_us),
            moe_gpu_us: normalize_f64(md.gpu_phases.moe_gpu_us),
            moe_finish_us: normalize_f64(md.gpu_phases.moe_finish_us),
            bell_wait_exposed_us: normalize_f64(md.gpu_phases.bell_wait_exposed_us),
            bell_overlapped_us: normalize_f64(md.gpu_phases.bell_overlapped_us),
            lm_head_us: normalize_f64(md.gpu_phases.lm_head_us),
            lm_head_mode: md.gpu_phases.lm_head_mode.clone(),
            draft_backbone_us: normalize_f64(md.gpu_phases.draft_backbone_us),
            draft_head_us: normalize_f64(md.gpu_phases.draft_head_us),
            draft_head_mode: md.gpu_phases.draft_head_mode.clone(),
            sampler_us: normalize_f64(md.gpu_phases.sampler_us),
            step_gpu_total_us: normalize_f64(md.gpu_phases.step_gpu_total_us),
        };
        let layers: Vec<LayerGpuTimingEntry> = md
            .layers
            .iter()
            .map(|l| LayerGpuTimingEntry {
                block_idx: l.block_idx,
                kind: l.kind.clone(),
                expert_layer: l.expert_layer,
                calls: l.calls,
                gdp_linear_us: normalize_f64(l.gdp_linear_us),
                gdp_scan_us: normalize_f64(l.gdp_scan_us),
                sdsa_us: normalize_f64(l.sdsa_us),
                shexp_us: normalize_f64(l.shexp_us),
                mlp_us: normalize_f64(l.mlp_us),
                moe_router_us: normalize_f64(l.moe_router_us),
                moe_gpu_us: normalize_f64(l.moe_gpu_us),
                bell_wait_exposed_us: normalize_f64(l.bell_wait_exposed_us),
                bell_overlapped_us: normalize_f64(l.bell_overlapped_us),
                moe_finish_us: normalize_f64(l.moe_finish_us),
                total_us: normalize_f64(l.total_us),
            })
            .collect();
        let expert_map: Vec<ExpertLayerMapEntry> = md
            .expert_map
            .iter()
            .map(|e| ExpertLayerMapEntry {
                expert_layer: e.expert_layer,
                block_idx: e.block_idx,
                role: e.role.clone(),
                vram_slots: e.vram_slots,
                total_experts: e.total_experts,
                ram_mapped_experts: e.ram_mapped_experts,
                all_resident: e.all_resident,
                decode_vram_hits: e.decode_vram_hits,
                decode_ram_hits: e.decode_ram_hits,
                decode_disk_misses: e.decode_disk_misses,
                decode_vram_hit_pct: normalize_f64(e.decode_vram_hit_pct),
                total_vram_hits: e.total_vram_hits,
                total_ram_hits: e.total_ram_hits,
                total_disk_misses: e.total_disk_misses,
                promotions: e.promotions,
                evictions: e.evictions,
                disk_fallback_ms: normalize_f64(e.disk_fallback_ms),
            })
            .collect();
        let vram_roofline_gb_s = if md.roofline.vram_roofline_gb_s > 0.0 {
            normalize_f64(md.roofline.vram_roofline_gb_s)
        } else {
            compute_vram_roofline_gb_s(md.roofline.mem_clock_khz, md.roofline.mem_bus_width_bits)
        };
        let achieved_vram_gb_s_gpu_active =
            normalize_f64(md.roofline.achieved_vram_gb_s_gpu_active);
        let achieved_vram_gb_s_wall = if decode_wall_s.is_finite()
            && decode_wall_s > 0.0
            && md.roofline.total_gpu_bytes > 0
        {
            normalize_f64((md.roofline.total_gpu_bytes as f64 / decode_wall_s) / 1e9)
        } else {
            normalize_f64(md.roofline.achieved_vram_gb_s_wall)
        };
        let vram_roofline_util_pct =
            if vram_roofline_gb_s > 0.0 && achieved_vram_gb_s_gpu_active > 0.0 {
                normalize_f64(100.0 * achieved_vram_gb_s_gpu_active / vram_roofline_gb_s)
            } else {
                normalize_f64(md.roofline.vram_roofline_util_pct)
            };
        let roofline = RooflineReport {
            mem_clock_khz: md.roofline.mem_clock_khz,
            mem_bus_width_bits: md.roofline.mem_bus_width_bits,
            vram_roofline_gb_s,
            achieved_vram_gb_s_gpu_active,
            achieved_vram_gb_s_wall,
            vram_roofline_util_pct,
            achieved_cpu_bell_gb_s: normalize_f64(md.roofline.achieved_cpu_bell_gb_s),
            avg_gpu_bytes_per_step: md.roofline.avg_gpu_bytes_per_step,
        };
        let vhead = VheadStatsReport {
            vhead_steps: md.vhead.vhead_steps,
            vhead_cols: md.vhead.vhead_cols,
            vhead_fallback_steps: md.vhead.vhead_fallback_steps,
            vhead_fallback_cols: md.vhead.vhead_fallback_cols,
            vhead_avg_rescored_rows: normalize_f64(md.vhead.vhead_avg_rescored_rows),
        };
        (gpu_phases, layers, expert_map, roofline, vhead)
    } else {
        let vram_roofline_gb_s = if engine.vram_roofline_gb_s > 0.0 {
            normalize_f64(engine.vram_roofline_gb_s)
        } else {
            compute_vram_roofline_gb_s(engine.mem_clock_khz, engine.mem_bus_width_bits)
        };
        let roofline = RooflineReport {
            mem_clock_khz: engine.mem_clock_khz,
            mem_bus_width_bits: engine.mem_bus_width_bits,
            vram_roofline_gb_s,
            ..RooflineReport::default()
        };
        (
            GpuPhasesUsPerStep::default(),
            Vec::new(),
            Vec::new(),
            roofline,
            VheadStatsReport::default(),
        )
    };

    let gs = &engine.fast_paths.gpu_sampler;
    let gpu_sampler = GpuSamplerStatsReport {
        gpu_sampler_attempts: gs.gpu_sampler_attempts,
        gpu_sampler_fallbacks_sentinel: gs.gpu_sampler_fallbacks_sentinel,
        gpu_sampler_fallbacks_banned: gs.gpu_sampler_fallbacks_banned,
        gpu_sampler_fallbacks_verify_replay: gs.gpu_sampler_fallbacks_verify_replay,
    };
    let gr = &engine.fast_paths.grammar;
    let grammar = GrammarStatsReport::from_counts(
        gr.unconstrained_steps,
        gr.constrained_steps,
        gr.activations,
        gr.rollbacks,
        gr.total_constrained_mask_ns,
    );
    let sx = &engine.fast_paths.suffix_lookup;
    let suffix_lookup = SuffixLookupStatsReport {
        probes: sx.probes,
        pure_hits: sx.pure_hits,
        tail_ext_hits: sx.tail_ext_hits,
        draft_tokens: sx.draft_tokens,
        accepted_tokens: sx.accepted_tokens,
    };
    let mtp_steps = engine.mtp.neural_spec_steps;
    let mtp_drafts = engine.mtp.neural_drafts;
    let mtp_accepted = engine.mtp.neural_accepted;
    let accept_rate = if mtp_drafts > 0 {
        normalize_f64(mtp_accepted as f64 / mtp_drafts as f64)
    } else {
        0.0
    };
    let mtp = MtpStatsReport {
        spec_steps: mtp_steps,
        total_drafts: mtp_drafts,
        total_accepted: mtp_accepted,
        accept_rate,
        calib_next_rate: normalize_f64(engine.calib_next_rate),
        calib_mean_obs: engine.calib_mean_obs.map(normalize_f64),
    };
    let lb = &engine.fast_paths.loop_breaker;
    let loop_breaker = LoopBreakerStatsReport {
        total: lb.total,
        observed: lb.observed,
        nudge_bans: lb.nudge_bans,
        force_close_rollbacks: lb.force_close_rollbacks,
        terminates: lb.terminates,
    };

    ProfileDetailReport {
        schema_version: PROFILE_SCHEMA_VERSION,
        gpu_phases_us_per_step,
        layers,
        expert_map,
        roofline,
        nvml,
        fast_paths: FastPathsReport {
            vhead,
            gpu_sampler,
            grammar,
            suffix_lookup,
            mtp,
            loop_breaker,
        },
        deepseek_v4_phase: engine.deepseek_v4_detail.clone(),
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchDetailReport {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    #[serde(flatten)]
    pub bench: BenchReport,
    #[serde(default)]
    pub load_ms: f64,
    #[serde(default)]
    pub load_s: f64,
    #[serde(default)]
    pub load_gb_s: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_config: Option<BenchRunConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile_detail: Option<ProfileDetailReport>,
}

impl BenchDetailReport {
    pub fn new(
        bench: BenchReport,
        load_ms: f64,
        load_gb_s: f64,
        run_config: Option<BenchRunConfig>,
        profile_detail: Option<ProfileDetailReport>,
    ) -> Self {
        let load_ms = normalize_f64(load_ms);
        Self {
            schema_version: PROFILE_SCHEMA_VERSION,
            bench,
            load_ms,
            load_s: normalize_f64(load_ms / 1000.0),
            load_gb_s: normalize_f64(load_gb_s),
            run_config: run_config.map(BenchRunConfig::sanitized),
            profile_detail,
        }
    }

    pub fn to_json(&self) -> Result<String, OracleError> {
        Ok(serde_json::to_string(self)?)
    }

    pub fn to_json_pretty(&self) -> Result<String, OracleError> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    pub fn from_json(raw: &str) -> Result<Self, OracleError> {
        Ok(serde_json::from_str(raw)?)
    }

    pub fn load(path: &Path) -> Result<Self, OracleError> {
        let raw = fs::read_to_string(path)?;
        Self::from_json(&raw)
    }

    pub fn save(&self, path: &Path) -> Result<(), OracleError> {
        fs::write(path, self.to_json_pretty()?)?;
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DiffOptions {
    pub threshold_pct: f64,
    pub layer_abs_floor_us: f64,
    pub fail_on_regress_pct: Option<f64>,
    pub strict: bool,
}

impl Default for DiffOptions {
    fn default() -> Self {
        Self {
            threshold_pct: 2.0,
            layer_abs_floor_us: 10.0,
            fail_on_regress_pct: None,
            strict: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetricDirection {
    HigherIsBetter,
    LowerIsBetter,
    Neutral,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum MetricStatus {
    Regressed,
    Improved,
    Ok,
}

impl MetricStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            MetricStatus::Regressed => "REGRESSED",
            MetricStatus::Improved => "IMPROVED",
            MetricStatus::Ok => "OK",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetricDelta {
    pub metric: String,
    pub unit: String,
    pub direction: MetricDirection,
    pub base: f64,
    pub cand: f64,
    pub delta: f64,
    pub pct: Option<f64>,
    pub status: MetricStatus,
}

impl MetricDelta {
    pub fn regression_pct(&self) -> Option<f64> {
        match self.direction {
            MetricDirection::HigherIsBetter => self.pct.map(|p| -p),
            MetricDirection::LowerIsBetter => self.pct,
            MetricDirection::Neutral => None,
        }
    }

    pub fn exceeds_fail_threshold(&self, limit_pct: f64) -> bool {
        match self.direction {
            MetricDirection::Neutral => false,
            MetricDirection::HigherIsBetter | MetricDirection::LowerIsBetter => {
                if let Some(reg_pct) = self.regression_pct() {
                    reg_pct > limit_pct
                } else {
                    self.status == MetricStatus::Regressed
                }
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExpertLayerDelta {
    pub expert_layer: usize,
    pub block_idx: usize,
    pub role: String,
    pub base_vram_slots: usize,
    pub cand_vram_slots: usize,
    pub vram_slots_delta: i64,
    pub base_decode_vram_hit_pct: f64,
    pub cand_decode_vram_hit_pct: f64,
    pub decode_vram_hit_pct_delta: f64,
    pub base_decode_disk_misses: u64,
    pub cand_decode_disk_misses: u64,
    pub decode_disk_misses_delta: i64,
    pub base_evictions: u64,
    pub cand_evictions: u64,
    pub evictions_delta: i64,
    pub base_disk_fallback_ms: f64,
    pub cand_disk_fallback_ms: f64,
    pub disk_fallback_ms_delta: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayerHotspotDiff {
    pub block_idx: usize,
    pub kind: String,
    pub expert_layer: Option<usize>,
    pub total_us: MetricDelta,
    pub regressed_sub_phases: Vec<MetricDelta>,
    pub max_regression_us: f64,
    pub expert_delta: Option<ExpertLayerDelta>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NvmlDiff {
    pub metrics: Vec<MetricDelta>,
    pub base_throttle_reasons: Vec<String>,
    pub cand_throttle_reasons: Vec<String>,
    pub added_throttle_reasons: Vec<String>,
    pub removed_throttle_reasons: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum SummaryVerdict {
    Pass,
    Improved,
    Regressed,
    Confounded,
}

impl SummaryVerdict {
    pub fn as_str(&self) -> &'static str {
        match self {
            SummaryVerdict::Pass => "PASS",
            SummaryVerdict::Improved => "IMPROVED",
            SummaryVerdict::Regressed => "REGRESSED",
            SummaryVerdict::Confounded => "CONFOUNDED",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchDiffReport {
    pub schema_version: u32,
    pub warnings: Vec<String>,
    pub confounders: Vec<String>,
    pub summary_verdict: SummaryVerdict,
    pub headline: Vec<MetricDelta>,
    pub phases: Vec<MetricDelta>,
    pub regressed_layers: Vec<LayerHotspotDiff>,
    pub expert_map_deltas: Vec<ExpertLayerDelta>,
    pub nvml_delta: Option<NvmlDiff>,
    pub fast_path_deltas: Vec<MetricDelta>,
}

impl BenchDiffReport {
    pub fn has_nvml_confounder(&self) -> bool {
        !self.confounders.is_empty()
    }

    pub fn should_fail(&self, opts: &DiffOptions) -> bool {
        let Some(limit_pct) = opts.fail_on_regress_pct else {
            return false;
        };
        if self.has_nvml_confounder() && !opts.strict {
            return false;
        }
        self.headline
            .iter()
            .chain(self.phases.iter())
            .any(|m| m.exceeds_fail_threshold(limit_pct))
    }

    pub fn to_json(&self) -> Result<String, OracleError> {
        Ok(serde_json::to_string(self)?)
    }

    pub fn to_json_pretty(&self) -> Result<String, OracleError> {
        Ok(serde_json::to_string_pretty(self)?)
    }
}

fn eval_metric(
    metric: &str,
    unit: &str,
    direction: MetricDirection,
    base: f64,
    cand: f64,
    threshold_pct: f64,
    abs_floor: f64,
) -> MetricDelta {
    let base = normalize_f64(base);
    let cand = normalize_f64(cand);
    let delta = normalize_f64(cand - base);
    let pct = if base.abs() > 1e-12 {
        Some(normalize_f64((delta / base.abs()) * 100.0))
    } else if cand == 0.0 {
        Some(0.0)
    } else {
        None
    };

    let status = match direction {
        MetricDirection::Neutral => MetricStatus::Ok,
        MetricDirection::HigherIsBetter | MetricDirection::LowerIsBetter => {
            if delta.abs() < abs_floor {
                MetricStatus::Ok
            } else if let Some(p) = pct {
                let regress_pct = match direction {
                    MetricDirection::HigherIsBetter => -p,
                    MetricDirection::LowerIsBetter => p,
                    MetricDirection::Neutral => 0.0,
                };
                if regress_pct > threshold_pct {
                    MetricStatus::Regressed
                } else if -regress_pct > threshold_pct {
                    MetricStatus::Improved
                } else {
                    MetricStatus::Ok
                }
            } else {
                let worse = match direction {
                    MetricDirection::HigherIsBetter => delta < 0.0,
                    MetricDirection::LowerIsBetter => delta > 0.0,
                    MetricDirection::Neutral => false,
                };
                if worse {
                    MetricStatus::Regressed
                } else {
                    MetricStatus::Improved
                }
            }
        }
    };

    MetricDelta {
        metric: metric.to_string(),
        unit: unit.to_string(),
        direction,
        base,
        cand,
        delta,
        pct,
        status,
    }
}

fn collect_throttle_reasons(summary: &NvmlBenchSummary) -> BTreeSet<String> {
    let mut set = BTreeSet::new();
    for r in &summary.throttle_reasons {
        let lower = r.trim().to_ascii_lowercase();
        if !lower.is_empty() {
            set.insert(lower);
        }
    }
    for snap in [summary.post_prefill.as_ref(), summary.post_decode.as_ref()]
        .into_iter()
        .flatten()
    {
        for r in &snap.throttle_reasons {
            let lower = r.trim().to_ascii_lowercase();
            if !lower.is_empty() && lower != "gpu_idle" {
                set.insert(lower);
            }
        }
    }
    let masks = [
        summary.throttle_reasons_mask,
        summary
            .post_prefill
            .as_ref()
            .and_then(|s| s.throttle_reasons_mask),
        summary
            .post_decode
            .as_ref()
            .and_then(|s| s.throttle_reasons_mask),
    ];
    for mask in masks.into_iter().flatten() {
        if (mask & NVML_THROTTLE_SW_POWER_CAP) != 0 {
            set.insert("sw_power_cap".to_string());
        }
        if (mask & NVML_THROTTLE_HW_SLOWDOWN) != 0 {
            set.insert("hw_slowdown".to_string());
        }
        if (mask & NVML_THROTTLE_SW_THERMAL_SLOWDOWN) != 0 {
            set.insert("sw_thermal_slowdown".to_string());
        }
        if (mask & NVML_THROTTLE_HW_THERMAL_SLOWDOWN) != 0 {
            set.insert("hw_thermal_slowdown".to_string());
        }
        if (mask & NVML_THROTTLE_HW_POWER_BRAKE_SLOWDOWN) != 0 {
            set.insert("hw_power_brake_slowdown".to_string());
        }
    }
    set
}

fn collect_config_warnings(
    base: &BenchDetailReport,
    cand: &BenchDetailReport,
    warnings: &mut Vec<String>,
) {
    if base.schema_version != cand.schema_version {
        warnings.push(format!(
            "schema_version mismatch: base={} cand={}",
            base.schema_version, cand.schema_version
        ));
    }
    if base.bench.device != cand.bench.device {
        warnings.push(format!(
            "device mismatch: base='{}' cand='{}'",
            base.bench.device, cand.bench.device
        ));
    }
    if base.bench.cc != cand.bench.cc {
        warnings.push(format!(
            "cc mismatch: base='{}' cand='{}'",
            base.bench.cc, cand.bench.cc
        ));
    }
    match (&base.run_config, &cand.run_config) {
        (Some(bc), Some(cc)) => {
            let b_model = sanitize_model_id(&bc.model_id);
            let c_model = sanitize_model_id(&cc.model_id);
            if b_model != c_model {
                warnings.push(format!(
                    "model_id mismatch: base='{b_model}' cand='{c_model}'"
                ));
            }
            if bc.arch != cc.arch {
                warnings.push(format!(
                    "arch mismatch: base='{}' cand='{}'",
                    bc.arch, cc.arch
                ));
            }
            if bc.prompt_len != cc.prompt_len {
                warnings.push(format!(
                    "prompt_len mismatch: base={} cand={}",
                    bc.prompt_len, cc.prompt_len
                ));
            }
            if bc.gen_len != cc.gen_len {
                warnings.push(format!(
                    "gen_len mismatch: base={} cand={}",
                    bc.gen_len, cc.gen_len
                ));
            }
            if bc.ctx_size != cc.ctx_size {
                warnings.push(format!(
                    "ctx_size mismatch: base={} cand={}",
                    bc.ctx_size, cc.ctx_size
                ));
            }
            if bc.kv_dtype != cc.kv_dtype {
                warnings.push(format!(
                    "kv_dtype mismatch: base='{}' cand='{}'",
                    bc.kv_dtype, cc.kv_dtype
                ));
            }
            if bc.spec_depth != cc.spec_depth {
                warnings.push(format!(
                    "spec_depth mismatch: base={} cand={}",
                    bc.spec_depth, cc.spec_depth
                ));
            }
            if bc.use_mtp != cc.use_mtp {
                warnings.push(format!(
                    "use_mtp mismatch: base={} cand={}",
                    bc.use_mtp, cc.use_mtp
                ));
            }
            if bc.profile_timestamps_enabled != cc.profile_timestamps_enabled {
                warnings.push(format!(
                    "profile_timestamps_enabled mismatch: base={} cand={}",
                    bc.profile_timestamps_enabled, cc.profile_timestamps_enabled
                ));
            }
        }
        (Some(_), None) => {
            warnings.push("run_config missing on candidate report".to_string());
        }
        (None, Some(_)) => {
            warnings.push("run_config missing on baseline report".to_string());
        }
        (None, None) => {}
    }

    match (&base.profile_detail, &cand.profile_detail) {
        (Some(bp), Some(cp)) => {
            if !bp.gpu_phases_us_per_step.lm_head_mode.is_empty()
                && !cp.gpu_phases_us_per_step.lm_head_mode.is_empty()
                && bp.gpu_phases_us_per_step.lm_head_mode != cp.gpu_phases_us_per_step.lm_head_mode
            {
                warnings.push(format!(
                    "lm_head_mode changed: base='{}' cand='{}'",
                    bp.gpu_phases_us_per_step.lm_head_mode, cp.gpu_phases_us_per_step.lm_head_mode
                ));
            }
            if !bp.gpu_phases_us_per_step.draft_head_mode.is_empty()
                && !cp.gpu_phases_us_per_step.draft_head_mode.is_empty()
                && bp.gpu_phases_us_per_step.draft_head_mode
                    != cp.gpu_phases_us_per_step.draft_head_mode
            {
                warnings.push(format!(
                    "draft_head_mode changed: base='{}' cand='{}'",
                    bp.gpu_phases_us_per_step.draft_head_mode,
                    cp.gpu_phases_us_per_step.draft_head_mode
                ));
            }
        }
        (Some(_), None) => {
            warnings.push("profile_detail missing on candidate report".to_string());
        }
        (None, Some(_)) => {
            warnings.push("profile_detail missing on baseline report".to_string());
        }
        (None, None) => {}
    }
}

fn compare_nvml(
    base_nvml: Option<&NvmlBenchSummary>,
    cand_nvml: Option<&NvmlBenchSummary>,
    opts: &DiffOptions,
    confounders: &mut Vec<String>,
) -> Option<NvmlDiff> {
    let base_reasons = base_nvml.map(collect_throttle_reasons).unwrap_or_default();
    let cand_reasons = cand_nvml.map(collect_throttle_reasons).unwrap_or_default();

    let newly_active: Vec<&str> = ACTIVE_THROTTLE_REASONS
        .iter()
        .copied()
        .filter(|r| cand_reasons.contains(*r) && !base_reasons.contains(*r))
        .collect();
    if !newly_active.is_empty() {
        confounders.push(format!(
            "NVML new active throttle reasons on candidate: {}",
            newly_active.join(", ")
        ));
    }

    if let (Some(bn), Some(cn)) = (base_nvml, cand_nvml) {
        if let (Some(b_sm), Some(c_sm)) = (bn.sm_clock_mhz, cn.sm_clock_mhz)
            && b_sm > 0
            && c_sm < b_sm
        {
            let drop_pct = ((b_sm - c_sm) as f64 / b_sm as f64) * 100.0;
            if drop_pct > NVML_SM_CLOCK_CONFOUNDER_DROP_PCT {
                confounders.push(format!(
                    "NVML SM clock dropped by {:.1}% ({} MHz -> {} MHz)",
                    drop_pct, b_sm, c_sm
                ));
            }
        }

        let mut metrics = Vec::new();
        if let (Some(b), Some(c)) = (bn.sm_clock_mhz, cn.sm_clock_mhz) {
            metrics.push(eval_metric(
                "sm_clock_mhz",
                "MHz",
                MetricDirection::Neutral,
                b as f64,
                c as f64,
                opts.threshold_pct,
                0.0,
            ));
        }
        if let (Some(b), Some(c)) = (bn.mem_clock_mhz, cn.mem_clock_mhz) {
            metrics.push(eval_metric(
                "mem_clock_mhz",
                "MHz",
                MetricDirection::Neutral,
                b as f64,
                c as f64,
                opts.threshold_pct,
                0.0,
            ));
        }
        if let (Some(b), Some(c)) = (bn.power_w, cn.power_w) {
            metrics.push(eval_metric(
                "power_w",
                "W",
                MetricDirection::Neutral,
                b,
                c,
                opts.threshold_pct,
                0.0,
            ));
        }
        if let (Some(b), Some(c)) = (bn.decode_avg_power_w, cn.decode_avg_power_w) {
            metrics.push(eval_metric(
                "decode_avg_power_w",
                "W",
                MetricDirection::Neutral,
                b,
                c,
                opts.threshold_pct,
                0.0,
            ));
        }
        if let (Some(b), Some(c)) = (bn.temp_c, cn.temp_c) {
            metrics.push(eval_metric(
                "temp_c",
                "C",
                MetricDirection::Neutral,
                b as f64,
                c as f64,
                opts.threshold_pct,
                0.0,
            ));
        }
        if let (Some(b), Some(c)) = (bn.peak_temp_c, cn.peak_temp_c) {
            metrics.push(eval_metric(
                "peak_temp_c",
                "C",
                MetricDirection::Neutral,
                b as f64,
                c as f64,
                opts.threshold_pct,
                0.0,
            ));
        }
        if let (Some(b), Some(c)) = (bn.vram_used_mib, cn.vram_used_mib) {
            metrics.push(eval_metric(
                "vram_used_mib",
                "MiB",
                MetricDirection::LowerIsBetter,
                b as f64,
                c as f64,
                opts.threshold_pct,
                0.0,
            ));
        }

        let added_throttle_reasons: Vec<String> =
            cand_reasons.difference(&base_reasons).cloned().collect();
        let removed_throttle_reasons: Vec<String> =
            base_reasons.difference(&cand_reasons).cloned().collect();

        return Some(NvmlDiff {
            metrics,
            base_throttle_reasons: base_reasons.into_iter().collect(),
            cand_throttle_reasons: cand_reasons.into_iter().collect(),
            added_throttle_reasons,
            removed_throttle_reasons,
        });
    }

    None
}

fn compare_expert_maps(
    base_map: &[ExpertLayerMapEntry],
    cand_map: &[ExpertLayerMapEntry],
) -> BTreeMap<usize, ExpertLayerDelta> {
    let base_by_layer: HashMap<usize, &ExpertLayerMapEntry> =
        base_map.iter().map(|e| (e.expert_layer, e)).collect();
    let mut out = BTreeMap::new();
    for c in cand_map {
        let Some(b) = base_by_layer.get(&c.expert_layer) else {
            continue;
        };
        let delta = ExpertLayerDelta {
            expert_layer: c.expert_layer,
            block_idx: c.block_idx,
            role: if !c.role.is_empty() {
                c.role.clone()
            } else {
                b.role.clone()
            },
            base_vram_slots: b.vram_slots,
            cand_vram_slots: c.vram_slots,
            vram_slots_delta: c.vram_slots as i64 - b.vram_slots as i64,
            base_decode_vram_hit_pct: normalize_f64(b.decode_vram_hit_pct),
            cand_decode_vram_hit_pct: normalize_f64(c.decode_vram_hit_pct),
            decode_vram_hit_pct_delta: normalize_f64(c.decode_vram_hit_pct - b.decode_vram_hit_pct),
            base_decode_disk_misses: b.decode_disk_misses,
            cand_decode_disk_misses: c.decode_disk_misses,
            decode_disk_misses_delta: c.decode_disk_misses as i64 - b.decode_disk_misses as i64,
            base_evictions: b.evictions,
            cand_evictions: c.evictions,
            evictions_delta: c.evictions as i64 - b.evictions as i64,
            base_disk_fallback_ms: normalize_f64(b.disk_fallback_ms),
            cand_disk_fallback_ms: normalize_f64(c.disk_fallback_ms),
            disk_fallback_ms_delta: normalize_f64(c.disk_fallback_ms - b.disk_fallback_ms),
        };
        out.insert(c.expert_layer, delta);
    }
    out
}

fn compare_gpu_phases(
    base: &GpuPhasesUsPerStep,
    cand: &GpuPhasesUsPerStep,
    opts: &DiffOptions,
) -> Vec<MetricDelta> {
    let entries: [(&str, MetricDirection, f64, f64); 14] = [
        (
            "step_gpu_total_us",
            MetricDirection::LowerIsBetter,
            base.step_gpu_total_us,
            cand.step_gpu_total_us,
        ),
        (
            "gdp_linear_us",
            MetricDirection::LowerIsBetter,
            base.gdp_linear_us,
            cand.gdp_linear_us,
        ),
        (
            "gdp_scan_us",
            MetricDirection::LowerIsBetter,
            base.gdp_scan_us,
            cand.gdp_scan_us,
        ),
        (
            "sdsa_us",
            MetricDirection::LowerIsBetter,
            base.sdsa_us,
            cand.sdsa_us,
        ),
        (
            "shexp_us",
            MetricDirection::LowerIsBetter,
            base.shexp_us,
            cand.shexp_us,
        ),
        (
            "mlp_us",
            MetricDirection::LowerIsBetter,
            base.mlp_us,
            cand.mlp_us,
        ),
        (
            "moe_router_us",
            MetricDirection::LowerIsBetter,
            base.moe_router_us,
            cand.moe_router_us,
        ),
        (
            "moe_gpu_us",
            MetricDirection::LowerIsBetter,
            base.moe_gpu_us,
            cand.moe_gpu_us,
        ),
        (
            "moe_finish_us",
            MetricDirection::LowerIsBetter,
            base.moe_finish_us,
            cand.moe_finish_us,
        ),
        (
            "bell_wait_exposed_us",
            MetricDirection::LowerIsBetter,
            base.bell_wait_exposed_us,
            cand.bell_wait_exposed_us,
        ),
        (
            "bell_overlapped_us",
            MetricDirection::Neutral,
            base.bell_overlapped_us,
            cand.bell_overlapped_us,
        ),
        (
            "lm_head_us",
            MetricDirection::LowerIsBetter,
            base.lm_head_us,
            cand.lm_head_us,
        ),
        (
            "draft_backbone_us",
            MetricDirection::LowerIsBetter,
            base.draft_backbone_us,
            cand.draft_backbone_us,
        ),
        (
            "draft_head_us",
            MetricDirection::LowerIsBetter,
            base.draft_head_us,
            cand.draft_head_us,
        ),
    ];

    let mut phases: Vec<MetricDelta> = entries
        .into_iter()
        .chain(std::iter::once((
            "sampler_us",
            MetricDirection::LowerIsBetter,
            base.sampler_us,
            cand.sampler_us,
        )))
        .map(|(name, dir, b, c)| {
            let floor = if b == 0.0 && c != 0.0 {
                opts.layer_abs_floor_us
            } else {
                0.0
            };
            eval_metric(name, "us", dir, b, c, opts.threshold_pct, floor)
        })
        .collect();

    phases.sort_by(|a, b| {
        (b.status == MetricStatus::Regressed)
            .cmp(&(a.status == MetricStatus::Regressed))
            .then_with(|| b.delta.total_cmp(&a.delta))
            .then_with(|| a.metric.cmp(&b.metric))
    });
    phases
}

fn compare_layers(
    base_layers: &[LayerGpuTimingEntry],
    cand_layers: &[LayerGpuTimingEntry],
    expert_deltas: &BTreeMap<usize, ExpertLayerDelta>,
    opts: &DiffOptions,
) -> Vec<LayerHotspotDiff> {
    let base_by_key: HashMap<(usize, &str), &LayerGpuTimingEntry> = base_layers
        .iter()
        .map(|l| ((l.block_idx, l.kind.as_str()), l))
        .collect();

    let mut hotspots = Vec::new();
    for c in cand_layers {
        let Some(b) = base_by_key.get(&(c.block_idx, c.kind.as_str())) else {
            continue;
        };
        let total_us = eval_metric(
            "total_us",
            "us",
            MetricDirection::LowerIsBetter,
            b.total_us,
            c.total_us,
            opts.threshold_pct,
            opts.layer_abs_floor_us,
        );

        let sub_checks = [
            ("gdp_linear_us", b.gdp_linear_us, c.gdp_linear_us),
            ("gdp_scan_us", b.gdp_scan_us, c.gdp_scan_us),
            ("sdsa_us", b.sdsa_us, c.sdsa_us),
            ("shexp_us", b.shexp_us, c.shexp_us),
            ("mlp_us", b.mlp_us, c.mlp_us),
            ("moe_router_us", b.moe_router_us, c.moe_router_us),
            ("moe_gpu_us", b.moe_gpu_us, c.moe_gpu_us),
            (
                "bell_wait_exposed_us",
                b.bell_wait_exposed_us,
                c.bell_wait_exposed_us,
            ),
            ("moe_finish_us", b.moe_finish_us, c.moe_finish_us),
        ];

        let mut regressed_sub_phases: Vec<MetricDelta> = sub_checks
            .into_iter()
            .map(|(name, bv, cv)| {
                eval_metric(
                    name,
                    "us",
                    MetricDirection::LowerIsBetter,
                    bv,
                    cv,
                    opts.threshold_pct,
                    opts.layer_abs_floor_us,
                )
            })
            .filter(|m| m.status == MetricStatus::Regressed)
            .collect();

        if total_us.status != MetricStatus::Regressed && regressed_sub_phases.is_empty() {
            continue;
        }

        regressed_sub_phases.sort_by(|a, b| {
            b.delta
                .total_cmp(&a.delta)
                .then_with(|| a.metric.cmp(&b.metric))
        });

        let mut max_regression_us = if total_us.status == MetricStatus::Regressed {
            total_us.delta
        } else {
            0.0
        };
        for sub in &regressed_sub_phases {
            if sub.delta > max_regression_us {
                max_regression_us = sub.delta;
            }
        }

        let expert_layer = c.expert_layer.or(b.expert_layer);
        let expert_delta = expert_layer
            .and_then(|el| expert_deltas.get(&el).cloned())
            .or_else(|| {
                expert_deltas
                    .values()
                    .find(|d| d.block_idx == c.block_idx && d.role == "backbone")
                    .cloned()
            });

        hotspots.push(LayerHotspotDiff {
            block_idx: c.block_idx,
            kind: c.kind.clone(),
            expert_layer,
            total_us,
            regressed_sub_phases,
            max_regression_us,
            expert_delta,
        });
    }

    hotspots.sort_by(|a, b| {
        b.max_regression_us
            .total_cmp(&a.max_regression_us)
            .then_with(|| b.total_us.delta.total_cmp(&a.total_us.delta))
            .then_with(|| a.block_idx.cmp(&b.block_idx))
    });
    hotspots
}

fn compare_fast_paths(
    base: &FastPathsReport,
    cand: &FastPathsReport,
    opts: &DiffOptions,
) -> Vec<MetricDelta> {
    let items: [(&str, &str, MetricDirection, f64, f64); 12] = [
        (
            "vhead_fallback_col_rate_pct",
            "%",
            MetricDirection::LowerIsBetter,
            base.vhead.fallback_col_rate_pct(),
            cand.vhead.fallback_col_rate_pct(),
        ),
        (
            "vhead_avg_rescored_rows",
            "rows",
            MetricDirection::LowerIsBetter,
            base.vhead.vhead_avg_rescored_rows,
            cand.vhead.vhead_avg_rescored_rows,
        ),
        (
            "gpu_sampler_fallbacks_sentinel",
            "count",
            MetricDirection::LowerIsBetter,
            base.gpu_sampler.gpu_sampler_fallbacks_sentinel as f64,
            cand.gpu_sampler.gpu_sampler_fallbacks_sentinel as f64,
        ),
        (
            "gpu_sampler_fallbacks_banned",
            "count",
            MetricDirection::LowerIsBetter,
            base.gpu_sampler.gpu_sampler_fallbacks_banned as f64,
            cand.gpu_sampler.gpu_sampler_fallbacks_banned as f64,
        ),
        (
            "gpu_sampler_fallbacks_verify_replay",
            "count",
            MetricDirection::LowerIsBetter,
            base.gpu_sampler.gpu_sampler_fallbacks_verify_replay as f64,
            cand.gpu_sampler.gpu_sampler_fallbacks_verify_replay as f64,
        ),
        (
            "grammar_total_mask_ms",
            "ms",
            MetricDirection::LowerIsBetter,
            base.grammar.total_mask_ms,
            cand.grammar.total_mask_ms,
        ),
        (
            "grammar_avg_constrained_mask_us",
            "us",
            MetricDirection::LowerIsBetter,
            base.grammar.avg_constrained_mask_us,
            cand.grammar.avg_constrained_mask_us,
        ),
        (
            "grammar_rollbacks",
            "count",
            MetricDirection::LowerIsBetter,
            base.grammar.rollbacks as f64,
            cand.grammar.rollbacks as f64,
        ),
        (
            "suffix_hit_rate_pct",
            "%",
            MetricDirection::HigherIsBetter,
            base.suffix_lookup.hit_rate_pct(),
            cand.suffix_lookup.hit_rate_pct(),
        ),
        (
            "suffix_accept_rate_pct",
            "%",
            MetricDirection::HigherIsBetter,
            base.suffix_lookup.accept_rate_pct(),
            cand.suffix_lookup.accept_rate_pct(),
        ),
        (
            "mtp_accept_rate",
            "",
            MetricDirection::HigherIsBetter,
            base.mtp.accept_rate,
            cand.mtp.accept_rate,
        ),
        (
            "loop_breaker_total",
            "count",
            MetricDirection::LowerIsBetter,
            base.loop_breaker.total as f64,
            cand.loop_breaker.total as f64,
        ),
    ];

    items
        .into_iter()
        .map(|(name, unit, dir, b, c)| eval_metric(name, unit, dir, b, c, opts.threshold_pct, 0.0))
        .collect()
}

pub fn compare_bench_reports(
    base: &BenchDetailReport,
    cand: &BenchDetailReport,
    opts: &DiffOptions,
) -> BenchDiffReport {
    let mut warnings = Vec::new();
    let mut confounders = Vec::new();
    collect_config_warnings(base, cand, &mut warnings);

    let mut headline = vec![
        eval_metric(
            "decode_tok_s",
            "tok/s",
            MetricDirection::HigherIsBetter,
            base.bench.decode_tok_s,
            cand.bench.decode_tok_s,
            opts.threshold_pct,
            0.0,
        ),
        eval_metric(
            "tpot_ms",
            "ms",
            MetricDirection::LowerIsBetter,
            base.bench.tpot_ms,
            cand.bench.tpot_ms,
            opts.threshold_pct,
            0.0,
        ),
        eval_metric(
            "ttft_ms",
            "ms",
            MetricDirection::LowerIsBetter,
            base.bench.ttft_ms,
            cand.bench.ttft_ms,
            opts.threshold_pct,
            0.0,
        ),
        eval_metric(
            "prefill_tok_s",
            "tok/s",
            MetricDirection::HigherIsBetter,
            base.bench.prefill_tok_s,
            cand.bench.prefill_tok_s,
            opts.threshold_pct,
            0.0,
        ),
    ];
    if let (Some(bj), Some(cj)) = (base.bench.steady_j_per_tok, cand.bench.steady_j_per_tok) {
        headline.push(eval_metric(
            "steady_j_per_tok",
            "J/tok",
            MetricDirection::LowerIsBetter,
            bj,
            cj,
            opts.threshold_pct,
            0.0,
        ));
    }
    headline.push(eval_metric(
        "vram_peak_mib",
        "MiB",
        MetricDirection::LowerIsBetter,
        base.bench.vram_peak_mib as f64,
        cand.bench.vram_peak_mib as f64,
        opts.threshold_pct,
        0.0,
    ));

    let base_nvml = base.profile_detail.as_ref().and_then(|p| p.nvml.as_ref());
    let cand_nvml = cand.profile_detail.as_ref().and_then(|p| p.nvml.as_ref());
    let nvml_delta = compare_nvml(base_nvml, cand_nvml, opts, &mut confounders);

    let (phases, regressed_layers, expert_map_deltas, fast_path_deltas) =
        if let (Some(bp), Some(cp)) = (&base.profile_detail, &cand.profile_detail) {
            headline.push(eval_metric(
                "achieved_vram_gb_s_gpu_active",
                "GB/s",
                MetricDirection::HigherIsBetter,
                bp.roofline.achieved_vram_gb_s_gpu_active,
                cp.roofline.achieved_vram_gb_s_gpu_active,
                opts.threshold_pct,
                0.0,
            ));
            headline.push(eval_metric(
                "vram_roofline_util_pct",
                "%",
                MetricDirection::HigherIsBetter,
                bp.roofline.vram_roofline_util_pct,
                cp.roofline.vram_roofline_util_pct,
                opts.threshold_pct,
                0.0,
            ));

            let phases =
                compare_gpu_phases(&bp.gpu_phases_us_per_step, &cp.gpu_phases_us_per_step, opts);
            let expert_map_all = compare_expert_maps(&bp.expert_map, &cp.expert_map);
            let regressed_layers = compare_layers(&bp.layers, &cp.layers, &expert_map_all, opts);

            let mut expert_map_deltas: Vec<ExpertLayerDelta> = expert_map_all
                .into_values()
                .filter(|d| {
                    d.vram_slots_delta != 0
                        || d.decode_disk_misses_delta != 0
                        || d.evictions_delta != 0
                        || d.decode_vram_hit_pct_delta.abs() > opts.threshold_pct
                        || d.disk_fallback_ms_delta.abs() > 0.1
                })
                .collect();
            expert_map_deltas.sort_by(|a, b| {
                b.decode_disk_misses_delta
                    .cmp(&a.decode_disk_misses_delta)
                    .then_with(|| {
                        a.decode_vram_hit_pct_delta
                            .total_cmp(&b.decode_vram_hit_pct_delta)
                    })
                    .then_with(|| a.vram_slots_delta.cmp(&b.vram_slots_delta))
                    .then_with(|| a.expert_layer.cmp(&b.expert_layer))
            });

            let fast_path_deltas = compare_fast_paths(&bp.fast_paths, &cp.fast_paths, opts);
            (
                phases,
                regressed_layers,
                expert_map_deltas,
                fast_path_deltas,
            )
        } else {
            (Vec::new(), Vec::new(), Vec::new(), Vec::new())
        };

    let any_regressed = headline
        .iter()
        .chain(phases.iter())
        .any(|m| m.status == MetricStatus::Regressed);
    let any_improved = headline
        .iter()
        .chain(phases.iter())
        .any(|m| m.status == MetricStatus::Improved);
    let has_confounder = !confounders.is_empty();

    let summary_verdict = if any_regressed {
        if has_confounder && !opts.strict {
            SummaryVerdict::Confounded
        } else {
            SummaryVerdict::Regressed
        }
    } else if has_confounder {
        SummaryVerdict::Confounded
    } else if any_improved {
        SummaryVerdict::Improved
    } else {
        SummaryVerdict::Pass
    };

    BenchDiffReport {
        schema_version: PROFILE_SCHEMA_VERSION,
        warnings,
        confounders,
        summary_verdict,
        headline,
        phases,
        regressed_layers,
        expert_map_deltas,
        nvml_delta,
        fast_path_deltas,
    }
}

fn format_metric_value(v: f64, unit: &str, signed: bool) -> String {
    let v = normalize_f64(v);
    match unit {
        "count" | "MiB" | "MHz" | "C" if (v - v.round()).abs() < 1e-6 => {
            if signed {
                format!("{:+.0}", v)
            } else {
                format!("{:.0}", v)
            }
        }
        "J/tok" | "" => {
            if signed {
                format!("{:+.3}", v)
            } else {
                format!("{:.3}", v)
            }
        }
        _ => {
            if signed {
                format!("{:+.2}", v)
            } else {
                format!("{:.2}", v)
            }
        }
    }
}

fn format_pct(pct: Option<f64>) -> String {
    match pct {
        Some(p) => {
            let p = if p.abs() < 1e-9 { 0.0 } else { p };
            format!("{:+.2}%", p)
        }
        None => "n/a".to_string(),
    }
}

fn format_metric_label(m: &MetricDelta) -> String {
    if m.unit.is_empty() {
        m.metric.clone()
    } else {
        format!("{} ({})", m.metric, m.unit)
    }
}

fn write_metric_table(out: &mut String, title: &str, rows: &[MetricDelta]) {
    if rows.is_empty() {
        return;
    }
    let formatted: Vec<(String, String, String, String, String, &str)> = rows
        .iter()
        .map(|m| {
            (
                format_metric_label(m),
                format_metric_value(m.base, &m.unit, false),
                format_metric_value(m.cand, &m.unit, false),
                format_metric_value(m.delta, &m.unit, true),
                format_pct(m.pct),
                m.status.as_str(),
            )
        })
        .collect();

    let w_metric = formatted
        .iter()
        .map(|r| r.0.len())
        .max()
        .unwrap_or(6)
        .max("METRIC".len());
    let w_base = formatted
        .iter()
        .map(|r| r.1.len())
        .max()
        .unwrap_or(4)
        .max("BASE".len())
        .max(10);
    let w_cand = formatted
        .iter()
        .map(|r| r.2.len())
        .max()
        .unwrap_or(4)
        .max("CAND".len())
        .max(10);
    let w_delta = formatted
        .iter()
        .map(|r| r.3.len())
        .max()
        .unwrap_or(5)
        .max("DELTA".len())
        .max(10);
    let w_pct = formatted
        .iter()
        .map(|r| r.4.len())
        .max()
        .unwrap_or(3)
        .max("PCT".len())
        .max(8);
    let w_status = formatted
        .iter()
        .map(|r| r.5.len())
        .max()
        .unwrap_or(6)
        .max("STATUS".len())
        .max(9);

    let _ = writeln!(out, "{title}");
    let _ = writeln!(
        out,
        "{:<w_metric$} | {:>w_base$} | {:>w_cand$} | {:>w_delta$} | {:>w_pct$} | {:<w_status$}",
        "METRIC", "BASE", "CAND", "DELTA", "PCT", "STATUS"
    );
    let _ = writeln!(
        out,
        "{}-+-{}-+-{}-+-{}-+-{}-+-{}",
        "-".repeat(w_metric),
        "-".repeat(w_base),
        "-".repeat(w_cand),
        "-".repeat(w_delta),
        "-".repeat(w_pct),
        "-".repeat(w_status),
    );
    for (metric, base, cand, delta, pct, status) in formatted {
        let _ = writeln!(
            out,
            "{:<w_metric$} | {:>w_base$} | {:>w_cand$} | {:>w_delta$} | {:>w_pct$} | {:<w_status$}",
            metric, base, cand, delta, pct, status
        );
    }
    out.push('\n');
}

fn format_expert_annotation(ed: Option<&ExpertLayerDelta>) -> String {
    let Some(d) = ed else {
        return "-".to_string();
    };
    format!(
        "slots={}->{} hit={:.1}%->{:.1}% disk={}->{}",
        d.base_vram_slots,
        d.cand_vram_slots,
        d.base_decode_vram_hit_pct,
        d.cand_decode_vram_hit_pct,
        d.base_decode_disk_misses,
        d.cand_decode_disk_misses,
    )
}

fn write_regressed_layers_table(out: &mut String, layers: &[LayerHotspotDiff]) {
    if layers.is_empty() {
        return;
    }
    let mut rows: Vec<(String, String, String, String, String, String, String)> = Vec::new();
    for layer in layers {
        let layer_label = match layer.expert_layer {
            Some(el) => format!("L{:02} {} (e{})", layer.block_idx, layer.kind, el),
            None => format!("L{:02} {}", layer.block_idx, layer.kind),
        };
        let expert_note = format_expert_annotation(layer.expert_delta.as_ref());
        if layer.total_us.status == MetricStatus::Regressed {
            rows.push((
                layer_label.clone(),
                format_metric_label(&layer.total_us),
                format_metric_value(layer.total_us.base, &layer.total_us.unit, false),
                format_metric_value(layer.total_us.cand, &layer.total_us.unit, false),
                format_metric_value(layer.total_us.delta, &layer.total_us.unit, true),
                format_pct(layer.total_us.pct),
                expert_note.clone(),
            ));
        }
        for sub in &layer.regressed_sub_phases {
            rows.push((
                layer_label.clone(),
                format_metric_label(sub),
                format_metric_value(sub.base, &sub.unit, false),
                format_metric_value(sub.cand, &sub.unit, false),
                format_metric_value(sub.delta, &sub.unit, true),
                format_pct(sub.pct),
                expert_note.clone(),
            ));
        }
    }
    if rows.is_empty() {
        return;
    }

    let w_layer = rows
        .iter()
        .map(|r| r.0.len())
        .max()
        .unwrap_or(5)
        .max("LAYER".len());
    let w_metric = rows
        .iter()
        .map(|r| r.1.len())
        .max()
        .unwrap_or(6)
        .max("METRIC".len());
    let w_base = rows
        .iter()
        .map(|r| r.2.len())
        .max()
        .unwrap_or(4)
        .max("BASE".len())
        .max(10);
    let w_cand = rows
        .iter()
        .map(|r| r.3.len())
        .max()
        .unwrap_or(4)
        .max("CAND".len())
        .max(10);
    let w_delta = rows
        .iter()
        .map(|r| r.4.len())
        .max()
        .unwrap_or(5)
        .max("DELTA".len())
        .max(10);
    let w_pct = rows
        .iter()
        .map(|r| r.5.len())
        .max()
        .unwrap_or(3)
        .max("PCT".len())
        .max(8);
    let w_exp = rows
        .iter()
        .map(|r| r.6.len())
        .max()
        .unwrap_or(12)
        .max("EXPERT_DELTA".len());

    let _ = writeln!(out, "REGRESSED LAYERS");
    let _ = writeln!(
        out,
        "{:<w_layer$} | {:<w_metric$} | {:>w_base$} | {:>w_cand$} | {:>w_delta$} | {:>w_pct$} | {:<w_exp$}",
        "LAYER", "METRIC", "BASE", "CAND", "DELTA", "PCT", "EXPERT_DELTA"
    );
    let _ = writeln!(
        out,
        "{}-+-{}-+-{}-+-{}-+-{}-+-{}-+-{}",
        "-".repeat(w_layer),
        "-".repeat(w_metric),
        "-".repeat(w_base),
        "-".repeat(w_cand),
        "-".repeat(w_delta),
        "-".repeat(w_pct),
        "-".repeat(w_exp),
    );
    for (layer, metric, base, cand, delta, pct, exp) in rows {
        let _ = writeln!(
            out,
            "{:<w_layer$} | {:<w_metric$} | {:>w_base$} | {:>w_cand$} | {:>w_delta$} | {:>w_pct$} | {:<w_exp$}",
            layer, metric, base, cand, delta, pct, exp
        );
    }
    out.push('\n');
}

fn write_expert_deltas_table(out: &mut String, deltas: &[ExpertLayerDelta]) {
    if deltas.is_empty() {
        return;
    }
    let rows: Vec<(String, String, String, String, String, String)> = deltas
        .iter()
        .map(|d| {
            (
                format!("e{} (b{} {})", d.expert_layer, d.block_idx, d.role),
                format!("{} -> {}", d.base_vram_slots, d.cand_vram_slots),
                format!(
                    "{:.1}% -> {:.1}%",
                    d.base_decode_vram_hit_pct, d.cand_decode_vram_hit_pct
                ),
                format!(
                    "{} -> {}",
                    d.base_decode_disk_misses, d.cand_decode_disk_misses
                ),
                format!("{} -> {}", d.base_evictions, d.cand_evictions),
                format!(
                    "{:.2} -> {:.2}",
                    d.base_disk_fallback_ms, d.cand_disk_fallback_ms
                ),
            )
        })
        .collect();

    let w_layer = rows
        .iter()
        .map(|r| r.0.len())
        .max()
        .unwrap_or(5)
        .max("LAYER".len());
    let w_slots = rows
        .iter()
        .map(|r| r.1.len())
        .max()
        .unwrap_or(5)
        .max("SLOTS".len());
    let w_hit = rows
        .iter()
        .map(|r| r.2.len())
        .max()
        .unwrap_or(7)
        .max("HIT_PCT".len());
    let w_disk = rows
        .iter()
        .map(|r| r.3.len())
        .max()
        .unwrap_or(9)
        .max("DISK_MISS".len());
    let w_evict = rows
        .iter()
        .map(|r| r.4.len())
        .max()
        .unwrap_or(9)
        .max("EVICTIONS".len());
    let w_fb = rows
        .iter()
        .map(|r| r.5.len())
        .max()
        .unwrap_or(11)
        .max("FALLBACK_MS".len());

    let _ = writeln!(out, "EXPERT MAP DELTAS");
    let _ = writeln!(
        out,
        "{:<w_layer$} | {:<w_slots$} | {:<w_hit$} | {:<w_disk$} | {:<w_evict$} | {:<w_fb$}",
        "LAYER", "SLOTS", "HIT_PCT", "DISK_MISS", "EVICTIONS", "FALLBACK_MS"
    );
    let _ = writeln!(
        out,
        "{}-+-{}-+-{}-+-{}-+-{}-+-{}",
        "-".repeat(w_layer),
        "-".repeat(w_slots),
        "-".repeat(w_hit),
        "-".repeat(w_disk),
        "-".repeat(w_evict),
        "-".repeat(w_fb),
    );
    for (layer, slots, hit, disk, evict, fb) in rows {
        let _ = writeln!(
            out,
            "{:<w_layer$} | {:<w_slots$} | {:<w_hit$} | {:<w_disk$} | {:<w_evict$} | {:<w_fb$}",
            layer, slots, hit, disk, evict, fb
        );
    }
    out.push('\n');
}

pub fn format_diff_table(diff: &BenchDiffReport) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "VERDICT: {}", diff.summary_verdict.as_str());
    out.push('\n');

    if !diff.warnings.is_empty() {
        let _ = writeln!(out, "WARNINGS:");
        for w in &diff.warnings {
            let _ = writeln!(out, "  - {w}");
        }
        out.push('\n');
    }

    if !diff.confounders.is_empty() {
        let _ = writeln!(out, "CONFOUNDERS:");
        for c in &diff.confounders {
            let _ = writeln!(out, "  - {c}");
        }
        out.push('\n');
    }

    write_metric_table(&mut out, "HEADLINE", &diff.headline);
    write_metric_table(&mut out, "GPU PHASES (us/step)", &diff.phases);
    write_regressed_layers_table(&mut out, &diff.regressed_layers);
    write_expert_deltas_table(&mut out, &diff.expert_map_deltas);

    if let Some(nvml) = &diff.nvml_delta {
        write_metric_table(&mut out, "NVML", &nvml.metrics);
        let _ = writeln!(
            out,
            "throttle_reasons: base=[{}] cand=[{}] added=[{}] removed=[{}]",
            nvml.base_throttle_reasons.join(", "),
            nvml.cand_throttle_reasons.join(", "),
            nvml.added_throttle_reasons.join(", "),
            nvml.removed_throttle_reasons.join(", "),
        );
        out.push('\n');
    }

    write_metric_table(&mut out, "FAST PATHS", &diff.fast_path_deltas);

    while out.ends_with("\n\n") {
        out.pop();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_bench_report() -> BenchReport {
        BenchReport {
            device: "Demo GPU 24GB".to_string(),
            cc: "12.0".to_string(),
            ttft_ms: 120.0,
            tpot_ms: 8.0,
            decode_tok_s: 125.0,
            prefill_tok_s: 4000.0,
            steady_j_per_tok: Some(1.2),
            vram_peak_mib: 20480,
            ram_peak_mib: 8192,
            zswap_delta_pages: 0,
            expert_vram_hit_pct: 88.0,
            host_cpu_pct: 35.0,
            oracle_kl_div: Some(0.0002),
        }
    }

    fn sample_detail_report() -> BenchDetailReport {
        let run_config = BenchRunConfig {
            model_id: "/weights/org/demo-hybrid-q8".to_string(),
            arch: "Mistral5Hybrid".to_string(),
            prompt_len: 128,
            gen_len: 128,
            ctx_size: 4096,
            kv_dtype: "fp8".to_string(),
            spec_depth: 3,
            use_mtp: true,
            profile_timestamps_enabled: true,
        };
        let profile_detail = ProfileDetailReport {
            schema_version: PROFILE_SCHEMA_VERSION,
            gpu_phases_us_per_step: GpuPhasesUsPerStep {
                decode_k1_steps: 40,
                verify_steps: 24,
                gdp_linear_us: 900.0,
                gdp_scan_us: 600.0,
                sdsa_us: 750.0,
                shexp_us: 320.0,
                mlp_us: 110.0,
                moe_router_us: 210.0,
                moe_gpu_us: 1400.0,
                moe_finish_us: 180.0,
                bell_wait_exposed_us: 80.0,
                bell_overlapped_us: 650.0,
                lm_head_us: 240.0,
                lm_head_mode: "mx_vhead".to_string(),
                draft_backbone_us: 300.0,
                draft_head_us: 95.0,
                draft_head_mode: "mx_screen_top1".to_string(),
                sampler_us: 45.0,
                step_gpu_total_us: 5230.0,
            },
            layers: vec![
                LayerGpuTimingEntry {
                    block_idx: 0,
                    kind: "gdp_moe".to_string(),
                    expert_layer: Some(0),
                    calls: 64,
                    gdp_linear_us: 40.0,
                    gdp_scan_us: 30.0,
                    sdsa_us: 0.0,
                    shexp_us: 15.0,
                    mlp_us: 0.0,
                    moe_router_us: 10.0,
                    moe_gpu_us: 65.0,
                    bell_wait_exposed_us: 20.0,
                    bell_overlapped_us: 50.0,
                    moe_finish_us: 8.0,
                    total_us: 188.0,
                },
                LayerGpuTimingEntry {
                    block_idx: 1,
                    kind: "sdsa_moe".to_string(),
                    expert_layer: Some(1),
                    calls: 64,
                    gdp_linear_us: 0.0,
                    gdp_scan_us: 0.0,
                    sdsa_us: 55.0,
                    shexp_us: 12.0,
                    mlp_us: 0.0,
                    moe_router_us: 9.0,
                    moe_gpu_us: 70.0,
                    bell_wait_exposed_us: 1.0,
                    bell_overlapped_us: 40.0,
                    moe_finish_us: 7.0,
                    total_us: 154.0,
                },
            ],
            expert_map: vec![
                ExpertLayerMapEntry {
                    expert_layer: 0,
                    block_idx: 0,
                    role: "backbone".to_string(),
                    vram_slots: 128,
                    total_experts: 512,
                    ram_mapped_experts: 512,
                    all_resident: false,
                    decode_vram_hits: 460,
                    decode_ram_hits: 40,
                    decode_disk_misses: 0,
                    decode_vram_hit_pct: 92.0,
                    total_vram_hits: 920,
                    total_ram_hits: 80,
                    total_disk_misses: 0,
                    promotions: 8,
                    evictions: 8,
                    disk_fallback_ms: 0.0,
                },
                ExpertLayerMapEntry {
                    expert_layer: 1,
                    block_idx: 1,
                    role: "backbone".to_string(),
                    vram_slots: 128,
                    total_experts: 512,
                    ram_mapped_experts: 512,
                    all_resident: false,
                    decode_vram_hits: 440,
                    decode_ram_hits: 60,
                    decode_disk_misses: 0,
                    decode_vram_hit_pct: 88.0,
                    total_vram_hits: 880,
                    total_ram_hits: 120,
                    total_disk_misses: 0,
                    promotions: 6,
                    evictions: 6,
                    disk_fallback_ms: 0.0,
                },
            ],
            roofline: RooflineReport {
                mem_clock_khz: 14_000_000,
                mem_bus_width_bits: 256,
                vram_roofline_gb_s: compute_vram_roofline_gb_s(14_000_000, 256),
                achieved_vram_gb_s_gpu_active: 720.0,
                achieved_vram_gb_s_wall: 640.0,
                vram_roofline_util_pct: 80.36,
                achieved_cpu_bell_gb_s: 68.5,
                avg_gpu_bytes_per_step: 3_600_000_000,
            },
            nvml: Some(NvmlBenchSummary {
                power_w: Some(150.0),
                decode_avg_power_w: Some(148.0),
                sm_clock_mhz: Some(2400),
                max_sm_clock_mhz: Some(2600),
                mem_clock_mhz: Some(14000),
                max_mem_clock_mhz: Some(14000),
                temp_c: Some(68),
                peak_temp_c: Some(71),
                vram_used_mib: Some(20480),
                vram_total_mib: Some(24576),
                throttle_reasons_mask: Some(0),
                throttle_reasons: Vec::new(),
                post_prefill: Some(NvmlSnapshotReport {
                    power_w: Some(155.0),
                    sm_clock_mhz: Some(2420),
                    max_sm_clock_mhz: Some(2600),
                    mem_clock_mhz: Some(14000),
                    max_mem_clock_mhz: Some(14000),
                    temp_c: Some(66),
                    vram_used_mib: Some(20100),
                    vram_total_mib: Some(24576),
                    throttle_reasons_mask: Some(0),
                    throttle_reasons: Vec::new(),
                }),
                post_decode: Some(NvmlSnapshotReport {
                    power_w: Some(150.0),
                    sm_clock_mhz: Some(2400),
                    max_sm_clock_mhz: Some(2600),
                    mem_clock_mhz: Some(14000),
                    max_mem_clock_mhz: Some(14000),
                    temp_c: Some(68),
                    vram_used_mib: Some(20480),
                    vram_total_mib: Some(24576),
                    throttle_reasons_mask: Some(0),
                    throttle_reasons: Vec::new(),
                }),
            }),
            fast_paths: FastPathsReport {
                vhead: VheadStatsReport {
                    vhead_steps: 64,
                    vhead_cols: 128,
                    vhead_fallback_steps: 2,
                    vhead_fallback_cols: 3,
                    vhead_avg_rescored_rows: 12.5,
                },
                gpu_sampler: GpuSamplerStatsReport {
                    gpu_sampler_attempts: 128,
                    gpu_sampler_fallbacks_sentinel: 1,
                    gpu_sampler_fallbacks_banned: 0,
                    gpu_sampler_fallbacks_verify_replay: 0,
                },
                grammar: GrammarStatsReport::from_counts(100, 28, 2, 0, 1_400_000),
                suffix_lookup: SuffixLookupStatsReport {
                    probes: 64,
                    pure_hits: 10,
                    tail_ext_hits: 6,
                    draft_tokens: 48,
                    accepted_tokens: 36,
                },
                mtp: MtpStatsReport {
                    spec_steps: 40,
                    total_drafts: 120,
                    total_accepted: 84,
                    accept_rate: 0.7,
                    calib_next_rate: 0.72,
                    calib_mean_obs: Some(2.1),
                },
                loop_breaker: LoopBreakerStatsReport {
                    total: 0,
                    observed: 0,
                    nudge_bans: 0,
                    force_close_rollbacks: 0,
                    terminates: 0,
                },
            },
            deepseek_v4_phase: None,
        };
        BenchDetailReport::new(
            sample_bench_report(),
            2500.0,
            18.4,
            Some(run_config),
            Some(profile_detail),
        )
    }

    #[test]
    fn json_roundtrip_and_legacy_bench_report_compat() {
        let detail = sample_detail_report();
        assert_eq!(detail.schema_version, PROFILE_SCHEMA_VERSION);
        assert_eq!(
            detail.run_config.as_ref().unwrap().model_id,
            "demo-hybrid-q8"
        );

        let json = detail.to_json_pretty().unwrap();
        let roundtrip = BenchDetailReport::from_json(&json).unwrap();
        assert_eq!(roundtrip, detail);

        let as_legacy_bench: BenchReport = serde_json::from_str(&json).unwrap();
        assert_eq!(as_legacy_bench, detail.bench);

        let val: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert!(val["profile_detail"]["fast_paths"]["vhead_steps"].is_u64());
        assert!(val["profile_detail"]["fast_paths"]["gpu_sampler_attempts"].is_u64());
        assert!(val["profile_detail"]["fast_paths"]["grammar"]["total_mask_ms"].is_f64());

        let legacy_json = detail.bench.to_json().unwrap();
        let parsed_legacy = BenchDetailReport::from_json(&legacy_json).unwrap();
        assert_eq!(parsed_legacy.schema_version, PROFILE_SCHEMA_VERSION);
        assert_eq!(parsed_legacy.bench, detail.bench);
        assert_eq!(parsed_legacy.load_ms, 0.0);
        assert!(parsed_legacy.run_config.is_none());
        assert!(parsed_legacy.profile_detail.is_none());
    }

    #[test]
    fn sanitize_model_id_strips_posix_and_windows_paths() {
        assert_eq!(
            sanitize_model_id("/var/models/org/mistral-demo.gguf"),
            "mistral-demo.gguf"
        );
        assert_eq!(
            sanitize_model_id("/mnt/storage/weights/demo-dir/"),
            "demo-dir"
        );
        assert_eq!(
            sanitize_model_id(r"C:\Users\dev\models\qwen-demo.safetensors"),
            "qwen-demo.safetensors"
        );
        assert_eq!(sanitize_model_id(r"D:\weights\demo-dir\"), "demo-dir");
        assert_eq!(sanitize_model_id("plain-model-id"), "plain-model-id");
        assert_eq!(sanitize_model_id("/a/b/."), "b");
        assert_eq!(sanitize_model_id(""), "unknown");
        assert_eq!(sanitize_model_id("/"), "unknown");
        assert_eq!(sanitize_model_id(r"C:\"), "unknown");
        assert_eq!(sanitize_model_id(".."), "unknown");
    }

    #[test]
    fn classification_noise_floor_and_layer_abs_floor() {
        let base = sample_detail_report();
        let mut cand = base.clone();

        cand.bench.decode_tok_s = 123.0;
        cand.bench.prefill_tok_s = 4400.0;
        cand.bench.ttft_ms = 140.0;

        let cp = cand.profile_detail.as_mut().unwrap();
        cp.layers[1].bell_wait_exposed_us = 1.2;
        cp.layers[1].total_us = 154.2;

        let opts = DiffOptions::default();
        let diff = compare_bench_reports(&base, &cand, &opts);

        let decode = diff
            .headline
            .iter()
            .find(|m| m.metric == "decode_tok_s")
            .unwrap();
        assert_eq!(decode.status, MetricStatus::Ok);

        let prefill = diff
            .headline
            .iter()
            .find(|m| m.metric == "prefill_tok_s")
            .unwrap();
        assert_eq!(prefill.status, MetricStatus::Improved);

        let ttft = diff
            .headline
            .iter()
            .find(|m| m.metric == "ttft_ms")
            .unwrap();
        assert_eq!(ttft.status, MetricStatus::Regressed);

        assert!(
            diff.regressed_layers.is_empty(),
            "1.0 us -> 1.2 us must be suppressed by layer_abs_floor_us=10.0"
        );
    }

    #[test]
    fn layer_hotspot_links_to_expert_map_eviction_and_disk_miss() {
        let base = sample_detail_report();
        let mut cand = base.clone();
        let cp = cand.profile_detail.as_mut().unwrap();

        cp.gpu_phases_us_per_step.bell_wait_exposed_us = 380.0;
        cp.gpu_phases_us_per_step.step_gpu_total_us = 5530.0;
        cp.layers[0].bell_wait_exposed_us = 220.0;
        cp.layers[0].total_us = 388.0;
        cp.expert_map[0].vram_slots = 96;
        cp.expert_map[0].decode_vram_hit_pct = 74.0;
        cp.expert_map[0].decode_disk_misses = 14;
        cp.expert_map[0].evictions = 32;
        cp.expert_map[0].disk_fallback_ms = 6.4;

        let diff = compare_bench_reports(&base, &cand, &DiffOptions::default());
        assert_eq!(diff.summary_verdict, SummaryVerdict::Regressed);
        assert_eq!(diff.phases[0].metric, "bell_wait_exposed_us");
        assert_eq!(diff.phases[0].status, MetricStatus::Regressed);

        assert_eq!(diff.regressed_layers.len(), 1);
        let l0 = &diff.regressed_layers[0];
        assert_eq!(l0.block_idx, 0);
        assert_eq!(l0.total_us.status, MetricStatus::Regressed);
        assert_eq!(l0.regressed_sub_phases.len(), 1);
        assert_eq!(l0.regressed_sub_phases[0].metric, "bell_wait_exposed_us");

        let exp = l0.expert_delta.as_ref().unwrap();
        assert_eq!(exp.expert_layer, 0);
        assert_eq!(exp.vram_slots_delta, -32);
        assert!((exp.decode_vram_hit_pct_delta - (-18.0)).abs() < 1e-9);
        assert_eq!(exp.decode_disk_misses_delta, 14);
        assert_eq!(exp.evictions_delta, 24);
        assert_eq!(diff.expert_map_deltas.len(), 1);
    }

    #[test]
    fn nvml_throttle_confounder_and_should_fail_strict_vs_non_strict() {
        let base = sample_detail_report();
        let mut cand = base.clone();
        cand.bench.decode_tok_s = 105.0;
        cand.bench.tpot_ms = 9.52;
        let cand_nvml = cand.profile_detail.as_mut().unwrap().nvml.as_mut().unwrap();
        cand_nvml.sm_clock_mhz = Some(2100);
        cand_nvml.throttle_reasons = vec!["sw_power_cap".to_string()];

        let non_strict = DiffOptions {
            fail_on_regress_pct: Some(5.0),
            strict: false,
            ..DiffOptions::default()
        };
        let diff_non_strict = compare_bench_reports(&base, &cand, &non_strict);
        assert!(diff_non_strict.has_nvml_confounder());
        assert_eq!(diff_non_strict.confounders.len(), 2);
        assert_eq!(diff_non_strict.summary_verdict, SummaryVerdict::Confounded);
        assert!(!diff_non_strict.should_fail(&non_strict));

        let strict_opts = DiffOptions {
            fail_on_regress_pct: Some(5.0),
            strict: true,
            ..DiffOptions::default()
        };
        let diff_strict = compare_bench_reports(&base, &cand, &strict_opts);
        assert!(diff_strict.has_nvml_confounder());
        assert_eq!(diff_strict.summary_verdict, SummaryVerdict::Regressed);
        assert!(diff_strict.should_fail(&strict_opts));

        let mut clean_regress = base.clone();
        clean_regress.bench.decode_tok_s = 110.0;
        let diff_clean = compare_bench_reports(&base, &clean_regress, &non_strict);
        assert!(!diff_clean.has_nvml_confounder());
        assert!(diff_clean.should_fail(&non_strict));

        let no_fail_opts = DiffOptions::default();
        assert!(!diff_clean.should_fail(&no_fail_opts));
    }

    #[test]
    fn config_mismatch_warnings_cover_all_fields() {
        let base = sample_detail_report();
        let mut cand = base.clone();
        cand.bench.device = "Other GPU".to_string();
        cand.bench.cc = "8.9".to_string();
        let cc = cand.run_config.as_mut().unwrap();
        cc.model_id = "/other/path/other-model".to_string();
        cc.prompt_len = 512;
        cc.gen_len = 256;
        cc.kv_dtype = "bf16".to_string();
        cc.spec_depth = 1;
        cc.profile_timestamps_enabled = false;

        let diff = compare_bench_reports(&base, &cand, &DiffOptions::default());
        for expected in [
            "device mismatch",
            "cc mismatch",
            "model_id mismatch",
            "prompt_len mismatch",
            "gen_len mismatch",
            "kv_dtype mismatch",
            "spec_depth mismatch",
            "profile_timestamps_enabled mismatch",
        ] {
            assert!(
                diff.warnings.iter().any(|w| w.contains(expected)),
                "missing warning '{expected}' in {:?}",
                diff.warnings
            );
        }
    }

    #[test]
    fn ascii_table_formatter_smoke_and_strict_ascii() {
        let base = sample_detail_report();
        let mut cand = base.clone();
        cand.bench.decode_tok_s = 100.0;
        let cp = cand.profile_detail.as_mut().unwrap();
        cp.layers[0].bell_wait_exposed_us = 120.0;
        cp.layers[0].total_us = 288.0;
        cp.expert_map[0].vram_slots = 112;
        cp.expert_map[0].decode_disk_misses = 4;
        cp.nvml.as_mut().unwrap().throttle_reasons = vec!["hw_thermal_slowdown".to_string()];

        let diff = compare_bench_reports(&base, &cand, &DiffOptions::default());
        let table = format_diff_table(&diff);

        assert!(table.is_ascii());
        assert!(table.contains("VERDICT: CONFOUNDED"));
        assert!(table.contains("CONFOUNDERS:"));
        assert!(table.contains("HEADLINE"));
        assert!(table.contains("METRIC"));
        assert!(table.contains("BASE"));
        assert!(table.contains("CAND"));
        assert!(table.contains("DELTA"));
        assert!(table.contains("PCT"));
        assert!(table.contains("STATUS"));
        assert!(table.contains("GPU PHASES (us/step)"));
        assert!(table.contains("REGRESSED LAYERS"));
        assert!(table.contains("EXPERT MAP DELTAS"));
        assert!(table.contains("NVML"));
        assert!(table.contains("FAST PATHS"));
        assert!(table.contains("REGRESSED"));
        assert!(table.contains("slots=128->112"));
        assert!(table.contains("disk=0->4"));
    }

    #[test]
    fn nvml_bench_summary_from_snapshots_merges_and_strips_gpu_idle() {
        let prefill = NvmlSnapshotReport {
            power_w: Some(160.0),
            sm_clock_mhz: Some(2500),
            max_sm_clock_mhz: Some(2600),
            mem_clock_mhz: Some(14000),
            max_mem_clock_mhz: Some(14000),
            temp_c: Some(74),
            vram_used_mib: Some(21000),
            vram_total_mib: Some(24576),
            throttle_reasons_mask: Some(NVML_THROTTLE_GPU_IDLE | NVML_THROTTLE_SW_POWER_CAP),
            throttle_reasons: vec!["gpu_idle".to_string(), "sw_power_cap".to_string()],
        };
        let decode = NvmlSnapshotReport {
            power_w: Some(145.0),
            sm_clock_mhz: Some(2450),
            max_sm_clock_mhz: Some(2600),
            mem_clock_mhz: Some(14000),
            max_mem_clock_mhz: Some(14000),
            temp_c: Some(70),
            vram_used_mib: Some(20500),
            vram_total_mib: Some(24576),
            throttle_reasons_mask: Some(0),
            throttle_reasons: Vec::new(),
        };
        let summary =
            NvmlBenchSummary::from_snapshots(Some(prefill), Some(decode), Some(142.5)).unwrap();
        assert_eq!(summary.peak_temp_c, Some(74));
        assert_eq!(summary.temp_c, Some(70));
        assert_eq!(summary.vram_used_mib, Some(21000));
        assert_eq!(summary.decode_avg_power_w, Some(142.5));
        assert_eq!(
            summary.throttle_reasons_mask,
            Some(NVML_THROTTLE_SW_POWER_CAP)
        );
        assert_eq!(summary.throttle_reasons, vec!["sw_power_cap".to_string()]);
    }

    #[test]
    fn phase_sorting_and_bell_overlapped_neutral_and_mask_confounder() {
        let base = sample_detail_report();
        let mut cand = base.clone();
        let cp = cand.profile_detail.as_mut().unwrap();
        cp.gpu_phases_us_per_step.bell_overlapped_us = 1200.0;
        cp.gpu_phases_us_per_step.sdsa_us = 850.0;

        let fail_opts = DiffOptions {
            fail_on_regress_pct: Some(5.0),
            strict: false,
            ..DiffOptions::default()
        };
        let diff = compare_bench_reports(&base, &cand, &fail_opts);
        assert_eq!(diff.phases[0].metric, "sdsa_us");
        assert_eq!(diff.phases[0].status, MetricStatus::Regressed);
        let overlapped = diff
            .phases
            .iter()
            .find(|m| m.metric == "bell_overlapped_us")
            .unwrap();
        assert_eq!(overlapped.status, MetricStatus::Ok);
        assert!(diff.should_fail(&fail_opts));

        let mut cand_only_overlap = base.clone();
        cand_only_overlap
            .profile_detail
            .as_mut()
            .unwrap()
            .gpu_phases_us_per_step
            .bell_overlapped_us = 1200.0;
        let diff_overlap = compare_bench_reports(&base, &cand_only_overlap, &fail_opts);
        assert_eq!(diff_overlap.summary_verdict, SummaryVerdict::Pass);
        assert!(!diff_overlap.should_fail(&fail_opts));

        let mut cand_mask = cand.clone();
        let cn = cand_mask
            .profile_detail
            .as_mut()
            .unwrap()
            .nvml
            .as_mut()
            .unwrap();
        cn.throttle_reasons.clear();
        cn.throttle_reasons_mask = Some(NVML_THROTTLE_HW_THERMAL_SLOWDOWN);
        let diff_mask = compare_bench_reports(&base, &cand_mask, &fail_opts);
        assert!(diff_mask.has_nvml_confounder());
        assert!(!diff_mask.should_fail(&fail_opts));
    }

    #[test]
    fn legacy_reports_without_profile_detail_diff_cleanly() {
        let base_raw = sample_bench_report().to_json().unwrap();
        let mut cand_bench = sample_bench_report();
        cand_bench.decode_tok_s = 140.0;
        cand_bench.tpot_ms = 7.14;
        let cand_raw = cand_bench.to_json().unwrap();

        let base = BenchDetailReport::from_json(&base_raw).unwrap();
        let cand = BenchDetailReport::from_json(&cand_raw).unwrap();
        let diff = compare_bench_reports(&base, &cand, &DiffOptions::default());
        assert_eq!(diff.summary_verdict, SummaryVerdict::Improved);
        assert!(diff.phases.is_empty());
        assert!(diff.regressed_layers.is_empty());
        assert!(diff.nvml_delta.is_none());
        let table = format_diff_table(&diff);
        assert!(table.is_ascii());
        assert!(table.contains("VERDICT: IMPROVED"));
        assert!(table.contains("HEADLINE"));
        assert!(!table.contains("GPU PHASES"));
    }

    #[test]
    fn build_profile_detail_report_maps_engine_and_wall_bandwidth() {
        let m5_detail = caldera_core::Mistral5ProfileDetail {
            profile_timestamps_enabled: true,
            gpu_phases: Default::default(),
            raw_timestamps: Default::default(),
            layers: Vec::new(),
            expert_map: Vec::new(),
            roofline: Default::default(),
            vhead: Default::default(),
            decode_wall_ns: 2_000_000_000,
            bell_bytes: 500_000_000,
            bell_busy_ns: 10_000_000,
        };
        let mut m5_populated = m5_detail;
        m5_populated.gpu_phases.decode_k1_steps = 10;
        m5_populated.gpu_phases.verify_steps = 6;
        m5_populated.gpu_phases.lm_head_mode = "mx_vhead".to_string();
        m5_populated.gpu_phases.draft_head_mode = "mx_screen_top1".to_string();
        m5_populated.gpu_phases.step_gpu_total_us = 4200.0;
        m5_populated.roofline.mem_clock_khz = 14_000_000;
        m5_populated.roofline.mem_bus_width_bits = 256;
        m5_populated.roofline.vram_roofline_gb_s = compute_vram_roofline_gb_s(14_000_000, 256);
        m5_populated.roofline.achieved_vram_gb_s_gpu_active = 600.0;
        m5_populated.roofline.achieved_vram_gb_s_wall = 250.0;
        m5_populated.roofline.total_gpu_bytes = 2_000_000_000;
        m5_populated.roofline.avg_gpu_bytes_per_step = 125_000_000;
        m5_populated.roofline.achieved_cpu_bell_gb_s = 50.0;
        m5_populated.vhead.vhead_steps = 16;
        m5_populated.vhead.vhead_cols = 32;
        m5_populated.vhead.vhead_fallback_steps = 1;
        m5_populated.vhead.vhead_fallback_cols = 2;
        m5_populated.vhead.vhead_avg_rescored_rows = 11.5;

        let engine_detail = caldera_core::EngineProfileDetail {
            model_detail: Some(m5_populated),
            deepseek_v4_detail: None,
            mtp: caldera_core::MtpBenchStats {
                spec_steps: 10,
                total_drafts: 20,
                total_accepted: 15,
                neural_spec_steps: 10,
                neural_drafts: 20,
                neural_accepted: 15,
                ..Default::default()
            },
            calib_next_rate: 0.78,
            calib_mean_obs: Some(0.75),
            fast_paths: caldera_core::EngineFastPathStats {
                gpu_sampler: caldera_core::GpuSamplerStats {
                    gpu_sampler_attempts: 40,
                    gpu_sampler_fallbacks_sentinel: 1,
                    gpu_sampler_fallbacks_banned: 2,
                    gpu_sampler_fallbacks_verify_replay: 1,
                },
                suffix_lookup: caldera_core::SuffixLookupStats {
                    probes: 10,
                    pure_hits: 3,
                    tail_ext_hits: 2,
                    draft_tokens: 16,
                    accepted_tokens: 12,
                },
                grammar: Default::default(),
                loop_breaker: caldera_core::LoopBreakerStats {
                    total: 3,
                    observed: 1,
                    nudge_bans: 1,
                    force_close_rollbacks: 1,
                    terminates: 0,
                },
            },
            mem_clock_khz: 14_000_000,
            mem_bus_width_bits: 256,
            vram_roofline_gb_s: compute_vram_roofline_gb_s(14_000_000, 256),
            arch_name: "Mistral5Hybrid".to_string(),
            kv_dtype: caldera_hal::DType::Fp8E4m3,
            ctx_size: 4096,
            spec_depth: 3,
            use_mtp: true,
            profile_timestamps_enabled: true,
            decode_wall_ns: 2_000_000_000,
        };

        let rep = build_profile_detail_report(&engine_detail, None, 4.0);
        assert_eq!(rep.schema_version, PROFILE_SCHEMA_VERSION);
        assert_eq!(rep.gpu_phases_us_per_step.decode_k1_steps, 10);
        assert_eq!(rep.gpu_phases_us_per_step.verify_steps, 6);
        assert!((rep.roofline.achieved_vram_gb_s_wall - 0.5).abs() < 1e-9);
        assert!((rep.roofline.achieved_vram_gb_s_gpu_active - 600.0).abs() < 1e-9);
        assert!(rep.roofline.vram_roofline_util_pct > 0.0);
        assert_eq!(rep.fast_paths.vhead.vhead_fallback_cols, 2);
        assert_eq!(rep.fast_paths.gpu_sampler.total_fallbacks(), 4);
        assert_eq!(rep.fast_paths.suffix_lookup.accepted_tokens, 12);
        assert!((rep.fast_paths.mtp.accept_rate - 0.75).abs() < 1e-9);
        assert_eq!(rep.fast_paths.mtp.calib_mean_obs, Some(0.75));
        assert_eq!(rep.fast_paths.loop_breaker.total, 3);

        let rep_live = build_profile_detail_report(&engine_detail, None, 0.0);
        assert!((rep_live.roofline.achieved_vram_gb_s_wall - 250.0).abs() < 1e-9);
    }

    #[test]
    fn unified_profile_detail_and_diff_across_all_gpu_model_families() {
        let make_engine_detail =
            |arch: &str,
             lm_mode: &str,
             draft_mode: &str,
             ts_enabled: bool,
             step_us: f64,
             sdsa_us: f64,
             mlp_us: f64,
             moe_gpu_us: f64,
             vram_gb_s: f64,
             layers: Vec<caldera_core::ModelLayerTiming>,
             expert_map: Vec<caldera_core::ModelExpertLayerMap>,
             ds_phase: Option<caldera_core::DeepSeekV4PhaseProfile>| {
                let roofline_gb_s = compute_vram_roofline_gb_s(14_000_000, 256);
                let md = caldera_core::ModelProfileDetail {
                    profile_timestamps_enabled: ts_enabled,
                    gpu_phases: caldera_core::ModelGpuPhaseBreakdown {
                        decode_k1_steps: 20,
                        verify_steps: 10,
                        draft_steps: 10,
                        sdsa_us,
                        mlp_us,
                        shexp_us: 180.0,
                        moe_router_us: 90.0,
                        moe_gpu_us,
                        moe_finish_us: 60.0,
                        bell_wait_exposed_us: 120.0,
                        lm_head_us: 250.0,
                        lm_head_mode: lm_mode.to_string(),
                        draft_backbone_us: 320.0,
                        draft_head_us: 110.0,
                        draft_head_mode: draft_mode.to_string(),
                        step_gpu_total_us: step_us,
                        step_gpu_active_us: step_us - 120.0,
                        ..Default::default()
                    },
                    layers,
                    expert_map,
                    roofline: caldera_core::ModelRooflineStats {
                        mem_clock_khz: 14_000_000,
                        mem_bus_width_bits: 256,
                        vram_roofline_gb_s: roofline_gb_s,
                        achieved_vram_gb_s_gpu_active: vram_gb_s,
                        achieved_vram_gb_s_wall: vram_gb_s * 0.85,
                        vram_roofline_util_pct: 100.0 * vram_gb_s / roofline_gb_s,
                        achieved_cpu_bell_gb_s: 32.0,
                        avg_gpu_bytes_per_step: 4_500_000_000,
                        total_gpu_bytes: 135_000_000_000,
                        decode_steps: 30,
                        sum_step_gpu_active_ns: 200_000_000,
                    },
                    decode_wall_ns: 250_000_000,
                    ..Default::default()
                };
                caldera_core::EngineProfileDetail {
                    model_detail: Some(md),
                    deepseek_v4_detail: ds_phase,
                    mtp: caldera_core::MtpBenchStats::default(),
                    calib_next_rate: 0.72,
                    calib_mean_obs: Some(0.70),
                    fast_paths: caldera_core::EngineFastPathStats::default(),
                    mem_clock_khz: 14_000_000,
                    mem_bus_width_bits: 256,
                    vram_roofline_gb_s: roofline_gb_s,
                    arch_name: arch.to_string(),
                    kv_dtype: caldera_hal::DType::NvFp4,
                    ctx_size: 262_144,
                    spec_depth: 5,
                    use_mtp: true,
                    profile_timestamps_enabled: ts_enabled,
                    decode_wall_ns: 250_000_000,
                }
            };

        let ds_layers_base = vec![caldera_core::ModelLayerTiming {
            block_idx: 0,
            kind: "mla_csa_moe".to_string(),
            expert_layer: Some(0),
            calls: 30,
            sdsa_us: 120.0,
            mlp_us: 35.0,
            shexp_us: 15.0,
            moe_router_us: 8.0,
            moe_gpu_us: 90.0,
            bell_wait_exposed_us: 10.0,
            moe_finish_us: 5.0,
            total_us: 283.0,
            max_total_us: 310.0,
            ..Default::default()
        }];
        let ds_layers_cand = vec![caldera_core::ModelLayerTiming {
            block_idx: 0,
            kind: "mla_csa_moe".to_string(),
            expert_layer: Some(0),
            calls: 30,
            sdsa_us: 120.0,
            mlp_us: 65.0,
            shexp_us: 15.0,
            moe_router_us: 8.0,
            moe_gpu_us: 115.0,
            bell_wait_exposed_us: 10.0,
            moe_finish_us: 5.0,
            total_us: 338.0,
            max_total_us: 360.0,
            ..Default::default()
        }];
        let ds_exp_base = vec![caldera_core::ModelExpertLayerMap {
            expert_layer: 0,
            block_idx: 0,
            role: "backbone".to_string(),
            vram_slots: 96,
            total_experts: 256,
            ram_mapped_experts: 200,
            all_resident: false,
            decode_vram_hits: 180,
            decode_ram_hits: 50,
            decode_disk_misses: 10,
            decode_vram_hit_pct: 75.0,
            total_vram_hits: 360,
            total_ram_hits: 100,
            total_disk_misses: 20,
            promotions: 4,
            evictions: 4,
            disk_fallback_ms: 1.5,
        }];
        let ds_exp_cand = vec![caldera_core::ModelExpertLayerMap {
            expert_layer: 0,
            block_idx: 0,
            role: "backbone".to_string(),
            vram_slots: 64,
            total_experts: 256,
            ram_mapped_experts: 200,
            all_resident: false,
            decode_vram_hits: 144,
            decode_ram_hits: 66,
            decode_disk_misses: 30,
            decode_vram_hit_pct: 60.0,
            total_vram_hits: 288,
            total_ram_hits: 132,
            total_disk_misses: 60,
            promotions: 6,
            evictions: 6,
            disk_fallback_ms: 4.5,
        }];
        let ds_phase = Some(caldera_core::DeepSeekV4PhaseProfile {
            decode_hit_experts: 180,
            decode_pcie_experts: 30,
            decode_cpu_experts: 20,
            decode_fileg_experts: 10,
            decode_readback_ns: 2_000_000,
            decode_pcie_ns: 5_000_000,
            decode_cpu_ns: 4_000_000,
            decode_fileg_ns: 3_000_000,
            dspark_draft_ns: 6_000_000,
            dspark_calls: 10,
            dspark_drafted_tokens: 40,
            ..Default::default()
        });

        let ds_base_eng = make_engine_detail(
            "DeepSeekV4Hybrid",
            "exact_q6k",
            "dspark_markov_conf",
            true,
            11_500.0,
            4800.0,
            1400.0,
            3600.0,
            640.0,
            ds_layers_base,
            ds_exp_base,
            ds_phase.clone(),
        );
        let ds_cand_eng = make_engine_detail(
            "DeepSeekV4Hybrid",
            "exact_q6k",
            "dspark_markov_conf",
            true,
            13_200.0,
            4800.0,
            2600.0,
            4600.0,
            560.0,
            ds_layers_cand,
            ds_exp_cand,
            ds_phase,
        );
        let ds_base_rep = BenchDetailReport::new(
            sample_bench_report(),
            1200.0,
            10.0,
            Some(BenchRunConfig {
                model_id: "deepseek-v4".to_string(),
                arch: "DeepSeekV4Hybrid".to_string(),
                prompt_len: 128,
                gen_len: 128,
                ctx_size: 262_144,
                kv_dtype: "nvfp4".to_string(),
                spec_depth: 5,
                use_mtp: true,
                profile_timestamps_enabled: true,
            }),
            Some(build_profile_detail_report(&ds_base_eng, None, 0.0)),
        );
        let ds_cand_rep = BenchDetailReport::new(
            sample_bench_report(),
            1200.0,
            10.0,
            Some(BenchRunConfig {
                model_id: "deepseek-v4".to_string(),
                arch: "DeepSeekV4Hybrid".to_string(),
                prompt_len: 128,
                gen_len: 128,
                ctx_size: 262_144,
                kv_dtype: "nvfp4".to_string(),
                spec_depth: 5,
                use_mtp: true,
                profile_timestamps_enabled: true,
            }),
            Some(build_profile_detail_report(&ds_cand_eng, None, 0.0)),
        );
        let ds_diff = compare_bench_reports(&ds_base_rep, &ds_cand_rep, &DiffOptions::default());
        assert_eq!(ds_diff.summary_verdict, SummaryVerdict::Regressed);
        assert_eq!(ds_diff.regressed_layers.len(), 1);
        assert_eq!(ds_diff.regressed_layers[0].kind, "mla_csa_moe");
        assert!(
            ds_diff.regressed_layers[0]
                .regressed_sub_phases
                .iter()
                .any(|m| m.metric == "mlp_us")
        );
        assert_eq!(ds_diff.expert_map_deltas.len(), 1);
        assert_eq!(ds_diff.expert_map_deltas[0].vram_slots_delta, -32);
        assert!(
            ds_base_rep
                .profile_detail
                .as_ref()
                .unwrap()
                .deepseek_v4_phase
                .is_some()
        );
        assert_eq!(
            ds_base_rep.profile_detail.as_ref().unwrap().expert_map[0].ram_mapped_experts,
            200
        );

        let mg_eng = make_engine_detail(
            "MuseGlimmerHybrid",
            "exact_nvfp4",
            "dflash2_tree",
            false,
            7800.0,
            0.0,
            0.0,
            0.0,
            710.0,
            Vec::new(),
            Vec::new(),
            None,
        );
        let mg_prof = build_profile_detail_report(&mg_eng, None, 0.0);
        assert_eq!(mg_prof.gpu_phases_us_per_step.lm_head_mode, "exact_nvfp4");
        assert_eq!(
            mg_prof.gpu_phases_us_per_step.draft_head_mode,
            "dflash2_tree"
        );
        assert!((mg_prof.roofline.achieved_vram_gb_s_gpu_active - 710.0).abs() < 1e-9);
        let mg_base = BenchDetailReport::new(
            sample_bench_report(),
            800.0,
            12.0,
            None,
            Some(mg_prof.clone()),
        );
        let mut mg_cand_prof = mg_prof;
        mg_cand_prof.gpu_phases_us_per_step.step_gpu_total_us = 7000.0;
        let mg_cand =
            BenchDetailReport::new(sample_bench_report(), 800.0, 12.0, None, Some(mg_cand_prof));
        let mg_diff = compare_bench_reports(&mg_base, &mg_cand, &DiffOptions::default());
        assert_eq!(mg_diff.summary_verdict, SummaryVerdict::Improved);

        let q4_exp = vec![caldera_core::ModelExpertLayerMap {
            expert_layer: 0,
            block_idx: 0,
            role: "backbone".to_string(),
            vram_slots: 128,
            total_experts: 128,
            ram_mapped_experts: 0,
            all_resident: true,
            decode_vram_hits: 240,
            decode_ram_hits: 0,
            decode_disk_misses: 0,
            decode_vram_hit_pct: 100.0,
            total_vram_hits: 240,
            total_ram_hits: 0,
            total_disk_misses: 0,
            promotions: 0,
            evictions: 0,
            disk_fallback_ms: 0.0,
        }];
        let q4_eng = make_engine_detail(
            "Qwen4Hybrid",
            "exact_int8",
            "dflash2_path",
            false,
            6200.0,
            0.0,
            0.0,
            0.0,
            730.0,
            Vec::new(),
            q4_exp,
            None,
        );
        let q4_prof = build_profile_detail_report(&q4_eng, None, 0.0);
        assert_eq!(q4_prof.expert_map.len(), 1);
        assert!(q4_prof.expert_map[0].all_resident);
        assert_eq!(q4_prof.gpu_phases_us_per_step.lm_head_mode, "exact_int8");

        fn strip_stage4a_fields(v: &mut serde_json::Value) {
            match v {
                serde_json::Value::Object(map) => {
                    map.remove("mlp");
                    map.remove("mlp_ns");
                    map.remove("mlp_us");
                    map.remove("ram_mapped_experts");
                    for val in map.values_mut() {
                        strip_stage4a_fields(val);
                    }
                }
                serde_json::Value::Array(arr) => {
                    for val in arr {
                        strip_stage4a_fields(val);
                    }
                }
                _ => {}
            }
        }
        let mut legacy_val = serde_json::to_value(&ds_base_eng).unwrap();
        strip_stage4a_fields(&mut legacy_val);
        let legacy_eng_json = serde_json::to_string(&legacy_val)
            .unwrap()
            .replace("\"model_detail\":", "\"mistral5_detail\":");
        let parsed_legacy: caldera_core::EngineProfileDetail =
            serde_json::from_str(&legacy_eng_json).unwrap();
        assert!(parsed_legacy.model_detail.is_some());
        assert_eq!(
            parsed_legacy.model_detail.unwrap().gpu_phases.lm_head_mode,
            "exact_q6k"
        );
    }
}
