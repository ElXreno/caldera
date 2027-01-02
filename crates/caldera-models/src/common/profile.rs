use serde::{Deserialize, Serialize};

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
    #[serde(default)]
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

    pub fn to_profile_entry(&self) -> ModelLayerTiming {
        let c = self.calls;
        ModelLayerTiming {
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
    #[serde(default)]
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
    pub fn from_layers(template: Vec<LayerGpuTiming>) -> Self {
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

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ModelGpuPhaseBreakdown {
    pub decode_k1_steps: u64,
    pub verify_steps: u64,
    pub draft_steps: u64,
    pub gdp_linear_us: f64,
    pub gdp_scan_us: f64,
    pub sdsa_us: f64,
    pub shexp_us: f64,
    #[serde(default)]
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
pub struct ModelLayerTiming {
    pub block_idx: usize,
    pub kind: String,
    pub expert_layer: Option<usize>,
    pub calls: u64,
    pub gdp_linear_us: f64,
    pub gdp_scan_us: f64,
    pub sdsa_us: f64,
    pub shexp_us: f64,
    #[serde(default)]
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
pub struct ModelExpertLayerMap {
    pub expert_layer: usize,
    pub block_idx: usize,
    pub role: String,
    pub vram_slots: usize,
    pub total_experts: usize,
    #[serde(default)]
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
pub struct ModelRooflineStats {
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
pub struct ModelVHeadStats {
    pub vhead_steps: u64,
    pub vhead_cols: u64,
    pub vhead_fallback_steps: u64,
    pub vhead_fallback_cols: u64,
    pub vhead_rescored_rows_total: u64,
    pub vhead_avg_rescored_rows: f64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ModelProfileDetail {
    pub profile_timestamps_enabled: bool,
    pub gpu_phases: ModelGpuPhaseBreakdown,
    pub raw_timestamps: GpuTimestampProfile,
    pub layers: Vec<ModelLayerTiming>,
    pub expert_map: Vec<ModelExpertLayerMap>,
    pub roofline: ModelRooflineStats,
    pub vhead: ModelVHeadStats,
    pub decode_wall_ns: u64,
    pub bell_bytes: u64,
    pub bell_busy_ns: u64,
}

pub type Mistral5GpuPhasesUs = ModelGpuPhaseBreakdown;
pub type Mistral5LayerProfileEntry = ModelLayerTiming;
pub type ExpertLayerMapEntry = ModelExpertLayerMap;
pub type Mistral5RooflineDetail = ModelRooflineStats;
pub type Mistral5VheadStats = ModelVHeadStats;
pub type Mistral5ProfileDetail = ModelProfileDetail;
