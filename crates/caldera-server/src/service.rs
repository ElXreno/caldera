use crate::{ServerError, TelemetryMetadata};
use caldera_codec::{ChatMessage, ImageAttachment, ParseEvent, ToolDefinition};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use tokio::sync::mpsc;

pub type GenerationStream = mpsc::Receiver<GenerationEvent>;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelDescriptor {
    pub id: String,
    pub created: u64,
    pub owned_by: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelResidency {
    CoResidentVram,
    WarmRam,
    Cold,
    Loading,
    Demoting,
    Promoting,
}

impl ModelResidency {
    pub const fn as_snake_str(self) -> &'static str {
        match self {
            Self::Cold => "cold",
            Self::Loading => "loading",
            Self::CoResidentVram => "co_resident_vram",
            Self::Demoting => "demoting",
            Self::WarmRam => "warm_ram",
            Self::Promoting => "promoting",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelRuntimeState {
    pub id: String,
    pub residency: ModelResidency,
    pub active: bool,
    pub vram_mib: u64,
    pub ram_mib: u64,
    #[serde(default)]
    pub host_ram_mib: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ctx_size: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kv_dtype: Option<String>,
    pub active_requests: usize,
    #[serde(default)]
    pub last_used_ms: u64,
    #[serde(default)]
    pub aliases: Vec<String>,
    #[serde(default)]
    pub is_default: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelSlotTelemetry {
    pub id: String,
    pub state: String,
    pub vram_mib: u64,
    pub host_ram_mib: u64,
    pub active_requests: usize,
    pub last_used_ms: u64,
    #[serde(default)]
    pub aliases: Vec<String>,
    #[serde(default)]
    pub is_default: bool,
}

impl ModelSlotTelemetry {
    pub fn from_runtime_state(m: &ModelRuntimeState) -> Self {
        Self {
            id: m.id.clone(),
            state: m.residency.as_snake_str().to_string(),
            vram_mib: m.vram_mib,
            host_ram_mib: if m.host_ram_mib > 0 {
                m.host_ram_mib
            } else {
                m.ram_mib
            },
            active_requests: m.active_requests,
            last_used_ms: m.last_used_ms,
            aliases: m.aliases.clone(),
            is_default: m.is_default,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VramBrokerTelemetry {
    pub budget_mib: u64,
    pub headroom_mib: u64,
    #[serde(default)]
    pub slab_mib: u64,
    pub total_physical_slabs: usize,
    pub free_physical_slabs: usize,
    pub transient_slabs: usize,
    pub swap_count: u64,
    pub reclaim_count: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostMemoryEventTelemetry {
    pub kind: String,
    pub reason: String,
    pub tier: u8,
    pub bytes: usize,
    pub avail_mib: u64,
    pub timestamp_ms: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct HostMemoryBrokerTelemetry {
    pub cgroup_max_mib: Option<u64>,
    pub cgroup_current_mib: Option<u64>,
    pub mem_available_mib: u64,
    pub psi_some_avg10: Option<f64>,
    pub tier_mib: [usize; 4],
    pub evictions_by_tier: [u64; 4],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_ram_event: Option<HostMemoryEventTelemetry>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuSchedulerTelemetry {
    pub queued_interactive: usize,
    pub queued_aux: usize,
    pub queued_background: usize,
    pub total_quanta: u64,
    pub aux_promotions: u64,
    pub round_robin_switches: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ControlTelemetryResponse {
    pub active_model: String,
    pub vram_used_mib: u64,
    pub vram_free_mib: u64,
    pub ram_pool_mib: u64,
    #[serde(default)]
    pub host_vmm_mapped_mib: u64,
    #[serde(default)]
    pub host_vmm_total_mib: u64,
    #[serde(default)]
    pub disk_fallback_reads: u64,
    #[serde(default)]
    pub disk_fallback_ms: f64,
    pub expert_hit_pct: f32,
    pub active_requests: usize,
    pub loop_breaker_events: u64,
    #[serde(default)]
    pub models: Vec<ModelSlotTelemetry>,
    #[serde(default)]
    pub vram_broker: Option<VramBrokerTelemetry>,
    #[serde(default)]
    pub host_memory_broker: Option<HostMemoryBrokerTelemetry>,
    #[serde(default)]
    pub gpu_scheduler: Option<GpuSchedulerTelemetry>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SlotState {
    pub id: usize,
    pub state: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    pub prompt_tokens: u32,
    pub cached_tokens: u32,
    pub generated_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ctx_size: Option<usize>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct HardwareMemoryState {
    pub vram_total_mib: u64,
    pub vram_used_mib: u64,
    pub vram_free_mib: u64,
    pub vram_weights_mib: u64,
    pub vram_experts_mib: u64,
    pub vram_kv_mib: u64,
    pub ram_total_mib: u64,
    pub ram_available_mib: u64,
    pub ram_pool_mib: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cgroup_limit_mib: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub zfs_arc_mib: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ServiceUiSnapshot {
    pub telemetry: TelemetryMetadata,
    pub models: Vec<ModelRuntimeState>,
    pub slots: Vec<SlotState>,
    pub hardware: HardwareMemoryState,
    #[serde(default)]
    pub vram_broker: Option<VramBrokerTelemetry>,
    #[serde(default)]
    pub host_memory_broker: Option<HostMemoryBrokerTelemetry>,
    #[serde(default)]
    pub gpu_scheduler: Option<GpuSchedulerTelemetry>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenUsage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct GenerationMetrics {
    pub cached_tokens: u32,
    pub ttft_ms: f64,
    pub dec_tok_s: f64,
    pub expert_hit_pct: f32,
    pub mtp_accepted: u64,
    pub mtp_drafts: u64,
    pub batch_size: usize,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ToolChoice {
    #[default]
    Auto,
    Any,
    None,
    Tool(String),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompletedToolCall {
    pub index: usize,
    pub id: String,
    pub name: String,
    pub arguments: Value,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GenerationStop {
    Stop,
    Length,
    StopSequence,
    ToolCalls,
    ContentFilter,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AbortReason {
    MaxTokens,
    RetryableToolFailure,
    LoopTerminated,
    InternalError,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenerationSummary {
    pub stop: GenerationStop,
    pub stop_sequence: Option<String>,
    pub usage: TokenUsage,
    #[serde(default)]
    pub metrics: GenerationMetrics,
}

#[derive(Debug, Clone, PartialEq)]
pub enum GenerationEvent {
    PromptUsage {
        prompt_tokens: u32,
        cached_tokens: u32,
    },
    PrefillProgress {
        done: u32,
        total: u32,
        tok_s: f64,
    },
    DecodeTick {
        tool_preview: String,
    },
    ThinkingDelta(String),
    TextDelta(String),
    ToolCallStart {
        index: usize,
        id: String,
        name: String,
    },
    ToolCallArgsDelta {
        index: usize,
        id: String,
        delta: String,
    },
    ToolCallComplete(CompletedToolCall),
    Metrics(GenerationMetrics),
    Done(GenerationSummary),
    Abort {
        reason: AbortReason,
        usage: TokenUsage,
    },
}

impl GenerationEvent {
    pub fn from_parse_event(event: ParseEvent, usage: TokenUsage) -> Self {
        match event {
            ParseEvent::ThinkingDelta(text) => GenerationEvent::ThinkingDelta(text),
            ParseEvent::TextDelta(text) => GenerationEvent::TextDelta(text),
            ParseEvent::ToolCallStart { index, id, name } => {
                GenerationEvent::ToolCallStart { index, id, name }
            }
            ParseEvent::ToolCallArgsDelta { index, id, delta } => {
                GenerationEvent::ToolCallArgsDelta { index, id, delta }
            }
            ParseEvent::ToolCallComplete(tc) => {
                GenerationEvent::ToolCallComplete(CompletedToolCall {
                    index: tc.index,
                    id: tc.id,
                    name: tc.name,
                    arguments: tc.arguments,
                })
            }
            ParseEvent::ToolCallAborted { .. } => GenerationEvent::Abort {
                reason: AbortReason::RetryableToolFailure,
                usage,
            },
        }
    }
}

#[derive(Debug, Clone)]
pub struct GenerationRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub images: Vec<ImageAttachment>,
    pub tools: Vec<ToolDefinition>,
    pub prompt_tools: Vec<ToolDefinition>,
    pub tool_choice: ToolChoice,
    pub keep_tool_prefix: bool,
    pub max_tokens: Option<u32>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub min_p: Option<f32>,
    pub top_k: Option<u32>,
    pub seed: Option<u64>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub stop_sequences: Vec<String>,
    pub enable_thinking: bool,
    pub reasoning_effort: Option<String>,
    pub json_schema: Option<Value>,
    pub stream: bool,
    pub cancel: Arc<AtomicBool>,
    pub request_id: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SwapAbl4Request {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub path: Option<String>,
    #[serde(default)]
    pub scale: Option<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SwapLoraRequest {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub path: Option<String>,
    #[serde(default)]
    pub scale: Option<f32>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct IdleReleaseRequest {
    #[serde(default)]
    pub model: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ControlAck {
    pub applied: bool,
    pub active_path: Option<String>,
    pub scale: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct IdleReleaseAck {
    pub released: bool,
    pub already_released: bool,
    pub active_requests: usize,
    pub vram_used_mib: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DebugTapConfig {
    #[serde(default)]
    pub model: Option<String>,
    pub enabled: bool,
    #[serde(default)]
    pub layers: Vec<usize>,
    #[serde(default)]
    pub capture_hidden: bool,
    #[serde(default)]
    pub capture_router_logits: bool,
    #[serde(default)]
    pub capture_final_logits: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DebugTapStatus {
    pub enabled: bool,
    pub layers: Vec<usize>,
    pub capture_hidden: bool,
    pub capture_router_logits: bool,
    pub capture_final_logits: bool,
    pub overhead_active: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProfileControlRequest {
    #[serde(default)]
    pub timestamps: Option<bool>,
    #[serde(default)]
    pub reset: Option<bool>,
    #[serde(default)]
    pub model: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProfileControlResponse {
    pub model: String,
    pub timestamps_enabled: bool,
    pub profile: Value,
}

pub trait InferenceService: Send + Sync + 'static {
    fn is_loaded(&self) -> bool {
        true
    }
    fn served_model_name(&self) -> Option<String> {
        None
    }
    fn resolve_model_name(&self, _requested: &str) -> Option<String> {
        self.served_model_name()
    }
    fn list_models(&self) -> Vec<ModelDescriptor>;
    fn telemetry(&self) -> TelemetryMetadata;
    fn control_telemetry(&self) -> ControlTelemetryResponse {
        let base = self.telemetry();
        let models = self
            .models_state()
            .iter()
            .map(ModelSlotTelemetry::from_runtime_state)
            .collect();
        ControlTelemetryResponse {
            active_model: base.active_model,
            vram_used_mib: base.vram_used_mib,
            vram_free_mib: base.vram_free_mib,
            ram_pool_mib: base.ram_pool_mib,
            host_vmm_mapped_mib: base.host_vmm_mapped_mib,
            host_vmm_total_mib: base.host_vmm_total_mib,
            disk_fallback_reads: base.disk_fallback_reads,
            disk_fallback_ms: base.disk_fallback_ms,
            expert_hit_pct: base.expert_hit_pct,
            active_requests: base.active_requests,
            loop_breaker_events: base.loop_breaker_events,
            models,
            vram_broker: None,
            host_memory_broker: None,
            gpu_scheduler: None,
        }
    }
    fn swap_abl4(&self, req: SwapAbl4Request) -> Result<ControlAck, ServerError>;
    fn swap_lora(&self, req: SwapLoraRequest) -> Result<ControlAck, ServerError>;
    fn set_debug_taps(&self, req: DebugTapConfig) -> Result<DebugTapStatus, ServerError>;
    fn get_debug_taps(&self) -> DebugTapStatus;
    fn get_debug_taps_for(&self, _model: Option<&str>) -> DebugTapStatus {
        self.get_debug_taps()
    }
    fn get_profile_detail(
        &self,
        _model: Option<&str>,
    ) -> Result<ProfileControlResponse, ServerError> {
        Err(ServerError::NotFound(
            "profile control unavailable".to_string(),
        ))
    }
    fn set_profile_control(
        &self,
        _req: ProfileControlRequest,
    ) -> Result<ProfileControlResponse, ServerError> {
        Err(ServerError::NotFound(
            "profile control unavailable".to_string(),
        ))
    }
    fn idle_release(&self) -> Result<IdleReleaseAck, ServerError> {
        Ok(IdleReleaseAck {
            released: false,
            already_released: true,
            active_requests: 0,
            vram_used_mib: 0,
        })
    }
    fn idle_release_model(&self, model: Option<&str>) -> Result<IdleReleaseAck, ServerError> {
        match model.map(str::trim).filter(|m| !m.is_empty()) {
            Some(id) => self.unload_model(id),
            None => self.idle_release(),
        }
    }
    fn generate(&self, req: GenerationRequest) -> Result<GenerationStream, ServerError>;
    fn embeddings(&self, _req: EmbeddingsRequest) -> Result<EmbeddingsResponse, ServerError> {
        Err(ServerError::NotFound(
            "embeddings model is not loaded".to_string(),
        ))
    }
    fn rerank(&self, _req: RerankRequest) -> Result<RerankResponse, ServerError> {
        Err(ServerError::NotFound(
            "reranker model is not loaded".to_string(),
        ))
    }
    fn cancel_request(&self, _request_id: &str) -> bool {
        false
    }
    fn models_state(&self) -> Vec<ModelRuntimeState> {
        let tel = self.telemetry();
        let loaded = self.is_loaded();
        self.list_models()
            .into_iter()
            .enumerate()
            .map(|(idx, m)| {
                let active = loaded && (tel.active_model == m.id || tel.active_model.is_empty());
                let ram = if active { tel.ram_pool_mib } else { 0 };
                ModelRuntimeState {
                    id: m.id,
                    residency: if active {
                        ModelResidency::CoResidentVram
                    } else if loaded {
                        ModelResidency::WarmRam
                    } else {
                        ModelResidency::Cold
                    },
                    active,
                    vram_mib: if active { tel.vram_used_mib } else { 0 },
                    ram_mib: ram,
                    host_ram_mib: ram,
                    ctx_size: None,
                    kv_dtype: None,
                    active_requests: if active { tel.active_requests } else { 0 },
                    last_used_ms: 0,
                    aliases: Vec::new(),
                    is_default: idx == 0,
                    role: None,
                }
            })
            .collect()
    }
    fn ui_state(&self) -> ServiceUiSnapshot {
        let telemetry = self.telemetry();
        let models = self.models_state();
        let hardware = HardwareMemoryState {
            vram_total_mib: telemetry
                .vram_used_mib
                .saturating_add(telemetry.vram_free_mib),
            vram_used_mib: telemetry.vram_used_mib,
            vram_free_mib: telemetry.vram_free_mib,
            ram_pool_mib: telemetry.ram_pool_mib,
            ..HardwareMemoryState::default()
        };
        ServiceUiSnapshot {
            telemetry,
            models,
            slots: Vec::new(),
            hardware,
            vram_broker: None,
            host_memory_broker: None,
            gpu_scheduler: None,
        }
    }
    fn load_model(&self, model_id: &str) -> Result<ModelRuntimeState, ServerError> {
        Err(ServerError::NotFound(format!(
            "dynamic load not supported for model '{model_id}'"
        )))
    }
    fn unload_model(&self, _model_id: &str) -> Result<IdleReleaseAck, ServerError> {
        self.idle_release()
    }
    fn demote_model(&self, model_id: &str) -> Result<ModelRuntimeState, ServerError> {
        Err(ServerError::NotFound(format!(
            "warm RAM demotion not supported for model '{model_id}'"
        )))
    }
}

#[derive(Debug, Clone)]
pub struct EmbeddingsRequest {
    pub model: Option<String>,
    pub inputs: Vec<String>,
    pub token_inputs: Vec<Vec<u32>>,
    pub dimensions: Option<usize>,
    pub encoding_format: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmbeddingItem {
    pub index: usize,
    pub embedding: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmbeddingsResponse {
    pub model: String,
    pub data: Vec<EmbeddingItem>,
    pub prompt_tokens: u32,
    pub borrow_ms: f64,
    pub compute_ms: f64,
    pub total_ms: f64,
}

#[derive(Debug, Clone)]
pub struct RerankRequest {
    pub model: Option<String>,
    pub query: String,
    pub documents: Vec<String>,
    pub top_n: Option<usize>,
    pub instruction: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RerankResultItem {
    pub index: usize,
    pub relevance_score: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RerankResponse {
    pub model: String,
    pub results: Vec<RerankResultItem>,
    pub prompt_tokens: u32,
    pub borrow_ms: f64,
    pub compute_ms: f64,
    pub total_ms: f64,
}
