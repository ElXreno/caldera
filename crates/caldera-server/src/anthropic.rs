use crate::monitor::{ApiMonitor, summarize_offered_tools};
use crate::router::AppState;
use crate::service::{
    AbortReason, GenerationEvent, GenerationMetrics, GenerationRequest, GenerationStop,
    InferenceService, TokenUsage, ToolChoice,
};
use crate::{
    AnthropicStopReason, ServerError, log_client_disconnect, log_request_completion,
    log_request_error, parse_keep_tool_prefix, resolve_request_id, with_request_id,
};
use axum::Json;
use axum::extract::State;
use axum::extract::rejection::JsonRejection;
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use caldera_codec::{
    ChatContentPart, ChatMessage, ChatRole, ImageAttachment, ToolCall, ToolDefinition,
    blake3_hex_prefix, decode_image_base64,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use tokio::sync::{Notify, mpsc};
use tokio_stream::wrappers::ReceiverStream;

static NEXT_MESSAGE_ID: AtomicU64 = AtomicU64::new(1);

fn next_message_id() -> String {
    let n = NEXT_MESSAGE_ID.fetch_add(1, Ordering::Relaxed);
    format!("msg_{n}")
}

fn anthropic_tool_id(id: &str) -> String {
    if id.starts_with("toolu_") {
        id.to_string()
    } else if let Some(rest) = id.strip_prefix("call_") {
        format!("toolu_{rest}")
    } else {
        format!("toolu_{id}")
    }
}

fn thinking_signature(id: &str, thinking: &str) -> String {
    format!("sig_{id}_{}", blake3_hex_prefix(thinking.as_bytes(), 16))
}

fn stop_reason_label(reason: AnthropicStopReason) -> &'static str {
    match reason {
        AnthropicStopReason::EndTurn => "end_turn",
        AnthropicStopReason::MaxTokens => "max_tokens",
        AnthropicStopReason::StopSequence => "stop_sequence",
        AnthropicStopReason::ToolUse => "tool_use",
    }
}

struct PendingRequestGuard {
    cancel: Arc<AtomicBool>,
    monitor: Arc<ApiMonitor>,
    req_id: String,
    armed: bool,
}

impl PendingRequestGuard {
    fn new(cancel: Arc<AtomicBool>, monitor: Arc<ApiMonitor>, req_id: String) -> Self {
        Self {
            cancel,
            monitor,
            req_id,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for PendingRequestGuard {
    fn drop(&mut self) {
        if self.armed {
            self.cancel.store(true, Ordering::Release);
            self.monitor.finish_request(
                &self.req_id,
                "cancelled",
                499,
                TokenUsage::default(),
                GenerationMetrics::default(),
                None,
                Some("client_disconnected"),
                None,
            );
        }
    }
}

fn parse_keep_tool_prefix_override(headers: &HeaderMap) -> Option<bool> {
    if let Some(raw) = headers
        .get("x-caldera-keep-tool-prefix")
        .or_else(|| headers.get("x-strata-keep-tool-prefix"))
        .and_then(|v| v.to_str().ok())
    {
        return match raw.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" => Some(true),
            "0" | "false" | "no" => Some(false),
            _ => None,
        };
    }
    if parse_keep_tool_prefix(headers) {
        return Some(true);
    }
    None
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnthropicOutputConfig {
    #[serde(default, deserialize_with = "crate::deserialize_optional_effort")]
    pub effort: Option<String>,
    #[serde(default)]
    pub format: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnthropicMessageRequest {
    pub model: String,
    pub max_tokens: u32,
    #[serde(default)]
    pub system: Option<AnthropicSystemInput>,
    pub messages: Vec<AnthropicInputMessage>,
    #[serde(default)]
    pub tools: Vec<AnthropicToolSpec>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default)]
    pub stop_sequences: Vec<String>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<u32>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub thinking: Option<AnthropicThinkingConfig>,
    #[serde(default)]
    pub output_config: Option<AnthropicOutputConfig>,
    #[serde(default, deserialize_with = "crate::deserialize_optional_effort")]
    pub effort: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnthropicThinkingConfig {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub budget_tokens: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum AnthropicSystemInput {
    Text(String),
    Blocks(Vec<AnthropicSystemBlock>),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnthropicSystemBlock {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnthropicInputMessage {
    pub role: String,
    pub content: AnthropicInputContent,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum AnthropicInputContent {
    Text(String),
    Blocks(Vec<AnthropicInputBlock>),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnthropicImageSource {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub media_type: Option<String>,
    #[serde(default)]
    pub data: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AnthropicInputBlock {
    Text {
        text: String,
    },
    Image {
        source: AnthropicImageSource,
    },
    Thinking {
        thinking: String,
        #[serde(default)]
        signature: Option<String>,
    },
    ToolUse {
        id: String,
        name: String,
        input: Value,
    },
    ToolResult {
        tool_use_id: String,
        #[serde(default)]
        content: Option<Value>,
        #[serde(default)]
        is_error: bool,
    },
    #[serde(other)]
    Other,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnthropicToolSpec {
    pub name: String,
    #[serde(rename = "type", default)]
    pub kind: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub input_schema: Option<Value>,
    #[serde(default)]
    pub defer_loading: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AnthropicContentBlock {
    Thinking {
        thinking: String,
        signature: String,
    },
    Text {
        text: String,
    },
    ToolUse {
        id: String,
        name: String,
        input: Value,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnthropicUsage {
    pub input_tokens: u32,
    pub output_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_creation_input_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_read_input_tokens: Option<u32>,
}

impl AnthropicUsage {
    fn from_usage_and_metrics(u: TokenUsage, m: GenerationMetrics) -> Self {
        let cached = m.cached_tokens.min(u.prompt_tokens);
        let uncached = u.prompt_tokens.saturating_sub(cached);
        Self {
            input_tokens: uncached,
            output_tokens: u.completion_tokens,
            cache_creation_input_tokens: Some(0),
            cache_read_input_tokens: Some(cached),
        }
    }
}

impl From<TokenUsage> for AnthropicUsage {
    fn from(u: TokenUsage) -> Self {
        Self {
            input_tokens: u.prompt_tokens,
            output_tokens: u.completion_tokens,
            cache_creation_input_tokens: Some(0),
            cache_read_input_tokens: Some(0),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct AnthropicMessageResponse {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub role: &'static str,
    pub model: String,
    pub content: Vec<AnthropicContentBlock>,
    pub stop_reason: AnthropicStopReason,
    pub stop_sequence: Option<String>,
    pub usage: AnthropicUsage,
}

#[derive(Debug, Clone, Serialize)]
struct AnthropicMessageStartPayload<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    message: AnthropicMessageStartShell<'a>,
}

#[derive(Debug, Clone, Serialize)]
struct AnthropicMessageStartShell<'a> {
    id: &'a str,
    #[serde(rename = "type")]
    kind: &'static str,
    role: &'static str,
    content: Vec<Value>,
    model: &'a str,
    stop_reason: Option<AnthropicStopReason>,
    stop_sequence: Option<String>,
    usage: AnthropicUsage,
}

#[derive(Debug, Clone, Serialize)]
struct AnthropicContentBlockStartPayload {
    #[serde(rename = "type")]
    kind: &'static str,
    index: usize,
    content_block: AnthropicContentBlock,
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type")]
enum AnthropicDeltaPayload {
    #[serde(rename = "thinking_delta")]
    Thinking { thinking: String },
    #[serde(rename = "signature_delta")]
    Signature { signature: String },
    #[serde(rename = "text_delta")]
    Text { text: String },
    #[serde(rename = "input_json_delta")]
    InputJson { partial_json: String },
}

#[derive(Debug, Clone, Serialize)]
struct AnthropicContentBlockDeltaPayload {
    #[serde(rename = "type")]
    kind: &'static str,
    index: usize,
    delta: AnthropicDeltaPayload,
}

#[derive(Debug, Clone, Serialize)]
struct AnthropicContentBlockStopPayload {
    #[serde(rename = "type")]
    kind: &'static str,
    index: usize,
}

#[derive(Debug, Clone, Serialize)]
struct AnthropicMessageDeltaBody {
    stop_reason: AnthropicStopReason,
    stop_sequence: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
struct AnthropicDeltaUsage {
    #[serde(skip_serializing_if = "Option::is_none")]
    input_tokens: Option<u32>,
    output_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    cache_creation_input_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cache_read_input_tokens: Option<u32>,
}

#[derive(Debug, Clone, Serialize)]
struct AnthropicMessageDeltaPayload {
    #[serde(rename = "type")]
    kind: &'static str,
    delta: AnthropicMessageDeltaBody,
    usage: AnthropicDeltaUsage,
}

#[derive(Debug, Clone, Serialize)]
struct AnthropicMessageStopPayload {
    #[serde(rename = "type")]
    kind: &'static str,
}

#[derive(Debug, Clone, Serialize)]
pub struct AnthropicErrorBody {
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub message: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct AnthropicErrorEnvelope {
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub error: AnthropicErrorBody,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum OpenBlockKind {
    Thinking,
    Text,
    ToolUse(String),
}

pub async fn create_message<S: InferenceService>(
    State(state): State<AppState<S>>,
    headers: HeaderMap,
    payload: Result<Json<AnthropicMessageRequest>, JsonRejection>,
) -> Response {
    let req_id = resolve_request_id(&headers);
    let Json(req) = match payload {
        Ok(j) => j,
        Err(rej) => {
            log_request_error(
                Some(&state.monitor),
                &req_id,
                "POST",
                "/v1/messages",
                400,
                "invalid_request_error",
            );
            return with_request_id(
                anthropic_error_response(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    &rej.body_text(),
                ),
                &req_id,
            );
        }
    };

    if req.model.trim().is_empty() || req.max_tokens == 0 || req.messages.is_empty() {
        log_request_error(
            Some(&state.monitor),
            &req_id,
            "POST",
            "/v1/messages",
            400,
            "invalid_request_error",
        );
        return with_request_id(
            anthropic_error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "model, max_tokens, and messages are required",
            ),
            &req_id,
        );
    }

    let input_snapshot = if state.monitor.is_enabled() {
        serde_json::to_value(&req).unwrap_or(Value::Null)
    } else {
        Value::Null
    };

    let keep_tool_prefix_override = parse_keep_tool_prefix_override(&headers);
    let stream = req.stream.unwrap_or(false);
    let thinking_enabled = req
        .thinking
        .as_ref()
        .is_some_and(|t| matches!(t.kind.as_str(), "enabled" | "adaptive"));
    let model = state
        .service
        .resolve_model_name(&req.model)
        .unwrap_or_else(|| req.model.clone());

    let cancel = Arc::new(AtomicBool::new(false));
    let gen_req = match convert_anthropic_request(
        req,
        thinking_enabled,
        keep_tool_prefix_override,
        Arc::clone(&cancel),
        req_id.clone(),
    ) {
        Ok(r) => r,
        Err(msg) => {
            log_request_error(
                Some(&state.monitor),
                &req_id,
                "POST",
                "/v1/messages",
                400,
                "invalid_request_error",
            );
            return with_request_id(
                anthropic_error_response(StatusCode::BAD_REQUEST, "invalid_request_error", &msg),
                &req_id,
            );
        }
    };

    let offered_tools = summarize_offered_tools(&gen_req.tools);
    state.monitor.start_request(
        req_id.clone(),
        "POST",
        "/v1/messages",
        model.clone(),
        stream,
        input_snapshot,
        offered_tools,
        Arc::clone(&cancel),
    );
    let mut pending_guard = PendingRequestGuard::new(
        Arc::clone(&cancel),
        Arc::clone(&state.monitor),
        req_id.clone(),
    );

    let svc = Arc::clone(&state.service);
    let gen_res = match tokio::task::spawn_blocking(move || svc.generate(gen_req)).await {
        Ok(r) => r,
        Err(e) => Err(ServerError::Internal(format!(
            "generation worker failed: {e}"
        ))),
    };
    let rx = match gen_res {
        Ok(rx) => rx,
        Err(err) => {
            pending_guard.disarm();
            let was_cancelled = cancel.load(Ordering::Acquire);
            let err_msg = err.to_string();
            let (status_label, code) = if was_cancelled {
                ("cancelled", 499)
            } else {
                let c = match &err {
                    ServerError::BadRequest(_) => 400,
                    ServerError::NotFound(_) => 404,
                    ServerError::ServiceUnavailable(_) => 503,
                    ServerError::Internal(_) => 500,
                };
                ("error", c)
            };
            state.monitor.finish_request(
                &req_id,
                status_label,
                code,
                TokenUsage::default(),
                GenerationMetrics::default(),
                None,
                Some(&err_msg),
                None,
            );
            if was_cancelled {
                let resp = (
                    StatusCode::from_u16(499).unwrap_or(StatusCode::REQUEST_TIMEOUT),
                    Json(AnthropicErrorEnvelope {
                        kind: "error",
                        error: AnthropicErrorBody {
                            kind: "cancelled",
                            message: "generation cancelled".to_string(),
                        },
                    }),
                )
                    .into_response();
                return with_request_id(resp, &req_id);
            }
            return with_request_id(map_service_error(&state.monitor, &req_id, err), &req_id);
        }
    };

    let message_id = next_message_id();

    if stream {
        let (tx, sse_rx) = mpsc::channel::<Result<Event, Infallible>>(64);
        let monitor = Arc::clone(&state.monitor);
        let shutdown = Arc::clone(&state.shutdown);
        let shutdown_flag = Arc::clone(&state.shutdown_flag);
        let req_id_bg = req_id.clone();
        tokio::spawn(async move {
            drive_anthropic_sse(
                rx,
                tx,
                message_id,
                model,
                thinking_enabled,
                cancel,
                monitor,
                shutdown,
                shutdown_flag,
                req_id_bg,
            )
            .await;
        });
        pending_guard.disarm();
        let resp = Sse::new(ReceiverStream::new(sse_rx))
            .keep_alive(KeepAlive::default())
            .into_response();
        with_request_id(resp, &req_id)
    } else {
        let resp = collect_anthropic_response(
            rx,
            message_id,
            model,
            thinking_enabled,
            cancel,
            Arc::clone(&state.monitor),
            Arc::clone(&state.shutdown),
            Arc::clone(&state.shutdown_flag),
            req_id.clone(),
            pending_guard,
        )
        .await;
        with_request_id(resp, &req_id)
    }
}

#[allow(clippy::too_many_arguments)]
async fn collect_anthropic_response(
    mut rx: mpsc::Receiver<GenerationEvent>,
    id: String,
    model: String,
    thinking_enabled: bool,
    cancel: Arc<AtomicBool>,
    monitor: Arc<ApiMonitor>,
    shutdown: Arc<Notify>,
    shutdown_flag: Arc<AtomicBool>,
    req_id: String,
    mut pending_guard: PendingRequestGuard,
) -> Response {
    let mut thinking = String::new();
    let mut text = String::new();
    let mut tool_blocks: Vec<AnthropicContentBlock> = Vec::new();
    let mut stop_reason = AnthropicStopReason::EndTurn;
    let mut stop_sequence = None;
    let mut usage = TokenUsage::default();
    let mut metrics = GenerationMetrics::default();
    let mut prompt_cached_tokens = 0u32;
    let mut open_streamed_tool: Option<String> = None;
    let mut completed = false;
    let mut saw_done = false;
    let mut saw_metrics = false;
    let mut saw_prompt_usage = false;

    if shutdown_flag.load(Ordering::Acquire) {
        cancel.store(true, Ordering::Release);
        pending_guard.disarm();
        monitor.finish_request(
            &req_id,
            "cancelled",
            503,
            usage,
            metrics,
            None,
            Some("server shutting down"),
            None,
        );
        return anthropic_error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "overloaded_error",
            "server shutting down",
        );
    }

    loop {
        let ev = tokio::select! {
            biased;
            _ = shutdown.notified() => {
                cancel.store(true, Ordering::Release);
                pending_guard.disarm();
                monitor.finish_request(
                    &req_id,
                    "cancelled",
                    503,
                    usage,
                    metrics,
                    None,
                    Some("server shutting down"),
                    None,
                );
                return anthropic_error_response(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "overloaded_error",
                    "server shutting down",
                );
            }
            maybe = rx.recv() => match maybe {
                Some(ev) => ev,
                None => break,
            }
        };

        match ev {
            GenerationEvent::PromptUsage {
                prompt_tokens,
                cached_tokens,
            } => {
                usage.prompt_tokens = prompt_tokens;
                prompt_cached_tokens = cached_tokens.min(prompt_tokens);
                metrics.cached_tokens = prompt_cached_tokens;
                saw_prompt_usage = true;
                monitor.record_prompt_usage_with_cache(
                    &req_id,
                    prompt_tokens,
                    prompt_cached_tokens,
                );
            }
            GenerationEvent::PrefillProgress { done, total, tok_s } => {
                monitor.record_prefill_progress(&req_id, done, total, tok_s);
            }
            GenerationEvent::DecodeTick { tool_preview } => {
                monitor.record_decode_tick(&req_id, &tool_preview);
            }
            GenerationEvent::ThinkingDelta(t) => {
                monitor.record_text_delta(&req_id, "reasoning", &t);
                if thinking_enabled {
                    thinking.push_str(&t);
                }
            }
            GenerationEvent::TextDelta(t) => {
                monitor.record_text_delta(&req_id, "output", &t);
                text.push_str(&t);
            }
            GenerationEvent::ToolCallStart {
                id: tc_id, name, ..
            } => {
                open_streamed_tool = Some(tc_id);
                monitor.record_tool_delta(&req_id, &name);
            }
            GenerationEvent::ToolCallArgsDelta { delta, .. } => {
                monitor.record_tool_delta(&req_id, &delta);
            }
            GenerationEvent::ToolCallComplete(tc) => {
                if open_streamed_tool.as_deref() == Some(tc.id.as_str()) {
                    open_streamed_tool = None;
                }
                monitor.record_tool_call(&req_id, &tc);
                tool_blocks.push(AnthropicContentBlock::ToolUse {
                    id: anthropic_tool_id(&tc.id),
                    name: tc.name,
                    input: tc.arguments,
                });
            }
            GenerationEvent::Metrics(m) => {
                metrics = m;
                if metrics.cached_tokens > 0 {
                    prompt_cached_tokens = metrics.cached_tokens;
                } else if prompt_cached_tokens > 0 {
                    metrics.cached_tokens = prompt_cached_tokens;
                }
                saw_metrics = true;
            }
            GenerationEvent::Done(summary) => {
                usage = summary.usage;
                metrics = summary.metrics;
                if metrics.cached_tokens == 0 && prompt_cached_tokens > 0 {
                    metrics.cached_tokens = prompt_cached_tokens.min(usage.prompt_tokens);
                }
                stop_sequence = summary.stop_sequence;
                stop_reason = map_anthropic_stop(summary.stop, !tool_blocks.is_empty());
                completed = true;
                saw_done = true;
                break;
            }
            GenerationEvent::Abort {
                reason,
                usage: abort_usage,
            } => {
                usage = abort_usage;
                if metrics.cached_tokens == 0 && prompt_cached_tokens > 0 {
                    metrics.cached_tokens = prompt_cached_tokens.min(usage.prompt_tokens);
                }
                let is_fatal_abort = matches!(
                    reason,
                    AbortReason::InternalError | AbortReason::LoopTerminated
                ) || (reason != AbortReason::MaxTokens
                    && (open_streamed_tool.is_some()
                        || (thinking.is_empty() && text.is_empty() && tool_blocks.is_empty())));
                if is_fatal_abort {
                    pending_guard.disarm();
                    let was_cancelled = cancel.load(Ordering::Acquire);
                    let (status_label, http_code, status_code, err_kind, msg) = if was_cancelled {
                        (
                            "cancelled",
                            499u16,
                            StatusCode::from_u16(499).unwrap_or(StatusCode::REQUEST_TIMEOUT),
                            "cancelled",
                            "generation cancelled",
                        )
                    } else {
                        let msg = match reason {
                            AbortReason::InternalError => "internal generation error",
                            AbortReason::LoopTerminated => "generation terminated by loop breaker",
                            _ if open_streamed_tool.is_some() => "tool call aborted mid-stream",
                            _ => "generation aborted before output",
                        };
                        (
                            "error",
                            500u16,
                            StatusCode::INTERNAL_SERVER_ERROR,
                            "api_error",
                            msg,
                        )
                    };
                    log_request_error(
                        Some(&monitor),
                        &req_id,
                        "POST",
                        "/v1/messages",
                        http_code,
                        err_kind,
                    );
                    monitor.finish_request(
                        &req_id,
                        status_label,
                        http_code,
                        usage,
                        metrics,
                        None,
                        Some(msg),
                        None,
                    );
                    return anthropic_error_response(status_code, err_kind, msg);
                }
                stop_reason = AnthropicStopReason::MaxTokens;
                stop_sequence = None;
                completed = true;
                break;
            }
        }
    }

    pending_guard.disarm();

    if !completed {
        let was_cancelled = cancel.load(Ordering::Acquire);
        let (status_label, http_code, status_code, err_kind, msg) = if was_cancelled {
            (
                "cancelled",
                499u16,
                StatusCode::from_u16(499).unwrap_or(StatusCode::REQUEST_TIMEOUT),
                "cancelled",
                "generation cancelled",
            )
        } else {
            (
                "error",
                500u16,
                StatusCode::INTERNAL_SERVER_ERROR,
                "api_error",
                "generation stream closed unexpectedly",
            )
        };
        log_request_error(
            Some(&monitor),
            &req_id,
            "POST",
            "/v1/messages",
            http_code,
            err_kind,
        );
        monitor.finish_request(
            &req_id,
            status_label,
            http_code,
            usage,
            metrics,
            None,
            Some(msg),
            None,
        );
        return anthropic_error_response(status_code, err_kind, msg);
    }

    let mut content = Vec::new();
    if !thinking.is_empty() {
        let sig = thinking_signature(&id, &thinking);
        content.push(AnthropicContentBlock::Thinking {
            thinking,
            signature: sig,
        });
    }
    if !text.is_empty() {
        content.push(AnthropicContentBlock::Text { text });
    }
    content.extend(tool_blocks);

    let stop_lbl = stop_reason_label(stop_reason);
    log_request_completion(
        Some(&monitor),
        &req_id,
        "POST",
        "/v1/messages",
        200,
        usage,
        metrics,
        stop_lbl,
    );

    let body = AnthropicMessageResponse {
        id,
        kind: "message",
        role: "assistant",
        model,
        content,
        stop_reason,
        stop_sequence,
        usage: if saw_done || saw_metrics || saw_prompt_usage {
            AnthropicUsage::from_usage_and_metrics(usage, metrics)
        } else {
            AnthropicUsage::from(usage)
        },
    };
    let raw_json = serde_json::to_string(&body).ok();
    monitor.finish_request(
        &req_id,
        "done",
        200,
        usage,
        metrics,
        Some(stop_lbl),
        None,
        raw_json.as_deref(),
    );

    (StatusCode::OK, Json(body)).into_response()
}

async fn close_open_block(
    tx: &mpsc::Sender<Result<Event, Infallible>>,
    open_block: &mut Option<(usize, OpenBlockKind)>,
    msg_id: &str,
    thinking_acc: &mut String,
) -> Result<(), ()> {
    let Some((prev_idx, kind)) = open_block.take() else {
        return Ok(());
    };
    if kind == OpenBlockKind::Thinking {
        let sig = thinking_signature(msg_id, thinking_acc);
        thinking_acc.clear();
        send_block_delta(
            tx,
            prev_idx,
            AnthropicDeltaPayload::Signature { signature: sig },
        )
        .await?;
    }
    send_block_stop(tx, prev_idx).await
}

#[allow(clippy::too_many_arguments)]
async fn drive_anthropic_sse(
    mut rx: mpsc::Receiver<GenerationEvent>,
    tx: mpsc::Sender<Result<Event, Infallible>>,
    id: String,
    model: String,
    thinking_enabled: bool,
    cancel: Arc<AtomicBool>,
    monitor: Arc<ApiMonitor>,
    shutdown: Arc<Notify>,
    shutdown_flag: Arc<AtomicBool>,
    req_id: String,
) {
    let mut sent_message_start = false;
    let mut prompt_tokens = 0u32;
    let mut cached_tokens = 0u32;
    let mut streamed_chunks = 0u32;
    let mut open_block: Option<(usize, OpenBlockKind)> = None;
    let mut thinking_acc = String::new();
    let mut next_block_index = 0usize;
    let mut emitted_any_tool = false;
    let mut streamed_tool_ids: HashSet<String> = HashSet::new();
    let mut last_metrics = GenerationMetrics::default();

    if shutdown_flag.load(Ordering::Acquire) {
        cancel.store(true, Ordering::Release);
        let err_payload = AnthropicErrorEnvelope {
            kind: "error",
            error: AnthropicErrorBody {
                kind: "overloaded_error",
                message: "server shutting down".to_string(),
            },
        };
        let _ = send_named_event(&tx, "error", &err_payload).await;
        let _ = send_named_event(
            &tx,
            "message_stop",
            &AnthropicMessageStopPayload {
                kind: "message_stop",
            },
        )
        .await;
        monitor.finish_request(
            &req_id,
            "cancelled",
            503,
            TokenUsage::default(),
            GenerationMetrics::default(),
            None,
            Some("server_shutdown"),
            None,
        );
        return;
    }

    loop {
        let ev = tokio::select! {
            biased;
            _ = tx.closed() => {
                cancel.store(true, Ordering::Release);
                log_client_disconnect(
                    Some(&monitor),
                    &req_id,
                    "POST",
                    "/v1/messages",
                    streamed_chunks,
                );
                monitor.finish_request(
                    &req_id,
                    "cancelled",
                    499,
                    TokenUsage { prompt_tokens, completion_tokens: 0 },
                    GenerationMetrics::default(),
                    None,
                    Some("client_disconnected"),
                    None,
                );
                return;
            }
            _ = shutdown.notified() => {
                cancel.store(true, Ordering::Release);
                let err_payload = AnthropicErrorEnvelope {
                    kind: "error",
                    error: AnthropicErrorBody {
                        kind: "overloaded_error",
                        message: "server shutting down".to_string(),
                    },
                };
                let _ = send_named_event(&tx, "error", &err_payload).await;
                let _ = send_named_event(
                    &tx,
                    "message_stop",
                    &AnthropicMessageStopPayload {
                        kind: "message_stop",
                    },
                )
                .await;
                monitor.finish_request(
                    &req_id,
                    "cancelled",
                    503,
                    TokenUsage { prompt_tokens, completion_tokens: 0 },
                    GenerationMetrics::default(),
                    None,
                    Some("server_shutdown"),
                    None,
                );
                return;
            }
            maybe = rx.recv() => match maybe {
                Some(ev) => ev,
                None => break,
            }
        };

        match ev {
            GenerationEvent::PromptUsage {
                prompt_tokens: pt,
                cached_tokens: ct,
            } => {
                prompt_tokens = pt;
                cached_tokens = ct.min(pt);
                last_metrics.cached_tokens = cached_tokens;
                monitor.record_prompt_usage_with_cache(&req_id, pt, cached_tokens);
            }
            GenerationEvent::PrefillProgress { done, total, tok_s } => {
                monitor.record_prefill_progress(&req_id, done, total, tok_s);
            }
            GenerationEvent::DecodeTick { tool_preview } => {
                monitor.record_decode_tick(&req_id, &tool_preview);
            }
            GenerationEvent::ThinkingDelta(t) => {
                monitor.record_text_delta(&req_id, "reasoning", &t);
                if !thinking_enabled || t.is_empty() {
                    continue;
                }
                streamed_chunks = streamed_chunks.saturating_add(1);
                if !sent_message_start {
                    let cached = cached_tokens.min(prompt_tokens);
                    let uncached = prompt_tokens.saturating_sub(cached);
                    if send_message_start_with_cache(&tx, &id, &model, uncached, cached)
                        .await
                        .is_err()
                    {
                        cancel.store(true, Ordering::Release);
                        log_client_disconnect(
                            Some(&monitor),
                            &req_id,
                            "POST",
                            "/v1/messages",
                            streamed_chunks,
                        );
                        monitor.finish_request(
                            &req_id,
                            "cancelled",
                            499,
                            TokenUsage {
                                prompt_tokens,
                                completion_tokens: 0,
                            },
                            last_metrics,
                            None,
                            Some("client_disconnected"),
                            None,
                        );
                        return;
                    }
                    sent_message_start = true;
                }
                let block_idx = match &open_block {
                    Some((idx, OpenBlockKind::Thinking)) => *idx,
                    Some(_) => {
                        if close_open_block(&tx, &mut open_block, &id, &mut thinking_acc)
                            .await
                            .is_err()
                        {
                            cancel.store(true, Ordering::Release);
                            log_client_disconnect(
                                Some(&monitor),
                                &req_id,
                                "POST",
                                "/v1/messages",
                                streamed_chunks,
                            );
                            monitor.finish_request(
                                &req_id,
                                "cancelled",
                                499,
                                TokenUsage {
                                    prompt_tokens,
                                    completion_tokens: 0,
                                },
                                last_metrics,
                                None,
                                Some("client_disconnected"),
                                None,
                            );
                            return;
                        }
                        let idx = next_block_index;
                        next_block_index += 1;
                        if send_block_start(
                            &tx,
                            idx,
                            AnthropicContentBlock::Thinking {
                                thinking: String::new(),
                                signature: String::new(),
                            },
                        )
                        .await
                        .is_err()
                        {
                            cancel.store(true, Ordering::Release);
                            log_client_disconnect(
                                Some(&monitor),
                                &req_id,
                                "POST",
                                "/v1/messages",
                                streamed_chunks,
                            );
                            monitor.finish_request(
                                &req_id,
                                "cancelled",
                                499,
                                TokenUsage {
                                    prompt_tokens,
                                    completion_tokens: 0,
                                },
                                last_metrics,
                                None,
                                Some("client_disconnected"),
                                None,
                            );
                            return;
                        }
                        open_block = Some((idx, OpenBlockKind::Thinking));
                        idx
                    }
                    None => {
                        let idx = next_block_index;
                        next_block_index += 1;
                        if send_block_start(
                            &tx,
                            idx,
                            AnthropicContentBlock::Thinking {
                                thinking: String::new(),
                                signature: String::new(),
                            },
                        )
                        .await
                        .is_err()
                        {
                            cancel.store(true, Ordering::Release);
                            log_client_disconnect(
                                Some(&monitor),
                                &req_id,
                                "POST",
                                "/v1/messages",
                                streamed_chunks,
                            );
                            monitor.finish_request(
                                &req_id,
                                "cancelled",
                                499,
                                TokenUsage {
                                    prompt_tokens,
                                    completion_tokens: 0,
                                },
                                last_metrics,
                                None,
                                Some("client_disconnected"),
                                None,
                            );
                            return;
                        }
                        open_block = Some((idx, OpenBlockKind::Thinking));
                        idx
                    }
                };
                thinking_acc.push_str(&t);
                if send_block_delta(
                    &tx,
                    block_idx,
                    AnthropicDeltaPayload::Thinking { thinking: t },
                )
                .await
                .is_err()
                {
                    cancel.store(true, Ordering::Release);
                    log_client_disconnect(
                        Some(&monitor),
                        &req_id,
                        "POST",
                        "/v1/messages",
                        streamed_chunks,
                    );
                    monitor.finish_request(
                        &req_id,
                        "cancelled",
                        499,
                        TokenUsage {
                            prompt_tokens,
                            completion_tokens: 0,
                        },
                        last_metrics,
                        None,
                        Some("client_disconnected"),
                        None,
                    );
                    return;
                }
            }
            GenerationEvent::TextDelta(t) => {
                if t.is_empty() {
                    continue;
                }
                monitor.record_text_delta(&req_id, "output", &t);
                streamed_chunks = streamed_chunks.saturating_add(1);
                if !sent_message_start {
                    let cached = cached_tokens.min(prompt_tokens);
                    let uncached = prompt_tokens.saturating_sub(cached);
                    if send_message_start_with_cache(&tx, &id, &model, uncached, cached)
                        .await
                        .is_err()
                    {
                        cancel.store(true, Ordering::Release);
                        log_client_disconnect(
                            Some(&monitor),
                            &req_id,
                            "POST",
                            "/v1/messages",
                            streamed_chunks,
                        );
                        monitor.finish_request(
                            &req_id,
                            "cancelled",
                            499,
                            TokenUsage {
                                prompt_tokens,
                                completion_tokens: 0,
                            },
                            last_metrics,
                            None,
                            Some("client_disconnected"),
                            None,
                        );
                        return;
                    }
                    sent_message_start = true;
                }
                let block_idx = match &open_block {
                    Some((idx, OpenBlockKind::Text)) => *idx,
                    Some(_) => {
                        if close_open_block(&tx, &mut open_block, &id, &mut thinking_acc)
                            .await
                            .is_err()
                        {
                            cancel.store(true, Ordering::Release);
                            log_client_disconnect(
                                Some(&monitor),
                                &req_id,
                                "POST",
                                "/v1/messages",
                                streamed_chunks,
                            );
                            monitor.finish_request(
                                &req_id,
                                "cancelled",
                                499,
                                TokenUsage {
                                    prompt_tokens,
                                    completion_tokens: 0,
                                },
                                last_metrics,
                                None,
                                Some("client_disconnected"),
                                None,
                            );
                            return;
                        }
                        let idx = next_block_index;
                        next_block_index += 1;
                        if send_block_start(
                            &tx,
                            idx,
                            AnthropicContentBlock::Text {
                                text: String::new(),
                            },
                        )
                        .await
                        .is_err()
                        {
                            cancel.store(true, Ordering::Release);
                            log_client_disconnect(
                                Some(&monitor),
                                &req_id,
                                "POST",
                                "/v1/messages",
                                streamed_chunks,
                            );
                            monitor.finish_request(
                                &req_id,
                                "cancelled",
                                499,
                                TokenUsage {
                                    prompt_tokens,
                                    completion_tokens: 0,
                                },
                                last_metrics,
                                None,
                                Some("client_disconnected"),
                                None,
                            );
                            return;
                        }
                        open_block = Some((idx, OpenBlockKind::Text));
                        idx
                    }
                    None => {
                        let idx = next_block_index;
                        next_block_index += 1;
                        if send_block_start(
                            &tx,
                            idx,
                            AnthropicContentBlock::Text {
                                text: String::new(),
                            },
                        )
                        .await
                        .is_err()
                        {
                            cancel.store(true, Ordering::Release);
                            log_client_disconnect(
                                Some(&monitor),
                                &req_id,
                                "POST",
                                "/v1/messages",
                                streamed_chunks,
                            );
                            monitor.finish_request(
                                &req_id,
                                "cancelled",
                                499,
                                TokenUsage {
                                    prompt_tokens,
                                    completion_tokens: 0,
                                },
                                last_metrics,
                                None,
                                Some("client_disconnected"),
                                None,
                            );
                            return;
                        }
                        open_block = Some((idx, OpenBlockKind::Text));
                        idx
                    }
                };
                if send_block_delta(&tx, block_idx, AnthropicDeltaPayload::Text { text: t })
                    .await
                    .is_err()
                {
                    cancel.store(true, Ordering::Release);
                    log_client_disconnect(
                        Some(&monitor),
                        &req_id,
                        "POST",
                        "/v1/messages",
                        streamed_chunks,
                    );
                    monitor.finish_request(
                        &req_id,
                        "cancelled",
                        499,
                        TokenUsage {
                            prompt_tokens,
                            completion_tokens: 0,
                        },
                        last_metrics,
                        None,
                        Some("client_disconnected"),
                        None,
                    );
                    return;
                }
            }
            GenerationEvent::ToolCallStart {
                id: tc_id, name, ..
            } => {
                monitor.record_tool_delta(&req_id, &name);
                streamed_chunks = streamed_chunks.saturating_add(1);
                if !sent_message_start {
                    let cached = cached_tokens.min(prompt_tokens);
                    let uncached = prompt_tokens.saturating_sub(cached);
                    if send_message_start_with_cache(&tx, &id, &model, uncached, cached)
                        .await
                        .is_err()
                    {
                        cancel.store(true, Ordering::Release);
                        log_client_disconnect(
                            Some(&monitor),
                            &req_id,
                            "POST",
                            "/v1/messages",
                            streamed_chunks,
                        );
                        monitor.finish_request(
                            &req_id,
                            "cancelled",
                            499,
                            TokenUsage {
                                prompt_tokens,
                                completion_tokens: 0,
                            },
                            last_metrics,
                            None,
                            Some("client_disconnected"),
                            None,
                        );
                        return;
                    }
                    sent_message_start = true;
                }
                if close_open_block(&tx, &mut open_block, &id, &mut thinking_acc)
                    .await
                    .is_err()
                {
                    cancel.store(true, Ordering::Release);
                    log_client_disconnect(
                        Some(&monitor),
                        &req_id,
                        "POST",
                        "/v1/messages",
                        streamed_chunks,
                    );
                    monitor.finish_request(
                        &req_id,
                        "cancelled",
                        499,
                        TokenUsage {
                            prompt_tokens,
                            completion_tokens: 0,
                        },
                        last_metrics,
                        None,
                        Some("client_disconnected"),
                        None,
                    );
                    return;
                }
                let idx = next_block_index;
                next_block_index += 1;
                emitted_any_tool = true;
                streamed_tool_ids.insert(tc_id.clone());
                let tool_id = anthropic_tool_id(&tc_id);
                if send_block_start(
                    &tx,
                    idx,
                    AnthropicContentBlock::ToolUse {
                        id: tool_id,
                        name,
                        input: json!({}),
                    },
                )
                .await
                .is_err()
                {
                    cancel.store(true, Ordering::Release);
                    log_client_disconnect(
                        Some(&monitor),
                        &req_id,
                        "POST",
                        "/v1/messages",
                        streamed_chunks,
                    );
                    monitor.finish_request(
                        &req_id,
                        "cancelled",
                        499,
                        TokenUsage {
                            prompt_tokens,
                            completion_tokens: 0,
                        },
                        last_metrics,
                        None,
                        Some("client_disconnected"),
                        None,
                    );
                    return;
                }
                open_block = Some((idx, OpenBlockKind::ToolUse(tc_id)));
            }
            GenerationEvent::ToolCallArgsDelta {
                id: tc_id, delta, ..
            } => {
                if delta.is_empty() {
                    continue;
                }
                monitor.record_tool_delta(&req_id, &delta);
                if !streamed_tool_ids.contains(&tc_id) {
                    continue;
                }
                let Some((idx, OpenBlockKind::ToolUse(ref open_id))) = open_block else {
                    continue;
                };
                if open_id != &tc_id {
                    continue;
                }
                streamed_chunks = streamed_chunks.saturating_add(1);
                if send_block_delta(
                    &tx,
                    idx,
                    AnthropicDeltaPayload::InputJson {
                        partial_json: delta,
                    },
                )
                .await
                .is_err()
                {
                    cancel.store(true, Ordering::Release);
                    log_client_disconnect(
                        Some(&monitor),
                        &req_id,
                        "POST",
                        "/v1/messages",
                        streamed_chunks,
                    );
                    monitor.finish_request(
                        &req_id,
                        "cancelled",
                        499,
                        TokenUsage {
                            prompt_tokens,
                            completion_tokens: 0,
                        },
                        last_metrics,
                        None,
                        Some("client_disconnected"),
                        None,
                    );
                    return;
                }
            }
            GenerationEvent::ToolCallComplete(tc) => {
                monitor.record_tool_call(&req_id, &tc);
                if streamed_tool_ids.contains(&tc.id) {
                    emitted_any_tool = true;
                    if let Some((idx, OpenBlockKind::ToolUse(ref open_id))) = open_block
                        && open_id == &tc.id
                    {
                        if send_block_stop(&tx, idx).await.is_err() {
                            cancel.store(true, Ordering::Release);
                            log_client_disconnect(
                                Some(&monitor),
                                &req_id,
                                "POST",
                                "/v1/messages",
                                streamed_chunks,
                            );
                            monitor.finish_request(
                                &req_id,
                                "cancelled",
                                499,
                                TokenUsage {
                                    prompt_tokens,
                                    completion_tokens: 0,
                                },
                                last_metrics,
                                None,
                                Some("client_disconnected"),
                                None,
                            );
                            return;
                        }
                        open_block = None;
                    }
                    continue;
                }
                streamed_chunks = streamed_chunks.saturating_add(1);
                if !sent_message_start {
                    let cached = cached_tokens.min(prompt_tokens);
                    let uncached = prompt_tokens.saturating_sub(cached);
                    if send_message_start_with_cache(&tx, &id, &model, uncached, cached)
                        .await
                        .is_err()
                    {
                        cancel.store(true, Ordering::Release);
                        log_client_disconnect(
                            Some(&monitor),
                            &req_id,
                            "POST",
                            "/v1/messages",
                            streamed_chunks,
                        );
                        monitor.finish_request(
                            &req_id,
                            "cancelled",
                            499,
                            TokenUsage {
                                prompt_tokens,
                                completion_tokens: 0,
                            },
                            GenerationMetrics::default(),
                            None,
                            Some("client_disconnected"),
                            None,
                        );
                        return;
                    }
                    sent_message_start = true;
                }
                if close_open_block(&tx, &mut open_block, &id, &mut thinking_acc)
                    .await
                    .is_err()
                {
                    cancel.store(true, Ordering::Release);
                    log_client_disconnect(
                        Some(&monitor),
                        &req_id,
                        "POST",
                        "/v1/messages",
                        streamed_chunks,
                    );
                    monitor.finish_request(
                        &req_id,
                        "cancelled",
                        499,
                        TokenUsage {
                            prompt_tokens,
                            completion_tokens: 0,
                        },
                        GenerationMetrics::default(),
                        None,
                        Some("client_disconnected"),
                        None,
                    );
                    return;
                }
                let idx = next_block_index;
                next_block_index += 1;
                emitted_any_tool = true;

                let tool_id = anthropic_tool_id(&tc.id);
                let partial_json =
                    serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".to_string());

                if send_block_start(
                    &tx,
                    idx,
                    AnthropicContentBlock::ToolUse {
                        id: tool_id,
                        name: tc.name,
                        input: json!({}),
                    },
                )
                .await
                .is_err()
                {
                    cancel.store(true, Ordering::Release);
                    log_client_disconnect(
                        Some(&monitor),
                        &req_id,
                        "POST",
                        "/v1/messages",
                        streamed_chunks,
                    );
                    monitor.finish_request(
                        &req_id,
                        "cancelled",
                        499,
                        TokenUsage {
                            prompt_tokens,
                            completion_tokens: 0,
                        },
                        GenerationMetrics::default(),
                        None,
                        Some("client_disconnected"),
                        None,
                    );
                    return;
                }
                if send_block_delta(&tx, idx, AnthropicDeltaPayload::InputJson { partial_json })
                    .await
                    .is_err()
                {
                    cancel.store(true, Ordering::Release);
                    log_client_disconnect(
                        Some(&monitor),
                        &req_id,
                        "POST",
                        "/v1/messages",
                        streamed_chunks,
                    );
                    monitor.finish_request(
                        &req_id,
                        "cancelled",
                        499,
                        TokenUsage {
                            prompt_tokens,
                            completion_tokens: 0,
                        },
                        GenerationMetrics::default(),
                        None,
                        Some("client_disconnected"),
                        None,
                    );
                    return;
                }
                if send_block_stop(&tx, idx).await.is_err() {
                    cancel.store(true, Ordering::Release);
                    log_client_disconnect(
                        Some(&monitor),
                        &req_id,
                        "POST",
                        "/v1/messages",
                        streamed_chunks,
                    );
                    monitor.finish_request(
                        &req_id,
                        "cancelled",
                        499,
                        TokenUsage {
                            prompt_tokens,
                            completion_tokens: 0,
                        },
                        GenerationMetrics::default(),
                        None,
                        Some("client_disconnected"),
                        None,
                    );
                    return;
                }
            }
            GenerationEvent::Metrics(m) => {
                last_metrics = m;
                if m.cached_tokens > 0 {
                    cached_tokens = m.cached_tokens;
                } else if cached_tokens > 0 {
                    last_metrics.cached_tokens = cached_tokens;
                }
            }
            GenerationEvent::Done(summary) => {
                let cached = if summary.metrics.cached_tokens > 0 {
                    summary.metrics.cached_tokens
                } else {
                    cached_tokens
                }
                .min(summary.usage.prompt_tokens);
                let uncached = summary.usage.prompt_tokens.saturating_sub(cached);
                let mut final_metrics = summary.metrics;
                final_metrics.cached_tokens = cached;
                if !sent_message_start
                    && send_message_start_with_cache(&tx, &id, &model, uncached, cached)
                        .await
                        .is_err()
                {
                    cancel.store(true, Ordering::Release);
                    log_client_disconnect(
                        Some(&monitor),
                        &req_id,
                        "POST",
                        "/v1/messages",
                        summary.usage.completion_tokens,
                    );
                    monitor.finish_request(
                        &req_id,
                        "cancelled",
                        499,
                        summary.usage,
                        final_metrics,
                        None,
                        Some("client_disconnected"),
                        None,
                    );
                    return;
                }
                if close_open_block(&tx, &mut open_block, &id, &mut thinking_acc)
                    .await
                    .is_err()
                {
                    cancel.store(true, Ordering::Release);
                    log_client_disconnect(
                        Some(&monitor),
                        &req_id,
                        "POST",
                        "/v1/messages",
                        summary.usage.completion_tokens,
                    );
                    monitor.finish_request(
                        &req_id,
                        "cancelled",
                        499,
                        summary.usage,
                        final_metrics,
                        None,
                        Some("client_disconnected"),
                        None,
                    );
                    return;
                }
                let stop_reason = map_anthropic_stop(summary.stop, emitted_any_tool);
                let delta_payload = AnthropicMessageDeltaPayload {
                    kind: "message_delta",
                    delta: AnthropicMessageDeltaBody {
                        stop_reason,
                        stop_sequence: summary.stop_sequence,
                    },
                    usage: AnthropicDeltaUsage {
                        input_tokens: Some(uncached),
                        output_tokens: summary.usage.completion_tokens,
                        cache_creation_input_tokens: Some(0),
                        cache_read_input_tokens: Some(cached),
                    },
                };
                if send_named_event(&tx, "message_delta", &delta_payload)
                    .await
                    .is_err()
                {
                    cancel.store(true, Ordering::Release);
                    log_client_disconnect(
                        Some(&monitor),
                        &req_id,
                        "POST",
                        "/v1/messages",
                        summary.usage.completion_tokens,
                    );
                    monitor.finish_request(
                        &req_id,
                        "cancelled",
                        499,
                        summary.usage,
                        final_metrics,
                        None,
                        Some("client_disconnected"),
                        None,
                    );
                    return;
                }
                let _ = send_named_event(
                    &tx,
                    "message_stop",
                    &AnthropicMessageStopPayload {
                        kind: "message_stop",
                    },
                )
                .await;
                let stop_lbl = stop_reason_label(stop_reason);
                log_request_completion(
                    Some(&monitor),
                    &req_id,
                    "POST",
                    "/v1/messages",
                    200,
                    summary.usage,
                    final_metrics,
                    stop_lbl,
                );
                monitor.finish_request(
                    &req_id,
                    "done",
                    200,
                    summary.usage,
                    final_metrics,
                    Some(stop_lbl),
                    None,
                    None,
                );
                return;
            }
            GenerationEvent::Abort { reason, usage } => {
                let has_open_tool = matches!(open_block, Some((_, OpenBlockKind::ToolUse(_))));
                let is_error_abort = matches!(
                    reason,
                    AbortReason::InternalError | AbortReason::LoopTerminated
                ) || (reason != AbortReason::MaxTokens
                    && (!sent_message_start || has_open_tool));
                if is_error_abort {
                    let was_cancelled = cancel.load(Ordering::Acquire);
                    let (status_label, http_code, err_kind, msg) = if was_cancelled {
                        ("cancelled", 499u16, "cancelled", "generation cancelled")
                    } else {
                        let msg = match reason {
                            AbortReason::InternalError => "internal generation error",
                            AbortReason::LoopTerminated => "generation terminated by loop breaker",
                            _ if has_open_tool => "tool call aborted mid-stream",
                            _ => "generation aborted before output",
                        };
                        ("error", 500u16, "api_error", msg)
                    };
                    log_request_error(
                        Some(&monitor),
                        &req_id,
                        "POST",
                        "/v1/messages",
                        http_code,
                        err_kind,
                    );
                    if !was_cancelled {
                        let err_payload = AnthropicErrorEnvelope {
                            kind: "error",
                            error: AnthropicErrorBody {
                                kind: "api_error",
                                message: msg.to_string(),
                            },
                        };
                        let _ = send_named_event(&tx, "error", &err_payload).await;
                    }
                    if sent_message_start
                        || matches!(
                            reason,
                            AbortReason::InternalError | AbortReason::LoopTerminated
                        )
                    {
                        let _ = send_named_event(
                            &tx,
                            "message_stop",
                            &AnthropicMessageStopPayload {
                                kind: "message_stop",
                            },
                        )
                        .await;
                    }
                    monitor.finish_request(
                        &req_id,
                        status_label,
                        http_code,
                        usage,
                        last_metrics,
                        None,
                        Some(msg),
                        None,
                    );
                    return;
                }
                let cached = if last_metrics.cached_tokens > 0 {
                    last_metrics.cached_tokens
                } else {
                    cached_tokens
                }
                .min(usage.prompt_tokens);
                let uncached = usage.prompt_tokens.saturating_sub(cached);
                let mut abort_metrics = last_metrics;
                abort_metrics.cached_tokens = cached;
                if !sent_message_start
                    && send_message_start_with_cache(&tx, &id, &model, uncached, cached)
                        .await
                        .is_err()
                {
                    cancel.store(true, Ordering::Release);
                    log_client_disconnect(
                        Some(&monitor),
                        &req_id,
                        "POST",
                        "/v1/messages",
                        usage.completion_tokens,
                    );
                    monitor.finish_request(
                        &req_id,
                        "cancelled",
                        499,
                        usage,
                        abort_metrics,
                        None,
                        Some("client_disconnected"),
                        None,
                    );
                    return;
                }
                if close_open_block(&tx, &mut open_block, &id, &mut thinking_acc)
                    .await
                    .is_err()
                {
                    cancel.store(true, Ordering::Release);
                    log_client_disconnect(
                        Some(&monitor),
                        &req_id,
                        "POST",
                        "/v1/messages",
                        usage.completion_tokens,
                    );
                    monitor.finish_request(
                        &req_id,
                        "cancelled",
                        499,
                        usage,
                        abort_metrics,
                        None,
                        Some("client_disconnected"),
                        None,
                    );
                    return;
                }
                let delta_payload = AnthropicMessageDeltaPayload {
                    kind: "message_delta",
                    delta: AnthropicMessageDeltaBody {
                        stop_reason: AnthropicStopReason::MaxTokens,
                        stop_sequence: None,
                    },
                    usage: AnthropicDeltaUsage {
                        input_tokens: Some(uncached),
                        output_tokens: usage.completion_tokens,
                        cache_creation_input_tokens: Some(0),
                        cache_read_input_tokens: Some(cached),
                    },
                };
                let _ = send_named_event(&tx, "message_delta", &delta_payload).await;
                let _ = send_named_event(
                    &tx,
                    "message_stop",
                    &AnthropicMessageStopPayload {
                        kind: "message_stop",
                    },
                )
                .await;
                log_request_completion(
                    Some(&monitor),
                    &req_id,
                    "POST",
                    "/v1/messages",
                    200,
                    usage,
                    abort_metrics,
                    "max_tokens",
                );
                monitor.finish_request(
                    &req_id,
                    "done",
                    200,
                    usage,
                    abort_metrics,
                    Some("max_tokens"),
                    None,
                    None,
                );
                return;
            }
        }
    }

    let was_cancelled = cancel.load(Ordering::Acquire);
    let (status_label, http_code, err_kind, msg) = if was_cancelled {
        ("cancelled", 499u16, "cancelled", "generation cancelled")
    } else {
        (
            "error",
            500u16,
            "api_error",
            "generation stream closed unexpectedly",
        )
    };
    log_request_error(
        Some(&monitor),
        &req_id,
        "POST",
        "/v1/messages",
        http_code,
        err_kind,
    );
    if !was_cancelled {
        let err_payload = AnthropicErrorEnvelope {
            kind: "error",
            error: AnthropicErrorBody {
                kind: "api_error",
                message: msg.to_string(),
            },
        };
        let _ = send_named_event(&tx, "error", &err_payload).await;
    }
    let _ = send_named_event(
        &tx,
        "message_stop",
        &AnthropicMessageStopPayload {
            kind: "message_stop",
        },
    )
    .await;
    monitor.finish_request(
        &req_id,
        status_label,
        http_code,
        TokenUsage {
            prompt_tokens,
            completion_tokens: 0,
        },
        last_metrics,
        None,
        Some(msg),
        None,
    );
}

async fn send_message_start_with_cache(
    tx: &mpsc::Sender<Result<Event, Infallible>>,
    id: &str,
    model: &str,
    input_tokens: u32,
    cache_read_input_tokens: u32,
) -> Result<(), ()> {
    let payload = AnthropicMessageStartPayload {
        kind: "message_start",
        message: AnthropicMessageStartShell {
            id,
            kind: "message",
            role: "assistant",
            content: Vec::new(),
            model,
            stop_reason: None,
            stop_sequence: None,
            usage: AnthropicUsage {
                input_tokens,
                output_tokens: 0,
                cache_creation_input_tokens: Some(0),
                cache_read_input_tokens: Some(cache_read_input_tokens),
            },
        },
    };
    send_named_event(tx, "message_start", &payload).await
}

async fn send_block_start(
    tx: &mpsc::Sender<Result<Event, Infallible>>,
    index: usize,
    content_block: AnthropicContentBlock,
) -> Result<(), ()> {
    let payload = AnthropicContentBlockStartPayload {
        kind: "content_block_start",
        index,
        content_block,
    };
    send_named_event(tx, "content_block_start", &payload).await
}

async fn send_block_delta(
    tx: &mpsc::Sender<Result<Event, Infallible>>,
    index: usize,
    delta: AnthropicDeltaPayload,
) -> Result<(), ()> {
    let payload = AnthropicContentBlockDeltaPayload {
        kind: "content_block_delta",
        index,
        delta,
    };
    send_named_event(tx, "content_block_delta", &payload).await
}

async fn send_block_stop(
    tx: &mpsc::Sender<Result<Event, Infallible>>,
    index: usize,
) -> Result<(), ()> {
    let payload = AnthropicContentBlockStopPayload {
        kind: "content_block_stop",
        index,
    };
    send_named_event(tx, "content_block_stop", &payload).await
}

async fn send_named_event<T: Serialize>(
    tx: &mpsc::Sender<Result<Event, Infallible>>,
    event_name: &'static str,
    payload: &T,
) -> Result<(), ()> {
    let data = serde_json::to_string(payload).map_err(|_| ())?;
    tx.send(Ok(Event::default().event(event_name).data(data)))
        .await
        .map_err(|_| ())
}

fn map_anthropic_stop(stop: GenerationStop, emitted_tools: bool) -> AnthropicStopReason {
    match stop {
        GenerationStop::ToolCalls => AnthropicStopReason::ToolUse,
        GenerationStop::Length => AnthropicStopReason::MaxTokens,
        GenerationStop::StopSequence => AnthropicStopReason::StopSequence,
        GenerationStop::Stop | GenerationStop::ContentFilter => {
            if emitted_tools {
                AnthropicStopReason::ToolUse
            } else {
                AnthropicStopReason::EndTurn
            }
        }
    }
}

fn parse_anthropic_tool_choice(raw: Option<&Value>) -> Result<ToolChoice, String> {
    let Some(val) = raw else {
        return Ok(ToolChoice::Auto);
    };
    match val {
        Value::String(s) => match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(ToolChoice::Auto),
            "any" | "required" => Ok(ToolChoice::Any),
            "none" => Ok(ToolChoice::None),
            other => Err(format!("unsupported tool_choice '{other}'")),
        },
        Value::Object(obj) => {
            let ty = obj
                .get("type")
                .and_then(Value::as_str)
                .ok_or_else(|| "tool_choice object missing type".to_string())?;
            match ty {
                "auto" => Ok(ToolChoice::Auto),
                "any" => Ok(ToolChoice::Any),
                "none" => Ok(ToolChoice::None),
                "tool" => {
                    let name = obj
                        .get("name")
                        .and_then(Value::as_str)
                        .filter(|s| !s.trim().is_empty())
                        .ok_or_else(|| {
                            "tool_choice type 'tool' requires non-empty name".to_string()
                        })?;
                    Ok(ToolChoice::Tool(name.to_string()))
                }
                other => Err(format!("unsupported tool_choice type '{other}'")),
            }
        }
        _ => Err("invalid tool_choice value".to_string()),
    }
}

fn resolve_anthropic_reasoning_effort(
    req: &AnthropicMessageRequest,
    thinking_enabled: bool,
) -> Result<Option<String>, String> {
    if !thinking_enabled {
        return Ok(None);
    }
    let explicit = req
        .output_config
        .as_ref()
        .and_then(|c| c.effort.as_deref())
        .or(req.effort.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty());
    if let Some(eff) = explicit {
        return crate::normalize_and_validate_reasoning_effort(eff);
    }
    if let Some(budget) = req.thinking.as_ref().and_then(|t| t.budget_tokens) {
        let level = if budget < 2048 {
            "low"
        } else if budget <= 8192 {
            "high"
        } else {
            "max"
        };
        return Ok(Some(level.to_string()));
    }
    Ok(Some("high".to_string()))
}

fn extract_output_format_schema(output_config: Option<&AnthropicOutputConfig>) -> Option<Value> {
    let fmt = output_config?.format.as_ref()?.as_object()?;
    match fmt.get("type").and_then(Value::as_str)? {
        "json_object" => Some(json!({"type": "object"})),
        "json_schema" => fmt
            .get("schema")
            .or_else(|| {
                fmt.get("json_schema")
                    .and_then(Value::as_object)
                    .and_then(|js| js.get("schema"))
            })
            .cloned(),
        _ => None,
    }
}

fn decode_anthropic_image_source(src: &AnthropicImageSource) -> Result<ImageAttachment, String> {
    if src.kind != "base64" {
        return Err(format!(
            "unsupported image source type '{}' (expected 'base64')",
            src.kind
        ));
    }
    let data = src
        .data
        .as_deref()
        .ok_or_else(|| "base64 image source missing data".to_string())?;
    let media_type = src
        .media_type
        .as_deref()
        .ok_or_else(|| "base64 image source missing media_type".to_string())?;
    decode_image_base64(media_type, data).map_err(|e| e.to_string())
}

type ToolResultExtracted = (
    String,
    Vec<ToolDefinition>,
    Vec<ImageAttachment>,
    Vec<ChatContentPart>,
);

fn extract_tool_result_content(
    content: Option<Value>,
    tool_map: &HashMap<String, ToolDefinition>,
    loaded_deferred: &mut HashSet<String>,
) -> Result<ToolResultExtracted, String> {
    let Some(val) = content else {
        return Ok((String::new(), Vec::new(), Vec::new(), Vec::new()));
    };
    match val {
        Value::String(s) => Ok((s, Vec::new(), Vec::new(), Vec::new())),
        Value::Array(items) => {
            let mut texts = Vec::new();
            let mut deferred = Vec::new();
            let mut loaded_names = Vec::new();
            let mut images = Vec::new();
            let mut parts = Vec::new();
            for item in items {
                match item {
                    Value::String(s) => {
                        if !s.is_empty() {
                            texts.push(s.clone());
                            parts.push(ChatContentPart::Text { text: s });
                        }
                    }
                    Value::Object(map) => {
                        let ty = map.get("type").and_then(Value::as_str).unwrap_or("");
                        match ty {
                            "text" => {
                                if let Some(t) = map.get("text").and_then(Value::as_str)
                                    && !t.is_empty()
                                {
                                    texts.push(t.to_string());
                                    parts.push(ChatContentPart::Text {
                                        text: t.to_string(),
                                    });
                                }
                            }
                            "image" => {
                                let src_val = map.get("source").ok_or_else(|| {
                                    "tool_result image block missing source".to_string()
                                })?;
                                let src: AnthropicImageSource =
                                    serde_json::from_value(src_val.clone()).map_err(|e| {
                                        format!("invalid tool_result image source: {e}")
                                    })?;
                                let img = decode_anthropic_image_source(&src)?;
                                images.push(img.clone());
                                parts.push(ChatContentPart::Image { image: img });
                            }
                            "tool_reference" => {
                                let name = map
                                    .get("tool_name")
                                    .or_else(|| map.get("name"))
                                    .and_then(Value::as_str);
                                if let Some(name) = name {
                                    loaded_names.push(name.to_string());
                                    if loaded_deferred.insert(name.to_string())
                                        && let Some(def) = tool_map.get(name)
                                    {
                                        deferred.push(def.clone());
                                    }
                                }
                            }
                            _ => {
                                if let Some(t) = map.get("text").and_then(Value::as_str)
                                    && !t.is_empty()
                                {
                                    texts.push(t.to_string());
                                    parts.push(ChatContentPart::Text {
                                        text: t.to_string(),
                                    });
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            if !loaded_names.is_empty() {
                let s = format!("Loaded tools: {}", loaded_names.join(", "));
                texts.push(s.clone());
                parts.push(ChatContentPart::Text { text: s });
            }
            if images.is_empty() {
                parts.clear();
            }
            Ok((texts.join("\n"), deferred, images, parts))
        }
        other => Ok((
            serde_json::to_string(&other).unwrap_or_default(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        )),
    }
}

fn flush_user_run(
    messages: &mut Vec<ChatMessage>,
    text: &mut String,
    msg_images: &mut Vec<ImageAttachment>,
    content_parts: &mut Vec<ChatContentPart>,
) {
    if text.is_empty() && msg_images.is_empty() {
        content_parts.clear();
        return;
    }
    let out_text = std::mem::take(text);
    let out_images = std::mem::take(msg_images);
    let mut out_parts = std::mem::take(content_parts);
    if out_images.is_empty() {
        out_parts.clear();
    }
    messages.push(ChatMessage {
        role: ChatRole::User,
        content: out_text,
        tool_calls: Vec::new(),
        tool_call_id: None,
        name: None,
        reasoning_content: None,
        deferred_tools: Vec::new(),
        images: out_images,
        content_parts: out_parts,
        is_error: false,
    });
}

fn convert_anthropic_request(
    req: AnthropicMessageRequest,
    thinking_enabled: bool,
    keep_tool_prefix_override: Option<bool>,
    cancel: Arc<AtomicBool>,
    request_id: String,
) -> Result<GenerationRequest, String> {
    let tool_choice = parse_anthropic_tool_choice(req.tool_choice.as_ref())?;
    let reasoning_effort = resolve_anthropic_reasoning_effort(&req, thinking_enabled)?;
    let json_schema = extract_output_format_schema(req.output_config.as_ref());

    let mut tool_map: HashMap<String, ToolDefinition> = HashMap::with_capacity(req.tools.len());
    let mut eager_tools: Vec<ToolDefinition> = Vec::with_capacity(req.tools.len());
    let mut active_tool_names: HashSet<String> = HashSet::with_capacity(req.tools.len());
    let mut active_tools: Vec<ToolDefinition> = Vec::with_capacity(req.tools.len());

    for t in req.tools {
        let parameters = t
            .input_schema
            .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
        let def = ToolDefinition {
            name: t.name.clone(),
            description: t.description,
            parameters,
        };
        tool_map.insert(t.name.clone(), def.clone());
        if !t.defer_loading {
            eager_tools.push(def.clone());
            if active_tool_names.insert(t.name) {
                active_tools.push(def);
            }
        }
    }

    let mut messages = Vec::new();
    if let Some(sys) = req.system {
        let sys_text = match sys {
            AnthropicSystemInput::Text(s) => s,
            AnthropicSystemInput::Blocks(blocks) => blocks
                .into_iter()
                .filter(|b| b.kind == "text")
                .map(|b| b.text)
                .collect::<Vec<_>>()
                .join("\n"),
        };
        if !sys_text.is_empty() {
            messages.push(ChatMessage::system(sys_text));
        }
    }

    let mut loaded_deferred: HashSet<String> = HashSet::new();
    let mut all_images: Vec<ImageAttachment> = Vec::new();
    for m in req.messages {
        let role = match m.role.as_str() {
            "user" => ChatRole::User,
            "assistant" => ChatRole::Assistant,
            _ => return Err("unsupported anthropic message role".to_string()),
        };
        match m.content {
            AnthropicInputContent::Text(s) => {
                messages.push(ChatMessage {
                    role,
                    content: s,
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                    name: None,
                    reasoning_content: None,
                    deferred_tools: Vec::new(),
                    images: Vec::new(),
                    content_parts: Vec::new(),
                    is_error: false,
                });
            }
            AnthropicInputContent::Blocks(blocks) if role == ChatRole::User => {
                let mut text = String::new();
                let mut msg_images: Vec<ImageAttachment> = Vec::new();
                let mut content_parts: Vec<ChatContentPart> = Vec::new();
                for block in blocks {
                    match block {
                        AnthropicInputBlock::Text { text: t } => {
                            text.push_str(&t);
                            content_parts.push(ChatContentPart::Text { text: t });
                        }
                        AnthropicInputBlock::Image { source } => {
                            let img = decode_anthropic_image_source(&source)?;
                            all_images.push(img.clone());
                            msg_images.push(img.clone());
                            content_parts.push(ChatContentPart::Image { image: img });
                        }
                        AnthropicInputBlock::ToolResult {
                            tool_use_id,
                            content,
                            is_error,
                        } => {
                            flush_user_run(
                                &mut messages,
                                &mut text,
                                &mut msg_images,
                                &mut content_parts,
                            );
                            let (rendered, deferred, tr_images, tr_parts) =
                                extract_tool_result_content(
                                    content,
                                    &tool_map,
                                    &mut loaded_deferred,
                                )?;
                            for def in &deferred {
                                if active_tool_names.insert(def.name.clone()) {
                                    active_tools.push(def.clone());
                                }
                            }
                            all_images.extend(tr_images.iter().cloned());
                            let mut msg = ChatMessage::tool_result(tool_use_id, rendered);
                            msg.deferred_tools = deferred;
                            msg.images = tr_images;
                            msg.content_parts = tr_parts;
                            msg.is_error = is_error;
                            messages.push(msg);
                        }
                        AnthropicInputBlock::Thinking { .. }
                        | AnthropicInputBlock::ToolUse { .. }
                        | AnthropicInputBlock::Other => {}
                    }
                }
                flush_user_run(
                    &mut messages,
                    &mut text,
                    &mut msg_images,
                    &mut content_parts,
                );
            }
            AnthropicInputContent::Blocks(blocks) => {
                let mut text = String::new();
                let mut reasoning = String::new();
                let mut tool_calls = Vec::new();
                let mut tool_results = Vec::new();
                for block in blocks {
                    match block {
                        AnthropicInputBlock::Text { text: t } => {
                            text.push_str(&t);
                        }
                        AnthropicInputBlock::Image { .. } => {
                            return Err("image content blocks are only supported on user messages"
                                .to_string());
                        }
                        AnthropicInputBlock::Thinking { thinking, .. } => {
                            reasoning.push_str(&thinking)
                        }
                        AnthropicInputBlock::ToolUse { id, name, input } => {
                            tool_calls.push(ToolCall {
                                id,
                                name,
                                arguments: input,
                            });
                        }
                        AnthropicInputBlock::ToolResult {
                            tool_use_id,
                            content,
                            is_error,
                        } => {
                            let (rendered, deferred, tr_images, tr_parts) =
                                extract_tool_result_content(
                                    content,
                                    &tool_map,
                                    &mut loaded_deferred,
                                )?;
                            for def in &deferred {
                                if active_tool_names.insert(def.name.clone()) {
                                    active_tools.push(def.clone());
                                }
                            }
                            all_images.extend(tr_images.iter().cloned());
                            let mut msg = ChatMessage::tool_result(tool_use_id, rendered);
                            msg.deferred_tools = deferred;
                            msg.images = tr_images;
                            msg.content_parts = tr_parts;
                            msg.is_error = is_error;
                            tool_results.push(msg);
                        }
                        AnthropicInputBlock::Other => {}
                    }
                }
                if !text.is_empty()
                    || !tool_calls.is_empty()
                    || !reasoning.is_empty()
                    || tool_results.is_empty()
                {
                    messages.push(ChatMessage {
                        role,
                        content: text,
                        tool_calls,
                        tool_call_id: None,
                        name: None,
                        reasoning_content: if reasoning.is_empty() {
                            None
                        } else {
                            Some(reasoning)
                        },
                        deferred_tools: Vec::new(),
                        images: Vec::new(),
                        content_parts: Vec::new(),
                        is_error: false,
                    });
                }
                messages.extend(tool_results);
            }
        }
    }

    if matches!(tool_choice, ToolChoice::Any) && active_tools.is_empty() {
        return Err("tool_choice 'any' requires at least one tool".to_string());
    }

    if let ToolChoice::Tool(ref chosen) = tool_choice
        && !active_tool_names.contains(chosen)
    {
        if let Some(def) = tool_map.get(chosen) {
            active_tool_names.insert(chosen.clone());
            active_tools.push(def.clone());
        } else {
            return Err(format!("tool_choice references unknown tool '{chosen}'"));
        }
    }

    let keep_tool_prefix = match keep_tool_prefix_override {
        Some(v) => v,
        None => matches!(tool_choice, ToolChoice::None) && !eager_tools.is_empty(),
    };

    let (prompt_tools, tools) = match tool_choice {
        ToolChoice::None => {
            let pt = if keep_tool_prefix {
                eager_tools
            } else {
                Vec::new()
            };
            (pt, Vec::new())
        }
        _ => (eager_tools, active_tools),
    };

    Ok(GenerationRequest {
        model: req.model,
        messages,
        images: all_images,
        tools,
        prompt_tools,
        tool_choice,
        keep_tool_prefix,
        max_tokens: Some(req.max_tokens),
        temperature: req.temperature,
        top_p: req.top_p,
        min_p: None,
        top_k: req.top_k,
        seed: None,
        presence_penalty: None,
        frequency_penalty: None,
        repetition_penalty: None,
        stop_sequences: req.stop_sequences,
        enable_thinking: thinking_enabled,
        reasoning_effort,
        json_schema,
        stream: req.stream.unwrap_or(false),
        cancel,
        request_id,
    })
}

fn map_service_error(monitor: &ApiMonitor, req_id: &str, err: ServerError) -> Response {
    match err {
        ServerError::BadRequest(msg) => {
            log_request_error(
                Some(monitor),
                req_id,
                "POST",
                "/v1/messages",
                400,
                "invalid_request_error",
            );
            anthropic_error_response(StatusCode::BAD_REQUEST, "invalid_request_error", &msg)
        }
        ServerError::NotFound(msg) => {
            log_request_error(
                Some(monitor),
                req_id,
                "POST",
                "/v1/messages",
                404,
                "not_found_error",
            );
            anthropic_error_response(StatusCode::NOT_FOUND, "not_found_error", &msg)
        }
        ServerError::ServiceUnavailable(msg) => {
            log_request_error(
                Some(monitor),
                req_id,
                "POST",
                "/v1/messages",
                503,
                "overloaded_error",
            );
            anthropic_error_response(StatusCode::SERVICE_UNAVAILABLE, "overloaded_error", &msg)
        }
        ServerError::Internal(msg) => {
            log_request_error(
                Some(monitor),
                req_id,
                "POST",
                "/v1/messages",
                500,
                "api_error",
            );
            anthropic_error_response(StatusCode::INTERNAL_SERVER_ERROR, "api_error", &msg)
        }
    }
}

fn anthropic_error_response(status: StatusCode, kind: &'static str, message: &str) -> Response {
    (
        status,
        Json(AnthropicErrorEnvelope {
            kind: "error",
            error: AnthropicErrorBody {
                kind,
                message: message.to_string(),
            },
        }),
    )
        .into_response()
}
