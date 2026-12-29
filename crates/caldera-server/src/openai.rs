use crate::monitor::{ApiMonitor, summarize_offered_tools};
use crate::router::AppState;
use crate::service::{
    AbortReason, GenerationEvent, GenerationMetrics, GenerationRequest, GenerationStop,
    InferenceService, TokenUsage, ToolChoice,
};
use crate::{
    OpenAiFinishReason, ServerError, log_client_disconnect, log_request_completion,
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
    parse_data_uri_image,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::{Notify, mpsc};
use tokio_stream::wrappers::ReceiverStream;

static NEXT_COMPLETION_ID: AtomicU64 = AtomicU64::new(1);

fn next_completion_id() -> String {
    let n = NEXT_COMPLETION_ID.fetch_add(1, Ordering::Relaxed);
    format!("chatcmpl-{n}")
}

fn unix_timestamp_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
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
pub struct OpenAiChatRequest {
    pub model: String,
    pub messages: Vec<OpenAiInputMessage>,
    #[serde(default)]
    pub tools: Vec<OpenAiToolSpec>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub max_completion_tokens: Option<u32>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<u32>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub stop: Option<OpenAiStopInput>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub stream_options: Option<OpenAiStreamOptions>,
    #[serde(default)]
    pub response_format: Option<Value>,
    #[serde(default, deserialize_with = "crate::deserialize_optional_effort")]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    #[serde(default)]
    pub chat_template_kwargs: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAiStreamOptions {
    #[serde(default)]
    pub include_usage: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum OpenAiStopInput {
    Single(String),
    Multiple(Vec<String>),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum OpenAiMessageContent {
    Text(String),
    Parts(Vec<OpenAiContentPart>),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum OpenAiImageUrl {
    Url(String),
    Object {
        url: String,
        #[serde(default)]
        detail: Option<String>,
    },
}

impl OpenAiImageUrl {
    fn url_str(&self) -> &str {
        match self {
            OpenAiImageUrl::Url(u) => u.as_str(),
            OpenAiImageUrl::Object { url, .. } => url.as_str(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAiContentPart {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub image_url: Option<OpenAiImageUrl>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAiInputMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<OpenAiMessageContent>,
    #[serde(default)]
    pub reasoning_content: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub tool_calls: Vec<OpenAiToolCallWire>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAiToolSpec {
    #[serde(rename = "type")]
    pub kind: String,
    pub function: OpenAiFunctionSpec,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAiFunctionSpec {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub parameters: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAiToolCallWire {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: OpenAiFunctionCallWire,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAiFunctionCallWire {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAiPromptTokensDetails {
    pub cached_tokens: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAiUsage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_details: Option<OpenAiPromptTokensDetails>,
}

impl OpenAiUsage {
    fn from_usage_and_metrics(u: TokenUsage, m: GenerationMetrics) -> Self {
        Self {
            prompt_tokens: u.prompt_tokens,
            completion_tokens: u.completion_tokens,
            total_tokens: u.prompt_tokens.saturating_add(u.completion_tokens),
            prompt_tokens_details: Some(OpenAiPromptTokensDetails {
                cached_tokens: m.cached_tokens,
            }),
        }
    }
}

impl From<TokenUsage> for OpenAiUsage {
    fn from(u: TokenUsage) -> Self {
        Self {
            prompt_tokens: u.prompt_tokens,
            completion_tokens: u.completion_tokens,
            total_tokens: u.prompt_tokens.saturating_add(u.completion_tokens),
            prompt_tokens_details: None,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct OpenAiResponseMessage {
    pub role: &'static str,
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub tool_calls: Vec<OpenAiToolCallWire>,
}

#[derive(Debug, Clone, Serialize)]
pub struct OpenAiChoice {
    pub index: usize,
    pub message: OpenAiResponseMessage,
    pub finish_reason: OpenAiFinishReason,
}

#[derive(Debug, Clone, Serialize)]
pub struct OpenAiChatResponse {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<OpenAiChoice>,
    pub usage: OpenAiUsage,
}

#[derive(Debug, Clone, Serialize)]
pub struct OpenAiDeltaToolCallFunction {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arguments: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct OpenAiDeltaToolCall {
    pub index: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    pub kind: Option<&'static str>,
    pub function: OpenAiDeltaToolCallFunction,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct OpenAiDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<OpenAiDeltaToolCall>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct OpenAiChunkChoice {
    pub index: usize,
    pub delta: OpenAiDelta,
    pub finish_reason: Option<OpenAiFinishReason>,
}

#[derive(Debug, Clone, Serialize)]
pub struct OpenAiChatChunk {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<OpenAiChunkChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<OpenAiUsage>,
}

#[derive(Debug, Clone, Serialize)]
pub struct OpenAiErrorBody {
    pub message: String,
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub param: Option<String>,
    pub code: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct OpenAiErrorEnvelope {
    pub error: OpenAiErrorBody,
}

#[derive(Debug, Clone, Serialize)]
pub struct OpenAiModelObject {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub owned_by: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct OpenAiModelList {
    pub object: &'static str,
    pub data: Vec<OpenAiModelObject>,
}

pub async fn list_models<S: InferenceService>(
    State(state): State<AppState<S>>,
    headers: HeaderMap,
) -> Response {
    let req_id = resolve_request_id(&headers);
    if !state.service.is_loaded() {
        return with_request_id(
            openai_error_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "service_unavailable",
                "model is still loading",
            ),
            &req_id,
        );
    }
    let data = state
        .service
        .list_models()
        .into_iter()
        .map(|m| OpenAiModelObject {
            id: m.id,
            object: "model",
            created: m.created,
            owned_by: m.owned_by,
        })
        .collect();
    with_request_id(
        (
            StatusCode::OK,
            Json(OpenAiModelList {
                object: "list",
                data,
            }),
        )
            .into_response(),
        &req_id,
    )
}

pub async fn chat_completions<S: InferenceService>(
    State(state): State<AppState<S>>,
    headers: HeaderMap,
    payload: Result<Json<OpenAiChatRequest>, JsonRejection>,
) -> Response {
    let req_id = resolve_request_id(&headers);
    let Json(req) = match payload {
        Ok(j) => j,
        Err(rej) => {
            log_request_error(
                Some(&state.monitor),
                &req_id,
                "POST",
                "/v1/chat/completions",
                400,
                "invalid_request_error",
            );
            return with_request_id(
                openai_error_response(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    &rej.body_text(),
                ),
                &req_id,
            );
        }
    };

    if req.model.trim().is_empty() || req.messages.is_empty() {
        log_request_error(
            Some(&state.monitor),
            &req_id,
            "POST",
            "/v1/chat/completions",
            400,
            "invalid_request_error",
        );
        return with_request_id(
            openai_error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "model and messages must be non-empty",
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
    let include_usage = req
        .stream_options
        .as_ref()
        .and_then(|o| o.include_usage)
        .unwrap_or(false);
    let model = state
        .service
        .resolve_model_name(&req.model)
        .unwrap_or_else(|| req.model.clone());

    let cancel = Arc::new(AtomicBool::new(false));
    let gen_req = match convert_openai_request(
        req,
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
                "/v1/chat/completions",
                400,
                "invalid_request_error",
            );
            return with_request_id(
                openai_error_response(StatusCode::BAD_REQUEST, "invalid_request_error", &msg),
                &req_id,
            );
        }
    };

    let offered_tools = summarize_offered_tools(&gen_req.tools);
    state.monitor.start_request(
        req_id.clone(),
        "POST",
        "/v1/chat/completions",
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
                    Json(OpenAiErrorEnvelope {
                        error: OpenAiErrorBody {
                            message: "generation cancelled".to_string(),
                            kind: "cancelled",
                            param: None,
                            code: Some("cancelled".to_string()),
                        },
                    }),
                )
                    .into_response();
                return with_request_id(resp, &req_id);
            }
            return with_request_id(map_service_error(&state.monitor, &req_id, err), &req_id);
        }
    };

    let completion_id = next_completion_id();
    let created = unix_timestamp_secs();

    if stream {
        let (tx, sse_rx) = mpsc::channel::<Result<Event, Infallible>>(64);
        let monitor = Arc::clone(&state.monitor);
        let shutdown = Arc::clone(&state.shutdown);
        let shutdown_flag = Arc::clone(&state.shutdown_flag);
        let req_id_bg = req_id.clone();
        tokio::spawn(async move {
            drive_openai_sse(
                rx,
                tx,
                completion_id,
                created,
                model,
                include_usage,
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
        let resp = collect_openai_response(
            rx,
            completion_id,
            created,
            model,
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

fn openai_finish_label(r: OpenAiFinishReason) -> &'static str {
    match r {
        OpenAiFinishReason::Stop => "stop",
        OpenAiFinishReason::Length => "length",
        OpenAiFinishReason::ToolCalls => "tool_calls",
        OpenAiFinishReason::ContentFilter => "content_filter",
    }
}

#[allow(clippy::too_many_arguments)]
async fn collect_openai_response(
    mut rx: mpsc::Receiver<GenerationEvent>,
    id: String,
    created: u64,
    model: String,
    cancel: Arc<AtomicBool>,
    monitor: Arc<ApiMonitor>,
    shutdown: Arc<Notify>,
    shutdown_flag: Arc<AtomicBool>,
    req_id: String,
    mut pending_guard: PendingRequestGuard,
) -> Response {
    let mut text = String::new();
    let mut reasoning = String::new();
    let mut tool_calls: Vec<OpenAiToolCallWire> = Vec::new();
    let mut final_stop = OpenAiFinishReason::Stop;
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
        return openai_error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "service_unavailable",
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
                return openai_error_response(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "service_unavailable",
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
                reasoning.push_str(&t);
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
            GenerationEvent::TextDelta(t) => {
                monitor.record_text_delta(&req_id, "output", &t);
                text.push_str(&t);
            }
            GenerationEvent::ToolCallComplete(tc) => {
                if open_streamed_tool.as_deref() == Some(tc.id.as_str()) {
                    open_streamed_tool = None;
                }
                monitor.record_tool_call(&req_id, &tc);
                let args =
                    serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".to_string());
                tool_calls.push(OpenAiToolCallWire {
                    id: tc.id,
                    kind: "function".to_string(),
                    function: OpenAiFunctionCallWire {
                        name: tc.name,
                        arguments: args,
                    },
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
                final_stop = map_openai_finish(summary.stop, !tool_calls.is_empty());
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
                        || (text.is_empty() && reasoning.is_empty() && tool_calls.is_empty())));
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
                        "/v1/chat/completions",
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
                    return openai_error_response(status_code, err_kind, msg);
                }
                final_stop = OpenAiFinishReason::Length;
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
            "/v1/chat/completions",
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
        return openai_error_response(status_code, err_kind, msg);
    }

    let finish_lbl = openai_finish_label(final_stop);
    log_request_completion(
        Some(&monitor),
        &req_id,
        "POST",
        "/v1/chat/completions",
        200,
        usage,
        metrics,
        finish_lbl,
    );

    let content = if text.is_empty() && !tool_calls.is_empty() {
        None
    } else {
        Some(text)
    };
    let reasoning_content = if reasoning.is_empty() {
        None
    } else {
        Some(reasoning)
    };

    let body = OpenAiChatResponse {
        id,
        object: "chat.completion",
        created,
        model,
        choices: vec![OpenAiChoice {
            index: 0,
            message: OpenAiResponseMessage {
                role: "assistant",
                content,
                reasoning_content,
                tool_calls,
            },
            finish_reason: final_stop,
        }],
        usage: if saw_done || saw_metrics || saw_prompt_usage {
            OpenAiUsage::from_usage_and_metrics(usage, metrics)
        } else {
            OpenAiUsage::from(usage)
        },
    };
    let raw_json = serde_json::to_string(&body).ok();
    monitor.finish_request(
        &req_id,
        "done",
        200,
        usage,
        metrics,
        Some(finish_lbl),
        None,
        raw_json.as_deref(),
    );

    (StatusCode::OK, Json(body)).into_response()
}

#[allow(clippy::too_many_arguments)]
async fn drive_openai_sse(
    mut rx: mpsc::Receiver<GenerationEvent>,
    tx: mpsc::Sender<Result<Event, Infallible>>,
    id: String,
    created: u64,
    model: String,
    include_usage: bool,
    cancel: Arc<AtomicBool>,
    monitor: Arc<ApiMonitor>,
    shutdown: Arc<Notify>,
    shutdown_flag: Arc<AtomicBool>,
    req_id: String,
) {
    let mut sent_any_chunk = false;
    let mut emitted_any_tool = false;
    let mut next_tool_idx = 0usize;
    let mut streamed_tool_indices: HashMap<String, usize> = HashMap::new();
    let mut open_streamed_tool: Option<String> = None;
    let mut streamed_chunks = 0u32;
    let mut finished = false;
    let mut last_usage = TokenUsage::default();
    let mut last_metrics = GenerationMetrics::default();
    let mut prompt_cached_tokens = 0u32;

    if shutdown_flag.load(Ordering::Acquire) {
        cancel.store(true, Ordering::Release);
        let err_env = OpenAiErrorEnvelope {
            error: OpenAiErrorBody {
                message: "server shutting down".to_string(),
                kind: "service_unavailable",
                param: None,
                code: None,
            },
        };
        let _ = send_json_event(&tx, &err_env).await;
        let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
        monitor.finish_request(
            &req_id,
            "cancelled",
            503,
            last_usage,
            GenerationMetrics::default(),
            None,
            Some("server shutting down"),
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
                    "/v1/chat/completions",
                    streamed_chunks,
                );
                monitor.finish_request(
                    &req_id,
                    "cancelled",
                    499,
                    last_usage,
                    GenerationMetrics::default(),
                    None,
                    Some("client_disconnected"),
                    None,
                );
                return;
            }
            _ = shutdown.notified() => {
                cancel.store(true, Ordering::Release);
                let err_env = OpenAiErrorEnvelope {
                    error: OpenAiErrorBody {
                        message: "server shutting down".to_string(),
                        kind: "service_unavailable",
                        param: None,
                        code: None,
                    },
                };
                let _ = send_json_event(&tx, &err_env).await;
                let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
                monitor.finish_request(
                    &req_id,
                    "cancelled",
                    503,
                    last_usage,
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
                prompt_tokens,
                cached_tokens,
            } => {
                last_usage.prompt_tokens = prompt_tokens;
                prompt_cached_tokens = cached_tokens.min(prompt_tokens);
                last_metrics.cached_tokens = prompt_cached_tokens;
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
                if t.is_empty() {
                    continue;
                }
                monitor.record_text_delta(&req_id, "reasoning", &t);
                streamed_chunks = streamed_chunks.saturating_add(1);
                if !sent_any_chunk {
                    let role_chunk = OpenAiChatChunk {
                        id: id.clone(),
                        object: "chat.completion.chunk",
                        created,
                        model: model.clone(),
                        choices: vec![OpenAiChunkChoice {
                            index: 0,
                            delta: OpenAiDelta {
                                role: Some("assistant"),
                                content: None,
                                reasoning_content: None,
                                tool_calls: None,
                            },
                            finish_reason: None,
                        }],
                        usage: None,
                    };
                    if send_json_event(&tx, &role_chunk).await.is_err() {
                        cancel.store(true, Ordering::Release);
                        log_client_disconnect(
                            Some(&monitor),
                            &req_id,
                            "POST",
                            "/v1/chat/completions",
                            streamed_chunks,
                        );
                        monitor.finish_request(
                            &req_id,
                            "cancelled",
                            499,
                            last_usage,
                            GenerationMetrics::default(),
                            None,
                            Some("client_disconnected"),
                            None,
                        );
                        return;
                    }
                    sent_any_chunk = true;
                }
                let think_chunk = OpenAiChatChunk {
                    id: id.clone(),
                    object: "chat.completion.chunk",
                    created,
                    model: model.clone(),
                    choices: vec![OpenAiChunkChoice {
                        index: 0,
                        delta: OpenAiDelta {
                            role: None,
                            content: None,
                            reasoning_content: Some(t),
                            tool_calls: None,
                        },
                        finish_reason: None,
                    }],
                    usage: None,
                };
                if send_json_event(&tx, &think_chunk).await.is_err() {
                    cancel.store(true, Ordering::Release);
                    log_client_disconnect(
                        Some(&monitor),
                        &req_id,
                        "POST",
                        "/v1/chat/completions",
                        streamed_chunks,
                    );
                    monitor.finish_request(
                        &req_id,
                        "cancelled",
                        499,
                        last_usage,
                        GenerationMetrics::default(),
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
                if !sent_any_chunk {
                    let role_chunk = OpenAiChatChunk {
                        id: id.clone(),
                        object: "chat.completion.chunk",
                        created,
                        model: model.clone(),
                        choices: vec![OpenAiChunkChoice {
                            index: 0,
                            delta: OpenAiDelta {
                                role: Some("assistant"),
                                content: Some(String::new()),
                                reasoning_content: None,
                                tool_calls: None,
                            },
                            finish_reason: None,
                        }],
                        usage: None,
                    };
                    if send_json_event(&tx, &role_chunk).await.is_err() {
                        cancel.store(true, Ordering::Release);
                        log_client_disconnect(
                            Some(&monitor),
                            &req_id,
                            "POST",
                            "/v1/chat/completions",
                            streamed_chunks,
                        );
                        monitor.finish_request(
                            &req_id,
                            "cancelled",
                            499,
                            last_usage,
                            GenerationMetrics::default(),
                            None,
                            Some("client_disconnected"),
                            None,
                        );
                        return;
                    }
                    sent_any_chunk = true;
                }
                let text_chunk = OpenAiChatChunk {
                    id: id.clone(),
                    object: "chat.completion.chunk",
                    created,
                    model: model.clone(),
                    choices: vec![OpenAiChunkChoice {
                        index: 0,
                        delta: OpenAiDelta {
                            role: None,
                            content: Some(t),
                            reasoning_content: None,
                            tool_calls: None,
                        },
                        finish_reason: None,
                    }],
                    usage: None,
                };
                if send_json_event(&tx, &text_chunk).await.is_err() {
                    cancel.store(true, Ordering::Release);
                    log_client_disconnect(
                        Some(&monitor),
                        &req_id,
                        "POST",
                        "/v1/chat/completions",
                        streamed_chunks,
                    );
                    monitor.finish_request(
                        &req_id,
                        "cancelled",
                        499,
                        last_usage,
                        GenerationMetrics::default(),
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
                if !sent_any_chunk {
                    let role_chunk = OpenAiChatChunk {
                        id: id.clone(),
                        object: "chat.completion.chunk",
                        created,
                        model: model.clone(),
                        choices: vec![OpenAiChunkChoice {
                            index: 0,
                            delta: OpenAiDelta {
                                role: Some("assistant"),
                                content: None,
                                reasoning_content: None,
                                tool_calls: None,
                            },
                            finish_reason: None,
                        }],
                        usage: None,
                    };
                    if send_json_event(&tx, &role_chunk).await.is_err() {
                        cancel.store(true, Ordering::Release);
                        log_client_disconnect(
                            Some(&monitor),
                            &req_id,
                            "POST",
                            "/v1/chat/completions",
                            streamed_chunks,
                        );
                        monitor.finish_request(
                            &req_id,
                            "cancelled",
                            499,
                            last_usage,
                            GenerationMetrics::default(),
                            None,
                            Some("client_disconnected"),
                            None,
                        );
                        return;
                    }
                    sent_any_chunk = true;
                }
                let idx = next_tool_idx;
                next_tool_idx += 1;
                streamed_tool_indices.insert(tc_id.clone(), idx);
                open_streamed_tool = Some(tc_id.clone());
                emitted_any_tool = true;
                let head_chunk = OpenAiChatChunk {
                    id: id.clone(),
                    object: "chat.completion.chunk",
                    created,
                    model: model.clone(),
                    choices: vec![OpenAiChunkChoice {
                        index: 0,
                        delta: OpenAiDelta {
                            role: None,
                            content: None,
                            reasoning_content: None,
                            tool_calls: Some(vec![OpenAiDeltaToolCall {
                                index: idx,
                                id: Some(tc_id),
                                kind: Some("function"),
                                function: OpenAiDeltaToolCallFunction {
                                    name: Some(name),
                                    arguments: Some(String::new()),
                                },
                            }]),
                        },
                        finish_reason: None,
                    }],
                    usage: None,
                };
                if send_json_event(&tx, &head_chunk).await.is_err() {
                    cancel.store(true, Ordering::Release);
                    log_client_disconnect(
                        Some(&monitor),
                        &req_id,
                        "POST",
                        "/v1/chat/completions",
                        streamed_chunks,
                    );
                    monitor.finish_request(
                        &req_id,
                        "cancelled",
                        499,
                        last_usage,
                        GenerationMetrics::default(),
                        None,
                        Some("client_disconnected"),
                        None,
                    );
                    return;
                }
            }
            GenerationEvent::ToolCallArgsDelta {
                id: tc_id, delta, ..
            } => {
                if delta.is_empty() {
                    continue;
                }
                monitor.record_tool_delta(&req_id, &delta);
                let Some(&idx) = streamed_tool_indices.get(&tc_id) else {
                    continue;
                };
                streamed_chunks = streamed_chunks.saturating_add(1);
                let args_chunk = OpenAiChatChunk {
                    id: id.clone(),
                    object: "chat.completion.chunk",
                    created,
                    model: model.clone(),
                    choices: vec![OpenAiChunkChoice {
                        index: 0,
                        delta: OpenAiDelta {
                            role: None,
                            content: None,
                            reasoning_content: None,
                            tool_calls: Some(vec![OpenAiDeltaToolCall {
                                index: idx,
                                id: None,
                                kind: None,
                                function: OpenAiDeltaToolCallFunction {
                                    name: None,
                                    arguments: Some(delta),
                                },
                            }]),
                        },
                        finish_reason: None,
                    }],
                    usage: None,
                };
                if send_json_event(&tx, &args_chunk).await.is_err() {
                    cancel.store(true, Ordering::Release);
                    log_client_disconnect(
                        Some(&monitor),
                        &req_id,
                        "POST",
                        "/v1/chat/completions",
                        streamed_chunks,
                    );
                    monitor.finish_request(
                        &req_id,
                        "cancelled",
                        499,
                        last_usage,
                        GenerationMetrics::default(),
                        None,
                        Some("client_disconnected"),
                        None,
                    );
                    return;
                }
            }
            GenerationEvent::ToolCallComplete(tc) => {
                monitor.record_tool_call(&req_id, &tc);
                if open_streamed_tool.as_deref() == Some(tc.id.as_str()) {
                    open_streamed_tool = None;
                }
                if streamed_tool_indices.contains_key(&tc.id) {
                    emitted_any_tool = true;
                    continue;
                }
                streamed_chunks = streamed_chunks.saturating_add(1);
                if !sent_any_chunk {
                    let role_chunk = OpenAiChatChunk {
                        id: id.clone(),
                        object: "chat.completion.chunk",
                        created,
                        model: model.clone(),
                        choices: vec![OpenAiChunkChoice {
                            index: 0,
                            delta: OpenAiDelta {
                                role: Some("assistant"),
                                content: None,
                                reasoning_content: None,
                                tool_calls: None,
                            },
                            finish_reason: None,
                        }],
                        usage: None,
                    };
                    if send_json_event(&tx, &role_chunk).await.is_err() {
                        cancel.store(true, Ordering::Release);
                        log_client_disconnect(
                            Some(&monitor),
                            &req_id,
                            "POST",
                            "/v1/chat/completions",
                            streamed_chunks,
                        );
                        monitor.finish_request(
                            &req_id,
                            "cancelled",
                            499,
                            last_usage,
                            GenerationMetrics::default(),
                            None,
                            Some("client_disconnected"),
                            None,
                        );
                        return;
                    }
                    sent_any_chunk = true;
                }

                let idx = next_tool_idx;
                next_tool_idx += 1;
                emitted_any_tool = true;
                let args_str =
                    serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".to_string());

                let head_chunk = OpenAiChatChunk {
                    id: id.clone(),
                    object: "chat.completion.chunk",
                    created,
                    model: model.clone(),
                    choices: vec![OpenAiChunkChoice {
                        index: 0,
                        delta: OpenAiDelta {
                            role: None,
                            content: None,
                            reasoning_content: None,
                            tool_calls: Some(vec![OpenAiDeltaToolCall {
                                index: idx,
                                id: Some(tc.id),
                                kind: Some("function"),
                                function: OpenAiDeltaToolCallFunction {
                                    name: Some(tc.name),
                                    arguments: Some(String::new()),
                                },
                            }]),
                        },
                        finish_reason: None,
                    }],
                    usage: None,
                };
                if send_json_event(&tx, &head_chunk).await.is_err() {
                    cancel.store(true, Ordering::Release);
                    log_client_disconnect(
                        Some(&monitor),
                        &req_id,
                        "POST",
                        "/v1/chat/completions",
                        streamed_chunks,
                    );
                    monitor.finish_request(
                        &req_id,
                        "cancelled",
                        499,
                        last_usage,
                        GenerationMetrics::default(),
                        None,
                        Some("client_disconnected"),
                        None,
                    );
                    return;
                }

                let args_chunk = OpenAiChatChunk {
                    id: id.clone(),
                    object: "chat.completion.chunk",
                    created,
                    model: model.clone(),
                    choices: vec![OpenAiChunkChoice {
                        index: 0,
                        delta: OpenAiDelta {
                            role: None,
                            content: None,
                            reasoning_content: None,
                            tool_calls: Some(vec![OpenAiDeltaToolCall {
                                index: idx,
                                id: None,
                                kind: None,
                                function: OpenAiDeltaToolCallFunction {
                                    name: None,
                                    arguments: Some(args_str),
                                },
                            }]),
                        },
                        finish_reason: None,
                    }],
                    usage: None,
                };
                if send_json_event(&tx, &args_chunk).await.is_err() {
                    cancel.store(true, Ordering::Release);
                    log_client_disconnect(
                        Some(&monitor),
                        &req_id,
                        "POST",
                        "/v1/chat/completions",
                        streamed_chunks,
                    );
                    monitor.finish_request(
                        &req_id,
                        "cancelled",
                        499,
                        last_usage,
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
                if last_metrics.cached_tokens > 0 {
                    prompt_cached_tokens = last_metrics.cached_tokens;
                } else if prompt_cached_tokens > 0 {
                    last_metrics.cached_tokens = prompt_cached_tokens;
                }
            }
            GenerationEvent::Done(summary) => {
                last_usage = summary.usage;
                let mut final_metrics = summary.metrics;
                if final_metrics.cached_tokens == 0 && prompt_cached_tokens > 0 {
                    final_metrics.cached_tokens =
                        prompt_cached_tokens.min(summary.usage.prompt_tokens);
                }
                if !sent_any_chunk {
                    let role_chunk = OpenAiChatChunk {
                        id: id.clone(),
                        object: "chat.completion.chunk",
                        created,
                        model: model.clone(),
                        choices: vec![OpenAiChunkChoice {
                            index: 0,
                            delta: OpenAiDelta {
                                role: Some("assistant"),
                                content: Some(String::new()),
                                reasoning_content: None,
                                tool_calls: None,
                            },
                            finish_reason: None,
                        }],
                        usage: None,
                    };
                    if send_json_event(&tx, &role_chunk).await.is_err() {
                        cancel.store(true, Ordering::Release);
                        log_client_disconnect(
                            Some(&monitor),
                            &req_id,
                            "POST",
                            "/v1/chat/completions",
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
                }
                let finish_reason = map_openai_finish(summary.stop, emitted_any_tool);
                let final_chunk = OpenAiChatChunk {
                    id: id.clone(),
                    object: "chat.completion.chunk",
                    created,
                    model: model.clone(),
                    choices: vec![OpenAiChunkChoice {
                        index: 0,
                        delta: OpenAiDelta::default(),
                        finish_reason: Some(finish_reason),
                    }],
                    usage: None,
                };
                if send_json_event(&tx, &final_chunk).await.is_err() {
                    cancel.store(true, Ordering::Release);
                    log_client_disconnect(
                        Some(&monitor),
                        &req_id,
                        "POST",
                        "/v1/chat/completions",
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
                if include_usage {
                    let usage_chunk = OpenAiChatChunk {
                        id: id.clone(),
                        object: "chat.completion.chunk",
                        created,
                        model: model.clone(),
                        choices: Vec::new(),
                        usage: Some(OpenAiUsage::from_usage_and_metrics(
                            summary.usage,
                            final_metrics,
                        )),
                    };
                    if send_json_event(&tx, &usage_chunk).await.is_err() {
                        cancel.store(true, Ordering::Release);
                        log_client_disconnect(
                            Some(&monitor),
                            &req_id,
                            "POST",
                            "/v1/chat/completions",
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
                }
                let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
                let finish_lbl = openai_finish_label(finish_reason);
                log_request_completion(
                    Some(&monitor),
                    &req_id,
                    "POST",
                    "/v1/chat/completions",
                    200,
                    summary.usage,
                    final_metrics,
                    finish_lbl,
                );
                monitor.finish_request(
                    &req_id,
                    "done",
                    200,
                    summary.usage,
                    final_metrics,
                    Some(finish_lbl),
                    None,
                    None,
                );
                finished = true;
                break;
            }
            GenerationEvent::Abort { reason, usage } => {
                last_usage = usage;
                if last_metrics.cached_tokens == 0 && prompt_cached_tokens > 0 {
                    last_metrics.cached_tokens = prompt_cached_tokens.min(usage.prompt_tokens);
                }
                let has_open_tool = open_streamed_tool.is_some();
                let is_error_abort = matches!(
                    reason,
                    AbortReason::InternalError | AbortReason::LoopTerminated
                ) || (reason != AbortReason::MaxTokens
                    && (!sent_any_chunk || has_open_tool));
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
                        "/v1/chat/completions",
                        http_code,
                        err_kind,
                    );
                    if !was_cancelled {
                        let err_env = OpenAiErrorEnvelope {
                            error: OpenAiErrorBody {
                                message: msg.to_string(),
                                kind: "api_error",
                                param: None,
                                code: None,
                            },
                        };
                        let _ = send_json_event(&tx, &err_env).await;
                    }
                    let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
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
                    finished = true;
                    break;
                }
                if !sent_any_chunk {
                    let role_chunk = OpenAiChatChunk {
                        id: id.clone(),
                        object: "chat.completion.chunk",
                        created,
                        model: model.clone(),
                        choices: vec![OpenAiChunkChoice {
                            index: 0,
                            delta: OpenAiDelta {
                                role: Some("assistant"),
                                content: Some(String::new()),
                                reasoning_content: None,
                                tool_calls: None,
                            },
                            finish_reason: None,
                        }],
                        usage: None,
                    };
                    if send_json_event(&tx, &role_chunk).await.is_err() {
                        cancel.store(true, Ordering::Release);
                        log_client_disconnect(
                            Some(&monitor),
                            &req_id,
                            "POST",
                            "/v1/chat/completions",
                            usage.completion_tokens,
                        );
                        monitor.finish_request(
                            &req_id,
                            "cancelled",
                            499,
                            usage,
                            last_metrics,
                            None,
                            Some("client_disconnected"),
                            None,
                        );
                        return;
                    }
                }
                let final_chunk = OpenAiChatChunk {
                    id: id.clone(),
                    object: "chat.completion.chunk",
                    created,
                    model: model.clone(),
                    choices: vec![OpenAiChunkChoice {
                        index: 0,
                        delta: OpenAiDelta::default(),
                        finish_reason: Some(OpenAiFinishReason::Length),
                    }],
                    usage: None,
                };
                let _ = send_json_event(&tx, &final_chunk).await;
                if include_usage {
                    let usage_chunk = OpenAiChatChunk {
                        id: id.clone(),
                        object: "chat.completion.chunk",
                        created,
                        model: model.clone(),
                        choices: Vec::new(),
                        usage: Some(OpenAiUsage::from_usage_and_metrics(usage, last_metrics)),
                    };
                    let _ = send_json_event(&tx, &usage_chunk).await;
                }
                let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
                log_request_completion(
                    Some(&monitor),
                    &req_id,
                    "POST",
                    "/v1/chat/completions",
                    200,
                    usage,
                    last_metrics,
                    "length",
                );
                monitor.finish_request(
                    &req_id,
                    "done",
                    200,
                    usage,
                    last_metrics,
                    Some("length"),
                    None,
                    None,
                );
                finished = true;
                break;
            }
        }
    }

    if !finished {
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
            "/v1/chat/completions",
            http_code,
            err_kind,
        );
        if !was_cancelled {
            let err_env = OpenAiErrorEnvelope {
                error: OpenAiErrorBody {
                    message: msg.to_string(),
                    kind: "api_error",
                    param: None,
                    code: None,
                },
            };
            let _ = send_json_event(&tx, &err_env).await;
        }
        let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
        monitor.finish_request(
            &req_id,
            status_label,
            http_code,
            last_usage,
            last_metrics,
            None,
            Some(msg),
            None,
        );
    }
}

async fn send_json_event<T: Serialize>(
    tx: &mpsc::Sender<Result<Event, Infallible>>,
    payload: &T,
) -> Result<(), ()> {
    let data = serde_json::to_string(payload).map_err(|_| ())?;
    tx.send(Ok(Event::default().data(data)))
        .await
        .map_err(|_| ())
}

fn map_openai_finish(stop: GenerationStop, emitted_tools: bool) -> OpenAiFinishReason {
    match stop {
        GenerationStop::ToolCalls => OpenAiFinishReason::ToolCalls,
        GenerationStop::Length => OpenAiFinishReason::Length,
        GenerationStop::ContentFilter => OpenAiFinishReason::ContentFilter,
        GenerationStop::Stop | GenerationStop::StopSequence => {
            if emitted_tools {
                OpenAiFinishReason::ToolCalls
            } else {
                OpenAiFinishReason::Stop
            }
        }
    }
}

fn parse_openai_tool_choice(raw: Option<&Value>) -> Result<ToolChoice, String> {
    let Some(val) = raw else {
        return Ok(ToolChoice::Auto);
    };
    match val {
        Value::String(s) => match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(ToolChoice::Auto),
            "required" | "any" => Ok(ToolChoice::Any),
            "none" => Ok(ToolChoice::None),
            other => Err(format!("unsupported tool_choice '{other}'")),
        },
        Value::Object(obj) => {
            if let Some(name) = obj
                .get("function")
                .and_then(Value::as_object)
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
            {
                return Ok(ToolChoice::Tool(name.to_string()));
            }
            if let Some(name) = obj
                .get("name")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
            {
                return Ok(ToolChoice::Tool(name.to_string()));
            }
            Err("tool_choice object missing function name".to_string())
        }
        _ => Err("invalid tool_choice value".to_string()),
    }
}

fn derive_openai_enable_thinking(req: &OpenAiChatRequest, reasoning_effort: Option<&str>) -> bool {
    let explicit = req.enable_thinking.or_else(|| {
        req.chat_template_kwargs
            .as_ref()
            .and_then(|v| v.get("enable_thinking"))
            .and_then(Value::as_bool)
    });
    match explicit {
        Some(v) => v,
        None => reasoning_effort.is_some_and(|e| {
            !matches!(
                e.trim().to_ascii_lowercase().as_str(),
                "" | "none" | "off" | "disabled" | "0" | "false"
            )
        }),
    }
}

fn convert_openai_request(
    req: OpenAiChatRequest,
    keep_tool_prefix_override: Option<bool>,
    cancel: Arc<AtomicBool>,
    request_id: String,
) -> Result<GenerationRequest, String> {
    let tool_choice = parse_openai_tool_choice(req.tool_choice.as_ref())?;
    let reasoning_effort = match req.reasoning_effort.as_deref() {
        Some(raw) => crate::normalize_and_validate_reasoning_effort(raw)?,
        None => None,
    };
    let enable_thinking = derive_openai_enable_thinking(&req, reasoning_effort.as_deref());
    let mut messages = Vec::with_capacity(req.messages.len());
    let mut all_images: Vec<ImageAttachment> = Vec::new();
    for m in req.messages {
        let role = match m.role.as_str() {
            "system" | "developer" => ChatRole::System,
            "user" => ChatRole::User,
            "assistant" => ChatRole::Assistant,
            "tool" => ChatRole::Tool,
            _ => return Err("unsupported message role".to_string()),
        };
        let mut msg_images: Vec<ImageAttachment> = Vec::new();
        let mut content_parts: Vec<ChatContentPart> = Vec::new();
        let content = match m.content {
            None => String::new(),
            Some(OpenAiMessageContent::Text(s)) => s,
            Some(OpenAiMessageContent::Parts(parts)) => {
                let mut joined = String::new();
                for p in parts {
                    match p.kind.as_str() {
                        "text" | "input_text" => {
                            if let Some(t) = p.text {
                                joined.push_str(&t);
                                content_parts.push(ChatContentPart::Text { text: t });
                            }
                        }
                        "image_url" | "input_image" => {
                            if !matches!(role, ChatRole::User | ChatRole::Tool) {
                                return Err(
                                    "image_url content is only supported on user or tool messages"
                                        .to_string(),
                                );
                            }
                            let url = p
                                .image_url
                                .as_ref()
                                .map(OpenAiImageUrl::url_str)
                                .ok_or_else(|| "image_url part missing url".to_string())?;
                            let img = parse_data_uri_image(url).map_err(|e| e.to_string())?;
                            all_images.push(img.clone());
                            msg_images.push(img.clone());
                            content_parts.push(ChatContentPart::Image { image: img });
                        }
                        _ => {}
                    }
                }
                joined
            }
        };
        if msg_images.is_empty() {
            content_parts.clear();
        }
        let mut tool_calls = Vec::with_capacity(m.tool_calls.len());
        for tc in m.tool_calls {
            let arguments = serde_json::from_str::<Value>(&tc.function.arguments)
                .unwrap_or_else(|_| Value::String(tc.function.arguments));
            tool_calls.push(ToolCall {
                id: tc.id,
                name: tc.function.name,
                arguments,
            });
        }
        messages.push(ChatMessage {
            role,
            content,
            tool_calls,
            tool_call_id: m.tool_call_id,
            name: m.name,
            reasoning_content: m.reasoning_content.filter(|s| !s.is_empty()),
            deferred_tools: Vec::new(),
            images: msg_images,
            content_parts,
            is_error: false,
        });
    }

    let declared_tools: Vec<ToolDefinition> = req
        .tools
        .into_iter()
        .filter(|t| t.kind == "function")
        .map(|t| ToolDefinition {
            name: t.function.name,
            description: t.function.description,
            parameters: t
                .function
                .parameters
                .unwrap_or_else(|| serde_json::json!({"type": "object", "properties": {}})),
        })
        .collect();

    if matches!(tool_choice, ToolChoice::Any) && declared_tools.is_empty() {
        return Err("tool_choice 'required'/'any' requires at least one tool".to_string());
    }

    if let ToolChoice::Tool(ref name) = tool_choice
        && !declared_tools.iter().any(|t| &t.name == name)
    {
        return Err(format!("tool_choice references unknown tool '{name}'"));
    }

    let keep_tool_prefix = match keep_tool_prefix_override {
        Some(v) => v,
        None => matches!(tool_choice, ToolChoice::None) && !declared_tools.is_empty(),
    };

    let (prompt_tools, tools) = match tool_choice {
        ToolChoice::None => {
            let pt = if keep_tool_prefix {
                declared_tools
            } else {
                Vec::new()
            };
            (pt, Vec::new())
        }
        _ => (declared_tools.clone(), declared_tools),
    };

    let stop_sequences = match req.stop {
        None => Vec::new(),
        Some(OpenAiStopInput::Single(s)) => vec![s],
        Some(OpenAiStopInput::Multiple(v)) => v,
    };

    let json_schema = extract_response_format_schema(req.response_format.as_ref());

    Ok(GenerationRequest {
        model: req.model,
        messages,
        images: all_images,
        tools,
        prompt_tools,
        tool_choice,
        keep_tool_prefix,
        max_tokens: req.max_completion_tokens.or(req.max_tokens),
        temperature: req.temperature,
        top_p: req.top_p,
        min_p: req.min_p,
        top_k: req.top_k,
        seed: req.seed,
        presence_penalty: req.presence_penalty,
        frequency_penalty: req.frequency_penalty,
        repetition_penalty: req.repetition_penalty,
        stop_sequences,
        enable_thinking,
        reasoning_effort,
        json_schema,
        stream: req.stream.unwrap_or(false),
        cancel,
        request_id,
    })
}

fn extract_response_format_schema(rf: Option<&Value>) -> Option<Value> {
    let obj = rf?.as_object()?;
    match obj.get("type").and_then(Value::as_str)? {
        "json_object" => Some(serde_json::json!({"type": "object"})),
        "json_schema" => obj
            .get("json_schema")
            .and_then(Value::as_object)
            .and_then(|js| js.get("schema"))
            .cloned(),
        _ => None,
    }
}

fn map_service_error(monitor: &ApiMonitor, req_id: &str, err: ServerError) -> Response {
    match err {
        ServerError::BadRequest(msg) => {
            log_request_error(
                Some(monitor),
                req_id,
                "POST",
                "/v1/chat/completions",
                400,
                "invalid_request_error",
            );
            openai_error_response(StatusCode::BAD_REQUEST, "invalid_request_error", &msg)
        }
        ServerError::NotFound(msg) => {
            log_request_error(
                Some(monitor),
                req_id,
                "POST",
                "/v1/chat/completions",
                404,
                "not_found_error",
            );
            openai_error_response(StatusCode::NOT_FOUND, "not_found_error", &msg)
        }
        ServerError::ServiceUnavailable(msg) => {
            log_request_error(
                Some(monitor),
                req_id,
                "POST",
                "/v1/chat/completions",
                503,
                "service_unavailable",
            );
            openai_error_response(StatusCode::SERVICE_UNAVAILABLE, "service_unavailable", &msg)
        }
        ServerError::Internal(msg) => {
            log_request_error(
                Some(monitor),
                req_id,
                "POST",
                "/v1/chat/completions",
                500,
                "api_error",
            );
            openai_error_response(StatusCode::INTERNAL_SERVER_ERROR, "api_error", &msg)
        }
    }
}

fn openai_error_response(status: StatusCode, kind: &'static str, message: &str) -> Response {
    (
        status,
        Json(OpenAiErrorEnvelope {
            error: OpenAiErrorBody {
                message: message.to_string(),
                kind,
                param: None,
                code: None,
            },
        }),
    )
        .into_response()
}
