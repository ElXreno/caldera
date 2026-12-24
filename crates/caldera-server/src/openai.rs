use crate::service::{
    AbortReason, GenerationEvent, GenerationMetrics, GenerationRequest, GenerationStop,
    InferenceService, TokenUsage, ToolChoice,
};
use crate::{
    OpenAiFinishReason, ServerError, log_client_disconnect, log_request_completion,
    log_request_error, parse_keep_tool_prefix,
};
use axum::Json;
use axum::extract::State;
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
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;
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

#[derive(Debug, Clone, Deserialize)]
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
    pub stop: Option<OpenAiStopInput>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub stream_options: Option<OpenAiStreamOptions>,
    #[serde(default)]
    pub response_format: Option<Value>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct OpenAiStreamOptions {
    #[serde(default)]
    pub include_usage: Option<bool>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum OpenAiStopInput {
    Single(String),
    Multiple(Vec<String>),
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum OpenAiMessageContent {
    Text(String),
    Parts(Vec<OpenAiContentPart>),
}

#[derive(Debug, Clone, Deserialize)]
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

#[derive(Debug, Clone, Deserialize)]
pub struct OpenAiContentPart {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub image_url: Option<OpenAiImageUrl>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct OpenAiInputMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<OpenAiMessageContent>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub tool_calls: Vec<OpenAiToolCallWire>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct OpenAiToolSpec {
    #[serde(rename = "type")]
    pub kind: String,
    pub function: OpenAiFunctionSpec,
}

#[derive(Debug, Clone, Deserialize)]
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
pub struct OpenAiUsage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
}

impl From<TokenUsage> for OpenAiUsage {
    fn from(u: TokenUsage) -> Self {
        Self {
            prompt_tokens: u.prompt_tokens,
            completion_tokens: u.completion_tokens,
            total_tokens: u.prompt_tokens.saturating_add(u.completion_tokens),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct OpenAiResponseMessage {
    pub role: &'static str,
    pub content: Option<String>,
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

pub async fn list_models<S: InferenceService>(State(service): State<Arc<S>>) -> Response {
    if !service.is_loaded() {
        return openai_error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "service_unavailable",
            "model is still loading",
        );
    }
    let data = service
        .list_models()
        .into_iter()
        .map(|m| OpenAiModelObject {
            id: m.id,
            object: "model",
            created: m.created,
            owned_by: m.owned_by,
        })
        .collect();
    (
        StatusCode::OK,
        Json(OpenAiModelList {
            object: "list",
            data,
        }),
    )
        .into_response()
}

pub async fn chat_completions<S: InferenceService>(
    State(service): State<Arc<S>>,
    headers: HeaderMap,
    Json(req): Json<OpenAiChatRequest>,
) -> Response {
    if req.model.trim().is_empty() || req.messages.is_empty() {
        log_request_error("POST", "/v1/chat/completions", 400, "invalid_request_error");
        return openai_error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "model and messages must be non-empty",
        );
    }

    let keep_tool_prefix = parse_keep_tool_prefix(&headers);
    let stream = req.stream.unwrap_or(false);
    let include_usage = req
        .stream_options
        .as_ref()
        .and_then(|o| o.include_usage)
        .unwrap_or(false);
    let model = service
        .served_model_name()
        .unwrap_or_else(|| req.model.clone());

    let gen_req = match convert_openai_request(req, keep_tool_prefix) {
        Ok(r) => r,
        Err(msg) => {
            log_request_error("POST", "/v1/chat/completions", 400, "invalid_request_error");
            return openai_error_response(StatusCode::BAD_REQUEST, "invalid_request_error", &msg);
        }
    };

    let rx = match service.generate(gen_req) {
        Ok(rx) => rx,
        Err(err) => return map_service_error(err),
    };

    let completion_id = next_completion_id();
    let created = unix_timestamp_secs();

    if stream {
        let (tx, sse_rx) = mpsc::channel::<Result<Event, Infallible>>(64);
        tokio::spawn(async move {
            drive_openai_sse(rx, tx, completion_id, created, model, include_usage).await;
        });
        Sse::new(ReceiverStream::new(sse_rx))
            .keep_alive(KeepAlive::default())
            .into_response()
    } else {
        collect_openai_response(rx, completion_id, created, model).await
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

async fn collect_openai_response(
    mut rx: mpsc::Receiver<GenerationEvent>,
    id: String,
    created: u64,
    model: String,
) -> Response {
    let mut text = String::new();
    let mut tool_calls: Vec<OpenAiToolCallWire> = Vec::new();
    let mut final_stop = OpenAiFinishReason::Stop;
    let mut usage = TokenUsage::default();
    let mut metrics = GenerationMetrics::default();

    while let Some(ev) = rx.recv().await {
        match ev {
            GenerationEvent::PromptUsage { prompt_tokens } => {
                usage.prompt_tokens = prompt_tokens;
            }
            GenerationEvent::ThinkingDelta(_)
            | GenerationEvent::ToolCallStart { .. }
            | GenerationEvent::ToolCallArgsDelta { .. } => {}
            GenerationEvent::TextDelta(t) => text.push_str(&t),
            GenerationEvent::ToolCallComplete(tc) => {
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
            GenerationEvent::Done(summary) => {
                usage = summary.usage;
                metrics = summary.metrics;
                final_stop = map_openai_finish(summary.stop, !tool_calls.is_empty());
                break;
            }
            GenerationEvent::Abort {
                reason,
                usage: abort_usage,
            } => {
                usage = abort_usage;
                if reason != AbortReason::MaxTokens && text.is_empty() && tool_calls.is_empty() {
                    log_request_error("POST", "/v1/chat/completions", 500, "api_error");
                    return openai_error_response(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "api_error",
                        "generation aborted before output",
                    );
                }
                final_stop = OpenAiFinishReason::Length;
                break;
            }
        }
    }

    log_request_completion(
        "POST",
        "/v1/chat/completions",
        200,
        usage,
        metrics,
        openai_finish_label(final_stop),
    );

    let content = if text.is_empty() && !tool_calls.is_empty() {
        None
    } else {
        Some(text)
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
                tool_calls,
            },
            finish_reason: final_stop,
        }],
        usage: OpenAiUsage::from(usage),
    };

    (StatusCode::OK, Json(body)).into_response()
}

async fn drive_openai_sse(
    mut rx: mpsc::Receiver<GenerationEvent>,
    tx: mpsc::Sender<Result<Event, Infallible>>,
    id: String,
    created: u64,
    model: String,
    include_usage: bool,
) {
    let mut sent_any_chunk = false;
    let mut emitted_any_tool = false;
    let mut next_tool_idx = 0usize;
    let mut streamed_tool_indices: HashMap<String, usize> = HashMap::new();
    let mut streamed_chunks = 0u32;
    let mut finished = false;

    while let Some(ev) = rx.recv().await {
        match ev {
            GenerationEvent::PromptUsage { .. } | GenerationEvent::ThinkingDelta(_) => {}
            GenerationEvent::TextDelta(t) => {
                if t.is_empty() {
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
                                content: Some(String::new()),
                                tool_calls: None,
                            },
                            finish_reason: None,
                        }],
                        usage: None,
                    };
                    if send_json_event(&tx, &role_chunk).await.is_err() {
                        log_client_disconnect("POST", "/v1/chat/completions", streamed_chunks);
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
                            tool_calls: None,
                        },
                        finish_reason: None,
                    }],
                    usage: None,
                };
                if send_json_event(&tx, &text_chunk).await.is_err() {
                    log_client_disconnect("POST", "/v1/chat/completions", streamed_chunks);
                    return;
                }
            }
            GenerationEvent::ToolCallStart {
                id: tc_id, name, ..
            } => {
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
                                tool_calls: None,
                            },
                            finish_reason: None,
                        }],
                        usage: None,
                    };
                    if send_json_event(&tx, &role_chunk).await.is_err() {
                        log_client_disconnect("POST", "/v1/chat/completions", streamed_chunks);
                        return;
                    }
                    sent_any_chunk = true;
                }
                let idx = next_tool_idx;
                next_tool_idx += 1;
                streamed_tool_indices.insert(tc_id.clone(), idx);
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
                    log_client_disconnect("POST", "/v1/chat/completions", streamed_chunks);
                    return;
                }
            }
            GenerationEvent::ToolCallArgsDelta {
                id: tc_id, delta, ..
            } => {
                if delta.is_empty() {
                    continue;
                }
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
                    log_client_disconnect("POST", "/v1/chat/completions", streamed_chunks);
                    return;
                }
            }
            GenerationEvent::ToolCallComplete(tc) => {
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
                                tool_calls: None,
                            },
                            finish_reason: None,
                        }],
                        usage: None,
                    };
                    if send_json_event(&tx, &role_chunk).await.is_err() {
                        log_client_disconnect("POST", "/v1/chat/completions", streamed_chunks);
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
                    log_client_disconnect("POST", "/v1/chat/completions", streamed_chunks);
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
                    log_client_disconnect("POST", "/v1/chat/completions", streamed_chunks);
                    return;
                }
            }
            GenerationEvent::Done(summary) => {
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
                                tool_calls: None,
                            },
                            finish_reason: None,
                        }],
                        usage: None,
                    };
                    if send_json_event(&tx, &role_chunk).await.is_err() {
                        log_client_disconnect(
                            "POST",
                            "/v1/chat/completions",
                            summary.usage.completion_tokens,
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
                    log_client_disconnect(
                        "POST",
                        "/v1/chat/completions",
                        summary.usage.completion_tokens,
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
                        usage: Some(OpenAiUsage::from(summary.usage)),
                    };
                    if send_json_event(&tx, &usage_chunk).await.is_err() {
                        log_client_disconnect(
                            "POST",
                            "/v1/chat/completions",
                            summary.usage.completion_tokens,
                        );
                        return;
                    }
                }
                let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
                log_request_completion(
                    "POST",
                    "/v1/chat/completions",
                    200,
                    summary.usage,
                    summary.metrics,
                    openai_finish_label(finish_reason),
                );
                finished = true;
                break;
            }
            GenerationEvent::Abort { reason, usage } => {
                if reason != AbortReason::MaxTokens && !sent_any_chunk {
                    log_request_error("POST", "/v1/chat/completions", 500, "api_error");
                    let err_env = OpenAiErrorEnvelope {
                        error: OpenAiErrorBody {
                            message: "generation aborted before output".to_string(),
                            kind: "api_error",
                            param: None,
                            code: None,
                        },
                    };
                    let _ = send_json_event(&tx, &err_env).await;
                    let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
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
                                tool_calls: None,
                            },
                            finish_reason: None,
                        }],
                        usage: None,
                    };
                    if send_json_event(&tx, &role_chunk).await.is_err() {
                        log_client_disconnect(
                            "POST",
                            "/v1/chat/completions",
                            usage.completion_tokens,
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
                        usage: Some(OpenAiUsage::from(usage)),
                    };
                    let _ = send_json_event(&tx, &usage_chunk).await;
                }
                let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
                log_request_completion(
                    "POST",
                    "/v1/chat/completions",
                    200,
                    usage,
                    GenerationMetrics::default(),
                    "length",
                );
                finished = true;
                break;
            }
        }
    }

    if !finished {
        let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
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

fn convert_openai_request(
    req: OpenAiChatRequest,
    keep_tool_prefix: bool,
) -> Result<GenerationRequest, String> {
    let tool_choice = parse_openai_tool_choice(req.tool_choice.as_ref())?;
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
                .unwrap_or_else(|_| Value::Object(serde_json::Map::new()));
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
            reasoning_content: None,
            deferred_tools: Vec::new(),
            images: msg_images,
            content_parts,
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

    if let ToolChoice::Tool(ref name) = tool_choice
        && !declared_tools.iter().any(|t| &t.name == name)
    {
        return Err(format!("tool_choice references unknown tool '{name}'"));
    }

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
        stop_sequences,
        enable_thinking: false,
        reasoning_effort: req.reasoning_effort,
        json_schema,
        stream: req.stream.unwrap_or(false),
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

fn map_service_error(err: ServerError) -> Response {
    match err {
        ServerError::BadRequest(msg) => {
            log_request_error("POST", "/v1/chat/completions", 400, "invalid_request_error");
            openai_error_response(StatusCode::BAD_REQUEST, "invalid_request_error", &msg)
        }
        ServerError::NotFound(msg) => {
            log_request_error("POST", "/v1/chat/completions", 404, "not_found_error");
            openai_error_response(StatusCode::NOT_FOUND, "not_found_error", &msg)
        }
        ServerError::ServiceUnavailable(msg) => {
            log_request_error("POST", "/v1/chat/completions", 503, "service_unavailable");
            openai_error_response(StatusCode::SERVICE_UNAVAILABLE, "service_unavailable", &msg)
        }
        ServerError::Internal(msg) => {
            log_request_error("POST", "/v1/chat/completions", 500, "api_error");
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
