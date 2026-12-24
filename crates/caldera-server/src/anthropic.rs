use crate::service::{
    AbortReason, GenerationEvent, GenerationMetrics, GenerationRequest, GenerationStop,
    InferenceService, TokenUsage, ToolChoice,
};
use crate::{
    AnthropicStopReason, ServerError, log_client_disconnect, log_request_completion,
    log_request_error, parse_keep_tool_prefix,
};
use axum::Json;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use caldera_codec::{
    ChatContentPart, ChatMessage, ChatRole, ImageAttachment, ToolCall, ToolDefinition,
    decode_image_base64,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use tokio::sync::mpsc;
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

fn stop_reason_label(reason: AnthropicStopReason) -> &'static str {
    match reason {
        AnthropicStopReason::EndTurn => "end_turn",
        AnthropicStopReason::MaxTokens => "max_tokens",
        AnthropicStopReason::StopSequence => "stop_sequence",
        AnthropicStopReason::ToolUse => "tool_use",
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicOutputConfig {
    #[serde(default)]
    pub effort: Option<String>,
    #[serde(default)]
    pub format: Option<Value>,
}

#[derive(Debug, Clone, Deserialize)]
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
    pub stream: Option<bool>,
    #[serde(default)]
    pub thinking: Option<AnthropicThinkingConfig>,
    #[serde(default)]
    pub output_config: Option<AnthropicOutputConfig>,
    #[serde(default)]
    pub effort: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicThinkingConfig {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub budget_tokens: Option<u32>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum AnthropicSystemInput {
    Text(String),
    Blocks(Vec<AnthropicSystemBlock>),
}

#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicSystemBlock {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub text: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicInputMessage {
    pub role: String,
    pub content: AnthropicInputContent,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum AnthropicInputContent {
    Text(String),
    Blocks(Vec<AnthropicInputBlock>),
}

#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicImageSource {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub media_type: Option<String>,
    #[serde(default)]
    pub data: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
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
    },
    #[serde(other)]
    Other,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicToolSpec {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    pub input_schema: Value,
    #[serde(default)]
    pub defer_loading: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AnthropicContentBlock {
    Thinking {
        thinking: String,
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
}

impl From<TokenUsage> for AnthropicUsage {
    fn from(u: TokenUsage) -> Self {
        Self {
            input_tokens: u.prompt_tokens,
            output_tokens: u.completion_tokens,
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
    output_tokens: u32,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OpenBlockKind {
    Thinking,
    Text,
    ToolUse,
}

pub async fn create_message<S: InferenceService>(
    State(service): State<Arc<S>>,
    headers: HeaderMap,
    Json(req): Json<AnthropicMessageRequest>,
) -> Response {
    if req.model.trim().is_empty() || req.max_tokens == 0 || req.messages.is_empty() {
        log_request_error("POST", "/v1/messages", 400, "invalid_request_error");
        return anthropic_error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "model, max_tokens, and messages are required",
        );
    }

    let keep_tool_prefix = parse_keep_tool_prefix(&headers);
    let stream = req.stream.unwrap_or(false);
    let thinking_enabled = req
        .thinking
        .as_ref()
        .is_some_and(|t| matches!(t.kind.as_str(), "enabled" | "adaptive"));
    let model = service
        .served_model_name()
        .unwrap_or_else(|| req.model.clone());

    let gen_req = match convert_anthropic_request(req, thinking_enabled, keep_tool_prefix) {
        Ok(r) => r,
        Err(msg) => {
            log_request_error("POST", "/v1/messages", 400, "invalid_request_error");
            return anthropic_error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                &msg,
            );
        }
    };

    let rx = match service.generate(gen_req) {
        Ok(rx) => rx,
        Err(err) => return map_service_error(err),
    };

    let message_id = next_message_id();

    if stream {
        let (tx, sse_rx) = mpsc::channel::<Result<Event, Infallible>>(64);
        tokio::spawn(async move {
            drive_anthropic_sse(rx, tx, message_id, model, thinking_enabled).await;
        });
        Sse::new(ReceiverStream::new(sse_rx))
            .keep_alive(KeepAlive::default())
            .into_response()
    } else {
        collect_anthropic_response(rx, message_id, model, thinking_enabled).await
    }
}

async fn collect_anthropic_response(
    mut rx: mpsc::Receiver<GenerationEvent>,
    id: String,
    model: String,
    thinking_enabled: bool,
) -> Response {
    let mut thinking = String::new();
    let mut text = String::new();
    let mut tool_blocks: Vec<AnthropicContentBlock> = Vec::new();
    let mut stop_reason = AnthropicStopReason::EndTurn;
    let mut stop_sequence = None;
    let mut usage = TokenUsage::default();
    let mut metrics = GenerationMetrics::default();

    while let Some(ev) = rx.recv().await {
        match ev {
            GenerationEvent::PromptUsage { prompt_tokens } => {
                usage.prompt_tokens = prompt_tokens;
            }
            GenerationEvent::ThinkingDelta(t) => {
                if thinking_enabled {
                    thinking.push_str(&t);
                }
            }
            GenerationEvent::TextDelta(t) => text.push_str(&t),
            GenerationEvent::ToolCallStart { .. } | GenerationEvent::ToolCallArgsDelta { .. } => {}
            GenerationEvent::ToolCallComplete(tc) => {
                tool_blocks.push(AnthropicContentBlock::ToolUse {
                    id: anthropic_tool_id(&tc.id),
                    name: tc.name,
                    input: tc.arguments,
                });
            }
            GenerationEvent::Done(summary) => {
                usage = summary.usage;
                metrics = summary.metrics;
                stop_sequence = summary.stop_sequence;
                stop_reason = map_anthropic_stop(summary.stop, !tool_blocks.is_empty());
                break;
            }
            GenerationEvent::Abort {
                reason,
                usage: abort_usage,
            } => {
                usage = abort_usage;
                if reason != AbortReason::MaxTokens
                    && thinking.is_empty()
                    && text.is_empty()
                    && tool_blocks.is_empty()
                {
                    log_request_error("POST", "/v1/messages", 500, "api_error");
                    return anthropic_error_response(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "api_error",
                        "generation aborted before output",
                    );
                }
                stop_reason = AnthropicStopReason::MaxTokens;
                stop_sequence = None;
                break;
            }
        }
    }

    let mut content = Vec::new();
    if !thinking.is_empty() {
        content.push(AnthropicContentBlock::Thinking { thinking });
    }
    if !text.is_empty() {
        content.push(AnthropicContentBlock::Text { text });
    }
    content.extend(tool_blocks);

    log_request_completion(
        "POST",
        "/v1/messages",
        200,
        usage,
        metrics,
        stop_reason_label(stop_reason),
    );

    let body = AnthropicMessageResponse {
        id,
        kind: "message",
        role: "assistant",
        model,
        content,
        stop_reason,
        stop_sequence,
        usage: AnthropicUsage::from(usage),
    };

    (StatusCode::OK, Json(body)).into_response()
}

async fn drive_anthropic_sse(
    mut rx: mpsc::Receiver<GenerationEvent>,
    tx: mpsc::Sender<Result<Event, Infallible>>,
    id: String,
    model: String,
    thinking_enabled: bool,
) {
    let mut sent_message_start = false;
    let mut prompt_tokens = 0u32;
    let mut streamed_chunks = 0u32;
    let mut open_block: Option<(usize, OpenBlockKind)> = None;
    let mut next_block_index = 0usize;
    let mut emitted_any_tool = false;
    let mut streamed_tool_ids: HashSet<String> = HashSet::new();

    while let Some(ev) = rx.recv().await {
        match ev {
            GenerationEvent::PromptUsage { prompt_tokens: pt } => {
                prompt_tokens = pt;
            }
            GenerationEvent::ThinkingDelta(t) => {
                if !thinking_enabled || t.is_empty() {
                    continue;
                }
                streamed_chunks = streamed_chunks.saturating_add(1);
                if !sent_message_start {
                    if send_message_start(&tx, &id, &model, prompt_tokens)
                        .await
                        .is_err()
                    {
                        log_client_disconnect("POST", "/v1/messages", streamed_chunks);
                        return;
                    }
                    sent_message_start = true;
                }
                let block_idx = match open_block {
                    Some((idx, OpenBlockKind::Thinking)) => idx,
                    Some((prev_idx, _)) => {
                        if send_block_stop(&tx, prev_idx).await.is_err() {
                            log_client_disconnect("POST", "/v1/messages", streamed_chunks);
                            return;
                        }
                        let idx = next_block_index;
                        next_block_index += 1;
                        if send_block_start(
                            &tx,
                            idx,
                            AnthropicContentBlock::Thinking {
                                thinking: String::new(),
                            },
                        )
                        .await
                        .is_err()
                        {
                            log_client_disconnect("POST", "/v1/messages", streamed_chunks);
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
                            },
                        )
                        .await
                        .is_err()
                        {
                            log_client_disconnect("POST", "/v1/messages", streamed_chunks);
                            return;
                        }
                        open_block = Some((idx, OpenBlockKind::Thinking));
                        idx
                    }
                };
                if send_block_delta(
                    &tx,
                    block_idx,
                    AnthropicDeltaPayload::Thinking { thinking: t },
                )
                .await
                .is_err()
                {
                    log_client_disconnect("POST", "/v1/messages", streamed_chunks);
                    return;
                }
            }
            GenerationEvent::TextDelta(t) => {
                if t.is_empty() {
                    continue;
                }
                streamed_chunks = streamed_chunks.saturating_add(1);
                if !sent_message_start {
                    if send_message_start(&tx, &id, &model, prompt_tokens)
                        .await
                        .is_err()
                    {
                        log_client_disconnect("POST", "/v1/messages", streamed_chunks);
                        return;
                    }
                    sent_message_start = true;
                }
                let block_idx = match open_block {
                    Some((idx, OpenBlockKind::Text)) => idx,
                    Some((prev_idx, _)) => {
                        if send_block_stop(&tx, prev_idx).await.is_err() {
                            log_client_disconnect("POST", "/v1/messages", streamed_chunks);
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
                            log_client_disconnect("POST", "/v1/messages", streamed_chunks);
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
                            log_client_disconnect("POST", "/v1/messages", streamed_chunks);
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
                    log_client_disconnect("POST", "/v1/messages", streamed_chunks);
                    return;
                }
            }
            GenerationEvent::ToolCallStart {
                id: tc_id, name, ..
            } => {
                streamed_chunks = streamed_chunks.saturating_add(1);
                if !sent_message_start {
                    if send_message_start(&tx, &id, &model, prompt_tokens)
                        .await
                        .is_err()
                    {
                        log_client_disconnect("POST", "/v1/messages", streamed_chunks);
                        return;
                    }
                    sent_message_start = true;
                }
                if let Some((prev_idx, _)) = open_block.take()
                    && send_block_stop(&tx, prev_idx).await.is_err()
                {
                    log_client_disconnect("POST", "/v1/messages", streamed_chunks);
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
                    log_client_disconnect("POST", "/v1/messages", streamed_chunks);
                    return;
                }
                open_block = Some((idx, OpenBlockKind::ToolUse));
            }
            GenerationEvent::ToolCallArgsDelta {
                id: tc_id, delta, ..
            } => {
                if delta.is_empty() || !streamed_tool_ids.contains(&tc_id) {
                    continue;
                }
                let Some((idx, OpenBlockKind::ToolUse)) = open_block else {
                    continue;
                };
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
                    log_client_disconnect("POST", "/v1/messages", streamed_chunks);
                    return;
                }
            }
            GenerationEvent::ToolCallComplete(tc) => {
                if streamed_tool_ids.contains(&tc.id) {
                    emitted_any_tool = true;
                    if let Some((idx, OpenBlockKind::ToolUse)) = open_block
                        && send_block_stop(&tx, idx).await.is_err()
                    {
                        log_client_disconnect("POST", "/v1/messages", streamed_chunks);
                        return;
                    }
                    open_block = None;
                    continue;
                }
                streamed_chunks = streamed_chunks.saturating_add(1);
                if !sent_message_start {
                    if send_message_start(&tx, &id, &model, prompt_tokens)
                        .await
                        .is_err()
                    {
                        log_client_disconnect("POST", "/v1/messages", streamed_chunks);
                        return;
                    }
                    sent_message_start = true;
                }
                if let Some((prev_idx, _)) = open_block.take()
                    && send_block_stop(&tx, prev_idx).await.is_err()
                {
                    log_client_disconnect("POST", "/v1/messages", streamed_chunks);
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
                    log_client_disconnect("POST", "/v1/messages", streamed_chunks);
                    return;
                }
                if send_block_delta(&tx, idx, AnthropicDeltaPayload::InputJson { partial_json })
                    .await
                    .is_err()
                {
                    log_client_disconnect("POST", "/v1/messages", streamed_chunks);
                    return;
                }
                if send_block_stop(&tx, idx).await.is_err() {
                    log_client_disconnect("POST", "/v1/messages", streamed_chunks);
                    return;
                }
            }
            GenerationEvent::Done(summary) => {
                if !sent_message_start
                    && send_message_start(&tx, &id, &model, summary.usage.prompt_tokens)
                        .await
                        .is_err()
                {
                    log_client_disconnect("POST", "/v1/messages", summary.usage.completion_tokens);
                    return;
                }
                if let Some((prev_idx, _)) = open_block.take()
                    && send_block_stop(&tx, prev_idx).await.is_err()
                {
                    log_client_disconnect("POST", "/v1/messages", summary.usage.completion_tokens);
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
                        output_tokens: summary.usage.completion_tokens,
                    },
                };
                if send_named_event(&tx, "message_delta", &delta_payload)
                    .await
                    .is_err()
                {
                    log_client_disconnect("POST", "/v1/messages", summary.usage.completion_tokens);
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
                log_request_completion(
                    "POST",
                    "/v1/messages",
                    200,
                    summary.usage,
                    summary.metrics,
                    stop_reason_label(stop_reason),
                );
                return;
            }
            GenerationEvent::Abort { reason, usage } => {
                if reason != AbortReason::MaxTokens && !sent_message_start {
                    log_request_error("POST", "/v1/messages", 500, "api_error");
                    let err_payload = AnthropicErrorEnvelope {
                        kind: "error",
                        error: AnthropicErrorBody {
                            kind: "api_error",
                            message: "generation aborted before output".to_string(),
                        },
                    };
                    let _ = send_named_event(&tx, "error", &err_payload).await;
                    return;
                }
                if !sent_message_start
                    && send_message_start(&tx, &id, &model, usage.prompt_tokens)
                        .await
                        .is_err()
                {
                    log_client_disconnect("POST", "/v1/messages", usage.completion_tokens);
                    return;
                }
                if let Some((prev_idx, _)) = open_block.take()
                    && send_block_stop(&tx, prev_idx).await.is_err()
                {
                    log_client_disconnect("POST", "/v1/messages", usage.completion_tokens);
                    return;
                }
                let delta_payload = AnthropicMessageDeltaPayload {
                    kind: "message_delta",
                    delta: AnthropicMessageDeltaBody {
                        stop_reason: AnthropicStopReason::MaxTokens,
                        stop_sequence: None,
                    },
                    usage: AnthropicDeltaUsage {
                        output_tokens: usage.completion_tokens,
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
                    "POST",
                    "/v1/messages",
                    200,
                    usage,
                    GenerationMetrics::default(),
                    "max_tokens",
                );
                return;
            }
        }
    }
}

async fn send_message_start(
    tx: &mpsc::Sender<Result<Event, Infallible>>,
    id: &str,
    model: &str,
    input_tokens: u32,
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
) -> Option<String> {
    let explicit = req
        .output_config
        .as_ref()
        .and_then(|c| c.effort.as_deref())
        .or(req.effort.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty());
    if let Some(eff) = explicit {
        return Some(eff.to_ascii_lowercase());
    }
    if thinking_enabled {
        if let Some(budget) = req.thinking.as_ref().and_then(|t| t.budget_tokens) {
            let level = if budget < 2048 {
                "low"
            } else if budget <= 8192 {
                "high"
            } else {
                "max"
            };
            return Some(level.to_string());
        }
        return Some("high".to_string());
    }
    None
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

fn convert_anthropic_request(
    req: AnthropicMessageRequest,
    thinking_enabled: bool,
    keep_tool_prefix: bool,
) -> Result<GenerationRequest, String> {
    let tool_choice = parse_anthropic_tool_choice(req.tool_choice.as_ref())?;
    let reasoning_effort = resolve_anthropic_reasoning_effort(&req, thinking_enabled);
    let json_schema = extract_output_format_schema(req.output_config.as_ref());

    let mut tool_map: HashMap<String, ToolDefinition> = HashMap::with_capacity(req.tools.len());
    let mut eager_tools: Vec<ToolDefinition> = Vec::with_capacity(req.tools.len());
    let mut active_tool_names: HashSet<String> = HashSet::with_capacity(req.tools.len());
    let mut active_tools: Vec<ToolDefinition> = Vec::with_capacity(req.tools.len());

    for t in req.tools {
        let def = ToolDefinition {
            name: t.name.clone(),
            description: t.description,
            parameters: t.input_schema,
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
                });
            }
            AnthropicInputContent::Blocks(blocks) => {
                let mut text = String::new();
                let mut reasoning = String::new();
                let mut tool_calls = Vec::new();
                let mut tool_results = Vec::new();
                let mut msg_images: Vec<ImageAttachment> = Vec::new();
                let mut content_parts: Vec<ChatContentPart> = Vec::new();
                for block in blocks {
                    match block {
                        AnthropicInputBlock::Text { text: t } => {
                            text.push_str(&t);
                            content_parts.push(ChatContentPart::Text { text: t });
                        }
                        AnthropicInputBlock::Image { source } => {
                            if role != ChatRole::User {
                                return Err(
                                    "image content blocks are only supported on user messages"
                                        .to_string(),
                                );
                            }
                            let img = decode_anthropic_image_source(&source)?;
                            all_images.push(img.clone());
                            msg_images.push(img.clone());
                            content_parts.push(ChatContentPart::Image { image: img });
                        }
                        AnthropicInputBlock::Thinking { thinking } => reasoning.push_str(&thinking),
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
                            tool_results.push(msg);
                        }
                        AnthropicInputBlock::Other => {}
                    }
                }
                if msg_images.is_empty() {
                    content_parts.clear();
                }
                if !text.is_empty()
                    || !msg_images.is_empty()
                    || !tool_calls.is_empty()
                    || !reasoning.is_empty()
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
                        images: msg_images,
                        content_parts,
                    });
                }
                messages.extend(tool_results);
            }
        }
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
        stop_sequences: req.stop_sequences,
        enable_thinking: thinking_enabled,
        reasoning_effort,
        json_schema,
        stream: req.stream.unwrap_or(false),
    })
}

fn map_service_error(err: ServerError) -> Response {
    match err {
        ServerError::BadRequest(msg) => {
            log_request_error("POST", "/v1/messages", 400, "invalid_request_error");
            anthropic_error_response(StatusCode::BAD_REQUEST, "invalid_request_error", &msg)
        }
        ServerError::NotFound(msg) => {
            log_request_error("POST", "/v1/messages", 404, "not_found_error");
            anthropic_error_response(StatusCode::NOT_FOUND, "not_found_error", &msg)
        }
        ServerError::ServiceUnavailable(msg) => {
            log_request_error("POST", "/v1/messages", 503, "overloaded_error");
            anthropic_error_response(StatusCode::SERVICE_UNAVAILABLE, "overloaded_error", &msg)
        }
        ServerError::Internal(msg) => {
            log_request_error("POST", "/v1/messages", 500, "api_error");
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
