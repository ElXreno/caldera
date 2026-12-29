#![forbid(unsafe_code)]

pub mod anthropic;
pub mod aux_api;
pub mod control;
pub mod monitor;
pub mod openai;
pub mod router;
pub mod service;

pub use monitor::{ApiMonitor, MonitoredRequest, MonitoredRequestSummary};
pub use router::{
    ServerConfig, build_router, build_router_with_config, build_router_with_shutdown, serve,
    serve_listener, serve_listener_with_config, serve_with_config,
};
pub use service::{
    AbortReason, CompletedToolCall, ControlAck, ControlTelemetryResponse, DebugTapConfig,
    DebugTapStatus, EmbeddingItem, EmbeddingsRequest, EmbeddingsResponse, GenerationEvent,
    GenerationMetrics, GenerationRequest, GenerationStop, GenerationStream, GenerationSummary,
    GpuSchedulerTelemetry, HardwareMemoryState, HostMemoryBrokerTelemetry,
    HostMemoryEventTelemetry, IdleReleaseAck, IdleReleaseRequest, InferenceService,
    ModelDescriptor, ModelResidency, ModelRuntimeState, ModelSlotTelemetry, ProfileControlRequest,
    ProfileControlResponse, RerankRequest, RerankResponse, RerankResultItem, ServiceUiSnapshot,
    SlotState, SwapAbl4Request, SwapLoraRequest, TokenUsage, ToolChoice, VramBrokerTelemetry,
};

use axum::http::{HeaderMap, HeaderName, HeaderValue};
use axum::response::Response;
use caldera_core::{log_info, log_warn};
use serde::{Deserialize, Deserializer, Serialize};
use std::sync::atomic::{AtomicU64, Ordering};
use thiserror::Error;

pub(crate) fn deserialize_optional_effort<'de, D>(
    deserializer: D,
) -> Result<Option<String>, D::Error>
where
    D: Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum StringOrInt {
        Str(String),
        Int(i64),
        UInt(u64),
    }
    match Option::<StringOrInt>::deserialize(deserializer)? {
        None => Ok(None),
        Some(StringOrInt::Str(s)) => Ok(Some(s)),
        Some(StringOrInt::Int(v)) => Ok(Some(v.to_string())),
        Some(StringOrInt::UInt(v)) => Ok(Some(v.to_string())),
    }
}

pub(crate) fn normalize_and_validate_reasoning_effort(raw: &str) -> Result<Option<String>, String> {
    let trimmed = raw.trim().to_ascii_lowercase();
    if trimmed.is_empty() {
        return Ok(None);
    }
    match trimmed.as_str() {
        "none" | "off" | "disabled" | "false" | "minimal" | "low" | "medium" | "high" | "xhigh"
        | "max" | "maximum" => Ok(Some(trimmed)),
        s if s.bytes().all(|b| b.is_ascii_digit()) => {
            let n: u32 = s
                .parse()
                .map_err(|_| format!("invalid reasoning_effort '{raw}': expected 0..=100"))?;
            if n <= 100 {
                Ok(Some(n.to_string()))
            } else {
                Err(format!(
                    "reasoning_effort '{raw}' out of range: expected 0..=100"
                ))
            }
        }
        _ => Err(format!(
            "unsupported reasoning_effort '{raw}': expected none, low, medium, high, xhigh, max, or 0..=100"
        )),
    }
}

static NEXT_REQUEST_ID: AtomicU64 = AtomicU64::new(1);

pub(crate) fn resolve_request_id(headers: &HeaderMap) -> String {
    if let Some(raw) = headers.get("x-request-id").and_then(|v| v.to_str().ok()) {
        let trimmed = raw.trim();
        if !trimmed.is_empty()
            && trimmed.len() <= 128
            && trimmed
                .bytes()
                .all(|b| b.is_ascii_graphic() && b != b' ' && b != b'\r' && b != b'\n')
        {
            return trimmed.to_string();
        }
    }
    let seq = NEXT_REQUEST_ID.fetch_add(1, Ordering::Relaxed);
    format!("req-{seq}")
}

pub(crate) fn with_request_id(mut resp: Response, request_id: &str) -> Response {
    if let Ok(val) = HeaderValue::from_str(request_id) {
        resp.headers_mut()
            .insert(HeaderName::from_static("x-request-id"), val);
    }
    resp
}

pub(crate) fn parse_keep_tool_prefix(headers: &HeaderMap) -> bool {
    headers
        .get("x-strata-keep-tool-prefix")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|raw| {
            matches!(
                raw.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes"
            )
        })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn log_request_completion(
    monitor: Option<&ApiMonitor>,
    req_id: &str,
    method: &str,
    path: &str,
    status: u16,
    usage: TokenUsage,
    metrics: GenerationMetrics,
    finish_reason: &str,
) {
    let mtp_acc = if metrics.mtp_drafts > 0 {
        (metrics.mtp_accepted as f64) / (metrics.mtp_drafts as f64)
    } else {
        0.0
    };
    let batch = metrics.batch_size.max(1);
    let msg = format!(
        "{method} {path} req_id={req_id} status={status} in_tok={} cached_tok={} out_tok={} ttft_ms={:.1} dec_tok_s={:.1} expert_hit_pct={:.1} mtp_acc={:.2} finish_reason={finish_reason} batch={batch}",
        usage.prompt_tokens,
        metrics.cached_tokens,
        usage.completion_tokens,
        metrics.ttft_ms,
        metrics.dec_tok_s,
        metrics.expert_hit_pct,
        mtp_acc,
    );
    log_info("req", &msg);
    if let Some(m) = monitor {
        m.push_log("INFO", "req", &msg);
    }
}

pub(crate) fn log_request_error(
    monitor: Option<&ApiMonitor>,
    req_id: &str,
    method: &str,
    path: &str,
    status: u16,
    kind: &str,
) {
    let msg = format!("{method} {path} req_id={req_id} status={status} error={kind}");
    log_warn("req", &msg);
    if let Some(m) = monitor {
        m.push_log("WARN", "req", &msg);
    }
}

pub(crate) fn log_client_disconnect(
    monitor: Option<&ApiMonitor>,
    req_id: &str,
    method: &str,
    path: &str,
    streamed_chunks: u32,
) {
    let msg =
        format!("{method} {path} req_id={req_id} client_disconnected chunks={streamed_chunks}");
    log_warn("req", &msg);
    if let Some(m) = monitor {
        m.push_log("WARN", "req", &msg);
    }
}

#[derive(Debug, Error)]
pub enum ServerError {
    #[error("bad request: {0}")]
    BadRequest(String),
    #[error("not found: {0}")]
    NotFound(String),
    #[error("service unavailable: {0}")]
    ServiceUnavailable(String),
    #[error("server error: {0}")]
    Internal(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OpenAiFinishReason {
    Stop,
    Length,
    ToolCalls,
    ContentFilter,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnthropicStopReason {
    EndTurn,
    MaxTokens,
    StopSequence,
    ToolUse,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TelemetryMetadata {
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use caldera_codec::{ChatDialect, StreamingToolParser, ToolParserConfig};
    use http_body_util::BodyExt;
    use serde_json::{Value, json};
    use std::collections::HashSet;
    use std::sync::{Arc, Mutex};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};
    use tokio::sync::{Notify, mpsc};
    use tower::ServiceExt;

    type ScriptFn = Box<dyn Fn(&GenerationRequest, mpsc::Sender<GenerationEvent>) + Send + Sync>;

    struct MockService {
        script: Mutex<ScriptFn>,
        abl4: Mutex<(Option<String>, f32)>,
        lora: Mutex<(Option<String>, f32)>,
        taps: Mutex<DebugTapStatus>,
    }

    impl MockService {
        fn new(
            f: impl Fn(&GenerationRequest, mpsc::Sender<GenerationEvent>) + Send + Sync + 'static,
        ) -> Self {
            Self {
                script: Mutex::new(Box::new(f)),
                abl4: Mutex::new((None, 1.0)),
                lora: Mutex::new((None, 1.0)),
                taps: Mutex::new(DebugTapStatus::default()),
            }
        }
    }

    impl InferenceService for MockService {
        fn list_models(&self) -> Vec<ModelDescriptor> {
            vec![ModelDescriptor {
                id: "mistral-5-nano".to_string(),
                created: 1_700_000_000,
                owned_by: "caldera".to_string(),
            }]
        }

        fn telemetry(&self) -> TelemetryMetadata {
            TelemetryMetadata {
                active_model: "mistral-5-nano".to_string(),
                vram_used_mib: 18_432,
                vram_free_mib: 5_000,
                ram_pool_mib: 40_960,
                expert_hit_pct: 78.5,
                active_requests: 1,
                loop_breaker_events: 0,
                ..TelemetryMetadata::default()
            }
        }

        fn swap_abl4(&self, req: SwapAbl4Request) -> Result<ControlAck, ServerError> {
            let scale = req.scale.unwrap_or(1.0);
            let mut guard = self.abl4.lock().unwrap();
            *guard = (req.path.clone(), scale);
            Ok(ControlAck {
                applied: true,
                active_path: req.path,
                scale,
            })
        }

        fn swap_lora(&self, req: SwapLoraRequest) -> Result<ControlAck, ServerError> {
            let scale = req.scale.unwrap_or(1.0);
            let mut guard = self.lora.lock().unwrap();
            *guard = (req.path.clone(), scale);
            Ok(ControlAck {
                applied: true,
                active_path: req.path,
                scale,
            })
        }

        fn set_debug_taps(&self, req: DebugTapConfig) -> Result<DebugTapStatus, ServerError> {
            let status = DebugTapStatus {
                enabled: req.enabled,
                layers: req.layers,
                capture_hidden: req.capture_hidden,
                capture_router_logits: req.capture_router_logits,
                capture_final_logits: req.capture_final_logits,
                overhead_active: req.enabled,
            };
            *self.taps.lock().unwrap() = status.clone();
            Ok(status)
        }

        fn get_debug_taps(&self) -> DebugTapStatus {
            self.taps.lock().unwrap().clone()
        }

        fn generate(&self, req: GenerationRequest) -> Result<GenerationStream, ServerError> {
            let (tx, rx) = mpsc::channel(32);
            let guard = self.script.lock().unwrap();
            (guard)(&req, tx);
            Ok(rx)
        }
    }

    fn parse_sse_frames(raw: &str) -> Vec<(Option<String>, String)> {
        let mut frames = Vec::new();
        let normalized = raw.replace("\r\n", "\n");
        for block in normalized.split("\n\n") {
            if block.trim().is_empty() {
                continue;
            }
            let mut event_name = None;
            let mut data_lines = Vec::new();
            for line in block.lines() {
                if let Some(ev) = line.strip_prefix("event:") {
                    event_name = Some(ev.trim().to_string());
                } else if let Some(d) = line.strip_prefix("data:") {
                    data_lines.push(d.trim_start().to_string());
                }
            }
            if !data_lines.is_empty() {
                frames.push((event_name, data_lines.join("\n")));
            }
        }
        frames
    }

    fn assert_only_keys(obj: &Value, allowed: &[&str]) {
        let map = obj.as_object().expect("expected json object");
        let allow: HashSet<&str> = allowed.iter().copied().collect();
        for key in map.keys() {
            assert!(
                allow.contains(key.as_str()),
                "unexpected custom wire field '{key}' in {obj}"
            );
        }
    }

    #[tokio::test]
    async fn models_and_control_endpoints_expose_only_metadata_and_hot_swap() {
        let svc = Arc::new(MockService::new(|_, _| {}));
        let app = build_router(svc);

        let models_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(models_resp.status(), StatusCode::OK);
        let models_bytes = models_resp.into_body().collect().await.unwrap().to_bytes();
        let models_val: Value = serde_json::from_slice(&models_bytes).unwrap();
        assert_eq!(models_val["object"], "list");
        assert_eq!(models_val["data"][0]["id"], "mistral-5-nano");

        let tel_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/control/telemetry")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(tel_resp.status(), StatusCode::OK);
        let tel_val: Value =
            serde_json::from_slice(&tel_resp.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        assert_only_keys(
            &tel_val,
            &[
                "active_model",
                "vram_used_mib",
                "vram_free_mib",
                "ram_pool_mib",
                "host_vmm_mapped_mib",
                "host_vmm_total_mib",
                "disk_fallback_reads",
                "disk_fallback_ms",
                "expert_hit_pct",
                "active_requests",
                "loop_breaker_events",
                "models",
                "vram_broker",
                "host_memory_broker",
                "gpu_scheduler",
            ],
        );

        let abl_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/control/adapters/abl4")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({"path": "/path/to/heretic-c7.abl4", "scale": 0.9}).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(abl_resp.status(), StatusCode::OK);
        let abl_val: Value =
            serde_json::from_slice(&abl_resp.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        assert_eq!(abl_val["applied"], true);
        assert_eq!(abl_val["active_path"], "/path/to/heretic-c7.abl4");

        let lora_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/control/adapters/lora")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({"path": "/path/to/dense.lora", "scale": 0.5}).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(lora_resp.status(), StatusCode::OK);

        let tap_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/control/debug/taps")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "enabled": true,
                            "layers": [0, 31],
                            "capture_hidden": true,
                            "capture_router_logits": true,
                            "capture_final_logits": true
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(tap_resp.status(), StatusCode::OK);
        let tap_val: Value =
            serde_json::from_slice(&tap_resp.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        assert_eq!(tap_val["enabled"], true);
        assert_eq!(tap_val["overhead_active"], true);

        let get_taps = app
            .oneshot(
                Request::builder()
                    .uri("/v1/control/debug/taps")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let get_taps_val: Value =
            serde_json::from_slice(&get_taps.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        assert_eq!(get_taps_val["layers"], json!([0, 31]));
    }

    #[tokio::test]
    async fn openai_sse_strict_wire_framing_tool_calls_and_zero_custom_fields() {
        let svc = Arc::new(MockService::new(|_, tx| {
            tokio::spawn(async move {
                let _ = tx
                    .send(GenerationEvent::ThinkingDelta("private chain".to_string()))
                    .await;
                let _ = tx
                    .send(GenerationEvent::TextDelta("Checking...".to_string()))
                    .await;
                let _ = tx
                    .send(GenerationEvent::ToolCallComplete(CompletedToolCall {
                        index: 0,
                        id: "call_0".to_string(),
                        name: "get_weather".to_string(),
                        arguments: json!({"city": "Paris"}),
                    }))
                    .await;
                let _ = tx
                    .send(GenerationEvent::Done(GenerationSummary {
                        stop: GenerationStop::ToolCalls,
                        stop_sequence: None,
                        usage: TokenUsage {
                            prompt_tokens: 12,
                            completion_tokens: 9,
                        },
                        metrics: GenerationMetrics::default(),
                    }))
                    .await;
            });
        }));
        let app = build_router(svc);

        let resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "model": "mistral-5-nano",
                            "stream": true,
                            "stream_options": {"include_usage": true},
                            "messages": [{"role": "user", "content": "Paris weather"}]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::OK);
        let ct = resp
            .headers()
            .get("content-type")
            .unwrap()
            .to_str()
            .unwrap();
        assert!(ct.starts_with("text/event-stream"));
        assert!(resp.headers().get("x-request-id").is_some());
        let raw = String::from_utf8(
            resp.into_body()
                .collect()
                .await
                .unwrap()
                .to_bytes()
                .to_vec(),
        )
        .unwrap();
        assert!(raw.contains("private chain"));

        let frames = parse_sse_frames(&raw);
        assert_eq!(frames.last().unwrap().1, "[DONE]");
        for (ev, data) in &frames[..frames.len() - 1] {
            assert!(ev.is_none());
            let val: Value = serde_json::from_str(data).unwrap();
            assert_only_keys(
                &val,
                &["id", "object", "created", "model", "choices", "usage"],
            );
            assert_eq!(val["object"], "chat.completion.chunk");
            for choice in val["choices"].as_array().unwrap() {
                assert_only_keys(choice, &["index", "delta", "finish_reason"]);
                assert_only_keys(
                    &choice["delta"],
                    &["role", "content", "reasoning_content", "tool_calls"],
                );
            }
        }

        let finish_chunk: Value = serde_json::from_str(&frames[frames.len() - 3].1).unwrap();
        assert_eq!(finish_chunk["choices"][0]["finish_reason"], "tool_calls");
        let usage_chunk: Value = serde_json::from_str(&frames[frames.len() - 2].1).unwrap();
        assert_eq!(usage_chunk["usage"]["total_tokens"], 21);
    }

    #[tokio::test]
    async fn openai_abort_empty_stream_emits_api_error_and_midstream_emits_length() {
        let empty_svc = Arc::new(MockService::new(|_, tx| {
            tokio::spawn(async move {
                let _ = tx
                    .send(GenerationEvent::Abort {
                        reason: AbortReason::RetryableToolFailure,
                        usage: TokenUsage {
                            prompt_tokens: 5,
                            completion_tokens: 3,
                        },
                    })
                    .await;
            });
        }));
        let resp = build_router(empty_svc)
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "model": "mistral-5-nano",
                            "stream": true,
                            "messages": [{"role": "user", "content": "hi"}]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        let raw = String::from_utf8(
            resp.into_body()
                .collect()
                .await
                .unwrap()
                .to_bytes()
                .to_vec(),
        )
        .unwrap();
        let frames = parse_sse_frames(&raw);
        assert_eq!(frames.len(), 2);
        let err_val: Value = serde_json::from_str(&frames[0].1).unwrap();
        assert_only_keys(&err_val, &["error"]);
        assert_only_keys(&err_val["error"], &["message", "type", "param", "code"]);
        assert_eq!(err_val["error"]["type"], "api_error");
        assert_eq!(frames[1].1, "[DONE]");

        let mid_svc = Arc::new(MockService::new(|_, tx| {
            tokio::spawn(async move {
                let _ = tx
                    .send(GenerationEvent::TextDelta("Hello".to_string()))
                    .await;
                let _ = tx
                    .send(GenerationEvent::Abort {
                        reason: AbortReason::RetryableToolFailure,
                        usage: TokenUsage {
                            prompt_tokens: 5,
                            completion_tokens: 8,
                        },
                    })
                    .await;
            });
        }));
        let resp2 = build_router(mid_svc)
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "model": "mistral-5-nano",
                            "stream": true,
                            "messages": [{"role": "user", "content": "hi"}]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        let raw2 = String::from_utf8(
            resp2
                .into_body()
                .collect()
                .await
                .unwrap()
                .to_bytes()
                .to_vec(),
        )
        .unwrap();
        let frames2 = parse_sse_frames(&raw2);
        assert_eq!(frames2.last().unwrap().1, "[DONE]");
        let last_chunk: Value = serde_json::from_str(&frames2[frames2.len() - 2].1).unwrap();
        assert_only_keys(
            &last_chunk,
            &["id", "object", "created", "model", "choices"],
        );
        assert_eq!(last_chunk["choices"][0]["finish_reason"], "length");
    }

    #[tokio::test]
    async fn anthropic_sse_emits_per_tool_content_block_stop_immediately_over_live_tcp() {
        let gate = Arc::new(Notify::new());
        let gate_clone = gate.clone();
        let svc = Arc::new(MockService::new(move |_, tx| {
            let gate = gate_clone.clone();
            tokio::spawn(async move {
                let _ = tx
                    .send(GenerationEvent::ToolCallComplete(CompletedToolCall {
                        index: 0,
                        id: "call_0".to_string(),
                        name: "get_weather".to_string(),
                        arguments: json!({"city": "Paris"}),
                    }))
                    .await;
                gate.notified().await;
                let _ = tx
                    .send(GenerationEvent::ToolCallComplete(CompletedToolCall {
                        index: 1,
                        id: "call_1".to_string(),
                        name: "get_weather".to_string(),
                        arguments: json!({"city": "Tokyo"}),
                    }))
                    .await;
                let _ = tx
                    .send(GenerationEvent::Done(GenerationSummary {
                        stop: GenerationStop::ToolCalls,
                        stop_sequence: None,
                        usage: TokenUsage {
                            prompt_tokens: 15,
                            completion_tokens: 14,
                        },
                        metrics: GenerationMetrics::default(),
                    }))
                    .await;
            });
        }));

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server_task = tokio::spawn(async move {
            let _ = serve_listener(listener, svc).await;
        });

        let mut stream = TcpStream::connect(addr).await.unwrap();
        let body = json!({
            "model": "mistral-5-nano",
            "max_tokens": 256,
            "stream": true,
            "messages": [{"role": "user", "content": "Paris and Tokyo"}]
        })
        .to_string();
        let req_bytes = format!(
            "POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        stream.write_all(req_bytes.as_bytes()).await.unwrap();

        let mut acc = String::new();
        let mut buf = [0u8; 4096];
        while !acc.contains("\"type\":\"content_block_stop\",\"index\":0") {
            let n = tokio::time::timeout(std::time::Duration::from_secs(3), stream.read(&mut buf))
                .await
                .expect("timed out waiting for immediate tool 0 content_block_stop")
                .unwrap();
            assert!(n > 0);
            acc.push_str(&String::from_utf8_lossy(&buf[..n]));
        }
        assert!(!acc.contains("Tokyo"));

        gate.notify_one();

        let mut rest = Vec::new();
        stream.read_to_end(&mut rest).await.unwrap();
        acc.push_str(&String::from_utf8_lossy(&rest));

        let (_, sse_raw) = acc.split_once("\r\n\r\n").unwrap();
        let decoded = decode_chunked_if_needed(sse_raw);
        let frames = parse_sse_frames(&decoded);

        let names: Vec<String> = frames
            .iter()
            .map(|(ev, _)| ev.clone().expect("anthropic sse requires event name"))
            .collect();
        assert_eq!(
            names,
            vec![
                "message_start",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop",
            ]
        );

        let stop0: Value = serde_json::from_str(&frames[3].1).unwrap();
        assert_eq!(stop0, json!({"type": "content_block_stop", "index": 0}));
        let stop1: Value = serde_json::from_str(&frames[6].1).unwrap();
        assert_eq!(stop1, json!({"type": "content_block_stop", "index": 1}));
        let msg_delta: Value = serde_json::from_str(&frames[7].1).unwrap();
        assert_only_keys(&msg_delta, &["type", "delta", "usage"]);
        assert_only_keys(&msg_delta["delta"], &["stop_reason", "stop_sequence"]);
        assert_eq!(msg_delta["delta"]["stop_reason"], "tool_use");

        server_task.abort();
    }

    #[tokio::test]
    async fn anthropic_abort_empty_and_midstream_strict_wire_spec_with_codec_parser() {
        let svc = Arc::new(MockService::new(|_, tx| {
            tokio::spawn(async move {
                let mut cfg = ToolParserConfig::new(ChatDialect::Qwen);
                cfg.stream_tools = false;
                cfg.tools = vec![caldera_codec::ToolDefinition {
                    name: "get_weather".to_string(),
                    description: None,
                    parameters: json!({"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}),
                }];
                let mut parser = StreamingToolParser::new(cfg);
                let usage = TokenUsage {
                    prompt_tokens: 10,
                    completion_tokens: 6,
                };
                for ev in parser
                    .push_text("<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Par")
                    .events
                {
                    let _ = tx.send(GenerationEvent::from_parse_event(ev, usage)).await;
                }
                for ev in parser.finish() {
                    let _ = tx.send(GenerationEvent::from_parse_event(ev, usage)).await;
                }
            });
        }));

        let resp = build_router(svc)
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/messages")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "model": "mistral-5-nano",
                            "max_tokens": 128,
                            "stream": true,
                            "messages": [{"role": "user", "content": "weather"}]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();

        let raw = String::from_utf8(
            resp.into_body()
                .collect()
                .await
                .unwrap()
                .to_bytes()
                .to_vec(),
        )
        .unwrap();
        let frames = parse_sse_frames(&raw);
        assert_eq!(frames.len(), 1);
        assert_eq!(frames[0].0.as_deref(), Some("error"));
        let err_val: Value = serde_json::from_str(&frames[0].1).unwrap();
        assert_only_keys(&err_val, &["type", "error"]);
        assert_only_keys(&err_val["error"], &["type", "message"]);
        assert_eq!(err_val["error"]["type"], "api_error");

        let partial_svc = Arc::new(MockService::new(|_, tx| {
            tokio::spawn(async move {
                let mut cfg = ToolParserConfig::new(ChatDialect::Qwen);
                cfg.stream_tools = false;
                cfg.tools = vec![caldera_codec::ToolDefinition {
                    name: "get_weather".to_string(),
                    description: None,
                    parameters: json!({"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}),
                }];
                let mut parser = StreamingToolParser::new(cfg);
                let usage = TokenUsage {
                    prompt_tokens: 10,
                    completion_tokens: 20,
                };
                for chunk in [
                    "<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}</tool_call>",
                    "<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Trunc",
                ] {
                    for ev in parser.push_text(chunk).events {
                        let _ = tx.send(GenerationEvent::from_parse_event(ev, usage)).await;
                    }
                }
                for ev in parser.finish() {
                    let _ = tx.send(GenerationEvent::from_parse_event(ev, usage)).await;
                }
            });
        }));

        let resp2 = build_router(partial_svc)
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/messages")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "model": "mistral-5-nano",
                            "max_tokens": 128,
                            "stream": true,
                            "messages": [{"role": "user", "content": "weather"}]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();

        let raw2 = String::from_utf8(
            resp2
                .into_body()
                .collect()
                .await
                .unwrap()
                .to_bytes()
                .to_vec(),
        )
        .unwrap();
        assert!(!raw2.contains("Trunc"));
        let frames2 = parse_sse_frames(&raw2);
        let names2: Vec<&str> = frames2
            .iter()
            .map(|(ev, _)| ev.as_deref().unwrap())
            .collect();
        assert_eq!(
            names2,
            vec![
                "message_start",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop",
            ]
        );
        let delta: Value = serde_json::from_str(&frames2[4].1).unwrap();
        assert_only_keys(&delta, &["type", "delta", "usage"]);
        assert_only_keys(&delta["delta"], &["stop_reason", "stop_sequence"]);
        assert_eq!(delta["delta"]["stop_reason"], "max_tokens");
    }

    #[tokio::test]
    async fn non_streaming_openai_and_anthropic_strict_wire_responses() {
        let svc = Arc::new(MockService::new(|_, tx| {
            tokio::spawn(async move {
                let _ = tx
                    .send(GenerationEvent::ThinkingDelta("plan".to_string()))
                    .await;
                let _ = tx
                    .send(GenerationEvent::TextDelta("Answer.".to_string()))
                    .await;
                let _ = tx
                    .send(GenerationEvent::Done(GenerationSummary {
                        stop: GenerationStop::Stop,
                        stop_sequence: None,
                        usage: TokenUsage {
                            prompt_tokens: 8,
                            completion_tokens: 4,
                        },
                        metrics: GenerationMetrics::default(),
                    }))
                    .await;
            });
        }));
        let app = build_router(svc);

        let oai = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "model": "mistral-5-nano",
                            "messages": [{"role": "user", "content": "hi"}]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(oai.status(), StatusCode::OK);
        let oai_val: Value =
            serde_json::from_slice(&oai.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_only_keys(
            &oai_val,
            &["id", "object", "created", "model", "choices", "usage"],
        );
        assert_only_keys(
            &oai_val["choices"][0],
            &["index", "message", "finish_reason"],
        );
        assert_only_keys(
            &oai_val["choices"][0]["message"],
            &["role", "content", "reasoning_content"],
        );
        assert_eq!(oai_val["choices"][0]["finish_reason"], "stop");
        assert_eq!(oai_val["choices"][0]["message"]["content"], "Answer.");
        assert_eq!(
            oai_val["choices"][0]["message"]["reasoning_content"],
            "plan"
        );

        let anth = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/messages")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "model": "mistral-5-nano",
                            "max_tokens": 64,
                            "thinking": {"type": "enabled", "budget_tokens": 32},
                            "messages": [{"role": "user", "content": "hi"}]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(anth.status(), StatusCode::OK);
        let anth_val: Value =
            serde_json::from_slice(&anth.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_only_keys(
            &anth_val,
            &[
                "id",
                "type",
                "role",
                "model",
                "content",
                "stop_reason",
                "stop_sequence",
                "usage",
            ],
        );
        assert_eq!(anth_val["stop_reason"], "end_turn");
        assert_eq!(anth_val["content"][0]["type"], "thinking");
        assert_eq!(anth_val["content"][1]["type"], "text");
    }

    #[tokio::test]
    async fn health_endpoint_reflects_loading_and_ready_states() {
        struct ToggleService {
            loaded: std::sync::atomic::AtomicBool,
            alias: Option<String>,
        }

        impl InferenceService for ToggleService {
            fn is_loaded(&self) -> bool {
                self.loaded.load(std::sync::atomic::Ordering::Acquire)
            }

            fn served_model_name(&self) -> Option<String> {
                self.alias.clone()
            }

            fn list_models(&self) -> Vec<ModelDescriptor> {
                if !self.is_loaded() {
                    return Vec::new();
                }
                vec![ModelDescriptor {
                    id: self
                        .alias
                        .clone()
                        .unwrap_or_else(|| "mistral-5-nano".to_string()),
                    created: 1_700_000_000,
                    owned_by: "caldera".to_string(),
                }]
            }

            fn telemetry(&self) -> TelemetryMetadata {
                TelemetryMetadata {
                    active_model: self
                        .alias
                        .clone()
                        .unwrap_or_else(|| "mistral-5-nano".to_string()),
                    ..TelemetryMetadata::default()
                }
            }

            fn swap_abl4(&self, _req: SwapAbl4Request) -> Result<ControlAck, ServerError> {
                Err(ServerError::ServiceUnavailable("loading".to_string()))
            }

            fn swap_lora(&self, _req: SwapLoraRequest) -> Result<ControlAck, ServerError> {
                Err(ServerError::ServiceUnavailable("loading".to_string()))
            }

            fn set_debug_taps(&self, _req: DebugTapConfig) -> Result<DebugTapStatus, ServerError> {
                Err(ServerError::ServiceUnavailable("loading".to_string()))
            }

            fn get_debug_taps(&self) -> DebugTapStatus {
                DebugTapStatus::default()
            }

            fn generate(&self, _req: GenerationRequest) -> Result<GenerationStream, ServerError> {
                if !self.is_loaded() {
                    return Err(ServerError::ServiceUnavailable(
                        "model is still loading".to_string(),
                    ));
                }
                let (tx, rx) = mpsc::channel(8);
                tokio::spawn(async move {
                    let _ = tx.send(GenerationEvent::TextDelta("ok".to_string())).await;
                    let _ = tx
                        .send(GenerationEvent::Done(GenerationSummary {
                            stop: GenerationStop::Stop,
                            stop_sequence: None,
                            usage: TokenUsage {
                                prompt_tokens: 4,
                                completion_tokens: 1,
                            },
                            metrics: GenerationMetrics::default(),
                        }))
                        .await;
                });
                Ok(rx)
            }
        }

        let svc = Arc::new(ToggleService {
            loaded: std::sync::atomic::AtomicBool::new(false),
            alias: Some("custom-alias".to_string()),
        });
        let app = build_router(Arc::clone(&svc));

        let resp_loading = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp_loading.status(), StatusCode::SERVICE_UNAVAILABLE);
        let loading_val: Value =
            serde_json::from_slice(&resp_loading.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        assert_eq!(loading_val, json!({"loaded": false}));

        let resp_gen_loading = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "model": "ignored-client-name",
                            "messages": [{"role": "user", "content": "hi"}]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp_gen_loading.status(), StatusCode::SERVICE_UNAVAILABLE);

        svc.loaded.store(true, std::sync::atomic::Ordering::Release);

        let resp_ready = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp_ready.status(), StatusCode::OK);
        let ready_val: Value =
            serde_json::from_slice(&resp_ready.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        assert_eq!(ready_val, json!({"loaded": true}));

        let resp_models = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp_models.status(), StatusCode::OK);
        let models_val: Value =
            serde_json::from_slice(&resp_models.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        assert_eq!(models_val["data"][0]["id"], "custom-alias");

        let resp_chat = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "model": "client-requested-name",
                            "messages": [{"role": "user", "content": "hi"}]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp_chat.status(), StatusCode::OK);
        let chat_val: Value =
            serde_json::from_slice(&resp_chat.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        assert_eq!(chat_val["model"], "custom-alias");
    }

    #[tokio::test]
    async fn openai_sse_streams_call_tags_verbatim_when_tools_empty() {
        let svc = Arc::new(MockService::new(|req, tx| {
            assert!(req.tools.is_empty());
            tokio::spawn(async move {
                let cfg = ToolParserConfig::new(ChatDialect::MistralTekken);
                let mut parser = StreamingToolParser::new(cfg);
                let usage = TokenUsage {
                    prompt_tokens: 10,
                    completion_tokens: 5,
                };
                for piece in ["Use ", "[CALL]", "foo() or ", "[TOOL_CALLS]", "bar"] {
                    let out = parser.push_text(piece);
                    for ev in out.events {
                        let _ = tx.send(GenerationEvent::from_parse_event(ev, usage)).await;
                    }
                }
                for ev in parser.finish() {
                    let _ = tx.send(GenerationEvent::from_parse_event(ev, usage)).await;
                }
                let _ = tx
                    .send(GenerationEvent::Done(GenerationSummary {
                        stop: GenerationStop::Stop,
                        stop_sequence: None,
                        usage,
                        metrics: GenerationMetrics::default(),
                    }))
                    .await;
            });
        }));
        let app = build_router(svc);
        let resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "model": "mistral-5-nano",
                            "stream": true,
                            "tools": [],
                            "messages": [{"role": "user", "content": "show call syntax"}]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body_bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let body = String::from_utf8(body_bytes.to_vec()).unwrap();
        let mut content = String::new();
        let mut saw_finish_stop = false;
        for line in body.lines() {
            let Some(data) = line.strip_prefix("data: ") else {
                continue;
            };
            if data == "[DONE]" {
                continue;
            }
            let v: Value = serde_json::from_str(data).unwrap();
            let choice = &v["choices"][0];
            assert!(choice["delta"]["tool_calls"].is_null());
            if let Some(c) = choice["delta"]["content"].as_str() {
                content.push_str(c);
            }
            if let Some(fr) = choice["finish_reason"].as_str() {
                assert_eq!(fr, "stop");
                saw_finish_stop = true;
            }
        }
        assert!(saw_finish_stop);
        assert_eq!(content, "Use [CALL]foo() or [TOOL_CALLS]bar");
    }

    struct AuxMockService;

    impl InferenceService for AuxMockService {
        fn list_models(&self) -> Vec<ModelDescriptor> {
            vec![
                ModelDescriptor {
                    id: "v5-small-retrieval".to_string(),
                    created: 1_700_000_000,
                    owned_by: "caldera".to_string(),
                },
                ModelDescriptor {
                    id: "qwen3-reranker-0.6b".to_string(),
                    created: 1_700_000_000,
                    owned_by: "caldera".to_string(),
                },
            ]
        }

        fn telemetry(&self) -> TelemetryMetadata {
            TelemetryMetadata {
                active_model: "v5-small-retrieval".to_string(),
                vram_used_mib: 0,
                vram_free_mib: 22_000,
                ram_pool_mib: 2_400,
                ..TelemetryMetadata::default()
            }
        }

        fn swap_abl4(&self, _req: SwapAbl4Request) -> Result<ControlAck, ServerError> {
            Err(ServerError::NotFound("no llm".to_string()))
        }

        fn swap_lora(&self, _req: SwapLoraRequest) -> Result<ControlAck, ServerError> {
            Err(ServerError::NotFound("no llm".to_string()))
        }

        fn set_debug_taps(&self, _req: DebugTapConfig) -> Result<DebugTapStatus, ServerError> {
            Err(ServerError::NotFound("no llm".to_string()))
        }

        fn get_debug_taps(&self) -> DebugTapStatus {
            DebugTapStatus::default()
        }

        fn generate(&self, _req: GenerationRequest) -> Result<GenerationStream, ServerError> {
            Err(ServerError::NotFound("no llm".to_string()))
        }

        fn embeddings(&self, req: EmbeddingsRequest) -> Result<EmbeddingsResponse, ServerError> {
            let dim = req.dimensions.unwrap_or(4).min(4);
            let data = if !req.token_inputs.is_empty() {
                req.token_inputs
                    .iter()
                    .enumerate()
                    .map(|(idx, toks)| EmbeddingItem {
                        index: idx,
                        embedding: vec![(toks.len() as f32) / 10.0; dim],
                    })
                    .collect()
            } else {
                req.inputs
                    .iter()
                    .enumerate()
                    .map(|(idx, s)| EmbeddingItem {
                        index: idx,
                        embedding: vec![(s.len() as f32) / 10.0; dim],
                    })
                    .collect()
            };
            Ok(EmbeddingsResponse {
                model: req
                    .model
                    .unwrap_or_else(|| "v5-small-retrieval".to_string()),
                data,
                prompt_tokens: 12,
                borrow_ms: 0.2,
                compute_ms: 19.5,
                total_ms: 20.1,
            })
        }

        fn rerank(&self, req: RerankRequest) -> Result<RerankResponse, ServerError> {
            let mut results: Vec<RerankResultItem> = req
                .documents
                .iter()
                .enumerate()
                .map(|(index, doc)| RerankResultItem {
                    index,
                    relevance_score: if doc.contains(&req.query) { 0.95 } else { 0.05 },
                })
                .collect();
            results.sort_by(|a, b| b.relevance_score.total_cmp(&a.relevance_score));
            if let Some(n) = req.top_n {
                results.truncate(n);
            }
            Ok(RerankResponse {
                model: req
                    .model
                    .unwrap_or_else(|| "qwen3-reranker-0.6b".to_string()),
                results,
                prompt_tokens: 64,
                borrow_ms: 0.2,
                compute_ms: 22.0,
                total_ms: 22.5,
            })
        }
    }

    #[tokio::test]
    async fn aux_endpoints_embeddings_and_rerank_routes_match_schemas() {
        let app = build_router(Arc::new(AuxMockService));

        let emb_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/embeddings")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({"input": ["hello", "world!"], "dimensions": 3}).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(emb_resp.status(), StatusCode::OK);
        let emb_val: Value =
            serde_json::from_slice(&emb_resp.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        assert_only_keys(&emb_val, &["object", "data", "model", "usage"]);
        assert_eq!(emb_val["object"], "list");
        assert_eq!(emb_val["data"].as_array().unwrap().len(), 2);
        assert_eq!(emb_val["data"][0]["object"], "embedding");
        assert_eq!(emb_val["data"][0]["index"], 0);
        assert_eq!(emb_val["data"][0]["embedding"].as_array().unwrap().len(), 3);
        assert_eq!(emb_val["usage"]["total_tokens"], 12);

        for uri in ["/v1/rerank", "/rerank"] {
            let rr_resp = app
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri(uri)
                        .header("content-type", "application/json")
                        .body(Body::from(
                            json!({
                                "query": "rust",
                                "documents": ["python guide", "rust compiler", {"text": "go tools"}],
                                "top_n": 2
                            })
                            .to_string(),
                        ))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(rr_resp.status(), StatusCode::OK);
            let rr_val: Value =
                serde_json::from_slice(&rr_resp.into_body().collect().await.unwrap().to_bytes())
                    .unwrap();
            assert_eq!(rr_val["object"], "list");
            let results = rr_val["results"].as_array().unwrap();
            assert_eq!(results.len(), 2);
            assert_eq!(results[0]["index"], 1);
            assert!(results[0]["relevance_score"].as_f64().unwrap() > 0.9);
        }

        let bad_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/embeddings")
                    .header("content-type", "application/json")
                    .body(Body::from(json!({"input": []}).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(bad_resp.status(), StatusCode::BAD_REQUEST);

        let unavail_app = build_router(Arc::new(MockService::new(|_, _| {})));
        let not_found = unavail_app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/rerank")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({"query": "a", "documents": ["b"]}).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(not_found.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn openai_and_anthropic_reasoning_effort_named_and_numeric_budgets() {
        for (raw, expected) in [
            ("none", Some("none")),
            ("low", Some("low")),
            ("medium", Some("medium")),
            ("high", Some("high")),
            ("xhigh", Some("xhigh")),
            ("max", Some("max")),
            ("0", Some("0")),
            ("1", Some("1")),
            ("50", Some("50")),
            ("75", Some("75")),
            ("100", Some("100")),
            ("  ", None),
        ] {
            assert_eq!(
                normalize_and_validate_reasoning_effort(raw)
                    .unwrap()
                    .as_deref(),
                expected
            );
        }
        assert!(normalize_and_validate_reasoning_effort("101").is_err());
        assert!(normalize_and_validate_reasoning_effort("-5").is_err());
        assert!(normalize_and_validate_reasoning_effort("extreme").is_err());

        type CapturedEfforts = Arc<Mutex<Vec<(Option<String>, bool)>>>;
        let captured: CapturedEfforts = Arc::new(Mutex::new(Vec::new()));
        let cap_c = Arc::clone(&captured);
        let svc = Arc::new(MockService::new(move |req, tx| {
            cap_c
                .lock()
                .unwrap()
                .push((req.reasoning_effort.clone(), req.enable_thinking));
            let _ = tx.blocking_send(GenerationEvent::TextDelta("ok".to_string()));
            let _ = tx.blocking_send(GenerationEvent::Done(GenerationSummary {
                stop: GenerationStop::Stop,
                stop_sequence: None,
                usage: TokenUsage {
                    prompt_tokens: 4,
                    completion_tokens: 1,
                },
                metrics: GenerationMetrics::default(),
            }));
        }));
        let app = build_router(svc);

        for (effort_val, exp_str, exp_think) in [
            (json!("0"), "0", false),
            (json!("none"), "none", false),
            (json!("low"), "low", true),
            (json!("medium"), "medium", true),
            (json!("high"), "high", true),
            (json!("xhigh"), "xhigh", true),
            (json!("max"), "max", true),
            (json!("50"), "50", true),
            (json!("100"), "100", true),
            (json!(62), "62", true),
        ] {
            let resp = app
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/chat/completions")
                        .header("content-type", "application/json")
                        .body(Body::from(
                            json!({
                                "model": "deepseek-v41",
                                "messages": [{"role": "user", "content": "hi"}],
                                "reasoning_effort": effort_val,
                            })
                            .to_string(),
                        ))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
            let last = captured.lock().unwrap().last().cloned().unwrap();
            assert_eq!(last.0.as_deref(), Some(exp_str));
            assert_eq!(last.1, exp_think);
        }

        for bad in [json!("101"), json!("bogus"), json!(-1)] {
            let resp = app
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/chat/completions")
                        .header("content-type", "application/json")
                        .body(Body::from(
                            json!({
                                "model": "deepseek-v41",
                                "messages": [{"role": "user", "content": "hi"}],
                                "reasoning_effort": bad,
                            })
                            .to_string(),
                        ))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        }

        for (effort_val, exp_str) in [
            (json!("0"), "0"),
            (json!("75"), "75"),
            (json!("100"), "100"),
            (json!("xhigh"), "xhigh"),
            (json!(42), "42"),
        ] {
            let resp = app
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/messages")
                        .header("content-type", "application/json")
                        .body(Body::from(
                            json!({
                                "model": "deepseek-v41",
                                "max_tokens": 32,
                                "thinking": {"type": "adaptive"},
                                "output_config": {"effort": effort_val},
                                "messages": [{"role": "user", "content": "hi"}],
                            })
                            .to_string(),
                        ))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
            let last = captured.lock().unwrap().last().cloned().unwrap();
            assert_eq!(last.0.as_deref(), Some(exp_str));
            assert!(last.1);
        }

        let bad_anth = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/messages")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "model": "deepseek-v41",
                            "max_tokens": 32,
                            "thinking": {"type": "adaptive"},
                            "output_config": {"effort": "150"},
                            "messages": [{"role": "user", "content": "hi"}],
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(bad_anth.status(), StatusCode::BAD_REQUEST);

        let dsml_svc = Arc::new(MockService::new(|req, tx| {
            let mut pcfg = ToolParserConfig::new(ChatDialect::DeepSeekV41);
            pcfg.tools = req.tools.clone();
            pcfg.stream_tools = false;
            let mut parser = StreamingToolParser::new(pcfg);
            let chunks = [
                "<think>plan</think>",
                "<\u{ff5c}DSML\u{ff5c} calls>\n",
                "<\u{ff5c}DSML\u{ff5c} invoke name=\"get_weather\">\n",
                "<\u{ff5c}DSML\u{ff5c} parameter name=\"city\" string=\"true\">Paris</\u{ff5c}DSML\u{ff5c} parameter>\n",
                "</\u{ff5c}DSML\u{ff5c} invoke>\n",
                "</\u{ff5c}DSML\u{ff5c} calls>",
            ];
            let usage = TokenUsage {
                prompt_tokens: 10,
                completion_tokens: 6,
            };
            for (i, ch) in chunks.iter().enumerate() {
                let out = parser.observe_token(i as u32 + 1, 0.99, ch);
                for ev in out.events {
                    let _ = tx.blocking_send(GenerationEvent::from_parse_event(ev, usage));
                }
            }
            for ev in parser.finish() {
                let _ = tx.blocking_send(GenerationEvent::from_parse_event(ev, usage));
            }
            let _ = tx.blocking_send(GenerationEvent::Done(GenerationSummary {
                stop: GenerationStop::ToolCalls,
                stop_sequence: None,
                usage,
                metrics: GenerationMetrics::default(),
            }));
        }));
        let dsml_app = build_router(dsml_svc);
        let resp = dsml_app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "model": "deepseek-v41",
                            "reasoning_effort": "62",
                            "messages": [{"role": "user", "content": "weather"}],
                            "tools": [{
                                "type": "function",
                                "function": {
                                    "name": "get_weather",
                                    "parameters": {
                                        "type": "object",
                                        "properties": {"city": {"type": "string"}},
                                        "required": ["city"]
                                    }
                                }
                            }]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body: Value =
            serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(body["choices"][0]["message"]["reasoning_content"], "plan");
        assert_eq!(
            body["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
            "get_weather"
        );
        let args: Value = serde_json::from_str(
            body["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(args["city"], "Paris");
    }

    fn decode_chunked_if_needed(raw: &str) -> String {
        let mut out = String::new();
        let mut rest = raw;
        while let Some((size_line, after)) = rest.split_once("\r\n") {
            let trimmed = size_line.trim();
            let Ok(len) = usize::from_str_radix(trimmed, 16) else {
                return raw.to_string();
            };
            if len == 0 {
                break;
            }
            if after.len() < len {
                out.push_str(after);
                break;
            }
            out.push_str(&after[..len]);
            rest = after[len..].strip_prefix("\r\n").unwrap_or(&after[len..]);
        }
        if out.is_empty() { raw.to_string() } else { out }
    }
}
