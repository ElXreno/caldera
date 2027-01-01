use crate::router::AppState;
use crate::service::{
    CompletedToolCall, GenerationMetrics, GpuSchedulerTelemetry, HardwareMemoryState,
    HostMemoryBrokerTelemetry, InferenceService, ModelRuntimeState, SlotState, TokenUsage,
    VramBrokerTelemetry,
};
use crate::{ServerError, TelemetryMetadata, resolve_request_id, with_request_id};
use axum::Json;
use axum::extract::{Path as AxumPath, RawQuery, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use caldera_codec::{
    ToolDefinition, decode_base64, format_image_placeholder, summarize_data_uri_image,
};
use serde::Serialize;
use serde_json::{Map, Value, json};
use std::collections::{HashMap, VecDeque};
use std::convert::Infallible;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::{broadcast, mpsc};
use tokio_stream::wrappers::ReceiverStream;

pub const MAX_MONITOR_REQUESTS: usize = 100;
pub const MAX_MONITOR_FIELD_BYTES: usize = 128 * 1024;
const MAX_MONITOR_LOGS: usize = 500;
const MAX_SPARK_POINTS: usize = 60;
const BROADCAST_CAP: usize = 512;

const EMBED_INDEX_HTML: &str = include_str!("../web/index.html");
const EMBED_APP_CSS: &str = include_str!("../web/app.css");
const EMBED_APP_JS: &str = include_str!("../web/app.js");
const EMBED_MONITOR_JS: &str = include_str!("../web/monitor.js");

fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

pub fn cap_field_bytes(dst: &mut String, addition: &str, max_bytes: usize) {
    if addition.is_empty() || dst.len() >= max_bytes {
        return;
    }
    let suffix = "\n...[truncated]";
    if dst.len() + addition.len() <= max_bytes {
        dst.push_str(addition);
        return;
    }
    let budget = max_bytes
        .saturating_sub(dst.len())
        .saturating_sub(suffix.len());
    if budget > 0 {
        let mut cut = budget.min(addition.len());
        while cut > 0 && !addition.is_char_boundary(cut) {
            cut -= 1;
        }
        dst.push_str(&addition[..cut]);
    }
    if !dst.ends_with(suffix) {
        dst.push_str(suffix);
    }
}

pub fn sanitize_str_data_uris(input: &str) -> String {
    if !input.contains("data:image/") {
        return input.to_string();
    }
    let mut out = String::with_capacity(input.len().min(4096));
    let mut cursor = input;
    while let Some(pos) = cursor.find("data:image/") {
        out.push_str(&cursor[..pos]);
        let rest = &cursor[pos..];
        let end = rest
            .find(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | ')' | ']'))
            .unwrap_or(rest.len());
        let candidate = &rest[..end];
        if candidate.contains(";base64,") {
            out.push_str(&summarize_data_uri_image(candidate));
        } else {
            out.push_str(candidate);
        }
        cursor = &rest[end..];
    }
    out.push_str(cursor);
    out
}

pub fn sanitize_json_for_monitor(value: &Value) -> Value {
    match value {
        Value::String(s) => Value::String(sanitize_str_data_uris(s)),
        Value::Array(arr) => Value::Array(arr.iter().map(sanitize_json_for_monitor).collect()),
        Value::Object(map) => {
            if map.get("type").and_then(Value::as_str) == Some("base64")
                && let Some(data) = map.get("data").and_then(Value::as_str)
                && let Some(media) = map.get("media_type").and_then(Value::as_str)
                && media.to_ascii_lowercase().starts_with("image/")
            {
                let placeholder = match decode_base64(data) {
                    Ok(bytes) => format_image_placeholder(&bytes, Some(media)),
                    Err(_) => summarize_data_uri_image(&format!("data:{media};base64,{data}")),
                };
                let mut out = Map::new();
                out.insert("type".to_string(), Value::String("base64".to_string()));
                out.insert("media_type".to_string(), Value::String(media.to_string()));
                out.insert("data".to_string(), Value::String(placeholder));
                return Value::Object(out);
            }
            let mut out = Map::with_capacity(map.len());
            for (k, v) in map {
                out.insert(k.clone(), sanitize_json_for_monitor(v));
            }
            Value::Object(out)
        }
        other => other.clone(),
    }
}

pub fn summarize_offered_tools(tools: &[ToolDefinition]) -> Vec<ToolSchemaSummary> {
    tools
        .iter()
        .map(|t| {
            let props = t
                .parameters
                .get("properties")
                .and_then(Value::as_object)
                .map(|m| m.keys().cloned().collect::<Vec<_>>())
                .unwrap_or_default();
            let required = t
                .parameters
                .get("required")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .map(ToOwned::to_owned)
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default();
            let mut desc = t.description.clone().unwrap_or_default();
            if desc.len() > 256 {
                let mut cut = 256;
                while cut > 0 && !desc.is_char_boundary(cut) {
                    cut -= 1;
                }
                desc.truncate(cut);
                desc.push_str("...");
            }
            ToolSchemaSummary {
                name: t.name.clone(),
                description: desc,
                properties: props,
                required,
            }
        })
        .collect()
}

#[derive(Debug, Clone, Serialize)]
pub struct ToolSchemaSummary {
    pub name: String,
    pub description: String,
    pub properties: Vec<String>,
    pub required: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct MonitoredToolCall {
    pub index: usize,
    pub id: String,
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct RequestTimings {
    pub ttft_ms: f64,
    pub prefill_done: u32,
    pub prefill_total: u32,
    pub prefill_tok_s: f64,
    pub decode_tok_s: f64,
    pub win_tok_s: f64,
    pub avg_tok_s: f64,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub cached_tok: u32,
    pub expert_hit_pct: f32,
    pub mtp_acc: f64,
    pub batch: usize,
    pub finish_reason: Option<String>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct MonitoredRequest {
    pub id: String,
    pub method: String,
    pub path: String,
    pub model: String,
    pub stream: bool,
    pub status: String,
    pub http_status: u16,
    pub started_at_ms: u64,
    pub finished_at_ms: Option<u64>,
    pub duration_ms: f64,
    pub input: Value,
    pub offered_tools: Vec<ToolSchemaSummary>,
    pub output: String,
    pub reasoning: String,
    pub tool_calls: Vec<MonitoredToolCall>,
    pub raw_response: String,
    pub timings: RequestTimings,
}

#[derive(Debug, Clone, Serialize)]
pub struct MonitoredRequestSummary {
    pub id: String,
    pub method: String,
    pub path: String,
    pub model: String,
    pub stream: bool,
    pub status: String,
    pub http_status: u16,
    pub started_at_ms: u64,
    pub duration_ms: f64,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub decode_tok_s: f64,
    pub win_tok_s: f64,
    pub finish_reason: Option<String>,
    pub error: Option<String>,
}

impl MonitoredRequest {
    fn summary(&self) -> MonitoredRequestSummary {
        MonitoredRequestSummary {
            id: self.id.clone(),
            method: self.method.clone(),
            path: self.path.clone(),
            model: self.model.clone(),
            stream: self.stream,
            status: self.status.clone(),
            http_status: self.http_status,
            started_at_ms: self.started_at_ms,
            duration_ms: self.duration_ms,
            prompt_tokens: self.timings.prompt_tokens,
            completion_tokens: self.timings.completion_tokens,
            decode_tok_s: self.timings.decode_tok_s,
            win_tok_s: self.timings.win_tok_s,
            finish_reason: self.timings.finish_reason.clone(),
            error: self.timings.error.clone(),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct LogEntry {
    pub ts_ms: u64,
    pub level: String,
    pub target: String,
    pub message: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct SparkPoint {
    pub ts_ms: u64,
    pub decode_tok_s: f64,
    pub prefill_tok_s: f64,
    pub expert_hit_pct: f32,
    pub vram_used_mib: u64,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct MonitorStats {
    pub total_requests: u64,
    pub active_requests: usize,
    pub error_requests: u64,
    pub cancelled_requests: u64,
    pub total_prompt_tokens: u64,
    pub total_cached_tokens: u64,
    pub total_completion_tokens: u64,
    pub avg_ttft_ms: f64,
    pub avg_decode_tok_s: f64,
    pub avg_prefill_tok_s: f64,
}

#[derive(Debug, Clone)]
pub struct UiSseEvent {
    pub event: &'static str,
    pub data: String,
}

struct ActiveRuntime {
    started_at: Instant,
    first_token_at: Option<Instant>,
    recent_ticks: VecDeque<Instant>,
    output_chunks: u32,
    prefill_tok_s: f64,
    tool_args: String,
    cancel: Arc<AtomicBool>,
}

struct MonitorInner {
    requests: VecDeque<MonitoredRequest>,
    active_rt: HashMap<String, ActiveRuntime>,
    logs: VecDeque<LogEntry>,
    spark_history: VecDeque<SparkPoint>,
    last_spark_at: Option<Instant>,
    total_requests: u64,
    error_requests: u64,
    cancelled_requests: u64,
    total_prompt_tokens: u64,
    total_cached_tokens: u64,
    total_completion_tokens: u64,
    ttft_sum_ms: f64,
    ttft_samples: u64,
    dec_sum: f64,
    dec_samples: u64,
    pre_sum: f64,
    pre_samples: u64,
    last_prefill_done: u32,
    last_prefill_total: u32,
    last_prefill_cached: u32,
    last_prefill_tok_s: f64,
}

impl MonitorInner {
    fn new() -> Self {
        Self {
            requests: VecDeque::with_capacity(MAX_MONITOR_REQUESTS),
            active_rt: HashMap::new(),
            logs: VecDeque::with_capacity(MAX_MONITOR_LOGS),
            spark_history: VecDeque::with_capacity(MAX_SPARK_POINTS),
            last_spark_at: None,
            total_requests: 0,
            error_requests: 0,
            cancelled_requests: 0,
            total_prompt_tokens: 0,
            total_cached_tokens: 0,
            total_completion_tokens: 0,
            ttft_sum_ms: 0.0,
            ttft_samples: 0,
            dec_sum: 0.0,
            dec_samples: 0,
            pre_sum: 0.0,
            pre_samples: 0,
            last_prefill_done: 0,
            last_prefill_total: 0,
            last_prefill_cached: 0,
            last_prefill_tok_s: 0.0,
        }
    }

    fn find_mut(&mut self, id: &str) -> Option<&mut MonitoredRequest> {
        self.requests.iter_mut().find(|r| r.id == id)
    }

    fn evict_if_full(&mut self) {
        while self.requests.len() >= MAX_MONITOR_REQUESTS {
            if let Some(pos) = self.requests.iter().rposition(|r| r.status != "active") {
                self.requests.remove(pos);
            } else {
                self.requests.pop_back();
            }
        }
    }

    fn current_decode_tok_s(&self) -> f64 {
        let now = Instant::now();
        let mut total = 0.0f64;
        for rt in self.active_rt.values() {
            let count = rt
                .recent_ticks
                .iter()
                .filter(|t| now.saturating_duration_since(**t) <= Duration::from_secs(1))
                .count();
            if count > 0 {
                total += count as f64;
            }
        }
        total
    }

    fn current_prefill_tok_s(&self) -> f64 {
        let mut total = 0.0f64;
        for rt in self.active_rt.values() {
            if rt.first_token_at.is_none() && rt.prefill_tok_s > 0.0 {
                total += rt.prefill_tok_s;
            }
        }
        total
    }

    fn stats(&self) -> MonitorStats {
        MonitorStats {
            total_requests: self.total_requests,
            active_requests: self.active_rt.len(),
            error_requests: self.error_requests,
            cancelled_requests: self.cancelled_requests,
            total_prompt_tokens: self.total_prompt_tokens,
            total_cached_tokens: self.total_cached_tokens,
            total_completion_tokens: self.total_completion_tokens,
            avg_ttft_ms: if self.ttft_samples > 0 {
                self.ttft_sum_ms / self.ttft_samples as f64
            } else {
                0.0
            },
            avg_decode_tok_s: if self.dec_samples > 0 {
                self.dec_sum / self.dec_samples as f64
            } else {
                0.0
            },
            avg_prefill_tok_s: if self.pre_samples > 0 {
                self.pre_sum / self.pre_samples as f64
            } else {
                0.0
            },
        }
    }
}

pub struct ApiMonitor {
    enabled: bool,
    started_at: Instant,
    inner: Mutex<MonitorInner>,
    tx: broadcast::Sender<UiSseEvent>,
}

impl ApiMonitor {
    pub fn new(enabled: bool) -> Self {
        let (tx, _) = broadcast::channel(BROADCAST_CAP);
        Self {
            enabled,
            started_at: Instant::now(),
            inner: Mutex::new(MonitorInner::new()),
            tx,
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub fn uptime_secs(&self) -> u64 {
        self.started_at.elapsed().as_secs()
    }

    pub fn subscribe(&self) -> broadcast::Receiver<UiSseEvent> {
        self.tx.subscribe()
    }

    fn emit(&self, event: &'static str, payload: Value) {
        if self.tx.receiver_count() == 0 {
            return;
        }
        if let Ok(data) = serde_json::to_string(&payload) {
            let _ = self.tx.send(UiSseEvent { event, data });
        }
    }

    pub fn push_log(&self, level: &str, target: &str, message: &str) {
        let entry = LogEntry {
            ts_ms: now_epoch_ms(),
            level: level.to_string(),
            target: target.to_string(),
            message: message.to_string(),
        };
        {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if inner.logs.len() >= MAX_MONITOR_LOGS {
                inner.logs.pop_front();
            }
            inner.logs.push_back(entry.clone());
        }
        self.emit("log", json!(entry));
    }

    #[allow(clippy::too_many_arguments)]
    pub fn start_request(
        &self,
        id: String,
        method: &str,
        path: &str,
        model: String,
        stream: bool,
        input: Value,
        offered_tools: Vec<ToolSchemaSummary>,
        cancel: Arc<AtomicBool>,
    ) {
        let started_at_ms = now_epoch_ms();
        let tools_count = offered_tools.len();
        let sanitized_input = if self.enabled {
            cap_json_value(sanitize_json_for_monitor(&input), MAX_MONITOR_FIELD_BYTES)
        } else {
            Value::Null
        };

        {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.total_requests = inner.total_requests.saturating_add(1);
            inner.active_rt.insert(
                id.clone(),
                ActiveRuntime {
                    started_at: Instant::now(),
                    first_token_at: None,
                    recent_ticks: VecDeque::with_capacity(64),
                    output_chunks: 0,
                    prefill_tok_s: 0.0,
                    tool_args: String::new(),
                    cancel,
                },
            );
            if self.enabled {
                inner.evict_if_full();
                inner.requests.push_front(MonitoredRequest {
                    id: id.clone(),
                    method: method.to_string(),
                    path: path.to_string(),
                    model: model.clone(),
                    stream,
                    status: "active".to_string(),
                    http_status: 200,
                    started_at_ms,
                    finished_at_ms: None,
                    duration_ms: 0.0,
                    input: sanitized_input,
                    offered_tools,
                    output: String::new(),
                    reasoning: String::new(),
                    tool_calls: Vec::new(),
                    raw_response: String::new(),
                    timings: RequestTimings {
                        batch: 1,
                        ..RequestTimings::default()
                    },
                });
            }
        }

        self.emit(
            "request_start",
            json!({
                "id": id,
                "method": method,
                "path": path,
                "model": model,
                "stream": stream,
                "started_at_ms": started_at_ms,
                "tools_count": tools_count,
            }),
        );
    }

    pub fn record_prompt_usage(&self, id: &str, prompt_tokens: u32) {
        self.record_prompt_usage_with_cache(id, prompt_tokens, 0);
    }

    pub fn record_prompt_usage_with_cache(&self, id: &str, prompt_tokens: u32, cached_tokens: u32) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let cached = cached_tokens.min(prompt_tokens);
        let uncached = prompt_tokens.saturating_sub(cached);
        if cached > 0 {
            inner.last_prefill_cached = cached;
        }
        if let Some(req) = inner.find_mut(id) {
            req.timings.prompt_tokens = prompt_tokens;
            req.timings.cached_tok = cached;
            if req.timings.prefill_total == 0 {
                req.timings.prefill_total = uncached;
                req.timings.prefill_done = uncached;
            }
        }
    }

    pub fn record_prefill_progress(&self, id: &str, done: u32, total: u32, tok_s: f64) {
        let agg_tok_s = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(rt) = inner.active_rt.get_mut(id)
                && rt.first_token_at.is_none()
            {
                rt.prefill_tok_s = tok_s;
            }
            inner.last_prefill_done = done;
            inner.last_prefill_total = total;
            if tok_s > 0.0 {
                inner.last_prefill_tok_s = tok_s;
            }
            if let Some(req) = inner.find_mut(id) {
                req.timings.prefill_done = done;
                req.timings.prefill_total = total;
                req.timings.prefill_tok_s = tok_s;
            }
            inner.current_prefill_tok_s()
        };
        self.emit(
            "prefill_progress",
            json!({
                "id": id,
                "done": done,
                "total": total,
                "tok_s": tok_s,
                "aggregate_tok_s": agg_tok_s,
            }),
        );
    }

    pub fn record_text_delta(&self, id: &str, kind: &str, delta: &str) {
        if delta.is_empty() {
            return;
        }
        let now = Instant::now();
        let (win_tok_s, avg_tok_s, agg_tok_s, out_tok) = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let mut ttft_ms = None;
            let (win, avg, cnt) = if let Some(rt) = inner.active_rt.get_mut(id) {
                if rt.first_token_at.is_none() {
                    rt.first_token_at = Some(now);
                    rt.prefill_tok_s = 0.0;
                    ttft_ms =
                        Some(now.saturating_duration_since(rt.started_at).as_secs_f64() * 1e3);
                }
                rt.output_chunks = rt.output_chunks.saturating_add(1);
                rt.recent_ticks.push_back(now);
                while let Some(&front) = rt.recent_ticks.front() {
                    if now.saturating_duration_since(front) > Duration::from_secs(1) {
                        rt.recent_ticks.pop_front();
                    } else {
                        break;
                    }
                }
                let win = rt.recent_ticks.len() as f64;
                let elapsed = rt
                    .first_token_at
                    .map(|t0| now.saturating_duration_since(t0).as_secs_f64())
                    .unwrap_or(0.0);
                let avg = if elapsed > 0.001 {
                    rt.output_chunks as f64 / elapsed
                } else {
                    win
                };
                (win, avg, rt.output_chunks)
            } else {
                (0.0, 0.0, 0)
            };

            if self.enabled
                && let Some(req) = inner.find_mut(id)
            {
                if let Some(ttft) = ttft_ms {
                    req.timings.ttft_ms = ttft;
                }
                req.timings.win_tok_s = win;
                req.timings.avg_tok_s = avg;
                req.timings.decode_tok_s = avg;
                req.timings.completion_tokens = cnt;
                if kind == "reasoning" {
                    cap_field_bytes(&mut req.reasoning, delta, MAX_MONITOR_FIELD_BYTES);
                } else {
                    cap_field_bytes(&mut req.output, delta, MAX_MONITOR_FIELD_BYTES);
                }
            }
            let agg = inner.current_decode_tok_s();
            (win, avg, agg, cnt)
        };

        if self.enabled {
            self.emit(
                "request_delta",
                json!({
                    "id": id,
                    "kind": kind,
                    "text": delta,
                    "win_tok_s": win_tok_s,
                    "avg_tok_s": avg_tok_s,
                    "aggregate_tok_s": agg_tok_s,
                    "output_tokens": out_tok,
                }),
            );
        }
    }

    pub fn record_tool_delta(&self, id: &str, delta: &str) {
        if delta.is_empty() {
            return;
        }
        self.record_decode_tick(id, delta);
    }

    pub fn record_decode_tick(&self, id: &str, tool_preview: &str) {
        let now = Instant::now();
        let (win_tok_s, avg_tok_s, agg_tok_s, out_tok) = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let mut ttft_ms = None;
            let (win, avg, cnt) = if let Some(rt) = inner.active_rt.get_mut(id) {
                if rt.first_token_at.is_none() {
                    rt.first_token_at = Some(now);
                    rt.prefill_tok_s = 0.0;
                    ttft_ms =
                        Some(now.saturating_duration_since(rt.started_at).as_secs_f64() * 1e3);
                }
                rt.output_chunks = rt.output_chunks.saturating_add(1);
                rt.recent_ticks.push_back(now);
                while let Some(&front) = rt.recent_ticks.front() {
                    if now.saturating_duration_since(front) > Duration::from_secs(1) {
                        rt.recent_ticks.pop_front();
                    } else {
                        break;
                    }
                }
                if !tool_preview.is_empty() {
                    cap_field_bytes(&mut rt.tool_args, tool_preview, MAX_MONITOR_FIELD_BYTES);
                }
                let win = rt.recent_ticks.len() as f64;
                let elapsed = rt
                    .first_token_at
                    .map(|t0| now.saturating_duration_since(t0).as_secs_f64())
                    .unwrap_or(0.0);
                let avg = if elapsed > 0.001 {
                    rt.output_chunks as f64 / elapsed
                } else {
                    win
                };
                (win, avg, rt.output_chunks)
            } else {
                (0.0, 0.0, 0)
            };

            if self.enabled
                && let Some(req) = inner.find_mut(id)
            {
                if let Some(ttft) = ttft_ms {
                    req.timings.ttft_ms = ttft;
                }
                req.timings.win_tok_s = win;
                req.timings.avg_tok_s = avg;
                req.timings.decode_tok_s = avg;
                req.timings.completion_tokens = cnt;
            }
            let agg = inner.current_decode_tok_s();
            (win, avg, agg, cnt)
        };

        if self.enabled {
            let kind = if tool_preview.is_empty() {
                "tick"
            } else {
                "tool_args"
            };
            self.emit(
                "request_delta",
                json!({
                    "id": id,
                    "kind": kind,
                    "text": tool_preview,
                    "win_tok_s": win_tok_s,
                    "avg_tok_s": avg_tok_s,
                    "aggregate_tok_s": agg_tok_s,
                    "output_tokens": out_tok,
                }),
            );
        }
    }

    pub fn record_tool_call(&self, id: &str, tc: &CompletedToolCall) {
        let mut args = serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".to_string());
        if args.len() > MAX_MONITOR_FIELD_BYTES {
            let mut capped = String::new();
            cap_field_bytes(&mut capped, &args, MAX_MONITOR_FIELD_BYTES);
            args = capped;
        }
        let item = MonitoredToolCall {
            index: tc.index,
            id: tc.id.clone(),
            name: tc.name.clone(),
            arguments: args,
        };
        let now = Instant::now();
        let (win_tok_s, avg_tok_s, agg_tok_s, out_tok) = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let (win, avg, cnt) = if let Some(rt) = inner.active_rt.get_mut(id) {
                while let Some(&front) = rt.recent_ticks.front() {
                    if now.saturating_duration_since(front) > Duration::from_secs(1) {
                        rt.recent_ticks.pop_front();
                    } else {
                        break;
                    }
                }
                let win = rt.recent_ticks.len() as f64;
                let elapsed = rt
                    .first_token_at
                    .map(|t0| now.saturating_duration_since(t0).as_secs_f64())
                    .unwrap_or(0.0);
                let avg = if elapsed > 0.001 {
                    rt.output_chunks as f64 / elapsed
                } else {
                    win
                };
                (win, avg, rt.output_chunks)
            } else {
                (0.0, 0.0, 0)
            };
            if self.enabled
                && let Some(req) = inner.find_mut(id)
            {
                req.timings.win_tok_s = win;
                req.timings.avg_tok_s = avg;
                req.timings.decode_tok_s = avg;
                req.timings.completion_tokens = cnt;
                if let Some(existing) = req.tool_calls.iter_mut().find(|c| c.id == item.id) {
                    *existing = item.clone();
                } else {
                    req.tool_calls.push(item.clone());
                }
            }
            let agg = inner.current_decode_tok_s();
            (win, avg, agg, cnt)
        };
        if self.enabled {
            self.emit(
                "request_delta",
                json!({
                    "id": id,
                    "kind": "tool_call",
                    "tool_call": item,
                    "win_tok_s": win_tok_s,
                    "avg_tok_s": avg_tok_s,
                    "aggregate_tok_s": agg_tok_s,
                    "output_tokens": out_tok,
                }),
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn finish_request(
        &self,
        id: &str,
        status: &str,
        http_status: u16,
        usage: TokenUsage,
        metrics: GenerationMetrics,
        finish_reason: Option<&str>,
        error: Option<&str>,
        raw_response: Option<&str>,
    ) {
        let finished_at_ms = now_epoch_ms();
        let (duration_ms, timings_out) = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let rt = inner.active_rt.remove(id);
            let duration_ms = rt
                .as_ref()
                .map(|r| r.started_at.elapsed().as_secs_f64() * 1e3)
                .unwrap_or(0.0);

            if status == "error" {
                inner.error_requests = inner.error_requests.saturating_add(1);
            } else if status == "cancelled" {
                inner.cancelled_requests = inner.cancelled_requests.saturating_add(1);
            }
            inner.total_prompt_tokens = inner
                .total_prompt_tokens
                .saturating_add(usage.prompt_tokens as u64);
            inner.total_cached_tokens = inner
                .total_cached_tokens
                .saturating_add(metrics.cached_tokens as u64);
            inner.total_completion_tokens = inner
                .total_completion_tokens
                .saturating_add(usage.completion_tokens as u64);

            let mtp_acc = if metrics.mtp_drafts > 0 {
                (metrics.mtp_accepted as f64) / (metrics.mtp_drafts as f64)
            } else {
                0.0
            };

            let ttft_ms = if metrics.ttft_ms > 0.0 {
                metrics.ttft_ms
            } else {
                rt.as_ref()
                    .and_then(|r| {
                        r.first_token_at.map(|t1| {
                            t1.saturating_duration_since(r.started_at).as_secs_f64() * 1e3
                        })
                    })
                    .unwrap_or(0.0)
            };
            if ttft_ms > 0.0 {
                inner.ttft_sum_ms += ttft_ms;
                inner.ttft_samples = inner.ttft_samples.saturating_add(1);
            }
            let decode_tok_s = if metrics.dec_tok_s > 0.0 {
                metrics.dec_tok_s
            } else if duration_ms > 0.0 && usage.completion_tokens > 0 {
                usage.completion_tokens as f64 / (duration_ms / 1e3)
            } else {
                0.0
            };
            if decode_tok_s > 0.0 {
                inner.dec_sum += decode_tok_s;
                inner.dec_samples = inner.dec_samples.saturating_add(1);
            }
            let uncached_prompt_tokens = usage.prompt_tokens.saturating_sub(metrics.cached_tokens);
            let prev_prefill = inner
                .find_mut(id)
                .map(|r| {
                    (
                        r.timings.prefill_done,
                        r.timings.prefill_total,
                        r.timings.prefill_tok_s,
                    )
                })
                .unwrap_or((0, 0, 0.0));
            let prefill_tok_s = if uncached_prompt_tokens == 0 {
                0.0
            } else if prev_prefill.2 > 0.0 && prev_prefill.1 == uncached_prompt_tokens {
                prev_prefill.2
            } else if ttft_ms > 0.0 {
                uncached_prompt_tokens as f64 / (ttft_ms / 1e3)
            } else {
                0.0
            };
            if prefill_tok_s > 0.0 {
                inner.last_prefill_tok_s = prefill_tok_s;
                inner.last_prefill_done = uncached_prompt_tokens;
                inner.last_prefill_total = uncached_prompt_tokens;
                inner.last_prefill_cached = metrics.cached_tokens;
                inner.pre_sum += prefill_tok_s;
                inner.pre_samples = inner.pre_samples.saturating_add(1);
            } else if usage.prompt_tokens > 0 && metrics.cached_tokens > 0 {
                inner.last_prefill_done = 0;
                inner.last_prefill_total = 0;
                inner.last_prefill_cached = metrics.cached_tokens;
            }

            let timings = RequestTimings {
                ttft_ms,
                prefill_done: uncached_prompt_tokens,
                prefill_total: uncached_prompt_tokens,
                prefill_tok_s,
                decode_tok_s,
                win_tok_s: decode_tok_s,
                avg_tok_s: decode_tok_s,
                prompt_tokens: usage.prompt_tokens,
                completion_tokens: usage.completion_tokens,
                cached_tok: metrics.cached_tokens,
                expert_hit_pct: metrics.expert_hit_pct,
                mtp_acc,
                batch: metrics.batch_size.max(1),
                finish_reason: finish_reason.map(ToOwned::to_owned),
                error: error.map(ToOwned::to_owned),
            };

            if self.enabled
                && let Some(req) = inner.find_mut(id)
            {
                req.status = status.to_string();
                req.http_status = http_status;
                req.finished_at_ms = Some(finished_at_ms);
                req.duration_ms = duration_ms;
                req.timings = timings.clone();
                if let Some(raw) = raw_response {
                    cap_field_bytes(&mut req.raw_response, raw, MAX_MONITOR_FIELD_BYTES);
                }
            }
            (duration_ms, timings)
        };

        self.emit(
            "request_finish",
            json!({
                "id": id,
                "status": status,
                "http_status": http_status,
                "duration_ms": duration_ms,
                "finish_reason": finish_reason,
                "error": error,
                "timings": timings_out,
                "usage": usage,
            }),
        );
    }

    pub fn cancel_request(&self, id: &str) -> bool {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(rt) = inner.active_rt.get(id) {
            rt.cancel.store(true, Ordering::Release);
            return true;
        }
        false
    }

    pub fn cancel_all_active(&self) {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        for rt in inner.active_rt.values() {
            rt.cancel.store(true, Ordering::Release);
        }
    }

    pub fn clear_finished(&self) -> (usize, usize) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let before = inner.requests.len();
        inner.requests.retain(|r| r.status == "active");
        let remaining = inner.requests.len();
        (before.saturating_sub(remaining), remaining)
    }

    pub fn list_summaries(
        &self,
        q: Option<&str>,
        filter: Option<&str>,
        limit: Option<usize>,
    ) -> Vec<MonitoredRequestSummary> {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let needle = q
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty());
        let filter_mode = filter.map(|s| s.trim().to_ascii_lowercase());
        let cap = limit
            .unwrap_or(MAX_MONITOR_REQUESTS)
            .min(MAX_MONITOR_REQUESTS);
        inner
            .requests
            .iter()
            .filter(|r| {
                if let Some(ref f) = filter_mode {
                    match f.as_str() {
                        "active" if r.status != "active" => return false,
                        "errors" | "error" if r.status != "error" => return false,
                        _ => {}
                    }
                }
                if let Some(ref n) = needle {
                    let hay = format!("{} {} {}", r.id, r.path, r.model).to_ascii_lowercase();
                    if !hay.contains(n) {
                        return false;
                    }
                }
                true
            })
            .take(cap)
            .map(MonitoredRequest::summary)
            .collect()
    }

    pub fn get_request(&self, id: &str) -> Option<MonitoredRequest> {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.requests.iter().find(|r| r.id == id).cloned()
    }

    pub fn record_telemetry_tick(
        &self,
        tel: &TelemetryMetadata,
    ) -> (f64, u32, u32, u32, f64, f64, MonitorStats) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let dec = inner.current_decode_tok_s();
        let pre = inner.current_prefill_tok_s();
        let last_pre = inner.last_prefill_tok_s;
        let pdone = inner.last_prefill_done;
        let ptot = inner.last_prefill_total;
        let pcached = inner.last_prefill_cached;
        let pt = SparkPoint {
            ts_ms: now_epoch_ms(),
            decode_tok_s: dec,
            prefill_tok_s: pre,
            expert_hit_pct: tel.expert_hit_pct,
            vram_used_mib: tel.vram_used_mib,
        };
        let now = Instant::now();
        let should_push = inner
            .last_spark_at
            .is_none_or(|prev| now.saturating_duration_since(prev) >= Duration::from_millis(900));
        if should_push {
            inner.last_spark_at = Some(now);
            if inner.spark_history.len() >= MAX_SPARK_POINTS {
                inner.spark_history.pop_front();
            }
            inner.spark_history.push_back(pt);
        }
        (dec, pdone, ptot, pcached, pre, last_pre, inner.stats())
    }

    pub fn build_ui_state_payload<S: InferenceService>(&self, service: &S) -> UiStateResponse {
        let snap = service.ui_state();
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let dec = inner.current_decode_tok_s();
        let pre = inner.current_prefill_tok_s();
        let stats = inner.stats();
        let active_requests: Vec<ActiveRequestSnippet> = inner
            .requests
            .iter()
            .filter(|r| r.status == "active")
            .map(|r| ActiveRequestSnippet {
                id: r.id.clone(),
                path: r.path.clone(),
                model: r.model.clone(),
                output: r.output.clone(),
                reasoning: r.reasoning.clone(),
                tool_args: inner
                    .active_rt
                    .get(&r.id)
                    .map(|rt| rt.tool_args.clone())
                    .unwrap_or_default(),
                win_tok_s: r.timings.win_tok_s,
                output_tokens: r.timings.completion_tokens,
                prefill_done: r.timings.prefill_done,
                prefill_total: r.timings.prefill_total,
                prefill_tok_s: r.timings.prefill_tok_s,
            })
            .collect();
        let recent_logs: Vec<LogEntry> = inner.logs.iter().cloned().collect();
        if inner.spark_history.is_empty() {
            inner.spark_history.push_back(SparkPoint {
                ts_ms: now_epoch_ms(),
                decode_tok_s: dec,
                prefill_tok_s: pre,
                expert_hit_pct: snap.telemetry.expert_hit_pct,
                vram_used_mib: snap.telemetry.vram_used_mib,
            });
        }
        let sparkline_history: Vec<SparkPoint> = inner.spark_history.iter().cloned().collect();
        UiStateResponse {
            enabled: self.enabled,
            uptime_s: self.uptime_secs(),
            telemetry: snap.telemetry,
            models: snap.models,
            slots: snap.slots,
            hardware: snap.hardware,
            vram_broker: snap.vram_broker,
            host_memory_broker: snap.host_memory_broker,
            gpu_scheduler: snap.gpu_scheduler,
            stats: stats.clone(),
            decode_tok_s: dec,
            avg_decode_tok_s: stats.avg_decode_tok_s,
            prefill_tok_s: pre,
            last_prefill_tok_s: inner.last_prefill_tok_s,
            prefill_done: inner.last_prefill_done,
            prefill_total: inner.last_prefill_total,
            prefill_cached: inner.last_prefill_cached,
            active_requests,
            recent_logs,
            sparkline_history,
        }
    }

    pub fn active_request_ids(&self) -> Vec<String> {
        if !self.enabled {
            return Vec::new();
        }
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.active_rt.keys().cloned().collect()
    }

    pub fn broadcast_models_changed(&self, models: &[ModelRuntimeState]) {
        self.emit("models_changed", json!({ "models": models }));
    }
}

fn cap_json_value(val: Value, max_bytes: usize) -> Value {
    let Ok(serialized) = serde_json::to_string(&val) else {
        return Value::Null;
    };
    if serialized.len() <= max_bytes {
        return val;
    }
    let mut capped = String::new();
    cap_field_bytes(&mut capped, &serialized, max_bytes);
    json!({ "_truncated_json": capped })
}

#[derive(Debug, Clone, Serialize)]
pub struct ActiveRequestSnippet {
    pub id: String,
    pub path: String,
    pub model: String,
    pub output: String,
    pub reasoning: String,
    pub tool_args: String,
    pub win_tok_s: f64,
    pub output_tokens: u32,
    pub prefill_done: u32,
    pub prefill_total: u32,
    pub prefill_tok_s: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct UiStateResponse {
    pub enabled: bool,
    pub uptime_s: u64,
    pub telemetry: TelemetryMetadata,
    pub models: Vec<ModelRuntimeState>,
    pub slots: Vec<SlotState>,
    pub hardware: HardwareMemoryState,
    pub vram_broker: Option<VramBrokerTelemetry>,
    pub host_memory_broker: Option<HostMemoryBrokerTelemetry>,
    pub gpu_scheduler: Option<GpuSchedulerTelemetry>,
    pub stats: MonitorStats,
    pub decode_tok_s: f64,
    pub avg_decode_tok_s: f64,
    pub prefill_tok_s: f64,
    pub last_prefill_tok_s: f64,
    pub prefill_done: u32,
    pub prefill_total: u32,
    pub prefill_cached: u32,
    pub active_requests: Vec<ActiveRequestSnippet>,
    pub recent_logs: Vec<LogEntry>,
    pub sparkline_history: Vec<SparkPoint>,
}

fn read_web_asset(web_dir: Option<&Path>, file: &str) -> Option<(String, &'static str)> {
    let (embedded, content_type) = match file {
        "index.html" => (EMBED_INDEX_HTML, "text/html; charset=utf-8"),
        "app.css" => (EMBED_APP_CSS, "text/css; charset=utf-8"),
        "app.js" => (EMBED_APP_JS, "application/javascript; charset=utf-8"),
        "monitor.js" => (EMBED_MONITOR_JS, "application/javascript; charset=utf-8"),
        _ => return None,
    };
    if let Some(dir) = web_dir {
        let candidate = dir.join(file);
        if let Ok(content) = std::fs::read_to_string(candidate) {
            return Some((content, content_type));
        }
    }
    Some((embedded.to_string(), content_type))
}

pub async fn serve_index<S: InferenceService>(State(state): State<AppState<S>>) -> Response {
    let (body, ct) = read_web_asset(state.web_dir.as_deref(), "index.html")
        .unwrap_or_else(|| (EMBED_INDEX_HTML.to_string(), "text/html; charset=utf-8"));
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, ct),
            (header::CACHE_CONTROL, "no-store"),
        ],
        body,
    )
        .into_response()
}

pub async fn serve_web_asset<S: InferenceService>(
    State(state): State<AppState<S>>,
    AxumPath(file): AxumPath<String>,
) -> Response {
    let Some((body, ct)) = read_web_asset(state.web_dir.as_deref(), &file) else {
        return (StatusCode::NOT_FOUND, "not found").into_response();
    };
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, ct),
            (header::CACHE_CONTROL, "no-store"),
        ],
        body,
    )
        .into_response()
}

pub async fn get_ui_state<S: InferenceService>(
    State(state): State<AppState<S>>,
    headers: HeaderMap,
) -> Response {
    let req_id = resolve_request_id(&headers);
    let monitor = Arc::clone(&state.monitor);
    let service = Arc::clone(&state.service);
    let payload =
        match tokio::task::spawn_blocking(move || monitor.build_ui_state_payload(service.as_ref()))
            .await
        {
            Ok(p) => p,
            Err(_) => {
                return with_request_id(
                    (StatusCode::INTERNAL_SERVER_ERROR, "ui state task failed").into_response(),
                    &req_id,
                );
            }
        };
    with_request_id((StatusCode::OK, Json(payload)).into_response(), &req_id)
}

struct PendingSseDelta {
    id: String,
    kind: String,
    text: String,
    win_tok_s: Value,
    avg_tok_s: Value,
    aggregate_tok_s: Value,
    output_tokens: Value,
}

async fn flush_pending_sse_deltas(
    pending: &mut Vec<PendingSseDelta>,
    tx: &mpsc::Sender<Result<Event, Infallible>>,
) -> bool {
    for d in pending.drain(..) {
        let payload = json!({
            "id": d.id,
            "kind": d.kind,
            "text": d.text,
            "win_tok_s": d.win_tok_s,
            "avg_tok_s": d.avg_tok_s,
            "aggregate_tok_s": d.aggregate_tok_s,
            "output_tokens": d.output_tokens,
        });
        if let Ok(data) = serde_json::to_string(&payload)
            && tx
                .send(Ok(Event::default().event("request_delta").data(data)))
                .await
                .is_err()
        {
            return false;
        }
    }
    true
}

fn push_coalesced_sse_delta(pending: &mut Vec<PendingSseDelta>, raw: &str) -> bool {
    let Ok(val) = serde_json::from_str::<Value>(raw) else {
        return false;
    };
    let Some(id) = val.get("id").and_then(Value::as_str) else {
        return false;
    };
    let Some(kind) = val.get("kind").and_then(Value::as_str) else {
        return false;
    };
    if kind == "tool_call" {
        return false;
    }
    let text = val.get("text").and_then(Value::as_str).unwrap_or("");
    let win_tok_s = val.get("win_tok_s").cloned().unwrap_or(json!(0.0));
    let avg_tok_s = val.get("avg_tok_s").cloned().unwrap_or(json!(0.0));
    let aggregate_tok_s = val.get("aggregate_tok_s").cloned().unwrap_or(json!(0.0));
    let output_tokens = val.get("output_tokens").cloned().unwrap_or(json!(0));
    if let Some(existing) = pending.iter_mut().find(|p| p.id == id && p.kind == kind) {
        if !text.is_empty() {
            cap_field_bytes(&mut existing.text, text, 16 * 1024);
        }
        existing.win_tok_s = win_tok_s;
        existing.avg_tok_s = avg_tok_s;
        existing.aggregate_tok_s = aggregate_tok_s;
        existing.output_tokens = output_tokens;
    } else {
        let mut buf = String::new();
        if !text.is_empty() {
            cap_field_bytes(&mut buf, text, 16 * 1024);
        }
        pending.push(PendingSseDelta {
            id: id.to_string(),
            kind: kind.to_string(),
            text: buf,
            win_tok_s,
            avg_tok_s,
            aggregate_tok_s,
            output_tokens,
        });
    }
    true
}

pub async fn get_ui_events<S: InferenceService>(
    State(state): State<AppState<S>>,
    headers: HeaderMap,
) -> Response {
    let req_id = resolve_request_id(&headers);
    let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(128);
    let mut b_rx = state.monitor.subscribe();
    let service = Arc::clone(&state.service);
    let monitor = Arc::clone(&state.monitor);
    let shutdown = Arc::clone(&state.shutdown);
    let shutdown_flag = Arc::clone(&state.shutdown_flag);

    tokio::spawn(async move {
        if shutdown_flag.load(Ordering::Acquire) {
            return;
        }
        let mut tick = tokio::time::interval(Duration::from_secs(1));
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        let mut delta_flush = tokio::time::interval(Duration::from_millis(60));
        delta_flush.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        let mut pending_deltas: Vec<PendingSseDelta> = Vec::new();

        loop {
            tokio::select! {
                biased;
                _ = tx.closed() => return,
                _ = shutdown.notified() => return,
                ev = b_rx.recv() => {
                    match ev {
                        Ok(msg) => {
                            if msg.event == "request_delta"
                                && push_coalesced_sse_delta(&mut pending_deltas, &msg.data)
                            {
                                continue;
                            }
                            if !pending_deltas.is_empty()
                                && !flush_pending_sse_deltas(&mut pending_deltas, &tx).await
                            {
                                return;
                            }
                            if tx
                                .send(Ok(Event::default().event(msg.event).data(msg.data)))
                                .await
                                .is_err()
                            {
                                return;
                            }
                        }
                        Err(broadcast::error::RecvError::Lagged(_)) => {
                            pending_deltas.clear();
                            if tx
                                .send(Ok(Event::default().event("resync").data("{}")))
                                .await
                                .is_err()
                            {
                                return;
                            }
                            continue;
                        }
                        Err(broadcast::error::RecvError::Closed) => return,
                    }
                }
                _ = delta_flush.tick(), if !pending_deltas.is_empty() => {
                    if !flush_pending_sse_deltas(&mut pending_deltas, &tx).await {
                        return;
                    }
                }
                _ = tick.tick() => {
                    let svc = Arc::clone(&service);
                    let Ok(snap) = tokio::task::spawn_blocking(move || svc.ui_state()).await else {
                        continue;
                    };
                    let (dec, pdone, ptot, pcached, pre, last_pre, stats) =
                        monitor.record_telemetry_tick(&snap.telemetry);
                    let active_request_ids = monitor.active_request_ids();
                    let payload = json!({
                        "uptime_s": monitor.uptime_secs(),
                        "telemetry": snap.telemetry,
                        "models": snap.models,
                        "slots": snap.slots,
                        "hardware": snap.hardware,
                        "vram_broker": snap.vram_broker,
                        "host_memory_broker": snap.host_memory_broker,
                        "gpu_scheduler": snap.gpu_scheduler,
                        "stats": stats,
                        "decode_tok_s": dec,
                        "avg_decode_tok_s": stats.avg_decode_tok_s,
                        "prefill_tok_s": pre,
                        "last_prefill_tok_s": last_pre,
                        "prefill_done": pdone,
                        "prefill_total": ptot,
                        "prefill_cached": pcached,
                        "active_request_ids": active_request_ids,
                    });
                    if let Ok(data) = serde_json::to_string(&payload)
                        && tx
                            .send(Ok(Event::default().event("telemetry").data(data)))
                            .await
                            .is_err()
                    {
                        return;
                    }
                }
            }
        }
    });

    let resp = Sse::new(ReceiverStream::new(rx))
        .keep_alive(KeepAlive::default())
        .into_response();
    with_request_id(resp, &req_id)
}

pub(crate) fn parse_query_params(raw: Option<&str>) -> HashMap<String, String> {
    let mut map = HashMap::new();
    let Some(qs) = raw else {
        return map;
    };
    for pair in qs.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        map.insert(k.to_string(), percent_decode(v));
    }
    map
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
        } else if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3])
            && let Ok(val) = u8::from_str_radix(hex, 16)
        {
            out.push(val);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).unwrap_or_else(|_| s.to_string())
}

pub async fn list_ui_requests<S: InferenceService>(
    State(state): State<AppState<S>>,
    headers: HeaderMap,
    RawQuery(raw_query): RawQuery,
) -> Response {
    let req_id = resolve_request_id(&headers);
    let params = parse_query_params(raw_query.as_deref());
    let q = params.get("q").map(String::as_str);
    let filter = params.get("filter").map(String::as_str);
    let limit = params.get("limit").and_then(|v| v.parse::<usize>().ok());
    let requests = state.monitor.list_summaries(q, filter, limit);
    with_request_id(
        (
            StatusCode::OK,
            Json(json!({
                "enabled": state.monitor.is_enabled(),
                "requests": requests,
            })),
        )
            .into_response(),
        &req_id,
    )
}

pub async fn get_ui_request<S: InferenceService>(
    State(state): State<AppState<S>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Response {
    let req_id = resolve_request_id(&headers);
    match state.monitor.get_request(&id) {
        Some(record) => with_request_id((StatusCode::OK, Json(record)).into_response(), &req_id),
        None => with_request_id(
            (
                StatusCode::NOT_FOUND,
                Json(json!({ "error": format!("request '{id}' not found") })),
            )
                .into_response(),
            &req_id,
        ),
    }
}

pub async fn cancel_ui_request<S: InferenceService>(
    State(state): State<AppState<S>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Response {
    let req_id = resolve_request_id(&headers);
    let cancelled_mon = state.monitor.cancel_request(&id);
    let cancelled_svc = state.service.cancel_request(&id);
    if cancelled_mon || cancelled_svc {
        state
            .monitor
            .push_log("WARN", "ui", &format!("cancelled request id={id}"));
        with_request_id(
            (StatusCode::OK, Json(json!({ "cancelled": true, "id": id }))).into_response(),
            &req_id,
        )
    } else {
        with_request_id(
            (
                StatusCode::NOT_FOUND,
                Json(json!({ "cancelled": false, "error": format!("active request '{id}' not found") })),
            )
                .into_response(),
            &req_id,
        )
    }
}

pub async fn clear_ui_requests<S: InferenceService>(
    State(state): State<AppState<S>>,
    headers: HeaderMap,
) -> Response {
    let req_id = resolve_request_id(&headers);
    let (cleared, remaining_active) = state.monitor.clear_finished();
    with_request_id(
        (
            StatusCode::OK,
            Json(json!({
                "cleared": cleared,
                "remaining_active": remaining_active,
            })),
        )
            .into_response(),
        &req_id,
    )
}

fn map_ui_model_error(err: ServerError) -> Response {
    let status = match &err {
        ServerError::BadRequest(_) => StatusCode::BAD_REQUEST,
        ServerError::NotFound(_) => StatusCode::NOT_FOUND,
        ServerError::ServiceUnavailable(_) => StatusCode::SERVICE_UNAVAILABLE,
        ServerError::Internal(_) => StatusCode::INTERNAL_SERVER_ERROR,
    };
    (status, Json(json!({ "error": err.to_string() }))).into_response()
}

pub async fn load_ui_model<S: InferenceService>(
    State(state): State<AppState<S>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Response {
    let req_id = resolve_request_id(&headers);
    let svc = Arc::clone(&state.service);
    let model_id = id.clone();
    let res = match tokio::task::spawn_blocking(move || svc.load_model(&model_id)).await {
        Ok(r) => r,
        Err(e) => Err(ServerError::Internal(format!("load worker failed: {e}"))),
    };
    let resp = match res {
        Ok(model_state) => {
            state
                .monitor
                .push_log("INFO", "models", &format!("loaded model={id}"));
            let models = state.service.models_state();
            state.monitor.broadcast_models_changed(&models);
            (StatusCode::OK, Json(model_state)).into_response()
        }
        Err(err) => {
            state
                .monitor
                .push_log("WARN", "models", &format!("load failed model={id}: {err}"));
            map_ui_model_error(err)
        }
    };
    with_request_id(resp, &req_id)
}

pub async fn unload_ui_model<S: InferenceService>(
    State(state): State<AppState<S>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Response {
    let req_id = resolve_request_id(&headers);
    let svc = Arc::clone(&state.service);
    let model_id = id.clone();
    let res = match tokio::task::spawn_blocking(move || svc.unload_model(&model_id)).await {
        Ok(r) => r,
        Err(e) => Err(ServerError::Internal(format!("unload worker failed: {e}"))),
    };
    let resp = match res {
        Ok(ack) => {
            state
                .monitor
                .push_log("INFO", "models", &format!("unloaded model={id}"));
            let models = state.service.models_state();
            state.monitor.broadcast_models_changed(&models);
            (StatusCode::OK, Json(ack)).into_response()
        }
        Err(err) => {
            state.monitor.push_log(
                "WARN",
                "models",
                &format!("unload failed model={id}: {err}"),
            );
            map_ui_model_error(err)
        }
    };
    with_request_id(resp, &req_id)
}

pub async fn demote_ui_model<S: InferenceService>(
    State(state): State<AppState<S>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Response {
    let req_id = resolve_request_id(&headers);
    let svc = Arc::clone(&state.service);
    let model_id = id.clone();
    let res = match tokio::task::spawn_blocking(move || svc.demote_model(&model_id)).await {
        Ok(r) => r,
        Err(e) => Err(ServerError::Internal(format!("demote worker failed: {e}"))),
    };
    let resp = match res {
        Ok(model_state) => {
            state
                .monitor
                .push_log("INFO", "models", &format!("demoted model={id}"));
            let models = state.service.models_state();
            state.monitor.broadcast_models_changed(&models);
            (StatusCode::OK, Json(model_state)).into_response()
        }
        Err(err) => {
            state.monitor.push_log(
                "WARN",
                "models",
                &format!("demote failed model={id}: {err}"),
            );
            map_ui_model_error(err)
        }
    };
    with_request_id(resp, &req_id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefill_tok_s_uses_uncached_tokens_and_idles_to_zero() {
        let mon = ApiMonitor::new(true);
        let tel = TelemetryMetadata::default();

        mon.start_request(
            "r-partial".to_string(),
            "POST",
            "/v1/messages",
            "mistral-5-nano".to_string(),
            true,
            Value::Null,
            Vec::new(),
            Arc::new(AtomicBool::new(false)),
        );
        mon.record_prefill_progress("r-partial", 160, 160, 4000.0);
        let (_, _, _, _, live_pre, _, _) = mon.record_telemetry_tick(&tel);
        assert!((live_pre - 4000.0).abs() < 1e-6);

        mon.record_text_delta("r-partial", "output", "hi");
        let (_, _, _, _, after_tok_pre, _, _) = mon.record_telemetry_tick(&tel);
        assert_eq!(after_tok_pre, 0.0);

        mon.finish_request(
            "r-partial",
            "done",
            200,
            TokenUsage {
                prompt_tokens: 15_660,
                completion_tokens: 10,
            },
            GenerationMetrics {
                ttft_ms: 40.0,
                dec_tok_s: 110.0,
                cached_tokens: 15_500,
                ..GenerationMetrics::default()
            },
            Some("end_turn"),
            None,
            None,
        );
        let rec = mon.get_request("r-partial").unwrap();
        assert_eq!(rec.timings.prefill_total, 160);
        assert!((rec.timings.prefill_tok_s - 4000.0).abs() < 1e-6);

        mon.start_request(
            "r-full-cache".to_string(),
            "POST",
            "/v1/messages",
            "mistral-5-nano".to_string(),
            true,
            Value::Null,
            Vec::new(),
            Arc::new(AtomicBool::new(false)),
        );
        mon.finish_request(
            "r-full-cache",
            "done",
            200,
            TokenUsage {
                prompt_tokens: 360_212,
                completion_tokens: 12,
            },
            GenerationMetrics {
                ttft_ms: 30.0,
                dec_tok_s: 120.0,
                cached_tokens: 360_212,
                ..GenerationMetrics::default()
            },
            Some("end_turn"),
            None,
            None,
        );
        let rec2 = mon.get_request("r-full-cache").unwrap();
        assert_eq!(rec2.timings.prefill_total, 0);
        assert_eq!(rec2.timings.prefill_tok_s, 0.0);

        let (_, pdone, ptot, pcached, idle_pre, last_pre, stats) = mon.record_telemetry_tick(&tel);
        assert_eq!(idle_pre, 0.0);
        assert!((last_pre - 4000.0).abs() < 1e-6);
        assert!((stats.avg_prefill_tok_s - 4000.0).abs() < 1e-6);
        assert_eq!(pdone, 0);
        assert_eq!(ptot, 0);
        assert_eq!(pcached, 360_212);
    }

    #[test]
    fn aggregate_decode_sums_concurrent_requests_and_tool_deltas() {
        let mon = ApiMonitor::new(true);
        let mut rx = mon.subscribe();
        let tel = TelemetryMetadata::default();

        for id in ["r-1", "r-2"] {
            mon.start_request(
                id.to_string(),
                "POST",
                "/v1/messages",
                "mistral-5-nano".to_string(),
                true,
                Value::Null,
                Vec::new(),
                Arc::new(AtomicBool::new(false)),
            );
        }

        for _ in 0..3 {
            mon.record_text_delta("r-1", "output", "a");
        }
        for _ in 0..2 {
            mon.record_tool_delta("r-2", "{\"k\":1}");
        }

        let (agg_dec, _, _, _, _, _, _) = mon.record_telemetry_tick(&tel);
        assert!((agg_dec - 5.0).abs() < 1e-6);

        let mut last_agg = 0.0;
        while let Ok(ev) = rx.try_recv() {
            if ev.event == "request_delta"
                && let Ok(v) = serde_json::from_str::<Value>(&ev.data)
                && let Some(a) = v.get("aggregate_tok_s").and_then(Value::as_f64)
            {
                last_agg = a;
            }
        }
        assert!((last_agg - 5.0).abs() < 1e-6);
    }

    #[test]
    fn buffered_tool_decode_tick_updates_tok_s_and_preview() {
        let mon = ApiMonitor::new(true);
        let mut rx = mon.subscribe();
        let tel = TelemetryMetadata::default();

        mon.start_request(
            "r-tool".to_string(),
            "POST",
            "/v1/messages",
            "mistral-5-nano".to_string(),
            true,
            Value::Null,
            Vec::new(),
            Arc::new(AtomicBool::new(false)),
        );

        mon.record_decode_tick("r-tool", "");
        mon.record_decode_tick("r-tool", "read_file");
        mon.record_decode_tick("r-tool", "{\"path\":\"a.rs\"}");

        let (agg_dec, _, _, _, _, _, _) = mon.record_telemetry_tick(&tel);
        assert!((agg_dec - 3.0).abs() < 1e-6);

        let rec = mon.get_request("r-tool").unwrap();
        assert_eq!(rec.timings.completion_tokens, 3);
        assert!((rec.timings.win_tok_s - 3.0).abs() < 1e-6);

        let mut kinds = Vec::new();
        while let Ok(ev) = rx.try_recv() {
            if ev.event == "request_delta"
                && let Ok(v) = serde_json::from_str::<Value>(&ev.data)
                && let Some(k) = v.get("kind").and_then(Value::as_str)
            {
                kinds.push(k.to_string());
            }
        }
        assert_eq!(kinds, vec!["tick", "tool_args", "tool_args"]);
    }

    #[test]
    fn api_monitor_recovers_after_mutex_poison() {
        let mon = Arc::new(ApiMonitor::new(true));
        let mon_clone = Arc::clone(&mon);
        let handle = std::thread::spawn(move || {
            let _guard = mon_clone.inner.lock().unwrap();
            panic!("simulated monitor panic");
        });
        assert!(handle.join().is_err());
        assert!(mon.inner.is_poisoned());

        mon.push_log("INFO", "test", "after poison");
        let cancel = Arc::new(AtomicBool::new(false));
        mon.start_request(
            "r-poison".to_string(),
            "POST",
            "/v1/messages",
            "mistral-5-nano".to_string(),
            true,
            Value::Null,
            Vec::new(),
            Arc::clone(&cancel),
        );
        mon.record_prompt_usage_with_cache("r-poison", 200, 150);
        mon.record_text_delta("r-poison", "output", "ok");
        assert_eq!(mon.active_request_ids(), vec!["r-poison".to_string()]);
        assert!(mon.cancel_request("r-poison"));
        assert!(cancel.load(Ordering::Acquire));

        mon.finish_request(
            "r-poison",
            "cancelled",
            499,
            TokenUsage {
                prompt_tokens: 200,
                completion_tokens: 1,
            },
            GenerationMetrics {
                cached_tokens: 150,
                ..GenerationMetrics::default()
            },
            None,
            Some("generation cancelled"),
            None,
        );
        let rec = mon.get_request("r-poison").unwrap();
        assert_eq!(rec.status, "cancelled");
        assert_eq!(rec.http_status, 499);
        assert_eq!(rec.timings.cached_tok, 150);
        assert!(mon.active_request_ids().is_empty());
        assert_eq!(mon.list_summaries(None, None, None).len(), 1);
    }

    #[test]
    fn sse_delta_coalescing_merges_text_and_bypasses_tool_call() {
        let mut pending = Vec::new();
        let d1 = json!({
            "id": "r1",
            "kind": "output",
            "text": "hello ",
            "win_tok_s": 100.0,
            "avg_tok_s": 90.0,
            "aggregate_tok_s": 100.0,
            "output_tokens": 1
        })
        .to_string();
        let d2 = json!({
            "id": "r1",
            "kind": "output",
            "text": "world",
            "win_tok_s": 150.0,
            "avg_tok_s": 120.0,
            "aggregate_tok_s": 150.0,
            "output_tokens": 2
        })
        .to_string();
        let tc = json!({
            "id": "r1",
            "kind": "tool_call",
            "tool_call": {"id": "c1", "name": "ls", "arguments": "{}"}
        })
        .to_string();
        assert!(push_coalesced_sse_delta(&mut pending, &d1));
        assert!(push_coalesced_sse_delta(&mut pending, &d2));
        assert!(!push_coalesced_sse_delta(&mut pending, &tc));
        assert_eq!(pending.len(), 1);
        assert_eq!(pending[0].text, "hello world");
        assert_eq!(pending[0].output_tokens, json!(2));
        assert_eq!(pending[0].win_tok_s, json!(150.0));
    }
}
