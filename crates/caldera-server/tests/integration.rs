use axum::body::Body;
use axum::http::{Request, StatusCode};
use caldera_codec::{
    ChatCodec, ChatDialect, ChatRenderRequest, GrammarEngine, HfChatCodec, LazyGrammarConfig,
    MaskAction, StreamingToolParser, ToolParserConfig,
};
use caldera_server::{
    AbortReason, ControlAck, DebugTapConfig, DebugTapStatus, GenerationEvent, GenerationMetrics,
    GenerationRequest, GenerationStop, GenerationStream, GenerationSummary, InferenceService,
    ModelDescriptor, ServerError, SwapAbl4Request, SwapLoraRequest, TelemetryMetadata, TokenUsage,
    ToolChoice, build_router,
};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use std::collections::HashSet;
use std::sync::{Arc, Mutex};
use tokio::sync::mpsc;
use tower::ServiceExt;

fn byte_level_qwen_tokenizer_json() -> String {
    let mut vocab = serde_json::Map::new();
    let mut id = 0usize;
    for byte in 0x20u8..=0x7eu8 {
        let sym = if byte == b' ' {
            "\u{0120}".to_string()
        } else {
            (byte as char).to_string()
        };
        vocab.insert(sym, json!(id));
        id += 1;
    }
    vocab.insert("\u{010a}".to_string(), json!(id));
    id += 1;
    let specials = [
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
    ];
    let added: Vec<Value> = specials
        .iter()
        .enumerate()
        .map(|(i, tok)| {
            json!({
                "id": id + i,
                "content": tok,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            })
        })
        .collect();
    json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": false
        },
        "post_processor": null,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": false
        },
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": false,
            "byte_fallback": false,
            "ignore_merges": false,
            "vocab": vocab,
            "merges": []
        }
    })
    .to_string()
}

struct CodecBackedService {
    codec: Arc<HfChatCodec>,
    grammar: Arc<GrammarEngine>,
    raw_output: String,
    final_stop: GenerationStop,
    stop_sequence: Option<String>,
    force_empty_abort: bool,
    last_json_schema: Mutex<Option<Value>>,
}

impl CodecBackedService {
    fn new(raw_output: &str, final_stop: GenerationStop, stop_sequence: Option<String>) -> Self {
        let codec = Arc::new(
            HfChatCodec::from_json_str(&byte_level_qwen_tokenizer_json(), None, None, None)
                .unwrap(),
        );
        let grammar = Arc::new(GrammarEngine::from_codec(&codec).unwrap());
        Self {
            codec,
            grammar,
            raw_output: raw_output.to_string(),
            final_stop,
            stop_sequence,
            force_empty_abort: false,
            last_json_schema: Mutex::new(None),
        }
    }
}

impl InferenceService for CodecBackedService {
    fn list_models(&self) -> Vec<ModelDescriptor> {
        vec![ModelDescriptor {
            id: "qwen3-test".to_string(),
            created: 1_700_000_000,
            owned_by: "caldera".to_string(),
        }]
    }

    fn telemetry(&self) -> TelemetryMetadata {
        TelemetryMetadata {
            active_model: "qwen3-test".to_string(),
            vram_used_mib: 4096,
            vram_free_mib: 19_000,
            ram_pool_mib: 8192,
            expert_hit_pct: 91.0,
            active_requests: 0,
            loop_breaker_events: 0,
        }
    }

    fn swap_abl4(&self, req: SwapAbl4Request) -> Result<ControlAck, ServerError> {
        Ok(ControlAck {
            applied: true,
            active_path: req.path,
            scale: req.scale.unwrap_or(1.0),
        })
    }

    fn swap_lora(&self, req: SwapLoraRequest) -> Result<ControlAck, ServerError> {
        Ok(ControlAck {
            applied: true,
            active_path: req.path,
            scale: req.scale.unwrap_or(1.0),
        })
    }

    fn set_debug_taps(&self, req: DebugTapConfig) -> Result<DebugTapStatus, ServerError> {
        Ok(DebugTapStatus {
            enabled: req.enabled,
            layers: req.layers,
            capture_hidden: req.capture_hidden,
            capture_router_logits: req.capture_router_logits,
            capture_final_logits: req.capture_final_logits,
            overhead_active: req.enabled,
        })
    }

    fn get_debug_taps(&self) -> DebugTapStatus {
        DebugTapStatus::default()
    }

    fn generate(&self, req: GenerationRequest) -> Result<GenerationStream, ServerError> {
        *self.last_json_schema.lock().unwrap() = req.json_schema.clone();
        let prompt_ids = self
            .codec
            .encode_chat(&ChatRenderRequest {
                messages: req.messages.clone(),
                tools: req.tools.clone(),
                add_generation_prompt: true,
                enable_thinking: Some(req.enable_thinking),
                reasoning_effort: req.reasoning_effort.clone(),
                json_schema: req.json_schema.clone(),
            })
            .map_err(|e| ServerError::Internal(e.to_string()))?;

        let (tx, rx) = mpsc::channel(64);
        let codec = self.codec.clone();
        let grammar = self.grammar.clone();
        let raw_output = self.raw_output.clone();
        let final_stop = self.final_stop;
        let stop_sequence = self.stop_sequence.clone();
        let force_empty_abort = self.force_empty_abort;
        let tools = req.tools;

        tokio::spawn(async move {
            let prompt_tokens = prompt_ids.len() as u32;
            let _ = tx
                .send(GenerationEvent::PromptUsage { prompt_tokens })
                .await;

            if force_empty_abort {
                let _ = tx
                    .send(GenerationEvent::Abort {
                        reason: AbortReason::RetryableToolFailure,
                        usage: TokenUsage {
                            prompt_tokens,
                            completion_tokens: 4,
                        },
                    })
                    .await;
                return;
            }

            let mut lazy = if !tools.is_empty() {
                Some(
                    grammar
                        .create_lazy_controller(LazyGrammarConfig::for_tool_calls(
                            ChatDialect::Qwen,
                            tools.clone(),
                        ))
                        .unwrap(),
                )
            } else {
                None
            };

            let mut parser_cfg = ToolParserConfig::new(ChatDialect::Qwen);
            parser_cfg.tools = tools;
            let mut parser = StreamingToolParser::new(parser_cfg);

            let out_tokens = codec.encode(&raw_output).unwrap();
            let usage = TokenUsage {
                prompt_tokens,
                completion_tokens: out_tokens.len() as u32,
            };

            for tok in out_tokens {
                if let Some(ctrl) = lazy.as_mut() {
                    match ctrl.compute_mask().unwrap() {
                        MaskAction::Unconstrained => {}
                        MaskAction::Mask(m) => {
                            assert!(m.is_allowed(tok));
                        }
                        MaskAction::Stop => {}
                    }
                }
                let piece = codec.decode_raw(&[tok]).unwrap();
                if let Some(ctrl) = lazy.as_mut() {
                    ctrl.commit_token(tok, &piece).unwrap();
                }
                let outcome = parser.observe_token(tok, 0.95, &piece);
                for ev in outcome.events {
                    let _ = tx.send(GenerationEvent::from_parse_event(ev, usage)).await;
                }
            }

            for ev in parser.finish() {
                let _ = tx.send(GenerationEvent::from_parse_event(ev, usage)).await;
            }

            let _ = tx
                .send(GenerationEvent::Done(GenerationSummary {
                    stop: final_stop,
                    stop_sequence,
                    usage,
                    metrics: GenerationMetrics::default(),
                }))
                .await;
        });

        Ok(rx)
    }
}

fn parse_sse(raw: &str) -> Vec<(Option<String>, String)> {
    let mut frames = Vec::new();
    for block in raw.replace("\r\n", "\n").split("\n\n") {
        if block.trim().is_empty() {
            continue;
        }
        let mut event = None;
        let mut data = Vec::new();
        for line in block.lines() {
            if let Some(ev) = line.strip_prefix("event:") {
                event = Some(ev.trim().to_string());
            } else if let Some(d) = line.strip_prefix("data:") {
                data.push(d.trim_start().to_string());
            }
        }
        if !data.is_empty() {
            frames.push((event, data.join("\n")));
        }
    }
    frames
}

fn assert_only_keys(obj: &Value, allowed: &[&str]) {
    let map = obj.as_object().expect("json object");
    let allow: HashSet<&str> = allowed.iter().copied().collect();
    for key in map.keys() {
        assert!(
            allow.contains(key.as_str()),
            "unexpected key '{key}' in {obj}"
        );
    }
}

#[tokio::test]
async fn end_to_end_codec_llguidance_and_anthropic_multi_tool_sse() {
    let raw = "<think>need two cities</think>Looking up both.<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}</tool_call><tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Osaka\"}}</tool_call>";
    let svc = Arc::new(CodecBackedService::new(
        raw,
        GenerationStop::ToolCalls,
        None,
    ));
    let app = build_router(svc);

    let resp = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "qwen3-test",
                        "max_tokens": 256,
                        "stream": true,
                        "thinking": {"type": "enabled", "budget_tokens": 64},
                        "tools": [{
                            "name": "get_weather",
                            "description": "Weather lookup",
                            "input_schema": {
                                "type": "object",
                                "properties": {"city": {"type": "string"}},
                                "required": ["city"],
                                "additionalProperties": false
                            }
                        }],
                        "messages": [{"role": "user", "content": "Paris and Osaka"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(resp.status(), StatusCode::OK);
    let body = String::from_utf8(
        resp.into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    let frames = parse_sse(&body);

    let msg_start: Value = serde_json::from_str(&frames[0].1).unwrap();
    assert_eq!(frames[0].0.as_deref(), Some("message_start"));
    assert!(
        msg_start["message"]["usage"]["input_tokens"]
            .as_u64()
            .unwrap()
            > 0
    );

    let block_stops: Vec<u64> = frames
        .iter()
        .filter(|(ev, _)| ev.as_deref() == Some("content_block_stop"))
        .map(|(_, data)| {
            serde_json::from_str::<Value>(data).unwrap()["index"]
                .as_u64()
                .unwrap()
        })
        .collect();
    assert_eq!(block_stops, vec![0, 1, 2, 3]);

    let msg_delta: Value = serde_json::from_str(&frames[frames.len() - 2].1).unwrap();
    assert_eq!(msg_delta["delta"]["stop_reason"], "tool_use");
}

#[tokio::test]
async fn all_openai_finish_reasons_and_response_format_and_non_streaming_abort() {
    for (stop, expected) in [
        (GenerationStop::Stop, "stop"),
        (GenerationStop::Length, "length"),
        (GenerationStop::ContentFilter, "content_filter"),
    ] {
        let svc = Arc::new(CodecBackedService::new("ok", stop, None));
        let app = build_router(svc.clone());
        let resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "model": "qwen3-test",
                            "response_format": {
                                "type": "json_schema",
                                "json_schema": {
                                    "name": "reply",
                                    "schema": {"type": "object"}
                                }
                            },
                            "messages": [{"role": "user", "content": "hi"}]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let val: Value =
            serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(val["choices"][0]["finish_reason"], expected);
        assert_eq!(
            *svc.last_json_schema.lock().unwrap(),
            Some(json!({"type": "object"}))
        );
    }

    let mut abort_svc = CodecBackedService::new("", GenerationStop::Stop, None);
    abort_svc.force_empty_abort = true;
    let app = build_router(Arc::new(abort_svc));

    let oai_err = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "qwen3-test",
                        "messages": [{"role": "user", "content": "hi"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(oai_err.status(), StatusCode::INTERNAL_SERVER_ERROR);
    let oai_err_val: Value =
        serde_json::from_slice(&oai_err.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_only_keys(&oai_err_val, &["error"]);
    assert_eq!(oai_err_val["error"]["type"], "api_error");

    let anth_err = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "qwen3-test",
                        "max_tokens": 64,
                        "messages": [{"role": "user", "content": "hi"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(anth_err.status(), StatusCode::INTERNAL_SERVER_ERROR);
    let anth_err_val: Value =
        serde_json::from_slice(&anth_err.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_only_keys(&anth_err_val, &["type", "error"]);
    assert_eq!(anth_err_val["error"]["type"], "api_error");
}

#[tokio::test]
async fn anthropic_stop_sequence_reason_forwarded_cleanly() {
    let svc = Arc::new(CodecBackedService::new(
        "partial",
        GenerationStop::StopSequence,
        Some("STOP_HERE".to_string()),
    ));
    let app = build_router(svc);
    let resp = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "qwen3-test",
                        "max_tokens": 64,
                        "stop_sequences": ["STOP_HERE"],
                        "messages": [{"role": "user", "content": "hi"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let val: Value =
        serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(val["stop_reason"], "stop_sequence");
    assert_eq!(val["stop_sequence"], "STOP_HERE");
}

fn byte_level_mistral_tekken_tokenizer_json() -> String {
    let mut vocab = serde_json::Map::new();
    let mut id = 0usize;
    for byte in 0x20u8..=0x7eu8 {
        let sym = if byte == b' ' {
            "\u{0120}".to_string()
        } else {
            (byte as char).to_string()
        };
        vocab.insert(sym, json!(id));
        id += 1;
    }
    vocab.insert("\u{010a}".to_string(), json!(id));
    id += 1;
    let specials = [
        "<s>",
        "</s>",
        "[INST]",
        "[/INST]",
        "[SYSTEM_PROMPT]",
        "[/SYSTEM_PROMPT]",
        "[AVAILABLE_TOOLS]",
        "[/AVAILABLE_TOOLS]",
        "[TOOL_CALLS]",
        "[ARGS]",
        "[TOOL_RESULTS]",
        "[/TOOL_RESULTS]",
        "[THINK]",
        "[/THINK]",
        "[MODEL_SETTINGS]",
        "[/MODEL_SETTINGS]",
    ];
    let added: Vec<Value> = specials
        .iter()
        .enumerate()
        .map(|(i, tok)| {
            json!({
                "id": id + i,
                "content": tok,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            })
        })
        .collect();
    json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": false
        },
        "post_processor": null,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": false
        },
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": false,
            "byte_fallback": false,
            "ignore_merges": false,
            "vocab": vocab,
            "merges": []
        }
    })
    .to_string()
}

struct TekkenCodecService {
    codec: Arc<dyn ChatCodec>,
    grammar: Arc<GrammarEngine>,
    raw_output: String,
    last_reasoning_effort: Mutex<Option<String>>,
}

impl TekkenCodecService {
    fn new(raw_output: &str) -> Self {
        let codec: Arc<dyn ChatCodec> = Arc::new(
            HfChatCodec::from_json_str(
                &byte_level_mistral_tekken_tokenizer_json(),
                None,
                None,
                None,
            )
            .unwrap(),
        );
        let grammar = Arc::new(GrammarEngine::from_chat_codec(codec.as_ref()).unwrap());
        Self {
            codec,
            grammar,
            raw_output: raw_output.to_string(),
            last_reasoning_effort: Mutex::new(None),
        }
    }
}

impl InferenceService for TekkenCodecService {
    fn list_models(&self) -> Vec<ModelDescriptor> {
        vec![ModelDescriptor {
            id: "mistral-5-nano-test".to_string(),
            created: 1_700_000_000,
            owned_by: "caldera".to_string(),
        }]
    }

    fn telemetry(&self) -> TelemetryMetadata {
        TelemetryMetadata {
            active_model: "mistral-5-nano-test".to_string(),
            vram_used_mib: 18_432,
            vram_free_mib: 5_000,
            ram_pool_mib: 47_000,
            expert_hit_pct: 88.5,
            active_requests: 0,
            loop_breaker_events: 0,
        }
    }

    fn swap_abl4(&self, req: SwapAbl4Request) -> Result<ControlAck, ServerError> {
        Ok(ControlAck {
            applied: true,
            active_path: req.path,
            scale: req.scale.unwrap_or(1.0),
        })
    }

    fn swap_lora(&self, req: SwapLoraRequest) -> Result<ControlAck, ServerError> {
        Ok(ControlAck {
            applied: true,
            active_path: req.path,
            scale: req.scale.unwrap_or(1.0),
        })
    }

    fn set_debug_taps(&self, req: DebugTapConfig) -> Result<DebugTapStatus, ServerError> {
        Ok(DebugTapStatus {
            enabled: req.enabled,
            layers: req.layers,
            capture_hidden: req.capture_hidden,
            capture_router_logits: req.capture_router_logits,
            capture_final_logits: req.capture_final_logits,
            overhead_active: req.enabled,
        })
    }

    fn get_debug_taps(&self) -> DebugTapStatus {
        DebugTapStatus::default()
    }

    fn generate(&self, req: GenerationRequest) -> Result<GenerationStream, ServerError> {
        *self.last_reasoning_effort.lock().unwrap() = req.reasoning_effort.clone();
        let prompt_ids = self
            .codec
            .encode_chat(&ChatRenderRequest {
                messages: req.messages.clone(),
                tools: req.tools.clone(),
                add_generation_prompt: true,
                enable_thinking: Some(req.enable_thinking),
                reasoning_effort: req.reasoning_effort.clone(),
                json_schema: req.json_schema.clone(),
            })
            .map_err(|e| ServerError::Internal(e.to_string()))?;

        let (tx, rx) = mpsc::channel(64);
        let codec = self.codec.clone();
        let grammar = self.grammar.clone();
        let raw_output = self.raw_output.clone();
        let tools = req.tools;

        tokio::spawn(async move {
            let prompt_tokens = prompt_ids.len() as u32;
            let _ = tx
                .send(GenerationEvent::PromptUsage { prompt_tokens })
                .await;

            let mut lazy = if !tools.is_empty() {
                Some(
                    grammar
                        .create_lazy_controller(LazyGrammarConfig::for_tool_calls(
                            ChatDialect::MistralTekken,
                            tools.clone(),
                        ))
                        .unwrap(),
                )
            } else {
                None
            };

            let mut parser_cfg = ToolParserConfig::new(ChatDialect::MistralTekken);
            parser_cfg.tools = tools;
            let mut parser = StreamingToolParser::new(parser_cfg);

            let out_tokens = codec.encode(&raw_output).unwrap();
            let usage = TokenUsage {
                prompt_tokens,
                completion_tokens: out_tokens.len() as u32,
            };

            for tok in out_tokens {
                if let Some(ctrl) = lazy.as_mut()
                    && let MaskAction::Mask(m) = ctrl.compute_mask().unwrap()
                {
                    assert!(m.is_allowed(tok));
                }
                let piece = codec.decode_raw(&[tok]).unwrap();
                if let Some(ctrl) = lazy.as_mut() {
                    ctrl.commit_token(tok, &piece).unwrap();
                }
                let outcome = parser.observe_token(tok, 0.95, &piece);
                for ev in outcome.events {
                    let _ = tx.send(GenerationEvent::from_parse_event(ev, usage)).await;
                }
            }

            for ev in parser.finish() {
                let _ = tx.send(GenerationEvent::from_parse_event(ev, usage)).await;
            }

            let _ = tx
                .send(GenerationEvent::Done(GenerationSummary {
                    stop: GenerationStop::ToolCalls,
                    stop_sequence: None,
                    usage,
                    metrics: GenerationMetrics::default(),
                }))
                .await;
        });

        Ok(rx)
    }
}

#[tokio::test]
async fn mistral_tekken_openai_drops_thinking_and_anthropic_streams_thinking_plus_tool_calls() {
    let raw = "[THINK]secret reasoning[/THINK]Calling tool.[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Paris\"}";
    let svc = Arc::new(TekkenCodecService::new(raw));
    let app = build_router(svc.clone());

    let tools_oai = json!([{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Weather lookup",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
                "additionalProperties": false
            }
        }
    }]);

    let oai_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "mistral-5-nano-test",
                        "stream": true,
                        "reasoning_effort": "high",
                        "tools": tools_oai,
                        "messages": [{"role": "user", "content": "Weather in Paris?"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(oai_resp.status(), StatusCode::OK);
    let oai_raw = String::from_utf8(
        oai_resp
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    assert!(!oai_raw.contains("secret"));
    assert!(!oai_raw.contains("reasoning"));
    assert_eq!(
        *svc.last_reasoning_effort.lock().unwrap(),
        Some("high".to_string())
    );
    let oai_frames = parse_sse(&oai_raw);
    assert_eq!(oai_frames.last().unwrap().1, "[DONE]");
    for (_, data) in &oai_frames[..oai_frames.len() - 1] {
        let val: Value = serde_json::from_str(data).unwrap();
        for ch in val["choices"].as_array().unwrap() {
            assert_only_keys(&ch["delta"], &["role", "content", "tool_calls"]);
        }
    }

    let anth_resp = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "mistral-5-nano-test",
                        "max_tokens": 128,
                        "stream": true,
                        "thinking": {"type": "enabled", "budget_tokens": 64},
                        "tools": [{
                            "name": "get_weather",
                            "description": "Weather lookup",
                            "input_schema": {
                                "type": "object",
                                "properties": {"city": {"type": "string"}},
                                "required": ["city"],
                                "additionalProperties": false
                            }
                        }],
                        "messages": [{"role": "user", "content": "Weather in Paris?"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(anth_resp.status(), StatusCode::OK);
    let anth_raw = String::from_utf8(
        anth_resp
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    let anth_frames = parse_sse(&anth_raw);
    let mut thinking_acc = String::new();
    let mut text_acc = String::new();
    let mut saw_tool_name = false;
    let mut tool_args_acc = String::new();
    for (ev, data) in &anth_frames {
        let v: Value = serde_json::from_str(data).unwrap();
        match ev.as_deref() {
            Some("content_block_start") => {
                if v["content_block"]["type"] == "tool_use"
                    && v["content_block"]["name"] == "get_weather"
                {
                    saw_tool_name = true;
                }
            }
            Some("content_block_delta") => match v["delta"]["type"].as_str() {
                Some("thinking_delta") => {
                    if let Some(t) = v["delta"]["thinking"].as_str() {
                        thinking_acc.push_str(t);
                    }
                }
                Some("text_delta") => {
                    if let Some(t) = v["delta"]["text"].as_str() {
                        text_acc.push_str(t);
                    }
                }
                Some("input_json_delta") => {
                    if let Some(p) = v["delta"]["partial_json"].as_str() {
                        tool_args_acc.push_str(p);
                    }
                }
                _ => {}
            },
            _ => {}
        }
    }
    assert_eq!(thinking_acc, "secret reasoning");
    assert_eq!(text_acc, "Calling tool.");
    assert!(saw_tool_name);
    let args_val: Value = serde_json::from_str(&tool_args_acc).unwrap();
    assert_eq!(args_val["city"], "Paris");
}

#[tokio::test]
async fn anthropic_adaptive_thinking_workspace_note_array_tool_result_tool_choice_and_deferred() {
    let raw = "[THINK]Checking board state[/THINK][TOOL_CALLS]workspace_note[ARGS]{\"op\":\"area\",\"id\":\"repo_overview\",\"name\":\"Repo Overview\",\"status\":\"in_progress\",\"summary\":\"Inspect layout\"}";

    struct InspectTekkenService {
        codec: Arc<dyn ChatCodec>,
        grammar: Arc<GrammarEngine>,
        raw_output: String,
        last_req: Mutex<Option<GenerationRequest>>,
        last_rendered: Mutex<Option<String>>,
    }

    impl InferenceService for InspectTekkenService {
        fn list_models(&self) -> Vec<ModelDescriptor> {
            vec![ModelDescriptor {
                id: "mistral-5-nano-test".to_string(),
                created: 1_700_000_000,
                owned_by: "caldera".to_string(),
            }]
        }
        fn telemetry(&self) -> TelemetryMetadata {
            TelemetryMetadata {
                active_model: "mistral-5-nano-test".to_string(),
                vram_used_mib: 0,
                vram_free_mib: 0,
                ram_pool_mib: 0,
                expert_hit_pct: 100.0,
                active_requests: 0,
                loop_breaker_events: 0,
            }
        }
        fn swap_abl4(&self, req: SwapAbl4Request) -> Result<ControlAck, ServerError> {
            Ok(ControlAck {
                applied: true,
                active_path: req.path,
                scale: req.scale.unwrap_or(1.0),
            })
        }
        fn swap_lora(&self, req: SwapLoraRequest) -> Result<ControlAck, ServerError> {
            Ok(ControlAck {
                applied: true,
                active_path: req.path,
                scale: req.scale.unwrap_or(1.0),
            })
        }
        fn set_debug_taps(&self, _req: DebugTapConfig) -> Result<DebugTapStatus, ServerError> {
            Ok(DebugTapStatus::default())
        }
        fn get_debug_taps(&self) -> DebugTapStatus {
            DebugTapStatus::default()
        }
        fn generate(&self, req: GenerationRequest) -> Result<GenerationStream, ServerError> {
            *self.last_req.lock().unwrap() = Some(req.clone());
            let rendered = self
                .codec
                .render_chat(&ChatRenderRequest {
                    messages: req.messages.clone(),
                    tools: req.prompt_tools.clone(),
                    add_generation_prompt: true,
                    enable_thinking: Some(req.enable_thinking),
                    reasoning_effort: req.reasoning_effort.clone(),
                    json_schema: req.json_schema.clone(),
                })
                .map_err(|e| ServerError::Internal(e.to_string()))?;
            *self.last_rendered.lock().unwrap() = Some(rendered.clone());
            let prompt_ids = self
                .codec
                .encode(&rendered)
                .map_err(|e| ServerError::Internal(e.to_string()))?;
            let (tx, rx) = mpsc::channel(64);
            let codec = self.codec.clone();
            let grammar = self.grammar.clone();
            let raw_output = self.raw_output.clone();
            let tools = req.tools;
            tokio::spawn(async move {
                let prompt_tokens = prompt_ids.len() as u32;
                let _ = tx
                    .send(GenerationEvent::PromptUsage { prompt_tokens })
                    .await;
                let mut lazy = if !tools.is_empty() {
                    Some(
                        grammar
                            .create_lazy_controller(LazyGrammarConfig::for_tool_calls(
                                ChatDialect::MistralTekken,
                                tools.clone(),
                            ))
                            .unwrap(),
                    )
                } else {
                    None
                };
                let mut pcfg = ToolParserConfig::new(ChatDialect::MistralTekken);
                pcfg.tools = tools;
                let mut parser = StreamingToolParser::from_rendered_prompt(pcfg, &rendered);
                let out_tokens = codec.encode(&raw_output).unwrap();
                let usage = TokenUsage {
                    prompt_tokens,
                    completion_tokens: out_tokens.len() as u32,
                };
                for tok in out_tokens {
                    if let Some(ctrl) = lazy.as_mut()
                        && let MaskAction::Mask(m) = ctrl.compute_mask().unwrap()
                    {
                        assert!(m.is_allowed(tok));
                    }
                    let piece = codec.decode_raw(&[tok]).unwrap();
                    if let Some(ctrl) = lazy.as_mut() {
                        ctrl.commit_token(tok, &piece).unwrap();
                    }
                    let outcome = parser.observe_token(tok, 0.95, &piece);
                    for ev in outcome.events {
                        let _ = tx.send(GenerationEvent::from_parse_event(ev, usage)).await;
                    }
                }
                for ev in parser.finish() {
                    let _ = tx.send(GenerationEvent::from_parse_event(ev, usage)).await;
                }
                let _ = tx
                    .send(GenerationEvent::Done(GenerationSummary {
                        stop: GenerationStop::ToolCalls,
                        stop_sequence: None,
                        usage,
                        metrics: GenerationMetrics::default(),
                    }))
                    .await;
            });
            Ok(rx)
        }
    }

    let codec: Arc<dyn ChatCodec> = Arc::new(
        HfChatCodec::from_json_str(
            &byte_level_mistral_tekken_tokenizer_json(),
            None,
            None,
            None,
        )
        .unwrap(),
    );
    let grammar = Arc::new(GrammarEngine::from_chat_codec(codec.as_ref()).unwrap());
    let svc = Arc::new(InspectTekkenService {
        codec,
        grammar,
        raw_output: raw.to_string(),
        last_req: Mutex::new(None),
        last_rendered: Mutex::new(None),
    });
    let app = build_router(svc.clone());

    let workspace_note_schema = json!({
        "type": "object",
        "properties": {
            "aliases": {"type": "array", "items": {"type": "string"}},
            "anchor": {"type": "string"},
            "id": {"type": "string"},
            "name": {"type": "string"},
            "op": {"type": "string", "enum": ["area", "finding", "question", "note"]},
            "status": {"type": "string"},
            "summary": {"type": "string"}
        },
        "required": ["op"]
    });

    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "mistral-5-nano-test",
                        "max_tokens": 256,
                        "stream": true,
                        "thinking": {"type": "adaptive"},
                        "output_config": {"effort": "max"},
                        "tools": [
                            {
                                "name": "workspace_note",
                                "description": "Update investigation board",
                                "input_schema": workspace_note_schema
                            },
                            {
                                "name": "deferred_search",
                                "description": "Deferred helper",
                                "defer_loading": true,
                                "input_schema": {
                                    "type": "object",
                                    "properties": {"q": {"type": "string"}},
                                    "required": ["q"]
                                }
                            }
                        ],
                        "messages": [
                            {"role": "user", "content": "Inspect repo"},
                            {
                                "role": "assistant",
                                "content": [
                                    {"type": "redacted_thinking", "data": "opaque"},
                                    {"type": "tool_use", "id": "toolu_1", "name": "tool_search", "input": {}}
                                ]
                            },
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "tool_result",
                                        "tool_use_id": "toolu_1",
                                        "content": [
                                            {"type": "text", "text": "line one"},
                                            {"type": "text", "text": "line two"},
                                            {"type": "tool_reference", "tool_name": "deferred_search"}
                                        ]
                                    }
                                ]
                            }
                        ]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let sse_raw = String::from_utf8(
        resp.into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    let frames = parse_sse(&sse_raw);
    let mut thinking_acc = String::new();
    let mut tool_json = String::new();
    for (ev, data) in &frames {
        if ev.as_deref() == Some("content_block_delta") {
            let v: Value = serde_json::from_str(data).unwrap();
            match v["delta"]["type"].as_str() {
                Some("thinking_delta") => {
                    thinking_acc.push_str(v["delta"]["thinking"].as_str().unwrap_or(""));
                }
                Some("input_json_delta") => {
                    tool_json.push_str(v["delta"]["partial_json"].as_str().unwrap_or(""));
                }
                _ => {}
            }
        }
    }
    assert_eq!(thinking_acc, "Checking board state");
    let parsed_args: Value = serde_json::from_str(&tool_json).unwrap();
    assert_eq!(parsed_args["op"], "area");
    assert_eq!(parsed_args["id"], "repo_overview");
    assert_eq!(parsed_args["name"], "Repo Overview");
    assert_eq!(parsed_args["status"], "in_progress");

    let captured_req = svc.last_req.lock().unwrap().clone().unwrap();
    assert!(captured_req.enable_thinking);
    assert_eq!(captured_req.reasoning_effort.as_deref(), Some("max"));
    assert_eq!(captured_req.prompt_tools.len(), 1);
    assert_eq!(captured_req.tools.len(), 2);

    let rendered = svc.last_rendered.lock().unwrap().clone().unwrap();
    assert!(rendered.contains("[MODEL_SETTINGS]{\"reasoning_effort\": \"max\"}[/MODEL_SETTINGS]"));
    assert!(rendered.contains("line one\nline two\nLoaded tools: deferred_search"));
    assert!(!rendered.contains("\"type\":\"text\""));
    let second_avail = rendered.rfind("[AVAILABLE_TOOLS]").unwrap();
    let tool_res_pos = rendered.find("[TOOL_RESULTS]").unwrap();
    assert!(second_avail < tool_res_pos);
    assert!(rendered[second_avail..tool_res_pos].contains("deferred_search"));

    let resp_none_keep = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .header("x-strata-keep-tool-prefix", "1")
                .body(Body::from(
                    json!({
                        "model": "mistral-5-nano-test",
                        "max_tokens": 64,
                        "tool_choice": {"type": "none"},
                        "tools": [{
                            "name": "workspace_note",
                            "description": "Update investigation board",
                            "input_schema": workspace_note_schema
                        }],
                        "messages": [{"role": "user", "content": "Just summarize"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp_none_keep.status(), StatusCode::OK);
    let keep_req = svc.last_req.lock().unwrap().clone().unwrap();
    assert_eq!(keep_req.tool_choice, ToolChoice::None);
    assert!(keep_req.keep_tool_prefix);
    assert_eq!(keep_req.prompt_tools.len(), 1);
    assert!(keep_req.tools.is_empty());
    let keep_rendered = svc.last_rendered.lock().unwrap().clone().unwrap();
    assert!(keep_rendered.contains("[AVAILABLE_TOOLS]"));

    let idle_resp = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/control/idle-release")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(idle_resp.status(), StatusCode::OK);
    let idle_val: Value =
        serde_json::from_slice(&idle_resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(idle_val["already_released"], true);
}

fn test_base64_encode(data: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((n >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

fn test_crc32(data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

fn test_adler32(data: &[u8]) -> u32 {
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    for &b in data {
        s1 = (s1 + b as u32) % 65521;
        s2 = (s2 + s1) % 65521;
    }
    (s2 << 16) | s1
}

fn test_png_chunk(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + payload.len());
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(payload);
    let mut crc_in = Vec::with_capacity(4 + payload.len());
    crc_in.extend_from_slice(kind);
    crc_in.extend_from_slice(payload);
    out.extend_from_slice(&test_crc32(&crc_in).to_be_bytes());
    out
}

fn make_colored_square_png(w: usize, h: usize, fg: [u8; 3], bg: [u8; 3]) -> Vec<u8> {
    let row_bytes = w * 3;
    let mut raw = Vec::with_capacity(h * (1 + row_bytes));
    for y in 0..h {
        raw.push(0);
        for x in 0..w {
            let in_sq = x >= w / 4 && x < (3 * w) / 4 && y >= h / 4 && y < (3 * h) / 4;
            if in_sq {
                raw.extend_from_slice(&fg);
            } else {
                raw.extend_from_slice(&bg);
            }
        }
    }
    let mut zlib = Vec::new();
    zlib.push(0x78);
    zlib.push(0x01);
    let mut pos = 0usize;
    while pos < raw.len() {
        let len = (raw.len() - pos).min(65535);
        zlib.push(if pos + len == raw.len() { 1 } else { 0 });
        let l16 = len as u16;
        zlib.extend_from_slice(&l16.to_le_bytes());
        zlib.extend_from_slice(&(!l16).to_le_bytes());
        zlib.extend_from_slice(&raw[pos..pos + len]);
        pos += len;
    }
    zlib.extend_from_slice(&test_adler32(&raw).to_be_bytes());
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&(w as u32).to_be_bytes());
    ihdr.extend_from_slice(&(h as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    let mut out = Vec::new();
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    out.extend_from_slice(&test_png_chunk(b"IHDR", &ihdr));
    out.extend_from_slice(&test_png_chunk(b"IDAT", &zlib));
    out.extend_from_slice(&test_png_chunk(b"IEND", &[]));
    out
}

fn make_red_square_on_blue_png(w: usize, h: usize) -> Vec<u8> {
    make_colored_square_png(w, h, [240, 20, 20], [20, 60, 240])
}

fn make_minimal_jpeg_header(width: u16, height: u16) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&[0xff, 0xd8]);
    out.extend_from_slice(&[0xff, 0xc0, 0x00, 0x11, 0x08]);
    out.extend_from_slice(&height.to_be_bytes());
    out.extend_from_slice(&width.to_be_bytes());
    out.extend_from_slice(&[3, 1, 0x11, 0, 2, 0x11, 0, 3, 0x11, 0]);
    out.extend_from_slice(&[0xff, 0xd9]);
    out
}

#[tokio::test]
async fn multimodal_openai_and_anthropic_protocol_decoding_and_validation() {
    let png = make_red_square_on_blue_png(56, 56);
    let png_b64 = test_base64_encode(&png);
    let jpg = make_minimal_jpeg_header(84, 56);
    let jpg_b64 = test_base64_encode(&jpg);

    struct CaptureService {
        captured: Arc<Mutex<Vec<GenerationRequest>>>,
    }
    impl InferenceService for CaptureService {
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
                vram_used_mib: 0,
                vram_free_mib: 0,
                ram_pool_mib: 0,
                expert_hit_pct: 100.0,
                active_requests: 0,
                loop_breaker_events: 0,
            }
        }
        fn swap_abl4(&self, req: SwapAbl4Request) -> Result<ControlAck, ServerError> {
            Ok(ControlAck {
                applied: false,
                active_path: req.path,
                scale: req.scale.unwrap_or(1.0),
            })
        }
        fn swap_lora(&self, req: SwapLoraRequest) -> Result<ControlAck, ServerError> {
            Ok(ControlAck {
                applied: false,
                active_path: req.path,
                scale: req.scale.unwrap_or(1.0),
            })
        }
        fn set_debug_taps(&self, _req: DebugTapConfig) -> Result<DebugTapStatus, ServerError> {
            Ok(DebugTapStatus::default())
        }
        fn get_debug_taps(&self) -> DebugTapStatus {
            DebugTapStatus::default()
        }
        fn generate(&self, req: GenerationRequest) -> Result<GenerationStream, ServerError> {
            self.captured.lock().unwrap().push(req);
            let (tx, rx) = mpsc::channel(16);
            let _ = tx.try_send(GenerationEvent::PromptUsage { prompt_tokens: 16 });
            let _ = tx.try_send(GenerationEvent::TextDelta("red square on blue".to_string()));
            let _ = tx.try_send(GenerationEvent::Done(GenerationSummary {
                stop: GenerationStop::Stop,
                stop_sequence: None,
                usage: TokenUsage {
                    prompt_tokens: 16,
                    completion_tokens: 4,
                },
                metrics: GenerationMetrics::default(),
            }));
            Ok(rx)
        }
    }
    let captured = Arc::new(Mutex::new(Vec::<GenerationRequest>::new()));
    let svc = Arc::new(CaptureService {
        captured: captured.clone(),
    });
    let app = build_router(svc);

    let oai_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "mistral-5-nano",
                        "messages": [{
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "Describe these images"},
                                {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{png_b64}")}},
                                {"type": "image_url", "image_url": {"url": format!("data:image/jpeg;base64,{jpg_b64}")}}
                            ]
                        }]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(oai_resp.status(), StatusCode::OK);

    let ant_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "mistral-5-nano",
                        "max_tokens": 64,
                        "messages": [{
                            "role": "user",
                            "content": [
                                {
                                    "type": "image",
                                    "source": {
                                        "type": "base64",
                                        "media_type": "image/png",
                                        "data": png_b64
                                    }
                                },
                                {"type": "text", "text": "What shape is shown?"}
                            ]
                        }]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(ant_resp.status(), StatusCode::OK);

    let reqs = captured.lock().unwrap().clone();
    assert_eq!(reqs.len(), 2);
    assert_eq!(reqs[0].images.len(), 2);
    assert_eq!(reqs[0].images[0].media_type, "image/png");
    assert_eq!(reqs[0].images[0].bytes, png);
    assert_eq!(reqs[0].images[1].media_type, "image/jpeg");
    assert_eq!(reqs[0].images[1].bytes, jpg);
    assert_eq!(reqs[0].messages[0].images.len(), 2);
    assert_eq!(reqs[0].messages[0].content_parts.len(), 3);

    assert_eq!(reqs[1].images.len(), 1);
    assert_eq!(reqs[1].images[0].media_type, "image/png");
    assert_eq!(reqs[1].images[0].bytes, png);
    assert_eq!(reqs[1].messages[0].images.len(), 1);
    assert_eq!(reqs[1].messages[0].content_parts.len(), 2);

    let bad_uri = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "mistral-5-nano",
                        "messages": [{
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": "ftp:not-a-data-uri"}}
                            ]
                        }]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(bad_uri.status(), StatusCode::BAD_REQUEST);

    let bad_ant = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "mistral-5-nano",
                        "max_tokens": 32,
                        "messages": [{
                            "role": "user",
                            "content": [{
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/png",
                                    "data": "!!!not-base64!!!"
                                }
                            }]
                        }]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(bad_ant.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn live_mistral5_multimodal_openai_and_anthropic_e2e() {
    let model_path = std::path::PathBuf::from(
        "/mnt/models/mistral-5-nano-basalt/Mistral-5-Nano-Preview-MXFP4.basalt",
    );
    if !model_path.exists() {
        eprintln!("skipping live_mistral5_multimodal_openai_and_anthropic_e2e: model missing");
        return;
    }

    let zswap_pages = || -> u64 {
        std::fs::read_to_string("/sys/kernel/mm/zswap/stored_pages")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(0)
    };

    let codec: Arc<dyn ChatCodec> =
        Arc::new(caldera_codec::MistralTekkenCodec::from_basalt_file(&model_path).unwrap());
    let policy = caldera_core::PolicyConfig::default_for(model_path.clone());
    let engine = Arc::new(caldera_core::CalderaEngine::load(policy).unwrap());
    assert!(engine.has_vision());

    struct LiveTestService {
        engine: Arc<caldera_core::CalderaEngine>,
        codec: Arc<dyn ChatCodec>,
    }

    impl InferenceService for LiveTestService {
        fn list_models(&self) -> Vec<ModelDescriptor> {
            vec![ModelDescriptor {
                id: "mistral-5-nano".to_string(),
                created: 1_700_000_000,
                owned_by: "caldera".to_string(),
            }]
        }
        fn telemetry(&self) -> TelemetryMetadata {
            let t = self.engine.telemetry();
            TelemetryMetadata {
                active_model: t.active_model,
                vram_used_mib: t.vram_used_mib,
                vram_free_mib: t.vram_free_mib,
                ram_pool_mib: t.ram_pool_mib,
                expert_hit_pct: t.expert_hit_pct,
                active_requests: t.active_requests,
                loop_breaker_events: t.loop_breaker_events,
            }
        }
        fn swap_abl4(&self, req: SwapAbl4Request) -> Result<ControlAck, ServerError> {
            Ok(ControlAck {
                applied: false,
                active_path: req.path,
                scale: req.scale.unwrap_or(1.0),
            })
        }
        fn swap_lora(&self, req: SwapLoraRequest) -> Result<ControlAck, ServerError> {
            Ok(ControlAck {
                applied: false,
                active_path: req.path,
                scale: req.scale.unwrap_or(1.0),
            })
        }
        fn set_debug_taps(&self, _req: DebugTapConfig) -> Result<DebugTapStatus, ServerError> {
            Ok(DebugTapStatus::default())
        }
        fn get_debug_taps(&self) -> DebugTapStatus {
            DebugTapStatus::default()
        }
        fn generate(&self, req: GenerationRequest) -> Result<GenerationStream, ServerError> {
            let render_req = ChatRenderRequest {
                messages: req.messages.clone(),
                tools: req.prompt_tools.clone(),
                add_generation_prompt: true,
                enable_thinking: Some(req.enable_thinking),
                reasoning_effort: req.reasoning_effort.clone(),
                json_schema: req.json_schema.clone(),
            };
            let rendered = self
                .codec
                .render_chat(&render_req)
                .map_err(|e| ServerError::BadRequest(e.to_string()))?;
            let prompt_tokens = self
                .codec
                .encode(&rendered)
                .map_err(|e| ServerError::BadRequest(e.to_string()))?;
            let max_new = req.max_tokens.unwrap_or(64) as usize;
            let eos = self.codec.eos_token_ids().to_vec();
            let mut banned = Vec::new();
            if !req.enable_thinking
                && let Ok(ids) = self.codec.encode("[THINK]")
                && ids.len() == 1
            {
                banned.push(ids[0]);
            }
            let (tx, rx) = mpsc::channel(128);
            let engine = self.engine.clone();
            let codec = self.codec.clone();
            let p_len = prompt_tokens.len() as u32;
            tokio::task::spawn_blocking(move || {
                let _ = tx.blocking_send(GenerationEvent::PromptUsage {
                    prompt_tokens: p_len,
                });
                let mut gen_ids = Vec::new();
                let mut decoded_prev = String::new();
                let sampling = caldera_core::SamplingParams::greedy();
                let run = engine.run_generation_lazy_mask(
                    &prompt_tokens,
                    max_new,
                    sampling,
                    caldera_core::RequestPriority::Interactive,
                    false,
                    &banned,
                    true,
                    || false,
                    |_| Ok(()),
                    |step| {
                        if eos.contains(&step.token_id) {
                            return Ok(false);
                        }
                        gen_ids.push(step.token_id);
                        let full = codec.decode(&gen_ids).unwrap_or_default();
                        if let Some(delta) = full.strip_prefix(&decoded_prev)
                            && !delta.is_empty()
                        {
                            let _ = tx.blocking_send(GenerationEvent::TextDelta(delta.to_string()));
                            decoded_prev = full;
                        }
                        Ok(true)
                    },
                );
                match run {
                    Ok(res) => {
                        let _ = tx.blocking_send(GenerationEvent::Done(GenerationSummary {
                            stop: if res.hit_max_tokens {
                                GenerationStop::Length
                            } else {
                                GenerationStop::Stop
                            },
                            stop_sequence: None,
                            usage: TokenUsage {
                                prompt_tokens: res.prompt_tokens as u32,
                                completion_tokens: res.generated_tokens.len() as u32,
                            },
                            metrics: GenerationMetrics::default(),
                        }));
                    }
                    Err(_) => {
                        let _ = tx.blocking_send(GenerationEvent::Abort {
                            reason: AbortReason::InternalError,
                            usage: TokenUsage {
                                prompt_tokens: p_len,
                                completion_tokens: gen_ids.len() as u32,
                            },
                        });
                    }
                }
            });
            Ok(rx)
        }
    }

    let svc = Arc::new(LiveTestService {
        engine: engine.clone(),
        codec,
    });
    let app = build_router(svc);

    let warm_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "mistral-5-nano",
                        "temperature": 0.0,
                        "max_tokens": 32,
                        "messages": [{"role": "user", "content": "Count from 1 to 15 separated by spaces."}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(warm_resp.status(), StatusCode::OK);
    let _ = warm_resp.into_body().collect().await.unwrap();

    let vram_before = engine.telemetry().vram_used_mib;
    let zswap_before = zswap_pages();

    let png = make_red_square_on_blue_png(224, 224);
    let png_b64 = test_base64_encode(&png);
    let png_yg = make_colored_square_png(224, 224, [245, 235, 20], [20, 190, 40]);
    let png_yg_b64 = test_base64_encode(&png_yg);

    let oai_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "mistral-5-nano",
                        "temperature": 0.0,
                        "max_tokens": 48,
                        "messages": [{
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{png_b64}")}},
                                {"type": "text", "text": "What geometric shape and two colors are in this image? Answer in one short sentence."}
                            ]
                        }]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(oai_resp.status(), StatusCode::OK);
    let oai_body: Value =
        serde_json::from_slice(&oai_resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    let oai_text = oai_body["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or("");
    let oai_lc = oai_text.to_ascii_lowercase();
    let vram_after_oai = engine.telemetry().vram_used_mib;
    println!("LIVE OpenAI multimodal response (vram={vram_after_oai} MiB): {oai_text}");
    assert!(
        oai_lc.contains("red") && oai_lc.contains("blue"),
        "expected OpenAI visual description to mention red and blue, got: {oai_text}"
    );

    let ant_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "mistral-5-nano",
                        "temperature": 0.0,
                        "max_tokens": 48,
                        "messages": [{
                            "role": "user",
                            "content": [
                                {
                                    "type": "image",
                                    "source": {
                                        "type": "base64",
                                        "media_type": "image/png",
                                        "data": png_b64
                                    }
                                },
                                {"type": "text", "text": "State the shape in the center and the background color briefly."}
                            ]
                        }]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(ant_resp.status(), StatusCode::OK);
    let ant_body: Value =
        serde_json::from_slice(&ant_resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    let ant_text = ant_body["content"][0]["text"].as_str().unwrap_or("");
    let ant_lc = ant_text.to_ascii_lowercase();
    let vram_after_ant1 = engine.telemetry().vram_used_mib;
    println!("LIVE Anthropic multimodal response (vram={vram_after_ant1} MiB): {ant_text}");
    assert!(
        ant_lc.contains("red") && ant_lc.contains("blue"),
        "expected Anthropic visual description to mention red and blue, got: {ant_text}"
    );

    let ant_yg_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "mistral-5-nano",
                        "temperature": 0.0,
                        "max_tokens": 48,
                        "messages": [{
                            "role": "user",
                            "content": [
                                {
                                    "type": "image",
                                    "source": {
                                        "type": "base64",
                                        "media_type": "image/png",
                                        "data": png_yg_b64
                                    }
                                },
                                {"type": "text", "text": "State the shape in the center and the background color briefly."}
                            ]
                        }]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(ant_yg_resp.status(), StatusCode::OK);
    let ant_yg_body: Value =
        serde_json::from_slice(&ant_yg_resp.into_body().collect().await.unwrap().to_bytes())
            .unwrap();
    let ant_yg_text = ant_yg_body["content"][0]["text"].as_str().unwrap_or("");
    let ant_yg_lc = ant_yg_text.to_ascii_lowercase();
    let vram_after_ant2 = engine.telemetry().vram_used_mib;
    println!("LIVE Anthropic second-image response (vram={vram_after_ant2} MiB): {ant_yg_text}");
    assert!(
        ant_yg_lc.contains("yellow") && ant_yg_lc.contains("green"),
        "expected second image description to mention yellow and green, got: {ant_yg_text}"
    );

    assert!(
        vram_after_ant1 <= vram_after_oai && vram_after_ant2 <= vram_after_oai,
        "VRAM leaked across multimodal requests: oai={vram_after_oai} MiB ant1={vram_after_ant1} MiB ant2={vram_after_ant2} MiB"
    );

    let zswap_after = zswap_pages();
    println!(
        "LIVE multimodal resource check: vram_warm={vram_before} MiB oai={vram_after_oai} MiB ant1={vram_after_ant1} MiB ant2={vram_after_ant2} MiB zswap_before={zswap_before} zswap_after={zswap_after}"
    );
    assert!(
        zswap_after <= zswap_before,
        "zswap grew during multimodal requests: before={zswap_before} after={zswap_after}"
    );
}
