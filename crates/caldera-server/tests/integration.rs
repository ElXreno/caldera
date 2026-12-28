use axum::body::Body;
use axum::http::{Request, StatusCode};
use caldera_codec::{
    ChatCodec, ChatDialect, ChatRenderRequest, GrammarEngine, HfChatCodec, LazyGrammarConfig,
    MaskAction, StreamingToolParser, ToolParserConfig,
};
use caldera_server::{
    AbortReason, ControlAck, DebugTapConfig, DebugTapStatus, GenerationEvent, GenerationMetrics,
    GenerationRequest, GenerationStop, GenerationStream, GenerationSummary, InferenceService,
    ModelDescriptor, ProfileControlRequest, ProfileControlResponse, ServerError, SwapAbl4Request,
    SwapLoraRequest, TelemetryMetadata, TokenUsage, ToolChoice, build_router,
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
            ..TelemetryMetadata::default()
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
                .send(GenerationEvent::PromptUsage {
                    prompt_tokens,
                    cached_tokens: 0,
                })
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
            ..TelemetryMetadata::default()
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
                .send(GenerationEvent::PromptUsage {
                    prompt_tokens,
                    cached_tokens: 0,
                })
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
    assert!(oai_raw.contains("\"reasoning_content\""));
    assert_eq!(
        *svc.last_reasoning_effort.lock().unwrap(),
        Some("high".to_string())
    );
    let oai_frames = parse_sse(&oai_raw);
    assert_eq!(oai_frames.last().unwrap().1, "[DONE]");
    let mut oai_reasoning_acc = String::new();
    let mut oai_tool_arg_deltas = 0usize;
    let mut oai_tool_args_acc = String::new();
    for (_, data) in &oai_frames[..oai_frames.len() - 1] {
        let val: Value = serde_json::from_str(data).unwrap();
        for ch in val["choices"].as_array().unwrap() {
            assert_only_keys(
                &ch["delta"],
                &["role", "content", "reasoning_content", "tool_calls"],
            );
            if let Some(rc) = ch["delta"]["reasoning_content"].as_str() {
                oai_reasoning_acc.push_str(rc);
            }
            if let Some(tcs) = ch["delta"]["tool_calls"].as_array() {
                for tc in tcs {
                    if let Some(a) = tc["function"]["arguments"].as_str()
                        && !a.is_empty()
                    {
                        oai_tool_arg_deltas += 1;
                        oai_tool_args_acc.push_str(a);
                    }
                }
            }
        }
    }
    assert_eq!(oai_reasoning_acc, "secret reasoning");
    assert!(oai_tool_arg_deltas >= 2);
    let oai_args: Value = serde_json::from_str(&oai_tool_args_acc).unwrap();
    assert_eq!(oai_args["city"], "Paris");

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
    let mut tool_args_deltas = 0usize;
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
                        tool_args_deltas += 1;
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
    assert!(tool_args_deltas >= 2);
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
                expert_hit_pct: 100.0,
                ..TelemetryMetadata::default()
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
                    .send(GenerationEvent::PromptUsage {
                        prompt_tokens,
                        cached_tokens: 0,
                    })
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

fn make_valid_solid_jpeg(width: u16, height: u16) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&[0xff, 0xd8]);
    out.extend_from_slice(&[0xff, 0xdb, 0x00, 0x43, 0x00]);
    out.extend_from_slice(&[1u8; 64]);
    out.extend_from_slice(&[0xff, 0xc0, 0x00, 0x11, 0x08]);
    out.extend_from_slice(&height.to_be_bytes());
    out.extend_from_slice(&width.to_be_bytes());
    out.extend_from_slice(&[3, 1, 0x11, 0, 2, 0x11, 0, 3, 0x11, 0]);
    let mut dc_counts = [0u8; 16];
    dc_counts[0] = 1;
    out.extend_from_slice(&[0xff, 0xc4, 0x00, 20, 0x00]);
    out.extend_from_slice(&dc_counts);
    out.push(0x00);
    let mut ac_counts = [0u8; 16];
    ac_counts[0] = 1;
    out.extend_from_slice(&[0xff, 0xc4, 0x00, 20, 0x10]);
    out.extend_from_slice(&ac_counts);
    out.push(0x00);
    out.extend_from_slice(&[
        0xff, 0xda, 0x00, 0x0c, 0x03, 1, 0x00, 2, 0x00, 3, 0x00, 0, 63, 0,
    ]);
    let mcu_cols = (width as usize).div_ceil(8);
    let mcu_rows = (height as usize).div_ceil(8);
    let total_bits = mcu_cols * mcu_rows * 6;
    let zero_bytes = total_bits.div_ceil(8);
    out.extend(std::iter::repeat_n(0x00u8, zero_bytes));
    out.extend_from_slice(&[0xff, 0xd9]);
    out
}

#[tokio::test]
async fn multimodal_openai_and_anthropic_protocol_decoding_and_validation() {
    let png = make_red_square_on_blue_png(56, 56);
    let png_b64 = test_base64_encode(&png);
    let jpg = make_valid_solid_jpeg(84, 56);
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
                expert_hit_pct: 100.0,
                ..TelemetryMetadata::default()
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
            let _ = tx.try_send(GenerationEvent::PromptUsage {
                prompt_tokens: 16,
                cached_tokens: 0,
            });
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
    let Ok(raw_path) = std::env::var("CALDERA_TEST_MISTRAL5_MODEL") else {
        return;
    };
    let model_path = std::path::PathBuf::from(raw_path);
    if !model_path.exists() {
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
                host_vmm_mapped_mib: t.host_vmm_mapped_mib,
                host_vmm_total_mib: t.host_vmm_total_mib,
                disk_fallback_reads: t.disk_fallback_reads,
                disk_fallback_ms: t.disk_fallback_ms,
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
                    cached_tokens: 0,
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

type MockScriptFn = Arc<dyn Fn(&GenerationRequest, mpsc::Sender<GenerationEvent>) + Send + Sync>;

struct Wave4MockService {
    captured_gen: Arc<Mutex<Vec<GenerationRequest>>>,
    captured_rerank: Arc<Mutex<Vec<caldera_server::RerankRequest>>>,
    script: MockScriptFn,
}

impl Wave4MockService {
    fn new(
        f: impl Fn(&GenerationRequest, mpsc::Sender<GenerationEvent>) + Send + Sync + 'static,
    ) -> Self {
        Self {
            captured_gen: Arc::new(Mutex::new(Vec::new())),
            captured_rerank: Arc::new(Mutex::new(Vec::new())),
            script: Arc::new(f),
        }
    }
}

impl InferenceService for Wave4MockService {
    fn list_models(&self) -> Vec<ModelDescriptor> {
        vec![ModelDescriptor {
            id: "test-model".to_string(),
            created: 1_700_000_000,
            owned_by: "caldera".to_string(),
        }]
    }

    fn telemetry(&self) -> TelemetryMetadata {
        TelemetryMetadata {
            active_model: "test-model".to_string(),
            vram_used_mib: 8192,
            vram_free_mib: 16384,
            ram_pool_mib: 4096,
            expert_hit_pct: 92.5,
            active_requests: 0,
            loop_breaker_events: 1,
            ..TelemetryMetadata::default()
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
        self.captured_gen.lock().unwrap().push(req.clone());
        let (tx, rx) = mpsc::channel(64);
        (self.script)(&req, tx);
        Ok(rx)
    }

    fn embeddings(
        &self,
        req: caldera_server::EmbeddingsRequest,
    ) -> Result<caldera_server::EmbeddingsResponse, ServerError> {
        let count = req.inputs.len().max(req.token_inputs.len());
        let data = (0..count)
            .map(|idx| caldera_server::EmbeddingItem {
                index: idx,
                embedding: vec![1.0f32, -2.5f32, 0.25f32],
            })
            .collect();
        Ok(caldera_server::EmbeddingsResponse {
            model: req.model.unwrap_or_else(|| "embed-test".to_string()),
            data,
            prompt_tokens: 7,
            borrow_ms: 0.1,
            compute_ms: 1.0,
            total_ms: 1.2,
        })
    }

    fn rerank(
        &self,
        req: caldera_server::RerankRequest,
    ) -> Result<caldera_server::RerankResponse, ServerError> {
        self.captured_rerank.lock().unwrap().push(req.clone());
        Ok(caldera_server::RerankResponse {
            model: req.model.unwrap_or_else(|| "rerank-test".to_string()),
            results: vec![caldera_server::RerankResultItem {
                index: 0,
                relevance_score: 0.9,
            }],
            prompt_tokens: 10,
            borrow_ms: 0.1,
            compute_ms: 1.0,
            total_ms: 1.2,
        })
    }
}

#[tokio::test]
async fn wave4_json_rejection_openai_anthropic_aux_errors_and_request_ids() {
    let svc = Arc::new(Wave4MockService::new(|_, tx| {
        tokio::spawn(async move {
            let _ = tx.send(GenerationEvent::TextDelta("ok".to_string())).await;
            let _ = tx
                .send(GenerationEvent::Done(GenerationSummary {
                    stop: GenerationStop::Stop,
                    stop_sequence: None,
                    usage: TokenUsage {
                        prompt_tokens: 20,
                        completion_tokens: 5,
                    },
                    metrics: GenerationMetrics {
                        cached_tokens: 12,
                        ttft_ms: 15.0,
                        dec_tok_s: 80.0,
                        expert_hit_pct: 95.0,
                        mtp_accepted: 3,
                        mtp_drafts: 4,
                        batch_size: 1,
                    },
                }))
                .await;
        });
    }));
    let app = build_router(svc.clone());

    for (uri, expected_key) in [
        ("/v1/chat/completions", "error"),
        ("/v1/messages", "error"),
        ("/v1/embeddings", "error"),
        ("/v1/rerank", "error"),
        ("/v1/control/adapters/abl4", "error"),
    ] {
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(uri)
                    .header("content-type", "application/json")
                    .header("x-request-id", "custom-req-42")
                    .body(Body::from("{broken json"))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "failed on {uri}");
        assert_eq!(resp.headers().get("x-request-id").unwrap(), "custom-req-42");
        let val: Value =
            serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert!(
            val.get(expected_key).is_some(),
            "missing {expected_key} on {uri}"
        );
    }

    let empty_req_tc = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "test-model",
                        "tool_choice": "required",
                        "tools": [],
                        "messages": [{"role": "user", "content": "hi"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(empty_req_tc.status(), StatusCode::BAD_REQUEST);

    let oai_ok = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "test-model",
                        "chat_template_kwargs": { "enable_thinking": true },
                        "min_p": 0.05,
                        "top_k": 40,
                        "seed": 1234,
                        "presence_penalty": 0.2,
                        "frequency_penalty": 0.3,
                        "repetition_penalty": 1.1,
                        "messages": [
                            {"role": "assistant", "content": "prev", "reasoning_content": "old thought"},
                            {"role": "user", "content": "next"}
                        ]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(oai_ok.status(), StatusCode::OK);
    assert!(oai_ok.headers().get("x-request-id").is_some());
    let oai_val: Value =
        serde_json::from_slice(&oai_ok.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(
        oai_val["usage"]["prompt_tokens_details"]["cached_tokens"],
        12
    );
    assert!(
        oai_val["choices"][0]["message"]
            .get("reasoning_content")
            .is_none()
    );

    let captured = svc.captured_gen.lock().unwrap().last().cloned().unwrap();
    assert!(captured.enable_thinking);
    assert_eq!(captured.min_p, Some(0.05));
    assert_eq!(captured.top_k, Some(40));
    assert_eq!(captured.seed, Some(1234));
    assert_eq!(captured.presence_penalty, Some(0.2));
    assert_eq!(captured.frequency_penalty, Some(0.3));
    assert_eq!(captured.repetition_penalty, Some(1.1));
    assert_eq!(
        captured.messages[0].reasoning_content.as_deref(),
        Some("old thought")
    );

    let emb_b64 = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/embeddings")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "input": [[1, 2, 3], [4, 5]],
                        "encoding_format": "base64"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(emb_b64.status(), StatusCode::OK);
    let emb_val: Value =
        serde_json::from_slice(&emb_b64.into_body().collect().await.unwrap().to_bytes()).unwrap();
    let encoded_vec = emb_val["data"][0]["embedding"].as_str().unwrap();
    let raw_bytes = caldera_codec::decode_base64(encoded_vec).unwrap();
    assert_eq!(raw_bytes.len(), 12);
    assert_eq!(
        f32::from_le_bytes(raw_bytes[0..4].try_into().unwrap()),
        1.0f32
    );
    assert_eq!(
        f32::from_le_bytes(raw_bytes[4..8].try_into().unwrap()),
        -2.5f32
    );

    let rr_empty_q = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/rerank")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({"query": "   ", "documents": ["doc"]}).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(rr_empty_q.status(), StatusCode::BAD_REQUEST);

    let rr_top0 = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/rerank")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({"query": "rust", "documents": ["doc"], "top_n": 0}).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(rr_top0.status(), StatusCode::OK);
    let rr_top0_val: Value =
        serde_json::from_slice(&rr_top0.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(rr_top0_val["results"].as_array().unwrap().len(), 0);
    assert!(svc.captured_rerank.lock().unwrap().is_empty());

    let rr_inst = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/rerank")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "query": "rust",
                        "documents": ["doc"],
                        "instruction": "Prefer systems docs"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(rr_inst.status(), StatusCode::OK);
    assert_eq!(
        svc.captured_rerank.lock().unwrap()[0]
            .instruction
            .as_deref(),
        Some("Prefer systems docs")
    );
}

#[tokio::test]
async fn wave4_anthropic_ordering_server_tools_is_error_cache_signature_and_internal_error() {
    let svc = Arc::new(Wave4MockService::new(|_, tx| {
        tokio::spawn(async move {
            let _ = tx
                .send(GenerationEvent::PromptUsage {
                    prompt_tokens: 100,
                    cached_tokens: 70,
                })
                .await;
            let _ = tx
                .send(GenerationEvent::ThinkingDelta("deep plan".to_string()))
                .await;
            let _ = tx
                .send(GenerationEvent::TextDelta("done".to_string()))
                .await;
            let _ = tx
                .send(GenerationEvent::Done(GenerationSummary {
                    stop: GenerationStop::Stop,
                    stop_sequence: None,
                    usage: TokenUsage {
                        prompt_tokens: 100,
                        completion_tokens: 12,
                    },
                    metrics: GenerationMetrics {
                        cached_tokens: 70,
                        ..GenerationMetrics::default()
                    },
                }))
                .await;
        });
    }));
    let app = build_router(svc.clone());

    let png_b64 = test_base64_encode(&make_red_square_on_blue_png(32, 32));
    let sse_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "test-model",
                        "max_tokens": 128,
                        "stream": true,
                        "thinking": {"type": "enabled", "budget_tokens": 64},
                        "tools": [
                            {"type": "web_search_20250305", "name": "web_search"}
                        ],
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "tool_result", "tool_use_id": "toolu_1", "is_error": true, "content": "boom"},
                                    {"type": "text", "text": "Fix the error"},
                                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png_b64}}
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
    assert_eq!(sse_resp.status(), StatusCode::OK);
    let raw = String::from_utf8(
        sse_resp
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    let frames = parse_sse(&raw);
    assert!(frames.iter().any(|(ev, data)| {
        ev.as_deref() == Some("content_block_delta")
            && serde_json::from_str::<Value>(data).unwrap()["delta"]["type"] == "signature_delta"
    }));
    let msg_delta = frames
        .iter()
        .find(|(ev, _)| ev.as_deref() == Some("message_delta"))
        .unwrap();
    let md_val: Value = serde_json::from_str(&msg_delta.1).unwrap();
    assert_eq!(md_val["usage"]["input_tokens"], 30);
    assert_eq!(md_val["usage"]["cache_read_input_tokens"], 70);
    assert_eq!(md_val["usage"]["cache_creation_input_tokens"], 0);

    let captured = svc.captured_gen.lock().unwrap().last().cloned().unwrap();
    assert_eq!(captured.messages.len(), 2);
    assert_eq!(captured.messages[0].role, caldera_codec::ChatRole::Tool);
    assert!(captured.messages[0].is_error);
    assert_eq!(captured.messages[1].role, caldera_codec::ChatRole::User);
    assert_eq!(captured.messages[1].content, "Fix the error");
    assert_eq!(captured.messages[1].images.len(), 1);

    let err_svc = Arc::new(Wave4MockService::new(|_, tx| {
        tokio::spawn(async move {
            let _ = tx
                .send(GenerationEvent::TextDelta("partial".to_string()))
                .await;
            let _ = tx
                .send(GenerationEvent::Abort {
                    reason: AbortReason::InternalError,
                    usage: TokenUsage {
                        prompt_tokens: 10,
                        completion_tokens: 2,
                    },
                })
                .await;
        });
    }));
    let err_app = build_router(err_svc);
    let oai_err_sse = err_app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "test-model",
                        "stream": true,
                        "messages": [{"role": "user", "content": "hi"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    let oai_err_raw = String::from_utf8(
        oai_err_sse
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    assert!(!oai_err_raw.contains("\"finish_reason\":\"length\""));
    assert!(oai_err_raw.contains("\"type\":\"api_error\""));
    assert!(oai_err_raw.contains("[DONE]"));

    let anth_err_sse = err_app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "test-model",
                        "max_tokens": 64,
                        "stream": true,
                        "messages": [{"role": "user", "content": "hi"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    let anth_err_raw = String::from_utf8(
        anth_err_sse
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    let anth_err_frames = parse_sse(&anth_err_raw);
    assert!(
        anth_err_frames
            .iter()
            .any(|(ev, _)| ev.as_deref() == Some("error"))
    );
    assert_eq!(
        anth_err_frames.last().unwrap().0.as_deref(),
        Some("message_stop")
    );
}

#[tokio::test]
async fn wave4_web_ui_monitor_cancel_shutdown_and_image_stripping() {
    use std::sync::atomic::{AtomicBool, Ordering};

    let observed_cancel: Arc<Mutex<Option<Arc<AtomicBool>>>> = Arc::new(Mutex::new(None));
    let observed_clone = Arc::clone(&observed_cancel);
    let svc = Arc::new(Wave4MockService::new(move |req, tx| {
        let cancel = Arc::clone(&req.cancel);
        *observed_clone.lock().unwrap() = Some(Arc::clone(&cancel));
        let slow = req.messages.iter().any(|m| m.content.contains("SLOW"));
        tokio::spawn(async move {
            let _ = tx
                .send(GenerationEvent::PromptUsage {
                    prompt_tokens: 16,
                    cached_tokens: 0,
                })
                .await;
            let _ = tx
                .send(GenerationEvent::PrefillProgress {
                    done: 16,
                    total: 16,
                    tok_s: 1200.0,
                })
                .await;
            let _ = tx
                .send(GenerationEvent::TextDelta("hello".to_string()))
                .await;
            if slow {
                for _ in 0..100 {
                    if cancel.load(Ordering::Acquire) {
                        return;
                    }
                    tokio::time::sleep(std::time::Duration::from_millis(10)).await;
                }
            }
            let _ = tx
                .send(GenerationEvent::Done(GenerationSummary {
                    stop: GenerationStop::Stop,
                    stop_sequence: None,
                    usage: TokenUsage {
                        prompt_tokens: 16,
                        completion_tokens: 3,
                    },
                    metrics: GenerationMetrics::default(),
                }))
                .await;
        });
    }));

    let shutdown = Arc::new(tokio::sync::Notify::new());
    let shutdown_flag = Arc::new(AtomicBool::new(false));
    let app = caldera_server::build_router_with_shutdown(
        svc.clone(),
        caldera_server::ServerConfig::default(),
        Arc::clone(&shutdown),
        Arc::clone(&shutdown_flag),
    );

    for (uri, ct_prefix) in [
        ("/", "text/html"),
        ("/web/app.css", "text/css"),
        ("/web/app.js", "application/javascript"),
        ("/web/monitor.js", "application/javascript"),
    ] {
        let resp = app
            .clone()
            .oneshot(Request::builder().uri(uri).body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "asset {uri} failed");
        let ct = resp
            .headers()
            .get("content-type")
            .unwrap()
            .to_str()
            .unwrap();
        assert!(ct.starts_with(ct_prefix));
        let txt = String::from_utf8(
            resp.into_body()
                .collect()
                .await
                .unwrap()
                .to_bytes()
                .to_vec(),
        )
        .unwrap();
        assert!(!txt.contains("http://"));
        assert!(!txt.contains("https://"));
    }

    let traversal = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/web/..%2FCargo.toml")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(traversal.status(), StatusCode::NOT_FOUND);

    let png_b64 = test_base64_encode(&make_red_square_on_blue_png(56, 56));
    let oai_img_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .header("x-request-id", "img-req-1")
                .body(Body::from(
                    json!({
                        "model": "test-model",
                        "messages": [{
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "describe"},
                                {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{png_b64}")}}
                            ]
                        }]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(oai_img_resp.status(), StatusCode::OK);

    let detail_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/ui/requests/img-req-1")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(detail_resp.status(), StatusCode::OK);
    let detail_str = String::from_utf8(
        detail_resp
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    assert!(!detail_str.contains(&png_b64));
    assert!(detail_str.contains("[image: 56x56 png, "));
    assert!(detail_str.contains("blake3:"));

    let state_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/ui/state")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(state_resp.status(), StatusCode::OK);
    let state_val: Value =
        serde_json::from_slice(&state_resp.into_body().collect().await.unwrap().to_bytes())
            .unwrap();
    assert_eq!(state_val["telemetry"]["active_model"], "test-model");
    assert_eq!(state_val["models"][0]["residency"], "CoResidentVram");

    let clear_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/ui/requests/clear")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(clear_resp.status(), StatusCode::OK);
    let clear_val: Value =
        serde_json::from_slice(&clear_resp.into_body().collect().await.unwrap().to_bytes())
            .unwrap();
    assert_eq!(clear_val["cleared"], 1);

    let slow_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .header("x-request-id", "slow-req-1")
                .body(Body::from(
                    json!({
                        "model": "test-model",
                        "stream": true,
                        "messages": [{"role": "user", "content": "SLOW"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(slow_resp.status(), StatusCode::OK);

    let cancel_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/ui/requests/slow-req-1/cancel")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(cancel_resp.status(), StatusCode::OK);
    let cflag = observed_cancel.lock().unwrap().clone().unwrap();
    assert!(cflag.load(Ordering::Acquire));

    let body_drop_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .header("x-request-id", "slow-ant-drop")
                .body(Body::from(
                    json!({
                        "model": "test-model",
                        "max_tokens": 64,
                        "stream": true,
                        "messages": [{"role": "user", "content": "SLOW"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    drop(body_drop_resp);
    tokio::time::sleep(std::time::Duration::from_millis(40)).await;
    let cflag2 = observed_cancel.lock().unwrap().clone().unwrap();
    assert!(cflag2.load(Ordering::Acquire));

    let custom_dir =
        std::env::temp_dir().join(format!("caldera-web-override-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&custom_dir);
    std::fs::create_dir_all(&custom_dir).unwrap();
    std::fs::write(
        custom_dir.join("index.html"),
        "<html>custom-override</html>",
    )
    .unwrap();
    let custom_app = caldera_server::build_router_with_config(
        svc,
        caldera_server::ServerConfig {
            web_dir: Some(custom_dir.clone()),
            ui_monitor_enabled: true,
        },
    );
    let ov_resp = custom_app
        .oneshot(Request::builder().uri("/").body(Body::empty()).unwrap())
        .await
        .unwrap();
    let ov_body = String::from_utf8(
        ov_resp
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    assert_eq!(ov_body, "<html>custom-override</html>");
    let _ = std::fs::remove_dir_all(&custom_dir);
}

struct MultiModelControlMock {
    slots: Mutex<Vec<caldera_server::ModelRuntimeState>>,
    taps: Mutex<std::collections::HashMap<String, DebugTapStatus>>,
    abl4_calls: Mutex<Vec<SwapAbl4Request>>,
    lora_calls: Mutex<Vec<SwapLoraRequest>>,
    idle_calls: Mutex<Vec<Option<String>>>,
}

impl MultiModelControlMock {
    fn new() -> Self {
        Self {
            slots: Mutex::new(vec![
                caldera_server::ModelRuntimeState {
                    id: "model-alpha".to_string(),
                    residency: caldera_server::ModelResidency::CoResidentVram,
                    active: true,
                    vram_mib: 6144,
                    ram_mib: 2048,
                    host_ram_mib: 2048,
                    ctx_size: Some(262_144),
                    kv_dtype: Some("fp8".to_string()),
                    active_requests: 0,
                    last_used_ms: 1000,
                    aliases: vec!["alpha".to_string()],
                    is_default: true,
                    role: Some("llm".to_string()),
                },
                caldera_server::ModelRuntimeState {
                    id: "model-beta".to_string(),
                    residency: caldera_server::ModelResidency::Cold,
                    active: false,
                    vram_mib: 0,
                    ram_mib: 0,
                    host_ram_mib: 0,
                    ctx_size: Some(524_288),
                    kv_dtype: Some("nvfp4".to_string()),
                    active_requests: 0,
                    last_used_ms: 0,
                    aliases: vec!["beta".to_string()],
                    is_default: false,
                    role: Some("llm".to_string()),
                },
            ]),
            taps: Mutex::new(std::collections::HashMap::new()),
            abl4_calls: Mutex::new(Vec::new()),
            lora_calls: Mutex::new(Vec::new()),
            idle_calls: Mutex::new(Vec::new()),
        }
    }

    fn resolve_idx(
        slots: &[caldera_server::ModelRuntimeState],
        model: Option<&str>,
    ) -> Result<usize, ServerError> {
        let needle = model.map(str::trim).filter(|s| !s.is_empty());
        match needle {
            None => Ok(0),
            Some(name) => slots
                .iter()
                .position(|s| s.id == name || s.aliases.iter().any(|a| a == name))
                .ok_or_else(|| ServerError::NotFound(format!("unknown model '{name}'"))),
        }
    }
}

impl InferenceService for MultiModelControlMock {
    fn list_models(&self) -> Vec<ModelDescriptor> {
        self.slots
            .lock()
            .unwrap()
            .iter()
            .map(|s| ModelDescriptor {
                id: s.id.clone(),
                created: 1_700_000_000,
                owned_by: "caldera".to_string(),
            })
            .collect()
    }

    fn telemetry(&self) -> TelemetryMetadata {
        let slots = self.slots.lock().unwrap();
        let active_model = slots
            .iter()
            .find(|s| s.residency == caldera_server::ModelResidency::CoResidentVram)
            .map(|s| s.id.clone())
            .unwrap_or_default();
        let vram_used_mib: u64 = slots.iter().map(|s| s.vram_mib).sum();
        let ram_pool_mib: u64 = slots.iter().map(|s| s.host_ram_mib).sum();
        TelemetryMetadata {
            active_model,
            vram_used_mib,
            vram_free_mib: 24_576u64.saturating_sub(vram_used_mib),
            ram_pool_mib,
            host_vmm_mapped_mib: 8192,
            host_vmm_total_mib: 16_384,
            disk_fallback_reads: 12,
            disk_fallback_ms: 4.5,
            expert_hit_pct: 92.5,
            active_requests: 0,
            loop_breaker_events: 0,
        }
    }

    fn control_telemetry(&self) -> caldera_server::ControlTelemetryResponse {
        let base = self.telemetry();
        let models = self
            .models_state()
            .iter()
            .map(caldera_server::ModelSlotTelemetry::from_runtime_state)
            .collect();
        caldera_server::ControlTelemetryResponse {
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
            vram_broker: Some(caldera_server::VramBrokerTelemetry {
                budget_mib: 22_528,
                headroom_mib: 1_331,
                slab_mib: 256,
                total_physical_slabs: 32,
                free_physical_slabs: 6,
                transient_slabs: 2,
                swap_count: 14,
                reclaim_count: 3,
            }),
            host_memory_broker: Some(caldera_server::HostMemoryBrokerTelemetry {
                cgroup_max_mib: Some(90_112),
                cgroup_current_mib: Some(18_432),
                mem_available_mib: 65_536,
                psi_some_avg10: Some(0.12),
                tier_mib: [128, 4096, 8192, 1024],
                evictions_by_tier: [5, 1, 0, 0],
                last_ram_event: Some(caldera_server::HostMemoryEventTelemetry {
                    kind: "shrink".to_string(),
                    reason: "psi_high".to_string(),
                    tier: 2,
                    bytes: 512 << 20,
                    avail_mib: 12_288,
                    timestamp_ms: 1_700_000_000_000,
                }),
            }),
            gpu_scheduler: Some(caldera_server::GpuSchedulerTelemetry {
                queued_interactive: 1,
                queued_aux: 0,
                queued_background: 2,
                total_quanta: 420,
                aux_promotions: 3,
                round_robin_switches: 88,
            }),
        }
    }

    fn swap_abl4(&self, req: SwapAbl4Request) -> Result<ControlAck, ServerError> {
        let slots = self.slots.lock().unwrap();
        let _ = Self::resolve_idx(&slots, req.model.as_deref())?;
        self.abl4_calls.lock().unwrap().push(req.clone());
        Ok(ControlAck {
            applied: true,
            active_path: req.path,
            scale: req.scale.unwrap_or(1.0),
        })
    }

    fn swap_lora(&self, req: SwapLoraRequest) -> Result<ControlAck, ServerError> {
        let slots = self.slots.lock().unwrap();
        let _ = Self::resolve_idx(&slots, req.model.as_deref())?;
        self.lora_calls.lock().unwrap().push(req.clone());
        Ok(ControlAck {
            applied: true,
            active_path: req.path,
            scale: req.scale.unwrap_or(1.0),
        })
    }

    fn set_debug_taps(&self, req: DebugTapConfig) -> Result<DebugTapStatus, ServerError> {
        let slots = self.slots.lock().unwrap();
        let idx = Self::resolve_idx(&slots, req.model.as_deref())?;
        let key = slots[idx].id.clone();
        let st = DebugTapStatus {
            enabled: req.enabled,
            layers: req.layers,
            capture_hidden: req.capture_hidden,
            capture_router_logits: req.capture_router_logits,
            capture_final_logits: req.capture_final_logits,
            overhead_active: req.enabled,
        };
        self.taps.lock().unwrap().insert(key, st.clone());
        Ok(st)
    }

    fn get_debug_taps(&self) -> DebugTapStatus {
        self.get_debug_taps_for(None)
    }

    fn get_debug_taps_for(&self, model: Option<&str>) -> DebugTapStatus {
        let slots = self.slots.lock().unwrap();
        let Ok(idx) = Self::resolve_idx(&slots, model) else {
            return DebugTapStatus::default();
        };
        let key = &slots[idx].id;
        self.taps
            .lock()
            .unwrap()
            .get(key)
            .cloned()
            .unwrap_or_default()
    }

    fn idle_release_model(
        &self,
        model: Option<&str>,
    ) -> Result<caldera_server::IdleReleaseAck, ServerError> {
        self.idle_calls
            .lock()
            .unwrap()
            .push(model.map(ToOwned::to_owned));
        match model.map(str::trim).filter(|s| !s.is_empty()) {
            Some(id) => self.unload_model(id),
            None => {
                let mut slots = self.slots.lock().unwrap();
                let mut any = false;
                for s in slots.iter_mut() {
                    if s.residency != caldera_server::ModelResidency::Cold {
                        s.residency = caldera_server::ModelResidency::Cold;
                        s.active = false;
                        s.vram_mib = 0;
                        s.ram_mib = 0;
                        s.host_ram_mib = 0;
                        any = true;
                    }
                }
                Ok(caldera_server::IdleReleaseAck {
                    released: any,
                    already_released: !any,
                    active_requests: 0,
                    vram_used_mib: 0,
                })
            }
        }
    }

    fn generate(&self, _req: GenerationRequest) -> Result<GenerationStream, ServerError> {
        Err(ServerError::NotFound("mock control only".to_string()))
    }

    fn models_state(&self) -> Vec<caldera_server::ModelRuntimeState> {
        self.slots.lock().unwrap().clone()
    }

    fn ui_state(&self) -> caldera_server::ServiceUiSnapshot {
        let tel = self.control_telemetry();
        caldera_server::ServiceUiSnapshot {
            telemetry: self.telemetry(),
            models: self.models_state(),
            slots: Vec::new(),
            hardware: caldera_server::HardwareMemoryState::default(),
            vram_broker: tel.vram_broker,
            host_memory_broker: tel.host_memory_broker,
            gpu_scheduler: tel.gpu_scheduler,
        }
    }

    fn load_model(&self, model_id: &str) -> Result<caldera_server::ModelRuntimeState, ServerError> {
        let mut slots = self.slots.lock().unwrap();
        let idx = Self::resolve_idx(&slots, Some(model_id))?;
        slots[idx].residency = caldera_server::ModelResidency::CoResidentVram;
        slots[idx].active = true;
        slots[idx].vram_mib = 8192;
        slots[idx].ram_mib = 2048;
        slots[idx].host_ram_mib = 2048;
        slots[idx].last_used_ms = 2000;
        Ok(slots[idx].clone())
    }

    fn demote_model(
        &self,
        model_id: &str,
    ) -> Result<caldera_server::ModelRuntimeState, ServerError> {
        let mut slots = self.slots.lock().unwrap();
        let idx = Self::resolve_idx(&slots, Some(model_id))?;
        slots[idx].residency = caldera_server::ModelResidency::WarmRam;
        slots[idx].active = false;
        slots[idx].vram_mib = 0;
        slots[idx].ram_mib = 10_240;
        slots[idx].host_ram_mib = 10_240;
        Ok(slots[idx].clone())
    }

    fn unload_model(&self, model_id: &str) -> Result<caldera_server::IdleReleaseAck, ServerError> {
        let mut slots = self.slots.lock().unwrap();
        let idx = Self::resolve_idx(&slots, Some(model_id))?;
        let was_loaded = slots[idx].residency != caldera_server::ModelResidency::Cold;
        slots[idx].residency = caldera_server::ModelResidency::Cold;
        slots[idx].active = false;
        slots[idx].vram_mib = 0;
        slots[idx].ram_mib = 0;
        slots[idx].host_ram_mib = 0;
        let rem_vram: u64 = slots.iter().map(|s| s.vram_mib).sum();
        Ok(caldera_server::IdleReleaseAck {
            released: was_loaded,
            already_released: !was_loaded,
            active_requests: 0,
            vram_used_mib: rem_vram,
        })
    }
}

#[tokio::test]
async fn stage_b3b_model_scoped_controls_demote_and_expanded_telemetry_json() {
    let svc = Arc::new(MultiModelControlMock::new());
    let app = build_router(Arc::clone(&svc));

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
    let tel: Value =
        serde_json::from_slice(&tel_resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_only_keys(
        &tel,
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
    assert_eq!(tel["host_vmm_mapped_mib"], 8192);
    assert_eq!(tel["host_vmm_total_mib"], 16_384);
    assert_eq!(tel["disk_fallback_reads"], 12);
    assert_eq!(tel["disk_fallback_ms"], 4.5);
    assert_eq!(
        tel["host_memory_broker"]["last_ram_event"]["kind"],
        "shrink"
    );
    assert_eq!(
        tel["host_memory_broker"]["last_ram_event"]["reason"],
        "psi_high"
    );
    assert_eq!(tel["host_memory_broker"]["last_ram_event"]["tier"], 2);
    assert_eq!(
        tel["host_memory_broker"]["last_ram_event"]["bytes"],
        512 << 20
    );
    assert_eq!(tel["models"].as_array().unwrap().len(), 2);
    assert_eq!(tel["models"][0]["id"], "model-alpha");
    assert_eq!(tel["models"][0]["state"], "co_resident_vram");
    assert_eq!(tel["models"][0]["vram_mib"], 6144);
    assert_eq!(tel["models"][0]["host_ram_mib"], 2048);
    assert_eq!(tel["models"][0]["is_default"], true);
    assert_eq!(tel["models"][0]["aliases"], json!(["alpha"]));
    assert_eq!(tel["models"][1]["state"], "cold");
    assert_eq!(tel["vram_broker"]["budget_mib"], 22_528);
    assert_eq!(tel["vram_broker"]["free_physical_slabs"], 6);
    assert_eq!(tel["vram_broker"]["transient_slabs"], 2);
    assert_eq!(tel["vram_broker"]["swap_count"], 14);
    assert_eq!(tel["vram_broker"]["reclaim_count"], 3);
    assert_eq!(tel["host_memory_broker"]["cgroup_max_mib"], 90_112);
    assert_eq!(
        tel["host_memory_broker"]["tier_mib"],
        json!([128, 4096, 8192, 1024])
    );
    assert_eq!(
        tel["host_memory_broker"]["evictions_by_tier"],
        json!([5, 1, 0, 0])
    );
    assert_eq!(tel["gpu_scheduler"]["total_quanta"], 420);
    assert_eq!(tel["gpu_scheduler"]["aux_promotions"], 3);
    assert_eq!(tel["gpu_scheduler"]["round_robin_switches"], 88);

    let load_beta = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/control/models/beta/load")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(load_beta.status(), StatusCode::OK);
    let load_val: Value =
        serde_json::from_slice(&load_beta.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(load_val["id"], "model-beta");
    assert_eq!(load_val["residency"], "CoResidentVram");

    let demote_beta = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/control/models/model-beta/demote")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(demote_beta.status(), StatusCode::OK);
    let demote_val: Value =
        serde_json::from_slice(&demote_beta.into_body().collect().await.unwrap().to_bytes())
            .unwrap();
    assert_eq!(demote_val["residency"], "WarmRam");
    assert_eq!(demote_val["vram_mib"], 0);
    assert_eq!(demote_val["host_ram_mib"], 10_240);

    let ui_demote = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/ui/models/alpha/demote")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(ui_demote.status(), StatusCode::OK);

    let ui_state_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/ui/state")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(ui_state_resp.status(), StatusCode::OK);
    let ui_val: Value = serde_json::from_slice(
        &ui_state_resp
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes(),
    )
    .unwrap();
    assert_eq!(ui_val["models"][0]["residency"], "WarmRam");
    assert_eq!(ui_val["vram_broker"]["total_physical_slabs"], 32);
    assert_eq!(ui_val["host_memory_broker"]["mem_available_mib"], 65_536);
    assert_eq!(ui_val["gpu_scheduler"]["queued_background"], 2);

    let abl_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/control/adapters/abl4")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({"model": "beta", "path": "/path/to/b.abl4", "scale": 0.75}).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(abl_resp.status(), StatusCode::OK);
    assert_eq!(
        svc.abl4_calls.lock().unwrap()[0].model.as_deref(),
        Some("beta")
    );

    let lora_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/control/adapters/lora")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({"model": "alpha", "path": "/path/to/a.lora", "scale": 0.5}).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(lora_resp.status(), StatusCode::OK);
    assert_eq!(
        svc.lora_calls.lock().unwrap()[0].model.as_deref(),
        Some("alpha")
    );

    let taps_beta = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/control/debug/taps")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({"model": "beta", "enabled": true, "layers": [2, 4]}).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(taps_beta.status(), StatusCode::OK);

    let get_taps_beta = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/control/debug/taps?model=beta")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let tb_val: Value = serde_json::from_slice(
        &get_taps_beta
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes(),
    )
    .unwrap();
    assert_eq!(tb_val["enabled"], true);
    assert_eq!(tb_val["layers"], json!([2, 4]));

    let get_taps_alpha = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/control/debug/taps?model=alpha")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let ta_val: Value = serde_json::from_slice(
        &get_taps_alpha
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes(),
    )
    .unwrap();
    assert_eq!(ta_val["enabled"], false);

    let idle_scoped = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/control/idle-release")
                .header("content-type", "application/json")
                .body(Body::from(json!({"model": "beta"}).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(idle_scoped.status(), StatusCode::OK);
    let is_val: Value =
        serde_json::from_slice(&idle_scoped.into_body().collect().await.unwrap().to_bytes())
            .unwrap();
    assert_eq!(is_val["released"], true);

    let idle_empty_json = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/control/idle-release")
                .header("content-type", "application/json")
                .body(Body::from("{}"))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(idle_empty_json.status(), StatusCode::OK);

    let idle_no_body = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/control/idle-release")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(idle_no_body.status(), StatusCode::OK);

    let unload_ctrl = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/control/models/alpha/unload")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(unload_ctrl.status(), StatusCode::OK);

    let js_resp = app
        .oneshot(
            Request::builder()
                .uri("/web/app.js")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let js_body = String::from_utf8(
        js_resp
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    assert!(js_body.contains("/demote"));
    assert!(js_body.contains("hw-vram-broker-stats"));
    assert!(js_body.contains("hw-host-broker-stats"));
    assert!(js_body.contains("hw-sched-stats"));
    assert!(js_body.contains("PrefixRam"));
    assert!(js_body.contains("WarmRamStandby"));
    assert!(js_body.contains("HostExpertVmm"));
    assert!(js_body.contains("AccountedPinned"));
}

struct StageCMockService {
    gen_fn: Box<dyn Fn(GenerationRequest) -> Result<GenerationStream, ServerError> + Send + Sync>,
    captured: Mutex<Vec<GenerationRequest>>,
}

impl StageCMockService {
    fn new(
        f: impl Fn(GenerationRequest) -> Result<GenerationStream, ServerError> + Send + Sync + 'static,
    ) -> Self {
        Self {
            gen_fn: Box::new(f),
            captured: Mutex::new(Vec::new()),
        }
    }
}

impl InferenceService for StageCMockService {
    fn resolve_model_name(&self, requested: &str) -> Option<String> {
        match requested.trim() {
            "" | "mistral5" | "mistral-5-nano" => Some("mistral-5-nano".to_string()),
            "glimmer" | "muse-glimmer-1.5-30b" => Some("muse-glimmer-1.5-30b".to_string()),
            _ => None,
        }
    }

    fn list_models(&self) -> Vec<ModelDescriptor> {
        vec![
            ModelDescriptor {
                id: "mistral-5-nano".to_string(),
                created: 1_700_000_000,
                owned_by: "caldera".to_string(),
            },
            ModelDescriptor {
                id: "muse-glimmer-1.5-30b".to_string(),
                created: 1_700_000_000,
                owned_by: "caldera".to_string(),
            },
        ]
    }

    fn telemetry(&self) -> TelemetryMetadata {
        TelemetryMetadata::default()
    }

    fn swap_abl4(&self, _req: SwapAbl4Request) -> Result<ControlAck, ServerError> {
        Err(ServerError::NotFound("unused".to_string()))
    }

    fn swap_lora(&self, _req: SwapLoraRequest) -> Result<ControlAck, ServerError> {
        Err(ServerError::NotFound("unused".to_string()))
    }

    fn set_debug_taps(&self, _req: DebugTapConfig) -> Result<DebugTapStatus, ServerError> {
        Err(ServerError::NotFound("unused".to_string()))
    }

    fn get_debug_taps(&self) -> DebugTapStatus {
        DebugTapStatus::default()
    }

    fn generate(&self, req: GenerationRequest) -> Result<GenerationStream, ServerError> {
        self.captured.lock().unwrap().push(req.clone());
        (self.gen_fn)(req)
    }
}

#[tokio::test]
async fn stage_c_anthropic_message_start_cache_usage_and_canonical_model_id() {
    let svc = Arc::new(StageCMockService::new(|_req| {
        let (tx, rx) = mpsc::channel(32);
        tokio::spawn(async move {
            let _ = tx
                .send(GenerationEvent::PromptUsage {
                    prompt_tokens: 500,
                    cached_tokens: 380,
                })
                .await;
            let _ = tx
                .send(GenerationEvent::TextDelta("cached hello".to_string()))
                .await;
            let _ = tx
                .send(GenerationEvent::Done(GenerationSummary {
                    stop: GenerationStop::Stop,
                    stop_sequence: None,
                    usage: TokenUsage {
                        prompt_tokens: 500,
                        completion_tokens: 6,
                    },
                    metrics: GenerationMetrics {
                        cached_tokens: 380,
                        ..GenerationMetrics::default()
                    },
                }))
                .await;
        });
        Ok(rx)
    }));
    let app = build_router(Arc::clone(&svc));

    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .header("x-request-id", "stagec-anth-cache")
                .body(Body::from(
                    json!({
                        "model": "mistral5",
                        "max_tokens": 64,
                        "stream": true,
                        "messages": [{"role": "user", "content": "hi"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let raw = String::from_utf8(
        resp.into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    let frames = parse_sse(&raw);
    let msg_start = frames
        .iter()
        .find(|(ev, _)| ev.as_deref() == Some("message_start"))
        .unwrap();
    let ms_val: Value = serde_json::from_str(&msg_start.1).unwrap();
    assert_eq!(ms_val["message"]["model"], "mistral-5-nano");
    assert_eq!(ms_val["message"]["usage"]["input_tokens"], 120);
    assert_eq!(ms_val["message"]["usage"]["cache_read_input_tokens"], 380);
    assert_eq!(ms_val["message"]["usage"]["cache_creation_input_tokens"], 0);

    let msg_delta = frames
        .iter()
        .find(|(ev, _)| ev.as_deref() == Some("message_delta"))
        .unwrap();
    let md_val: Value = serde_json::from_str(&msg_delta.1).unwrap();
    assert_eq!(md_val["usage"]["input_tokens"], 120);
    assert_eq!(md_val["usage"]["cache_read_input_tokens"], 380);

    let mon_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/ui/requests/stagec-anth-cache")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let mon_val: Value =
        serde_json::from_slice(&mon_resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(mon_val["model"], "mistral-5-nano");

    let oai_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .header("x-request-id", "stagec-oai-alias")
                .body(Body::from(
                    json!({
                        "model": "glimmer",
                        "messages": [{"role": "user", "content": "hi"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(oai_resp.status(), StatusCode::OK);
    let oai_val: Value =
        serde_json::from_slice(&oai_resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(oai_val["model"], "muse-glimmer-1.5-30b");
}

#[tokio::test]
async fn stage_c_tool_choice_none_effort_without_thinking_redacted_and_raw_openai_args() {
    let svc = Arc::new(StageCMockService::new(|_req| {
        let (tx, rx) = mpsc::channel(16);
        let _ = tx.try_send(GenerationEvent::TextDelta("ok".to_string()));
        let _ = tx.try_send(GenerationEvent::Done(GenerationSummary {
            stop: GenerationStop::Stop,
            stop_sequence: None,
            usage: TokenUsage {
                prompt_tokens: 10,
                completion_tokens: 1,
            },
            metrics: GenerationMetrics::default(),
        }));
        Ok(rx)
    }));
    let app = build_router(Arc::clone(&svc));

    let anth_default_keep = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "mistral5",
                        "max_tokens": 64,
                        "output_config": {"effort": "high"},
                        "effort": "max",
                        "tool_choice": {"type": "none"},
                        "tools": [{
                            "name": "read_file",
                            "input_schema": {"type": "object", "properties": {}}
                        }],
                        "messages": [
                            {"role": "user", "content": "step 1"},
                            {
                                "role": "assistant",
                                "content": [{"type": "redacted_thinking", "data": "opaque"}]
                            },
                            {"role": "user", "content": "summarize"}
                        ]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(anth_default_keep.status(), StatusCode::OK);
    let cap1 = svc.captured.lock().unwrap().last().cloned().unwrap();
    assert!(cap1.keep_tool_prefix);
    assert_eq!(cap1.prompt_tools.len(), 1);
    assert!(cap1.tools.is_empty());
    assert!(!cap1.enable_thinking);
    assert_eq!(cap1.reasoning_effort, None);
    assert_eq!(cap1.messages.len(), 3);
    assert_eq!(cap1.messages[1].role, caldera_codec::ChatRole::Assistant);
    assert_eq!(cap1.messages[1].content, "");

    let anth_strip = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .header("x-caldera-keep-tool-prefix", "false")
                .body(Body::from(
                    json!({
                        "model": "mistral5",
                        "max_tokens": 64,
                        "tool_choice": {"type": "none"},
                        "tools": [{
                            "name": "read_file",
                            "input_schema": {"type": "object", "properties": {}}
                        }],
                        "messages": [{"role": "user", "content": "summarize"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(anth_strip.status(), StatusCode::OK);
    let cap2 = svc.captured.lock().unwrap().last().cloned().unwrap();
    assert!(!cap2.keep_tool_prefix);
    assert!(cap2.prompt_tools.is_empty());
    assert!(cap2.tools.is_empty());

    let oai_none_keep_and_raw_args = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "mistral5",
                        "tool_choice": "none",
                        "tools": [{
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "parameters": {"type": "object", "properties": {}}
                            }
                        }],
                        "messages": [
                            {"role": "user", "content": "check"},
                            {
                                "role": "assistant",
                                "content": null,
                                "tool_calls": [
                                    {
                                        "id": "call_ok",
                                        "type": "function",
                                        "function": {
                                            "name": "read_file",
                                            "arguments": "{\"path\":\"a.rs\"}"
                                        }
                                    },
                                    {
                                        "id": "call_trunc",
                                        "type": "function",
                                        "function": {
                                            "name": "read_file",
                                            "arguments": "{\"path\":\"b.rs"
                                        }
                                    }
                                ]
                            },
                            {"role": "user", "content": "continue"}
                        ]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(oai_none_keep_and_raw_args.status(), StatusCode::OK);
    let cap3 = svc.captured.lock().unwrap().last().cloned().unwrap();
    assert!(cap3.keep_tool_prefix);
    assert_eq!(cap3.prompt_tools.len(), 1);
    assert!(cap3.tools.is_empty());
    assert_eq!(
        cap3.messages[1].tool_calls[0].arguments,
        json!({"path": "a.rs"})
    );
    assert_eq!(
        cap3.messages[1].tool_calls[1].arguments,
        Value::String("{\"path\":\"b.rs".to_string())
    );

    let oai_strip = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .header("x-caldera-keep-tool-prefix", "false")
                .body(Body::from(
                    json!({
                        "model": "mistral5",
                        "tool_choice": "none",
                        "tools": [{
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "parameters": {"type": "object", "properties": {}}
                            }
                        }],
                        "messages": [{"role": "user", "content": "summarize"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(oai_strip.status(), StatusCode::OK);
    let cap4 = svc.captured.lock().unwrap().last().cloned().unwrap();
    assert!(!cap4.keep_tool_prefix);
    assert!(cap4.prompt_tools.is_empty());
}

#[tokio::test]
async fn stage_c_tool_call_aborted_after_start_emits_sse_error_and_open_block_id_checked() {
    let abort_svc = Arc::new(StageCMockService::new(|_req| {
        let (tx, rx) = mpsc::channel(32);
        tokio::spawn(async move {
            let _ = tx
                .send(GenerationEvent::PromptUsage {
                    prompt_tokens: 40,
                    cached_tokens: 10,
                })
                .await;
            let _ = tx
                .send(GenerationEvent::ToolCallStart {
                    index: 0,
                    id: "call_1".to_string(),
                    name: "edit_file".to_string(),
                })
                .await;
            let _ = tx
                .send(GenerationEvent::ToolCallArgsDelta {
                    index: 0,
                    id: "call_wrong".to_string(),
                    delta: "{\"bad\":true}".to_string(),
                })
                .await;
            let _ = tx
                .send(GenerationEvent::ToolCallArgsDelta {
                    index: 0,
                    id: "call_1".to_string(),
                    delta: "{\"path\":\"src".to_string(),
                })
                .await;
            let _ = tx
                .send(GenerationEvent::Abort {
                    reason: AbortReason::RetryableToolFailure,
                    usage: TokenUsage {
                        prompt_tokens: 40,
                        completion_tokens: 8,
                    },
                })
                .await;
        });
        Ok(rx)
    }));
    let abort_app = build_router(Arc::clone(&abort_svc));

    let anth_resp = abort_app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .header("x-request-id", "stagec-anth-tool-abort")
                .body(Body::from(
                    json!({
                        "model": "mistral5",
                        "max_tokens": 64,
                        "stream": true,
                        "messages": [{"role": "user", "content": "edit"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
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
    assert!(!anth_raw.contains("bad"));
    assert!(!anth_raw.contains("\"stop_reason\":\"max_tokens\""));
    let anth_frames = parse_sse(&anth_raw);
    assert!(anth_frames.iter().any(|(ev, data)| {
        ev.as_deref() == Some("error")
            && serde_json::from_str::<Value>(data).unwrap()["error"]["type"] == "api_error"
    }));
    let mon_anth = abort_app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/ui/requests/stagec-anth-tool-abort")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let mon_anth_val: Value =
        serde_json::from_slice(&mon_anth.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(mon_anth_val["status"], "error");
    assert_eq!(mon_anth_val["http_status"], 500);

    let oai_resp = abort_app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .header("x-request-id", "stagec-oai-tool-abort")
                .body(Body::from(
                    json!({
                        "model": "mistral5",
                        "stream": true,
                        "messages": [{"role": "user", "content": "edit"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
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
    assert!(!oai_raw.contains("\"finish_reason\":\"length\""));
    assert!(oai_raw.contains("\"type\":\"api_error\""));
    assert!(oai_raw.contains("[DONE]"));

    let max_tok_svc = Arc::new(StageCMockService::new(|_req| {
        let (tx, rx) = mpsc::channel(16);
        tokio::spawn(async move {
            let _ = tx
                .send(GenerationEvent::PromptUsage {
                    prompt_tokens: 20,
                    cached_tokens: 5,
                })
                .await;
            let _ = tx.send(GenerationEvent::TextDelta("cut".to_string())).await;
            let _ = tx
                .send(GenerationEvent::Abort {
                    reason: AbortReason::MaxTokens,
                    usage: TokenUsage {
                        prompt_tokens: 20,
                        completion_tokens: 1,
                    },
                })
                .await;
        });
        Ok(rx)
    }));
    let max_resp = build_router(max_tok_svc)
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "mistral5",
                        "max_tokens": 1,
                        "stream": true,
                        "messages": [{"role": "user", "content": "hi"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    let max_raw = String::from_utf8(
        max_resp
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    assert!(max_raw.contains("\"stop_reason\":\"max_tokens\""));
}

#[tokio::test]
async fn stage_c_disconnect_during_blocking_generate_cancels_and_cleans_monitor() {
    use std::sync::atomic::{AtomicBool, Ordering};

    let entered = Arc::new(tokio::sync::Notify::new());
    let release = Arc::new(AtomicBool::new(false));
    let seen_cancel: Arc<Mutex<Option<Arc<AtomicBool>>>> = Arc::new(Mutex::new(None));

    let entered_c = Arc::clone(&entered);
    let release_c = Arc::clone(&release);
    let seen_c = Arc::clone(&seen_cancel);
    let svc = Arc::new(StageCMockService::new(move |req| {
        *seen_c.lock().unwrap() = Some(Arc::clone(&req.cancel));
        entered_c.notify_one();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        while !req.cancel.load(Ordering::Acquire)
            && !release_c.load(Ordering::Acquire)
            && std::time::Instant::now() < deadline
        {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        Err(ServerError::ServiceUnavailable("cancelled".to_string()))
    }));
    let app = build_router(Arc::clone(&svc));

    for (uri, req_id, body) in [
        (
            "/v1/messages",
            "stagec-disconnect-anth",
            json!({
                "model": "mistral5",
                "max_tokens": 32,
                "stream": true,
                "messages": [{"role": "user", "content": "slow load"}]
            }),
        ),
        (
            "/v1/chat/completions",
            "stagec-disconnect-oai",
            json!({
                "model": "mistral5",
                "stream": true,
                "messages": [{"role": "user", "content": "slow load"}]
            }),
        ),
    ] {
        *seen_cancel.lock().unwrap() = None;
        let app_req = app.clone();
        let fut = tokio::spawn(async move {
            let _ = app_req
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri(uri)
                        .header("content-type", "application/json")
                        .header("x-request-id", req_id)
                        .body(Body::from(body.to_string()))
                        .unwrap(),
                )
                .await;
        });

        tokio::time::timeout(std::time::Duration::from_secs(2), entered.notified())
            .await
            .expect("generate did not start");
        fut.abort();
        let _ = fut.await;

        let cancel_flag = seen_cancel.lock().unwrap().clone().unwrap();
        assert!(
            cancel_flag.load(Ordering::Acquire),
            "disconnect during blocking generate must set cancel for {uri}"
        );

        let detail = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/api/ui/requests/{req_id}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(detail.status(), StatusCode::OK);
        let detail_val: Value =
            serde_json::from_slice(&detail.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        assert_eq!(detail_val["status"], "cancelled");
        assert_eq!(detail_val["http_status"], 499);

        let state_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/ui/state")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let state_val: Value =
            serde_json::from_slice(&state_resp.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        assert!(state_val["active_requests"].as_array().unwrap().is_empty());
    }
    release.store(true, Ordering::Release);
}

#[tokio::test]
async fn stage_c_ui_cancel_finishes_with_499_cancelled_not_500_api_error() {
    use std::sync::atomic::Ordering;

    let svc = Arc::new(StageCMockService::new(|req| {
        let cancel = Arc::clone(&req.cancel);
        let (tx, rx) = mpsc::channel(16);
        tokio::spawn(async move {
            let _ = tx
                .send(GenerationEvent::PromptUsage {
                    prompt_tokens: 20,
                    cached_tokens: 0,
                })
                .await;
            let _ = tx
                .send(GenerationEvent::TextDelta("working".to_string()))
                .await;
            for _ in 0..200 {
                if cancel.load(Ordering::Acquire) {
                    return;
                }
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        });
        Ok(rx)
    }));
    let app = build_router(svc);

    for (uri, req_id, body) in [
        (
            "/v1/messages",
            "stagec-ui-cancel-anth",
            json!({
                "model": "mistral5",
                "max_tokens": 64,
                "stream": true,
                "messages": [{"role": "user", "content": "wait"}]
            }),
        ),
        (
            "/v1/chat/completions",
            "stagec-ui-cancel-oai",
            json!({
                "model": "mistral5",
                "stream": true,
                "messages": [{"role": "user", "content": "wait"}]
            }),
        ),
    ] {
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(uri)
                    .header("content-type", "application/json")
                    .header("x-request-id", req_id)
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let cancel_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/api/ui/requests/{req_id}/cancel"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(cancel_resp.status(), StatusCode::OK);

        let body_raw = String::from_utf8(
            resp.into_body()
                .collect()
                .await
                .unwrap()
                .to_bytes()
                .to_vec(),
        )
        .unwrap();
        assert!(!body_raw.contains("api_error"));

        let detail = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/api/ui/requests/{req_id}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let detail_val: Value =
            serde_json::from_slice(&detail.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        assert_eq!(detail_val["status"], "cancelled");
        assert_eq!(detail_val["http_status"], 499);
    }
}

struct ProfileControlMock {
    timestamps_enabled: Mutex<bool>,
    resets: Mutex<u64>,
    last_model_query: Mutex<Option<String>>,
}

impl ProfileControlMock {
    fn new() -> Self {
        Self {
            timestamps_enabled: Mutex::new(false),
            resets: Mutex::new(0),
            last_model_query: Mutex::new(None),
        }
    }
}

impl InferenceService for ProfileControlMock {
    fn list_models(&self) -> Vec<ModelDescriptor> {
        vec![ModelDescriptor {
            id: "mistral5-demo".to_string(),
            created: 1_700_000_000,
            owned_by: "caldera".to_string(),
        }]
    }

    fn telemetry(&self) -> TelemetryMetadata {
        TelemetryMetadata {
            active_model: "mistral5-demo".to_string(),
            vram_used_mib: 16_384,
            vram_free_mib: 8_192,
            ram_pool_mib: 32_768,
            expert_hit_pct: 89.5,
            active_requests: 0,
            loop_breaker_events: 0,
            ..TelemetryMetadata::default()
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

    fn get_profile_detail(
        &self,
        model: Option<&str>,
    ) -> Result<ProfileControlResponse, ServerError> {
        *self.last_model_query.lock().unwrap() = model.map(str::to_string);
        if let Some(m) = model
            && m != "mistral5-demo"
        {
            return Err(ServerError::NotFound(format!("model '{m}' not found")));
        }
        let ts = *self.timestamps_enabled.lock().unwrap();
        let resets = *self.resets.lock().unwrap();
        Ok(ProfileControlResponse {
            model: "mistral5-demo".to_string(),
            timestamps_enabled: ts,
            profile: json!({
                "schema_version": 1,
                "resets_seen": resets,
            }),
        })
    }

    fn set_profile_control(
        &self,
        req: ProfileControlRequest,
    ) -> Result<ProfileControlResponse, ServerError> {
        if let Some(ref m) = req.model
            && m != "mistral5-demo"
        {
            return Err(ServerError::NotFound(format!("model '{m}' not found")));
        }
        if let Some(ts) = req.timestamps {
            *self.timestamps_enabled.lock().unwrap() = ts;
        }
        if req.reset.unwrap_or(false) {
            *self.resets.lock().unwrap() += 1;
        }
        self.get_profile_detail(req.model.as_deref())
    }

    fn generate(&self, _req: GenerationRequest) -> Result<GenerationStream, ServerError> {
        let (_tx, rx) = mpsc::channel(1);
        Ok(rx)
    }
}

#[tokio::test]
async fn control_profile_endpoints_and_telemetry_strict_key_set() {
    let default_svc = Arc::new(CodecBackedService::new("ok", GenerationStop::Stop, None));
    let default_app = build_router(default_svc);
    let default_get = default_app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/control/profile")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(default_get.status(), StatusCode::NOT_FOUND);

    let mock = Arc::new(ProfileControlMock::new());
    let app = build_router(Arc::clone(&mock));

    let get_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/control/profile?model=mistral5-demo")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(get_resp.status(), StatusCode::OK);
    let get_val: Value =
        serde_json::from_slice(&get_resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(get_val["model"], "mistral5-demo");
    assert_eq!(get_val["timestamps_enabled"], false);
    assert_eq!(get_val["profile"]["schema_version"], 1);
    assert_eq!(
        *mock.last_model_query.lock().unwrap(),
        Some("mistral5-demo".to_string())
    );

    let post_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/control/profile")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({"timestamps": true, "reset": true, "model": "mistral5-demo"})
                        .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(post_resp.status(), StatusCode::OK);
    let post_val: Value =
        serde_json::from_slice(&post_resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(post_val["timestamps_enabled"], true);
    assert_eq!(post_val["profile"]["resets_seen"], 1);

    let bad_model = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/control/profile?model=missing")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(bad_model.status(), StatusCode::NOT_FOUND);

    let bad_json = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/control/profile")
                .header("content-type", "application/json")
                .body(Body::from("{invalid"))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(bad_json.status(), StatusCode::BAD_REQUEST);

    let tel_resp = app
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
        serde_json::from_slice(&tel_resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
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
}
