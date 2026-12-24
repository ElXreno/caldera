pub mod dialect;
pub mod glimmer;
pub mod grammar;
pub mod hf;
pub mod parser;
pub mod schema;
pub mod tekken;
pub mod template;
pub mod vision;

pub use dialect::{
    ChatDialect, ChatMessage, ChatRenderRequest, ChatRole, DialectTags, ToolCall, ToolDefinition,
};
pub use glimmer::{
    BARE_HEADER_MAX, GLIMMER_BOS, GLIMMER_CALLS_CLOSE, GLIMMER_CALLS_OPEN, GLIMMER_END_TEXT,
    GLIMMER_EOM, GLIMMER_EOT, GLIMMER_IMAGE_END, GLIMMER_IMAGE_PAD, GLIMMER_IMAGE_START,
    GLIMMER_MESSAGE, GLIMMER_START, GLIMMER_VIDEO_PAD, GlimmerFramingIds, GlimmerParser,
    GlimmerState, M_EOM, M_EOT, M_MESSAGE, M_START, MUSE_GLIMMER_DEFAULT_PATTERN, MuseGlimmerCodec,
    normalize_muse_glimmer_effort, plan_muse_glimmer_image_cells, preprocess_glimmer_jinja,
};
pub use grammar::{
    GrammarEngine, GrammarSpec, GrammarStats, LazyGrammarConfig, LazyGrammarController, MaskAction,
    apply_mask_to_logits, build_tool_calls_schema, build_unordered_json_schema_lark,
};
pub use hf::{HfChatCodec, HfTokEnv};
pub use parser::{
    ParseEvent, ParsedToolCall, RecoveryAction, StepOutcome, StreamingToolParser, ToolParserConfig,
    unclosed_think_close_tag,
};
pub use schema::{SchemaValidationError, validate_json_schema};
pub use tekken::{MISTRAL5_TEKKEN_PATTERN, MistralTekkenCodec};
pub use template::{ChatTemplateRenderer, TokenizerConfig, normalize_mistral_reasoning_effort};
pub use vision::{
    ChatContentPart, ImageAttachment, MAX_IMAGE_PAYLOAD_BYTES, MAX_IMAGE_PIXELS,
    MistralVisionTokenSpec, PendingImageEntry, decode_base64, decode_image_base64,
    expand_mistral_image_block_tokens, format_mistral_image_block_str, has_pending_token_images,
    normalize_image_media_type, parse_data_uri_image, plan_mistral_image_cells,
    probe_image_dimensions, promote_staged_images_for_tokens, stage_rendered_images,
    take_pending_images_for_tokens,
};

use llguidance::toktrie::TokEnv;

use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum CodecError {
    #[error("codec error: {0}")]
    Invalid(String),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("tokenizer error: {0}")]
    Tokenizer(String),
    #[error("template error: {0}")]
    Template(String),
    #[error("grammar error: {0}")]
    Grammar(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LoopBreakerMode {
    Off,
    Observe,
    Nudge,
    Full,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoopAction {
    None,
    Observed,
    NudgeBanToken(u32),
    ForceCloseAndRollback { rollback_tokens: usize },
}

pub struct Ngram4Index {
    table: Vec<u32>,
    mask: usize,
    tokens: Vec<u32>,
}

impl Ngram4Index {
    pub fn new(table_pow2: usize, cap_tokens: usize) -> Self {
        let len = 1usize << table_pow2;
        Self {
            table: vec![u32::MAX; len],
            mask: len - 1,
            tokens: Vec::with_capacity(cap_tokens),
        }
    }

    #[inline]
    fn hash4(a: u32, b: u32, c: u32, d: u32) -> usize {
        let mut h = (a as u64).wrapping_mul(0x9e3779b97f4a7c15)
            ^ (b as u64).wrapping_mul(0xbf58476d1ce4e5b9)
            ^ (c as u64).wrapping_mul(0x94d049bb133111eb)
            ^ (d as u64);
        h ^= h >> 30;
        h = h.wrapping_mul(0xbf58476d1ce4e5b9);
        h ^= h >> 27;
        h as usize
    }

    pub fn push(&mut self, tok: u32) {
        let pos = self.tokens.len();
        self.tokens.push(tok);
        if pos >= 3 {
            let h = Self::hash4(
                self.tokens[pos - 3],
                self.tokens[pos - 2],
                self.tokens[pos - 1],
                tok,
            ) & self.mask;
            self.table[h] = pos as u32;
        }
    }

    pub fn draft(&self, ctx: &[u32], k: usize, out: &mut Vec<u32>) {
        out.clear();
        if ctx.len() < 4 {
            return;
        }
        let n = ctx.len();
        let h = Self::hash4(ctx[n - 4], ctx[n - 3], ctx[n - 2], ctx[n - 1]) & self.mask;
        let hit = self.table[h];
        if hit == u32::MAX {
            return;
        }
        let pos = hit as usize;
        if pos < 3 || pos + 1 >= self.tokens.len() {
            return;
        }
        if self.tokens[pos - 3] == ctx[n - 4]
            && self.tokens[pos - 2] == ctx[n - 3]
            && self.tokens[pos - 1] == ctx[n - 2]
            && self.tokens[pos] == ctx[n - 1]
        {
            let avail = (self.tokens.len() - pos - 1).min(k);
            out.extend_from_slice(&self.tokens[pos + 1..pos + 1 + avail]);
        }
    }
}

pub struct ConservativeLoopBreaker {
    pub mode: LoopBreakerMode,
    pub window: usize,
    pub max_novel_tokens: usize,
    pub min_self_overlap: f32,
    pub min_median_pmax: f32,
    tail_tokens: Vec<u32>,
    tail_pmax: Vec<f32>,
    nudges_fired: u32,
    tokens_since_nudge: usize,
}

impl ConservativeLoopBreaker {
    pub fn new(mode: LoopBreakerMode) -> Self {
        Self {
            mode,
            window: 256,
            max_novel_tokens: 3,
            min_self_overlap: 0.85,
            min_median_pmax: 0.75,
            tail_tokens: Vec::with_capacity(1024),
            tail_pmax: Vec::with_capacity(1024),
            nudges_fired: 0,
            tokens_since_nudge: 0,
        }
    }

    pub fn reset(&mut self) {
        self.tail_tokens.clear();
        self.tail_pmax.clear();
        self.nudges_fired = 0;
        self.tokens_since_nudge = 0;
    }

    pub fn observe_generated(
        &mut self,
        token: u32,
        p_max: f32,
        in_buffered_think: bool,
    ) -> LoopAction {
        if self.mode == LoopBreakerMode::Off {
            return LoopAction::None;
        }
        self.tail_tokens.push(token);
        self.tail_pmax.push(p_max);
        self.tokens_since_nudge += 1;

        let n = self.tail_tokens.len();
        if n < self.window * 2 {
            return LoopAction::None;
        }

        let prev = &self.tail_tokens[n - 2 * self.window..n - self.window];
        let curr = &self.tail_tokens[n - self.window..n];

        let prev_set: HashSet<u32> = prev.iter().copied().collect();
        let mut novel_set = HashSet::new();
        for &t in curr {
            if !prev_set.contains(&t) {
                novel_set.insert(t);
            }
        }
        if novel_set.len() > self.max_novel_tokens {
            return LoopAction::None;
        }

        let mut prev_4g: HashSet<[u32; 4]> = HashSet::with_capacity(self.window);
        for w in prev.windows(4) {
            prev_4g.insert([w[0], w[1], w[2], w[3]]);
        }
        let mut matched = 0usize;
        let total_4g = curr.len().saturating_sub(3);
        for w in curr.windows(4) {
            if prev_4g.contains(&[w[0], w[1], w[2], w[3]]) {
                matched += 1;
            }
        }
        let overlap = if total_4g > 0 {
            matched as f32 / total_4g as f32
        } else {
            0.0
        };
        if overlap < self.min_self_overlap {
            return LoopAction::None;
        }

        let mut pvals: Vec<f32> = self.tail_pmax[n - self.window..n].to_vec();
        pvals.sort_by(|a, b| a.total_cmp(b));
        let med_p = pvals[pvals.len() / 2];
        if med_p < self.min_median_pmax {
            return LoopAction::None;
        }

        match self.mode {
            LoopBreakerMode::Off => LoopAction::None,
            LoopBreakerMode::Observe => LoopAction::Observed,
            LoopBreakerMode::Nudge => {
                if self.tokens_since_nudge >= 32 {
                    self.nudges_fired += 1;
                    self.tokens_since_nudge = 0;
                    LoopAction::NudgeBanToken(token)
                } else {
                    LoopAction::None
                }
            }
            LoopBreakerMode::Full => {
                if self.nudges_fired < 2 {
                    if self.tokens_since_nudge >= 32 {
                        self.nudges_fired += 1;
                        self.tokens_since_nudge = 0;
                        return LoopAction::NudgeBanToken(token);
                    }
                    return LoopAction::None;
                }
                if in_buffered_think && self.tokens_since_nudge >= self.window {
                    LoopAction::ForceCloseAndRollback {
                        rollback_tokens: self.window * 2,
                    }
                } else {
                    LoopAction::NudgeBanToken(token)
                }
            }
        }
    }
}

pub trait ChatCodec: Send + Sync {
    fn family(&self) -> &'static str;
    fn dialect(&self) -> ChatDialect;
    fn vocab_size(&self) -> usize;
    fn eos_token_ids(&self) -> &[u32];
    fn encode(&self, text: &str) -> Result<Vec<u32>, CodecError>;
    fn decode(&self, tokens: &[u32]) -> Result<String, CodecError>;
    fn decode_raw(&self, tokens: &[u32]) -> Result<String, CodecError>;
    fn render_chat(&self, request: &ChatRenderRequest) -> Result<String, CodecError>;
    fn tok_env(&self) -> Result<TokEnv, CodecError>;
    fn encode_chat(&self, request: &ChatRenderRequest) -> Result<Vec<u32>, CodecError> {
        let rendered = self.render_chat(request)?;
        self.encode(&rendered)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};
    use std::path::Path;

    fn byte_level_tokenizer_json(dialect: ChatDialect) -> String {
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

        let special_list: Vec<&str> = match dialect {
            ChatDialect::Qwen => vec![
                "<|im_start|>",
                "<|im_end|>",
                "<|endoftext|>",
                "<think>",
                "</think>",
                "<tool_call>",
                "</tool_call>",
            ],
            ChatDialect::Llama => vec![
                "<|begin_of_text|>",
                "<|end_of_text|>",
                "<|start_header_id|>",
                "<|end_header_id|>",
                "<|eot_id|>",
                "<think>",
                "</think>",
                "<tool_call>",
                "</tool_call>",
            ],
            ChatDialect::MistralTekken => vec![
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
                "<think>",
                "</think>",
            ],
            ChatDialect::MuseGlimmer => vec![
                "<|begin_of_text|>",
                "<|end_of_text|>",
                "<|start|>",
                "<|message|>",
                "<|eom|>",
                "<|eot|>",
                "<|patch|>",
                "<|video|>",
                "<|image_start|>",
                "<|image_end|>",
            ],
        };

        let mut added_tokens = Vec::new();
        for tok in special_list {
            added_tokens.push(json!({
                "id": id,
                "content": tok,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            }));
            id += 1;
        }

        json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added_tokens,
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

    fn weather_tool() -> ToolDefinition {
        ToolDefinition {
            name: "get_weather".to_string(),
            description: Some("Get weather by city".to_string()),
            parameters: json!({
                "type": "object",
                "properties": {
                    "city": { "type": "string", "minLength": 1 },
                    "unit": { "type": "string", "enum": ["c", "f"] }
                },
                "required": ["city"],
                "additionalProperties": false
            }),
        }
    }

    #[test]
    fn loop_breaker_ignores_advancing_hex_table() {
        let mut lb = ConservativeLoopBreaker::new(LoopBreakerMode::Full);
        for i in 0..800u32 {
            let tok = if i % 4 == 3 { 10_000 + i } else { i % 4 };
            let act = lb.observe_generated(tok, 0.99, true);
            assert_eq!(act, LoopAction::None);
        }
    }

    #[test]
    fn loop_breaker_catches_dead_cycle_with_escalation() {
        let mut lb = ConservativeLoopBreaker::new(LoopBreakerMode::Full);
        let pattern = [10u32, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120];
        let mut saw_nudge = false;
        let mut saw_rollback = false;
        for step in 0..1000 {
            let tok = pattern[step % pattern.len()];
            match lb.observe_generated(tok, 0.95, true) {
                LoopAction::NudgeBanToken(_) => saw_nudge = true,
                LoopAction::ForceCloseAndRollback { .. } => {
                    saw_rollback = true;
                    break;
                }
                _ => {}
            }
        }
        assert!(saw_nudge);
        assert!(saw_rollback);
    }

    #[test]
    fn hf_codec_loads_and_renders_all_three_dialects() {
        for dialect in [
            ChatDialect::Qwen,
            ChatDialect::Llama,
            ChatDialect::MistralTekken,
        ] {
            let tok_json = byte_level_tokenizer_json(dialect);
            let codec = HfChatCodec::from_json_str(&tok_json, None, None, None).unwrap();
            assert_eq!(codec.dialect(), dialect);
            assert_eq!(codec.family(), dialect.as_str());
            assert!(!codec.eos_token_ids().is_empty());

            let req = ChatRenderRequest {
                messages: vec![
                    ChatMessage::system("Be concise."),
                    ChatMessage::user("Weather in Paris?"),
                ],
                tools: vec![weather_tool()],
                add_generation_prompt: true,
                enable_thinking: Some(true),
                ..Default::default()
            };
            let rendered = codec.render_chat(&req).unwrap();
            match dialect {
                ChatDialect::Qwen => {
                    assert!(rendered.contains("<|im_start|>system"));
                    assert!(rendered.contains("<tool_call>"));
                    assert!(rendered.ends_with("<|im_start|>assistant\n"));
                }
                ChatDialect::Llama => {
                    assert!(rendered.contains("<|begin_of_text|>"));
                    assert!(rendered.contains("<|start_header_id|>user<|end_header_id|>"));
                    assert!(
                        rendered.ends_with("<|start_header_id|>assistant<|end_header_id|>\n\n")
                    );
                }
                ChatDialect::MistralTekken => {
                    assert!(rendered.contains("[SYSTEM_PROMPT]Be concise.[/SYSTEM_PROMPT]"));
                    assert!(rendered.contains("[AVAILABLE_TOOLS]"));
                    assert!(rendered.contains("[INST]Weather in Paris?[/INST]"));
                }
                ChatDialect::MuseGlimmer => {
                    assert!(rendered.contains("<|start|>system<|message|>"));
                    assert!(rendered.contains("<|start|>user<|message|>Weather in Paris?<|eot|>"));
                    assert!(rendered.ends_with("<|start|>assistant"));
                }
            }

            let ids = codec.encode_chat(&req).unwrap();
            assert!(!ids.is_empty());
            let decoded = codec.decode_raw(&ids).unwrap();
            assert_eq!(decoded, rendered);
        }
    }

    #[test]
    fn hf_codec_loads_from_dir_with_chat_template_jinja_and_config() {
        let dir = std::env::temp_dir().join(format!("caldera-codec-dir-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        std::fs::write(
            dir.join("tokenizer.json"),
            byte_level_tokenizer_json(ChatDialect::Qwen),
        )
        .unwrap();
        std::fs::write(
            dir.join("tokenizer_config.json"),
            r#"{"eos_token":{"content":"<|im_end|>"},"bos_token":null,"chat_template":"ignored"}"#,
        )
        .unwrap();
        std::fs::write(
            dir.join("chat_template.jinja"),
            "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content.strip() }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}",
        )
        .unwrap();

        let codec = HfChatCodec::from_dir(&dir).unwrap();
        let rendered = codec
            .render_chat(&ChatRenderRequest {
                messages: vec![ChatMessage::user("  hello  ")],
                tools: Vec::new(),
                add_generation_prompt: true,
                enable_thinking: None,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(
            rendered,
            "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn llguidance_lazy_trigger_zero_cost_in_think_and_enforces_tool_schema() {
        let tok_json = byte_level_tokenizer_json(ChatDialect::Qwen);
        let codec = HfChatCodec::from_json_str(&tok_json, None, None, None).unwrap();
        let engine = GrammarEngine::from_codec(&codec).unwrap();
        assert!(!engine.p_cores().is_empty());

        let config = LazyGrammarConfig::for_tool_calls(ChatDialect::Qwen, vec![weather_tool()]);
        let mut ctrl = engine.create_lazy_controller(config).unwrap();
        assert!(!ctrl.is_active());

        let think_text = "<think>I should emit <tool_call> later</think>Sure ";
        let think_tokens = codec.encode(think_text).unwrap();
        for tok in think_tokens {
            let act = ctrl.compute_mask().unwrap();
            assert_eq!(act, MaskAction::Unconstrained);
            let piece = codec.decode_raw(&[tok]).unwrap();
            ctrl.commit_token(tok, &piece).unwrap();
        }
        assert!(!ctrl.is_active());
        assert_eq!(ctrl.stats().constrained_steps, 0);
        assert_eq!(ctrl.stats().total_constrained_mask_ns, 0);
        assert!(ctrl.stats().unconstrained_steps > 0);

        let trigger_id = codec.token_to_id("<tool_call>").unwrap();
        assert_eq!(ctrl.compute_mask().unwrap(), MaskAction::Unconstrained);
        assert!(ctrl.commit_token(trigger_id, "<tool_call>").unwrap());
        assert!(ctrl.is_active());
        assert_eq!(ctrl.stats().activations, 1);

        let valid_json = "\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\",\"unit\":\"c\"}}\n</tool_call>";
        let json_tokens = codec.encode(valid_json).unwrap();
        let open_brace_id = codec.encode("{").unwrap()[0];
        let alpha_id = codec.encode("a").unwrap()[0];

        let first_mask = match ctrl.compute_mask().unwrap() {
            MaskAction::Mask(m) => m,
            other => panic!("expected mask, got {:?}", other),
        };
        assert!(first_mask.is_allowed(open_brace_id));
        assert!(!first_mask.is_allowed(alpha_id));

        let mut logits = vec![1.0f32; codec.vocab_size()];
        apply_mask_to_logits(&first_mask, &mut logits);
        assert_eq!(logits[open_brace_id as usize], 1.0);
        assert!(
            logits[alpha_id as usize].is_infinite() && logits[alpha_id as usize].is_sign_negative()
        );

        for (step, &tok) in json_tokens.iter().enumerate() {
            let mask = match ctrl.compute_mask().unwrap() {
                MaskAction::Mask(m) => m,
                other => panic!("expected mask at step {step}, got {:?}", other),
            };
            assert!(
                mask.is_allowed(tok),
                "token at step {step} should be allowed"
            );
            let piece = codec.decode_raw(&[tok]).unwrap();
            ctrl.commit_token(tok, &piece).unwrap();
        }

        assert!(!ctrl.is_active());
        assert_eq!(ctrl.compute_mask().unwrap(), MaskAction::Unconstrained);

        assert!(ctrl.commit_token(trigger_id, "<tool_call>").unwrap());
        assert_eq!(ctrl.stats().activations, 2);
        let partial = codec.encode("{\"name\":\"get_weather\"").unwrap();
        for &tok in &partial {
            let mask = match ctrl.compute_mask().unwrap() {
                MaskAction::Mask(m) => m,
                other => panic!("expected mask during second call, got {:?}", other),
            };
            assert!(mask.is_allowed(tok));
            let piece = codec.decode_raw(&[tok]).unwrap();
            ctrl.commit_token(tok, &piece).unwrap();
        }
        ctrl.rollback(2).unwrap();
        assert_eq!(ctrl.stats().rollbacks, 1);
        assert!(matches!(ctrl.compute_mask().unwrap(), MaskAction::Mask(_)));
    }

    #[test]
    fn streaming_parser_buffers_tools_per_tool_and_never_force_closes_truncated_json() {
        let mut cfg = ToolParserConfig::new(ChatDialect::Qwen);
        cfg.tools = vec![weather_tool()];
        let mut parser = StreamingToolParser::new(cfg);

        let chunks = [
            "<thi",
            "nk>plan</thi",
            "nk>Checking <tool_",
            "call>{\"name\":\"get_weather\",",
            "\"arguments\":{\"city\":\"Paris\"}}</tool_",
            "call><tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Lyon\",\"unit\":\"c\"}}</tool_call>",
        ];

        let mut all_events = Vec::new();
        for (i, ch) in chunks.iter().enumerate() {
            let out = parser.push_text(ch);
            if i == 3 {
                assert!(
                    !out.events
                        .iter()
                        .any(|e| matches!(e, ParseEvent::ToolCallComplete(_)))
                );
            }
            all_events.extend(out.events);
        }

        let tools: Vec<&ParsedToolCall> = all_events
            .iter()
            .filter_map(|e| match e {
                ParseEvent::ToolCallComplete(tc) => Some(tc),
                _ => None,
            })
            .collect();
        assert_eq!(tools.len(), 2);
        assert_eq!(tools[0].index, 0);
        assert_eq!(tools[0].name, "get_weather");
        assert_eq!(tools[0].arguments["city"], "Paris");
        assert_eq!(tools[1].index, 1);
        assert_eq!(tools[1].arguments["city"], "Lyon");

        let mut trunc_cfg = ToolParserConfig::new(ChatDialect::Qwen);
        trunc_cfg.tools = vec![weather_tool()];
        let mut trunc_parser = StreamingToolParser::new(trunc_cfg);
        let r1 = trunc_parser
            .push_text("<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Par");
        assert!(r1.events.is_empty());
        assert!(trunc_parser.in_tool_call());
        let fin = trunc_parser.finish();
        assert_eq!(
            fin,
            vec![ParseEvent::ToolCallAborted {
                had_prior_output: false
            }]
        );
    }

    #[test]
    fn streaming_parser_mistral_multi_tool_emits_immediately_per_object() {
        let mut cfg = ToolParserConfig::new(ChatDialect::MistralTekken);
        cfg.tools = vec![weather_tool()];
        let mut parser = StreamingToolParser::new(cfg);

        let first = parser.push_text(
            "[TOOL_CALLS][{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}, {\"name\":\"get_weather\",\"arg",
        );
        assert_eq!(first.events.len(), 1);
        match &first.events[0] {
            ParseEvent::ToolCallComplete(tc) => {
                assert_eq!(tc.index, 0);
                assert_eq!(tc.arguments["city"], "Paris");
            }
            other => panic!("expected first tool immediately, got {:?}", other),
        }

        let second = parser.push_text("uments\":{\"city\":\"Berlin\"}}]");
        assert_eq!(second.events.len(), 1);
        match &second.events[0] {
            ParseEvent::ToolCallComplete(tc) => {
                assert_eq!(tc.index, 1);
                assert_eq!(tc.arguments["city"], "Berlin");
            }
            other => panic!("expected second tool, got {:?}", other),
        }
        assert!(!parser.in_tool_call());
    }

    #[test]
    fn streaming_parser_supports_loop_breaker_nudge_and_one_shot_buffered_rollback_retry() {
        let mut cfg = ToolParserConfig::new(ChatDialect::Qwen);
        cfg.tools = vec![weather_tool()];
        cfg.loop_breaker_mode = LoopBreakerMode::Full;
        cfg.max_tool_retries = 1;
        cfg.retry_temperature = 0.3;
        let mut parser = StreamingToolParser::new(cfg);
        parser.loop_breaker_mut().window = 16;

        let open = parser.observe_token(
            100,
            0.99,
            "<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"",
        );
        assert!(open.events.is_empty());
        assert!(parser.in_tool_call());

        let pattern = [1u32, 2, 3, 4, 5, 6];
        let mut saw_nudge = false;
        let mut saw_retry = false;
        for step in 0..400 {
            let tok = pattern[step % pattern.len()];
            let out = parser.observe_token(tok, 0.96, "a");
            assert!(out.events.is_empty());
            match out.recovery {
                RecoveryAction::NudgeBanToken(_) => saw_nudge = true,
                RecoveryAction::RollbackAndRetryTool {
                    rollback_tokens,
                    retry_temperature,
                } => {
                    assert!(rollback_tokens > 0);
                    assert!((retry_temperature - 0.3).abs() < 1e-6);
                    saw_retry = true;
                    break;
                }
                _ => {}
            }
        }
        assert!(saw_nudge);
        assert!(saw_retry);

        let ok = parser.observe_token(
            200,
            0.95,
            "{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Tokyo\"}}</tool_call>",
        );
        assert_eq!(ok.events.len(), 1);
        assert!(
            matches!(&ok.events[0], ParseEvent::ToolCallComplete(tc) if tc.arguments["city"] == "Tokyo")
        );
    }

    #[test]
    fn streaming_parser_schema_violation_triggers_one_shot_retry_then_abort() {
        let mut cfg = ToolParserConfig::new(ChatDialect::Qwen);
        cfg.tools = vec![weather_tool()];
        cfg.max_tool_retries = 1;
        let mut parser = StreamingToolParser::new(cfg);

        let bad1 = parser.observe_token(
            1,
            0.9,
            "<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"unit\":\"c\"}}</tool_call>",
        );
        assert!(bad1.events.is_empty());
        assert!(matches!(
            bad1.recovery,
            RecoveryAction::RollbackAndRetryTool { .. }
        ));

        let bad2 = parser.observe_token(
            2,
            0.9,
            "{\"name\":\"get_weather\",\"arguments\":{\"unit\":\"k\"}}</tool_call>",
        );
        assert_eq!(
            bad2.events,
            vec![ParseEvent::ToolCallAborted {
                had_prior_output: false
            }]
        );
        assert_eq!(
            bad2.recovery,
            RecoveryAction::AbortToolCall {
                had_prior_output: false
            }
        );
    }

    #[test]
    fn mistral_llguidance_and_args_syntax_tool_calling() {
        let tok_json = byte_level_tokenizer_json(ChatDialect::MistralTekken);
        let codec = HfChatCodec::from_json_str(&tok_json, None, None, None).unwrap();
        let engine = GrammarEngine::from_chat_codec(&codec).unwrap();
        engine.pin_current_thread().unwrap();

        let config =
            LazyGrammarConfig::for_tool_calls(ChatDialect::MistralTekken, vec![weather_tool()]);
        let mut ctrl = engine.create_lazy_controller(config).unwrap();

        let think = "[THINK]Checking [TOOL_CALLS] syntax[/THINK]";
        for tok in codec.encode(think).unwrap() {
            assert_eq!(ctrl.compute_mask().unwrap(), MaskAction::Unconstrained);
            let piece = codec.decode_raw(&[tok]).unwrap();
            ctrl.commit_token(tok, &piece).unwrap();
        }
        assert!(!ctrl.is_active());
        assert_eq!(ctrl.stats().constrained_steps, 0);

        let trigger_id = codec.token_to_id("[TOOL_CALLS]").unwrap();
        assert!(ctrl.commit_token(trigger_id, "[TOOL_CALLS]").unwrap());
        let payload = "get_weather[ARGS]{\"city\":\"Rome\",\"unit\":\"c\"}";
        for tok in codec.encode(payload).unwrap() {
            let mask = match ctrl.compute_mask().unwrap() {
                MaskAction::Mask(m) => m,
                other => panic!("expected mask, got {:?}", other),
            };
            assert!(mask.is_allowed(tok));
            let piece = codec.decode_raw(&[tok]).unwrap();
            ctrl.commit_token(tok, &piece).unwrap();
        }
        assert!(ctrl.is_accepting().unwrap() || !ctrl.is_active());

        assert!(ctrl.commit_token(trigger_id, "[TOOL_CALLS]").unwrap());
        let payload2 = "get_weather[ARGS]{\"city\":\"Paris\",\"unit\":\"c\"}";
        for tok in codec.encode(payload2).unwrap() {
            let mask = match ctrl.compute_mask().unwrap() {
                MaskAction::Mask(m) => m,
                other => panic!("expected mask, got {:?}", other),
            };
            assert!(mask.is_allowed(tok));
            let piece = codec.decode_raw(&[tok]).unwrap();
            ctrl.commit_token(tok, &piece).unwrap();
        }
        assert!(ctrl.is_accepting().unwrap() || !ctrl.is_active());

        let mut cfg = ToolParserConfig::new(ChatDialect::MistralTekken);
        cfg.tools = vec![weather_tool()];
        let mut parser = StreamingToolParser::new(cfg);
        let out = parser.push_text(
            "[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Milan\",\"unit\":\"c\"}[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Rome\",\"unit\":\"f\"}",
        );
        assert_eq!(out.events.len(), 2);
        assert!(matches!(
            &out.events[0],
            ParseEvent::ToolCallComplete(tc) if tc.name == "get_weather" && tc.arguments["city"] == "Milan"
        ));
        assert!(matches!(
            &out.events[1],
            ParseEvent::ToolCallComplete(tc) if tc.name == "get_weather" && tc.arguments["city"] == "Rome"
        ));
    }

    #[test]
    fn schema_validator_enforces_types_ranges_and_additional_properties() {
        let schema = json!({
            "type": "object",
            "properties": {
                "count": { "type": "integer", "minimum": 1, "maximum": 10 },
                "tags": { "type": "array", "minItems": 1, "items": { "type": "string" } }
            },
            "required": ["count"],
            "additionalProperties": false
        });
        assert!(validate_json_schema(&json!({"count": 5, "tags": ["a"]}), &schema).is_ok());
        assert!(validate_json_schema(&json!({"count": 0}), &schema).is_err());
        assert!(validate_json_schema(&json!({"count": 5, "extra": true}), &schema).is_err());
        assert!(validate_json_schema(&json!({"tags": ["a"]}), &schema).is_err());
    }

    #[test]
    fn template_supports_named_array_config_tojson_kwargs_strftime_and_raise_exception() {
        let cfg_json = json!({
            "bos_token": "<s>",
            "eos_token": "</s>",
            "chat_template": [
                {
                    "name": "default",
                    "template": "{% if not messages %}{{ raise_exception('empty messages') }}{% endif %}{{ strftime_now('%Y') }}|{{ tools | tojson(indent=2, ensure_ascii=False) }}|{{ messages[0].content }}"
                }
            ]
        })
        .to_string();
        let tok_json = byte_level_tokenizer_json(ChatDialect::MistralTekken);
        let codec = HfChatCodec::from_json_str(&tok_json, Some(&cfg_json), None, None).unwrap();

        let err = codec.render_chat(&ChatRenderRequest::default());
        assert!(err.is_err());

        let rendered = codec
            .render_chat(&ChatRenderRequest {
                messages: vec![ChatMessage::user("hi")],
                tools: vec![weather_tool()],
                add_generation_prompt: false,
                enable_thinking: None,
                ..Default::default()
            })
            .unwrap();
        assert!(rendered.contains("\"get_weather\""));
        assert!(rendered.ends_with("|hi"));
    }

    #[test]
    fn byte_fallback_metaspace_tokenizer_works_with_immediate_json_schema_llguidance() {
        let mut vocab = serde_json::Map::new();
        let mut id = 0usize;
        for b in 0u8..=255u8 {
            vocab.insert(format!("<0x{b:02X}>"), json!(id));
            id += 1;
        }
        for s in ["\u{2581}", "{", "}", "\"", ":", ",", "a", "b", "1", "2"] {
            vocab.insert(s.to_string(), json!(id));
            id += 1;
        }
        let tok_json = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {
                    "id": id,
                    "content": "</s>",
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": true
                }
            ],
            "normalizer": null,
            "pre_tokenizer": {
                "type": "Metaspace",
                "replacement": "\u{2581}",
                "prepend_scheme": "never",
                "split": true
            },
            "post_processor": null,
            "decoder": {
                "type": "Sequence",
                "decoders": [
                    { "type": "ByteFallback" },
                    { "type": "Replace", "pattern": { "String": "\u{2581}" }, "content": " " },
                    { "type": "Fuse" }
                ]
            },
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": true,
                "ignore_merges": false,
                "vocab": vocab,
                "merges": []
            }
        })
        .to_string();

        let codec =
            HfChatCodec::from_json_str(&tok_json, None, None, Some(ChatDialect::Llama)).unwrap();
        let engine = GrammarEngine::from_codec(&codec).unwrap();
        let schema = json!({
            "type": "object",
            "properties": { "a": { "type": "integer" } },
            "required": ["a"],
            "additionalProperties": false
        });
        let mut ctrl = engine
            .create_lazy_controller(LazyGrammarConfig::immediate_json_schema(
                ChatDialect::Llama,
                schema,
            ))
            .unwrap();
        assert!(ctrl.is_active());

        let payload = "{\"a\":12}";
        for tok in codec.encode(payload).unwrap() {
            let mask = match ctrl.compute_mask().unwrap() {
                MaskAction::Mask(m) => m,
                other => panic!("expected mask, got {:?}", other),
            };
            assert!(mask.is_allowed(tok));
            let piece = codec.decode_raw(&[tok]).unwrap();
            ctrl.commit_token(tok, &piece).unwrap();
        }
        assert!(ctrl.is_accepting().unwrap());
    }

    #[test]
    fn streaming_parser_think_loop_escalates_nudge_then_force_close_rollback() {
        let mut cfg = ToolParserConfig::new(ChatDialect::Qwen);
        cfg.loop_breaker_mode = LoopBreakerMode::Full;
        let mut parser = StreamingToolParser::new(cfg);
        parser.loop_breaker_mut().window = 16;

        let _ = parser.observe_token(50, 0.99, "<think>");
        assert!(parser.in_thinking());

        let pattern = [7u32, 8, 9, 10, 11, 12];
        let mut saw_nudge = false;
        let mut saw_force_close = false;
        for step in 0..400 {
            let tok = pattern[step % pattern.len()];
            let out = parser.observe_token(tok, 0.95, "x");
            match out.recovery {
                RecoveryAction::NudgeBanToken(_) => saw_nudge = true,
                RecoveryAction::ForceCloseThinkAndRollback { rollback_tokens } => {
                    assert_eq!(rollback_tokens, 32);
                    saw_force_close = true;
                    break;
                }
                _ => {}
            }
        }
        assert!(saw_nudge);
        assert!(saw_force_close);
    }

    #[test]
    fn mistral_tekken_template_renders_model_settings_think_and_args_syntax() {
        let tok_json = byte_level_tokenizer_json(ChatDialect::MistralTekken);
        let codec = HfChatCodec::from_json_str(&tok_json, None, None, None).unwrap();
        let mut assistant = ChatMessage::assistant("The weather is sunny.");
        assistant.reasoning_content = Some("Need weather tool first".to_string());
        assistant.tool_calls = vec![ToolCall {
            id: "call_0".to_string(),
            name: "get_weather".to_string(),
            arguments: json!({"city": "Paris", "unit": "c"}),
        }];

        let rendered = codec
            .render_chat(&ChatRenderRequest {
                messages: vec![
                    ChatMessage::system("Sys"),
                    ChatMessage::user("Paris?"),
                    assistant,
                ],
                tools: vec![weather_tool()],
                add_generation_prompt: true,
                enable_thinking: Some(true),
                reasoning_effort: Some("high".to_string()),
                json_schema: Some(json!({"type": "object"})),
            })
            .unwrap();

        assert!(rendered.contains("[MODEL_SETTINGS]{\"reasoning_effort\": \"high\", \"json_schema\": {\"type\":\"object\"}}[/MODEL_SETTINGS]"));
        assert!(rendered.contains("[THINK]Need weather tool first[/THINK]"));
        assert!(
            rendered.contains("[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Paris\",\"unit\":\"c\"}")
        );
        assert!(!rendered.contains("<think>"));
    }

    #[test]
    fn mistral_tekken_codec_loads_real_basalt_sections_and_enforces_grammar() {
        let basalt_path =
            Path::new("/mnt/models/mistral-5-nano-basalt/Mistral-5-Nano-Preview-MXFP4.basalt");
        if !basalt_path.exists() {
            return;
        }

        let codec = MistralTekkenCodec::from_basalt_file(basalt_path).unwrap();
        assert_eq!(codec.dialect(), ChatDialect::MistralTekken);
        assert_eq!(codec.vocab_size(), 262_144);
        assert_eq!(codec.bos_token_id(), Some(1));
        assert_eq!(codec.eos_token_ids(), &[2]);

        let expected_specials = [
            ("<unk>", 0u32),
            ("<s>", 1),
            ("</s>", 2),
            ("[INST]", 3),
            ("[/INST]", 4),
            ("[AVAILABLE_TOOLS]", 5),
            ("[/AVAILABLE_TOOLS]", 6),
            ("[TOOL_RESULTS]", 7),
            ("[/TOOL_RESULTS]", 8),
            ("[TOOL_CALLS]", 9),
            ("[ARGS]", 32),
            ("[THINK]", 34),
            ("[/THINK]", 35),
            ("[MODEL_SETTINGS]", 36),
            ("[/MODEL_SETTINGS]", 37),
        ];
        for (tok, expected_id) in expected_specials {
            assert_eq!(codec.token_to_id(tok), Some(expected_id));
            let ids = codec.encode(tok).unwrap();
            assert_eq!(ids, vec![expected_id], "control token {tok} was split");
            assert_eq!(codec.decode_raw(&ids).unwrap(), tok);
        }

        let sample = "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Calculate 1234567 + 42 in Paris, café![/INST][THINK]Let's check[/THINK]Result: 1234609</s>";
        let ids = codec.encode(sample).unwrap();
        assert_eq!(ids[0], 1);
        assert_eq!(ids[1], 36);
        assert!(ids.contains(&37));
        assert!(ids.contains(&3));
        assert!(ids.contains(&4));
        assert!(ids.contains(&34));
        assert!(ids.contains(&35));
        assert_eq!(*ids.last().unwrap(), 2);
        assert_eq!(codec.decode_raw(&ids).unwrap(), sample);

        let rendered = codec
            .render_chat(&ChatRenderRequest {
                messages: vec![ChatMessage::user("Weather in Tokyo?")],
                tools: vec![weather_tool()],
                add_generation_prompt: true,
                enable_thinking: Some(true),
                reasoning_effort: Some("high".to_string()),
                json_schema: None,
            })
            .unwrap();
        assert!(rendered.starts_with("<s>"));
        assert!(
            rendered.contains("[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]")
        );
        assert!(rendered.contains("[INST]Weather in Tokyo?[/INST]"));
        let chat_ids = codec.encode(&rendered).unwrap();
        assert_eq!(codec.decode_raw(&chat_ids).unwrap(), rendered);

        let dyn_codec: &dyn ChatCodec = &codec;
        let engine = GrammarEngine::from_chat_codec(dyn_codec).unwrap();
        let config =
            LazyGrammarConfig::for_tool_calls(ChatDialect::MistralTekken, vec![weather_tool()]);
        let mut ctrl = engine.create_lazy_controller(config).unwrap();

        let think = "[THINK]Checking [TOOL_CALLS] inside think[/THINK]";
        for tok in codec.encode(think).unwrap() {
            assert_eq!(ctrl.compute_mask().unwrap(), MaskAction::Unconstrained);
            let piece = codec.decode_raw(&[tok]).unwrap();
            ctrl.commit_token(tok, &piece).unwrap();
        }
        assert!(!ctrl.is_active());

        let tool_calls_id = codec.token_to_id("[TOOL_CALLS]").unwrap();
        assert!(ctrl.commit_token(tool_calls_id, "[TOOL_CALLS]").unwrap());
        assert!(ctrl.is_active());

        let first_mask = match ctrl.compute_mask().unwrap() {
            MaskAction::Mask(m) => m,
            other => panic!("expected mask, got {:?}", other),
        };
        let invalid_tok = codec.encode("invalid").unwrap()[0];
        assert!(!first_mask.is_allowed(invalid_tok));

        let call_payload = "get_weather[ARGS]{\"city\":\"Tokyo\",\"unit\":\"c\"}";
        for tok in codec.encode(call_payload).unwrap() {
            let mask = match ctrl.compute_mask().unwrap() {
                MaskAction::Mask(m) => m,
                other => panic!("expected mask, got {:?}", other),
            };
            assert!(mask.is_allowed(tok));
            let piece = codec.decode_raw(&[tok]).unwrap();
            ctrl.commit_token(tok, &piece).unwrap();
        }
        assert!(ctrl.is_accepting().unwrap());

        assert!(ctrl.commit_token(tool_calls_id, "[TOOL_CALLS]").unwrap());
        let call_payload2 = "get_weather[ARGS]{\"city\":\"Osaka\",\"unit\":\"f\"}";
        for tok in codec.encode(call_payload2).unwrap() {
            let mask = match ctrl.compute_mask().unwrap() {
                MaskAction::Mask(m) => m,
                other => panic!("expected mask, got {:?}", other),
            };
            assert!(mask.is_allowed(tok));
            let piece = codec.decode_raw(&[tok]).unwrap();
            ctrl.commit_token(tok, &piece).unwrap();
        }
        assert!(ctrl.is_accepting().unwrap());
    }

    #[test]
    fn empty_tools_disables_tool_call_parsing_and_streams_verbatim() {
        let cases = [
            (
                ChatDialect::MistralTekken,
                "Before [CALL]{\"name\":\"foo\",\"arguments\":{}} and [TOOL_CALLS]foo[ARGS]{\"a\":1} after",
            ),
            (
                ChatDialect::Qwen,
                "Before [CALL]foo and <tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}</tool_call> after",
            ),
            (
                ChatDialect::Llama,
                "Before <tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Berlin\"}}</tool_call> and [CALL]bar",
            ),
        ];

        for (dialect, payload) in cases {
            let cfg = ToolParserConfig::new(dialect);
            assert!(cfg.tools.is_empty());
            let mut parser = StreamingToolParser::new(cfg);
            let mut streamed = String::new();
            for ch in payload.chars() {
                let mut buf = [0u8; 4];
                let s = ch.encode_utf8(&mut buf);
                let out = parser.push_text(s);
                assert_eq!(out.recovery, RecoveryAction::None);
                assert!(!parser.in_tool_call());
                for ev in out.events {
                    match ev {
                        ParseEvent::TextDelta(t) => streamed.push_str(&t),
                        other => {
                            panic!("unexpected event for empty tools ({dialect:?}): {other:?}")
                        }
                    }
                }
            }
            for ev in parser.finish() {
                match ev {
                    ParseEvent::TextDelta(t) => streamed.push_str(&t),
                    other => {
                        panic!("unexpected finish event for empty tools ({dialect:?}): {other:?}")
                    }
                }
            }
            assert_eq!(streamed, payload);
        }
    }

    fn sorted_workspace_note_tool() -> ToolDefinition {
        let mut props = serde_json::Map::new();
        let keys = [
            "aliases", "anchor", "area", "areas", "at", "between", "by", "detail", "evidence",
            "fact", "files", "findings", "from", "goal", "id", "impact", "kind", "line", "link",
            "name", "note", "old", "op", "path", "priority", "question", "reason", "ref",
            "related", "severity", "source", "status", "steps", "subject", "summary", "tags",
            "target", "title", "to",
        ];
        for key in keys {
            let schema = match key {
                "op" => json!({
                    "type": "string",
                    "enum": ["area", "finding", "question", "decision", "fact", "link", "goal", "note"]
                }),
                "aliases" | "areas" | "files" | "findings" | "related" | "steps" | "tags" => {
                    json!({ "type": "array", "items": { "type": "string" } })
                }
                "line" => json!({ "type": "integer" }),
                _ => json!({ "type": "string" }),
            };
            props.insert(key.to_string(), schema);
        }
        ToolDefinition {
            name: "workspace_note".to_string(),
            description: Some("Record board area, finding, or question".to_string()),
            parameters: json!({
                "type": "object",
                "properties": Value::Object(props),
                "required": ["op"]
            }),
        }
    }

    #[test]
    fn unordered_workspace_note_grammar_accepts_op_before_id_and_name_when_schema_keys_sorted() {
        let tok_json = byte_level_tokenizer_json(ChatDialect::MistralTekken);
        let codec = HfChatCodec::from_json_str(&tok_json, None, None, None).unwrap();
        let engine = GrammarEngine::from_chat_codec(&codec).unwrap();

        let tools = vec![sorted_workspace_note_tool(), weather_tool()];
        let t0 = std::time::Instant::now();
        let config = LazyGrammarConfig::for_tool_calls(ChatDialect::MistralTekken, tools.clone());
        let mut ctrl = engine.create_lazy_controller(config).unwrap();
        assert!(t0.elapsed().as_secs_f64() < 2.0);

        let trigger_id = codec.token_to_id("[TOOL_CALLS]").unwrap();
        assert!(ctrl.commit_token(trigger_id, "[TOOL_CALLS]").unwrap());

        let payload = "workspace_note[ARGS]{\"op\":\"area\",\"id\":\"repo_overview\",\"name\":\"Repo Overview\",\"status\":\"in_progress\",\"summary\":\"Inspect crate layout\",\"files\":[\"Cargo.toml\"]}";
        for tok in codec.encode(payload).unwrap() {
            let mask = match ctrl.compute_mask().unwrap() {
                MaskAction::Mask(m) => m,
                other => panic!("expected mask, got {other:?}"),
            };
            assert!(
                mask.is_allowed(tok),
                "token {:?} disallowed in unordered workspace_note payload",
                codec.decode_raw(&[tok])
            );
            let piece = codec.decode_raw(&[tok]).unwrap();
            ctrl.commit_token(tok, &piece).unwrap();
        }
        assert!(ctrl.is_accepting().unwrap());

        let mut pcfg = ToolParserConfig::new(ChatDialect::MistralTekken);
        pcfg.tools = tools;
        let mut parser = StreamingToolParser::new(pcfg);
        let out = parser.push_text(&format!("[TOOL_CALLS]{payload}"));
        assert_eq!(out.events.len(), 1);
        match &out.events[0] {
            ParseEvent::ToolCallComplete(tc) => {
                assert_eq!(tc.name, "workspace_note");
                assert_eq!(tc.arguments["op"], "area");
                assert_eq!(tc.arguments["id"], "repo_overview");
                assert_eq!(tc.arguments["name"], "Repo Overview");
                assert_eq!(tc.arguments["status"], "in_progress");
            }
            other => panic!("expected ToolCallComplete, got {other:?}"),
        }

        let basalt_path =
            Path::new("/mnt/models/mistral-5-nano-basalt/Mistral-5-Nano-Preview-MXFP4.basalt");
        if basalt_path.exists() {
            let real_codec = MistralTekkenCodec::from_basalt_file(basalt_path).unwrap();
            let real_engine = GrammarEngine::from_chat_codec(&real_codec).unwrap();
            let mut suite = vec![sorted_workspace_note_tool()];
            for i in 0..13 {
                suite.push(ToolDefinition {
                    name: format!("tool_{i}"),
                    description: Some("Helper".to_string()),
                    parameters: json!({
                        "type": "object",
                        "properties": {
                            "alpha": { "type": "string" },
                            "beta": { "type": "integer" },
                            "gamma": { "type": "boolean" }
                        },
                        "required": ["beta", "alpha"]
                    }),
                });
            }
            let rt0 = std::time::Instant::now();
            let mut rctrl = real_engine
                .create_lazy_controller(LazyGrammarConfig::for_tool_calls(
                    ChatDialect::MistralTekken,
                    suite,
                ))
                .unwrap();
            assert!(
                rt0.elapsed().as_secs_f64() < 2.0,
                "14-tool grammar compile took {:?}",
                rt0.elapsed()
            );
            let tid = real_codec.token_to_id("[TOOL_CALLS]").unwrap();
            assert!(rctrl.commit_token(tid, "[TOOL_CALLS]").unwrap());
            for tok in real_codec.encode(payload).unwrap() {
                let mask = match rctrl.compute_mask().unwrap() {
                    MaskAction::Mask(m) => m,
                    other => panic!("expected mask, got {other:?}"),
                };
                assert!(mask.is_allowed(tok));
                let piece = real_codec.decode_raw(&[tok]).unwrap();
                rctrl.commit_token(tok, &piece).unwrap();
            }
            assert!(rctrl.is_accepting().unwrap());
        }
    }

    #[test]
    fn unordered_multi_required_object_accepts_all_permutations_and_rejects_missing_required() {
        let tok_json = byte_level_tokenizer_json(ChatDialect::MistralTekken);
        let codec = HfChatCodec::from_json_str(&tok_json, None, None, None).unwrap();
        let engine = GrammarEngine::from_chat_codec(&codec).unwrap();
        let schema = json!({
            "type": "object",
            "properties": {
                "a": { "type": "string" },
                "b": { "type": "integer" },
                "c": { "type": "boolean" },
                "opt": { "type": "string" }
            },
            "required": ["a", "b", "c"]
        });

        for valid in [
            "{\"c\":true,\"a\":\"x\",\"b\":1}",
            "{\"opt\":\"z\",\"b\":2,\"opt\":\"y\",\"c\":false,\"a\":\"k\",\"opt\":\"w\"}",
            "{\"a\":\"ok\",\"b\":3,\"c\":true}",
        ] {
            let mut ctrl = engine
                .create_lazy_controller(LazyGrammarConfig::immediate_json_schema(
                    ChatDialect::MistralTekken,
                    schema.clone(),
                ))
                .unwrap();
            for tok in codec.encode(valid).unwrap() {
                let mask = match ctrl.compute_mask().unwrap() {
                    MaskAction::Mask(m) => m,
                    other => panic!("expected mask for {valid}, got {other:?}"),
                };
                assert!(mask.is_allowed(tok), "rejected token in {valid}");
                let piece = codec.decode_raw(&[tok]).unwrap();
                ctrl.commit_token(tok, &piece).unwrap();
            }
            assert!(ctrl.is_accepting().unwrap());
        }

        let mut ctrl = engine
            .create_lazy_controller(LazyGrammarConfig::immediate_json_schema(
                ChatDialect::MistralTekken,
                schema,
            ))
            .unwrap();
        let incomplete = "{\"a\":\"x\",\"b\":1}";
        let mut rejected = false;
        for tok in codec.encode(incomplete).unwrap() {
            let mask = match ctrl.compute_mask().unwrap() {
                MaskAction::Mask(m) => m,
                other => panic!("expected mask, got {other:?}"),
            };
            if !mask.is_allowed(tok) {
                rejected = true;
                break;
            }
            let piece = codec.decode_raw(&[tok]).unwrap();
            ctrl.commit_token(tok, &piece).unwrap();
        }
        assert!(rejected || !ctrl.is_accepting().unwrap());
    }

    #[test]
    fn parser_starts_in_thinking_on_unclosed_think_prompt_and_forced_grammar_activates_after_think()
    {
        let prompt = "<s>[INST]Hi[/INST][THINK]";
        assert_eq!(
            unclosed_think_close_tag(ChatDialect::MistralTekken, prompt),
            Some("[/THINK]")
        );
        assert_eq!(
            unclosed_think_close_tag(
                ChatDialect::MistralTekken,
                "<s>[INST]Hi[/INST][THINK]ok[/THINK]"
            ),
            None
        );

        let cfg = ToolParserConfig::new(ChatDialect::MistralTekken);
        let mut parser = StreamingToolParser::from_rendered_prompt(cfg, prompt);
        assert!(parser.in_thinking());
        let out = parser.push_text("deep thought[/THINK]Final answer.");
        assert_eq!(
            out.events,
            vec![
                ParseEvent::ThinkingDelta("deep thought".to_string()),
                ParseEvent::TextDelta("Final answer.".to_string()),
            ]
        );
        assert!(!parser.in_thinking());

        let tok_json = byte_level_tokenizer_json(ChatDialect::MistralTekken);
        let codec = HfChatCodec::from_json_str(&tok_json, None, None, None).unwrap();
        let engine = GrammarEngine::from_chat_codec(&codec).unwrap();
        let mut ctrl = engine
            .create_lazy_controller(LazyGrammarConfig::forced_tool_calls(
                ChatDialect::MistralTekken,
                vec![weather_tool()],
                true,
            ))
            .unwrap();
        ctrl.set_in_think(true);
        assert!(!ctrl.is_active());
        for tok in codec.encode("planning[/THINK]").unwrap() {
            assert_eq!(ctrl.compute_mask().unwrap(), MaskAction::Unconstrained);
            let piece = codec.decode_raw(&[tok]).unwrap();
            ctrl.commit_token(tok, &piece).unwrap();
        }
        assert!(ctrl.is_active());
        for tok in codec
            .encode("[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Oslo\"}")
            .unwrap()
        {
            let mask = match ctrl.compute_mask().unwrap() {
                MaskAction::Mask(m) => m,
                other => panic!("expected mask, got {other:?}"),
            };
            assert!(mask.is_allowed(tok));
            let piece = codec.decode_raw(&[tok]).unwrap();
            ctrl.commit_token(tok, &piece).unwrap();
        }
        assert!(ctrl.is_accepting().unwrap());
    }

    #[test]
    fn mistral_template_renders_deferred_tools_before_tool_results_and_normalizes_effort() {
        let tok_json = byte_level_tokenizer_json(ChatDialect::MistralTekken);
        let codec = HfChatCodec::from_json_str(&tok_json, None, None, None).unwrap();
        let mut tool_msg = ChatMessage::tool_result("call_0", "Loaded tools: get_weather");
        tool_msg.deferred_tools = vec![weather_tool()];

        let rendered = codec
            .render_chat(&ChatRenderRequest {
                messages: vec![ChatMessage::user("hi"), tool_msg],
                tools: Vec::new(),
                add_generation_prompt: true,
                enable_thinking: Some(true),
                reasoning_effort: Some("max".to_string()),
                json_schema: None,
            })
            .unwrap();
        assert!(
            rendered.contains("[MODEL_SETTINGS]{\"reasoning_effort\": \"max\"}[/MODEL_SETTINGS]")
        );
        let tools_pos = rendered.find("[AVAILABLE_TOOLS]").unwrap();
        let results_pos = rendered.find("[TOOL_RESULTS]").unwrap();
        assert!(tools_pos < results_pos);
        assert_eq!(rendered.matches("\"get_weather\"").count(), 1);

        let disabled = codec
            .render_chat(&ChatRenderRequest {
                messages: vec![ChatMessage::user("hi")],
                tools: Vec::new(),
                add_generation_prompt: true,
                enable_thinking: Some(false),
                reasoning_effort: None,
                json_schema: None,
            })
            .unwrap();
        assert!(
            disabled.contains("[MODEL_SETTINGS]{\"reasoning_effort\": \"none\"}[/MODEL_SETTINGS]")
        );
    }

    #[test]
    fn tool_calls_or_json_schema_allows_both_branches_after_think() {
        let tools = vec![ToolDefinition {
            name: "search".to_string(),
            description: Some("search".to_string()),
            parameters: json!({
                "type": "object",
                "properties": { "q": { "type": "string" } },
                "required": ["q"]
            }),
        }];
        let answer_schema = json!({
            "type": "object",
            "properties": {
                "verdict": { "type": "string", "enum": ["pass", "fail"] },
                "score": { "type": "integer" }
            },
            "required": ["verdict", "score"]
        });

        for (dialect, think_text, valid_tool, valid_json) in [
            (
                ChatDialect::MistralTekken,
                "checking evidence[/THINK]",
                "[TOOL_CALLS]search[ARGS]{\"q\":\"caldera\"}",
                "{\"score\":10,\"verdict\":\"pass\"}",
            ),
            (
                ChatDialect::Qwen,
                "checking evidence</think>",
                "<tool_call>{\"name\":\"search\",\"arguments\":{\"q\":\"caldera\"}}</tool_call>",
                "{\"score\":10,\"verdict\":\"pass\"}",
            ),
        ] {
            let tok_json = byte_level_tokenizer_json(dialect);
            let codec = HfChatCodec::from_json_str(&tok_json, None, None, None).unwrap();
            let engine = GrammarEngine::from_chat_codec(&codec).unwrap();

            for valid in [valid_tool, valid_json] {
                let mut ctrl = engine
                    .create_lazy_controller(LazyGrammarConfig::tool_calls_or_json_schema(
                        dialect,
                        tools.clone(),
                        answer_schema.clone(),
                        true,
                    ))
                    .unwrap();
                ctrl.set_in_think(true);
                for tok in codec.encode(think_text).unwrap() {
                    assert!(matches!(
                        ctrl.compute_mask().unwrap(),
                        MaskAction::Unconstrained
                    ));
                    let piece = codec.decode_raw(&[tok]).unwrap();
                    ctrl.commit_token(tok, &piece).unwrap();
                }
                assert!(ctrl.is_active());
                for tok in codec.encode(valid).unwrap() {
                    let mask = match ctrl.compute_mask().unwrap() {
                        MaskAction::Mask(m) => m,
                        other => panic!("expected mask for {valid}, got {other:?}"),
                    };
                    assert!(mask.is_allowed(tok), "rejected token in {valid}");
                    let piece = codec.decode_raw(&[tok]).unwrap();
                    ctrl.commit_token(tok, &piece).unwrap();
                }
                assert!(ctrl.is_accepting().unwrap());
            }

            let mut ctrl = engine
                .create_lazy_controller(LazyGrammarConfig::tool_calls_or_json_schema(
                    dialect,
                    tools.clone(),
                    answer_schema.clone(),
                    false,
                ))
                .unwrap();
            let mut rejected = false;
            for tok in codec.encode("plain prose answer").unwrap() {
                let mask = match ctrl.compute_mask().unwrap() {
                    MaskAction::Mask(m) => m,
                    other => panic!("expected mask, got {other:?}"),
                };
                if !mask.is_allowed(tok) {
                    rejected = true;
                    break;
                }
                let piece = codec.decode_raw(&[tok]).unwrap();
                ctrl.commit_token(tok, &piece).unwrap();
            }
            assert!(rejected);
        }
    }
}
