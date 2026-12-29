#![forbid(unsafe_code)]

pub mod deepseek_v41;
pub mod dialect;
pub mod gguf_tok;
pub mod glimmer;
pub mod grammar;
pub mod hf;
pub mod parser;
pub mod profile;
pub mod schema;
pub mod tekken;
pub mod template;
pub mod vision;

pub use deepseek_v41::{
    DS41_ASSISTANT, DS41_BOS, DS41_CALLS_CLOSE, DS41_CALLS_OPEN, DS41_DEFAULT_REASONING_BUDGET,
    DS41_DSML_TOKEN, DS41_EOS, DS41_GROUNDING_TOKENS, DS41_IMAGE_PLACEHOLDER, DS41_INVOKE_CLOSE,
    DS41_INVOKE_OPEN_PREFIX, DS41_LATEST_REMINDER, DS41_PAD, DS41_PARAM_CLOSE,
    DS41_PARAM_OPEN_PREFIX, DS41_PRE_PAT_CJK, DS41_PRE_PAT_DIGITS, DS41_PRE_PAT_MAIN, DS41_SYSTEM,
    DS41_THINK_CLOSE, DS41_THINK_OPEN, DS41_USER, DeepSeekV41Codec, DeepSeekV41ReasoningEffort,
    DeepSeekV41RenderedPrompt, build_deepseek_v41_pre_tokenizer,
    format_deepseek_v41_reasoning_effort_header, parse_deepseek_v41_reasoning_effort,
    render_deepseek_v41_chat,
};
pub use dialect::{
    ChatDialect, ChatMessage, ChatRenderRequest, ChatRole, DialectTags, ToolCall, ToolDefinition,
};
pub use gguf_tok::{GgufChatCodec, LLAMA3_BPE_PATTERN, QWEN2_BPE_PATTERN};
pub use glimmer::{
    BARE_HEADER_MAX, GLIMMER_BOS, GLIMMER_CALLS_CLOSE, GLIMMER_CALLS_OPEN, GLIMMER_END_TEXT,
    GLIMMER_EOM, GLIMMER_EOT, GLIMMER_IMAGE_END, GLIMMER_IMAGE_PAD, GLIMMER_IMAGE_START,
    GLIMMER_MESSAGE, GLIMMER_START, GLIMMER_VIDEO_PAD, GlimmerFramingIds, GlimmerParser,
    GlimmerState, M_EOM, M_EOT, M_MESSAGE, M_START, MUSE_GLIMMER_DEFAULT_PATTERN, MuseGlimmerCodec,
    normalize_muse_glimmer_effort, plan_muse_glimmer_image_cells, preprocess_glimmer_jinja,
};
pub use grammar::{
    GrammarEngine, GrammarSpec, GrammarStats, LazyGrammarConfig, LazyGrammarController, MaskAction,
    MaskActionRef, TokenAllowCheck, apply_mask_to_logits, build_tool_calls_schema,
    build_unordered_json_schema_lark,
};
pub use hf::{HfChatCodec, HfTokEnv};
pub use parser::{
    ParseEvent, ParsedToolCall, RecoveryAction, StepOutcome, StreamingToolParser, ToolParserConfig,
    unclosed_think_close_tag,
};
pub use profile::{
    DialectProfile, NoVocab, ProfileStreamParser, ReplyForm, ToolArgEncoding, ToolForm,
    TriggerSpec, VocabLookup, unescape_dsml_param_value,
};
pub use schema::{SchemaValidationError, validate_json_schema};
pub use tekken::{MISTRAL5_TEKKEN_PATTERN, MistralTekkenCodec};
pub use template::{ChatTemplateRenderer, TokenizerConfig, normalize_mistral_reasoning_effort};
pub use vision::{
    ChatContentPart, ImageAttachment, MAX_IMAGE_PAYLOAD_BYTES, MAX_IMAGE_PIXELS,
    MistralVisionTokenSpec, PendingImageEntry, blake3_hex_prefix, decode_base64,
    decode_image_base64, expand_mistral_image_block_tokens, format_image_placeholder,
    format_mistral_image_block_str, normalize_image_media_type, parse_data_uri_image,
    plan_mistral_image_cells, probe_image_dimensions, probe_image_info, summarize_data_uri_image,
    validate_image_bytes,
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
    Terminate,
}

const NGRAM4_WAYS: usize = 4;
const NGRAM4_MAX_MATCH: usize = 64;

pub struct Ngram4Index {
    table: Vec<[u32; NGRAM4_WAYS]>,
    mask: usize,
    tokens: Vec<u32>,
}

impl Ngram4Index {
    pub fn new(table_pow2: usize, cap_tokens: usize) -> Self {
        let len = 1usize << table_pow2.saturating_sub(2);
        Self {
            table: vec![[u32::MAX; NGRAM4_WAYS]; len],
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
            let slot = &mut self.table[h];
            for w in (1..NGRAM4_WAYS).rev() {
                slot[w] = slot[w - 1];
            }
            slot[0] = pos as u32;
        }
    }

    pub fn draft(&self, ctx: &[u32], k: usize, out: &mut Vec<u32>) {
        self.draft_min_match(ctx, 4, k, out);
    }

    pub fn draft_min_match(&self, ctx: &[u32], min_match: usize, k: usize, out: &mut Vec<u32>) {
        let _ = self.draft_with_match(ctx, min_match, k, out);
    }

    pub fn draft_with_match(
        &self,
        ctx: &[u32],
        min_match: usize,
        k: usize,
        out: &mut Vec<u32>,
    ) -> usize {
        out.clear();
        let m = min_match.max(4);
        if ctx.len() < m || k == 0 {
            return 0;
        }
        let n = ctx.len();
        let h = Self::hash4(ctx[n - 4], ctx[n - 3], ctx[n - 2], ctx[n - 1]) & self.mask;
        let slot = self.table[h];
        let mut best_pos = usize::MAX;
        let mut best_len = 0usize;
        let max_len = n.min(NGRAM4_MAX_MATCH);
        for &hit in &slot {
            if hit == u32::MAX {
                break;
            }
            let pos = hit as usize;
            if pos + 1 < m || pos + 1 >= self.tokens.len() {
                continue;
            }
            let limit = max_len.min(pos + 1);
            let mut matched = 0usize;
            while matched < limit && self.tokens[pos - matched] == ctx[n - 1 - matched] {
                matched += 1;
            }
            if matched >= m && matched > best_len {
                best_len = matched;
                best_pos = pos;
            }
        }
        if best_pos != usize::MAX {
            let avail = (self.tokens.len() - best_pos - 1).min(k);
            out.extend_from_slice(&self.tokens[best_pos + 1..best_pos + 1 + avail]);
            return best_len;
        }
        0
    }
}

pub struct ConservativeLoopBreaker {
    pub mode: LoopBreakerMode,
    pub window: usize,
    pub max_novel_tokens: usize,
    pub min_self_overlap: f32,
    pub min_median_pmax: f32,
    pub max_nudges_before_terminate: u32,
    tail_tokens: Vec<u32>,
    tail_pmax: Vec<f32>,
    nudges_fired: u32,
    tokens_since_nudge: usize,
    tokens_since_second_nudge: usize,
    clean_streak: usize,
    scratch_prev_set: HashSet<u32>,
    scratch_novel: Vec<u32>,
    scratch_prev_4g: HashSet<[u32; 4]>,
}

impl ConservativeLoopBreaker {
    pub fn new(mode: LoopBreakerMode) -> Self {
        Self {
            mode,
            window: 256,
            max_novel_tokens: 3,
            min_self_overlap: 0.85,
            min_median_pmax: 0.75,
            max_nudges_before_terminate: 6,
            tail_tokens: Vec::with_capacity(1024),
            tail_pmax: Vec::with_capacity(1024),
            nudges_fired: 0,
            tokens_since_nudge: 0,
            tokens_since_second_nudge: 0,
            clean_streak: 0,
            scratch_prev_set: HashSet::with_capacity(256),
            scratch_novel: Vec::with_capacity(8),
            scratch_prev_4g: HashSet::with_capacity(256),
        }
    }

    pub fn reset(&mut self) {
        self.tail_tokens.clear();
        self.tail_pmax.clear();
        self.nudges_fired = 0;
        self.tokens_since_nudge = 0;
        self.tokens_since_second_nudge = 0;
        self.clean_streak = 0;
    }

    pub fn predict_next_cycle_token(&self, fallback: u32) -> u32 {
        let n = self.tail_tokens.len();
        for p in 1..=64usize {
            if n >= p * 2 && self.tail_tokens[n - p..n] == self.tail_tokens[n - p * 2..n - p] {
                return self.tail_tokens[n - p];
            }
        }
        for k in [8usize, 4usize] {
            if n <= k {
                continue;
            }
            let needle = &self.tail_tokens[n - k..n];
            let mut i = n - 1;
            while i >= k {
                if self.tail_tokens[i - k..i] == *needle {
                    return self.tail_tokens[i];
                }
                i -= 1;
            }
        }
        fallback
    }

    fn has_exact_period_loop(&self) -> bool {
        let n = self.tail_tokens.len();
        if self.window == 0 {
            return false;
        }
        let min_span = (self.window / 2).clamp(16, 128);
        if n < min_span {
            return false;
        }
        for p in 1..=64usize {
            let span = (p * 6).max(min_span);
            if n < span {
                continue;
            }
            if self.tail_tokens[n - span + p..n] == self.tail_tokens[n - span..n - p] {
                let slice_pmax = &self.tail_pmax[n - span..n];
                let low_count = slice_pmax
                    .iter()
                    .filter(|&&pm| pm.total_cmp(&self.min_median_pmax).is_lt())
                    .count();
                if low_count <= slice_pmax.len() / 2 {
                    return true;
                }
            }
        }
        false
    }

    fn has_window_overlap_loop(&mut self) -> bool {
        let n = self.tail_tokens.len();
        let min_len = self.window.saturating_mul(2);
        if n < min_len || self.window == 0 {
            return false;
        }
        let curr_pmax = &self.tail_pmax[n - self.window..n];
        let low_count = curr_pmax
            .iter()
            .filter(|&&p| p.total_cmp(&self.min_median_pmax).is_lt())
            .count();
        if low_count > curr_pmax.len() / 2 {
            return false;
        }

        let prev = &self.tail_tokens[n - 2 * self.window..n - self.window];
        let curr = &self.tail_tokens[n - self.window..n];

        self.scratch_prev_set.clear();
        self.scratch_prev_set.extend(prev.iter().copied());
        self.scratch_novel.clear();
        for &t in curr {
            if !self.scratch_prev_set.contains(&t) && !self.scratch_novel.contains(&t) {
                self.scratch_novel.push(t);
                if self.scratch_novel.len() > self.max_novel_tokens {
                    return false;
                }
            }
        }

        self.scratch_prev_4g.clear();
        for w in prev.windows(4) {
            self.scratch_prev_4g.insert([w[0], w[1], w[2], w[3]]);
        }
        let mut matched = 0usize;
        let total_4g = curr.len().saturating_sub(3);
        for w in curr.windows(4) {
            if self.scratch_prev_4g.contains(&[w[0], w[1], w[2], w[3]]) {
                matched += 1;
            }
        }
        let overlap = if total_4g > 0 {
            matched as f32 / total_4g as f32
        } else {
            0.0
        };
        overlap >= self.min_self_overlap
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
        if self.nudges_fired >= 2 {
            self.tokens_since_second_nudge += 1;
        }

        let min_len = self.window.saturating_mul(2);
        let retain_cap = min_len.max(256);
        if self.tail_tokens.len() > retain_cap.saturating_mul(2) && retain_cap > 0 {
            let drop_n = self.tail_tokens.len() - retain_cap;
            self.tail_tokens.drain(..drop_n);
            self.tail_pmax.drain(..drop_n);
        }

        if self.window == 0 {
            return LoopAction::None;
        }

        let can_act = match self.mode {
            LoopBreakerMode::Off => false,
            LoopBreakerMode::Observe => true,
            LoopBreakerMode::Nudge => self.tokens_since_nudge >= 32,
            LoopBreakerMode::Full => {
                if self.nudges_fired < 2 {
                    self.tokens_since_nudge >= 32
                } else {
                    (in_buffered_think && self.tokens_since_second_nudge >= self.window)
                        || self.tokens_since_nudge >= 32
                }
            }
        };
        if !can_act {
            return LoopAction::None;
        }

        let is_loop = self.has_exact_period_loop() || self.has_window_overlap_loop();
        if !is_loop {
            self.clean_streak = self.clean_streak.saturating_add(1);
            if self.clean_streak >= 64 {
                self.nudges_fired = 0;
                self.tokens_since_second_nudge = 0;
            }
            return LoopAction::None;
        }
        self.clean_streak = 0;
        let ban_token = self.predict_next_cycle_token(token);

        match self.mode {
            LoopBreakerMode::Off => LoopAction::None,
            LoopBreakerMode::Observe => LoopAction::Observed,
            LoopBreakerMode::Nudge => {
                if self.tokens_since_nudge < 32 {
                    return LoopAction::None;
                }
                if self.nudges_fired < self.max_nudges_before_terminate {
                    self.nudges_fired += 1;
                    self.tokens_since_nudge = 0;
                    if self.nudges_fired == 2 {
                        self.tokens_since_second_nudge = 0;
                    }
                    LoopAction::NudgeBanToken(ban_token)
                } else {
                    self.tokens_since_nudge = 0;
                    if in_buffered_think {
                        self.nudges_fired = 0;
                        self.tokens_since_second_nudge = 0;
                        LoopAction::ForceCloseAndRollback {
                            rollback_tokens: self.window * 2,
                        }
                    } else {
                        LoopAction::Terminate
                    }
                }
            }
            LoopBreakerMode::Full => {
                if self.nudges_fired < 2 {
                    if self.tokens_since_nudge >= 32 {
                        self.nudges_fired += 1;
                        self.tokens_since_nudge = 0;
                        if self.nudges_fired == 2 {
                            self.tokens_since_second_nudge = 0;
                        }
                        return LoopAction::NudgeBanToken(ban_token);
                    }
                    return LoopAction::None;
                }
                if in_buffered_think && self.tokens_since_second_nudge >= self.window {
                    self.tokens_since_nudge = 0;
                    self.tokens_since_second_nudge = 0;
                    LoopAction::ForceCloseAndRollback {
                        rollback_tokens: self.window * 2,
                    }
                } else if self.tokens_since_nudge >= 32 {
                    if !in_buffered_think && self.nudges_fired >= self.max_nudges_before_terminate {
                        self.tokens_since_nudge = 0;
                        return LoopAction::Terminate;
                    }
                    self.nudges_fired += 1;
                    self.tokens_since_nudge = 0;
                    LoopAction::NudgeBanToken(ban_token)
                } else {
                    LoopAction::None
                }
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedChat {
    pub rendered: String,
    pub tokens: Vec<u32>,
    pub images: Vec<PendingImageEntry>,
}

impl std::ops::Deref for EncodedChat {
    type Target = [u32];

    fn deref(&self) -> &[u32] {
        &self.tokens
    }
}

impl AsRef<[u32]> for EncodedChat {
    fn as_ref(&self) -> &[u32] {
        &self.tokens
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
    fn render_chat_with_images(
        &self,
        request: &ChatRenderRequest,
    ) -> Result<(String, Vec<PendingImageEntry>), CodecError> {
        let rendered = self.render_chat(request)?;
        Ok((rendered, Vec::new()))
    }
    fn tok_env(&self) -> Result<TokEnv, CodecError>;
    fn encode_chat(&self, request: &ChatRenderRequest) -> Result<EncodedChat, CodecError> {
        let (rendered, images) = self.render_chat_with_images(request)?;
        let tokens = self.encode(&rendered)?;
        Ok(EncodedChat {
            rendered,
            tokens,
            images,
        })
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
            ChatDialect::DeepSeekV41 => vec![
                DS41_BOS,
                DS41_EOS,
                DS41_SYSTEM,
                DS41_USER,
                DS41_ASSISTANT,
                DS41_THINK_OPEN,
                DS41_THINK_CLOSE,
                DS41_DSML_TOKEN,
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
    fn loop_breaker_predicts_next_cycle_token_and_terminates_hex_loop() {
        let pattern: [u32; 20] = [
            100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116,
            117, 118, 119,
        ];
        let mut lb_out = ConservativeLoopBreaker::new(LoopBreakerMode::Nudge);
        let mut nudges = Vec::new();
        let mut terminated_at = None;
        for step in 0..500 {
            let tok = pattern[step % pattern.len()];
            let expected_next = pattern[(step + 1) % pattern.len()];
            match lb_out.observe_generated(tok, 0.98, false) {
                LoopAction::NudgeBanToken(ban) => {
                    assert_eq!(ban, expected_next);
                    assert_ne!(ban, tok);
                    nudges.push(step);
                }
                LoopAction::Terminate => {
                    terminated_at = Some(step);
                    break;
                }
                _ => {}
            }
        }
        assert_eq!(nudges.len(), 6);
        assert!(nudges[0] < 160);
        assert!(terminated_at.is_some_and(|s| s < 380));

        let mut lb_think = ConservativeLoopBreaker::new(LoopBreakerMode::Nudge);
        let mut saw_force_close = false;
        for step in 0..500 {
            let tok = pattern[step % pattern.len()];
            if matches!(
                lb_think.observe_generated(tok, 0.98, true),
                LoopAction::ForceCloseAndRollback { .. }
            ) {
                saw_force_close = true;
                break;
            }
        }
        assert!(saw_force_close);
    }

    #[test]
    fn ngram4_draft_min_match_requires_full_suffix_and_returns_continuation() {
        let mut idx = Ngram4Index::new(16, 1024);
        let seq: Vec<u32> = (10..30).collect();
        for &t in &seq {
            idx.push(t);
        }
        let mut out = Vec::new();
        idx.draft_min_match(&[99, 98, 14, 15, 16, 17], 6, 7, &mut out);
        assert!(out.is_empty());
        let m = idx.draft_with_match(&[12, 13, 14, 15, 16, 17], 6, 7, &mut out);
        assert_eq!(m, 6);
        assert_eq!(out, vec![18, 19, 20, 21, 22, 23, 24]);

        for &t in &[500, 501, 14, 15, 16, 17, 777, 778] {
            idx.push(t);
        }
        let m2 = idx.draft_with_match(&[12, 13, 14, 15, 16, 17], 6, 7, &mut out);
        assert_eq!(m2, 6);
        assert_eq!(out, vec![18, 19, 20, 21, 22, 23, 24]);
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
                ChatDialect::DeepSeekV41 => {
                    assert!(rendered.contains(DS41_SYSTEM));
                    assert!(rendered.contains(DS41_USER));
                    assert!(rendered.contains(DS41_CALLS_OPEN));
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
        trunc_cfg.stream_tools = false;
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
        cfg.stream_tools = false;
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
        cfg.stream_tools = false;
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
    fn streaming_parser_streams_tool_args_deltas_for_mistral_and_qwen() {
        let write_tool = ToolDefinition {
            name: "write_file".to_string(),
            description: Some("Write file".to_string()),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "content": { "type": "string" },
                    "line": { "type": "integer" }
                },
                "required": ["path", "content"]
            }),
        };

        let run_stream = |dialect: ChatDialect, tools: Vec<ToolDefinition>, raw: &str| {
            let mut cfg = ToolParserConfig::new(dialect);
            cfg.tools = tools;
            cfg.stream_tools = true;
            let mut parser = StreamingToolParser::new(cfg);
            let mut events = Vec::new();
            let chars: Vec<char> = raw.chars().collect();
            for ch in chars.chunks(3) {
                let s: String = ch.iter().collect();
                events.extend(parser.push_text(&s).events);
            }
            events.extend(parser.finish());
            events
        };

        let m_args = run_stream(
            ChatDialect::MistralTekken,
            vec![weather_tool()],
            "[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Paris\",\"unit\":\"c\"}",
        );
        let m_starts: Vec<_> = m_args
            .iter()
            .filter(
                |e| matches!(e, ParseEvent::ToolCallStart { name, .. } if name == "get_weather"),
            )
            .collect();
        let m_deltas: Vec<&str> = m_args
            .iter()
            .filter_map(|e| match e {
                ParseEvent::ToolCallArgsDelta { delta, .. } => Some(delta.as_str()),
                _ => None,
            })
            .collect();
        let m_complete: Vec<&ParsedToolCall> = m_args
            .iter()
            .filter_map(|e| match e {
                ParseEvent::ToolCallComplete(tc) => Some(tc),
                _ => None,
            })
            .collect();
        assert_eq!(m_starts.len(), 1);
        assert!(m_deltas.len() >= 3);
        assert_eq!(m_complete.len(), 1);
        let m_joined: Value = serde_json::from_str(&m_deltas.concat()).unwrap();
        assert_eq!(m_joined, m_complete[0].arguments);

        let m_arr = run_stream(
            ChatDialect::MistralTekken,
            vec![weather_tool()],
            "[TOOL_CALLS][{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}},{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Berlin\"}}]",
        );
        let mut by_id: std::collections::HashMap<String, String> = std::collections::HashMap::new();
        let mut arr_done = Vec::new();
        for ev in &m_arr {
            match ev {
                ParseEvent::ToolCallArgsDelta { id, delta, .. } => {
                    by_id.entry(id.clone()).or_default().push_str(delta);
                }
                ParseEvent::ToolCallComplete(tc) => arr_done.push(tc),
                _ => {}
            }
        }
        assert_eq!(arr_done.len(), 2);
        for tc in &arr_done {
            let parsed: Value = serde_json::from_str(&by_id[&tc.id]).unwrap();
            assert_eq!(parsed, tc.arguments);
        }

        let q_json = run_stream(
            ChatDialect::Qwen,
            vec![weather_tool()],
            "<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Lyon\",\"unit\":\"c\"}}</tool_call>",
        );
        let q_deltas: String = q_json
            .iter()
            .filter_map(|e| match e {
                ParseEvent::ToolCallArgsDelta { delta, .. } => Some(delta.as_str()),
                _ => None,
            })
            .collect();
        let q_done: Vec<&ParsedToolCall> = q_json
            .iter()
            .filter_map(|e| match e {
                ParseEvent::ToolCallComplete(tc) => Some(tc),
                _ => None,
            })
            .collect();
        assert_eq!(q_done.len(), 1);
        assert_eq!(
            serde_json::from_str::<Value>(&q_deltas).unwrap(),
            q_done[0].arguments
        );

        let q_xml = run_stream(
            ChatDialect::Qwen,
            vec![write_tool],
            "<tool_call>\n<function=write_file>\n<parameter=path>\nsrc/main.rs\n</parameter>\n<parameter=content>\nline1\n\"quoted\"\n\n</parameter>\n<parameter=line>\n42\n</parameter>\n</function>\n</tool_call>",
        );
        let xml_deltas: Vec<&str> = q_xml
            .iter()
            .filter_map(|e| match e {
                ParseEvent::ToolCallArgsDelta { delta, .. } => Some(delta.as_str()),
                _ => None,
            })
            .collect();
        let xml_done: Vec<&ParsedToolCall> = q_xml
            .iter()
            .filter_map(|e| match e {
                ParseEvent::ToolCallComplete(tc) => Some(tc),
                _ => None,
            })
            .collect();
        assert!(xml_deltas.len() >= 5);
        assert_eq!(xml_done.len(), 1);
        let xml_parsed: Value = serde_json::from_str(&xml_deltas.concat()).unwrap();
        assert_eq!(xml_parsed, xml_done[0].arguments);
        assert_eq!(xml_parsed["content"], "line1\n\"quoted\"\n");
        assert_eq!(xml_parsed["line"], 42);
    }

    #[test]
    fn streaming_parser_schema_violation_triggers_one_shot_retry_then_abort() {
        let mut cfg = ToolParserConfig::new(ChatDialect::Qwen);
        cfg.tools = vec![weather_tool()];
        cfg.stream_tools = false;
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
        assert!(!ctrl.is_active());
        assert_eq!(ctrl.compute_mask().unwrap(), MaskAction::Unconstrained);

        assert!(ctrl.commit_token(trigger_id, "[TOOL_CALLS]").unwrap());
        assert_eq!(ctrl.stats().activations, 2);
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
        assert!(!ctrl.is_active());
        assert_eq!(ctrl.compute_mask().unwrap(), MaskAction::Unconstrained);

        let mut cfg = ToolParserConfig::new(ChatDialect::MistralTekken);
        cfg.tools = vec![weather_tool()];
        cfg.stream_tools = false;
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
        let Ok(raw_path) = std::env::var("CALDERA_TEST_MISTRAL5_MODEL") else {
            return;
        };
        let basalt_path = Path::new(&raw_path);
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
        assert!(!ctrl.is_active());
        assert_eq!(ctrl.compute_mask().unwrap(), MaskAction::Unconstrained);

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
        assert!(!ctrl.is_active());
        assert_eq!(ctrl.compute_mask().unwrap(), MaskAction::Unconstrained);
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
        assert!(!ctrl.is_active());
        assert_eq!(ctrl.compute_mask().unwrap(), MaskAction::Unconstrained);

        let mut pcfg = ToolParserConfig::new(ChatDialect::MistralTekken);
        pcfg.tools = tools;
        let mut parser = StreamingToolParser::new(pcfg);
        let out = parser.push_text(&format!("[TOOL_CALLS]{payload}"));
        let completed: Vec<&ParsedToolCall> = out
            .events
            .iter()
            .filter_map(|e| match e {
                ParseEvent::ToolCallComplete(tc) => Some(tc),
                _ => None,
            })
            .collect();
        assert_eq!(completed.len(), 1);
        let tc = completed[0];
        assert_eq!(tc.name, "workspace_note");
        assert_eq!(tc.arguments["op"], "area");
        assert_eq!(tc.arguments["id"], "repo_overview");
        assert_eq!(tc.arguments["name"], "Repo Overview");
        assert_eq!(tc.arguments["status"], "in_progress");

        if let Ok(raw_path) = std::env::var("CALDERA_TEST_MISTRAL5_MODEL") {
            let basalt_path = Path::new(&raw_path);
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
                assert!(!rctrl.is_active());
            }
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

    fn encode_test_b64(data: &[u8]) -> String {
        const TABLE: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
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

    fn encode_rgb_image(w: u32, h: u32, fmt: image::ImageFormat) -> Vec<u8> {
        let mut img = image::RgbImage::new(w, h);
        for (x, y, px) in img.enumerate_pixels_mut() {
            *px = image::Rgb([(x % 255) as u8, (y % 255) as u8, 128]);
        }
        let dyn_img = image::DynamicImage::ImageRgb8(img);
        let mut cursor = std::io::Cursor::new(Vec::new());
        dyn_img.write_to(&mut cursor, fmt).unwrap();
        cursor.into_inner()
    }

    #[test]
    fn vision_validates_png_jpeg_webp_gif_rejects_corrupt_and_encode_chat_avoids_tls() {
        for (fmt, media, short) in [
            (image::ImageFormat::Png, "image/png", "png"),
            (image::ImageFormat::Jpeg, "image/jpeg", "jpeg"),
            (image::ImageFormat::WebP, "image/webp", "webp"),
            (image::ImageFormat::Gif, "image/gif", "gif"),
        ] {
            let bytes = encode_rgb_image(48, 32, fmt);
            let (w, h, detected_media) = validate_image_bytes(&bytes).unwrap();
            assert_eq!((w, h), (48, 32));
            assert_eq!(detected_media, media);
            assert_eq!(probe_image_dimensions(&bytes).unwrap(), (48, 32));
            let b64 = encode_test_b64(&bytes);
            let att = decode_image_base64(media, &b64).unwrap();
            assert_eq!(att.media_type, media);
            assert_eq!(att.bytes, bytes);
            let uri = format!("data:{media};base64,{b64}");
            let att2 = parse_data_uri_image(&uri).unwrap();
            assert_eq!(att2.bytes, bytes);
            let summary = summarize_data_uri_image(&uri);
            assert!(summary.starts_with(&format!("[image: 48x32 {short}, ")));
            assert!(summary.contains("blake3:"));
            assert!(summary.ends_with(']'));
        }

        let mut corrupt_png = encode_rgb_image(16, 16, image::ImageFormat::Png);
        corrupt_png.truncate(30);
        assert!(validate_image_bytes(&corrupt_png).is_err());

        let header_only_jpg = vec![
            0xff, 0xd8, 0xff, 0xc0, 0x00, 0x11, 0x08, 0x00, 0x10, 0x00, 0x10, 0x03, 0x01, 0x11,
            0x00, 0x02, 0x11, 0x00, 0x03, 0x11, 0x00, 0xff, 0xd9,
        ];
        assert!(validate_image_bytes(&header_only_jpg).is_err());
        assert!(validate_image_bytes(b"not an image at all").is_err());
        assert!(decode_image_base64("image/bmp", "Qk0=").is_err());

        let qwen_codec = HfChatCodec::from_json_str(
            &byte_level_tokenizer_json(ChatDialect::Qwen),
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(qwen_codec.vision_spec().image_size, 768);
        assert_eq!(qwen_codec.vision_spec().patch_size, 16);
        assert_eq!(qwen_codec.vision_spec().spatial_merge_size, 2);

        let png = encode_rgb_image(64, 64, image::ImageFormat::Png);
        let req = ChatRenderRequest {
            messages: vec![ChatMessage::user_with_images(
                "look",
                vec![ImageAttachment {
                    media_type: "image/png".to_string(),
                    bytes: png,
                }],
            )],
            tools: Vec::new(),
            add_generation_prompt: true,
            enable_thinking: Some(false),
            ..Default::default()
        };
        let encoded = qwen_codec.encode_chat(&req).unwrap();
        assert_eq!(encoded.images.len(), 1);
        assert_eq!(encoded.images[0].cols, 2);
        assert_eq!(encoded.images[0].rows, 2);
        assert!(encoded.rendered.contains("<|vision_start|>"));
        assert!(!encoded.tokens.is_empty());
        let (rendered2, imgs2) = qwen_codec.render_chat_with_images(&req).unwrap();
        assert_eq!(rendered2, encoded.rendered);
        assert_eq!(imgs2, encoded.images);
    }

    #[test]
    fn template_sort_keys_qwen4_protocol_dedup_tools_and_deferred_tools() {
        let cfg_json = json!({
            "chat_template": "{{ tools[0] | tojson(sort_keys=False) }}||{{ tools[0] | tojson(sort_keys=True) }}||{{ messages[0].content | tojson(ensure_ascii=True) }}"
        })
        .to_string();
        let codec = HfChatCodec::from_json_str(
            &byte_level_tokenizer_json(ChatDialect::Qwen),
            Some(&cfg_json),
            None,
            None,
        )
        .unwrap();
        let mut props = serde_json::Map::new();
        props.insert("zeta".to_string(), json!({"type": "string"}));
        props.insert("alpha".to_string(), json!({"type": "integer"}));
        let tool = ToolDefinition {
            name: "demo".to_string(),
            description: Some("desc".to_string()),
            parameters: json!({"type": "object", "properties": props}),
        };
        let rendered = codec
            .render_chat(&ChatRenderRequest {
                messages: vec![ChatMessage::user("café")],
                tools: vec![tool.clone()],
                add_generation_prompt: false,
                ..Default::default()
            })
            .unwrap();
        let parts: Vec<&str> = rendered.split("||").collect();
        assert_eq!(parts.len(), 3);
        let unsorted: Value = serde_json::from_str(parts[0]).unwrap();
        assert!(unsorted.get("name").is_none());
        assert!(unsorted.get("parameters").is_none());
        assert_eq!(unsorted["function"]["name"], "demo");
        assert!(parts[0].find("\"zeta\"").unwrap() < parts[0].find("\"alpha\"").unwrap());
        assert!(parts[1].find("\"alpha\"").unwrap() < parts[1].find("\"zeta\"").unwrap());
        assert!(parts[2].contains("\\u00e9"));

        let qwen4_codec = HfChatCodec::from_json_str(
            &byte_level_tokenizer_json(ChatDialect::Qwen),
            None,
            Some(crate::template::QWEN4_CHAT_PROTOCOL_SENTINEL),
            Some(ChatDialect::Qwen),
        )
        .unwrap();
        let mut assistant = ChatMessage::assistant("  indented\n");
        assistant.reasoning_content = Some("  spaced thought  ".to_string());
        let mut tool_msg = ChatMessage::tool_result("c1", "boom");
        tool_msg.is_error = true;
        tool_msg.deferred_tools = vec![tool];
        let q4 = qwen4_codec
            .render_chat(&ChatRenderRequest {
                messages: vec![
                    ChatMessage::system("Sys prompt."),
                    ChatMessage::user("hi"),
                    assistant,
                    tool_msg,
                ],
                tools: vec![weather_tool()],
                add_generation_prompt: true,
                enable_thinking: Some(true),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(q4.matches("<|im_start|>system").count(), 1);
        assert!(q4.contains("Sys prompt.\n\nReasoning effort is set to high."));
        assert!(q4.contains("<think>  spaced thought  </think>  indented\n"));
        assert!(q4.contains("<tools>\n"));
        assert!(q4.contains("[ERROR] boom"));
    }

    #[test]
    fn parser_unclosed_think_suffix_gating_and_close_tag_inside_json_string() {
        let user_mentions_think =
            "<|im_start|>user\nShow me <think> example<|im_end|>\n<|im_start|>assistant\n";
        assert_eq!(
            unclosed_think_close_tag(ChatDialect::Qwen, user_mentions_think),
            None
        );
        let assistant_opens_think =
            "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>";
        assert_eq!(
            unclosed_think_close_tag(ChatDialect::Qwen, assistant_opens_think),
            Some("</think>")
        );
        let mistral_user_think = "<s>[INST]Explain [THINK] syntax[/INST]";
        assert_eq!(
            unclosed_think_close_tag(ChatDialect::MistralTekken, mistral_user_think),
            None
        );

        let mut cfg_off = ToolParserConfig::new(ChatDialect::Qwen);
        cfg_off.enable_thinking = false;
        let mut p_off = StreamingToolParser::from_rendered_prompt(cfg_off, assistant_opens_think);
        assert!(!p_off.in_thinking());
        let out_off = p_off.push_text("<think>literal</think>");
        let mut off_text = String::new();
        for ev in out_off.events.into_iter().chain(p_off.finish()) {
            match ev {
                ParseEvent::TextDelta(t) => off_text.push_str(&t),
                other => panic!("expected verbatim TextDelta when thinking off, got {other:?}"),
            }
        }
        assert_eq!(off_text, "<think>literal</think>");

        let cfg_mid = ToolParserConfig::new(ChatDialect::Qwen);
        let mut p_mid = StreamingToolParser::new(cfg_mid);
        let out_mid = p_mid.push_text("Prose mentioning <think> tag.");
        let mut mid_text = String::new();
        for ev in out_mid.events.into_iter().chain(p_mid.finish()) {
            match ev {
                ParseEvent::TextDelta(t) => mid_text.push_str(&t),
                other => panic!("mid-turn <think> must stay TextDelta, got {other:?}"),
            }
        }
        assert_eq!(mid_text, "Prose mentioning <think> tag.");

        let mut cfg_tool = ToolParserConfig::new(ChatDialect::Qwen);
        cfg_tool.tools = vec![weather_tool()];
        let mut p_tool = StreamingToolParser::new(cfg_tool);
        let payload = "<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"hello </tool_call> \\\"</tool_call>\\\" world\"}}</tool_call>";
        let out_tool = p_tool.push_text(payload);
        let completed: Vec<&ParsedToolCall> = out_tool
            .events
            .iter()
            .filter_map(|e| match e {
                ParseEvent::ToolCallComplete(tc) => Some(tc),
                _ => None,
            })
            .collect();
        assert_eq!(completed.len(), 1);
        assert_eq!(
            completed[0].arguments["city"],
            "hello </tool_call> \"</tool_call>\" world"
        );
    }

    #[test]
    fn glimmer_aborts_truncated_unknown_and_schema_invalid_and_escapes_literal_patch() {
        let mut p_trunc = GlimmerParser::new(true, vec![weather_tool()], true);
        let _ = p_trunc.feed(&GlimmerParser::mark_framing_literals(
            " to=get_weather<|message|><atem:function_calls><atem:invoke name=\"get_weather\"><atem:parameter name=\"city\">Par",
        ));
        let fin = p_trunc.finish();
        assert!(
            fin.iter()
                .any(|e| matches!(e, ParseEvent::ToolCallAborted { .. }))
        );
        assert!(
            !fin.iter()
                .any(|e| matches!(e, ParseEvent::ToolCallComplete(_)))
        );

        let mut p_unknown = GlimmerParser::new(true, vec![weather_tool()], true);
        let evs_u = p_unknown.feed(&GlimmerParser::mark_framing_literals(
            " to=evil<|message|><atem:function_calls><atem:invoke name=\"evil\"><atem:parameter name=\"city\">Paris</atem:parameter></atem:invoke></atem:function_calls><|eot|>",
        ));
        assert!(
            evs_u
                .iter()
                .any(|e| matches!(e, ParseEvent::ToolCallAborted { .. }))
        );
        assert!(
            !evs_u
                .iter()
                .any(|e| matches!(e, ParseEvent::ToolCallComplete(_)))
        );

        let mut p_bad_schema = GlimmerParser::new(true, vec![weather_tool()], true);
        let evs_s = p_bad_schema.feed(&GlimmerParser::mark_framing_literals(
            " to=get_weather<|message|><atem:function_calls><atem:invoke name=\"get_weather\"><atem:parameter name=\"unit\">c</atem:parameter></atem:invoke></atem:function_calls><|eot|>",
        ));
        assert!(
            evs_s
                .iter()
                .any(|e| matches!(e, ParseEvent::ToolCallAborted { .. }))
        );
        assert!(
            !evs_s
                .iter()
                .any(|e| matches!(e, ParseEvent::ToolCallComplete(_)))
        );

        let png = encode_rgb_image(56, 56, image::ImageFormat::Png);
        let mut msg = ChatMessage::user("literal <|patch|> before image");
        msg.content_parts = vec![
            ChatContentPart::Text {
                text: "literal <|patch|> before image ".to_string(),
            },
            ChatContentPart::Image {
                image: ImageAttachment {
                    media_type: "image/png".to_string(),
                    bytes: png,
                },
            },
        ];
        msg.images = vec![match &msg.content_parts[1] {
            ChatContentPart::Image { image } => image.clone(),
            _ => unreachable!(),
        }];
        let req = ChatRenderRequest {
            messages: vec![msg],
            add_generation_prompt: true,
            ..Default::default()
        };
        let (rendered, pending) = crate::glimmer::render_muse_glimmer_template(
            ChatDialect::MuseGlimmer.default_template(),
            GLIMMER_BOS,
            &req,
            4096,
            28,
        )
        .unwrap();
        assert_eq!(pending.len(), 1);
        let lit_pos = rendered.find("literal <|patch|> before image ").unwrap();
        let img_start_pos = rendered.find(GLIMMER_IMAGE_START).unwrap();
        assert!(lit_pos < img_start_pos);
    }

    #[test]
    fn loop_breaker_full_mode_respects_32_token_cooldown_outside_think() {
        let mut lb = ConservativeLoopBreaker::new(LoopBreakerMode::Full);
        lb.window = 16;
        let pattern = [1u32, 2, 3, 4, 5, 6];
        let mut nudge_steps = Vec::new();
        for step in 0..300 {
            let tok = pattern[step % pattern.len()];
            if matches!(
                lb.observe_generated(tok, 0.95, false),
                LoopAction::NudgeBanToken(_)
            ) {
                nudge_steps.push(step);
            }
        }
        assert!(nudge_steps.len() >= 5);
        for w in nudge_steps.windows(2) {
            assert!(
                w[1] - w[0] >= 32,
                "cooldown violated between nudges at {} and {}",
                w[0],
                w[1]
            );
        }
    }

    #[test]
    fn schema_validator_resolves_json_pointer_refs_and_guards_cycles() {
        let schema = json!({
            "$defs": {
                "city": { "type": "string", "minLength": 2 },
                "slash/tilde~key": { "type": "integer", "minimum": 1 },
                "loop": { "$ref": "#/$defs/loop" }
            },
            "type": "object",
            "properties": {
                "city": { "$ref": "#/$defs/city" },
                "n": { "$ref": "#/$defs/slash~1tilde~0key" }
            },
            "required": ["city", "n"],
            "additionalProperties": false
        });
        assert!(validate_json_schema(&json!({"city": "Paris", "n": 2}), &schema).is_ok());
        assert!(validate_json_schema(&json!({"city": "A", "n": 2}), &schema).is_err());
        assert!(validate_json_schema(&json!({"city": "Paris", "n": 0}), &schema).is_err());

        let cyclic = json!({
            "$defs": { "a": { "$ref": "#/$defs/b" }, "b": { "$ref": "#/$defs/a" } },
            "$ref": "#/$defs/a"
        });
        assert!(validate_json_schema(&json!({}), &cyclic).is_err());
        assert!(validate_json_schema(&json!({}), &json!({"$ref": "#/$defs/missing"})).is_err());
    }

    #[test]
    fn grammar_additional_props_required_gt4_optional_think_multitoken_glimmer_cache_and_affinity()
    {
        let mistral_codec = HfChatCodec::from_json_str(
            &byte_level_tokenizer_json(ChatDialect::MistralTekken),
            None,
            None,
            None,
        )
        .unwrap();
        let engine = GrammarEngine::from_chat_codec(&mistral_codec).unwrap();

        let open_schema = json!({
            "type": "object",
            "properties": { "a": { "type": "string" } },
            "required": ["a"]
        });
        let mut open_ctrl = engine
            .create_lazy_controller(LazyGrammarConfig::immediate_json_schema(
                ChatDialect::MistralTekken,
                open_schema.clone(),
            ))
            .unwrap();
        for tok in mistral_codec.encode("{\"a\":\"ok\",\"extra\":42}").unwrap() {
            let MaskAction::Mask(m) = open_ctrl.compute_mask().unwrap() else {
                panic!("expected mask");
            };
            assert!(m.is_allowed(tok));
            let piece = mistral_codec.decode_raw(&[tok]).unwrap();
            open_ctrl.commit_token(tok, &piece).unwrap();
        }
        assert!(open_ctrl.is_accepting().unwrap());

        let hits_before = engine.cache_hits();
        let _cached_ctrl = engine
            .create_lazy_controller(LazyGrammarConfig::immediate_json_schema(
                ChatDialect::MistralTekken,
                open_schema,
            ))
            .unwrap();
        assert_eq!(engine.cache_hits(), hits_before + 1);
        assert!(engine.cache_len() >= 1);

        let five_req = json!({
            "type": "object",
            "properties": {
                "a": { "type": "integer" },
                "b": { "type": "integer" },
                "c": { "type": "integer" },
                "d": { "type": "integer" },
                "e": { "type": "integer" },
                "opt": { "type": "string" }
            },
            "required": ["a", "b", "c", "d", "e"],
            "additionalProperties": false
        });
        let mut ctrl5 = engine
            .create_lazy_controller(LazyGrammarConfig::immediate_json_schema(
                ChatDialect::MistralTekken,
                five_req.clone(),
            ))
            .unwrap();
        for tok in mistral_codec
            .encode("{\"opt\":\"x\",\"a\":1,\"b\":2,\"c\":3,\"d\":4,\"e\":5}")
            .unwrap()
        {
            let MaskAction::Mask(m) = ctrl5.compute_mask().unwrap() else {
                panic!("expected mask");
            };
            assert!(m.is_allowed(tok));
            let piece = mistral_codec.decode_raw(&[tok]).unwrap();
            ctrl5.commit_token(tok, &piece).unwrap();
        }
        assert!(ctrl5.is_accepting().unwrap());

        let mut ctrl5_bad = engine
            .create_lazy_controller(LazyGrammarConfig::immediate_json_schema(
                ChatDialect::MistralTekken,
                five_req,
            ))
            .unwrap();
        let mut rejected_incomplete = false;
        for tok in mistral_codec
            .encode("{\"a\":1,\"b\":2,\"c\":3,\"d\":4}")
            .unwrap()
        {
            let MaskAction::Mask(m) = ctrl5_bad.compute_mask().unwrap() else {
                panic!("expected mask");
            };
            if !m.is_allowed(tok) {
                rejected_incomplete = true;
                break;
            }
            let piece = mistral_codec.decode_raw(&[tok]).unwrap();
            ctrl5_bad.commit_token(tok, &piece).unwrap();
        }
        assert!(rejected_incomplete || !ctrl5_bad.is_accepting().unwrap());

        let opt_schema = json!({
            "type": "object",
            "properties": { "ans": { "type": "integer" } },
            "required": ["ans"],
            "additionalProperties": false
        });
        let mut opt_think_ctrl = engine
            .create_lazy_controller(LazyGrammarConfig::json_schema_with_thinking(
                ChatDialect::MistralTekken,
                opt_schema.clone(),
                false,
                true,
            ))
            .unwrap();
        let think_toks = mistral_codec
            .encode("[THINK]reasoning freely[/THINK]")
            .unwrap();
        let MaskAction::Mask(m0) = opt_think_ctrl.compute_mask().unwrap() else {
            panic!("expected step0 mask");
        };
        assert!(m0.is_allowed(think_toks[0]));
        assert!(m0.is_allowed(mistral_codec.encode("{").unwrap()[0]));
        for (idx, &tok) in think_toks.iter().enumerate() {
            if idx > 0 {
                assert_eq!(
                    opt_think_ctrl.compute_mask().unwrap(),
                    MaskAction::Unconstrained
                );
            }
            let piece = mistral_codec.decode_raw(&[tok]).unwrap();
            opt_think_ctrl.commit_token(tok, &piece).unwrap();
        }
        assert!(opt_think_ctrl.is_active());
        for tok in mistral_codec.encode("{\"ans\":7}").unwrap() {
            let MaskAction::Mask(m) = opt_think_ctrl.compute_mask().unwrap() else {
                panic!("expected mask after think");
            };
            assert!(m.is_allowed(tok));
            let piece = mistral_codec.decode_raw(&[tok]).unwrap();
            opt_think_ctrl.commit_token(tok, &piece).unwrap();
        }
        assert!(opt_think_ctrl.is_accepting().unwrap());

        let mut direct_ctrl = engine
            .create_lazy_controller(LazyGrammarConfig::json_schema_with_thinking(
                ChatDialect::MistralTekken,
                opt_schema,
                false,
                true,
            ))
            .unwrap();
        for tok in mistral_codec.encode("{\"ans\":9}").unwrap() {
            let MaskAction::Mask(m) = direct_ctrl.compute_mask().unwrap() else {
                panic!("expected mask on direct json");
            };
            assert!(m.is_allowed(tok));
            let piece = mistral_codec.decode_raw(&[tok]).unwrap();
            direct_ctrl.commit_token(tok, &piece).unwrap();
        }
        assert!(direct_ctrl.is_accepting().unwrap());

        let mut no_special_qwen_val: Value =
            serde_json::from_str(&byte_level_tokenizer_json(ChatDialect::Qwen)).unwrap();
        no_special_qwen_val["added_tokens"]
            .as_array_mut()
            .unwrap()
            .retain(|v| v["content"] != "<tool_call>" && v["content"] != "</tool_call>");
        let split_codec = HfChatCodec::from_json_str(
            &no_special_qwen_val.to_string(),
            None,
            None,
            Some(ChatDialect::Qwen),
        )
        .unwrap();
        let split_engine = GrammarEngine::from_chat_codec(&split_codec).unwrap();
        let mut split_ctrl = split_engine
            .create_lazy_controller(LazyGrammarConfig::forced_tool_calls(
                ChatDialect::Qwen,
                vec![weather_tool()],
                true,
            ))
            .unwrap();
        let trigger_toks = split_codec.encode("<tool_call>").unwrap();
        assert!(trigger_toks.len() > 1);
        for &tok in &trigger_toks {
            let piece = split_codec.decode_raw(&[tok]).unwrap();
            split_ctrl.commit_token(tok, &piece).unwrap();
        }
        assert!(split_ctrl.is_active());
        for tok in split_codec
            .encode("{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Oslo\"}}</tool_call>")
            .unwrap()
        {
            let MaskAction::Mask(m) = split_ctrl.compute_mask().unwrap() else {
                panic!("expected mask after multi-token trigger");
            };
            assert!(m.is_allowed(tok));
            let piece = split_codec.decode_raw(&[tok]).unwrap();
            split_ctrl.commit_token(tok, &piece).unwrap();
        }
        assert!(split_ctrl.is_accepting().unwrap());

        let glimmer_codec = HfChatCodec::from_json_str(
            &byte_level_tokenizer_json(ChatDialect::MuseGlimmer),
            None,
            None,
            Some(ChatDialect::MuseGlimmer),
        )
        .unwrap();
        let glimmer_engine = GrammarEngine::from_chat_codec(&glimmer_codec).unwrap();
        let mut g_ctrl = glimmer_engine
            .create_lazy_controller(LazyGrammarConfig::for_tool_calls(
                ChatDialect::MuseGlimmer,
                vec![weather_tool()],
            ))
            .unwrap();
        for tok in glimmer_codec.encode("<atem:function_calls>").unwrap() {
            let piece = glimmer_codec.decode_raw(&[tok]).unwrap();
            g_ctrl.commit_token(tok, &piece).unwrap();
        }
        assert!(g_ctrl.is_active());
        let g_body = "\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Paris</atem:parameter>\n<atem:parameter name=\"unit\">c</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        for tok in glimmer_codec.encode(g_body).unwrap() {
            let MaskAction::Mask(m) = g_ctrl.compute_mask().unwrap() else {
                panic!("expected glimmer mask");
            };
            assert!(m.is_allowed(tok));
            let piece = glimmer_codec.decode_raw(&[tok]).unwrap();
            g_ctrl.commit_token(tok, &piece).unwrap();
        }
        assert!(!g_ctrl.is_active());

        let mut g_json_ctrl = glimmer_engine
            .create_lazy_controller(LazyGrammarConfig::json_schema_with_thinking(
                ChatDialect::MuseGlimmer,
                json!({
                    "type": "object",
                    "properties": { "ok": { "type": "boolean" } },
                    "required": ["ok"],
                    "additionalProperties": false
                }),
                false,
                true,
            ))
            .unwrap();
        for tok in glimmer_codec
            .encode(
                " to=self<|message|>plan<|eom|><|start|>assistant to=user<|message|>{\"ok\":true}",
            )
            .unwrap()
        {
            if let MaskAction::Mask(m) = g_json_ctrl.compute_mask().unwrap() {
                assert!(m.is_allowed(tok));
            }
            let piece = glimmer_codec.decode_raw(&[tok]).unwrap();
            g_json_ctrl.commit_token(tok, &piece).unwrap();
        }
        assert!(g_json_ctrl.is_accepting().unwrap());

        #[cfg(target_os = "linux")]
        {
            let eng_clone = engine.clone();
            let handle = std::thread::spawn(move || {
                let before = caldera_hal::allowed_cpu_set();
                {
                    let mut ctrl = eng_clone
                        .create_lazy_controller(LazyGrammarConfig::immediate_json_schema(
                            ChatDialect::MistralTekken,
                            json!({"type": "object"}),
                        ))
                        .unwrap();
                    let _ = ctrl.compute_mask().unwrap();
                }
                let after = caldera_hal::allowed_cpu_set();
                assert_eq!(before, after);
            });
            handle.join().unwrap();
        }
    }

    #[test]
    fn basalt_tok_bundle_loads_synthetic_tekken_and_glimmer_codecs() {
        use caldera_formats::{
            BASALT_FILE_HEADER_BYTES, BASALT_HEADER_BYTES, BASALT_MAGIC,
            BASALT_SECTION_ENTRY_BYTES, sha256,
        };
        let build_basalt = |sections: &[(&str, &[u8])]| -> Vec<u8> {
            let mut cursor = BASALT_HEADER_BYTES as u64;
            let mut placed: Vec<(&str, u64, &[u8])> = Vec::with_capacity(sections.len());
            for &(name, data) in sections {
                placed.push((name, cursor, data));
                cursor += (data.len() as u64).div_ceil(4096).max(1) * 4096;
            }
            let mut buf = vec![0u8; cursor as usize];
            buf[0..8].copy_from_slice(&BASALT_MAGIC);
            buf[8..12].copy_from_slice(&2u32.to_le_bytes());
            buf[12..16].copy_from_slice(&(placed.len() as u32).to_le_bytes());
            buf[16..24].copy_from_slice(&cursor.to_le_bytes());
            for (i, &(name, off, data)) in placed.iter().enumerate() {
                let e = BASALT_FILE_HEADER_BYTES + i * BASALT_SECTION_ENTRY_BYTES;
                let nb = name.as_bytes();
                buf[e..e + nb.len()].copy_from_slice(nb);
                buf[e + 64..e + 72].copy_from_slice(&off.to_le_bytes());
                buf[e + 72..e + 80].copy_from_slice(&(data.len() as u64).to_le_bytes());
                buf[e + 80..e + 112].copy_from_slice(&sha256(data));
                buf[e + 112] = 0;
                buf[off as usize..off as usize + data.len()].copy_from_slice(data);
            }
            buf
        };

        let dir =
            std::env::temp_dir().join(format!("caldera_codec_basalt_tok_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mut vocab_map = serde_json::Map::new();
        let mut ttypes = Vec::new();
        let mut id = 0u32;
        for ch in ['a', 'b', 'c', 'h', 'i', ' ', '!', '\n'] {
            let sym = match ch {
                ' ' => "\u{0120}".to_string(),
                '\n' => "\u{010a}".to_string(),
                c => c.to_string(),
            };
            vocab_map.insert(sym, json!(id));
            ttypes.push(1u32);
            id += 1;
        }
        for sp in [
            "<s>",
            "</s>",
            "[INST]",
            "[/INST]",
            "<|begin_of_text|>",
            "<|end_of_text|>",
            "<|start|>",
            "<|message|>",
            "<|eom|>",
            "<|eot|>",
        ] {
            vocab_map.insert(sp.to_string(), json!(id));
            ttypes.push(3u32);
            id += 1;
        }
        let vocab_bytes = serde_json::to_vec(&vocab_map).unwrap();
        let merges_bytes = b"#version: 0.2\n".to_vec();
        let ttypes_bytes = serde_json::to_vec(&ttypes).unwrap();

        let m5_meta = serde_json::to_vec(&json!({
            "format": "basalt",
            "version": 2,
            "arch": "mistral5",
            "gguf_kv": {
                "general.architecture": "mistral5",
                "tokenizer.ggml.bos_token_id": 8,
                "tokenizer.ggml.eos_token_id": 9
            },
            "tensors": {}
        }))
        .unwrap();
        let m5_path = dir.join("m5.basalt");
        std::fs::write(
            &m5_path,
            build_basalt(&[
                ("meta", &m5_meta),
                ("tokenizer/vocab.json", &vocab_bytes),
                ("tokenizer/merges.txt", &merges_bytes),
                ("tokenizer/token_type.json", &ttypes_bytes),
            ]),
        )
        .unwrap();
        let m5_codec = MistralTekkenCodec::from_basalt_file(&m5_path).unwrap();
        assert_eq!(m5_codec.dialect(), ChatDialect::MistralTekken);
        let m5_enc = m5_codec
            .encode_chat(&ChatRenderRequest {
                messages: vec![ChatMessage::user("hi")],
                add_generation_prompt: true,
                ..Default::default()
            })
            .unwrap();
        assert!(m5_enc.rendered.contains("[INST]hi[/INST]"));
        assert!(!m5_enc.tokens.is_empty());

        let gl_meta = serde_json::to_vec(&json!({
            "format": "basalt",
            "version": 2,
            "arch": "museglimmer",
            "gguf_kv": {
                "general.architecture": "museglimmer",
                "tokenizer.ggml.bos_token_id": 12,
                "tokenizer.ggml.eos_token_id": 17
            },
            "tensors": {}
        }))
        .unwrap();
        let gl_path = dir.join("gl.basalt");
        std::fs::write(
            &gl_path,
            build_basalt(&[
                ("meta", &gl_meta),
                ("tokenizer/vocab.json", &vocab_bytes),
                ("tokenizer/merges.txt", &merges_bytes),
                ("tokenizer/token_type.json", &ttypes_bytes),
            ]),
        )
        .unwrap();
        let gl_codec = MuseGlimmerCodec::from_basalt_file(&gl_path).unwrap();
        assert_eq!(gl_codec.dialect(), ChatDialect::MuseGlimmer);
        let gl_enc = gl_codec
            .encode_chat(&ChatRenderRequest {
                messages: vec![ChatMessage::user("hi")],
                add_generation_prompt: true,
                ..Default::default()
            })
            .unwrap();
        assert!(
            gl_enc
                .rendered
                .contains("<|start|>user<|message|>hi<|eot|>")
        );
        assert!(!gl_enc.tokens.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn qwen_xml_tool_call_with_literal_tool_call_close_inside_parameter() {
        let edit_tool = ToolDefinition {
            name: "edit_file".to_string(),
            description: Some("Edit file content".to_string()),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "content": { "type": "string" }
                },
                "required": ["path", "content"],
                "additionalProperties": false
            }),
        };
        let payload = "<tool_call>\n<function=edit_file>\n<parameter=path>\nsrc/parser.rs\n</parameter>\n<parameter=content>\nlet tag = \"</tool_call>\";\nlet end = \"</function></tool_call>\";\n</parameter>\n</function>\n</tool_call>";
        for chunk_size in [1usize, 3, 7, 19, payload.len()] {
            let mut cfg = ToolParserConfig::new(ChatDialect::Qwen);
            cfg.tools = vec![edit_tool.clone()];
            cfg.stream_tools = true;
            let mut parser = StreamingToolParser::new(cfg);
            let mut events = Vec::new();
            let chars: Vec<char> = payload.chars().collect();
            for ch in chars.chunks(chunk_size) {
                let piece: String = ch.iter().collect();
                let step = parser.push_text(&piece);
                assert_eq!(step.recovery, RecoveryAction::None);
                events.extend(step.events);
            }
            events.extend(parser.finish());
            assert!(
                !events
                    .iter()
                    .any(|e| matches!(e, ParseEvent::ToolCallAborted { .. })),
                "chunk_size={chunk_size} aborted prematurely"
            );
            let mut streamed_json = String::new();
            let mut complete = Vec::new();
            for ev in events {
                match ev {
                    ParseEvent::ToolCallArgsDelta { delta, .. } => streamed_json.push_str(&delta),
                    ParseEvent::ToolCallComplete(tc) => complete.push(tc),
                    _ => {}
                }
            }
            assert_eq!(complete.len(), 1);
            let expected_content =
                "let tag = \"</tool_call>\";\nlet end = \"</function></tool_call>\";";
            assert_eq!(
                complete[0].arguments["path"].as_str(),
                Some("src/parser.rs")
            );
            assert_eq!(
                complete[0].arguments["content"].as_str(),
                Some(expected_content)
            );
            let streamed_val: Value = serde_json::from_str(&streamed_json).unwrap();
            assert_eq!(streamed_val, complete[0].arguments);
        }

        let malformed_tail = "<tool_call><function=edit_file><parameter=path>a.rs</parameter>trailing</function></tool_call>";
        let mut cfg = ToolParserConfig::new(ChatDialect::Qwen);
        cfg.tools = vec![edit_tool];
        cfg.stream_tools = true;
        let mut parser = StreamingToolParser::new(cfg);
        let step = parser.push_text(malformed_tail);
        let mut deltas = String::new();
        for ev in step.events {
            if let ParseEvent::ToolCallArgsDelta { delta, .. } = ev {
                deltas.push_str(&delta);
            }
        }
        assert!(
            deltas.starts_with('{') && deltas.ends_with('}'),
            "deltas={deltas}"
        );
    }

    #[test]
    fn qwen_xml_nullable_ref_union_and_enum_string_schemas_stay_json_strings() {
        let tool = ToolDefinition {
            name: "record_item".to_string(),
            description: None,
            parameters: json!({
                "$defs": {
                    "str_ref": { "type": "string" }
                },
                "type": "object",
                "properties": {
                    "code": { "type": ["string", "null"] },
                    "flag": { "type": ["string", "null"] },
                    "empty": { "type": ["string", "null"] },
                    "union_val": { "anyOf": [{ "type": "string" }, { "type": "null" }] },
                    "ref_val": { "$ref": "#/$defs/str_ref" },
                    "enum_val": { "enum": ["100", "200"] }
                },
                "required": ["code", "flag", "empty", "union_val", "ref_val", "enum_val"],
                "additionalProperties": false
            }),
        };
        let payload = concat!(
            "<tool_call><function=record_item>",
            "<parameter=code>123</parameter>",
            "<parameter=flag>true</parameter>",
            "<parameter=empty>null</parameter>",
            "<parameter=union_val>456</parameter>",
            "<parameter=ref_val>false</parameter>",
            "<parameter=enum_val>100</parameter>",
            "</function></tool_call>"
        );
        let mut cfg = ToolParserConfig::new(ChatDialect::Qwen);
        cfg.tools = vec![tool];
        cfg.stream_tools = true;
        let mut parser = StreamingToolParser::new(cfg);
        let mut events = Vec::new();
        for ch in payload.chars() {
            let s = ch.to_string();
            let step = parser.push_text(&s);
            assert_eq!(step.recovery, RecoveryAction::None);
            events.extend(step.events);
        }
        events.extend(parser.finish());
        let mut streamed_json = String::new();
        let mut complete = Vec::new();
        for ev in events {
            match ev {
                ParseEvent::ToolCallArgsDelta { delta, .. } => streamed_json.push_str(&delta),
                ParseEvent::ToolCallComplete(tc) => complete.push(tc),
                ParseEvent::ToolCallAborted { .. } => panic!("unexpected abort"),
                _ => {}
            }
        }
        assert_eq!(complete.len(), 1);
        let expected = json!({
            "code": "123",
            "flag": "true",
            "empty": null,
            "union_val": "456",
            "ref_val": "false",
            "enum_val": "100"
        });
        assert_eq!(complete[0].arguments, expected);
        let streamed_val: Value = serde_json::from_str(&streamed_json).unwrap();
        assert_eq!(streamed_val, expected);
    }

    #[test]
    fn grammar_cached_mask_ref_forced_token_and_optional_think_zero_clone() {
        let mistral_codec = HfChatCodec::from_json_str(
            &byte_level_tokenizer_json(ChatDialect::MistralTekken),
            None,
            None,
            Some(ChatDialect::MistralTekken),
        )
        .unwrap();
        let engine = GrammarEngine::from_chat_codec(&mistral_codec).unwrap();
        let schema = json!({
            "type": "object",
            "properties": { "ok": { "const": true } },
            "required": ["ok"],
            "additionalProperties": false
        });

        let mut ctrl = engine
            .create_lazy_controller(LazyGrammarConfig::json_schema_with_thinking(
                ChatDialect::MistralTekken,
                schema.clone(),
                false,
                true,
            ))
            .unwrap();
        let think_tok = mistral_codec.encode("[THINK]").unwrap()[0];
        let brace_tok = mistral_codec.encode("{").unwrap()[0];
        let z_tok = mistral_codec.encode("z").unwrap()[0];

        assert!(matches!(
            ctrl.compute_mask_ref().unwrap(),
            MaskActionRef::AllowedBits(_)
        ));
        let steps_after_first = ctrl.stats().constrained_steps;
        let ns_after_first = ctrl.stats().total_constrained_mask_ns;
        assert_eq!(steps_after_first, 1);

        assert_eq!(
            ctrl.check_token_allowed(think_tok).unwrap(),
            TokenAllowCheck::Allowed
        );
        assert_eq!(
            ctrl.check_token_allowed(brace_tok).unwrap(),
            TokenAllowCheck::Allowed
        );
        assert_eq!(
            ctrl.check_token_allowed(z_tok).unwrap(),
            TokenAllowCheck::Denied
        );
        assert_eq!(ctrl.stats().constrained_steps, steps_after_first);
        assert_eq!(ctrl.stats().total_constrained_mask_ns, ns_after_first);

        let think_piece = mistral_codec.decode_raw(&[think_tok]).unwrap();
        assert!(!ctrl.commit_token(think_tok, &think_piece).unwrap());
        assert_eq!(
            ctrl.compute_mask_ref().unwrap(),
            MaskActionRef::Unconstrained
        );
        assert_eq!(
            ctrl.check_token_allowed(z_tok).unwrap(),
            TokenAllowCheck::Unconstrained
        );

        let close_tok = mistral_codec.encode("[/THINK]").unwrap()[0];
        let close_piece = mistral_codec.decode_raw(&[close_tok]).unwrap();
        assert!(ctrl.commit_token(close_tok, &close_piece).unwrap());

        let mut forced_seen = false;
        for tok in mistral_codec.encode("{\"ok\":true}").unwrap() {
            let step_before = ctrl.stats().constrained_steps;
            let forced_tok = match ctrl.compute_mask_ref().unwrap() {
                MaskActionRef::ForceToken(ft) => Some(ft),
                MaskActionRef::AllowedBits(_) => None,
                other => panic!("unexpected mask action: {other:?}"),
            };
            assert_eq!(ctrl.stats().constrained_steps, step_before + 1);
            if let Some(ft) = forced_tok {
                forced_seen = true;
                assert_eq!(ft, tok);
                assert_eq!(
                    ctrl.check_token_allowed(z_tok).unwrap(),
                    TokenAllowCheck::ForceToken(ft)
                );
            } else {
                assert_eq!(
                    ctrl.check_token_allowed(tok).unwrap(),
                    TokenAllowCheck::Allowed
                );
            }
            assert_eq!(ctrl.stats().constrained_steps, step_before + 1);
            let piece = mistral_codec.decode_raw(&[tok]).unwrap();
            ctrl.commit_token(tok, &piece).unwrap();
        }
        assert!(forced_seen);
        assert!(ctrl.is_accepting().unwrap());

        let glimmer_codec = HfChatCodec::from_json_str(
            &byte_level_tokenizer_json(ChatDialect::MuseGlimmer),
            None,
            None,
            Some(ChatDialect::MuseGlimmer),
        )
        .unwrap();
        let glimmer_engine = GrammarEngine::from_chat_codec(&glimmer_codec).unwrap();
        let mut g_opt = glimmer_engine
            .create_lazy_controller(LazyGrammarConfig::json_schema_with_thinking(
                ChatDialect::MuseGlimmer,
                schema,
                false,
                true,
            ))
            .unwrap();
        let prefix_toks = glimmer_codec.encode(" to=self<|message|>").unwrap();
        assert!(prefix_toks.len() > 1);
        for &tok in &prefix_toks {
            let chk = g_opt.check_token_allowed(tok).unwrap();
            assert!(
                matches!(chk, TokenAllowCheck::Allowed)
                    || matches!(chk, TokenAllowCheck::ForceToken(t) if t == tok),
                "unexpected check for multi-token optional think: {chk:?}"
            );
            let piece = glimmer_codec.decode_raw(&[tok]).unwrap();
            g_opt.commit_token(tok, &piece).unwrap();
        }
        assert!(!g_opt.is_active());
        assert!(g_opt.in_think());
        g_opt.set_in_think(false);
        assert!(!g_opt.in_think());
    }

    mod prop_tests {
        use super::*;
        use proptest::prelude::*;

        proptest! {
            #[test]
            fn prop_base64_roundtrip_with_whitespace(data in proptest::collection::vec(any::<u8>(), 1..1024)) {
                let encoded = encode_test_b64(&data);
                let mut with_ws = String::with_capacity(encoded.len() + 32);
                for (i, ch) in encoded.chars().enumerate() {
                    if i % 19 == 7 {
                        with_ws.push('\n');
                    }
                    with_ws.push(ch);
                }
                let decoded = decode_base64(&with_ws).unwrap();
                prop_assert_eq!(decoded, data);
            }

            #[test]
            fn prop_qwen_tool_close_tag_inside_string_never_truncates(
                prefix in "[a-zA-Z0-9 _\\-]{0,20}",
                suffix in "[a-zA-Z0-9 _\\-]{0,20}",
                chunk_size in 1usize..16,
            ) {
                let city = format!("{prefix}</tool_call>\"{suffix}");
                let json_payload = serde_json::to_string(&json!({
                    "name": "get_weather",
                    "arguments": { "city": city }
                })).unwrap();
                let stream = format!("<tool_call>{json_payload}</tool_call>");
                let mut cfg = ToolParserConfig::new(ChatDialect::Qwen);
                cfg.tools = vec![weather_tool()];
                let mut parser = StreamingToolParser::new(cfg);
                let mut found = Vec::new();
                let chars: Vec<char> = stream.chars().collect();
                for ch_chunk in chars.chunks(chunk_size) {
                    let s: String = ch_chunk.iter().collect();
                    found.extend(parser.push_text(&s).events);
                }
                found.extend(parser.finish());
                let calls: Vec<&ParsedToolCall> = found
                    .iter()
                    .filter_map(|e| match e {
                        ParseEvent::ToolCallComplete(tc) => Some(tc),
                        _ => None,
                    })
                    .collect();
                prop_assert_eq!(calls.len(), 1);
                prop_assert_eq!(calls[0].arguments["city"].as_str(), Some(city.as_str()));
            }

            #[test]
            fn prop_glimmer_chunk_invariance(
                thought in "[a-zA-Z0-9 .,]{1,30}",
                city in "[a-zA-Z]{2,16}",
                chunk_size in 1usize..12,
            ) {
                let raw = format!(
                    " to=self{GLIMMER_MESSAGE}{thought}{GLIMMER_EOM}{GLIMMER_START}assistant to=get_weather{GLIMMER_MESSAGE}<atem:function_calls><atem:invoke name=\"get_weather\"><atem:parameter name=\"city\">{city}</atem:parameter></atem:invoke></atem:function_calls>{GLIMMER_EOT}"
                );
                let marked = GlimmerParser::mark_framing_literals(&raw);
                let mut p = GlimmerParser::new(true, vec![weather_tool()], true);
                let mut events = Vec::new();
                let chars: Vec<char> = marked.chars().collect();
                for sl in chars.chunks(chunk_size) {
                    let s: String = sl.iter().collect();
                    events.extend(p.feed(&s));
                }
                events.extend(p.finish());
                let mut acc_think = String::new();
                let mut calls = Vec::new();
                for ev in events {
                    match ev {
                        ParseEvent::ThinkingDelta(t) => acc_think.push_str(&t),
                        ParseEvent::ToolCallComplete(tc) => calls.push(tc),
                        _ => {}
                    }
                }
                prop_assert_eq!(acc_think, thought);
                prop_assert_eq!(calls.len(), 1);
                prop_assert_eq!(calls[0].arguments["city"].as_str(), Some(city.as_str()));
            }

            #[test]
            fn prop_schema_ref_int_bounds(n in -100i64..200i64) {
                let schema = json!({
                    "$defs": { "bounded": { "type": "integer", "minimum": 0, "maximum": 100 } },
                    "type": "object",
                    "properties": { "v": { "$ref": "#/$defs/bounded" } },
                    "required": ["v"],
                    "additionalProperties": false
                });
                let res = validate_json_schema(&json!({"v": n}), &schema);
                prop_assert_eq!(res.is_ok(), (0..=100).contains(&n));
            }
        }
    }
}
