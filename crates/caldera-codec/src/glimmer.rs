use crate::dialect::{ChatDialect, ChatMessage, ChatRenderRequest, ChatRole, ToolDefinition};
use crate::hf::HfTokEnv;
use crate::parser::{ParseEvent, ParsedToolCall};
use crate::schema::{resolve_json_pointer, validate_json_schema};
use crate::template::{build_jinja_environment, format_tool_value};
use crate::vision::{
    ChatContentPart, ImageAttachment, PendingImageEntry, probe_image_dimensions,
    promote_staged_images_for_tokens, stage_rendered_images,
};
use crate::{ChatCodec, CodecError, EncodedChat};
use llguidance::toktrie::{TokEnv, TokTrie};
use minijinja::value::Serde;
use minijinja::{Environment, context};
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokenizers::decoders::{ByteLevelDecoder, Decoder};
use tokenizers::models::bpe::{BPE, BpeConfig};
use tokenizers::pipeline::{Model, Normalizer, PostProcessor, PreTokenizer};
use tokenizers::pre_tokenizers::{Split, SplitPattern};
use tokenizers::vocab::{AddedToken, AddedVocabulary};
use tokenizers::{
    DecodeOptions, EncodeOptions, RegexPattern, RegexSyntax, SplitDelimiterBehavior, Tokenizer,
};

pub const GLIMMER_BOS: &str = "<|begin_of_text|>";
pub const GLIMMER_END_TEXT: &str = "<|end_of_text|>";
pub const GLIMMER_START: &str = "<|start|>";
pub const GLIMMER_MESSAGE: &str = "<|message|>";
pub const GLIMMER_EOM: &str = "<|eom|>";
pub const GLIMMER_EOT: &str = "<|eot|>";
pub const GLIMMER_IMAGE_PAD: &str = "<|patch|>";
pub const GLIMMER_VIDEO_PAD: &str = "<|video|>";
pub const GLIMMER_IMAGE_START: &str = "<|image_start|>";
pub const GLIMMER_IMAGE_END: &str = "<|image_end|>";
pub const GLIMMER_ROLE_ASSISTANT: &str = "assistant";
pub const GLIMMER_CALLS_OPEN: &str = "<atem:function_calls>";
pub const GLIMMER_CALLS_CLOSE: &str = "</atem:function_calls>";
pub const GLIMMER_INVOKE_OPEN_PREFIX: &str = "<atem:invoke";
pub const GLIMMER_INVOKE_CLOSE: &str = "</atem:invoke>";
pub const GLIMMER_PARAM_OPEN_PREFIX: &str = "<atem:parameter";
pub const GLIMMER_PARAM_CLOSE: &str = "</atem:parameter>";

pub const M_START: char = '\u{F2602}';
pub const M_MESSAGE: char = '\u{F2603}';
pub const M_EOM: char = '\u{F2604}';
pub const M_EOT: char = '\u{F2605}';

pub const BARE_HEADER_MAX: usize = 512;
const CONSTRAIN_TAG: &str = " constrain=";

pub const MUSE_GLIMMER_DEFAULT_PATTERN: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"|\p{N}{1,3}",
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+"
);

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GlimmerFramingIds {
    pub start: Option<u32>,
    pub message: Option<u32>,
    pub eom: Option<u32>,
    pub eot: Option<u32>,
    pub end_of_text: Option<u32>,
}

impl GlimmerFramingIds {
    pub fn marker_for(self, token_id: u32) -> Option<char> {
        if self.start == Some(token_id) {
            Some(M_START)
        } else if self.message == Some(token_id) {
            Some(M_MESSAGE)
        } else if self.eom == Some(token_id) {
            Some(M_EOM)
        } else if self.eot == Some(token_id) {
            Some(M_EOT)
        } else {
            None
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlimmerState {
    Header,
    Reasoning,
    Content,
    Call,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CallSubState {
    Between,
    Invoke,
    Value,
}

#[derive(Debug, Clone)]
struct ActiveCall {
    index: usize,
    id: String,
    name: String,
}

#[derive(Debug, Clone)]
pub struct GlimmerParser {
    state: GlimmerState,
    buf: String,
    stream_tools: bool,
    tools: HashMap<String, ToolDefinition>,
    recipient: String,
    json_answer: bool,
    stop_on_tool_prefix: bool,
    hit_tool_prefix_stop: bool,
    prev_word: bool,
    header_prefix: String,
    tool_id_prefix: String,
    next_tool_index: usize,
    framing_ids: GlimmerFramingIds,
    sub: CallSubState,
    call: Option<ActiveCall>,
    args: Map<String, Value>,
    first: bool,
    key: String,
    schema: Option<Value>,
    text_value: bool,
    raw: String,
    block_called: bool,
    after_calls: bool,
    started: bool,
    had_prior_output: bool,
}

impl GlimmerParser {
    pub fn new(_thinking: bool, tools: Vec<ToolDefinition>, stream_tools: bool) -> Self {
        let mut tool_map = HashMap::with_capacity(tools.len());
        for t in tools {
            if !t.name.is_empty() {
                tool_map.insert(t.name.clone(), t);
            }
        }
        Self {
            state: GlimmerState::Header,
            buf: String::new(),
            stream_tools,
            tools: tool_map,
            recipient: String::new(),
            json_answer: false,
            stop_on_tool_prefix: false,
            hit_tool_prefix_stop: false,
            prev_word: false,
            header_prefix: String::new(),
            tool_id_prefix: "call_".to_string(),
            next_tool_index: 0,
            framing_ids: GlimmerFramingIds::default(),
            sub: CallSubState::Between,
            call: None,
            args: Map::new(),
            first: true,
            key: String::new(),
            schema: None,
            text_value: false,
            raw: String::new(),
            block_called: false,
            after_calls: false,
            started: false,
            had_prior_output: false,
        }
    }

    pub fn with_tool_id_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.tool_id_prefix = prefix.into();
        self
    }

    pub fn with_json_answer(mut self, json_answer: bool) -> Self {
        self.json_answer = json_answer;
        self
    }

    pub fn with_stop_on_tool_prefix(mut self, stop: bool) -> Self {
        self.stop_on_tool_prefix = stop;
        self
    }

    pub fn with_framing_ids(mut self, ids: GlimmerFramingIds) -> Self {
        self.framing_ids = ids;
        self
    }

    pub fn state(&self) -> GlimmerState {
        self.state
    }

    pub fn recipient(&self) -> &str {
        &self.recipient
    }

    pub fn buffered_chars(&self) -> usize {
        self.buf.chars().count()
    }

    pub fn in_thinking(&self) -> bool {
        self.state == GlimmerState::Reasoning
    }

    pub fn in_tool_call(&self) -> bool {
        self.state == GlimmerState::Call
    }

    pub fn hit_tool_prefix_stop(&self) -> bool {
        self.hit_tool_prefix_stop
    }

    pub fn start_in_content(&mut self) {
        self.state = GlimmerState::Content;
        self.recipient = "user".to_string();
    }

    pub fn mark_framing_literals(text: &str) -> String {
        text.replace(GLIMMER_START, &M_START.to_string())
            .replace(GLIMMER_MESSAGE, &M_MESSAGE.to_string())
            .replace(GLIMMER_EOM, &M_EOM.to_string())
            .replace(GLIMMER_EOT, &M_EOT.to_string())
    }

    pub fn feed_token(&mut self, token_id: u32, piece: &str) -> Vec<ParseEvent> {
        if let Some(mark) = self.framing_ids.marker_for(token_id) {
            let mut tmp = [0u8; 4];
            let s = mark.encode_utf8(&mut tmp);
            return self.feed(s);
        }
        self.feed(piece)
    }

    pub fn feed(&mut self, delta: &str) -> Vec<ParseEvent> {
        if self.hit_tool_prefix_stop {
            return Vec::new();
        }
        self.buf.push_str(delta);
        let mut out = Vec::new();
        loop {
            if self.hit_tool_prefix_stop {
                break;
            }
            let more = match self.state {
                GlimmerState::Header => self.step_header(&mut out),
                GlimmerState::Call => self.step_call(&mut out),
                GlimmerState::Reasoning | GlimmerState::Content => self.step_text(&mut out),
            };
            if !more {
                break;
            }
        }
        out
    }

    pub fn finish(&mut self) -> Vec<ParseEvent> {
        let mut out = Vec::new();
        if self.hit_tool_prefix_stop {
            self.buf.clear();
            return out;
        }
        match self.state {
            GlimmerState::Call => {
                if !self.stream_tools {
                    let body = replace_message_marks(&self.buf);
                    if !body.trim().is_empty() {
                        self.emit_calls_or_abort(&mut out, &body);
                    }
                } else if self.call.is_some()
                    || (!self.block_called && !self.after_calls && !self.buf.trim().is_empty())
                {
                    self.abort_active_call(&mut out);
                }
            }
            GlimmerState::Reasoning => {
                if !self.buf.is_empty() {
                    let text = replace_message_marks(&self.buf);
                    out.push(ParseEvent::ThinkingDelta(text));
                }
            }
            GlimmerState::Content => {
                if !self.buf.is_empty() {
                    let mut text = replace_message_marks(&self.buf);
                    if self.stop_on_tool_prefix
                        && let Some(pos) = text.find(GLIMMER_CALLS_OPEN)
                    {
                        text.truncate(pos);
                        self.hit_tool_prefix_stop = true;
                    }
                    if !text.is_empty() {
                        self.had_prior_output = true;
                        out.push(ParseEvent::TextDelta(text));
                    }
                }
            }
            GlimmerState::Header => {
                if !self.buf.trim().is_empty() && !self.buf.contains(M_MESSAGE) {
                    let mut text = self.buf.as_str();
                    if text.starts_with(M_START) {
                        text = &text[M_START.len_utf8()..];
                    }
                    let trimmed = text.trim();
                    let is_orphan_header = trimmed.is_empty()
                        || trimmed.starts_with("to=")
                        || "to=".starts_with(trimmed)
                        || trimmed.starts_with(GLIMMER_ROLE_ASSISTANT)
                        || GLIMMER_ROLE_ASSISTANT.starts_with(trimmed);
                    if !is_orphan_header {
                        self.had_prior_output = true;
                        out.push(ParseEvent::TextDelta(text.to_string()));
                    }
                }
            }
        }
        self.buf.clear();
        out
    }

    fn reset_call(&mut self) {
        self.sub = CallSubState::Between;
        self.call = None;
        self.args = Map::new();
        self.first = true;
        self.key.clear();
        self.schema = None;
        self.text_value = false;
        self.raw.clear();
        self.block_called = false;
        self.after_calls = false;
        self.started = false;
    }

    fn next_call(&mut self, name: String) -> ActiveCall {
        let index = self.next_tool_index;
        self.next_tool_index += 1;
        let id = format!("{}{}", self.tool_id_prefix, index);
        ActiveCall { index, id, name }
    }

    fn push_args_delta(&self, out: &mut Vec<ParseEvent>, piece: &str) {
        if !piece.is_empty()
            && self.stream_tools
            && let Some(ref c) = self.call
        {
            out.push(ParseEvent::ToolCallArgsDelta {
                index: c.index,
                id: c.id.clone(),
                delta: piece.to_string(),
            });
        }
    }

    fn validate_call_schema(&self, name: &str, args: &Value) -> bool {
        if name.is_empty() {
            return false;
        }
        if self.tools.is_empty() {
            return true;
        }
        let Some(def) = self.tools.get(name) else {
            return false;
        };
        validate_json_schema(args, &def.parameters).is_ok()
    }

    fn abort_active_call(&mut self, out: &mut Vec<ParseEvent>) {
        self.call = None;
        self.sub = CallSubState::Between;
        self.raw.clear();
        self.args.clear();
        self.started = false;
        out.push(ParseEvent::ToolCallAborted {
            had_prior_output: self.had_prior_output,
        });
    }

    fn emit_call_end(&mut self, out: &mut Vec<ParseEvent>) {
        let Some(c) = self.call.clone() else {
            return;
        };
        let args = std::mem::take(&mut self.args);
        let args_val = Value::Object(args);
        if !self.validate_call_schema(&c.name, &args_val) {
            self.abort_active_call(out);
            return;
        }
        if !self.started && self.stream_tools {
            self.had_prior_output = true;
            out.push(ParseEvent::ToolCallStart {
                index: c.index,
                id: c.id.clone(),
                name: c.name.clone(),
            });
            self.push_args_delta(out, "{");
        }
        self.push_args_delta(out, "}");
        self.had_prior_output = true;
        out.push(ParseEvent::ToolCallComplete(ParsedToolCall {
            index: c.index,
            id: c.id,
            name: c.name,
            arguments: args_val,
        }));
        self.call = None;
        self.sub = CallSubState::Between;
        self.raw.clear();
        self.started = false;
    }

    fn end_message(&mut self, out: &mut Vec<ParseEvent>) -> bool {
        let Some((i, n)) = self.find_end() else {
            return false;
        };
        if self.call.is_some() {
            self.abort_active_call(out);
        } else if !self.block_called && i > 0 {
            let text = replace_message_marks(&self.buf[..i]);
            if !text.is_empty() {
                if text.contains(GLIMMER_CALLS_OPEN) || text.contains(GLIMMER_INVOKE_OPEN_PREFIX) {
                    self.abort_active_call(out);
                } else {
                    self.had_prior_output = true;
                    out.push(ParseEvent::TextDelta(text));
                }
            }
        }
        let rest = self.buf[i + n..].to_string();
        self.buf = rest;
        self.state = GlimmerState::Header;
        self.reset_call();
        self.header_prefix = format!("{GLIMMER_START}{GLIMMER_ROLE_ASSISTANT}");
        true
    }

    fn step_header(&mut self, _out: &mut Vec<ParseEvent>) -> bool {
        if self.buf.starts_with(M_START) {
            self.header_prefix = GLIMMER_ROLE_ASSISTANT.to_string();
            self.buf.drain(..M_START.len_utf8());
            return true;
        }
        if let Some(at) = self.buf.find(M_MESSAGE) {
            let mut head = self.buf[..at].trim();
            if let Some(after_role) = head.strip_prefix(GLIMMER_ROLE_ASSISTANT) {
                head = after_role.trim();
            }
            let recipient = if let Some(after_to) = head.strip_prefix("to=") {
                after_to
                    .split_once(CONSTRAIN_TAG)
                    .map_or(after_to, |(r, _)| r)
                    .trim()
                    .to_string()
            } else {
                head.to_string()
            };
            let rest = self.buf[at + M_MESSAGE.len_utf8()..].to_string();
            self.buf = rest;
            self.recipient = recipient.clone();
            self.prev_word = false;
            if recipient == "self" || (recipient == "commentary" && self.json_answer) {
                self.state = GlimmerState::Reasoning;
            } else if matches!(recipient.as_str(), "user" | "commentary" | "")
                || self.tools.is_empty()
                || self.stop_on_tool_prefix
            {
                self.state = GlimmerState::Content;
            } else {
                self.state = GlimmerState::Call;
                self.reset_call();
            }
            return true;
        }

        let has_stray = self.buf.contains(M_EOM) || self.buf.contains(M_EOT);
        if has_stray || self.buf.chars().count() > BARE_HEADER_MAX {
            self.state = GlimmerState::Content;
            self.recipient = "user".to_string();
            return true;
        }
        false
    }

    fn find_end(&self) -> Option<(usize, usize)> {
        let mut best: Option<(usize, isize)> = None;
        for ch in [M_EOM, M_EOT, M_START] {
            if let Some(idx) = self.buf.find(ch) {
                let len = if ch == M_START {
                    0isize
                } else {
                    ch.len_utf8() as isize
                };
                if best.is_none_or(|(bi, _)| idx < bi) {
                    best = Some((idx, len));
                }
            }
        }

        let after_opt: Option<usize> = if self.state == GlimmerState::Call {
            if self.after_calls {
                Some(0)
            } else {
                self.buf.find(GLIMMER_CALLS_CLOSE)
            }
        } else if self.prev_word
            && let Some(first_ch) = self.buf.chars().next()
            && !first_ch.is_whitespace()
        {
            Some(first_ch.len_utf8())
        } else {
            Some(0)
        };

        if let Some(after) = after_opt
            && let Some(h) = find_bare_header(&self.buf, after)
            && best.is_none_or(|(bi, _)| h < bi)
        {
            best = Some((h, -1));
        }

        best.map(|(i, n)| (i, if n <= 0 { 0 } else { n as usize }))
    }

    fn step_text(&mut self, out: &mut Vec<ParseEvent>) -> bool {
        if self.stop_on_tool_prefix
            && self.state == GlimmerState::Content
            && let Some(stop_idx) = self.buf.find(GLIMMER_CALLS_OPEN)
        {
            let end_idx = self.find_end().map(|(i, _)| i).unwrap_or(usize::MAX);
            if stop_idx <= end_idx {
                if stop_idx > 0 {
                    let chunk = replace_message_marks(&self.buf[..stop_idx]);
                    if !chunk.is_empty() {
                        self.had_prior_output = true;
                        out.push(ParseEvent::TextDelta(chunk));
                    }
                }
                self.buf.clear();
                self.hit_tool_prefix_stop = true;
                return false;
            }
        }

        if let Some((i, n)) = self.find_end() {
            if i > 0 {
                let text = replace_message_marks(&self.buf[..i]);
                if !text.is_empty() {
                    if self.state == GlimmerState::Reasoning {
                        out.push(ParseEvent::ThinkingDelta(text));
                    } else {
                        self.had_prior_output = true;
                        out.push(ParseEvent::TextDelta(text));
                    }
                }
            }
            let rest = self.buf[i + n..].to_string();
            self.buf = rest;
            self.state = GlimmerState::Header;
            self.prev_word = false;
            self.header_prefix = format!("{GLIMMER_START}{GLIMMER_ROLE_ASSISTANT}");
            return true;
        }

        let mut keep_bytes = bare_tail_bytes(&self.buf, self.prev_word);
        if self.stop_on_tool_prefix && self.state == GlimmerState::Content {
            let stop_hold = hold_back_bytes(&self.buf, &[GLIMMER_CALLS_OPEN]);
            keep_bytes = keep_bytes.max(stop_hold);
        }
        if self.buf.len() > keep_bytes {
            let split = self.buf.len() - keep_bytes;
            let chunk_raw = &self.buf[..split];
            let chunk = replace_message_marks(chunk_raw);
            if let Some(last_ch) = chunk.chars().next_back() {
                self.prev_word = is_word_char(last_ch);
            }
            if !chunk.is_empty() {
                if self.state == GlimmerState::Reasoning {
                    out.push(ParseEvent::ThinkingDelta(chunk));
                } else {
                    self.had_prior_output = true;
                    out.push(ParseEvent::TextDelta(chunk));
                }
            }
            let tail = self.buf[split..].to_string();
            self.buf = tail;
        }
        false
    }

    fn emit_calls_or_abort(&mut self, out: &mut Vec<ParseEvent>, body: &str) {
        let Some(calls) = parse_calls(body, &self.tools) else {
            if body.contains(GLIMMER_CALLS_OPEN) || body.contains(GLIMMER_INVOKE_OPEN_PREFIX) {
                self.abort_active_call(out);
            } else if !body.is_empty() {
                self.had_prior_output = true;
                out.push(ParseEvent::TextDelta(body.to_string()));
            }
            return;
        };
        for (name, args_map) in calls {
            let args_val = Value::Object(args_map);
            if !self.validate_call_schema(&name, &args_val) {
                self.abort_active_call(out);
                continue;
            }
            let active = self.next_call(name);
            self.had_prior_output = true;
            if self.stream_tools {
                out.push(ParseEvent::ToolCallStart {
                    index: active.index,
                    id: active.id.clone(),
                    name: active.name.clone(),
                });
                out.push(ParseEvent::ToolCallArgsDelta {
                    index: active.index,
                    id: active.id.clone(),
                    delta: compact_json(&args_val),
                });
            }
            out.push(ParseEvent::ToolCallComplete(ParsedToolCall {
                index: active.index,
                id: active.id,
                name: active.name,
                arguments: args_val,
            }));
        }
    }

    fn step_call(&mut self, out: &mut Vec<ParseEvent>) -> bool {
        if !self.stream_tools {
            let Some((i, n)) = self.find_end() else {
                return false;
            };
            let body = replace_message_marks(&self.buf[..i]);
            self.emit_calls_or_abort(out, &body);
            let rest = self.buf[i + n..].to_string();
            self.buf = rest;
            self.state = GlimmerState::Header;
            self.reset_call();
            self.header_prefix = format!("{GLIMMER_START}{GLIMMER_ROLE_ASSISTANT}");
            return true;
        }

        if self.sub == CallSubState::Value {
            if let Some(end) = self.buf.find(GLIMMER_PARAM_CLOSE) {
                let chunk = self.buf[..end].to_string();
                self.raw.push_str(&chunk);
                let val = decode_param(&self.raw, self.schema.as_ref());
                if self.text_value {
                    let mut piece = json_escape_inner(&chunk);
                    piece.push('"');
                    self.push_args_delta(out, &piece);
                } else {
                    let piece = compact_json(&val);
                    self.push_args_delta(out, &piece);
                }
                self.args.insert(self.key.clone(), val);
                let rest = self.buf[end + GLIMMER_PARAM_CLOSE.len()..].to_string();
                self.buf = rest;
                self.sub = CallSubState::Invoke;
                self.raw.clear();
                return true;
            }
            let keep = hold_back_bytes(&self.buf, &[GLIMMER_PARAM_CLOSE]);
            let split = self.buf.len().saturating_sub(keep);
            if split > 0 {
                let text = self.buf[..split].to_string();
                self.buf = self.buf[split..].to_string();
                self.raw.push_str(&text);
                if self.text_value {
                    let piece = json_escape_inner(&text);
                    self.push_args_delta(out, &piece);
                }
            }
            return false;
        }

        if self.after_calls {
            return self.end_message(out);
        }

        let s_owned = self.buf.trim_start().to_string();
        let s = s_owned.as_str();

        if self.sub == CallSubState::Between {
            if let Some(rest_after_close) = s.strip_prefix(GLIMMER_CALLS_CLOSE)
                && self.block_called
            {
                self.buf = rest_after_close.to_string();
                self.after_calls = true;
                return true;
            }
            let mut rest = s;
            let mut matched = match_invoke_head(rest);
            if matched.is_none()
                && let Some(after_calls) = rest.strip_prefix(GLIMMER_CALLS_OPEN)
            {
                rest = after_calls.trim_start();
                matched = match_invoke_head(rest);
            }
            if let Some((raw_name, end_off)) = matched {
                let name = unescape_attr(raw_name);
                if name.is_empty() || (!self.tools.is_empty() && !self.tools.contains_key(&name)) {
                    self.abort_active_call(out);
                    self.buf = rest[end_off..].to_string();
                    self.after_calls = true;
                    return false;
                }
                let rest_str = rest[end_off..].to_string();
                self.call = Some(self.next_call(name));
                self.args = Map::new();
                self.first = true;
                self.sub = CallSubState::Invoke;
                self.block_called = true;
                self.buf = rest_str;
                return true;
            }
            return self.end_message(out);
        }

        if let Some(after_inv) = s.strip_prefix(GLIMMER_INVOKE_CLOSE) {
            self.buf = after_inv.to_string();
            self.emit_call_end(out);
            return true;
        }
        if let Some(after_calls) = s.strip_prefix(GLIMMER_CALLS_CLOSE) {
            self.abort_active_call(out);
            self.buf = after_calls.to_string();
            self.after_calls = true;
            return true;
        }
        if let Some((raw_key, end_off)) = match_param_head(s)
            && let Some(c) = self.call.clone()
        {
            let key = unescape_attr(raw_key);
            let prop_schema = self
                .tools
                .get(&c.name)
                .and_then(|t| tool_property_schema(&t.parameters, &key));
            let (is_text, is_null) = text_kinds(prop_schema.as_ref());
            self.key = key.clone();
            self.schema = prop_schema;
            self.text_value = is_text && !is_null;
            self.raw.clear();
            if !self.started {
                self.had_prior_output = true;
                if self.stream_tools {
                    out.push(ParseEvent::ToolCallStart {
                        index: c.index,
                        id: c.id.clone(),
                        name: c.name.clone(),
                    });
                }
                self.push_args_delta(out, "{");
                self.started = true;
            }
            let mut prefix = String::new();
            if !self.first {
                prefix.push(',');
            }
            prefix.push_str(&compact_json(&Value::String(key)));
            prefix.push(':');
            if self.text_value {
                prefix.push('"');
            }
            self.push_args_delta(out, &prefix);
            self.first = false;
            self.buf = s[end_off..].to_string();
            self.sub = CallSubState::Value;
            return true;
        }

        if s.is_empty()
            || GLIMMER_INVOKE_CLOSE.starts_with(s)
            || GLIMMER_CALLS_CLOSE.starts_with(s)
            || partial_tag(s, GLIMMER_PARAM_OPEN_PREFIX)
        {
            return self.end_message(out);
        }

        if self.call.is_some() && !self.first {
            let mut m_eom_buf = [0u8; 4];
            let mut m_eot_buf = [0u8; 4];
            let mut m_start_buf = [0u8; 4];
            let s_eom = M_EOM.encode_utf8(&mut m_eom_buf);
            let s_eot = M_EOT.encode_utf8(&mut m_eot_buf);
            let s_start = M_START.encode_utf8(&mut m_start_buf);
            let tags: [&str; 6] = [
                GLIMMER_PARAM_OPEN_PREFIX,
                GLIMMER_INVOKE_CLOSE,
                GLIMMER_CALLS_CLOSE,
                s_eom,
                s_eot,
                s_start,
            ];
            let mut earliest: Option<(usize, usize)> = None;
            for (ti, &tag) in tags.iter().enumerate() {
                if let Some(pos) = self.buf.find(tag)
                    && earliest.is_none_or(|(epos, _)| pos < epos)
                {
                    earliest = Some((pos, ti));
                }
            }
            if let Some((pos, ti)) = earliest {
                if ti >= 3 {
                    if self.end_message(out) {
                        return true;
                    }
                } else if pos > 0 {
                    self.buf = self.buf[pos..].to_string();
                    return true;
                }
            }
            let keep = hold_back_bytes(&self.buf, &tags);
            let old_len = self.buf.len();
            if keep == 0 {
                self.buf.clear();
            } else if keep < old_len {
                self.buf = self.buf[old_len - keep..].to_string();
            }
            return self.buf.len() != old_len;
        }

        self.abort_active_call(out);
        if match_invoke_head(s).is_some() || partial_tag(s, GLIMMER_INVOKE_OPEN_PREFIX) {
            self.buf = s.to_string();
            self.sub = CallSubState::Between;
        } else {
            self.buf.clear();
            self.sub = CallSubState::Between;
        }
        true
    }
}

fn replace_message_marks(s: &str) -> String {
    if s.contains(M_MESSAGE) {
        s.replace(M_MESSAGE, GLIMMER_MESSAGE)
    } else {
        s.to_string()
    }
}

fn is_word_char(ch: char) -> bool {
    ch.is_ascii_alphanumeric() || ch == '_'
}

fn is_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'-'
}

fn parse_recipient_prefix(bytes: &[u8]) -> Option<usize> {
    let first = *bytes.first()?;
    if !(first.is_ascii_alphabetic() || first == b'_') {
        return None;
    }
    let mut i = 1usize;
    while i < bytes.len() && is_ident_char(bytes[i]) {
        i += 1;
    }
    while i < bytes.len() && bytes[i] == b'.' {
        if i + 1 >= bytes.len() || !is_ident_char(bytes[i + 1]) {
            break;
        }
        i += 1;
        while i < bytes.len() && is_ident_char(bytes[i]) {
            i += 1;
        }
    }
    Some(i)
}

fn find_bare_header(buf: &str, after: usize) -> Option<usize> {
    if after >= buf.len() {
        return None;
    }
    let indices: Vec<(usize, char)> = buf.char_indices().collect();
    for (ci, &(byte_idx, ch)) in indices.iter().enumerate() {
        if byte_idx < after {
            continue;
        }
        let (has_lead_ws, to_ci) = if ch.is_whitespace() {
            if ci + 1 >= indices.len() {
                continue;
            }
            (true, ci + 1)
        } else {
            (false, ci)
        };
        if to_ci > 0 && is_word_char(indices[to_ci - 1].1) {
            continue;
        }
        let to_byte = indices[to_ci].0;
        let rest = &buf[to_byte..];
        let Some(after_to) = rest.strip_prefix("to=") else {
            continue;
        };
        let Some(recip_len) = parse_recipient_prefix(after_to.as_bytes()) else {
            continue;
        };
        let mut cursor = &after_to[recip_len..];
        if let Some(after_constrain) = cursor.strip_prefix(CONSTRAIN_TAG) {
            let ident_len = after_constrain
                .as_bytes()
                .iter()
                .take_while(|&&b| is_ident_char(b))
                .count();
            if ident_len == 0 {
                continue;
            }
            cursor = &after_constrain[ident_len..];
        }
        if !cursor.starts_with(M_MESSAGE) {
            continue;
        }
        let ascii_core_bytes = (cursor.as_ptr() as usize) - (rest.as_ptr() as usize);
        let core_len = ascii_core_bytes + GLIMMER_MESSAGE.len();
        if core_len <= BARE_HEADER_MAX {
            return Some(if has_lead_ws { byte_idx } else { to_byte });
        }
    }
    None
}

fn bare_tail_bytes(buf: &str, prev_word: bool) -> usize {
    if buf.is_empty() {
        return 0;
    }
    let indices: Vec<(usize, char)> = buf.char_indices().collect();
    let start_ci = indices.len().saturating_sub(BARE_HEADER_MAX);
    for ci in start_ci..indices.len() {
        let (byte_idx, ch) = indices[ci];
        let prev_is_word = if ci == 0 {
            prev_word
        } else {
            is_word_char(indices[ci - 1].1)
        };
        let starts_candidate = if ch.is_whitespace() {
            ci + 1 == indices.len() || indices[ci + 1].1 == 't'
        } else {
            ch == 't' && !prev_is_word
        };
        if !starts_candidate {
            continue;
        }
        let rest = &buf[byte_idx..];
        if rest.chars().all(char::is_whitespace) {
            return rest.len();
        }
        let trimmed = rest.trim_start();
        if "to=".starts_with(trimmed) {
            return rest.len();
        }
        let Some(after_to) = trimmed.strip_prefix("to=") else {
            continue;
        };
        let Some(recip_len) = parse_recipient_prefix(after_to.as_bytes()) else {
            continue;
        };
        if !trimmed.is_ascii() {
            continue;
        }
        let core = trimmed.len();
        let tail = &after_to[recip_len..];
        let need = if tail == "." {
            1 + GLIMMER_MESSAGE.len()
        } else if tail.is_empty() {
            GLIMMER_MESSAGE.len()
        } else if CONSTRAIN_TAG.starts_with(tail) {
            CONSTRAIN_TAG.len() - tail.len() + 1 + GLIMMER_MESSAGE.len()
        } else if let Some(after_c) = tail.strip_prefix(CONSTRAIN_TAG) {
            if after_c.is_empty() || !after_c.bytes().all(is_ident_char) {
                continue;
            }
            GLIMMER_MESSAGE.len()
        } else {
            continue;
        };
        if core + need <= BARE_HEADER_MAX {
            return rest.len();
        }
    }
    0
}

fn hold_back_bytes(text: &str, tags: &[&str]) -> usize {
    let mut longest = 0usize;
    for &tag in tags {
        let max_len = text.len().min(tag.len().saturating_sub(1));
        for len in (1..=max_len).rev() {
            if len <= longest {
                break;
            }
            let start = text.len() - len;
            if text.is_char_boundary(start) && text[start..] == tag[..len] {
                longest = len;
                break;
            }
        }
    }
    longest
}

fn partial_tag(s: &str, tag: &str) -> bool {
    tag.starts_with(s) || (s.starts_with(tag) && !s.contains('>'))
}

fn unescape_attr(s: &str) -> String {
    s.replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

fn is_tag_boundary(b: Option<u8>) -> bool {
    matches!(b, Some(b' ' | b'\t' | b'\r' | b'\n' | b'>'))
}

fn extract_name_attr(attrs: &str) -> Option<&str> {
    let bytes = attrs.as_bytes();
    let mut pos = 0usize;
    while let Some(rel) = attrs[pos..].find("name=\"") {
        let idx = pos + rel;
        let boundary_ok = idx == 0 || !is_word_char(bytes[idx - 1] as char);
        let val_start = idx + "name=\"".len();
        if boundary_ok && let Some(end_q) = attrs[val_start..].find('"') {
            let val = &attrs[val_start..val_start + end_q];
            if !val.is_empty() {
                return Some(val);
            }
        }
        pos = val_start;
    }
    None
}

fn match_invoke_head(s: &str) -> Option<(&str, usize)> {
    let after = s.strip_prefix(GLIMMER_INVOKE_OPEN_PREFIX)?;
    if !is_tag_boundary(after.as_bytes().first().copied()) {
        return None;
    }
    let gt = after.find('>')?;
    let attrs = &after[..gt];
    let name = extract_name_attr(attrs)?;
    Some((name, GLIMMER_INVOKE_OPEN_PREFIX.len() + gt + 1))
}

fn match_param_head(s: &str) -> Option<(&str, usize)> {
    let after = s.strip_prefix(GLIMMER_PARAM_OPEN_PREFIX)?;
    if !is_tag_boundary(after.as_bytes().first().copied()) {
        return None;
    }
    let gt = after.find('>')?;
    let attrs = &after[..gt];
    let name = extract_name_attr(attrs)?;
    Some((name, GLIMMER_PARAM_OPEN_PREFIX.len() + gt + 1))
}

fn find_next_invoke_head(body: &str, from: usize) -> Option<(usize, &str, usize)> {
    let mut pos = from;
    while let Some(rel) = body[pos..].find(GLIMMER_INVOKE_OPEN_PREFIX) {
        let idx = pos + rel;
        if let Some((name, len)) = match_invoke_head(&body[idx..]) {
            return Some((idx, name, idx + len));
        }
        pos = idx + GLIMMER_INVOKE_OPEN_PREFIX.len();
    }
    None
}

fn find_next_param(body: &str, from: usize) -> Option<(&str, &str, usize)> {
    let mut pos = from;
    while let Some(rel) = body[pos..].find(GLIMMER_PARAM_OPEN_PREFIX) {
        let idx = pos + rel;
        if let Some((key, head_len)) = match_param_head(&body[idx..]) {
            let val_start = idx + head_len;
            let end_rel = body[val_start..].find(GLIMMER_PARAM_CLOSE)?;
            let val = &body[val_start..val_start + end_rel];
            let next_pos = val_start + end_rel + GLIMMER_PARAM_CLOSE.len();
            return Some((key, val, next_pos));
        }
        pos = idx + GLIMMER_PARAM_OPEN_PREFIX.len();
    }
    None
}

fn parse_calls(
    body: &str,
    tools: &HashMap<String, ToolDefinition>,
) -> Option<Vec<(String, Map<String, Value>)>> {
    let mut calls = Vec::new();
    let mut cursor = 0usize;
    while let Some((_, raw_name, body_start)) = find_next_invoke_head(body, cursor) {
        let Some(end_rel) = body[body_start..].find(GLIMMER_INVOKE_CLOSE) else {
            break;
        };
        let inv_end = body_start + end_rel;
        let name = unescape_attr(raw_name);
        let tool_def = tools.get(&name);
        let inv_slice = &body[body_start..inv_end];
        let mut args = Map::new();
        let mut p_cur = 0usize;
        while let Some((raw_key, raw_val, next_p)) = find_next_param(inv_slice, p_cur) {
            let key = unescape_attr(raw_key);
            let prop_schema = tool_def.and_then(|t| tool_property_schema(&t.parameters, &key));
            let decoded = decode_param(raw_val, prop_schema.as_ref());
            args.insert(key, decoded);
            p_cur = next_p;
        }
        calls.push((name, args));
        cursor = inv_end + GLIMMER_INVOKE_CLOSE.len();
    }
    if calls.is_empty() { None } else { Some(calls) }
}

fn deref_schema<'a>(root: &'a Value, node: &'a Value) -> &'a Value {
    if let Some(r) = node.get("$ref").and_then(Value::as_str)
        && let Some(resolved) = resolve_json_pointer(root, r)
    {
        return resolved;
    }
    node
}

fn tool_property_schema(params: &Value, key: &str) -> Option<Value> {
    let obj = params.as_object()?;
    if let Some(props) = obj.get("properties").and_then(Value::as_object)
        && !props.is_empty()
    {
        return props.get(key).map(|v| deref_schema(params, v).clone());
    }
    for union_key in ["oneOf", "anyOf"] {
        if let Some(arr) = obj.get(union_key).and_then(Value::as_array) {
            for alt in arr {
                let alt_d = deref_schema(params, alt);
                if let Some(found) = tool_property_schema(alt_d, key) {
                    return Some(found);
                }
            }
        }
    }
    None
}

fn text_kinds(schema: Option<&Value>) -> (bool, bool) {
    let Some(obj) = schema.and_then(Value::as_object) else {
        return (false, false);
    };
    if let Some(en) = obj.get("enum").and_then(Value::as_array)
        && !en.is_empty()
    {
        return (en.iter().all(Value::is_string), false);
    }
    if let Some(t) = obj.get("type") {
        if let Some(ts) = t.as_str() {
            return (ts == "string", ts == "null");
        }
        if let Some(arr) = t.as_array() {
            let has_str = arr.iter().any(|v| v.as_str() == Some("string"));
            let has_null = arr.iter().any(|v| v.as_str() == Some("null"));
            return (has_str, has_null);
        }
        return (false, false);
    }
    if obj.contains_key("enum")
        || obj.contains_key("const")
        || obj.contains_key("properties")
        || obj.contains_key("items")
    {
        return (false, false);
    }
    for union_key in ["anyOf", "oneOf", "allOf"] {
        if let Some(arr) = obj.get(union_key).and_then(Value::as_array)
            && !arr.is_empty()
        {
            if union_key == "allOf" && arr.len() != 1 {
                return (false, false);
            }
            let mut any_text = false;
            let mut any_null = false;
            for branch in arr {
                let (bt, bn) = text_kinds(Some(branch));
                if !bt && !bn {
                    return (false, false);
                }
                any_text |= bt;
                any_null |= bn;
            }
            return (any_text, any_null);
        }
    }
    (false, false)
}

fn decode_param(raw: &str, schema: Option<&Value>) -> Value {
    let (is_text, is_null) = text_kinds(schema);
    if is_text {
        if is_null && raw.trim() == "null" {
            return Value::Null;
        }
        return Value::String(raw.to_string());
    }
    serde_json::from_str::<Value>(raw).unwrap_or_else(|_| Value::String(raw.to_string()))
}

fn compact_json(v: &Value) -> String {
    serde_json::to_string(v).unwrap_or_else(|_| "null".to_string())
}

fn json_escape_inner(s: &str) -> String {
    if s.is_empty() {
        return String::new();
    }
    let quoted = serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_string());
    if quoted.len() >= 2 {
        quoted[1..quoted.len() - 1].to_string()
    } else {
        String::new()
    }
}

pub fn normalize_muse_glimmer_effort(
    reasoning_effort: Option<&str>,
    enable_thinking: Option<bool>,
) -> String {
    if let Some(raw) = reasoning_effort {
        let trimmed = raw.trim();
        let lower = trimmed.to_ascii_lowercase();
        if let Ok(num) = lower.parse::<i64>() {
            let levels = [("low", 8i64), ("medium", 32), ("high", 256), ("xhigh", 512)];
            return levels
                .into_iter()
                .min_by_key(|&(_, s)| (s - num).abs())
                .map(|(k, _)| k.to_string())
                .unwrap_or_else(|| "xhigh".to_string());
        }
        return match lower.as_str() {
            "max" | "maximum" | "xhigh" => "xhigh".to_string(),
            "none" | "off" | "minimal" | "low" => "low".to_string(),
            "medium" => "medium".to_string(),
            "high" => "high".to_string(),
            other => other.to_string(),
        };
    }
    if enable_thinking == Some(false) {
        "low".to_string()
    } else {
        "xhigh".to_string()
    }
}

pub fn preprocess_glimmer_jinja(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    let mut rest = source;
    while let Some(open) = rest.find("{%") {
        out.push_str(&rest[..open]);
        let after_open = &rest[open + 2..];
        if let Some(close) = after_open.find("%}") {
            let tag_body = &after_open[..close];
            let lead_trim = tag_body.starts_with('-');
            let trail_trim = tag_body.ends_with('-');
            let inner = tag_body
                .trim_start_matches('-')
                .trim_end_matches('-')
                .trim();
            if inner == "generation" {
                out.push_str("{%");
                if lead_trim {
                    out.push('-');
                }
                out.push_str(" if true ");
                if trail_trim {
                    out.push('-');
                }
                out.push_str("%}");
            } else if inner == "endgeneration" {
                out.push_str("{%");
                if lead_trim {
                    out.push('-');
                }
                out.push_str(" endif ");
                if trail_trim {
                    out.push('-');
                }
                out.push_str("%}");
            } else {
                out.push_str(&rest[open..open + 2 + close + 2]);
            }
            rest = &after_open[close + 2..];
        } else {
            out.push_str(&rest[open..]);
            rest = "";
            break;
        }
    }
    out.push_str(rest);
    out
}

fn cpython_tuple2_hash(a: i64, b: i64) -> u64 {
    const P1: u64 = 11_400_714_785_074_694_791;
    const P2: u64 = 14_029_467_366_897_019_727;
    const P5: u64 = 2_870_177_450_012_600_261;
    let mut acc = P5;
    for lane in [a as u64, b as u64] {
        acc = acc.wrapping_add(lane.wrapping_mul(P2));
        acc = acc.rotate_left(31);
        acc = acc.wrapping_mul(P1);
    }
    acc = acc.wrapping_add(2 ^ (P5 ^ 3_527_539));
    if acc == u64::MAX { 1_546_275_796 } else { acc }
}

pub fn plan_muse_glimmer_image_cells(
    width: u32,
    height: u32,
    max_cells: usize,
    cell_px: usize,
) -> (usize, usize) {
    let cell = cell_px.max(1) as f64;
    let mut ih = (height.max(1) as f64) / cell;
    let mut iw = (width.max(1) as f64) / cell;
    let ratio = if ih > 0.0 { iw / ih } else { 1.0 };
    let cap = max_cells.max(1) as f64;
    if ih * iw > cap {
        ih = (cap / ratio).sqrt();
        iw = ih * ratio;
    }
    let fh = ih.floor() as i64;
    let ch = ih.ceil() as i64;
    let fw = iw.floor() as i64;
    let cw = iw.ceil() as i64;
    let raw_items = [(fh, fw), (fh, cw), (ch, fw), (ch, cw)];
    let mut slots = [(0i64, 0i64); 8];
    let mut used = [false; 8];
    for &(h, w) in &raw_items {
        let hash = cpython_tuple2_hash(h, w);
        let mut perturb = hash;
        let mut idx = (hash & 7) as usize;
        loop {
            if !used[idx] {
                used[idx] = true;
                slots[idx] = (h, w);
                break;
            }
            if slots[idx] == (h, w) {
                break;
            }
            perturb >>= 5;
            idx = ((idx as u64)
                .wrapping_mul(5)
                .wrapping_add(1)
                .wrapping_add(perturb)
                & 7) as usize;
        }
    }
    let orig_ar = (width.max(1) as f64) / (height.max(1) as f64);
    let mut best: Option<(usize, usize, f64)> = None;
    for i in 0..8 {
        if !used[i] {
            continue;
        }
        let (rh, cw_i) = slots[i];
        if rh >= 1 && cw_i >= 1 && (rh as usize) * (cw_i as usize) <= max_cells.max(1) {
            let ar = (cw_i as f64) / (rh as f64);
            let diff = (ar - orig_ar).abs();
            if best.is_none_or(|(_, _, bdiff)| diff < bdiff) {
                best = Some((cw_i as usize, rh as usize, diff));
            }
        }
    }
    if let Some((cols, rows, _)) = best {
        (cols, rows)
    } else {
        (1, 1)
    }
}

pub struct MuseGlimmerCodec {
    tokenizer: Tokenizer,
    token_bytes: Vec<Vec<u8>>,
    is_special: Vec<bool>,
    id_to_token: Vec<String>,
    env: Arc<Environment<'static>>,
    eos_token_ids: Vec<u32>,
    bos_token_id: Option<u32>,
    bos_token_str: String,
    framing_ids: GlimmerFramingIds,
    vocab_size: usize,
    max_image_tokens: usize,
    cell_px: usize,
}

impl MuseGlimmerCodec {
    pub fn from_basalt_file(path: impl AsRef<Path>) -> Result<Self, CodecError> {
        Self::from_basalt_file_with_template(path, None)
    }

    pub fn from_basalt_file_with_template(
        path: impl AsRef<Path>,
        chat_template_override: Option<&str>,
    ) -> Result<Self, CodecError> {
        let path = path.as_ref();
        let secs = read_glimmer_basalt_sections(path)?;
        let meta: Value = serde_json::from_slice(&secs.meta)
            .map_err(|e| CodecError::Tokenizer(format!("invalid basalt meta json: {e}")))?;
        let kv = meta
            .get("gguf_kv")
            .and_then(Value::as_object)
            .ok_or_else(|| CodecError::Tokenizer("basalt meta missing gguf_kv".to_string()))?;

        let tok_meta: Option<Value> = secs
            .tokenizer_json
            .as_deref()
            .and_then(|b| serde_json::from_slice(b).ok());

        let pattern = tok_meta
            .as_ref()
            .and_then(|v| v.get("pre_patterns"))
            .and_then(Value::as_array)
            .and_then(|arr| arr.first())
            .and_then(Value::as_str)
            .or_else(|| {
                kv.get("museglimmer.tokenizer.pattern")
                    .and_then(Value::as_str)
            });

        let bos_token_id = kv
            .get("tokenizer.ggml.bos_token_id")
            .and_then(Value::as_u64)
            .or_else(|| {
                tok_meta
                    .as_ref()
                    .and_then(|v| v.get("bos"))
                    .and_then(Value::as_u64)
            })
            .map(|v| v as u32);

        let mut eos_ids = Vec::new();
        if let Some(eos) = kv
            .get("tokenizer.ggml.eos_token_id")
            .and_then(Value::as_u64)
            .or_else(|| {
                tok_meta
                    .as_ref()
                    .and_then(|v| v.get("eos"))
                    .and_then(Value::as_u64)
            })
        {
            eos_ids.push(eos as u32);
        }

        let pack_jinja = secs
            .chat_template_jinja
            .as_deref()
            .and_then(|b| std::str::from_utf8(b).ok());
        let tpl = chat_template_override
            .or(pack_jinja)
            .or_else(|| kv.get("tokenizer.chat_template").and_then(Value::as_str));

        let patch_size = kv
            .get("museglimmer.vision.patch_size")
            .and_then(Value::as_u64)
            .unwrap_or(14) as usize;
        let merge_size = kv
            .get("museglimmer.vision.merge_size")
            .and_then(Value::as_u64)
            .unwrap_or(2) as usize;
        let max_image_tokens = kv
            .get("museglimmer.vision.max_image_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(4096) as usize;

        let mut codec = Self::from_basalt_parts(
            &secs.vocab_json,
            &secs.merges_txt,
            &secs.token_type_json,
            pattern,
            &eos_ids,
            bos_token_id,
            tpl,
        )?;
        codec.max_image_tokens = max_image_tokens;
        codec.cell_px = patch_size.saturating_mul(merge_size).max(1);
        Ok(codec)
    }

    pub fn from_basalt_parts(
        vocab_json: &[u8],
        merges_txt: &[u8],
        token_type_json: &[u8],
        pattern: Option<&str>,
        eos_token_ids: &[u32],
        bos_token_id: Option<u32>,
        chat_template: Option<&str>,
    ) -> Result<Self, CodecError> {
        let vocab: HashMap<String, u32> = serde_json::from_slice(vocab_json)
            .map_err(|e| CodecError::Tokenizer(format!("invalid vocab.json: {e}")))?;
        let token_types: Vec<u32> = serde_json::from_slice(token_type_json)
            .map_err(|e| CodecError::Tokenizer(format!("invalid token_type.json: {e}")))?;
        let merges_str = std::str::from_utf8(merges_txt)
            .map_err(|e| CodecError::Tokenizer(format!("invalid merges.txt utf8: {e}")))?;

        let mut merges = Vec::with_capacity(merges_txt.len() / 12);
        for line in merges_str.lines() {
            let trimmed = line.trim_end_matches('\r');
            if trimmed.is_empty() || trimmed.starts_with("#version:") {
                continue;
            }
            let (left, right) = trimmed.split_once(' ').ok_or_else(|| {
                CodecError::Tokenizer(format!("invalid merge line in merges.txt: {trimmed}"))
            })?;
            merges.push((left.to_string(), right.to_string()));
        }

        let max_id = vocab
            .values()
            .copied()
            .max()
            .map_or(0, |m| m as usize + 1)
            .max(token_types.len());

        let mut id_to_token = vec![String::new(); max_id];
        for (tok, &id) in &vocab {
            let idx = id as usize;
            if idx < id_to_token.len() {
                id_to_token[idx] = tok.clone();
            }
        }

        let mut is_special = vec![false; max_id];
        let mut control_entries: Vec<(u32, String)> = Vec::new();
        for (idx, &tt) in token_types.iter().enumerate() {
            if (tt == 3 || tt == 4) && idx < id_to_token.len() && !id_to_token[idx].is_empty() {
                is_special[idx] = true;
                control_entries.push((idx as u32, id_to_token[idx].clone()));
            }
        }
        control_entries.sort_by_key(|(id, _)| *id);

        let added_tokens: Vec<AddedToken> = control_entries
            .iter()
            .map(|(_, tok)| AddedToken::from(tok.clone(), true))
            .collect();

        let mut added_vocab = AddedVocabulary::new();
        added_vocab
            .add_tokens(
                added_tokens,
                vocab.len(),
                |t| vocab.get(t).copied(),
                None::<&Normalizer>,
            )
            .map_err(|e| CodecError::Tokenizer(e.to_string()))?;

        let bos_str = bos_token_id
            .and_then(|id| id_to_token.get(id as usize))
            .filter(|s| !s.is_empty())
            .cloned()
            .unwrap_or_else(|| GLIMMER_BOS.to_string());

        let mut role_to_token = BTreeMap::new();
        role_to_token.insert("bos_token".to_string(), bos_str.clone());
        role_to_token.insert("eos_token".to_string(), GLIMMER_EOT.to_string());

        let char_table = build_byte_level_char_table();
        let mut token_bytes = vec![Vec::new(); max_id];
        for idx in 0..max_id {
            let tok = &id_to_token[idx];
            if tok.is_empty() {
                continue;
            }
            if is_special[idx] {
                let mut bytes = Vec::with_capacity(1 + tok.len());
                bytes.push(TokTrie::SPECIAL_TOKEN_MARKER);
                bytes.extend_from_slice(tok.as_bytes());
                token_bytes[idx] = bytes;
            } else {
                let mut bytes = Vec::with_capacity(tok.len());
                for ch in tok.chars() {
                    let cp = ch as usize;
                    if cp < char_table.len() && char_table[cp] != u16::MAX {
                        bytes.push(char_table[cp] as u8);
                    } else {
                        bytes.clear();
                        bytes.extend_from_slice(tok.as_bytes());
                        break;
                    }
                }
                token_bytes[idx] = bytes;
            }
        }

        let framing_ids = GlimmerFramingIds {
            start: vocab.get(GLIMMER_START).copied(),
            message: vocab.get(GLIMMER_MESSAGE).copied(),
            eom: vocab.get(GLIMMER_EOM).copied(),
            eot: vocab.get(GLIMMER_EOT).copied(),
            end_of_text: vocab.get(GLIMMER_END_TEXT).copied(),
        };

        let mut resolved_eos = Vec::new();
        let mut seen = HashSet::new();
        for &id in eos_token_ids {
            if seen.insert(id) {
                resolved_eos.push(id);
            }
        }
        for id_opt in [framing_ids.eot, framing_ids.end_of_text] {
            if let Some(id) = id_opt
                && seen.insert(id)
            {
                resolved_eos.push(id);
            }
        }

        let unk_token = vocab.contains_key("<unk>").then(|| "<unk>".to_string());
        let mut bpe_cfg = BpeConfig::default();
        bpe_cfg.vocab = vocab;
        bpe_cfg.merges = merges;
        bpe_cfg.byte_level = true;
        bpe_cfg.ignore_merges = true;
        bpe_cfg.unk_token = unk_token;
        let bpe = BPE::from_config(bpe_cfg).map_err(|e| CodecError::Tokenizer(e.to_string()))?;

        let rx = pattern.unwrap_or(MUSE_GLIMMER_DEFAULT_PATTERN);
        let split = Split::new(
            SplitPattern::Regex(RegexPattern::new(rx.to_string(), RegexSyntax::FancyRegex)),
            SplitDelimiterBehavior::Isolated,
            false,
        )
        .map_err(|e| CodecError::Tokenizer(e.to_string()))?;

        let tokenizer = Tokenizer::from_parts(
            added_vocab,
            Vec::new(),
            None,
            PreTokenizer::Split(split),
            Model::BPE(bpe),
            PostProcessor::default(),
            Some(Decoder::ByteLevel(ByteLevelDecoder::new())),
            role_to_token,
            None,
            None,
        );

        let raw_template = chat_template
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| ChatDialect::MuseGlimmer.default_template().to_string());
        let template_source = preprocess_glimmer_jinja(&raw_template);
        let mut env = build_jinja_environment();
        env.add_template_owned("chat".to_string(), template_source)
            .map_err(|e| CodecError::Template(e.to_string()))?;

        let vocab_size = tokenizer.get_vocab_size(true);
        Ok(Self {
            tokenizer,
            token_bytes,
            is_special,
            id_to_token,
            env: Arc::new(env),
            eos_token_ids: resolved_eos,
            bos_token_id,
            bos_token_str: bos_str,
            framing_ids,
            vocab_size,
            max_image_tokens: 4096,
            cell_px: 28,
        })
    }

    pub fn framing_ids(&self) -> GlimmerFramingIds {
        self.framing_ids
    }

    pub fn bos_token_id(&self) -> Option<u32> {
        self.bos_token_id
    }

    pub fn encode_with_options(
        &self,
        text: &str,
        add_special_tokens: bool,
        encode_special_tokens: bool,
    ) -> Result<Vec<u32>, CodecError> {
        let opts = EncodeOptions::default()
            .with_add_special_tokens(add_special_tokens)
            .with_encode_special_tokens(encode_special_tokens);
        let encs = self
            .tokenizer
            .encode(text, &opts)
            .wait()
            .map_err(|e| CodecError::Tokenizer(e.to_string()))?;
        Ok(encs[0].ids().to_vec())
    }
}

impl ChatCodec for MuseGlimmerCodec {
    fn family(&self) -> &'static str {
        ChatDialect::MuseGlimmer.as_str()
    }

    fn dialect(&self) -> ChatDialect {
        ChatDialect::MuseGlimmer
    }

    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn eos_token_ids(&self) -> &[u32] {
        &self.eos_token_ids
    }

    fn encode(&self, text: &str) -> Result<Vec<u32>, CodecError> {
        let ids = self.encode_with_options(text, false, false)?;
        promote_staged_images_for_tokens(text, &ids);
        Ok(ids)
    }

    fn decode(&self, tokens: &[u32]) -> Result<String, CodecError> {
        self.tokenizer
            .decode(tokens, &DecodeOptions::default())
            .map_err(|e| CodecError::Tokenizer(e.to_string()))
    }

    fn decode_raw(&self, tokens: &[u32]) -> Result<String, CodecError> {
        let mut out = String::new();
        let mut run_start = 0usize;
        for (i, &tok) in tokens.iter().enumerate() {
            let idx = tok as usize;
            let special = idx < self.is_special.len() && self.is_special[idx];
            if special || self.framing_ids.marker_for(tok).is_some() {
                if run_start < i {
                    let piece = self
                        .tokenizer
                        .decode(&tokens[run_start..i], &DecodeOptions::default())
                        .map_err(|e| CodecError::Tokenizer(e.to_string()))?;
                    out.push_str(&piece);
                }
                if let Some(mark) = self.framing_ids.marker_for(tok) {
                    out.push(mark);
                } else if let Some(s) = self.id_to_token.get(idx) {
                    out.push_str(s);
                }
                run_start = i + 1;
            }
        }
        if run_start < tokens.len() {
            let piece = self
                .tokenizer
                .decode(&tokens[run_start..], &DecodeOptions::default())
                .map_err(|e| CodecError::Tokenizer(e.to_string()))?;
            out.push_str(&piece);
        }
        Ok(out)
    }

    fn render_chat(&self, request: &ChatRenderRequest) -> Result<String, CodecError> {
        let (rendered, pending_images) = render_muse_glimmer_with_env(
            &self.env,
            &self.bos_token_str,
            request,
            self.max_image_tokens,
            self.cell_px,
        )?;
        if !pending_images.is_empty() {
            stage_rendered_images(&rendered, pending_images);
        }
        Ok(rendered)
    }

    fn tok_env(&self) -> Result<TokEnv, CodecError> {
        let env = HfTokEnv::from_tokenizer_and_token_bytes(
            self.tokenizer.clone(),
            self.token_bytes.clone(),
            &self.eos_token_ids,
        )?;
        Ok(Arc::new(env))
    }

    fn encode_chat(&self, request: &ChatRenderRequest) -> Result<EncodedChat, CodecError> {
        let (rendered, images) = render_muse_glimmer_with_env(
            &self.env,
            &self.bos_token_str,
            request,
            self.max_image_tokens,
            self.cell_px,
        )?;
        let tokens = self.encode_with_options(&rendered, false, false)?;
        Ok(EncodedChat {
            rendered,
            tokens,
            images,
        })
    }
}

fn choose_unique_patch_sentinel(request: &ChatRenderRequest) -> String {
    let mut candidate = "\u{F260E}__CALDERA_IMG_PATCH_GUARD__\u{F260F}".to_string();
    let mut seq = 0u32;
    loop {
        let collides = request.messages.iter().any(|m| {
            m.content.contains(&candidate)
                || m.reasoning_content
                    .as_deref()
                    .is_some_and(|rc| rc.contains(&candidate))
                || m.content_parts.iter().any(|p| match p {
                    ChatContentPart::Text { text } => text.contains(&candidate),
                    ChatContentPart::Image { .. } => false,
                })
        });
        if !collides {
            return candidate;
        }
        seq += 1;
        candidate = format!("\u{F260E}__CALDERA_IMG_PATCH_GUARD_{seq}__\u{F260F}");
    }
}

pub fn render_muse_glimmer_template(
    preprocessed_template: &str,
    bos_token: &str,
    request: &ChatRenderRequest,
    max_image_tokens: usize,
    cell_px: usize,
) -> Result<(String, Vec<PendingImageEntry>), CodecError> {
    let mut env = build_jinja_environment();
    env.add_template_owned("chat".to_string(), preprocessed_template.to_string())
        .map_err(|e| CodecError::Template(e.to_string()))?;
    render_muse_glimmer_with_env(&env, bos_token, request, max_image_tokens, cell_px)
}

pub(crate) fn render_muse_glimmer_with_env(
    env: &Environment<'static>,
    bos_token: &str,
    request: &ChatRenderRequest,
    max_image_tokens: usize,
    cell_px: usize,
) -> Result<(String, Vec<PendingImageEntry>), CodecError> {
    let tmpl = env
        .get_template("chat")
        .map_err(|e| CodecError::Template(e.to_string()))?;

    let has_any_images = request.messages.iter().any(ChatMessage::has_images);
    let literal_patch_guard = if has_any_images {
        Some(choose_unique_patch_sentinel(request))
    } else {
        None
    };
    let escape_literal_patch = |s: &str| -> String {
        if let Some(ref guard) = literal_patch_guard
            && s.contains(GLIMMER_IMAGE_PAD)
        {
            s.replace(GLIMMER_IMAGE_PAD, guard)
        } else {
            s.to_string()
        }
    };

    let mut pending_images: Vec<PendingImageEntry> = Vec::new();
    let mut image_expansions: Vec<String> = Vec::new();
    let mut messages_val: Vec<Value> = Vec::with_capacity(request.messages.len());
    let mut turn_calls: Vec<(Option<String>, String)> = Vec::new();
    let mut turn_call_idx = 0usize;

    for m in &request.messages {
        let role_str = match m.role {
            ChatRole::System => "system",
            ChatRole::User => "user",
            ChatRole::Assistant => "assistant",
            ChatRole::Tool => "tool",
        };
        let mut map = Map::new();
        map.insert("role".to_string(), Value::String(role_str.to_string()));

        if m.has_images() {
            if m.role == ChatRole::Assistant {
                return Err(CodecError::Template(
                    "an assistant message cannot hold an image".to_string(),
                ));
            }
            let parts = build_glimmer_content_parts(
                m,
                max_image_tokens,
                cell_px,
                literal_patch_guard.as_deref(),
                &mut pending_images,
                &mut image_expansions,
            )?;
            map.insert("content".to_string(), Value::Array(parts));
        } else {
            map.insert(
                "content".to_string(),
                Value::String(escape_literal_patch(&m.content)),
            );
        }

        match m.role {
            ChatRole::Assistant if !m.tool_calls.is_empty() => {
                turn_calls.clear();
                turn_call_idx = 0;
                let mut tcs = Vec::with_capacity(m.tool_calls.len());
                for tc in &m.tool_calls {
                    let args_obj = match &tc.arguments {
                        Value::Object(_) => tc.arguments.clone(),
                        Value::String(s) => serde_json::from_str::<Value>(if s.is_empty() {
                            "{}"
                        } else {
                            s.as_str()
                        })
                        .unwrap_or_else(|_| json!({})),
                        other => other.clone(),
                    };
                    turn_calls.push((Some(tc.id.clone()), tc.name.clone()));
                    tcs.push(json!({
                        "id": tc.id,
                        "type": "function",
                        "name": tc.name,
                        "arguments": args_obj,
                        "function": {
                            "name": tc.name,
                            "arguments": args_obj,
                        }
                    }));
                }
                map.insert("tool_calls".to_string(), Value::Array(tcs));
            }
            ChatRole::Tool => {
                let mut resolved_name = m.name.clone().filter(|s| !s.is_empty());
                if resolved_name.is_none()
                    && let Some(ref tcid) = m.tool_call_id
                {
                    for (cid_opt, cname) in &turn_calls {
                        if cid_opt.as_deref() == Some(tcid.as_str()) && !cname.is_empty() {
                            resolved_name = Some(cname.clone());
                            break;
                        }
                    }
                }
                if resolved_name.is_none() && turn_call_idx < turn_calls.len() {
                    let cname = &turn_calls[turn_call_idx].1;
                    if !cname.is_empty() {
                        resolved_name = Some(cname.clone());
                    }
                }
                let final_name = resolved_name.unwrap_or_else(|| "tool".to_string());
                turn_call_idx += 1;
                map.insert("name".to_string(), Value::String(final_name));
                if let Some(ref tcid) = m.tool_call_id {
                    map.insert("tool_call_id".to_string(), Value::String(tcid.clone()));
                }
            }
            _ => {
                turn_calls.clear();
                turn_call_idx = 0;
                if let Some(ref name) = m.name {
                    map.insert("name".to_string(), Value::String(name.clone()));
                }
            }
        }

        if let Some(ref rc) = m.reasoning_content {
            map.insert(
                "reasoning_content".to_string(),
                Value::String(escape_literal_patch(rc)),
            );
        }
        if !m.deferred_tools.is_empty() {
            let deferred: Vec<Value> = m
                .deferred_tools
                .iter()
                .map(|t| format_tool_value(t, ChatDialect::MuseGlimmer))
                .collect();
            map.insert("deferred_tools".to_string(), Value::Array(deferred));
        }
        if m.is_error {
            map.insert("is_error".to_string(), Value::Bool(true));
        }
        messages_val.push(Value::Object(map));
    }

    let tools_opt: Option<Vec<Value>> = if request.tools.is_empty() {
        None
    } else {
        Some(
            request
                .tools
                .iter()
                .map(|t| format_tool_value(t, ChatDialect::MuseGlimmer))
                .collect(),
        )
    };

    let effort =
        normalize_muse_glimmer_effort(request.reasoning_effort.as_deref(), request.enable_thinking);

    let response_format: Option<Value> = request.json_schema.as_ref().map(|schema| {
        json!({
            "type": "json_schema",
            "json_schema": {
                "name": "response",
                "schema": schema,
            }
        })
    });

    let ctx = context! {
        messages => Serde(&messages_val),
        tools => Serde(&tools_opt),
        add_generation_prompt => request.add_generation_prompt,
        reasoning_effort => effort,
        response_format => Serde(&response_format),
        bos_token => bos_token,
        eos_token => GLIMMER_EOT,
    };

    let mut rendered = tmpl
        .render(ctx)
        .map_err(|e| CodecError::Template(e.to_string()))?;

    if !image_expansions.is_empty() {
        let mut expanded = String::with_capacity(
            rendered.len() + image_expansions.iter().map(String::len).sum::<usize>(),
        );
        let mut cursor = rendered.as_str();
        for block in &image_expansions {
            if let Some(pos) = cursor.find(GLIMMER_IMAGE_PAD) {
                expanded.push_str(&cursor[..pos]);
                expanded.push_str(block);
                cursor = &cursor[pos + GLIMMER_IMAGE_PAD.len()..];
            }
        }
        expanded.push_str(cursor);
        rendered = expanded;
    }

    if let Some(ref guard) = literal_patch_guard
        && rendered.contains(guard.as_str())
    {
        rendered = rendered.replace(guard.as_str(), GLIMMER_IMAGE_PAD);
    }

    let explicit_no_think = request.enable_thinking == Some(false)
        || request.reasoning_effort.as_deref().is_some_and(|s| {
            matches!(s.trim().to_ascii_lowercase().as_str(), "none" | "off" | "0")
        });
    if request.add_generation_prompt
        && request.tools.is_empty()
        && explicit_no_think
        && rendered.ends_with("<|start|>assistant")
    {
        rendered.push_str(" to=user<|message|>");
    }

    Ok((rendered, pending_images))
}

fn build_glimmer_content_parts(
    m: &ChatMessage,
    max_image_tokens: usize,
    cell_px: usize,
    literal_patch_guard: Option<&str>,
    pending_out: &mut Vec<PendingImageEntry>,
    expansions_out: &mut Vec<String>,
) -> Result<Vec<Value>, CodecError> {
    let mut parts = Vec::new();
    let escape_text = |text: &str| -> String {
        if let Some(guard) = literal_patch_guard
            && text.contains(GLIMMER_IMAGE_PAD)
        {
            text.replace(GLIMMER_IMAGE_PAD, guard)
        } else {
            text.to_string()
        }
    };
    let mut push_img = |img: &ImageAttachment, dst: &mut Vec<Value>| -> Result<(), CodecError> {
        let (w, h) = probe_image_dimensions(&img.bytes)?;
        let (cols, rows) = plan_muse_glimmer_image_cells(w, h, max_image_tokens, cell_px);
        let cells = (cols * rows).max(1);
        let mut block = String::with_capacity(
            GLIMMER_IMAGE_START.len() + cells * GLIMMER_IMAGE_PAD.len() + GLIMMER_IMAGE_END.len(),
        );
        block.push_str(GLIMMER_IMAGE_START);
        for _ in 0..cells {
            block.push_str(GLIMMER_IMAGE_PAD);
        }
        block.push_str(GLIMMER_IMAGE_END);
        expansions_out.push(block);
        pending_out.push(PendingImageEntry {
            cols,
            rows,
            image: img.clone(),
        });
        dst.push(json!({ "type": "image" }));
        Ok(())
    };

    if !m.content_parts.is_empty() {
        for part in &m.content_parts {
            match part {
                ChatContentPart::Text { text } => {
                    if !text.is_empty() {
                        parts.push(json!({ "type": "text", "text": escape_text(text) }));
                    }
                }
                ChatContentPart::Image { image } => push_img(image, &mut parts)?,
            }
        }
    } else {
        for img in &m.images {
            push_img(img, &mut parts)?;
        }
        if !m.content.is_empty() {
            parts.push(json!({ "type": "text", "text": escape_text(&m.content) }));
        }
    }
    Ok(parts)
}

fn is_self_mapped_byte(c: char) -> bool {
    matches!(c, '!'..='~' | '\u{00A1}'..='\u{00AC}' | '\u{00AE}'..='\u{00FF}')
}

fn build_byte_level_char_table() -> [u16; 324] {
    let mut table = [u16::MAX; 324];
    let mut next_cp = 0x100usize;
    for byte in 0..=255u8 {
        let ch = byte as char;
        if is_self_mapped_byte(ch) {
            table[ch as usize] = byte as u16;
        } else {
            table[next_cp] = byte as u16;
            next_cp += 1;
        }
    }
    table
}

struct GlimmerBasaltSections {
    vocab_json: Vec<u8>,
    merges_txt: Vec<u8>,
    token_type_json: Vec<u8>,
    tokenizer_json: Option<Vec<u8>>,
    chat_template_jinja: Option<Vec<u8>>,
    meta: Vec<u8>,
}

struct SectionLoc {
    offset: u64,
    bytes: u64,
    part: u8,
}

fn read_glimmer_basalt_sections(path: &Path) -> Result<GlimmerBasaltSections, CodecError> {
    let mut file = File::open(path)?;
    let mut hdr = [0u8; 64];
    file.read_exact(&mut hdr)?;
    if &hdr[0..8] != b"BASALTMF" {
        return Err(CodecError::Invalid("not a BASALTMF file".to_string()));
    }
    let version = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);
    if version != 2 && version != 3 {
        return Err(CodecError::Invalid(format!(
            "unsupported BASALTMF version: {version}"
        )));
    }
    let n_sections = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]) as usize;
    if n_sections > 511 {
        return Err(CodecError::Invalid(format!(
            "too many BASALTMF sections: {n_sections}"
        )));
    }

    let mut sections: HashMap<String, SectionLoc> = HashMap::with_capacity(n_sections);
    let mut entry = [0u8; 128];
    for _ in 0..n_sections {
        file.read_exact(&mut entry)?;
        let name_end = entry[..64].iter().position(|&b| b == 0).unwrap_or(64);
        let name = std::str::from_utf8(&entry[..name_end])
            .map_err(|e| CodecError::Invalid(format!("invalid basalt section name: {e}")))?
            .to_string();
        let offset = u64::from_le_bytes(entry[64..72].try_into().unwrap());
        let bytes = u64::from_le_bytes(entry[72..80].try_into().unwrap());
        let part = entry[112];
        sections.insert(
            name,
            SectionLoc {
                offset,
                bytes,
                part,
            },
        );
    }

    let read_opt = |sec_name: &str| -> Result<Option<Vec<u8>>, CodecError> {
        let Some(sec) = sections.get(sec_name) else {
            return Ok(None);
        };
        let part_path = basalt_part_path(path, sec.part)?;
        let mut f = File::open(&part_path)?;
        f.seek(SeekFrom::Start(sec.offset))?;
        let len = usize::try_from(sec.bytes)
            .map_err(|_| CodecError::Invalid(format!("section {sec_name} too large")))?;
        let mut buf = vec![0u8; len];
        f.read_exact(&mut buf)?;
        Ok(Some(buf))
    };

    let read_req = |sec_name: &str| -> Result<Vec<u8>, CodecError> {
        read_opt(sec_name)?
            .ok_or_else(|| CodecError::Invalid(format!("missing basalt section {sec_name}")))
    };

    Ok(GlimmerBasaltSections {
        vocab_json: read_req("tokenizer/vocab.json")?,
        merges_txt: read_req("tokenizer/merges.txt")?,
        token_type_json: read_req("tokenizer/token_type.json")?,
        tokenizer_json: read_opt("tokenizer/tokenizer.json")?,
        chat_template_jinja: read_opt("tokenizer/chat_template.jinja")?,
        meta: read_req("meta")?,
    })
}

fn basalt_part_path(base: &Path, part: u8) -> Result<PathBuf, CodecError> {
    if part == 0 {
        return Ok(base.to_path_buf());
    }
    let parent = base.parent().unwrap_or_else(|| Path::new("."));
    let stem = base
        .file_stem()
        .and_then(|s| s.to_str())
        .ok_or_else(|| CodecError::Invalid("invalid basalt filename".to_string()))?;
    let ext = base
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("basalt");
    Ok(parent.join(format!("{stem}-{:02}.{ext}", part + 1)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn weather_tools() -> Vec<ToolDefinition> {
        vec![ToolDefinition {
            name: "get_weather".to_string(),
            description: Some("w".to_string()),
            parameters: json!({
                "type": "object",
                "properties": {
                    "city": { "type": "string" },
                    "n": { "type": "integer" },
                    "opts": { "type": "object" }
                },
                "required": ["city"]
            }),
        }]
    }

    fn parse_chunked(
        raw_with_literals: &str,
        chunk_chars: Option<usize>,
        tools: Vec<ToolDefinition>,
        stream_tools: bool,
    ) -> Vec<ParseEvent> {
        parse_marked(
            &GlimmerParser::mark_framing_literals(raw_with_literals),
            chunk_chars,
            tools,
            stream_tools,
        )
    }

    fn parse_marked(
        marked: &str,
        chunk_chars: Option<usize>,
        tools: Vec<ToolDefinition>,
        stream_tools: bool,
    ) -> Vec<ParseEvent> {
        let mut p = GlimmerParser::new(true, tools, stream_tools);
        let mut out = Vec::new();
        match chunk_chars {
            None => out.extend(p.feed(marked)),
            Some(step) => {
                let chars: Vec<char> = marked.chars().collect();
                for ch_slice in chars.chunks(step.max(1)) {
                    let s: String = ch_slice.iter().collect();
                    out.extend(p.feed(&s));
                }
            }
        }
        out.extend(p.finish());
        out
    }

    fn merge_summary(events: &[ParseEvent]) -> Vec<(String, String)> {
        let mut out: Vec<(String, String)> = Vec::new();
        for ev in events {
            match ev {
                ParseEvent::ThinkingDelta(t) => {
                    if let Some((k, prev)) = out.last_mut()
                        && k == "reasoning"
                    {
                        prev.push_str(t);
                    } else {
                        out.push(("reasoning".to_string(), t.clone()));
                    }
                }
                ParseEvent::TextDelta(t) => {
                    if let Some((k, prev)) = out.last_mut()
                        && k == "content"
                    {
                        prev.push_str(t);
                    } else {
                        out.push(("content".to_string(), t.clone()));
                    }
                }
                ParseEvent::ToolCallComplete(tc) => {
                    out.push((
                        format!("call:{}", tc.name),
                        serde_json::to_string(&tc.arguments).unwrap(),
                    ));
                }
                ParseEvent::ToolCallStart { .. }
                | ParseEvent::ToolCallArgsDelta { .. }
                | ParseEvent::ToolCallAborted { .. } => {}
            }
        }
        out
    }

    #[test]
    fn reasoning_then_content_across_chunks() {
        let reply = format!(
            " to=self{GLIMMER_MESSAGE}Let me see.{GLIMMER_EOM}{GLIMMER_START}assistant to=user{GLIMMER_MESSAGE}Four.{GLIMMER_EOT}"
        );
        for chunk in [None, Some(1), Some(2), Some(5), Some(11)] {
            let evs = parse_chunked(&reply, chunk, Vec::new(), true);
            assert_eq!(
                merge_summary(&evs),
                vec![
                    ("reasoning".to_string(), "Let me see.".to_string()),
                    ("content".to_string(), "Four.".to_string()),
                ]
            );
        }
    }

    #[test]
    fn incremental_tool_streaming_matches_every_chunking() {
        let reply = format!(
            " to=get_weather{GLIMMER_MESSAGE}<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Paris</atem:parameter>\n<atem:parameter name=\"n\">3</atem:parameter>\n<atem:parameter name=\"opts\">{{\"a\": 1}}</atem:parameter>\n</atem:invoke>\n</atem:function_calls>{GLIMMER_EOT}"
        );
        let char_len = reply.chars().count();
        for chunk in 1..=char_len {
            let evs = parse_chunked(&reply, Some(chunk), weather_tools(), true);
            let streamed: String = evs
                .iter()
                .filter_map(|e| match e {
                    ParseEvent::ToolCallArgsDelta { delta, .. } => Some(delta.as_str()),
                    _ => None,
                })
                .collect();
            let call = evs
                .iter()
                .find_map(|e| match e {
                    ParseEvent::ToolCallComplete(tc) => Some(tc),
                    _ => None,
                })
                .unwrap();
            let parsed_streamed: Value = serde_json::from_str(&streamed).unwrap();
            assert_eq!(parsed_streamed, call.arguments);
            assert_eq!(
                call.arguments,
                json!({ "city": "Paris", "n": 3, "opts": { "a": 1 } })
            );
        }
    }

    #[test]
    fn token_id_markers_keep_quoted_headers_as_literal_text() {
        let quoted = format!("Literal to=user{GLIMMER_MESSAGE} secret");
        let marked = format!(" to=self{M_MESSAGE}{quoted}{M_EOT}");
        for chunk in [None, Some(1), Some(3), Some(7)] {
            let evs = parse_marked(&marked, chunk, weather_tools(), true);
            assert_eq!(
                merge_summary(&evs),
                vec![("reasoning".to_string(), quoted.clone())]
            );
        }
    }

    #[test]
    fn orphan_assistant_header_is_dropped_on_finish() {
        for orphan in [
            format!("{M_START}assistant"),
            format!("{M_START}assistant to=user"),
            format!("{M_START}assistan"),
            " to=get_weather".to_string(),
            " to=".to_string(),
        ] {
            let mut p = GlimmerParser::new(true, weather_tools(), true);
            let mut evs = p.feed(&format!(" to=user{M_MESSAGE}Answer.{M_EOM}"));
            evs.extend(p.feed(&orphan));
            evs.extend(p.finish());
            assert_eq!(
                merge_summary(&evs),
                vec![("content".to_string(), "Answer.".to_string())],
                "failed on orphan {orphan:?}"
            );
        }
    }

    #[test]
    fn bare_header_constrain_and_length_cap() {
        let call = "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls>".to_string();
        let reply = format!(
            " to=commentary{GLIMMER_MESSAGE}Checking. to=get_weather constrain=json{GLIMMER_MESSAGE}{call} to=user constrain=json{GLIMMER_MESSAGE}Done.{GLIMMER_EOT}"
        );
        for chunk in [None, Some(1), Some(3), Some(7)] {
            let evs = parse_chunked(&reply, chunk, weather_tools(), true);
            assert_eq!(
                merge_summary(&evs),
                vec![
                    ("content".to_string(), "Checking.".to_string()),
                    (
                        "call:get_weather".to_string(),
                        "{\"city\":\"Paris\"}".to_string()
                    ),
                    ("content".to_string(), "Done.".to_string()),
                ]
            );
        }

        let mut p = GlimmerParser::new(true, weather_tools(), true);
        let long_stream = format!(
            " to=self{M_MESSAGE}plan. to=user constrain={}",
            "a".repeat(2000)
        );
        for ch in long_stream.chars() {
            p.feed(&ch.to_string());
            assert!(p.buffered_chars() <= BARE_HEADER_MAX);
        }
    }

    #[test]
    fn keep_tool_prefix_stops_before_atem_function_calls() {
        let stream = format!(
            " to=commentary{M_MESSAGE}Working.{M_EOM}{M_START}assistant to=get_weather{M_MESSAGE}<atem:function_calls>\n<atem:invoke name=\"get_weather\"><atem:parameter name=\"city\">Paris</atem:parameter></atem:invoke></atem:function_calls>{M_EOT}"
        );
        for step in [1usize, 2, 5, 19] {
            let mut p = GlimmerParser::new(true, Vec::new(), true).with_stop_on_tool_prefix(true);
            let mut evs = Vec::new();
            let chars: Vec<char> = stream.chars().collect();
            for sl in chars.chunks(step) {
                let s: String = sl.iter().collect();
                evs.extend(p.feed(&s));
                if p.hit_tool_prefix_stop() {
                    break;
                }
            }
            evs.extend(p.finish());
            assert!(p.hit_tool_prefix_stop());
            assert_eq!(
                merge_summary(&evs),
                vec![("content".to_string(), "Working.".to_string())]
            );
        }
    }

    #[test]
    fn real_muse_glimmer_codec_renders_and_decodes_if_present() {
        let Ok(raw_path) = std::env::var("CALDERA_TEST_GLIMMER_MODEL") else {
            return;
        };
        let path = Path::new(&raw_path);
        if !path.exists() {
            return;
        }
        let codec = MuseGlimmerCodec::from_basalt_file(path).unwrap();
        assert_eq!(codec.dialect(), ChatDialect::MuseGlimmer);
        assert_eq!(codec.vocab_size(), 202048);
        assert!(codec.eos_token_ids().contains(&200001));

        let req = ChatRenderRequest {
            messages: vec![
                ChatMessage::user("hi"),
                ChatMessage {
                    role: ChatRole::Assistant,
                    content: String::new(),
                    reasoning_content: Some("think".to_string()),
                    tool_calls: vec![crate::dialect::ToolCall {
                        id: "c1".to_string(),
                        name: "get_weather".to_string(),
                        arguments: json!({"city": "Paris", "n": 3}),
                    }],
                    tool_call_id: None,
                    name: None,
                    deferred_tools: Vec::new(),
                    images: Vec::new(),
                    content_parts: Vec::new(),
                    is_error: false,
                },
                ChatMessage::tool_result("c1", "sunny"),
            ],
            tools: weather_tools(),
            add_generation_prompt: true,
            enable_thinking: Some(false),
            reasoning_effort: None,
            json_schema: None,
        };
        let rendered = codec.render_chat(&req).unwrap();
        assert!(rendered.starts_with("<|begin_of_text|><|start|>system<|message|>"));
        assert!(rendered.contains("Reasoning strength: 8."));
        assert!(rendered.contains("<|start|>assistant to=self<|message|>think<|eom|>"));
        assert!(rendered.contains("<atem:invoke name=\"get_weather\">"));
        assert!(rendered.contains("<|start|>tool get_weather<|message|>"));
        assert!(rendered.ends_with("<|start|>assistant"));

        let ids = codec.encode(&rendered).unwrap();
        assert_eq!(ids[0], 200000);

        let fids = codec.framing_ids();
        let literal_msg_tokens = codec
            .encode_with_options("<|message|>", false, true)
            .unwrap();
        assert!(literal_msg_tokens.len() > 1);
        let mut reply_ids = Vec::new();
        reply_ids.extend(codec.encode_with_options(" to=self", false, true).unwrap());
        reply_ids.push(fids.message.unwrap());
        reply_ids.extend(codec.encode_with_options("quote ", false, true).unwrap());
        reply_ids.extend(literal_msg_tokens);
        reply_ids.push(fids.eom.unwrap());
        reply_ids.push(fids.start.unwrap());
        reply_ids.extend(
            codec
                .encode_with_options("assistant to=user", false, true)
                .unwrap(),
        );
        reply_ids.push(fids.message.unwrap());
        reply_ids.extend(codec.encode_with_options("Привет!", false, true).unwrap());
        reply_ids.push(fids.eot.unwrap());

        let raw_decoded = codec.decode_raw(&reply_ids).unwrap();
        let evs = parse_marked(&raw_decoded, Some(1), weather_tools(), true);
        assert_eq!(
            merge_summary(&evs),
            vec![
                ("reasoning".to_string(), "quote <|message|>".to_string()),
                ("content".to_string(), "Привет!".to_string()),
            ]
        );
    }
}
