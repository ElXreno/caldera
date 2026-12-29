use crate::dialect::{ChatDialect, ToolDefinition};
use crate::parser::{ParseEvent, ParsedToolCall};
use crate::schema::validate_json_schema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, HashMap};

pub trait VocabLookup {
    fn token_to_id(&self, token: &str) -> Option<u32>;

    fn find_token_with_prefix(&self, prefix: &str) -> Option<(String, u32)> {
        let _ = prefix;
        None
    }

    fn tokenize_fallback(&self, text: &str) -> Vec<u32> {
        let _ = text;
        Vec::new()
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct NoVocab;

impl VocabLookup for NoVocab {
    fn token_to_id(&self, _token: &str) -> Option<u32> {
        None
    }
}

impl<F> VocabLookup for F
where
    F: Fn(&str) -> Option<u32>,
{
    fn token_to_id(&self, token: &str) -> Option<u32> {
        (self)(token)
    }
}

impl VocabLookup for BTreeMap<String, u32> {
    fn token_to_id(&self, token: &str) -> Option<u32> {
        self.get(token).copied()
    }

    fn find_token_with_prefix(&self, prefix: &str) -> Option<(String, u32)> {
        self.range(prefix.to_string()..)
            .next()
            .filter(|(k, _)| k.starts_with(prefix))
            .map(|(k, &v)| (k.clone(), v))
    }
}

impl VocabLookup for HashMap<String, u32> {
    fn token_to_id(&self, token: &str) -> Option<u32> {
        self.get(token).copied()
    }

    fn find_token_with_prefix(&self, prefix: &str) -> Option<(String, u32)> {
        let mut matches: Vec<(&String, u32)> = self
            .iter()
            .filter(|(k, _)| k.starts_with(prefix))
            .map(|(k, &v)| (k, v))
            .collect();
        matches.sort_by(|a, b| a.0.cmp(b.0));
        matches.first().map(|(k, v)| ((*k).clone(), *v))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReplyForm {
    Plain,
    ThinkBlock {
        open: String,
        close: String,
    },
    ChannelStream {
        analysis_tag: String,
        final_tag: String,
        end_tag: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ToolArgEncoding {
    JsonObject,
    KeyValueCustom {
        kv_sep: String,
        pair_sep: String,
        str_open: String,
        str_close: String,
    },
    XmlParamBlocks {
        param_open: String,
        param_close: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TriggerSpec {
    pub token_text: String,
    pub token_id: Option<u32>,
    pub multi_token_ids: Vec<u32>,
}

impl TriggerSpec {
    pub fn resolve(token_text: impl Into<String>, vocab: &impl VocabLookup) -> Self {
        let token_text = token_text.into();
        if let Some(id) = vocab.token_to_id(&token_text) {
            Self {
                token_text,
                token_id: Some(id),
                multi_token_ids: vec![id],
            }
        } else {
            let multi_token_ids = vocab.tokenize_fallback(&token_text);
            Self {
                token_text,
                token_id: None,
                multi_token_ids,
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ToolForm {
    JsonArray {
        open: String,
        close: String,
    },
    TaggedJson {
        open: String,
        close: String,
    },
    NamedCall {
        call_prefix: String,
        arg_open: String,
        arg_close: String,
        arg_encoding: ToolArgEncoding,
    },
    XmlTag {
        call_open: String,
        call_close: String,
        func_prefix: String,
        arg_encoding: ToolArgEncoding,
    },
}

impl ToolForm {
    pub fn open_marker(&self) -> &str {
        match self {
            Self::JsonArray { open, .. } => open.as_str(),
            Self::TaggedJson { open, .. } => open.as_str(),
            Self::NamedCall { call_prefix, .. } => call_prefix.as_str(),
            Self::XmlTag { call_open, .. } => call_open.as_str(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DialectProfile {
    pub name: String,
    pub reply: ReplyForm,
    pub tool: ToolForm,
    pub think_trigger: Option<TriggerSpec>,
    pub tool_trigger: Option<TriggerSpec>,
    pub stop_markers: Vec<String>,
    pub allow_think_before_json: bool,
}

impl DialectProfile {
    pub fn for_dialect(dialect: ChatDialect, vocab: &impl VocabLookup) -> Self {
        match dialect {
            ChatDialect::MistralTekken => Self::mistral_tekken(vocab),
            ChatDialect::Qwen => Self::qwen_json(vocab),
            ChatDialect::MuseGlimmer => Self::muse_glimmer(vocab),
            ChatDialect::Llama => Self::llama_json(vocab),
            ChatDialect::DeepSeekV41 => Self::deepseek_v41_dsml(vocab),
        }
    }

    pub fn from_name(name: &str, vocab: &impl VocabLookup) -> Option<Self> {
        let norm = name.trim().to_ascii_lowercase().replace('-', "_");
        match norm.as_str() {
            "mistral_tekken" | "mistral5" | "mistral" => Some(Self::mistral_tekken(vocab)),
            "qwen_json" | "qwen" | "qwen4" | "qwen2" => Some(Self::qwen_json(vocab)),
            "qwen_xml" | "qwen3" | "qwen3_5" => Some(Self::qwen_xml(vocab)),
            "muse_glimmer" | "museglimmer" | "glimmer" => Some(Self::muse_glimmer(vocab)),
            "llama_json" | "llama" => Some(Self::llama_json(vocab)),
            "deepseek_v41_dsml" | "deepseek41" | "deepseek_v41" | "deepseek_v4_1"
            | "deepseekv41" => Some(Self::deepseek_v41_dsml(vocab)),
            "deepseek_dsml" | "deepseek" | "deepseek_v3" | "deepseek_v4" => {
                Some(Self::deepseek_dsml(vocab))
            }
            "gemma4" | "gemma_4" => Some(Self::gemma4(vocab)),
            "inkling2" | "inkling_2" => Some(Self::inkling2(vocab)),
            "hy4" | "hy_4" | "hunyuan4" => Some(Self::hy4(vocab)),
            "ernie55" | "ernie_5_5" => Some(Self::ernie55(vocab)),
            "glm53" | "glm_5_3" | "glm4" => Some(Self::glm53(vocab)),
            _ => None,
        }
    }

    pub fn mistral_tekken(vocab: &impl VocabLookup) -> Self {
        Self {
            name: "mistral_tekken".to_string(),
            reply: ReplyForm::ThinkBlock {
                open: "[THINK]".to_string(),
                close: "[/THINK]".to_string(),
            },
            tool: ToolForm::NamedCall {
                call_prefix: "[TOOL_CALLS]".to_string(),
                arg_open: "[ARGS]".to_string(),
                arg_close: String::new(),
                arg_encoding: ToolArgEncoding::JsonObject,
            },
            think_trigger: Some(TriggerSpec::resolve("[THINK]", vocab)),
            tool_trigger: Some(TriggerSpec::resolve("[TOOL_CALLS]", vocab)),
            stop_markers: vec!["</s>".to_string()],
            allow_think_before_json: true,
        }
    }

    pub fn qwen_json(vocab: &impl VocabLookup) -> Self {
        Self {
            name: "qwen_json".to_string(),
            reply: ReplyForm::ThinkBlock {
                open: "<think>".to_string(),
                close: "</think>".to_string(),
            },
            tool: ToolForm::TaggedJson {
                open: "<tool_call>".to_string(),
                close: "</tool_call>".to_string(),
            },
            think_trigger: Some(TriggerSpec::resolve("<think>", vocab)),
            tool_trigger: Some(TriggerSpec::resolve("<tool_call>", vocab)),
            stop_markers: vec!["<|im_end|>".to_string(), "<|endoftext|>".to_string()],
            allow_think_before_json: true,
        }
    }

    pub fn qwen_xml(vocab: &impl VocabLookup) -> Self {
        Self {
            name: "qwen_xml".to_string(),
            reply: ReplyForm::ThinkBlock {
                open: "<think>".to_string(),
                close: "</think>".to_string(),
            },
            tool: ToolForm::XmlTag {
                call_open: "<tool_call>".to_string(),
                call_close: "</tool_call>".to_string(),
                func_prefix: "<function=".to_string(),
                arg_encoding: ToolArgEncoding::XmlParamBlocks {
                    param_open: "<parameter=".to_string(),
                    param_close: "</parameter>".to_string(),
                },
            },
            think_trigger: Some(TriggerSpec::resolve("<think>", vocab)),
            tool_trigger: Some(TriggerSpec::resolve("<tool_call>", vocab)),
            stop_markers: vec!["<|im_end|>".to_string(), "<|endoftext|>".to_string()],
            allow_think_before_json: true,
        }
    }

    pub fn muse_glimmer(vocab: &impl VocabLookup) -> Self {
        Self {
            name: "muse_glimmer".to_string(),
            reply: ReplyForm::ChannelStream {
                analysis_tag: " to=self<|message|>".to_string(),
                final_tag: " to=user<|message|>".to_string(),
                end_tag: "<|eom|>".to_string(),
            },
            tool: ToolForm::XmlTag {
                call_open: "<atem:function_calls>".to_string(),
                call_close: "</atem:function_calls>".to_string(),
                func_prefix: "<atem:invoke name=\"".to_string(),
                arg_encoding: ToolArgEncoding::XmlParamBlocks {
                    param_open: "<atem:parameter name=\"".to_string(),
                    param_close: "</atem:parameter>".to_string(),
                },
            },
            think_trigger: Some(TriggerSpec::resolve("<|message|>", vocab)),
            tool_trigger: Some(TriggerSpec::resolve("<atem:function_calls>", vocab)),
            stop_markers: vec!["<|eot|>".to_string(), "<|end_of_text|>".to_string()],
            allow_think_before_json: true,
        }
    }

    pub fn llama_json(vocab: &impl VocabLookup) -> Self {
        Self {
            name: "llama_json".to_string(),
            reply: ReplyForm::ThinkBlock {
                open: "<think>".to_string(),
                close: "</think>".to_string(),
            },
            tool: ToolForm::TaggedJson {
                open: "<tool_call>".to_string(),
                close: "</tool_call>".to_string(),
            },
            think_trigger: Some(TriggerSpec::resolve("<think>", vocab)),
            tool_trigger: Some(TriggerSpec::resolve("<tool_call>", vocab)),
            stop_markers: vec![
                "<|eot_id|>".to_string(),
                "<|end_of_text|>".to_string(),
                "<|eom_id|>".to_string(),
            ],
            allow_think_before_json: true,
        }
    }

    pub fn deepseek_dsml(vocab: &impl VocabLookup) -> Self {
        let call_open = "<\u{ff5c}DSML\u{ff5c}function_calls>".to_string();
        let call_close = "</\u{ff5c}DSML\u{ff5c}function_calls>".to_string();
        let func_prefix = "<\u{ff5c}DSML\u{ff5c}invoke name=\"".to_string();
        let param_open = "<\u{ff5c}DSML\u{ff5c}parameter name=\"".to_string();
        let param_close = "</\u{ff5c}DSML\u{ff5c}parameter>".to_string();
        let eos = "<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}>".to_string();
        Self {
            name: "deepseek_dsml".to_string(),
            reply: ReplyForm::ThinkBlock {
                open: "<think>".to_string(),
                close: "</think>".to_string(),
            },
            tool: ToolForm::XmlTag {
                call_open: call_open.clone(),
                call_close,
                func_prefix,
                arg_encoding: ToolArgEncoding::XmlParamBlocks {
                    param_open,
                    param_close,
                },
            },
            think_trigger: Some(TriggerSpec::resolve("<think>", vocab)),
            tool_trigger: Some(TriggerSpec::resolve(call_open, vocab)),
            stop_markers: vec![eos],
            allow_think_before_json: true,
        }
    }

    pub fn deepseek_v41_dsml(vocab: &impl VocabLookup) -> Self {
        let call_open = "<\u{ff5c}DSML\u{ff5c} calls>".to_string();
        let call_close = "</\u{ff5c}DSML\u{ff5c} calls>".to_string();
        let func_prefix = "<\u{ff5c}DSML\u{ff5c} invoke name=\"".to_string();
        let param_open = "<\u{ff5c}DSML\u{ff5c} parameter name=\"".to_string();
        let param_close = "</\u{ff5c}DSML\u{ff5c} parameter>".to_string();
        let eos = "<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}>".to_string();
        Self {
            name: "deepseek_v41_dsml".to_string(),
            reply: ReplyForm::ThinkBlock {
                open: "<think>".to_string(),
                close: "</think>".to_string(),
            },
            tool: ToolForm::XmlTag {
                call_open: call_open.clone(),
                call_close,
                func_prefix,
                arg_encoding: ToolArgEncoding::XmlParamBlocks {
                    param_open,
                    param_close,
                },
            },
            think_trigger: Some(TriggerSpec::resolve("<think>", vocab)),
            tool_trigger: Some(TriggerSpec::resolve(call_open, vocab)),
            stop_markers: vec![eos],
            allow_think_before_json: true,
        }
    }

    pub fn gemma4(vocab: &impl VocabLookup) -> Self {
        Self {
            name: "gemma4".to_string(),
            reply: ReplyForm::ThinkBlock {
                open: "<|thought|>".to_string(),
                close: "<|/thought|>".to_string(),
            },
            tool: ToolForm::NamedCall {
                call_prefix: "call:".to_string(),
                arg_open: "{".to_string(),
                arg_close: "}".to_string(),
                arg_encoding: ToolArgEncoding::KeyValueCustom {
                    kv_sep: ":".to_string(),
                    pair_sep: ",".to_string(),
                    str_open: "<|\"|>".to_string(),
                    str_close: "<|\"|>".to_string(),
                },
            },
            think_trigger: Some(TriggerSpec::resolve("<|thought|>", vocab)),
            tool_trigger: Some(TriggerSpec::resolve("call:", vocab)),
            stop_markers: vec![
                "<|turn|>".to_string(),
                "<end_of_turn>".to_string(),
                "<eos>".to_string(),
            ],
            allow_think_before_json: true,
        }
    }

    pub fn inkling2(vocab: &impl VocabLookup) -> Self {
        Self {
            name: "inkling2".to_string(),
            reply: ReplyForm::ThinkBlock {
                open: "<think>".to_string(),
                close: "</think>".to_string(),
            },
            tool: ToolForm::JsonArray {
                open: "<|tool_calls|>".to_string(),
                close: "<|/tool_calls|>".to_string(),
            },
            think_trigger: Some(TriggerSpec::resolve("<think>", vocab)),
            tool_trigger: Some(TriggerSpec::resolve("<|tool_calls|>", vocab)),
            stop_markers: vec!["<|eot|>".to_string(), "<|endoftext|>".to_string()],
            allow_think_before_json: true,
        }
    }

    pub fn hy4(vocab: &impl VocabLookup) -> Self {
        let (tool_open, tool_close) = resolve_hy4_tool_delimiters(vocab);
        let (think_open, think_close) = resolve_hy4_think_delimiters(vocab);
        Self {
            name: "hy4".to_string(),
            reply: ReplyForm::ThinkBlock {
                open: think_open.clone(),
                close: think_close,
            },
            tool: ToolForm::TaggedJson {
                open: tool_open.clone(),
                close: tool_close,
            },
            think_trigger: Some(TriggerSpec::resolve(think_open, vocab)),
            tool_trigger: Some(TriggerSpec::resolve(tool_open, vocab)),
            stop_markers: vec!["<|eos|>".to_string(), "<|extra_0|>".to_string()],
            allow_think_before_json: true,
        }
    }

    pub fn ernie55(vocab: &impl VocabLookup) -> Self {
        Self {
            name: "ernie55".to_string(),
            reply: ReplyForm::ThinkBlock {
                open: "<think>".to_string(),
                close: "</think>".to_string(),
            },
            tool: ToolForm::TaggedJson {
                open: "<tool_call>".to_string(),
                close: "</tool_call>".to_string(),
            },
            think_trigger: Some(TriggerSpec::resolve("<think>", vocab)),
            tool_trigger: Some(TriggerSpec::resolve("<tool_call>", vocab)),
            stop_markers: vec!["</s>".to_string(), "<|end_of_sentence|>".to_string()],
            allow_think_before_json: true,
        }
    }

    pub fn glm53(vocab: &impl VocabLookup) -> Self {
        Self {
            name: "glm53".to_string(),
            reply: ReplyForm::ThinkBlock {
                open: "<think>".to_string(),
                close: "</think>".to_string(),
            },
            tool: ToolForm::XmlTag {
                call_open: "<tool_call>".to_string(),
                call_close: "</tool_call>".to_string(),
                func_prefix: String::new(),
                arg_encoding: ToolArgEncoding::XmlParamBlocks {
                    param_open: "<arg_key>".to_string(),
                    param_close: "</arg_value>".to_string(),
                },
            },
            think_trigger: Some(TriggerSpec::resolve("<think>", vocab)),
            tool_trigger: Some(TriggerSpec::resolve("<tool_call>", vocab)),
            stop_markers: vec![
                "<|user|>".to_string(),
                "<|observation|>".to_string(),
                "<|endoftext|>".to_string(),
            ],
            allow_think_before_json: true,
        }
    }
}

fn resolve_hy4_tool_delimiters(vocab: &impl VocabLookup) -> (String, String) {
    let prefix_pairs = [
        ("<|tool_call_begin_", "<|tool_call_end_"),
        ("<|tool_call_open_", "<|tool_call_close_"),
        ("<|hy_tool_begin_", "<|hy_tool_end_"),
    ];
    for (open_pre, close_pre) in prefix_pairs {
        if let Some((open_tok, _)) = vocab.find_token_with_prefix(open_pre)
            && let Some(suffix) = open_tok.strip_prefix(open_pre)
        {
            let close_tok = format!("{close_pre}{suffix}");
            return (open_tok, close_tok);
        }
        for i in 0..=32u32 {
            let cand = format!("{open_pre}{i}|>");
            if vocab.token_to_id(&cand).is_some() {
                return (cand, format!("{close_pre}{i}|>"));
            }
        }
        for tag in ["v1", "v2", "v3", "v4"] {
            let cand = format!("{open_pre}{tag}|>");
            if vocab.token_to_id(&cand).is_some() {
                return (cand, format!("{close_pre}{tag}|>"));
            }
        }
    }
    (
        "<|tool_call_begin|>".to_string(),
        "<|tool_call_end|>".to_string(),
    )
}

fn resolve_hy4_think_delimiters(vocab: &impl VocabLookup) -> (String, String) {
    let open_pre = "<|thought_begin_";
    let close_pre = "<|thought_end_";
    if let Some((open_tok, _)) = vocab.find_token_with_prefix(open_pre)
        && let Some(suffix) = open_tok.strip_prefix(open_pre)
    {
        let close_tok = format!("{close_pre}{suffix}");
        return (open_tok, close_tok);
    }
    ("<think>".to_string(), "</think>".to_string())
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum StreamState {
    Normal,
    Thinking,
    InTool,
}

#[derive(Debug, Clone)]
pub struct ProfileStreamParser {
    profile: DialectProfile,
    tools: Vec<ToolDefinition>,
    tool_id_prefix: String,
    enable_thinking: bool,
    state: StreamState,
    pending: String,
    tool_buf: String,
    utf8_tail: Vec<u8>,
    next_tool_index: usize,
    had_prior_output: bool,
    stopped: bool,
}

impl ProfileStreamParser {
    pub fn new(profile: DialectProfile, tools: Vec<ToolDefinition>) -> Self {
        Self {
            profile,
            tools,
            tool_id_prefix: "call_".to_string(),
            enable_thinking: true,
            state: StreamState::Normal,
            pending: String::new(),
            tool_buf: String::new(),
            utf8_tail: Vec::new(),
            next_tool_index: 0,
            had_prior_output: false,
            stopped: false,
        }
    }

    pub fn with_tool_id_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.tool_id_prefix = prefix.into();
        self
    }

    pub fn with_enable_thinking(mut self, enable: bool) -> Self {
        self.enable_thinking = enable;
        self
    }

    pub fn profile(&self) -> &DialectProfile {
        &self.profile
    }

    pub fn in_thinking(&self) -> bool {
        self.state == StreamState::Thinking
    }

    pub fn in_tool_call(&self) -> bool {
        self.state == StreamState::InTool
    }

    pub fn is_stopped(&self) -> bool {
        self.stopped
    }

    pub fn feed_bytes(&mut self, bytes: &[u8]) -> Vec<ParseEvent> {
        if self.stopped || bytes.is_empty() {
            return Vec::new();
        }
        self.utf8_tail.extend_from_slice(bytes);
        let valid_end = match std::str::from_utf8(&self.utf8_tail) {
            Ok(_) => self.utf8_tail.len(),
            Err(e) => {
                let up_to = e.valid_up_to();
                if let Some(err_len) = e.error_len() {
                    let mut out = Vec::new();
                    if up_to > 0 {
                        let s = std::str::from_utf8(&self.utf8_tail[..up_to])
                            .unwrap()
                            .to_string();
                        out.extend(self.feed(&s));
                    }
                    self.utf8_tail.drain(..up_to + err_len);
                    out.extend(self.feed("\u{FFFD}"));
                    if !self.utf8_tail.is_empty() {
                        let rest = std::mem::take(&mut self.utf8_tail);
                        out.extend(self.feed_bytes(&rest));
                    }
                    return out;
                }
                up_to
            }
        };
        if valid_end == 0 {
            return Vec::new();
        }
        let chunk = std::str::from_utf8(&self.utf8_tail[..valid_end])
            .unwrap()
            .to_string();
        self.utf8_tail.drain(..valid_end);
        self.feed(&chunk)
    }

    pub fn feed(&mut self, delta: &str) -> Vec<ParseEvent> {
        if self.stopped || delta.is_empty() {
            return Vec::new();
        }
        match self.state {
            StreamState::Normal | StreamState::Thinking => self.pending.push_str(delta),
            StreamState::InTool => self.tool_buf.push_str(delta),
        }
        let mut events = Vec::new();
        self.drain(&mut events);
        events
    }

    pub fn finish(&mut self) -> Vec<ParseEvent> {
        let mut events = Vec::new();
        if !self.utf8_tail.is_empty() {
            let lossy = String::from_utf8_lossy(&self.utf8_tail).into_owned();
            self.utf8_tail.clear();
            if !self.stopped {
                match self.state {
                    StreamState::Normal | StreamState::Thinking => self.pending.push_str(&lossy),
                    StreamState::InTool => self.tool_buf.push_str(&lossy),
                }
                self.drain(&mut events);
            }
        }
        if self.stopped {
            self.pending.clear();
            self.tool_buf.clear();
            return events;
        }
        match self.state {
            StreamState::Normal => {
                let tail = std::mem::take(&mut self.pending);
                let cleaned = strip_trailing_channel_orphan(&self.profile.reply, &tail);
                if !cleaned.is_empty() {
                    self.had_prior_output = true;
                    events.push(ParseEvent::TextDelta(cleaned));
                }
            }
            StreamState::Thinking => {
                let tail = std::mem::take(&mut self.pending);
                if !tail.is_empty() {
                    events.push(ParseEvent::ThinkingDelta(tail));
                }
                self.state = StreamState::Normal;
            }
            StreamState::InTool => {
                let buf = std::mem::take(&mut self.tool_buf);
                self.state = StreamState::Normal;
                if !buf.trim().is_empty() {
                    events.push(ParseEvent::ToolCallAborted {
                        had_prior_output: self.had_prior_output,
                    });
                }
            }
        }
        events
    }

    fn drain(&mut self, events: &mut Vec<ParseEvent>) {
        loop {
            if self.stopped {
                self.pending.clear();
                self.tool_buf.clear();
                return;
            }
            match self.state {
                StreamState::Normal => {
                    if !self.step_normal(events) {
                        return;
                    }
                }
                StreamState::Thinking => {
                    if !self.step_thinking(events) {
                        return;
                    }
                }
                StreamState::InTool => {
                    if !self.step_tool(events) {
                        return;
                    }
                }
            }
        }
    }

    fn step_normal(&mut self, events: &mut Vec<ParseEvent>) -> bool {
        enum Hit {
            Stop,
            ThinkOpen,
            ToolOpen,
            ChannelSkip,
        }

        let mut best: Option<(usize, usize, Hit)> = None;
        let consider =
            |best: &mut Option<(usize, usize, Hit)>, pos: usize, len: usize, hit: Hit| {
                if best.as_ref().is_none_or(|(bp, _, _)| pos < *bp) {
                    *best = Some((pos, len, hit));
                }
            };

        for marker in &self.profile.stop_markers {
            if !marker.is_empty()
                && let Some(pos) = self.pending.find(marker.as_str())
            {
                consider(&mut best, pos, marker.len(), Hit::Stop);
            }
        }

        match &self.profile.reply {
            ReplyForm::Plain => {}
            ReplyForm::ThinkBlock { open, .. } => {
                if self.enable_thinking
                    && !open.is_empty()
                    && let Some(pos) = self.pending.find(open.as_str())
                {
                    consider(&mut best, pos, open.len(), Hit::ThinkOpen);
                }
            }
            ReplyForm::ChannelStream {
                analysis_tag,
                final_tag,
                end_tag,
            } => {
                if let Some((pos, len, is_think)) = find_channel_header(
                    &self.pending,
                    analysis_tag,
                    final_tag,
                    end_tag,
                    self.enable_thinking,
                ) {
                    consider(
                        &mut best,
                        pos,
                        len,
                        if is_think {
                            Hit::ThinkOpen
                        } else {
                            Hit::ChannelSkip
                        },
                    );
                }
            }
        }

        let tool_open = self.profile.tool.open_marker();
        if !tool_open.is_empty()
            && let Some(pos) = self.pending.find(tool_open)
        {
            consider(&mut best, pos, tool_open.len(), Hit::ToolOpen);
        }

        if let Some((pos, len, hit)) = best {
            if pos > 0 {
                let prefix = self.pending[..pos].to_string();
                if !prefix.is_empty() {
                    self.had_prior_output = true;
                    events.push(ParseEvent::TextDelta(prefix));
                }
            }
            let rest = self.pending[pos + len..].to_string();
            self.pending.clear();
            match hit {
                Hit::Stop => {
                    self.stopped = true;
                    return false;
                }
                Hit::ThinkOpen => {
                    self.state = StreamState::Thinking;
                    self.pending = rest;
                }
                Hit::ChannelSkip => {
                    self.pending = rest;
                }
                Hit::ToolOpen => {
                    self.state = StreamState::InTool;
                    self.tool_buf = rest;
                }
            }
            return true;
        }

        let mut hold = 0usize;
        let mut markers: Vec<&str> = Vec::new();
        for m in &self.profile.stop_markers {
            if !m.is_empty() {
                markers.push(m.as_str());
            }
        }
        if !tool_open.is_empty() {
            markers.push(tool_open);
        }
        match &self.profile.reply {
            ReplyForm::Plain => {}
            ReplyForm::ThinkBlock { open, .. } => {
                if self.enable_thinking && !open.is_empty() {
                    markers.push(open.as_str());
                }
            }
            ReplyForm::ChannelStream {
                analysis_tag,
                final_tag,
                end_tag,
            } => {
                markers.push(analysis_tag.as_str());
                markers.push(final_tag.as_str());
                markers.push(end_tag.as_str());
                markers.push("<|start|>");
                markers.push(" to=");
                hold = hold.max(channel_header_holdback(&self.pending));
            }
        }
        hold = hold.max(partial_suffix_match(&self.pending, &markers));
        let emit_len = self.pending.len().saturating_sub(hold);
        if emit_len > 0 && self.pending.is_char_boundary(emit_len) {
            let chunk: String = self.pending.drain(..emit_len).collect();
            if !chunk.is_empty() {
                self.had_prior_output = true;
                events.push(ParseEvent::TextDelta(chunk));
            }
        }
        false
    }

    fn step_thinking(&mut self, events: &mut Vec<ParseEvent>) -> bool {
        let close_tag = match &self.profile.reply {
            ReplyForm::ThinkBlock { close, .. } => close.as_str(),
            ReplyForm::ChannelStream { end_tag, .. } => end_tag.as_str(),
            ReplyForm::Plain => {
                self.state = StreamState::Normal;
                return true;
            }
        };

        let mut best: Option<(usize, usize, bool)> = None;
        if !close_tag.is_empty()
            && let Some(pos) = self.pending.find(close_tag)
        {
            best = Some((pos, close_tag.len(), false));
        }
        for marker in &self.profile.stop_markers {
            if !marker.is_empty()
                && let Some(pos) = self.pending.find(marker.as_str())
                && best.is_none_or(|(bp, _, _)| pos < bp)
            {
                best = Some((pos, marker.len(), true));
            }
        }

        if let Some((pos, len, is_stop)) = best {
            if pos > 0 {
                let thought = self.pending[..pos].to_string();
                events.push(ParseEvent::ThinkingDelta(thought));
            }
            let rest = self.pending[pos + len..].to_string();
            self.pending.clear();
            if is_stop {
                self.stopped = true;
                self.state = StreamState::Normal;
                return false;
            }
            self.state = StreamState::Normal;
            self.pending = rest;
            return true;
        }

        let mut markers: Vec<&str> = Vec::with_capacity(1 + self.profile.stop_markers.len());
        if !close_tag.is_empty() {
            markers.push(close_tag);
        }
        for m in &self.profile.stop_markers {
            if !m.is_empty() {
                markers.push(m.as_str());
            }
        }
        let hold = partial_suffix_match(&self.pending, &markers);
        let emit_len = self.pending.len().saturating_sub(hold);
        if emit_len > 0 && self.pending.is_char_boundary(emit_len) {
            let chunk: String = self.pending.drain(..emit_len).collect();
            if !chunk.is_empty() {
                events.push(ParseEvent::ThinkingDelta(chunk));
            }
        }
        false
    }

    fn step_tool(&mut self, events: &mut Vec<ParseEvent>) -> bool {
        let tool_form = self.profile.tool.clone();
        match tool_form {
            ToolForm::JsonArray { close, .. } => {
                if !close.is_empty() {
                    let Some(end_pos) = find_tag_outside_json_string(&self.tool_buf, &close) else {
                        return false;
                    };
                    let payload = self.tool_buf[..end_pos].trim().to_string();
                    let rest = self.tool_buf[end_pos + close.len()..].to_string();
                    self.tool_buf.clear();
                    self.emit_json_calls(&payload, events);
                    self.state = StreamState::Normal;
                    self.pending = rest;
                    true
                } else {
                    let trimmed = self.tool_buf.trim_start();
                    if trimmed.is_empty() {
                        return false;
                    }
                    let Some(end_idx) = find_balanced_json_end(trimmed) else {
                        return false;
                    };
                    let payload = trimmed[..end_idx].to_string();
                    let rest = trimmed[end_idx..].to_string();
                    self.tool_buf.clear();
                    self.emit_json_calls(&payload, events);
                    self.state = StreamState::Normal;
                    self.pending = rest;
                    true
                }
            }
            ToolForm::TaggedJson { close, .. } => {
                let Some(end_pos) = find_tag_outside_json_string(&self.tool_buf, &close) else {
                    return false;
                };
                let payload = self.tool_buf[..end_pos].trim().to_string();
                let rest = self.tool_buf[end_pos + close.len()..].to_string();
                self.tool_buf.clear();
                self.emit_json_calls(&payload, events);
                self.state = StreamState::Normal;
                self.pending = rest;
                true
            }
            ToolForm::NamedCall {
                arg_open,
                arg_close,
                arg_encoding,
                ..
            } => {
                let trimmed = self.tool_buf.trim_start();
                if trimmed.is_empty() {
                    return false;
                }
                if arg_encoding == ToolArgEncoding::JsonObject
                    && (trimmed.starts_with('[') || trimmed.starts_with('{'))
                    && arg_open != "{"
                {
                    let Some(end_idx) = find_balanced_json_end(trimmed) else {
                        return false;
                    };
                    let payload = trimmed[..end_idx].to_string();
                    let rest = trimmed[end_idx..].to_string();
                    self.tool_buf.clear();
                    self.emit_json_calls(&payload, events);
                    self.state = StreamState::Normal;
                    self.pending = rest;
                    return true;
                }

                let Some(open_pos) = trimmed.find(arg_open.as_str()) else {
                    return false;
                };
                let name = trimmed[..open_pos].trim().to_string();
                let after_open = &trimmed[open_pos + arg_open.len()..];

                match arg_encoding {
                    ToolArgEncoding::JsonObject => {
                        let json_slice = if arg_open == "{" {
                            &trimmed[open_pos..]
                        } else {
                            after_open.trim_start()
                        };
                        if json_slice.is_empty() {
                            return false;
                        }
                        if !json_slice.starts_with('{') {
                            self.abort_tool(events);
                            return false;
                        }
                        let Some(obj_end) = find_balanced_json_end(json_slice) else {
                            return false;
                        };
                        let obj_str = json_slice[..obj_end].to_string();
                        let mut rest = json_slice[obj_end..].to_string();
                        if !arg_close.is_empty()
                            && arg_close != "}"
                            && let Some(stripped) =
                                rest.trim_start().strip_prefix(arg_close.as_str())
                        {
                            rest = stripped.to_string();
                        }
                        self.tool_buf.clear();
                        match serde_json::from_str::<Value>(&obj_str) {
                            Ok(val) => self.emit_validated_call(&name, val, None, events),
                            Err(_) => self.abort_tool(events),
                        }
                        self.state = StreamState::Normal;
                        self.pending = rest;
                        true
                    }
                    ToolArgEncoding::KeyValueCustom {
                        kv_sep,
                        pair_sep,
                        str_open,
                        str_close,
                    } => {
                        let Some(close_rel) = find_custom_delimited_close(
                            after_open, &arg_open, &arg_close, &str_open, &str_close,
                        ) else {
                            return false;
                        };
                        let body = after_open[..close_rel].to_string();
                        let rest = after_open[close_rel + arg_close.len()..].to_string();
                        self.tool_buf.clear();
                        match parse_key_value_custom(
                            &body, &kv_sep, &pair_sep, &str_open, &str_close,
                        ) {
                            Ok(val) => self.emit_validated_call(&name, val, None, events),
                            Err(_) => self.abort_tool(events),
                        }
                        self.state = StreamState::Normal;
                        self.pending = rest;
                        true
                    }
                    ToolArgEncoding::XmlParamBlocks {
                        param_open,
                        param_close,
                    } => {
                        let Some(close_rel) = after_open.find(arg_close.as_str()) else {
                            return false;
                        };
                        let body = after_open[..close_rel].to_string();
                        let rest = after_open[close_rel + arg_close.len()..].to_string();
                        self.tool_buf.clear();
                        match self.parse_xml_params(&name, &body, &param_open, &param_close) {
                            Ok(map) => {
                                self.emit_validated_call(&name, Value::Object(map), None, events)
                            }
                            Err(_) => self.abort_tool(events),
                        }
                        self.state = StreamState::Normal;
                        self.pending = rest;
                        true
                    }
                }
            }
            ToolForm::XmlTag {
                call_close,
                func_prefix,
                arg_encoding,
                ..
            } => {
                let Some(close_pos) = self.tool_buf.find(call_close.as_str()) else {
                    return false;
                };
                let body = self.tool_buf[..close_pos].to_string();
                let rest = self.tool_buf[close_pos + call_close.len()..].to_string();
                self.tool_buf.clear();
                self.parse_and_emit_xml_block(&body, &func_prefix, &arg_encoding, events);
                self.state = StreamState::Normal;
                self.pending = rest;
                true
            }
        }
    }

    fn abort_tool(&mut self, events: &mut Vec<ParseEvent>) {
        self.tool_buf.clear();
        self.state = StreamState::Normal;
        events.push(ParseEvent::ToolCallAborted {
            had_prior_output: self.had_prior_output,
        });
    }

    fn emit_validated_call(
        &mut self,
        name: &str,
        arguments: Value,
        explicit_id: Option<String>,
        events: &mut Vec<ParseEvent>,
    ) {
        if name.is_empty() {
            events.push(ParseEvent::ToolCallAborted {
                had_prior_output: self.had_prior_output,
            });
            return;
        }
        if !self.tools.is_empty() {
            let Some(def) = self.tools.iter().find(|t| t.name == name) else {
                events.push(ParseEvent::ToolCallAborted {
                    had_prior_output: self.had_prior_output,
                });
                return;
            };
            if validate_json_schema(&arguments, &def.parameters).is_err() {
                events.push(ParseEvent::ToolCallAborted {
                    had_prior_output: self.had_prior_output,
                });
                return;
            }
        }
        let index = self.next_tool_index;
        self.next_tool_index += 1;
        let id = explicit_id.unwrap_or_else(|| format!("{}{}", self.tool_id_prefix, index));
        self.had_prior_output = true;
        events.push(ParseEvent::ToolCallComplete(ParsedToolCall {
            index,
            id,
            name: name.to_string(),
            arguments,
        }));
    }

    fn emit_json_calls(&mut self, payload: &str, events: &mut Vec<ParseEvent>) {
        let Ok(val) = serde_json::from_str::<Value>(payload) else {
            events.push(ParseEvent::ToolCallAborted {
                had_prior_output: self.had_prior_output,
            });
            return;
        };
        match val {
            Value::Array(items) if !items.is_empty() => {
                for item in items {
                    self.emit_single_json_call_value(item, events);
                }
            }
            Value::Object(_) => self.emit_single_json_call_value(val, events),
            _ => events.push(ParseEvent::ToolCallAborted {
                had_prior_output: self.had_prior_output,
            }),
        }
    }

    fn emit_single_json_call_value(&mut self, val: Value, events: &mut Vec<ParseEvent>) {
        let Some(obj) = val.as_object() else {
            events.push(ParseEvent::ToolCallAborted {
                had_prior_output: self.had_prior_output,
            });
            return;
        };
        let Some(name) = obj.get("name").and_then(Value::as_str) else {
            events.push(ParseEvent::ToolCallAborted {
                had_prior_output: self.had_prior_output,
            });
            return;
        };
        let raw_args = obj
            .get("arguments")
            .cloned()
            .unwrap_or_else(|| Value::Object(Map::new()));
        let args = match raw_args {
            Value::String(s) => match serde_json::from_str::<Value>(&s) {
                Ok(parsed) => parsed,
                Err(_) => {
                    events.push(ParseEvent::ToolCallAborted {
                        had_prior_output: self.had_prior_output,
                    });
                    return;
                }
            },
            other => other,
        };
        let explicit_id = obj.get("id").and_then(Value::as_str).map(ToOwned::to_owned);
        self.emit_validated_call(name, args, explicit_id, events);
    }

    fn parse_and_emit_xml_block(
        &mut self,
        body: &str,
        func_prefix: &str,
        arg_encoding: &ToolArgEncoding,
        events: &mut Vec<ParseEvent>,
    ) {
        let trimmed = body.trim();
        if trimmed.is_empty() {
            events.push(ParseEvent::ToolCallAborted {
                had_prior_output: self.had_prior_output,
            });
            return;
        }
        if func_prefix.is_empty() {
            match arg_encoding {
                ToolArgEncoding::XmlParamBlocks {
                    param_open,
                    param_close,
                } => {
                    let (name, params_body) = match trimmed.find(param_open.as_str()) {
                        Some(pos) => (trimmed[..pos].trim(), &trimmed[pos..]),
                        None => (trimmed, ""),
                    };
                    match self.parse_xml_params(name, params_body, param_open, param_close) {
                        Ok(map) => self.emit_validated_call(name, Value::Object(map), None, events),
                        Err(_) => events.push(ParseEvent::ToolCallAborted {
                            had_prior_output: self.had_prior_output,
                        }),
                    }
                }
                ToolArgEncoding::JsonObject => self.emit_json_calls(trimmed, events),
                ToolArgEncoding::KeyValueCustom {
                    kv_sep,
                    pair_sep,
                    str_open,
                    str_close,
                } => match parse_key_value_custom(trimmed, kv_sep, pair_sep, str_open, str_close) {
                    Ok(v) => self.emit_single_json_call_value(v, events),
                    Err(_) => events.push(ParseEvent::ToolCallAborted {
                        had_prior_output: self.had_prior_output,
                    }),
                },
            }
            return;
        }

        let mut cursor = trimmed;
        let mut emitted_any = false;
        while let Some(pos) = cursor.find(func_prefix) {
            let after_pre = &cursor[pos + func_prefix.len()..];
            let (name, after_head) = if func_prefix.ends_with('"') {
                let Some((raw_name, rest)) = after_pre.split_once('"') else {
                    events.push(ParseEvent::ToolCallAborted {
                        had_prior_output: self.had_prior_output,
                    });
                    return;
                };
                let Some((_, after_gt)) = rest.split_once('>') else {
                    events.push(ParseEvent::ToolCallAborted {
                        had_prior_output: self.had_prior_output,
                    });
                    return;
                };
                (unescape_xml_attr(raw_name), after_gt)
            } else {
                let Some((raw_name, after_gt)) = after_pre.split_once('>') else {
                    events.push(ParseEvent::ToolCallAborted {
                        had_prior_output: self.had_prior_output,
                    });
                    return;
                };
                (raw_name.trim().to_string(), after_gt)
            };

            let close_tag = derive_xml_close_tag(func_prefix);
            let (inv_body, next_cursor) = if let Some(ref ct) = close_tag
                && let Some(end_pos) = after_head.find(ct.as_str())
            {
                (&after_head[..end_pos], &after_head[end_pos + ct.len()..])
            } else if let Some(next_pos) = after_head.find(func_prefix) {
                (&after_head[..next_pos], &after_head[next_pos..])
            } else {
                (after_head, "")
            };

            emitted_any = true;
            match arg_encoding {
                ToolArgEncoding::XmlParamBlocks {
                    param_open,
                    param_close,
                } => match self.parse_xml_params(&name, inv_body, param_open, param_close) {
                    Ok(map) => self.emit_validated_call(&name, Value::Object(map), None, events),
                    Err(_) => events.push(ParseEvent::ToolCallAborted {
                        had_prior_output: self.had_prior_output,
                    }),
                },
                ToolArgEncoding::JsonObject => match serde_json::from_str::<Value>(inv_body.trim())
                {
                    Ok(v) => self.emit_validated_call(&name, v, None, events),
                    Err(_) => events.push(ParseEvent::ToolCallAborted {
                        had_prior_output: self.had_prior_output,
                    }),
                },
                ToolArgEncoding::KeyValueCustom {
                    kv_sep,
                    pair_sep,
                    str_open,
                    str_close,
                } => {
                    match parse_key_value_custom(inv_body, kv_sep, pair_sep, str_open, str_close) {
                        Ok(v) => self.emit_validated_call(&name, v, None, events),
                        Err(_) => events.push(ParseEvent::ToolCallAborted {
                            had_prior_output: self.had_prior_output,
                        }),
                    }
                }
            }
            cursor = next_cursor;
        }

        if !emitted_any {
            events.push(ParseEvent::ToolCallAborted {
                had_prior_output: self.had_prior_output,
            });
        }
    }

    fn parse_xml_params(
        &self,
        func_name: &str,
        body: &str,
        param_open: &str,
        param_close: &str,
    ) -> Result<Map<String, Value>, String> {
        let is_dsml = param_open.contains("\u{ff5c}DSML\u{ff5c}");
        let mut map = Map::new();
        let mut cursor = body.trim();
        while !cursor.is_empty() {
            let Some(pos) = cursor.find(param_open) else {
                if cursor.trim().is_empty() {
                    break;
                }
                return Err("unexpected trailing content in xml params".to_string());
            };
            let after_open = &cursor[pos + param_open.len()..];
            let (key, string_attr, val_start) =
                if param_open == "<arg_key>" && param_close == "</arg_value>" {
                    let Some((k, after_k)) = after_open.split_once("</arg_key>") else {
                        return Err("missing </arg_key>".to_string());
                    };
                    let after_k_trim = after_k.trim_start();
                    let Some(val_rest) = after_k_trim.strip_prefix("<arg_value>") else {
                        return Err("missing <arg_value>".to_string());
                    };
                    (k.trim().to_string(), None, val_rest)
                } else if param_open.ends_with('"') {
                    let Some((raw_k, rest)) = after_open.split_once('"') else {
                        return Err("unclosed parameter name quote".to_string());
                    };
                    let Some((attrs, after_gt)) = rest.split_once('>') else {
                        return Err("unclosed parameter open tag".to_string());
                    };
                    let str_attr = if attrs.contains("string=\"true\"") {
                        Some(true)
                    } else if attrs.contains("string=\"false\"") {
                        Some(false)
                    } else {
                        None
                    };
                    (unescape_xml_attr(raw_k), str_attr, after_gt)
                } else {
                    let Some((raw_k, after_gt)) = after_open.split_once('>') else {
                        return Err("unclosed parameter open tag".to_string());
                    };
                    (raw_k.trim().to_string(), None, after_gt)
                };

            let Some((raw_val, after_close)) = val_start.split_once(param_close) else {
                return Err("missing parameter close tag".to_string());
            };
            let expected_type = self
                .tools
                .iter()
                .find(|t| t.name == func_name)
                .and_then(|t| t.parameters.get("properties"))
                .and_then(|p| p.get(&key))
                .and_then(|s| s.get("type"))
                .and_then(Value::as_str);

            let parsed_val = if is_dsml {
                let unescaped = unescape_dsml_param_value(raw_val, param_close);
                match string_attr {
                    Some(true) => Value::String(unescaped),
                    Some(false) => serde_json::from_str::<Value>(unescaped.trim())
                        .unwrap_or_else(|_| Value::String(unescaped)),
                    None => {
                        if expected_type == Some("string") {
                            Value::String(unescaped)
                        } else {
                            serde_json::from_str::<Value>(unescaped.trim())
                                .unwrap_or_else(|_| Value::String(unescaped))
                        }
                    }
                }
            } else {
                let val_trimmed = strip_single_edge_newlines(raw_val);
                if string_attr == Some(true) || expected_type == Some("string") {
                    Value::String(val_trimmed.to_string())
                } else if let Ok(v) = serde_json::from_str::<Value>(val_trimmed.trim()) {
                    v
                } else {
                    Value::String(val_trimmed.to_string())
                }
            };
            map.insert(key, parsed_val);
            cursor = after_close.trim();
        }
        Ok(map)
    }
}

pub fn unescape_dsml_param_value(value: &str, param_close: &str) -> String {
    let tail = param_close.strip_prefix('<').unwrap_or(param_close);
    if tail.is_empty() {
        return value.to_string();
    }
    let needle = format!("lt;{tail}");
    if !value.contains(&needle) {
        return value.to_string();
    }
    let bytes = value.as_bytes();
    let mut out = String::with_capacity(value.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'&' {
            let mut j = i + 1;
            let mut amp_count = 0usize;
            while j + 4 <= bytes.len() && &bytes[j..j + 4] == b"amp;" {
                amp_count += 1;
                j += 4;
            }
            if value[j..].starts_with(&needle) {
                if amp_count == 0 {
                    out.push('<');
                } else {
                    out.push('&');
                    for _ in 0..(amp_count - 1) {
                        out.push_str("amp;");
                    }
                    out.push_str("lt;");
                }
                out.push_str(tail);
                i = j + needle.len();
                continue;
            }
        }
        let ch = value[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn derive_xml_close_tag(func_prefix: &str) -> Option<String> {
    let rest = func_prefix.strip_prefix('<')?;
    if let Some(after_dsml) = rest.strip_prefix("\u{ff5c}DSML\u{ff5c} ") {
        let word: String = after_dsml
            .chars()
            .take_while(|&c| !c.is_whitespace() && c != '=' && c != '>')
            .collect();
        return if word.is_empty() {
            None
        } else {
            Some(format!("</\u{ff5c}DSML\u{ff5c} {word}>"))
        };
    }
    let tag_name: String = rest
        .chars()
        .take_while(|&c| !c.is_whitespace() && c != '=' && c != '>')
        .collect();
    if tag_name.is_empty() {
        None
    } else {
        Some(format!("</{tag_name}>"))
    }
}

fn unescape_xml_attr(s: &str) -> String {
    s.replace("&quot;", "\"")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

fn strip_single_edge_newlines(s: &str) -> &str {
    let s = s.strip_prefix('\n').unwrap_or(s);
    s.strip_suffix('\n').unwrap_or(s)
}

fn find_channel_header(
    buf: &str,
    analysis_tag: &str,
    final_tag: &str,
    end_tag: &str,
    enable_thinking: bool,
) -> Option<(usize, usize, bool)> {
    let mut best: Option<(usize, usize, bool)> = None;
    let consider =
        |best: &mut Option<(usize, usize, bool)>, pos: usize, len: usize, think: bool| {
            if best.is_none_or(|(bp, _, _)| pos < bp) {
                *best = Some((pos, len, think));
            }
        };

    if !end_tag.is_empty()
        && let Some(pos) = buf.find(end_tag)
    {
        consider(&mut best, pos, end_tag.len(), false);
    }

    if let Some(pos) = buf.find("<|start|>")
        && let Some(msg_rel) = buf[pos..].find("<|message|>")
    {
        let end = pos + msg_rel + "<|message|>".len();
        let header = &buf[pos..end];
        let is_think = enable_thinking && header.ends_with(analysis_tag);
        consider(&mut best, pos, end - pos, is_think);
    }

    if !analysis_tag.is_empty()
        && let Some(pos) = buf.find(analysis_tag)
    {
        consider(&mut best, pos, analysis_tag.len(), enable_thinking);
    }

    if !final_tag.is_empty()
        && let Some(pos) = buf.find(final_tag)
    {
        consider(&mut best, pos, final_tag.len(), false);
    }

    if let Some(to_pos) = buf.find(" to=")
        && let Some(msg_rel) = buf[to_pos..].find("<|message|>")
    {
        let span = &buf[to_pos..to_pos + msg_rel];
        if !span.contains('\n') && span.len() <= 128 {
            let full_len = msg_rel + "<|message|>".len();
            let full = &buf[to_pos..to_pos + full_len];
            let is_think = enable_thinking && full == analysis_tag;
            consider(&mut best, to_pos, full_len, is_think);
        }
    }

    best
}

fn channel_header_holdback(buf: &str) -> usize {
    let mut hold = 0usize;
    if let Some(pos) = buf.rfind("<|start|>") {
        let tail = &buf[pos..];
        if !tail.contains("<|message|>") && tail.len() <= 160 {
            hold = hold.max(tail.len());
        }
    }
    if let Some(pos) = buf.rfind(" to=") {
        let tail = &buf[pos..];
        if !tail.contains("<|message|>") && !tail.contains('\n') && tail.len() <= 128 {
            hold = hold.max(tail.len());
        }
    }
    hold
}

fn strip_trailing_channel_orphan(reply: &ReplyForm, tail: &str) -> String {
    if !matches!(reply, ReplyForm::ChannelStream { .. }) {
        return tail.to_string();
    }
    let trimmed = tail.trim();
    if trimmed.is_empty()
        || trimmed.starts_with("<|start|>")
        || trimmed.starts_with("to=")
        || "<|start|>assistant".starts_with(trimmed)
    {
        return String::new();
    }
    tail.to_string()
}

fn partial_suffix_match(text: &str, tags: &[&str]) -> usize {
    let mut longest = 0usize;
    for &tag in tags {
        if tag.len() < 2 {
            continue;
        }
        let max_len = text.len().min(tag.len() - 1);
        for len in (1..=max_len).rev() {
            if len <= longest {
                break;
            }
            let start = text.len() - len;
            if text.is_char_boundary(start)
                && tag.is_char_boundary(len)
                && text[start..] == tag[..len]
            {
                longest = len;
                break;
            }
        }
    }
    longest
}

fn find_tag_outside_json_string(s: &str, close_tag: &str) -> Option<usize> {
    if close_tag.is_empty() {
        return None;
    }
    let bytes = s.as_bytes();
    let tag_bytes = close_tag.as_bytes();
    let mut in_string = false;
    let mut escape = false;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if in_string {
            if escape {
                escape = false;
            } else if b == b'\\' {
                escape = true;
            } else if b == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        if b == b'"' {
            in_string = true;
            i += 1;
            continue;
        }
        if i + tag_bytes.len() <= bytes.len() && &bytes[i..i + tag_bytes.len()] == tag_bytes {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn find_balanced_json_end(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let (open_ch, close_ch) = match bytes.first().copied() {
        Some(b'{') => (b'{', b'}'),
        Some(b'[') => (b'[', b']'),
        _ => return None,
    };
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escape = false;
    for (i, &b) in bytes.iter().enumerate() {
        if in_string {
            if escape {
                escape = false;
            } else if b == b'\\' {
                escape = true;
            } else if b == b'"' {
                in_string = false;
            }
            continue;
        }
        if b == b'"' {
            in_string = true;
        } else if b == open_ch {
            depth += 1;
        } else if b == close_ch {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return Some(i + 1);
            }
        }
    }
    None
}

fn find_custom_delimited_close(
    s: &str,
    arg_open: &str,
    arg_close: &str,
    str_open: &str,
    str_close: &str,
) -> Option<usize> {
    if arg_close.is_empty() {
        return None;
    }
    let bytes = s.as_bytes();
    let open_b = arg_open.as_bytes();
    let close_b = arg_close.as_bytes();
    let sopen_b = str_open.as_bytes();
    let sclose_b = str_close.as_bytes();

    let mut depth = 1usize;
    let mut in_custom_str = false;
    let mut in_std_str = false;
    let mut escape = false;
    let mut i = 0usize;
    while i < bytes.len() {
        if in_custom_str {
            if !sclose_b.is_empty()
                && i + sclose_b.len() <= bytes.len()
                && &bytes[i..i + sclose_b.len()] == sclose_b
            {
                in_custom_str = false;
                i += sclose_b.len();
                continue;
            }
            i += 1;
            continue;
        }
        if in_std_str {
            if escape {
                escape = false;
            } else if bytes[i] == b'\\' {
                escape = true;
            } else if bytes[i] == b'"' {
                in_std_str = false;
            }
            i += 1;
            continue;
        }
        if !sopen_b.is_empty()
            && i + sopen_b.len() <= bytes.len()
            && &bytes[i..i + sopen_b.len()] == sopen_b
        {
            in_custom_str = true;
            i += sopen_b.len();
            continue;
        }
        if bytes[i] == b'"' {
            in_std_str = true;
            i += 1;
            continue;
        }
        if !open_b.is_empty()
            && open_b != close_b
            && i + open_b.len() <= bytes.len()
            && &bytes[i..i + open_b.len()] == open_b
        {
            depth += 1;
            i += open_b.len();
            continue;
        }
        if i + close_b.len() <= bytes.len() && &bytes[i..i + close_b.len()] == close_b {
            depth -= 1;
            if depth == 0 {
                return Some(i);
            }
            i += close_b.len();
            continue;
        }
        i += 1;
    }
    None
}

fn parse_key_value_custom(
    input: &str,
    kv_sep: &str,
    pair_sep: &str,
    str_open: &str,
    str_close: &str,
) -> Result<Value, String> {
    let mut parser = KvCustomParser {
        s: input,
        pos: 0,
        kv_sep,
        pair_sep,
        str_open,
        str_close,
    };
    let map = parser.parse_object_body(None)?;
    Ok(Value::Object(map))
}

struct KvCustomParser<'a> {
    s: &'a str,
    pos: usize,
    kv_sep: &'a str,
    pair_sep: &'a str,
    str_open: &'a str,
    str_close: &'a str,
}

impl<'a> KvCustomParser<'a> {
    fn rest(&self) -> &'a str {
        &self.s[self.pos..]
    }

    fn skip_ws(&mut self) {
        while let Some(ch) = self.rest().chars().next() {
            if ch.is_whitespace() {
                self.pos += ch.len_utf8();
            } else {
                break;
            }
        }
    }

    fn consume_prefix(&mut self, lit: &str) -> bool {
        if !lit.is_empty() && self.rest().starts_with(lit) {
            self.pos += lit.len();
            true
        } else {
            false
        }
    }

    fn parse_custom_string(&mut self) -> Result<String, String> {
        if !self.consume_prefix(self.str_open) {
            return Err("expected custom string open".to_string());
        }
        let Some(end) = self.rest().find(self.str_close) else {
            return Err("unclosed custom string".to_string());
        };
        let out = self.rest()[..end].to_string();
        self.pos += end + self.str_close.len();
        Ok(out)
    }

    fn parse_std_json_string(&mut self) -> Result<String, String> {
        let rest = self.rest();
        let bytes = rest.as_bytes();
        if bytes.first() != Some(&b'"') {
            return Err("expected quote".to_string());
        }
        let mut esc = false;
        for (i, &b) in bytes.iter().enumerate().skip(1) {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                let raw = &rest[..=i];
                let parsed: String =
                    serde_json::from_str(raw).map_err(|e| format!("bad json string: {e}"))?;
                self.pos += i + 1;
                return Ok(parsed);
            }
        }
        Err("unclosed json string".to_string())
    }

    fn parse_key(&mut self) -> Result<String, String> {
        self.skip_ws();
        if !self.str_open.is_empty() && self.rest().starts_with(self.str_open) {
            return self.parse_custom_string();
        }
        if self.rest().starts_with('"') {
            return self.parse_std_json_string();
        }
        let Some(sep_pos) = self.rest().find(self.kv_sep) else {
            return Err("missing kv_sep after key".to_string());
        };
        let key = self.rest()[..sep_pos].trim().to_string();
        if key.is_empty() {
            return Err("empty key".to_string());
        }
        self.pos += sep_pos;
        Ok(key)
    }

    fn parse_object_body(&mut self, end_char: Option<char>) -> Result<Map<String, Value>, String> {
        let mut map = Map::new();
        loop {
            self.skip_ws();
            if self.rest().is_empty() {
                if end_char.is_some() {
                    return Err("unclosed nested object".to_string());
                }
                break;
            }
            if let Some(ec) = end_char
                && self.rest().starts_with(ec)
            {
                self.pos += ec.len_utf8();
                break;
            }
            let key = self.parse_key()?;
            self.skip_ws();
            if !self.consume_prefix(self.kv_sep) {
                return Err("expected kv_sep".to_string());
            }
            let val = self.parse_value(end_char)?;
            map.insert(key, val);
            self.skip_ws();
            if self.consume_prefix(self.pair_sep) {
                continue;
            }
            if let Some(ec) = end_char {
                if self.rest().starts_with(ec) {
                    self.pos += ec.len_utf8();
                    break;
                }
                return Err("expected pair_sep or closing brace".to_string());
            }
            if self.rest().is_empty() {
                break;
            }
            return Err("unexpected trailing tokens in custom object".to_string());
        }
        Ok(map)
    }

    fn parse_array(&mut self) -> Result<Value, String> {
        if !self.consume_prefix("[") {
            return Err("expected '['".to_string());
        }
        let mut items = Vec::new();
        loop {
            self.skip_ws();
            if self.consume_prefix("]") {
                break;
            }
            if self.rest().is_empty() {
                return Err("unclosed array".to_string());
            }
            let v = self.parse_value(Some(']'))?;
            items.push(v);
            self.skip_ws();
            if self.consume_prefix(self.pair_sep) {
                continue;
            }
            if self.consume_prefix("]") {
                break;
            }
            return Err("expected pair_sep or ']'".to_string());
        }
        Ok(Value::Array(items))
    }

    fn parse_value(&mut self, end_char: Option<char>) -> Result<Value, String> {
        self.skip_ws();
        if !self.str_open.is_empty() && self.rest().starts_with(self.str_open) {
            return Ok(Value::String(self.parse_custom_string()?));
        }
        if self.rest().starts_with('"') {
            return Ok(Value::String(self.parse_std_json_string()?));
        }
        if self.consume_prefix("{") {
            return Ok(Value::Object(self.parse_object_body(Some('}'))?));
        }
        if self.rest().starts_with('[') {
            return self.parse_array();
        }
        let rest = self.rest();
        let mut end = rest.len();
        if !self.pair_sep.is_empty()
            && let Some(p) = rest.find(self.pair_sep)
        {
            end = end.min(p);
        }
        if let Some(ec) = end_char
            && let Some(p) = rest.find(ec)
        {
            end = end.min(p);
        }
        let raw = rest[..end].trim();
        self.pos += end;
        if raw.is_empty() {
            return Err("empty scalar value".to_string());
        }
        if let Ok(v) = serde_json::from_str::<Value>(raw) {
            Ok(v)
        } else {
            Ok(Value::String(raw.to_string()))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn weather_tool() -> ToolDefinition {
        ToolDefinition {
            name: "get_weather".to_string(),
            description: Some("Get weather".to_string()),
            parameters: json!({
                "type": "object",
                "properties": {
                    "city": { "type": "string" },
                    "days": { "type": "integer" },
                    "unit": { "type": "string" },
                    "meta": { "type": "object" },
                    "tags": { "type": "array" }
                },
                "required": ["city"]
            }),
        }
    }

    fn run_chunked_bytes(
        profile: &DialectProfile,
        tools: &[ToolDefinition],
        input: &str,
        chunk_bytes: usize,
    ) -> (String, String, Vec<ParsedToolCall>, bool) {
        let mut p = ProfileStreamParser::new(profile.clone(), tools.to_vec());
        let mut events = Vec::new();
        for chunk in input.as_bytes().chunks(chunk_bytes.max(1)) {
            events.extend(p.feed_bytes(chunk));
        }
        events.extend(p.finish());
        let mut think = String::new();
        let mut text = String::new();
        let mut calls = Vec::new();
        let mut aborted = false;
        for ev in events {
            match ev {
                ParseEvent::ThinkingDelta(s) => think.push_str(&s),
                ParseEvent::TextDelta(s) => text.push_str(&s),
                ParseEvent::ToolCallComplete(c) => calls.push(c),
                ParseEvent::ToolCallAborted { .. } => aborted = true,
                ParseEvent::ToolCallStart { .. } | ParseEvent::ToolCallArgsDelta { .. } => {}
            }
        }
        (think, text, calls, aborted)
    }

    #[test]
    fn all_ten_plus_profiles_stream_byte_by_byte_and_chunked() {
        let tools = vec![weather_tool()];
        let mut hy4_vocab = BTreeMap::new();
        hy4_vocab.insert("<|tool_call_begin_v7|>".to_string(), 90001u32);
        hy4_vocab.insert("<|tool_call_end_v7|>".to_string(), 90002u32);
        hy4_vocab.insert("<|thought_begin_v7|>".to_string(), 90003u32);
        hy4_vocab.insert("<|thought_end_v7|>".to_string(), 90004u32);

        let hy4_profile = DialectProfile::hy4(&hy4_vocab);
        assert_eq!(
            hy4_profile.tool_trigger.as_ref().unwrap().token_text,
            "<|tool_call_begin_v7|>"
        );
        assert_eq!(
            hy4_profile.tool_trigger.as_ref().unwrap().token_id,
            Some(90001)
        );
        assert_eq!(
            hy4_profile.think_trigger.as_ref().unwrap().token_text,
            "<|thought_begin_v7|>"
        );

        let closure_hy4 = DialectProfile::hy4(&|tok: &str| {
            if tok == "<|tool_call_begin_3|>" {
                Some(777)
            } else {
                None
            }
        });
        assert_eq!(
            closure_hy4.tool_trigger.as_ref().unwrap().token_text,
            "<|tool_call_begin_3|>"
        );
        assert_eq!(
            closure_hy4.tool_trigger.as_ref().unwrap().token_id,
            Some(777)
        );

        let cases: Vec<(DialectProfile, String, &str, &str, Value)> = vec![
            (
                DialectProfile::mistral_tekken(&NoVocab),
                "[THINK]check[/THINK]Hi [TOOL_CALLS]get_weather[ARGS]{\"city\":\"Paris\",\"days\":2}</s>ignored".to_string(),
                "check",
                "Hi ",
                json!({"city": "Paris", "days": 2}),
            ),
            (
                DialectProfile::qwen_json(&NoVocab),
                "<think>plan</think>Ok<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Oslo\",\"days\":3}}</tool_call><|im_end|>tail".to_string(),
                "plan",
                "Ok",
                json!({"city": "Oslo", "days": 3}),
            ),
            (
                DialectProfile::qwen_xml(&NoVocab),
                "<think>xml</think>Go<tool_call><function=get_weather><parameter=city>Rome</parameter><parameter=days>4</parameter></function></tool_call><|im_end|>".to_string(),
                "xml",
                "Go",
                json!({"city": "Rome", "days": 4}),
            ),
            (
                DialectProfile::muse_glimmer(&NoVocab),
                " to=self<|message|>plan<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls><atem:invoke name=\"get_weather\"><atem:parameter name=\"city\">Lyon</atem:parameter><atem:parameter name=\"days\">5</atem:parameter></atem:invoke></atem:function_calls><|eom|><|start|>assistant to=user<|message|>Done<|eot|>".to_string(),
                "plan",
                "Done",
                json!({"city": "Lyon", "days": 5}),
            ),
            (
                DialectProfile::llama_json(&NoVocab),
                "<think>l3</think>Sure<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Bern\"}}</tool_call><|eot_id|>".to_string(),
                "l3",
                "Sure",
                json!({"city": "Bern"}),
            ),
            (
                DialectProfile::deepseek_dsml(&NoVocab),
                "<think>ds</think>Wait<\u{ff5c}DSML\u{ff5c}function_calls><\u{ff5c}DSML\u{ff5c}invoke name=\"get_weather\"><\u{ff5c}DSML\u{ff5c}parameter name=\"city\" string=\"true\">Tokyo</\u{ff5c}DSML\u{ff5c}parameter><\u{ff5c}DSML\u{ff5c}parameter name=\"days\" string=\"false\">7</\u{ff5c}DSML\u{ff5c}parameter></\u{ff5c}DSML\u{ff5c}invoke></\u{ff5c}DSML\u{ff5c}function_calls><\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}>".to_string(),
                "ds",
                "Wait",
                json!({"city": "Tokyo", "days": 7}),
            ),
            (
                DialectProfile::gemma4(&NoVocab),
                "<|thought|>g4<|/thought|>Calling call:get_weather{city:<|\"|>New York, {NY}<|\"|>,days:2,meta:{src:<|\"|>gps<|\"|>},tags:[<|\"|>now<|\"|>,1]}<|turn|>".to_string(),
                "g4",
                "Calling ",
                json!({"city": "New York, {NY}", "days": 2, "meta": {"src": "gps"}, "tags": ["now", 1]}),
            ),
            (
                DialectProfile::inkling2(&NoVocab),
                "<think>ink</think>Arr<|tool_calls|>[{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Prague\"}}]<|/tool_calls|><|eot|>".to_string(),
                "ink",
                "Arr",
                json!({"city": "Prague"}),
            ),
            (
                hy4_profile,
                "<|thought_begin_v7|>dyn<|thought_end_v7|>Hy<|tool_call_begin_v7|>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Seoul\"}}<|tool_call_end_v7|><|eos|>".to_string(),
                "dyn",
                "Hy",
                json!({"city": "Seoul"}),
            ),
            (
                DialectProfile::ernie55(&NoVocab),
                "<think>ern</think>Ans<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Wuhan\"}}</tool_call><|end_of_sentence|>".to_string(),
                "ern",
                "Ans",
                json!({"city": "Wuhan"}),
            ),
            (
                DialectProfile::glm53(&NoVocab),
                "<think>glm</think>Run<tool_call>get_weather<arg_key>city</arg_key><arg_value>Vienna</arg_value><arg_key>days</arg_key><arg_value>6</arg_value></tool_call><|user|>".to_string(),
                "glm",
                "Run",
                json!({"city": "Vienna", "days": 6}),
            ),
        ];

        for (profile, stream, exp_think, exp_text, exp_args) in cases {
            for chunk_size in [1usize, 2, 3, 7, 17, stream.len()] {
                let (think, text, calls, aborted) =
                    run_chunked_bytes(&profile, &tools, &stream, chunk_size);
                assert!(
                    !aborted,
                    "unexpected abort on {} chunk={chunk_size}",
                    profile.name
                );
                assert_eq!(
                    think, exp_think,
                    "think mismatch on {} chunk={chunk_size}",
                    profile.name
                );
                assert_eq!(
                    text, exp_text,
                    "text mismatch on {} chunk={chunk_size}",
                    profile.name
                );
                assert_eq!(
                    calls.len(),
                    1,
                    "calls len on {} chunk={chunk_size}",
                    profile.name
                );
                assert_eq!(calls[0].name, "get_weather");
                assert_eq!(
                    calls[0].arguments, exp_args,
                    "args mismatch on {} chunk={chunk_size}",
                    profile.name
                );
            }
        }
    }

    #[test]
    fn deepseek_dsml_multi_invoke_and_mistral_json_array_and_from_name() {
        let tools = vec![weather_tool()];
        let ds = DialectProfile::from_name("deepseek_v4", &NoVocab).unwrap();
        let multi = "<\u{ff5c}DSML\u{ff5c}function_calls><\u{ff5c}DSML\u{ff5c}invoke name=\"get_weather\"><\u{ff5c}DSML\u{ff5c}parameter name=\"city\" string=\"true\">Paris</\u{ff5c}DSML\u{ff5c}parameter></\u{ff5c}DSML\u{ff5c}invoke><\u{ff5c}DSML\u{ff5c}invoke name=\"get_weather\"><\u{ff5c}DSML\u{ff5c}parameter name=\"city\" string=\"true\">Berlin</\u{ff5c}DSML\u{ff5c}parameter></\u{ff5c}DSML\u{ff5c}invoke></\u{ff5c}DSML\u{ff5c}function_calls>";
        let (_, _, calls, aborted) = run_chunked_bytes(&ds, &tools, multi, 1);
        assert!(!aborted);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].arguments["city"], "Paris");
        assert_eq!(calls[1].arguments["city"], "Berlin");

        let m = DialectProfile::for_dialect(ChatDialect::MistralTekken, &NoVocab);
        let arr = "[TOOL_CALLS][{\"name\":\"get_weather\",\"arguments\":{\"city\":\"A\"}},{\"name\":\"get_weather\",\"arguments\":{\"city\":\"B\"}}]";
        let (_, _, mcalls, maborted) = run_chunked_bytes(&m, &tools, arr, 2);
        assert!(!maborted);
        assert_eq!(mcalls.len(), 2);
        assert_eq!(mcalls[0].arguments["city"], "A");
        assert_eq!(mcalls[1].arguments["city"], "B");
    }
}
