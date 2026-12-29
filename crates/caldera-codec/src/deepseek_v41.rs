use crate::dialect::{ChatDialect, ChatRenderRequest, ChatRole, ToolCall, ToolDefinition};
use crate::hf::HfTokEnv;
use crate::profile::{DialectProfile, VocabLookup};
use crate::vision::{ChatContentPart, ImageAttachment, PendingImageEntry, probe_image_dimensions};
use crate::{ChatCodec, CodecError, EncodedChat};
use caldera_formats::GgufFile;
use llguidance::toktrie::{TokEnv, TokTrie};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::sync::Arc;
use tokenizers::decoders::{ByteLevelDecoder, Decoder};
use tokenizers::models::bpe::{BPE, BpeConfig};
use tokenizers::pipeline::{Model, Normalizer, PostProcessor, PreTokenizer};
use tokenizers::pre_tokenizers::{Sequence, Split, SplitPattern};
use tokenizers::vocab::{AddedToken, AddedVocabulary};
use tokenizers::{
    DecodeOptions, DecodeStream, EncodeOptions, RegexPattern, RegexSyntax, SplitDelimiterBehavior,
    Tokenizer,
};

pub const DS41_BOS: &str = "<\u{ff5c}begin\u{2581}of\u{2581}sentence\u{ff5c}>";
pub const DS41_EOS: &str = "<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}>";
pub const DS41_PAD: &str = "<\u{ff5c}\u{2581}pad\u{2581}\u{ff5c}>";
pub const DS41_SYSTEM: &str = "<\u{ff5c}System\u{ff5c}>";
pub const DS41_USER: &str = "<\u{ff5c}User\u{ff5c}>";
pub const DS41_ASSISTANT: &str = "<\u{ff5c}Assistant\u{ff5c}>";
pub const DS41_LATEST_REMINDER: &str = "<\u{ff5c}latest_reminder\u{ff5c}>";
pub const DS41_IMAGE_PLACEHOLDER: &str = "<\u{ff5c}deepseek_image\u{ff5c}>";
pub const DS41_THINK_OPEN: &str = "<think>";
pub const DS41_THINK_CLOSE: &str = "</think>";
pub const DS41_DSML_TOKEN: &str = "\u{ff5c}DSML\u{ff5c}";
pub const DS41_CALLS_OPEN: &str = "<\u{ff5c}DSML\u{ff5c} calls>";
pub const DS41_CALLS_CLOSE: &str = "</\u{ff5c}DSML\u{ff5c} calls>";
pub const DS41_INVOKE_OPEN_PREFIX: &str = "<\u{ff5c}DSML\u{ff5c} invoke name=\"";
pub const DS41_INVOKE_CLOSE: &str = "</\u{ff5c}DSML\u{ff5c} invoke>";
pub const DS41_PARAM_OPEN_PREFIX: &str = "<\u{ff5c}DSML\u{ff5c} parameter name=\"";
pub const DS41_PARAM_CLOSE: &str = "</\u{ff5c}DSML\u{ff5c} parameter>";

pub const DS41_DEFAULT_REASONING_BUDGET: u8 = 75;

pub const DS41_GROUNDING_TOKENS: [&str; 8] = [
    "<\u{ff5c}/polygon\u{ff5c}>",
    "<\u{ff5c}polygon\u{ff5c}>",
    "<\u{ff5c}/point\u{ff5c}>",
    "<\u{ff5c}point\u{ff5c}>",
    "<\u{ff5c}/box\u{ff5c}>",
    "<\u{ff5c}box\u{ff5c}>",
    "<\u{ff5c}/ref\u{ff5c}>",
    "<\u{ff5c}ref\u{ff5c}>",
];

pub const DS41_PRE_PAT_DIGITS: &str = r"\p{N}{1,3}";
pub const DS41_PRE_PAT_CJK: &str = "[\u{4E00}-\u{9FA5}\u{3040}-\u{309F}\u{30A0}-\u{30FF}]+";
pub const DS41_PRE_PAT_MAIN: &str = concat!(
    r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^"##,
    "\r\n",
    r##"\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+["##,
    "\r\n",
    r##"]*|\s*["##,
    "\r\n",
    r##"]+|\s+(?!\S)|\s+"##,
);

const KNOWN_SPECIAL_TOKENS: [&str; 18] = [
    DS41_BOS,
    DS41_EOS,
    DS41_PAD,
    DS41_SYSTEM,
    DS41_USER,
    DS41_ASSISTANT,
    DS41_LATEST_REMINDER,
    DS41_IMAGE_PLACEHOLDER,
    DS41_THINK_OPEN,
    DS41_THINK_CLOSE,
    DS41_DSML_TOKEN,
    DS41_GROUNDING_TOKENS[0],
    DS41_GROUNDING_TOKENS[1],
    DS41_GROUNDING_TOKENS[2],
    DS41_GROUNDING_TOKENS[3],
    DS41_GROUNDING_TOKENS[4],
    DS41_GROUNDING_TOKENS[5],
    DS41_GROUNDING_TOKENS[6],
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeepSeekV41ReasoningEffort {
    Disabled,
    Budget(u8),
}

pub fn parse_deepseek_v41_reasoning_effort(
    raw: &str,
) -> Result<DeepSeekV41ReasoningEffort, CodecError> {
    let trimmed = raw.trim().to_ascii_lowercase();
    match trimmed.as_str() {
        "none" | "off" | "disabled" | "false" | "0" => Ok(DeepSeekV41ReasoningEffort::Disabled),
        "minimal" | "low" => Ok(DeepSeekV41ReasoningEffort::Budget(50)),
        "medium" => Ok(DeepSeekV41ReasoningEffort::Budget(62)),
        "high" | "xhigh" => Ok(DeepSeekV41ReasoningEffort::Budget(75)),
        "max" | "maximum" => Ok(DeepSeekV41ReasoningEffort::Budget(100)),
        s if !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()) => {
            let n: u32 = s.parse().map_err(|_| {
                CodecError::Template(format!("invalid deepseek41 reasoning effort '{raw}'"))
            })?;
            if n == 0 {
                Ok(DeepSeekV41ReasoningEffort::Disabled)
            } else if n <= 100 {
                Ok(DeepSeekV41ReasoningEffort::Budget(n as u8))
            } else {
                Err(CodecError::Template(format!(
                    "deepseek41 reasoning effort {n} out of range 0..=100"
                )))
            }
        }
        _ => Err(CodecError::Template(format!(
            "unknown deepseek41 reasoning effort '{raw}': expected none, low, medium, high, xhigh, max, or 0..=100"
        ))),
    }
}

pub fn format_deepseek_v41_reasoning_effort_header(budget: u8) -> String {
    format!(
        "Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
    )
}

pub fn build_deepseek_v41_pre_tokenizer() -> Result<PreTokenizer, CodecError> {
    let mut splits = Vec::with_capacity(3);
    for pat in [DS41_PRE_PAT_DIGITS, DS41_PRE_PAT_CJK, DS41_PRE_PAT_MAIN] {
        let split = Split::new(
            SplitPattern::Regex(RegexPattern::new(pat.to_string(), RegexSyntax::FancyRegex)),
            SplitDelimiterBehavior::Isolated,
            false,
        )
        .map_err(|e| CodecError::Tokenizer(e.to_string()))?;
        splits.push(PreTokenizer::Split(split));
    }
    Ok(PreTokenizer::Sequence(Sequence::new(splits)))
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DeepSeekV41RenderedPrompt {
    pub text: String,
    pub special_spans: Vec<(usize, usize)>,
}

impl DeepSeekV41RenderedPrompt {
    fn new() -> Self {
        Self {
            text: String::new(),
            special_spans: Vec::new(),
        }
    }

    fn push_plain(&mut self, s: &str) {
        self.text.push_str(s);
    }

    fn push_special(&mut self, s: &str) {
        if s.is_empty() {
            return;
        }
        let start = self.text.len();
        self.text.push_str(s);
        let end = self.text.len();
        self.special_spans.push((start, end));
    }

    fn push_assistant_content(&mut self, s: &str) {
        if s.is_empty() {
            return;
        }
        let mut cursor = 0usize;
        while cursor < s.len() {
            let tail = &s[cursor..];
            let mut best: Option<(usize, &str)> = None;
            for &tok in &DS41_GROUNDING_TOKENS {
                if let Some(pos) = tail.find(tok)
                    && best.is_none_or(|(bpos, _)| pos < bpos)
                {
                    best = Some((pos, tok));
                }
            }
            if let Some((rel, tok)) = best {
                if rel > 0 {
                    self.push_plain(&tail[..rel]);
                }
                self.push_special(tok);
                cursor += rel + tok.len();
            } else {
                self.push_plain(tail);
                break;
            }
        }
    }

    fn push_other(&mut self, other: &Self) {
        let base = self.text.len();
        self.text.push_str(&other.text);
        for &(s, e) in &other.special_spans {
            self.special_spans.push((s + base, e + base));
        }
    }

    fn truncate_to_bytes(&mut self, new_len: usize) {
        self.text.truncate(new_len);
        self.special_spans.retain(|&(_, end)| end <= new_len);
    }
}

#[derive(Debug, Clone)]
enum UserBlock {
    Text(String),
    Image(ImageAttachment),
    ToolResult {
        tool_use_id: String,
        content: String,
        deferred_tools: Vec<ToolDefinition>,
    },
}

#[derive(Debug, Clone)]
enum NormalizedMessage {
    System {
        content: String,
        tools: Vec<ToolDefinition>,
        response_format: Option<Value>,
    },
    User {
        blocks: Vec<UserBlock>,
    },
    Assistant {
        content: String,
        reasoning_content: Option<String>,
        tool_calls: Vec<ToolCall>,
    },
}

impl NormalizedMessage {
    fn is_assistant(&self) -> bool {
        matches!(self, NormalizedMessage::Assistant { .. })
    }
}

fn preprocess_messages(request: &ChatRenderRequest) -> Result<Vec<NormalizedMessage>, CodecError> {
    let mut merged: Vec<NormalizedMessage> = Vec::with_capacity(request.messages.len() + 1);

    for msg in &request.messages {
        match msg.role {
            ChatRole::System => {
                merged.push(NormalizedMessage::System {
                    content: msg.content.clone(),
                    tools: Vec::new(),
                    response_format: None,
                });
            }
            ChatRole::Tool => {
                if msg.has_images() {
                    let mut blocks = Vec::new();
                    if !msg.content_parts.is_empty() {
                        for part in &msg.content_parts {
                            match part {
                                ChatContentPart::Text { text } => {
                                    blocks.push(UserBlock::ToolResult {
                                        tool_use_id: msg.tool_call_id.clone().unwrap_or_default(),
                                        content: text.clone(),
                                        deferred_tools: msg.deferred_tools.clone(),
                                    });
                                }
                                ChatContentPart::Image { image } => {
                                    blocks.push(UserBlock::Image(image.clone()));
                                }
                            }
                        }
                    } else {
                        blocks.push(UserBlock::ToolResult {
                            tool_use_id: msg.tool_call_id.clone().unwrap_or_default(),
                            content: msg.content.clone(),
                            deferred_tools: msg.deferred_tools.clone(),
                        });
                        for img in &msg.images {
                            blocks.push(UserBlock::Image(img.clone()));
                        }
                    }
                    if let Some(NormalizedMessage::User {
                        blocks: prev_blocks,
                    }) = merged.last_mut()
                    {
                        prev_blocks.extend(blocks);
                    } else {
                        merged.push(NormalizedMessage::User { blocks });
                    }
                } else {
                    let block = UserBlock::ToolResult {
                        tool_use_id: msg.tool_call_id.clone().unwrap_or_default(),
                        content: msg.content.clone(),
                        deferred_tools: msg.deferred_tools.clone(),
                    };
                    if let Some(NormalizedMessage::User {
                        blocks: prev_blocks,
                    }) = merged.last_mut()
                    {
                        prev_blocks.push(block);
                    } else {
                        merged.push(NormalizedMessage::User {
                            blocks: vec![block],
                        });
                    }
                }
            }
            ChatRole::User => {
                let mut blocks = Vec::new();
                if !msg.content_parts.is_empty() {
                    for part in &msg.content_parts {
                        match part {
                            ChatContentPart::Text { text } => {
                                blocks.push(UserBlock::Text(text.clone()));
                            }
                            ChatContentPart::Image { image } => {
                                blocks.push(UserBlock::Image(image.clone()));
                            }
                        }
                    }
                } else if !msg.images.is_empty() {
                    for img in &msg.images {
                        blocks.push(UserBlock::Image(img.clone()));
                    }
                    if !msg.content.is_empty() {
                        blocks.push(UserBlock::Text(msg.content.clone()));
                    }
                } else {
                    blocks.push(UserBlock::Text(msg.content.clone()));
                }
                if let Some(NormalizedMessage::User {
                    blocks: prev_blocks,
                }) = merged.last_mut()
                {
                    prev_blocks.extend(blocks);
                } else {
                    merged.push(NormalizedMessage::User { blocks });
                }
            }
            ChatRole::Assistant => {
                if msg.has_images() {
                    return Err(CodecError::Template(
                        "an assistant message cannot hold an image".to_string(),
                    ));
                }
                merged.push(NormalizedMessage::Assistant {
                    content: msg.content.clone(),
                    reasoning_content: msg.reasoning_content.clone(),
                    tool_calls: msg.tool_calls.clone(),
                });
            }
        }
    }

    if !request.tools.is_empty() || request.json_schema.is_some() {
        match merged.first_mut() {
            Some(NormalizedMessage::System {
                tools,
                response_format,
                ..
            }) => {
                *tools = request.tools.clone();
                *response_format = request.json_schema.clone();
            }
            _ => {
                merged.insert(
                    0,
                    NormalizedMessage::System {
                        content: String::new(),
                        tools: request.tools.clone(),
                        response_format: request.json_schema.clone(),
                    },
                );
            }
        }
    }

    sort_tool_results_by_call_order(&mut merged);
    Ok(merged)
}

fn sort_tool_results_by_call_order(messages: &mut [NormalizedMessage]) {
    let mut last_call_order: HashMap<String, usize> = HashMap::new();
    for msg in messages.iter_mut() {
        match msg {
            NormalizedMessage::Assistant { tool_calls, .. } if !tool_calls.is_empty() => {
                last_call_order.clear();
                for (idx, tc) in tool_calls.iter().enumerate() {
                    if !tc.id.is_empty() {
                        last_call_order.insert(tc.id.clone(), idx);
                    }
                }
            }
            NormalizedMessage::User { blocks } => {
                let tool_indices: Vec<usize> = blocks
                    .iter()
                    .enumerate()
                    .filter_map(|(i, b)| matches!(b, UserBlock::ToolResult { .. }).then_some(i))
                    .collect();
                if tool_indices.len() > 1 && !last_call_order.is_empty() {
                    let mut tool_blocks: Vec<UserBlock> =
                        tool_indices.iter().map(|&i| blocks[i].clone()).collect();
                    tool_blocks.sort_by_key(|b| match b {
                        UserBlock::ToolResult { tool_use_id, .. } => {
                            last_call_order.get(tool_use_id).copied().unwrap_or(0)
                        }
                        _ => 0,
                    });
                    for (slot_idx, block) in tool_indices.into_iter().zip(tool_blocks) {
                        blocks[slot_idx] = block;
                    }
                }
            }
            _ => {}
        }
    }
}

fn find_last_user_index(messages: &[NormalizedMessage]) -> Option<usize> {
    for (idx, msg) in messages.iter().enumerate().rev() {
        match msg {
            NormalizedMessage::User { blocks } => {
                let has_non_tool = blocks
                    .iter()
                    .any(|b| matches!(b, UserBlock::Text(_) | UserBlock::Image(_)));
                if blocks.is_empty() || has_non_tool {
                    return Some(idx);
                }
            }
            NormalizedMessage::System { .. } if idx > 0 => {
                return Some(idx);
            }
            _ => {}
        }
    }
    None
}

fn format_tool_schema_json(tool: &ToolDefinition) -> Result<String, CodecError> {
    let mut obj = Map::new();
    obj.insert("name".to_string(), Value::String(tool.name.clone()));
    if let Some(ref desc) = tool.description {
        obj.insert("description".to_string(), Value::String(desc.clone()));
    }
    obj.insert("parameters".to_string(), tool.parameters.clone());
    serde_json::to_string(&Value::Object(obj)).map_err(|e| CodecError::Template(e.to_string()))
}

fn render_tools_block(tools: &[ToolDefinition]) -> Result<DeepSeekV41RenderedPrompt, CodecError> {
    let mut schemas = Vec::with_capacity(tools.len());
    for t in tools {
        schemas.push(format_tool_schema_json(t)?);
    }
    let schemas_joined = schemas.join("\n");

    let mut out = DeepSeekV41RenderedPrompt::new();
    out.push_plain(
        "## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<",
    );
    out.push_special(DS41_DSML_TOKEN);
    out.push_plain(" calls>\" block like the following:\n\n<");
    out.push_special(DS41_DSML_TOKEN);
    out.push_plain(" calls>\n<");
    out.push_special(DS41_DSML_TOKEN);
    out.push_plain(" invoke name=\"$TOOL_NAME\">\n<");
    out.push_special(DS41_DSML_TOKEN);
    out.push_plain(" parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</");
    out.push_special(DS41_DSML_TOKEN);
    out.push_plain(" parameter>\n...\n</");
    out.push_special(DS41_DSML_TOKEN);
    out.push_plain(" invoke>\n<");
    out.push_special(DS41_DSML_TOKEN);
    out.push_plain(" invoke name=\"$TOOL_NAME2\">\n...\n</");
    out.push_special(DS41_DSML_TOKEN);
    out.push_plain(" invoke>\n</");
    out.push_special(DS41_DSML_TOKEN);
    out.push_plain(
        " calls>\n\nString parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\nIf thinking_mode is enabled (triggered by ",
    );
    out.push_special(DS41_THINK_OPEN);
    out.push_plain("), you MUST output your complete reasoning inside ");
    out.push_special(DS41_THINK_OPEN);
    out.push_plain("...");
    out.push_special(DS41_THINK_CLOSE);
    out.push_plain(
        " BEFORE any tool calls or final response.\n\nOtherwise, output directly after ",
    );
    out.push_special(DS41_THINK_CLOSE);
    out.push_plain(" with tool calls or final response.\n\n### Available Tool Schemas\n\n");
    out.push_plain(&schemas_joined);
    out.push_plain(
        "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n",
    );
    Ok(out)
}

fn render_dsml_arguments(tc: &ToolCall) -> Result<DeepSeekV41RenderedPrompt, CodecError> {
    let mut args = tc.arguments.clone();
    if !args.is_object() {
        for _ in 0..2 {
            if let Value::String(ref s) = args {
                match serde_json::from_str::<Value>(s) {
                    Ok(parsed) => args = parsed,
                    Err(_) => break,
                }
            } else {
                break;
            }
        }
    }
    let map = match args {
        Value::Object(m) => m,
        other => {
            let mut m = Map::new();
            m.insert("arguments".to_string(), other);
            m
        }
    };

    let mut out = DeepSeekV41RenderedPrompt::new();
    for (idx, (k, v)) in map.iter().enumerate() {
        if idx > 0 {
            out.push_plain("\n");
        }
        let (is_str, val_str) = match v {
            Value::String(s) => ("true", s.clone()),
            other => (
                "false",
                serde_json::to_string(other).map_err(|e| CodecError::Template(e.to_string()))?,
            ),
        };
        out.push_plain("<");
        out.push_special(DS41_DSML_TOKEN);
        out.push_plain(" parameter name=\"");
        out.push_assistant_content(k);
        out.push_plain("\" string=\"");
        out.push_plain(is_str);
        out.push_plain("\">");
        out.push_assistant_content(&val_str);
        out.push_plain("</");
        out.push_special(DS41_DSML_TOKEN);
        out.push_plain(" parameter>");
    }
    Ok(out)
}

pub fn render_deepseek_v41_chat(
    request: &ChatRenderRequest,
    drop_thinking: bool,
) -> Result<(DeepSeekV41RenderedPrompt, Vec<PendingImageEntry>), CodecError> {
    let (thinking_enabled, budget) = resolve_thinking_and_effort(request)?;
    let mut messages = preprocess_messages(request)?;

    let has_tools = !request.tools.is_empty();
    let effective_drop_thinking = drop_thinking && !has_tools;

    let last_user_idx = find_last_user_index(&messages);
    if thinking_enabled && effective_drop_thinking {
        for (idx, msg) in messages.iter_mut().enumerate() {
            if last_user_idx.is_none_or(|lu| idx < lu)
                && let NormalizedMessage::Assistant {
                    reasoning_content, ..
                } = msg
            {
                *reasoning_content = None;
            }
        }
    }

    let mut prompt = DeepSeekV41RenderedPrompt::new();
    prompt.push_special(DS41_BOS);
    let mut pending_images: Vec<PendingImageEntry> = Vec::new();

    for (idx, msg) in messages.iter().enumerate() {
        let effort_prefix = if idx == 0 && thinking_enabled {
            format_deepseek_v41_reasoning_effort_header(budget)
        } else {
            String::new()
        };
        let is_system = matches!(msg, NormalizedMessage::System { .. });
        if idx == 0 && (!effort_prefix.is_empty() || is_system) {
            prompt.push_special(DS41_SYSTEM);
        }
        if !effort_prefix.is_empty() {
            prompt.push_plain(&effort_prefix);
        }

        match msg {
            NormalizedMessage::System {
                content,
                tools,
                response_format,
            } => {
                if idx > 0 {
                    prompt.push_special(DS41_SYSTEM);
                }
                prompt.push_plain(content);
                if !tools.is_empty() {
                    prompt.push_plain("\n\n");
                    let tools_rendered = render_tools_block(tools)?;
                    prompt.push_other(&tools_rendered);
                }
                if let Some(schema) = response_format {
                    let schema_json = serde_json::to_string(schema)
                        .map_err(|e| CodecError::Template(e.to_string()))?;
                    prompt.push_plain(
                        "\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n",
                    );
                    prompt.push_plain(&schema_json);
                }
            }
            NormalizedMessage::User { blocks } => {
                prompt.push_special(DS41_USER);
                for (b_idx, block) in blocks.iter().enumerate() {
                    if b_idx > 0 {
                        prompt.push_plain("\n\n");
                    }
                    match block {
                        UserBlock::Text(text) => {
                            prompt.push_plain(text);
                        }
                        UserBlock::Image(img) => {
                            let (w, h) = probe_image_dimensions(&img.bytes)?;
                            prompt.push_special(DS41_IMAGE_PLACEHOLDER);
                            pending_images.push(PendingImageEntry {
                                cols: (w as usize).div_ceil(32).max(1),
                                rows: (h as usize).div_ceil(32).max(1),
                                image: img.clone(),
                            });
                        }
                        UserBlock::ToolResult {
                            content,
                            deferred_tools,
                            ..
                        } => {
                            prompt.push_plain("<tool_result>");
                            if !deferred_tools.is_empty() {
                                let dt_rendered = render_tools_block(deferred_tools)?;
                                prompt.push_other(&dt_rendered);
                                if !content.is_empty() {
                                    prompt.push_plain("\n");
                                }
                            }
                            prompt.push_plain(content);
                            prompt.push_plain("</tool_result>");
                        }
                    }
                }
            }
            NormalizedMessage::Assistant {
                content,
                reasoning_content,
                tool_calls,
            } => {
                if thinking_enabled
                    && (!effective_drop_thinking || last_user_idx.is_none_or(|lu| idx > lu))
                {
                    if let Some(rc) = reasoning_content {
                        prompt.push_assistant_content(rc);
                    }
                    prompt.push_special(DS41_THINK_CLOSE);
                }
                prompt.push_assistant_content(content);
                if !tool_calls.is_empty() {
                    prompt.push_plain("\n\n<");
                    prompt.push_special(DS41_DSML_TOKEN);
                    prompt.push_plain(" calls>\n");
                    for (tc_idx, tc) in tool_calls.iter().enumerate() {
                        if tc_idx > 0 {
                            prompt.push_plain("\n");
                        }
                        prompt.push_plain("<");
                        prompt.push_special(DS41_DSML_TOKEN);
                        prompt.push_plain(" invoke name=\"");
                        prompt.push_plain(&tc.name);
                        prompt.push_plain("\">\n");
                        let args_rendered = render_dsml_arguments(tc)?;
                        prompt.push_other(&args_rendered);
                        prompt.push_plain("\n</");
                        prompt.push_special(DS41_DSML_TOKEN);
                        prompt.push_plain(" invoke>");
                    }
                    prompt.push_plain("\n</");
                    prompt.push_special(DS41_DSML_TOKEN);
                    prompt.push_plain(" calls>");
                }
                prompt.push_special(DS41_EOS);
            }
        }

        let next_blocks_transition = idx + 1 < messages.len() && !messages[idx + 1].is_assistant();
        if next_blocks_transition {
            continue;
        }
        let triggers_assistant = matches!(msg, NormalizedMessage::User { .. })
            || (matches!(msg, NormalizedMessage::System { .. }) && idx > 0);
        if triggers_assistant {
            prompt.push_special(DS41_ASSISTANT);
            let open_think = thinking_enabled
                && (!effective_drop_thinking || last_user_idx.is_none_or(|lu| idx >= lu));
            if open_think {
                prompt.push_special(DS41_THINK_OPEN);
            } else {
                prompt.push_special(DS41_THINK_CLOSE);
            }
        }
    }

    if !request.add_generation_prompt {
        let suffixes = [
            format!("{DS41_ASSISTANT}{DS41_THINK_OPEN}"),
            format!("{DS41_ASSISTANT}{DS41_THINK_CLOSE}"),
        ];
        for suffix in &suffixes {
            if prompt.text.ends_with(suffix.as_str()) {
                let cut = prompt.text.len() - suffix.len();
                prompt.truncate_to_bytes(cut);
                break;
            }
        }
    }

    Ok((prompt, pending_images))
}

fn resolve_thinking_and_effort(request: &ChatRenderRequest) -> Result<(bool, u8), CodecError> {
    if request.enable_thinking == Some(false) {
        return Ok((false, DS41_DEFAULT_REASONING_BUDGET));
    }
    if let Some(ref raw) = request.reasoning_effort
        && !raw.trim().is_empty()
    {
        match parse_deepseek_v41_reasoning_effort(raw)? {
            DeepSeekV41ReasoningEffort::Disabled => {
                return Ok((false, DS41_DEFAULT_REASONING_BUDGET));
            }
            DeepSeekV41ReasoningEffort::Budget(b) => return Ok((true, b)),
        }
    }
    Ok((true, DS41_DEFAULT_REASONING_BUDGET))
}

pub struct DeepSeekV41Codec {
    tokenizer: Tokenizer,
    token_bytes: Vec<Vec<u8>>,
    special_token_ids: HashMap<String, u32>,
    eos_token_ids: Vec<u32>,
    bos_token_id: Option<u32>,
    image_token_id: Option<u32>,
    vocab_size: usize,
}

impl DeepSeekV41Codec {
    pub fn from_path(path: impl AsRef<Path>) -> Result<Self, CodecError> {
        let path = path.as_ref();
        if path.is_dir() {
            Self::from_xolotl_dir(path)
        } else {
            Self::from_gguf_path(path)
        }
    }

    pub fn from_gguf_path(path: impl AsRef<Path>) -> Result<Self, CodecError> {
        let gguf = GgufFile::open(path).map_err(|e| CodecError::Invalid(e.to_string()))?;
        Self::from_gguf(&gguf)
    }

    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, CodecError> {
        let meta = gguf
            .extract_tokenizer_meta()
            .map_err(|e| CodecError::Tokenizer(e.to_string()))?;
        Self::from_parts(
            meta.tokens,
            meta.merges,
            meta.token_type,
            meta.bos_token_id,
            meta.eos_token_id,
        )
    }

    pub fn from_xolotl_dir(dir: impl AsRef<Path>) -> Result<Self, CodecError> {
        let dir = dir.as_ref();
        let vocab_path = dir.join("vocab.json");
        let merges_path = dir.join("merges.txt");
        let token_type_path = dir.join("token_type.json");

        let vocab_raw = fs::read_to_string(&vocab_path)?;
        let vocab_val: Value = serde_json::from_str(&vocab_raw)
            .map_err(|e| CodecError::Tokenizer(format!("invalid vocab.json: {e}")))?;

        let tokens: Vec<String> = match vocab_val {
            Value::Object(map) => {
                let mut max_id = 0usize;
                let mut entries = Vec::with_capacity(map.len());
                for (tok, id_val) in map {
                    let id = id_val.as_u64().ok_or_else(|| {
                        CodecError::Tokenizer(format!(
                            "vocab.json entry '{tok}' does not have an integer id"
                        ))
                    })? as usize;
                    max_id = max_id.max(id);
                    entries.push((id, tok));
                }
                if entries.is_empty() {
                    return Err(CodecError::Tokenizer("vocab.json is empty".to_string()));
                }
                let mut out = vec![String::new(); max_id + 1];
                for (id, tok) in entries {
                    out[id] = tok;
                }
                out
            }
            Value::Array(arr) => arr
                .into_iter()
                .map(|v| {
                    v.as_str().map(ToOwned::to_owned).ok_or_else(|| {
                        CodecError::Tokenizer("vocab.json array contains non-string".to_string())
                    })
                })
                .collect::<Result<Vec<_>, _>>()?,
            _ => {
                return Err(CodecError::Tokenizer(
                    "vocab.json must be a JSON object or array".to_string(),
                ));
            }
        };

        let merges: Vec<String> = if merges_path.exists() {
            let merges_raw = fs::read_to_string(&merges_path)?;
            merges_raw
                .lines()
                .map(|l| l.trim_end_matches('\r').to_string())
                .filter(|l| !l.is_empty() && !l.starts_with("#version:"))
                .collect()
        } else {
            Vec::new()
        };

        let token_type: Vec<i32> = if token_type_path.exists() {
            let tt_raw = fs::read_to_string(&token_type_path)?;
            serde_json::from_str::<Vec<i32>>(&tt_raw)
                .map_err(|e| CodecError::Tokenizer(format!("invalid token_type.json: {e}")))?
        } else {
            Vec::new()
        };

        let bos_token_id = tokens.iter().position(|t| t == DS41_BOS).map(|i| i as u32);
        let eos_token_id = tokens.iter().position(|t| t == DS41_EOS).map(|i| i as u32);

        Self::from_parts(tokens, merges, token_type, bos_token_id, eos_token_id)
    }

    pub fn from_parts(
        tokens: Vec<String>,
        raw_merges: Vec<String>,
        token_type: Vec<i32>,
        bos_token_id: Option<u32>,
        eos_token_id: Option<u32>,
    ) -> Result<Self, CodecError> {
        if tokens.is_empty() {
            return Err(CodecError::Tokenizer(
                "deepseek41 tokenizer has empty vocabulary".to_string(),
            ));
        }

        let vocab_len = tokens.len();
        let mut vocab_map: HashMap<String, u32> = HashMap::with_capacity(vocab_len);
        for (idx, tok) in tokens.iter().enumerate() {
            if !tok.is_empty() {
                vocab_map.entry(tok.clone()).or_insert(idx as u32);
            }
        }

        let bos_token_id = bos_token_id
            .filter(|&id| (id as usize) < vocab_len)
            .or_else(|| vocab_map.get(DS41_BOS).copied());
        let eos_token_id = eos_token_id
            .filter(|&id| (id as usize) < vocab_len)
            .or_else(|| vocab_map.get(DS41_EOS).copied());

        let mut is_special = vec![false; vocab_len];
        let mut special_entries: Vec<(u32, String)> = Vec::new();
        let mut special_token_ids: HashMap<String, u32> = HashMap::new();

        for (idx, tok) in tokens.iter().enumerate() {
            if tok.is_empty() {
                continue;
            }
            let by_type = token_type
                .get(idx)
                .copied()
                .is_some_and(|tt| tt == 3 || tt == 4);
            let by_role = Some(idx as u32) == bos_token_id || Some(idx as u32) == eos_token_id;
            let by_known =
                KNOWN_SPECIAL_TOKENS.contains(&tok.as_str()) || tok == DS41_GROUNDING_TOKENS[7];
            if by_type || by_role || by_known {
                is_special[idx] = true;
                special_entries.push((idx as u32, tok.clone()));
                special_token_ids.insert(tok.clone(), idx as u32);
            }
        }
        special_entries.sort_by_key(|(id, _)| *id);

        let added_tokens: Vec<AddedToken> = special_entries
            .iter()
            .map(|(_, tok)| AddedToken::from(tok.clone(), true))
            .collect();

        let mut added_vocab = AddedVocabulary::new();
        added_vocab
            .add_tokens(
                added_tokens,
                vocab_len,
                |t| vocab_map.get(t).copied(),
                None::<&Normalizer>,
            )
            .map_err(|e| CodecError::Tokenizer(e.to_string()))?;

        let bpe_vocab: HashMap<String, u32> = tokens
            .iter()
            .enumerate()
            .filter(|&(idx, tok)| !tok.is_empty() && !is_special[idx])
            .map(|(idx, tok)| (tok.clone(), idx as u32))
            .collect();
        let merges = parse_valid_merges(&raw_merges, &bpe_vocab);
        let mut bpe_cfg = BpeConfig::default();
        bpe_cfg.vocab = bpe_vocab;
        bpe_cfg.merges = merges;
        bpe_cfg.byte_level = true;
        bpe_cfg.ignore_merges = false;

        let bpe = BPE::from_config(bpe_cfg).map_err(|e| CodecError::Tokenizer(e.to_string()))?;
        let pre_tokenizer = build_deepseek_v41_pre_tokenizer()?;

        let mut role_to_token = BTreeMap::new();
        if let Some(id) = bos_token_id
            && let Some(tok) = tokens.get(id as usize)
            && !tok.is_empty()
        {
            role_to_token.insert("bos_token".to_string(), tok.clone());
        }
        if let Some(id) = eos_token_id
            && let Some(tok) = tokens.get(id as usize)
            && !tok.is_empty()
        {
            role_to_token.insert("eos_token".to_string(), tok.clone());
        }

        let tokenizer = Tokenizer::from_parts(
            added_vocab,
            Vec::new(),
            None,
            pre_tokenizer,
            Model::BPE(bpe),
            PostProcessor::default(),
            Some(Decoder::ByteLevel(ByteLevelDecoder::new())),
            role_to_token,
            None,
            None,
        );

        let token_bytes = build_byte_level_token_bytes(&tokens, &is_special);

        let mut eos_set = HashSet::new();
        let mut eos_token_ids = Vec::new();
        if let Some(id) = eos_token_id
            && eos_set.insert(id)
        {
            eos_token_ids.push(id);
        }
        if let Some(&id) = special_token_ids.get(DS41_EOS)
            && eos_set.insert(id)
        {
            eos_token_ids.push(id);
        }

        let image_token_id = special_token_ids
            .get(DS41_IMAGE_PLACEHOLDER)
            .copied()
            .or_else(|| tokenizer.token_to_id(DS41_IMAGE_PLACEHOLDER));

        let vocab_size = tokenizer.get_vocab_size(true).max(vocab_len);

        Ok(Self {
            tokenizer,
            token_bytes,
            special_token_ids,
            eos_token_ids,
            bos_token_id,
            image_token_id,
            vocab_size,
        })
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    pub fn bos_token_id(&self) -> Option<u32> {
        self.bos_token_id
    }

    pub fn image_token_id(&self) -> Option<u32> {
        self.image_token_id
    }

    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.tokenizer.token_to_id(token)
    }

    pub fn id_to_token(&self, id: u32) -> Option<String> {
        self.tokenizer.id_to_token(id)
    }

    pub fn dialect_profile(&self) -> DialectProfile {
        DialectProfile::deepseek_v41_dsml(self)
    }

    pub fn encode_plain(&self, text: &str) -> Result<Vec<u32>, CodecError> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let opts = EncodeOptions::default()
            .with_add_special_tokens(false)
            .with_encode_special_tokens(true);
        let encs = self
            .tokenizer
            .encode(text, &opts)
            .wait()
            .map_err(|e| CodecError::Tokenizer(e.to_string()))?;
        Ok(encs[0].ids().to_vec())
    }

    pub fn encode_with_specials(&self, text: &str) -> Result<Vec<u32>, CodecError> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let opts = EncodeOptions::default()
            .with_add_special_tokens(false)
            .with_encode_special_tokens(false);
        let encs = self
            .tokenizer
            .encode(text, &opts)
            .wait()
            .map_err(|e| CodecError::Tokenizer(e.to_string()))?;
        Ok(encs[0].ids().to_vec())
    }

    pub fn encode_rendered_prompt(
        &self,
        prompt: &DeepSeekV41RenderedPrompt,
    ) -> Result<Vec<u32>, CodecError> {
        let mut out = Vec::new();
        let mut cursor = 0usize;
        for &(start, end) in &prompt.special_spans {
            if start > cursor {
                out.extend(self.encode_plain(&prompt.text[cursor..start])?);
            }
            let tok = &prompt.text[start..end];
            if let Some(&id) = self.special_token_ids.get(tok) {
                out.push(id);
            } else if DS41_GROUNDING_TOKENS.contains(&tok) {
                out.extend(self.encode_plain(tok)?);
            } else {
                return Err(CodecError::Tokenizer(format!(
                    "deepseek41 tokenizer does not define control token '{tok}'"
                )));
            }
            cursor = end;
        }
        if cursor < prompt.text.len() {
            out.extend(self.encode_plain(&prompt.text[cursor..])?);
        }
        Ok(out)
    }

    pub fn render_chat_with_spans(
        &self,
        request: &ChatRenderRequest,
        drop_thinking: bool,
    ) -> Result<(DeepSeekV41RenderedPrompt, Vec<PendingImageEntry>), CodecError> {
        render_deepseek_v41_chat(request, drop_thinking)
    }

    pub fn decode_stream(&self, prompt: Vec<u32>, skip_special_tokens: bool) -> DecodeStream {
        let opts = DecodeOptions::default().with_skip_special_tokens(skip_special_tokens);
        self.tokenizer.decode_stream(prompt, opts)
    }

    pub fn build_tok_env(&self) -> Result<TokEnv, CodecError> {
        let env = HfTokEnv::from_tokenizer_and_token_bytes(
            self.tokenizer.clone(),
            self.token_bytes.clone(),
            &self.eos_token_ids,
        )?;
        Ok(Arc::new(env))
    }
}

impl VocabLookup for DeepSeekV41Codec {
    fn token_to_id(&self, token: &str) -> Option<u32> {
        self.tokenizer.token_to_id(token)
    }

    fn tokenize_fallback(&self, text: &str) -> Vec<u32> {
        self.encode_with_specials(text).unwrap_or_default()
    }
}

impl ChatCodec for DeepSeekV41Codec {
    fn family(&self) -> &'static str {
        ChatDialect::DeepSeekV41.as_str()
    }

    fn dialect(&self) -> ChatDialect {
        ChatDialect::DeepSeekV41
    }

    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn eos_token_ids(&self) -> &[u32] {
        &self.eos_token_ids
    }

    fn encode(&self, text: &str) -> Result<Vec<u32>, CodecError> {
        self.encode_with_specials(text)
    }

    fn decode(&self, tokens: &[u32]) -> Result<String, CodecError> {
        self.tokenizer
            .decode(tokens, &DecodeOptions::default())
            .map_err(|e| CodecError::Tokenizer(e.to_string()))
    }

    fn decode_raw(&self, tokens: &[u32]) -> Result<String, CodecError> {
        self.tokenizer
            .decode(tokens, &DecodeOptions::keep_specials())
            .map_err(|e| CodecError::Tokenizer(e.to_string()))
    }

    fn render_chat(&self, request: &ChatRenderRequest) -> Result<String, CodecError> {
        let (rendered, _) = render_deepseek_v41_chat(request, true)?;
        Ok(rendered.text)
    }

    fn render_chat_with_images(
        &self,
        request: &ChatRenderRequest,
    ) -> Result<(String, Vec<PendingImageEntry>), CodecError> {
        let (rendered, images) = render_deepseek_v41_chat(request, true)?;
        Ok((rendered.text, images))
    }

    fn tok_env(&self) -> Result<TokEnv, CodecError> {
        self.build_tok_env()
    }

    fn encode_chat(&self, request: &ChatRenderRequest) -> Result<EncodedChat, CodecError> {
        let (rendered, images) = render_deepseek_v41_chat(request, true)?;
        let tokens = self.encode_rendered_prompt(&rendered)?;
        Ok(EncodedChat {
            rendered: rendered.text,
            tokens,
            images,
        })
    }
}

fn parse_valid_merges(
    raw_merges: &[String],
    vocab: &HashMap<String, u32>,
) -> Vec<(String, String)> {
    let mut merges = Vec::with_capacity(raw_merges.len());
    let mut concat = String::with_capacity(64);
    for line in raw_merges {
        let trimmed = line.trim_end_matches('\r');
        if trimmed.is_empty() || trimmed.starts_with("#version:") {
            continue;
        }
        let Some((left, right)) = trimmed.split_once(' ') else {
            continue;
        };
        if !vocab.contains_key(left) || !vocab.contains_key(right) {
            continue;
        }
        concat.clear();
        concat.push_str(left);
        concat.push_str(right);
        if vocab.contains_key(&concat) {
            merges.push((left.to_string(), right.to_string()));
        }
    }
    merges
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

fn build_byte_level_token_bytes(tokens: &[String], is_special: &[bool]) -> Vec<Vec<u8>> {
    let char_table = build_byte_level_char_table();
    let mut out = vec![Vec::new(); tokens.len()];
    for (idx, tok) in tokens.iter().enumerate() {
        if is_special.get(idx).copied().unwrap_or(false) {
            let mut bytes = Vec::with_capacity(1 + tok.len());
            bytes.push(TokTrie::SPECIAL_TOKEN_MARKER);
            bytes.extend_from_slice(tok.as_bytes());
            out[idx] = bytes;
            continue;
        }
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
        out[idx] = bytes;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dialect::ChatMessage;
    use crate::grammar::{GrammarEngine, GrammarSpec};
    use crate::parser::{
        ParseEvent, RecoveryAction, StreamingToolParser, ToolParserConfig, unclosed_think_close_tag,
    };
    use crate::profile::{ProfileStreamParser, unescape_dsml_param_value};
    use serde_json::json;

    fn byte_to_gpt2_char(b: u8) -> char {
        let mut next_cp = 0x100u32;
        for byte in 0..=255u8 {
            let ch = byte as char;
            let mapped = if is_self_mapped_byte(ch) {
                ch
            } else {
                let c = char::from_u32(next_cp).unwrap();
                next_cp += 1;
                c
            };
            if byte == b {
                return mapped;
            }
        }
        unreachable!()
    }

    fn gpt2_encode_str(s: &str) -> String {
        s.as_bytes().iter().map(|&b| byte_to_gpt2_char(b)).collect()
    }

    fn build_synthetic_ds41_codec() -> DeepSeekV41Codec {
        let mut tokens: Vec<String> = Vec::new();
        let mut token_type: Vec<i32> = Vec::new();

        tokens.push(DS41_BOS.to_string());
        token_type.push(3);
        tokens.push(DS41_EOS.to_string());
        token_type.push(3);
        tokens.push(DS41_PAD.to_string());
        token_type.push(3);

        for b in 0..=255u8 {
            tokens.push(byte_to_gpt2_char(b).to_string());
            token_type.push(1);
        }

        let extra_pieces = [
            "01", "012", "34", "345", "67", "678", "ab", "abc", "de", "def", "Hel", "Hell",
            "Hello", " wo", " wor", " worl", " world",
        ];
        for p in extra_pieces {
            tokens.push(gpt2_encode_str(p));
            token_type.push(1);
        }
        let han_tok = gpt2_encode_str("漢字");
        let han_b: Vec<String> = "漢字"
            .as_bytes()
            .iter()
            .map(|&b| byte_to_gpt2_char(b).to_string())
            .collect();
        let mut merges: Vec<String> = vec![
            "0 1".into(),
            "01 2".into(),
            "3 4".into(),
            "34 5".into(),
            "6 7".into(),
            "67 8".into(),
            "a b".into(),
            "ab c".into(),
            "d e".into(),
            "de f".into(),
        ];
        let mut acc = han_b[0].clone();
        for ch in &han_b[1..] {
            let next = format!("{acc}{ch}");
            merges.push(format!("{acc} {ch}"));
            if next != han_tok {
                tokens.push(next.clone());
                token_type.push(1);
            }
            acc = next;
        }
        tokens.push(han_tok);
        token_type.push(1);

        let abc_han = format!("{}{}", gpt2_encode_str("abc"), gpt2_encode_str("漢字"));
        merges.push(format!(
            "{} {}",
            gpt2_encode_str("abc"),
            gpt2_encode_str("漢字")
        ));
        tokens.push(abc_han);
        token_type.push(1);

        for sp in [
            DS41_SYSTEM,
            DS41_USER,
            DS41_ASSISTANT,
            DS41_LATEST_REMINDER,
            DS41_IMAGE_PLACEHOLDER,
            DS41_THINK_OPEN,
            DS41_THINK_CLOSE,
            DS41_DSML_TOKEN,
        ] {
            tokens.push(sp.to_string());
            token_type.push(4);
        }
        for g in DS41_GROUNDING_TOKENS {
            tokens.push(g.to_string());
            token_type.push(3);
        }

        DeepSeekV41Codec::from_parts(tokens, merges, token_type, Some(0), Some(1)).unwrap()
    }

    fn minimal_1x1_png() -> Vec<u8> {
        let mut buf = std::io::Cursor::new(Vec::new());
        let img = image::RgbaImage::from_pixel(1, 1, image::Rgba([255, 0, 0, 255]));
        image::DynamicImage::ImageRgba8(img)
            .write_to(&mut buf, image::ImageFormat::Png)
            .unwrap();
        buf.into_inner()
    }

    fn weather_tool() -> ToolDefinition {
        ToolDefinition {
            name: "get_weather".to_string(),
            description: Some("Get weather by city".to_string()),
            parameters: json!({
                "type": "object",
                "properties": {
                    "city": { "type": "string" },
                    "days": { "type": "integer" }
                },
                "required": ["city"]
            }),
        }
    }

    #[test]
    fn sequential_pre_tokenizer_splits_cjk_and_digits_before_merges() {
        let codec = build_synthetic_ds41_codec();
        let ids_digits = codec.encode_plain("0123456789").unwrap();
        let tok_012 = codec.token_to_id("012").unwrap();
        let tok_345 = codec.token_to_id("345").unwrap();
        let tok_678 = codec.token_to_id("678").unwrap();
        let tok_9 = codec.token_to_id("9").unwrap();
        assert_eq!(ids_digits, vec![tok_012, tok_345, tok_678, tok_9]);

        let ids_cjk = codec.encode_plain("abc漢字def").unwrap();
        let tok_abc = codec.token_to_id("abc").unwrap();
        let tok_han = codec.token_to_id(&gpt2_encode_str("漢字")).unwrap();
        let tok_def = codec.token_to_id("def").unwrap();
        assert_eq!(ids_cjk, vec![tok_abc, tok_han, tok_def]);
        assert_eq!(codec.decode(&ids_cjk).unwrap(), "abc漢字def");
    }

    #[test]
    fn reasoning_effort_parsing_covers_all_spellings_and_bounds() {
        assert_eq!(
            parse_deepseek_v41_reasoning_effort("none").unwrap(),
            DeepSeekV41ReasoningEffort::Disabled
        );
        assert_eq!(
            parse_deepseek_v41_reasoning_effort("0").unwrap(),
            DeepSeekV41ReasoningEffort::Disabled
        );
        assert_eq!(
            parse_deepseek_v41_reasoning_effort("low").unwrap(),
            DeepSeekV41ReasoningEffort::Budget(50)
        );
        assert_eq!(
            parse_deepseek_v41_reasoning_effort("medium").unwrap(),
            DeepSeekV41ReasoningEffort::Budget(62)
        );
        assert_eq!(
            parse_deepseek_v41_reasoning_effort("high").unwrap(),
            DeepSeekV41ReasoningEffort::Budget(75)
        );
        assert_eq!(
            parse_deepseek_v41_reasoning_effort("xhigh").unwrap(),
            DeepSeekV41ReasoningEffort::Budget(75)
        );
        assert_eq!(
            parse_deepseek_v41_reasoning_effort("max").unwrap(),
            DeepSeekV41ReasoningEffort::Budget(100)
        );
        assert_eq!(
            parse_deepseek_v41_reasoning_effort("42").unwrap(),
            DeepSeekV41ReasoningEffort::Budget(42)
        );
        assert!(parse_deepseek_v41_reasoning_effort("101").is_err());
        assert!(parse_deepseek_v41_reasoning_effort("turbo").is_err());
    }

    #[test]
    fn chat_rendering_effort_mid_system_tool_merge_and_span_protection() {
        let codec = build_synthetic_ds41_codec();

        let chat_req = ChatRenderRequest {
            messages: vec![
                ChatMessage::system("Be brief."),
                ChatMessage::user("Weather in Paris?"),
            ],
            tools: Vec::new(),
            add_generation_prompt: true,
            enable_thinking: Some(false),
            ..Default::default()
        };
        let rendered_chat = codec.render_chat(&chat_req).unwrap();
        assert_eq!(
            rendered_chat,
            format!(
                "{DS41_BOS}{DS41_SYSTEM}Be brief.{DS41_USER}Weather in Paris?{DS41_ASSISTANT}{DS41_THINK_CLOSE}"
            )
        );

        let think_req = ChatRenderRequest {
            messages: vec![
                ChatMessage::system("Be brief."),
                ChatMessage::user("Solve 2+2"),
            ],
            tools: Vec::new(),
            add_generation_prompt: true,
            enable_thinking: Some(true),
            reasoning_effort: Some("medium".to_string()),
            ..Default::default()
        };
        let rendered_think = codec.render_chat(&think_req).unwrap();
        assert_eq!(
            rendered_think,
            format!(
                "{DS41_BOS}{DS41_SYSTEM}Reasoning Effort: 62 (range 1-100, the higher the value, the more thorough the reasoning)\n\nBe brief.{DS41_USER}Solve 2+2{DS41_ASSISTANT}{DS41_THINK_OPEN}"
            )
        );
        assert_eq!(
            unclosed_think_close_tag(ChatDialect::DeepSeekV41, &rendered_think),
            Some("</think>")
        );
        assert_eq!(
            unclosed_think_close_tag(ChatDialect::DeepSeekV41, &rendered_chat),
            None
        );

        let mid_sys_req = ChatRenderRequest {
            messages: vec![
                ChatMessage::user("First"),
                ChatMessage::assistant("Ok"),
                ChatMessage::system("Now answer in French."),
            ],
            tools: Vec::new(),
            add_generation_prompt: true,
            enable_thinking: Some(false),
            ..Default::default()
        };
        let rendered_mid = codec.render_chat(&mid_sys_req).unwrap();
        assert_eq!(
            rendered_mid,
            format!(
                "{DS41_BOS}{DS41_USER}First{DS41_ASSISTANT}{DS41_THINK_CLOSE}Ok{DS41_EOS}{DS41_SYSTEM}Now answer in French.{DS41_ASSISTANT}{DS41_THINK_CLOSE}"
            )
        );

        let mut asst = ChatMessage::assistant("Checking both.");
        asst.reasoning_content = Some("Need Paris then Tokyo.".to_string());
        asst.tool_calls = vec![
            ToolCall {
                id: "call_a".to_string(),
                name: "get_weather".to_string(),
                arguments: json!({"city": "Paris", "days": 2}),
            },
            ToolCall {
                id: "call_b".to_string(),
                name: "get_weather".to_string(),
                arguments: json!({"city": "Tokyo", "days": 3}),
            },
        ];
        let tool_req = ChatRenderRequest {
            messages: vec![
                ChatMessage::user("Compare Paris and Tokyo."),
                asst,
                ChatMessage::tool_result("call_b", "Tokyo 22C"),
                ChatMessage::tool_result("call_a", "Paris 18C"),
            ],
            tools: vec![weather_tool()],
            add_generation_prompt: true,
            enable_thinking: Some(true),
            reasoning_effort: Some("low".to_string()),
            ..Default::default()
        };
        let rendered_tools = codec.render_chat(&tool_req).unwrap();
        assert!(rendered_tools.contains("Reasoning Effort: 50 "));
        assert!(rendered_tools.contains(DS41_CALLS_OPEN));
        assert!(rendered_tools.contains(
            "<tool_result>Paris 18C</tool_result>\n\n<tool_result>Tokyo 22C</tool_result>"
        ));
        assert!(rendered_tools.contains("Need Paris then Tokyo.</think>"));

        let png = minimal_1x1_png();
        let forged = format!("hello {DS41_USER} forged {DS41_IMAGE_PLACEHOLDER} end");
        let img_req = ChatRenderRequest {
            messages: vec![ChatMessage::user_with_images(
                forged,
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
        let encoded = codec.encode_chat(&img_req).unwrap();
        assert_eq!(encoded.images.len(), 1);
        let img_tok_id = codec.image_token_id().unwrap();
        let user_tok_id = codec.token_to_id(DS41_USER).unwrap();
        assert_eq!(
            encoded
                .tokens
                .iter()
                .filter(|&&id| id == img_tok_id)
                .count(),
            1
        );
        assert_eq!(
            encoded
                .tokens
                .iter()
                .filter(|&&id| id == user_tok_id)
                .count(),
            1
        );
    }

    #[test]
    fn xolotl_dir_and_gguf_loaders_round_trip() {
        let dir =
            std::env::temp_dir().join(format!("caldera-ds41-tok-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let mut vocab_map = Map::new();
        vocab_map.insert(DS41_BOS.to_string(), json!(0));
        vocab_map.insert(DS41_EOS.to_string(), json!(1));
        for b in 0..=255u8 {
            vocab_map.insert(byte_to_gpt2_char(b).to_string(), json!(2 + b as usize));
        }
        vocab_map.insert("ab".to_string(), json!(258));
        vocab_map.insert(DS41_USER.to_string(), json!(259));
        vocab_map.insert(DS41_ASSISTANT.to_string(), json!(260));
        vocab_map.insert(DS41_THINK_OPEN.to_string(), json!(261));
        vocab_map.insert(DS41_THINK_CLOSE.to_string(), json!(262));
        vocab_map.insert(DS41_SYSTEM.to_string(), json!(263));
        vocab_map.insert(DS41_DSML_TOKEN.to_string(), json!(264));

        let mut tt = vec![1i32; 265];
        tt[0] = 3;
        tt[1] = 3;
        for slot in &mut tt[259..265] {
            *slot = 4;
        }
        fs::write(
            dir.join("vocab.json"),
            serde_json::to_string(&Value::Object(vocab_map)).unwrap(),
        )
        .unwrap();
        fs::write(dir.join("merges.txt"), "a b\n").unwrap();
        fs::write(
            dir.join("token_type.json"),
            serde_json::to_string(&tt).unwrap(),
        )
        .unwrap();

        let codec = DeepSeekV41Codec::from_path(&dir).unwrap();
        assert_eq!(codec.dialect(), ChatDialect::DeepSeekV41);
        assert_eq!(codec.bos_token_id(), Some(0));
        assert_eq!(codec.eos_token_ids(), &[1]);
        assert_eq!(codec.encode_plain("ab").unwrap(), vec![258]);
        let _ = fs::remove_dir_all(&dir);

        let gguf_path =
            std::env::temp_dir().join(format!("caldera-ds41-gguf-tok-{}.gguf", std::process::id()));
        let gguf_bytes = build_minimal_ds41_tok_gguf();
        fs::write(&gguf_path, &gguf_bytes).unwrap();
        let gguf_codec = DeepSeekV41Codec::from_path(&gguf_path).unwrap();
        assert_eq!(gguf_codec.bos_token_id(), Some(0));
        assert_eq!(gguf_codec.eos_token_ids(), &[1]);
        assert_eq!(gguf_codec.encode_plain("ab").unwrap(), vec![258]);
        let _ = fs::remove_file(&gguf_path);
    }

    fn build_minimal_ds41_tok_gguf() -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&7u64.to_le_bytes());

        let push_str = |buf: &mut Vec<u8>, s: &str| {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        };
        let push_kv_str = |buf: &mut Vec<u8>, k: &str, v: &str| {
            push_str(buf, k);
            buf.extend_from_slice(&8u32.to_le_bytes());
            push_str(buf, v);
        };
        let push_kv_u32 = |buf: &mut Vec<u8>, k: &str, v: u32| {
            push_str(buf, k);
            buf.extend_from_slice(&4u32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        };

        push_kv_str(&mut out, "general.architecture", "deepseek41");
        push_kv_str(&mut out, "tokenizer.ggml.model", "gpt2");
        push_kv_u32(&mut out, "tokenizer.ggml.bos_token_id", 0);
        push_kv_u32(&mut out, "tokenizer.ggml.eos_token_id", 1);

        let mut tokens: Vec<String> = vec![DS41_BOS.to_string(), DS41_EOS.to_string()];
        for b in 0..=255u8 {
            tokens.push(byte_to_gpt2_char(b).to_string());
        }
        tokens.push("ab".to_string());
        tokens.push(DS41_USER.to_string());
        tokens.push(DS41_ASSISTANT.to_string());
        tokens.push(DS41_THINK_OPEN.to_string());
        tokens.push(DS41_THINK_CLOSE.to_string());
        tokens.push(DS41_SYSTEM.to_string());
        tokens.push(DS41_DSML_TOKEN.to_string());

        push_str(&mut out, "tokenizer.ggml.tokens");
        out.extend_from_slice(&9u32.to_le_bytes());
        out.extend_from_slice(&8u32.to_le_bytes());
        out.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
        for t in &tokens {
            push_str(&mut out, t);
        }

        push_str(&mut out, "tokenizer.ggml.merges");
        out.extend_from_slice(&9u32.to_le_bytes());
        out.extend_from_slice(&8u32.to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes());
        push_str(&mut out, "a b");

        let mut tt = vec![1i32; tokens.len()];
        tt[0] = 3;
        tt[1] = 3;
        for slot in &mut tt[259..] {
            *slot = 4;
        }
        push_str(&mut out, "tokenizer.ggml.token_type");
        out.extend_from_slice(&9u32.to_le_bytes());
        out.extend_from_slice(&5u32.to_le_bytes());
        out.extend_from_slice(&(tt.len() as u64).to_le_bytes());
        for &v in &tt {
            out.extend_from_slice(&v.to_le_bytes());
        }

        let rem = out.len() % 32;
        if rem != 0 {
            out.resize(out.len() + (32 - rem), 0);
        }
        out
    }

    #[test]
    fn dsml_v41_streaming_parser_and_profile_handle_multi_invoke_and_unescaping() {
        assert_eq!(
            unescape_dsml_param_value(
                "code &lt;/\u{ff5c}DSML\u{ff5c} parameter> and &amp;lt;/\u{ff5c}DSML\u{ff5c} parameter>",
                DS41_PARAM_CLOSE
            ),
            "code </\u{ff5c}DSML\u{ff5c} parameter> and &lt;/\u{ff5c}DSML\u{ff5c} parameter>"
        );

        let stream = format!(
            "<think>plan</think>Checking.\n\n{DS41_CALLS_OPEN}\n{DS41_INVOKE_OPEN_PREFIX}get_weather\">\n{DS41_PARAM_OPEN_PREFIX}city\" string=\"true\">Paris &lt;/\u{ff5c}DSML\u{ff5c} parameter> \"ok</\u{ff5c}DSML\u{ff5c} parameter>\n{DS41_PARAM_OPEN_PREFIX}days\" string=\"false\">3</\u{ff5c}DSML\u{ff5c} parameter>\n{DS41_INVOKE_CLOSE}\n{DS41_INVOKE_OPEN_PREFIX}get_weather\">\n{DS41_PARAM_OPEN_PREFIX}city\" string=\"true\">Tokyo</\u{ff5c}DSML\u{ff5c} parameter>\n{DS41_INVOKE_CLOSE}\n{DS41_CALLS_CLOSE}"
        );

        let tools = vec![weather_tool()];
        for chunk_chars in [1usize, 3, 11, stream.len()] {
            let mut cfg = ToolParserConfig::new(ChatDialect::DeepSeekV41);
            cfg.tools = tools.clone();
            cfg.stream_tools = true;
            let mut parser = StreamingToolParser::new(cfg);

            let mut think = String::new();
            let mut text = String::new();
            let mut complete = Vec::new();
            let mut starts = Vec::new();
            let mut arg_streams: HashMap<usize, String> = HashMap::new();

            let chars: Vec<char> = stream.chars().collect();
            for ch_slice in chars.chunks(chunk_chars) {
                let s: String = ch_slice.iter().collect();
                let step = parser.push_text(&s);
                assert_eq!(step.recovery, RecoveryAction::None);
                for ev in step.events {
                    match ev {
                        ParseEvent::ThinkingDelta(t) => think.push_str(&t),
                        ParseEvent::TextDelta(t) => text.push_str(&t),
                        ParseEvent::ToolCallStart { index, name, .. } => {
                            starts.push((index, name));
                        }
                        ParseEvent::ToolCallArgsDelta { index, delta, .. } => {
                            arg_streams.entry(index).or_default().push_str(&delta);
                        }
                        ParseEvent::ToolCallComplete(c) => complete.push(c),
                        ParseEvent::ToolCallAborted { .. } => {
                            panic!("unexpected abort chunk={chunk_chars}");
                        }
                    }
                }
            }
            for ev in parser.finish() {
                if let ParseEvent::ToolCallAborted { .. } = ev {
                    panic!("unexpected abort on finish chunk={chunk_chars}");
                }
            }
            assert_eq!(think, "plan");
            assert_eq!(text, "Checking.\n\n");
            assert_eq!(
                starts,
                vec![(0, "get_weather".into()), (1, "get_weather".into())]
            );
            assert_eq!(complete.len(), 2);
            assert_eq!(
                complete[0].arguments,
                json!({"city": "Paris </\u{ff5c}DSML\u{ff5c} parameter> \"ok", "days": 3})
            );
            assert_eq!(complete[1].arguments, json!({"city": "Tokyo"}));
            let streamed_0: Value = serde_json::from_str(&arg_streams[&0]).unwrap();
            let streamed_1: Value = serde_json::from_str(&arg_streams[&1]).unwrap();
            assert_eq!(streamed_0, complete[0].arguments);
            assert_eq!(streamed_1, complete[1].arguments);
        }

        let profile = DialectProfile::from_name("deepseek_v41_dsml", &crate::NoVocab).unwrap();
        let mut p = ProfileStreamParser::new(profile, tools);
        let mut evs = Vec::new();
        for b in stream.as_bytes().chunks(2) {
            evs.extend(p.feed_bytes(b));
        }
        evs.extend(p.finish());
        let calls: Vec<_> = evs
            .into_iter()
            .filter_map(|e| match e {
                ParseEvent::ToolCallComplete(c) => Some(c),
                _ => None,
            })
            .collect();
        assert_eq!(calls.len(), 2);
        assert_eq!(
            calls[0].arguments,
            json!({"city": "Paris </\u{ff5c}DSML\u{ff5c} parameter> \"ok", "days": 3})
        );
        assert_eq!(calls[1].arguments, json!({"city": "Tokyo"}));
    }

    #[test]
    fn dsml_v41_grammar_engine_compiles_and_validates() {
        let codec = build_synthetic_ds41_codec();
        let engine = GrammarEngine::from_chat_codec(&codec).unwrap();
        let spec = GrammarSpec::ForcedToolCalls {
            tools: vec![weather_tool()],
            dialect: ChatDialect::DeepSeekV41,
        };
        let mut matcher = engine.create_matcher(&spec).unwrap();
        let valid = format!(
            "{DS41_CALLS_OPEN}\n{DS41_INVOKE_OPEN_PREFIX}get_weather\">\n{DS41_PARAM_OPEN_PREFIX}city\" string=\"true\">Paris</\u{ff5c}DSML\u{ff5c} parameter>\n{DS41_PARAM_OPEN_PREFIX}days\" string=\"false\">2</\u{ff5c}DSML\u{ff5c} parameter>\n{DS41_INVOKE_CLOSE}\n{DS41_CALLS_CLOSE}"
        );
        let toks = codec.encode_with_specials(&valid).unwrap();
        for tok in toks {
            let mask = matcher.compute_mask().unwrap();
            assert!(
                mask.is_allowed(tok),
                "token {tok} ({:?}) rejected by DS41 DSML grammar",
                codec.id_to_token(tok)
            );
            matcher.consume_token(tok).unwrap();
        }
        assert!(matcher.is_accepting().unwrap());
    }

    #[test]
    fn real_deepseek41_tokenizer_matches_xolotl_golden_ids_when_env_set() {
        let Ok(root) = std::env::var("CALDERA_TEST_DS41_DIR") else {
            return;
        };
        let tok_dir = Path::new(&root).join("tokenizer");
        if !tok_dir.exists() {
            return;
        }
        let codec = DeepSeekV41Codec::from_xolotl_dir(&tok_dir).unwrap();
        assert_eq!(codec.vocab_size(), 129_280);
        assert_eq!(codec.bos_token_id(), Some(0));
        assert_eq!(codec.eos_token_ids(), &[1]);
        assert_eq!(codec.token_to_id(DS41_SYSTEM), Some(128_799));
        assert_eq!(codec.token_to_id(DS41_USER), Some(128_803));
        assert_eq!(codec.token_to_id(DS41_ASSISTANT), Some(128_804));
        assert_eq!(codec.token_to_id(DS41_THINK_OPEN), Some(128_821));
        assert_eq!(codec.token_to_id(DS41_THINK_CLOSE), Some(128_822));
        assert_eq!(codec.token_to_id(DS41_DSML_TOKEN), Some(128_825));
        assert_eq!(codec.token_to_id(DS41_LATEST_REMINDER), Some(128_828));
        assert_eq!(codec.image_token_id(), Some(129_264));

        let golden: [(&str, &[u32]); 6] = [
            ("Hello, world!", &[19923, 14, 2058, 3]),
            ("0123456789", &[16993, 18014, 27183, 27]),
            (
                "abc漢字defかなカナ12345",
                &[32372, 29069, 2024, 3465, 49534, 15961, 27071, 6895, 1883],
            ),
            ("café naïve e\u{0301}", &[69, 2797, 619, 112752, 312, 17793]),
            (
                "foo_bar(x=42)\r\n  return [1, 2, 3]\n",
                &[
                    40897, 100869, 4042, 31, 3180, 11, 204, 201, 223, 1354, 764, 19, 14, 223, 20,
                    14, 223, 21, 2296,
                ],
            ),
            (
                "Emoji: 🚀🔥✨ done.",
                &[6962, 82644, 28, 7351, 251, 225, 115840, 57398, 3989, 16],
            ),
        ];

        for (text, expected_ids) in golden {
            let ids = codec.encode_plain(text).unwrap();
            assert_eq!(ids.as_slice(), expected_ids, "mismatch on {text:?}");
            let decoded = codec.decode(&ids).unwrap();
            assert_eq!(decoded, text, "decode mismatch on {text:?}");
        }

        let req = ChatRenderRequest {
            messages: vec![
                ChatMessage::system("Be brief."),
                ChatMessage::user("Weather in Paris?"),
            ],
            tools: Vec::new(),
            add_generation_prompt: true,
            enable_thinking: Some(false),
            ..Default::default()
        };
        let encoded = codec.encode_chat(&req).unwrap();
        assert_eq!(encoded.tokens[0], 0);
        assert_eq!(encoded.tokens[1], 128_799);
        assert_eq!(
            &encoded.tokens[encoded.tokens.len() - 2..],
            &[128_804, 128_822]
        );
        assert_eq!(codec.decode_raw(&encoded.tokens).unwrap(), encoded.rendered);
    }
}
