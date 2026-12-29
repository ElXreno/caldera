use crate::vision::{ChatContentPart, ImageAttachment};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ChatDialect {
    Llama,
    Qwen,
    MistralTekken,
    MuseGlimmer,
    #[serde(rename = "deepseek-v41")]
    DeepSeekV41,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DialectTags {
    pub think_open: &'static str,
    pub think_close: &'static str,
    pub alt_think_open: Option<&'static str>,
    pub alt_think_close: Option<&'static str>,
    pub tool_call_open: &'static str,
    pub tool_call_close: Option<&'static str>,
    pub tool_args_separator: Option<&'static str>,
    pub default_eos_tokens: &'static [&'static str],
}

impl ChatDialect {
    pub const fn as_str(self) -> &'static str {
        match self {
            ChatDialect::Llama => "llama",
            ChatDialect::Qwen => "qwen",
            ChatDialect::MistralTekken => "mistral-tekken",
            ChatDialect::MuseGlimmer => "muse-glimmer",
            ChatDialect::DeepSeekV41 => "deepseek-v41",
        }
    }

    pub const fn tags(self) -> DialectTags {
        match self {
            ChatDialect::Llama => DialectTags {
                think_open: "<think>",
                think_close: "</think>",
                alt_think_open: None,
                alt_think_close: None,
                tool_call_open: "<tool_call>",
                tool_call_close: Some("</tool_call>"),
                tool_args_separator: None,
                default_eos_tokens: &["<|eot_id|>", "<|end_of_text|>", "<|eom_id|>"],
            },
            ChatDialect::Qwen => DialectTags {
                think_open: "<think>",
                think_close: "</think>",
                alt_think_open: None,
                alt_think_close: None,
                tool_call_open: "<tool_call>",
                tool_call_close: Some("</tool_call>"),
                tool_args_separator: None,
                default_eos_tokens: &["<|im_end|>", "<|endoftext|>"],
            },
            ChatDialect::MistralTekken => DialectTags {
                think_open: "<think>",
                think_close: "</think>",
                alt_think_open: Some("[THINK]"),
                alt_think_close: Some("[/THINK]"),
                tool_call_open: "[TOOL_CALLS]",
                tool_call_close: None,
                tool_args_separator: Some("[ARGS]"),
                default_eos_tokens: &["</s>"],
            },
            ChatDialect::MuseGlimmer => DialectTags {
                think_open: " to=self<|message|>",
                think_close: "<|eom|>",
                alt_think_open: None,
                alt_think_close: None,
                tool_call_open: "<atem:function_calls>",
                tool_call_close: Some("</atem:function_calls>"),
                tool_args_separator: None,
                default_eos_tokens: &["<|eot|>", "<|end_of_text|>"],
            },
            ChatDialect::DeepSeekV41 => DialectTags {
                think_open: "<think>",
                think_close: "</think>",
                alt_think_open: None,
                alt_think_close: None,
                tool_call_open: "<\u{ff5c}DSML\u{ff5c} calls>",
                tool_call_close: Some("</\u{ff5c}DSML\u{ff5c} calls>"),
                tool_args_separator: None,
                default_eos_tokens: &["<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}>"],
            },
        }
    }

    pub fn detect(template: Option<&str>, special_tokens: &[String]) -> Self {
        let has_token = |needle: &str| {
            special_tokens.iter().any(|t| t == needle)
                || template.is_some_and(|tpl| tpl.contains(needle))
        };
        if has_token("<\u{ff5c}DSML\u{ff5c} calls>")
            || (has_token("<\u{ff5c}User\u{ff5c}>") && has_token("<\u{ff5c}Assistant\u{ff5c}>"))
            || has_token("<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}>")
        {
            return ChatDialect::DeepSeekV41;
        }
        if has_token("<atem:function_calls>")
            || (has_token("<|start|>") && has_token("<|message|>") && has_token("<|eom|>"))
        {
            return ChatDialect::MuseGlimmer;
        }
        if has_token("[TOOL_CALLS]") || has_token("[INST]") || has_token("[/INST]") {
            return ChatDialect::MistralTekken;
        }
        if has_token("<|im_start|>") || has_token("<|im_end|>") {
            return ChatDialect::Qwen;
        }
        if has_token("<|start_header_id|>")
            || has_token("<|eot_id|>")
            || has_token("<|begin_of_text|>")
        {
            return ChatDialect::Llama;
        }
        ChatDialect::Qwen
    }

    pub const fn default_template(self) -> &'static str {
        match self {
            ChatDialect::Qwen => QWEN_DEFAULT_TEMPLATE,
            ChatDialect::Llama => LLAMA_DEFAULT_TEMPLATE,
            ChatDialect::MistralTekken => MISTRAL_TEKKEN_DEFAULT_TEMPLATE,
            ChatDialect::MuseGlimmer => MUSE_GLIMMER_DEFAULT_TEMPLATE,
            ChatDialect::DeepSeekV41 => DEEPSEEK_V41_DEFAULT_TEMPLATE,
        }
    }

    pub fn profile(
        self,
        vocab: &impl crate::profile::VocabLookup,
    ) -> crate::profile::DialectProfile {
        crate::profile::DialectProfile::for_dialect(self, vocab)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChatRole {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolDefinition {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default = "default_object_schema")]
    pub parameters: Value,
}

fn default_object_schema() -> Value {
    serde_json::json!({ "type": "object", "properties": {} })
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: Value,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: ChatRole,
    pub content: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub deferred_tools: Vec<ToolDefinition>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<ImageAttachment>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub content_parts: Vec<ChatContentPart>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub is_error: bool,
}

impl ChatMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::System,
            content: content.into(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
            reasoning_content: None,
            deferred_tools: Vec::new(),
            images: Vec::new(),
            content_parts: Vec::new(),
            is_error: false,
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::User,
            content: content.into(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
            reasoning_content: None,
            deferred_tools: Vec::new(),
            images: Vec::new(),
            content_parts: Vec::new(),
            is_error: false,
        }
    }

    pub fn user_with_images(content: impl Into<String>, images: Vec<ImageAttachment>) -> Self {
        let text = content.into();
        let mut content_parts = Vec::with_capacity(images.len() + usize::from(!text.is_empty()));
        for img in &images {
            content_parts.push(ChatContentPart::Image { image: img.clone() });
        }
        if !text.is_empty() {
            content_parts.push(ChatContentPart::Text { text: text.clone() });
        }
        Self {
            role: ChatRole::User,
            content: text,
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
            reasoning_content: None,
            deferred_tools: Vec::new(),
            images,
            content_parts,
            is_error: false,
        }
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::Assistant,
            content: content.into(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
            reasoning_content: None,
            deferred_tools: Vec::new(),
            images: Vec::new(),
            content_parts: Vec::new(),
            is_error: false,
        }
    }

    pub fn tool_result(tool_call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::Tool,
            content: content.into(),
            tool_calls: Vec::new(),
            tool_call_id: Some(tool_call_id.into()),
            name: None,
            reasoning_content: None,
            deferred_tools: Vec::new(),
            images: Vec::new(),
            content_parts: Vec::new(),
            is_error: false,
        }
    }

    pub fn has_images(&self) -> bool {
        !self.images.is_empty()
            || self
                .content_parts
                .iter()
                .any(|p| matches!(p, ChatContentPart::Image { .. }))
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ChatRenderRequest {
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub tools: Vec<ToolDefinition>,
    pub add_generation_prompt: bool,
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub json_schema: Option<Value>,
}

const QWEN_DEFAULT_TEMPLATE: &str = r#"{%- if tools %}
{{- '<|im_start|>system\n' }}
{%- if messages and messages[0].role == 'system' %}
{{- messages[0].content + '\n\n' }}
{%- endif %}
{{- '# Tools\n\n<tools>\n' }}
{%- for tool in tools %}
{{- tool | tojson }}
{{- '\n' }}
{%- endfor %}
{{- '</tools>\n\nFor each function call, return a json object within <tool_call></tool_call> XML tags:\n<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call><|im_end|>\n' }}
{%- elif messages and messages[0].role == 'system' %}
{{- '<|im_start|>system\n' + messages[0].content + '<|im_end|>\n' }}
{%- endif %}
{%- for message in messages %}
{%- if loop.first and message.role == 'system' %}
{%- elif message.role == 'user' or message.role == 'system' %}
{{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>\n' }}
{%- elif message.role == 'assistant' %}
{{- '<|im_start|>assistant\n' }}
{%- if message.reasoning_content %}
{{- '<think>\n' + message.reasoning_content + '\n</think>\n\n' }}
{%- endif %}
{{- message.content }}
{%- for tool_call in message.tool_calls %}
{{- '\n<tool_call>\n{"name": "' + tool_call.name + '", "arguments": ' + (tool_call.arguments | tojson) + '}\n</tool_call>' }}
{%- endfor %}
{{- '<|im_end|>\n' }}
{%- elif message.role == 'tool' %}
{{- '<|im_start|>user\n' }}
{%- if message.deferred_tools %}
{{- '<tools>\n' }}
{%- for dt in message.deferred_tools %}
{{- (dt | tojson) + '\n' }}
{%- endfor %}
{{- '</tools>\n' }}
{%- endif %}
{%- if message.is_error %}
{{- '<tool_response error="true">\n' + message.content + '\n</tool_response><|im_end|>\n' }}
{%- else %}
{{- '<tool_response>\n' + message.content + '\n</tool_response><|im_end|>\n' }}
{%- endif %}
{%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
{{- '<|im_start|>assistant\n' }}
{%- if enable_thinking is defined and enable_thinking is sameas false %}
{{- '<think>\n\n</think>\n\n' }}
{%- endif %}
{%- endif %}"#;

const LLAMA_DEFAULT_TEMPLATE: &str = r#"{{- bos_token if bos_token else '<|begin_of_text|>' }}
{%- for message in messages %}
{%- if message.role == 'system' %}
{{- '<|start_header_id|>system<|end_header_id|>\n\n' + message.content }}
{%- if tools %}
{{- '\n\nAvailable tools:\n' + (tools | tojson) }}
{%- endif %}
{{- '<|eot_id|>' }}
{%- elif message.role == 'user' %}
{%- if loop.first and tools %}
{{- '<|start_header_id|>system<|end_header_id|>\n\nAvailable tools:\n' + (tools | tojson) + '<|eot_id|>' }}
{%- endif %}
{{- '<|start_header_id|>user<|end_header_id|>\n\n' + message.content + '<|eot_id|>' }}
{%- elif message.role == 'assistant' %}
{{- '<|start_header_id|>assistant<|end_header_id|>\n\n' }}
{%- if message.reasoning_content %}
{{- '<think>' + message.reasoning_content + '</think>' }}
{%- endif %}
{{- message.content }}
{%- for tool_call in message.tool_calls %}
{{- '<tool_call>{"name": "' + tool_call.name + '", "arguments": ' + (tool_call.arguments | tojson) + '}</tool_call>' }}
{%- endfor %}
{{- '<|eot_id|>' }}
{%- elif message.role == 'tool' %}
{{- '<|start_header_id|>ipython<|end_header_id|>\n\n' }}
{%- if message.deferred_tools %}
{{- 'Available tools:\n' + (message.deferred_tools | tojson) + '\n\n' }}
{%- endif %}
{%- if message.is_error %}
{{- '[ERROR] ' }}
{%- endif %}
{{- message.content + '<|eot_id|>' }}
{%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
{{- '<|start_header_id|>assistant<|end_header_id|>\n\n' }}
{%- endif %}"#;

const MISTRAL_TEKKEN_DEFAULT_TEMPLATE: &str = r#"{{- bos_token if bos_token else '<s>' }}
{%- if messages and messages[0].role == 'system' %}
{{- '[SYSTEM_PROMPT]' + messages[0].content + '[/SYSTEM_PROMPT]' }}
{%- endif %}
{%- if tools %}
{{- '[AVAILABLE_TOOLS]' + (tools | tojson) + '[/AVAILABLE_TOOLS]' }}
{%- endif %}
{%- set eff = reasoning_effort if reasoning_effort else ('none' if (enable_thinking is defined and enable_thinking is sameas false) else none) %}
{%- if eff or json_schema %}
{{- '[MODEL_SETTINGS]{' }}
{%- if eff %}{{- '"reasoning_effort": ' + (eff | tojson) }}{%- if json_schema %}{{- ', ' }}{%- endif %}{%- endif %}
{%- if json_schema %}{{- '"json_schema": ' + (json_schema | tojson) }}{%- endif %}
{{- '}[/MODEL_SETTINGS]' }}
{%- endif %}
{%- for message in messages %}
{%- if loop.first and message.role == 'system' %}
{%- elif message.role == 'system' %}
{{- '[SYSTEM_PROMPT]' + message.content + '[/SYSTEM_PROMPT]' }}
{%- elif message.role == 'user' %}
{{- '[INST]' + message.content + '[/INST]' }}
{%- elif message.role == 'assistant' %}
{%- if message.reasoning_content %}
{{- '[THINK]' + message.reasoning_content + '[/THINK]' }}
{%- endif %}
{{- message.content }}
{%- for tool_call in message.tool_calls %}
{{- '[TOOL_CALLS]' + tool_call.name + '[ARGS]' + (tool_call.arguments | tojson) }}
{%- endfor %}
{{- eos_token if eos_token else '</s>' }}
{%- elif message.role == 'tool' %}
{%- if message.deferred_tools %}{{- '[AVAILABLE_TOOLS]' + (message.deferred_tools | tojson) + '[/AVAILABLE_TOOLS]' }}{%- endif %}
{%- if message.is_error %}
{{- '[TOOL_RESULTS][ERROR] ' + message.content + '[/TOOL_RESULTS]' }}
{%- else %}
{{- '[TOOL_RESULTS]' + message.content + '[/TOOL_RESULTS]' }}
{%- endif %}
{%- endif %}
{%- endfor %}"#;

const MUSE_GLIMMER_DEFAULT_TEMPLATE: &str = r#"{{- bos_token if bos_token else '<|begin_of_text|>' }}
{%- set eff = reasoning_effort if reasoning_effort else ('low' if (enable_thinking is defined and enable_thinking is sameas false) else 'xhigh') %}
{%- set strength = 8 if eff == 'low' else (32 if eff == 'medium' else (256 if eff == 'high' else 512)) %}
{{- '<|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nReasoning strength: ' ~ strength ~ '.' }}
{%- if tools %}
{{- '\n\nAvailable tools:\n' ~ (tools | tojson) }}
{%- endif %}
{{- '<|eot|>' }}
{%- for message in messages %}
{%- if message.role == 'system' %}
{{- '<|start|>system<|message|>' ~ message.content ~ '<|eot|>' }}
{%- elif message.role == 'user' %}
{{- '<|start|>user<|message|>' }}
{%- if message.content is string %}
{{- message.content }}
{%- else %}
{%- for part in message.content %}
{%- if part.type == 'image' %}{{- '<|patch|>' }}{%- elif part.type == 'text' %}{{- part.text }}{%- endif %}
{%- endfor %}
{%- endif %}
{{- '<|eot|>' }}
{%- elif message.role == 'assistant' %}
{%- if message.reasoning_content %}
{{- '<|start|>assistant to=self<|message|>' ~ message.reasoning_content ~ '<|eom|>' }}
{%- endif %}
{%- if message.tool_calls %}
{%- if message.content %}
{{- '<|start|>assistant to=commentary<|message|>' ~ message.content ~ '<|eom|>' }}
{%- endif %}
{%- for tc in message.tool_calls %}
{{- '<|start|>assistant to=' ~ tc.function.name ~ '<|message|><atem:function_calls>\n<atem:invoke name="' ~ tc.function.name ~ '">\n' }}
{%- for k, v in tc.function.arguments.items() %}
{{- '<atem:parameter name="' ~ k ~ '">' ~ (v if v is string else (v | tojson)) ~ '</atem:parameter>\n' }}
{%- endfor %}
{{- '</atem:invoke>\n</atem:function_calls>' ~ ('<|eot|>' if loop.last else '<|eom|>') }}
{%- endfor %}
{%- else %}
{{- '<|start|>assistant to=user<|message|>' ~ message.content ~ '<|eot|>' }}
{%- endif %}
{%- elif message.role == 'tool' %}
{%- set tname = message.name if message.name else 'tool' %}
{{- '<|start|>tool ' ~ tname ~ '<|message|>' }}
{%- if message.deferred_tools %}
{{- '<available_tools>\n' ~ (message.deferred_tools | tojson) ~ '\n</available_tools>\n' }}
{%- endif %}
{%- if message.is_error %}
{{- '<tool_output name="' ~ tname ~ '" is_error="true">\n' ~ message.content ~ '\n</tool_output><|eot|>' }}
{%- else %}
{{- '<tool_output name="' ~ tname ~ '">\n' ~ message.content ~ '\n</tool_output><|eot|>' }}
{%- endif %}
{%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
{{- '<|start|>assistant' }}
{%- endif %}"#;

const DEEPSEEK_V41_DEFAULT_TEMPLATE: &str = r#"{{- bos_token if bos_token else '<｜begin▁of▁sentence｜>' }}
{%- set thinking = false if (enable_thinking is defined and enable_thinking is sameas false) else true %}
{%- set effort_str = (reasoning_effort | string | lower) if reasoning_effort is defined and reasoning_effort is not none else 'high' %}
{%- if effort_str in ['none', 'off', 'disabled', 'false', '0'] %}
{%- set thinking = false %}
{%- endif %}
{%- set budget = 50 if effort_str in ['minimal', 'low'] else (62 if effort_str == 'medium' else (100 if effort_str in ['max', 'maximum'] else (effort_str | int if effort_str | int >= 1 and effort_str | int <= 100 else 75))) %}
{%- if thinking or (messages and messages[0].role == 'system') or tools or json_schema %}
{{- '<｜System｜>' }}
{%- if thinking %}
{{- 'Reasoning Effort: ' ~ budget ~ ' (range 1-100, the higher the value, the more thorough the reasoning)\n\n' }}
{%- endif %}
{%- if messages and messages[0].role == 'system' %}
{{- messages[0].content }}
{%- endif %}
{%- if tools %}
{{- '\n\n## Tools\n\nYou have access to a set of tools to help answer the user\'s question. You can invoke tools by writing a "<｜DSML｜ calls>" block like the following:\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="$TOOL_NAME">\n<｜DSML｜ parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</｜DSML｜ parameter>\n...\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name="$TOOL_NAME2">\n...\n</｜DSML｜ invoke>\n</｜DSML｜ calls>\n\nString parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.\n\nIf thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\nOtherwise, output directly after </think> with tool calls or final response.\n\n### Available Tool Schemas\n\n' }}
{%- for tool in tools %}
{{- tool.function | tojson }}
{%- if not loop.last %}{{- '\n' }}{%- endif %}
{%- endfor %}
{{- '\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n' }}
{%- endif %}
{%- if json_schema %}
{{- '\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n' ~ (json_schema | tojson) }}
{%- endif %}
{%- endif %}
{%- for message in messages %}
{%- if loop.first and message.role == 'system' %}
{%- elif message.role == 'system' %}
{{- '<｜System｜>' ~ message.content }}
{%- elif message.role == 'user' %}
{{- '<｜User｜>' ~ message.content }}
{%- elif message.role == 'tool' %}
{{- '<｜User｜><tool_result>' ~ message.content ~ '</tool_result>' }}
{%- elif message.role == 'assistant' %}
{{- '<｜Assistant｜>' }}
{%- if thinking %}
{{- '<think>' ~ (message.reasoning_content if message.reasoning_content else '') ~ '</think>' }}
{%- else %}
{{- '</think>' }}
{%- endif %}
{{- message.content }}
{%- if message.tool_calls %}
{{- '\n\n<｜DSML｜ calls>\n' }}
{%- for tc in message.tool_calls %}
{{- '<｜DSML｜ invoke name="' ~ tc.name ~ '">\n' }}
{%- for k, v in tc.arguments.items() %}
{%- if v is string %}
{{- '<｜DSML｜ parameter name="' ~ k ~ '" string="true">' ~ v ~ '</｜DSML｜ parameter>' }}
{%- else %}
{{- '<｜DSML｜ parameter name="' ~ k ~ '" string="false">' ~ (v | tojson) ~ '</｜DSML｜ parameter>' }}
{%- endif %}
{%- if not loop.last %}{{- '\n' }}{%- endif %}
{%- endfor %}
{{- '\n</｜DSML｜ invoke>' }}
{%- if not loop.last %}{{- '\n' }}{%- endif %}
{%- endfor %}
{{- '\n</｜DSML｜ calls>' }}
{%- endif %}
{{- eos_token if eos_token else '<｜end▁of▁sentence｜>' }}
{%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
{{- '<｜Assistant｜>' ~ ('<think>' if thinking else '</think>') }}
{%- endif %}"#;
