use crate::CodecError;
use crate::dialect::{ChatDialect, ChatMessage, ChatRenderRequest, ChatRole, ToolDefinition};
use crate::vision::{
    ChatContentPart, ImageAttachment, MistralVisionTokenSpec, PendingImageEntry,
    format_mistral_image_block_str, plan_mistral_image_cells, probe_image_dimensions,
};
use minijinja::value::{Kwargs, Serde};
use minijinja::{Environment, Error as JinjaError, ErrorKind, Value as JinjaValue, context};
use serde::{Deserialize, Deserializer};
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Default)]
pub struct ChatTemplateField {
    pub default_template: Option<String>,
    pub named: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct TokenizerConfig {
    #[serde(default, deserialize_with = "deserialize_chat_template")]
    pub chat_template: ChatTemplateField,
    #[serde(default, deserialize_with = "deserialize_token_string")]
    pub bos_token: Option<String>,
    #[serde(default, deserialize_with = "deserialize_token_string")]
    pub eos_token: Option<String>,
    #[serde(default, deserialize_with = "deserialize_token_string")]
    pub pad_token: Option<String>,
    #[serde(default, deserialize_with = "deserialize_token_string")]
    pub unk_token: Option<String>,
    #[serde(default)]
    pub model_max_length: Option<usize>,
}

fn deserialize_token_string<'de, D>(deserializer: D) -> Result<Option<String>, D::Error>
where
    D: Deserializer<'de>,
{
    let raw: Option<Value> = Option::deserialize(deserializer)?;
    Ok(raw.and_then(|v| match v {
        Value::String(s) => Some(s),
        Value::Object(mut m) => m
            .remove("content")
            .and_then(|c| c.as_str().map(ToOwned::to_owned)),
        _ => None,
    }))
}

fn deserialize_chat_template<'de, D>(deserializer: D) -> Result<ChatTemplateField, D::Error>
where
    D: Deserializer<'de>,
{
    let raw: Option<Value> = Option::deserialize(deserializer)?;
    let mut field = ChatTemplateField::default();
    match raw {
        Some(Value::String(s)) => {
            field.default_template = Some(s);
        }
        Some(Value::Array(items)) => {
            for item in items {
                if let Some(obj) = item.as_object()
                    && let (Some(name), Some(tpl)) = (
                        obj.get("name").and_then(Value::as_str),
                        obj.get("template").and_then(Value::as_str),
                    )
                {
                    if name == "default" || field.default_template.is_none() {
                        field.default_template = Some(tpl.to_string());
                    }
                    field.named.insert(name.to_string(), tpl.to_string());
                }
            }
        }
        _ => {}
    }
    Ok(field)
}

pub const QWEN4_CHAT_PROTOCOL_SENTINEL: &str = "__caldera_qwen4_chat_protocol_v1__";

#[derive(Debug, Clone)]
pub struct ChatTemplateRenderer {
    template_source: String,
    env: Arc<Environment<'static>>,
    dialect: ChatDialect,
    bos_token: Option<String>,
    eos_token: Option<String>,
}

impl ChatTemplateRenderer {
    pub fn new(
        template_source: String,
        dialect: ChatDialect,
        bos_token: Option<String>,
        eos_token: Option<String>,
    ) -> Result<Self, CodecError> {
        let mut env = build_environment();
        if dialect == ChatDialect::MuseGlimmer {
            let pre = crate::glimmer::preprocess_glimmer_jinja(&template_source);
            env.add_template_owned("chat".to_string(), pre)
                .map_err(|e| CodecError::Template(e.to_string()))?;
        } else if template_source != QWEN4_CHAT_PROTOCOL_SENTINEL {
            env.add_template_owned("chat".to_string(), template_source.clone())
                .map_err(|e| CodecError::Template(e.to_string()))?;
        }
        Ok(Self {
            template_source,
            env: Arc::new(env),
            dialect,
            bos_token,
            eos_token,
        })
    }

    pub fn from_dir(
        dir: impl AsRef<Path>,
        dialect_override: Option<ChatDialect>,
    ) -> Result<(Self, Option<TokenizerConfig>), CodecError> {
        let dir = dir.as_ref();
        let config_path = dir.join("tokenizer_config.json");
        let config = if config_path.exists() {
            let raw = fs::read_to_string(&config_path)?;
            Some(
                serde_json::from_str::<TokenizerConfig>(&raw)
                    .map_err(|e| CodecError::Template(e.to_string()))?,
            )
        } else {
            None
        };

        let jinja_path = dir.join("chat_template.jinja");
        let external_tpl = if jinja_path.exists() {
            Some(fs::read_to_string(&jinja_path)?)
        } else {
            config
                .as_ref()
                .and_then(|c| c.chat_template.default_template.clone())
        };

        let dialect =
            dialect_override.unwrap_or_else(|| ChatDialect::detect(external_tpl.as_deref(), &[]));
        let template_source =
            external_tpl.unwrap_or_else(|| dialect.default_template().to_string());

        let bos_token = config.as_ref().and_then(|c| c.bos_token.clone());
        let eos_token = config.as_ref().and_then(|c| c.eos_token.clone());

        let renderer = Self::new(template_source, dialect, bos_token, eos_token)?;
        Ok((renderer, config))
    }

    pub fn dialect(&self) -> ChatDialect {
        self.dialect
    }

    pub fn template_source(&self) -> &str {
        &self.template_source
    }

    pub fn render(&self, request: &ChatRenderRequest) -> Result<String, CodecError> {
        let (rendered, _) = self.render_with_images(request)?;
        Ok(rendered)
    }

    pub fn render_with_images(
        &self,
        request: &ChatRenderRequest,
    ) -> Result<(String, Vec<PendingImageEntry>), CodecError> {
        let default_spec = MistralVisionTokenSpec::default_for_dialect(self.dialect);
        self.render_with_vision_spec(request, Some(default_spec))
    }

    pub fn render_with_vision_spec(
        &self,
        request: &ChatRenderRequest,
        vision_spec: Option<MistralVisionTokenSpec>,
    ) -> Result<(String, Vec<PendingImageEntry>), CodecError> {
        if self.dialect == ChatDialect::MuseGlimmer {
            let bos = self
                .bos_token
                .as_deref()
                .unwrap_or(crate::glimmer::GLIMMER_BOS);
            return crate::glimmer::render_muse_glimmer_with_env(&self.env, bos, request, 4096, 28);
        }
        let spec = vision_spec
            .unwrap_or_else(|| MistralVisionTokenSpec::default_for_dialect(self.dialect));
        if self.template_source == QWEN4_CHAT_PROTOCOL_SENTINEL {
            return render_qwen4_protocol(request, spec);
        }
        let tmpl = self
            .env
            .get_template("chat")
            .map_err(|e| CodecError::Template(e.to_string()))?;

        let mut pending_images: Vec<PendingImageEntry> = Vec::new();
        let mut messages_val: Vec<Value> = Vec::with_capacity(request.messages.len());
        for m in &request.messages {
            let role_str = match m.role {
                ChatRole::System => "system",
                ChatRole::User => "user",
                ChatRole::Assistant => "assistant",
                ChatRole::Tool => "tool",
            };
            let rendered_content =
                render_message_content_with_images(m, self.dialect, spec, &mut pending_images)?;
            let tool_calls: Vec<Value> = m
                .tool_calls
                .iter()
                .map(|tc| {
                    serde_json::json!({
                        "id": tc.id,
                        "type": "function",
                        "name": tc.name,
                        "arguments": tc.arguments,
                        "function": {
                            "name": tc.name,
                            "arguments": tc.arguments,
                        }
                    })
                })
                .collect();
            let mut map = Map::new();
            map.insert("role".to_string(), Value::String(role_str.to_string()));
            map.insert("content".to_string(), Value::String(rendered_content));
            if !tool_calls.is_empty() {
                map.insert("tool_calls".to_string(), Value::Array(tool_calls));
            }
            if let Some(id) = &m.tool_call_id {
                map.insert("tool_call_id".to_string(), Value::String(id.clone()));
            }
            if let Some(name) = &m.name {
                map.insert("name".to_string(), Value::String(name.clone()));
            }
            if let Some(rc) = &m.reasoning_content {
                map.insert("reasoning_content".to_string(), Value::String(rc.clone()));
            }
            if !m.deferred_tools.is_empty() {
                let deferred: Vec<Value> = m
                    .deferred_tools
                    .iter()
                    .map(|t| format_tool_value(t, self.dialect))
                    .collect();
                map.insert("deferred_tools".to_string(), Value::Array(deferred));
            }
            if m.is_error {
                map.insert("is_error".to_string(), Value::Bool(true));
            }
            messages_val.push(Value::Object(map));
        }

        let tools_val: Vec<Value> = request
            .tools
            .iter()
            .map(|t| format_tool_value(t, self.dialect))
            .collect();

        let bos_token = self.bos_token.as_deref().unwrap_or("");
        let eos_token = self.eos_token.as_deref().unwrap_or("");
        let enable_thinking = request.enable_thinking.unwrap_or(true);
        let reasoning_effort = request.reasoning_effort.as_deref().map(|raw| {
            if self.dialect == ChatDialect::MistralTekken {
                normalize_mistral_reasoning_effort(raw)
            } else {
                raw.to_string()
            }
        });

        let ctx = context! {
            messages => Serde(&messages_val),
            tools => Serde(&tools_val),
            add_generation_prompt => request.add_generation_prompt,
            enable_thinking => enable_thinking,
            reasoning_effort => Serde(&reasoning_effort),
            json_schema => Serde(&request.json_schema),
            bos_token => bos_token,
            eos_token => eos_token,
        };

        let rendered = tmpl
            .render(ctx)
            .map_err(|e| CodecError::Template(e.to_string()))?;
        Ok((rendered, pending_images))
    }
}

fn render_message_content_with_images(
    m: &ChatMessage,
    dialect: ChatDialect,
    spec: MistralVisionTokenSpec,
    pending_out: &mut Vec<PendingImageEntry>,
) -> Result<String, CodecError> {
    if !m.has_images() {
        return Ok(m.content.clone());
    }
    if m.role == ChatRole::Assistant {
        return Err(CodecError::Template(
            "an assistant message cannot hold an image".to_string(),
        ));
    }
    enum Piece<'a> {
        Text(&'a str),
        Image(&'a ImageAttachment),
    }
    let mut pieces: Vec<Piece<'_>> = Vec::new();
    if !m.content_parts.is_empty() {
        for part in &m.content_parts {
            match part {
                ChatContentPart::Text { text } => {
                    if !text.is_empty() {
                        pieces.push(Piece::Text(text.as_str()));
                    }
                }
                ChatContentPart::Image { image } => {
                    pieces.push(Piece::Image(image));
                }
            }
        }
    } else {
        for image in &m.images {
            pieces.push(Piece::Image(image));
        }
        if !m.content.is_empty() {
            pieces.push(Piece::Text(m.content.as_str()));
        }
    }

    if dialect == ChatDialect::MistralTekken
        && m.role == ChatRole::User
        && pieces.len() > 1
        && matches!(pieces.last(), Some(Piece::Image(_)))
        && pieces[..pieces.len() - 1]
            .iter()
            .all(|p| matches!(p, Piece::Text(_)))
    {
        let img = pieces.pop().unwrap();
        pieces.insert(0, img);
    }

    let mut out = String::with_capacity(m.content.len() + 256);
    for piece in pieces {
        match piece {
            Piece::Text(t) => out.push_str(t),
            Piece::Image(img) => {
                let (w, h) = probe_image_dimensions(&img.bytes)?;
                let (cols, rows) = plan_mistral_image_cells(w, h, spec)?;
                if dialect == ChatDialect::Qwen {
                    out.push_str("<|vision_start|>");
                    for _ in 0..(cols * rows) {
                        out.push_str("<|image_pad|>");
                    }
                    out.push_str("<|vision_end|>");
                } else {
                    out.push_str(&format_mistral_image_block_str(cols, rows));
                }
                pending_out.push(PendingImageEntry {
                    cols,
                    rows,
                    image: img.clone(),
                });
            }
        }
    }
    Ok(out)
}

pub fn normalize_mistral_reasoning_effort(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "none" => "none".to_string(),
        "minimal" | "low" => "low".to_string(),
        "medium" | "high" => "high".to_string(),
        "xhigh" | "max" | "maximum" => "max".to_string(),
        other => other.to_string(),
    }
}

pub(crate) fn format_tool_value(t: &ToolDefinition, _dialect: ChatDialect) -> Value {
    serde_json::json!({
        "type": "function",
        "function": {
            "name": t.name,
            "description": t.description.clone().unwrap_or_default(),
            "parameters": t.parameters,
        }
    })
}

pub(crate) fn build_jinja_environment() -> Environment<'static> {
    build_environment()
}

fn build_environment() -> Environment<'static> {
    let mut env = Environment::new();
    minijinja_contrib::add_to_environment(&mut env);
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.add_function("raise_exception", raise_exception);
    env.add_function("strftime_now", strftime_now);
    env.add_filter("tojson", hf_tojson);
    env
}

fn raise_exception(msg: String) -> Result<String, JinjaError> {
    Err(JinjaError::new(ErrorKind::InvalidOperation, msg))
}

fn sort_json_keys(val: Value) -> Value {
    match val {
        Value::Object(map) => {
            let mut entries: Vec<(String, Value)> = map
                .into_iter()
                .map(|(k, v)| (k, sort_json_keys(v)))
                .collect();
            entries.sort_by(|a, b| a.0.cmp(&b.0));
            let mut sorted = Map::with_capacity(entries.len());
            for (k, v) in entries {
                sorted.insert(k, v);
            }
            Value::Object(sorted)
        }
        Value::Array(items) => Value::Array(items.into_iter().map(sort_json_keys).collect()),
        other => other,
    }
}

fn escape_non_ascii_json(input: &str) -> String {
    if input.is_ascii() {
        return input.to_string();
    }
    let mut out = String::with_capacity(input.len() + 32);
    for ch in input.chars() {
        if ch.is_ascii() {
            out.push(ch);
        } else {
            let mut units = [0u16; 2];
            for unit in ch.encode_utf16(&mut units) {
                use std::fmt::Write;
                let _ = write!(out, "\\u{unit:04x}");
            }
        }
    }
    out
}

fn hf_tojson(value: JinjaValue, args: Kwargs) -> Result<JinjaValue, JinjaError> {
    let indent: Option<usize> = args.get::<Option<usize>>("indent").unwrap_or(None);
    let ensure_ascii: Option<bool> = args.get::<Option<bool>>("ensure_ascii").unwrap_or(None);
    let sort_keys: Option<bool> = args.get::<Option<bool>>("sort_keys").unwrap_or(None);
    let raw_val: Value = serde_json::to_value(&value)
        .map_err(|e| JinjaError::new(ErrorKind::InvalidOperation, e.to_string()))?;
    let json_val = if sort_keys == Some(true) {
        sort_json_keys(raw_val)
    } else {
        raw_val
    };
    let mut rendered = match indent {
        Some(spaces) => {
            let indent_bytes = vec![b' '; spaces];
            let mut buf = Vec::new();
            let formatter = serde_json::ser::PrettyFormatter::with_indent(&indent_bytes);
            let mut ser = serde_json::Serializer::with_formatter(&mut buf, formatter);
            serde::Serialize::serialize(&json_val, &mut ser)
                .map_err(|e| JinjaError::new(ErrorKind::InvalidOperation, e.to_string()))?;
            String::from_utf8(buf)
                .map_err(|e| JinjaError::new(ErrorKind::InvalidOperation, e.to_string()))?
        }
        None => serde_json::to_string(&json_val)
            .map_err(|e| JinjaError::new(ErrorKind::InvalidOperation, e.to_string()))?,
    };
    if ensure_ascii == Some(true) {
        rendered = escape_non_ascii_json(&rendered);
    }
    Ok(JinjaValue::from_safe_string(rendered))
}

fn strftime_now(fmt: String) -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let days = (secs / 86_400) as i64;
    let (year, month, day) = civil_from_days(days);
    let rem = secs % 86_400;
    let hour = rem / 3600;
    let min = (rem % 3600) / 60;
    let sec = rem % 60;
    let month_abbr = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ][(month.saturating_sub(1) as usize).min(11)];
    let month_full = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ][(month.saturating_sub(1) as usize).min(11)];

    fmt.replace("%Y", &format!("{year:04}"))
        .replace("%m", &format!("{month:02}"))
        .replace("%d", &format!("{day:02}"))
        .replace("%b", month_abbr)
        .replace("%B", month_full)
        .replace("%H", &format!("{hour:02}"))
        .replace("%M", &format!("{min:02}"))
        .replace("%S", &format!("{sec:02}"))
}

fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    (year, m as u32, d as u32)
}

fn normalize_qwen4_reasoning_effort(
    reasoning_effort: Option<&str>,
    enable_thinking: Option<bool>,
) -> &'static str {
    if let Some(raw) = reasoning_effort {
        let low = raw.trim().to_ascii_lowercase();
        match low.as_str() {
            "off" | "none" | "false" | "0" => "off",
            "low" | "minimal" => "low",
            "xhigh" | "max" => "xhigh",
            _ => "high",
        }
    } else if enable_thinking == Some(false) {
        "off"
    } else {
        "high"
    }
}

fn render_qwen4_protocol(
    request: &ChatRenderRequest,
    spec: MistralVisionTokenSpec,
) -> Result<(String, Vec<PendingImageEntry>), CodecError> {
    let effort = normalize_qwen4_reasoning_effort(
        request.reasoning_effort.as_deref(),
        request.enable_thinking,
    );
    let mut pending_images: Vec<PendingImageEntry> = Vec::new();
    let mut out = String::with_capacity(1024);

    let mut msg_start = 0usize;
    out.push_str("<|im_start|>system\n");
    if let Some(first) = request.messages.first()
        && first.role == ChatRole::System
    {
        let sys_content = render_message_content_with_images(
            first,
            ChatDialect::Qwen,
            spec,
            &mut pending_images,
        )?;
        if !sys_content.is_empty() {
            out.push_str(&sys_content);
            out.push_str("\n\n");
        }
        msg_start = 1;
    }
    out.push_str("Reasoning effort is set to ");
    out.push_str(effort);
    out.push('.');
    if !request.tools.is_empty() {
        out.push_str(
            "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
        );
        for t in &request.tools {
            let tv = format_tool_value(t, ChatDialect::Qwen);
            let s = serde_json::to_string(&tv).map_err(|e| CodecError::Template(e.to_string()))?;
            out.push_str(&s);
            out.push('\n');
        }
        out.push_str(
            "</tools>\n\nIf you choose to call a function, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>",
        );
    }
    out.push_str("<|im_end|>\n");

    for m in &request.messages[msg_start..] {
        let rendered_content =
            render_message_content_with_images(m, ChatDialect::Qwen, spec, &mut pending_images)?;
        match m.role {
            ChatRole::System => {
                out.push_str("<|im_start|>system\n");
                out.push_str(&rendered_content);
                out.push_str("<|im_end|>\n");
            }
            ChatRole::User => {
                out.push_str("<|im_start|>user\n");
                out.push_str(&rendered_content);
                out.push_str("<|im_end|>\n");
            }
            ChatRole::Tool => {
                out.push_str("<|im_start|>tool\n");
                if !m.deferred_tools.is_empty() {
                    out.push_str("<tools>\n");
                    for dt in &m.deferred_tools {
                        let tv = format_tool_value(dt, ChatDialect::Qwen);
                        let s = serde_json::to_string(&tv)
                            .map_err(|e| CodecError::Template(e.to_string()))?;
                        out.push_str(&s);
                        out.push('\n');
                    }
                    out.push_str("</tools>\n");
                }
                if m.is_error {
                    out.push_str("[ERROR] ");
                }
                out.push_str(&rendered_content);
                out.push_str("\n<|im_end|>\n");
            }
            ChatRole::Assistant => {
                out.push_str("<|im_start|>assistant\n<think>");
                if let Some(ref rc) = m.reasoning_content {
                    out.push_str(rc);
                }
                out.push_str("</think>");
                out.push_str(&rendered_content);
                for tc in &m.tool_calls {
                    let args_s = serde_json::to_string(&tc.arguments)
                        .map_err(|e| CodecError::Template(e.to_string()))?;
                    out.push_str("<tool_call>\n{\"name\": ");
                    let name_s = serde_json::to_string(&tc.name)
                        .map_err(|e| CodecError::Template(e.to_string()))?;
                    out.push_str(&name_s);
                    out.push_str(", \"arguments\": ");
                    out.push_str(&args_s);
                    out.push_str("}\n</tool_call>");
                }
                out.push_str("<|im_end|>\n");
            }
        }
    }

    if request.add_generation_prompt {
        out.push_str("<|im_start|>assistant\n<think>");
        if effort == "off" {
            out.push_str("</think>");
        }
    }

    Ok((out, pending_images))
}
