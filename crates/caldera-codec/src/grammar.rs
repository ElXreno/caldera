use crate::dialect::{ChatDialect, ToolDefinition};
use crate::glimmer::{
    GLIMMER_CALLS_CLOSE, GLIMMER_CALLS_OPEN, GLIMMER_EOM, GLIMMER_INVOKE_CLOSE, GLIMMER_MESSAGE,
    GLIMMER_PARAM_CLOSE, GLIMMER_START, M_EOM, M_MESSAGE,
};
use crate::hf::HfChatCodec;
use crate::schema::resolve_json_pointer;
use crate::{ChatCodec, CodecError};
use caldera_hal::{HardwareCaps, ThreadAffinityGuard, pin_current_thread};
use llguidance::api::TopLevelGrammar;
use llguidance::toktrie::{SimpleVob, TokEnv, TokenId};
use llguidance::{Matcher, ParserFactory};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

const MAX_SCHEMA_DEPTH: usize = 16;
const MAX_BITMASK_REQUIRED: usize = 4;
const GRAMMAR_CACHE_CAPACITY: usize = 64;

#[derive(Debug, Clone)]
pub enum GrammarSpec {
    JsonSchema(Value),
    JsonObject,
    Lark(String),
    Regex(String),
    ToolCalls {
        tools: Vec<ToolDefinition>,
        dialect: ChatDialect,
    },
    ForcedToolCalls {
        tools: Vec<ToolDefinition>,
        dialect: ChatDialect,
    },
    ToolCallsOrJsonSchema {
        tools: Vec<ToolDefinition>,
        dialect: ChatDialect,
        schema: Value,
    },
}

impl GrammarSpec {
    pub fn to_top_level_grammar(&self) -> Result<TopLevelGrammar, CodecError> {
        match self {
            GrammarSpec::JsonSchema(schema) => {
                let lark = build_unordered_json_schema_lark(schema)?;
                Ok(TopLevelGrammar::from_lark(lark))
            }
            GrammarSpec::JsonObject => {
                let lark = build_unordered_json_schema_lark(&json!({ "type": "object" }))?;
                Ok(TopLevelGrammar::from_lark(lark))
            }
            GrammarSpec::Lark(lark) => Ok(TopLevelGrammar::from_lark(lark.clone())),
            GrammarSpec::Regex(rx) => Ok(TopLevelGrammar::from_regex(rx)),
            GrammarSpec::ToolCalls { tools, dialect } => match dialect {
                ChatDialect::MistralTekken => {
                    let lark =
                        build_mistral_tekken_lark(tools, "\"[TOOL_CALLS]\"", "\"[ARGS]\"", false)?;
                    Ok(TopLevelGrammar::from_lark(lark))
                }
                ChatDialect::MuseGlimmer => {
                    let lark = build_muse_glimmer_tool_lark(
                        tools,
                        "\"<|start|>\"",
                        "\"<|message|>\"",
                        "\"<|eom|>\"",
                        false,
                    )?;
                    Ok(TopLevelGrammar::from_lark(lark))
                }
                ChatDialect::Qwen | ChatDialect::Llama => {
                    let close_lit = dialect
                        .tags()
                        .tool_call_close
                        .map(serde_json::to_string)
                        .transpose()
                        .map_err(|e| CodecError::Grammar(e.to_string()))?;
                    let lark = build_tagged_tool_lark(tools, None, close_lit.as_deref(), false)?;
                    Ok(TopLevelGrammar::from_lark(lark))
                }
                ChatDialect::DeepSeekV41 => {
                    let lark =
                        build_deepseek_v41_tool_lark(tools, "\"\u{ff5c}DSML\u{ff5c}\"", false)?;
                    Ok(TopLevelGrammar::from_lark(lark))
                }
            },
            GrammarSpec::ForcedToolCalls { tools, dialect } => match dialect {
                ChatDialect::MistralTekken => {
                    let lark =
                        build_mistral_tekken_lark(tools, "\"[TOOL_CALLS]\"", "\"[ARGS]\"", true)?;
                    Ok(TopLevelGrammar::from_lark(lark))
                }
                ChatDialect::MuseGlimmer => {
                    let lark = build_muse_glimmer_tool_lark(
                        tools,
                        "\"<|start|>\"",
                        "\"<|message|>\"",
                        "\"<|eom|>\"",
                        true,
                    )?;
                    Ok(TopLevelGrammar::from_lark(lark))
                }
                ChatDialect::Qwen | ChatDialect::Llama => {
                    let tags = dialect.tags();
                    let open_lit = serde_json::to_string(tags.tool_call_open)
                        .map_err(|e| CodecError::Grammar(e.to_string()))?;
                    let close_lit = tags
                        .tool_call_close
                        .map(serde_json::to_string)
                        .transpose()
                        .map_err(|e| CodecError::Grammar(e.to_string()))?;
                    let lark =
                        build_tagged_tool_lark(tools, Some(&open_lit), close_lit.as_deref(), true)?;
                    Ok(TopLevelGrammar::from_lark(lark))
                }
                ChatDialect::DeepSeekV41 => {
                    let lark =
                        build_deepseek_v41_tool_lark(tools, "\"\u{ff5c}DSML\u{ff5c}\"", true)?;
                    Ok(TopLevelGrammar::from_lark(lark))
                }
            },
            GrammarSpec::ToolCallsOrJsonSchema {
                tools,
                dialect,
                schema,
            } => match dialect {
                ChatDialect::MistralTekken => {
                    let lark = build_mistral_tekken_tools_or_json_lark(
                        tools,
                        schema,
                        "\"[TOOL_CALLS]\"",
                        "\"[ARGS]\"",
                    )?;
                    Ok(TopLevelGrammar::from_lark(lark))
                }
                ChatDialect::MuseGlimmer => {
                    let lark = build_muse_glimmer_tools_or_json_lark(
                        tools,
                        schema,
                        "\"<|start|>\"",
                        "\"<|message|>\"",
                        "\"<|eom|>\"",
                    )?;
                    Ok(TopLevelGrammar::from_lark(lark))
                }
                ChatDialect::Qwen | ChatDialect::Llama => {
                    let tags = dialect.tags();
                    let open_lit = serde_json::to_string(tags.tool_call_open)
                        .map_err(|e| CodecError::Grammar(e.to_string()))?;
                    let close_lit = tags
                        .tool_call_close
                        .map(serde_json::to_string)
                        .transpose()
                        .map_err(|e| CodecError::Grammar(e.to_string()))?;
                    let lark = build_tagged_tools_or_json_lark(
                        tools,
                        schema,
                        &open_lit,
                        close_lit.as_deref(),
                    )?;
                    Ok(TopLevelGrammar::from_lark(lark))
                }
                ChatDialect::DeepSeekV41 => {
                    let lark = build_deepseek_v41_tools_or_json_lark(
                        tools,
                        schema,
                        "\"\u{ff5c}DSML\u{ff5c}\"",
                    )?;
                    Ok(TopLevelGrammar::from_lark(lark))
                }
            },
        }
    }

    fn cache_key(&self, dialect_hint: Option<ChatDialect>) -> (u8, u8, [u8; 32]) {
        let mut hasher = blake3::Hasher::new();
        let d_tag = dialect_hint.map_or(0u8, |d| (d as u8) + 1);
        let kind_tag: u8 = match self {
            GrammarSpec::JsonSchema(schema) => {
                hasher.update(serde_json::to_string(schema).unwrap_or_default().as_bytes());
                1
            }
            GrammarSpec::JsonObject => 2,
            GrammarSpec::Lark(s) => {
                hasher.update(s.as_bytes());
                3
            }
            GrammarSpec::Regex(s) => {
                hasher.update(s.as_bytes());
                4
            }
            GrammarSpec::ToolCalls { tools, dialect } => {
                hasher.update(&[*dialect as u8]);
                hasher.update(serde_json::to_string(tools).unwrap_or_default().as_bytes());
                5
            }
            GrammarSpec::ForcedToolCalls { tools, dialect } => {
                hasher.update(&[*dialect as u8]);
                hasher.update(serde_json::to_string(tools).unwrap_or_default().as_bytes());
                6
            }
            GrammarSpec::ToolCallsOrJsonSchema {
                tools,
                dialect,
                schema,
            } => {
                hasher.update(&[*dialect as u8]);
                hasher.update(serde_json::to_string(tools).unwrap_or_default().as_bytes());
                hasher.update(&[0xff]);
                hasher.update(serde_json::to_string(schema).unwrap_or_default().as_bytes());
                7
            }
        };
        let digest = *hasher.finalize().as_bytes();
        (d_tag, kind_tag, digest)
    }
}

pub fn build_tool_calls_schema(
    tools: &[ToolDefinition],
    dialect: ChatDialect,
) -> Result<Value, CodecError> {
    if tools.is_empty() {
        return Err(CodecError::Grammar(
            "cannot build tool grammar from empty tool list".to_string(),
        ));
    }
    let variants: Vec<Value> = tools
        .iter()
        .map(|tool| {
            json!({
                "type": "object",
                "properties": {
                    "name": { "const": tool.name },
                    "arguments": tool.parameters,
                },
                "required": ["name", "arguments"],
                "additionalProperties": false
            })
        })
        .collect();

    let single_call = if variants.len() == 1 {
        variants.into_iter().next().unwrap()
    } else {
        json!({ "anyOf": variants })
    };

    match dialect {
        ChatDialect::Qwen
        | ChatDialect::Llama
        | ChatDialect::MuseGlimmer
        | ChatDialect::DeepSeekV41 => Ok(single_call),
        ChatDialect::MistralTekken => Ok(json!({
            "type": "array",
            "minItems": 1,
            "items": single_call
        })),
    }
}

struct UnorderedLarkBuilder {
    rules: Vec<String>,
    next_id: usize,
    emitted_glimmer_param_str: bool,
    emitted_dsml_param_str: bool,
}

impl UnorderedLarkBuilder {
    fn new() -> Self {
        Self {
            rules: Vec::new(),
            next_id: 0,
            emitted_glimmer_param_str: false,
            emitted_dsml_param_str: false,
        }
    }

    fn fresh_name(&mut self, prefix: &str) -> String {
        let id = self.next_id;
        self.next_id += 1;
        format!("{prefix}_{id}")
    }

    fn add_rule(&mut self, name: &str, rhs: &str) {
        self.rules.push(format!("{name}: {rhs}"));
    }

    fn ensure_glimmer_param_str(&mut self) -> &'static str {
        if !self.emitted_glimmer_param_str {
            self.emitted_glimmer_param_str = true;
            self.rules.push(format!(
                "gparam_str[suffix=\"{GLIMMER_PARAM_CLOSE}\"]: /(?s:.*)/"
            ));
        }
        "gparam_str"
    }

    fn ensure_dsml_param_str(&mut self) -> &'static str {
        if !self.emitted_dsml_param_str {
            self.emitted_dsml_param_str = true;
            self.rules
                .push("dparam_str[suffix=\"</\"]: /(?s:.*)/".to_string());
        }
        "dparam_str"
    }

    fn emit_json_primitives(&mut self) {
        self.rules.push("ws: /[ \\t\\r\\n]*/".to_string());
        self.rules
            .push(r#"jstr: /"([^"\\\x00-\x1f]|\\(["\\bfnrt\x2f]|u[0-9a-fA-F]{4}))*"/"#.to_string());
        self.rules.push("jint: /-?(0|[1-9][0-9]*)/".to_string());
        self.rules
            .push("jnum: /-?(0|[1-9][0-9]*)(\\.[0-9]+)?([eE][+-]?[0-9]+)?/".to_string());
        self.rules.push("jbool: \"true\" | \"false\"".to_string());
        self.rules.push("jnull: \"null\"".to_string());
        self.rules
            .push("jval: jstr | jnum | jbool | jnull | jarr | jobj".to_string());
        self.rules
            .push("jarr: \"[\" ws (jval (ws \",\" ws jval)*)? ws \"]\"".to_string());
        self.rules
            .push("jobj: \"{\" ws (jkv (ws \",\" ws jkv)*)? ws \"}\"".to_string());
        self.rules.push("jkv: jstr ws \":\" ws jval".to_string());
    }

    fn lark_json_literal(val: &Value) -> Result<String, CodecError> {
        let raw = serde_json::to_string(val).map_err(|e| CodecError::Grammar(e.to_string()))?;
        serde_json::to_string(&raw).map_err(|e| CodecError::Grammar(e.to_string()))
    }

    fn compile_schema(
        &mut self,
        schema: &Value,
        root: &Value,
        depth: usize,
    ) -> Result<String, CodecError> {
        if depth > MAX_SCHEMA_DEPTH {
            return Ok("jval".to_string());
        }
        let Some(obj) = schema.as_object() else {
            return Ok("jval".to_string());
        };

        if let Some(ref_path) = obj.get("$ref").and_then(Value::as_str)
            && let Some(resolved) = resolve_json_pointer(root, ref_path)
        {
            return self.compile_schema(resolved, root, depth + 1);
        }

        if let Some(cval) = obj.get("const") {
            let name = self.fresh_name("const");
            let lit = Self::lark_json_literal(cval)?;
            self.add_rule(&name, &lit);
            return Ok(name);
        }

        if let Some(enum_vals) = obj.get("enum").and_then(Value::as_array)
            && !enum_vals.is_empty()
        {
            let mut alts = Vec::with_capacity(enum_vals.len());
            for v in enum_vals {
                alts.push(Self::lark_json_literal(v)?);
            }
            let name = self.fresh_name("enum");
            self.add_rule(&name, &alts.join(" | "));
            return Ok(name);
        }

        if let Some(variants) = obj
            .get("anyOf")
            .or_else(|| obj.get("oneOf"))
            .and_then(Value::as_array)
            && !variants.is_empty()
        {
            let mut alts = Vec::with_capacity(variants.len());
            for v in variants {
                alts.push(self.compile_schema(v, root, depth + 1)?);
            }
            let name = self.fresh_name("union");
            self.add_rule(&name, &alts.join(" | "));
            return Ok(name);
        }

        if let Some(all_of) = obj.get("allOf").and_then(Value::as_array)
            && !all_of.is_empty()
        {
            let merged = merge_all_of(all_of, root);
            return self.compile_schema(&merged, root, depth + 1);
        }

        if let Some(type_val) = obj.get("type") {
            match type_val {
                Value::Array(types) if !types.is_empty() => {
                    let mut alts = Vec::with_capacity(types.len());
                    for t in types {
                        if let Some(ts) = t.as_str() {
                            let mut clone = obj.clone();
                            clone.insert("type".to_string(), Value::String(ts.to_string()));
                            alts.push(self.compile_schema(
                                &Value::Object(clone),
                                root,
                                depth + 1,
                            )?);
                        }
                    }
                    if !alts.is_empty() {
                        let name = self.fresh_name("tunion");
                        self.add_rule(&name, &alts.join(" | "));
                        return Ok(name);
                    }
                }
                Value::String(ts) => {
                    return self.compile_typed(ts, obj, root, depth);
                }
                _ => {}
            }
        }

        if obj.contains_key("properties") || obj.contains_key("required") {
            return self.compile_object(obj, root, depth);
        }
        if obj.contains_key("items") {
            return self.compile_array(obj, root, depth);
        }
        Ok("jval".to_string())
    }

    fn compile_typed(
        &mut self,
        ty: &str,
        obj: &Map<String, Value>,
        root: &Value,
        depth: usize,
    ) -> Result<String, CodecError> {
        match ty {
            "string" => {
                if let Some(leaf) = extract_constrained_scalar_leaf("string", obj) {
                    let s = serde_json::to_string(&leaf)
                        .map_err(|e| CodecError::Grammar(e.to_string()))?;
                    let name = self.fresh_name("str");
                    self.add_rule(&name, &format!("%json {s}"));
                    Ok(name)
                } else {
                    Ok("jstr".to_string())
                }
            }
            "integer" => {
                if let Some(leaf) = extract_constrained_scalar_leaf("integer", obj) {
                    let s = serde_json::to_string(&leaf)
                        .map_err(|e| CodecError::Grammar(e.to_string()))?;
                    let name = self.fresh_name("int");
                    self.add_rule(&name, &format!("%json {s}"));
                    Ok(name)
                } else {
                    Ok("jint".to_string())
                }
            }
            "number" => {
                if let Some(leaf) = extract_constrained_scalar_leaf("number", obj) {
                    let s = serde_json::to_string(&leaf)
                        .map_err(|e| CodecError::Grammar(e.to_string()))?;
                    let name = self.fresh_name("num");
                    self.add_rule(&name, &format!("%json {s}"));
                    Ok(name)
                } else {
                    Ok("jnum".to_string())
                }
            }
            "boolean" => Ok("jbool".to_string()),
            "null" => Ok("jnull".to_string()),
            "array" => self.compile_array(obj, root, depth),
            "object" => self.compile_object(obj, root, depth),
            _ => Ok("jval".to_string()),
        }
    }

    fn compile_array(
        &mut self,
        obj: &Map<String, Value>,
        root: &Value,
        depth: usize,
    ) -> Result<String, CodecError> {
        let item_rule = match obj.get("items") {
            Some(item_schema) if item_schema.is_object() => {
                self.compile_schema(item_schema, root, depth + 1)?
            }
            _ => "jval".to_string(),
        };
        let min_items = obj.get("minItems").and_then(Value::as_u64).unwrap_or(0) as usize;
        let max_items = obj
            .get("maxItems")
            .and_then(Value::as_u64)
            .map(|v| v as usize);

        let name = self.fresh_name("arr");
        let rhs = match (min_items, max_items) {
            (0, None) => format!("\"[\" ws ({item_rule} (ws \",\" ws {item_rule})*)? ws \"]\""),
            (1, None) => format!("\"[\" ws {item_rule} (ws \",\" ws {item_rule})* ws \"]\""),
            (min, None) if min <= 6 => {
                let mut parts = Vec::with_capacity(min);
                for _ in 0..min {
                    parts.push(item_rule.clone());
                }
                format!(
                    "\"[\" ws {} (ws \",\" ws {item_rule})* ws \"]\"",
                    parts.join(" ws \",\" ws ")
                )
            }
            (min, Some(max)) if max <= 6 && min <= max => {
                let mut alts = Vec::new();
                for count in min..=max {
                    if count == 0 {
                        alts.push("\"[\" ws \"]\"".to_string());
                    } else {
                        let parts = vec![item_rule.clone(); count];
                        alts.push(format!("\"[\" ws {} ws \"]\"", parts.join(" ws \",\" ws ")));
                    }
                }
                alts.join(" | ")
            }
            (min, _) if min >= 1 => {
                format!("\"[\" ws {item_rule} (ws \",\" ws {item_rule})* ws \"]\"")
            }
            _ => format!("\"[\" ws ({item_rule} (ws \",\" ws {item_rule})*)? ws \"]\""),
        };
        self.add_rule(&name, &rhs);
        Ok(name)
    }

    fn compile_object(
        &mut self,
        obj: &Map<String, Value>,
        root: &Value,
        depth: usize,
    ) -> Result<String, CodecError> {
        let props = obj.get("properties").and_then(Value::as_object);
        let add_prop = obj.get("additionalProperties");

        if props.is_none_or(|p| p.is_empty()) {
            let name = self.fresh_name("obj");
            match add_prop {
                Some(Value::Bool(false)) => {
                    self.add_rule(&name, "\"{\" ws \"}\"");
                    return Ok(name);
                }
                Some(schema_val) if schema_val.is_object() => {
                    let vrule = self.compile_schema(schema_val, root, depth + 1)?;
                    let kv = self.fresh_name("ekv");
                    self.add_rule(&kv, &format!("jstr ws \":\" ws {vrule}"));
                    self.add_rule(
                        &name,
                        &format!("\"{{\" ws ({kv} (ws \",\" ws {kv})*)? ws \"}}\""),
                    );
                    return Ok(name);
                }
                _ => return Ok("jobj".to_string()),
            }
        }

        let props = props.unwrap();
        let mut required_names: Vec<String> = Vec::new();
        let mut required_set: HashSet<String> = HashSet::new();
        if let Some(req_arr) = obj.get("required").and_then(Value::as_array) {
            for r in req_arr {
                if let Some(s) = r.as_str()
                    && required_set.insert(s.to_string())
                {
                    required_names.push(s.to_string());
                }
            }
        }

        let mut req_kv_rules: Vec<String> = Vec::new();
        let mut opt_kv_rules: Vec<String> = Vec::new();

        for req_key in &required_names {
            let vrule = match props.get(req_key) {
                Some(ps) => self.compile_schema(ps, root, depth + 1)?,
                None => "jval".to_string(),
            };
            let key_lit = Self::lark_json_literal(&Value::String(req_key.clone()))?;
            let kv_name = self.fresh_name("rkv");
            self.add_rule(&kv_name, &format!("{key_lit} ws \":\" ws {vrule}"));
            req_kv_rules.push(kv_name);
        }

        for (k, ps) in props {
            if required_set.contains(k) {
                continue;
            }
            let vrule = self.compile_schema(ps, root, depth + 1)?;
            let key_lit = Self::lark_json_literal(&Value::String(k.clone()))?;
            let kv_name = self.fresh_name("okv");
            self.add_rule(&kv_name, &format!("{key_lit} ws \":\" ws {vrule}"));
            opt_kv_rules.push(kv_name);
        }

        match add_prop {
            Some(Value::Bool(false)) => {}
            Some(schema_val) if schema_val.is_object() => {
                let vrule = self.compile_schema(schema_val, root, depth + 1)?;
                let extra_kv = self.fresh_name("ekv");
                self.add_rule(&extra_kv, &format!("jstr ws \":\" ws {vrule}"));
                opt_kv_rules.push(extra_kv);
            }
            _ => {
                opt_kv_rules.push("jkv".to_string());
            }
        }

        let obj_name = self.fresh_name("obj");
        let n_req = req_kv_rules.len();

        if n_req == 0 {
            if opt_kv_rules.is_empty() {
                self.add_rule(&obj_name, "\"{\" ws \"}\"");
            } else {
                let opt_union = self.fresh_name("opt");
                self.add_rule(&opt_union, &opt_kv_rules.join(" | "));
                self.add_rule(
                    &obj_name,
                    &format!("\"{{\" ws ({opt_union} (ws \",\" ws {opt_union})*)? ws \"}}\""),
                );
            }
            return Ok(obj_name);
        }

        if n_req == 1 {
            let req0 = &req_kv_rules[0];
            if opt_kv_rules.is_empty() {
                self.add_rule(&obj_name, &format!("\"{{\" ws {req0} ws \"}}\""));
            } else {
                let opt_union = self.fresh_name("opt");
                self.add_rule(&opt_union, &opt_kv_rules.join(" | "));
                self.add_rule(
                    &obj_name,
                    &format!(
                        "\"{{\" ws ({opt_union} ws \",\" ws)* {req0} (ws \",\" ws {opt_union})* ws \"}}\""
                    ),
                );
            }
            return Ok(obj_name);
        }

        let opt_pre_opt = if !opt_kv_rules.is_empty() {
            let opt_union = self.fresh_name("opt");
            self.add_rule(&opt_union, &opt_kv_rules.join(" | "));
            let opt_pre = self.fresh_name("opre");
            self.add_rule(&opt_pre, &format!("({opt_union} ws \",\" ws)*"));
            let opt_suf = self.fresh_name("osuf");
            self.add_rule(&opt_suf, &format!("(ws \",\" ws {opt_union})*"));
            Some((opt_pre, opt_suf))
        } else {
            None
        };

        if n_req <= MAX_BITMASK_REQUIRED {
            let full_mask = (1usize << n_req) - 1;
            let state_prefix = self.fresh_name("st");
            for mask in 1usize..=full_mask {
                let state_name = format!("{state_prefix}_m{mask}");
                if mask.count_ones() == 1 {
                    let idx = mask.trailing_zeros() as usize;
                    self.add_rule(&state_name, &req_kv_rules[idx]);
                } else {
                    let mut branches = Vec::new();
                    for (idx, req_rule) in req_kv_rules.iter().enumerate() {
                        if (mask & (1usize << idx)) != 0 {
                            let next_mask = mask ^ (1usize << idx);
                            let next_state = format!("{state_prefix}_m{next_mask}");
                            if let Some((ref opt_pre, _)) = opt_pre_opt {
                                branches
                                    .push(format!("{req_rule} ws \",\" ws {opt_pre} {next_state}"));
                            } else {
                                branches.push(format!("{req_rule} ws \",\" ws {next_state}"));
                            }
                        }
                    }
                    self.add_rule(&state_name, &branches.join(" | "));
                }
            }

            let root_state = format!("{state_prefix}_m{full_mask}");
            if let Some((opt_pre, opt_suf)) = opt_pre_opt {
                self.add_rule(
                    &obj_name,
                    &format!("\"{{\" ws {opt_pre} {root_state} {opt_suf} ws \"}}\""),
                );
            } else {
                self.add_rule(&obj_name, &format!("\"{{\" ws {root_state} ws \"}}\""));
            }
            return Ok(obj_name);
        }

        if let Some((opt_pre, opt_suf)) = opt_pre_opt {
            let mut seq = Vec::with_capacity(req_kv_rules.len());
            for req_rule in &req_kv_rules {
                seq.push(format!("{opt_pre} {req_rule}"));
            }
            self.add_rule(
                &obj_name,
                &format!(
                    "\"{{\" ws {} {opt_suf} ws \"}}\"",
                    seq.join(" ws \",\" ws ")
                ),
            );
        } else {
            self.add_rule(
                &obj_name,
                &format!("\"{{\" ws {} ws \"}}\"", req_kv_rules.join(" ws \",\" ws ")),
            );
        }
        Ok(obj_name)
    }

    fn compile_glimmer_param_rule(
        &mut self,
        key: &str,
        prop_schema: Option<&Value>,
        root: &Value,
    ) -> Result<String, CodecError> {
        let resolved = prop_schema.and_then(|ps| {
            ps.get("$ref")
                .and_then(Value::as_str)
                .and_then(|p| resolve_json_pointer(root, p))
                .or(Some(ps))
        });
        let open_tag = serde_json::to_string(&format!("<atem:parameter name=\"{key}\">"))
            .map_err(|e| CodecError::Grammar(e.to_string()))?;
        let close_tag = serde_json::to_string(GLIMMER_PARAM_CLOSE)
            .map_err(|e| CodecError::Grammar(e.to_string()))?;

        let rule_name = self.fresh_name("gp");
        if let Some(obj) = resolved.and_then(Value::as_object) {
            if let Some(en) = obj.get("enum").and_then(Value::as_array)
                && !en.is_empty()
                && en.iter().all(Value::is_string)
            {
                let mut alts = Vec::with_capacity(en.len());
                for v in en {
                    let lit = serde_json::to_string(v.as_str().unwrap_or(""))
                        .map_err(|e| CodecError::Grammar(e.to_string()))?;
                    alts.push(lit);
                }
                self.add_rule(
                    &rule_name,
                    &format!("{open_tag} ({}) {close_tag}", alts.join(" | ")),
                );
                return Ok(rule_name);
            }
            if obj.get("type").and_then(Value::as_str) == Some("string") {
                let pstr = self.ensure_glimmer_param_str();
                self.add_rule(&rule_name, &format!("{open_tag} {pstr}"));
                return Ok(rule_name);
            }
        }
        if let Some(ps) = resolved {
            let val_rule = self.compile_schema(ps, root, 1)?;
            self.add_rule(
                &rule_name,
                &format!("{open_tag} ws {val_rule} ws {close_tag}"),
            );
            return Ok(rule_name);
        }
        let pstr = self.ensure_glimmer_param_str();
        self.add_rule(&rule_name, &format!("{open_tag} {pstr}"));
        Ok(rule_name)
    }

    fn compile_glimmer_invoke(&mut self, tool: &ToolDefinition) -> Result<String, CodecError> {
        let open_inv = serde_json::to_string(&format!("<atem:invoke name=\"{}\">", tool.name))
            .map_err(|e| CodecError::Grammar(e.to_string()))?;
        let close_inv = serde_json::to_string(GLIMMER_INVOKE_CLOSE)
            .map_err(|e| CodecError::Grammar(e.to_string()))?;

        let root = &tool.parameters;
        let obj = root.as_object();
        let props = obj
            .and_then(|o| o.get("properties"))
            .and_then(Value::as_object);
        let mut required_names: Vec<String> = Vec::new();
        let mut required_set: HashSet<String> = HashSet::new();
        if let Some(req_arr) = obj
            .and_then(|o| o.get("required"))
            .and_then(Value::as_array)
        {
            for r in req_arr {
                if let Some(s) = r.as_str()
                    && required_set.insert(s.to_string())
                {
                    required_names.push(s.to_string());
                }
            }
        }

        let mut req_rules = Vec::new();
        for rk in &required_names {
            let ps = props.and_then(|p| p.get(rk));
            req_rules.push(self.compile_glimmer_param_rule(rk, ps, root)?);
        }

        let mut opt_rules = Vec::new();
        if let Some(props_map) = props {
            for (k, ps) in props_map {
                if !required_set.contains(k) {
                    opt_rules.push(self.compile_glimmer_param_rule(k, Some(ps), root)?);
                }
            }
        }

        let inv_name = self.fresh_name("ginv");
        let n_req = req_rules.len();
        if n_req == 0 {
            if opt_rules.is_empty() {
                self.add_rule(&inv_name, &format!("{open_inv} ws {close_inv}"));
            } else {
                let opt_u = self.fresh_name("gopt");
                self.add_rule(&opt_u, &opt_rules.join(" | "));
                self.add_rule(
                    &inv_name,
                    &format!("{open_inv} (ws {opt_u})* ws {close_inv}"),
                );
            }
            return Ok(inv_name);
        }

        let opt_pre = if !opt_rules.is_empty() {
            let opt_u = self.fresh_name("gopt");
            self.add_rule(&opt_u, &opt_rules.join(" | "));
            let pre = self.fresh_name("gopre");
            self.add_rule(&pre, &format!("(ws {opt_u})*"));
            Some(pre)
        } else {
            None
        };

        if n_req <= MAX_BITMASK_REQUIRED {
            let full_mask = (1usize << n_req) - 1;
            let state_prefix = self.fresh_name("gst");
            for mask in 1usize..=full_mask {
                let state_name = format!("{state_prefix}_m{mask}");
                if mask.count_ones() == 1 {
                    let idx = mask.trailing_zeros() as usize;
                    self.add_rule(&state_name, &req_rules[idx]);
                } else {
                    let mut branches = Vec::new();
                    for (idx, rr) in req_rules.iter().enumerate() {
                        if (mask & (1usize << idx)) != 0 {
                            let next_mask = mask ^ (1usize << idx);
                            let next_state = format!("{state_prefix}_m{next_mask}");
                            if let Some(ref pre) = opt_pre {
                                branches.push(format!("{rr} {pre} ws {next_state}"));
                            } else {
                                branches.push(format!("{rr} ws {next_state}"));
                            }
                        }
                    }
                    self.add_rule(&state_name, &branches.join(" | "));
                }
            }
            let root_state = format!("{state_prefix}_m{full_mask}");
            if let Some(pre) = opt_pre {
                self.add_rule(
                    &inv_name,
                    &format!("{open_inv} {pre} ws {root_state} {pre} ws {close_inv}"),
                );
            } else {
                self.add_rule(
                    &inv_name,
                    &format!("{open_inv} ws {root_state} ws {close_inv}"),
                );
            }
            return Ok(inv_name);
        }

        if let Some(pre) = opt_pre {
            let seq: Vec<String> = req_rules.iter().map(|r| format!("{pre} ws {r}")).collect();
            self.add_rule(
                &inv_name,
                &format!("{open_inv} {} {pre} ws {close_inv}", seq.join(" ")),
            );
        } else {
            self.add_rule(
                &inv_name,
                &format!("{open_inv} ws {} ws {close_inv}", req_rules.join(" ws ")),
            );
        }
        Ok(inv_name)
    }

    fn compile_dsml_v41_param_rule(
        &mut self,
        key: &str,
        prop_schema: Option<&Value>,
        root: &Value,
        dsml_expr: &str,
    ) -> Result<String, CodecError> {
        let resolved = prop_schema.and_then(|ps| {
            ps.get("$ref")
                .and_then(Value::as_str)
                .and_then(|p| resolve_json_pointer(root, p))
                .or(Some(ps))
        });
        let close_tag = format!("\"</\" {dsml_expr} \" parameter>\"");
        let rule_name = self.fresh_name("dp");
        if let Some(obj) = resolved.and_then(Value::as_object) {
            if let Some(en) = obj.get("enum").and_then(Value::as_array)
                && !en.is_empty()
                && en.iter().all(Value::is_string)
            {
                let open_tail =
                    serde_json::to_string(&format!(" parameter name=\"{key}\" string=\"true\">"))
                        .map_err(|e| CodecError::Grammar(e.to_string()))?;
                let mut alts = Vec::with_capacity(en.len());
                for v in en {
                    let lit = serde_json::to_string(v.as_str().unwrap_or(""))
                        .map_err(|e| CodecError::Grammar(e.to_string()))?;
                    alts.push(lit);
                }
                self.add_rule(
                    &rule_name,
                    &format!(
                        "\"<\" {dsml_expr} {open_tail} ({}) {close_tag}",
                        alts.join(" | ")
                    ),
                );
                return Ok(rule_name);
            }
            if obj.get("type").and_then(Value::as_str) == Some("string") {
                let open_tail =
                    serde_json::to_string(&format!(" parameter name=\"{key}\" string=\"true\">"))
                        .map_err(|e| CodecError::Grammar(e.to_string()))?;
                let pstr = self.ensure_dsml_param_str();
                self.add_rule(
                    &rule_name,
                    &format!("\"<\" {dsml_expr} {open_tail} {pstr} {dsml_expr} \" parameter>\""),
                );
                return Ok(rule_name);
            }
        }
        if let Some(ps) = resolved {
            let open_tail =
                serde_json::to_string(&format!(" parameter name=\"{key}\" string=\"false\">"))
                    .map_err(|e| CodecError::Grammar(e.to_string()))?;
            let val_rule = self.compile_schema(ps, root, 1)?;
            self.add_rule(
                &rule_name,
                &format!("\"<\" {dsml_expr} {open_tail} ws {val_rule} ws {close_tag}"),
            );
            return Ok(rule_name);
        }
        let open_tail =
            serde_json::to_string(&format!(" parameter name=\"{key}\" string=\"true\">"))
                .map_err(|e| CodecError::Grammar(e.to_string()))?;
        let pstr = self.ensure_dsml_param_str();
        self.add_rule(
            &rule_name,
            &format!("\"<\" {dsml_expr} {open_tail} {pstr} {dsml_expr} \" parameter>\""),
        );
        Ok(rule_name)
    }

    fn compile_dsml_v41_invoke(
        &mut self,
        tool: &ToolDefinition,
        dsml_expr: &str,
    ) -> Result<String, CodecError> {
        let open_tail = serde_json::to_string(&format!(" invoke name=\"{}\">", tool.name))
            .map_err(|e| CodecError::Grammar(e.to_string()))?;
        let open_inv = format!("\"<\" {dsml_expr} {open_tail}");
        let close_inv = format!("\"</\" {dsml_expr} \" invoke>\"");

        let root = &tool.parameters;
        let obj = root.as_object();
        let props = obj
            .and_then(|o| o.get("properties"))
            .and_then(Value::as_object);
        let mut required_names: Vec<String> = Vec::new();
        let mut required_set: HashSet<String> = HashSet::new();
        if let Some(req_arr) = obj
            .and_then(|o| o.get("required"))
            .and_then(Value::as_array)
        {
            for r in req_arr {
                if let Some(s) = r.as_str()
                    && required_set.insert(s.to_string())
                {
                    required_names.push(s.to_string());
                }
            }
        }

        let mut req_rules = Vec::new();
        for rk in &required_names {
            let ps = props.and_then(|p| p.get(rk));
            req_rules.push(self.compile_dsml_v41_param_rule(rk, ps, root, dsml_expr)?);
        }

        let mut opt_rules = Vec::new();
        if let Some(props_map) = props {
            for (k, ps) in props_map {
                if !required_set.contains(k) {
                    opt_rules.push(self.compile_dsml_v41_param_rule(
                        k,
                        Some(ps),
                        root,
                        dsml_expr,
                    )?);
                }
            }
        }

        let inv_name = self.fresh_name("dinv");
        let n_req = req_rules.len();
        if n_req == 0 {
            if opt_rules.is_empty() {
                self.add_rule(&inv_name, &format!("{open_inv} ws {close_inv}"));
            } else {
                let opt_u = self.fresh_name("dopt");
                self.add_rule(&opt_u, &opt_rules.join(" | "));
                self.add_rule(
                    &inv_name,
                    &format!("{open_inv} (ws {opt_u})* ws {close_inv}"),
                );
            }
            return Ok(inv_name);
        }

        let opt_pre = if !opt_rules.is_empty() {
            let opt_u = self.fresh_name("dopt");
            self.add_rule(&opt_u, &opt_rules.join(" | "));
            let pre = self.fresh_name("dopre");
            self.add_rule(&pre, &format!("(ws {opt_u})*"));
            Some(pre)
        } else {
            None
        };

        if n_req <= MAX_BITMASK_REQUIRED {
            let full_mask = (1usize << n_req) - 1;
            let state_prefix = self.fresh_name("dst");
            for mask in 1usize..=full_mask {
                let state_name = format!("{state_prefix}_m{mask}");
                if mask.count_ones() == 1 {
                    let idx = mask.trailing_zeros() as usize;
                    self.add_rule(&state_name, &req_rules[idx]);
                } else {
                    let mut branches = Vec::new();
                    for (idx, rr) in req_rules.iter().enumerate() {
                        if (mask & (1usize << idx)) != 0 {
                            let next_mask = mask ^ (1usize << idx);
                            let next_state = format!("{state_prefix}_m{next_mask}");
                            if let Some(ref pre) = opt_pre {
                                branches.push(format!("{rr} {pre} ws {next_state}"));
                            } else {
                                branches.push(format!("{rr} ws {next_state}"));
                            }
                        }
                    }
                    self.add_rule(&state_name, &branches.join(" | "));
                }
            }
            let root_state = format!("{state_prefix}_m{full_mask}");
            if let Some(pre) = opt_pre {
                self.add_rule(
                    &inv_name,
                    &format!("{open_inv} {pre} ws {root_state} {pre} ws {close_inv}"),
                );
            } else {
                self.add_rule(
                    &inv_name,
                    &format!("{open_inv} ws {root_state} ws {close_inv}"),
                );
            }
            return Ok(inv_name);
        }

        if let Some(pre) = opt_pre {
            let seq: Vec<String> = req_rules.iter().map(|r| format!("{pre} ws {r}")).collect();
            self.add_rule(
                &inv_name,
                &format!("{open_inv} {} {pre} ws {close_inv}", seq.join(" ")),
            );
        } else {
            self.add_rule(
                &inv_name,
                &format!("{open_inv} ws {} ws {close_inv}", req_rules.join(" ws ")),
            );
        }
        Ok(inv_name)
    }

    fn finish(mut self, start_rules: Vec<String>) -> String {
        self.emit_json_primitives();
        let mut out = Vec::with_capacity(start_rules.len() + self.rules.len());
        out.extend(start_rules);
        out.extend(self.rules);
        out.join("\n")
    }
}

fn merge_all_of(variants: &[Value], root: &Value) -> Value {
    let mut merged_props = Map::new();
    let mut merged_req: Vec<Value> = Vec::new();
    let mut req_seen: HashSet<String> = HashSet::new();
    let mut saw_object = false;
    let mut explicit_add_prop: Option<Value> = None;

    for v in variants {
        let resolved = v
            .get("$ref")
            .and_then(Value::as_str)
            .and_then(|p| resolve_json_pointer(root, p))
            .unwrap_or(v);
        if let Some(obj) = resolved.as_object() {
            if obj.get("type").and_then(Value::as_str) == Some("object")
                || obj.contains_key("properties")
                || obj.contains_key("required")
            {
                saw_object = true;
            }
            if let Some(props) = obj.get("properties").and_then(Value::as_object) {
                for (k, ps) in props {
                    merged_props.insert(k.clone(), ps.clone());
                }
            }
            if let Some(req) = obj.get("required").and_then(Value::as_array) {
                for r in req {
                    if let Some(s) = r.as_str()
                        && req_seen.insert(s.to_string())
                    {
                        merged_req.push(Value::String(s.to_string()));
                    }
                }
            }
            if let Some(ap) = obj.get("additionalProperties") {
                explicit_add_prop = Some(ap.clone());
            }
        }
    }

    if saw_object {
        let mut out = Map::new();
        out.insert("type".to_string(), Value::String("object".to_string()));
        out.insert("properties".to_string(), Value::Object(merged_props));
        if !merged_req.is_empty() {
            out.insert("required".to_string(), Value::Array(merged_req));
        }
        if let Some(ap) = explicit_add_prop {
            out.insert("additionalProperties".to_string(), ap);
        }
        Value::Object(out)
    } else {
        variants.first().cloned().unwrap_or_else(|| json!({}))
    }
}

fn extract_constrained_scalar_leaf(ty: &str, obj: &Map<String, Value>) -> Option<Value> {
    let keys: &[&str] = match ty {
        "string" => &["minLength", "maxLength", "pattern", "format"],
        "integer" | "number" => &[
            "minimum",
            "maximum",
            "exclusiveMinimum",
            "exclusiveMaximum",
            "multipleOf",
        ],
        _ => return None,
    };
    let mut leaf = Map::new();
    let mut has_constraint = false;
    for &k in keys {
        if let Some(v) = obj.get(k) {
            leaf.insert(k.to_string(), v.clone());
            has_constraint = true;
        }
    }
    if !has_constraint {
        return None;
    }
    leaf.insert("type".to_string(), Value::String(ty.to_string()));
    Some(Value::Object(leaf))
}

pub fn build_unordered_json_schema_lark(schema: &Value) -> Result<String, CodecError> {
    let mut builder = UnorderedLarkBuilder::new();
    let root_rule = builder.compile_schema(schema, schema, 0)?;
    Ok(builder.finish(vec![format!("start: ws {root_rule} ws")]))
}

fn build_mistral_tekken_lark(
    tools: &[ToolDefinition],
    tool_calls_expr: &str,
    args_expr: &str,
    require_leading_open: bool,
) -> Result<String, CodecError> {
    if tools.is_empty() {
        return Err(CodecError::Grammar(
            "cannot build tool grammar from empty tool list".to_string(),
        ));
    }
    let mut builder = UnorderedLarkBuilder::new();
    let mut call_names = Vec::with_capacity(tools.len());
    for (idx, tool) in tools.iter().enumerate() {
        let name_lit =
            serde_json::to_string(&tool.name).map_err(|e| CodecError::Grammar(e.to_string()))?;
        let schema_rule = builder.compile_schema(&tool.parameters, &tool.parameters, 0)?;
        let call_rule = format!("call_{idx}");
        builder.add_rule(
            &call_rule,
            &format!("{name_lit} {args_expr} ws {schema_rule}"),
        );
        call_names.push(call_rule);
    }
    let start_rule = if require_leading_open {
        format!("start: ws ({tool_calls_expr} call)+")
    } else {
        "start: call".to_string()
    };
    let call_alt = format!("call: {}", call_names.join(" | "));
    Ok(builder.finish(vec![start_rule, call_alt]))
}

fn build_tagged_tool_lark(
    tools: &[ToolDefinition],
    open_expr: Option<&str>,
    close_expr: Option<&str>,
    repeat_forced: bool,
) -> Result<String, CodecError> {
    if tools.is_empty() {
        return Err(CodecError::Grammar(
            "cannot build tool grammar from empty tool list".to_string(),
        ));
    }
    let mut builder = UnorderedLarkBuilder::new();
    let mut tool_rules = Vec::with_capacity(tools.len());
    for (idx, tool) in tools.iter().enumerate() {
        let name_lit = UnorderedLarkBuilder::lark_json_literal(&Value::String(tool.name.clone()))?;
        let args_rule = builder.compile_schema(&tool.parameters, &tool.parameters, 0)?;
        let t_rule = format!("tool_{idx}");
        let name_kv = format!("\"\\\"name\\\"\" ws \":\" ws {name_lit}");
        let args_kv = format!("\"\\\"arguments\\\"\" ws \":\" ws {args_rule}");
        builder.add_rule(
            &t_rule,
            &format!(
                "\"{{\" ws ({name_kv} ws \",\" ws {args_kv} | {args_kv} ws \",\" ws {name_kv}) ws \"}}\""
            ),
        );
        tool_rules.push(t_rule);
    }
    let tool_alt = format!("tool: {}", tool_rules.join(" | "));
    let start_rule = match (open_expr, close_expr, repeat_forced) {
        (Some(open), Some(close), true) => {
            format!("start: (ws {open} ws tool ws {close})+")
        }
        (Some(open), None, true) => {
            format!("start: (ws {open} ws tool)+")
        }
        (_, Some(close), _) => {
            format!("start: ws tool ws {close}")
        }
        (_, None, _) => "start: ws tool".to_string(),
    };
    Ok(builder.finish(vec![start_rule, tool_alt]))
}

fn build_mistral_tekken_tools_or_json_lark(
    tools: &[ToolDefinition],
    schema: &Value,
    tool_calls_expr: &str,
    args_expr: &str,
) -> Result<String, CodecError> {
    if tools.is_empty() {
        return build_unordered_json_schema_lark(schema);
    }
    let mut builder = UnorderedLarkBuilder::new();
    let mut call_names = Vec::with_capacity(tools.len());
    for (idx, tool) in tools.iter().enumerate() {
        let name_lit =
            serde_json::to_string(&tool.name).map_err(|e| CodecError::Grammar(e.to_string()))?;
        let schema_rule = builder.compile_schema(&tool.parameters, &tool.parameters, 0)?;
        let call_rule = format!("call_{idx}");
        builder.add_rule(
            &call_rule,
            &format!("{name_lit} {args_expr} ws {schema_rule}"),
        );
        call_names.push(call_rule);
    }
    let answer_rule = builder.compile_schema(schema, schema, 0)?;
    let call_alt = format!("call: {}", call_names.join(" | "));
    let start_rule = format!("start: ws (({tool_calls_expr} call)+ | {answer_rule}) ws");
    Ok(builder.finish(vec![start_rule, call_alt]))
}

fn build_tagged_tools_or_json_lark(
    tools: &[ToolDefinition],
    schema: &Value,
    open_expr: &str,
    close_expr: Option<&str>,
) -> Result<String, CodecError> {
    if tools.is_empty() {
        return build_unordered_json_schema_lark(schema);
    }
    let mut builder = UnorderedLarkBuilder::new();
    let mut tool_rules = Vec::with_capacity(tools.len());
    for (idx, tool) in tools.iter().enumerate() {
        let name_lit = UnorderedLarkBuilder::lark_json_literal(&Value::String(tool.name.clone()))?;
        let args_rule = builder.compile_schema(&tool.parameters, &tool.parameters, 0)?;
        let t_rule = format!("tool_{idx}");
        let name_kv = format!("\"\\\"name\\\"\" ws \":\" ws {name_lit}");
        let args_kv = format!("\"\\\"arguments\\\"\" ws \":\" ws {args_rule}");
        builder.add_rule(
            &t_rule,
            &format!(
                "\"{{\" ws ({name_kv} ws \",\" ws {args_kv} | {args_kv} ws \",\" ws {name_kv}) ws \"}}\""
            ),
        );
        tool_rules.push(t_rule);
    }
    let answer_rule = builder.compile_schema(schema, schema, 0)?;
    let tool_alt = format!("tool: {}", tool_rules.join(" | "));
    let calls_expr = match close_expr {
        Some(close) => format!("(ws {open_expr} ws tool ws {close})+"),
        None => format!("(ws {open_expr} ws tool)+"),
    };
    let start_rule = format!("start: ws ({calls_expr} | {answer_rule}) ws");
    Ok(builder.finish(vec![start_rule, tool_alt]))
}

fn build_muse_glimmer_tool_lark(
    tools: &[ToolDefinition],
    start_expr: &str,
    msg_expr: &str,
    eom_expr: &str,
    forced: bool,
) -> Result<String, CodecError> {
    if tools.is_empty() {
        return Err(CodecError::Grammar(
            "cannot build tool grammar from empty tool list".to_string(),
        ));
    }
    let mut builder = UnorderedLarkBuilder::new();
    let open_calls = serde_json::to_string(GLIMMER_CALLS_OPEN)
        .map_err(|e| CodecError::Grammar(e.to_string()))?;
    let close_calls = serde_json::to_string(GLIMMER_CALLS_CLOSE)
        .map_err(|e| CodecError::Grammar(e.to_string()))?;

    let mut inv_rules = Vec::with_capacity(tools.len());
    let mut gcall_rules = Vec::with_capacity(tools.len());
    for (idx, tool) in tools.iter().enumerate() {
        let inv_rule = builder.compile_glimmer_invoke(tool)?;
        inv_rules.push(inv_rule.clone());
        if forced {
            let name_lit = serde_json::to_string(&tool.name)
                .map_err(|e| CodecError::Grammar(e.to_string()))?;
            let gcall = format!("gcall_{idx}");
            builder.add_rule(
                &gcall,
                &format!(
                    "\" to=\" {name_lit} (\" constrain=\" /[a-zA-Z0-9_-]+/)? {msg_expr} ws {open_calls} ws {inv_rule} (ws ginv_any)* ws {close_calls}"
                ),
            );
            gcall_rules.push(gcall);
        }
    }

    let inv_any = format!("ginv_any: {}", inv_rules.join(" | "));
    if !forced {
        let start_rule = format!("start: ws ginv_any (ws ginv_any)* ws {close_calls}");
        return Ok(builder.finish(vec![start_rule, inv_any]));
    }

    let gcall_any = format!("gcall: {}", gcall_rules.join(" | "));
    let direct_calls = format!("{open_calls} ws ginv_any (ws ginv_any)* ws {close_calls}");
    let start_rule = format!(
        "start: ({start_expr} \"assistant\")? gcall (ws {eom_expr} ws {start_expr} \"assistant\" gcall)* | ws {direct_calls}"
    );
    Ok(builder.finish(vec![start_rule, gcall_any, inv_any]))
}

fn build_muse_glimmer_json_lark(
    schema: &Value,
    start_expr: &str,
    msg_expr: &str,
) -> Result<String, CodecError> {
    let mut builder = UnorderedLarkBuilder::new();
    let answer_rule = builder.compile_schema(schema, schema, 0)?;
    let start_rule = format!(
        "start: (({start_expr} \"assistant\")? \" to=user\" (\" constrain=\" /[a-zA-Z0-9_-]+/)? {msg_expr})? ws {answer_rule} ws"
    );
    Ok(builder.finish(vec![start_rule]))
}

fn build_muse_glimmer_tools_or_json_lark(
    tools: &[ToolDefinition],
    schema: &Value,
    start_expr: &str,
    msg_expr: &str,
    eom_expr: &str,
) -> Result<String, CodecError> {
    if tools.is_empty() {
        return build_muse_glimmer_json_lark(schema, start_expr, msg_expr);
    }
    let mut builder = UnorderedLarkBuilder::new();
    let open_calls = serde_json::to_string(GLIMMER_CALLS_OPEN)
        .map_err(|e| CodecError::Grammar(e.to_string()))?;
    let close_calls = serde_json::to_string(GLIMMER_CALLS_CLOSE)
        .map_err(|e| CodecError::Grammar(e.to_string()))?;

    let mut inv_rules = Vec::with_capacity(tools.len());
    let mut gcall_rules = Vec::with_capacity(tools.len());
    for (idx, tool) in tools.iter().enumerate() {
        let inv_rule = builder.compile_glimmer_invoke(tool)?;
        inv_rules.push(inv_rule.clone());
        let name_lit =
            serde_json::to_string(&tool.name).map_err(|e| CodecError::Grammar(e.to_string()))?;
        let gcall = format!("gcall_{idx}");
        builder.add_rule(
            &gcall,
            &format!(
                "\" to=\" {name_lit} (\" constrain=\" /[a-zA-Z0-9_-]+/)? {msg_expr} ws {open_calls} ws {inv_rule} (ws ginv_any)* ws {close_calls}"
            ),
        );
        gcall_rules.push(gcall);
    }
    let answer_rule = builder.compile_schema(schema, schema, 0)?;
    let inv_any = format!("ginv_any: {}", inv_rules.join(" | "));
    let gcall_any = format!("gcall: {}", gcall_rules.join(" | "));
    let user_branch = format!(
        "(({start_expr} \"assistant\")? \" to=user\" (\" constrain=\" /[a-zA-Z0-9_-]+/)? {msg_expr})? ws {answer_rule} ws"
    );
    let call_branch = format!(
        "({start_expr} \"assistant\")? gcall (ws {eom_expr} ws {start_expr} \"assistant\" gcall)*"
    );
    let start_rule = format!("start: {call_branch} | {user_branch}");
    Ok(builder.finish(vec![start_rule, gcall_any, inv_any]))
}

fn build_deepseek_v41_tool_lark(
    tools: &[ToolDefinition],
    dsml_expr: &str,
    forced: bool,
) -> Result<String, CodecError> {
    if tools.is_empty() {
        return Err(CodecError::Grammar(
            "cannot build tool grammar from empty tool list".to_string(),
        ));
    }
    let mut builder = UnorderedLarkBuilder::new();
    let open_calls = format!("\"<\" {dsml_expr} \" calls>\"");
    let close_calls = format!("\"</\" {dsml_expr} \" calls>\"");
    let mut inv_rules = Vec::with_capacity(tools.len());
    for tool in tools {
        inv_rules.push(builder.compile_dsml_v41_invoke(tool, dsml_expr)?);
    }
    let inv_any = format!("dinv_any: {}", inv_rules.join(" | "));
    let start_rule = if forced {
        format!("start: ws {open_calls} ws dinv_any (ws dinv_any)* ws {close_calls}")
    } else {
        format!("start: ws dinv_any (ws dinv_any)* ws {close_calls}")
    };
    Ok(builder.finish(vec![start_rule, inv_any]))
}

fn build_deepseek_v41_tools_or_json_lark(
    tools: &[ToolDefinition],
    schema: &Value,
    dsml_expr: &str,
) -> Result<String, CodecError> {
    if tools.is_empty() {
        return build_unordered_json_schema_lark(schema);
    }
    let mut builder = UnorderedLarkBuilder::new();
    let open_calls = format!("\"<\" {dsml_expr} \" calls>\"");
    let close_calls = format!("\"</\" {dsml_expr} \" calls>\"");
    let mut inv_rules = Vec::with_capacity(tools.len());
    for tool in tools {
        inv_rules.push(builder.compile_dsml_v41_invoke(tool, dsml_expr)?);
    }
    let answer_rule = builder.compile_schema(schema, schema, 0)?;
    let inv_any = format!("dinv_any: {}", inv_rules.join(" | "));
    let start_rule = format!(
        "start: ws ({open_calls} ws dinv_any (ws dinv_any)* ws {close_calls} | {answer_rule}) ws"
    );
    Ok(builder.finish(vec![start_rule, inv_any]))
}

type GrammarCacheKey = (u8, u8, [u8; 32]);

struct GrammarMatcherCache {
    entries: HashMap<GrammarCacheKey, Matcher>,
    order: VecDeque<GrammarCacheKey>,
    capacity: usize,
}

impl GrammarMatcherCache {
    fn new(capacity: usize) -> Self {
        Self {
            entries: HashMap::with_capacity(capacity),
            order: VecDeque::with_capacity(capacity),
            capacity,
        }
    }

    fn get(&mut self, key: &GrammarCacheKey) -> Option<Matcher> {
        let m = self.entries.get(key)?.deep_clone();
        if let Some(pos) = self.order.iter().position(|k| k == key) {
            self.order.remove(pos);
            self.order.push_back(*key);
        }
        Some(m)
    }

    fn insert(&mut self, key: GrammarCacheKey, matcher: Matcher) {
        if self.entries.contains_key(&key) {
            if let Some(pos) = self.order.iter().position(|k| k == &key) {
                self.order.remove(pos);
            }
            self.order.push_back(key);
            self.entries.insert(key, matcher);
            return;
        }
        while self.entries.len() >= self.capacity {
            if let Some(oldest) = self.order.pop_front() {
                self.entries.remove(&oldest);
            } else {
                break;
            }
        }
        self.order.push_back(key);
        self.entries.insert(key, matcher);
    }

    fn len(&self) -> usize {
        self.entries.len()
    }
}

#[derive(Clone)]
pub struct GrammarEngine {
    factory: Arc<ParserFactory>,
    p_cores: Vec<usize>,
    cache: Arc<Mutex<GrammarMatcherCache>>,
    cache_hits: Arc<AtomicU64>,
}

impl GrammarEngine {
    pub fn new(tok_env: TokEnv) -> Result<Self, CodecError> {
        let mut factory =
            ParserFactory::new_simple(&tok_env).map_err(|e| CodecError::Grammar(e.to_string()))?;
        factory.quiet();
        factory.limits_mut().verbose_errors = false;
        let p_cores = HardwareCaps::detect().cpu.grammar_cores();
        Ok(Self {
            factory: Arc::new(factory),
            p_cores,
            cache: Arc::new(Mutex::new(GrammarMatcherCache::new(GRAMMAR_CACHE_CAPACITY))),
            cache_hits: Arc::new(AtomicU64::new(0)),
        })
    }

    pub fn from_codec(codec: &HfChatCodec) -> Result<Self, CodecError> {
        let env = codec.tok_env()?;
        Self::new(env)
    }

    pub fn from_chat_codec<C: ChatCodec + ?Sized>(codec: &C) -> Result<Self, CodecError> {
        let env = codec.tok_env()?;
        Self::new(env)
    }

    pub fn p_cores(&self) -> &[usize] {
        &self.p_cores
    }

    pub fn cache_len(&self) -> usize {
        self.cache.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    pub fn cache_hits(&self) -> u64 {
        self.cache_hits.load(Ordering::Acquire)
    }

    pub fn pin_current_thread(&self) -> Result<(), CodecError> {
        pin_current_thread(&self.p_cores).map_err(|e| CodecError::Grammar(e.to_string()))
    }

    fn special_or_literal(&self, token_text: &str) -> Result<String, CodecError> {
        match self
            .factory
            .tok_env()
            .tok_trie()
            .get_special_token(token_text)
        {
            Some(tok_id) => Ok(format!("<[{tok_id}]>")),
            None => {
                serde_json::to_string(token_text).map_err(|e| CodecError::Grammar(e.to_string()))
            }
        }
    }

    fn create_matcher_for_dialect(
        &self,
        spec: &GrammarSpec,
        dialect_hint: Option<ChatDialect>,
    ) -> Result<Matcher, CodecError> {
        let key = spec.cache_key(dialect_hint);
        if let Some(hit) = self
            .cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
        {
            self.cache_hits.fetch_add(1, Ordering::AcqRel);
            return Ok(hit);
        }

        let grammar = match spec {
            GrammarSpec::JsonSchema(schema) if dialect_hint == Some(ChatDialect::MuseGlimmer) => {
                let start_expr = self.special_or_literal(GLIMMER_START)?;
                let msg_expr = self.special_or_literal(GLIMMER_MESSAGE)?;
                let lark = build_muse_glimmer_json_lark(schema, &start_expr, &msg_expr)?;
                TopLevelGrammar::from_lark(lark)
            }
            GrammarSpec::ToolCalls { tools, dialect } => match dialect {
                ChatDialect::MistralTekken => {
                    let tool_calls_expr = self.special_or_literal("[TOOL_CALLS]")?;
                    let args_expr = self.special_or_literal("[ARGS]")?;
                    let lark =
                        build_mistral_tekken_lark(tools, &tool_calls_expr, &args_expr, false)?;
                    TopLevelGrammar::from_lark(lark)
                }
                ChatDialect::MuseGlimmer => {
                    let start_expr = self.special_or_literal(GLIMMER_START)?;
                    let msg_expr = self.special_or_literal(GLIMMER_MESSAGE)?;
                    let eom_expr = self.special_or_literal(GLIMMER_EOM)?;
                    let lark = build_muse_glimmer_tool_lark(
                        tools,
                        &start_expr,
                        &msg_expr,
                        &eom_expr,
                        false,
                    )?;
                    TopLevelGrammar::from_lark(lark)
                }
                ChatDialect::Qwen | ChatDialect::Llama => {
                    let close_expr = dialect
                        .tags()
                        .tool_call_close
                        .map(|t| self.special_or_literal(t))
                        .transpose()?;
                    let lark = build_tagged_tool_lark(tools, None, close_expr.as_deref(), false)?;
                    TopLevelGrammar::from_lark(lark)
                }
                ChatDialect::DeepSeekV41 => {
                    let dsml_expr = self.special_or_literal("\u{ff5c}DSML\u{ff5c}")?;
                    let lark = build_deepseek_v41_tool_lark(tools, &dsml_expr, false)?;
                    TopLevelGrammar::from_lark(lark)
                }
            },
            GrammarSpec::ForcedToolCalls { tools, dialect } => match dialect {
                ChatDialect::MistralTekken => {
                    let tool_calls_expr = self.special_or_literal("[TOOL_CALLS]")?;
                    let args_expr = self.special_or_literal("[ARGS]")?;
                    let lark =
                        build_mistral_tekken_lark(tools, &tool_calls_expr, &args_expr, true)?;
                    TopLevelGrammar::from_lark(lark)
                }
                ChatDialect::MuseGlimmer => {
                    let start_expr = self.special_or_literal(GLIMMER_START)?;
                    let msg_expr = self.special_or_literal(GLIMMER_MESSAGE)?;
                    let eom_expr = self.special_or_literal(GLIMMER_EOM)?;
                    let lark = build_muse_glimmer_tool_lark(
                        tools,
                        &start_expr,
                        &msg_expr,
                        &eom_expr,
                        true,
                    )?;
                    TopLevelGrammar::from_lark(lark)
                }
                ChatDialect::Qwen | ChatDialect::Llama => {
                    let tags = dialect.tags();
                    let open_expr = self.special_or_literal(tags.tool_call_open)?;
                    let close_expr = tags
                        .tool_call_close
                        .map(|t| self.special_or_literal(t))
                        .transpose()?;
                    let lark = build_tagged_tool_lark(
                        tools,
                        Some(&open_expr),
                        close_expr.as_deref(),
                        true,
                    )?;
                    TopLevelGrammar::from_lark(lark)
                }
                ChatDialect::DeepSeekV41 => {
                    let dsml_expr = self.special_or_literal("\u{ff5c}DSML\u{ff5c}")?;
                    let lark = build_deepseek_v41_tool_lark(tools, &dsml_expr, true)?;
                    TopLevelGrammar::from_lark(lark)
                }
            },
            GrammarSpec::ToolCallsOrJsonSchema {
                tools,
                dialect,
                schema,
            } => match dialect {
                ChatDialect::MistralTekken => {
                    let tool_calls_expr = self.special_or_literal("[TOOL_CALLS]")?;
                    let args_expr = self.special_or_literal("[ARGS]")?;
                    let lark = build_mistral_tekken_tools_or_json_lark(
                        tools,
                        schema,
                        &tool_calls_expr,
                        &args_expr,
                    )?;
                    TopLevelGrammar::from_lark(lark)
                }
                ChatDialect::MuseGlimmer => {
                    let start_expr = self.special_or_literal(GLIMMER_START)?;
                    let msg_expr = self.special_or_literal(GLIMMER_MESSAGE)?;
                    let eom_expr = self.special_or_literal(GLIMMER_EOM)?;
                    let lark = build_muse_glimmer_tools_or_json_lark(
                        tools,
                        schema,
                        &start_expr,
                        &msg_expr,
                        &eom_expr,
                    )?;
                    TopLevelGrammar::from_lark(lark)
                }
                ChatDialect::Qwen | ChatDialect::Llama => {
                    let tags = dialect.tags();
                    let open_expr = self.special_or_literal(tags.tool_call_open)?;
                    let close_expr = tags
                        .tool_call_close
                        .map(|t| self.special_or_literal(t))
                        .transpose()?;
                    let lark = build_tagged_tools_or_json_lark(
                        tools,
                        schema,
                        &open_expr,
                        close_expr.as_deref(),
                    )?;
                    TopLevelGrammar::from_lark(lark)
                }
                ChatDialect::DeepSeekV41 => {
                    let dsml_expr = self.special_or_literal("\u{ff5c}DSML\u{ff5c}")?;
                    let lark = build_deepseek_v41_tools_or_json_lark(tools, schema, &dsml_expr)?;
                    TopLevelGrammar::from_lark(lark)
                }
            },
            other => other.to_top_level_grammar()?,
        };
        let parser = self.factory.create_parser(grammar);
        let matcher = Matcher::new(parser);
        if let Some(err) = matcher.get_error() {
            return Err(CodecError::Grammar(err));
        }
        let cloned = matcher.deep_clone();
        self.cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key, matcher);
        Ok(cloned)
    }

    pub fn create_matcher(&self, spec: &GrammarSpec) -> Result<Matcher, CodecError> {
        self.create_matcher_for_dialect(spec, None)
    }

    pub fn create_lazy_controller(
        &self,
        config: LazyGrammarConfig,
    ) -> Result<LazyGrammarController, CodecError> {
        let dialect_hint = if matches!(config.spec, GrammarSpec::JsonSchema(_))
            && config.dialect == ChatDialect::MuseGlimmer
        {
            Some(ChatDialect::MuseGlimmer)
        } else {
            None
        };
        let matcher = self.create_matcher_for_dialect(&config.spec, dialect_hint)?;
        let tok_env = self.factory.tok_env().clone();
        Ok(LazyGrammarController::new(
            matcher,
            tok_env,
            config,
            self.p_cores.clone(),
        ))
    }
}

#[derive(Debug, Clone)]
pub struct LazyGrammarConfig {
    pub spec: GrammarSpec,
    pub dialect: ChatDialect,
    pub trigger_tags: Vec<String>,
    pub rearm_after_close: bool,
    pub pin_to_p_cores: bool,
    pub force_after_think: bool,
    pub allow_optional_think: bool,
}

impl LazyGrammarConfig {
    pub fn for_tool_calls(dialect: ChatDialect, tools: Vec<ToolDefinition>) -> Self {
        let tags = dialect.tags();
        let trigger_tags = vec![tags.tool_call_open.to_string()];
        Self {
            spec: GrammarSpec::ToolCalls { tools, dialect },
            dialect,
            trigger_tags,
            rearm_after_close: true,
            pin_to_p_cores: true,
            force_after_think: false,
            allow_optional_think: false,
        }
    }

    pub fn forced_tool_calls(
        dialect: ChatDialect,
        tools: Vec<ToolDefinition>,
        allow_thinking_first: bool,
    ) -> Self {
        let tags = dialect.tags();
        let trigger_tags = if allow_thinking_first {
            vec![tags.tool_call_open.to_string()]
        } else {
            Vec::new()
        };
        Self {
            spec: GrammarSpec::ForcedToolCalls { tools, dialect },
            dialect,
            trigger_tags,
            rearm_after_close: false,
            pin_to_p_cores: true,
            force_after_think: allow_thinking_first,
            allow_optional_think: false,
        }
    }

    pub fn immediate_json_schema(dialect: ChatDialect, schema: Value) -> Self {
        Self::json_schema_after_think(dialect, schema, false)
    }

    pub fn json_schema_after_think(
        dialect: ChatDialect,
        schema: Value,
        wait_for_think_close: bool,
    ) -> Self {
        Self {
            spec: GrammarSpec::JsonSchema(schema),
            dialect,
            trigger_tags: Vec::new(),
            rearm_after_close: false,
            pin_to_p_cores: true,
            force_after_think: wait_for_think_close,
            allow_optional_think: false,
        }
    }

    pub fn json_schema_with_thinking(
        dialect: ChatDialect,
        schema: Value,
        prompt_in_think: bool,
        enable_thinking: bool,
    ) -> Self {
        Self {
            spec: GrammarSpec::JsonSchema(schema),
            dialect,
            trigger_tags: Vec::new(),
            rearm_after_close: false,
            pin_to_p_cores: true,
            force_after_think: prompt_in_think,
            allow_optional_think: enable_thinking && !prompt_in_think,
        }
    }

    pub fn tool_calls_or_json_schema(
        dialect: ChatDialect,
        tools: Vec<ToolDefinition>,
        schema: Value,
        wait_for_think_close: bool,
    ) -> Self {
        Self {
            spec: GrammarSpec::ToolCallsOrJsonSchema {
                tools,
                dialect,
                schema,
            },
            dialect,
            trigger_tags: Vec::new(),
            rearm_after_close: false,
            pin_to_p_cores: true,
            force_after_think: wait_for_think_close,
            allow_optional_think: false,
        }
    }

    pub fn tool_calls_or_json_schema_with_thinking(
        dialect: ChatDialect,
        tools: Vec<ToolDefinition>,
        schema: Value,
        prompt_in_think: bool,
        enable_thinking: bool,
    ) -> Self {
        Self {
            spec: GrammarSpec::ToolCallsOrJsonSchema {
                tools,
                dialect,
                schema,
            },
            dialect,
            trigger_tags: Vec::new(),
            rearm_after_close: false,
            pin_to_p_cores: true,
            force_after_think: prompt_in_think,
            allow_optional_think: enable_thinking && !prompt_in_think,
        }
    }

    pub fn with_optional_think(mut self, allow: bool) -> Self {
        self.allow_optional_think = allow && !self.force_after_think;
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MaskAction {
    Unconstrained,
    Mask(SimpleVob),
    Stop,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaskActionRef<'a> {
    Unconstrained,
    Stop,
    ForceToken(u32),
    AllowedBits(&'a [u32]),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenAllowCheck {
    Unconstrained,
    Allowed,
    ForceToken(u32),
    Denied,
    Stop,
}

enum CachedMaskAction {
    Stop,
    Mask {
        vob: SimpleVob,
        single_token: Option<u32>,
    },
}

fn single_allowed_token(bits: &[u32], vocab_limit: usize) -> Option<u32> {
    let mut found: Option<u32> = None;
    for (wi, &word) in bits.iter().enumerate() {
        let base = wi * 32;
        if base >= vocab_limit {
            break;
        }
        let rem = vocab_limit - base;
        let masked = if rem < 32 {
            word & ((1u32 << rem) - 1)
        } else {
            word
        };
        let ones = masked.count_ones();
        if ones == 0 {
            continue;
        }
        if ones > 1 || found.is_some() {
            return None;
        }
        found = Some((base + masked.trailing_zeros() as usize) as u32);
    }
    found
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GrammarStats {
    pub unconstrained_steps: u64,
    pub constrained_steps: u64,
    pub activations: u64,
    pub rollbacks: u64,
    pub total_constrained_mask_ns: u64,
}

impl GrammarStats {
    pub fn avg_constrained_mask_us(&self) -> f64 {
        if self.constrained_steps == 0 {
            0.0
        } else {
            (self.total_constrained_mask_ns as f64) / (self.constrained_steps as f64) / 1000.0
        }
    }
}

pub struct LazyGrammarController {
    matcher: Matcher,
    tok_env: TokEnv,
    dialect: ChatDialect,
    trigger_tags: Vec<String>,
    rearm_after_close: bool,
    pin_to_p_cores: bool,
    force_after_think: bool,
    allow_optional_think: bool,
    optional_think_seqs: Vec<Vec<TokenId>>,
    think_prefix_matched: Vec<TokenId>,
    think_prefix_in_matcher: bool,
    optional_think_orig_allowed: Vec<(u32, bool)>,
    cached_mask: Option<CachedMaskAction>,
    p_cores: Vec<usize>,
    affinity_guard: Option<ThreadAffinityGuard>,
    active: bool,
    in_think: bool,
    tokens_in_region: usize,
    tail: String,
    tail_tokens: Vec<(TokenId, usize)>,
    max_tail_bytes: usize,
    stats: GrammarStats,
}

impl LazyGrammarController {
    fn new(
        matcher: Matcher,
        tok_env: TokEnv,
        config: LazyGrammarConfig,
        p_cores: Vec<usize>,
    ) -> Self {
        let tags = config.dialect.tags();
        let mut max_tag = tags.think_open.len().max(tags.think_close.len());
        if let Some(t) = tags.alt_think_open {
            max_tag = max_tag.max(t.len());
        }
        if let Some(t) = tags.alt_think_close {
            max_tag = max_tag.max(t.len());
        }
        for t in &config.trigger_tags {
            max_tag = max_tag.max(t.len());
        }
        let immediate = config.trigger_tags.is_empty() && !config.force_after_think;
        let optional_think_seqs = if config.allow_optional_think {
            build_optional_think_seqs(&tok_env, config.dialect)
        } else {
            Vec::new()
        };
        let allow_optional_think =
            config.allow_optional_think && !optional_think_seqs.is_empty() && immediate;
        Self {
            matcher,
            tok_env,
            dialect: config.dialect,
            trigger_tags: config.trigger_tags,
            rearm_after_close: config.rearm_after_close,
            pin_to_p_cores: config.pin_to_p_cores,
            force_after_think: config.force_after_think,
            allow_optional_think,
            optional_think_seqs,
            think_prefix_matched: Vec::new(),
            think_prefix_in_matcher: true,
            optional_think_orig_allowed: Vec::new(),
            cached_mask: None,
            p_cores,
            affinity_guard: None,
            active: immediate,
            in_think: false,
            tokens_in_region: 0,
            tail: String::new(),
            tail_tokens: Vec::new(),
            max_tail_bytes: max_tag.max(32),
            stats: GrammarStats {
                activations: u64::from(immediate),
                ..GrammarStats::default()
            },
        }
    }

    fn ensure_pinned(&mut self) {
        if self.pin_to_p_cores && self.affinity_guard.is_none() {
            self.affinity_guard = Some(ThreadAffinityGuard::pin(&self.p_cores));
        }
    }

    pub fn is_active(&self) -> bool {
        self.active
    }

    pub fn in_think(&self) -> bool {
        self.in_think
    }

    pub fn set_in_think(&mut self, in_think: bool) {
        self.cached_mask = None;
        self.in_think = in_think;
        if in_think {
            self.allow_optional_think = false;
            self.think_prefix_matched.clear();
            self.optional_think_orig_allowed.clear();
        }
    }

    pub fn stats(&self) -> GrammarStats {
        self.stats
    }

    pub fn is_accepting(&mut self) -> Result<bool, CodecError> {
        if !self.active {
            return Ok(false);
        }
        self.matcher
            .is_accepting()
            .map_err(|e| CodecError::Grammar(e.to_string()))
    }

    fn populate_cached_mask(&mut self) -> Result<bool, CodecError> {
        if !self.active {
            self.stats.unconstrained_steps += 1;
            return Ok(false);
        }
        if self.cached_mask.is_some() {
            return Ok(true);
        }

        self.ensure_pinned();

        if self.allow_optional_think && !self.think_prefix_in_matcher {
            self.optional_think_orig_allowed.clear();
            let vocab = self.tok_env.tok_trie().vocab_size();
            let mut vob = SimpleVob::alloc(vocab);
            let k = self.think_prefix_matched.len();
            for seq in &self.optional_think_seqs {
                if seq.len() > k && seq[..k] == self.think_prefix_matched[..] {
                    vob.allow_token(seq[k]);
                }
            }
            let single_token = single_allowed_token(vob.as_slice(), vob.len());
            self.cached_mask = Some(CachedMaskAction::Mask { vob, single_token });
            self.stats.constrained_steps += 1;
            return Ok(true);
        }

        if self.matcher.is_stopped() {
            if self.rearm_after_close {
                self.deactivate_and_reset()?;
                self.stats.unconstrained_steps += 1;
                return Ok(false);
            }
            self.cached_mask = Some(CachedMaskAction::Stop);
            return Ok(true);
        }

        let t0 = Instant::now();
        let mut mask = self
            .matcher
            .compute_mask()
            .map_err(|e| CodecError::Grammar(e.to_string()))?;
        if self.allow_optional_think {
            self.optional_think_orig_allowed.clear();
            let k = self.think_prefix_matched.len();
            for seq in &self.optional_think_seqs {
                if seq.len() > k && seq[..k] == self.think_prefix_matched[..] {
                    let tok = seq[k];
                    if !self
                        .optional_think_orig_allowed
                        .iter()
                        .any(|&(t, _)| t == tok)
                    {
                        self.optional_think_orig_allowed
                            .push((tok, mask.is_allowed(tok)));
                    }
                    mask.allow_token(tok);
                }
            }
        }
        let elapsed_ns = t0.elapsed().as_nanos() as u64;
        self.stats.constrained_steps += 1;
        self.stats.total_constrained_mask_ns += elapsed_ns;
        let single_token = single_allowed_token(mask.as_slice(), mask.len());
        self.cached_mask = Some(CachedMaskAction::Mask {
            vob: mask,
            single_token,
        });
        Ok(true)
    }

    pub fn compute_mask_ref(&mut self) -> Result<MaskActionRef<'_>, CodecError> {
        if !self.populate_cached_mask()? {
            return Ok(MaskActionRef::Unconstrained);
        }
        match self.cached_mask.as_ref() {
            Some(CachedMaskAction::Stop) => Ok(MaskActionRef::Stop),
            Some(CachedMaskAction::Mask {
                single_token: Some(tok),
                ..
            }) => Ok(MaskActionRef::ForceToken(*tok)),
            Some(CachedMaskAction::Mask {
                vob,
                single_token: None,
            }) => Ok(MaskActionRef::AllowedBits(vob.as_slice())),
            None => Ok(MaskActionRef::Unconstrained),
        }
    }

    pub fn check_token_allowed(&mut self, token_id: u32) -> Result<TokenAllowCheck, CodecError> {
        if !self.populate_cached_mask()? {
            return Ok(TokenAllowCheck::Unconstrained);
        }
        match self.cached_mask.as_ref() {
            Some(CachedMaskAction::Stop) => Ok(TokenAllowCheck::Stop),
            Some(CachedMaskAction::Mask {
                single_token: Some(tok),
                ..
            }) => Ok(TokenAllowCheck::ForceToken(*tok)),
            Some(CachedMaskAction::Mask {
                vob,
                single_token: None,
            }) => {
                let idx = token_id as usize;
                if idx < vob.len() && vob.is_allowed(token_id) {
                    Ok(TokenAllowCheck::Allowed)
                } else {
                    Ok(TokenAllowCheck::Denied)
                }
            }
            None => Ok(TokenAllowCheck::Unconstrained),
        }
    }

    pub fn compute_mask(&mut self) -> Result<MaskAction, CodecError> {
        if !self.populate_cached_mask()? {
            return Ok(MaskAction::Unconstrained);
        }
        match self.cached_mask.as_ref() {
            Some(CachedMaskAction::Stop) => Ok(MaskAction::Stop),
            Some(CachedMaskAction::Mask { vob, .. }) => Ok(MaskAction::Mask(vob.clone())),
            None => Ok(MaskAction::Unconstrained),
        }
    }

    pub fn commit_token(&mut self, token_id: u32, token_text: &str) -> Result<bool, CodecError> {
        self.cached_mask = None;
        if self.active {
            if self.allow_optional_think {
                let mut candidate = self.think_prefix_matched.clone();
                candidate.push(token_id);

                let full_match = self.optional_think_seqs.contains(&candidate);
                if full_match {
                    self.in_think = true;
                    self.active = false;
                    self.force_after_think = true;
                    self.allow_optional_think = false;
                    self.think_prefix_matched.clear();
                    self.think_prefix_in_matcher = true;
                    self.optional_think_orig_allowed.clear();
                    self.tokens_in_region = 0;
                    self.tail.clear();
                    self.tail_tokens.clear();
                    self.affinity_guard = None;
                    self.matcher
                        .reset()
                        .map_err(|e| CodecError::Grammar(e.to_string()))?;
                    return Ok(false);
                }

                let prefix_match = self
                    .optional_think_seqs
                    .iter()
                    .any(|s| s.len() > candidate.len() && s[..candidate.len()] == candidate[..]);
                if prefix_match {
                    self.think_prefix_matched = candidate;
                    if self.think_prefix_in_matcher {
                        let grammar_allows = match self
                            .optional_think_orig_allowed
                            .iter()
                            .find(|&&(t, _)| t == token_id)
                            .map(|&(_, allowed)| allowed)
                        {
                            Some(allowed) => allowed,
                            None => self
                                .matcher
                                .compute_mask()
                                .map(|m| m.is_allowed(token_id))
                                .unwrap_or(false),
                        };
                        self.optional_think_orig_allowed.clear();
                        if grammar_allows {
                            self.matcher
                                .consume_token(token_id)
                                .map_err(|e| CodecError::Grammar(e.to_string()))?;
                            self.tokens_in_region += 1;
                        } else {
                            self.think_prefix_in_matcher = false;
                        }
                    }
                    return Ok(true);
                }

                self.allow_optional_think = false;
                self.think_prefix_matched.clear();
                self.think_prefix_in_matcher = true;
                self.optional_think_orig_allowed.clear();
            }

            self.matcher
                .consume_token(token_id)
                .map_err(|e| CodecError::Grammar(e.to_string()))?;
            self.tokens_in_region += 1;
            if self.matcher.is_stopped() && self.rearm_after_close {
                self.deactivate_and_reset()?;
            }
            return Ok(self.active);
        }

        let was_in_think = self.in_think;
        self.tail.push_str(token_text);
        self.tail_tokens.push((token_id, token_text.len()));
        self.update_think_state();

        if self.force_after_think && was_in_think && !self.in_think {
            self.active = true;
            self.force_after_think = false;
            self.tokens_in_region = 0;
            self.tail.clear();
            self.tail_tokens.clear();
            self.stats.activations += 1;
            self.ensure_pinned();
            return Ok(true);
        }

        if !self.in_think
            && !self.trigger_tags.is_empty()
            && let Some(matched_tag) = self
                .trigger_tags
                .iter()
                .find(|tag| self.tail.ends_with(tag.as_str()))
                .cloned()
        {
            self.active = true;
            self.tokens_in_region = 0;
            self.stats.activations += 1;
            self.ensure_pinned();
            if self.force_after_think {
                self.force_after_think = false;
                let consumed = self.consume_trigger_tokens(&matched_tag)?;
                self.tokens_in_region = consumed;
            }
            self.tail.clear();
            self.tail_tokens.clear();
            return Ok(true);
        }

        trim_tail_with_tokens(&mut self.tail, &mut self.tail_tokens, self.max_tail_bytes);
        Ok(false)
    }

    fn consume_trigger_tokens(&mut self, matched_tag: &str) -> Result<usize, CodecError> {
        let mut needed = matched_tag.len();
        let mut collected_rev = Vec::new();
        for &(tid, blen) in self.tail_tokens.iter().rev() {
            collected_rev.push(tid);
            if blen >= needed {
                needed = 0;
                break;
            }
            needed -= blen;
        }
        if needed == 0 && !collected_rev.is_empty() {
            collected_rev.reverse();
            let mut ok = true;
            for &tid in &collected_rev {
                if self.matcher.consume_token(tid).is_err() {
                    ok = false;
                    break;
                }
            }
            if ok {
                return Ok(collected_rev.len());
            }
            self.matcher
                .reset()
                .map_err(|e| CodecError::Grammar(e.to_string()))?;
        }

        let fallback = self.tok_env.tokenize_bytes_special(matched_tag.as_bytes());
        for &tid in &fallback {
            self.matcher
                .consume_token(tid)
                .map_err(|e| CodecError::Grammar(e.to_string()))?;
        }
        Ok(fallback.len())
    }

    pub fn rollback(&mut self, num_tokens: usize) -> Result<(), CodecError> {
        self.cached_mask = None;
        if !self.active || num_tokens == 0 {
            return Ok(());
        }
        self.optional_think_orig_allowed.clear();
        let step = num_tokens.min(self.tokens_in_region);
        if step == self.tokens_in_region {
            self.matcher
                .reset()
                .map_err(|e| CodecError::Grammar(e.to_string()))?;
            self.tokens_in_region = 0;
        } else {
            self.matcher
                .rollback(step)
                .map_err(|e| CodecError::Grammar(e.to_string()))?;
            self.tokens_in_region -= step;
        }
        self.stats.rollbacks += 1;
        Ok(())
    }

    pub fn deactivate_and_reset(&mut self) -> Result<(), CodecError> {
        self.cached_mask = None;
        self.active = false;
        self.tokens_in_region = 0;
        self.tail.clear();
        self.tail_tokens.clear();
        self.think_prefix_matched.clear();
        self.think_prefix_in_matcher = true;
        self.optional_think_orig_allowed.clear();
        self.affinity_guard = None;
        self.matcher
            .reset()
            .map_err(|e| CodecError::Grammar(e.to_string()))
    }

    fn update_think_state(&mut self) {
        let tags = self.dialect.tags();
        let mut opens: Vec<&str> = vec![tags.think_open];
        if let Some(alt) = tags.alt_think_open {
            opens.push(alt);
        }
        let mut closes: Vec<&str> = vec![tags.think_close];
        if let Some(alt) = tags.alt_think_close {
            closes.push(alt);
        }

        let glimmer_open_mark = format!(" to=self{M_MESSAGE}");
        let glimmer_close_mark = M_EOM.to_string();
        if self.dialect == ChatDialect::MuseGlimmer {
            opens.push(glimmer_open_mark.as_str());
            closes.push(glimmer_close_mark.as_str());
        }

        let mut last_open = None;
        for open in opens {
            if let Some(pos) = self.tail.rfind(open) {
                last_open = Some(last_open.map_or(pos, |p: usize| p.max(pos)));
            }
        }
        let mut last_close = None;
        for close in closes {
            if let Some(pos) = self.tail.rfind(close) {
                last_close = Some(last_close.map_or(pos, |p: usize| p.max(pos)));
            }
        }

        match (last_open, last_close) {
            (Some(o), Some(c)) => self.in_think = o > c,
            (Some(_), None) => self.in_think = true,
            (None, Some(_)) => self.in_think = false,
            (None, None) => {}
        }
    }
}

fn build_optional_think_seqs(tok_env: &TokEnv, dialect: ChatDialect) -> Vec<Vec<TokenId>> {
    let tags = dialect.tags();
    let mut seqs: Vec<Vec<TokenId>> = Vec::new();
    let trie = tok_env.tok_trie();
    let mut push_tag = |tag: &str| {
        if let Some(tid) = trie.get_special_token(tag) {
            let v = vec![tid];
            if !seqs.contains(&v) {
                seqs.push(v);
            }
            return;
        }
        let toks = tok_env.tokenize_bytes_special(tag.as_bytes());
        if !toks.is_empty() && !seqs.contains(&toks) {
            seqs.push(toks);
        }
    };
    push_tag(tags.think_open);
    if let Some(alt) = tags.alt_think_open {
        push_tag(alt);
    }
    seqs
}

pub fn apply_mask_to_logits(mask: &SimpleVob, logits: &mut [f32]) {
    let limit = logits.len();
    mask.iter_unset_entries(|idx| {
        if idx < limit {
            logits[idx] = f32::NEG_INFINITY;
        }
    });
}

fn trim_tail_with_tokens(buf: &mut String, tokens: &mut Vec<(TokenId, usize)>, max_bytes: usize) {
    if buf.len() <= max_bytes {
        return;
    }
    let mut cut = buf.len() - max_bytes;
    while !buf.is_char_boundary(cut) {
        cut += 1;
    }
    buf.drain(..cut);
    let mut dropped = 0usize;
    let mut remove_count = 0usize;
    for &(_, blen) in tokens.iter() {
        if dropped + blen <= cut {
            dropped += blen;
            remove_count += 1;
        } else {
            break;
        }
    }
    if remove_count > 0 {
        tokens.drain(..remove_count);
    }
    if dropped < cut
        && let Some(first) = tokens.first_mut()
    {
        first.1 = first.1.saturating_sub(cut - dropped);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grammar_stats_serde_roundtrip() {
        let stats = GrammarStats {
            unconstrained_steps: 42,
            constrained_steps: 17,
            activations: 3,
            rollbacks: 1,
            total_constrained_mask_ns: 850_000,
        };
        let encoded = serde_json::to_string(&stats).unwrap();
        let decoded: GrammarStats = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, stats);
        assert!((decoded.avg_constrained_mask_us() - 50.0).abs() < 1e-9);
    }
}
