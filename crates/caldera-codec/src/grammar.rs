use crate::dialect::{ChatDialect, ToolDefinition};
use crate::hf::HfChatCodec;
use crate::{ChatCodec, CodecError};
use caldera_hal::{HardwareCaps, pin_current_thread};
use llguidance::api::TopLevelGrammar;
use llguidance::toktrie::{SimpleVob, TokEnv};
use llguidance::{Matcher, ParserFactory};
use serde_json::{Map, Value, json};
use std::collections::HashSet;
use std::sync::Arc;
use std::time::Instant;

const MAX_SCHEMA_DEPTH: usize = 16;
const MAX_BITMASK_REQUIRED: usize = 4;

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
                        build_mistral_tekken_lark(tools, "\"[TOOL_CALLS]\"", "\"[ARGS]\"", true)?;
                    Ok(TopLevelGrammar::from_lark(lark))
                }
                ChatDialect::Qwen | ChatDialect::Llama | ChatDialect::MuseGlimmer => {
                    let lark = build_tagged_tool_lark(tools, None, None, false)?;
                    Ok(TopLevelGrammar::from_lark(lark))
                }
            },
            GrammarSpec::ForcedToolCalls { tools, dialect } => match dialect {
                ChatDialect::MistralTekken => {
                    let lark =
                        build_mistral_tekken_lark(tools, "\"[TOOL_CALLS]\"", "\"[ARGS]\"", true)?;
                    Ok(TopLevelGrammar::from_lark(lark))
                }
                ChatDialect::Qwen | ChatDialect::Llama | ChatDialect::MuseGlimmer => {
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
                ChatDialect::Qwen | ChatDialect::Llama | ChatDialect::MuseGlimmer => {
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
            },
        }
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
        ChatDialect::Qwen | ChatDialect::Llama | ChatDialect::MuseGlimmer => Ok(single_call),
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
}

impl UnorderedLarkBuilder {
    fn new() -> Self {
        Self {
            rules: Vec::new(),
            next_id: 0,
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
                        &format!("\" {{\" ws ({kv} (ws \",\" ws {kv})*)? ws \"}}\"")
                            .replace("\" {{", "\"{"),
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
            Some(Value::Bool(true)) => {
                opt_kv_rules.push("jkv".to_string());
            }
            Some(schema_val) if schema_val.is_object() => {
                let vrule = self.compile_schema(schema_val, root, depth + 1)?;
                let extra_kv = self.fresh_name("ekv");
                self.add_rule(&extra_kv, &format!("jstr ws \":\" ws {vrule}"));
                opt_kv_rules.push(extra_kv);
            }
            _ => {}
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

        if n_req <= MAX_BITMASK_REQUIRED {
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

        let mut all_kvs = req_kv_rules;
        all_kvs.extend(opt_kv_rules);
        let any_kv = self.fresh_name("akv");
        self.add_rule(&any_kv, &all_kvs.join(" | "));
        self.add_rule(
            &obj_name,
            &format!("\"{{\" ws {any_kv} (ws \",\" ws {any_kv})* ws \"}}\""),
        );
        Ok(obj_name)
    }

    fn finish(mut self, start_rules: Vec<String>) -> String {
        self.emit_json_primitives();
        let mut out = Vec::with_capacity(start_rules.len() + self.rules.len());
        out.extend(start_rules);
        out.extend(self.rules);
        out.join("\n")
    }
}

fn resolve_json_pointer<'a>(root: &'a Value, pointer: &str) -> Option<&'a Value> {
    let rest = pointer.strip_prefix("#/")?;
    let mut cur = root;
    for part in rest.split('/') {
        let decoded = part.replace("~1", "/").replace("~0", "~");
        cur = cur.get(&decoded)?;
    }
    Some(cur)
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
        format!("start: call ({tool_calls_expr} call)*")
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

#[derive(Clone)]
pub struct GrammarEngine {
    factory: Arc<ParserFactory>,
    p_cores: Vec<usize>,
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

    pub fn create_matcher(&self, spec: &GrammarSpec) -> Result<Matcher, CodecError> {
        let grammar = match spec {
            GrammarSpec::ToolCalls { tools, dialect } => match dialect {
                ChatDialect::MistralTekken => {
                    let tool_calls_expr = self.special_or_literal("[TOOL_CALLS]")?;
                    let args_expr = self.special_or_literal("[ARGS]")?;
                    let lark =
                        build_mistral_tekken_lark(tools, &tool_calls_expr, &args_expr, false)?;
                    TopLevelGrammar::from_lark(lark)
                }
                ChatDialect::Qwen | ChatDialect::Llama | ChatDialect::MuseGlimmer => {
                    let close_expr = dialect
                        .tags()
                        .tool_call_close
                        .map(|t| self.special_or_literal(t))
                        .transpose()?;
                    let lark = build_tagged_tool_lark(tools, None, close_expr.as_deref(), false)?;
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
                ChatDialect::Qwen | ChatDialect::Llama | ChatDialect::MuseGlimmer => {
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
                ChatDialect::Qwen | ChatDialect::Llama | ChatDialect::MuseGlimmer => {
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
            },
            other => other.to_top_level_grammar()?,
        };
        let parser = self.factory.create_parser(grammar);
        let matcher = Matcher::new(parser);
        if let Some(err) = matcher.get_error() {
            return Err(CodecError::Grammar(err));
        }
        Ok(matcher)
    }

    pub fn create_lazy_controller(
        &self,
        config: LazyGrammarConfig,
    ) -> Result<LazyGrammarController, CodecError> {
        let matcher = self.create_matcher(&config.spec)?;
        Ok(LazyGrammarController::new(
            matcher,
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
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MaskAction {
    Unconstrained,
    Mask(SimpleVob),
    Stop,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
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
    dialect: ChatDialect,
    trigger_tags: Vec<String>,
    rearm_after_close: bool,
    pin_to_p_cores: bool,
    force_after_think: bool,
    p_cores: Vec<usize>,
    pinned: bool,
    active: bool,
    in_think: bool,
    tokens_in_region: usize,
    tail: String,
    max_tail_bytes: usize,
    stats: GrammarStats,
}

impl LazyGrammarController {
    fn new(matcher: Matcher, config: LazyGrammarConfig, p_cores: Vec<usize>) -> Self {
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
        Self {
            matcher,
            dialect: config.dialect,
            trigger_tags: config.trigger_tags,
            rearm_after_close: config.rearm_after_close,
            pin_to_p_cores: config.pin_to_p_cores,
            force_after_think: config.force_after_think,
            p_cores,
            pinned: false,
            active: immediate,
            in_think: false,
            tokens_in_region: 0,
            tail: String::new(),
            max_tail_bytes: max_tag.max(32),
            stats: GrammarStats {
                activations: u64::from(immediate),
                ..GrammarStats::default()
            },
        }
    }

    pub fn is_active(&self) -> bool {
        self.active
    }

    pub fn in_think(&self) -> bool {
        self.in_think
    }

    pub fn set_in_think(&mut self, in_think: bool) {
        self.in_think = in_think;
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

    pub fn compute_mask(&mut self) -> Result<MaskAction, CodecError> {
        if !self.active {
            self.stats.unconstrained_steps += 1;
            return Ok(MaskAction::Unconstrained);
        }

        if self.pin_to_p_cores && !self.pinned {
            let _ = pin_current_thread(&self.p_cores);
            self.pinned = true;
        }

        if self.matcher.is_stopped() {
            if self.rearm_after_close {
                self.deactivate_and_reset()?;
                self.stats.unconstrained_steps += 1;
                return Ok(MaskAction::Unconstrained);
            }
            return Ok(MaskAction::Stop);
        }

        let t0 = Instant::now();
        let mask = self
            .matcher
            .compute_mask()
            .map_err(|e| CodecError::Grammar(e.to_string()))?;
        let elapsed_ns = t0.elapsed().as_nanos() as u64;
        self.stats.constrained_steps += 1;
        self.stats.total_constrained_mask_ns += elapsed_ns;
        Ok(MaskAction::Mask(mask))
    }

    pub fn commit_token(&mut self, token_id: u32, token_text: &str) -> Result<bool, CodecError> {
        if self.active {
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
        self.update_think_state();

        if self.force_after_think && was_in_think && !self.in_think {
            self.active = true;
            self.force_after_think = false;
            self.tokens_in_region = 0;
            self.tail.clear();
            self.stats.activations += 1;
            if self.pin_to_p_cores && !self.pinned {
                let _ = pin_current_thread(&self.p_cores);
                self.pinned = true;
            }
            return Ok(true);
        }

        if !self.in_think
            && !self.trigger_tags.is_empty()
            && self.trigger_tags.iter().any(|tag| self.tail.ends_with(tag))
        {
            self.active = true;
            self.tokens_in_region = 0;
            self.tail.clear();
            self.stats.activations += 1;
            if self.pin_to_p_cores && !self.pinned {
                let _ = pin_current_thread(&self.p_cores);
                self.pinned = true;
            }
            if self.force_after_think {
                self.force_after_think = false;
                self.matcher
                    .consume_token(token_id)
                    .map_err(|e| CodecError::Grammar(e.to_string()))?;
                self.tokens_in_region = 1;
            }
            return Ok(true);
        }

        trim_tail(&mut self.tail, self.max_tail_bytes);
        Ok(false)
    }

    pub fn rollback(&mut self, num_tokens: usize) -> Result<(), CodecError> {
        if !self.active || num_tokens == 0 {
            return Ok(());
        }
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
        self.active = false;
        self.tokens_in_region = 0;
        self.tail.clear();
        self.matcher
            .reset()
            .map_err(|e| CodecError::Grammar(e.to_string()))
    }

    fn update_think_state(&mut self) {
        let tags = self.dialect.tags();
        let opens = [Some(tags.think_open), tags.alt_think_open];
        let closes = [Some(tags.think_close), tags.alt_think_close];

        let mut last_open = None;
        for open in opens.into_iter().flatten() {
            if let Some(pos) = self.tail.rfind(open) {
                last_open = Some(last_open.map_or(pos, |p: usize| p.max(pos)));
            }
        }
        let mut last_close = None;
        for close in closes.into_iter().flatten() {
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

pub fn apply_mask_to_logits(mask: &SimpleVob, logits: &mut [f32]) {
    let limit = logits.len();
    mask.iter_unset_entries(|idx| {
        if idx < limit {
            logits[idx] = f32::NEG_INFINITY;
        }
    });
}

fn trim_tail(buf: &mut String, max_bytes: usize) {
    if buf.len() <= max_bytes {
        return;
    }
    let mut cut = buf.len() - max_bytes;
    while !buf.is_char_boundary(cut) {
        cut += 1;
    }
    buf.drain(..cut);
}
