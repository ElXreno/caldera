use serde_json::Value;
use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("schema validation failed at {path}: {reason}")]
pub struct SchemaValidationError {
    pub path: String,
    pub reason: String,
}

impl SchemaValidationError {
    fn new(path: &str, reason: impl Into<String>) -> Self {
        Self {
            path: if path.is_empty() {
                "$".to_string()
            } else {
                path.to_string()
            },
            reason: reason.into(),
        }
    }
}

pub fn validate_json_schema(instance: &Value, schema: &Value) -> Result<(), SchemaValidationError> {
    validate_at(instance, schema, "$")
}

fn validate_at(instance: &Value, schema: &Value, path: &str) -> Result<(), SchemaValidationError> {
    match schema {
        Value::Bool(true) => return Ok(()),
        Value::Bool(false) => {
            return Err(SchemaValidationError::new(
                path,
                "schema rejects all values",
            ));
        }
        Value::Object(_) => {}
        _ => {
            return Err(SchemaValidationError::new(
                path,
                "schema must be an object or boolean",
            ));
        }
    }

    let obj = schema.as_object().unwrap();

    if let Some(const_val) = obj.get("const")
        && instance != const_val
    {
        return Err(SchemaValidationError::new(path, "const mismatch"));
    }

    if let Some(Value::Array(variants)) = obj.get("enum")
        && !variants.iter().any(|v| v == instance)
    {
        return Err(SchemaValidationError::new(path, "value not in enum"));
    }

    if let Some(type_val) = obj.get("type") {
        let matches = match type_val {
            Value::String(t) => matches_type(instance, t),
            Value::Array(ts) => ts
                .iter()
                .filter_map(Value::as_str)
                .any(|t| matches_type(instance, t)),
            _ => true,
        };
        if !matches {
            return Err(SchemaValidationError::new(path, "type mismatch"));
        }
    }

    if let Some(Value::Array(subs)) = obj.get("allOf") {
        for sub in subs {
            validate_at(instance, sub, path)?;
        }
    }

    if let Some(Value::Array(subs)) = obj.get("anyOf")
        && !subs
            .iter()
            .any(|sub| validate_at(instance, sub, path).is_ok())
    {
        return Err(SchemaValidationError::new(path, "no anyOf branch matched"));
    }

    if let Some(Value::Array(subs)) = obj.get("oneOf") {
        let ok_count = subs
            .iter()
            .filter(|sub| validate_at(instance, sub, path).is_ok())
            .count();
        if ok_count != 1 {
            return Err(SchemaValidationError::new(
                path,
                "oneOf requires exactly one matching branch",
            ));
        }
    }

    match instance {
        Value::String(s) => {
            let char_len = s.chars().count();
            if let Some(min_len) = obj.get("minLength").and_then(Value::as_u64)
                && (char_len as u64) < min_len
            {
                return Err(SchemaValidationError::new(
                    path,
                    "string shorter than minLength",
                ));
            }
            if let Some(max_len) = obj.get("maxLength").and_then(Value::as_u64)
                && (char_len as u64) > max_len
            {
                return Err(SchemaValidationError::new(
                    path,
                    "string longer than maxLength",
                ));
            }
        }
        Value::Number(num) => {
            if let Some(val) = num.as_f64() {
                if let Some(min) = obj.get("minimum").and_then(Value::as_f64)
                    && val < min
                {
                    return Err(SchemaValidationError::new(path, "number below minimum"));
                }
                if let Some(max) = obj.get("maximum").and_then(Value::as_f64)
                    && val > max
                {
                    return Err(SchemaValidationError::new(path, "number above maximum"));
                }
                if let Some(ex_min) = obj.get("exclusiveMinimum").and_then(Value::as_f64)
                    && val <= ex_min
                {
                    return Err(SchemaValidationError::new(
                        path,
                        "number not above exclusiveMinimum",
                    ));
                }
                if let Some(ex_max) = obj.get("exclusiveMaximum").and_then(Value::as_f64)
                    && val >= ex_max
                {
                    return Err(SchemaValidationError::new(
                        path,
                        "number not below exclusiveMaximum",
                    ));
                }
            }
        }
        Value::Array(items) => {
            if let Some(min_items) = obj.get("minItems").and_then(Value::as_u64)
                && (items.len() as u64) < min_items
            {
                return Err(SchemaValidationError::new(
                    path,
                    "array shorter than minItems",
                ));
            }
            if let Some(max_items) = obj.get("maxItems").and_then(Value::as_u64)
                && (items.len() as u64) > max_items
            {
                return Err(SchemaValidationError::new(
                    path,
                    "array longer than maxItems",
                ));
            }
            if let Some(item_schema) = obj.get("items") {
                for (i, item) in items.iter().enumerate() {
                    let child_path = format!("{path}[{i}]");
                    validate_at(item, item_schema, &child_path)?;
                }
            }
        }
        Value::Object(map) => {
            if let Some(Value::Array(req)) = obj.get("required") {
                for key_val in req {
                    if let Some(key) = key_val.as_str()
                        && !map.contains_key(key)
                    {
                        return Err(SchemaValidationError::new(
                            path,
                            format!("missing required property '{key}'"),
                        ));
                    }
                }
            }
            let props = obj.get("properties").and_then(Value::as_object);
            let addl = obj.get("additionalProperties");
            for (k, v) in map {
                let child_path = format!("{path}.{k}");
                if let Some(prop_schema) = props.and_then(|p| p.get(k)) {
                    validate_at(v, prop_schema, &child_path)?;
                } else if let Some(addl_schema) = addl {
                    match addl_schema {
                        Value::Bool(false) => {
                            return Err(SchemaValidationError::new(
                                &child_path,
                                "additional property disallowed",
                            ));
                        }
                        Value::Bool(true) => {}
                        other => validate_at(v, other, &child_path)?,
                    }
                }
            }
        }
        Value::Null | Value::Bool(_) => {}
    }

    Ok(())
}

fn matches_type(instance: &Value, expected: &str) -> bool {
    match expected {
        "null" => instance.is_null(),
        "boolean" => instance.is_boolean(),
        "string" => instance.is_string(),
        "array" => instance.is_array(),
        "object" => instance.is_object(),
        "number" => instance.is_number(),
        "integer" => match instance {
            Value::Number(n) => {
                if n.is_i64() || n.is_u64() {
                    true
                } else if let Some(f) = n.as_f64() {
                    f.is_finite() && f.fract() == 0.0
                } else {
                    false
                }
            }
            _ => false,
        },
        _ => true,
    }
}
