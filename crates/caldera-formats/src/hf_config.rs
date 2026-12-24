use crate::FormatError;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HfModelFamily {
    Llama,
    Qwen2,
    Qwen3,
    Mistral,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HfModelConfig {
    pub model_family: HfModelFamily,
    pub model_type: String,
    pub architectures: Vec<String>,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub moe_intermediate_size: Option<usize>,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub tie_word_embeddings: bool,
    pub num_local_experts: usize,
    pub num_experts_per_tok: usize,
    pub sliding_window: Option<usize>,
    pub attention_bias: bool,
    pub qk_norm: bool,
}

fn classify_family(
    model_type: Option<&str>,
    architectures: &[String],
) -> Result<HfModelFamily, FormatError> {
    if let Some(mt) = model_type {
        match mt.to_ascii_lowercase().as_str() {
            "llama" => return Ok(HfModelFamily::Llama),
            "qwen2" | "qwen2_moe" | "qwen2_vl" | "qwen2_5_vl" => return Ok(HfModelFamily::Qwen2),
            "qwen3" | "qwen3_moe" | "qwen3_next" => return Ok(HfModelFamily::Qwen3),
            "mistral" | "mixtral" | "mistral3" | "ministral" | "mistral5" => {
                return Ok(HfModelFamily::Mistral);
            }
            _ => {}
        }
    }
    for arch in architectures {
        let lower = arch.to_ascii_lowercase();
        if lower.contains("llama") {
            return Ok(HfModelFamily::Llama);
        }
        if lower.contains("qwen3") {
            return Ok(HfModelFamily::Qwen3);
        }
        if lower.contains("qwen2") {
            return Ok(HfModelFamily::Qwen2);
        }
        if lower.contains("mistral") || lower.contains("mixtral") || lower.contains("ministral") {
            return Ok(HfModelFamily::Mistral);
        }
    }
    Err(FormatError::Invalid(format!(
        "unsupported HuggingFace model family (model_type={model_type:?}, architectures={architectures:?})"
    )))
}

fn get_usize(
    obj: &serde_json::Map<String, Value>,
    key: &str,
) -> Result<Option<usize>, FormatError> {
    let Some(val) = obj.get(key) else {
        return Ok(None);
    };
    if val.is_null() {
        return Ok(None);
    }
    let u = val.as_u64().ok_or_else(|| {
        FormatError::Invalid(format!("field {key} must be a non-negative integer"))
    })?;
    usize::try_from(u)
        .map(Some)
        .map_err(|_| FormatError::Invalid(format!("field {key} exceeds usize")))
}

fn require_usize(obj: &serde_json::Map<String, Value>, key: &str) -> Result<usize, FormatError> {
    get_usize(obj, key)?
        .ok_or_else(|| FormatError::Invalid(format!("missing required config field: {key}")))
}

fn get_f64(obj: &serde_json::Map<String, Value>, key: &str) -> Result<Option<f64>, FormatError> {
    let Some(val) = obj.get(key) else {
        return Ok(None);
    };
    if val.is_null() {
        return Ok(None);
    }
    let f = val
        .as_f64()
        .ok_or_else(|| FormatError::Invalid(format!("field {key} must be a number")))?;
    if !f.is_finite() {
        return Err(FormatError::Invalid(format!("field {key} must be finite")));
    }
    Ok(Some(f))
}

fn get_bool(obj: &serde_json::Map<String, Value>, key: &str) -> Result<Option<bool>, FormatError> {
    let Some(val) = obj.get(key) else {
        return Ok(None);
    };
    if val.is_null() {
        return Ok(None);
    }
    val.as_bool()
        .map(Some)
        .ok_or_else(|| FormatError::Invalid(format!("field {key} must be a boolean")))
}

fn extract_rope_theta(
    obj: &serde_json::Map<String, Value>,
    family: HfModelFamily,
) -> Result<f64, FormatError> {
    if let Some(theta) = get_f64(obj, "rope_theta")? {
        return Ok(theta);
    }
    if let Some(rp) = obj.get("rope_parameters").and_then(Value::as_object)
        && let Some(theta) = get_f64(rp, "rope_theta")?
    {
        return Ok(theta);
    }
    if let Some(rs) = obj.get("rope_scaling").and_then(Value::as_object)
        && let Some(theta) = get_f64(rs, "rope_theta")?
    {
        return Ok(theta);
    }
    Ok(match family {
        HfModelFamily::Llama | HfModelFamily::Mistral => 10_000.0,
        HfModelFamily::Qwen2 | HfModelFamily::Qwen3 => 1_000_000.0,
    })
}

impl HfModelConfig {
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self, FormatError> {
        Self::from_file(dir.as_ref().join("config.json"))
    }

    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, FormatError> {
        let raw = fs::read_to_string(path)?;
        Self::from_json_str(&raw)
    }

    pub fn from_json_str(raw: &str) -> Result<Self, FormatError> {
        let value: Value = serde_json::from_str(raw)?;
        Self::from_value(&value)
    }

    pub fn from_value(root: &Value) -> Result<Self, FormatError> {
        let root_obj = root
            .as_object()
            .ok_or_else(|| FormatError::Invalid("config.json root must be a JSON object".into()))?;

        let cfg_obj = if root_obj.contains_key("hidden_size") {
            root_obj
        } else if let Some(tc) = root_obj.get("text_config").and_then(Value::as_object) {
            tc
        } else {
            root_obj
        };

        let architectures: Vec<String> = root_obj
            .get("architectures")
            .or_else(|| cfg_obj.get("architectures"))
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(ToOwned::to_owned)
                    .collect()
            })
            .unwrap_or_default();

        let raw_model_type = cfg_obj
            .get("model_type")
            .and_then(Value::as_str)
            .or_else(|| root_obj.get("model_type").and_then(Value::as_str));

        let model_family = classify_family(raw_model_type, &architectures)?;
        let model_type =
            raw_model_type
                .map(ToOwned::to_owned)
                .unwrap_or_else(|| match model_family {
                    HfModelFamily::Llama => "llama".into(),
                    HfModelFamily::Qwen2 => "qwen2".into(),
                    HfModelFamily::Qwen3 => "qwen3".into(),
                    HfModelFamily::Mistral => "mistral".into(),
                });

        let hidden_size = require_usize(cfg_obj, "hidden_size")?;
        let num_hidden_layers = require_usize(cfg_obj, "num_hidden_layers")?;
        let num_attention_heads = require_usize(cfg_obj, "num_attention_heads")?;
        let num_key_value_heads =
            get_usize(cfg_obj, "num_key_value_heads")?.unwrap_or(num_attention_heads);

        if hidden_size == 0 || num_hidden_layers == 0 || num_attention_heads == 0 {
            return Err(FormatError::Invalid(
                "hidden_size, num_hidden_layers, and num_attention_heads must be > 0".into(),
            ));
        }
        if num_key_value_heads == 0 || !num_attention_heads.is_multiple_of(num_key_value_heads) {
            return Err(FormatError::Invalid(format!(
                "invalid GQA head counts: q={num_attention_heads}, kv={num_key_value_heads}"
            )));
        }

        let head_dim = match get_usize(cfg_obj, "head_dim")? {
            Some(hd) if hd > 0 => hd,
            Some(_) => return Err(FormatError::Invalid("head_dim must be > 0".into())),
            None => {
                if !hidden_size.is_multiple_of(num_attention_heads) {
                    return Err(FormatError::Invalid(format!(
                        "hidden_size {hidden_size} not divisible by num_attention_heads {num_attention_heads}"
                    )));
                }
                hidden_size / num_attention_heads
            }
        };

        let moe_intermediate_size = get_usize(cfg_obj, "moe_intermediate_size")?;
        let intermediate_size = match get_usize(cfg_obj, "intermediate_size")? {
            Some(sz) => sz,
            None => moe_intermediate_size.ok_or_else(|| {
                FormatError::Invalid("missing required config field: intermediate_size".into())
            })?,
        };
        if intermediate_size == 0 {
            return Err(FormatError::Invalid("intermediate_size must be > 0".into()));
        }

        let vocab_size = require_usize(cfg_obj, "vocab_size")?;
        if vocab_size == 0 {
            return Err(FormatError::Invalid("vocab_size must be > 0".into()));
        }

        let max_position_embeddings =
            get_usize(cfg_obj, "max_position_embeddings")?.unwrap_or(4096);
        let default_eps = match model_family {
            HfModelFamily::Llama | HfModelFamily::Mistral => 1e-5,
            HfModelFamily::Qwen2 | HfModelFamily::Qwen3 => 1e-6,
        };
        let rms_norm_eps = get_f64(cfg_obj, "rms_norm_eps")?.unwrap_or(default_eps);
        if rms_norm_eps <= 0.0 {
            return Err(FormatError::Invalid("rms_norm_eps must be > 0".into()));
        }

        let rope_theta = extract_rope_theta(cfg_obj, model_family)?;
        if rope_theta <= 0.0 {
            return Err(FormatError::Invalid("rope_theta must be > 0".into()));
        }

        let tie_word_embeddings = get_bool(cfg_obj, "tie_word_embeddings")?
            .or(get_bool(root_obj, "tie_word_embeddings")?)
            .unwrap_or(false);

        let num_local_experts = get_usize(cfg_obj, "num_local_experts")?
            .or(get_usize(cfg_obj, "num_experts")?)
            .unwrap_or(0);
        let num_experts_per_tok = if num_local_experts == 0 {
            get_usize(cfg_obj, "num_experts_per_tok")?.unwrap_or(0)
        } else {
            get_usize(cfg_obj, "num_experts_per_tok")?.unwrap_or(2)
        };
        if num_local_experts > 0
            && (num_experts_per_tok == 0 || num_experts_per_tok > num_local_experts)
        {
            return Err(FormatError::Invalid(format!(
                "invalid MoE expert routing: num_local_experts={num_local_experts}, num_experts_per_tok={num_experts_per_tok}"
            )));
        }
        if num_local_experts == 0 && num_experts_per_tok > 0 {
            return Err(FormatError::Invalid(
                "num_experts_per_tok > 0 without num_local_experts".into(),
            ));
        }

        let sliding_window = get_usize(cfg_obj, "sliding_window")?;
        let attention_bias = get_bool(cfg_obj, "attention_bias")?
            .unwrap_or(matches!(model_family, HfModelFamily::Qwen2));
        let qk_norm =
            get_bool(cfg_obj, "qk_norm")?.unwrap_or(matches!(model_family, HfModelFamily::Qwen3));

        Ok(Self {
            model_family,
            model_type,
            architectures,
            hidden_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            intermediate_size,
            moe_intermediate_size,
            vocab_size,
            max_position_embeddings,
            rms_norm_eps,
            rope_theta,
            tie_word_embeddings,
            num_local_experts,
            num_experts_per_tok,
            sliding_window,
            attention_bias,
            qk_norm,
        })
    }

    pub fn is_moe(&self) -> bool {
        self.num_local_experts > 0
    }

    pub fn gqa_group_size(&self) -> usize {
        self.num_attention_heads / self.num_key_value_heads
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_llama3_config() {
        let json = r#"{
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "hidden_size": 4096,
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "intermediate_size": 14336,
            "vocab_size": 128256,
            "rms_norm_eps": 1e-5,
            "rope_theta": 500000.0,
            "tie_word_embeddings": false,
            "max_position_embeddings": 131072
        }"#;
        let cfg = HfModelConfig::from_json_str(json).unwrap();
        assert_eq!(cfg.model_family, HfModelFamily::Llama);
        assert_eq!(cfg.hidden_size, 4096);
        assert_eq!(cfg.num_hidden_layers, 32);
        assert_eq!(cfg.num_attention_heads, 32);
        assert_eq!(cfg.num_key_value_heads, 8);
        assert_eq!(cfg.head_dim, 128);
        assert_eq!(cfg.intermediate_size, 14336);
        assert_eq!(cfg.vocab_size, 128256);
        assert!((cfg.rms_norm_eps - 1e-5).abs() < 1e-12);
        assert!((cfg.rope_theta - 500_000.0).abs() < 1e-6);
        assert!(!cfg.tie_word_embeddings);
        assert_eq!(cfg.num_local_experts, 0);
        assert_eq!(cfg.num_experts_per_tok, 0);
        assert!(!cfg.is_moe());
        assert_eq!(cfg.gqa_group_size(), 4);
    }

    #[test]
    fn parse_qwen2_and_qwen3_moe_configs() {
        let qwen2 = r#"{
            "architectures": ["Qwen2ForCausalLM"],
            "model_type": "qwen2",
            "hidden_size": 3584,
            "num_hidden_layers": 28,
            "num_attention_heads": 28,
            "num_key_value_heads": 4,
            "intermediate_size": 18944,
            "vocab_size": 152064,
            "tie_word_embeddings": true
        }"#;
        let c2 = HfModelConfig::from_json_str(qwen2).unwrap();
        assert_eq!(c2.model_family, HfModelFamily::Qwen2);
        assert!(c2.tie_word_embeddings);
        assert!(c2.attention_bias);
        assert!(!c2.qk_norm);
        assert!((c2.rms_norm_eps - 1e-6).abs() < 1e-12);
        assert!((c2.rope_theta - 1_000_000.0).abs() < 1e-6);

        let qwen3_moe = r#"{
            "architectures": ["Qwen3MoeForCausalLM"],
            "model_type": "qwen3_moe",
            "hidden_size": 2048,
            "num_hidden_layers": 48,
            "num_attention_heads": 32,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "moe_intermediate_size": 768,
            "vocab_size": 151936,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "num_experts": 128,
            "num_experts_per_tok": 8
        }"#;
        let c3 = HfModelConfig::from_json_str(qwen3_moe).unwrap();
        assert_eq!(c3.model_family, HfModelFamily::Qwen3);
        assert_eq!(c3.head_dim, 128);
        assert_eq!(c3.intermediate_size, 768);
        assert_eq!(c3.num_local_experts, 128);
        assert_eq!(c3.num_experts_per_tok, 8);
        assert!(c3.is_moe());
        assert!(c3.qk_norm);
    }

    #[test]
    fn parse_mistral_nested_text_config_and_mixtral() {
        let mixtral = r#"{
            "architectures": ["MixtralForCausalLM"],
            "model_type": "mixtral",
            "hidden_size": 4096,
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "intermediate_size": 14336,
            "vocab_size": 32000,
            "rms_norm_eps": 1e-5,
            "rope_theta": 1000000.0,
            "num_local_experts": 8,
            "num_experts_per_tok": 2
        }"#;
        let mx = HfModelConfig::from_json_str(mixtral).unwrap();
        assert_eq!(mx.model_family, HfModelFamily::Mistral);
        assert_eq!(mx.num_local_experts, 8);
        assert_eq!(mx.num_experts_per_tok, 2);

        let mistral3 = r#"{
            "architectures": ["Mistral3ForConditionalGeneration"],
            "model_type": "mistral3",
            "text_config": {
                "model_type": "mistral",
                "hidden_size": 5120,
                "num_hidden_layers": 40,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "intermediate_size": 32768,
                "vocab_size": 131072,
                "rms_norm_eps": 1e-5,
                "rope_parameters": { "rope_theta": 1000000000.0 }
            }
        }"#;
        let m3 = HfModelConfig::from_json_str(mistral3).unwrap();
        assert_eq!(m3.model_family, HfModelFamily::Mistral);
        assert_eq!(m3.hidden_size, 5120);
        assert_eq!(m3.head_dim, 128);
        assert!((m3.rope_theta - 1_000_000_000.0).abs() < 1.0);
    }

    #[test]
    fn rejects_invalid_hf_configs() {
        let unknown = r#"{"model_type": "gpt2", "hidden_size": 768, "num_hidden_layers": 12, "num_attention_heads": 12, "intermediate_size": 3072, "vocab_size": 50257}"#;
        assert!(HfModelConfig::from_json_str(unknown).is_err());

        let bad_gqa = r#"{"model_type": "llama", "hidden_size": 1024, "num_hidden_layers": 4, "num_attention_heads": 8, "num_key_value_heads": 3, "intermediate_size": 2048, "vocab_size": 32000}"#;
        assert!(HfModelConfig::from_json_str(bad_gqa).is_err());
    }

    #[test]
    fn parse_dense_qwen3_and_mistral_from_dir() {
        let dir = std::env::temp_dir().join("caldera_hf_config_dir_test");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let mistral = r#"{
            "architectures": ["MistralForCausalLM"],
            "model_type": "mistral",
            "hidden_size": 4096,
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "intermediate_size": 14336,
            "vocab_size": 32768,
            "rms_norm_eps": 1e-5,
            "rope_theta": 1000000,
            "sliding_window": 4096,
            "num_local_experts": null
        }"#;
        fs::write(dir.join("config.json"), mistral).unwrap();
        let cfg = HfModelConfig::from_dir(&dir).unwrap();
        let _ = fs::remove_dir_all(&dir);
        assert_eq!(cfg.model_family, HfModelFamily::Mistral);
        assert_eq!(cfg.sliding_window, Some(4096));
        assert_eq!(cfg.num_local_experts, 0);
        assert!(!cfg.is_moe());

        let qwen3_dense = r#"{
            "architectures": ["Qwen3ForCausalLM"],
            "model_type": "qwen3",
            "hidden_size": 4096,
            "num_hidden_layers": 36,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "intermediate_size": 12288,
            "vocab_size": 151936,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "tie_word_embeddings": false
        }"#;
        let q3 = HfModelConfig::from_json_str(qwen3_dense).unwrap();
        assert_eq!(q3.model_family, HfModelFamily::Qwen3);
        assert!(q3.qk_norm);
        assert!(!q3.attention_bias);
        assert_eq!(q3.num_local_experts, 0);
    }
}
