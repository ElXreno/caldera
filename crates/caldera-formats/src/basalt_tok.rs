use crate::{BasaltFile, FormatError};
use serde_json::{Map, Value};
use std::path::Path;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BasaltTokenizerBundle {
    pub meta: Option<Vec<u8>>,
    pub vocab_json: Option<Vec<u8>>,
    pub merges_txt: Option<Vec<u8>>,
    pub token_type_json: Option<Vec<u8>>,
    pub tokenizer_json: Option<Vec<u8>>,
    pub tekken_json: Option<Vec<u8>>,
    pub tokenizer_config_json: Option<Vec<u8>>,
    pub chat_template: Option<String>,
    pub params_json: Option<Vec<u8>>,
    pub config_json: Option<Vec<u8>>,
}

fn read_first_present(
    bf: &BasaltFile,
    candidates: &[&str],
) -> Result<Option<Vec<u8>>, FormatError> {
    for &name in candidates {
        if bf.section(name).is_some() {
            return Ok(Some(bf.read_section_bytes(name)?));
        }
    }
    Ok(None)
}

impl BasaltTokenizerBundle {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, FormatError> {
        let bf = BasaltFile::open_headers_only(path)?;
        Self::from_basalt_file(&bf)
    }

    pub fn from_basalt_file(bf: &BasaltFile) -> Result<Self, FormatError> {
        let meta = read_first_present(bf, &["meta"])?;
        let vocab_json = read_first_present(bf, &["tokenizer/vocab.json", "vocab.json"])?;
        let merges_txt = read_first_present(bf, &["tokenizer/merges.txt", "merges.txt"])?;
        let token_type_json =
            read_first_present(bf, &["tokenizer/token_type.json", "token_type.json"])?;
        let tokenizer_json =
            read_first_present(bf, &["tokenizer/tokenizer.json", "tokenizer.json"])?;
        let tekken_json = read_first_present(bf, &["tokenizer/tekken.json", "tekken.json"])?;
        let tokenizer_config_json = read_first_present(
            bf,
            &["tokenizer/tokenizer_config.json", "tokenizer_config.json"],
        )?;
        let chat_template_raw = read_first_present(
            bf,
            &[
                "tokenizer/chat_template.jinja",
                "tokenizer/chat_template",
                "chat_template.jinja",
                "chat_template",
            ],
        )?;
        let chat_template = match chat_template_raw {
            Some(bytes) => Some(String::from_utf8(bytes).map_err(|e| {
                FormatError::Invalid(format!("basalt chat_template is not valid UTF-8: {e}"))
            })?),
            None => None,
        };
        let params_json = read_first_present(bf, &["tokenizer/params.json", "params.json"])?;
        let config_json = read_first_present(bf, &["tokenizer/config.json", "config.json"])?;

        Ok(Self {
            meta,
            vocab_json,
            merges_txt,
            token_type_json,
            tokenizer_json,
            tekken_json,
            tokenizer_config_json,
            chat_template,
            params_json,
            config_json,
        })
    }

    pub fn meta_json(&self) -> Result<Option<Value>, FormatError> {
        match self.meta.as_deref() {
            Some(raw) => Ok(Some(serde_json::from_slice(raw)?)),
            None => Ok(None),
        }
    }

    pub fn gguf_kv(&self) -> Result<Option<Map<String, Value>>, FormatError> {
        let Some(meta) = self.meta_json()? else {
            return Ok(None);
        };
        Ok(meta.get("gguf_kv").and_then(Value::as_object).cloned())
    }

    pub fn tokenizer_json_value(&self) -> Result<Option<Value>, FormatError> {
        match self.tokenizer_json.as_deref() {
            Some(raw) => Ok(Some(serde_json::from_slice(raw)?)),
            None => Ok(None),
        }
    }

    pub fn tekken_json_value(&self) -> Result<Option<Value>, FormatError> {
        match self.tekken_json.as_deref() {
            Some(raw) => Ok(Some(serde_json::from_slice(raw)?)),
            None => Ok(None),
        }
    }

    pub fn tokenizer_config_value(&self) -> Result<Option<Value>, FormatError> {
        match self.tokenizer_config_json.as_deref() {
            Some(raw) => Ok(Some(serde_json::from_slice(raw)?)),
            None => Ok(None),
        }
    }

    pub fn params_json_value(&self) -> Result<Option<Value>, FormatError> {
        match self.params_json.as_deref() {
            Some(raw) => Ok(Some(serde_json::from_slice(raw)?)),
            None => Ok(None),
        }
    }

    pub fn config_json_value(&self) -> Result<Option<Value>, FormatError> {
        match self.config_json.as_deref() {
            Some(raw) => Ok(Some(serde_json::from_slice(raw)?)),
            None => Ok(None),
        }
    }

    pub fn has_bpe_parts(&self) -> bool {
        self.vocab_json.is_some() && self.merges_txt.is_some() && self.token_type_json.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        BASALT_FILE_HEADER_BYTES, BASALT_HEADER_BYTES, BASALT_MAGIC, BASALT_SECTION_ENTRY_BYTES,
        sha256,
    };
    use std::fs;

    fn build_single_part_basalt(sections: &[(&str, &[u8])]) -> Vec<u8> {
        let mut cursor = BASALT_HEADER_BYTES as u64;
        let mut placed: Vec<(&str, u64, &[u8])> = Vec::with_capacity(sections.len());
        for &(name, data) in sections {
            placed.push((name, cursor, data));
            cursor += (data.len() as u64).div_ceil(4096) * 4096;
        }
        let total = cursor;
        let mut buf = vec![0u8; total as usize];
        buf[0..8].copy_from_slice(&BASALT_MAGIC);
        buf[8..12].copy_from_slice(&2u32.to_le_bytes());
        buf[12..16].copy_from_slice(&(placed.len() as u32).to_le_bytes());
        buf[16..24].copy_from_slice(&total.to_le_bytes());
        buf[24] = 0;
        buf[25] = 0;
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
    }

    #[test]
    fn reads_all_tokenizer_bundle_sections_from_basalt() {
        let dir = std::env::temp_dir().join(format!("caldera_basalt_tok_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("model.basalt");

        let meta = br#"{"format":"basalt","version":2,"arch":"mistral5","gguf_kv":{"general.architecture":"mistral5"},"tensors":{}}"#;
        let vocab = br#"{"a":0,"b":1}"#;
        let merges = b"a b\n";
        let ttype = br#"[1,1]"#;
        let tok_json = br#"{"version":"1.0"}"#;
        let tekken = br#"{"config":{"vocab_size":2}}"#;
        let tok_cfg = br#"{"bos_token":"<s>"}"#;
        let tpl = b"{{ messages[0].content }}";
        let params = br#"{"dim":4096}"#;
        let cfg = br#"{"model_type":"mistral5"}"#;

        let raw = build_single_part_basalt(&[
            ("meta", meta),
            ("tokenizer/vocab.json", vocab),
            ("tokenizer/merges.txt", merges),
            ("tokenizer/token_type.json", ttype),
            ("tokenizer/tokenizer.json", tok_json),
            ("tokenizer/tekken.json", tekken),
            ("tokenizer/tokenizer_config.json", tok_cfg),
            ("tokenizer/chat_template.jinja", tpl),
            ("params.json", params),
            ("config.json", cfg),
        ]);
        fs::write(&path, &raw).unwrap();

        let bundle = BasaltTokenizerBundle::open(&path).unwrap();
        assert!(bundle.has_bpe_parts());
        assert_eq!(bundle.vocab_json.as_deref(), Some(&vocab[..]));
        assert_eq!(bundle.merges_txt.as_deref(), Some(&merges[..]));
        assert_eq!(bundle.token_type_json.as_deref(), Some(&ttype[..]));
        assert_eq!(
            bundle.chat_template.as_deref(),
            Some("{{ messages[0].content }}")
        );
        assert_eq!(
            bundle
                .gguf_kv()
                .unwrap()
                .unwrap()
                .get("general.architecture")
                .and_then(Value::as_str),
            Some("mistral5")
        );
        assert_eq!(
            bundle.tekken_json_value().unwrap().unwrap()["config"]["vocab_size"],
            2
        );
        assert_eq!(
            bundle.tokenizer_config_value().unwrap().unwrap()["bos_token"],
            "<s>"
        );
        assert_eq!(bundle.params_json_value().unwrap().unwrap()["dim"], 4096);
        assert_eq!(
            bundle.config_json_value().unwrap().unwrap()["model_type"],
            "mistral5"
        );

        let bf = BasaltFile::open(&path).unwrap();
        let via_bf = bf.read_tokenizer_bundle().unwrap();
        assert_eq!(via_bf, bundle);

        let _ = fs::remove_dir_all(&dir);
    }
}
