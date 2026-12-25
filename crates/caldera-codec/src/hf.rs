use crate::dialect::{ChatDialect, ChatRenderRequest};
use crate::template::{ChatTemplateRenderer, TokenizerConfig};
use crate::vision::{MistralVisionTokenSpec, stage_rendered_images};
use crate::{ChatCodec, CodecError, EncodedChat};
use llguidance::toktrie::{TokEnv, TokRxInfo, TokTrie, TokenId, TokenizerEnv};
use serde_json::Value;
use std::collections::HashSet;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use tokenizers::{DecodeOptions, DecodeStream, EncodeOptions, Tokenizer};

pub struct HfTokEnv {
    tokenizer: Tokenizer,
    tok_trie: TokTrie,
}

impl HfTokEnv {
    pub fn from_tokenizer_and_token_bytes(
        tokenizer: Tokenizer,
        mut token_bytes: Vec<Vec<u8>>,
        eos_token_ids: &[u32],
    ) -> Result<Self, CodecError> {
        let vocab_size = tokenizer.get_vocab_size(true).max(token_bytes.len());
        if token_bytes.len() < vocab_size {
            token_bytes.resize(vocab_size, Vec::new());
        }

        let primary_eos = eos_token_ids
            .first()
            .copied()
            .filter(|&id| (id as usize) < vocab_size)
            .unwrap_or(0);

        let info = TokRxInfo::new(vocab_size as u32, primary_eos);
        let mut tok_trie = TokTrie::from(&info, &token_bytes);
        let valid_eos: Vec<TokenId> = eos_token_ids
            .iter()
            .copied()
            .filter(|&id| (id as usize) < vocab_size)
            .collect();
        if valid_eos.len() > 1 {
            tok_trie = tok_trie.with_eos_tokens(&valid_eos);
        }

        Ok(Self {
            tokenizer,
            tok_trie,
        })
    }

    pub fn from_tokenizer_and_json(
        tokenizer: Tokenizer,
        tokenizer_json: &Value,
        eos_token_ids: &[u32],
    ) -> Result<Self, CodecError> {
        let token_bytes = match llguidance::token_bytes_from_tokenizer_json(tokenizer_json) {
            Ok(bytes) => bytes,
            Err(_) => fallback_token_bytes(&tokenizer, tokenizer_json),
        };
        Self::from_tokenizer_and_token_bytes(tokenizer, token_bytes, eos_token_ids)
    }
}

impl TokenizerEnv for HfTokEnv {
    fn tok_trie(&self) -> &TokTrie {
        &self.tok_trie
    }

    fn tokenize_bytes(&self, s: &[u8]) -> Vec<TokenId> {
        let opts = EncodeOptions::no_specials().with_encode_special_tokens(true);
        self.tok_trie.tokenize_with_greedy_fallback(s, |text| {
            self.tokenizer
                .encode(text, &opts)
                .wait()
                .map(|encs| encs[0].ids().to_vec())
                .unwrap_or_default()
        })
    }

    fn tokenize_bytes_special(&self, s: &[u8]) -> Vec<TokenId> {
        let opts = EncodeOptions::no_specials().with_encode_special_tokens(true);
        self.tok_trie.tokenize_with_greedy_fallback(s, |text| {
            self.tok_trie.tokenize_with_special(text, |plain| {
                self.tokenizer
                    .encode(plain, &opts)
                    .wait()
                    .map(|encs| encs[0].ids().to_vec())
                    .unwrap_or_default()
            })
        })
    }
}

pub struct HfChatCodec {
    tokenizer: Tokenizer,
    tokenizer_json: Value,
    template: ChatTemplateRenderer,
    dialect: ChatDialect,
    eos_token_ids: Vec<u32>,
    bos_token_id: Option<u32>,
    vocab_size: usize,
    vision_spec: MistralVisionTokenSpec,
}

impl HfChatCodec {
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self, CodecError> {
        Self::from_dir_with_dialect(dir, None)
    }

    pub fn from_dir_with_dialect(
        dir: impl AsRef<Path>,
        dialect_override: Option<ChatDialect>,
    ) -> Result<Self, CodecError> {
        let dir = dir.as_ref();
        let tokenizer_json_str = fs::read_to_string(dir.join("tokenizer.json"))?;
        let config_path = dir.join("tokenizer_config.json");
        let config_str = if config_path.exists() {
            Some(fs::read_to_string(config_path)?)
        } else {
            None
        };
        let jinja_path = dir.join("chat_template.jinja");
        let jinja_str = if jinja_path.exists() {
            Some(fs::read_to_string(jinja_path)?)
        } else {
            None
        };

        let mut codec = Self::from_json_str(
            &tokenizer_json_str,
            config_str.as_deref(),
            jinja_str.as_deref(),
            dialect_override,
        )?;
        if let Some(spec) = probe_dir_vision_spec(dir, codec.dialect, &codec.tokenizer) {
            codec.vision_spec = spec;
        }
        Ok(codec)
    }

    pub fn from_json_str(
        tokenizer_json_str: &str,
        tokenizer_config_json: Option<&str>,
        chat_template_override: Option<&str>,
        dialect_override: Option<ChatDialect>,
    ) -> Result<Self, CodecError> {
        let tokenizer = tokenizers::from_str(tokenizer_json_str)
            .map_err(|e| CodecError::Tokenizer(e.to_string()))?;
        let tokenizer_json: Value = serde_json::from_str(tokenizer_json_str)
            .map_err(|e| CodecError::Tokenizer(e.to_string()))?;

        let config = match tokenizer_config_json {
            Some(raw) => Some(
                serde_json::from_str::<TokenizerConfig>(raw)
                    .map_err(|e| CodecError::Template(e.to_string()))?,
            ),
            None => None,
        };

        let mut special_tokens = Vec::new();
        if let Some(added) = tokenizer_json.get("added_tokens").and_then(Value::as_array) {
            for item in added {
                if let Some(content) = item.get("content").and_then(Value::as_str) {
                    special_tokens.push(content.to_string());
                }
            }
        }

        let explicit_template = chat_template_override.map(ToOwned::to_owned).or_else(|| {
            config
                .as_ref()
                .and_then(|c| c.chat_template.default_template.clone())
        });

        let dialect = dialect_override
            .unwrap_or_else(|| ChatDialect::detect(explicit_template.as_deref(), &special_tokens));

        let template_source =
            explicit_template.unwrap_or_else(|| dialect.default_template().to_string());

        let bos_str = config
            .as_ref()
            .and_then(|c| c.bos_token.clone())
            .or_else(|| {
                tokenizer
                    .get_token_for_role("bos_token")
                    .map(ToOwned::to_owned)
            });
        let eos_str = config
            .as_ref()
            .and_then(|c| c.eos_token.clone())
            .or_else(|| {
                tokenizer
                    .get_token_for_role("eos_token")
                    .map(ToOwned::to_owned)
            });

        let template =
            ChatTemplateRenderer::new(template_source, dialect, bos_str.clone(), eos_str.clone())?;

        let mut eos_set = HashSet::new();
        let mut eos_token_ids = Vec::new();
        if let Some(ref eos) = eos_str
            && let Some(id) = tokenizer.token_to_id(eos)
            && eos_set.insert(id)
        {
            eos_token_ids.push(id);
        }
        for &candidate in dialect.tags().default_eos_tokens {
            if let Some(id) = tokenizer.token_to_id(candidate)
                && eos_set.insert(id)
            {
                eos_token_ids.push(id);
            }
        }
        if eos_token_ids.is_empty() {
            for candidate in [
                "</s>",
                "<|endoftext|>",
                "<|end_of_text|>",
                "<|im_end|>",
                "<|eot_id|>",
            ] {
                if let Some(id) = tokenizer.token_to_id(candidate)
                    && eos_set.insert(id)
                {
                    eos_token_ids.push(id);
                }
            }
        }

        let bos_token_id = bos_str.as_deref().and_then(|s| tokenizer.token_to_id(s));
        let vocab_size = tokenizer.get_vocab_size(true);
        let mut vision_spec = MistralVisionTokenSpec::default_for_dialect(dialect);
        if dialect == ChatDialect::Qwen {
            if let Some(id) = tokenizer.token_to_id("<|image_pad|>") {
                vision_spec.image_token_id = id;
            }
            if let Some(id) = tokenizer.token_to_id("<|vision_start|>") {
                vision_spec.image_break_token_id = id;
            }
            if let Some(id) = tokenizer.token_to_id("<|vision_end|>") {
                vision_spec.image_end_token_id = id;
            }
        }

        Ok(Self {
            tokenizer,
            tokenizer_json,
            template,
            dialect,
            eos_token_ids,
            bos_token_id,
            vocab_size,
            vision_spec,
        })
    }

    pub fn vision_spec(&self) -> MistralVisionTokenSpec {
        self.vision_spec
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    pub fn template(&self) -> &ChatTemplateRenderer {
        &self.template
    }

    pub fn bos_token_id(&self) -> Option<u32> {
        self.bos_token_id
    }

    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.tokenizer.token_to_id(token)
    }

    pub fn id_to_token(&self, id: u32) -> Option<String> {
        self.tokenizer.id_to_token(id)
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

    pub fn decode_stream(&self, prompt: Vec<u32>, skip_special_tokens: bool) -> DecodeStream {
        let opts = DecodeOptions::default().with_skip_special_tokens(skip_special_tokens);
        self.tokenizer.decode_stream(prompt, opts)
    }

    pub fn tok_env(&self) -> Result<TokEnv, CodecError> {
        let env = HfTokEnv::from_tokenizer_and_json(
            self.tokenizer.clone(),
            &self.tokenizer_json,
            &self.eos_token_ids,
        )?;
        Ok(Arc::new(env))
    }
}

fn probe_dir_vision_spec(
    dir: &Path,
    dialect: ChatDialect,
    tokenizer: &Tokenizer,
) -> Option<MistralVisionTokenSpec> {
    let cfg_path = dir.join("config.json");
    let raw = fs::read_to_string(cfg_path).ok()?;
    let val: Value = serde_json::from_str(&raw).ok()?;
    let vc = val.get("vision_config").and_then(Value::as_object)?;
    let mut spec = MistralVisionTokenSpec::default_for_dialect(dialect);
    if let Some(v) = vc.get("image_size").and_then(Value::as_u64) {
        spec.image_size = v as usize;
    }
    if let Some(v) = vc.get("patch_size").and_then(Value::as_u64) {
        spec.patch_size = v as usize;
    }
    if let Some(v) = vc
        .get("spatial_merge_size")
        .or_else(|| vc.get("merge_size"))
        .and_then(Value::as_u64)
    {
        spec.spatial_merge_size = v as usize;
    }
    if let Some(v) = val.get("image_token_id").and_then(Value::as_u64) {
        spec.image_token_id = v as u32;
    } else if dialect == ChatDialect::Qwen
        && let Some(id) = tokenizer.token_to_id("<|image_pad|>")
    {
        spec.image_token_id = id;
    }
    Some(spec)
}

impl ChatCodec for HfChatCodec {
    fn family(&self) -> &'static str {
        self.dialect.as_str()
    }

    fn dialect(&self) -> ChatDialect {
        self.dialect
    }

    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn eos_token_ids(&self) -> &[u32] {
        &self.eos_token_ids
    }

    fn encode(&self, text: &str) -> Result<Vec<u32>, CodecError> {
        let ids = self.encode_with_options(text, false, false)?;
        crate::vision::promote_staged_images_for_tokens(text, &ids);
        Ok(ids)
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
        let (rendered, entries) = self
            .template
            .render_with_vision_spec(request, Some(self.vision_spec))?;
        if !entries.is_empty() {
            stage_rendered_images(&rendered, entries);
        }
        Ok(rendered)
    }

    fn tok_env(&self) -> Result<TokEnv, CodecError> {
        self.tok_env()
    }

    fn encode_chat(&self, request: &ChatRenderRequest) -> Result<EncodedChat, CodecError> {
        let (rendered, images) = self
            .template
            .render_with_vision_spec(request, Some(self.vision_spec))?;
        let tokens = self.encode_with_options(&rendered, false, false)?;
        Ok(EncodedChat {
            rendered,
            tokens,
            images,
        })
    }
}

fn fallback_token_bytes(tokenizer: &Tokenizer, tokenizer_json: &Value) -> Vec<Vec<u8>> {
    let mut special_ids = HashSet::new();
    let mut max_id = tokenizer.get_vocab_size(true);
    let mut added_entries: Vec<(usize, String, bool)> = Vec::new();
    if let Some(added) = tokenizer_json.get("added_tokens").and_then(Value::as_array) {
        for item in added {
            if let (Some(id), Some(content)) = (
                item.get("id").and_then(Value::as_u64),
                item.get("content").and_then(Value::as_str),
            ) {
                let is_special = item
                    .get("special")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let idx = id as usize;
                max_id = max_id.max(idx + 1);
                if is_special {
                    special_ids.insert(idx);
                }
                added_entries.push((idx, content.to_string(), is_special));
            }
        }
    }

    let mut token_bytes = vec![Vec::new(); max_id];

    for (tok, id) in tokenizer.get_vocab(false) {
        let idx = id as usize;
        if idx >= token_bytes.len() {
            token_bytes.resize(idx + 1, Vec::new());
        }
        if !special_ids.contains(&idx) {
            token_bytes[idx] = tok.into_bytes();
        }
    }

    for (idx, content, is_special) in added_entries {
        if idx >= token_bytes.len() {
            token_bytes.resize(idx + 1, Vec::new());
        }
        let mut bytes = content.into_bytes();
        if is_special {
            bytes.insert(0, TokTrie::SPECIAL_TOKEN_MARKER);
        }
        token_bytes[idx] = bytes;
    }

    token_bytes
}
