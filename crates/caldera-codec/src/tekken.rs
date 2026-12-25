use crate::dialect::{ChatDialect, ChatRenderRequest};
use crate::hf::HfTokEnv;
use crate::template::ChatTemplateRenderer;
use crate::vision::{
    MistralVisionTokenSpec, PendingImageEntry, promote_staged_images_for_tokens,
    stage_rendered_images,
};
use crate::{ChatCodec, CodecError, EncodedChat};
use llguidance::toktrie::{TokEnv, TokTrie};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokenizers::decoders::{ByteLevelDecoder, Decoder};
use tokenizers::models::bpe::{BPE, BpeConfig};
use tokenizers::pipeline::{Model, Normalizer, PostProcessor, PreTokenizer};
use tokenizers::pre_tokenizers::{Split, SplitPattern};
use tokenizers::vocab::{AddedToken, AddedVocabulary};
use tokenizers::{
    DecodeOptions, DecodeStream, EncodeOptions, RegexPattern, RegexSyntax, SplitDelimiterBehavior,
    Tokenizer,
};

pub const MISTRAL5_TEKKEN_PATTERN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
pub const QWEN4_BPE_PATTERN: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

pub struct MistralTekkenCodec {
    tokenizer: Tokenizer,
    token_bytes: Vec<Vec<u8>>,
    template: ChatTemplateRenderer,
    dialect: ChatDialect,
    eos_token_ids: Vec<u32>,
    bos_token_id: Option<u32>,
    vocab_size: usize,
    vision_spec: MistralVisionTokenSpec,
}

impl MistralTekkenCodec {
    pub fn from_basalt_file(path: impl AsRef<Path>) -> Result<Self, CodecError> {
        Self::from_basalt_file_with_template(path, None)
    }

    pub fn from_basalt_file_with_template(
        path: impl AsRef<Path>,
        chat_template_override: Option<&str>,
    ) -> Result<Self, CodecError> {
        let path = path.as_ref();
        let sections = read_basalt_tokenizer_sections(path)?;
        let meta: Value = serde_json::from_slice(&sections.meta)
            .map_err(|e| CodecError::Tokenizer(format!("invalid basalt meta json: {e}")))?;
        let kv = meta
            .get("gguf_kv")
            .and_then(Value::as_object)
            .ok_or_else(|| CodecError::Tokenizer("basalt meta missing gguf_kv".to_string()))?;

        let arch = kv
            .get("general.architecture")
            .and_then(Value::as_str)
            .or_else(|| meta.get("arch").and_then(Value::as_str))
            .unwrap_or("");
        let chat_protocol = kv
            .get("tokenizer.chat_protocol")
            .and_then(Value::as_str)
            .unwrap_or("");
        let is_qwen = arch == "qwen4exp" || chat_protocol == "qwen4";
        let dialect = if is_qwen {
            ChatDialect::Qwen
        } else {
            ChatDialect::MistralTekken
        };
        let tok_json_val: Option<Value> = sections
            .tokenizer_json
            .as_deref()
            .and_then(|raw| serde_json::from_slice(raw).ok());
        let tok_json_pattern = tok_json_val
            .as_ref()
            .and_then(|v| v.get("pre_pattern"))
            .and_then(Value::as_str);
        let pattern = kv
            .get("mistral5.tokenizer.pattern")
            .and_then(Value::as_str)
            .or(tok_json_pattern)
            .or(if is_qwen {
                Some(QWEN4_BPE_PATTERN)
            } else {
                None
            });
        let add_bos = kv
            .get("tokenizer.ggml.add_bos_token")
            .and_then(Value::as_bool)
            .unwrap_or(!is_qwen);
        let bos_token_id = if add_bos {
            kv.get("tokenizer.ggml.bos_token_id")
                .and_then(Value::as_u64)
                .map(|id| id as u32)
        } else {
            None
        };
        let mut eos_token_ids = Vec::new();
        if let Some(eos_id) = kv
            .get("tokenizer.ggml.eos_token_id")
            .and_then(Value::as_u64)
        {
            eos_token_ids.push(eos_id as u32);
        }
        if is_qwen
            && let Some(pad_id) = kv
                .get("tokenizer.ggml.padding_token_id")
                .and_then(Value::as_u64)
            && !eos_token_ids.contains(&(pad_id as u32))
        {
            eos_token_ids.push(pad_id as u32);
        }
        let template_override = chat_template_override.map(ToOwned::to_owned).or_else(|| {
            kv.get("tokenizer.chat_template")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned)
                .or_else(|| {
                    (chat_protocol == "qwen4" || arch == "qwen4exp")
                        .then(|| crate::template::QWEN4_CHAT_PROTOCOL_SENTINEL.to_string())
                })
        });

        let mut vision_spec = MistralVisionTokenSpec::mistral5_default();
        if is_qwen {
            vision_spec.image_size = 768;
            vision_spec.patch_size = 16;
            vision_spec.spatial_merge_size = 2;
            vision_spec.image_token_id = kv
                .get("qwen4exp.ple.image_token_id")
                .and_then(Value::as_u64)
                .map(|v| v as u32)
                .unwrap_or(248056);
            vision_spec.image_break_token_id = 248053;
            vision_spec.image_end_token_id = 248054;
        }
        if let Some(v) = kv.get("mistral5.vision.image_size").and_then(Value::as_u64) {
            vision_spec.image_size = v as usize;
        }
        if let Some(v) = kv.get("mistral5.vision.patch_size").and_then(Value::as_u64) {
            vision_spec.patch_size = v as usize;
        }
        if let Some(v) = kv
            .get("mistral5.vision.spatial_merge_size")
            .and_then(Value::as_u64)
        {
            vision_spec.spatial_merge_size = v as usize;
        }
        if let Some(v) = kv
            .get("mistral5.vision.image_token_id")
            .and_then(Value::as_u64)
        {
            vision_spec.image_token_id = v as u32;
        }
        if let Some(v) = kv
            .get("mistral5.vision.image_break_token_id")
            .and_then(Value::as_u64)
        {
            vision_spec.image_break_token_id = v as u32;
        }
        if let Some(v) = kv
            .get("mistral5.vision.image_end_token_id")
            .and_then(Value::as_u64)
        {
            vision_spec.image_end_token_id = v as u32;
        }

        let mut codec = Self::from_basalt_parts_with_dialect(
            &sections.vocab_json,
            &sections.merges_txt,
            &sections.token_type_json,
            pattern,
            &eos_token_ids,
            bos_token_id,
            template_override.as_deref(),
            dialect,
        )?;
        codec.vision_spec = vision_spec;
        Ok(codec)
    }

    pub fn from_basalt_parts(
        vocab_json: &[u8],
        merges_txt: &[u8],
        token_type_json: &[u8],
        pattern: Option<&str>,
        eos_token_ids: &[u32],
        bos_token_id: Option<u32>,
        chat_template_override: Option<&str>,
    ) -> Result<Self, CodecError> {
        Self::from_basalt_parts_with_dialect(
            vocab_json,
            merges_txt,
            token_type_json,
            pattern,
            eos_token_ids,
            bos_token_id,
            chat_template_override,
            ChatDialect::MistralTekken,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_basalt_parts_with_dialect(
        vocab_json: &[u8],
        merges_txt: &[u8],
        token_type_json: &[u8],
        pattern: Option<&str>,
        eos_token_ids: &[u32],
        bos_token_id: Option<u32>,
        chat_template_override: Option<&str>,
        dialect: ChatDialect,
    ) -> Result<Self, CodecError> {
        let vocab: HashMap<String, u32> = serde_json::from_slice(vocab_json)
            .map_err(|e| CodecError::Tokenizer(format!("invalid vocab.json: {e}")))?;
        let token_types: Vec<u32> = serde_json::from_slice(token_type_json)
            .map_err(|e| CodecError::Tokenizer(format!("invalid token_type.json: {e}")))?;
        let merges_str = std::str::from_utf8(merges_txt)
            .map_err(|e| CodecError::Tokenizer(format!("invalid merges.txt utf8: {e}")))?;

        let mut merges = Vec::with_capacity(merges_txt.len() / 12);
        for line in merges_str.lines() {
            let trimmed = line.trim_end_matches('\r');
            if trimmed.is_empty() || trimmed.starts_with("#version:") {
                continue;
            }
            let (left, right) = trimmed.split_once(' ').ok_or_else(|| {
                CodecError::Tokenizer(format!("invalid merge line in merges.txt: {trimmed}"))
            })?;
            merges.push((left.to_string(), right.to_string()));
        }

        let mut max_id = vocab.values().copied().max().map_or(0, |m| m as usize + 1);
        max_id = max_id.max(token_types.len());

        let (added_vocab, unk_token, bos_str, eos_str, primary_eos_id, role_to_token, token_bytes) = {
            let mut id_to_token_str = vec![None::<&str>; max_id];
            for (tok, &id) in &vocab {
                let idx = id as usize;
                if idx < id_to_token_str.len() {
                    id_to_token_str[idx] = Some(tok.as_str());
                }
            }

            let mut control_entries: Vec<(u32, &str)> = Vec::new();
            let mut is_special = vec![false; max_id];
            for (idx, &tt) in token_types.iter().enumerate() {
                if (tt == 3 || tt == 4)
                    && let Some(tok) = id_to_token_str.get(idx).and_then(|o| *o)
                {
                    is_special[idx] = true;
                    control_entries.push((idx as u32, tok));
                }
            }
            control_entries.sort_by_key(|(id, _)| *id);

            let added_tokens: Vec<AddedToken> = control_entries
                .iter()
                .map(|(_, tok)| AddedToken::from((*tok).to_string(), true))
                .collect();

            let mut added_vocab = AddedVocabulary::new();
            added_vocab
                .add_tokens(
                    added_tokens,
                    vocab.len(),
                    |t| vocab.get(t).copied(),
                    None::<&Normalizer>,
                )
                .map_err(|e| CodecError::Tokenizer(e.to_string()))?;

            let unk_token = if vocab.contains_key("<unk>") {
                Some("<unk>".to_string())
            } else {
                None
            };

            let mut role_to_token = BTreeMap::new();
            let bos_str = if dialect == ChatDialect::Qwen && bos_token_id.is_none() {
                None
            } else {
                bos_token_id
                    .and_then(|id| id_to_token_str.get(id as usize).and_then(|o| *o))
                    .or_else(|| id_to_token_str.get(1).and_then(|o| *o))
                    .map(ToOwned::to_owned)
                    .or_else(|| Some("<s>".to_string()))
            };
            if let Some(ref bos) = bos_str {
                role_to_token.insert("bos_token".to_string(), bos.clone());
            }

            let primary_eos_id = eos_token_ids.first().copied().or_else(|| {
                id_to_token_str
                    .iter()
                    .position(|o| *o == Some("</s>"))
                    .map(|idx| idx as u32)
            });
            let eos_str = primary_eos_id
                .and_then(|id| id_to_token_str.get(id as usize).and_then(|o| *o))
                .map(ToOwned::to_owned)
                .or_else(|| Some("</s>".to_string()));
            if let Some(ref eos) = eos_str {
                role_to_token.insert("eos_token".to_string(), eos.clone());
            }
            if let Some(ref unk) = unk_token {
                role_to_token.insert("unk_token".to_string(), unk.clone());
            }
            if let Some(&pad) = id_to_token_str.iter().flatten().find(|&&s| s == "<pad>") {
                role_to_token.insert("pad_token".to_string(), pad.to_string());
            }

            let char_table = build_byte_level_char_table();
            let mut token_bytes = vec![Vec::new(); max_id];
            for (idx, tok_opt) in id_to_token_str.iter().enumerate() {
                let Some(tok) = *tok_opt else {
                    continue;
                };
                if is_special[idx] {
                    let mut bytes = Vec::with_capacity(1 + tok.len());
                    bytes.push(TokTrie::SPECIAL_TOKEN_MARKER);
                    bytes.extend_from_slice(tok.as_bytes());
                    token_bytes[idx] = bytes;
                } else {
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
                    token_bytes[idx] = bytes;
                }
            }

            (
                added_vocab,
                unk_token,
                bos_str,
                eos_str,
                primary_eos_id,
                role_to_token,
                token_bytes,
            )
        };

        let mut bpe_cfg = BpeConfig::default();
        bpe_cfg.vocab = vocab;
        bpe_cfg.merges = merges;
        bpe_cfg.byte_level = true;
        bpe_cfg.ignore_merges = true;
        bpe_cfg.unk_token = unk_token;

        let bpe = BPE::from_config(bpe_cfg).map_err(|e| CodecError::Tokenizer(e.to_string()))?;

        let regex_pattern = pattern.unwrap_or(MISTRAL5_TEKKEN_PATTERN);
        let split = Split::new(
            SplitPattern::Regex(RegexPattern::new(
                regex_pattern.to_string(),
                RegexSyntax::FancyRegex,
            )),
            SplitDelimiterBehavior::Isolated,
            false,
        )
        .map_err(|e| CodecError::Tokenizer(e.to_string()))?;

        let tokenizer = Tokenizer::from_parts(
            added_vocab,
            Vec::new(),
            None,
            PreTokenizer::Split(split),
            Model::BPE(bpe),
            PostProcessor::default(),
            Some(Decoder::ByteLevel(ByteLevelDecoder::new())),
            role_to_token,
            None,
            None,
        );

        let mut resolved_eos = Vec::new();
        let mut seen_eos = HashSet::new();
        for &id in eos_token_ids {
            if seen_eos.insert(id) {
                resolved_eos.push(id);
            }
        }
        if let Some(id) = primary_eos_id
            && seen_eos.insert(id)
        {
            resolved_eos.push(id);
        }
        if resolved_eos.is_empty()
            && let Some(id) = tokenizer.token_to_id("</s>")
        {
            resolved_eos.push(id);
        }

        let resolved_bos =
            bos_token_id.or_else(|| bos_str.as_deref().and_then(|s| tokenizer.token_to_id(s)));

        let template_source = chat_template_override
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| dialect.default_template().to_string());
        let template = ChatTemplateRenderer::new(template_source, dialect, bos_str, eos_str)?;

        let vocab_size = tokenizer.get_vocab_size(true);

        Ok(Self {
            tokenizer,
            token_bytes,
            template,
            dialect,
            eos_token_ids: resolved_eos,
            bos_token_id: resolved_bos,
            vocab_size,
            vision_spec: MistralVisionTokenSpec::default_for_dialect(dialect),
        })
    }

    pub fn vision_spec(&self) -> MistralVisionTokenSpec {
        self.vision_spec
    }

    pub fn encode_chat_with_images(
        &self,
        request: &ChatRenderRequest,
    ) -> Result<(Vec<u32>, Vec<PendingImageEntry>), CodecError> {
        let enc = ChatCodec::encode_chat(self, request)?;
        Ok((enc.tokens, enc.images))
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

    pub fn build_tok_env(&self) -> Result<TokEnv, CodecError> {
        let env = HfTokEnv::from_tokenizer_and_token_bytes(
            self.tokenizer.clone(),
            self.token_bytes.clone(),
            &self.eos_token_ids,
        )?;
        Ok(Arc::new(env))
    }
}

impl ChatCodec for MistralTekkenCodec {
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
        promote_staged_images_for_tokens(text, &ids);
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
        self.build_tok_env()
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

struct BasaltTokenizerSections {
    vocab_json: Vec<u8>,
    merges_txt: Vec<u8>,
    token_type_json: Vec<u8>,
    tokenizer_json: Option<Vec<u8>>,
    meta: Vec<u8>,
}

struct BasaltSectionRef {
    offset: u64,
    bytes: u64,
    part: u8,
}

fn read_basalt_tokenizer_sections(path: &Path) -> Result<BasaltTokenizerSections, CodecError> {
    let mut file = File::open(path)?;
    let mut hdr = [0u8; 64];
    file.read_exact(&mut hdr)?;
    if &hdr[0..8] != b"BASALTMF" {
        return Err(CodecError::Invalid("not a BASALTMF file".to_string()));
    }
    let version = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);
    if version != 2 && version != 3 {
        return Err(CodecError::Invalid(format!(
            "unsupported BASALTMF version: {version}"
        )));
    }
    let n_sections = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]) as usize;
    if n_sections > 511 {
        return Err(CodecError::Invalid(format!(
            "too many BASALTMF sections: {n_sections}"
        )));
    }

    let mut sections: HashMap<String, BasaltSectionRef> = HashMap::with_capacity(n_sections);
    let mut entry = [0u8; 128];
    for _ in 0..n_sections {
        file.read_exact(&mut entry)?;
        let name_end = entry[..64].iter().position(|&b| b == 0).unwrap_or(64);
        let name = std::str::from_utf8(&entry[..name_end])
            .map_err(|e| CodecError::Invalid(format!("invalid basalt section name: {e}")))?
            .to_string();
        let offset = u64::from_le_bytes(entry[64..72].try_into().unwrap());
        let bytes = u64::from_le_bytes(entry[72..80].try_into().unwrap());
        let part = entry[112];
        sections.insert(
            name,
            BasaltSectionRef {
                offset,
                bytes,
                part,
            },
        );
    }

    let read_sec = |sec_name: &str| -> Result<Vec<u8>, CodecError> {
        let sec = sections
            .get(sec_name)
            .ok_or_else(|| CodecError::Invalid(format!("missing basalt section {sec_name}")))?;
        let part_path = basalt_part_path(path, sec.part)?;
        let mut f = File::open(&part_path)?;
        f.seek(SeekFrom::Start(sec.offset))?;
        let len = usize::try_from(sec.bytes)
            .map_err(|_| CodecError::Invalid(format!("section {sec_name} too large")))?;
        let mut buf = vec![0u8; len];
        f.read_exact(&mut buf)?;
        Ok(buf)
    };

    Ok(BasaltTokenizerSections {
        vocab_json: read_sec("tokenizer/vocab.json")?,
        merges_txt: read_sec("tokenizer/merges.txt")?,
        token_type_json: read_sec("tokenizer/token_type.json")?,
        tokenizer_json: sections
            .contains_key("tokenizer/tokenizer.json")
            .then(|| read_sec("tokenizer/tokenizer.json"))
            .transpose()?,
        meta: read_sec("meta")?,
    })
}

fn basalt_part_path(base: &Path, part: u8) -> Result<PathBuf, CodecError> {
    if part == 0 {
        return Ok(base.to_path_buf());
    }
    let parent = base.parent().unwrap_or_else(|| Path::new("."));
    let stem = base
        .file_stem()
        .and_then(|s| s.to_str())
        .ok_or_else(|| CodecError::Invalid("invalid basalt filename".to_string()))?;
    let ext = base
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("basalt");
    Ok(parent.join(format!("{stem}-{:02}.{ext}", part + 1)))
}
