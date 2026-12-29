use crate::dialect::{ChatDialect, ChatRenderRequest};
use crate::hf::HfTokEnv;
use crate::profile::{DialectProfile, VocabLookup};
use crate::tekken::MISTRAL5_TEKKEN_PATTERN;
use crate::template::ChatTemplateRenderer;
use crate::vision::{MistralVisionTokenSpec, PendingImageEntry};
use crate::{ChatCodec, CodecError, EncodedChat};
use caldera_formats::{GgufFile, GgufTokenizerMeta};
use llguidance::toktrie::{TokEnv, TokTrie};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use tokenizers::decoders::{ByteFallback, ByteLevelDecoder, Decoder, Fuse, ReplaceDecoder, Strip};
use tokenizers::models::bpe::{BPE, BpeConfig};
use tokenizers::models::unigram::Unigram;
use tokenizers::piece_normalizers::{Metaspace, PrependScheme, WhitespaceMatch};
use tokenizers::pipeline::{Model, Normalizer, PieceNormalizer, PostProcessor, PreTokenizer};
use tokenizers::pre_tokenizers::{Split, SplitPattern};
use tokenizers::vocab::{AddedToken, AddedVocabulary};
use tokenizers::{
    DecodeOptions, DecodeStream, EncodeOptions, RegexPattern, RegexSyntax, SplitDelimiterBehavior,
    Tokenizer,
};

pub const QWEN2_BPE_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
pub const LLAMA3_BPE_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GgufTokKind {
    ByteLevelBpe,
    SentencePieceBpe,
    SentencePieceUnigram,
}

pub struct GgufChatCodec {
    tokenizer: Tokenizer,
    token_bytes: Vec<Vec<u8>>,
    template: ChatTemplateRenderer,
    dialect: ChatDialect,
    architecture: Option<String>,
    eos_token_ids: Vec<u32>,
    bos_token_id: Option<u32>,
    add_bos_token: bool,
    vocab_size: usize,
    vision_spec: MistralVisionTokenSpec,
}

impl GgufChatCodec {
    pub fn from_gguf_path(path: impl AsRef<Path>) -> Result<Self, CodecError> {
        Self::from_gguf_path_with_dialect(path, None)
    }

    pub fn from_gguf_path_with_dialect(
        path: impl AsRef<Path>,
        dialect_override: Option<ChatDialect>,
    ) -> Result<Self, CodecError> {
        let gguf = GgufFile::open(path).map_err(|e| CodecError::Invalid(e.to_string()))?;
        Self::from_gguf_with_dialect(&gguf, dialect_override)
    }

    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, CodecError> {
        Self::from_gguf_with_dialect(gguf, None)
    }

    pub fn from_gguf_with_dialect(
        gguf: &GgufFile,
        dialect_override: Option<ChatDialect>,
    ) -> Result<Self, CodecError> {
        let meta = gguf
            .extract_tokenizer_meta()
            .map_err(|e| CodecError::Tokenizer(e.to_string()))?;
        Self::from_meta(&meta, dialect_override)
    }

    pub fn from_meta(
        meta: &GgufTokenizerMeta,
        dialect_override: Option<ChatDialect>,
    ) -> Result<Self, CodecError> {
        if meta.tokens.is_empty() {
            return Err(CodecError::Tokenizer(
                "GGUF tokenizer has empty vocabulary".into(),
            ));
        }

        let vocab_len = meta.tokens.len();
        let mut vocab_map: HashMap<String, u32> = HashMap::with_capacity(vocab_len);
        for (idx, tok) in meta.tokens.iter().enumerate() {
            vocab_map.entry(tok.clone()).or_insert(idx as u32);
        }

        let kind = classify_tokenizer_kind(meta, &vocab_map);

        let mut is_special = vec![false; vocab_len];
        let mut special_tokens_list: Vec<String> = Vec::new();
        let mut control_entries: Vec<(u32, &str)> = Vec::new();

        for (idx, tok) in meta.tokens.iter().enumerate() {
            if tok.is_empty() {
                continue;
            }
            let by_type = meta
                .token_type
                .get(idx)
                .copied()
                .is_some_and(|tt| tt == 3 || tt == 4);
            let by_role = Some(idx as u32) == meta.bos_token_id
                || Some(idx as u32) == meta.eos_token_id
                || Some(idx as u32) == meta.pad_token_id;
            let by_name = meta.token_type.is_empty() && looks_like_special_token(tok);
            if by_type || by_role || by_name {
                is_special[idx] = true;
                special_tokens_list.push(tok.clone());
                control_entries.push((idx as u32, tok.as_str()));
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
                vocab_len,
                |t| vocab_map.get(t).copied(),
                None::<&Normalizer>,
            )
            .map_err(|e| CodecError::Tokenizer(e.to_string()))?;

        let dialect = dialect_override.unwrap_or_else(|| {
            detect_gguf_dialect(
                meta.architecture.as_deref(),
                meta.chat_template.as_deref(),
                &special_tokens_list,
            )
        });

        let bos_str = meta
            .bos_token_id
            .and_then(|id| meta.tokens.get(id as usize))
            .filter(|s| !s.is_empty())
            .cloned();
        let eos_str = meta
            .eos_token_id
            .and_then(|id| meta.tokens.get(id as usize))
            .filter(|s| !s.is_empty())
            .cloned();
        let unk_str = meta
            .unk_token_id
            .and_then(|id| meta.tokens.get(id as usize))
            .filter(|s| !s.is_empty())
            .cloned()
            .or_else(|| vocab_map.contains_key("<unk>").then(|| "<unk>".to_string()));
        let pad_str = meta
            .pad_token_id
            .and_then(|id| meta.tokens.get(id as usize))
            .filter(|s| !s.is_empty())
            .cloned();

        let mut role_to_token = BTreeMap::new();
        if let Some(ref b) = bos_str {
            role_to_token.insert("bos_token".to_string(), b.clone());
        }
        if let Some(ref e) = eos_str {
            role_to_token.insert("eos_token".to_string(), e.clone());
        }
        if let Some(ref u) = unk_str {
            role_to_token.insert("unk_token".to_string(), u.clone());
        }
        if let Some(ref p) = pad_str {
            role_to_token.insert("pad_token".to_string(), p.clone());
        }

        let tokenizer = match kind {
            GgufTokKind::ByteLevelBpe => build_byte_level_bpe_tokenizer(
                meta,
                vocab_map,
                added_vocab,
                unk_str,
                role_to_token,
            )?,
            GgufTokKind::SentencePieceBpe => {
                build_spm_bpe_tokenizer(meta, vocab_map, added_vocab, unk_str, role_to_token)?
            }
            GgufTokKind::SentencePieceUnigram => build_spm_unigram_tokenizer(
                meta,
                &vocab_map,
                &is_special,
                added_vocab,
                role_to_token,
            )?,
        };

        let token_bytes = build_token_bytes(&meta.tokens, &is_special, kind);

        let mut eos_set = HashSet::new();
        let mut eos_token_ids = Vec::new();
        if let Some(id) = meta.eos_token_id
            && (id as usize) < vocab_len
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

        let bos_token_id = meta.bos_token_id.filter(|&id| (id as usize) < vocab_len);
        let add_bos_token = meta.add_bos_token.unwrap_or(matches!(
            dialect,
            ChatDialect::Llama | ChatDialect::MistralTekken | ChatDialect::DeepSeekV41
        ));

        let template_source = meta
            .chat_template
            .clone()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| dialect.default_template().to_string());
        let template = ChatTemplateRenderer::new(template_source, dialect, bos_str, eos_str)?;

        let vocab_size = tokenizer.get_vocab_size(true).max(vocab_len);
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
            token_bytes,
            template,
            dialect,
            architecture: meta.architecture.clone(),
            eos_token_ids,
            bos_token_id,
            add_bos_token,
            vocab_size,
            vision_spec,
        })
    }

    pub fn architecture(&self) -> Option<&str> {
        self.architecture.as_deref()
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

    pub fn add_bos_token(&self) -> bool {
        self.add_bos_token
    }

    pub fn vision_spec(&self) -> MistralVisionTokenSpec {
        self.vision_spec
    }

    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.tokenizer.token_to_id(token)
    }

    pub fn id_to_token(&self, id: u32) -> Option<String> {
        self.tokenizer.id_to_token(id)
    }

    pub fn dialect_profile(&self) -> DialectProfile {
        if self.dialect == ChatDialect::Qwen
            && self.template.template_source().contains("<function=")
        {
            DialectProfile::qwen_xml(self)
        } else {
            DialectProfile::for_dialect(self.dialect, self)
        }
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

impl VocabLookup for GgufChatCodec {
    fn token_to_id(&self, token: &str) -> Option<u32> {
        self.tokenizer.token_to_id(token)
    }

    fn tokenize_fallback(&self, text: &str) -> Vec<u32> {
        self.encode(text).unwrap_or_default()
    }
}

impl ChatCodec for GgufChatCodec {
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
        self.encode_with_options(text, false, false)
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
        let (rendered, _) = self.render_chat_with_images(request)?;
        Ok(rendered)
    }

    fn render_chat_with_images(
        &self,
        request: &ChatRenderRequest,
    ) -> Result<(String, Vec<PendingImageEntry>), CodecError> {
        self.template
            .render_with_vision_spec(request, Some(self.vision_spec))
    }

    fn tok_env(&self) -> Result<TokEnv, CodecError> {
        self.build_tok_env()
    }

    fn encode_chat(&self, request: &ChatRenderRequest) -> Result<EncodedChat, CodecError> {
        let (rendered, images) = self.render_chat_with_images(request)?;
        let mut tokens = self.encode_with_options(&rendered, false, false)?;
        if self.add_bos_token
            && let Some(bos_id) = self.bos_token_id
            && tokens.first().copied() != Some(bos_id)
        {
            tokens.insert(0, bos_id);
        }
        Ok(EncodedChat {
            rendered,
            tokens,
            images,
        })
    }
}

fn classify_tokenizer_kind(meta: &GgufTokenizerMeta, vocab: &HashMap<String, u32>) -> GgufTokKind {
    let model = meta.model.trim().to_ascii_lowercase();
    let has_gpt2_space = vocab.contains_key("\u{0120}");
    let has_spm_space = vocab.keys().any(|k| k.contains('\u{2581}'));

    match model.as_str() {
        "gpt2" => GgufTokKind::ByteLevelBpe,
        "llama" | "spm" | "t5" | "unigram" => {
            if !meta.merges.is_empty() && !has_gpt2_space {
                GgufTokKind::SentencePieceBpe
            } else if !meta.merges.is_empty() && has_gpt2_space && !has_spm_space {
                GgufTokKind::ByteLevelBpe
            } else {
                GgufTokKind::SentencePieceUnigram
            }
        }
        "bpe" => {
            if has_gpt2_space || !has_spm_space {
                GgufTokKind::ByteLevelBpe
            } else {
                GgufTokKind::SentencePieceBpe
            }
        }
        _ => {
            if has_gpt2_space || (!meta.merges.is_empty() && !has_spm_space) {
                GgufTokKind::ByteLevelBpe
            } else if !meta.merges.is_empty() {
                GgufTokKind::SentencePieceBpe
            } else {
                GgufTokKind::SentencePieceUnigram
            }
        }
    }
}

fn looks_like_special_token(tok: &str) -> bool {
    (tok.starts_with("<|") && tok.ends_with("|>"))
        || matches!(
            tok,
            "<s>"
                | "</s>"
                | "<unk>"
                | "<pad>"
                | "[INST]"
                | "[/INST]"
                | "[SYSTEM_PROMPT]"
                | "[/SYSTEM_PROMPT]"
                | "[AVAILABLE_TOOLS]"
                | "[/AVAILABLE_TOOLS]"
                | "[TOOL_CALLS]"
                | "[ARGS]"
                | "[TOOL_RESULTS]"
                | "[/TOOL_RESULTS]"
                | "[THINK]"
                | "[/THINK]"
                | "<think>"
                | "</think>"
                | "<tool_call>"
                | "</tool_call>"
        )
}

fn detect_gguf_dialect(
    arch: Option<&str>,
    template: Option<&str>,
    special_tokens: &[String],
) -> ChatDialect {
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
    if has_token("<|start_header_id|>") || has_token("<|eot_id|>") || has_token("<|begin_of_text|>")
    {
        return ChatDialect::Llama;
    }
    if let Some(a) = arch {
        let lower = a.to_ascii_lowercase();
        if lower.contains("deepseek41") || lower.contains("deepseek_v41") {
            return ChatDialect::DeepSeekV41;
        }
        if lower.contains("llama") {
            return ChatDialect::Llama;
        }
        if lower.contains("mistral") || lower.contains("mixtral") {
            return ChatDialect::MistralTekken;
        }
        if lower.contains("qwen") {
            return ChatDialect::Qwen;
        }
    }
    ChatDialect::detect(template, special_tokens)
}

fn select_bpe_pattern(meta: &GgufTokenizerMeta) -> &'static str {
    if let Some(ref pre) = meta.pre {
        let lower = pre.to_ascii_lowercase();
        if lower.contains("qwen") || lower.contains("smollm") {
            return QWEN2_BPE_PATTERN;
        }
        if lower.contains("tekken") || lower.contains("mistral") {
            return MISTRAL5_TEKKEN_PATTERN;
        }
        if lower.contains("llama") || lower.contains("deepseek") {
            return LLAMA3_BPE_PATTERN;
        }
    }
    if let Some(ref arch) = meta.architecture {
        let lower = arch.to_ascii_lowercase();
        if lower.contains("qwen") {
            return QWEN2_BPE_PATTERN;
        }
        if lower.contains("mistral") || lower.contains("mixtral") {
            return MISTRAL5_TEKKEN_PATTERN;
        }
        if lower.contains("llama") {
            return LLAMA3_BPE_PATTERN;
        }
    }
    LLAMA3_BPE_PATTERN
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

fn has_all_byte_fallback_tokens(vocab: &HashMap<String, u32>) -> bool {
    for b in 0u8..=255u8 {
        if !vocab.contains_key(&format!("<0x{b:02X}>")) {
            return false;
        }
    }
    true
}

fn build_byte_level_bpe_tokenizer(
    meta: &GgufTokenizerMeta,
    vocab: HashMap<String, u32>,
    added_vocab: AddedVocabulary,
    unk_token: Option<String>,
    role_to_token: BTreeMap<String, String>,
) -> Result<Tokenizer, CodecError> {
    let merges = parse_valid_merges(&meta.merges, &vocab);
    let mut bpe_cfg = BpeConfig::default();
    bpe_cfg.vocab = vocab;
    bpe_cfg.merges = merges;
    bpe_cfg.byte_level = true;
    bpe_cfg.ignore_merges = false;
    bpe_cfg.unk_token = unk_token;

    let bpe = BPE::from_config(bpe_cfg).map_err(|e| CodecError::Tokenizer(e.to_string()))?;

    let pre_tokenizer = if uses_deepseek_sequential_pre(meta) {
        crate::deepseek_v41::build_deepseek_v41_pre_tokenizer()?
    } else {
        let pattern = select_bpe_pattern(meta);
        let split = Split::new(
            SplitPattern::Regex(RegexPattern::new(
                pattern.to_string(),
                RegexSyntax::FancyRegex,
            )),
            SplitDelimiterBehavior::Isolated,
            false,
        )
        .map_err(|e| CodecError::Tokenizer(e.to_string()))?;
        PreTokenizer::Split(split)
    };

    Ok(Tokenizer::from_parts(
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
    ))
}

fn uses_deepseek_sequential_pre(meta: &GgufTokenizerMeta) -> bool {
    if let Some(ref pre) = meta.pre {
        let lower = pre.to_ascii_lowercase();
        if lower == "joyai-llm"
            || lower == "deepseek-v3"
            || lower == "deepseek3-llm"
            || lower == "deepseek-llm"
        {
            return true;
        }
    }
    if let Some(ref arch) = meta.architecture {
        let lower = arch.to_ascii_lowercase();
        if lower.contains("deepseek41") || lower.contains("deepseek_v41") {
            return true;
        }
    }
    false
}

fn build_spm_decoder(add_space_prefix: bool) -> Result<Decoder, CodecError> {
    let replace =
        ReplaceDecoder::new("\u{2581}", " ").map_err(|e| CodecError::Tokenizer(e.to_string()))?;
    let mut seq = vec![
        Decoder::Replace(replace),
        Decoder::ByteFallback(ByteFallback::new()),
        Decoder::Fuse(Fuse::new()),
    ];
    if add_space_prefix {
        seq.push(Decoder::Strip(Strip::new(' ', 1, 0)));
    }
    Ok(Decoder::Sequence(seq))
}

fn build_spm_bpe_tokenizer(
    meta: &GgufTokenizerMeta,
    vocab: HashMap<String, u32>,
    added_vocab: AddedVocabulary,
    unk_token: Option<String>,
    role_to_token: BTreeMap<String, String>,
) -> Result<Tokenizer, CodecError> {
    let byte_fallback = has_all_byte_fallback_tokens(&vocab);
    let merges = parse_valid_merges(&meta.merges, &vocab);
    let mut bpe_cfg = BpeConfig::default();
    bpe_cfg.vocab = vocab;
    bpe_cfg.merges = merges;
    bpe_cfg.byte_level = false;
    bpe_cfg.byte_fallback = byte_fallback;
    bpe_cfg.fuse_unk = true;
    bpe_cfg.ignore_merges = false;
    bpe_cfg.unk_token = unk_token;

    let bpe = BPE::from_config(bpe_cfg).map_err(|e| CodecError::Tokenizer(e.to_string()))?;

    let add_space_prefix = meta.add_space_prefix.unwrap_or(true);
    let prepend = if add_space_prefix {
        PrependScheme::First
    } else {
        PrependScheme::Never
    };
    let piece_norm = PieceNormalizer::Metaspace(Metaspace::new(
        '\u{2581}',
        prepend,
        WhitespaceMatch::OnlySpace,
    ));
    let decoder = build_spm_decoder(add_space_prefix)?;

    Ok(Tokenizer::from_parts(
        added_vocab,
        Vec::new(),
        Some(piece_norm),
        PreTokenizer::None,
        Model::BPE(bpe),
        PostProcessor::default(),
        Some(decoder),
        role_to_token,
        None,
        None,
    ))
}

fn build_spm_unigram_tokenizer(
    meta: &GgufTokenizerMeta,
    vocab_map: &HashMap<String, u32>,
    is_special: &[bool],
    added_vocab: AddedVocabulary,
    role_to_token: BTreeMap<String, String>,
) -> Result<Tokenizer, CodecError> {
    let byte_fallback = has_all_byte_fallback_tokens(vocab_map);
    let mut pieces: Vec<(String, f64)> = Vec::with_capacity(meta.tokens.len());
    for (idx, tok) in meta.tokens.iter().enumerate() {
        let score = if is_special.get(idx).copied().unwrap_or(false) {
            -1e6
        } else {
            meta.scores
                .get(idx)
                .copied()
                .filter(|s| s.is_finite())
                .map(f64::from)
                .unwrap_or(-10.0)
        };
        pieces.push((tok.clone(), score));
    }

    let unk_id = meta
        .unk_token_id
        .filter(|&id| (id as usize) < pieces.len())
        .or_else(|| vocab_map.get("<unk>").copied())
        .or_else(|| (!byte_fallback).then_some(0));

    let unigram = Unigram::from(pieces, unk_id, byte_fallback)
        .map_err(|e| CodecError::Tokenizer(e.to_string()))?;

    let add_space_prefix = meta.add_space_prefix.unwrap_or(true);
    let prepend = if add_space_prefix {
        PrependScheme::First
    } else {
        PrependScheme::Never
    };
    let piece_norm = PieceNormalizer::Metaspace(Metaspace::new(
        '\u{2581}',
        prepend,
        WhitespaceMatch::OnlySpace,
    ));
    let decoder = build_spm_decoder(add_space_prefix)?;

    Ok(Tokenizer::from_parts(
        added_vocab,
        Vec::new(),
        Some(piece_norm),
        PreTokenizer::None,
        Model::Unigram(unigram),
        PostProcessor::default(),
        Some(decoder),
        role_to_token,
        None,
        None,
    ))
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

fn build_token_bytes(tokens: &[String], is_special: &[bool], kind: GgufTokKind) -> Vec<Vec<u8>> {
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
        match kind {
            GgufTokKind::ByteLevelBpe => {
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
            GgufTokKind::SentencePieceBpe | GgufTokKind::SentencePieceUnigram => {
                if tok.len() == 6
                    && tok.starts_with("<0x")
                    && tok.ends_with('>')
                    && let Ok(b) = u8::from_str_radix(&tok[3..5], 16)
                {
                    out[idx] = vec![b];
                } else {
                    out[idx] = tok.replace('\u{2581}', " ").into_bytes();
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dialect::{ChatMessage, ToolDefinition};
    use crate::parser::{ParseEvent, StreamingToolParser, ToolParserConfig};
    use serde_json::json;
    use std::io::Cursor;

    fn gpt2_byte_vocab() -> Vec<String> {
        let mut bs: Vec<u8> = (b'!'..=b'~')
            .chain(0xa1u8..=0xacu8)
            .chain(0xaeu8..=0xffu8)
            .collect();
        let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
        let mut n = 0u32;
        for b in 0u8..=255u8 {
            if !bs.contains(&b) {
                bs.push(b);
                cs.push(256 + n);
                n += 1;
            }
        }
        let mut table = vec![String::new(); 256];
        for (b, c) in bs.into_iter().zip(cs) {
            table[b as usize] = char::from_u32(c).unwrap().to_string();
        }
        table
    }

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn push_kv_str(buf: &mut Vec<u8>, key: &str, val: &str) {
        push_str(buf, key);
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(buf, val);
    }

    fn push_kv_u32(buf: &mut Vec<u8>, key: &str, val: u32) {
        push_str(buf, key);
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&val.to_le_bytes());
    }

    fn push_kv_bool(buf: &mut Vec<u8>, key: &str, val: bool) {
        push_str(buf, key);
        buf.extend_from_slice(&7u32.to_le_bytes());
        buf.push(u8::from(val));
    }

    fn push_kv_str_arr(buf: &mut Vec<u8>, key: &str, vals: &[String]) {
        push_str(buf, key);
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for s in vals {
            push_str(buf, s);
        }
    }

    fn push_kv_i32_arr(buf: &mut Vec<u8>, key: &str, vals: &[i32]) {
        push_str(buf, key);
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&5u32.to_le_bytes());
        buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }

    fn push_kv_f32_arr(buf: &mut Vec<u8>, key: &str, vals: &[f32]) {
        push_str(buf, key);
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&6u32.to_le_bytes());
        buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }

    fn synth_qwen_gguf_bytes(custom_template: Option<&str>) -> Vec<u8> {
        let mut tokens = gpt2_byte_vocab();
        let mut types = vec![1i32; 256];
        for tok in ["he", "ll", "hell", "hello", "\u{0120}wo", "\u{0120}world"] {
            tokens.push(tok.to_string());
            types.push(1);
        }
        let im_start_id = tokens.len() as u32;
        tokens.push("<|im_start|>".to_string());
        types.push(3);
        let im_end_id = tokens.len() as u32;
        tokens.push("<|im_end|>".to_string());
        types.push(3);
        let eot_id = tokens.len() as u32;
        tokens.push("<|endoftext|>".to_string());
        types.push(3);
        for tok in ["<think>", "</think>", "<tool_call>", "</tool_call>"] {
            tokens.push(tok.to_string());
            types.push(4);
        }
        let merges = vec![
            "h e".to_string(),
            "l l".to_string(),
            "he ll".to_string(),
            "hell o".to_string(),
            "\u{0120} w".to_string(),
            "\u{0120}w o".to_string(),
        ];
        tokens.push("\u{0120}w".to_string());
        types.push(1);

        let mut kv = Vec::new();
        let mut kv_cnt = 0u64;
        macro_rules! add_kv {
            ($f:ident, $k:expr, $v:expr) => {{
                $f(&mut kv, $k, $v);
                kv_cnt += 1;
            }};
        }
        add_kv!(push_kv_str, "general.architecture", "qwen3");
        add_kv!(push_kv_str, "general.name", "synth-qwen3");
        add_kv!(push_kv_str, "tokenizer.ggml.model", "gpt2");
        add_kv!(push_kv_str, "tokenizer.ggml.pre", "qwen2");
        add_kv!(push_kv_str_arr, "tokenizer.ggml.tokens", &tokens);
        add_kv!(push_kv_i32_arr, "tokenizer.ggml.token_type", &types);
        add_kv!(push_kv_str_arr, "tokenizer.ggml.merges", &merges);
        add_kv!(push_kv_u32, "tokenizer.ggml.bos_token_id", im_start_id);
        add_kv!(push_kv_u32, "tokenizer.ggml.eos_token_id", im_end_id);
        add_kv!(push_kv_u32, "tokenizer.ggml.padding_token_id", eot_id);
        add_kv!(push_kv_bool, "tokenizer.ggml.add_bos_token", false);
        if let Some(tpl) = custom_template {
            add_kv!(push_kv_str, "tokenizer.chat_template", tpl);
        }

        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&kv_cnt.to_le_bytes());
        buf.extend_from_slice(&kv);
        buf
    }

    #[test]
    fn gguf_gpt2_bpe_roundtrip_chat_tools_and_stops() {
        let raw = synth_qwen_gguf_bytes(None);
        let gguf = GgufFile::read_from(&mut Cursor::new(&raw)).unwrap();
        let codec = GgufChatCodec::from_gguf(&gguf).unwrap();

        assert_eq!(codec.dialect(), ChatDialect::Qwen);
        assert_eq!(codec.family(), "qwen");
        assert_eq!(codec.architecture(), Some("qwen3"));

        let im_end = codec.token_to_id("<|im_end|>").unwrap();
        let eot = codec.token_to_id("<|endoftext|>").unwrap();
        assert!(codec.eos_token_ids().contains(&im_end));
        assert!(codec.eos_token_ids().contains(&eot));

        let hello_id = codec.token_to_id("hello").unwrap();
        let ids = codec.encode("hello world").unwrap();
        assert_eq!(ids[0], hello_id);
        assert_eq!(codec.decode(&ids).unwrap(), "hello world");

        let with_spec = "<|im_start|>user\nhello world<|im_end|>";
        let spec_ids = codec.encode(with_spec).unwrap();
        assert_eq!(spec_ids[0], codec.token_to_id("<|im_start|>").unwrap());
        assert_eq!(*spec_ids.last().unwrap(), im_end);
        assert_eq!(codec.decode_raw(&spec_ids).unwrap(), with_spec);
        assert_eq!(codec.decode(&spec_ids).unwrap(), "user\nhello world");

        let req = ChatRenderRequest {
            messages: vec![
                ChatMessage::system("Be helpful."),
                ChatMessage::user("hello world"),
            ],
            tools: vec![ToolDefinition {
                name: "lookup".to_string(),
                description: Some("Lookup key".to_string()),
                parameters: json!({
                    "type": "object",
                    "properties": { "key": { "type": "string" } },
                    "required": ["key"]
                }),
            }],
            add_generation_prompt: true,
            enable_thinking: Some(false),
            ..Default::default()
        };
        let encoded = codec.encode_chat(&req).unwrap();
        assert!(encoded.rendered.contains("<|im_start|>system"));
        assert!(encoded.rendered.contains("<tool_call>"));
        assert!(encoded.rendered.ends_with("<think>\n\n</think>\n\n"));
        assert_eq!(codec.decode_raw(&encoded.tokens).unwrap(), encoded.rendered);

        let profile = codec.dialect_profile();
        assert_eq!(profile.name, "qwen_json");
        assert!(profile.think_trigger.is_some());
        assert!(profile.tool_trigger.is_some());

        let mut parser_cfg = ToolParserConfig::new(codec.dialect());
        parser_cfg.tools = req.tools.clone();
        let mut parser = StreamingToolParser::new(parser_cfg);
        let mut events = Vec::new();
        events.extend(parser.push_text("<think>check</think>").events);
        events.extend(
            parser
                .push_text(
                    "<tool_call>\n{\"name\":\"lookup\",\"arguments\":{\"key\":\"abc\"}}\n</tool_call>",
                )
                .events,
        );
        events.extend(parser.finish());
        assert!(
            events
                .iter()
                .any(|e| matches!(e, ParseEvent::ThinkingDelta(t) if t == "check"))
        );
        assert!(events.iter().any(|e| matches!(
            e,
            ParseEvent::ToolCallComplete(tc)
                if tc.name == "lookup" && tc.arguments == json!({"key": "abc"})
        )));

        let tok_env = codec.tok_env().unwrap();
        assert_eq!(tok_env.tok_trie().vocab_size(), codec.vocab_size());
    }

    #[test]
    fn gguf_llama3_bpe_auto_detect_and_bos_handling() {
        let mut tokens = gpt2_byte_vocab();
        let mut types = vec![1i32; 256];
        let bos_id = tokens.len() as u32;
        tokens.push("<|begin_of_text|>".to_string());
        types.push(3);
        let eot_id = tokens.len() as u32;
        tokens.push("<|eot_id|>".to_string());
        types.push(3);
        let end_text_id = tokens.len() as u32;
        tokens.push("<|end_of_text|>".to_string());
        types.push(3);
        for tok in ["<|start_header_id|>", "<|end_header_id|>"] {
            tokens.push(tok.to_string());
            types.push(3);
        }
        tokens.push("hi".to_string());
        types.push(1);

        let meta = GgufTokenizerMeta {
            model: "gpt2".to_string(),
            pre: Some("llama-bpe".to_string()),
            tokens,
            scores: Vec::new(),
            token_type: types,
            merges: vec!["h i".to_string()],
            bos_token_id: Some(bos_id),
            eos_token_id: Some(eot_id),
            unk_token_id: None,
            pad_token_id: Some(end_text_id),
            add_bos_token: Some(true),
            add_eos_token: Some(false),
            add_space_prefix: None,
            chat_template: None,
            architecture: Some("llama".to_string()),
            name: Some("synth-llama3".to_string()),
        };

        let codec = GgufChatCodec::from_meta(&meta, None).unwrap();
        assert_eq!(codec.dialect(), ChatDialect::Llama);
        assert!(codec.eos_token_ids().contains(&eot_id));
        assert!(codec.eos_token_ids().contains(&end_text_id));
        assert_eq!(
            codec.encode("hi").unwrap(),
            vec![codec.token_to_id("hi").unwrap()]
        );

        let req = ChatRenderRequest {
            messages: vec![ChatMessage::user("hi")],
            add_generation_prompt: true,
            ..Default::default()
        };
        let enc = codec.encode_chat(&req).unwrap();
        assert_eq!(enc.tokens[0], bos_id);
        assert_ne!(enc.tokens.get(1).copied(), Some(bos_id));
        assert!(
            enc.rendered
                .contains("<|start_header_id|>user<|end_header_id|>")
        );
        assert_eq!(codec.decode_raw(&enc.tokens).unwrap(), enc.rendered);
    }

    #[test]
    fn gguf_sentencepiece_unigram_roundtrip() {
        let mut tokens = vec![
            "<unk>".to_string(),
            "<s>".to_string(),
            "</s>".to_string(),
            "[INST]".to_string(),
            "[/INST]".to_string(),
        ];
        let mut types = vec![2i32, 3, 3, 3, 3];
        let mut scores = vec![0.0f32, 0.0, 0.0, 0.0, 0.0];
        for b in 0u8..=255u8 {
            tokens.push(format!("<0x{b:02X}>"));
            types.push(6);
            scores.push(-20.0);
        }
        for (tok, sc) in [
            ("\u{2581}hello", -1.0f32),
            ("\u{2581}world", -1.2),
            ("\u{2581}", -4.0),
            ("!", -2.0),
        ] {
            tokens.push(tok.to_string());
            types.push(1);
            scores.push(sc);
        }

        let mut kv = Vec::new();
        let mut kv_cnt = 0u64;
        macro_rules! add_kv {
            ($f:ident, $k:expr, $v:expr) => {{
                $f(&mut kv, $k, $v);
                kv_cnt += 1;
            }};
        }
        add_kv!(push_kv_str, "general.architecture", "mistral");
        add_kv!(push_kv_str, "tokenizer.ggml.model", "llama");
        add_kv!(push_kv_str_arr, "tokenizer.ggml.tokens", &tokens);
        add_kv!(push_kv_f32_arr, "tokenizer.ggml.scores", &scores);
        add_kv!(push_kv_i32_arr, "tokenizer.ggml.token_type", &types);
        add_kv!(push_kv_u32, "tokenizer.ggml.unknown_token_id", 0);
        add_kv!(push_kv_u32, "tokenizer.ggml.bos_token_id", 1);
        add_kv!(push_kv_u32, "tokenizer.ggml.eos_token_id", 2);
        add_kv!(push_kv_bool, "tokenizer.ggml.add_bos_token", true);

        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&kv_cnt.to_le_bytes());
        buf.extend_from_slice(&kv);

        let gguf = GgufFile::read_from(&mut Cursor::new(&buf)).unwrap();
        let codec = GgufChatCodec::from_gguf(&gguf).unwrap();
        assert_eq!(codec.dialect(), ChatDialect::MistralTekken);
        assert_eq!(codec.eos_token_ids(), &[2]);

        let ids = codec.encode("hello world!").unwrap();
        assert_eq!(codec.decode(&ids).unwrap(), "hello world!");

        let fallback_ids = codec.encode("hello Z!").unwrap();
        assert_eq!(codec.decode(&fallback_ids).unwrap(), "hello Z!");
    }
}
