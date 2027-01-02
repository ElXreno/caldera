#![forbid(unsafe_code)]

pub mod backend;
pub mod common;
pub mod cpu_aux;
pub mod cpu_backend;
pub mod deepseek_v4;
pub mod dense_gqa;
pub mod embedder;
pub mod hybrid_moe;
pub mod mistral5;
pub mod mistral5_cpu_ref;
mod mistral5_profile;
pub mod muse_glimmer;
pub mod qwen4;
pub mod reference_cpu;
pub mod reranker;

use caldera_cuda::CudaError;
use caldera_formats::{
    DeepSeek41GgufMeta, FormatError, HfModelConfig, HfModelFamily, SafetensorsModel,
};
use caldera_hal::DType;
use caldera_kv::KvError;
use serde::{Deserialize, Serialize};
use std::path::Path;
use thiserror::Error;

pub use backend::{
    DraftProposal, EncodedMedia, EncodedMediaSpan, ForwardStepOutput, GpuPhaseBucket,
    GpuSampleSpec, GpuTimestampProfile, LayerGpuTiming, MediaInput, ModelBackend,
    ModelExpertLayerMap, ModelGpuPhaseBreakdown, ModelLayerTiming, ModelProfileDetail,
    ModelRooflineStats, ModelTopology, ModelVHeadStats, ParkedPageBlob, ParkedRunningStateBlob,
    PlannedMedia, PosEncodingKind, PrefillChunkOptions, PrefixParkable, SideTableSchema,
    SpeculativeBackend, SplitVerifyCommit, SplitVerifyEval, SplitVerifyMode, StepBatchItem,
    SubPhaseTiming, VerifyOutcome, VisionBackend, VramShrinkable, WarmRamStandby,
    compute_argmax_and_pmax, find_delimited_media_spans, find_media_spans,
};
pub use cpu_aux::{CpuEmbedderModel, CpuRerankerModel};
pub use cpu_backend::{CpuDenseGqaBackend, dequantize_row_to_f32, dot_row_f32};
pub use deepseek_v4::{
    CpuDeepSeekV4Ref, DeepSeekV4ForwardOutput, DeepSeekV4LoadOptions, DeepSeekV4Model,
    DeepSeekV4PhaseProfile, DeepSeekV4SpecStepResult,
};
pub use dense_gqa::{DenseGqaModel, DenseGqaScratch};
pub use embedder::{
    AuxQwen3Config, CpuEmbedderRef, EmbedBatchResult, EmbedderModel, GgufBpeTokenizer,
    NvrtcGemmRef, cosine_similarity_f32, l2_normalize_f32, qwen2_pretokenize,
};
pub use hybrid_moe::{
    HybridMoeGgufModel, HybridMoeLoadOptions, HybridMoePhaseProfile,
    write_synthetic_qwen4exp_sharded_gguf,
};
pub use mistral5::{
    ExpertLayerMapEntry, MemAuditSnapshot, Mistral5GpuPhasesUs, Mistral5LayerProfileEntry,
    Mistral5LoadOptions, Mistral5Model, Mistral5PhaseProfile, Mistral5ProfileDetail,
    Mistral5RooflineDetail, Mistral5VheadStats, capture_mem_audit,
};
pub use mistral5_cpu_ref::{
    BasaltModelConfig, CpuMistral5Ref, Mistral5BlockKind, Mistral5BlockSpec, Mistral5Config,
    Mistral5ForwardOutput, Mistral5MtpOutput, write_synthetic_mistral5_basalt,
};
pub use muse_glimmer::{
    CpuMuseGlimmerRef, MuseGlimmerConfig, MuseGlimmerDFlashConfig, MuseGlimmerDraftOutput,
    MuseGlimmerForwardOutput, MuseGlimmerLoadOptions, MuseGlimmerModel, MuseGlimmerPhaseProfile,
    MuseGlimmerVisionConfig,
};
pub use qwen4::{
    CpuQwen4Ref, Qwen4Config, Qwen4DFlash2Config, Qwen4ForwardOutput, Qwen4ImageEmbedSpan,
    Qwen4LayerKind, Qwen4LoadOptions, Qwen4Model, Qwen4PhaseProfile, Qwen4SpecStepResult,
    write_synthetic_qwen4_abl2, write_synthetic_qwen4_basalt,
};
pub use reference_cpu::{CpuDenseGqaRef, cpu_f32_reference_forward};
pub use reranker::{
    CpuRerankerRef, RerankBatchResult, RerankScore, RerankerModel, format_rerank_template,
};

#[derive(Debug, Error)]
pub enum ModelError {
    #[error("unsupported architecture: {0}")]
    UnsupportedArch(String),
    #[error("invalid config: {0}")]
    InvalidConfig(String),
    #[error("format error: {0}")]
    Format(#[from] FormatError),
    #[error("cuda error: {0}")]
    Cuda(#[from] CudaError),
    #[error("kv error: {0}")]
    Kv(#[from] KvError),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("missing tensor: {0}")]
    MissingTensor(String),
    #[error("shape mismatch: {0}")]
    ShapeMismatch(String),
    #[error("generation cancelled")]
    Cancelled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelArch {
    LlamaDense,
    QwenMoE,
    Mistral5Hybrid,
    MuseGlimmerHybrid,
    Qwen4Hybrid,
    DeepSeekV4Hybrid,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    pub model_id: String,
    pub arch: ModelArch,
    pub model_family: HfModelFamily,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub moe_intermediate_size: Option<usize>,
    pub num_layers: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub tie_word_embeddings: bool,
    pub attention_bias: bool,
    pub qk_norm: bool,
    pub sliding_window: Option<usize>,
    pub tensor_prefix: String,
    pub num_experts: usize,
    pub top_k: usize,
    pub num_gdp_layers: usize,
    pub num_sparse_mqa_layers: usize,
    pub sparse_top_k: usize,
    pub max_context_len: usize,
    pub weight_dtype: DType,
    pub kv_dtype: DType,
}

impl ModelConfig {
    pub fn from_hf(
        model_id: impl Into<String>,
        hf: &HfModelConfig,
        weight_dtype: DType,
        kv_dtype: DType,
    ) -> Self {
        let arch = if hf.num_local_experts > 0 {
            ModelArch::QwenMoE
        } else {
            ModelArch::LlamaDense
        };
        Self {
            model_id: model_id.into(),
            arch,
            model_family: hf.model_family,
            vocab_size: hf.vocab_size,
            hidden_size: hf.hidden_size,
            intermediate_size: hf.intermediate_size,
            moe_intermediate_size: hf.moe_intermediate_size,
            num_layers: hf.num_hidden_layers,
            num_q_heads: hf.num_attention_heads,
            num_kv_heads: hf.num_key_value_heads,
            head_dim: hf.head_dim,
            rms_norm_eps: hf.rms_norm_eps,
            rope_theta: hf.rope_theta,
            tie_word_embeddings: hf.tie_word_embeddings,
            attention_bias: hf.attention_bias,
            qk_norm: hf.qk_norm,
            sliding_window: hf.sliding_window,
            tensor_prefix: "model.".to_string(),
            num_experts: hf.num_local_experts,
            top_k: hf.num_experts_per_tok,
            num_gdp_layers: 0,
            num_sparse_mqa_layers: 0,
            sparse_top_k: 0,
            max_context_len: hf.max_position_embeddings,
            weight_dtype,
            kv_dtype,
        }
    }

    pub fn from_mistral5(
        model_id: impl Into<String>,
        cfg: &Mistral5Config,
        kv_dtype: DType,
    ) -> Self {
        Self {
            model_id: model_id.into(),
            arch: ModelArch::Mistral5Hybrid,
            model_family: HfModelFamily::Mistral,
            vocab_size: cfg.vocab_size,
            hidden_size: cfg.hidden_size,
            intermediate_size: cfg.feed_forward_length,
            moe_intermediate_size: Some(cfg.expert_feed_forward_length),
            num_layers: cfg.blocks.len(),
            num_q_heads: cfg.attn_head_count,
            num_kv_heads: cfg.attn_head_count_kv,
            head_dim: cfg.attn_head_dim,
            rms_norm_eps: cfg.rms_eps,
            rope_theta: 0.0,
            tie_word_embeddings: false,
            attention_bias: false,
            qk_norm: false,
            sliding_window: None,
            tensor_prefix: "blk.".to_string(),
            num_experts: cfg.expert_count,
            top_k: cfg.expert_used_count,
            num_gdp_layers: cfg.num_gdp_layers(),
            num_sparse_mqa_layers: cfg.num_sdsa_layers(),
            sparse_top_k: cfg.idx_top_k,
            max_context_len: cfg.context_length,
            weight_dtype: DType::MxFp4,
            kv_dtype,
        }
    }

    pub fn from_muse_glimmer(
        model_id: impl Into<String>,
        cfg: &MuseGlimmerConfig,
        kv_dtype: DType,
    ) -> Self {
        Self {
            model_id: model_id.into(),
            arch: ModelArch::MuseGlimmerHybrid,
            model_family: HfModelFamily::Llama,
            vocab_size: cfg.vocab_size,
            hidden_size: cfg.hidden_size,
            intermediate_size: cfg.feed_forward_length,
            moe_intermediate_size: None,
            num_layers: cfg.block_count,
            num_q_heads: cfg.num_q_heads,
            num_kv_heads: cfg.num_kv_heads,
            head_dim: cfg.head_dim,
            rms_norm_eps: cfg.rms_eps,
            rope_theta: cfg.rope_theta_swa,
            tie_word_embeddings: false,
            attention_bias: false,
            qk_norm: true,
            sliding_window: Some(cfg.sliding_window),
            tensor_prefix: "blk.".to_string(),
            num_experts: 0,
            top_k: 0,
            num_gdp_layers: 0,
            num_sparse_mqa_layers: 0,
            sparse_top_k: 0,
            max_context_len: cfg.context_length,
            weight_dtype: DType::NvFp4,
            kv_dtype,
        }
    }

    pub fn from_qwen4(model_id: impl Into<String>, cfg: &Qwen4Config, kv_dtype: DType) -> Self {
        Self {
            model_id: model_id.into(),
            arch: ModelArch::Qwen4Hybrid,
            model_family: HfModelFamily::Qwen3,
            vocab_size: cfg.vocab_size,
            hidden_size: cfg.hidden_size,
            intermediate_size: cfg.shared_ff_size,
            moe_intermediate_size: Some(cfg.expert_ff_size),
            num_layers: cfg.num_layers,
            num_q_heads: cfg.qsa_q_heads,
            num_kv_heads: cfg.qsa_kv_heads,
            head_dim: cfg.qsa_head_dim,
            rms_norm_eps: cfg.rms_eps,
            rope_theta: cfg.rope_theta,
            tie_word_embeddings: false,
            attention_bias: false,
            qk_norm: true,
            sliding_window: None,
            tensor_prefix: "blk.".to_string(),
            num_experts: cfg.num_experts,
            top_k: cfg.top_k,
            num_gdp_layers: cfg.num_gdn_layers(),
            num_sparse_mqa_layers: cfg.num_qsa_layers(),
            sparse_top_k: cfg.qsa_idx_top_k,
            max_context_len: cfg.context_length,
            weight_dtype: DType::NvFp4,
            kv_dtype,
        }
    }

    pub fn from_deepseek_v4(
        model_id: impl Into<String>,
        meta: &DeepSeek41GgufMeta,
        max_context_len: usize,
        kv_dtype: DType,
    ) -> Self {
        let num_sparse_mqa_layers = meta.compress_ratios.iter().filter(|&&r| r > 0).count();
        let shared_ff = meta.num_shared_experts.max(1) * meta.moe_intermediate_size;
        Self {
            model_id: model_id.into(),
            arch: ModelArch::DeepSeekV4Hybrid,
            model_family: HfModelFamily::Llama,
            vocab_size: meta.vocab_size,
            hidden_size: meta.hidden_size,
            intermediate_size: shared_ff,
            moe_intermediate_size: Some(meta.moe_intermediate_size),
            num_layers: meta.num_layers,
            num_q_heads: meta.num_attention_heads,
            num_kv_heads: meta.num_kv_heads,
            head_dim: meta.head_dim,
            rms_norm_eps: meta.rms_norm_eps,
            rope_theta: meta.yarn.rope_theta,
            tie_word_embeddings: false,
            attention_bias: false,
            qk_norm: true,
            sliding_window: Some(meta.sliding_window),
            tensor_prefix: "blk.".to_string(),
            num_experts: meta.num_experts,
            top_k: meta.num_experts_per_tok,
            num_gdp_layers: 0,
            num_sparse_mqa_layers,
            sparse_top_k: meta.indexer_topk,
            max_context_len,
            weight_dtype: DType::Q8_0,
            kv_dtype,
        }
    }

    pub fn with_tensor_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.tensor_prefix = prefix.into();
        self
    }

    pub fn detect_tensor_prefix(st: &SafetensorsModel) -> Result<String, ModelError> {
        if st.get("model.embed_tokens.weight").is_some() {
            Ok("model.".to_string())
        } else if st.get("model.language_model.embed_tokens.weight").is_some() {
            Ok("model.language_model.".to_string())
        } else if st.get("embed_tokens.weight").is_some() {
            Ok(String::new())
        } else {
            Err(ModelError::MissingTensor(
                "embed_tokens.weight under model. or model.language_model.".to_string(),
            ))
        }
    }

    pub fn infer_from_safetensors(
        model_id: impl Into<String>,
        st: &SafetensorsModel,
        kv_dtype: DType,
    ) -> Result<Self, ModelError> {
        let prefix = Self::detect_tensor_prefix(st)?;
        let embed_name = format!("{prefix}embed_tokens.weight");
        let embed = st
            .get(&embed_name)
            .ok_or_else(|| ModelError::MissingTensor(embed_name.clone()))?;
        if embed.desc.shape.len() != 2 {
            return Err(ModelError::ShapeMismatch(format!(
                "{embed_name} expected rank 2, got {:?}",
                embed.desc.shape
            )));
        }
        let vocab_size = embed.desc.shape[0];
        let hidden_size = embed.desc.shape[1];
        let weight_dtype = embed.desc.dtype;

        let mut num_layers = 0usize;
        while st
            .get(&format!(
                "{prefix}layers.{num_layers}.input_layernorm.weight"
            ))
            .is_some()
        {
            num_layers += 1;
        }
        if num_layers == 0 {
            return Err(ModelError::InvalidConfig(
                "no transformer layers found in safetensors".to_string(),
            ));
        }

        let q_name = format!("{prefix}layers.0.self_attn.q_proj.weight");
        let k_name = format!("{prefix}layers.0.self_attn.k_proj.weight");
        let gate_name = format!("{prefix}layers.0.mlp.gate_proj.weight");
        let q_desc = st
            .get(&q_name)
            .ok_or_else(|| ModelError::MissingTensor(q_name.clone()))?;
        let k_desc = st
            .get(&k_name)
            .ok_or_else(|| ModelError::MissingTensor(k_name.clone()))?;
        let gate_desc = st
            .get(&gate_name)
            .ok_or_else(|| ModelError::MissingTensor(gate_name.clone()))?;

        let q_dim = q_desc.desc.shape[0];
        let kv_dim = k_desc.desc.shape[0];
        let intermediate_size = gate_desc.desc.shape[0];

        let q_norm_name = format!("{prefix}layers.0.self_attn.q_norm.weight");
        let qk_norm = st.get(&q_norm_name).is_some();
        let head_dim = if let Some(qn) = st.get(&q_norm_name) {
            qn.desc.shape[0]
        } else if q_dim.is_multiple_of(128) && kv_dim.is_multiple_of(128) {
            128
        } else if q_dim.is_multiple_of(64) && kv_dim.is_multiple_of(64) {
            64
        } else {
            let mut a = q_dim;
            let mut b = kv_dim;
            while b != 0 {
                let t = a % b;
                a = b;
                b = t;
            }
            a.clamp(1, 128)
        };
        if head_dim == 0 || !q_dim.is_multiple_of(head_dim) || !kv_dim.is_multiple_of(head_dim) {
            return Err(ModelError::InvalidConfig(format!(
                "cannot infer GQA heads for q_dim={q_dim} kv_dim={kv_dim} head_dim={head_dim}"
            )));
        }
        let num_q_heads = q_dim / head_dim;
        let num_kv_heads = kv_dim / head_dim;
        let attention_bias = st
            .get(&format!("{prefix}layers.0.self_attn.q_proj.bias"))
            .is_some();
        let tie_word_embeddings = st.get("lm_head.weight").is_none()
            && st.get(&format!("{prefix}lm_head.weight")).is_none();

        let (model_family, rms_norm_eps, rope_theta) = if qk_norm {
            let theta = if prefix == "model.language_model." {
                5_000_000.0
            } else {
                1_000_000.0
            };
            (HfModelFamily::Qwen3, 1e-6, theta)
        } else if attention_bias {
            (HfModelFamily::Qwen2, 1e-6, 1_000_000.0)
        } else {
            (HfModelFamily::Llama, 1e-5, 500_000.0)
        };

        Ok(Self {
            model_id: model_id.into(),
            arch: ModelArch::LlamaDense,
            model_family,
            vocab_size,
            hidden_size,
            intermediate_size,
            moe_intermediate_size: None,
            num_layers,
            num_q_heads,
            num_kv_heads,
            head_dim,
            rms_norm_eps,
            rope_theta,
            tie_word_embeddings,
            attention_bias,
            qk_norm,
            sliding_window: None,
            tensor_prefix: prefix,
            num_experts: 0,
            top_k: 0,
            num_gdp_layers: 0,
            num_sparse_mqa_layers: 0,
            sparse_top_k: 0,
            max_context_len: 32_768,
            weight_dtype,
            kv_dtype,
        })
    }

    pub fn load_for_path(
        path: impl AsRef<Path>,
        st: &SafetensorsModel,
        kv_dtype: DType,
    ) -> Result<Self, ModelError> {
        let path = path.as_ref();
        let model_id = path
            .file_stem()
            .or_else(|| path.file_name())
            .and_then(|s| s.to_str())
            .unwrap_or("caldera-model")
            .to_string();
        let cfg_path = if path.is_dir() {
            path.join("config.json")
        } else {
            path.parent()
                .map(|p| p.join("config.json"))
                .unwrap_or_else(|| Path::new("config.json").to_path_buf())
        };
        let prefix = Self::detect_tensor_prefix(st)?;
        let weight_dtype = st
            .get(&format!("{prefix}layers.0.self_attn.q_proj.weight"))
            .or_else(|| st.get(&format!("{prefix}embed_tokens.weight")))
            .map(|t| t.desc.dtype)
            .unwrap_or(DType::Bf16);
        if cfg_path.is_file() {
            let hf = HfModelConfig::from_file(&cfg_path)?;
            let mut cfg = Self::from_hf(model_id, &hf, weight_dtype, kv_dtype);
            cfg.tensor_prefix = prefix.clone();
            if st.get("lm_head.weight").is_none()
                && st.get(&format!("{prefix}lm_head.weight")).is_none()
            {
                cfg.tie_word_embeddings = true;
            }
            if st
                .get(&format!("{prefix}layers.0.self_attn.q_norm.weight"))
                .is_none()
            {
                cfg.qk_norm = false;
            }
            if st
                .get(&format!("{prefix}layers.0.self_attn.q_proj.bias"))
                .is_none()
            {
                cfg.attention_bias = false;
            }
            Ok(cfg)
        } else {
            Self::infer_from_safetensors(model_id, st, kv_dtype)
        }
    }

    pub fn q_dim(&self) -> usize {
        self.num_q_heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.num_kv_heads * self.head_dim
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerTapKind {
    Residual,
    RouterLogits,
    TopkIds,
    SparseAttentionScores,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CapturedLayerOutput {
    pub layer_idx: u32,
    pub hidden_state: Vec<f32>,
    pub router_logits: Option<Vec<f32>>,
    pub topk_ids: Option<Vec<u32>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CapturedTrace {
    pub model_id: String,
    pub prompt_tokens: Vec<u32>,
    pub hidden_size: u32,
    pub vocab_size: u32,
    pub layers: Vec<CapturedLayerOutput>,
    pub final_logits: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct ForwardOutput {
    pub logits: Vec<f32>,
    pub layers: Vec<CapturedLayerOutput>,
}

pub trait Model: Send + Sync {
    fn config(&self) -> &ModelConfig;
    fn estimated_cold_weights_bytes(&self) -> u64;
    fn estimated_kv_bytes_per_token(&self) -> usize;
}
