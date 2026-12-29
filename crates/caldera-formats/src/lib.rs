#![forbid(unsafe_code)]

pub mod abl4;
pub mod arch_registry;
pub mod basalt;
pub mod basalt_tok;
pub mod dspark_gguf;
pub mod exl3;
pub mod expert_layout;
pub mod gguf;
pub mod hf_config;
pub mod lora;
pub mod packing;
pub mod safetensors;
pub mod weight_format;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum FormatError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("invalid format: {0}")]
    Invalid(String),
    #[error("unsupported dtype: {0}")]
    UnsupportedDType(String),
}

pub use abl4::{
    ABL4_MAGIC, ABL4_MAX_LAYERS, ABL4_MAX_RANK, Abl4File, Abl4Header, Abl4Layer, Abl4Site, Abl4Spec,
};
pub use arch_registry::{
    ArchDescriptor, ArchFamily, AttentionKind, BasaltArchRegistry, DefaultKvSlotHint,
    PosEncodingKind, RecurrentKind,
};
pub use basalt::{
    BASALT_FILE_HEADER_BYTES, BASALT_HEADER_BYTES, BASALT_MAGIC, BASALT_MAX_SECTIONS,
    BASALT_PART_ENTRY_BYTES, BASALT_SECTION_ALIGN, BASALT_SECTION_ENTRY_BYTES, BASALT_TENSOR_ALIGN,
    BASALT_TYPE_IQ4_NL, BASALT_TYPE_STQ_P1_BASE, BASALT_TYPE_STQ_P1_MAX, BASALT_TYPE_STQ_P1_N64,
    BasaltDiskSlice, BasaltFile, BasaltFileHeader, BasaltMeta, BasaltPartEntry, BasaltSection,
    BasaltTensorMeta, BasaltTokenizerAssets, ExpertLayoutEntry, ExpertLocation, ExpertsLayout,
    MISTRAL5_CHUNKS_PER_LAYER, MISTRAL5_EXPERT_BLOB_BYTES, MISTRAL5_EXPERT_LAYERS,
    MISTRAL5_EXPERTS_PER_CHUNK, MISTRAL5_EXPERTS_PER_LAYER, MISTRAL5_LAYER_BYTES,
    MISTRAL5_TOTAL_CHUNKS, Mistral5PackMeta, Mistral5VisionPackMeta, MuseGlimmerDFlashPackMeta,
    MuseGlimmerPackMeta, MuseGlimmerVisionPackMeta, Qwen4DFlash2Meta, Qwen4DFlash2Tensor,
    Qwen4DenseI8Tensor, Qwen4DenseIndexEntry, Qwen4HcFp8Tensor, Qwen4HeadI8Meta, Qwen4PackMeta,
    Sha256, basalt_type_id_to_dtype, basalt_type_id_to_weight_format, e8m0_to_f32, fp8_e4m3_to_f32,
    parse_qwen4_dense_index, sha256, sha256_reader, stq_pair1_n,
};
pub use basalt_tok::BasaltTokenizerBundle;
pub use dspark_gguf::{
    DSPARK_BLOCK_SIZE, DSPARK_DEFAULT_TARGET_LAYERS, DSPARK_EXPERT_COUNT, DSPARK_EXPERT_USED_COUNT,
    DSPARK_MARKOV_DIM, DSPARK_STAGE_COUNT, DSparkGgufFormat, DSparkGgufMeta, DSparkTensorBinding,
    DSparkVisionConfig, is_dspark_gguf,
};
pub use exl3::{
    DS41_EXL3_SIDECAR_TYPE_ID, DSPARK_EXL3_ENTRY_BYTES, DSPARK_EXL3_HEADER_BYTES,
    DSPARK_EXL3_MAGIC, DSPARK_EXL3_VERSION, DSparkExl3Entry, DSparkExl3File, DSparkExl3Header,
    EXL3_BLOB_ALIGN_BYTES, EXL3_CODEBOOK_MUL1, EXL3_HALF_BASE, EXL3_MIRROR_ENTRY_BYTES,
    EXL3_MIRROR_HEADER_BYTES, EXL3_MIRROR_MAGIC, EXL3_PACK_ENTRY_BYTES, EXL3_PACK_FLAG_K2,
    EXL3_PACK_HEADER_BYTES, EXL3_PACK_MAGIC, EXL3_PACK_VERSION, EXL3_RECORD_HEADER_BYTES,
    EXL3_RECORD_MAGIC, EXL3_TYPE_BASE, EXL3_TYPE_MAX, EXL3_TYPE_MIN, Exl3ExpertLayout,
    Exl3ExpertMirrorFile, Exl3MatLayout, Exl3MirrorFormat, Exl3PackEntry, Exl3PackFile,
    Exl3PackHeader, Exl3RateClass, Exl3RecordHeader, Exl3SidecarConfig, exl3_align256,
    exl3_expert_layout, exl3_k2_from_type, exl3_mat_layout_k2, exl3_record_bytes,
    exl3_trellis_bytes_k2, exl3_type_for_k2, is_valid_exl3_mul1_k2, parse_expert_rank_bytes,
    read_expert_rank_bin, read_expert_rank_bin_checked,
};
pub use expert_layout::{ExpertLayoutTable, ExpertSlotSpec, LayerExpertLayout, RateBucket};
pub use gguf::{
    DeepSeek41EngramBatch, DeepSeek41EngramHistoryEntry, DeepSeek41EngramReadStats,
    DeepSeek41EngramReader, DeepSeek41GgufMeta, DeepSeek41YarnParams, ENGRAM_HOT_MAGIC, GgufArray,
    GgufFile, GgufHeader, GgufQwen4ExpMeta, GgufQwen4ExpPleMeta, GgufTensorMeta, GgufTokenizerMeta,
    GgufValue, GgufValueType, engram_geometry_fingerprint, ggml_weight_format_byte_len,
    parse_ggml_dtype, parse_ggml_weight_format,
};
pub use hf_config::{HfModelConfig, HfModelFamily};
pub use lora::{DenseLoraFile, DenseLoraLayer, DenseLoraTarget};
pub use packing::{
    ChunkPackPlan, ChunkPackPlanner, ChunkPackStrategy, ChunkSummary, DEFAULT_TENSOR_ALIGN_BYTES,
    HOST_REGISTER_CHUNK_BYTES, HOST_VMM_CHUNK_BYTES, PackGroup, PackItem, PackedGroupPlacement,
    PackedPlacement,
};
pub use safetensors::{
    SafetensorsFile, SafetensorsIndex, SafetensorsModel, ShardTensorRef, TensorDesc,
};
pub use weight_format::{
    BASALT_TYPE_EXL3, BASALT_TYPE_FP8_BLOCK128, BASALT_TYPE_FP8_E4M3, BASALT_TYPE_NVFP4_BASALT,
    BASALT_TYPE_NVFP4_GGML, BASALT_TYPE_NVFP4_PLANES, BASALT_TYPE_Q4_K, BASALT_TYPE_Q5_K,
    BASALT_TYPE_Q6_K, BASALT_TYPE_TQ1_0, WeightFormat, exl3_tile_bytes, exl3_tile_bytes_k2,
    stq_pair1_tile_bytes,
};
