pub mod abl4;
pub mod basalt;
pub mod gguf;
pub mod hf_config;
pub mod lora;
pub mod packing;
pub mod safetensors;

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
    Sha256, basalt_type_id_to_dtype, e8m0_to_f32, fp8_e4m3_to_f32, parse_qwen4_dense_index, sha256,
    sha256_reader, stq_pair1_n,
};
pub use gguf::{GgufArray, GgufFile, GgufHeader, GgufValue, GgufValueType, parse_ggml_dtype};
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
