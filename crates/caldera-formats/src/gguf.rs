use crate::{
    FormatError, HfModelConfig, HfModelFamily, SafetensorsIndex, TensorDesc, WeightFormat,
    e8m0_to_f32, fp8_e4m3_to_f32,
};
use caldera_hal::DType;
use caldera_io::SharedUringDiskFallback;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread::{self, JoinHandle};

const MAX_STRING_BYTES: u64 = 64 << 20;
const MAX_ARRAY_LEN: u64 = 16_777_216;
const MAX_ARRAY_DEPTH: usize = 16;
const MAX_TENSOR_DIMS: u32 = 8;
const MAX_KV_COUNT: u64 = 1_048_576;
const MAX_TENSOR_COUNT: u64 = 1_048_576;
const DEFAULT_GGUF_ALIGNMENT: u64 = 32;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufHeader {
    pub version: u32,
    pub tensor_count: u64,
    pub kv_count: u64,
}

impl GgufHeader {
    pub fn read_from(mut r: impl Read + Seek) -> Result<Self, FormatError> {
        r.seek(SeekFrom::Start(0))?;
        Self::read_from_current(&mut r)
    }

    fn read_from_current<R: Read>(r: &mut R) -> Result<Self, FormatError> {
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        if &magic != b"GGUF" {
            return Err(FormatError::Invalid("missing GGUF magic".into()));
        }
        let version = read_u32(r)?;
        if !(2..=3).contains(&version) {
            return Err(FormatError::Invalid(format!(
                "unsupported GGUF version {version}"
            )));
        }
        let tensor_count = read_u64(r)?;
        let kv_count = read_u64(r)?;
        if tensor_count > MAX_TENSOR_COUNT {
            return Err(FormatError::Invalid(format!(
                "GGUF tensor_count {tensor_count} exceeds limit {MAX_TENSOR_COUNT}"
            )));
        }
        if kv_count > MAX_KV_COUNT {
            return Err(FormatError::Invalid(format!(
                "GGUF kv_count {kv_count} exceeds limit {MAX_KV_COUNT}"
            )));
        }
        Ok(Self {
            version,
            tensor_count,
            kv_count,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u32)]
pub enum GgufValueType {
    U8 = 0,
    I8 = 1,
    U16 = 2,
    I16 = 3,
    U32 = 4,
    I32 = 5,
    F32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    U64 = 10,
    I64 = 11,
    F64 = 12,
}

impl GgufValueType {
    pub fn from_u32(v: u32) -> Result<Self, FormatError> {
        match v {
            0 => Ok(Self::U8),
            1 => Ok(Self::I8),
            2 => Ok(Self::U16),
            3 => Ok(Self::I16),
            4 => Ok(Self::U32),
            5 => Ok(Self::I32),
            6 => Ok(Self::F32),
            7 => Ok(Self::Bool),
            8 => Ok(Self::String),
            9 => Ok(Self::Array),
            10 => Ok(Self::U64),
            11 => Ok(Self::I64),
            12 => Ok(Self::F64),
            other => Err(FormatError::Invalid(format!(
                "unknown GGUF metadata value type {other}"
            ))),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GgufArray {
    pub elem_type: GgufValueType,
    pub values: Vec<GgufValue>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(GgufArray),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufValue {
    pub fn value_type(&self) -> GgufValueType {
        match self {
            Self::U8(_) => GgufValueType::U8,
            Self::I8(_) => GgufValueType::I8,
            Self::U16(_) => GgufValueType::U16,
            Self::I16(_) => GgufValueType::I16,
            Self::U32(_) => GgufValueType::U32,
            Self::I32(_) => GgufValueType::I32,
            Self::F32(_) => GgufValueType::F32,
            Self::Bool(_) => GgufValueType::Bool,
            Self::String(_) => GgufValueType::String,
            Self::Array(_) => GgufValueType::Array,
            Self::U64(_) => GgufValueType::U64,
            Self::I64(_) => GgufValueType::I64,
            Self::F64(_) => GgufValueType::F64,
        }
    }

    pub fn as_u8(&self) -> Option<u8> {
        match *self {
            Self::U8(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_i8(&self) -> Option<i8> {
        match *self {
            Self::I8(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_u16(&self) -> Option<u16> {
        match *self {
            Self::U16(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_i16(&self) -> Option<i16> {
        match *self {
            Self::I16(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_u32(&self) -> Option<u32> {
        match *self {
            Self::U32(v) => Some(v),
            Self::U16(v) => Some(u32::from(v)),
            Self::U8(v) => Some(u32::from(v)),
            _ => None,
        }
    }

    pub fn as_i32(&self) -> Option<i32> {
        match *self {
            Self::I32(v) => Some(v),
            Self::I16(v) => Some(i32::from(v)),
            Self::I8(v) => Some(i32::from(v)),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U64(v) => Some(v),
            Self::U32(v) => Some(u64::from(v)),
            Self::U16(v) => Some(u64::from(v)),
            Self::U8(v) => Some(u64::from(v)),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            Self::I64(v) => Some(v),
            Self::I32(v) => Some(i64::from(v)),
            Self::I16(v) => Some(i64::from(v)),
            Self::I8(v) => Some(i64::from(v)),
            _ => None,
        }
    }

    pub fn as_usize(&self) -> Option<usize> {
        self.as_u64().and_then(|v| usize::try_from(v).ok())
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Self::F64(v) => Some(v),
            Self::F32(v) => Some(f64::from(v)),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&GgufArray> {
        match self {
            Self::Array(a) => Some(a),
            _ => None,
        }
    }
}

fn ggml_type_name(id: u32) -> &'static str {
    match id {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        6 => "Q5_0",
        7 => "Q5_1",
        8 => "Q8_0",
        9 => "Q8_1",
        10 => "Q2_K",
        11 => "Q3_K",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        15 => "Q8_K",
        16 => "IQ2_XXS",
        17 => "IQ2_XS",
        18 => "IQ3_XXS",
        19 => "IQ1_S",
        20 => "IQ4_NL",
        21 => "IQ3_S",
        22 => "IQ2_S",
        23 => "IQ4_XS",
        24 => "I8",
        25 => "I16",
        26 => "I32",
        27 => "I64",
        28 => "F64",
        29 => "IQ1_M",
        30 => "BF16",
        34 => "TQ1_0",
        35 => "TQ2_0",
        39 => "MXFP4",
        40 => "NVFP4",
        41 => "Q1_0",
        42 => "Q2_0",
        43 => "F8_E4M3",
        46 => "MXFP8",
        143 => "PTQ1_0",
        _ => "UNKNOWN",
    }
}

pub fn parse_ggml_dtype(raw: u32) -> Result<DType, FormatError> {
    match raw {
        0 => Ok(DType::F32),
        1 => Ok(DType::F16),
        8 => Ok(DType::Q8_0),
        30 => Ok(DType::Bf16),
        39 => Ok(DType::MxFp4),
        40 => Ok(DType::NvFp4),
        43 => Ok(DType::Fp8E4m3),
        46 => Ok(DType::MxFp8),
        other => Err(FormatError::UnsupportedDType(format!(
            "GGML {} (type_id={other}) is not supported in v0",
            ggml_type_name(other)
        ))),
    }
}

pub fn parse_ggml_weight_format(raw: u32) -> Result<WeightFormat, FormatError> {
    WeightFormat::from_ggml_type_id(raw)
}

pub fn ggml_weight_format_byte_len(wf: WeightFormat, dims: &[usize]) -> Result<u64, FormatError> {
    wf.checked_tensor_bytes(dims)
}

fn parse_gguf_tensor_format(raw: u32) -> Result<(WeightFormat, DType), FormatError> {
    match raw {
        0 => Ok((WeightFormat::F32, DType::F32)),
        1 => Ok((WeightFormat::F16, DType::F16)),
        8 => Ok((WeightFormat::Q8_0, DType::Q8_0)),
        12 => Ok((WeightFormat::Q4K, DType::Q8_0)),
        13 => Ok((WeightFormat::Q5K, DType::Q8_0)),
        14 => Ok((WeightFormat::Q6K, DType::Q8_0)),
        20 => Ok((WeightFormat::Iq4Nl, DType::Q8_0)),
        24 => Ok((WeightFormat::Fp8E4m3, DType::Fp8E4m3)),
        25 => Ok((WeightFormat::F16, DType::F16)),
        26 | 27 => Ok((WeightFormat::F32, DType::F32)),
        30 => Ok((WeightFormat::Bf16, DType::Bf16)),
        39 => Ok((WeightFormat::MxFp4, DType::MxFp4)),
        40 => Ok((WeightFormat::NvFp4, DType::NvFp4)),
        43 => Ok((WeightFormat::Fp8E4m3, DType::Fp8E4m3)),
        46 => Ok((WeightFormat::MxFp8, DType::MxFp8)),
        other => Err(FormatError::UnsupportedDType(format!(
            "GGML {} (type_id={other}) is not supported",
            ggml_type_name(other)
        ))),
    }
}

fn gguf_raw_tensor_byte_len(
    ggml_type: u32,
    wf: WeightFormat,
    dims: &[usize],
) -> Result<u64, FormatError> {
    if ggml_type == 27 {
        if dims.is_empty() || dims.contains(&0) {
            return Err(FormatError::Invalid("invalid I64 tensor dimensions".into()));
        }
        let mut elems = 1u64;
        for &d in dims {
            elems = elems
                .checked_mul(d as u64)
                .ok_or_else(|| FormatError::Invalid("I64 tensor shape overflow".into()))?;
        }
        return elems
            .checked_mul(8)
            .ok_or_else(|| FormatError::Invalid("I64 tensor byte overflow".into()));
    }
    ggml_weight_format_byte_len(wf, dims)
}

fn read_u8<R: Read>(r: &mut R) -> Result<u8, FormatError> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

fn read_u16<R: Read>(r: &mut R) -> Result<u16, FormatError> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32, FormatError> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> Result<u64, FormatError> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn consume_rem(rem: &mut u64, n: u64) -> Result<(), FormatError> {
    if *rem < n {
        return Err(FormatError::Invalid(
            "GGUF metadata extends past remaining file length".into(),
        ));
    }
    *rem -= n;
    Ok(())
}

fn min_value_wire_bytes(vtype: GgufValueType) -> u64 {
    match vtype {
        GgufValueType::U8 | GgufValueType::I8 | GgufValueType::Bool => 1,
        GgufValueType::U16 | GgufValueType::I16 => 2,
        GgufValueType::U32 | GgufValueType::I32 | GgufValueType::F32 => 4,
        GgufValueType::U64 | GgufValueType::I64 | GgufValueType::F64 | GgufValueType::String => 8,
        GgufValueType::Array => 12,
    }
}

fn read_string_bounded<R: Read>(r: &mut R, rem: &mut u64) -> Result<String, FormatError> {
    consume_rem(rem, 8)?;
    let len = read_u64(r)?;
    if len > MAX_STRING_BYTES || len > *rem {
        return Err(FormatError::Invalid(format!(
            "GGUF string length {len} exceeds bounds (remaining {})",
            *rem
        )));
    }
    *rem -= len;
    let len_usize = usize::try_from(len)
        .map_err(|_| FormatError::Invalid("GGUF string length overflows usize".into()))?;
    let mut buf = vec![0u8; len_usize];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf)
        .map_err(|e| FormatError::Invalid(format!("invalid UTF-8 in GGUF string: {e}")))
}

fn read_value_bounded<R: Read>(
    r: &mut R,
    rem: &mut u64,
    vtype: GgufValueType,
    depth: usize,
) -> Result<GgufValue, FormatError> {
    match vtype {
        GgufValueType::U8 => {
            consume_rem(rem, 1)?;
            Ok(GgufValue::U8(read_u8(r)?))
        }
        GgufValueType::I8 => {
            consume_rem(rem, 1)?;
            Ok(GgufValue::I8(read_u8(r)? as i8))
        }
        GgufValueType::U16 => {
            consume_rem(rem, 2)?;
            Ok(GgufValue::U16(read_u16(r)?))
        }
        GgufValueType::I16 => {
            consume_rem(rem, 2)?;
            Ok(GgufValue::I16(read_u16(r)? as i16))
        }
        GgufValueType::U32 => {
            consume_rem(rem, 4)?;
            Ok(GgufValue::U32(read_u32(r)?))
        }
        GgufValueType::I32 => {
            consume_rem(rem, 4)?;
            Ok(GgufValue::I32(read_u32(r)? as i32))
        }
        GgufValueType::F32 => {
            consume_rem(rem, 4)?;
            Ok(GgufValue::F32(f32::from_bits(read_u32(r)?)))
        }
        GgufValueType::Bool => {
            consume_rem(rem, 1)?;
            match read_u8(r)? {
                0 => Ok(GgufValue::Bool(false)),
                1 => Ok(GgufValue::Bool(true)),
                other => Err(FormatError::Invalid(format!(
                    "invalid GGUF bool byte {other}"
                ))),
            }
        }
        GgufValueType::String => Ok(GgufValue::String(read_string_bounded(r, rem)?)),
        GgufValueType::Array => {
            if depth >= MAX_ARRAY_DEPTH {
                return Err(FormatError::Invalid(
                    "GGUF nested array depth exceeded".into(),
                ));
            }
            consume_rem(rem, 12)?;
            let elem_type = GgufValueType::from_u32(read_u32(r)?)?;
            let count = read_u64(r)?;
            let min_elem = min_value_wire_bytes(elem_type);
            let min_total = count
                .checked_mul(min_elem)
                .ok_or_else(|| FormatError::Invalid("GGUF array byte length overflow".into()))?;
            if count > MAX_ARRAY_LEN || min_total > *rem {
                return Err(FormatError::Invalid(format!(
                    "GGUF array length {count} exceeds bounds (remaining {})",
                    *rem
                )));
            }
            let cap = usize::try_from(count).unwrap_or(4096).min(4096);
            let mut values = Vec::with_capacity(cap);
            for _ in 0..count {
                values.push(read_value_bounded(r, rem, elem_type, depth + 1)?);
            }
            Ok(GgufValue::Array(GgufArray { elem_type, values }))
        }
        GgufValueType::U64 => {
            consume_rem(rem, 8)?;
            Ok(GgufValue::U64(read_u64(r)?))
        }
        GgufValueType::I64 => {
            consume_rem(rem, 8)?;
            Ok(GgufValue::I64(read_u64(r)? as i64))
        }
        GgufValueType::F64 => {
            consume_rem(rem, 8)?;
            Ok(GgufValue::F64(f64::from_bits(read_u64(r)?)))
        }
    }
}

fn align_up(offset: u64, alignment: u64) -> Result<u64, FormatError> {
    let rem = offset % alignment;
    if rem == 0 {
        Ok(offset)
    } else {
        offset
            .checked_add(alignment - rem)
            .ok_or_else(|| FormatError::Invalid("GGUF data_offset alignment overflow".into()))
    }
}

struct RawGgufTensor {
    name: String,
    shape: Vec<usize>,
    dtype: DType,
    weight_format: WeightFormat,
    ggml_type: u32,
    rel_offset: u64,
    byte_len: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GgufTensorMeta {
    pub name: String,
    pub dtype: DType,
    pub weight_format: WeightFormat,
    pub ggml_type: u32,
    pub shape: Vec<usize>,
    pub file_offset: u64,
    pub byte_len: u64,
    #[serde(default)]
    pub shard_index: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GgufQwen4ExpPleMeta {
    pub layers: Vec<usize>,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub conv_kernel: usize,
    pub embedding_length_per_layer_input: usize,
    pub layer_multipliers: Vec<u64>,
    pub head_offsets: Vec<u64>,
    pub head_vocab_sizes: Vec<u64>,
    pub eos_token_id: u32,
    pub image_token_id: Option<u32>,
}

impl GgufQwen4ExpPleMeta {
    pub fn total_heads(&self) -> usize {
        self.ngram_size.saturating_sub(1) * self.heads_per_ngram
    }

    pub fn min_table_rows(&self) -> u64 {
        self.head_offsets
            .iter()
            .zip(self.head_vocab_sizes.iter())
            .map(|(&off, &sz)| off.saturating_add(sz))
            .max()
            .unwrap_or(0)
    }

    pub fn embd_token_id(&self) -> u32 {
        self.image_token_id
            .filter(|&id| id != 0)
            .unwrap_or(self.eos_token_id)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GgufQwen4ExpMeta {
    pub architecture: String,
    pub embedding_length: usize,
    pub block_count: usize,
    pub nextn_predict_layers: usize,
    pub vocab_size: usize,
    pub context_length: usize,
    pub rms_norm_eps: f64,
    pub rope_freq_base: f64,
    pub rope_dimension_count: usize,
    pub rope_dimension_sections: [usize; 4],
    pub hyper_connection_count: usize,
    pub hyper_connection_low_rank: usize,
    pub expert_count: usize,
    pub expert_used_count: usize,
    pub expert_feed_forward_length: usize,
    pub expert_shared_feed_forward_length: usize,
    pub feed_forward_length: Option<usize>,
    pub ssm_conv_kernel: usize,
    pub ssm_inner_size: usize,
    pub ssm_state_size: usize,
    pub ssm_time_step_rank: usize,
    pub ssm_group_count: usize,
    pub attention_head_count: usize,
    pub attention_head_count_kv: usize,
    pub attention_key_length: usize,
    pub attention_value_length: usize,
    pub attention_compress_ratios: Vec<usize>,
    pub full_attention_interval: usize,
    pub recurrent_layers: Vec<bool>,
    pub indexer_head_count: usize,
    pub indexer_key_length: usize,
    pub indexer_top_k: usize,
    pub indexer_kpool: usize,
    pub ple: Option<GgufQwen4ExpPleMeta>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GgufTokenizerMeta {
    pub model: String,
    pub pre: Option<String>,
    pub tokens: Vec<String>,
    pub scores: Vec<f32>,
    pub token_type: Vec<i32>,
    pub merges: Vec<String>,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    pub unk_token_id: Option<u32>,
    pub pad_token_id: Option<u32>,
    pub add_bos_token: Option<bool>,
    pub add_eos_token: Option<bool>,
    pub add_space_prefix: Option<bool>,
    pub chat_template: Option<String>,
    pub architecture: Option<String>,
    pub name: Option<String>,
}

fn value_as_nonneg_u64(v: &GgufValue) -> Option<u64> {
    v.as_u64()
        .or_else(|| v.as_i64().and_then(|i| u64::try_from(i).ok()))
}

fn value_as_nonneg_usize(v: &GgufValue) -> Option<usize> {
    value_as_nonneg_u64(v).and_then(|u| usize::try_from(u).ok())
}

fn parse_gguf_shard_filename(path: &Path) -> Option<(PathBuf, String, usize, usize, usize)> {
    let fname = path.file_name()?.to_str()?;
    let stem = fname.strip_suffix(".gguf")?;
    let (left, count_str) = stem.rsplit_once("-of-")?;
    let (prefix, idx_str) = left.rsplit_once('-')?;
    if prefix.is_empty()
        || idx_str.is_empty()
        || count_str.is_empty()
        || !idx_str.bytes().all(|b| b.is_ascii_digit())
        || !count_str.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    const MAX_GGUF_SHARDS: usize = 4096;
    let idx = idx_str.parse::<usize>().ok()?;
    let count = count_str.parse::<usize>().ok()?;
    if !(2..=MAX_GGUF_SHARDS).contains(&count) || idx == 0 || idx > count {
        return None;
    }
    let dir = path.parent().map(Path::to_path_buf).unwrap_or_default();
    Some((dir, prefix.to_string(), idx, count, count_str.len()))
}

fn build_shard_paths(dir: &Path, prefix: &str, count: usize, width: usize) -> Vec<PathBuf> {
    (1..=count)
        .map(|i| dir.join(format!("{prefix}-{i:0width$}-of-{count:0width$}.gguf")))
        .collect()
}

#[derive(Debug, Clone)]
pub struct GgufFile {
    pub path: Option<PathBuf>,
    pub shard_paths: Vec<PathBuf>,
    pub header: GgufHeader,
    pub alignment: u64,
    pub data_offset: u64,
    pub metadata: BTreeMap<String, GgufValue>,
    pub tensors: BTreeMap<String, TensorDesc>,
    pub tensor_meta: BTreeMap<String, GgufTensorMeta>,
    pub tensor_order: Vec<String>,
}

impl GgufFile {
    pub fn open_single(path: impl AsRef<Path>) -> Result<Self, FormatError> {
        let p = path.as_ref().to_path_buf();
        let f = File::open(&p)?;
        let mut r = BufReader::with_capacity(1 << 20, f);
        let mut parsed = Self::read_from(&mut r)?;
        parsed.path = Some(p.clone());
        parsed.shard_paths = vec![p];
        Ok(parsed)
    }

    pub fn open_shards(paths: &[PathBuf]) -> Result<Self, FormatError> {
        if paths.is_empty() {
            return Err(FormatError::Invalid("no GGUF shard paths provided".into()));
        }
        let shard_count = paths.len();
        for (idx, shard_path) in paths.iter().enumerate() {
            if !shard_path.is_file() {
                return Err(FormatError::Invalid(format!(
                    "missing GGUF shard {}/{}: {}",
                    idx + 1,
                    shard_count,
                    shard_path.display()
                )));
            }
        }
        let mut merged = Self::open_single(&paths[0])?;
        if let Some(split_no) = merged.meta("split.no").and_then(value_as_nonneg_usize)
            && split_no != 0
        {
            return Err(FormatError::Invalid(format!(
                "GGUF shard 0 reports split.no={split_no}, expected 0"
            )));
        }
        if let Some(split_cnt) = merged.meta("split.count").and_then(value_as_nonneg_usize)
            && split_cnt != shard_count
        {
            return Err(FormatError::Invalid(format!(
                "GGUF shard 0 reports split.count={split_cnt}, expected {shard_count}"
            )));
        }
        let mut expected_total_tensors = merged
            .meta("split.tensors.count")
            .and_then(value_as_nonneg_u64);

        for (shard_idx, shard_path) in paths.iter().enumerate().skip(1) {
            let shard = Self::open_single(shard_path)?;
            if let Some(split_no) = shard.meta("split.no").and_then(value_as_nonneg_usize)
                && split_no != shard_idx
            {
                return Err(FormatError::Invalid(format!(
                    "GGUF shard {shard_idx} reports split.no={split_no}, expected {shard_idx}"
                )));
            }
            if let Some(split_cnt) = shard.meta("split.count").and_then(value_as_nonneg_usize)
                && split_cnt != shard_count
            {
                return Err(FormatError::Invalid(format!(
                    "GGUF shard {shard_idx} reports split.count={split_cnt}, expected {shard_count}"
                )));
            }
            if let Some(sc) = shard
                .meta("split.tensors.count")
                .and_then(value_as_nonneg_u64)
            {
                if let Some(prev) = expected_total_tensors {
                    if prev != sc {
                        return Err(FormatError::Invalid(format!(
                            "GGUF shard {shard_idx} split.tensors.count={sc} disagrees with shard 0 ({prev})"
                        )));
                    }
                } else {
                    expected_total_tensors = Some(sc);
                }
            }
            for name in shard.tensor_order {
                let desc =
                    shard.tensors.get(&name).cloned().ok_or_else(|| {
                        FormatError::Invalid(format!("missing tensor desc {name}"))
                    })?;
                let mut meta =
                    shard.tensor_meta.get(&name).cloned().ok_or_else(|| {
                        FormatError::Invalid(format!("missing tensor meta {name}"))
                    })?;
                meta.shard_index = shard_idx;
                if merged.tensors.insert(name.clone(), desc).is_some() {
                    return Err(FormatError::Invalid(format!(
                        "duplicate GGUF tensor name across shards: {name}"
                    )));
                }
                merged.tensor_meta.insert(name.clone(), meta);
                merged.tensor_order.push(name);
            }
        }

        let total_tensors = merged.tensors.len() as u64;
        if let Some(expected) = expected_total_tensors
            && total_tensors != expected
        {
            return Err(FormatError::Invalid(format!(
                "GGUF sharded tensor count mismatch: loaded {total_tensors}, split.tensors.count={expected}"
            )));
        }
        merged.header.tensor_count = total_tensors;
        merged.path = Some(paths[0].clone());
        merged.shard_paths = paths.to_vec();
        Ok(merged)
    }

    pub fn open_sharded(path: impl AsRef<Path>) -> Result<Self, FormatError> {
        let p = path.as_ref();
        if let Some((dir, prefix, idx, count, width)) = parse_gguf_shard_filename(p) {
            if p.is_file() {
                let single = Self::open_single(p)?;
                if let Some(sc) = single.meta("split.count").and_then(value_as_nonneg_usize)
                    && sc != count
                {
                    return Err(FormatError::Invalid(format!(
                        "GGUF split.count={sc} does not match filename shard count {count}"
                    )));
                }
                if let Some(sn) = single.meta("split.no").and_then(value_as_nonneg_usize)
                    && sn.checked_add(1) != Some(idx)
                {
                    return Err(FormatError::Invalid(format!(
                        "GGUF split.no={sn} does not match filename shard index {idx}"
                    )));
                }
            }
            let shard_paths = build_shard_paths(&dir, &prefix, count, width);
            return Self::open_shards(&shard_paths);
        }
        let single = Self::open_single(p)?;
        if let Some(sc) = single.meta("split.count").and_then(value_as_nonneg_usize)
            && sc > 1
        {
            return Err(FormatError::Invalid(format!(
                "GGUF split.count={sc} requires *-XXXXX-of-YYYYY.gguf shard naming"
            )));
        }
        Ok(single)
    }

    pub fn open(path: impl AsRef<Path>) -> Result<Self, FormatError> {
        let p = path.as_ref();
        let single = Self::open_single(p)?;
        let split_count = single.meta("split.count").and_then(value_as_nonneg_usize);
        let fname_split = parse_gguf_shard_filename(p);
        if let Some(sc) = split_count
            && sc > 1
        {
            let Some((dir, prefix, idx, count, width)) = fname_split else {
                return Err(FormatError::Invalid(format!(
                    "GGUF split.count={sc} requires *-XXXXX-of-YYYYY.gguf shard naming"
                )));
            };
            if sc != count {
                return Err(FormatError::Invalid(format!(
                    "GGUF split.count={sc} does not match filename shard count {count}"
                )));
            }
            if let Some(sn) = single.meta("split.no").and_then(value_as_nonneg_usize)
                && sn.checked_add(1) != Some(idx)
            {
                return Err(FormatError::Invalid(format!(
                    "GGUF split.no={sn} does not match filename shard index {idx}"
                )));
            }
            let shard_paths = build_shard_paths(&dir, &prefix, count, width);
            return Self::open_shards(&shard_paths);
        }
        if let Some((dir, prefix, _idx, count, width)) = fname_split {
            let shard_paths = build_shard_paths(&dir, &prefix, count, width);
            if shard_paths.iter().any(|sp| sp != p && sp.is_file()) {
                return Self::open_shards(&shard_paths);
            }
        }
        Ok(single)
    }

    pub fn read_from<R: Read + Seek>(r: &mut R) -> Result<Self, FormatError> {
        let file_len = r.seek(SeekFrom::End(0))?;
        if file_len < 24 {
            return Err(FormatError::Invalid(
                "GGUF file shorter than 24-byte header".into(),
            ));
        }
        r.seek(SeekFrom::Start(0))?;
        let header = GgufHeader::read_from_current(r)?;
        let mut rem = file_len - 24;

        if header.kv_count > rem / 13 {
            return Err(FormatError::Invalid(format!(
                "GGUF kv_count {} exceeds remaining file length {rem}",
                header.kv_count
            )));
        }

        let mut metadata = BTreeMap::new();
        for _ in 0..header.kv_count {
            let key = read_string_bounded(r, &mut rem)?;
            consume_rem(&mut rem, 4)?;
            let vtype = GgufValueType::from_u32(read_u32(r)?)?;
            let val = read_value_bounded(r, &mut rem, vtype, 0)?;
            metadata.insert(key, val);
        }

        let alignment = match metadata.get("general.alignment") {
            Some(v) => {
                let a = v.as_u64().ok_or_else(|| {
                    FormatError::Invalid("general.alignment must be unsigned".into())
                })?;
                if a == 0 || !a.is_power_of_two() {
                    return Err(FormatError::Invalid(format!(
                        "general.alignment must be a power of two, got {a}"
                    )));
                }
                a
            }
            None => DEFAULT_GGUF_ALIGNMENT,
        };

        if header.tensor_count > rem / 32 {
            return Err(FormatError::Invalid(format!(
                "GGUF tensor_count {} exceeds remaining file length {rem}",
                header.tensor_count
            )));
        }

        let mut raw_tensors = Vec::with_capacity(header.tensor_count.min(4096) as usize);
        for _ in 0..header.tensor_count {
            let name = read_string_bounded(r, &mut rem)?;
            consume_rem(&mut rem, 4)?;
            let n_dims = read_u32(r)?;
            if n_dims == 0 || n_dims > MAX_TENSOR_DIMS {
                return Err(FormatError::Invalid(format!(
                    "tensor {name} has invalid rank {n_dims}"
                )));
            }
            consume_rem(&mut rem, (n_dims as u64) * 8 + 12)?;
            let mut shape = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                let d = read_u64(r)?;
                let d_usize = usize::try_from(d).map_err(|_| {
                    FormatError::Invalid(format!("tensor {name} dim {d} overflows usize"))
                })?;
                if d_usize == 0 {
                    return Err(FormatError::Invalid(format!(
                        "tensor {name} has zero-sized dimension"
                    )));
                }
                shape.push(d_usize);
            }
            let raw_type = read_u32(r)?;
            let (weight_format, dtype) = parse_gguf_tensor_format(raw_type)?;
            let rel_offset = read_u64(r)?;
            let byte_len = gguf_raw_tensor_byte_len(raw_type, weight_format, &shape)?;
            raw_tensors.push(RawGgufTensor {
                name,
                shape,
                dtype,
                weight_format,
                ggml_type: raw_type,
                rel_offset,
                byte_len,
            });
        }

        let pos = r.stream_position()?;
        let data_offset = align_up(pos, alignment)?;
        if data_offset > file_len && !raw_tensors.is_empty() {
            return Err(FormatError::Invalid(
                "GGUF data_offset exceeds file length".into(),
            ));
        }

        let mut tensors = BTreeMap::new();
        let mut tensor_meta = BTreeMap::new();
        let mut tensor_order = Vec::with_capacity(raw_tensors.len());
        for t in raw_tensors {
            let file_offset = data_offset
                .checked_add(t.rel_offset)
                .ok_or_else(|| FormatError::Invalid(format!("offset overflow for {}", t.name)))?;
            let abs_end = file_offset.checked_add(t.byte_len).ok_or_else(|| {
                FormatError::Invalid(format!("end offset overflow for {}", t.name))
            })?;
            if abs_end > file_len {
                return Err(FormatError::Invalid(format!(
                    "GGUF tensor {} spans [{}..{}] beyond file size {}",
                    t.name, file_offset, abs_end, file_len
                )));
            }
            if tensors
                .insert(
                    t.name.clone(),
                    TensorDesc {
                        name: t.name.clone(),
                        dtype: t.dtype,
                        shape: t.shape.clone(),
                        file_offset,
                        byte_len: t.byte_len,
                    },
                )
                .is_some()
            {
                return Err(FormatError::Invalid(format!(
                    "duplicate GGUF tensor name: {}",
                    t.name
                )));
            }
            tensor_meta.insert(
                t.name.clone(),
                GgufTensorMeta {
                    name: t.name.clone(),
                    dtype: t.dtype,
                    weight_format: t.weight_format,
                    ggml_type: t.ggml_type,
                    shape: t.shape,
                    file_offset,
                    byte_len: t.byte_len,
                    shard_index: 0,
                },
            );
            tensor_order.push(t.name);
        }

        Ok(Self {
            path: None,
            shard_paths: Vec::new(),
            header,
            alignment,
            data_offset,
            metadata,
            tensors,
            tensor_meta,
            tensor_order,
        })
    }

    pub fn meta(&self, key: &str) -> Option<&GgufValue> {
        self.metadata.get(key)
    }

    pub fn meta_str(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).and_then(GgufValue::as_str)
    }

    pub fn meta_u32(&self, key: &str) -> Option<u32> {
        self.metadata.get(key).and_then(GgufValue::as_u32)
    }

    pub fn meta_u64(&self, key: &str) -> Option<u64> {
        self.metadata.get(key).and_then(GgufValue::as_u64)
    }

    pub fn meta_f32(&self, key: &str) -> Option<f32> {
        self.metadata.get(key).and_then(GgufValue::as_f32)
    }

    pub fn meta_f64(&self, key: &str) -> Option<f64> {
        self.metadata.get(key).and_then(GgufValue::as_f64)
    }

    pub fn meta_bool(&self, key: &str) -> Option<bool> {
        self.metadata.get(key).and_then(GgufValue::as_bool)
    }

    pub fn architecture(&self) -> Option<&str> {
        self.meta_str("general.architecture")
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorDesc> {
        self.tensors.get(name)
    }

    pub fn tensor_meta(&self, name: &str) -> Option<&GgufTensorMeta> {
        self.tensor_meta.get(name)
    }

    pub fn tensor_weight_format(&self, name: &str) -> Option<WeightFormat> {
        self.tensor_meta.get(name).map(|m| m.weight_format)
    }

    pub fn total_tensor_bytes(&self) -> u64 {
        self.tensors.values().map(|t| t.byte_len).sum()
    }

    pub fn shard_count(&self) -> usize {
        self.shard_paths.len().max(usize::from(self.path.is_some()))
    }

    pub fn tensor_file_location(&self, name: &str) -> Result<(&Path, u64, u64), FormatError> {
        let meta = self
            .tensor_meta
            .get(name)
            .ok_or_else(|| FormatError::Invalid(format!("tensor not found: {name}")))?;
        let shard_path = self
            .shard_paths
            .get(meta.shard_index)
            .map(PathBuf::as_path)
            .or(if meta.shard_index == 0 {
                self.path.as_deref()
            } else {
                None
            })
            .ok_or_else(|| {
                FormatError::Invalid(format!(
                    "GGUF shard {} path unavailable for tensor {name}",
                    meta.shard_index
                ))
            })?;
        Ok((shard_path, meta.file_offset, meta.byte_len))
    }

    pub fn tensor_expert_slice_location(
        &self,
        name: &str,
        expert_idx: usize,
    ) -> Result<(&Path, u64, u64), FormatError> {
        let meta = self
            .tensor_meta
            .get(name)
            .ok_or_else(|| FormatError::Invalid(format!("tensor not found: {name}")))?;
        if meta.shape.len() != 3 {
            return Err(FormatError::Invalid(format!(
                "GGUF expert tensor {name} expected rank 3, got {:?}",
                meta.shape
            )));
        }
        let n_experts = meta.shape[2];
        if expert_idx >= n_experts {
            return Err(FormatError::Invalid(format!(
                "expert_idx {expert_idx} out of bounds for {name} (experts={n_experts})"
            )));
        }
        let (path, base_offset, total_len) = self.tensor_file_location(name)?;
        let expert_bytes =
            ggml_weight_format_byte_len(meta.weight_format, &[meta.shape[0], meta.shape[1]])?;
        let rel = (expert_idx as u64)
            .checked_mul(expert_bytes)
            .ok_or_else(|| FormatError::Invalid("expert slice offset overflow".into()))?;
        let end = rel
            .checked_add(expert_bytes)
            .ok_or_else(|| FormatError::Invalid("expert slice end overflow".into()))?;
        if end > total_len {
            return Err(FormatError::Invalid(format!(
                "expert slice [{rel}..{end}] exceeds tensor {name} byte_len {total_len}"
            )));
        }
        let abs_offset = base_offset
            .checked_add(rel)
            .ok_or_else(|| FormatError::Invalid("expert slice file offset overflow".into()))?;
        Ok((path, abs_offset, expert_bytes))
    }

    pub fn read_tensor_bytes(&self, name: &str) -> Result<Vec<u8>, FormatError> {
        let meta = self
            .tensor_meta
            .get(name)
            .ok_or_else(|| FormatError::Invalid(format!("tensor not found: {name}")))?;
        let (path, file_offset, byte_len) = self.tensor_file_location(name)?;
        let expected_len =
            gguf_raw_tensor_byte_len(meta.ggml_type, meta.weight_format, &meta.shape)?;
        if expected_len != byte_len {
            return Err(FormatError::Invalid(format!(
                "GGUF tensor {name} byte_len {byte_len} does not match format {:?} expectation {expected_len}",
                meta.weight_format
            )));
        }
        let alloc_len = usize::try_from(expected_len)
            .map_err(|_| FormatError::Invalid(format!("tensor {name} byte_len overflows usize")))?;
        let mut f = File::open(path)?;
        f.seek(SeekFrom::Start(file_offset))?;
        let mut out = vec![0u8; alloc_len];
        f.read_exact(&mut out)?;
        Ok(out)
    }

    pub fn extract_tokenizer_meta(&self) -> Result<GgufTokenizerMeta, FormatError> {
        let tokens_arr = self
            .meta("tokenizer.ggml.tokens")
            .and_then(GgufValue::as_array)
            .ok_or_else(|| FormatError::Invalid("missing tokenizer.ggml.tokens in GGUF".into()))?;
        if tokens_arr.values.is_empty() {
            return Err(FormatError::Invalid(
                "tokenizer.ggml.tokens is empty in GGUF".into(),
            ));
        }
        let mut tokens = Vec::with_capacity(tokens_arr.values.len());
        for v in &tokens_arr.values {
            let s = v.as_str().ok_or_else(|| {
                FormatError::Invalid("non-string entry in tokenizer.ggml.tokens".into())
            })?;
            tokens.push(s.to_string());
        }

        let mut scores = Vec::new();
        if let Some(arr) = self
            .meta("tokenizer.ggml.scores")
            .and_then(GgufValue::as_array)
        {
            scores.reserve(arr.values.len());
            for v in &arr.values {
                let f = v.as_f64().ok_or_else(|| {
                    FormatError::Invalid("non-float entry in tokenizer.ggml.scores".into())
                })?;
                scores.push(f as f32);
            }
        }

        let mut token_type = Vec::new();
        if let Some(arr) = self
            .meta("tokenizer.ggml.token_type")
            .and_then(GgufValue::as_array)
        {
            token_type.reserve(arr.values.len());
            for v in &arr.values {
                let t = v
                    .as_i32()
                    .or_else(|| v.as_u32().map(|u| u as i32))
                    .ok_or_else(|| {
                        FormatError::Invalid(
                            "non-integer entry in tokenizer.ggml.token_type".into(),
                        )
                    })?;
                token_type.push(t);
            }
        }

        let mut merges = Vec::new();
        if let Some(arr) = self
            .meta("tokenizer.ggml.merges")
            .and_then(GgufValue::as_array)
        {
            merges.reserve(arr.values.len());
            for v in &arr.values {
                let s = v.as_str().ok_or_else(|| {
                    FormatError::Invalid("non-string entry in tokenizer.ggml.merges".into())
                })?;
                merges.push(s.to_string());
            }
        }

        let model = self
            .meta_str("tokenizer.ggml.model")
            .unwrap_or("")
            .to_string();

        Ok(GgufTokenizerMeta {
            model,
            pre: self.meta_str("tokenizer.ggml.pre").map(ToOwned::to_owned),
            tokens,
            scores,
            token_type,
            merges,
            bos_token_id: self.meta_u32("tokenizer.ggml.bos_token_id"),
            eos_token_id: self.meta_u32("tokenizer.ggml.eos_token_id"),
            unk_token_id: self.meta_u32("tokenizer.ggml.unknown_token_id"),
            pad_token_id: self.meta_u32("tokenizer.ggml.padding_token_id"),
            add_bos_token: self.meta_bool("tokenizer.ggml.add_bos_token"),
            add_eos_token: self.meta_bool("tokenizer.ggml.add_eos_token"),
            add_space_prefix: self.meta_bool("tokenizer.ggml.add_space_prefix"),
            chat_template: self
                .meta_str("tokenizer.chat_template")
                .map(ToOwned::to_owned),
            architecture: self.architecture().map(ToOwned::to_owned),
            name: self.meta_str("general.name").map(ToOwned::to_owned),
        })
    }

    pub fn to_hf_config(&self) -> Result<HfModelConfig, FormatError> {
        let arch = self
            .architecture()
            .ok_or_else(|| FormatError::Invalid("missing general.architecture in GGUF".into()))?;
        let family = match arch.to_ascii_lowercase().as_str() {
            "llama" => HfModelFamily::Llama,
            "qwen2" | "qwen2moe" => HfModelFamily::Qwen2,
            "qwen3" | "qwen3moe" | "qwen35" | "qwen35moe" | "qwen3next" => HfModelFamily::Qwen3,
            "mistral" | "mixtral" | "mistral3" => HfModelFamily::Mistral,
            other => {
                return Err(FormatError::Invalid(format!(
                    "unsupported GGUF architecture for HfModelConfig: {other}"
                )));
            }
        };
        let req_usize = |suffix: &str| -> Result<usize, FormatError> {
            let key = format!("{arch}.{suffix}");
            self.meta(&key)
                .and_then(value_as_nonneg_usize)
                .ok_or_else(|| FormatError::Invalid(format!("missing GGUF key {key}")))
        };
        let opt_usize = |suffix: &str| -> Option<usize> {
            let key = format!("{arch}.{suffix}");
            self.meta(&key).and_then(|v| {
                value_as_nonneg_usize(v).or_else(|| {
                    v.as_array()
                        .and_then(|a| a.values.iter().find_map(value_as_nonneg_usize))
                })
            })
        };

        let hidden_size = req_usize("embedding_length")?;
        let num_hidden_layers = req_usize("block_count")?;
        let num_attention_heads = req_usize("attention.head_count")?;
        let num_key_value_heads =
            opt_usize("attention.head_count_kv").unwrap_or(num_attention_heads);
        if hidden_size == 0
            || num_hidden_layers == 0
            || num_attention_heads == 0
            || num_key_value_heads == 0
            || !num_attention_heads.is_multiple_of(num_key_value_heads)
        {
            return Err(FormatError::Invalid(
                "invalid attention dimensions in GGUF metadata".into(),
            ));
        }
        let head_dim =
            opt_usize("attention.key_length").unwrap_or(hidden_size / num_attention_heads);
        let intermediate_size = opt_usize("feed_forward_length")
            .or_else(|| opt_usize("expert_feed_forward_length"))
            .ok_or_else(|| FormatError::Invalid(format!("missing {arch}.feed_forward_length")))?;
        let moe_intermediate_size = opt_usize("expert_feed_forward_length");
        let vocab_size = opt_usize("vocab_size")
            .or_else(|| {
                self.meta("tokenizer.ggml.tokens")
                    .and_then(GgufValue::as_array)
                    .map(|a| a.values.len())
            })
            .ok_or_else(|| FormatError::Invalid("missing vocab_size in GGUF".into()))?;
        let max_position_embeddings = opt_usize("context_length").unwrap_or(4096);
        let rms_norm_eps = self
            .meta(&format!("{arch}.attention.layer_norm_rms_epsilon"))
            .and_then(GgufValue::as_f64)
            .unwrap_or(1e-5);
        let rope_theta = self
            .meta(&format!("{arch}.rope.freq_base"))
            .and_then(GgufValue::as_f64)
            .unwrap_or(10_000.0);
        let num_local_experts = opt_usize("expert_count").unwrap_or(0);
        let num_experts_per_tok = opt_usize("expert_used_count").unwrap_or(0);
        let tie_word_embeddings = !self.tensors.contains_key("output.weight");

        let has_blk0 = self.tensors.contains_key("blk.0.attn_q.weight");
        let attention_bias = if has_blk0 {
            self.tensors.contains_key("blk.0.attn_q.bias")
        } else {
            matches!(family, HfModelFamily::Qwen2)
        };
        let qk_norm = if has_blk0 {
            self.tensors.contains_key("blk.0.attn_q_norm.weight")
                && self.tensors.contains_key("blk.0.attn_k_norm.weight")
        } else {
            matches!(family, HfModelFamily::Qwen3)
        };

        Ok(HfModelConfig {
            model_family: family,
            model_type: arch.to_string(),
            architectures: vec![arch.to_string()],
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
            sliding_window: opt_usize("attention.sliding_window"),
            attention_bias,
            qk_norm,
        })
    }

    pub fn parse_qwen4exp_meta(&self) -> Result<GgufQwen4ExpMeta, FormatError> {
        let arch = self
            .architecture()
            .ok_or_else(|| FormatError::Invalid("missing general.architecture in GGUF".into()))?;
        if !arch.eq_ignore_ascii_case("qwen4exp") {
            return Err(FormatError::Invalid(format!(
                "expected qwen4exp architecture, got {arch}"
            )));
        }

        let req_usize = |suffix: &str| -> Result<usize, FormatError> {
            let key = format!("{arch}.{suffix}");
            self.meta(&key)
                .and_then(value_as_nonneg_usize)
                .ok_or_else(|| FormatError::Invalid(format!("missing GGUF key {key}")))
        };
        let opt_usize = |suffix: &str| -> Option<usize> {
            let key = format!("{arch}.{suffix}");
            self.meta(&key).and_then(value_as_nonneg_usize)
        };
        let opt_usize_or_arr = |suffix: &str| -> Result<Option<usize>, FormatError> {
            let key = format!("{arch}.{suffix}");
            let Some(val) = self.meta(&key) else {
                return Ok(None);
            };
            if let Some(u) = value_as_nonneg_usize(val) {
                return Ok(Some(u));
            }
            if let Some(arr) = val.as_array() {
                let mut found = None;
                for item in &arr.values {
                    let u = value_as_nonneg_usize(item).ok_or_else(|| {
                        FormatError::Invalid(format!("non-integer entry in {key}"))
                    })?;
                    if found.is_none() && u > 0 {
                        found = Some(u);
                    }
                }
                return Ok(found.or(Some(0)));
            }
            Err(FormatError::Invalid(format!(
                "invalid integer/array value for {key}"
            )))
        };
        let req_u64_vec = |suffix: &str| -> Result<Vec<u64>, FormatError> {
            let key = format!("{arch}.{suffix}");
            let arr = self
                .meta(&key)
                .and_then(GgufValue::as_array)
                .ok_or_else(|| FormatError::Invalid(format!("missing GGUF array {key}")))?;
            let mut out = Vec::with_capacity(arr.values.len());
            for item in &arr.values {
                out.push(
                    value_as_nonneg_u64(item)
                        .ok_or_else(|| FormatError::Invalid(format!("non-u64 entry in {key}")))?,
                );
            }
            Ok(out)
        };

        let embedding_length = req_usize("embedding_length")?;
        let block_count = req_usize("block_count")?;
        if embedding_length == 0 || block_count == 0 {
            return Err(FormatError::Invalid(
                "qwen4exp embedding_length and block_count must be > 0".into(),
            ));
        }
        let nextn_predict_layers = opt_usize("nextn_predict_layers").unwrap_or(0);
        let total_layers = block_count
            .checked_add(nextn_predict_layers)
            .ok_or_else(|| FormatError::Invalid("qwen4exp layer count overflow".into()))?;

        let vocab_size = opt_usize("vocab_size")
            .or_else(|| {
                self.tensors
                    .get("token_embd.weight")
                    .and_then(|t| t.shape.get(1).copied())
            })
            .or_else(|| {
                self.meta("tokenizer.ggml.tokens")
                    .and_then(GgufValue::as_array)
                    .map(|a| a.values.len())
            })
            .ok_or_else(|| FormatError::Invalid("missing vocab_size in qwen4exp GGUF".into()))?;
        if vocab_size == 0 {
            return Err(FormatError::Invalid(
                "qwen4exp vocab_size must be > 0".into(),
            ));
        }
        let context_length = opt_usize("context_length").unwrap_or(4096);
        if context_length == 0 {
            return Err(FormatError::Invalid(
                "qwen4exp context_length must be > 0".into(),
            ));
        }

        let rms_norm_eps = self
            .meta(&format!("{arch}.attention.layer_norm_rms_epsilon"))
            .and_then(GgufValue::as_f64)
            .ok_or_else(|| {
                FormatError::Invalid(format!(
                    "missing GGUF key {arch}.attention.layer_norm_rms_epsilon"
                ))
            })?;
        if !rms_norm_eps.is_finite() || rms_norm_eps <= 0.0 {
            return Err(FormatError::Invalid(
                "qwen4exp rms_norm_eps must be finite and > 0".into(),
            ));
        }

        let rope_freq_base = self
            .meta(&format!("{arch}.rope.freq_base"))
            .and_then(GgufValue::as_f64)
            .unwrap_or(1_000_000.0);
        if !rope_freq_base.is_finite() || rope_freq_base <= 0.0 {
            return Err(FormatError::Invalid(
                "qwen4exp rope.freq_base must be finite and > 0".into(),
            ));
        }

        let attention_head_count = req_usize("attention.head_count")?;
        let attention_head_count_kv =
            opt_usize("attention.head_count_kv").unwrap_or(attention_head_count);
        if attention_head_count == 0
            || attention_head_count_kv == 0
            || !attention_head_count.is_multiple_of(attention_head_count_kv)
        {
            return Err(FormatError::Invalid(
                "invalid qwen4exp attention head counts".into(),
            ));
        }
        let attention_key_length =
            opt_usize("attention.key_length").unwrap_or(embedding_length / attention_head_count);
        let attention_value_length =
            opt_usize("attention.value_length").unwrap_or(attention_key_length);
        if attention_key_length == 0 || attention_value_length == 0 {
            return Err(FormatError::Invalid(
                "qwen4exp attention key/value length must be > 0".into(),
            ));
        }
        let rope_dimension_count =
            opt_usize("rope.dimension_count").unwrap_or(attention_key_length);

        let mut rope_dimension_sections = [0usize; 4];
        if let Some(val) = self.meta(&format!("{arch}.rope.dimension_sections")) {
            if let Some(arr) = val.as_array() {
                if arr.values.len() > 4 {
                    return Err(FormatError::Invalid(format!(
                        "qwen4exp rope.dimension_sections has {} entries, max 4",
                        arr.values.len()
                    )));
                }
                for (i, item) in arr.values.iter().enumerate() {
                    rope_dimension_sections[i] = value_as_nonneg_usize(item).ok_or_else(|| {
                        FormatError::Invalid(
                            "non-integer in qwen4exp.rope.dimension_sections".into(),
                        )
                    })?;
                }
            } else if let Some(v) = value_as_nonneg_usize(val) {
                rope_dimension_sections.fill(v);
            } else {
                return Err(FormatError::Invalid(
                    "invalid qwen4exp.rope.dimension_sections value".into(),
                ));
            }
        }

        let hyper_connection_count = req_usize("hyper_connection.count")?;
        if hyper_connection_count <= 1 {
            return Err(FormatError::Invalid(format!(
                "{arch}.hyper_connection.count must be > 1, got {hyper_connection_count}"
            )));
        }
        let hyper_connection_low_rank = req_usize("hyper_connection.low_rank")?;
        if hyper_connection_low_rank == 0 {
            return Err(FormatError::Invalid(format!(
                "{arch}.hyper_connection.low_rank must be > 0"
            )));
        }

        let expert_count = opt_usize("expert_count").unwrap_or(0);
        let expert_used_count = opt_usize("expert_used_count").unwrap_or(0);
        if expert_count > 0 && (expert_used_count == 0 || expert_used_count > expert_count) {
            return Err(FormatError::Invalid(format!(
                "invalid qwen4exp MoE routing: expert_count={expert_count}, expert_used_count={expert_used_count}"
            )));
        }
        if expert_count == 0 && expert_used_count > 0 {
            return Err(FormatError::Invalid(
                "qwen4exp expert_used_count > 0 with expert_count == 0".into(),
            ));
        }
        let feed_forward_length = opt_usize_or_arr("feed_forward_length")?;
        let expert_feed_forward_length = match opt_usize_or_arr("expert_feed_forward_length")? {
            Some(v) => v,
            None if expert_count > 0 => feed_forward_length
                .map(|ff| ff / expert_used_count.max(1))
                .unwrap_or(0),
            None => 0,
        };
        if expert_count > 0 && expert_feed_forward_length == 0 {
            return Err(FormatError::Invalid(
                "qwen4exp expert_feed_forward_length must be > 0 for MoE model".into(),
            ));
        }
        let expert_shared_feed_forward_length = opt_usize("expert_shared_feed_forward_length")
            .unwrap_or_else(|| feed_forward_length.unwrap_or(0));

        let ssm_conv_kernel = req_usize("ssm.conv_kernel")?;
        let ssm_inner_size = req_usize("ssm.inner_size")?;
        let ssm_state_size = req_usize("ssm.state_size")?;
        let ssm_time_step_rank = req_usize("ssm.time_step_rank")?;
        let ssm_group_count = req_usize("ssm.group_count")?;
        if ssm_conv_kernel == 0
            || ssm_inner_size == 0
            || ssm_state_size == 0
            || ssm_time_step_rank == 0
            || ssm_group_count == 0
        {
            return Err(FormatError::Invalid(
                "qwen4exp ssm parameters must all be > 0".into(),
            ));
        }

        let indexer_head_count = req_usize("attention.indexer.head_count")?;
        let indexer_key_length = req_usize("attention.indexer.key_length")?;
        let indexer_top_k = req_usize("attention.indexer.top_k")?;
        if indexer_head_count == 0 || indexer_key_length == 0 || indexer_top_k == 0 {
            return Err(FormatError::Invalid(
                "qwen4exp attention.indexer parameters must all be > 0".into(),
            ));
        }

        let full_attention_interval = opt_usize("full_attention_interval").unwrap_or(4);
        if full_attention_interval == 0 {
            return Err(FormatError::Invalid(
                "qwen4exp full_attention_interval must be > 0".into(),
            ));
        }
        let recurrent_layers =
            if let Some(val) = self.meta(&format!("{arch}.attention.recurrent_layers")) {
                if let Some(arr) = val.as_array() {
                    if arr.values.len() < block_count {
                        return Err(FormatError::Invalid(format!(
                            "{arch}.attention.recurrent_layers len {} < block_count {block_count}",
                            arr.values.len()
                        )));
                    }
                    let mut out = Vec::with_capacity(total_layers);
                    for item in arr.values.iter().take(total_layers) {
                        let b = item
                            .as_bool()
                            .or_else(|| value_as_nonneg_u64(item).map(|u| u != 0))
                            .ok_or_else(|| {
                                FormatError::Invalid(
                                    "invalid entry in qwen4exp.attention.recurrent_layers".into(),
                                )
                            })?;
                        out.push(b);
                    }
                    out.resize(total_layers, false);
                    out
                } else if let Some(b) = val.as_bool() {
                    vec![b; total_layers]
                } else {
                    return Err(FormatError::Invalid(
                        "invalid qwen4exp.attention.recurrent_layers value".into(),
                    ));
                }
            } else {
                (0..total_layers)
                    .map(|i| i < block_count && (i + 1) % full_attention_interval != 0)
                    .collect()
            };

        let attention_compress_ratios =
            if let Some(val) = self.meta(&format!("{arch}.attention.compress_ratios")) {
                if let Some(arr) = val.as_array() {
                    if arr.values.len() < block_count {
                        return Err(FormatError::Invalid(format!(
                            "{arch}.attention.compress_ratios len {} < block_count {block_count}",
                            arr.values.len()
                        )));
                    }
                    let mut out = Vec::with_capacity(total_layers);
                    for item in arr.values.iter().take(total_layers) {
                        out.push(value_as_nonneg_usize(item).ok_or_else(|| {
                            FormatError::Invalid(
                                "non-integer in qwen4exp.attention.compress_ratios".into(),
                            )
                        })?);
                    }
                    out.resize(total_layers, 0);
                    out
                } else if let Some(r) = value_as_nonneg_usize(val) {
                    vec![r; total_layers]
                } else {
                    return Err(FormatError::Invalid(
                        "invalid qwen4exp.attention.compress_ratios value".into(),
                    ));
                }
            } else {
                vec![0usize; total_layers]
            };

        let mut indexer_kpool = 0usize;
        for &r in &attention_compress_ratios {
            if r == 0 {
                continue;
            }
            if indexer_kpool != 0 && r != indexer_kpool {
                return Err(FormatError::Invalid(format!(
                    "QSA layers must share one compress ratio, got {indexer_kpool} and {r}"
                )));
            }
            indexer_kpool = r;
        }
        if indexer_kpool == 1 || (indexer_kpool > 0 && !indexer_top_k.is_multiple_of(indexer_kpool))
        {
            return Err(FormatError::Invalid(format!(
                "invalid QSA compress_ratio {indexer_kpool} for indexer.top_k {indexer_top_k}"
            )));
        }

        let ple = if let Some(layers_val) = self.meta(&format!("{arch}.ple.layers")) {
            let layers_arr = layers_val.as_array().ok_or_else(|| {
                FormatError::Invalid(format!("{arch}.ple.layers must be an array"))
            })?;
            if layers_arr.values.is_empty() {
                None
            } else {
                if layers_arr.values.len() != 1 {
                    return Err(FormatError::Invalid(format!(
                        "{arch}.ple.layers lists {} layers, only one PLE layer is supported",
                        layers_arr.values.len()
                    )));
                }
                let mut layers = Vec::with_capacity(layers_arr.values.len());
                for item in &layers_arr.values {
                    let il = value_as_nonneg_usize(item).ok_or_else(|| {
                        FormatError::Invalid(format!("non-integer in {arch}.ple.layers"))
                    })?;
                    if il >= total_layers {
                        return Err(FormatError::Invalid(format!(
                            "PLE layer {il} out of range (total_layers={total_layers})"
                        )));
                    }
                    if !recurrent_layers[il] {
                        return Err(FormatError::Invalid(format!(
                            "PLE layer {il} is not a linear attention layer"
                        )));
                    }
                    layers.push(il);
                }
                let ngram_size = req_usize("ple.ngram_size")?;
                let heads_per_ngram = req_usize("ple.heads_per_ngram")?;
                let conv_kernel = req_usize("ple.conv_kernel")?;
                let embedding_length_per_layer_input =
                    req_usize("embedding_length_per_layer_input")?;
                if ngram_size < 2
                    || heads_per_ngram == 0
                    || conv_kernel == 0
                    || embedding_length_per_layer_input == 0
                {
                    return Err(FormatError::Invalid(
                        "invalid qwen4exp PLE dimensions".into(),
                    ));
                }
                let ple_n_heads = (ngram_size - 1)
                    .checked_mul(heads_per_ngram)
                    .ok_or_else(|| FormatError::Invalid("PLE head count overflow".into()))?;
                let eos_token_id = self
                    .meta(&format!("{arch}.ple.eos_token_id"))
                    .and_then(value_as_nonneg_u64)
                    .and_then(|v| u32::try_from(v).ok())
                    .ok_or_else(|| {
                        FormatError::Invalid(format!("missing GGUF key {arch}.ple.eos_token_id"))
                    })?;
                let image_token_id = self
                    .meta(&format!("{arch}.ple.image_token_id"))
                    .and_then(value_as_nonneg_u64)
                    .and_then(|v| u32::try_from(v).ok());
                let layer_multipliers = req_u64_vec("ple.layer_multipliers")?;
                let head_offsets = req_u64_vec("ple.head_offsets")?;
                let head_vocab_sizes = req_u64_vec("ple.head_vocab_sizes")?;
                if layer_multipliers.len() < ngram_size
                    || head_offsets.len() < ple_n_heads
                    || head_vocab_sizes.len() < ple_n_heads
                {
                    return Err(FormatError::Invalid(
                        "qwen4exp PLE hash arrays shorter than required".into(),
                    ));
                }
                for h in 0..ple_n_heads {
                    if head_vocab_sizes[h] == 0
                        || head_offsets[h] > i32::MAX as u64
                        || head_vocab_sizes[h] > i32::MAX as u64
                        || head_offsets[h].saturating_add(head_vocab_sizes[h]) > i32::MAX as u64
                    {
                        return Err(FormatError::Invalid(format!(
                            "PLE head {h} range does not fit int32 row index"
                        )));
                    }
                }
                for a in 0..ple_n_heads {
                    for b in (a + 1)..ple_n_heads {
                        let a_end = head_offsets[a] + head_vocab_sizes[a];
                        let b_end = head_offsets[b] + head_vocab_sizes[b];
                        if head_offsets[a] < b_end && head_offsets[b] < a_end {
                            return Err(FormatError::Invalid(format!(
                                "PLE heads {a} and {b} have overlapping row ranges"
                            )));
                        }
                    }
                }
                let ple_meta = GgufQwen4ExpPleMeta {
                    layers,
                    ngram_size,
                    heads_per_ngram,
                    conv_kernel,
                    embedding_length_per_layer_input,
                    layer_multipliers,
                    head_offsets,
                    head_vocab_sizes,
                    eos_token_id,
                    image_token_id,
                };
                if let Some(ple_t) = self.tensors.get("per_layer_token_embd.weight")
                    && (ple_t.shape.len() < 2
                        || ple_t.shape[0] != embedding_length_per_layer_input
                        || (ple_t.shape[1] as u64) < ple_meta.min_table_rows())
                {
                    return Err(FormatError::Invalid(format!(
                        "per_layer_token_embd.weight shape {:?} incompatible with PLE metadata",
                        ple_t.shape
                    )));
                }
                if let Some(scale_t) = self.tensors.get("per_layer_token_embd.scale")
                    && scale_t.dtype != DType::F32
                {
                    return Err(FormatError::Invalid(
                        "per_layer_token_embd.scale must be F32".into(),
                    ));
                }
                Some(ple_meta)
            }
        } else {
            None
        };

        Ok(GgufQwen4ExpMeta {
            architecture: arch.to_string(),
            embedding_length,
            block_count,
            nextn_predict_layers,
            vocab_size,
            context_length,
            rms_norm_eps,
            rope_freq_base,
            rope_dimension_count,
            rope_dimension_sections,
            hyper_connection_count,
            hyper_connection_low_rank,
            expert_count,
            expert_used_count,
            expert_feed_forward_length,
            expert_shared_feed_forward_length,
            feed_forward_length,
            ssm_conv_kernel,
            ssm_inner_size,
            ssm_state_size,
            ssm_time_step_rank,
            ssm_group_count,
            attention_head_count,
            attention_head_count_kv,
            attention_key_length,
            attention_value_length,
            attention_compress_ratios,
            full_attention_interval,
            recurrent_layers,
            indexer_head_count,
            indexer_key_length,
            indexer_top_k,
            indexer_kpool,
            ple,
        })
    }

    pub fn parse_deepseek41_meta(&self) -> Result<DeepSeek41GgufMeta, FormatError> {
        DeepSeek41GgufMeta::from_gguf(self)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeepSeek41YarnParams {
    pub rope_theta: f64,
    pub compress_rope_theta: f64,
    pub factor: f64,
    pub beta_fast: f64,
    pub beta_slow: f64,
    pub original_max_position_embeddings: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeepSeek41GgufMeta {
    pub architecture: String,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_nextn_predict_layers: usize,
    pub num_attention_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub q_lora_rank: usize,
    pub o_lora_rank: usize,
    pub o_groups: usize,
    pub sliding_window: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub num_shared_experts: usize,
    pub weights_scale: f64,
    pub norm_topk_prob: bool,
    pub scoring_func: String,
    pub swiglu_limit: f64,
    pub hc_count: usize,
    pub hc_iters: usize,
    pub hc_eps: f64,
    pub rms_norm_eps: f64,
    pub attn_o_fp8: bool,
    pub indexer_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_topk: usize,
    pub candidate_source_layer: Option<usize>,
    pub candidate_topk_blocks: usize,
    pub candidate_block_size: usize,
    pub yarn: DeepSeek41YarnParams,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub compress_ratios: Vec<usize>,
    pub kv_sources: Vec<usize>,
    pub index_sources: Vec<usize>,
    pub engram_layers: Vec<usize>,
    pub engram_rows: Vec<u64>,
    pub engram_heads: usize,
    pub engram_head_dim: usize,
    pub engram_max_ngram_size: usize,
    pub engram_pad_id: u32,
    pub engram_compressed_vocab_size: usize,
    pub engram_encoding: String,
    pub engram_token_map: Vec<u32>,
    pub engram_primes: Vec<u64>,
    pub engram_multipliers: Vec<i64>,
    pub dspark_target_layers: Vec<usize>,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    pub image_token_id: Option<u32>,
}

impl DeepSeek41GgufMeta {
    pub fn hc_mix_dim(&self) -> usize {
        (2 + self.hc_count) * self.hc_count
    }

    pub fn is_kv_source(&self, layer: usize) -> bool {
        self.kv_sources.contains(&layer)
    }

    pub fn is_index_source(&self, layer: usize) -> bool {
        self.index_sources.contains(&layer)
    }

    pub fn engram_slot(&self, layer: usize) -> Option<usize> {
        self.engram_layers.iter().position(|&l| l == layer)
    }

    pub fn kv_source_for_layer(&self, layer: usize) -> Option<usize> {
        if *self.compress_ratios.get(layer)? == 0 {
            return None;
        }
        self.kv_sources
            .iter()
            .copied()
            .filter(|&k| k <= layer)
            .max()
    }

    pub fn index_source_for_layer(&self, layer: usize) -> Option<usize> {
        if *self.compress_ratios.get(layer)? == 0 {
            return None;
        }
        self.index_sources
            .iter()
            .copied()
            .filter(|&k| k <= layer)
            .max()
    }

    pub fn engram_cols(&self) -> usize {
        self.engram_max_ngram_size.saturating_sub(1) * self.engram_heads
    }

    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, FormatError> {
        let arch = gguf
            .architecture()
            .ok_or_else(|| FormatError::Invalid("missing general.architecture in GGUF".into()))?;
        if !arch.eq_ignore_ascii_case("deepseek41") {
            return Err(FormatError::Invalid(format!(
                "expected deepseek41 architecture, got {arch}"
            )));
        }

        let cfg_json: Option<Value> = match gguf.meta_str("deepseek41.config") {
            Some(raw) => Some(serde_json::from_str(raw)?),
            None => None,
        };
        let text_cfg = cfg_json
            .as_ref()
            .and_then(|v| v.get("text_config").or(Some(v)));

        let json_usize = |key: &str| -> Option<usize> {
            text_cfg
                .and_then(|t| t.get(key))
                .or_else(|| cfg_json.as_ref().and_then(|c| c.get(key)))
                .and_then(Value::as_u64)
                .and_then(|u| usize::try_from(u).ok())
        };
        let json_f64 = |key: &str| -> Option<f64> {
            text_cfg
                .and_then(|t| t.get(key))
                .or_else(|| cfg_json.as_ref().and_then(|c| c.get(key)))
                .and_then(Value::as_f64)
                .filter(|v| v.is_finite())
        };
        let json_rope_f64 = |key: &str| -> Option<f64> {
            text_cfg
                .and_then(|t| t.get("rope_scaling"))
                .and_then(|r| r.get(key))
                .and_then(Value::as_f64)
                .filter(|v| v.is_finite())
        };

        let meta_usize_any =
            |keys: &[&str], json_key: Option<&str>| -> Result<usize, FormatError> {
                for &k in keys {
                    if let Some(v) = gguf.meta(k).and_then(value_as_nonneg_usize) {
                        return Ok(v);
                    }
                }
                if let Some(jk) = json_key
                    && let Some(v) = json_usize(jk)
                {
                    return Ok(v);
                }
                Err(FormatError::Invalid(format!(
                    "missing DeepSeek V4.1 metadata key {:?}",
                    keys
                )))
            };

        let meta_i64_any = |keys: &[&str]| -> Option<i64> {
            for &k in keys {
                if let Some(v) = gguf.meta(k) {
                    if let Some(i) = v.as_i64() {
                        return Some(i);
                    }
                    if let Some(u) = v.as_u64()
                        && let Ok(i) = i64::try_from(u)
                    {
                        return Some(i);
                    }
                }
            }
            None
        };

        let meta_f64_any = |keys: &[&str], json_key: Option<&str>| -> Result<f64, FormatError> {
            for &k in keys {
                if let Some(v) = gguf.meta(k) {
                    let f = v
                        .as_f64()
                        .or_else(|| v.as_u64().map(|u| u as f64))
                        .or_else(|| v.as_i64().map(|i| i as f64));
                    if let Some(val) = f
                        && val.is_finite()
                    {
                        return Ok(val);
                    }
                }
            }
            if let Some(jk) = json_key
                && let Some(v) = json_f64(jk)
            {
                return Ok(v);
            }
            Err(FormatError::Invalid(format!(
                "missing DeepSeek V4.1 float metadata key {:?}",
                keys
            )))
        };

        let meta_usize_vec_any =
            |keys: &[&str], json_key: Option<&str>| -> Result<Vec<usize>, FormatError> {
                for &k in keys {
                    if let Some(arr) = gguf.meta(k).and_then(GgufValue::as_array) {
                        let mut out = Vec::with_capacity(arr.values.len());
                        for item in &arr.values {
                            out.push(value_as_nonneg_usize(item).ok_or_else(|| {
                                FormatError::Invalid(format!("non-usize entry in {k}"))
                            })?);
                        }
                        return Ok(out);
                    }
                }
                if let Some(jk) = json_key
                    && let Some(arr) = text_cfg.and_then(|t| t.get(jk)).and_then(Value::as_array)
                {
                    let mut out = Vec::with_capacity(arr.len());
                    for item in arr {
                        let u = item
                            .as_u64()
                            .and_then(|v| usize::try_from(v).ok())
                            .ok_or_else(|| {
                                FormatError::Invalid(format!("non-usize entry in JSON {jk}"))
                            })?;
                        out.push(u);
                    }
                    return Ok(out);
                }
                Err(FormatError::Invalid(format!(
                    "missing DeepSeek V4.1 array metadata key {:?}",
                    keys
                )))
            };

        let read_i64_tensor_or_meta =
            |meta_keys: &[&str], tensor_name: &str| -> Result<Vec<i64>, FormatError> {
                for &k in meta_keys {
                    if let Some(arr) = gguf.meta(k).and_then(GgufValue::as_array) {
                        let mut out = Vec::with_capacity(arr.values.len());
                        for item in &arr.values {
                            let val = item
                                .as_i64()
                                .or_else(|| item.as_u64().and_then(|u| i64::try_from(u).ok()))
                                .ok_or_else(|| {
                                    FormatError::Invalid(format!("non-integer entry in {k}"))
                                })?;
                            out.push(val);
                        }
                        return Ok(out);
                    }
                }
                if let Some(tm) = gguf.tensor_meta(tensor_name) {
                    let raw = gguf.read_tensor_bytes(tensor_name)?;
                    return match tm.ggml_type {
                        26 => Ok(raw
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|&c| i32::from_le_bytes(c) as i64)
                            .collect()),
                        27 => Ok(raw
                            .as_chunks::<8>()
                            .0
                            .iter()
                            .map(|&c| i64::from_le_bytes(c))
                            .collect()),
                        other => Err(FormatError::Invalid(format!(
                            "tensor {tensor_name} expected I32/I64, got ggml_type={other}"
                        ))),
                    };
                }
                Err(FormatError::Invalid(format!(
                    "missing DeepSeek V4.1 array {:?} / tensor {tensor_name}",
                    meta_keys
                )))
            };

        let hidden_size = meta_usize_any(
            &["deepseek41.hidden_size", "deepseek41.embedding_length"],
            Some("hidden_size"),
        )?;
        let num_layers = meta_usize_any(
            &["deepseek41.num_hidden_layers", "deepseek41.block_count"],
            Some("num_hidden_layers"),
        )?;
        let num_nextn_predict_layers = gguf
            .meta("deepseek41.nextn_predict_layers")
            .and_then(value_as_nonneg_usize)
            .or_else(|| json_usize("num_nextn_predict_layers"))
            .unwrap_or(0);
        let num_attention_heads = meta_usize_any(
            &[
                "deepseek41.num_attention_heads",
                "deepseek41.attention.head_count",
            ],
            Some("num_attention_heads"),
        )?;
        let num_kv_heads = gguf
            .meta("deepseek41.attention.head_count_kv")
            .and_then(value_as_nonneg_usize)
            .or_else(|| json_usize("num_key_value_heads"))
            .unwrap_or(1);
        let head_dim = meta_usize_any(
            &["deepseek41.head_dim", "deepseek41.attention.key_length"],
            Some("head_dim"),
        )?;
        let rope_dim = meta_usize_any(
            &[
                "deepseek41.qk_rope_head_dim",
                "deepseek41.rope.dimension_count",
            ],
            Some("qk_rope_head_dim"),
        )?;
        let q_lora_rank = meta_usize_any(
            &["deepseek41.q_lora_rank", "deepseek41.attention.q_lora_rank"],
            Some("q_lora_rank"),
        )?;
        let o_lora_rank = meta_usize_any(
            &[
                "deepseek41.o_lora_rank",
                "deepseek41.attention.output_lora_rank",
            ],
            Some("o_lora_rank"),
        )?;
        let o_groups = meta_usize_any(
            &[
                "deepseek41.o_groups",
                "deepseek41.attention.output_group_count",
            ],
            Some("o_groups"),
        )?;
        let sliding_window = meta_usize_any(
            &[
                "deepseek41.sliding_window",
                "deepseek41.attention.sliding_window",
            ],
            Some("sliding_window"),
        )?;
        let num_experts = meta_usize_any(
            &["deepseek41.n_routed_experts", "deepseek41.expert_count"],
            Some("n_routed_experts"),
        )?;
        let num_experts_per_tok = meta_usize_any(
            &[
                "deepseek41.num_experts_per_tok",
                "deepseek41.expert_used_count",
            ],
            Some("num_experts_per_tok"),
        )?;
        let moe_intermediate_size = meta_usize_any(
            &[
                "deepseek41.moe_intermediate_size",
                "deepseek41.expert_feed_forward_length",
            ],
            Some("moe_intermediate_size"),
        )?;
        let num_shared_experts = meta_usize_any(
            &[
                "deepseek41.n_shared_experts",
                "deepseek41.expert_shared_count",
            ],
            Some("n_shared_experts"),
        )?;
        let weights_scale = meta_f64_any(
            &[
                "deepseek41.routed_scaling_factor",
                "deepseek41.expert_weights_scale",
            ],
            Some("routed_scaling_factor"),
        )?;

        let norm_topk_prob = if let Some(v) = gguf
            .meta("deepseek41.norm_topk_prob")
            .or_else(|| gguf.meta("deepseek41.expert_weights_norm"))
        {
            v.as_bool()
                .or_else(|| value_as_nonneg_u64(v).map(|u| u != 0))
                .ok_or_else(|| FormatError::Invalid("invalid norm_topk_prob value".into()))?
        } else if let Some(b) = text_cfg
            .and_then(|t| t.get("norm_topk_prob"))
            .and_then(Value::as_bool)
        {
            b
        } else {
            return Err(FormatError::Invalid(
                "missing DeepSeek V4.1 norm_topk_prob".into(),
            ));
        };

        let scoring_func = if let Some(s) = gguf
            .meta_str("deepseek41.scoring_func")
            .or_else(|| gguf.meta_str("deepseek41.expert_scoring_func"))
        {
            if s != "sqrtsoftplus" {
                return Err(FormatError::Invalid(format!(
                    "unsupported DeepSeek V4.1 scoring_func {s}"
                )));
            }
            s.to_string()
        } else if let Some(gf) = gguf
            .meta("deepseek41.expert_gating_func")
            .and_then(value_as_nonneg_u64)
        {
            if gf != 4 {
                return Err(FormatError::Invalid(format!(
                    "unsupported DeepSeek V4.1 expert_gating_func {gf}"
                )));
            }
            "sqrtsoftplus".to_string()
        } else {
            return Err(FormatError::Invalid(
                "missing DeepSeek V4.1 scoring_func / expert_gating_func".into(),
            ));
        };

        let swiglu_limit = if let Ok(v) = meta_f64_any(&["deepseek41.swiglu_limit"], None) {
            v
        } else if let Some(arr) = gguf
            .meta("deepseek41.swiglu_clamp_exp")
            .and_then(GgufValue::as_array)
        {
            let first = arr
                .values
                .first()
                .and_then(GgufValue::as_f64)
                .ok_or_else(|| {
                    FormatError::Invalid("empty or non-float deepseek41.swiglu_clamp_exp".into())
                })?;
            for item in &arr.values {
                let v = item.as_f64().ok_or_else(|| {
                    FormatError::Invalid("non-float in deepseek41.swiglu_clamp_exp".into())
                })?;
                if (v - first).abs() > 1e-9 {
                    return Err(FormatError::Invalid(
                        "deepseek41.swiglu_clamp_exp differs across layers".into(),
                    ));
                }
            }
            first
        } else if let Some(v) = json_f64("swiglu_limit") {
            v
        } else {
            return Err(FormatError::Invalid(
                "missing DeepSeek V4.1 swiglu_limit".into(),
            ));
        };

        let hc_count = meta_usize_any(
            &["deepseek41.hc_mult", "deepseek41.hyper_connection.count"],
            Some("hc_mult"),
        )?;
        let hc_iters = meta_usize_any(
            &[
                "deepseek41.hc_sinkhorn_iters",
                "deepseek41.hyper_connection.sinkhorn_iterations",
            ],
            Some("hc_sinkhorn_iters"),
        )?;
        let hc_eps = meta_f64_any(
            &["deepseek41.hc_eps", "deepseek41.hyper_connection.epsilon"],
            Some("hc_eps"),
        )?;
        let rms_norm_eps = meta_f64_any(
            &[
                "deepseek41.rms_norm_eps",
                "deepseek41.attention.layer_norm_rms_epsilon",
            ],
            Some("rms_norm_eps"),
        )?;
        let attn_o_fp8 = gguf
            .meta("deepseek41.attention.output_fp8")
            .and_then(|v| {
                v.as_bool()
                    .or_else(|| value_as_nonneg_u64(v).map(|u| u != 0))
            })
            .unwrap_or(false);

        let indexer_heads = meta_usize_any(
            &[
                "deepseek41.index_n_heads",
                "deepseek41.attention.indexer.head_count",
            ],
            Some("index_n_heads"),
        )?;
        let indexer_head_dim = meta_usize_any(
            &[
                "deepseek41.index_head_dim",
                "deepseek41.attention.indexer.key_length",
            ],
            Some("index_head_dim"),
        )?;
        let indexer_topk = meta_usize_any(
            &[
                "deepseek41.index_topk",
                "deepseek41.attention.indexer.top_k",
            ],
            Some("index_topk"),
        )?;

        let cand_raw = meta_i64_any(&[
            "deepseek41.candidate_source_layer_id",
            "deepseek41.attention.candidate_source_layer_id",
            "deepseek41.attention.indexer.candidate_source_layer",
        ])
        .or_else(|| {
            text_cfg
                .and_then(|t| t.get("candidate_source_layer_id"))
                .and_then(Value::as_i64)
        })
        .unwrap_or(-1);
        let candidate_source_layer = if cand_raw >= 0 {
            Some(usize::try_from(cand_raw).map_err(|_| {
                FormatError::Invalid("candidate_source_layer_id overflows usize".into())
            })?)
        } else {
            None
        };
        let candidate_topk_blocks = meta_usize_any(
            &[
                "deepseek41.candidate_topk_blocks",
                "deepseek41.attention.candidate_topk_blocks",
                "deepseek41.attention.indexer.candidate_top_k_blocks",
            ],
            Some("candidate_topk_blocks"),
        )
        .unwrap_or(0);
        let candidate_block_size = meta_usize_any(
            &[
                "deepseek41.candidate_block_size",
                "deepseek41.attention.candidate_block_size",
                "deepseek41.attention.indexer.candidate_block_size",
            ],
            Some("candidate_block_size"),
        )
        .unwrap_or(0);

        let rope_theta = meta_f64_any(
            &["deepseek41.rope_theta", "deepseek41.rope.freq_base"],
            Some("rope_theta"),
        )?;
        let compress_rope_theta = meta_f64_any(
            &[
                "deepseek41.compress_rope_theta",
                "deepseek41.attention.compress_rope_freq_base",
            ],
            Some("compress_rope_theta"),
        )?;
        let yarn_factor = meta_f64_any(
            &[
                "deepseek41.rope_scaling.factor",
                "deepseek41.rope.scaling.factor",
            ],
            None,
        )
        .or_else(|_| {
            json_rope_f64("factor")
                .ok_or_else(|| FormatError::Invalid("missing DeepSeek V4.1 YaRN factor".into()))
        })?;
        let yarn_beta_fast = meta_f64_any(
            &[
                "deepseek41.rope_scaling.beta_fast",
                "deepseek41.rope.scaling.yarn_beta_fast",
            ],
            None,
        )
        .or_else(|_| {
            json_rope_f64("beta_fast")
                .ok_or_else(|| FormatError::Invalid("missing DeepSeek V4.1 YaRN beta_fast".into()))
        })?;
        let yarn_beta_slow = meta_f64_any(
            &[
                "deepseek41.rope_scaling.beta_slow",
                "deepseek41.rope.scaling.yarn_beta_slow",
            ],
            None,
        )
        .or_else(|_| {
            json_rope_f64("beta_slow")
                .ok_or_else(|| FormatError::Invalid("missing DeepSeek V4.1 YaRN beta_slow".into()))
        })?;
        let orig_ctx_f64 = meta_f64_any(
            &[
                "deepseek41.rope_scaling.original_max_position_embeddings",
                "deepseek41.rope.scaling.original_context_length",
            ],
            None,
        )
        .or_else(|_| {
            json_rope_f64("original_max_position_embeddings").ok_or_else(|| {
                FormatError::Invalid("missing DeepSeek V4.1 YaRN original_context_length".into())
            })
        })?;
        if orig_ctx_f64 <= 0.0 {
            return Err(FormatError::Invalid(
                "DeepSeek V4.1 YaRN original_max_position_embeddings must be > 0".into(),
            ));
        }
        let yarn = DeepSeek41YarnParams {
            rope_theta,
            compress_rope_theta,
            factor: yarn_factor,
            beta_fast: yarn_beta_fast,
            beta_slow: yarn_beta_slow,
            original_max_position_embeddings: orig_ctx_f64 as usize,
        };

        let vocab_size =
            meta_usize_any(&["deepseek41.vocab_size"], Some("vocab_size")).or_else(|_| {
                gguf.tensors
                    .get("token_embd.weight")
                    .and_then(|t| t.shape.get(1).copied())
                    .ok_or_else(|| FormatError::Invalid("missing DeepSeek V4.1 vocab_size".into()))
            })?;
        let max_position_embeddings = meta_usize_any(
            &[
                "deepseek41.max_position_embeddings",
                "deepseek41.context_length",
            ],
            Some("max_position_embeddings"),
        )?;

        let mut compress_ratios = meta_usize_vec_any(
            &[
                "deepseek41.compress_ratios",
                "deepseek41.attention.compress_ratios",
            ],
            Some("compress_ratios"),
        )?;
        if compress_ratios.len() > num_layers {
            compress_ratios.truncate(num_layers);
        }
        if compress_ratios.len() != num_layers {
            return Err(FormatError::Invalid(format!(
                "DeepSeek V4.1 compress_ratios len {} != num_layers {num_layers}",
                compress_ratios.len()
            )));
        }
        for &r in &compress_ratios {
            if r > 2 {
                return Err(FormatError::Invalid(format!(
                    "invalid DeepSeek V4.1 compress ratio {r} (expected 0, 1, or 2)"
                )));
            }
        }

        let kv_sources = meta_usize_vec_any(
            &[
                "deepseek41.kv_source_layer_ids",
                "deepseek41.attention.kv_source_layers",
            ],
            Some("kv_source_layer_ids"),
        )?;
        let index_sources = meta_usize_vec_any(
            &[
                "deepseek41.index_source_layer_ids",
                "deepseek41.attention.indexer.source_layers",
            ],
            Some("index_source_layer_ids"),
        )?;

        let engram_layers = meta_usize_vec_any(
            &["deepseek41.engram.layer_ids", "deepseek41.ple.layers"],
            Some("engram_layer_ids"),
        )?;
        let engram_heads = meta_usize_any(
            &[
                "deepseek41.engram_n_heads",
                "deepseek41.ple.heads_per_ngram",
            ],
            Some("engram_n_heads"),
        )?;
        let engram_head_dim = meta_usize_any(
            &[
                "deepseek41.engram_head_dim",
                "deepseek41.embedding_length_per_layer_input",
            ],
            Some("engram_head_dim"),
        )?;
        let engram_max_ngram_size = meta_usize_any(
            &[
                "deepseek41.engram_max_ngram_size",
                "deepseek41.ple.ngram_size",
            ],
            Some("engram_max_ngram_size"),
        )?;
        let pad_usize = meta_usize_any(
            &[
                "deepseek41.engram.pad_id",
                "deepseek41.engram.pad_token_id",
                "deepseek41.engram_pad_token_id",
            ],
            Some("engram_pad_token_id"),
        )?;
        let mut engram_pad_id = u32::try_from(pad_usize)
            .map_err(|_| FormatError::Invalid("engram_pad_id overflows u32".into()))?;
        let engram_encoding = gguf
            .meta_str("deepseek41.engram.encoding")
            .unwrap_or("e4m3_e8m0_32_row264")
            .to_string();

        let raw_tm =
            read_i64_tensor_or_meta(&["deepseek41.engram.token_map"], "engram_token_map.weight")?;
        if raw_tm.len() != vocab_size {
            return Err(FormatError::Invalid(format!(
                "DeepSeek V4.1 engram_token_map len {} != vocab_size {vocab_size}",
                raw_tm.len()
            )));
        }
        let mut engram_token_map = Vec::with_capacity(raw_tm.len());
        let mut max_cid = 0usize;
        for &v in &raw_tm {
            if v < 0 || v >= i32::MAX as i64 {
                return Err(FormatError::Invalid(format!(
                    "DeepSeek V4.1 compressed token id {v} out of range"
                )));
            }
            let u = v as u32;
            max_cid = max_cid.max((u as usize) + 1);
            engram_token_map.push(u);
        }

        let engram_compressed_vocab_size = meta_usize_any(
            &[
                "deepseek41.engram.compressed_vocab_size",
                "deepseek41.engram_compressed_vocab_size",
            ],
            Some("engram_compressed_vocab_size"),
        )
        .unwrap_or(max_cid);
        if engram_compressed_vocab_size < max_cid {
            return Err(FormatError::Invalid(format!(
                "DeepSeek V4.1 engram_compressed_vocab_size {engram_compressed_vocab_size} < max token_map+1 ({max_cid})"
            )));
        }
        if gguf.meta("deepseek41.attention.kv_source_layers").is_some()
            && gguf.meta("deepseek41.config").is_none()
        {
            let mapped = *engram_token_map
                .get(engram_pad_id as usize)
                .ok_or_else(|| {
                    FormatError::Invalid("PLE engram.pad_token_id out of vocab bounds".into())
                })?;
            engram_pad_id = mapped;
        }

        let raw_primes = read_i64_tensor_or_meta(
            &[
                "deepseek41.engram.primes",
                "deepseek41.ple.head_vocab_sizes",
            ],
            "engram_primes.weight",
        )?;
        let mut engram_primes = Vec::with_capacity(raw_primes.len());
        for &p in &raw_primes {
            if p < 2 {
                return Err(FormatError::Invalid(format!(
                    "DeepSeek V4.1 engram prime {p} must be >= 2"
                )));
            }
            engram_primes.push(p as u64);
        }

        let engram_multipliers = read_i64_tensor_or_meta(
            &[
                "deepseek41.engram.multipliers",
                "deepseek41.ple.layer_multipliers",
            ],
            "engram_multipliers.weight",
        )?;

        if engram_max_ngram_size < 2 || engram_heads == 0 || engram_head_dim == 0 {
            return Err(FormatError::Invalid(
                "invalid DeepSeek V4.1 Engram shape".into(),
            ));
        }
        let nb = (engram_max_ngram_size - 1)
            .checked_mul(engram_heads)
            .ok_or_else(|| FormatError::Invalid("Engram bucket count overflow".into()))?;
        let nel = engram_layers.len();
        let expected_primes = nel
            .checked_mul(nb)
            .ok_or_else(|| FormatError::Invalid("Engram primes count overflow".into()))?;
        let expected_mults = nel
            .checked_mul(engram_max_ngram_size)
            .ok_or_else(|| FormatError::Invalid("Engram multipliers count overflow".into()))?;
        if engram_primes.len() != expected_primes || engram_multipliers.len() != expected_mults {
            return Err(FormatError::Invalid(
                "DeepSeek V4.1 Engram primes/multipliers count mismatch".into(),
            ));
        }

        let checked_prime_sum = |i: usize| -> Result<u64, FormatError> {
            engram_primes[i * nb..(i + 1) * nb]
                .iter()
                .try_fold(0u64, |acc, &p| {
                    acc.checked_add(p).ok_or_else(|| {
                        FormatError::Invalid("DeepSeek V4.1 engram_primes sum overflow".into())
                    })
                })
        };
        let engram_rows: Vec<u64> = if let Ok(rows_usize) = meta_usize_vec_any(
            &["deepseek41.engram.rows", "deepseek41.engram.num_embeddings"],
            Some("engram_num_embeddings"),
        ) {
            rows_usize.into_iter().map(|r| r as u64).collect()
        } else {
            (0..nel)
                .map(checked_prime_sum)
                .collect::<Result<Vec<u64>, _>>()?
        };
        if engram_rows.len() != nel {
            return Err(FormatError::Invalid(
                "DeepSeek V4.1 engram_rows len != engram_layers len".into(),
            ));
        }
        for (i, &expected_row) in engram_rows.iter().enumerate().take(nel) {
            let sum = checked_prime_sum(i)?;
            if sum != expected_row {
                return Err(FormatError::Invalid(format!(
                    "DeepSeek V4.1 engram_primes sum {sum} != engram_rows[{i}] {expected_row}"
                )));
            }
        }

        let dspark_target_layers =
            meta_usize_vec_any(&[], Some("dspark_target_layer_ids")).unwrap_or_default();
        let bos_token_id = gguf.meta_u32("tokenizer.ggml.bos_token_id");
        let eos_token_id = gguf.meta_u32("tokenizer.ggml.eos_token_id");
        let image_token_id = cfg_json
            .as_ref()
            .and_then(|c| c.get("image_token_id"))
            .and_then(Value::as_u64)
            .and_then(|u| u32::try_from(u).ok());

        if num_layers == 0
            || hidden_size == 0
            || num_attention_heads == 0
            || num_kv_heads == 0
            || num_shared_experts != 1
            || hc_count == 0
            || hc_iters == 0
            || head_dim <= rope_dim
            || o_groups == 0
            || !(num_attention_heads * head_dim).is_multiple_of(o_groups)
        {
            return Err(FormatError::Invalid(
                "invalid DeepSeek V4.1 geometry invariants".into(),
            ));
        }

        let out = Self {
            architecture: arch.to_string(),
            hidden_size,
            num_layers,
            num_nextn_predict_layers,
            num_attention_heads,
            num_kv_heads,
            head_dim,
            rope_dim,
            q_lora_rank,
            o_lora_rank,
            o_groups,
            sliding_window,
            num_experts,
            num_experts_per_tok,
            moe_intermediate_size,
            num_shared_experts,
            weights_scale,
            norm_topk_prob,
            scoring_func,
            swiglu_limit,
            hc_count,
            hc_iters,
            hc_eps,
            rms_norm_eps,
            attn_o_fp8,
            indexer_heads,
            indexer_head_dim,
            indexer_topk,
            candidate_source_layer,
            candidate_topk_blocks,
            candidate_block_size,
            yarn,
            vocab_size,
            max_position_embeddings,
            compress_ratios,
            kv_sources,
            index_sources,
            engram_layers,
            engram_rows,
            engram_heads,
            engram_head_dim,
            engram_max_ngram_size,
            engram_pad_id,
            engram_compressed_vocab_size,
            engram_encoding,
            engram_token_map,
            engram_primes,
            engram_multipliers,
            dspark_target_layers,
            bos_token_id,
            eos_token_id,
            image_token_id,
        };

        for &l in &out.kv_sources {
            if l >= out.num_layers || out.compress_ratios[l] == 0 {
                return Err(FormatError::Invalid(format!(
                    "invalid DeepSeek V4.1 kv_source layer {l}"
                )));
            }
        }
        for &l in &out.index_sources {
            if l >= out.num_layers || out.compress_ratios[l] == 0 {
                return Err(FormatError::Invalid(format!(
                    "invalid DeepSeek V4.1 index_source layer {l}"
                )));
            }
        }
        for l in 0..out.num_layers {
            let r = out.compress_ratios[l];
            if r != 0 {
                let kv_l = out.kv_source_for_layer(l).ok_or_else(|| {
                    FormatError::Invalid(format!("layer {l} lacks prior kv_source"))
                })?;
                if out.compress_ratios[kv_l] != r || out.index_source_for_layer(l).is_none() {
                    return Err(FormatError::Invalid(format!(
                        "layer {l} lacks matching kv/index source for ratio {r}"
                    )));
                }
            }
        }
        for (idx, &l) in out.engram_layers.iter().enumerate() {
            if l >= out.num_layers || (idx > 0 && l <= out.engram_layers[idx - 1]) {
                return Err(FormatError::Invalid(format!(
                    "DeepSeek V4.1 engram_layers out of bounds or unsorted at {l}"
                )));
            }
        }

        Ok(out)
    }
}

pub const ENGRAM_HOT_MAGIC: [u8; 8] = *b"XENGHOT1";
const ENGRAM_COALESCE_PAGE_BYTES: u64 = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeepSeek41EngramHistoryEntry {
    Token(u32),
    Dead,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DeepSeek41EngramReadStats {
    pub coalesced_read_calls: u64,
    pub unique_rows_fetched: u64,
    pub hot_hits: u64,
    pub cache_hits: u64,
    pub bytes_read: u64,
}

enum EngramTableBacking {
    Fp8Split {
        weight_path: PathBuf,
        weight_file: Arc<File>,
        weight_off: u64,
        scale_path: PathBuf,
        scale_file: Arc<File>,
        scale_off: u64,
        rows: u64,
    },
    GgufRows {
        path: PathBuf,
        file: Arc<File>,
        off: u64,
        rows: u64,
        ggml_type: u32,
        row_bytes: usize,
    },
}

struct EngramHotSet {
    keys: Vec<u64>,
    begin: Vec<usize>,
    pool: Vec<u8>,
    row_stride: usize,
}

struct EngramSharedTables {
    meta: DeepSeek41GgufMeta,
    cols: usize,
    dim: usize,
    wrow: usize,
    srow: usize,
    ggml_type: Option<u32>,
    offsets: Vec<u64>,
    tables: Vec<EngramTableBacking>,
    shared_uring: Option<Arc<SharedUringDiskFallback>>,
    hot_set: Mutex<Option<Arc<EngramHotSet>>>,
    cache: Mutex<HashMap<u64, Vec<u8>>>,
    cache_cap: usize,
    coalesced_read_calls: AtomicU64,
    unique_rows_fetched: AtomicU64,
    hot_hits: AtomicU64,
    cache_hits: AtomicU64,
    bytes_read: AtomicU64,
}

#[derive(Deserialize)]
struct RawEngramStEntry {
    dtype: String,
    shape: Vec<u64>,
    data_offsets: [u64; 2],
}

fn read_exact_at_file(file: &File, mut buf: &mut [u8], mut off: u64) -> Result<(), FormatError> {
    while !buf.is_empty() {
        let n = file.read_at(buf, off)?;
        if n == 0 {
            return Err(FormatError::Invalid(
                "unexpected EOF reading Engram table row".into(),
            ));
        }
        buf = &mut buf[n..];
        off = off
            .checked_add(n as u64)
            .ok_or_else(|| FormatError::Invalid("Engram read offset overflow".into()))?;
    }
    Ok(())
}

fn parse_raw_safetensors_entry(
    path: &Path,
    tensor_name: &str,
) -> Result<(u64, u64, String, Vec<u64>), FormatError> {
    let f = File::open(path)?;
    let file_len = f.metadata()?.len();
    if file_len < 10 {
        return Err(FormatError::Invalid(
            "Engram safetensors file too short".into(),
        ));
    }
    let mut len_b = [0u8; 8];
    read_exact_at_file(&f, &mut len_b, 0)?;
    let hdr_len = u64::from_le_bytes(len_b);
    if !(2..=(256 << 20)).contains(&hdr_len) {
        return Err(FormatError::Invalid(
            "invalid Engram safetensors header len".into(),
        ));
    }
    let data_start = 8u64
        .checked_add(hdr_len)
        .ok_or_else(|| FormatError::Invalid("Engram header overflow".into()))?;
    if data_start > file_len {
        return Err(FormatError::Invalid(
            "Engram safetensors header exceeds file length".into(),
        ));
    }
    let mut hdr = vec![0u8; hdr_len as usize];
    read_exact_at_file(&f, &mut hdr, 8)?;
    let mut map: BTreeMap<String, Value> = serde_json::from_slice(&hdr)?;
    map.remove("__metadata__");
    let val = map
        .remove(tensor_name)
        .ok_or_else(|| FormatError::Invalid(format!("missing Engram tensor {tensor_name}")))?;
    let entry: RawEngramStEntry = serde_json::from_value(val)?;
    if entry.data_offsets[1] < entry.data_offsets[0] {
        return Err(FormatError::Invalid(format!(
            "bad offsets in Engram tensor {tensor_name}"
        )));
    }
    let byte_len = entry.data_offsets[1] - entry.data_offsets[0];
    let abs_off = data_start
        .checked_add(entry.data_offsets[0])
        .ok_or_else(|| FormatError::Invalid("Engram data offset overflow".into()))?;
    let abs_end = abs_off
        .checked_add(byte_len)
        .ok_or_else(|| FormatError::Invalid("Engram data end overflow".into()))?;
    if abs_end > file_len {
        return Err(FormatError::Invalid(format!(
            "Engram tensor {tensor_name} exceeds shard size"
        )));
    }
    Ok((abs_off, byte_len, entry.dtype, entry.shape))
}

fn dequant_f16_bits(h: u16) -> f32 {
    let s = ((h & 0x8000) as u32) << 16;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x03ff) as u32;
    if e == 0 {
        if m == 0 {
            return f32::from_bits(s);
        }
        let v = (m as f32) * (1.0 / 16_777_216.0);
        return if s != 0 { -v } else { v };
    }
    if e == 31 {
        return f32::from_bits(s | 0x7f80_0000 | (m << 13));
    }
    f32::from_bits(s | ((e + 112) << 23) | (m << 13))
}

fn dequant_q6k_row(raw: &[u8], out: &mut [f32]) {
    let blocks = out.len() / 256;
    for b in 0..blocks {
        let x = &raw[b * 210..(b + 1) * 210];
        let ql = &x[0..128];
        let qh = &x[128..192];
        let sc = &x[192..208];
        let d = dequant_f16_bits(u16::from_le_bytes([x[208], x[209]]));
        let y_blk = &mut out[b * 256..(b + 1) * 256];
        for half in 0..2 {
            let ql_h = &ql[half * 64..(half + 1) * 64];
            let qh_h = &qh[half * 32..(half + 1) * 32];
            let sc_h = &sc[half * 8..(half + 1) * 8];
            let y_h = &mut y_blk[half * 128..(half + 1) * 128];
            for l in 0..32 {
                let is = l / 16;
                let q1 = (((ql_h[l] & 0x0f) | ((qh_h[l] & 0x03) << 4)) as i32) - 32;
                let q2 = (((ql_h[l + 32] & 0x0f) | (((qh_h[l] >> 2) & 0x03) << 4)) as i32) - 32;
                let q3 = (((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 0x03) << 4)) as i32) - 32;
                let q4 = (((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 0x03) << 4)) as i32) - 32;
                y_h[l] = d * ((sc_h[is] as i8) as f32) * (q1 as f32);
                y_h[l + 32] = d * ((sc_h[is + 2] as i8) as f32) * (q2 as f32);
                y_h[l + 64] = d * ((sc_h[is + 4] as i8) as f32) * (q3 as f32);
                y_h[l + 96] = d * ((sc_h[is + 6] as i8) as f32) * (q4 as f32);
            }
        }
    }
}

fn dequant_iq4nl_row(raw: &[u8], out: &mut [f32]) {
    const KVALUES_IQ4NL: [i8; 16] = [
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
    ];
    let blocks = out.len() / 32;
    for b in 0..blocks {
        let blk = &raw[b * 18..(b + 1) * 18];
        let d = dequant_f16_bits(u16::from_le_bytes([blk[0], blk[1]]));
        let ob = &mut out[b * 32..(b + 1) * 32];
        for j in 0..16 {
            let byte = blk[2 + j];
            ob[j] = d * (KVALUES_IQ4NL[(byte & 0x0f) as usize] as f32);
            ob[j + 16] = d * (KVALUES_IQ4NL[(byte >> 4) as usize] as f32);
        }
    }
}

fn dequant_q5k_row(raw: &[u8], out: &mut [f32]) {
    let blocks = out.len() / 256;
    for b in 0..blocks {
        let blk = &raw[b * 176..(b + 1) * 176];
        let d = dequant_f16_bits(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = dequant_f16_bits(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let high = &blk[16..48];
        let low = &blk[48..176];
        let ob = &mut out[b * 256..(b + 1) * 256];
        for group in 0..8usize {
            let sc = if group < 4 {
                scales[group] & 63
            } else {
                (scales[group + 4] & 15) | ((scales[group - 4] >> 6) << 4)
            };
            let mn = if group < 4 {
                scales[group + 4] & 63
            } else {
                (scales[group + 4] >> 4) | ((scales[group] >> 6) << 4)
            };
            let ds = d * (sc as f32);
            let ms = dmin * (mn as f32);
            for j in 0..32usize {
                let ql = low[(group / 2) * 32 + j];
                let q4 = if (group & 1) != 0 { ql >> 4 } else { ql & 15 };
                let q = (q4 as i32) + (((high[j] >> group) & 1) as i32) * 16;
                ob[group * 32 + j] = ds * (q as f32) - ms;
            }
        }
    }
}

fn dequant_mxfp8_row(raw: &[u8], out: &mut [f32]) {
    let blocks = out.len() / 32;
    for b in 0..blocks {
        let blk = &raw[b * 33..(b + 1) * 33];
        let sc = if blk[0] == 0 {
            2.0f32.powi(-127)
        } else {
            e8m0_to_f32(blk[0])
        };
        let ob = &mut out[b * 32..(b + 1) * 32];
        for j in 0..32 {
            ob[j] = fp8_e4m3_to_f32(blk[1 + j]) * sc;
        }
    }
}

fn dequant_fp8_split_row(w: &[u8], s: &[u8], out: &mut [f32]) {
    for (q, &sb) in s.iter().enumerate() {
        let sc = if sb == 0 {
            2.0f32.powi(-127)
        } else {
            e8m0_to_f32(sb)
        };
        for x in 0..32 {
            out[q * 32 + x] = fp8_e4m3_to_f32(w[q * 32 + x]) * sc;
        }
    }
}

pub fn engram_geometry_fingerprint(meta: &DeepSeek41GgufMeta) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3u64);
        }
    };
    for v in [
        meta.engram_heads as i64,
        meta.engram_head_dim as i64,
        meta.engram_max_ngram_size as i64,
        meta.engram_pad_id as i64,
    ] {
        mix(&v.to_le_bytes());
    }
    for &l in &meta.engram_layers {
        mix(&(l as i64).to_le_bytes());
    }
    for &r in &meta.engram_rows {
        mix(&(r as i64).to_le_bytes());
    }
    for &p in &meta.engram_primes {
        mix(&p.to_le_bytes());
    }
    for &m in &meta.engram_multipliers {
        mix(&m.to_le_bytes());
    }
    for &tm in &meta.engram_token_map {
        mix(&tm.to_le_bytes());
    }
    h
}

struct CoalescedRowSpan {
    u0: usize,
    count: usize,
    w_off: u64,
    w_len: usize,
    s_off: u64,
    s_len: usize,
}

impl EngramSharedTables {
    fn hash_position(
        &self,
        history: &[DeepSeek41EngramHistoryEntry],
        pos: usize,
        slot: usize,
        out_ids: &mut [u64],
    ) {
        let ngram = self.meta.engram_max_ngram_size;
        let heads = self.meta.engram_heads;
        let pad_cid = self.meta.engram_pad_id as i64;
        let mut tok = [0i64; 8];
        let mut blocked = false;
        for (k, slot_tok) in tok.iter_mut().enumerate().take(ngram) {
            let mut val = pad_cid;
            if pos < k {
                blocked = true;
            } else {
                match history.get(pos - k).copied() {
                    Some(DeepSeek41EngramHistoryEntry::Dead) => blocked = true,
                    Some(DeepSeek41EngramHistoryEntry::Token(cid)) => {
                        if !blocked {
                            val = cid as i64;
                        }
                    }
                    None => blocked = true,
                }
            }
            *slot_tok = val;
        }
        let mult = &self.meta.engram_multipliers[slot * ngram..(slot + 1) * ngram];
        let mut rolling = tok[0].wrapping_mul(mult[0]);
        for i in 1..ngram {
            rolling ^= tok[i].wrapping_mul(mult[i]);
            for h in 0..heads {
                let c = (i - 1) * heads + h;
                let p = self.meta.engram_primes[slot * self.cols + c] as i64;
                let rem = rolling.rem_euclid(p) as u64;
                out_ids[c] = rem + self.offsets[slot * self.cols + c];
            }
        }
    }

    fn dequant_raw_row(
        &self,
        slot: usize,
        w: &[u8],
        s: &[u8],
        dst: &mut [f32],
    ) -> Result<(), FormatError> {
        match &self.tables[slot] {
            EngramTableBacking::Fp8Split { .. } => {
                dequant_fp8_split_row(w, s, dst);
                Ok(())
            }
            EngramTableBacking::GgufRows { ggml_type, .. } => match *ggml_type {
                13 => {
                    dequant_q5k_row(w, dst);
                    Ok(())
                }
                14 => {
                    dequant_q6k_row(w, dst);
                    Ok(())
                }
                20 => {
                    dequant_iq4nl_row(w, dst);
                    Ok(())
                }
                43 => {
                    dequant_mxfp8_row(w, dst);
                    Ok(())
                }
                other => Err(FormatError::UnsupportedDType(format!(
                    "unsupported Engram GGUF table type {other}"
                ))),
            },
        }
    }

    fn read_single_raw_row(
        &self,
        slot: usize,
        row: u64,
        dst: &mut [u8],
    ) -> Result<(), FormatError> {
        let rsz = self.wrow + self.srow;
        if dst.len() < rsz {
            return Err(FormatError::Invalid(
                "Engram raw row buffer too small".into(),
            ));
        }
        match &self.tables[slot] {
            EngramTableBacking::Fp8Split {
                weight_file,
                weight_off,
                scale_file,
                scale_off,
                rows,
                ..
            } => {
                if row >= *rows {
                    return Err(FormatError::Invalid(format!(
                        "Engram row {row} >= table rows {rows} at slot {slot}"
                    )));
                }
                let w_at = weight_off
                    .checked_add(row.checked_mul(self.wrow as u64).ok_or_else(|| {
                        FormatError::Invalid("Engram weight offset overflow".into())
                    })?)
                    .ok_or_else(|| FormatError::Invalid("Engram weight offset overflow".into()))?;
                let s_at = scale_off
                    .checked_add(row.checked_mul(self.srow as u64).ok_or_else(|| {
                        FormatError::Invalid("Engram scale offset overflow".into())
                    })?)
                    .ok_or_else(|| FormatError::Invalid("Engram scale offset overflow".into()))?;
                read_exact_at_file(weight_file, &mut dst[..self.wrow], w_at)?;
                read_exact_at_file(scale_file, &mut dst[self.wrow..rsz], s_at)?;
                Ok(())
            }
            EngramTableBacking::GgufRows {
                file,
                off,
                rows,
                row_bytes,
                ..
            } => {
                if row >= *rows {
                    return Err(FormatError::Invalid(format!(
                        "Engram GGUF row {row} >= table rows {rows} at slot {slot}"
                    )));
                }
                let at = off
                    .checked_add(row.checked_mul(*row_bytes as u64).ok_or_else(|| {
                        FormatError::Invalid("Engram GGUF row offset overflow".into())
                    })?)
                    .ok_or_else(|| {
                        FormatError::Invalid("Engram GGUF row offset overflow".into())
                    })?;
                read_exact_at_file(file, &mut dst[..*row_bytes], at)?;
                Ok(())
            }
        }
    }

    fn load_hot_pack(&self, path: &Path) -> Result<usize, FormatError> {
        if !path.exists() {
            return Ok(0);
        }
        let f = File::open(path)?;
        let file_len = f.metadata()?.len();
        if file_len < 40 {
            return Err(FormatError::Invalid(format!(
                "XENGHOT1 file too short ({file_len} bytes)"
            )));
        }
        let mut hdr = [0u8; 40];
        read_exact_at_file(&f, &mut hdr, 0)?;
        if hdr[0..8] != ENGRAM_HOT_MAGIC {
            return Err(FormatError::Invalid("bad XENGHOT1 magic".into()));
        }
        let version = u32::from_le_bytes(hdr[8..12].try_into().unwrap());
        if version != 1 && version != 2 {
            return Err(FormatError::Invalid(format!(
                "unsupported XENGHOT1 version {version}"
            )));
        }
        let slots = u32::from_le_bytes(hdr[12..16].try_into().unwrap()) as usize;
        let dim = u32::from_le_bytes(hdr[16..20].try_into().unwrap()) as usize;
        let srsz = u32::from_le_bytes(hdr[20..24].try_into().unwrap()) as usize;
        let fp = u64::from_le_bytes(hdr[24..32].try_into().unwrap());
        let count_u64 = u64::from_le_bytes(hdr[32..40].try_into().unwrap());
        let rsz = self.wrow + self.srow;

        let hdr_len = if version == 2 {
            if file_len < 48 {
                return Err(FormatError::Invalid(
                    "XENGHOT1 v2 file shorter than 48B header".into(),
                ));
            }
            let mut h2 = [0u8; 8];
            read_exact_at_file(&f, &mut h2, 40)?;
            let tbl_type = i32::from_le_bytes(h2[0..4].try_into().unwrap());
            let row_bytes = u32::from_le_bytes(h2[4..8].try_into().unwrap()) as usize;
            let expected_type = self.ggml_type.map(|t| t as i32).unwrap_or(-1);
            if tbl_type != expected_type || row_bytes != rsz {
                return Err(FormatError::Invalid(format!(
                    "XENGHOT1 v2 table type/row_bytes ({tbl_type}, {row_bytes}) != ({expected_type}, {rsz})"
                )));
            }
            48u64
        } else {
            if self.ggml_type.is_some() {
                return Err(FormatError::Invalid(
                    "XENGHOT1 v1 holds FP8 rows, but tables are GGUF quantized".into(),
                ));
            }
            40u64
        };

        if slots != self.tables.len() || dim != self.dim || srsz != self.srow {
            return Err(FormatError::Invalid(format!(
                "XENGHOT1 shape ({slots}, {dim}, {srsz}) != ({}, {}, {})",
                self.tables.len(),
                self.dim,
                self.srow
            )));
        }
        let expected_fp = engram_geometry_fingerprint(&self.meta);
        if fp != expected_fp {
            return Err(FormatError::Invalid(format!(
                "XENGHOT1 geometry fingerprint 0x{fp:016x} != expected 0x{expected_fp:016x}"
            )));
        }
        let count = usize::try_from(count_u64)
            .map_err(|_| FormatError::Invalid("XENGHOT1 row count overflow".into()))?;
        let keys_bytes = count_u64
            .checked_mul(8)
            .ok_or_else(|| FormatError::Invalid("XENGHOT1 keys byte size overflow".into()))?;
        let pool_bytes = count_u64
            .checked_mul(rsz as u64)
            .ok_or_else(|| FormatError::Invalid("XENGHOT1 pool byte size overflow".into()))?;
        let expected_len = hdr_len
            .checked_add(keys_bytes)
            .and_then(|v| v.checked_add(pool_bytes))
            .ok_or_else(|| FormatError::Invalid("XENGHOT1 file size overflow".into()))?;
        if file_len != expected_len {
            return Err(FormatError::Invalid(format!(
                "XENGHOT1 truncated or oversized: file_len={file_len} != expected {expected_len}"
            )));
        }

        let mut keys_raw = vec![0u8; keys_bytes as usize];
        read_exact_at_file(&f, &mut keys_raw, hdr_len)?;
        let keys: Vec<u64> = keys_raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| u64::from_le_bytes(c))
            .collect();
        for i in 1..keys.len() {
            if keys[i] <= keys[i - 1] {
                return Err(FormatError::Invalid(
                    "XENGHOT1 keys are not strictly ascending".into(),
                ));
            }
        }
        for &k in &keys {
            let e = (k >> 32) as usize;
            let r = k & 0xffff_ffff;
            if e >= self.tables.len() || r >= self.table_rows(e) {
                return Err(FormatError::Invalid(format!(
                    "XENGHOT1 key (slot={e}, row={r}) out of bounds"
                )));
            }
        }

        let mut pool = vec![0u8; pool_bytes as usize];
        read_exact_at_file(&f, &mut pool, hdr_len + keys_bytes)?;

        if !keys.is_empty() {
            let checks = 64usize.min(keys.len());
            let mut verify_buf = vec![0u8; rsz];
            for k in 0..checks {
                let idx = (keys.len() * k) / checks;
                let slot = (keys[idx] >> 32) as usize;
                let row = keys[idx] & 0xffff_ffff;
                self.read_single_raw_row(slot, row, &mut verify_buf)?;
                let hot_slice = &pool[idx * rsz..(idx + 1) * rsz];
                if verify_buf.as_slice() != hot_slice {
                    return Err(FormatError::Invalid(format!(
                        "XENGHOT1 row ({slot}, {row}) differs from open Engram tables"
                    )));
                }
            }
        }

        let mut begin = vec![0usize; self.tables.len() + 1];
        for (e, b) in begin.iter_mut().enumerate() {
            let target_key = (e as u64) << 32;
            *b = keys.partition_point(|&k| k < target_key);
        }

        let loaded = count;
        let mut guard = self.hot_set.lock().unwrap_or_else(|e| e.into_inner());
        *guard = Some(Arc::new(EngramHotSet {
            keys,
            begin,
            pool,
            row_stride: rsz,
        }));
        Ok(loaded)
    }

    fn table_rows(&self, slot: usize) -> u64 {
        match &self.tables[slot] {
            EngramTableBacking::Fp8Split { rows, .. } => *rows,
            EngramTableBacking::GgufRows { rows, .. } => *rows,
        }
    }

    fn table_base_offsets(&self, slot: usize) -> (u64, u64) {
        match &self.tables[slot] {
            EngramTableBacking::Fp8Split {
                weight_off,
                scale_off,
                ..
            } => (*weight_off, *scale_off),
            EngramTableBacking::GgufRows { off, .. } => (*off, 0),
        }
    }

    fn read_coalesced_spans(
        &self,
        slot: usize,
        spans: &[CoalescedRowSpan],
        w_bufs: &mut [Vec<u8>],
        s_bufs: &mut [Vec<u8>],
    ) -> Result<(), FormatError> {
        if spans.is_empty() {
            return Ok(());
        }
        match &self.tables[slot] {
            EngramTableBacking::Fp8Split {
                weight_path,
                weight_file,
                scale_path,
                scale_file,
                ..
            } => {
                if let Some(ref uring) = self.shared_uring {
                    let mut w_reqs: Vec<(u64, &mut [u8])> = spans
                        .iter()
                        .zip(w_bufs.iter_mut())
                        .map(|(sp, buf)| (sp.w_off, buf.as_mut_slice()))
                        .collect();
                    uring
                        .read_spans_into_slices(weight_path, &mut w_reqs)
                        .map_err(|e| {
                            FormatError::Invalid(format!("Engram io_uring weight read failed: {e}"))
                        })?;
                    let mut s_reqs: Vec<(u64, &mut [u8])> = spans
                        .iter()
                        .zip(s_bufs.iter_mut())
                        .map(|(sp, buf)| (sp.s_off, buf.as_mut_slice()))
                        .collect();
                    uring
                        .read_spans_into_slices(scale_path, &mut s_reqs)
                        .map_err(|e| {
                            FormatError::Invalid(format!("Engram io_uring scale read failed: {e}"))
                        })?;
                    self.coalesced_read_calls.fetch_add(2, Ordering::Relaxed);
                } else {
                    for ((sp, wb), sb) in spans.iter().zip(w_bufs.iter_mut()).zip(s_bufs.iter_mut())
                    {
                        read_exact_at_file(weight_file, wb, sp.w_off)?;
                        read_exact_at_file(scale_file, sb, sp.s_off)?;
                    }
                    self.coalesced_read_calls
                        .fetch_add((spans.len() * 2) as u64, Ordering::Relaxed);
                }
            }
            EngramTableBacking::GgufRows { path, file, .. } => {
                if let Some(ref uring) = self.shared_uring {
                    let mut w_reqs: Vec<(u64, &mut [u8])> = spans
                        .iter()
                        .zip(w_bufs.iter_mut())
                        .map(|(sp, buf)| (sp.w_off, buf.as_mut_slice()))
                        .collect();
                    uring
                        .read_spans_into_slices(path, &mut w_reqs)
                        .map_err(|e| {
                            FormatError::Invalid(format!("Engram io_uring GGUF read failed: {e}"))
                        })?;
                    self.coalesced_read_calls.fetch_add(1, Ordering::Relaxed);
                } else {
                    for (sp, wb) in spans.iter().zip(w_bufs.iter_mut()) {
                        read_exact_at_file(file, wb, sp.w_off)?;
                    }
                    self.coalesced_read_calls
                        .fetch_add(spans.len() as u64, Ordering::Relaxed);
                }
            }
        }
        let total_bytes: u64 = spans.iter().map(|s| (s.w_len + s.s_len) as u64).sum();
        self.bytes_read.fetch_add(total_bytes, Ordering::Relaxed);
        Ok(())
    }
}

struct EngramBatchState {
    done: bool,
    result: Option<Result<Vec<Vec<f32>>, FormatError>>,
}

pub struct DeepSeek41EngramBatch {
    pair: Arc<(Mutex<EngramBatchState>, Condvar)>,
}

impl DeepSeek41EngramBatch {
    pub fn wait(self) -> Result<Vec<Vec<f32>>, FormatError> {
        let (lock, cvar) = &*self.pair;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        while !guard.done {
            guard = cvar.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
        guard
            .result
            .take()
            .unwrap_or_else(|| Err(FormatError::Invalid("Engram batch consumed twice".into())))
    }
}

enum EngramJobSpec {
    Contiguous {
        history: Vec<DeepSeek41EngramHistoryEntry>,
        pos0: usize,
        count: usize,
    },
    MultiSlot {
        histories: Vec<Vec<DeepSeek41EngramHistoryEntry>>,
        positions: Vec<usize>,
    },
}

struct EngramJob {
    spec: EngramJobSpec,
    pair: Arc<(Mutex<EngramBatchState>, Condvar)>,
}

pub struct DeepSeek41EngramReader {
    shared: Arc<EngramSharedTables>,
    histories: Vec<Vec<DeepSeek41EngramHistoryEntry>>,
    active_slot: usize,
    tx: Option<mpsc::Sender<EngramJob>>,
    workers: Vec<JoinHandle<()>>,
}

impl DeepSeek41EngramReader {
    pub fn open(
        meta: DeepSeek41GgufMeta,
        paths: &[PathBuf],
        num_workers: usize,
        cache_cap_rows: usize,
    ) -> Result<Self, FormatError> {
        Self::open_with_options(meta, paths, num_workers, cache_cap_rows, None, None)
    }

    pub fn open_with_options(
        meta: DeepSeek41GgufMeta,
        paths: &[PathBuf],
        num_workers: usize,
        cache_cap_rows: usize,
        shared_uring: Option<Arc<SharedUringDiskFallback>>,
        hot_pack_path: Option<&Path>,
    ) -> Result<Self, FormatError> {
        if meta.engram_max_ngram_size > 8 || meta.engram_max_ngram_size < 2 {
            return Err(FormatError::Invalid(format!(
                "unsupported Engram ngram size {}",
                meta.engram_max_ngram_size
            )));
        }
        if meta.engram_head_dim == 0 || !meta.engram_head_dim.is_multiple_of(32) {
            return Err(FormatError::Invalid(format!(
                "Engram head_dim {} must be a non-zero multiple of 32",
                meta.engram_head_dim
            )));
        }
        let cols = meta.engram_cols();
        let dim = meta.engram_head_dim;
        let nel = meta.engram_layers.len();
        let mut offsets = vec![
            0u64;
            nel.checked_mul(cols).ok_or_else(|| FormatError::Invalid(
                "Engram offset table overflow".into()
            ))?
        ];
        for e in 0..nel {
            let mut acc = 0u64;
            for c in 0..cols {
                offsets[e * cols + c] = acc;
                acc = acc
                    .checked_add(meta.engram_primes[e * cols + c])
                    .ok_or_else(|| FormatError::Invalid("Engram primes sum overflow".into()))?;
            }
        }

        let mut gguf_candidates = Vec::new();
        let mut index_dirs = Vec::new();
        for p in paths {
            if p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
            {
                gguf_candidates.push(p.clone());
            } else if p.is_dir() {
                if p.join("model.safetensors.index.json").is_file() {
                    index_dirs.push(p.clone());
                } else if let Ok(rd) = fs::read_dir(p) {
                    for ent in rd.flatten() {
                        let ep = ent.path();
                        if ep
                            .extension()
                            .and_then(|e| e.to_str())
                            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
                        {
                            gguf_candidates.push(ep);
                        }
                    }
                }
            }
        }

        let mut tables = Vec::with_capacity(nel);
        let (wrow, srow, ggml_type) = if !index_dirs.is_empty() {
            let mut indexes = Vec::with_capacity(index_dirs.len());
            for dir in &index_dirs {
                let raw = fs::read(dir.join("model.safetensors.index.json"))?;
                let parsed: SafetensorsIndex = serde_json::from_slice(&raw)?;
                indexes.push((dir.clone(), parsed));
            }
            for (slot, &layer_id) in meta.engram_layers.iter().enumerate() {
                let w_name = format!("layers.{layer_id}.engram.embed.weight");
                let s_name = format!("layers.{layer_id}.engram.embed.scale");
                let expected_rows = meta.engram_rows[slot];
                let find_shard = |tname: &str| -> Result<PathBuf, FormatError> {
                    for (dir, idx) in &indexes {
                        if let Some(rel) = idx.weight_map.get(tname) {
                            let candidate = dir.join(rel);
                            if candidate.is_file() {
                                return Ok(candidate);
                            }
                        }
                    }
                    Err(FormatError::Invalid(format!(
                        "Engram tensor {tname} not found in provided index directories"
                    )))
                };
                let w_path = find_shard(&w_name)?;
                let s_path = find_shard(&s_name)?;
                let (w_off, w_bytes, w_dt, w_shape) =
                    parse_raw_safetensors_entry(&w_path, &w_name)?;
                let (s_off, s_bytes, s_dt, s_shape) =
                    parse_raw_safetensors_entry(&s_path, &s_name)?;
                let expected_w_bytes = expected_rows
                    .checked_mul(dim as u64)
                    .ok_or_else(|| FormatError::Invalid("Engram weight size overflow".into()))?;
                if w_dt != "F8_E4M3"
                    || w_shape != [expected_rows, dim as u64]
                    || w_bytes != expected_w_bytes
                {
                    return Err(FormatError::Invalid(format!(
                        "unexpected Engram weight {w_name}: dtype={w_dt}, shape={w_shape:?}"
                    )));
                }
                let expected_s_bytes = expected_rows
                    .checked_mul((dim / 32) as u64)
                    .ok_or_else(|| FormatError::Invalid("Engram scale size overflow".into()))?;
                if s_dt != "F8_E8M0"
                    || s_shape != [expected_rows, (dim / 32) as u64]
                    || s_bytes != expected_s_bytes
                {
                    return Err(FormatError::Invalid(format!(
                        "unexpected Engram scale {s_name}: dtype={s_dt}, shape={s_shape:?}"
                    )));
                }
                let wf = Arc::new(File::open(&w_path)?);
                let sf = Arc::new(File::open(&s_path)?);
                tables.push(EngramTableBacking::Fp8Split {
                    weight_path: w_path,
                    weight_file: wf,
                    weight_off: w_off,
                    scale_path: s_path,
                    scale_file: sf,
                    scale_off: s_off,
                    rows: expected_rows,
                });
            }
            (dim, dim / 32, None)
        } else if !gguf_candidates.is_empty() {
            let total_rows: u64 = meta.engram_rows.iter().try_fold(0u64, |acc, &r| {
                acc.checked_add(r)
                    .ok_or_else(|| FormatError::Invalid("Engram GGUF total rows overflow".into()))
            })?;
            let row_bytes_for_type = |ggml_type: u32| -> Result<usize, FormatError> {
                match ggml_type {
                    13 if dim.is_multiple_of(256) => Ok((dim / 256) * 176),
                    14 if dim.is_multiple_of(256) => Ok((dim / 256) * 210),
                    20 => Ok((dim / 32) * 18),
                    43 => Ok((dim / 32) * 33),
                    other => Err(FormatError::UnsupportedDType(format!(
                        "unsupported Engram GGUF tensor ggml_type={other}"
                    ))),
                }
            };
            let mut found_combined = None;
            for gp in &gguf_candidates {
                let gf = GgufFile::open_single(gp)?;
                if let Some(tm) = gf.tensor_meta("per_layer_token_embd.weight").cloned() {
                    found_combined = Some((gp.clone(), tm));
                    break;
                }
            }
            if let Some((gp, tm)) = found_combined {
                let row_bytes = row_bytes_for_type(tm.ggml_type)?;
                if tm.shape != [dim, total_rows as usize] {
                    return Err(FormatError::Invalid(format!(
                        "per_layer_token_embd.weight shape {:?} != [{dim}, {total_rows}]",
                        tm.shape
                    )));
                }
                let f = Arc::new(File::open(&gp)?);
                let mut row0 = 0u64;
                for &rows in &meta.engram_rows {
                    let row_off = row0
                        .checked_mul(row_bytes as u64)
                        .and_then(|b| tm.file_offset.checked_add(b))
                        .ok_or_else(|| {
                            FormatError::Invalid("Engram GGUF row offset overflow".into())
                        })?;
                    tables.push(EngramTableBacking::GgufRows {
                        path: gp.clone(),
                        file: Arc::clone(&f),
                        off: row_off,
                        rows,
                        ggml_type: tm.ggml_type,
                        row_bytes,
                    });
                    row0 = row0.checked_add(rows).ok_or_else(|| {
                        FormatError::Invalid("Engram GGUF row cursor overflow".into())
                    })?;
                }
                (row_bytes, 0, Some(tm.ggml_type))
            } else {
                let mut format_type: Option<u32> = None;
                let mut resolved_row_bytes = 0usize;
                for (slot, &layer_id) in meta.engram_layers.iter().enumerate() {
                    let tname = format!("blk.{layer_id}.engram_embd.weight");
                    let mut matched = None;
                    for gp in &gguf_candidates {
                        let gf = GgufFile::open_single(gp)?;
                        if let Some(tm) = gf.tensor_meta(&tname).cloned() {
                            matched = Some((gp.clone(), tm));
                            break;
                        }
                    }
                    let (gp, tm) = matched.ok_or_else(|| {
                        FormatError::Invalid(format!(
                            "no per_layer_token_embd.weight or {tname} found in Engram GGUF paths"
                        ))
                    })?;
                    let rows = meta.engram_rows[slot];
                    if tm.shape != [dim, rows as usize] {
                        return Err(FormatError::Invalid(format!(
                            "{tname} shape {:?} != [{dim}, {rows}]",
                            tm.shape
                        )));
                    }
                    let rb = row_bytes_for_type(tm.ggml_type)?;
                    if let Some(prev) = format_type
                        && prev != tm.ggml_type
                    {
                        return Err(FormatError::Invalid(
                            "mixed Engram GGUF table types across layers".into(),
                        ));
                    }
                    format_type = Some(tm.ggml_type);
                    resolved_row_bytes = rb;
                    tables.push(EngramTableBacking::GgufRows {
                        path: gp.clone(),
                        file: Arc::new(File::open(&gp)?),
                        off: tm.file_offset,
                        rows,
                        ggml_type: tm.ggml_type,
                        row_bytes: rb,
                    });
                }
                (resolved_row_bytes, 0, format_type)
            }
        } else {
            return Err(FormatError::Invalid(
                "no Engram safetensors index dirs or GGUF files found".into(),
            ));
        };

        let shared = Arc::new(EngramSharedTables {
            meta,
            cols,
            dim,
            wrow,
            srow,
            ggml_type,
            offsets,
            tables,
            shared_uring,
            hot_set: Mutex::new(None),
            cache: Mutex::new(HashMap::new()),
            cache_cap: cache_cap_rows,
            coalesced_read_calls: AtomicU64::new(0),
            unique_rows_fetched: AtomicU64::new(0),
            hot_hits: AtomicU64::new(0),
            cache_hits: AtomicU64::new(0),
            bytes_read: AtomicU64::new(0),
        });

        if let Some(hp) = hot_pack_path {
            let _ = shared.load_hot_pack(hp)?;
        }

        let worker_count = num_workers.clamp(1, 16);
        let (tx, rx) = mpsc::channel::<EngramJob>();
        let rx_shared = Arc::new(Mutex::new(rx));
        let mut workers = Vec::with_capacity(worker_count);
        for _ in 0..worker_count {
            let rx_cl = Arc::clone(&rx_shared);
            let sh_cl = Arc::clone(&shared);
            workers.push(thread::spawn(move || {
                loop {
                    let job = {
                        let Ok(guard) = rx_cl.lock() else {
                            break;
                        };
                        match guard.recv() {
                            Ok(j) => j,
                            Err(_) => break,
                        }
                    };
                    let res = match job.spec {
                        EngramJobSpec::Contiguous {
                            history,
                            pos0,
                            count,
                        } => execute_engram_job_contiguous(&sh_cl, &history, pos0, count),
                        EngramJobSpec::MultiSlot {
                            histories,
                            positions,
                        } => execute_engram_job_multislot(&sh_cl, &histories, &positions),
                    };
                    let (lock, cvar) = &*job.pair;
                    let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                    st.result = Some(res);
                    st.done = true;
                    cvar.notify_all();
                }
            }));
        }

        Ok(Self {
            shared,
            histories: vec![Vec::new()],
            active_slot: 0,
            tx: Some(tx),
            workers,
        })
    }

    pub fn meta(&self) -> &DeepSeek41GgufMeta {
        &self.shared.meta
    }

    pub fn geometry_fingerprint(&self) -> u64 {
        engram_geometry_fingerprint(&self.shared.meta)
    }

    pub fn load_hot_pack(&self, path: impl AsRef<Path>) -> Result<usize, FormatError> {
        self.shared.load_hot_pack(path.as_ref())
    }

    pub fn stats(&self) -> DeepSeek41EngramReadStats {
        DeepSeek41EngramReadStats {
            coalesced_read_calls: self.shared.coalesced_read_calls.load(Ordering::Relaxed),
            unique_rows_fetched: self.shared.unique_rows_fetched.load(Ordering::Relaxed),
            hot_hits: self.shared.hot_hits.load(Ordering::Relaxed),
            cache_hits: self.shared.cache_hits.load(Ordering::Relaxed),
            bytes_read: self.shared.bytes_read.load(Ordering::Relaxed),
        }
    }

    fn ensure_slot(&mut self, slot: usize) {
        if slot >= self.histories.len() {
            self.histories.resize_with(slot + 1, Vec::new);
        }
    }

    pub fn active_history_slot(&self) -> usize {
        self.active_slot
    }

    pub fn select_history(&mut self, slot: usize) {
        self.ensure_slot(slot);
        self.active_slot = slot;
    }

    pub fn reset_history(&mut self, slot: usize) {
        if let Some(h) = self.histories.get_mut(slot) {
            h.clear();
        }
    }

    pub fn swap_histories(&mut self, a: usize, b: usize) {
        if a == b {
            return;
        }
        self.ensure_slot(a.max(b));
        self.histories.swap(a, b);
    }

    pub fn clone_history_prefix(&mut self, src: usize, dst: usize, len: usize) {
        self.ensure_slot(src.max(dst));
        let take = len.min(self.histories[src].len());
        let cloned = self.histories[src][..take].to_vec();
        self.histories[dst] = cloned;
    }

    pub fn export_history_tail(&self, slot: usize) -> Vec<DeepSeek41EngramHistoryEntry> {
        let Some(h) = self.histories.get(slot) else {
            return Vec::new();
        };
        let keep = self.shared.meta.engram_max_ngram_size.saturating_sub(1);
        let start = h.len().saturating_sub(keep);
        h[start..].to_vec()
    }

    pub fn restore_history_tail(&mut self, slot: usize, tail: &[DeepSeek41EngramHistoryEntry]) {
        self.ensure_slot(slot);
        self.histories[slot] = tail.to_vec();
    }

    pub fn restore_history_tail_at(
        &mut self,
        slot: usize,
        prefix_len: usize,
        tail: &[DeepSeek41EngramHistoryEntry],
    ) {
        self.ensure_slot(slot);
        let h = &mut self.histories[slot];
        h.clear();
        let pad_len = prefix_len.saturating_sub(tail.len());
        h.resize(
            pad_len,
            DeepSeek41EngramHistoryEntry::Token(self.shared.meta.engram_pad_id),
        );
        let take = tail.len().min(prefix_len);
        h.extend_from_slice(&tail[tail.len() - take..]);
    }

    pub fn clear_history(&mut self) {
        self.reset_history(self.active_slot);
    }

    pub fn set_token_in(
        &mut self,
        slot: usize,
        pos: usize,
        token_id: u32,
    ) -> Result<(), FormatError> {
        let cid = *self
            .shared
            .meta
            .engram_token_map
            .get(token_id as usize)
            .ok_or_else(|| {
                FormatError::Invalid(format!("Engram token_id {token_id} out of vocab bounds"))
            })?;
        self.ensure_slot(slot);
        let hist = &mut self.histories[slot];
        if pos >= hist.len() {
            hist.resize(
                pos + 1,
                DeepSeek41EngramHistoryEntry::Token(self.shared.meta.engram_pad_id),
            );
        }
        hist[pos] = DeepSeek41EngramHistoryEntry::Token(cid);
        Ok(())
    }

    pub fn set_dead_in(&mut self, slot: usize, pos: usize) {
        self.ensure_slot(slot);
        let hist = &mut self.histories[slot];
        if pos >= hist.len() {
            hist.resize(
                pos + 1,
                DeepSeek41EngramHistoryEntry::Token(self.shared.meta.engram_pad_id),
            );
        }
        hist[pos] = DeepSeek41EngramHistoryEntry::Dead;
    }

    pub fn set_token(&mut self, pos: usize, token_id: u32) -> Result<(), FormatError> {
        self.set_token_in(self.active_slot, pos, token_id)
    }

    pub fn set_dead(&mut self, pos: usize) {
        self.set_dead_in(self.active_slot, pos);
    }

    pub fn hash_position(&self, pos: usize, slot: usize) -> Result<Vec<u64>, FormatError> {
        self.hash_position_in(self.active_slot, pos, slot)
    }

    pub fn hash_position_in(
        &self,
        history_slot: usize,
        pos: usize,
        engram_slot: usize,
    ) -> Result<Vec<u64>, FormatError> {
        if engram_slot >= self.shared.tables.len() {
            return Err(FormatError::Invalid(format!(
                "Engram slot {engram_slot} out of bounds"
            )));
        }
        let hist = self
            .histories
            .get(history_slot)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let mut out = vec![0u64; self.shared.cols];
        self.shared.hash_position(hist, pos, engram_slot, &mut out);
        Ok(out)
    }

    pub fn read_rows_sync(&self, pos0: usize, count: usize) -> Result<Vec<Vec<f32>>, FormatError> {
        let hist = &self.histories[self.active_slot];
        execute_engram_job_contiguous(&self.shared, hist, pos0, count)
    }

    pub fn read_rows_at_slots(
        &self,
        slots_and_pos: &[(usize, usize)],
    ) -> Result<Vec<Vec<f32>>, FormatError> {
        let mut histories = Vec::with_capacity(slots_and_pos.len());
        let mut positions = Vec::with_capacity(slots_and_pos.len());
        for &(hslot, pos) in slots_and_pos {
            let h = self.histories.get(hslot).map(Vec::as_slice).unwrap_or(&[]);
            let snap_end = pos.saturating_add(1).min(h.len());
            histories.push(h[..snap_end].to_vec());
            positions.push(pos);
        }
        execute_engram_job_multislot(&self.shared, &histories, &positions)
    }

    pub fn start_batch(
        &self,
        pos0: usize,
        count: usize,
    ) -> Result<DeepSeek41EngramBatch, FormatError> {
        let tx = self
            .tx
            .as_ref()
            .ok_or_else(|| FormatError::Invalid("Engram reader worker pool is closed".into()))?;
        let pair = Arc::new((
            Mutex::new(EngramBatchState {
                done: false,
                result: None,
            }),
            Condvar::new(),
        ));
        let hist = &self.histories[self.active_slot];
        let snap_end = pos0.saturating_add(count).min(hist.len());
        let history = hist[..snap_end].to_vec();
        tx.send(EngramJob {
            spec: EngramJobSpec::Contiguous {
                history,
                pos0,
                count,
            },
            pair: Arc::clone(&pair),
        })
        .map_err(|_| FormatError::Invalid("failed to submit Engram async batch".into()))?;
        Ok(DeepSeek41EngramBatch { pair })
    }

    pub fn start_batch_at_slots(
        &self,
        slots_and_pos: &[(usize, usize)],
    ) -> Result<DeepSeek41EngramBatch, FormatError> {
        let tx = self
            .tx
            .as_ref()
            .ok_or_else(|| FormatError::Invalid("Engram reader worker pool is closed".into()))?;
        let pair = Arc::new((
            Mutex::new(EngramBatchState {
                done: false,
                result: None,
            }),
            Condvar::new(),
        ));
        let mut histories = Vec::with_capacity(slots_and_pos.len());
        let mut positions = Vec::with_capacity(slots_and_pos.len());
        for &(hslot, pos) in slots_and_pos {
            let h = self.histories.get(hslot).map(Vec::as_slice).unwrap_or(&[]);
            let snap_end = pos.saturating_add(1).min(h.len());
            histories.push(h[..snap_end].to_vec());
            positions.push(pos);
        }
        tx.send(EngramJob {
            spec: EngramJobSpec::MultiSlot {
                histories,
                positions,
            },
            pair: Arc::clone(&pair),
        })
        .map_err(|_| {
            FormatError::Invalid("failed to submit Engram multi-slot async batch".into())
        })?;
        Ok(DeepSeek41EngramBatch { pair })
    }
}

impl Drop for DeepSeek41EngramReader {
    fn drop(&mut self) {
        self.tx.take();
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

fn execute_engram_ids(
    shared: &EngramSharedTables,
    ids_per_slot: &[Vec<u64>],
    count: usize,
) -> Result<Vec<Vec<f32>>, FormatError> {
    let nel = shared.tables.len();
    let cols = shared.cols;
    let dim = shared.dim;
    let wb = shared.wrow;
    let sb = shared.srow;
    let rsz = wb + sb;
    let hot_opt = shared
        .hot_set
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();

    let mut out = Vec::with_capacity(nel);
    for (slot, ids) in ids_per_slot.iter().enumerate().take(nel) {
        let mut slot_out = vec![0.0f32; count * cols * dim];
        if count == 0 {
            out.push(slot_out);
            continue;
        }
        let max_rows = shared.table_rows(slot);
        let mut requests: Vec<(u64, usize)> = ids
            .iter()
            .copied()
            .enumerate()
            .map(|(cell_idx, row_id)| (row_id, cell_idx))
            .collect();
        requests.sort_unstable_by_key(|&(row_id, _)| row_id);

        let mut uniq: Vec<u64> = Vec::new();
        let mut run_begin: Vec<usize> = Vec::new();
        for (p, &(row_id, _)) in requests.iter().enumerate() {
            if row_id >= max_rows {
                return Err(FormatError::Invalid(format!(
                    "Engram row {row_id} >= table rows {max_rows} at slot {slot}"
                )));
            }
            if uniq.last().copied() != Some(row_id) {
                uniq.push(row_id);
                run_begin.push(p);
            }
        }
        run_begin.push(requests.len());

        let u_len = uniq.len();
        shared
            .unique_rows_fetched
            .fetch_add(u_len as u64, Ordering::Relaxed);
        let mut resolved = vec![false; u_len];
        let mut row_f32 = vec![0.0f32; dim];

        if let Some(ref hot) = hot_opt {
            let mut h_idx = hot.begin[slot];
            let h_end = hot.begin[slot + 1];
            let mut local_hot_hits = 0u64;
            for (u, &row_id) in uniq.iter().enumerate() {
                if h_idx >= h_end {
                    break;
                }
                let target_key = ((slot as u64) << 32) | row_id;
                let rel = hot.keys[h_idx..h_end].partition_point(|&k| k < target_key);
                h_idx += rel;
                if h_idx < h_end && hot.keys[h_idx] == target_key {
                    let raw = &hot.pool[h_idx * hot.row_stride..(h_idx + 1) * hot.row_stride];
                    shared.dequant_raw_row(slot, &raw[..wb], &raw[wb..rsz], &mut row_f32)?;
                    for &(_, cell_idx) in &requests[run_begin[u]..run_begin[u + 1]] {
                        slot_out[cell_idx * dim..(cell_idx + 1) * dim].copy_from_slice(&row_f32);
                    }
                    resolved[u] = true;
                    local_hot_hits += 1;
                }
            }
            if local_hot_hits > 0 {
                shared.hot_hits.fetch_add(local_hot_hits, Ordering::Relaxed);
            }
        }

        if shared.cache_cap > 0 {
            let mut local_cache_hits = 0u64;
            let guard = shared.cache.lock().unwrap_or_else(|e| e.into_inner());
            for (u, &row_id) in uniq.iter().enumerate() {
                if resolved[u] {
                    continue;
                }
                let key = ((slot as u64) << 40) | (row_id & 0x00ff_ffff_ffff);
                if let Some(raw) = guard.get(&key) {
                    shared.dequant_raw_row(slot, &raw[..wb], &raw[wb..rsz], &mut row_f32)?;
                    for &(_, cell_idx) in &requests[run_begin[u]..run_begin[u + 1]] {
                        slot_out[cell_idx * dim..(cell_idx + 1) * dim].copy_from_slice(&row_f32);
                    }
                    resolved[u] = true;
                    local_cache_hits += 1;
                }
            }
            drop(guard);
            if local_cache_hits > 0 {
                shared
                    .cache_hits
                    .fetch_add(local_cache_hits, Ordering::Relaxed);
            }
        }

        let (base_w, base_s) = shared.table_base_offsets(slot);
        let mut spans: Vec<CoalescedRowSpan> = Vec::new();
        let mut i = 0usize;
        while i < u_len {
            if resolved[i] {
                i += 1;
                continue;
            }
            let r_start = uniq[i];
            let w0 = base_w
                .checked_add(
                    r_start
                        .checked_mul(wb as u64)
                        .ok_or_else(|| FormatError::Invalid("Engram w0 overflow".into()))?,
                )
                .ok_or_else(|| FormatError::Invalid("Engram w0 overflow".into()))?;
            let page = w0 & !(ENGRAM_COALESCE_PAGE_BYTES - 1);
            let mut j = i + 1;
            while j < u_len && !resolved[j] {
                let wj = base_w
                    .checked_add(
                        uniq[j]
                            .checked_mul(wb as u64)
                            .ok_or_else(|| FormatError::Invalid("Engram wj overflow".into()))?,
                    )
                    .ok_or_else(|| FormatError::Invalid("Engram wj overflow".into()))?;
                if (wj & !(ENGRAM_COALESCE_PAGE_BYTES - 1)) != page {
                    break;
                }
                j += 1;
            }
            let r_end = uniq[j - 1];
            let w1 = base_w
                .checked_add(
                    r_end
                        .checked_mul(wb as u64)
                        .and_then(|v| v.checked_add(wb as u64))
                        .ok_or_else(|| FormatError::Invalid("Engram w1 overflow".into()))?,
                )
                .ok_or_else(|| FormatError::Invalid("Engram w1 overflow".into()))?;
            let (s0, s_len) = if sb > 0 {
                let s_start = base_s
                    .checked_add(
                        r_start
                            .checked_mul(sb as u64)
                            .ok_or_else(|| FormatError::Invalid("Engram s0 overflow".into()))?,
                    )
                    .ok_or_else(|| FormatError::Invalid("Engram s0 overflow".into()))?;
                let s_end = base_s
                    .checked_add(
                        r_end
                            .checked_mul(sb as u64)
                            .and_then(|v| v.checked_add(sb as u64))
                            .ok_or_else(|| FormatError::Invalid("Engram s1 overflow".into()))?,
                    )
                    .ok_or_else(|| FormatError::Invalid("Engram s1 overflow".into()))?;
                (s_start, (s_end - s_start) as usize)
            } else {
                (0u64, 0usize)
            };
            spans.push(CoalescedRowSpan {
                u0: i,
                count: j - i,
                w_off: w0,
                w_len: (w1 - w0) as usize,
                s_off: s0,
                s_len,
            });
            i = j;
        }

        if !spans.is_empty() {
            let mut w_bufs: Vec<Vec<u8>> = spans.iter().map(|sp| vec![0u8; sp.w_len]).collect();
            let mut s_bufs: Vec<Vec<u8>> = spans.iter().map(|sp| vec![0u8; sp.s_len]).collect();
            shared.read_coalesced_spans(slot, &spans, &mut w_bufs, &mut s_bufs)?;

            let mut new_cache_entries: Vec<(u64, Vec<u8>)> = Vec::new();
            for ((sp, w_span), s_span) in spans.iter().zip(w_bufs.iter()).zip(s_bufs.iter()) {
                let r0 = uniq[sp.u0];
                for k in 0..sp.count {
                    let u = sp.u0 + k;
                    let row = uniq[u];
                    let delta = (row - r0) as usize;
                    let w_slice = &w_span[delta * wb..(delta + 1) * wb];
                    let s_slice = if sb > 0 {
                        &s_span[delta * sb..(delta + 1) * sb]
                    } else {
                        &[][..]
                    };
                    shared.dequant_raw_row(slot, w_slice, s_slice, &mut row_f32)?;
                    for &(_, cell_idx) in &requests[run_begin[u]..run_begin[u + 1]] {
                        slot_out[cell_idx * dim..(cell_idx + 1) * dim].copy_from_slice(&row_f32);
                    }
                    if shared.cache_cap > 0 {
                        let key = ((slot as u64) << 40) | (row & 0x00ff_ffff_ffff);
                        let mut raw = Vec::with_capacity(rsz);
                        raw.extend_from_slice(w_slice);
                        raw.extend_from_slice(s_slice);
                        new_cache_entries.push((key, raw));
                    }
                }
            }
            if shared.cache_cap > 0 && !new_cache_entries.is_empty() {
                let mut guard = shared.cache.lock().unwrap_or_else(|e| e.into_inner());
                for (key, raw) in new_cache_entries {
                    if guard.len() >= shared.cache_cap {
                        break;
                    }
                    guard.entry(key).or_insert(raw);
                }
            }
        }

        out.push(slot_out);
    }
    Ok(out)
}

fn execute_engram_job_contiguous(
    shared: &EngramSharedTables,
    history: &[DeepSeek41EngramHistoryEntry],
    pos0: usize,
    count: usize,
) -> Result<Vec<Vec<f32>>, FormatError> {
    let nel = shared.tables.len();
    let cols = shared.cols;
    let mut ids_per_slot = Vec::with_capacity(nel);
    for slot in 0..nel {
        let mut ids = vec![0u64; count * cols];
        for t in 0..count {
            shared.hash_position(history, pos0 + t, slot, &mut ids[t * cols..(t + 1) * cols]);
        }
        ids_per_slot.push(ids);
    }
    execute_engram_ids(shared, &ids_per_slot, count)
}

fn execute_engram_job_multislot(
    shared: &EngramSharedTables,
    histories: &[Vec<DeepSeek41EngramHistoryEntry>],
    positions: &[usize],
) -> Result<Vec<Vec<f32>>, FormatError> {
    let nel = shared.tables.len();
    let cols = shared.cols;
    let count = positions.len();
    let mut ids_per_slot = Vec::with_capacity(nel);
    for slot in 0..nel {
        let mut ids = vec![0u64; count * cols];
        for (t, (hist, &pos)) in histories.iter().zip(positions.iter()).enumerate() {
            shared.hash_position(hist, pos, slot, &mut ids[t * cols..(t + 1) * cols]);
        }
        ids_per_slot.push(ids);
    }
    execute_engram_ids(shared, &ids_per_slot, count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn push_kv_raw(buf: &mut Vec<u8>, key: &str, vtype: GgufValueType, payload: &[u8]) {
        push_str(buf, key);
        buf.extend_from_slice(&(vtype as u32).to_le_bytes());
        buf.extend_from_slice(payload);
    }

    fn push_tensor_info(buf: &mut Vec<u8>, name: &str, dims: &[u64], ggml_type: u32, offset: u64) {
        push_str(buf, name);
        buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&ggml_type.to_le_bytes());
        buf.extend_from_slice(&offset.to_le_bytes());
    }

    #[test]
    fn parse_gguf_header_magic() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&42u64.to_le_bytes());
        buf.extend_from_slice(&12u64.to_le_bytes());
        let h = GgufHeader::read_from(Cursor::new(buf)).unwrap();
        assert_eq!((h.version, h.tensor_count, h.kv_count), (3, 42, 12));
    }

    #[test]
    fn parse_full_gguf_v3_all_kv_types_and_clean_dtypes() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&5u64.to_le_bytes());
        buf.extend_from_slice(&13u64.to_le_bytes());

        push_kv_raw(&mut buf, "k.u8", GgufValueType::U8, &[250u8]);
        push_kv_raw(&mut buf, "k.i8", GgufValueType::I8, &[(-7i8) as u8]);
        push_kv_raw(
            &mut buf,
            "k.u16",
            GgufValueType::U16,
            &60_000u16.to_le_bytes(),
        );
        push_kv_raw(
            &mut buf,
            "k.i16",
            GgufValueType::I16,
            &(-1234i16).to_le_bytes(),
        );
        push_kv_raw(
            &mut buf,
            "general.alignment",
            GgufValueType::U32,
            &64u32.to_le_bytes(),
        );
        push_kv_raw(
            &mut buf,
            "k.i32",
            GgufValueType::I32,
            &(-99999i32).to_le_bytes(),
        );
        push_kv_raw(
            &mut buf,
            "k.f32",
            GgufValueType::F32,
            &3.25f32.to_le_bytes(),
        );
        push_kv_raw(&mut buf, "k.bool", GgufValueType::Bool, &[1u8]);
        let mut s_payload = Vec::new();
        push_str(&mut s_payload, "llama");
        push_kv_raw(
            &mut buf,
            "general.architecture",
            GgufValueType::String,
            &s_payload,
        );
        let mut arr_payload = Vec::new();
        arr_payload.extend_from_slice(&(GgufValueType::String as u32).to_le_bytes());
        arr_payload.extend_from_slice(&2u64.to_le_bytes());
        push_str(&mut arr_payload, "<s>");
        push_str(&mut arr_payload, "</s>");
        push_kv_raw(
            &mut buf,
            "tokenizer.ggml.tokens",
            GgufValueType::Array,
            &arr_payload,
        );
        push_kv_raw(
            &mut buf,
            "k.u64",
            GgufValueType::U64,
            &0x1122334455667788u64.to_le_bytes(),
        );
        push_kv_raw(
            &mut buf,
            "k.i64",
            GgufValueType::I64,
            &(-42i64).to_le_bytes(),
        );
        push_kv_raw(&mut buf, "k.f64", GgufValueType::F64, &6.5f64.to_le_bytes());

        let mut rel = 0u64;
        push_tensor_info(&mut buf, "t_f32", &[4], 0, rel);
        rel += 64;
        push_tensor_info(&mut buf, "t_f16", &[8], 1, rel);
        rel += 64;
        push_tensor_info(&mut buf, "t_bf16", &[8, 2], 30, rel);
        rel += 64;
        push_tensor_info(&mut buf, "t_q8_0", &[32, 2], 8, rel);
        rel += 128;
        push_tensor_info(&mut buf, "t_mxfp4", &[64, 3], 39, rel);
        let data_len = rel + 128;

        let pad = (64 - (buf.len() % 64)) % 64;
        buf.resize(buf.len() + pad, 0);
        let data_start = buf.len() as u64;
        buf.resize(buf.len() + data_len as usize, 0x5A);

        let gguf = GgufFile::read_from(&mut Cursor::new(&buf)).unwrap();
        assert_eq!(gguf.header.version, 3);
        assert_eq!(gguf.alignment, 64);
        assert_eq!(gguf.data_offset, data_start);
        assert_eq!(gguf.meta("k.u8").and_then(GgufValue::as_u8), Some(250));
        assert_eq!(gguf.meta("k.i8").and_then(GgufValue::as_i8), Some(-7));
        assert_eq!(gguf.meta("k.u16").and_then(GgufValue::as_u16), Some(60_000));
        assert_eq!(gguf.meta("k.i16").and_then(GgufValue::as_i16), Some(-1234));
        assert_eq!(gguf.meta("k.i32").and_then(GgufValue::as_i32), Some(-99999));
        assert_eq!(gguf.meta_f32("k.f32"), Some(3.25));
        assert_eq!(gguf.meta_bool("k.bool"), Some(true));
        assert_eq!(gguf.architecture(), Some("llama"));
        assert_eq!(gguf.meta_u64("k.u64"), Some(0x1122_3344_5566_7788));
        assert_eq!(gguf.meta("k.i64").and_then(GgufValue::as_i64), Some(-42));
        assert_eq!(gguf.meta_f64("k.f64"), Some(6.5));
        let toks = gguf
            .meta("tokenizer.ggml.tokens")
            .and_then(GgufValue::as_array)
            .unwrap();
        assert_eq!(toks.elem_type, GgufValueType::String);
        assert_eq!(toks.values.len(), 2);
        assert_eq!(toks.values[1].as_str(), Some("</s>"));

        assert_eq!(gguf.tensor("t_f32").unwrap().dtype, DType::F32);
        assert_eq!(gguf.tensor("t_f32").unwrap().byte_len, 16);
        assert_eq!(gguf.tensor("t_f16").unwrap().dtype, DType::F16);
        assert_eq!(gguf.tensor("t_f16").unwrap().byte_len, 16);
        assert_eq!(gguf.tensor("t_bf16").unwrap().dtype, DType::Bf16);
        assert_eq!(gguf.tensor("t_bf16").unwrap().byte_len, 32);
        assert_eq!(gguf.tensor("t_q8_0").unwrap().dtype, DType::Q8_0);
        assert_eq!(gguf.tensor("t_q8_0").unwrap().byte_len, 68);
        assert_eq!(gguf.tensor("t_mxfp4").unwrap().dtype, DType::MxFp4);
        assert_eq!(gguf.tensor("t_mxfp4").unwrap().byte_len, 102);
        assert_eq!(gguf.tensor_order.len(), 5);
    }

    #[test]
    fn rejects_unsupported_quants() {
        for bad_id in [2u32, 10, 11, 15, 16, 17, 18, 19, 21, 22, 23, 29] {
            let mut buf = Vec::new();
            buf.extend_from_slice(b"GGUF");
            buf.extend_from_slice(&3u32.to_le_bytes());
            buf.extend_from_slice(&1u64.to_le_bytes());
            buf.extend_from_slice(&0u64.to_le_bytes());
            push_tensor_info(&mut buf, "bad_w", &[256, 4], bad_id, 0);
            buf.resize(buf.len() + 4096, 0);
            let err = GgufFile::read_from(&mut Cursor::new(&buf)).unwrap_err();
            assert!(
                matches!(err, FormatError::UnsupportedDType(_)),
                "expected UnsupportedDType for ggml type {bad_id}, got {err:?}"
            );
        }
    }

    #[test]
    fn parses_k_quants_and_iq4_nl_with_exact_byte_lengths() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&4u64.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());

        let q4k_len = ggml_weight_format_byte_len(WeightFormat::Q4K, &[256, 3]).unwrap();
        let q5k_len = ggml_weight_format_byte_len(WeightFormat::Q5K, &[512, 2]).unwrap();
        let q6k_len = ggml_weight_format_byte_len(WeightFormat::Q6K, &[256, 4]).unwrap();
        let iq4_len = ggml_weight_format_byte_len(WeightFormat::Iq4Nl, &[64, 5]).unwrap();
        assert_eq!(q4k_len, 144 * 3);
        assert_eq!(q5k_len, 176 * 4);
        assert_eq!(q6k_len, 210 * 4);
        assert_eq!(iq4_len, 18 * 10);

        let off0 = 0u64;
        let off1 = align_up(off0 + q4k_len, 32).unwrap();
        let off2 = align_up(off1 + q5k_len, 32).unwrap();
        let off3 = align_up(off2 + q6k_len, 32).unwrap();
        let total_data = align_up(off3 + iq4_len, 32).unwrap();

        push_tensor_info(&mut buf, "w_q4k", &[256, 3], 12, off0);
        push_tensor_info(&mut buf, "w_q5k", &[512, 2], 13, off1);
        push_tensor_info(&mut buf, "w_q6k", &[256, 4], 14, off2);
        push_tensor_info(&mut buf, "w_iq4", &[64, 5], 20, off3);

        let pad = (32 - (buf.len() % 32)) % 32;
        buf.resize(buf.len() + pad, 0);
        let data_start = buf.len();
        buf.resize(data_start + total_data as usize, 0);

        for (off, len, seed) in [
            (off0, q4k_len, 0x11u8),
            (off1, q5k_len, 0x22u8),
            (off2, q6k_len, 0x33u8),
            (off3, iq4_len, 0x44u8),
        ] {
            for i in 0..(len as usize) {
                buf[data_start + off as usize + i] = seed.wrapping_add((i % 251) as u8);
            }
        }

        let path = std::env::temp_dir().join(format!(
            "caldera_gguf_kquant_test_{}.gguf",
            std::process::id()
        ));
        std::fs::write(&path, &buf).unwrap();
        let gguf = GgufFile::open(&path).unwrap();

        assert_eq!(gguf.tensor_weight_format("w_q4k"), Some(WeightFormat::Q4K));
        assert_eq!(gguf.tensor_weight_format("w_q5k"), Some(WeightFormat::Q5K));
        assert_eq!(gguf.tensor_weight_format("w_q6k"), Some(WeightFormat::Q6K));
        assert_eq!(
            gguf.tensor_weight_format("w_iq4"),
            Some(WeightFormat::Iq4Nl)
        );
        assert_eq!(gguf.tensor_meta("w_q4k").unwrap().ggml_type, 12);
        assert_eq!(gguf.tensor_meta("w_q5k").unwrap().ggml_type, 13);
        assert_eq!(gguf.tensor_meta("w_q6k").unwrap().ggml_type, 14);
        assert_eq!(gguf.tensor_meta("w_iq4").unwrap().ggml_type, 20);
        assert_eq!(gguf.tensor("w_q4k").unwrap().byte_len, q4k_len);
        assert_eq!(gguf.tensor("w_q5k").unwrap().byte_len, q5k_len);
        assert_eq!(gguf.tensor("w_q6k").unwrap().byte_len, q6k_len);
        assert_eq!(gguf.tensor("w_iq4").unwrap().byte_len, iq4_len);

        let b_q4 = gguf.read_tensor_bytes("w_q4k").unwrap();
        let b_q5 = gguf.read_tensor_bytes("w_q5k").unwrap();
        let b_q6 = gguf.read_tensor_bytes("w_q6k").unwrap();
        let b_iq = gguf.read_tensor_bytes("w_iq4").unwrap();
        let _ = std::fs::remove_file(&path);

        assert_eq!(b_q4.len(), q4k_len as usize);
        assert_eq!(b_q4[0], 0x11);
        assert_eq!(b_q5.len(), q5k_len as usize);
        assert_eq!(b_q5[0], 0x22);
        assert_eq!(b_q6.len(), q6k_len as usize);
        assert_eq!(b_q6[0], 0x33);
        assert_eq!(b_iq.len(), iq4_len as usize);
        assert_eq!(b_iq[0], 0x44);
    }

    #[test]
    fn extract_tokenizer_meta_reads_all_fields() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&11u64.to_le_bytes());

        let push_s = |out: &mut Vec<u8>, k: &str, v: &str| {
            let mut p = Vec::new();
            push_str(&mut p, v);
            push_kv_raw(out, k, GgufValueType::String, &p);
        };
        push_s(&mut buf, "general.architecture", "qwen3");
        push_s(&mut buf, "general.name", "qwen3-test");
        push_s(&mut buf, "tokenizer.ggml.model", "gpt2");
        push_s(
            &mut buf,
            "tokenizer.chat_template",
            "{{ messages[0].content }}",
        );
        push_kv_raw(
            &mut buf,
            "tokenizer.ggml.bos_token_id",
            GgufValueType::U32,
            &0u32.to_le_bytes(),
        );
        push_kv_raw(
            &mut buf,
            "tokenizer.ggml.eos_token_id",
            GgufValueType::U32,
            &1u32.to_le_bytes(),
        );
        push_kv_raw(
            &mut buf,
            "tokenizer.ggml.add_bos_token",
            GgufValueType::Bool,
            &[0u8],
        );

        let mut tok_arr = Vec::new();
        tok_arr.extend_from_slice(&(GgufValueType::String as u32).to_le_bytes());
        tok_arr.extend_from_slice(&3u64.to_le_bytes());
        push_str(&mut tok_arr, "<|im_start|>");
        push_str(&mut tok_arr, "<|im_end|>");
        push_str(&mut tok_arr, "hi");
        push_kv_raw(
            &mut buf,
            "tokenizer.ggml.tokens",
            GgufValueType::Array,
            &tok_arr,
        );

        let mut score_arr = Vec::new();
        score_arr.extend_from_slice(&(GgufValueType::F32 as u32).to_le_bytes());
        score_arr.extend_from_slice(&3u64.to_le_bytes());
        for s in [-1.0f32, -2.0, -0.5] {
            score_arr.extend_from_slice(&s.to_le_bytes());
        }
        push_kv_raw(
            &mut buf,
            "tokenizer.ggml.scores",
            GgufValueType::Array,
            &score_arr,
        );

        let mut type_arr = Vec::new();
        type_arr.extend_from_slice(&(GgufValueType::I32 as u32).to_le_bytes());
        type_arr.extend_from_slice(&3u64.to_le_bytes());
        for t in [3i32, 3, 1] {
            type_arr.extend_from_slice(&t.to_le_bytes());
        }
        push_kv_raw(
            &mut buf,
            "tokenizer.ggml.token_type",
            GgufValueType::Array,
            &type_arr,
        );

        let mut merge_arr = Vec::new();
        merge_arr.extend_from_slice(&(GgufValueType::String as u32).to_le_bytes());
        merge_arr.extend_from_slice(&1u64.to_le_bytes());
        push_str(&mut merge_arr, "h i");
        push_kv_raw(
            &mut buf,
            "tokenizer.ggml.merges",
            GgufValueType::Array,
            &merge_arr,
        );

        let gguf = GgufFile::read_from(&mut Cursor::new(&buf)).unwrap();
        let meta = gguf.extract_tokenizer_meta().unwrap();
        assert_eq!(meta.model, "gpt2");
        assert_eq!(meta.architecture.as_deref(), Some("qwen3"));
        assert_eq!(meta.name.as_deref(), Some("qwen3-test"));
        assert_eq!(meta.tokens, vec!["<|im_start|>", "<|im_end|>", "hi"]);
        assert_eq!(meta.scores, vec![-1.0, -2.0, -0.5]);
        assert_eq!(meta.token_type, vec![3, 3, 1]);
        assert_eq!(meta.merges, vec!["h i"]);
        assert_eq!(meta.bos_token_id, Some(0));
        assert_eq!(meta.eos_token_id, Some(1));
        assert_eq!(meta.add_bos_token, Some(false));
        assert_eq!(
            meta.chat_template.as_deref(),
            Some("{{ messages[0].content }}")
        );
    }

    #[test]
    fn malformed_kquant_and_overflow_gguf_cases_fail_cleanly() {
        for (ggml_id, bad_dim) in [(12u32, 128u64), (13, 64), (14, 255), (20, 16)] {
            let mut buf = Vec::new();
            buf.extend_from_slice(b"GGUF");
            buf.extend_from_slice(&3u32.to_le_bytes());
            buf.extend_from_slice(&1u64.to_le_bytes());
            buf.extend_from_slice(&0u64.to_le_bytes());
            push_tensor_info(&mut buf, "misaligned_k", &[bad_dim, 2], ggml_id, 0);
            buf.resize(buf.len() + 4096, 0);
            assert!(GgufFile::read_from(&mut Cursor::new(&buf)).is_err());
        }

        let mut ovf = Vec::new();
        ovf.extend_from_slice(b"GGUF");
        ovf.extend_from_slice(&3u32.to_le_bytes());
        ovf.extend_from_slice(&1u64.to_le_bytes());
        ovf.extend_from_slice(&0u64.to_le_bytes());
        push_tensor_info(&mut ovf, "ovf_dim", &[256, u64::MAX / 2], 14, 0);
        ovf.resize(ovf.len() + 4096, 0);
        assert!(GgufFile::read_from(&mut Cursor::new(&ovf)).is_err());

        let mut rel_ovf = Vec::new();
        rel_ovf.extend_from_slice(b"GGUF");
        rel_ovf.extend_from_slice(&3u32.to_le_bytes());
        rel_ovf.extend_from_slice(&1u64.to_le_bytes());
        rel_ovf.extend_from_slice(&0u64.to_le_bytes());
        push_tensor_info(&mut rel_ovf, "ovf_rel", &[256, 1], 12, u64::MAX - 8);
        rel_ovf.resize(rel_ovf.len() + 4096, 0);
        assert!(GgufFile::read_from(&mut Cursor::new(&rel_ovf)).is_err());

        let mut trunc = Vec::new();
        trunc.extend_from_slice(b"GGUF");
        trunc.extend_from_slice(&3u32.to_le_bytes());
        trunc.extend_from_slice(&1u64.to_le_bytes());
        trunc.extend_from_slice(&0u64.to_le_bytes());
        push_tensor_info(&mut trunc, "trunc_q6k", &[256, 1], 14, 0);
        let pad = (32 - (trunc.len() % 32)) % 32;
        trunc.resize(trunc.len() + pad + 209, 0);
        assert!(GgufFile::read_from(&mut Cursor::new(&trunc)).is_err());
    }

    #[test]
    fn gguf_v2_supported_and_real_files_checked() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        push_tensor_info(&mut buf, "v2_w", &[32], 39, 0);
        let pad = (32 - (buf.len() % 32)) % 32;
        buf.resize(buf.len() + pad + 32, 0);
        let gguf = GgufFile::read_from(&mut Cursor::new(&buf)).unwrap();
        assert_eq!(gguf.header.version, 2);
        assert_eq!(gguf.tensor("v2_w").unwrap().dtype, DType::MxFp4);
        assert_eq!(gguf.tensor("v2_w").unwrap().byte_len, 17);

        if let Some(bf16_os) = std::env::var_os("CALDERA_TEST_GGUF_BF16") {
            let real_bf16 = Path::new(&bf16_os);
            if real_bf16.is_file() {
                let f = GgufFile::open(real_bf16).unwrap();
                assert!(f.header.tensor_count > 0);
                assert!(!f.tensors.is_empty());
            }
        }
        if let Some(q2k_os) = std::env::var_os("CALDERA_TEST_GGUF_Q2K") {
            let real_kquant = Path::new(&q2k_os);
            if real_kquant.is_file() {
                let err = GgufFile::open(real_kquant).unwrap_err();
                assert!(matches!(err, FormatError::UnsupportedDType(_)));
            }
        }
    }

    #[test]
    fn gguf_nested_array_file_read_and_hf_config_conversion() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&9u64.to_le_bytes());

        let mut arch = Vec::new();
        push_str(&mut arch, "qwen3");
        push_kv_raw(
            &mut buf,
            "general.architecture",
            GgufValueType::String,
            &arch,
        );
        push_kv_raw(
            &mut buf,
            "qwen3.embedding_length",
            GgufValueType::U32,
            &2048u32.to_le_bytes(),
        );
        push_kv_raw(
            &mut buf,
            "qwen3.block_count",
            GgufValueType::U32,
            &28u32.to_le_bytes(),
        );
        push_kv_raw(
            &mut buf,
            "qwen3.attention.head_count",
            GgufValueType::U32,
            &16u32.to_le_bytes(),
        );
        push_kv_raw(
            &mut buf,
            "qwen3.attention.head_count_kv",
            GgufValueType::U32,
            &8u32.to_le_bytes(),
        );
        push_kv_raw(
            &mut buf,
            "qwen3.feed_forward_length",
            GgufValueType::U32,
            &6144u32.to_le_bytes(),
        );
        push_kv_raw(
            &mut buf,
            "qwen3.vocab_size",
            GgufValueType::U32,
            &151_936u32.to_le_bytes(),
        );
        push_kv_raw(
            &mut buf,
            "qwen3.rope.freq_base",
            GgufValueType::F32,
            &1_000_000.0f32.to_le_bytes(),
        );

        let mut nested = Vec::new();
        nested.extend_from_slice(&(GgufValueType::Array as u32).to_le_bytes());
        nested.extend_from_slice(&2u64.to_le_bytes());
        for pair in [[1u32, 2u32], [3u32, 4u32]] {
            nested.extend_from_slice(&(GgufValueType::U32 as u32).to_le_bytes());
            nested.extend_from_slice(&2u64.to_le_bytes());
            for v in pair {
                nested.extend_from_slice(&v.to_le_bytes());
            }
        }
        push_kv_raw(&mut buf, "custom.nested", GgufValueType::Array, &nested);

        push_tensor_info(&mut buf, "token_embd.weight", &[32, 1], 8, 0);
        let pad = (32 - (buf.len() % 32)) % 32;
        buf.resize(buf.len() + pad, 0);
        let payload: Vec<u8> = (0..34u8).map(|i| i.wrapping_mul(3)).collect();
        buf.extend_from_slice(&payload);

        let path = std::env::temp_dir().join("caldera_gguf_nested_test.gguf");
        std::fs::write(&path, &buf).unwrap();
        let gguf = GgufFile::open(&path).unwrap();
        let read_back = gguf.read_tensor_bytes("token_embd.weight").unwrap();
        let _ = std::fs::remove_file(&path);

        assert_eq!(read_back, payload);
        let arr = gguf
            .meta("custom.nested")
            .and_then(GgufValue::as_array)
            .unwrap();
        assert_eq!(arr.elem_type, GgufValueType::Array);
        assert_eq!(arr.values.len(), 2);
        assert_eq!(
            arr.values[1].as_array().unwrap().values[1].as_u32(),
            Some(4)
        );

        let hf = gguf.to_hf_config().unwrap();
        assert_eq!(hf.model_family, HfModelFamily::Qwen3);
        assert_eq!(hf.hidden_size, 2048);
        assert_eq!(hf.num_hidden_layers, 28);
        assert_eq!(hf.num_attention_heads, 16);
        assert_eq!(hf.num_key_value_heads, 8);
        assert_eq!(hf.intermediate_size, 6144);
        assert_eq!(hf.vocab_size, 151_936);
        assert!(hf.tie_word_embeddings);
        assert!(hf.qk_norm);
    }

    #[test]
    fn gguf_nvfp4_dtype_and_malformed_oom_bounds() {
        assert_eq!(parse_ggml_dtype(40).unwrap(), DType::NvFp4);
        let mut nv = Vec::new();
        nv.extend_from_slice(b"GGUF");
        nv.extend_from_slice(&3u32.to_le_bytes());
        nv.extend_from_slice(&1u64.to_le_bytes());
        nv.extend_from_slice(&0u64.to_le_bytes());
        push_tensor_info(&mut nv, "w_nvfp4", &[32, 2], 40, 0);
        let pad = (32 - (nv.len() % 32)) % 32;
        nv.resize(nv.len() + pad + 36, 0);
        let parsed_nv = GgufFile::read_from(&mut Cursor::new(&nv)).unwrap();
        assert_eq!(parsed_nv.tensor("w_nvfp4").unwrap().dtype, DType::NvFp4);
        assert_eq!(parsed_nv.tensor("w_nvfp4").unwrap().byte_len, 36);

        let mut bad_kv_cnt = Vec::new();
        bad_kv_cnt.extend_from_slice(b"GGUF");
        bad_kv_cnt.extend_from_slice(&3u32.to_le_bytes());
        bad_kv_cnt.extend_from_slice(&0u64.to_le_bytes());
        bad_kv_cnt.extend_from_slice(&u64::MAX.to_le_bytes());
        assert!(GgufHeader::read_from(Cursor::new(&bad_kv_cnt)).is_err());
        assert!(GgufFile::read_from(&mut Cursor::new(&bad_kv_cnt)).is_err());

        let mut bad_str = Vec::new();
        bad_str.extend_from_slice(b"GGUF");
        bad_str.extend_from_slice(&3u32.to_le_bytes());
        bad_str.extend_from_slice(&0u64.to_le_bytes());
        bad_str.extend_from_slice(&1u64.to_le_bytes());
        bad_str.extend_from_slice(&(32u64 << 20).to_le_bytes());
        bad_str.extend_from_slice(&[b'a'; 16]);
        assert!(GgufFile::read_from(&mut Cursor::new(&bad_str)).is_err());

        let mut bad_arr = Vec::new();
        bad_arr.extend_from_slice(b"GGUF");
        bad_arr.extend_from_slice(&3u32.to_le_bytes());
        bad_arr.extend_from_slice(&0u64.to_le_bytes());
        bad_arr.extend_from_slice(&1u64.to_le_bytes());
        push_str(&mut bad_arr, "a");
        bad_arr.extend_from_slice(&(GgufValueType::Array as u32).to_le_bytes());
        bad_arr.extend_from_slice(&(GgufValueType::U64 as u32).to_le_bytes());
        bad_arr.extend_from_slice(&1_000_000u64.to_le_bytes());
        assert!(GgufFile::read_from(&mut Cursor::new(&bad_arr)).is_err());
    }

    fn build_synthetic_gguf(
        kvs: &[(&str, GgufValueType, Vec<u8>)],
        tensors: &[(&str, &[u64], u32, &[u8])],
    ) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for (k, vt, payload) in kvs {
            push_kv_raw(&mut buf, k, *vt, payload);
        }
        let mut rel = 0u64;
        let mut offsets = Vec::with_capacity(tensors.len());
        for (name, dims, gtype, payload) in tensors {
            push_tensor_info(&mut buf, name, dims, *gtype, rel);
            offsets.push(rel);
            rel = align_up(rel + payload.len() as u64, 32).unwrap();
        }
        let pad = (32 - (buf.len() % 32)) % 32;
        buf.resize(buf.len() + pad, 0);
        let data_start = buf.len();
        buf.resize(data_start + rel as usize, 0);
        for (idx, (_, _, _, payload)) in tensors.iter().enumerate() {
            let start = data_start + offsets[idx] as usize;
            buf[start..start + payload.len()].copy_from_slice(payload);
        }
        buf
    }

    fn kv_str(s: &str) -> Vec<u8> {
        let mut out = Vec::new();
        push_str(&mut out, s);
        out
    }

    fn kv_u32_arr(vals: &[u32]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&(GgufValueType::U32 as u32).to_le_bytes());
        out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn kv_u64_arr(vals: &[u64]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&(GgufValueType::U64 as u32).to_le_bytes());
        out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    #[test]
    fn multi_shard_gguf_open_cross_shard_reads_and_error_cases() {
        let dir =
            std::env::temp_dir().join(format!("caldera_gguf_sharded_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let p1 = dir.join("qwen4-test-00001-of-00003.gguf");
        let p2 = dir.join("qwen4-test-00002-of-00003.gguf");
        let p3 = dir.join("qwen4-test-00003-of-00003.gguf");

        let d0: Vec<u8> = (0..64u8).map(|i| i.wrapping_add(0x10)).collect();
        let d1: Vec<u8> = (0..68u8).map(|i| i.wrapping_add(0x40)).collect();
        let d2: Vec<u8> = (0..144u8).map(|i| i.wrapping_add(0x80)).collect();
        let d3: Vec<u8> = (0..32u8).map(|i| i.wrapping_add(0xc0)).collect();

        let s1 = build_synthetic_gguf(
            &[
                (
                    "general.architecture",
                    GgufValueType::String,
                    kv_str("qwen3moe"),
                ),
                ("split.no", GgufValueType::U16, 0u16.to_le_bytes().to_vec()),
                (
                    "split.count",
                    GgufValueType::U16,
                    3u16.to_le_bytes().to_vec(),
                ),
                (
                    "split.tensors.count",
                    GgufValueType::I32,
                    4i32.to_le_bytes().to_vec(),
                ),
            ],
            &[("token_embd.weight", &[16, 2], 30, &d0)],
        );
        let s2 = build_synthetic_gguf(
            &[
                ("split.no", GgufValueType::U16, 1u16.to_le_bytes().to_vec()),
                (
                    "split.count",
                    GgufValueType::U16,
                    3u16.to_le_bytes().to_vec(),
                ),
                (
                    "split.tensors.count",
                    GgufValueType::I32,
                    4i32.to_le_bytes().to_vec(),
                ),
            ],
            &[("blk.0.attn_q.weight", &[32, 2], 8, &d1)],
        );
        let s3 = build_synthetic_gguf(
            &[
                ("split.no", GgufValueType::U16, 2u16.to_le_bytes().to_vec()),
                (
                    "split.count",
                    GgufValueType::U16,
                    3u16.to_le_bytes().to_vec(),
                ),
                (
                    "split.tensors.count",
                    GgufValueType::I32,
                    4i32.to_le_bytes().to_vec(),
                ),
            ],
            &[
                ("blk.0.ffn_gate_exps.weight", &[256, 1, 1], 12, &d2),
                ("per_layer_token_embd.weight", &[8, 4], 43, &d3),
            ],
        );

        std::fs::write(&p1, &s1).unwrap();
        std::fs::write(&p2, &s2).unwrap();
        std::fs::write(&p3, &s3).unwrap();

        let single = GgufFile::open_single(&p1).unwrap();
        assert_eq!(single.shard_count(), 1);
        assert_eq!(single.tensors.len(), 1);
        assert!(single.tensor("blk.0.attn_q.weight").is_none());

        for entry_path in [&p1, &p2] {
            let sharded = GgufFile::open(entry_path).unwrap();
            assert_eq!(sharded.shard_count(), 3);
            assert_eq!(
                sharded.shard_paths,
                vec![p1.clone(), p2.clone(), p3.clone()]
            );
            assert_eq!(sharded.header.tensor_count, 4);
            assert_eq!(sharded.architecture(), Some("qwen3moe"));
            assert_eq!(
                sharded
                    .tensor_meta("token_embd.weight")
                    .unwrap()
                    .shard_index,
                0
            );
            assert_eq!(
                sharded
                    .tensor_meta("blk.0.attn_q.weight")
                    .unwrap()
                    .shard_index,
                1
            );
            assert_eq!(
                sharded
                    .tensor_meta("blk.0.ffn_gate_exps.weight")
                    .unwrap()
                    .shard_index,
                2
            );
            assert_eq!(
                sharded
                    .tensor_meta("per_layer_token_embd.weight")
                    .unwrap()
                    .shard_index,
                2
            );
            assert_eq!(
                sharded.tensor_weight_format("per_layer_token_embd.weight"),
                Some(WeightFormat::Fp8E4m3)
            );

            let (lp0, _, ll0) = sharded.tensor_file_location("token_embd.weight").unwrap();
            let (lp1, _, ll1) = sharded.tensor_file_location("blk.0.attn_q.weight").unwrap();
            let (lp2, _, ll2) = sharded
                .tensor_file_location("blk.0.ffn_gate_exps.weight")
                .unwrap();
            assert_eq!(lp0, p1.as_path());
            assert_eq!(lp1, p2.as_path());
            assert_eq!(lp2, p3.as_path());
            assert_eq!((ll0, ll1, ll2), (64, 68, 144));

            assert_eq!(sharded.read_tensor_bytes("token_embd.weight").unwrap(), d0);
            assert_eq!(
                sharded.read_tensor_bytes("blk.0.attn_q.weight").unwrap(),
                d1
            );
            assert_eq!(
                sharded
                    .read_tensor_bytes("blk.0.ffn_gate_exps.weight")
                    .unwrap(),
                d2
            );
            assert_eq!(
                sharded
                    .read_tensor_bytes("per_layer_token_embd.weight")
                    .unwrap(),
                d3
            );
        }

        let s2_dup = build_synthetic_gguf(
            &[
                ("split.no", GgufValueType::U16, 1u16.to_le_bytes().to_vec()),
                (
                    "split.count",
                    GgufValueType::U16,
                    3u16.to_le_bytes().to_vec(),
                ),
                (
                    "split.tensors.count",
                    GgufValueType::I32,
                    4i32.to_le_bytes().to_vec(),
                ),
            ],
            &[("token_embd.weight", &[16, 2], 30, &d0)],
        );
        std::fs::write(&p2, &s2_dup).unwrap();
        let dup_err = GgufFile::open(&p1).unwrap_err();
        assert!(dup_err.to_string().contains("duplicate"));

        std::fs::remove_file(&p2).unwrap();
        let miss_err = GgufFile::open(&p1).unwrap_err();
        assert!(miss_err.to_string().contains("missing GGUF shard"));
        let miss_sharded_err = GgufFile::open_sharded(&p1).unwrap_err();
        assert!(miss_sharded_err.to_string().contains("missing GGUF shard"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn qwen4exp_full_metadata_ple_3d_exps_and_qwen35moe_hf_config() {
        let dir =
            std::env::temp_dir().join(format!("caldera_gguf_qwen4exp_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("qwen3_8_flash_next.gguf");

        let gate_exps_len = ggml_weight_format_byte_len(WeightFormat::Q4K, &[256, 16, 4]).unwrap();
        let up_exps_len = ggml_weight_format_byte_len(WeightFormat::Q4K, &[256, 16, 4]).unwrap();
        let down_exps_len = ggml_weight_format_byte_len(WeightFormat::Q6K, &[256, 256, 4]).unwrap();
        let gate_up_len = ggml_weight_format_byte_len(WeightFormat::Q5K, &[256, 32, 4]).unwrap();
        let ple_len = ggml_weight_format_byte_len(WeightFormat::Fp8E4m3, &[64, 512]).unwrap();
        assert_eq!(gate_exps_len, 144 * 16 * 4);
        assert_eq!(up_exps_len, 144 * 16 * 4);
        assert_eq!(down_exps_len, 210 * 256 * 4);
        assert_eq!(gate_up_len, 176 * 32 * 4);
        assert_eq!(ple_len, 64 * 512);

        let gate_data: Vec<u8> = (0..gate_exps_len as usize)
            .map(|i| (i % 251) as u8)
            .collect();
        let up_data = vec![0x22u8; up_exps_len as usize];
        let down_data = vec![0x33u8; down_exps_len as usize];
        let gate_up_data = vec![0x44u8; gate_up_len as usize];
        let ple_data = vec![0x55u8; ple_len as usize];
        let ple_scale_data = 0.25f32.to_le_bytes().to_vec();

        let base_kvs = vec![
            (
                "general.architecture",
                GgufValueType::String,
                kv_str("qwen4exp"),
            ),
            (
                "qwen4exp.embedding_length",
                GgufValueType::U32,
                2048u32.to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.block_count",
                GgufValueType::U32,
                8u32.to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.nextn_predict_layers",
                GgufValueType::U32,
                1u32.to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.vocab_size",
                GgufValueType::U32,
                151_936u32.to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.context_length",
                GgufValueType::U32,
                262_144u32.to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.attention.layer_norm_rms_epsilon",
                GgufValueType::F32,
                1e-6f32.to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.rope.freq_base",
                GgufValueType::F32,
                10_000_000.0f32.to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.rope.dimension_count",
                GgufValueType::U32,
                64u32.to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.rope.dimension_sections",
                GgufValueType::Array,
                kv_u32_arr(&[11, 11, 10, 0]),
            ),
            (
                "qwen4exp.hyper_connection.count",
                GgufValueType::U32,
                4u32.to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.hyper_connection.low_rank",
                GgufValueType::U32,
                64u32.to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.expert_count",
                GgufValueType::U32,
                128u32.to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.expert_used_count",
                GgufValueType::U32,
                8u32.to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.expert_feed_forward_length",
                GgufValueType::U32,
                512u32.to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.expert_shared_feed_forward_length",
                GgufValueType::U32,
                1024u32.to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.ssm.conv_kernel",
                GgufValueType::U32,
                4u32.to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.ssm.inner_size",
                GgufValueType::U32,
                4096u32.to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.ssm.state_size",
                GgufValueType::U32,
                128u32.to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.ssm.time_step_rank",
                GgufValueType::U32,
                32u32.to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.ssm.group_count",
                GgufValueType::U32,
                16u32.to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.attention.head_count",
                GgufValueType::U32,
                32u32.to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.attention.head_count_kv",
                GgufValueType::U32,
                4u32.to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.attention.key_length",
                GgufValueType::U32,
                128u32.to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.attention.value_length",
                GgufValueType::U32,
                128u32.to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.attention.compress_ratios",
                GgufValueType::Array,
                kv_u32_arr(&[0, 0, 0, 4, 0, 0, 0, 4, 4]),
            ),
            (
                "qwen4exp.attention.indexer.head_count",
                GgufValueType::U32,
                4u32.to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.attention.indexer.key_length",
                GgufValueType::U32,
                128u32.to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.attention.indexer.top_k",
                GgufValueType::U32,
                1024u32.to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.ple.layers",
                GgufValueType::Array,
                kv_u32_arr(&[1]),
            ),
            (
                "qwen4exp.ple.ngram_size",
                GgufValueType::U32,
                3u32.to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.ple.heads_per_ngram",
                GgufValueType::U32,
                2u32.to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.ple.conv_kernel",
                GgufValueType::U32,
                4u32.to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.ple.layer_multipliers",
                GgufValueType::Array,
                kv_u64_arr(&[10007, 20011, 30013]),
            ),
            (
                "qwen4exp.ple.head_offsets",
                GgufValueType::Array,
                kv_u64_arr(&[0, 100, 200, 350]),
            ),
            (
                "qwen4exp.ple.head_vocab_sizes",
                GgufValueType::Array,
                kv_u64_arr(&[100, 100, 150, 120]),
            ),
            (
                "qwen4exp.ple.eos_token_id",
                GgufValueType::U32,
                151_645u32.to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.ple.image_token_id",
                GgufValueType::U32,
                151_655u32.to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.embedding_length_per_layer_input",
                GgufValueType::U32,
                64u32.to_le_bytes().to_vec(),
            ),
        ];

        let raw = build_synthetic_gguf(
            &base_kvs,
            &[
                ("blk.0.ffn_gate_exps.weight", &[256, 16, 4], 12, &gate_data),
                ("blk.0.ffn_up_exps.weight", &[256, 16, 4], 12, &up_data),
                ("blk.0.ffn_down_exps.weight", &[256, 256, 4], 14, &down_data),
                (
                    "blk.0.ffn_gate_up_exps.weight",
                    &[256, 32, 4],
                    13,
                    &gate_up_data,
                ),
                ("per_layer_token_embd.weight", &[64, 512], 43, &ple_data),
                ("per_layer_token_embd.scale", &[1], 0, &ple_scale_data),
            ],
        );
        std::fs::write(&path, &raw).unwrap();

        let gguf = GgufFile::open(&path).unwrap();
        assert_eq!(parse_ggml_dtype(43).unwrap(), DType::Fp8E4m3);
        assert_eq!(parse_ggml_weight_format(43).unwrap(), WeightFormat::Fp8E4m3);

        let q4 = gguf.parse_qwen4exp_meta().unwrap();
        assert_eq!(q4.architecture, "qwen4exp");
        assert_eq!(q4.embedding_length, 2048);
        assert_eq!(q4.block_count, 8);
        assert_eq!(q4.nextn_predict_layers, 1);
        assert_eq!(q4.vocab_size, 151_936);
        assert_eq!(q4.context_length, 262_144);
        assert!((q4.rms_norm_eps - 1e-6).abs() < 1e-12);
        assert!((q4.rope_freq_base - 10_000_000.0).abs() < 1.0);
        assert_eq!(q4.rope_dimension_count, 64);
        assert_eq!(q4.rope_dimension_sections, [11, 11, 10, 0]);
        assert_eq!(q4.hyper_connection_count, 4);
        assert_eq!(q4.hyper_connection_low_rank, 64);
        assert_eq!(q4.expert_count, 128);
        assert_eq!(q4.expert_used_count, 8);
        assert_eq!(q4.expert_feed_forward_length, 512);
        assert_eq!(q4.expert_shared_feed_forward_length, 1024);
        assert_eq!(q4.ssm_conv_kernel, 4);
        assert_eq!(q4.ssm_inner_size, 4096);
        assert_eq!(q4.ssm_state_size, 128);
        assert_eq!(q4.ssm_time_step_rank, 32);
        assert_eq!(q4.ssm_group_count, 16);
        assert_eq!(q4.attention_head_count, 32);
        assert_eq!(q4.attention_head_count_kv, 4);
        assert_eq!(q4.attention_key_length, 128);
        assert_eq!(q4.attention_value_length, 128);
        assert_eq!(
            q4.attention_compress_ratios,
            vec![0, 0, 0, 4, 0, 0, 0, 4, 4]
        );
        assert_eq!(q4.indexer_head_count, 4);
        assert_eq!(q4.indexer_key_length, 128);
        assert_eq!(q4.indexer_top_k, 1024);
        assert_eq!(q4.indexer_kpool, 4);
        assert_eq!(
            q4.recurrent_layers,
            vec![true, true, true, false, true, true, true, false, false]
        );

        let ple = q4.ple.as_ref().unwrap();
        assert_eq!(ple.layers, vec![1]);
        assert_eq!(ple.ngram_size, 3);
        assert_eq!(ple.heads_per_ngram, 2);
        assert_eq!(ple.total_heads(), 4);
        assert_eq!(ple.conv_kernel, 4);
        assert_eq!(ple.embedding_length_per_layer_input, 64);
        assert_eq!(ple.layer_multipliers, vec![10007, 20011, 30013]);
        assert_eq!(ple.head_offsets, vec![0, 100, 200, 350]);
        assert_eq!(ple.head_vocab_sizes, vec![100, 100, 150, 120]);
        assert_eq!(ple.min_table_rows(), 470);
        assert_eq!(ple.eos_token_id, 151_645);
        assert_eq!(ple.image_token_id, Some(151_655));
        assert_eq!(ple.embd_token_id(), 151_655);

        let (gp, g_base, g_len) = gguf
            .tensor_file_location("blk.0.ffn_gate_exps.weight")
            .unwrap();
        assert_eq!(gp, path.as_path());
        assert_eq!(g_len, gate_exps_len);
        let (ep, e2_off, e2_len) = gguf
            .tensor_expert_slice_location("blk.0.ffn_gate_exps.weight", 2)
            .unwrap();
        assert_eq!(ep, path.as_path());
        assert_eq!(e2_len, 144 * 16);
        assert_eq!(e2_off, g_base + 2 * 144 * 16);
        assert!(
            gguf.tensor_expert_slice_location("blk.0.ffn_gate_exps.weight", 4)
                .is_err()
        );

        let mut bad_overlap = gguf.clone();
        bad_overlap.metadata.insert(
            "qwen4exp.ple.head_offsets".into(),
            GgufValue::Array(GgufArray {
                elem_type: GgufValueType::U64,
                values: vec![
                    GgufValue::U64(0),
                    GgufValue::U64(50),
                    GgufValue::U64(200),
                    GgufValue::U64(350),
                ],
            }),
        );
        assert!(bad_overlap.parse_qwen4exp_meta().is_err());

        let reg = crate::BasaltArchRegistry::builtin();
        assert_eq!(
            reg.lookup("qwen4exp").unwrap().family,
            crate::ArchFamily::Qwen4
        );
        assert_eq!(
            reg.lookup("qwen3_8_flash_next").unwrap().family,
            crate::ArchFamily::Qwen4
        );
        assert_eq!(
            reg.lookup("qwen35moe").unwrap().family,
            crate::ArchFamily::HybridRecurrent
        );

        for arch_name in ["qwen3moe", "qwen35moe", "qwen3next"] {
            let raw_q3 = build_synthetic_gguf(
                &[
                    (
                        "general.architecture",
                        GgufValueType::String,
                        kv_str(arch_name),
                    ),
                    (
                        &format!("{arch_name}.embedding_length"),
                        GgufValueType::U32,
                        2048u32.to_le_bytes().to_vec(),
                    ),
                    (
                        &format!("{arch_name}.block_count"),
                        GgufValueType::U32,
                        48u32.to_le_bytes().to_vec(),
                    ),
                    (
                        &format!("{arch_name}.attention.head_count"),
                        GgufValueType::U32,
                        32u32.to_le_bytes().to_vec(),
                    ),
                    (
                        &format!("{arch_name}.attention.head_count_kv"),
                        GgufValueType::U32,
                        4u32.to_le_bytes().to_vec(),
                    ),
                    (
                        &format!("{arch_name}.attention.key_length"),
                        GgufValueType::U32,
                        128u32.to_le_bytes().to_vec(),
                    ),
                    (
                        &format!("{arch_name}.expert_count"),
                        GgufValueType::U32,
                        128u32.to_le_bytes().to_vec(),
                    ),
                    (
                        &format!("{arch_name}.expert_used_count"),
                        GgufValueType::U32,
                        8u32.to_le_bytes().to_vec(),
                    ),
                    (
                        &format!("{arch_name}.expert_feed_forward_length"),
                        GgufValueType::U32,
                        768u32.to_le_bytes().to_vec(),
                    ),
                    (
                        &format!("{arch_name}.vocab_size"),
                        GgufValueType::U32,
                        151_936u32.to_le_bytes().to_vec(),
                    ),
                ],
                &[],
            );
            let parsed = GgufFile::read_from(&mut Cursor::new(&raw_q3)).unwrap();
            let hf = parsed.to_hf_config().unwrap();
            assert_eq!(hf.model_family, HfModelFamily::Qwen3);
            assert_eq!(hf.model_type, arch_name);
            assert_eq!(hf.num_local_experts, 128);
            assert_eq!(hf.num_experts_per_tok, 8);
            assert_eq!(hf.moe_intermediate_size, Some(768));
            assert!(hf.qk_norm);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn deepseek41_meta_and_async_engram_reader_roundtrip() {
        let dir = std::env::temp_dir().join(format!(
            "caldera_ds41_meta_engram_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let cfg = serde_json::json!({
            "image_token_id": 7,
            "text_config": {
                "engram_n_heads": 2,
                "engram_head_dim": 32,
                "engram_max_ngram_size": 3,
                "dspark_target_layer_ids": [2, 3],
                "num_nextn_predict_layers": 3,
                "num_key_value_heads": 1,
                "rope_scaling": {
                    "beta_fast": 32.0,
                    "beta_slow": 1.0,
                    "factor": 16.0,
                    "original_max_position_embeddings": 65536
                }
            }
        });
        let cfg_str = serde_json::to_string(&cfg).unwrap();
        let mults: [i64; 3] = [101, 203, 307];
        let mut mult_payload = Vec::new();
        mult_payload.extend_from_slice(&(GgufValueType::I64 as u32).to_le_bytes());
        mult_payload.extend_from_slice(&(mults.len() as u64).to_le_bytes());
        for m in mults {
            mult_payload.extend_from_slice(&m.to_le_bytes());
        }

        let kvs = vec![
            (
                "general.architecture",
                GgufValueType::String,
                kv_str("deepseek41"),
            ),
            ("deepseek41.config", GgufValueType::String, kv_str(&cfg_str)),
            (
                "deepseek41.hidden_size",
                GgufValueType::U32,
                256u32.to_le_bytes().to_vec(),
            ),
            (
                "deepseek41.num_hidden_layers",
                GgufValueType::U32,
                4u32.to_le_bytes().to_vec(),
            ),
            (
                "deepseek41.num_attention_heads",
                GgufValueType::U32,
                4u32.to_le_bytes().to_vec(),
            ),
            (
                "deepseek41.head_dim",
                GgufValueType::U32,
                512u32.to_le_bytes().to_vec(),
            ),
            (
                "deepseek41.qk_rope_head_dim",
                GgufValueType::U32,
                64u32.to_le_bytes().to_vec(),
            ),
            (
                "deepseek41.q_lora_rank",
                GgufValueType::U32,
                128u32.to_le_bytes().to_vec(),
            ),
            (
                "deepseek41.o_lora_rank",
                GgufValueType::U32,
                64u32.to_le_bytes().to_vec(),
            ),
            (
                "deepseek41.o_groups",
                GgufValueType::U32,
                2u32.to_le_bytes().to_vec(),
            ),
            (
                "deepseek41.sliding_window",
                GgufValueType::U32,
                128u32.to_le_bytes().to_vec(),
            ),
            (
                "deepseek41.n_routed_experts",
                GgufValueType::U32,
                8u32.to_le_bytes().to_vec(),
            ),
            (
                "deepseek41.num_experts_per_tok",
                GgufValueType::U32,
                2u32.to_le_bytes().to_vec(),
            ),
            (
                "deepseek41.moe_intermediate_size",
                GgufValueType::U32,
                128u32.to_le_bytes().to_vec(),
            ),
            (
                "deepseek41.n_shared_experts",
                GgufValueType::U32,
                1u32.to_le_bytes().to_vec(),
            ),
            (
                "deepseek41.routed_scaling_factor",
                GgufValueType::F32,
                1.5f32.to_le_bytes().to_vec(),
            ),
            ("deepseek41.norm_topk_prob", GgufValueType::Bool, vec![1u8]),
            (
                "deepseek41.scoring_func",
                GgufValueType::String,
                kv_str("sqrtsoftplus"),
            ),
            (
                "deepseek41.swiglu_limit",
                GgufValueType::F32,
                10.0f32.to_le_bytes().to_vec(),
            ),
            (
                "deepseek41.hc_mult",
                GgufValueType::U32,
                4u32.to_le_bytes().to_vec(),
            ),
            (
                "deepseek41.hc_sinkhorn_iters",
                GgufValueType::U32,
                20u32.to_le_bytes().to_vec(),
            ),
            (
                "deepseek41.hc_eps",
                GgufValueType::F32,
                1e-6f32.to_le_bytes().to_vec(),
            ),
            (
                "deepseek41.rms_norm_eps",
                GgufValueType::F32,
                1e-20f32.to_le_bytes().to_vec(),
            ),
            (
                "deepseek41.attention.output_fp8",
                GgufValueType::U32,
                1u32.to_le_bytes().to_vec(),
            ),
            (
                "deepseek41.index_n_heads",
                GgufValueType::U32,
                4u32.to_le_bytes().to_vec(),
            ),
            (
                "deepseek41.index_head_dim",
                GgufValueType::U32,
                128u32.to_le_bytes().to_vec(),
            ),
            (
                "deepseek41.index_topk",
                GgufValueType::U32,
                64u32.to_le_bytes().to_vec(),
            ),
            (
                "deepseek41.candidate_source_layer_id",
                GgufValueType::I32,
                2i32.to_le_bytes().to_vec(),
            ),
            (
                "deepseek41.candidate_topk_blocks",
                GgufValueType::U32,
                16u32.to_le_bytes().to_vec(),
            ),
            (
                "deepseek41.candidate_block_size",
                GgufValueType::U32,
                8u32.to_le_bytes().to_vec(),
            ),
            (
                "deepseek41.rope_theta",
                GgufValueType::F32,
                10000.0f32.to_le_bytes().to_vec(),
            ),
            (
                "deepseek41.compress_rope_theta",
                GgufValueType::F32,
                160000.0f32.to_le_bytes().to_vec(),
            ),
            (
                "deepseek41.vocab_size",
                GgufValueType::U32,
                8u32.to_le_bytes().to_vec(),
            ),
            (
                "deepseek41.max_position_embeddings",
                GgufValueType::U32,
                1_048_576u32.to_le_bytes().to_vec(),
            ),
            (
                "deepseek41.compress_ratios",
                GgufValueType::Array,
                kv_u32_arr(&[0, 2, 1, 1]),
            ),
            (
                "deepseek41.kv_source_layer_ids",
                GgufValueType::Array,
                kv_u32_arr(&[1, 2]),
            ),
            (
                "deepseek41.index_source_layer_ids",
                GgufValueType::Array,
                kv_u32_arr(&[1, 2]),
            ),
            (
                "deepseek41.engram.layer_ids",
                GgufValueType::Array,
                kv_u32_arr(&[1]),
            ),
            (
                "deepseek41.engram.rows",
                GgufValueType::Array,
                kv_u64_arr(&[24]),
            ),
            (
                "deepseek41.engram.pad_id",
                GgufValueType::U32,
                2u32.to_le_bytes().to_vec(),
            ),
            (
                "deepseek41.engram.compressed_vocab_size",
                GgufValueType::U32,
                6u32.to_le_bytes().to_vec(),
            ),
            (
                "deepseek41.engram.token_map",
                GgufValueType::Array,
                kv_u32_arr(&[0, 1, 2, 3, 4, 5, 1, 2]),
            ),
            (
                "deepseek41.engram.primes",
                GgufValueType::Array,
                kv_u64_arr(&[5, 7, 5, 7]),
            ),
            (
                "deepseek41.engram.multipliers",
                GgufValueType::Array,
                mult_payload,
            ),
        ];

        let mut i32_map = Vec::new();
        for _ in 0..8 {
            i32_map.extend_from_slice(&254i32.to_le_bytes());
        }
        let raw_gguf =
            build_synthetic_gguf(&kvs, &[("blk.0.ffn_exps_gu_type", &[8], 26, &i32_map)]);
        let gguf_path = dir.join("ds41_synth.gguf");
        std::fs::write(&gguf_path, &raw_gguf).unwrap();

        let gguf = GgufFile::open(&gguf_path).unwrap();
        assert_eq!(
            gguf.tensor_meta("blk.0.ffn_exps_gu_type")
                .unwrap()
                .ggml_type,
            26
        );
        let ds = DeepSeek41GgufMeta::from_gguf(&gguf).unwrap();
        assert_eq!(ds.hc_count, 4);
        assert_eq!(ds.hc_iters, 20);
        assert_eq!(ds.hc_mix_dim(), 24);
        assert!(ds.attn_o_fp8);
        assert_eq!(ds.yarn.factor, 16.0);
        assert_eq!(ds.yarn.original_max_position_embeddings, 65536);
        assert_eq!(ds.kv_source_for_layer(3), Some(2));
        assert_eq!(ds.engram_slot(1), Some(0));
        assert_eq!(ds.image_token_id, Some(7));

        let eng_dir = dir.join("engram");
        std::fs::create_dir_all(&eng_dir).unwrap();
        let rows = 24usize;
        let dim = 32usize;
        let mut scale_payload = Vec::with_capacity(rows);
        let mut weight_payload = Vec::with_capacity(rows * dim);
        for r in 0..rows {
            scale_payload.push(127u8 + ((r % 3) as u8));
            for c in 0..dim {
                weight_payload.push(if (r + c) % 2 == 0 { 0x38 } else { 0x40 });
            }
        }
        let st_header = serde_json::json!({
            "layers.1.engram.embed.scale": {
                "dtype": "F8_E8M0",
                "shape": [rows, 1],
                "data_offsets": [0, rows],
            },
            "layers.1.engram.embed.weight": {
                "dtype": "F8_E4M3",
                "shape": [rows, dim],
                "data_offsets": [rows, rows + rows * dim],
            }
        });
        let hdr_bytes = serde_json::to_vec(&st_header).unwrap();
        let mut st_file = Vec::new();
        st_file.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        st_file.extend_from_slice(&hdr_bytes);
        st_file.extend_from_slice(&scale_payload);
        st_file.extend_from_slice(&weight_payload);
        std::fs::write(eng_dir.join("engram-L1.safetensors"), &st_file).unwrap();
        let idx_json = serde_json::json!({
            "weight_map": {
                "layers.1.engram.embed.scale": "engram-L1.safetensors",
                "layers.1.engram.embed.weight": "engram-L1.safetensors",
            }
        });
        std::fs::write(
            eng_dir.join("model.safetensors.index.json"),
            serde_json::to_vec(&idx_json).unwrap(),
        )
        .unwrap();

        let mut reader = DeepSeek41EngramReader::open(ds, &[eng_dir], 2, 128).unwrap();
        reader.set_token(0, 1).unwrap();
        reader.set_token(1, 3).unwrap();
        reader.set_dead(2);
        reader.set_token(3, 5).unwrap();

        let h_dead_blocked = reader.hash_position(3, 0).unwrap();
        let mut fresh =
            DeepSeek41EngramReader::open(reader.meta().clone(), &[dir.join("engram")], 1, 0)
                .unwrap();
        fresh.set_token(0, 5).unwrap();
        let h_pos0 = fresh.hash_position(0, 0).unwrap();
        assert_eq!(h_dead_blocked, h_pos0);

        let sync_rows = reader.read_rows_sync(0, 4).unwrap();
        let async_rows = reader.start_batch(0, 4).unwrap().wait().unwrap();
        assert_eq!(sync_rows, async_rows);
        assert_eq!(sync_rows[0].len(), 4 * 4 * 32);

        reader.select_history(1);
        assert_eq!(reader.active_history_slot(), 1);
        reader.clone_history_prefix(0, 1, 2);
        assert_eq!(
            reader.hash_position_in(1, 1, 0).unwrap(),
            reader.hash_position_in(0, 1, 0).unwrap()
        );
        let tail = reader.export_history_tail(0);
        assert_eq!(tail.len(), 2);
        reader.restore_history_tail_at(2, 4, &tail);
        assert_eq!(
            reader.hash_position_in(2, 3, 0).unwrap(),
            reader.hash_position_in(0, 3, 0).unwrap()
        );
        reader.swap_histories(1, 2);
        assert_eq!(
            reader.hash_position_in(1, 3, 0).unwrap(),
            reader.hash_position_in(0, 3, 0).unwrap()
        );
        reader.reset_history(1);
        assert!(reader.export_history_tail(1).is_empty());

        let multi = reader.read_rows_at_slots(&[(0, 3), (2, 1)]).unwrap();
        let multi_async = reader
            .start_batch_at_slots(&[(0, 3), (2, 1)])
            .unwrap()
            .wait()
            .unwrap();
        assert_eq!(multi, multi_async);
        assert_eq!(multi[0][..4 * 32], sync_rows[0][3 * 4 * 32..4 * 4 * 32]);

        let mut uncached = DeepSeek41EngramReader::open_with_options(
            reader.meta().clone(),
            &[dir.join("engram")],
            1,
            0,
            None,
            Some(&dir.join("absent.hot")),
        )
        .unwrap();
        uncached.set_token(0, 1).unwrap();
        uncached.set_token(1, 3).unwrap();
        uncached.set_dead(2);
        uncached.set_token(3, 5).unwrap();
        let coalesced_rows = uncached.read_rows_sync(0, 4).unwrap();
        assert_eq!(coalesced_rows, sync_rows);
        let st = uncached.stats();
        assert!(st.unique_rows_fetched > 1);
        assert!(st.coalesced_read_calls <= 2);

        let shared_uring = SharedUringDiskFallback::new_arc().unwrap();
        let mut uring_reader = DeepSeek41EngramReader::open_with_options(
            reader.meta().clone(),
            &[dir.join("engram")],
            1,
            0,
            Some(shared_uring),
            None,
        )
        .unwrap();
        uring_reader.set_token(0, 1).unwrap();
        uring_reader.set_token(1, 3).unwrap();
        uring_reader.set_dead(2);
        uring_reader.set_token(3, 5).unwrap();
        let uring_rows = uring_reader.read_rows_sync(0, 4).unwrap();
        assert_eq!(uring_rows, sync_rows);
        assert_eq!(uring_reader.stats().coalesced_read_calls, 2);

        let mut hot_keys: Vec<u64> = Vec::new();
        for pos in 0..4 {
            for r in uncached.hash_position(pos, 0).unwrap() {
                hot_keys.push(r);
            }
        }
        hot_keys.sort_unstable();
        hot_keys.dedup();
        let mut hot_raw = Vec::new();
        hot_raw.extend_from_slice(&ENGRAM_HOT_MAGIC);
        hot_raw.extend_from_slice(&1u32.to_le_bytes());
        hot_raw.extend_from_slice(&1u32.to_le_bytes());
        hot_raw.extend_from_slice(&32u32.to_le_bytes());
        hot_raw.extend_from_slice(&1u32.to_le_bytes());
        hot_raw.extend_from_slice(&uncached.geometry_fingerprint().to_le_bytes());
        hot_raw.extend_from_slice(&(hot_keys.len() as u64).to_le_bytes());
        for &k in &hot_keys {
            hot_raw.extend_from_slice(&k.to_le_bytes());
        }
        let mut raw_row = vec![0u8; 33];
        for &k in &hot_keys {
            uncached
                .shared
                .read_single_raw_row(0, k, &mut raw_row)
                .unwrap();
            hot_raw.extend_from_slice(&raw_row);
        }
        let hot_path = dir.join("engram.hot");
        std::fs::write(&hot_path, &hot_raw).unwrap();
        let loaded = uncached.load_hot_pack(&hot_path).unwrap();
        assert_eq!(loaded, hot_keys.len());
        let calls_before = uncached.stats().coalesced_read_calls;
        let hot_rows = uncached.read_rows_sync(0, 4).unwrap();
        assert_eq!(hot_rows, sync_rows);
        assert_eq!(uncached.stats().coalesced_read_calls, calls_before);
        assert_eq!(uncached.stats().hot_hits, hot_keys.len() as u64);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn real_deepseek41_assets_match_xolotl_when_env_set() {
        let Some(dir_os) = std::env::var_os("CALDERA_TEST_DS41_DIR") else {
            return;
        };
        let base = Path::new(&dir_os);
        if !base.is_dir() {
            return;
        }

        let gguf = GgufFile::open(base.join("DeepSeek-V4.1-Flash-1214-Q8_0-dense.gguf")).unwrap();
        assert_eq!(gguf.header.tensor_count, 1004);
        let meta = DeepSeek41GgufMeta::from_gguf(&gguf).unwrap();
        assert_eq!(meta.hidden_size, 5120);
        assert_eq!(meta.num_layers, 40);
        assert_eq!(meta.num_attention_heads, 64);
        assert_eq!(meta.num_kv_heads, 1);
        assert_eq!(meta.head_dim, 512);
        assert_eq!(meta.rope_dim, 64);
        assert_eq!(meta.q_lora_rank, 1280);
        assert_eq!(meta.o_lora_rank, 1024);
        assert_eq!(meta.o_groups, 8);
        assert_eq!(meta.sliding_window, 128);
        assert_eq!(meta.num_experts, 384);
        assert_eq!(meta.num_experts_per_tok, 6);
        assert_eq!(meta.moe_intermediate_size, 2304);
        assert_eq!(meta.hc_count, 4);
        assert_eq!(meta.hc_iters, 20);
        assert!((meta.hc_eps - 1e-6).abs() < 1e-12);
        assert!((meta.swiglu_limit - 10.0).abs() < 1e-9);
        assert!((meta.weights_scale - 1.5).abs() < 1e-9);
        assert!(meta.attn_o_fp8);
        assert_eq!(meta.kv_sources, vec![2, 8, 14, 20]);
        assert_eq!(meta.index_sources, vec![2, 8, 14, 20, 24, 28, 32, 36]);
        assert_eq!(meta.engram_layers, vec![1, 14]);
        assert_eq!(meta.engram_rows, vec![384_006_168, 384_016_682]);
        assert_eq!(meta.engram_heads, 8);
        assert_eq!(meta.engram_head_dim, 256);
        assert_eq!(meta.engram_max_ngram_size, 4);
        assert_eq!(meta.engram_token_map.len(), 129_280);
        assert_eq!(meta.engram_primes.len(), 48);
        assert_eq!(meta.engram_multipliers.len(), 8);
        assert_eq!(meta.yarn.rope_theta, 10000.0);
        assert_eq!(meta.yarn.compress_rope_theta, 160000.0);
        assert_eq!(meta.yarn.factor, 16.0);
        assert_eq!(meta.yarn.beta_fast, 32.0);
        assert_eq!(meta.yarn.beta_slow, 1.0);
        assert_eq!(meta.yarn.original_max_position_embeddings, 65536);

        let exl3_pack = crate::Exl3PackFile::open(base.join("experts.exl3e")).unwrap();
        assert_eq!(exl3_pack.header.n_layers, 40);
        assert_eq!(exl3_pack.header.n_experts, 384);
        assert_eq!(exl3_pack.header.n_embd, 5120);
        assert_eq!(exl3_pack.header.n_ff, 2304);
        assert_eq!(exl3_pack.header.top_k, 6);
        assert_eq!(exl3_pack.entries.len(), 15_360);
        assert_eq!(exl3_pack.rate_classes.len(), 2);
        let mut class_k2s: Vec<[u16; 3]> = exl3_pack.rate_classes.iter().map(|c| c.k2).collect();
        class_k2s.sort();
        assert_eq!(class_k2s, vec![[5, 5, 5], [6, 6, 6]]);

        let dspark = crate::DSparkExl3File::open(base.join("dspark.exl3")).unwrap();
        assert_eq!(dspark.header.n_blocks, 3);
        assert_eq!(dspark.header.n_experts, 128);
        assert_eq!(dspark.header.n_embd, 5120);
        assert_eq!(dspark.header.n_ff, 2304);
        assert!((dspark.header.swiglu_limit - 7.0).abs() < 1e-6);
        assert_eq!(dspark.entries.len(), 384);
        assert_eq!(dspark.record_headers.len(), 384);

        let dspark_gguf_file = GgufFile::open(base.join("V41-MTP-Vision-1214.gguf")).unwrap();
        let dspark_gguf =
            crate::DSparkGgufMeta::from_gguf_for_target(&dspark_gguf_file, &meta, None).unwrap();
        assert_eq!(
            dspark_gguf.format,
            crate::DSparkGgufFormat::DeepSeek41Sidecar
        );
        assert_eq!(dspark_gguf.mtp_blocks, vec![0, 1, 2]);
        assert_eq!(dspark_gguf.image_token_id, Some(129264));
        assert!(dspark_gguf.vision_config.is_some());

        let mmproj_gguf = GgufFile::open(base.join("mmproj-BF16.gguf")).unwrap();

        let lora_gguf = GgufFile::open(base.join("abliteration-lora-1214.gguf")).unwrap();
        let lora = crate::DenseLoraFile::from_gguf(&lora_gguf).unwrap();
        assert_eq!(lora.rank, 2);
        assert_eq!(lora.layers.len(), 62);
        assert!(lora.layers.iter().all(|l| matches!(
            l.target,
            crate::DenseLoraTarget::AttnOutB | crate::DenseLoraTarget::ShexpDown
        ) && (l.scale - 1.0).abs() < 1e-6));

        let ranks =
            crate::read_expert_rank_bin_checked(base.join("rank-1214.bin"), Some(40), Some(384))
                .unwrap();
        assert_eq!(ranks.len(), 15_360);
        assert_eq!(ranks[0], (26, 116));

        let sidecar = crate::Exl3SidecarConfig {
            meta: &meta,
            exl3_pack: &exl3_pack,
            exl3_mirror: None,
            dspark_gguf: Some(&dspark_gguf),
            dspark_exl3: Some(&dspark),
            rank_pairs: Some(&ranks),
            dense_lora: Some(&lora),
            mmproj_gguf: Some(&mmproj_gguf),
        };
        sidecar.validate().unwrap();

        let eng_a = base.join("engram-a");
        let eng_b = base.join("engram-b");
        if eng_a.is_dir() && eng_b.is_dir() {
            let mut reader = DeepSeek41EngramReader::open(meta, &[eng_a, eng_b], 2, 64).unwrap();
            reader.set_token(0, 0).unwrap();
            reader.set_token(1, 42).unwrap();
            let batch = reader.start_batch(0, 2).unwrap().wait().unwrap();
            assert_eq!(batch.len(), 2);
            assert_eq!(batch[0].len(), 2 * 24 * 256);
            assert_eq!(batch[1].len(), 2 * 24 * 256);
            assert!(batch[0].iter().all(|v| v.is_finite()));
            assert!(batch[1].iter().all(|v| v.is_finite()));
        }
    }
}
