use crate::{FormatError, HfModelConfig, HfModelFamily, TensorDesc, WeightFormat};
use caldera_hal::DType;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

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
            let byte_len = ggml_weight_format_byte_len(weight_format, &shape)?;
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
        let expected_len = ggml_weight_format_byte_len(meta.weight_format, &meta.shape)?;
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
}
