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
        42 => "Q2_0",
        46 => "MXFP8",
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

#[derive(Debug, Clone)]
pub struct GgufFile {
    pub path: Option<PathBuf>,
    pub header: GgufHeader,
    pub alignment: u64,
    pub data_offset: u64,
    pub metadata: BTreeMap<String, GgufValue>,
    pub tensors: BTreeMap<String, TensorDesc>,
    pub tensor_meta: BTreeMap<String, GgufTensorMeta>,
    pub tensor_order: Vec<String>,
}

impl GgufFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, FormatError> {
        let f = File::open(path.as_ref())?;
        let mut r = BufReader::with_capacity(1 << 20, f);
        let mut parsed = Self::read_from(&mut r)?;
        parsed.path = Some(path.as_ref().to_path_buf());
        Ok(parsed)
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
                },
            );
            tensor_order.push(t.name);
        }

        Ok(Self {
            path: None,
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

    pub fn read_tensor_bytes(&self, name: &str) -> Result<Vec<u8>, FormatError> {
        let path = self
            .path
            .as_ref()
            .ok_or_else(|| FormatError::Invalid("GGUF was not opened from a file path".into()))?;
        let meta = self
            .tensor_meta
            .get(name)
            .ok_or_else(|| FormatError::Invalid(format!("tensor not found: {name}")))?;
        let expected_len = ggml_weight_format_byte_len(meta.weight_format, &meta.shape)?;
        if expected_len != meta.byte_len {
            return Err(FormatError::Invalid(format!(
                "GGUF tensor {name} byte_len {} does not match format {:?} expectation {expected_len}",
                meta.byte_len, meta.weight_format
            )));
        }
        let alloc_len = usize::try_from(expected_len)
            .map_err(|_| FormatError::Invalid(format!("tensor {name} byte_len overflows usize")))?;
        let mut f = File::open(path)?;
        f.seek(SeekFrom::Start(meta.file_offset))?;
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
            "qwen3" | "qwen3moe" => HfModelFamily::Qwen3,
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
                .and_then(GgufValue::as_usize)
                .ok_or_else(|| FormatError::Invalid(format!("missing GGUF key {key}")))
        };
        let opt_usize = |suffix: &str| -> Option<usize> {
            let key = format!("{arch}.{suffix}");
            self.meta(&key).and_then(GgufValue::as_usize)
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
}
