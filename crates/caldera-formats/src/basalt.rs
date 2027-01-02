use crate::{ChunkPackPlan, ChunkPackPlanner, ChunkPackStrategy, FormatError, PackItem};
use caldera_hal::DType;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

pub const BASALT_MAGIC: [u8; 8] = *b"BASALTMF";
pub const XOLOTL_MAGIC: [u8; 8] = *b"XOLOTLMF";
pub const BASALT_HEADER_BYTES: usize = 65_536;
pub const BASALT_FILE_HEADER_BYTES: usize = 64;
pub const BASALT_SECTION_ENTRY_BYTES: usize = 128;
pub const BASALT_PART_ENTRY_BYTES: usize = 40;
pub const BASALT_MAX_SECTIONS: usize = 511;
pub const BASALT_SECTION_ALIGN: u64 = 2 * 1024 * 1024;
pub const BASALT_TENSOR_ALIGN: u64 = 4096;
pub const BASALT_MAX_METADATA_SECTION_BYTES: u64 = 64 << 20;

pub const MISTRAL5_EXPERT_BLOB_BYTES: u64 = 3_342_336;
pub const MISTRAL5_EXPERTS_PER_LAYER: usize = 512;
pub const MISTRAL5_EXPERT_LAYERS: usize = 29;
pub const MISTRAL5_EXPERTS_PER_CHUNK: usize = 40;
pub const MISTRAL5_CHUNKS_PER_LAYER: usize = 13;
pub const MISTRAL5_TOTAL_CHUNKS: usize = MISTRAL5_EXPERT_LAYERS * MISTRAL5_CHUNKS_PER_LAYER;
pub const MISTRAL5_LAYER_BYTES: u64 =
    (MISTRAL5_EXPERTS_PER_LAYER as u64) * MISTRAL5_EXPERT_BLOB_BYTES;

const SHA256_H0: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

#[derive(Clone)]
pub struct Sha256 {
    state: [u32; 8],
    bit_len: u64,
    buf: [u8; 64],
    buf_len: usize,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    pub fn new() -> Self {
        Self {
            state: SHA256_H0,
            bit_len: 0,
            buf: [0u8; 64],
            buf_len: 0,
        }
    }

    fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (i, chunk) in block.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*chunk);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.bit_len = self.bit_len.wrapping_add((data.len() as u64) * 8);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                Self::compress(&mut self.state, &block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let block: &[u8; 64] = data[..64].try_into().unwrap();
            Self::compress(&mut self.state, block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.bit_len;
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let block = self.buf;
            Self::compress(&mut self.state, &block);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buf;
        Self::compress(&mut self.state, &block);

        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(data);
    hasher.finalize()
}

pub fn sha256_reader<R: Read>(r: &mut R, total_bytes: u64) -> Result<[u8; 32], FormatError> {
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    let mut remaining = total_bytes;
    while remaining > 0 {
        let want = (remaining as usize).min(buf.len());
        r.read_exact(&mut buf[..want])?;
        hasher.update(&buf[..want]);
        remaining -= want as u64;
    }
    Ok(hasher.finalize())
}

pub fn e8m0_to_f32(e: u8) -> f32 {
    match e {
        0 => f32::from_bits(0x0040_0000),
        255 => f32::NAN,
        _ => f32::from_bits((e as u32) << 23),
    }
}

pub fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let sign = ((b & 0x80) as u32) << 24;
    let exp = ((b >> 3) & 0x0f) as u32;
    let mant = (b & 0x07) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let v = (mant as f32) / 512.0;
        return if sign != 0 { -v } else { v };
    }
    if exp == 15 && mant == 7 {
        return f32::from_bits(sign | 0x7fc0_0000);
    }
    f32::from_bits(sign | ((exp + 120) << 23) | (mant << 20))
}

pub const BASALT_TYPE_IQ4_NL: u32 = 20;
pub const BASALT_TYPE_STQ_P1_BASE: u32 = 192;
pub const BASALT_TYPE_STQ_P1_MAX: u32 = 212;
pub const BASALT_TYPE_STQ_P1_N64: u32 = 212;

pub fn stq_pair1_n(type_id: u32) -> Option<usize> {
    if (BASALT_TYPE_STQ_P1_BASE..=BASALT_TYPE_STQ_P1_MAX).contains(&type_id) {
        Some(24 + ((type_id - BASALT_TYPE_STQ_P1_BASE) as usize) * 2)
    } else {
        None
    }
}

pub fn basalt_type_id_to_dtype(type_id: u32) -> Result<DType, FormatError> {
    match type_id {
        0 => Ok(DType::F32),
        1 => Ok(DType::F16),
        8 => Ok(DType::Q8_0),
        BASALT_TYPE_IQ4_NL => Ok(DType::MxFp4),
        30 => Ok(DType::Bf16),
        39 => Ok(DType::MxFp4),
        45 => Ok(DType::NvFp4),
        46 => Ok(DType::MxFp8),
        t if stq_pair1_n(t).is_some() => Ok(DType::MxFp4),
        other => Err(FormatError::UnsupportedDType(format!(
            "unsupported basalt type_id {other}"
        ))),
    }
}

pub fn basalt_type_id_to_weight_format(type_id: u32) -> Result<crate::WeightFormat, FormatError> {
    crate::WeightFormat::from_basalt_type_id(type_id)
}

fn basalt_tensor_expected_bytes(
    dtype: DType,
    type_id: u32,
    shape: &[usize],
) -> Result<u64, FormatError> {
    if shape.is_empty() {
        return Err(FormatError::Invalid(
            "basalt tensor has 0 dimensions".into(),
        ));
    }
    if shape.contains(&0) {
        return Err(FormatError::Invalid(
            "basalt tensor has zero-sized dimension".into(),
        ));
    }
    let ne0 = shape[0] as u64;
    let mut outer = 1u64;
    for &d in &shape[1..] {
        outer = outer
            .checked_mul(d as u64)
            .ok_or_else(|| FormatError::Invalid("basalt tensor shape overflow".into()))?;
    }
    let (block_elems, block_bytes): (u64, u64) = if type_id == BASALT_TYPE_IQ4_NL {
        (32, 18)
    } else {
        match dtype {
            DType::F32 => (1, 4),
            DType::F16 | DType::Bf16 => (1, 2),
            DType::Fp8E4m3 => (1, 1),
            DType::MxFp8 => (128, 132),
            DType::MxFp4 => (32, 17),
            DType::NvFp4 => (16, 9),
            DType::Q8_0 => (32, 34),
        }
    };
    if !ne0.is_multiple_of(block_elems) {
        return Err(FormatError::Invalid(format!(
            "innermost dim {ne0} not divisible by block size {block_elems} for {dtype:?}"
        )));
    }
    let row_bytes = (ne0 / block_elems)
        .checked_mul(block_bytes)
        .ok_or_else(|| FormatError::Invalid("basalt row byte overflow".into()))?;
    row_bytes
        .checked_mul(outer)
        .ok_or_else(|| FormatError::Invalid("basalt tensor byte overflow".into()))
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BasaltFileHeader {
    pub version: u32,
    pub n_sections: u32,
    pub file_bytes: u64,
    pub part: u8,
    pub extra_parts: u8,
    pub pack_id: [u8; 32],
}

impl BasaltFileHeader {
    pub fn parse(buf: &[u8]) -> Result<Self, FormatError> {
        if buf.len() < BASALT_FILE_HEADER_BYTES {
            return Err(FormatError::Invalid(
                "basalt header buffer shorter than 64 bytes".into(),
            ));
        }
        if buf[..8] != BASALT_MAGIC && buf[..8] != XOLOTL_MAGIC {
            return Err(FormatError::Invalid("missing BASALTMF magic".into()));
        }
        let version = u32::from_le_bytes(buf[8..12].try_into().unwrap());
        if version != 2 && version != 3 {
            return Err(FormatError::Invalid(format!(
                "unsupported basalt version {version}"
            )));
        }
        let n_sections = u32::from_le_bytes(buf[12..16].try_into().unwrap());
        if n_sections as usize > BASALT_MAX_SECTIONS {
            return Err(FormatError::Invalid(format!(
                "basalt n_sections {n_sections} exceeds {BASALT_MAX_SECTIONS}"
            )));
        }
        let file_bytes = u64::from_le_bytes(buf[16..24].try_into().unwrap());
        let part = buf[24];
        let extra_parts = buf[25];
        if version == 2 && extra_parts != 0 {
            return Err(FormatError::Invalid(format!(
                "basalt v2 must have extra_parts == 0, got {extra_parts}"
            )));
        }
        let mut pack_id = [0u8; 32];
        pack_id.copy_from_slice(&buf[32..64]);
        Ok(Self {
            version,
            n_sections,
            file_bytes,
            part,
            extra_parts,
            pack_id,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BasaltPartEntry {
    pub bytes: u64,
    pub pack_id: [u8; 32],
}

impl BasaltPartEntry {
    pub fn parse(buf: &[u8]) -> Result<Self, FormatError> {
        if buf.len() < BASALT_PART_ENTRY_BYTES {
            return Err(FormatError::Invalid("truncated basalt part entry".into()));
        }
        let bytes = u64::from_le_bytes(buf[0..8].try_into().unwrap());
        let mut pack_id = [0u8; 32];
        pack_id.copy_from_slice(&buf[8..40]);
        Ok(Self { bytes, pack_id })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BasaltSection {
    pub name: String,
    pub offset: u64,
    pub bytes: u64,
    pub sha256: [u8; 32],
    pub part: u8,
}

impl BasaltSection {
    pub fn parse(buf: &[u8]) -> Result<Self, FormatError> {
        if buf.len() < BASALT_SECTION_ENTRY_BYTES {
            return Err(FormatError::Invalid(
                "truncated basalt section entry".into(),
            ));
        }
        let name_end = buf[..64].iter().position(|&b| b == 0).unwrap_or(64);
        let name = std::str::from_utf8(&buf[..name_end])
            .map_err(|e| {
                FormatError::Invalid(format!("invalid UTF-8 in basalt section name: {e}"))
            })?
            .to_string();
        if name.is_empty() {
            return Err(FormatError::Invalid("empty basalt section name".into()));
        }
        let offset = u64::from_le_bytes(buf[64..72].try_into().unwrap());
        let bytes = u64::from_le_bytes(buf[72..80].try_into().unwrap());
        let mut sha256 = [0u8; 32];
        sha256.copy_from_slice(&buf[80..112]);
        let part = buf[112];
        Ok(Self {
            name,
            offset,
            bytes,
            sha256,
            part,
        })
    }

    pub fn is_2m_aligned(&self) -> bool {
        self.offset.is_multiple_of(BASALT_SECTION_ALIGN)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertLayoutEntry {
    pub layer: usize,
    pub gu_type_id: u32,
    pub d_type_id: u32,
    pub gu_dtype: DType,
    pub d_dtype: DType,
    pub offset: u64,
    pub blob_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertsLayout {
    pub version: u32,
    pub n_expert: usize,
    pub total_bytes: u64,
    pub entries: Vec<ExpertLayoutEntry>,
}

impl ExpertsLayout {
    pub fn parse(text: &str) -> Result<Self, FormatError> {
        let mut n_expert: Option<usize> = None;
        let mut total_bytes: Option<u64> = None;
        let mut entries = Vec::new();
        let mut version: Option<u32> = None;

        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(rest) = trimmed.strip_prefix('#') {
                let r = rest.trim_start();
                let parsed_ver = if r.starts_with("experts v6:") {
                    Some(6u32)
                } else if r.starts_with("experts v8:") {
                    Some(8u32)
                } else {
                    None
                };
                if let Some(v) = parsed_ver {
                    version = Some(v);
                    if let Some(ne_pos) = rest.find("n_expert ") {
                        let after = &rest[ne_pos + "n_expert ".len()..];
                        let digits: String =
                            after.chars().take_while(|c| c.is_ascii_digit()).collect();
                        if !digits.is_empty() {
                            n_expert = digits.parse::<usize>().ok();
                        }
                    }
                    if let Some(tot_pos) = rest.find("total ") {
                        let after = &rest[tot_pos + "total ".len()..];
                        let digits: String =
                            after.chars().take_while(|c| c.is_ascii_digit()).collect();
                        if !digits.is_empty() {
                            total_bytes = digits.parse::<u64>().ok();
                        }
                    }
                }
                continue;
            }

            let fields: Vec<&str> = trimmed.split_whitespace().collect();
            if version == Some(8) && fields.first().copied() == Some("e") {
                if fields.len() != 7 {
                    return Err(FormatError::Invalid(format!(
                        "expected 7 fields in experts.layout v8 expert line, got {}: {trimmed}",
                        fields.len()
                    )));
                }
                continue;
            }
            let expected_fields = if version == Some(8) { 6 } else { 5 };
            if fields.len() != expected_fields {
                return Err(FormatError::Invalid(format!(
                    "expected {expected_fields} fields in experts.layout line, got {}: {trimmed}",
                    fields.len()
                )));
            }
            let layer = fields[0].parse::<usize>().map_err(|e| {
                FormatError::Invalid(format!("invalid layer in experts.layout: {e}"))
            })?;
            let gu_type_id = fields[1].parse::<u32>().map_err(|e| {
                FormatError::Invalid(format!("invalid gu_type in experts.layout: {e}"))
            })?;
            let d_type_id = fields[2].parse::<u32>().map_err(|e| {
                FormatError::Invalid(format!("invalid d_type in experts.layout: {e}"))
            })?;
            let offset = fields[3].parse::<u64>().map_err(|e| {
                FormatError::Invalid(format!("invalid offset in experts.layout: {e}"))
            })?;
            let blob_bytes = fields[4].parse::<u64>().map_err(|e| {
                FormatError::Invalid(format!("invalid blob_bytes in experts.layout: {e}"))
            })?;
            if blob_bytes == 0 {
                return Err(FormatError::Invalid(
                    "experts.layout entry has zero blob_bytes".into(),
                ));
            }
            if version == Some(8) {
                let up_type_id = fields[5].parse::<u32>().map_err(|e| {
                    FormatError::Invalid(format!("invalid up_type in experts.layout: {e}"))
                })?;
                let _ = basalt_type_id_to_dtype(up_type_id)?;
            }
            let gu_dtype = basalt_type_id_to_dtype(gu_type_id)?;
            let d_dtype = basalt_type_id_to_dtype(d_type_id)?;
            entries.push(ExpertLayoutEntry {
                layer,
                gu_type_id,
                d_type_id,
                gu_dtype,
                d_dtype,
                offset,
                blob_bytes,
            });
        }

        let version = version.ok_or_else(|| {
            FormatError::Invalid(
                "missing '# experts v6:' or '# experts v8:' header in experts.layout".into(),
            )
        })?;
        let n_expert = n_expert.ok_or_else(|| {
            FormatError::Invalid("missing n_expert in experts.layout header".into())
        })?;
        if n_expert == 0 || entries.is_empty() {
            return Err(FormatError::Invalid(
                "experts.layout has zero layers or zero experts".into(),
            ));
        }
        entries.sort_by_key(|e| e.layer);
        for (idx, entry) in entries.iter().enumerate() {
            if entry.layer != idx {
                return Err(FormatError::Invalid(format!(
                    "non-contiguous layer index {} at position {idx} in experts.layout",
                    entry.layer
                )));
            }
        }
        let computed_total: u64 = entries
            .iter()
            .try_fold(0u64, |acc, e| {
                e.blob_bytes
                    .checked_mul(n_expert as u64)
                    .and_then(|b| acc.checked_add(b))
            })
            .ok_or_else(|| FormatError::Invalid("experts.layout total size overflow".into()))?;
        let total_bytes = total_bytes.unwrap_or(computed_total);
        if total_bytes != computed_total {
            return Err(FormatError::Invalid(format!(
                "experts.layout total {total_bytes} does not match layer sum {computed_total}"
            )));
        }

        Ok(Self {
            version,
            n_expert,
            total_bytes,
            entries,
        })
    }

    pub fn entry(&self, layer: usize) -> Option<&ExpertLayoutEntry> {
        self.entries.get(layer)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertLocation {
    pub layer: usize,
    pub expert_id: usize,
    pub part: u8,
    pub file_offset: u64,
    pub blob_bytes: u64,
    pub up_offset: u64,
    pub up_bytes: u64,
    pub down_offset: u64,
    pub down_bytes: u64,
    pub chunk_idx: usize,
    pub offset_in_chunk: u64,
    pub gu_dtype: DType,
    pub d_dtype: DType,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BasaltTensorMeta {
    pub name: String,
    pub dtype: DType,
    pub type_id: u32,
    pub shape: Vec<usize>,
    pub bytes: u64,
    pub offset: u64,
    pub how: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BasaltDiskSlice {
    pub part: u8,
    pub part_path: PathBuf,
    pub file_offset: u64,
    pub byte_len: u64,
    pub dtype: DType,
    pub shape: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Mistral5VisionPackMeta {
    pub block_count: usize,
    pub embedding_length: usize,
    pub feed_forward_length: usize,
    pub head_count: usize,
    pub patch_size: usize,
    pub image_size: usize,
    pub spatial_merge_size: usize,
    pub rope_freq_base: f64,
    pub image_token_id: u32,
    pub image_break_token_id: u32,
    pub image_end_token_id: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Mistral5PackMeta {
    pub arch: String,
    pub name: String,
    pub block_count: usize,
    pub layer_pattern: String,
    pub context_length: usize,
    pub embedding_length: usize,
    pub feed_forward_length: usize,
    pub vocab_size: usize,
    pub rms_eps: f64,
    pub attn_head_count: usize,
    pub attn_head_count_kv: usize,
    pub attn_key_length: usize,
    pub idx_head_count: usize,
    pub idx_key_length: usize,
    pub idx_top_k: usize,
    pub idx_layer_norm_eps: f64,
    pub gdp_head_count: usize,
    pub gdp_key_length: usize,
    pub gdp_value_length: usize,
    pub gdp_householder_count: usize,
    pub gdp_conv_kernel: usize,
    pub residual_stream_count: usize,
    pub residual_max_forget: f64,
    pub expert_count: usize,
    pub expert_used_count: usize,
    pub expert_shared_count: usize,
    pub expert_feed_forward_length: usize,
    pub expert_latent_length: usize,
    pub expert_weights_scale: f64,
    pub expert_layer_count: usize,
    pub activation_clamp: f64,
    pub nextn_predict_layers: usize,
    pub nextn_depth: usize,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub padding_token_id: Option<u32>,
    pub unknown_token_id: Option<u32>,
    pub add_bos_token: bool,
    pub tokenizer_pattern: Option<String>,
    pub tokenizer_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vision: Option<Mistral5VisionPackMeta>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MuseGlimmerDFlashPackMeta {
    pub block_count: usize,
    pub block_size: usize,
    pub mask_token_id: u32,
    pub target_layers: Vec<usize>,
    pub conv_kernel: usize,
    pub conv_group: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub sliding_window: usize,
    pub attn_head_count: usize,
    pub attn_head_count_kv: usize,
    pub attn_key_length: usize,
    pub feed_forward_length: usize,
    pub rope_freq_base: f64,
    pub rms_eps: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MuseGlimmerVisionPackMeta {
    pub block_count: usize,
    pub embedding_length: usize,
    pub feed_forward_length: usize,
    pub head_count: usize,
    pub layer_norm_eps: f64,
    pub patch_size: usize,
    pub merge_size: usize,
    pub temporal_patch_size: usize,
    pub position_grid: usize,
    pub rope_freq_base: f64,
    pub projector_hidden_size: usize,
    pub max_image_tokens: usize,
    pub max_video_frame_tokens: usize,
    pub video_fps: f64,
    pub video_max_frames: usize,
    pub video_compression_ratio: usize,
    pub full_attention_pattern: Vec<bool>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MuseGlimmerPackMeta {
    pub arch: String,
    pub name: String,
    pub block_count: usize,
    pub context_length: usize,
    pub embedding_length: usize,
    pub feed_forward_length: usize,
    pub vocab_size: usize,
    pub vocab_rows: usize,
    pub attn_head_count: usize,
    pub attn_head_count_kv: usize,
    pub attn_key_length: usize,
    pub attn_value_length: usize,
    pub sliding_window: usize,
    pub sliding_window_pattern: Vec<bool>,
    pub rms_eps: f64,
    pub post_norm_eps: f64,
    pub q_scale: f64,
    pub rope_freq_base: f64,
    pub output_multiplier: f64,
    pub final_logit_softcapping: f64,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub padding_token_id: Option<u32>,
    pub add_bos_token: bool,
    pub image_token_id: Option<u32>,
    pub video_token_id: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dflash: Option<MuseGlimmerDFlashPackMeta>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vision: Option<MuseGlimmerVisionPackMeta>,
}

#[derive(Debug, Clone)]
pub struct BasaltMeta {
    pub format: String,
    pub version: u32,
    pub name: String,
    pub arch: String,
    pub gguf_kv: BTreeMap<String, Value>,
    pub tensors: BTreeMap<String, BasaltTensorMeta>,
    pub raw_json: Value,
}

impl BasaltMeta {
    pub fn parse_bytes(raw: &[u8]) -> Result<Self, FormatError> {
        let root: Value = serde_json::from_slice(raw)?;
        let obj = root
            .as_object()
            .ok_or_else(|| FormatError::Invalid("basalt meta must be a JSON object".into()))?;
        let format = obj
            .get("format")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        if format != "basalt" && format != "xolotl" {
            return Err(FormatError::Invalid(format!(
                "unexpected basalt meta format {format:?}"
            )));
        }
        let version = obj
            .get("version")
            .and_then(Value::as_u64)
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| FormatError::Invalid("missing basalt meta version".into()))?;
        let name = obj
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let arch = obj
            .get("arch")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();

        let gguf_kv_obj = obj
            .get("gguf_kv")
            .and_then(Value::as_object)
            .ok_or_else(|| FormatError::Invalid("missing basalt meta.gguf_kv".into()))?;
        let mut gguf_kv = BTreeMap::new();
        for (k, v) in gguf_kv_obj {
            gguf_kv.insert(k.clone(), v.clone());
        }

        let tensors_obj = obj
            .get("tensors")
            .and_then(Value::as_object)
            .ok_or_else(|| FormatError::Invalid("missing basalt meta.tensors".into()))?;
        let mut tensors = BTreeMap::new();
        for (tname, tval) in tensors_obj {
            let tobj = tval.as_object().ok_or_else(|| {
                FormatError::Invalid(format!("basalt tensor {tname} must be a JSON object"))
            })?;
            let type_id = tobj
                .get("type_id")
                .and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| {
                    FormatError::Invalid(format!("missing type_id on basalt tensor {tname}"))
                })?;
            let dtype = basalt_type_id_to_dtype(type_id)?;
            let shape_arr = tobj.get("shape").and_then(Value::as_array).ok_or_else(|| {
                FormatError::Invalid(format!("missing shape on basalt tensor {tname}"))
            })?;
            let mut shape = Vec::with_capacity(shape_arr.len());
            for dim in shape_arr {
                let d = dim.as_u64().ok_or_else(|| {
                    FormatError::Invalid(format!("non-integer shape dim on {tname}"))
                })?;
                let d_usize = usize::try_from(d)
                    .map_err(|_| FormatError::Invalid(format!("shape dim overflow on {tname}")))?;
                shape.push(d_usize);
            }
            let bytes = tobj
                .get("bytes")
                .and_then(Value::as_u64)
                .ok_or_else(|| FormatError::Invalid(format!("missing bytes on {tname}")))?;
            let offset = tobj
                .get("offset")
                .and_then(Value::as_u64)
                .ok_or_else(|| FormatError::Invalid(format!("missing offset on {tname}")))?;
            let expected = basalt_tensor_expected_bytes(dtype, type_id, &shape)?;
            if bytes != expected {
                return Err(FormatError::Invalid(format!(
                    "basalt tensor {tname} bytes {bytes} != expected {expected} for {dtype:?} shape {shape:?}"
                )));
            }
            let how = tobj
                .get("how")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned);
            tensors.insert(
                tname.clone(),
                BasaltTensorMeta {
                    name: tname.clone(),
                    dtype,
                    type_id,
                    shape,
                    bytes,
                    offset,
                    how,
                },
            );
        }

        Ok(Self {
            format,
            version,
            name,
            arch,
            gguf_kv,
            tensors,
            raw_json: root,
        })
    }

    pub fn kv(&self, key: &str) -> Option<&Value> {
        self.gguf_kv.get(key)
    }

    pub fn kv_str(&self, key: &str) -> Option<&str> {
        self.gguf_kv.get(key).and_then(Value::as_str)
    }

    pub fn kv_u64(&self, key: &str) -> Option<u64> {
        self.gguf_kv.get(key).and_then(Value::as_u64)
    }

    pub fn kv_usize(&self, key: &str) -> Option<usize> {
        self.kv_u64(key).and_then(|v| usize::try_from(v).ok())
    }

    pub fn kv_f64(&self, key: &str) -> Option<f64> {
        self.gguf_kv
            .get(key)
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite())
    }

    pub fn kv_bool(&self, key: &str) -> Option<bool> {
        self.gguf_kv.get(key).and_then(Value::as_bool)
    }

    pub fn mistral5_config(&self) -> Result<Mistral5PackMeta, FormatError> {
        Mistral5PackMeta::from_basalt_meta(self)
    }

    pub fn muse_glimmer_config(&self) -> Result<MuseGlimmerPackMeta, FormatError> {
        MuseGlimmerPackMeta::from_basalt_meta(self)
    }

    pub fn architecture(&self) -> &str {
        if !self.arch.is_empty() {
            self.arch.as_str()
        } else {
            self.kv_str("general.architecture").unwrap_or("")
        }
    }

    pub fn qwen4_config(&self) -> Result<Qwen4PackMeta, FormatError> {
        Qwen4PackMeta::from_basalt_meta(self)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Qwen4DenseIndexEntry {
    pub name: String,
    pub file: i32,
    pub kind: i32,
    pub src_off: u64,
    pub src_bytes: u64,
    pub dst_off: u64,
    pub dst_bytes: u64,
    pub ne0: usize,
    pub ne1: usize,
    pub code_bits: i32,
    pub group_elems: i32,
}

pub fn parse_qwen4_dense_index(
    text: &str,
) -> Result<BTreeMap<String, Qwen4DenseIndexEntry>, FormatError> {
    let mut map = BTreeMap::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let f: Vec<&str> = trimmed.split_whitespace().collect();
        if f.len() != 19 {
            return Err(FormatError::Invalid(format!(
                "expected 19 fields in dense.index line, got {}: {trimmed}",
                f.len()
            )));
        }
        let name = f[0].to_string();
        let file = f[1]
            .parse::<i32>()
            .map_err(|e| FormatError::Invalid(format!("dense.index file: {e}")))?;
        let kind = f[2]
            .parse::<i32>()
            .map_err(|e| FormatError::Invalid(format!("dense.index kind: {e}")))?;
        let src_off = f[3]
            .parse::<u64>()
            .map_err(|e| FormatError::Invalid(format!("dense.index src_off: {e}")))?;
        let src_bytes = f[4]
            .parse::<u64>()
            .map_err(|e| FormatError::Invalid(format!("dense.index src_bytes: {e}")))?;
        let dst_off = f[5]
            .parse::<u64>()
            .map_err(|e| FormatError::Invalid(format!("dense.index dst_off: {e}")))?;
        let dst_bytes = f[6]
            .parse::<u64>()
            .map_err(|e| FormatError::Invalid(format!("dense.index dst_bytes: {e}")))?;
        let ne0 = f[7]
            .parse::<usize>()
            .map_err(|e| FormatError::Invalid(format!("dense.index ne0: {e}")))?;
        let ne1 = f[8]
            .parse::<usize>()
            .map_err(|e| FormatError::Invalid(format!("dense.index ne1: {e}")))?;
        if ne0 == 0 {
            return Err(FormatError::Invalid(format!(
                "dense.index entry {name} has zero-sized primary dimension ({ne0}, {ne1})"
            )));
        }
        let code_bits = f[9]
            .parse::<i32>()
            .map_err(|e| FormatError::Invalid(format!("dense.index code_bits: {e}")))?;
        let group_elems = f[11]
            .parse::<i32>()
            .map_err(|e| FormatError::Invalid(format!("dense.index group_elems: {e}")))?;
        map.insert(
            name.clone(),
            Qwen4DenseIndexEntry {
                name,
                file,
                kind,
                src_off,
                src_bytes,
                dst_off,
                dst_bytes,
                ne0,
                ne1,
                code_bits,
                group_elems,
            },
        );
    }
    if map.is_empty() {
        return Err(FormatError::Invalid("dense.index has no entries".into()));
    }
    Ok(map)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Qwen4DenseI8Tensor {
    pub offset: u64,
    pub in_dim: usize,
    pub out_dim: usize,
    pub scales_offset: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Qwen4HeadI8Meta {
    pub bytes: u64,
    pub in_dim: usize,
    pub out_dim: usize,
    pub scales_offset: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Qwen4HcFp8Tensor {
    pub rows: usize,
    pub cols: usize,
    pub codes_offset: u64,
    pub scales_offset: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Qwen4DFlash2Tensor {
    pub shape: Vec<usize>,
    pub offset: u64,
    pub bytes: u64,
    pub tensor_type: String,
    pub scale: Option<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Qwen4DFlash2Meta {
    pub layers: usize,
    pub block: usize,
    pub mask_token_id: u32,
    pub target_layers: Vec<usize>,
    pub window: usize,
    pub causal: bool,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub ff: usize,
    pub rope_theta: f64,
    pub eps: f64,
    pub conv_group: usize,
    pub rank: usize,
    pub top_k: usize,
    pub bytes: u64,
    pub tensors: BTreeMap<String, Qwen4DFlash2Tensor>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Qwen4PackMeta {
    pub arch: String,
    pub name: String,
    pub block_count: usize,
    pub context_length: usize,
    pub embedding_length: usize,
    pub vocab_size: usize,
    pub rms_eps: f64,
    pub attn_head_count: usize,
    pub attn_head_count_kv: usize,
    pub attn_key_length: usize,
    pub attn_value_length: usize,
    pub full_attention_interval: usize,
    pub recurrent_layers: Vec<bool>,
    pub compress_ratios: Vec<usize>,
    pub idx_head_count: usize,
    pub idx_key_length: usize,
    pub idx_top_k: usize,
    pub rope_dim: usize,
    pub rope_freq_base: f64,
    pub rope_sections: [usize; 4],
    pub mrope_interleaved: bool,
    pub ssm_conv_kernel: usize,
    pub ssm_group_count: usize,
    pub ssm_inner_size: usize,
    pub ssm_state_size: usize,
    pub ssm_time_step_rank: usize,
    pub hc_count: usize,
    pub hc_low_rank: usize,
    pub expert_count: usize,
    pub expert_used_count: usize,
    pub expert_feed_forward_length: usize,
    pub expert_shared_feed_forward_length: usize,
    pub expert_weights_norm: bool,
    pub ple_layers: Vec<usize>,
    pub ple_ngram_size: usize,
    pub ple_heads_per_ngram: usize,
    pub ple_dim_per_head: usize,
    pub ple_conv_kernel: usize,
    pub ple_eos_token_id: u32,
    pub ple_image_token_id: u32,
    pub ple_multipliers: Vec<u64>,
    pub ple_head_vocab_sizes: Vec<u64>,
    pub ple_head_offsets: Vec<u64>,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub padding_token_id: Option<u32>,
    pub add_bos_token: bool,
    pub dense_i8: BTreeMap<String, Qwen4DenseI8Tensor>,
    pub head_i8: Option<Qwen4HeadI8Meta>,
    pub hc_fp8: BTreeMap<String, Qwen4HcFp8Tensor>,
    pub dflash2: Option<Qwen4DFlash2Meta>,
    pub vision_mmproj_section: Option<String>,
    pub vision_mmproj_bytes: Option<u64>,
}

impl Qwen4PackMeta {
    pub fn from_basalt_meta(meta: &BasaltMeta) -> Result<Self, FormatError> {
        let arch = meta.architecture().to_string();
        if arch != "qwen4exp" {
            return Err(FormatError::Invalid(format!(
                "expected qwen4exp architecture, got {arch}"
            )));
        }
        let req_usize = |k: &str| -> Result<usize, FormatError> {
            meta.kv_usize(k)
                .ok_or_else(|| FormatError::Invalid(format!("missing gguf_kv key {k}")))
        };
        let req_f64 = |k: &str| -> Result<f64, FormatError> {
            meta.kv_f64(k)
                .ok_or_else(|| FormatError::Invalid(format!("missing gguf_kv key {k}")))
        };
        let req_u64_vec = |k: &str| -> Result<Vec<u64>, FormatError> {
            let arr = meta
                .kv(k)
                .and_then(Value::as_array)
                .ok_or_else(|| FormatError::Invalid(format!("missing gguf_kv array {k}")))?;
            let mut out = Vec::with_capacity(arr.len());
            for v in arr {
                out.push(
                    v.as_u64()
                        .ok_or_else(|| FormatError::Invalid(format!("non-u64 in {k}")))?,
                );
            }
            Ok(out)
        };

        let block_count = req_usize("qwen4exp.block_count")?;
        if block_count == 0 {
            return Err(FormatError::Invalid(
                "qwen4exp.block_count must be > 0".into(),
            ));
        }
        let full_attention_interval = meta
            .kv_usize("qwen4exp.full_attention_interval")
            .unwrap_or(4);
        if full_attention_interval == 0 {
            return Err(FormatError::Invalid(
                "qwen4exp.full_attention_interval must be > 0".into(),
            ));
        }
        let recurrent_layers = if let Some(arr) = meta
            .kv("qwen4exp.attention.recurrent_layers")
            .and_then(Value::as_array)
        {
            arr.iter()
                .map(|v| v.as_bool().unwrap_or(false))
                .collect::<Vec<_>>()
        } else {
            (0..block_count)
                .map(|l| (l + 1) % full_attention_interval != 0)
                .collect()
        };
        let compress_ratios = if let Some(arr) = meta
            .kv("qwen4exp.attention.compress_ratios")
            .and_then(Value::as_array)
        {
            arr.iter()
                .map(|v| v.as_u64().unwrap_or(0) as usize)
                .collect::<Vec<_>>()
        } else {
            recurrent_layers
                .iter()
                .map(|&rec| if rec { 0 } else { 4 })
                .collect()
        };

        let mut rope_sections = [11usize, 11, 10, 0];
        if let Some(arr) = meta
            .kv("qwen4exp.rope.dimension_sections")
            .and_then(Value::as_array)
            && arr.len() == 4
        {
            for (i, v) in arr.iter().enumerate() {
                rope_sections[i] = v.as_u64().unwrap_or(0) as usize;
            }
        }

        let ple_layers = if let Some(arr) = meta.kv("qwen4exp.ple.layers").and_then(Value::as_array)
        {
            arr.iter()
                .filter_map(|v| v.as_u64().map(|x| x as usize))
                .collect()
        } else {
            vec![1]
        };

        let head_i8 = if let Some(hobj) = meta.raw_json.get("head_i8").and_then(Value::as_object) {
            let in_dim = hobj.get("in").and_then(Value::as_u64).unwrap_or(0) as usize;
            let out_dim = hobj.get("out").and_then(Value::as_u64).unwrap_or(0) as usize;
            if in_dim == 0 || out_dim == 0 {
                return Err(FormatError::Invalid(
                    "qwen4exp head_i8 has zero-sized dimension".into(),
                ));
            }
            Some(Qwen4HeadI8Meta {
                bytes: hobj.get("bytes").and_then(Value::as_u64).unwrap_or(0),
                in_dim,
                out_dim,
                scales_offset: hobj
                    .get("scales_offset")
                    .and_then(Value::as_u64)
                    .unwrap_or(0),
            })
        } else {
            None
        };

        let vocab_size = meta
            .kv_usize("qwen4exp.vocab_size")
            .or_else(|| {
                meta.tensors
                    .get("token_embd.weight")
                    .and_then(|t| t.shape.get(1).copied())
            })
            .or_else(|| head_i8.as_ref().map(|h| h.out_dim))
            .or_else(|| {
                meta.kv("tokenizer.ggml.tokens")
                    .and_then(Value::as_array)
                    .map(Vec::len)
            })
            .ok_or_else(|| FormatError::Invalid("cannot determine qwen4exp vocab_size".into()))?;
        if vocab_size == 0 {
            return Err(FormatError::Invalid(
                "qwen4exp vocab_size must be > 0".into(),
            ));
        }

        let mut dense_i8 = BTreeMap::new();
        if let Some(dobj) = meta
            .raw_json
            .get("dense_i8")
            .and_then(|v| v.get("tensors"))
            .and_then(Value::as_object)
        {
            for (name, val) in dobj {
                if let Some(o) = val.as_object() {
                    let in_dim = o.get("in").and_then(Value::as_u64).unwrap_or(0) as usize;
                    let out_dim = o.get("out").and_then(Value::as_u64).unwrap_or(0) as usize;
                    if in_dim == 0 || out_dim == 0 {
                        return Err(FormatError::Invalid(format!(
                            "qwen4exp dense_i8 tensor {name} has zero-sized dimension"
                        )));
                    }
                    dense_i8.insert(
                        name.clone(),
                        Qwen4DenseI8Tensor {
                            offset: o.get("offset").and_then(Value::as_u64).unwrap_or(0),
                            in_dim,
                            out_dim,
                            scales_offset: o
                                .get("scales_offset")
                                .and_then(Value::as_u64)
                                .unwrap_or(0),
                        },
                    );
                }
            }
        }

        let mut hc_fp8 = BTreeMap::new();
        if let Some(hobj) = meta
            .raw_json
            .get("hc_fp8")
            .and_then(|v| v.get("tensors"))
            .and_then(Value::as_object)
        {
            for (name, val) in hobj {
                if let Some(o) = val.as_object() {
                    let rows = o.get("rows").and_then(Value::as_u64).unwrap_or(0) as usize;
                    let cols = o.get("cols").and_then(Value::as_u64).unwrap_or(0) as usize;
                    if rows == 0 || cols == 0 {
                        return Err(FormatError::Invalid(format!(
                            "qwen4exp hc_fp8 tensor {name} has zero-sized dimension"
                        )));
                    }
                    hc_fp8.insert(
                        name.clone(),
                        Qwen4HcFp8Tensor {
                            rows,
                            cols,
                            codes_offset: o.get("codes").and_then(Value::as_u64).unwrap_or(0),
                            scales_offset: o.get("scales").and_then(Value::as_u64).unwrap_or(0),
                        },
                    );
                }
            }
        }

        let dflash2 = if let Some(dfo) = meta.raw_json.get("dflash2").and_then(Value::as_object) {
            let mut tensors = BTreeMap::new();
            if let Some(tobj) = dfo.get("tensors").and_then(Value::as_object) {
                for (name, val) in tobj {
                    if let Some(o) = val.as_object() {
                        let shape: Vec<usize> = o
                            .get("shape")
                            .and_then(Value::as_array)
                            .map(|a| {
                                a.iter()
                                    .filter_map(|x| x.as_u64().map(|u| u as usize))
                                    .collect()
                            })
                            .unwrap_or_default();
                        if shape.is_empty() || shape.contains(&0) {
                            return Err(FormatError::Invalid(format!(
                                "qwen4exp dflash2 tensor {name} has invalid zero-sized shape"
                            )));
                        }
                        tensors.insert(
                            name.clone(),
                            Qwen4DFlash2Tensor {
                                shape,
                                offset: o.get("offset").and_then(Value::as_u64).unwrap_or(0),
                                bytes: o.get("bytes").and_then(Value::as_u64).unwrap_or(0),
                                tensor_type: o
                                    .get("type")
                                    .and_then(Value::as_str)
                                    .unwrap_or("BF16")
                                    .to_string(),
                                scale: o.get("scale").and_then(Value::as_f64).map(|x| x as f32),
                            },
                        );
                    }
                }
            }
            let target_layers = dfo
                .get("target_layers")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_u64().map(|u| u as usize))
                        .collect()
                })
                .unwrap_or_default();
            Some(Qwen4DFlash2Meta {
                layers: dfo.get("layers").and_then(Value::as_u64).unwrap_or(0) as usize,
                block: dfo.get("block").and_then(Value::as_u64).unwrap_or(0) as usize,
                mask_token_id: dfo
                    .get("mask_token_id")
                    .and_then(Value::as_u64)
                    .unwrap_or(0) as u32,
                target_layers,
                window: dfo.get("window").and_then(Value::as_u64).unwrap_or(2048) as usize,
                causal: dfo.get("causal").and_then(Value::as_bool).unwrap_or(true),
                heads: dfo.get("heads").and_then(Value::as_u64).unwrap_or(16) as usize,
                kv_heads: dfo.get("kv_heads").and_then(Value::as_u64).unwrap_or(2) as usize,
                head_dim: dfo.get("head_dim").and_then(Value::as_u64).unwrap_or(128) as usize,
                ff: dfo.get("ff").and_then(Value::as_u64).unwrap_or(6144) as usize,
                rope_theta: dfo
                    .get("rope_theta")
                    .and_then(Value::as_f64)
                    .unwrap_or(10_000_000.0),
                eps: dfo.get("eps").and_then(Value::as_f64).unwrap_or(1e-6),
                conv_group: dfo.get("conv_group").and_then(Value::as_u64).unwrap_or(16) as usize,
                rank: dfo.get("rank").and_then(Value::as_u64).unwrap_or(256) as usize,
                top_k: dfo.get("top_k").and_then(Value::as_u64).unwrap_or(16) as usize,
                bytes: dfo.get("bytes").and_then(Value::as_u64).unwrap_or(0),
                tensors,
            })
        } else {
            None
        };

        let (vision_mmproj_section, vision_mmproj_bytes) =
            if let Some(vo) = meta.raw_json.get("vision").and_then(Value::as_object) {
                (
                    vo.get("mmproj")
                        .and_then(Value::as_str)
                        .map(ToOwned::to_owned),
                    vo.get("mmproj_bytes").and_then(Value::as_u64),
                )
            } else {
                (None, None)
            };

        let context_length = req_usize("qwen4exp.context_length")?;
        let embedding_length = req_usize("qwen4exp.embedding_length")?;
        let attn_head_count = req_usize("qwen4exp.attention.head_count")?;
        let attn_head_count_kv = req_usize("qwen4exp.attention.head_count_kv")?;
        let attn_key_length = req_usize("qwen4exp.attention.key_length")?;
        let attn_value_length = meta
            .kv_usize("qwen4exp.attention.value_length")
            .unwrap_or(attn_key_length);
        if context_length == 0
            || embedding_length == 0
            || attn_head_count == 0
            || attn_head_count_kv == 0
            || attn_key_length == 0
            || attn_value_length == 0
        {
            return Err(FormatError::Invalid(
                "qwen4exp dimensions must be non-zero".into(),
            ));
        }

        Ok(Self {
            arch,
            name: meta.name.clone(),
            block_count,
            context_length,
            embedding_length,
            vocab_size,
            rms_eps: req_f64("qwen4exp.attention.layer_norm_rms_epsilon")?,
            attn_head_count,
            attn_head_count_kv,
            attn_key_length,
            attn_value_length,
            full_attention_interval,
            recurrent_layers,
            compress_ratios,
            idx_head_count: req_usize("qwen4exp.attention.indexer.head_count")?,
            idx_key_length: req_usize("qwen4exp.attention.indexer.key_length")?,
            idx_top_k: req_usize("qwen4exp.attention.indexer.top_k")?,
            rope_dim: req_usize("qwen4exp.rope.dimension_count")?,
            rope_freq_base: req_f64("qwen4exp.rope.freq_base")?,
            rope_sections,
            mrope_interleaved: meta
                .kv_bool("qwen4exp.rope.mrope_interleaved")
                .unwrap_or(true),
            ssm_conv_kernel: req_usize("qwen4exp.ssm.conv_kernel")?,
            ssm_group_count: req_usize("qwen4exp.ssm.group_count")?,
            ssm_inner_size: req_usize("qwen4exp.ssm.inner_size")?,
            ssm_state_size: req_usize("qwen4exp.ssm.state_size")?,
            ssm_time_step_rank: req_usize("qwen4exp.ssm.time_step_rank")?,
            hc_count: req_usize("qwen4exp.hyper_connection.count")?,
            hc_low_rank: req_usize("qwen4exp.hyper_connection.low_rank")?,
            expert_count: req_usize("qwen4exp.expert_count")?,
            expert_used_count: req_usize("qwen4exp.expert_used_count")?,
            expert_feed_forward_length: req_usize("qwen4exp.expert_feed_forward_length")?,
            expert_shared_feed_forward_length: req_usize(
                "qwen4exp.expert_shared_feed_forward_length",
            )?,
            expert_weights_norm: meta.kv_bool("qwen4exp.expert_weights_norm").unwrap_or(true),
            ple_layers,
            ple_ngram_size: meta.kv_usize("qwen4exp.ple.ngram_size").unwrap_or(3),
            ple_heads_per_ngram: meta.kv_usize("qwen4exp.ple.heads_per_ngram").unwrap_or(8),
            ple_dim_per_head: meta
                .kv_usize("qwen4exp.embedding_length_per_layer_input")
                .unwrap_or(128),
            ple_conv_kernel: meta.kv_usize("qwen4exp.ple.conv_kernel").unwrap_or(4),
            ple_eos_token_id: meta
                .kv_u64("qwen4exp.ple.eos_token_id")
                .and_then(|v| u32::try_from(v).ok())
                .unwrap_or(248044),
            ple_image_token_id: meta
                .kv_u64("qwen4exp.ple.image_token_id")
                .and_then(|v| u32::try_from(v).ok())
                .unwrap_or(248056),
            ple_multipliers: req_u64_vec("qwen4exp.ple.layer_multipliers")?,
            ple_head_vocab_sizes: req_u64_vec("qwen4exp.ple.head_vocab_sizes")?,
            ple_head_offsets: req_u64_vec("qwen4exp.ple.head_offsets")?,
            bos_token_id: meta
                .kv_u64("tokenizer.ggml.bos_token_id")
                .and_then(|v| u32::try_from(v).ok())
                .unwrap_or(248044),
            eos_token_id: meta
                .kv_u64("tokenizer.ggml.eos_token_id")
                .and_then(|v| u32::try_from(v).ok())
                .unwrap_or(248046),
            padding_token_id: meta
                .kv_u64("tokenizer.ggml.padding_token_id")
                .and_then(|v| u32::try_from(v).ok()),
            add_bos_token: meta
                .kv_bool("tokenizer.ggml.add_bos_token")
                .unwrap_or(false),
            dense_i8,
            head_i8,
            hc_fp8,
            dflash2,
            vision_mmproj_section,
            vision_mmproj_bytes,
        })
    }
}

impl Mistral5PackMeta {
    pub fn from_basalt_meta(meta: &BasaltMeta) -> Result<Self, FormatError> {
        let req_usize = |k: &str| -> Result<usize, FormatError> {
            meta.kv_usize(k)
                .ok_or_else(|| FormatError::Invalid(format!("missing gguf_kv key {k}")))
        };
        let req_str = |k: &str| -> Result<String, FormatError> {
            meta.kv_str(k)
                .map(ToOwned::to_owned)
                .ok_or_else(|| FormatError::Invalid(format!("missing gguf_kv key {k}")))
        };
        let req_f64 = |k: &str| -> Result<f64, FormatError> {
            meta.kv_f64(k)
                .ok_or_else(|| FormatError::Invalid(format!("missing gguf_kv key {k}")))
        };

        let arch = meta
            .kv_str("general.architecture")
            .unwrap_or(meta.arch.as_str())
            .to_string();
        if arch != "mistral5" {
            return Err(FormatError::Invalid(format!(
                "expected mistral5 architecture, got {arch}"
            )));
        }

        let bos_token_id = meta
            .kv_u64("tokenizer.ggml.bos_token_id")
            .and_then(|v| u32::try_from(v).ok())
            .unwrap_or(1);
        let eos_token_id = meta
            .kv_u64("tokenizer.ggml.eos_token_id")
            .and_then(|v| u32::try_from(v).ok())
            .unwrap_or(2);
        let padding_token_id = meta
            .kv_u64("tokenizer.ggml.padding_token_id")
            .and_then(|v| u32::try_from(v).ok());
        let unknown_token_id = meta
            .kv_u64("tokenizer.ggml.unknown_token_id")
            .and_then(|v| u32::try_from(v).ok());

        let vision = if let Some(v_blocks) = meta.kv_usize("mistral5.vision.block_count") {
            Some(Mistral5VisionPackMeta {
                block_count: v_blocks,
                embedding_length: req_usize("mistral5.vision.embedding_length")?,
                feed_forward_length: req_usize("mistral5.vision.feed_forward_length")?,
                head_count: req_usize("mistral5.vision.head_count")?,
                patch_size: req_usize("mistral5.vision.patch_size")?,
                image_size: req_usize("mistral5.vision.image_size")?,
                spatial_merge_size: meta
                    .kv_usize("mistral5.vision.spatial_merge_size")
                    .unwrap_or(2),
                rope_freq_base: meta
                    .kv_f64("mistral5.vision.rope.freq_base")
                    .unwrap_or(10_000.0),
                image_token_id: meta
                    .kv_u64("mistral5.vision.image_token_id")
                    .and_then(|v| u32::try_from(v).ok())
                    .unwrap_or(10),
                image_break_token_id: meta
                    .kv_u64("mistral5.vision.image_break_token_id")
                    .and_then(|v| u32::try_from(v).ok())
                    .unwrap_or(12),
                image_end_token_id: meta
                    .kv_u64("mistral5.vision.image_end_token_id")
                    .and_then(|v| u32::try_from(v).ok())
                    .unwrap_or(13),
            })
        } else {
            None
        };

        let out_cfg = Self {
            arch,
            name: meta.name.clone(),
            block_count: req_usize("mistral5.block_count")?,
            layer_pattern: req_str("mistral5.layer_pattern")?,
            context_length: req_usize("mistral5.context_length")?,
            embedding_length: req_usize("mistral5.embedding_length")?,
            feed_forward_length: req_usize("mistral5.feed_forward_length")?,
            vocab_size: req_usize("mistral5.vocab_size")?,
            rms_eps: req_f64("mistral5.attention.layer_norm_rms_epsilon")?,
            attn_head_count: req_usize("mistral5.attention.head_count")?,
            attn_head_count_kv: req_usize("mistral5.attention.head_count_kv")?,
            attn_key_length: req_usize("mistral5.attention.key_length")?,
            idx_head_count: req_usize("mistral5.attention.indexer.head_count")?,
            idx_key_length: req_usize("mistral5.attention.indexer.key_length")?,
            idx_top_k: req_usize("mistral5.attention.indexer.top_k")?,
            idx_layer_norm_eps: req_f64("mistral5.attention.indexer.layer_norm_epsilon")?,
            gdp_head_count: req_usize("mistral5.gdp.head_count")?,
            gdp_key_length: req_usize("mistral5.gdp.key_length")?,
            gdp_value_length: req_usize("mistral5.gdp.value_length")?,
            gdp_householder_count: req_usize("mistral5.gdp.householder_count")?,
            gdp_conv_kernel: req_usize("mistral5.gdp.conv_kernel")?,
            residual_stream_count: req_usize("mistral5.residual.stream_count")?,
            residual_max_forget: req_f64("mistral5.residual.max_forget")?,
            expert_count: req_usize("mistral5.expert_count")?,
            expert_used_count: req_usize("mistral5.expert_used_count")?,
            expert_shared_count: req_usize("mistral5.expert_shared_count")?,
            expert_feed_forward_length: req_usize("mistral5.expert_feed_forward_length")?,
            expert_latent_length: req_usize("mistral5.expert_latent_length")?,
            expert_weights_scale: req_f64("mistral5.expert_weights_scale")?,
            expert_layer_count: req_usize("mistral5.expert_layer_count")?,
            activation_clamp: req_f64("mistral5.activation_clamp")?,
            nextn_predict_layers: meta.kv_usize("mistral5.nextn_predict_layers").unwrap_or(0),
            nextn_depth: meta.kv_usize("mistral5.nextn_depth").unwrap_or(0),
            bos_token_id,
            eos_token_id,
            padding_token_id,
            unknown_token_id,
            add_bos_token: meta.kv_bool("tokenizer.ggml.add_bos_token").unwrap_or(true),
            tokenizer_pattern: meta
                .kv_str("mistral5.tokenizer.pattern")
                .map(ToOwned::to_owned),
            tokenizer_version: meta
                .kv_str("mistral5.tokenizer.version")
                .map(ToOwned::to_owned),
            vision,
        };
        if out_cfg.block_count == 0
            || out_cfg.context_length == 0
            || out_cfg.embedding_length == 0
            || out_cfg.feed_forward_length == 0
            || out_cfg.vocab_size == 0
            || out_cfg.attn_head_count == 0
            || out_cfg.attn_head_count_kv == 0
            || out_cfg.attn_key_length == 0
        {
            return Err(FormatError::Invalid(
                "mistral5 dimensions must be non-zero".into(),
            ));
        }
        Ok(out_cfg)
    }
}

impl MuseGlimmerPackMeta {
    pub fn from_basalt_meta(meta: &BasaltMeta) -> Result<Self, FormatError> {
        let req_usize = |k: &str| -> Result<usize, FormatError> {
            meta.kv_usize(k)
                .ok_or_else(|| FormatError::Invalid(format!("missing gguf_kv key {k}")))
        };
        let req_f64 = |k: &str| -> Result<f64, FormatError> {
            meta.kv_f64(k)
                .ok_or_else(|| FormatError::Invalid(format!("missing gguf_kv key {k}")))
        };
        let req_bool_vec = |k: &str| -> Result<Vec<bool>, FormatError> {
            let arr = meta
                .kv(k)
                .and_then(Value::as_array)
                .ok_or_else(|| FormatError::Invalid(format!("missing bool array {k}")))?;
            arr.iter()
                .map(|v| {
                    v.as_bool()
                        .ok_or_else(|| FormatError::Invalid(format!("non-bool element in {k}")))
                })
                .collect()
        };
        let req_usize_vec = |k: &str| -> Result<Vec<usize>, FormatError> {
            let arr = meta
                .kv(k)
                .and_then(Value::as_array)
                .ok_or_else(|| FormatError::Invalid(format!("missing int array {k}")))?;
            arr.iter()
                .map(|v| {
                    v.as_u64()
                        .and_then(|u| usize::try_from(u).ok())
                        .ok_or_else(|| FormatError::Invalid(format!("non-usize element in {k}")))
                })
                .collect()
        };

        let arch = meta
            .kv_str("general.architecture")
            .unwrap_or(meta.arch.as_str())
            .to_string();
        if arch != "museglimmer" {
            return Err(FormatError::Invalid(format!(
                "expected museglimmer architecture, got {arch}"
            )));
        }

        let block_count = req_usize("museglimmer.block_count")?;
        let swa_pattern = req_bool_vec("museglimmer.attention.sliding_window_pattern")?;
        if swa_pattern.len() != block_count {
            return Err(FormatError::Invalid(format!(
                "sliding_window_pattern len {} != block_count {block_count}",
                swa_pattern.len()
            )));
        }

        let vocab_size = meta
            .kv_usize("museglimmer.vocab_size")
            .or_else(|| {
                meta.kv("tokenizer.ggml.tokens")
                    .and_then(Value::as_array)
                    .map(Vec::len)
            })
            .ok_or_else(|| FormatError::Invalid("missing museglimmer.vocab_size".into()))?;
        let vocab_rows = meta
            .tensors
            .get("token_embd.weight")
            .and_then(|t| t.shape.get(1).copied())
            .unwrap_or_else(|| vocab_size.div_ceil(128) * 128);

        let attn_key_length = req_usize("museglimmer.attention.key_length")?;
        let attn_value_length = meta
            .kv_usize("museglimmer.attention.value_length")
            .unwrap_or(attn_key_length);

        let bos_token_id = meta
            .kv_u64("tokenizer.ggml.bos_token_id")
            .and_then(|v| u32::try_from(v).ok())
            .unwrap_or(200_000);
        let eos_token_id = meta
            .kv_u64("tokenizer.ggml.eos_token_id")
            .and_then(|v| u32::try_from(v).ok())
            .unwrap_or(200_001);
        let padding_token_id = meta
            .kv_u64("tokenizer.ggml.padding_token_id")
            .and_then(|v| u32::try_from(v).ok());

        let dflash = if let Some(d_blocks) = meta.kv_usize("museglimmer.dflash.block_count") {
            let mask_u64 = meta
                .kv_u64("museglimmer.dflash.mask_token_id")
                .ok_or_else(|| {
                    FormatError::Invalid("missing museglimmer.dflash.mask_token_id".into())
                })?;
            let mask_token_id = u32::try_from(mask_u64).map_err(|_| {
                FormatError::Invalid("museglimmer.dflash.mask_token_id overflow".into())
            })?;
            Some(MuseGlimmerDFlashPackMeta {
                block_count: d_blocks,
                block_size: req_usize("museglimmer.dflash.block_size")?,
                mask_token_id,
                target_layers: req_usize_vec("museglimmer.dflash.target_layers")?,
                conv_kernel: req_usize("museglimmer.dflash.conv_kernel")?,
                conv_group: req_usize("museglimmer.dflash.conv_group")?,
                selector_rank: req_usize("museglimmer.dflash.selector_rank")?,
                selector_top_k: req_usize("museglimmer.dflash.selector_top_k")?,
                sliding_window: req_usize("museglimmer.dflash.sliding_window")?,
                attn_head_count: req_usize("museglimmer.dflash.attention.head_count")?,
                attn_head_count_kv: req_usize("museglimmer.dflash.attention.head_count_kv")?,
                attn_key_length: req_usize("museglimmer.dflash.attention.key_length")?,
                feed_forward_length: req_usize("museglimmer.dflash.feed_forward_length")?,
                rope_freq_base: req_f64("museglimmer.dflash.rope.freq_base")?,
                rms_eps: req_f64("museglimmer.dflash.attention.layer_norm_rms_epsilon")?,
            })
        } else {
            None
        };

        let vision = if let Some(v_blocks) = meta.kv_usize("museglimmer.vision.block_count") {
            let full_attention_pattern = req_bool_vec("museglimmer.vision.full_attention_pattern")?;
            if full_attention_pattern.len() != v_blocks {
                return Err(FormatError::Invalid(format!(
                    "vision full_attention_pattern len {} != block_count {v_blocks}",
                    full_attention_pattern.len()
                )));
            }
            Some(MuseGlimmerVisionPackMeta {
                block_count: v_blocks,
                embedding_length: req_usize("museglimmer.vision.embedding_length")?,
                feed_forward_length: req_usize("museglimmer.vision.feed_forward_length")?,
                head_count: req_usize("museglimmer.vision.attention.head_count")?,
                layer_norm_eps: req_f64("museglimmer.vision.attention.layer_norm_epsilon")?,
                patch_size: req_usize("museglimmer.vision.patch_size")?,
                merge_size: req_usize("museglimmer.vision.merge_size")?,
                temporal_patch_size: req_usize("museglimmer.vision.temporal_patch_size")?,
                position_grid: req_usize("museglimmer.vision.position_grid")?,
                rope_freq_base: req_f64("museglimmer.vision.rope.freq_base")?,
                projector_hidden_size: req_usize("museglimmer.vision.projector_hidden_size")?,
                max_image_tokens: req_usize("museglimmer.vision.max_image_tokens")?,
                max_video_frame_tokens: req_usize("museglimmer.vision.max_video_frame_tokens")?,
                video_fps: req_f64("museglimmer.vision.video_fps")?,
                video_max_frames: req_usize("museglimmer.vision.video_max_frames")?,
                video_compression_ratio: req_usize("museglimmer.vision.video_compression_ratio")?,
                full_attention_pattern,
            })
        } else {
            None
        };

        let out_cfg = Self {
            arch,
            name: meta.name.clone(),
            block_count,
            context_length: req_usize("museglimmer.context_length")?,
            embedding_length: req_usize("museglimmer.embedding_length")?,
            feed_forward_length: req_usize("museglimmer.feed_forward_length")?,
            vocab_size,
            vocab_rows,
            attn_head_count: req_usize("museglimmer.attention.head_count")?,
            attn_head_count_kv: req_usize("museglimmer.attention.head_count_kv")?,
            attn_key_length,
            attn_value_length,
            sliding_window: req_usize("museglimmer.attention.sliding_window")?,
            sliding_window_pattern: swa_pattern,
            rms_eps: req_f64("museglimmer.attention.layer_norm_rms_epsilon")?,
            post_norm_eps: req_f64("museglimmer.attention.post_norm_epsilon")?,
            q_scale: req_f64("museglimmer.attention.q_scale")?,
            rope_freq_base: req_f64("museglimmer.rope.freq_base")?,
            output_multiplier: req_f64("museglimmer.output_multiplier")?,
            final_logit_softcapping: req_f64("museglimmer.final_logit_softcapping")?,
            bos_token_id,
            eos_token_id,
            padding_token_id,
            add_bos_token: meta
                .kv_bool("tokenizer.ggml.add_bos_token")
                .unwrap_or(false),
            image_token_id: meta
                .kv_u64("museglimmer.image_token_id")
                .and_then(|v| u32::try_from(v).ok()),
            video_token_id: meta
                .kv_u64("museglimmer.video_token_id")
                .and_then(|v| u32::try_from(v).ok()),
            dflash,
            vision,
        };
        if out_cfg.block_count == 0
            || out_cfg.context_length == 0
            || out_cfg.embedding_length == 0
            || out_cfg.feed_forward_length == 0
            || out_cfg.vocab_size == 0
            || out_cfg.attn_head_count == 0
            || out_cfg.attn_head_count_kv == 0
            || out_cfg.attn_key_length == 0
            || out_cfg.attn_value_length == 0
        {
            return Err(FormatError::Invalid(
                "museglimmer dimensions must be non-zero".into(),
            ));
        }
        Ok(out_cfg)
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BasaltTokenizerAssets {
    pub vocab_json: Option<Vec<u8>>,
    pub merges_txt: Option<Vec<u8>>,
    pub token_type_json: Option<Vec<u8>>,
    pub tokenizer_json: Option<Vec<u8>>,
    pub pattern: Option<String>,
}

fn multipart_sibling_path(main_path: &Path, part_index: usize) -> Result<PathBuf, FormatError> {
    let parent = main_path.parent().unwrap_or_else(|| Path::new("."));
    let stem = main_path
        .file_stem()
        .and_then(|s| s.to_str())
        .ok_or_else(|| FormatError::Invalid("invalid basalt filename".into()))?;
    let part_num = part_index + 1;
    let filename = match main_path.extension().and_then(|e| e.to_str()) {
        Some(ext) if !ext.is_empty() => format!("{stem}-{part_num:02}.{ext}"),
        _ => format!("{stem}-{part_num:02}"),
    };
    Ok(parent.join(filename))
}

#[derive(Debug, Clone)]
pub struct BasaltFile {
    pub path: PathBuf,
    pub part_paths: Vec<PathBuf>,
    pub header: BasaltFileHeader,
    pub part_entries: Vec<BasaltPartEntry>,
    pub sections: Vec<BasaltSection>,
    pub experts_layout: Option<ExpertsLayout>,
    pub meta: Option<BasaltMeta>,
    pub trunk_overlays: Vec<PathBuf>,
    pub trunk_overrides: BTreeMap<String, BasaltDiskSlice>,
}

impl BasaltFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, FormatError> {
        let mut bf = Self::open_headers_only(path)?;
        if bf.section("experts.layout").is_some() {
            let raw = bf.read_section_bytes("experts.layout")?;
            let text = std::str::from_utf8(&raw).map_err(|e| {
                FormatError::Invalid(format!("experts.layout is not valid UTF-8: {e}"))
            })?;
            let layout = ExpertsLayout::parse(text)?;
            if let Some(exp_sec) = bf.section("experts")
                && layout.total_bytes != exp_sec.bytes
            {
                return Err(FormatError::Invalid(format!(
                    "experts.layout total {} != experts section bytes {}",
                    layout.total_bytes, exp_sec.bytes
                )));
            }
            bf.experts_layout = Some(layout);
        }
        if bf.section("meta").is_some() {
            let raw = bf.read_section_bytes("meta")?;
            let meta = BasaltMeta::parse_bytes(&raw)?;
            if let Some(gguf_sec) = bf.section("gguf") {
                for (tname, t) in &meta.tensors {
                    let end = t.offset.checked_add(t.bytes).ok_or_else(|| {
                        FormatError::Invalid(format!("basalt tensor {tname} offset overflow"))
                    })?;
                    if end > gguf_sec.bytes {
                        return Err(FormatError::Invalid(format!(
                            "basalt tensor {tname} [{}, {end}) exceeds gguf section bytes {}",
                            t.offset, gguf_sec.bytes
                        )));
                    }
                }
            }
            bf.meta = Some(meta);
        }
        Ok(bf)
    }

    pub fn open_headers_only(path: impl AsRef<Path>) -> Result<Self, FormatError> {
        let main_path = path.as_ref().to_path_buf();
        let mut f = File::open(&main_path)?;
        let actual_len = f.metadata()?.len();
        if actual_len < BASALT_HEADER_BYTES as u64 {
            return Err(FormatError::Invalid(format!(
                "basalt file {} shorter than {BASALT_HEADER_BYTES} bytes",
                main_path.display()
            )));
        }
        let mut hdr_buf = vec![0u8; BASALT_HEADER_BYTES];
        f.read_exact(&mut hdr_buf)?;
        let header = BasaltFileHeader::parse(&hdr_buf)?;
        if header.file_bytes != actual_len {
            return Err(FormatError::Invalid(format!(
                "basalt header file_bytes {} != actual file length {actual_len}",
                header.file_bytes
            )));
        }
        if header.part != 0 {
            return Err(FormatError::Invalid(format!(
                "expected primary basalt part 0, got {}",
                header.part
            )));
        }

        let sec_table_start = BASALT_FILE_HEADER_BYTES;
        let sec_table_bytes = (header.n_sections as usize) * BASALT_SECTION_ENTRY_BYTES;
        let part_table_start = sec_table_start + sec_table_bytes;
        let part_table_bytes = (header.extra_parts as usize) * BASALT_PART_ENTRY_BYTES;
        if part_table_start + part_table_bytes > BASALT_HEADER_BYTES {
            return Err(FormatError::Invalid(
                "basalt section + part tables exceed 64 KiB header".into(),
            ));
        }

        let mut sections = Vec::with_capacity(header.n_sections as usize);
        for i in 0..(header.n_sections as usize) {
            let off = sec_table_start + i * BASALT_SECTION_ENTRY_BYTES;
            sections.push(BasaltSection::parse(
                &hdr_buf[off..off + BASALT_SECTION_ENTRY_BYTES],
            )?);
        }

        let mut part_entries = Vec::with_capacity(header.extra_parts as usize);
        for i in 0..(header.extra_parts as usize) {
            let off = part_table_start + i * BASALT_PART_ENTRY_BYTES;
            part_entries.push(BasaltPartEntry::parse(
                &hdr_buf[off..off + BASALT_PART_ENTRY_BYTES],
            )?);
        }

        let mut part_paths = Vec::with_capacity(1 + part_entries.len());
        let mut part_sizes = Vec::with_capacity(1 + part_entries.len());
        part_paths.push(main_path.clone());
        part_sizes.push(actual_len);

        for (i, pe) in part_entries.iter().enumerate() {
            let part_idx = i + 1;
            let sib_path = multipart_sibling_path(&main_path, part_idx)?;
            let mut sf = File::open(&sib_path)?;
            let slen = sf.metadata()?.len();
            if slen != pe.bytes || slen < BASALT_HEADER_BYTES as u64 {
                return Err(FormatError::Invalid(format!(
                    "basalt sibling part {} size {slen} != expected {}",
                    sib_path.display(),
                    pe.bytes
                )));
            }
            let mut shdr_buf = [0u8; BASALT_FILE_HEADER_BYTES];
            sf.read_exact(&mut shdr_buf)?;
            let shdr = BasaltFileHeader::parse(&shdr_buf)?;
            if shdr.version != header.version
                || shdr.part != part_idx as u8
                || shdr.file_bytes != pe.bytes
                || shdr.pack_id != pe.pack_id
            {
                return Err(FormatError::Invalid(format!(
                    "basalt sibling part {} header mismatch",
                    sib_path.display()
                )));
            }
            part_paths.push(sib_path);
            part_sizes.push(slen);
        }

        let mut seen_names: BTreeSet<&str> = BTreeSet::new();
        let mut by_part: Vec<Vec<(u64, u64, &str)>> = vec![Vec::new(); part_sizes.len()];
        for sec in &sections {
            if !seen_names.insert(sec.name.as_str()) {
                return Err(FormatError::Invalid(format!(
                    "duplicate basalt section {}",
                    sec.name
                )));
            }
            let p = sec.part as usize;
            if p >= part_sizes.len() {
                return Err(FormatError::Invalid(format!(
                    "section {} references missing part {}",
                    sec.name, sec.part
                )));
            }
            if sec.offset < BASALT_HEADER_BYTES as u64 {
                return Err(FormatError::Invalid(format!(
                    "section {} offset {} overlaps 64 KiB header",
                    sec.name, sec.offset
                )));
            }
            let end = sec.offset.checked_add(sec.bytes).ok_or_else(|| {
                FormatError::Invalid(format!("section {} offset overflow", sec.name))
            })?;
            if end > part_sizes[p] {
                return Err(FormatError::Invalid(format!(
                    "section {} [{}, {end}) exceeds part {} size {}",
                    sec.name, sec.offset, sec.part, part_sizes[p]
                )));
            }
            by_part[p].push((sec.offset, end, sec.name.as_str()));
        }
        for (part_idx, intervals) in by_part.iter_mut().enumerate() {
            intervals.sort_by_key(|&(s, e, _)| (s, e));
            for pair in intervals.windows(2) {
                let (s0, e0, n0) = pair[0];
                let (s1, _e1, n1) = pair[1];
                if s1 < e0 || s1 == s0 {
                    return Err(FormatError::Invalid(format!(
                        "overlapping basalt sections in part {part_idx}: {n0} [{s0}, {e0}) and {n1} at {s1}"
                    )));
                }
            }
        }

        Ok(Self {
            path: main_path,
            part_paths,
            header,
            part_entries,
            sections,
            experts_layout: None,
            meta: None,
            trunk_overlays: Vec::new(),
            trunk_overrides: BTreeMap::new(),
        })
    }

    pub fn section(&self, name: &str) -> Option<&BasaltSection> {
        self.sections.iter().find(|s| s.name == name)
    }

    pub fn sections(&self) -> &[BasaltSection] {
        &self.sections
    }

    pub fn part_path(&self, part: u8) -> Option<&Path> {
        self.part_paths.get(part as usize).map(PathBuf::as_path)
    }

    pub fn list_tokenizer_sections(&self) -> Vec<&BasaltSection> {
        self.sections
            .iter()
            .filter(|s| s.name.starts_with("tokenizer/"))
            .collect()
    }

    pub fn section_table_sha256(&self) -> Result<[u8; 32], FormatError> {
        let mut f = File::open(&self.path)?;
        let len = (self.header.n_sections as usize) * BASALT_SECTION_ENTRY_BYTES;
        let mut buf = vec![0u8; len];
        f.seek(SeekFrom::Start(BASALT_FILE_HEADER_BYTES as u64))?;
        f.read_exact(&mut buf)?;
        Ok(sha256(&buf))
    }

    pub fn read_section_bytes(&self, name: &str) -> Result<Vec<u8>, FormatError> {
        let sec = self
            .section(name)
            .ok_or_else(|| FormatError::Invalid(format!("missing basalt section {name}")))?;
        if sec.bytes > BASALT_MAX_METADATA_SECTION_BYTES {
            return Err(FormatError::Invalid(format!(
                "basalt section {name} size {} exceeds metadata cap {BASALT_MAX_METADATA_SECTION_BYTES}",
                sec.bytes
            )));
        }
        let len = usize::try_from(sec.bytes).map_err(|_| {
            FormatError::Invalid(format!("basalt section {name} too large to buffer"))
        })?;
        let path = self.part_path(sec.part).ok_or_else(|| {
            FormatError::Invalid(format!("missing part {} for section {name}", sec.part))
        })?;
        let mut f = File::open(path)?;
        f.seek(SeekFrom::Start(sec.offset))?;
        let mut out = vec![0u8; len];
        f.read_exact(&mut out)?;
        Ok(out)
    }

    pub fn verify_section_sha256(&self, name: &str) -> Result<bool, FormatError> {
        let sec = self
            .section(name)
            .ok_or_else(|| FormatError::Invalid(format!("missing basalt section {name}")))?;
        let path = self.part_path(sec.part).ok_or_else(|| {
            FormatError::Invalid(format!("missing part {} for section {name}", sec.part))
        })?;
        let mut f = File::open(path)?;
        f.seek(SeekFrom::Start(sec.offset))?;
        let digest = sha256_reader(&mut f, sec.bytes)?;
        Ok(digest == sec.sha256)
    }

    pub fn gguf_section(&self) -> Option<&BasaltSection> {
        self.section("gguf")
    }

    pub fn tensor(&self, name: &str) -> Option<&BasaltTensorMeta> {
        self.meta.as_ref()?.tensors.get(name)
    }

    pub fn tensor_disk_location(&self, name: &str) -> Result<BasaltDiskSlice, FormatError> {
        if let Some(ov) = self.trunk_overrides.get(name) {
            return Ok(ov.clone());
        }
        let gguf = self
            .gguf_section()
            .ok_or_else(|| FormatError::Invalid("missing gguf section in basalt".into()))?;
        let t = self
            .tensor(name)
            .ok_or_else(|| FormatError::Invalid(format!("missing basalt tensor {name}")))?;
        let end = t
            .offset
            .checked_add(t.bytes)
            .ok_or_else(|| FormatError::Invalid(format!("basalt tensor {name} offset overflow")))?;
        if end > gguf.bytes {
            return Err(FormatError::Invalid(format!(
                "basalt tensor {name} exceeds gguf section"
            )));
        }
        let file_offset = gguf.offset.checked_add(t.offset).ok_or_else(|| {
            FormatError::Invalid(format!("basalt tensor {name} file offset overflow"))
        })?;
        let part_path = self
            .part_path(gguf.part)
            .ok_or_else(|| FormatError::Invalid("missing part path for gguf section".into()))?
            .to_path_buf();
        Ok(BasaltDiskSlice {
            part: gguf.part,
            part_path,
            file_offset,
            byte_len: t.bytes,
            dtype: t.dtype,
            shape: t.shape.clone(),
        })
    }

    pub fn read_tensor_bytes(&self, name: &str) -> Result<Vec<u8>, FormatError> {
        let loc = self.tensor_disk_location(name)?;
        let len = usize::try_from(loc.byte_len).map_err(|_| {
            FormatError::Invalid(format!("basalt tensor {name} too large to buffer"))
        })?;
        let mut f = File::open(&loc.part_path)?;
        f.seek(SeekFrom::Start(loc.file_offset))?;
        let mut out = vec![0u8; len];
        f.read_exact(&mut out)?;
        Ok(out)
    }

    pub fn trunk_overlay_header_digest(path: impl AsRef<Path>) -> Result<[u8; 32], FormatError> {
        let ov = Self::open_headers_only(path)?;
        let mut buf = Vec::new();
        for sec in &ov.sections {
            buf.extend_from_slice(sec.name.as_bytes());
            buf.push(0);
            buf.extend_from_slice(&sec.bytes.to_le_bytes());
            buf.extend_from_slice(&sec.sha256);
        }
        let len = buf.len() as u64;
        let mut cursor = std::io::Cursor::new(buf);
        sha256_reader(&mut cursor, len)
    }

    pub fn apply_trunk_overlay(&mut self, path: impl AsRef<Path>) -> Result<usize, FormatError> {
        let overlay_path = path.as_ref().to_path_buf();
        let ov = Self::open_headers_only(&overlay_path)?;
        let meta_raw = ov.read_section_bytes("meta")?;
        let root: Value = serde_json::from_slice(&meta_raw)?;
        let obj = root.as_object().ok_or_else(|| {
            FormatError::Invalid("trunk overlay meta must be a JSON object".into())
        })?;
        let format = obj.get("format").and_then(Value::as_str).unwrap_or("");
        if format != "xolotl" && format != "basalt" {
            return Err(FormatError::Invalid(format!(
                "trunk overlay {} has unsupported format {format:?}",
                overlay_path.display()
            )));
        }
        let arch = obj.get("arch").and_then(Value::as_str).unwrap_or("");
        if arch != "mistral5-trunk" {
            return Err(FormatError::Invalid(format!(
                "trunk overlay {} has unsupported arch {arch:?}",
                overlay_path.display()
            )));
        }
        let gguf = ov.gguf_section().ok_or_else(|| {
            FormatError::Invalid(format!(
                "trunk overlay {} missing gguf section",
                overlay_path.display()
            ))
        })?;
        let gguf_part_path = ov
            .part_path(gguf.part)
            .ok_or_else(|| {
                FormatError::Invalid(format!(
                    "trunk overlay {} missing part path for gguf section",
                    overlay_path.display()
                ))
            })?
            .to_path_buf();
        let base_meta = self.meta.as_ref().ok_or_else(|| {
            FormatError::Invalid("cannot apply trunk overlay before base meta is loaded".into())
        })?;
        let base_prints = extract_source_fingerprints(&base_meta.raw_json);
        let ov_prints = extract_source_fingerprints(&root);
        if ov_prints.is_empty() || ov_prints != base_prints {
            return Err(FormatError::Invalid(format!(
                "trunk overlay {} was built for a different base release",
                overlay_path.display()
            )));
        }
        let tensors_obj = obj
            .get("tensors")
            .and_then(Value::as_object)
            .ok_or_else(|| {
                FormatError::Invalid(format!(
                    "trunk overlay {} missing meta.tensors",
                    overlay_path.display()
                ))
            })?;
        let mut staged: Vec<(String, BasaltDiskSlice)> = Vec::with_capacity(tensors_obj.len());
        for (tname, tval) in tensors_obj {
            if !tname.starts_with("blk.") {
                return Err(FormatError::Invalid(format!(
                    "trunk overlay {} tensor {tname} is outside blk.* trunk",
                    overlay_path.display()
                )));
            }
            let base_t = base_meta.tensors.get(tname).ok_or_else(|| {
                FormatError::Invalid(format!(
                    "trunk overlay {} tensor {tname} does not exist in base pack",
                    overlay_path.display()
                ))
            })?;
            let tobj = tval.as_object().ok_or_else(|| {
                FormatError::Invalid(format!(
                    "trunk overlay {} tensor {tname} must be a JSON object",
                    overlay_path.display()
                ))
            })?;
            let type_id = tobj
                .get("type_id")
                .and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| {
                    FormatError::Invalid(format!(
                        "trunk overlay {} tensor {tname} missing type_id",
                        overlay_path.display()
                    ))
                })?;
            let dtype = basalt_type_id_to_dtype(type_id)?;
            let shape_arr = tobj.get("shape").and_then(Value::as_array).ok_or_else(|| {
                FormatError::Invalid(format!(
                    "trunk overlay {} tensor {tname} missing shape",
                    overlay_path.display()
                ))
            })?;
            let mut shape = Vec::with_capacity(shape_arr.len());
            for dim in shape_arr {
                let d = dim.as_u64().ok_or_else(|| {
                    FormatError::Invalid(format!(
                        "trunk overlay {} tensor {tname} non-integer shape dim",
                        overlay_path.display()
                    ))
                })?;
                let d_usize = usize::try_from(d).map_err(|_| {
                    FormatError::Invalid(format!(
                        "trunk overlay {} tensor {tname} shape dim overflow",
                        overlay_path.display()
                    ))
                })?;
                shape.push(d_usize);
            }
            let bytes = tobj.get("bytes").and_then(Value::as_u64).ok_or_else(|| {
                FormatError::Invalid(format!(
                    "trunk overlay {} tensor {tname} missing bytes",
                    overlay_path.display()
                ))
            })?;
            let offset = tobj.get("offset").and_then(Value::as_u64).ok_or_else(|| {
                FormatError::Invalid(format!(
                    "trunk overlay {} tensor {tname} missing offset",
                    overlay_path.display()
                ))
            })?;
            if dtype != base_t.dtype || shape != base_t.shape || bytes != base_t.bytes {
                return Err(FormatError::Invalid(format!(
                    "trunk overlay {} tensor {tname} mismatch (dtype={dtype:?} vs {:?}, shape={shape:?} vs {:?}, bytes={bytes} vs {})",
                    overlay_path.display(),
                    base_t.dtype,
                    base_t.shape,
                    base_t.bytes
                )));
            }
            let end = offset.checked_add(bytes).ok_or_else(|| {
                FormatError::Invalid(format!(
                    "trunk overlay {} tensor {tname} offset overflow",
                    overlay_path.display()
                ))
            })?;
            if end > gguf.bytes {
                return Err(FormatError::Invalid(format!(
                    "trunk overlay {} tensor {tname} exceeds gguf section",
                    overlay_path.display()
                )));
            }
            let file_offset = gguf.offset.checked_add(offset).ok_or_else(|| {
                FormatError::Invalid(format!(
                    "trunk overlay {} tensor {tname} file offset overflow",
                    overlay_path.display()
                ))
            })?;
            staged.push((
                tname.clone(),
                BasaltDiskSlice {
                    part: gguf.part,
                    part_path: gguf_part_path.clone(),
                    file_offset,
                    byte_len: bytes,
                    dtype,
                    shape,
                },
            ));
        }
        let count = staged.len();
        for (name, slice) in staged {
            self.trunk_overrides.insert(name, slice);
        }
        self.trunk_overlays.push(overlay_path);
        Ok(count)
    }

    pub fn expert_disk_location(
        &self,
        layer: usize,
        expert_id: usize,
    ) -> Result<ExpertLocation, FormatError> {
        let exp_sec = self
            .section("experts")
            .ok_or_else(|| FormatError::Invalid("missing experts section in basalt".into()))?;
        let layout = self
            .experts_layout
            .as_ref()
            .ok_or_else(|| FormatError::Invalid("missing experts.layout in basalt".into()))?;
        if expert_id >= layout.n_expert {
            return Err(FormatError::Invalid(format!(
                "expert_id {expert_id} out of range (n_expert={})",
                layout.n_expert
            )));
        }
        let entry = layout.entry(layer).ok_or_else(|| {
            FormatError::Invalid(format!(
                "expert layer {layer} out of range (layers={})",
                layout.entries.len()
            ))
        })?;
        let rel_expert = (expert_id as u64)
            .checked_mul(entry.blob_bytes)
            .ok_or_else(|| FormatError::Invalid("expert offset overflow".into()))?;
        let rel_total = entry
            .offset
            .checked_add(rel_expert)
            .ok_or_else(|| FormatError::Invalid("expert layer offset overflow".into()))?;
        let rel_end = rel_total
            .checked_add(entry.blob_bytes)
            .ok_or_else(|| FormatError::Invalid("expert end offset overflow".into()))?;
        if rel_end > exp_sec.bytes {
            return Err(FormatError::Invalid(format!(
                "expert ({layer}, {expert_id}) exceeds experts section"
            )));
        }
        let file_offset = exp_sec
            .offset
            .checked_add(rel_total)
            .ok_or_else(|| FormatError::Invalid("expert file offset overflow".into()))?;
        let up_bytes = entry.blob_bytes / 2;
        let down_bytes = entry.blob_bytes - up_bytes;

        let experts_per_chunk =
            usize::try_from(crate::HOST_VMM_CHUNK_BYTES / entry.blob_bytes).unwrap_or(0);
        if experts_per_chunk == 0 {
            return Err(FormatError::Invalid(format!(
                "expert blob {} exceeds 128 MiB chunk",
                entry.blob_bytes
            )));
        }
        let chunks_per_layer = layout.n_expert.div_ceil(experts_per_chunk);
        let chunk_idx = layer * chunks_per_layer + (expert_id / experts_per_chunk);
        let offset_in_chunk = ((expert_id % experts_per_chunk) as u64) * entry.blob_bytes;

        Ok(ExpertLocation {
            layer,
            expert_id,
            part: exp_sec.part,
            file_offset,
            blob_bytes: entry.blob_bytes,
            up_offset: file_offset,
            up_bytes,
            down_offset: file_offset + up_bytes,
            down_bytes,
            chunk_idx,
            offset_in_chunk,
            gu_dtype: entry.gu_dtype,
            d_dtype: entry.d_dtype,
        })
    }

    pub fn verify_expert_chunk_packing(&self) -> Result<Vec<ChunkPackPlan>, FormatError> {
        let layout = self
            .experts_layout
            .as_ref()
            .ok_or_else(|| FormatError::Invalid("missing experts.layout in basalt".into()))?;
        let planner = ChunkPackPlanner::host_vmm_128m();
        let mut layer_plans = Vec::with_capacity(layout.entries.len());
        let mut chunk_offset = 0usize;

        for entry in &layout.entries {
            let items: Vec<PackItem> = (0..layout.n_expert)
                .map(|e| {
                    PackItem::new(
                        format!("l{}.e{}", entry.layer, e),
                        entry.blob_bytes,
                        BASALT_TENSOR_ALIGN,
                    )
                })
                .collect();
            let plan = planner.plan(&items, ChunkPackStrategy::Sequential)?;
            plan.verify()?;
            for (e, p) in plan.placements.iter().enumerate() {
                let loc = self.expert_disk_location(entry.layer, e)?;
                if chunk_offset + p.chunk_index != loc.chunk_idx
                    || p.offset_in_chunk != loc.offset_in_chunk
                {
                    return Err(FormatError::Invalid(format!(
                        "chunk packing mismatch for layer {} expert {e}: plan ({}, {}) != loc ({}, {})",
                        entry.layer,
                        chunk_offset + p.chunk_index,
                        p.offset_in_chunk,
                        loc.chunk_idx,
                        loc.offset_in_chunk
                    )));
                }
            }
            chunk_offset += plan.chunk_count();
            layer_plans.push(plan);
        }
        Ok(layer_plans)
    }

    pub fn extract_tokenizer_assets(&self) -> Result<BasaltTokenizerAssets, FormatError> {
        let vocab_json = if self.section("tokenizer/vocab.json").is_some() {
            Some(self.read_section_bytes("tokenizer/vocab.json")?)
        } else {
            None
        };
        let merges_txt = if self.section("tokenizer/merges.txt").is_some() {
            Some(self.read_section_bytes("tokenizer/merges.txt")?)
        } else {
            None
        };
        let token_type_json = if self.section("tokenizer/token_type.json").is_some() {
            Some(self.read_section_bytes("tokenizer/token_type.json")?)
        } else {
            None
        };
        let tokenizer_json = if self.section("tokenizer/tokenizer.json").is_some() {
            Some(self.read_section_bytes("tokenizer/tokenizer.json")?)
        } else {
            None
        };
        let pattern = self
            .meta
            .as_ref()
            .and_then(|m| m.kv_str("mistral5.tokenizer.pattern"))
            .map(ToOwned::to_owned);
        Ok(BasaltTokenizerAssets {
            vocab_json,
            merges_txt,
            token_type_json,
            tokenizer_json,
            pattern,
        })
    }

    pub fn read_tokenizer_bundle(&self) -> Result<crate::BasaltTokenizerBundle, FormatError> {
        crate::BasaltTokenizerBundle::from_basalt_file(self)
    }
}

fn extract_source_fingerprints(raw: &Value) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(sources) = raw.get("sources").and_then(Value::as_array) {
        for item in sources {
            if let Some(fp) = item
                .get("fingerprint_sha256_first_last_64mib_and_size")
                .and_then(Value::as_str)
            {
                out.push(fp.to_string());
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::io::Cursor;

    fn hex(bytes: &[u8]) -> String {
        let mut s = String::with_capacity(bytes.len() * 2);
        for b in bytes {
            s.push_str(&format!("{b:02x}"));
        }
        s
    }

    fn build_synthetic_basalt_header_and_sections(
        version: u32,
        part: u8,
        extra_parts: u8,
        pack_id: [u8; 32],
        sections: &[(&str, u64, &[u8], u8)],
        part_entries: &[(u64, [u8; 32])],
        total_file_bytes: u64,
    ) -> Vec<u8> {
        let mut buf = vec![0u8; total_file_bytes as usize];
        buf[0..8].copy_from_slice(&BASALT_MAGIC);
        buf[8..12].copy_from_slice(&version.to_le_bytes());
        buf[12..16].copy_from_slice(&(sections.len() as u32).to_le_bytes());
        buf[16..24].copy_from_slice(&total_file_bytes.to_le_bytes());
        buf[24] = part;
        buf[25] = extra_parts;
        buf[32..64].copy_from_slice(&pack_id);

        for (i, &(name, offset, data, s_part)) in sections.iter().enumerate() {
            let off = BASALT_FILE_HEADER_BYTES + i * BASALT_SECTION_ENTRY_BYTES;
            let nb = name.as_bytes();
            buf[off..off + nb.len()].copy_from_slice(nb);
            buf[off + 64..off + 72].copy_from_slice(&offset.to_le_bytes());
            buf[off + 72..off + 80].copy_from_slice(&(data.len() as u64).to_le_bytes());
            let digest = sha256(data);
            buf[off + 80..off + 112].copy_from_slice(&digest);
            buf[off + 112] = s_part;
            if s_part == part {
                buf[offset as usize..offset as usize + data.len()].copy_from_slice(data);
            }
        }

        let pt_start = BASALT_FILE_HEADER_BYTES + sections.len() * BASALT_SECTION_ENTRY_BYTES;
        for (i, &(p_bytes, p_id)) in part_entries.iter().enumerate() {
            let off = pt_start + i * BASALT_PART_ENTRY_BYTES;
            buf[off..off + 8].copy_from_slice(&p_bytes.to_le_bytes());
            buf[off + 8..off + 40].copy_from_slice(&p_id);
        }
        buf
    }

    #[test]
    fn sha256_rfc6234_vectors_and_streaming() {
        assert_eq!(
            hex(&sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            hex(&sha256(
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
            )),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        let msg = vec![0x5Au8; 131_077];
        let mut cursor = Cursor::new(&msg);
        let streamed = sha256_reader(&mut cursor, msg.len() as u64).unwrap();
        assert_eq!(streamed, sha256(&msg));
    }

    #[test]
    fn mxfp8_scale_and_fp8_e4m3_decode_checks() {
        assert_eq!(e8m0_to_f32(127), 1.0);
        assert_eq!(e8m0_to_f32(128), 2.0);
        assert_eq!(e8m0_to_f32(126), 0.5);
        assert!((e8m0_to_f32(0) - 2.0f32.powi(-127)).abs() < 1e-45);
        assert!(e8m0_to_f32(255).is_nan());

        assert_eq!(fp8_e4m3_to_f32(0x00), 0.0);
        assert_eq!(fp8_e4m3_to_f32(0x38), 1.0);
        assert_eq!(fp8_e4m3_to_f32(0xb8), -1.0);
        assert_eq!(fp8_e4m3_to_f32(0x7e), 448.0);
        assert!(fp8_e4m3_to_f32(0x7f).is_nan());
    }

    #[test]
    fn synthetic_v2_and_multipart_v3_roundtrip() {
        let dir = std::env::temp_dir().join("caldera_basalt_synthetic_test");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let meta_json = serde_json::json!({
            "format": "basalt",
            "version": 2,
            "name": "Synthetic-M5",
            "arch": "mistral5",
            "gguf_kv": {
                "general.architecture": "mistral5",
                "mistral5.block_count": 72,
                "mistral5.layer_pattern": "M-M-",
                "mistral5.context_length": 1048576,
                "mistral5.embedding_length": 3072,
                "mistral5.feed_forward_length": 12288,
                "mistral5.vocab_size": 262144,
                "mistral5.attention.layer_norm_rms_epsilon": 1e-5,
                "mistral5.attention.head_count": 16,
                "mistral5.attention.head_count_kv": 1,
                "mistral5.attention.key_length": 256,
                "mistral5.attention.indexer.head_count": 4,
                "mistral5.attention.indexer.key_length": 128,
                "mistral5.attention.indexer.top_k": 2048,
                "mistral5.attention.indexer.layer_norm_epsilon": 1e-6,
                "mistral5.gdp.head_count": 24,
                "mistral5.gdp.key_length": 128,
                "mistral5.gdp.value_length": 64,
                "mistral5.gdp.householder_count": 3,
                "mistral5.gdp.conv_kernel": 4,
                "mistral5.residual.stream_count": 3,
                "mistral5.residual.max_forget": 0.1,
                "mistral5.expert_count": 512,
                "mistral5.expert_used_count": 10,
                "mistral5.expert_shared_count": 1,
                "mistral5.expert_feed_forward_length": 4096,
                "mistral5.expert_latent_length": 768,
                "mistral5.expert_weights_scale": 3.16,
                "mistral5.expert_layer_count": 28,
                "mistral5.activation_clamp": 16.0,
                "mistral5.tokenizer.pattern": "\\s+"
            },
            "tensors": {
                "blk.0.attn_norm": {
                    "type": "F32",
                    "type_id": 0,
                    "shape": [4],
                    "bytes": 16,
                    "offset": 0,
                    "how": "f32"
                },
                "blk.0.gdp_in": {
                    "type": "MXFP8",
                    "type_id": 46,
                    "shape": [128, 2],
                    "bytes": 264,
                    "offset": 4096,
                    "how": "mxfp8_own"
                }
            }
        });
        let meta_bytes = serde_json::to_vec(&meta_json).unwrap();
        let mut gguf_bytes = vec![0u8; 4096 + 264];
        gguf_bytes[0..4].copy_from_slice(&1.5f32.to_le_bytes());
        gguf_bytes[4096] = 127;

        let part2_id = sha256(b"part2-pack");
        let part2_bytes = BASALT_HEADER_BYTES as u64 + gguf_bytes.len() as u64;
        let part2_buf =
            build_synthetic_basalt_header_and_sections(3, 1, 0, part2_id, &[], &[], part2_bytes);
        let mut part2_full = part2_buf;
        part2_full[BASALT_HEADER_BYTES..BASALT_HEADER_BYTES + gguf_bytes.len()]
            .copy_from_slice(&gguf_bytes);
        let part2_path = dir.join("pack-02.basalt");
        fs::write(&part2_path, &part2_full).unwrap();

        let vocab_bytes = b"{\"a\":0}".to_vec();
        let main_len = BASALT_HEADER_BYTES as u64 + 8192 + meta_bytes.len() as u64;
        let mut main_buf = build_synthetic_basalt_header_and_sections(
            3,
            0,
            1,
            [0u8; 32],
            &[
                (
                    "tokenizer/vocab.json",
                    BASALT_HEADER_BYTES as u64,
                    &vocab_bytes,
                    0,
                ),
                ("meta", BASALT_HEADER_BYTES as u64 + 4096, &meta_bytes, 0),
                ("gguf", BASALT_HEADER_BYTES as u64, &gguf_bytes, 1),
            ],
            &[(part2_bytes, part2_id)],
            main_len,
        );
        let sec_table_hash = sha256(
            &main_buf[BASALT_FILE_HEADER_BYTES
                ..BASALT_FILE_HEADER_BYTES + 3 * BASALT_SECTION_ENTRY_BYTES],
        );
        main_buf[32..64].copy_from_slice(&sec_table_hash);

        let main_path = dir.join("pack.basalt");
        fs::write(&main_path, &main_buf).unwrap();

        let bf = BasaltFile::open(&main_path).unwrap();
        assert_eq!(bf.header.version, 3);
        assert_eq!(bf.header.extra_parts, 1);
        assert_eq!(bf.section_table_sha256().unwrap(), sec_table_hash);
        assert!(bf.verify_section_sha256("tokenizer/vocab.json").unwrap());
        assert!(bf.verify_section_sha256("meta").unwrap());
        assert!(bf.verify_section_sha256("gguf").unwrap());

        let loc = bf.tensor_disk_location("blk.0.attn_norm").unwrap();
        assert_eq!(loc.part, 1);
        assert_eq!(loc.file_offset, BASALT_HEADER_BYTES as u64);
        let norm_bytes = bf.read_tensor_bytes("blk.0.attn_norm").unwrap();
        assert_eq!(&norm_bytes[0..4], &1.5f32.to_le_bytes());

        let mxfp8_raw = bf.read_tensor_bytes("blk.0.gdp_in").unwrap();
        assert_eq!(mxfp8_raw[0], 127);

        let cfg = bf.meta.as_ref().unwrap().mistral5_config().unwrap();
        assert_eq!(cfg.block_count, 72);
        assert_eq!(cfg.context_length, 1_048_576);
        assert_eq!(cfg.expert_count, 512);

        let tok = bf.extract_tokenizer_assets().unwrap();
        assert_eq!(tok.vocab_json.unwrap(), vocab_bytes);
        assert_eq!(tok.pattern.as_deref(), Some("\\s+"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn reads_and_verifies_real_mistral5_basalt_if_present() {
        let Some(p_os) = std::env::var_os("CALDERA_TEST_MISTRAL5_MODEL") else {
            return;
        };
        let p = Path::new(&p_os);
        if !p.is_file() {
            return;
        }
        let bf = BasaltFile::open(p).unwrap();
        assert_eq!(bf.header.version, 2);
        assert_eq!(bf.header.n_sections, 8);
        assert_eq!(bf.header.file_bytes, 59_214_119_810);
        for sec in bf.sections() {
            assert!(
                sec.is_2m_aligned(),
                "section {} is not 2 MiB aligned",
                sec.name
            );
        }

        for small_sec in [
            "experts.layout",
            "meta",
            "tokenizer/tokenizer.json",
            "tokenizer/token_type.json",
            "tokenizer/merges.txt",
            "tokenizer/vocab.json",
        ] {
            assert!(
                bf.verify_section_sha256(small_sec).unwrap(),
                "sha256 mismatch on section {small_sec}"
            );
        }

        let meta = bf.meta.as_ref().unwrap();
        assert_eq!(meta.arch, "mistral5");
        assert_eq!(meta.tensors.len(), 1048);

        let cfg = meta.mistral5_config().unwrap();
        assert_eq!(cfg.block_count, 72);
        assert_eq!(cfg.context_length, 1_048_576);
        assert_eq!(cfg.embedding_length, 3072);
        assert_eq!(cfg.vocab_size, 262_144);
        assert_eq!(cfg.expert_count, 512);
        assert_eq!(cfg.expert_used_count, 10);
        assert_eq!(cfg.expert_layer_count, 28);
        assert_eq!(cfg.nextn_predict_layers, 1);
        assert_eq!(cfg.nextn_depth, 3);
        assert!(cfg.tokenizer_pattern.is_some());

        let gdp_in = bf.tensor_disk_location("blk.0.gdp_in").unwrap();
        assert_eq!(gdp_in.dtype, DType::MxFp8);
        assert_eq!(gdp_in.shape, vec![3072, 18432]);
        assert_eq!(gdp_in.byte_len, 58_392_576);
        let gguf_sec = bf.gguf_section().unwrap();
        let attn0 = bf.tensor_disk_location("blk.0.attn_norm").unwrap();
        assert_eq!(attn0.file_offset, gguf_sec.offset);
        assert_eq!(attn0.dtype, DType::F32);
        let mut first4 = [0u8; 4];
        let mut f = File::open(p).unwrap();
        f.seek(SeekFrom::Start(attn0.file_offset)).unwrap();
        f.read_exact(&mut first4).unwrap();
        assert!(f32::from_le_bytes(first4).is_finite());

        let layout = bf.experts_layout.as_ref().unwrap();
        assert_eq!(layout.entries.len(), MISTRAL5_EXPERT_LAYERS);
        assert_eq!(layout.n_expert, MISTRAL5_EXPERTS_PER_LAYER);
        assert_eq!(layout.total_bytes, 49_627_004_928);

        let e0 = bf.expert_disk_location(0, 0).unwrap();
        assert_eq!(e0.chunk_idx, 0);
        assert_eq!(e0.offset_in_chunk, 0);
        assert_eq!(e0.file_offset, bf.section("experts").unwrap().offset);
        assert_eq!(e0.blob_bytes, MISTRAL5_EXPERT_BLOB_BYTES);
        assert_eq!(e0.up_bytes, 1_671_168);
        assert_eq!(e0.down_bytes, 1_671_168);

        let e40 = bf.expert_disk_location(0, 40).unwrap();
        assert_eq!(e40.chunk_idx, 1);
        assert_eq!(e40.offset_in_chunk, 0);

        let e_last = bf.expert_disk_location(28, 511).unwrap();
        assert_eq!(e_last.chunk_idx, MISTRAL5_TOTAL_CHUNKS - 1);
        assert_eq!(e_last.offset_in_chunk, 31 * MISTRAL5_EXPERT_BLOB_BYTES);

        let plans = bf.verify_expert_chunk_packing().unwrap();
        assert_eq!(plans.len(), MISTRAL5_EXPERT_LAYERS);
        let total_chunks: usize = plans.iter().map(|pl| pl.chunk_count()).sum();
        assert_eq!(total_chunks, MISTRAL5_TOTAL_CHUNKS);
        for plan in &plans {
            assert_eq!(plan.chunk_count(), MISTRAL5_CHUNKS_PER_LAYER);
        }

        let tok = bf.extract_tokenizer_assets().unwrap();
        assert!(tok.vocab_json.as_ref().is_some_and(|v| !v.is_empty()));
        assert!(tok.merges_txt.as_ref().is_some_and(|v| !v.is_empty()));
        assert!(tok.token_type_json.as_ref().is_some_and(|v| !v.is_empty()));
        assert!(tok.tokenizer_json.as_ref().is_some_and(|v| !v.is_empty()));
    }

    #[test]
    fn open_real_muse_glimmer_pack_if_present() {
        let Some(p_os) = std::env::var_os("CALDERA_TEST_GLIMMER_MODEL") else {
            return;
        };
        let path = Path::new(&p_os);
        if !path.exists() {
            return;
        }
        let bf = BasaltFile::open(path).unwrap();
        let meta = bf.meta.as_ref().unwrap();
        assert_eq!(meta.arch, "museglimmer");
        let cfg = meta.muse_glimmer_config().unwrap();
        assert_eq!(cfg.block_count, 52);
        assert_eq!(cfg.embedding_length, 6656);
        assert_eq!(cfg.feed_forward_length, 19968);
        assert_eq!(cfg.vocab_size, 202048);
        assert_eq!(cfg.vocab_rows, 202112);
        assert_eq!(cfg.attn_head_count, 32);
        assert_eq!(cfg.attn_head_count_kv, 2);
        assert_eq!(cfg.sliding_window, 2048);
        assert_eq!(
            cfg.sliding_window_pattern.iter().filter(|&&b| b).count(),
            39
        );
        let dflash = cfg.dflash.as_ref().unwrap();
        assert_eq!(dflash.block_count, 5);
        assert_eq!(dflash.block_size, 16);
        assert_eq!(dflash.target_layers, vec![1, 13, 25, 37, 49]);
        let vis = cfg.vision.as_ref().unwrap();
        assert_eq!(vis.block_count, 50);
        assert_eq!(vis.embedding_length, 1536);
    }

    #[test]
    fn reads_and_verifies_real_qwen4_basalt_if_present() {
        let Some(p_os) = std::env::var_os("CALDERA_TEST_QWEN4_MODEL") else {
            return;
        };
        let p = Path::new(&p_os);
        if !p.is_file() {
            return;
        }
        let bf = BasaltFile::open(p).unwrap();
        assert_eq!(bf.header.version, 2);
        assert_eq!(bf.header.n_sections, 20);
        let meta = bf.meta.as_ref().unwrap();
        assert_eq!(meta.architecture(), "qwen4exp");
        let cfg = meta.qwen4_config().unwrap();
        assert_eq!(cfg.block_count, 40);
        assert_eq!(cfg.embedding_length, 2048);
        assert_eq!(cfg.vocab_size, 248_320);
        assert_eq!(cfg.expert_count, 256);
        assert_eq!(cfg.expert_used_count, 8);
        assert_eq!(cfg.dense_i8.len(), 270);
        assert_eq!(cfg.hc_fp8.len(), 168);
        assert!(cfg.head_i8.is_some());
        assert!(cfg.dflash2.is_some());
        let layout = bf.experts_layout.as_ref().unwrap();
        assert_eq!(layout.version, 8);
        assert_eq!(layout.n_expert, 256);
        assert_eq!(layout.entries.len(), 40);
        assert_eq!(layout.total_bytes, 16_263_413_760);
        let didx_raw = bf.read_section_bytes("dense.index").unwrap();
        let didx = parse_qwen4_dense_index(std::str::from_utf8(&didx_raw).unwrap()).unwrap();
        assert_eq!(didx.len(), 739);
    }

    #[test]
    fn basalt_rejects_malformed_layouts_zero_dims_overlaps_and_oversized_meta() {
        assert!(ExpertsLayout::parse("# experts v6: n_expert 512 total 0\n0 39 39 0 0\n").is_err());

        let bad_zero_dim_meta = serde_json::json!({
            "format": "basalt",
            "version": 2,
            "name": "bad",
            "arch": "mistral5",
            "gguf_kv": {},
            "tensors": {
                "t": {
                    "type_id": 0,
                    "shape": [0, 32],
                    "bytes": 0,
                    "offset": 0
                }
            }
        });
        assert!(BasaltMeta::parse_bytes(&serde_json::to_vec(&bad_zero_dim_meta).unwrap()).is_err());

        let bad_qwen4_interval = serde_json::json!({
            "format": "basalt",
            "version": 2,
            "name": "bad-qwen4",
            "arch": "qwen4exp",
            "gguf_kv": {
                "qwen4exp.block_count": 4,
                "qwen4exp.full_attention_interval": 0
            },
            "tensors": {}
        });
        let qmeta =
            BasaltMeta::parse_bytes(&serde_json::to_vec(&bad_qwen4_interval).unwrap()).unwrap();
        assert!(qmeta.qwen4_config().is_err());

        let dir =
            std::env::temp_dir().join(format!("caldera_basalt_malformed_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let dup_buf = build_synthetic_basalt_header_and_sections(
            2,
            0,
            0,
            [0u8; 32],
            &[
                ("meta", BASALT_HEADER_BYTES as u64, b"{}", 0),
                ("meta", BASALT_HEADER_BYTES as u64 + 4096, b"{}", 0),
            ],
            &[],
            BASALT_HEADER_BYTES as u64 + 8192,
        );
        let dup_path = dir.join("dup.basalt");
        fs::write(&dup_path, &dup_buf).unwrap();
        assert!(BasaltFile::open_headers_only(&dup_path).is_err());

        let overlap_buf = build_synthetic_basalt_header_and_sections(
            2,
            0,
            0,
            [0u8; 32],
            &[
                ("a", BASALT_HEADER_BYTES as u64, &[1u8; 256], 0),
                ("b", BASALT_HEADER_BYTES as u64 + 128, &[2u8; 256], 0),
            ],
            &[],
            BASALT_HEADER_BYTES as u64 + 4096,
        );
        let overlap_path = dir.join("overlap.basalt");
        fs::write(&overlap_path, &overlap_buf).unwrap();
        assert!(BasaltFile::open_headers_only(&overlap_path).is_err());

        let huge_sec_path = dir.join("huge_meta.basalt");
        let total_sparse = BASALT_HEADER_BYTES as u64 + BASALT_MAX_METADATA_SECTION_BYTES + 4096;
        let mut hdr_only = vec![0u8; BASALT_HEADER_BYTES];
        hdr_only[0..8].copy_from_slice(&BASALT_MAGIC);
        hdr_only[8..12].copy_from_slice(&2u32.to_le_bytes());
        hdr_only[12..16].copy_from_slice(&1u32.to_le_bytes());
        hdr_only[16..24].copy_from_slice(&total_sparse.to_le_bytes());
        let sec_off = BASALT_FILE_HEADER_BYTES;
        hdr_only[sec_off..sec_off + 4].copy_from_slice(b"meta");
        hdr_only[sec_off + 64..sec_off + 72]
            .copy_from_slice(&(BASALT_HEADER_BYTES as u64).to_le_bytes());
        hdr_only[sec_off + 72..sec_off + 80]
            .copy_from_slice(&(BASALT_MAX_METADATA_SECTION_BYTES + 1).to_le_bytes());
        {
            use std::io::Write;
            let mut f = File::create(&huge_sec_path).unwrap();
            f.write_all(&hdr_only).unwrap();
            f.set_len(total_sparse).unwrap();
        }
        assert!(BasaltFile::open(&huge_sec_path).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn trunk_overlay_apply_stack_and_reject_invalid() {
        let dir = std::env::temp_dir().join(format!("caldera_basalt_trunk_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let base_t0 = [0x11u8; 64];
        let base_t1 = [0x22u8; 64];
        let mut base_gguf = Vec::new();
        base_gguf.extend_from_slice(&base_t0);
        base_gguf.resize(4096, 0);
        base_gguf.extend_from_slice(&base_t1);

        let base_meta = serde_json::json!({
            "format": "basalt",
            "version": 2,
            "name": "test-base",
            "arch": "mistral5",
            "sources": [{"fingerprint_sha256_first_last_64mib_and_size": "abc123"}],
            "gguf_kv": {},
            "tensors": {
                "blk.0.moe_lat_down": {"type": "BF16", "type_id": 30, "shape": [8, 4], "bytes": 64, "offset": 0},
                "blk.0.moe_lat_up": {"type": "BF16", "type_id": 30, "shape": [8, 4], "bytes": 64, "offset": 4096},
                "output": {"type": "BF16", "type_id": 30, "shape": [8, 4], "bytes": 64, "offset": 0}
            }
        });
        let base_meta_bytes = serde_json::to_vec(&base_meta).unwrap();
        let meta_off = BASALT_HEADER_BYTES as u64;
        let gguf_off = meta_off + 4096;
        let base_total = gguf_off + base_gguf.len() as u64;
        let base_buf = build_synthetic_basalt_header_and_sections(
            2,
            0,
            0,
            [0u8; 32],
            &[
                ("meta", meta_off, &base_meta_bytes, 0),
                ("gguf", gguf_off, &base_gguf, 0),
            ],
            &[],
            base_total,
        );
        let base_path = dir.join("base.basalt");
        fs::write(&base_path, &base_buf).unwrap();

        let make_trunk = |file_name: &str, meta_val: Value, payload: &[u8]| -> PathBuf {
            let mbytes = serde_json::to_vec(&meta_val).unwrap();
            let total = gguf_off + payload.len() as u64;
            let mut buf = build_synthetic_basalt_header_and_sections(
                2,
                0,
                0,
                [0u8; 32],
                &[
                    ("meta", meta_off, &mbytes, 0),
                    ("gguf", gguf_off, payload, 0),
                ],
                &[],
                total,
            );
            buf[0..8].copy_from_slice(&XOLOTL_MAGIC);
            let p = dir.join(file_name);
            fs::write(&p, &buf).unwrap();
            p
        };

        let ov1_data = [0xAAu8; 64];
        let ov1_path = make_trunk(
            "ov1.trunk",
            serde_json::json!({
                "format": "xolotl",
                "version": 2,
                "arch": "mistral5-trunk",
                "sources": [{"fingerprint_sha256_first_last_64mib_and_size": "abc123"}],
                "tensors": {
                    "blk.0.moe_lat_down": {"type": "BF16", "type_id": 30, "shape": [8, 4], "bytes": 64, "offset": 0}
                }
            }),
            &ov1_data,
        );

        let ov2_data = [0xBBu8; 64];
        let ov2_path = make_trunk(
            "ov2.trunk",
            serde_json::json!({
                "format": "xolotl",
                "version": 2,
                "arch": "mistral5-trunk",
                "sources": [{"fingerprint_sha256_first_last_64mib_and_size": "abc123"}],
                "tensors": {
                    "blk.0.moe_lat_down": {"type": "BF16", "type_id": 30, "shape": [8, 4], "bytes": 64, "offset": 0}
                }
            }),
            &ov2_data,
        );

        let bad_fp_path = make_trunk(
            "bad_fp.trunk",
            serde_json::json!({
                "format": "xolotl",
                "version": 2,
                "arch": "mistral5-trunk",
                "sources": [{"fingerprint_sha256_first_last_64mib_and_size": "wrong"}],
                "tensors": {
                    "blk.0.moe_lat_down": {"type": "BF16", "type_id": 30, "shape": [8, 4], "bytes": 64, "offset": 0}
                }
            }),
            &ov1_data,
        );

        let bad_name_path = make_trunk(
            "bad_name.trunk",
            serde_json::json!({
                "format": "xolotl",
                "version": 2,
                "arch": "mistral5-trunk",
                "sources": [{"fingerprint_sha256_first_last_64mib_and_size": "abc123"}],
                "tensors": {
                    "output": {"type": "BF16", "type_id": 30, "shape": [8, 4], "bytes": 64, "offset": 0}
                }
            }),
            &ov1_data,
        );

        let bad_shape_path = make_trunk(
            "bad_shape.trunk",
            serde_json::json!({
                "format": "xolotl",
                "version": 2,
                "arch": "mistral5-trunk",
                "sources": [{"fingerprint_sha256_first_last_64mib_and_size": "abc123"}],
                "tensors": {
                    "blk.0.moe_lat_down": {"type": "BF16", "type_id": 30, "shape": [4, 8], "bytes": 64, "offset": 0}
                }
            }),
            &ov1_data,
        );

        let mut bf = BasaltFile::open(&base_path).unwrap();
        assert_eq!(bf.read_tensor_bytes("blk.0.moe_lat_down").unwrap(), base_t0);
        assert_eq!(bf.apply_trunk_overlay(&ov1_path).unwrap(), 1);
        assert_eq!(
            bf.read_tensor_bytes("blk.0.moe_lat_down").unwrap(),
            ov1_data
        );
        assert_eq!(bf.read_tensor_bytes("blk.0.moe_lat_up").unwrap(), base_t1);
        assert_eq!(bf.apply_trunk_overlay(&ov2_path).unwrap(), 1);
        assert_eq!(
            bf.read_tensor_bytes("blk.0.moe_lat_down").unwrap(),
            ov2_data
        );
        assert_ne!(
            BasaltFile::trunk_overlay_header_digest(&ov1_path).unwrap(),
            BasaltFile::trunk_overlay_header_digest(&ov2_path).unwrap()
        );
        assert!(bf.apply_trunk_overlay(&bad_fp_path).is_err());
        assert!(bf.apply_trunk_overlay(&bad_name_path).is_err());
        assert!(bf.apply_trunk_overlay(&bad_shape_path).is_err());
        assert_eq!(
            bf.read_tensor_bytes("blk.0.moe_lat_down").unwrap(),
            ov2_data
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
