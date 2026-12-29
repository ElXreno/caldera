use crate::{
    DSparkGgufMeta, DeepSeek41GgufMeta, DenseLoraFile, DenseLoraTarget, ExpertLayoutTable,
    ExpertSlotSpec, FormatError, GgufFile, RateBucket, WeightFormat, exl3_tile_bytes_k2,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

pub const EXL3_PACK_MAGIC: [u8; 8] = *b"XOL3EXP1";
pub const EXL3_PACK_VERSION: u32 = 1;
pub const EXL3_CODEBOOK_MUL1: u32 = 2;
pub const EXL3_PACK_FLAG_K2: u8 = 1;
pub const EXL3_PACK_HEADER_BYTES: usize = 80;
pub const EXL3_PACK_ENTRY_BYTES: usize = 16;
pub const EXL3_BLOB_ALIGN_BYTES: u64 = 4096;

pub const EXL3_MIRROR_MAGIC: [u8; 8] = *b"S41MIRR1";
pub const EXL3_MIRROR_HEADER_BYTES: usize = 32;
pub const EXL3_MIRROR_ENTRY_BYTES: usize = 16;

pub const DSPARK_EXL3_MAGIC: [u8; 8] = *b"XOL3DSP1";
pub const DSPARK_EXL3_VERSION: u32 = 1;
pub const DSPARK_EXL3_HEADER_BYTES: usize = 72;
pub const DSPARK_EXL3_ENTRY_BYTES: usize = 24;
pub const EXL3_RECORD_MAGIC: [u8; 4] = *b"EXL3";
pub const EXL3_RECORD_HEADER_BYTES: usize = 16;

pub const EXL3_TYPE_BASE: u32 = 200;
pub const EXL3_HALF_BASE: u32 = 208;
pub const EXL3_TYPE_MIN: u32 = 201;
pub const EXL3_TYPE_MAX: u32 = 215;
pub const DS41_EXL3_SIDECAR_TYPE_ID: i32 = 254;

const MAX_EXL3_LAYERS: usize = 4096;
const MAX_EXL3_EXPERTS_PER_LAYER: usize = 16384;
const MAX_EXL3_DIM: usize = 1 << 20;
const MAX_DSPARK_BLOCKS: usize = 64;
const MAX_DSPARK_EXPERTS: usize = 4096;
const MAX_RANK_FILE_BYTES: u64 = 256 << 20;

pub const fn is_valid_exl3_mul1_k2(k2: u16) -> bool {
    matches!(k2, 2 | 4 | 5 | 6 | 8 | 10 | 12 | 14 | 16)
}

pub const fn exl3_type_for_k2(k2: u16) -> Option<u32> {
    if !is_valid_exl3_mul1_k2(k2) {
        return None;
    }
    if (k2 & 1) != 0 {
        Some(EXL3_HALF_BASE + ((k2 - 1) / 2) as u32)
    } else {
        Some(EXL3_TYPE_BASE + (k2 / 2) as u32)
    }
}

pub const fn exl3_k2_from_type(t: u32) -> Option<u16> {
    if t >= 201 && t <= 208 {
        Some(((t - EXL3_TYPE_BASE) * 2) as u16)
    } else if t >= 209 && t <= 215 {
        let k2 = ((t - EXL3_HALF_BASE) * 2 + 1) as u16;
        if is_valid_exl3_mul1_k2(k2) {
            Some(k2)
        } else {
            None
        }
    } else {
        None
    }
}

pub const fn exl3_align256(n: usize) -> Option<usize> {
    match n.checked_add(255) {
        Some(v) => Some(v & !255usize),
        None => None,
    }
}

pub fn exl3_trellis_bytes_k2(k: usize, n: usize, k2: u16) -> Result<usize, FormatError> {
    if k == 0 || n == 0 || !k.is_multiple_of(16) || !n.is_multiple_of(16) {
        return Err(FormatError::Invalid(format!(
            "EXL3 matrix dims ({k}, {n}) must be non-zero multiples of 16"
        )));
    }
    if !is_valid_exl3_mul1_k2(k2) {
        return Err(FormatError::Invalid(format!(
            "unsupported EXL3 mul1 half-bit rate k2={k2}"
        )));
    }
    let tile_bytes = exl3_tile_bytes_k2(k2 as usize).ok_or_else(|| {
        FormatError::Invalid(format!("invalid EXL3 tile byte calculation for k2={k2}"))
    })?;
    (k / 16)
        .checked_mul(n / 16)
        .and_then(|tiles| tiles.checked_mul(tile_bytes))
        .ok_or_else(|| FormatError::Invalid("EXL3 trellis byte size overflow".into()))
}

pub fn exl3_record_bytes(k: usize, n: usize, k2: u16) -> Result<usize, FormatError> {
    let tr_bytes = exl3_trellis_bytes_k2(k, n, k2)?;
    let suh_bytes = k
        .checked_mul(2)
        .ok_or_else(|| FormatError::Invalid("EXL3 record suh byte overflow".into()))?;
    let svh_bytes = n
        .checked_mul(2)
        .ok_or_else(|| FormatError::Invalid("EXL3 record svh byte overflow".into()))?;
    let raw = EXL3_RECORD_HEADER_BYTES
        .checked_add(suh_bytes)
        .and_then(|v| v.checked_add(svh_bytes))
        .and_then(|v| v.checked_add(tr_bytes))
        .ok_or_else(|| FormatError::Invalid("EXL3 record byte overflow".into()))?;
    exl3_align256(raw)
        .ok_or_else(|| FormatError::Invalid("EXL3 record 256B alignment overflow".into()))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Exl3MatLayout {
    pub trellis: usize,
    pub suh: usize,
    pub svh: usize,
    pub trellis_bytes: usize,
    pub suh_bytes: usize,
    pub svh_bytes: usize,
    pub bytes: usize,
}

pub fn exl3_mat_layout_k2(
    k: usize,
    n: usize,
    k2: u16,
    base: usize,
) -> Result<Exl3MatLayout, FormatError> {
    let trellis_bytes = exl3_trellis_bytes_k2(k, n, k2)?;
    let suh_bytes = k
        .checked_mul(2)
        .ok_or_else(|| FormatError::Invalid("EXL3 suh byte overflow".into()))?;
    let svh_bytes = n
        .checked_mul(2)
        .ok_or_else(|| FormatError::Invalid("EXL3 svh byte overflow".into()))?;
    let tr_aligned = exl3_align256(trellis_bytes)
        .ok_or_else(|| FormatError::Invalid("EXL3 trellis align256 overflow".into()))?;
    let suh_aligned = exl3_align256(suh_bytes)
        .ok_or_else(|| FormatError::Invalid("EXL3 suh align256 overflow".into()))?;
    let svh_aligned = exl3_align256(svh_bytes)
        .ok_or_else(|| FormatError::Invalid("EXL3 svh align256 overflow".into()))?;
    let trellis = base;
    let suh = trellis
        .checked_add(tr_aligned)
        .ok_or_else(|| FormatError::Invalid("EXL3 suh offset overflow".into()))?;
    let svh = suh
        .checked_add(suh_aligned)
        .ok_or_else(|| FormatError::Invalid("EXL3 svh offset overflow".into()))?;
    let end = svh
        .checked_add(svh_aligned)
        .ok_or_else(|| FormatError::Invalid("EXL3 mat end offset overflow".into()))?;
    let bytes = end
        .checked_sub(base)
        .ok_or_else(|| FormatError::Invalid("EXL3 mat byte span underflow".into()))?;
    Ok(Exl3MatLayout {
        trellis,
        suh,
        svh,
        trellis_bytes,
        suh_bytes,
        svh_bytes,
        bytes,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Exl3ExpertLayout {
    pub k_bits: [u8; 3],
    pub k2: [u16; 3],
    pub trellis: [usize; 3],
    pub suh: [usize; 3],
    pub svh: [usize; 3],
    pub up_off: usize,
    pub down_off: usize,
    pub bytes: usize,
}

pub fn exl3_expert_layout(
    k2_gate: u16,
    k2_up: u16,
    k2_down: u16,
    n_embd: usize,
    n_ff: usize,
) -> Result<Exl3ExpertLayout, FormatError> {
    if n_embd == 0
        || n_ff == 0
        || n_embd > MAX_EXL3_DIM
        || n_ff > MAX_EXL3_DIM
        || !n_embd.is_multiple_of(128)
        || !n_ff.is_multiple_of(128)
    {
        return Err(FormatError::Invalid(format!(
            "EXL3 expert dims ({n_embd}, {n_ff}) must be non-zero multiples of 128 within limit"
        )));
    }
    let mg = exl3_mat_layout_k2(n_embd, n_ff, k2_gate, 0)?;
    let up_off = mg.bytes;
    let mu = exl3_mat_layout_k2(n_embd, n_ff, k2_up, up_off)?;
    let down_off = up_off
        .checked_add(mu.bytes)
        .ok_or_else(|| FormatError::Invalid("EXL3 expert down_off overflow".into()))?;
    let md = exl3_mat_layout_k2(n_ff, n_embd, k2_down, down_off)?;
    let bytes = down_off
        .checked_add(md.bytes)
        .ok_or_else(|| FormatError::Invalid("EXL3 expert total bytes overflow".into()))?;
    let bits_of = |k2: u16| -> u8 { if (k2 & 1) != 0 { 0 } else { (k2 / 2) as u8 } };
    Ok(Exl3ExpertLayout {
        k_bits: [bits_of(k2_gate), bits_of(k2_up), bits_of(k2_down)],
        k2: [k2_gate, k2_up, k2_down],
        trellis: [mg.trellis, mu.trellis, md.trellis],
        suh: [mg.suh, mu.suh, md.suh],
        svh: [mg.svh, mu.svh, md.svh],
        up_off,
        down_off,
        bytes,
    })
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Exl3PackHeader {
    pub version: u32,
    pub codebook: u32,
    pub n_layers: usize,
    pub n_experts: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub top_k: usize,
    pub swiglu_limit: f32,
    pub reserved: u32,
    pub table_off: u64,
    pub data_off: u64,
}

impl Exl3PackHeader {
    pub fn parse_bytes(raw: &[u8; EXL3_PACK_HEADER_BYTES]) -> Result<Self, FormatError> {
        if raw[..8] != EXL3_PACK_MAGIC {
            return Err(FormatError::Invalid("bad XOL3EXP1 magic".into()));
        }
        let version = u32::from_le_bytes(raw[8..12].try_into().unwrap());
        if version != EXL3_PACK_VERSION {
            return Err(FormatError::Invalid(format!(
                "unsupported XOL3EXP1 version {version}"
            )));
        }
        let codebook = u32::from_le_bytes(raw[12..16].try_into().unwrap());
        if codebook != EXL3_CODEBOOK_MUL1 {
            return Err(FormatError::Invalid(format!(
                "unsupported XOL3EXP1 codebook {codebook} (expected {EXL3_CODEBOOK_MUL1})"
            )));
        }
        let parse_pos_dim =
            |slice: &[u8], label: &str, max_v: usize| -> Result<usize, FormatError> {
                let v = i64::from_le_bytes(slice.try_into().unwrap());
                if v <= 0 {
                    return Err(FormatError::Invalid(format!(
                        "XOL3EXP1 {label} must be > 0, got {v}"
                    )));
                }
                let u = usize::try_from(v).map_err(|_| {
                    FormatError::Invalid(format!("XOL3EXP1 {label} overflows usize"))
                })?;
                if u > max_v {
                    return Err(FormatError::Invalid(format!(
                        "XOL3EXP1 {label} {u} exceeds limit {max_v}"
                    )));
                }
                Ok(u)
            };
        let n_layers = parse_pos_dim(&raw[16..24], "n_layers", MAX_EXL3_LAYERS)?;
        let n_experts = parse_pos_dim(&raw[24..32], "n_experts", MAX_EXL3_EXPERTS_PER_LAYER)?;
        let n_embd = parse_pos_dim(&raw[32..40], "n_embd", MAX_EXL3_DIM)?;
        let n_ff = parse_pos_dim(&raw[40..48], "n_ff", MAX_EXL3_DIM)?;
        let top_k = parse_pos_dim(&raw[48..56], "top_k", n_experts)?;
        if !n_embd.is_multiple_of(128) || !n_ff.is_multiple_of(128) {
            return Err(FormatError::Invalid(format!(
                "XOL3EXP1 dims ({n_embd}, {n_ff}) must be multiples of 128"
            )));
        }
        let raw_lim = f32::from_le_bytes(raw[56..60].try_into().unwrap());
        if raw_lim.is_nan() || raw_lim < 0.0 {
            return Err(FormatError::Invalid(format!(
                "XOL3EXP1 swiglu_limit invalid: {raw_lim}"
            )));
        }
        let swiglu_limit = if raw_lim > 0.0 && raw_lim.is_finite() {
            raw_lim
        } else {
            f32::INFINITY
        };
        let reserved = u32::from_le_bytes(raw[60..64].try_into().unwrap());
        let table_off = u64::from_le_bytes(raw[64..72].try_into().unwrap());
        let data_off = u64::from_le_bytes(raw[72..80].try_into().unwrap());
        if table_off < EXL3_PACK_HEADER_BYTES as u64 {
            return Err(FormatError::Invalid(format!(
                "XOL3EXP1 table_off {table_off} overlaps 80B header"
            )));
        }
        Ok(Self {
            version,
            codebook,
            n_layers,
            n_experts,
            n_embd,
            n_ff,
            top_k,
            swiglu_limit,
            reserved,
            table_off,
            data_off,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Exl3PackEntry {
    pub off: u64,
    pub bytes: u32,
    pub k_gate: u8,
    pub k_up: u8,
    pub k_down: u8,
    pub flags: u8,
}

impl Exl3PackEntry {
    pub fn parse_bytes(raw: &[u8; EXL3_PACK_ENTRY_BYTES]) -> Self {
        Self {
            off: u64::from_le_bytes(raw[0..8].try_into().unwrap()),
            bytes: u32::from_le_bytes(raw[8..12].try_into().unwrap()),
            k_gate: raw[12],
            k_up: raw[13],
            k_down: raw[14],
            flags: raw[15],
        }
    }

    pub const fn is_half_bit_k2(&self) -> bool {
        (self.flags & EXL3_PACK_FLAG_K2) != 0
    }

    pub fn resolved_k2(&self) -> Result<[u16; 3], FormatError> {
        if (self.flags & !EXL3_PACK_FLAG_K2) != 0 {
            return Err(FormatError::Invalid(format!(
                "unsupported XOL3EXP1 entry flags 0x{:02x}",
                self.flags
            )));
        }
        let scale: u16 = if self.is_half_bit_k2() { 1 } else { 2 };
        let k2_g = (self.k_gate as u16)
            .checked_mul(scale)
            .ok_or_else(|| FormatError::Invalid("XOL3EXP1 k_gate overflow".into()))?;
        let k2_u = (self.k_up as u16)
            .checked_mul(scale)
            .ok_or_else(|| FormatError::Invalid("XOL3EXP1 k_up overflow".into()))?;
        let k2_d = (self.k_down as u16)
            .checked_mul(scale)
            .ok_or_else(|| FormatError::Invalid("XOL3EXP1 k_down overflow".into()))?;
        if k2_g != k2_u {
            return Err(FormatError::Invalid(format!(
                "XOL3EXP1 entry gate/up rate mismatch: k2_gate={k2_g}, k2_up={k2_u}"
            )));
        }
        if !is_valid_exl3_mul1_k2(k2_g) || !is_valid_exl3_mul1_k2(k2_d) {
            return Err(FormatError::Invalid(format!(
                "unsupported XOL3EXP1 entry half-bit rates ({k2_g}, {k2_u}, {k2_d})"
            )));
        }
        Ok([k2_g, k2_u, k2_d])
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Exl3RateClass {
    pub rate_bucket: u32,
    pub k2: [u16; 3],
    pub layout: Exl3ExpertLayout,
}

#[derive(Debug, Clone)]
pub struct Exl3PackFile {
    pub path: Option<PathBuf>,
    pub file_len: u64,
    pub header: Exl3PackHeader,
    pub entries: Vec<Exl3PackEntry>,
    pub rate_classes: Vec<Exl3RateClass>,
    pub layout_table: ExpertLayoutTable,
}

impl Exl3PackFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, FormatError> {
        let p = path.as_ref().to_path_buf();
        let mut f = File::open(&p)?;
        let file_len = f.metadata()?.len();
        Self::read_from(&mut f, file_len, Some(p))
    }

    pub fn read_from<R: Read + Seek>(
        r: &mut R,
        file_len: u64,
        path: Option<PathBuf>,
    ) -> Result<Self, FormatError> {
        if file_len < EXL3_PACK_HEADER_BYTES as u64 {
            return Err(FormatError::Invalid(format!(
                "XOL3EXP1 file length {file_len} shorter than 80B header"
            )));
        }
        r.seek(SeekFrom::Start(0))?;
        let mut hdr_bytes = [0u8; EXL3_PACK_HEADER_BYTES];
        r.read_exact(&mut hdr_bytes)?;
        let header = Exl3PackHeader::parse_bytes(&hdr_bytes)?;

        let total_experts = header
            .n_layers
            .checked_mul(header.n_experts)
            .ok_or_else(|| FormatError::Invalid("XOL3EXP1 total expert count overflow".into()))?;
        let table_bytes = total_experts
            .checked_mul(EXL3_PACK_ENTRY_BYTES)
            .ok_or_else(|| FormatError::Invalid("XOL3EXP1 entry table byte overflow".into()))?;
        let table_end = header
            .table_off
            .checked_add(table_bytes as u64)
            .ok_or_else(|| FormatError::Invalid("XOL3EXP1 table end offset overflow".into()))?;
        if table_end > file_len {
            return Err(FormatError::Invalid(format!(
                "XOL3EXP1 entry table [{}, {table_end}) exceeds file size {file_len}",
                header.table_off
            )));
        }
        if header.data_off < table_end || header.data_off > file_len {
            return Err(FormatError::Invalid(format!(
                "XOL3EXP1 data_off {} invalid for table_end={table_end}, file_len={file_len}",
                header.data_off
            )));
        }

        r.seek(SeekFrom::Start(header.table_off))?;
        let mut raw_table = vec![0u8; table_bytes];
        r.read_exact(&mut raw_table)?;

        let mut entries = Vec::with_capacity(total_experts);
        let mut bucket_map: BTreeMap<[u16; 3], u32> = BTreeMap::new();
        let mut rate_classes: Vec<Exl3RateClass> = Vec::new();
        let mut layers = Vec::with_capacity(header.n_layers);

        for layer in 0..header.n_layers {
            let mut layer_specs = Vec::with_capacity(header.n_experts);
            for expert_id in 0..header.n_experts {
                let idx = layer * header.n_experts + expert_id;
                let chunk: &[u8; EXL3_PACK_ENTRY_BYTES] = raw_table
                    [idx * EXL3_PACK_ENTRY_BYTES..(idx + 1) * EXL3_PACK_ENTRY_BYTES]
                    .try_into()
                    .unwrap();
                let entry = Exl3PackEntry::parse_bytes(chunk);
                let k2 = entry.resolved_k2()?;
                let rate_bucket = if let Some(&existing) = bucket_map.get(&k2) {
                    existing
                } else {
                    let layout =
                        exl3_expert_layout(k2[0], k2[1], k2[2], header.n_embd, header.n_ff)?;
                    let id = u32::try_from(rate_classes.len()).map_err(|_| {
                        FormatError::Invalid("XOL3EXP1 rate class count overflow".into())
                    })?;
                    bucket_map.insert(k2, id);
                    rate_classes.push(Exl3RateClass {
                        rate_bucket: id,
                        k2,
                        layout,
                    });
                    id
                };
                let expected_bytes = rate_classes[rate_bucket as usize].layout.bytes;
                if entry.bytes as usize != expected_bytes {
                    return Err(FormatError::Invalid(format!(
                        "XOL3EXP1 expert ({layer}, {expert_id}) bytes={} != layout expectation {expected_bytes}",
                        entry.bytes
                    )));
                }
                if entry.off < header.data_off || (entry.off & (EXL3_BLOB_ALIGN_BYTES - 1)) != 0 {
                    return Err(FormatError::Invalid(format!(
                        "XOL3EXP1 expert ({layer}, {expert_id}) offset {} misaligned or before data_off {}",
                        entry.off, header.data_off
                    )));
                }
                let aligned_span = (entry.bytes as u64)
                    .checked_add(EXL3_BLOB_ALIGN_BYTES - 1)
                    .map(|v| v & !(EXL3_BLOB_ALIGN_BYTES - 1))
                    .ok_or_else(|| FormatError::Invalid("XOL3EXP1 aligned span overflow".into()))?;
                let end_off = entry.off.checked_add(aligned_span).ok_or_else(|| {
                    FormatError::Invalid("XOL3EXP1 expert end offset overflow".into())
                })?;
                if end_off > file_len {
                    return Err(FormatError::Invalid(format!(
                        "XOL3EXP1 expert ({layer}, {expert_id}) span [{}, {end_off}) exceeds file size {file_len}",
                        entry.off
                    )));
                }
                entries.push(entry);
                layer_specs.push(ExpertSlotSpec {
                    layer,
                    expert_id,
                    format: WeightFormat::Exl3,
                    up_format: WeightFormat::Exl3,
                    down_format: WeightFormat::Exl3,
                    expert_bytes: expected_bytes,
                    offset: entry.off,
                    rate_bucket,
                });
            }
            layers.push(layer_specs);
        }

        Ok(Self {
            path,
            file_len,
            header,
            entries,
            rate_classes,
            layout_table: ExpertLayoutTable::PerExpert { layers },
        })
    }

    pub fn expert_entry(&self, layer: usize, expert: usize) -> Option<&Exl3PackEntry> {
        if layer >= self.header.n_layers || expert >= self.header.n_experts {
            return None;
        }
        let idx = layer
            .checked_mul(self.header.n_experts)?
            .checked_add(expert)?;
        self.entries.get(idx)
    }

    pub fn expert_layout(&self, layer: usize, expert: usize) -> Option<Exl3ExpertLayout> {
        let spec = self.layout_table.expert_spec(layer, expert)?;
        self.rate_classes
            .get(spec.rate_bucket as usize)
            .map(|c| c.layout)
    }

    pub fn rate_buckets(&self, layer: usize) -> Vec<RateBucket> {
        self.layout_table.rate_buckets(layer)
    }

    pub fn read_expert_blob(&self, layer: usize, expert: usize) -> Result<Vec<u8>, FormatError> {
        let path = self.path.as_deref().ok_or_else(|| {
            FormatError::Invalid("Exl3PackFile has no backing path for blob read".into())
        })?;
        let entry = self.expert_entry(layer, expert).ok_or_else(|| {
            FormatError::Invalid(format!("XOL3EXP1 expert ({layer}, {expert}) out of bounds"))
        })?;
        let mut f = File::open(path)?;
        f.seek(SeekFrom::Start(entry.off))?;
        let mut out = vec![0u8; entry.bytes as usize];
        f.read_exact(&mut out)?;
        Ok(out)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Exl3RecordHeader {
    pub k2: u16,
    pub codebook: u16,
    pub k: usize,
    pub n: usize,
}

impl Exl3RecordHeader {
    pub fn parse_bytes(raw: &[u8; EXL3_RECORD_HEADER_BYTES]) -> Result<Self, FormatError> {
        if raw[..4] != EXL3_RECORD_MAGIC {
            return Err(FormatError::Invalid("missing EXL3 record magic".into()));
        }
        let k2 = u16::from_le_bytes(raw[4..6].try_into().unwrap());
        let codebook = u16::from_le_bytes(raw[6..8].try_into().unwrap());
        if codebook as u32 != EXL3_CODEBOOK_MUL1 {
            return Err(FormatError::Invalid(format!(
                "unsupported EXL3 record codebook {codebook}"
            )));
        }
        if !is_valid_exl3_mul1_k2(k2) {
            return Err(FormatError::Invalid(format!(
                "unsupported EXL3 record half-bit rate k2={k2}"
            )));
        }
        let k = u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
        let n = u32::from_le_bytes(raw[12..16].try_into().unwrap()) as usize;
        if k == 0 || n == 0 || !k.is_multiple_of(128) || !n.is_multiple_of(128) {
            return Err(FormatError::Invalid(format!(
                "invalid EXL3 record dims ({k}, {n})"
            )));
        }
        Ok(Self { k2, codebook, k, n })
    }

    pub fn record_bytes(&self) -> Result<usize, FormatError> {
        exl3_record_bytes(self.k, self.n, self.k2)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DSparkExl3Header {
    pub version: u32,
    pub n_blocks: usize,
    pub n_experts: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub swiglu_limit: f32,
    pub gate_w_off: u64,
    pub gate_b_off: u64,
    pub table_off: u64,
    pub data_off: u64,
    pub data_bytes: u64,
}

impl DSparkExl3Header {
    pub fn parse_bytes(raw: &[u8; DSPARK_EXL3_HEADER_BYTES]) -> Result<Self, FormatError> {
        if raw[..8] != DSPARK_EXL3_MAGIC {
            return Err(FormatError::Invalid("bad XOL3DSP1 magic".into()));
        }
        let version = u32::from_le_bytes(raw[8..12].try_into().unwrap());
        if version != DSPARK_EXL3_VERSION {
            return Err(FormatError::Invalid(format!(
                "unsupported XOL3DSP1 version {version}"
            )));
        }
        let n_blocks = u32::from_le_bytes(raw[12..16].try_into().unwrap()) as usize;
        let n_experts = u32::from_le_bytes(raw[16..20].try_into().unwrap()) as usize;
        let n_embd = u32::from_le_bytes(raw[20..24].try_into().unwrap()) as usize;
        let n_ff = u32::from_le_bytes(raw[24..28].try_into().unwrap()) as usize;
        if n_blocks == 0
            || n_blocks > MAX_DSPARK_BLOCKS
            || n_experts == 0
            || n_experts > MAX_DSPARK_EXPERTS
            || n_embd == 0
            || n_ff == 0
            || n_embd > MAX_EXL3_DIM
            || n_ff > MAX_EXL3_DIM
            || !n_embd.is_multiple_of(128)
            || !n_ff.is_multiple_of(128)
        {
            return Err(FormatError::Invalid(format!(
                "invalid XOL3DSP1 geometry blocks={n_blocks}, experts={n_experts}, dims=({n_embd}, {n_ff})"
            )));
        }
        let raw_lim = f32::from_le_bytes(raw[28..32].try_into().unwrap());
        if raw_lim.is_nan() || raw_lim < 0.0 {
            return Err(FormatError::Invalid(format!(
                "XOL3DSP1 swiglu_limit invalid: {raw_lim}"
            )));
        }
        let swiglu_limit = if raw_lim > 0.0 && raw_lim.is_finite() {
            raw_lim
        } else {
            f32::INFINITY
        };
        let gate_w_off = u64::from_le_bytes(raw[32..40].try_into().unwrap());
        let gate_b_off = u64::from_le_bytes(raw[40..48].try_into().unwrap());
        let table_off = u64::from_le_bytes(raw[48..56].try_into().unwrap());
        let data_off = u64::from_le_bytes(raw[56..64].try_into().unwrap());
        let data_bytes = u64::from_le_bytes(raw[64..72].try_into().unwrap());
        let min_off = DSPARK_EXL3_HEADER_BYTES as u64;
        if gate_w_off < min_off || gate_b_off < min_off || table_off < min_off || data_off < min_off
        {
            return Err(FormatError::Invalid(
                "XOL3DSP1 section offset overlaps 72B header".into(),
            ));
        }
        Ok(Self {
            version,
            n_blocks,
            n_experts,
            n_embd,
            n_ff,
            swiglu_limit,
            gate_w_off,
            gate_b_off,
            table_off,
            data_off,
            data_bytes,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DSparkExl3Entry {
    pub rel_off: u64,
    pub bytes: u32,
    pub k2_gate: u16,
    pub k2_up: u16,
    pub k2_down: u16,
    pub flags: u16,
    pub reserved: u32,
}

impl DSparkExl3Entry {
    pub fn parse_bytes(raw: &[u8; DSPARK_EXL3_ENTRY_BYTES]) -> Self {
        Self {
            rel_off: u64::from_le_bytes(raw[0..8].try_into().unwrap()),
            bytes: u32::from_le_bytes(raw[8..12].try_into().unwrap()),
            k2_gate: u16::from_le_bytes(raw[12..14].try_into().unwrap()),
            k2_up: u16::from_le_bytes(raw[14..16].try_into().unwrap()),
            k2_down: u16::from_le_bytes(raw[16..18].try_into().unwrap()),
            flags: u16::from_le_bytes(raw[18..20].try_into().unwrap()),
            reserved: u32::from_le_bytes(raw[20..24].try_into().unwrap()),
        }
    }
}

#[derive(Debug, Clone)]
pub struct DSparkExl3File {
    pub path: Option<PathBuf>,
    pub file_len: u64,
    pub header: DSparkExl3Header,
    pub gate_w: Vec<u16>,
    pub gate_b: Vec<f32>,
    pub entries: Vec<DSparkExl3Entry>,
    pub record_headers: Vec<[Exl3RecordHeader; 3]>,
}

impl DSparkExl3File {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, FormatError> {
        let p = path.as_ref().to_path_buf();
        let mut f = File::open(&p)?;
        let file_len = f.metadata()?.len();
        Self::read_from(&mut f, file_len, Some(p))
    }

    pub fn read_from<R: Read + Seek>(
        r: &mut R,
        file_len: u64,
        path: Option<PathBuf>,
    ) -> Result<Self, FormatError> {
        if file_len < DSPARK_EXL3_HEADER_BYTES as u64 {
            return Err(FormatError::Invalid(format!(
                "XOL3DSP1 file length {file_len} shorter than 72B header"
            )));
        }
        r.seek(SeekFrom::Start(0))?;
        let mut hdr_bytes = [0u8; DSPARK_EXL3_HEADER_BYTES];
        r.read_exact(&mut hdr_bytes)?;
        let header = DSparkExl3Header::parse_bytes(&hdr_bytes)?;

        let total_entries = header
            .n_blocks
            .checked_mul(header.n_experts)
            .ok_or_else(|| FormatError::Invalid("XOL3DSP1 entry count overflow".into()))?;
        let gate_w_elems = total_entries
            .checked_mul(header.n_embd)
            .ok_or_else(|| FormatError::Invalid("XOL3DSP1 gate_w element overflow".into()))?;
        let gate_w_bytes = gate_w_elems
            .checked_mul(2)
            .ok_or_else(|| FormatError::Invalid("XOL3DSP1 gate_w byte overflow".into()))?;
        let gate_b_bytes = total_entries
            .checked_mul(4)
            .ok_or_else(|| FormatError::Invalid("XOL3DSP1 gate_b byte overflow".into()))?;
        let table_bytes = total_entries
            .checked_mul(DSPARK_EXL3_ENTRY_BYTES)
            .ok_or_else(|| FormatError::Invalid("XOL3DSP1 table byte overflow".into()))?;

        let check_span = |off: u64, len: u64, label: &str| -> Result<u64, FormatError> {
            let end = off
                .checked_add(len)
                .ok_or_else(|| FormatError::Invalid(format!("XOL3DSP1 {label} offset overflow")))?;
            if end > file_len {
                return Err(FormatError::Invalid(format!(
                    "XOL3DSP1 {label} [{off}, {end}) exceeds file size {file_len}"
                )));
            }
            Ok(end)
        };
        let gw_end = check_span(header.gate_w_off, gate_w_bytes as u64, "gate_w")?;
        let gb_end = check_span(header.gate_b_off, gate_b_bytes as u64, "gate_b")?;
        let tab_end = check_span(header.table_off, table_bytes as u64, "table")?;
        let _data_end = check_span(header.data_off, header.data_bytes, "data")?;

        let sections = [
            (header.gate_w_off, gw_end, "gate_w"),
            (header.gate_b_off, gb_end, "gate_b"),
            (header.table_off, tab_end, "table"),
            (header.data_off, header.data_off + header.data_bytes, "data"),
        ];
        for i in 0..sections.len() {
            for j in (i + 1)..sections.len() {
                let (a0, a1, la) = sections[i];
                let (b0, b1, lb) = sections[j];
                if a0 < b1 && b0 < a1 {
                    return Err(FormatError::Invalid(format!(
                        "XOL3DSP1 sections {la} and {lb} overlap"
                    )));
                }
            }
        }

        r.seek(SeekFrom::Start(header.gate_w_off))?;
        let mut raw_gw = vec![0u8; gate_w_bytes];
        r.read_exact(&mut raw_gw)?;
        let gate_w: Vec<u16> = raw_gw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| u16::from_le_bytes(c))
            .collect();

        r.seek(SeekFrom::Start(header.gate_b_off))?;
        let mut raw_gb = vec![0u8; gate_b_bytes];
        r.read_exact(&mut raw_gb)?;
        let gate_b: Vec<f32> = raw_gb
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        if gate_b.iter().any(|v| !v.is_finite()) {
            return Err(FormatError::Invalid(
                "XOL3DSP1 gate_b contains non-finite float".into(),
            ));
        }

        r.seek(SeekFrom::Start(header.table_off))?;
        let mut raw_tab = vec![0u8; table_bytes];
        r.read_exact(&mut raw_tab)?;

        let mut entries = Vec::with_capacity(total_entries);
        let mut record_headers = Vec::with_capacity(total_entries);
        let expected_dims = [
            (header.n_embd, header.n_ff),
            (header.n_embd, header.n_ff),
            (header.n_ff, header.n_embd),
        ];

        for idx in 0..total_entries {
            let chunk: &[u8; DSPARK_EXL3_ENTRY_BYTES] = raw_tab
                [idx * DSPARK_EXL3_ENTRY_BYTES..(idx + 1) * DSPARK_EXL3_ENTRY_BYTES]
                .try_into()
                .unwrap();
            let entry = DSparkExl3Entry::parse_bytes(chunk);
            if entry.flags != 0 {
                return Err(FormatError::Invalid(format!(
                    "unsupported XOL3DSP1 entry flags 0x{:04x} at {idx}",
                    entry.flags
                )));
            }
            let entry_k2s = [entry.k2_gate, entry.k2_up, entry.k2_down];
            let mut expected_entry_bytes = 0usize;
            for (role, &k2) in entry_k2s.iter().enumerate() {
                if !is_valid_exl3_mul1_k2(k2) {
                    return Err(FormatError::Invalid(format!(
                        "unsupported XOL3DSP1 k2={k2} at entry {idx} role {role}"
                    )));
                }
                let (ek, en) = expected_dims[role];
                let rb = exl3_record_bytes(ek, en, k2)?;
                expected_entry_bytes = expected_entry_bytes.checked_add(rb).ok_or_else(|| {
                    FormatError::Invalid("XOL3DSP1 entry record byte sum overflow".into())
                })?;
            }
            if entry.bytes as usize != expected_entry_bytes {
                return Err(FormatError::Invalid(format!(
                    "XOL3DSP1 entry {idx} bytes={} != expected {expected_entry_bytes}",
                    entry.bytes
                )));
            }
            let rel_end = entry
                .rel_off
                .checked_add(entry.bytes as u64)
                .ok_or_else(|| FormatError::Invalid("XOL3DSP1 entry rel_end overflow".into()))?;
            if rel_end > header.data_bytes {
                return Err(FormatError::Invalid(format!(
                    "XOL3DSP1 entry {idx} span [{}, {rel_end}) exceeds data_bytes {}",
                    entry.rel_off, header.data_bytes
                )));
            }

            let abs_base = header
                .data_off
                .checked_add(entry.rel_off)
                .ok_or_else(|| FormatError::Invalid("XOL3DSP1 entry abs offset overflow".into()))?;
            let mut rec_hdrs = [Exl3RecordHeader {
                k2: 2,
                codebook: 2,
                k: 128,
                n: 128,
            }; 3];
            let mut cur_rel = 0u64;
            for role in 0..3 {
                let rec_off = abs_base.checked_add(cur_rel).ok_or_else(|| {
                    FormatError::Invalid("XOL3DSP1 record offset overflow".into())
                })?;
                r.seek(SeekFrom::Start(rec_off))?;
                let mut rh_raw = [0u8; EXL3_RECORD_HEADER_BYTES];
                r.read_exact(&mut rh_raw)?;
                let rh = Exl3RecordHeader::parse_bytes(&rh_raw)?;
                let (ek, en) = expected_dims[role];
                if rh.k2 != entry_k2s[role] || rh.k != ek || rh.n != en {
                    return Err(FormatError::Invalid(format!(
                        "XOL3DSP1 entry {idx} role {role} record header ({}, {}, k2={}) mismatches table ({ek}, {en}, k2={})",
                        rh.k, rh.n, rh.k2, entry_k2s[role]
                    )));
                }
                rec_hdrs[role] = rh;
                cur_rel = cur_rel
                    .checked_add(rh.record_bytes()? as u64)
                    .ok_or_else(|| {
                        FormatError::Invalid("XOL3DSP1 record advance overflow".into())
                    })?;
            }
            entries.push(entry);
            record_headers.push(rec_hdrs);
        }

        Ok(Self {
            path,
            file_len,
            header,
            gate_w,
            gate_b,
            entries,
            record_headers,
        })
    }

    pub fn gate_weight_f16(&self, block: usize) -> Option<&[u16]> {
        if block >= self.header.n_blocks {
            return None;
        }
        let stride = self.header.n_experts.checked_mul(self.header.n_embd)?;
        let start = block.checked_mul(stride)?;
        let end = start.checked_add(stride)?;
        self.gate_w.get(start..end)
    }

    pub fn gate_bias_f32(&self, block: usize) -> Option<&[f32]> {
        if block >= self.header.n_blocks {
            return None;
        }
        let start = block.checked_mul(self.header.n_experts)?;
        let end = start.checked_add(self.header.n_experts)?;
        self.gate_b.get(start..end)
    }

    pub fn entry(&self, block: usize, expert: usize) -> Option<&DSparkExl3Entry> {
        if block >= self.header.n_blocks || expert >= self.header.n_experts {
            return None;
        }
        let idx = block
            .checked_mul(self.header.n_experts)?
            .checked_add(expert)?;
        self.entries.get(idx)
    }

    pub fn entry_record_headers(
        &self,
        block: usize,
        expert: usize,
    ) -> Option<&[Exl3RecordHeader; 3]> {
        if block >= self.header.n_blocks || expert >= self.header.n_experts {
            return None;
        }
        let idx = block
            .checked_mul(self.header.n_experts)?
            .checked_add(expert)?;
        self.record_headers.get(idx)
    }

    pub fn read_entry_raw(&self, block: usize, expert: usize) -> Result<Vec<u8>, FormatError> {
        let path = self.path.as_deref().ok_or_else(|| {
            FormatError::Invalid("DSparkExl3File has no backing path for blob read".into())
        })?;
        let entry = self.entry(block, expert).ok_or_else(|| {
            FormatError::Invalid(format!("XOL3DSP1 entry ({block}, {expert}) out of bounds"))
        })?;
        let abs_off = self
            .header
            .data_off
            .checked_add(entry.rel_off)
            .ok_or_else(|| FormatError::Invalid("XOL3DSP1 entry offset overflow".into()))?;
        let mut f = File::open(path)?;
        f.seek(SeekFrom::Start(abs_off))?;
        let mut out = vec![0u8; entry.bytes as usize];
        f.read_exact(&mut out)?;
        Ok(out)
    }

    pub fn read_entry_aligned_blob(
        &self,
        block: usize,
        expert: usize,
    ) -> Result<(Exl3ExpertLayout, Vec<u8>), FormatError> {
        let raw = self.read_entry_raw(block, expert)?;
        self.unpack_entry_aligned_blob(block, expert, &raw)
    }

    pub fn unpack_entry_aligned_blob(
        &self,
        block: usize,
        expert: usize,
        raw: &[u8],
    ) -> Result<(Exl3ExpertLayout, Vec<u8>), FormatError> {
        let entry = *self.entry(block, expert).ok_or_else(|| {
            FormatError::Invalid(format!("XOL3DSP1 entry ({block}, {expert}) out of bounds"))
        })?;
        if raw.len() != entry.bytes as usize {
            return Err(FormatError::Invalid(format!(
                "XOL3DSP1 entry ({block}, {expert}) raw len {} != expected {}",
                raw.len(),
                entry.bytes
            )));
        }
        let layout = exl3_expert_layout(
            entry.k2_gate,
            entry.k2_up,
            entry.k2_down,
            self.header.n_embd,
            self.header.n_ff,
        )?;
        let mut out = vec![0u8; layout.bytes];
        let mut pos = 0usize;
        let expected_dims = [
            (self.header.n_embd, self.header.n_ff, entry.k2_gate),
            (self.header.n_embd, self.header.n_ff, entry.k2_up),
            (self.header.n_ff, self.header.n_embd, entry.k2_down),
        ];
        for (role, &(exp_k, exp_n, exp_k2)) in expected_dims.iter().enumerate() {
            let rec_hdr_end = pos
                .checked_add(EXL3_RECORD_HEADER_BYTES)
                .ok_or_else(|| FormatError::Invalid("EXL3 record offset overflow".into()))?;
            if rec_hdr_end > raw.len() {
                return Err(FormatError::Invalid(
                    "truncated EXL3 record in DSpark blob".into(),
                ));
            }
            let rh_bytes: &[u8; EXL3_RECORD_HEADER_BYTES] =
                raw[pos..rec_hdr_end].try_into().unwrap();
            let rh = Exl3RecordHeader::parse_bytes(rh_bytes)?;
            if rh.k != exp_k || rh.n != exp_n || rh.k2 != exp_k2 {
                return Err(FormatError::Invalid(format!(
                    "XOL3DSP1 record ({block}, {expert}, role {role}) header mismatch: got ({}, {}, {}), expected ({exp_k}, {exp_n}, {exp_k2})",
                    rh.k, rh.n, rh.k2
                )));
            }
            let suh_len =
                rh.k.checked_mul(2)
                    .ok_or_else(|| FormatError::Invalid("EXL3 suh length overflow".into()))?;
            let svh_len =
                rh.n.checked_mul(2)
                    .ok_or_else(|| FormatError::Invalid("EXL3 svh length overflow".into()))?;
            let tr_len = exl3_trellis_bytes_k2(rh.k, rh.n, rh.k2)?;
            let suh_start = rec_hdr_end;
            let svh_start = suh_start
                .checked_add(suh_len)
                .ok_or_else(|| FormatError::Invalid("EXL3 svh offset overflow".into()))?;
            let tr_start = svh_start
                .checked_add(svh_len)
                .ok_or_else(|| FormatError::Invalid("EXL3 trellis offset overflow".into()))?;
            let tr_end = tr_start
                .checked_add(tr_len)
                .ok_or_else(|| FormatError::Invalid("EXL3 trellis end overflow".into()))?;
            let rec_end = pos
                .checked_add(rh.record_bytes()?)
                .ok_or_else(|| FormatError::Invalid("EXL3 record end overflow".into()))?;
            if tr_end > raw.len() || rec_end > raw.len() {
                return Err(FormatError::Invalid(
                    "EXL3 record payload out of bounds in DSpark blob".into(),
                ));
            }
            let dst_suh_end = layout.suh[role]
                .checked_add(suh_len)
                .ok_or_else(|| FormatError::Invalid("EXL3 dst suh overflow".into()))?;
            let dst_svh_end = layout.svh[role]
                .checked_add(svh_len)
                .ok_or_else(|| FormatError::Invalid("EXL3 dst svh overflow".into()))?;
            let dst_tr_end = layout.trellis[role]
                .checked_add(tr_len)
                .ok_or_else(|| FormatError::Invalid("EXL3 dst trellis overflow".into()))?;
            if dst_suh_end > out.len() || dst_svh_end > out.len() || dst_tr_end > out.len() {
                return Err(FormatError::Invalid(
                    "EXL3 record exceeds aligned layout bounds".into(),
                ));
            }
            out[layout.suh[role]..dst_suh_end].copy_from_slice(&raw[suh_start..svh_start]);
            out[layout.svh[role]..dst_svh_end].copy_from_slice(&raw[svh_start..tr_start]);
            out[layout.trellis[role]..dst_tr_end].copy_from_slice(&raw[tr_start..tr_end]);
            pos = rec_end;
        }
        Ok((layout, out))
    }
}

pub fn parse_expert_rank_bytes(
    raw: &[u8],
    max_layers: Option<usize>,
    max_experts: Option<usize>,
) -> Result<Vec<(usize, usize)>, FormatError> {
    if raw.is_empty() || !raw.len().is_multiple_of(8) {
        return Err(FormatError::Invalid(format!(
            "expert rank file byte length {} must be a non-zero multiple of 8",
            raw.len()
        )));
    }
    let count = raw.len() / 8;
    let mut out = Vec::with_capacity(count);
    for (idx, chunk) in raw.as_chunks::<8>().0.iter().enumerate() {
        let layer_i32 = i32::from_le_bytes(chunk[0..4].try_into().unwrap());
        let expert_i32 = i32::from_le_bytes(chunk[4..8].try_into().unwrap());
        if layer_i32 < 0 || expert_i32 < 0 {
            return Err(FormatError::Invalid(format!(
                "negative (layer={layer_i32}, expert={expert_i32}) in expert rank entry {idx}"
            )));
        }
        let layer = layer_i32 as usize;
        let expert = expert_i32 as usize;
        if let Some(nl) = max_layers
            && layer >= nl
        {
            return Err(FormatError::Invalid(format!(
                "expert rank entry {idx} layer {layer} >= n_layers {nl}"
            )));
        }
        if let Some(ne) = max_experts
            && expert >= ne
        {
            return Err(FormatError::Invalid(format!(
                "expert rank entry {idx} expert {expert} >= n_experts {ne}"
            )));
        }
        out.push((layer, expert));
    }
    Ok(out)
}

pub fn read_expert_rank_bin(path: impl AsRef<Path>) -> Result<Vec<(usize, usize)>, FormatError> {
    read_expert_rank_bin_checked(path, None, None)
}

pub fn read_expert_rank_bin_checked(
    path: impl AsRef<Path>,
    max_layers: Option<usize>,
    max_experts: Option<usize>,
) -> Result<Vec<(usize, usize)>, FormatError> {
    let p = path.as_ref();
    let len = fs::metadata(p)?.len();
    if len == 0 || len > MAX_RANK_FILE_BYTES || !len.is_multiple_of(8) {
        return Err(FormatError::Invalid(format!(
            "invalid expert rank file size {len} bytes"
        )));
    }
    let raw = fs::read(p)?;
    parse_expert_rank_bytes(&raw, max_layers, max_experts)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Exl3MirrorFormat {
    FullPack,
    SparseMirror,
}

#[derive(Debug, Clone)]
pub struct Exl3ExpertMirrorFile {
    path: Option<PathBuf>,
    format: Exl3MirrorFormat,
    file_len: u64,
    n_layers: usize,
    n_experts: usize,
    mirrored_count: usize,
    offsets: Vec<Option<(u64, u32)>>,
}

impl Exl3ExpertMirrorFile {
    pub fn open(path: impl AsRef<Path>, primary: &Exl3PackFile) -> Result<Self, FormatError> {
        Self::open_with_verify(path, primary, 0)
    }

    pub fn open_with_verify(
        path: impl AsRef<Path>,
        primary: &Exl3PackFile,
        sample_checks: usize,
    ) -> Result<Self, FormatError> {
        let p = path.as_ref().to_path_buf();
        let mut f = File::open(&p)?;
        let file_len = f.metadata()?.len();
        let mirror = Self::read_from(&mut f, file_len, primary, Some(p))?;
        if sample_checks > 0 && primary.path.is_some() && mirror.mirrored_count > 0 {
            let present: Vec<(usize, usize)> = (0..mirror.n_layers)
                .flat_map(|l| (0..mirror.n_experts).map(move |e| (l, e)))
                .filter(|&(l, e)| mirror.contains(l, e))
                .collect();
            let checks = sample_checks.min(present.len());
            for k in 0..checks {
                let idx = if checks > 1 {
                    k * (present.len() - 1) / (checks - 1)
                } else {
                    0
                };
                let (l, e) = present[idx];
                let a = primary.read_expert_blob(l, e)?;
                let b = mirror.read_expert_blob(l, e)?;
                if a != b {
                    return Err(FormatError::Invalid(format!(
                        "EXL3 mirror blob ({l}, {e}) differs from primary pack"
                    )));
                }
            }
        }
        Ok(mirror)
    }

    pub fn read_from<R: Read + Seek>(
        r: &mut R,
        file_len: u64,
        primary: &Exl3PackFile,
        path: Option<PathBuf>,
    ) -> Result<Self, FormatError> {
        if file_len < 8 {
            return Err(FormatError::Invalid(format!(
                "EXL3 mirror file length {file_len} shorter than magic"
            )));
        }
        r.seek(SeekFrom::Start(0))?;
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;

        let total = primary
            .header
            .n_layers
            .checked_mul(primary.header.n_experts)
            .ok_or_else(|| FormatError::Invalid("EXL3 mirror expert count overflow".into()))?;

        if magic == EXL3_PACK_MAGIC {
            let pack = Exl3PackFile::read_from(r, file_len, path.clone())?;
            if pack.header.n_layers != primary.header.n_layers
                || pack.header.n_experts != primary.header.n_experts
                || pack.header.n_embd != primary.header.n_embd
                || pack.header.n_ff != primary.header.n_ff
                || pack.header.top_k != primary.header.top_k
                || pack.header.codebook != primary.header.codebook
            {
                return Err(FormatError::Invalid(
                    "EXL3 full mirror header geometry does not match primary pack".into(),
                ));
            }
            if pack.entries.len() != primary.entries.len() {
                return Err(FormatError::Invalid(
                    "EXL3 full mirror entry count differs from primary pack".into(),
                ));
            }
            let mut offsets = Vec::with_capacity(total);
            for (idx, (me, pe)) in pack.entries.iter().zip(primary.entries.iter()).enumerate() {
                if me.bytes != pe.bytes || me.resolved_k2()? != pe.resolved_k2()? {
                    return Err(FormatError::Invalid(format!(
                        "EXL3 full mirror entry {idx} layout/rate mismatches primary pack"
                    )));
                }
                offsets.push(Some((me.off, me.bytes)));
            }
            return Ok(Self {
                path,
                format: Exl3MirrorFormat::FullPack,
                file_len,
                n_layers: primary.header.n_layers,
                n_experts: primary.header.n_experts,
                mirrored_count: total,
                offsets,
            });
        }

        if magic != EXL3_MIRROR_MAGIC {
            return Err(FormatError::Invalid(
                "EXL3 mirror bad magic (expected XOL3EXP1 or S41MIRR1)".into(),
            ));
        }
        if file_len < EXL3_MIRROR_HEADER_BYTES as u64 {
            return Err(FormatError::Invalid(format!(
                "S41MIRR1 file length {file_len} shorter than 32B header"
            )));
        }
        let mut hdr_rest = [0u8; EXL3_MIRROR_HEADER_BYTES - 8];
        r.read_exact(&mut hdr_rest)?;
        let src_size = u64::from_le_bytes(hdr_rest[0..8].try_into().unwrap());
        let count_u64 = u64::from_le_bytes(hdr_rest[8..16].try_into().unwrap());
        let data_off = u64::from_le_bytes(hdr_rest[16..24].try_into().unwrap());

        if src_size != primary.file_len {
            return Err(FormatError::Invalid(format!(
                "S41MIRR1 src_size {src_size} != primary file_len {}",
                primary.file_len
            )));
        }
        let count = usize::try_from(count_u64)
            .map_err(|_| FormatError::Invalid("S41MIRR1 entry count overflow".into()))?;
        if count == 0 || count > total {
            return Err(FormatError::Invalid(format!(
                "S41MIRR1 entry count {count} invalid for total experts {total}"
            )));
        }
        let table_bytes = count
            .checked_mul(EXL3_MIRROR_ENTRY_BYTES)
            .ok_or_else(|| FormatError::Invalid("S41MIRR1 entry table byte overflow".into()))?;
        let table_end = (EXL3_MIRROR_HEADER_BYTES as u64)
            .checked_add(table_bytes as u64)
            .ok_or_else(|| FormatError::Invalid("S41MIRR1 table end overflow".into()))?;
        if data_off < table_end
            || data_off > file_len
            || (data_off & (EXL3_BLOB_ALIGN_BYTES - 1)) != 0
        {
            return Err(FormatError::Invalid(format!(
                "S41MIRR1 invalid data_off {data_off} for table_end={table_end}, file_len={file_len}"
            )));
        }

        let mut raw_entries = vec![0u8; table_bytes];
        r.read_exact(&mut raw_entries)?;
        let mut offsets = vec![None; total];
        for (i, chunk) in raw_entries
            .as_chunks::<EXL3_MIRROR_ENTRY_BYTES>()
            .0
            .iter()
            .enumerate()
        {
            let l = i32::from_le_bytes(chunk[0..4].try_into().unwrap());
            let e = i32::from_le_bytes(chunk[4..8].try_into().unwrap());
            let off = u64::from_le_bytes(chunk[8..16].try_into().unwrap());
            if l < 0
                || e < 0
                || (l as usize) >= primary.header.n_layers
                || (e as usize) >= primary.header.n_experts
            {
                return Err(FormatError::Invalid(format!(
                    "S41MIRR1 entry {i} ({l}, {e}) out of bounds"
                )));
            }
            if off < data_off || (off & (EXL3_BLOB_ALIGN_BYTES - 1)) != 0 {
                return Err(FormatError::Invalid(format!(
                    "S41MIRR1 entry {i} offset {off} misaligned or before data_off {data_off}"
                )));
            }
            let idx = (l as usize) * primary.header.n_experts + (e as usize);
            if offsets[idx].is_some() {
                return Err(FormatError::Invalid(format!(
                    "S41MIRR1 duplicate entry ({l}, {e})"
                )));
            }
            let p_entry = primary.entries[idx];
            let aligned_span = (p_entry.bytes as u64)
                .checked_add(EXL3_BLOB_ALIGN_BYTES - 1)
                .map(|v| v & !(EXL3_BLOB_ALIGN_BYTES - 1))
                .ok_or_else(|| FormatError::Invalid("S41MIRR1 span overflow".into()))?;
            let end_off = off
                .checked_add(aligned_span)
                .ok_or_else(|| FormatError::Invalid("S41MIRR1 entry end overflow".into()))?;
            if end_off > file_len {
                return Err(FormatError::Invalid(format!(
                    "S41MIRR1 entry {i} [{off}, {end_off}) exceeds file size {file_len}"
                )));
            }
            offsets[idx] = Some((off, p_entry.bytes));
        }

        Ok(Self {
            path,
            format: Exl3MirrorFormat::SparseMirror,
            file_len,
            n_layers: primary.header.n_layers,
            n_experts: primary.header.n_experts,
            mirrored_count: count,
            offsets,
        })
    }

    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    pub fn format(&self) -> Exl3MirrorFormat {
        self.format
    }

    pub fn file_len(&self) -> u64 {
        self.file_len
    }

    pub fn n_layers(&self) -> usize {
        self.n_layers
    }

    pub fn n_experts(&self) -> usize {
        self.n_experts
    }

    pub fn mirrored_count(&self) -> usize {
        self.mirrored_count
    }

    pub fn mirror_span(&self, layer: usize, expert: usize) -> Option<(u64, u32)> {
        if layer >= self.n_layers || expert >= self.n_experts {
            return None;
        }
        self.offsets[layer * self.n_experts + expert]
    }

    pub fn contains(&self, layer: usize, expert: usize) -> bool {
        self.mirror_span(layer, expert).is_some()
    }

    pub fn read_expert_blob(&self, layer: usize, expert: usize) -> Result<Vec<u8>, FormatError> {
        let (_, bytes) = self.mirror_span(layer, expert).ok_or_else(|| {
            FormatError::Invalid(format!("EXL3 mirror does not contain ({layer}, {expert})"))
        })?;
        let mut out = vec![0u8; bytes as usize];
        self.read_expert_blob_into(layer, expert, &mut out)?;
        Ok(out)
    }

    pub fn read_expert_blob_into(
        &self,
        layer: usize,
        expert: usize,
        dst: &mut [u8],
    ) -> Result<usize, FormatError> {
        let path = self.path.as_deref().ok_or_else(|| {
            FormatError::Invalid("Exl3ExpertMirrorFile has no backing path".into())
        })?;
        let (off, bytes) = self.mirror_span(layer, expert).ok_or_else(|| {
            FormatError::Invalid(format!("EXL3 mirror does not contain ({layer}, {expert})"))
        })?;
        let need = bytes as usize;
        if dst.len() < need {
            return Err(FormatError::Invalid(format!(
                "EXL3 mirror dst len {} < blob bytes {need}",
                dst.len()
            )));
        }
        let mut f = File::open(path)?;
        f.seek(SeekFrom::Start(off))?;
        f.read_exact(&mut dst[..need])?;
        Ok(need)
    }
}

pub struct Exl3SidecarConfig<'a> {
    pub meta: &'a DeepSeek41GgufMeta,
    pub exl3_pack: &'a Exl3PackFile,
    pub exl3_mirror: Option<&'a Exl3ExpertMirrorFile>,
    pub dspark_gguf: Option<&'a DSparkGgufMeta>,
    pub dspark_exl3: Option<&'a DSparkExl3File>,
    pub rank_pairs: Option<&'a [(usize, usize)]>,
    pub dense_lora: Option<&'a DenseLoraFile>,
    pub mmproj_gguf: Option<&'a GgufFile>,
}

impl<'a> Exl3SidecarConfig<'a> {
    pub fn validate(&self) -> Result<(), FormatError> {
        let m = self.meta;
        let eh = &self.exl3_pack.header;
        if eh.n_layers != m.num_layers
            || eh.n_experts != m.num_experts
            || eh.n_embd != m.hidden_size
            || eh.n_ff != m.moe_intermediate_size
            || eh.top_k != m.num_experts_per_tok
        {
            return Err(FormatError::Invalid(format!(
                "EXL3 pack geometry ({}, {}, {}, {}, top_k={}) != GGUF meta ({}, {}, {}, {}, top_k={})",
                eh.n_layers,
                eh.n_experts,
                eh.n_embd,
                eh.n_ff,
                eh.top_k,
                m.num_layers,
                m.num_experts,
                m.hidden_size,
                m.moe_intermediate_size,
                m.num_experts_per_tok
            )));
        }
        if eh.swiglu_limit.is_finite()
            && m.swiglu_limit.is_finite()
            && (eh.swiglu_limit - m.swiglu_limit as f32).abs() > 1e-4
        {
            return Err(FormatError::Invalid(format!(
                "EXL3 pack swiglu_limit {} != GGUF meta {}",
                eh.swiglu_limit, m.swiglu_limit
            )));
        }

        if let Some(mirror) = self.exl3_mirror
            && (mirror.n_layers() != eh.n_layers
                || mirror.n_experts() != eh.n_experts
                || mirror.mirrored_count() == 0)
        {
            return Err(FormatError::Invalid(
                "EXL3 mirror geometry or mirrored count incompatible with primary EXL3 pack".into(),
            ));
        }

        if let Some(dspark_meta) = self.dspark_gguf {
            dspark_meta.validate_against_target(m)?;
        }

        if let Some(dspark_exl3) = self.dspark_exl3 {
            let dh = &dspark_exl3.header;
            if dh.n_embd != m.hidden_size || dh.n_ff != m.moe_intermediate_size {
                return Err(FormatError::Invalid(format!(
                    "DSpark EXL3 dims ({}, {}) != GGUF meta ({}, {})",
                    dh.n_embd, dh.n_ff, m.hidden_size, m.moe_intermediate_size
                )));
            }
            if let Some(dspark_meta) = self.dspark_gguf
                && (dh.n_blocks != dspark_meta.mtp_blocks.len()
                    || dh.n_experts != dspark_meta.expert_count)
            {
                return Err(FormatError::Invalid(format!(
                    "DSpark EXL3 (blocks={}, experts={}) != DSpark GGUF ({}, {})",
                    dh.n_blocks,
                    dh.n_experts,
                    dspark_meta.mtp_blocks.len(),
                    dspark_meta.expert_count
                )));
            }
        }

        if let Some(ranks) = self.rank_pairs {
            if ranks.is_empty() {
                return Err(FormatError::Invalid("expert rank table is empty".into()));
            }
            let total = m.num_layers * m.num_experts;
            if ranks.len() > total {
                return Err(FormatError::Invalid(format!(
                    "expert rank table len {} exceeds total experts {total}",
                    ranks.len()
                )));
            }
            let mut seen = BTreeSet::new();
            for &(l, e) in ranks {
                if l >= m.num_layers || e >= m.num_experts {
                    return Err(FormatError::Invalid(format!(
                        "expert rank entry ({l}, {e}) out of bounds ({}, {})",
                        m.num_layers, m.num_experts
                    )));
                }
                if !seen.insert((l, e)) {
                    return Err(FormatError::Invalid(format!(
                        "duplicate expert rank entry ({l}, {e})"
                    )));
                }
            }
        }

        if let Some(lora) = self.dense_lora {
            for layer in &lora.layers {
                if layer.layer_index >= m.num_layers {
                    return Err(FormatError::Invalid(format!(
                        "dense LoRA layer {} >= num_layers {}",
                        layer.layer_index, m.num_layers
                    )));
                }
                let expected_dims = match layer.target {
                    DenseLoraTarget::AttnQA => (m.hidden_size, m.q_lora_rank),
                    DenseLoraTarget::AttnQB => (m.q_lora_rank, m.num_attention_heads * m.head_dim),
                    DenseLoraTarget::AttnKv => (m.hidden_size, m.head_dim),
                    DenseLoraTarget::AttnOutB => (m.o_groups * m.o_lora_rank, m.hidden_size),
                    DenseLoraTarget::ShexpGate | DenseLoraTarget::ShexpUp => {
                        (m.hidden_size, m.moe_intermediate_size)
                    }
                    DenseLoraTarget::ShexpDown => (m.moe_intermediate_size, m.hidden_size),
                    DenseLoraTarget::IdxQ => (m.q_lora_rank, m.indexer_heads * m.indexer_head_dim),
                    DenseLoraTarget::IdxKw => (m.hidden_size, m.indexer_heads),
                    DenseLoraTarget::MtpEhProj => (m.hidden_size * 3, m.hidden_size),
                    other => {
                        return Err(FormatError::Invalid(format!(
                            "unsupported DeepSeek V4.1 dense LoRA target {other:?}"
                        )));
                    }
                };
                if (layer.in_features, layer.out_features) != expected_dims {
                    return Err(FormatError::Invalid(format!(
                        "dense LoRA layer {} {:?} dims ({}, {}) != expected {:?}",
                        layer.layer_index,
                        layer.target,
                        layer.in_features,
                        layer.out_features,
                        expected_dims
                    )));
                }
            }
        }

        if let Some(mmproj) = self.mmproj_gguf {
            validate_deepseek41_mmproj_gguf(mmproj, m, self.dspark_gguf)?;
        }

        Ok(())
    }
}

fn validate_deepseek41_mmproj_gguf(
    mmproj: &GgufFile,
    meta: &DeepSeek41GgufMeta,
    dspark_gguf: Option<&DSparkGgufMeta>,
) -> Result<(), FormatError> {
    let arch = mmproj
        .architecture()
        .ok_or_else(|| FormatError::Invalid("mmproj GGUF missing general.architecture".into()))?;
    if !arch.eq_ignore_ascii_case("clip") {
        return Err(FormatError::Invalid(format!(
            "mmproj GGUF expected architecture 'clip', got '{arch}'"
        )));
    }
    if mmproj.meta_bool("clip.has_vision_encoder") != Some(true) {
        return Err(FormatError::Invalid(
            "mmproj GGUF missing clip.has_vision_encoder=true".into(),
        ));
    }
    let proj_type = mmproj
        .meta_str("clip.projector_type")
        .ok_or_else(|| FormatError::Invalid("mmproj GGUF missing clip.projector_type".into()))?;
    if !proj_type.eq_ignore_ascii_case("deepseek41v")
        && !proj_type.eq_ignore_ascii_case("deepseek4v")
    {
        return Err(FormatError::Invalid(format!(
            "mmproj GGUF unsupported clip.projector_type '{proj_type}'"
        )));
    }
    let proj_dim = mmproj
        .meta_u64("clip.vision.projection_dim")
        .ok_or_else(|| {
            FormatError::Invalid("mmproj GGUF missing clip.vision.projection_dim".into())
        })? as usize;
    if proj_dim != meta.hidden_size {
        return Err(FormatError::Invalid(format!(
            "mmproj projection_dim {proj_dim} != model hidden_size {}",
            meta.hidden_size
        )));
    }
    let block_count = mmproj
        .meta_u64("clip.vision.block_count")
        .ok_or_else(|| FormatError::Invalid("mmproj GGUF missing clip.vision.block_count".into()))?
        as usize;
    let v_embd = mmproj
        .meta_u64("clip.vision.embedding_length")
        .ok_or_else(|| {
            FormatError::Invalid("mmproj GGUF missing clip.vision.embedding_length".into())
        })? as usize;
    let v_ff = mmproj
        .meta_u64("clip.vision.feed_forward_length")
        .ok_or_else(|| {
            FormatError::Invalid("mmproj GGUF missing clip.vision.feed_forward_length".into())
        })? as usize;
    let v_heads = mmproj
        .meta_u64("clip.vision.attention.head_count")
        .ok_or_else(|| {
            FormatError::Invalid("mmproj GGUF missing clip.vision.attention.head_count".into())
        })? as usize;
    let v_patch = mmproj
        .meta_u64("clip.vision.patch_size")
        .ok_or_else(|| FormatError::Invalid("mmproj GGUF missing clip.vision.patch_size".into()))?
        as usize;
    let scale_factor = mmproj
        .meta_u64("clip.vision.projector.scale_factor")
        .ok_or_else(|| {
            FormatError::Invalid("mmproj GGUF missing clip.vision.projector.scale_factor".into())
        })? as usize;
    if block_count == 0
        || v_embd == 0
        || v_ff == 0
        || v_heads == 0
        || v_patch == 0
        || scale_factor == 0
    {
        return Err(FormatError::Invalid(
            "mmproj GGUF contains zero vision dimension".into(),
        ));
    }
    if let Some(vc) = dspark_gguf.and_then(|d| d.vision_config.as_ref())
        && (vc.num_hidden_layers != block_count
            || vc.hidden_size != v_embd
            || vc.intermediate_size != v_ff
            || vc.num_attention_heads != v_heads
            || vc.patch_size != v_patch
            || vc.downsample_ratio != scale_factor)
    {
        return Err(FormatError::Invalid(
            "mmproj GGUF vision geometry disagrees with DSpark sidecar vision_config".into(),
        ));
    }
    for required in [
        "v.patch_embd.weight",
        "v.patch_embd.bias",
        "v.post_ln.weight",
        "mm.1.weight",
        "mm.1.bias",
        "mm.2.weight",
        "mm.2.bias",
        "v.token_embd.img_start",
        "v.token_embd.img_end",
        "v.image_newline",
    ] {
        if mmproj.tensor_meta(required).is_none() {
            return Err(FormatError::Invalid(format!(
                "mmproj GGUF missing required tensor {required}"
            )));
        }
    }
    for blk in 0..block_count {
        for suffix in [
            "attn_qkv.weight",
            "attn_out.weight",
            "ffn_gate.weight",
            "ffn_up.weight",
            "ffn_down.weight",
            "ln1.weight",
            "ln2.weight",
        ] {
            let name = format!("v.blk.{blk}.{suffix}");
            if mmproj.tensor_meta(&name).is_none() {
                return Err(FormatError::Invalid(format!(
                    "mmproj GGUF missing vision block tensor {name}"
                )));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn build_valid_exl3_pack(
        n_layers: usize,
        n_experts: usize,
        n_embd: usize,
        n_ff: usize,
        k2_for: impl Fn(usize, usize) -> (u16, u16),
    ) -> Vec<u8> {
        let total = n_layers * n_experts;
        let table_off = 4096u64;
        let table_bytes = (total * EXL3_PACK_ENTRY_BYTES) as u64;
        let data_off = (table_off + table_bytes + 4095) & !4095;
        let mut entries = Vec::with_capacity(total);
        let mut cur_off = data_off;
        for l in 0..n_layers {
            for e in 0..n_experts {
                let (k2_gu, k2_d) = k2_for(l, e);
                let el = exl3_expert_layout(k2_gu, k2_gu, k2_d, n_embd, n_ff).unwrap();
                let is_half = (k2_gu & 1) != 0 || (k2_d & 1) != 0;
                let entry = Exl3PackEntry {
                    off: cur_off,
                    bytes: el.bytes as u32,
                    k_gate: if is_half {
                        k2_gu as u8
                    } else {
                        (k2_gu / 2) as u8
                    },
                    k_up: if is_half {
                        k2_gu as u8
                    } else {
                        (k2_gu / 2) as u8
                    },
                    k_down: if is_half {
                        k2_d as u8
                    } else {
                        (k2_d / 2) as u8
                    },
                    flags: if is_half { EXL3_PACK_FLAG_K2 } else { 0 },
                };
                entries.push(entry);
                cur_off += ((el.bytes as u64) + 4095) & !4095;
            }
        }
        let mut buf = vec![0u8; cur_off as usize];
        buf[0..8].copy_from_slice(&EXL3_PACK_MAGIC);
        buf[8..12].copy_from_slice(&EXL3_PACK_VERSION.to_le_bytes());
        buf[12..16].copy_from_slice(&EXL3_CODEBOOK_MUL1.to_le_bytes());
        buf[16..24].copy_from_slice(&(n_layers as i64).to_le_bytes());
        buf[24..32].copy_from_slice(&(n_experts as i64).to_le_bytes());
        buf[32..40].copy_from_slice(&(n_embd as i64).to_le_bytes());
        buf[40..48].copy_from_slice(&(n_ff as i64).to_le_bytes());
        buf[48..56].copy_from_slice(&(n_experts.min(6) as i64).to_le_bytes());
        buf[56..60].copy_from_slice(&10.0f32.to_le_bytes());
        buf[60..64].copy_from_slice(&0u32.to_le_bytes());
        buf[64..72].copy_from_slice(&table_off.to_le_bytes());
        buf[72..80].copy_from_slice(&data_off.to_le_bytes());
        for (i, ent) in entries.iter().enumerate() {
            let base = table_off as usize + i * EXL3_PACK_ENTRY_BYTES;
            buf[base..base + 8].copy_from_slice(&ent.off.to_le_bytes());
            buf[base + 8..base + 12].copy_from_slice(&ent.bytes.to_le_bytes());
            buf[base + 12] = ent.k_gate;
            buf[base + 13] = ent.k_up;
            buf[base + 14] = ent.k_down;
            buf[base + 15] = ent.flags;
        }
        buf
    }

    fn build_valid_dspark_exl3(
        n_blocks: usize,
        n_experts: usize,
        n_embd: usize,
        n_ff: usize,
    ) -> Vec<u8> {
        let total = n_blocks * n_experts;
        let gate_w_off = 256u64;
        let gate_w_bytes = (total * n_embd * 2) as u64;
        let gate_b_off = (gate_w_off + gate_w_bytes + 255) & !255;
        let gate_b_bytes = (total * 4) as u64;
        let table_off = (gate_b_off + gate_b_bytes + 255) & !255;
        let table_bytes = (total * DSPARK_EXL3_ENTRY_BYTES) as u64;
        let data_off = (table_off + table_bytes + 4095) & !4095;

        let k2s_cycle = [2u16, 4, 5, 6];
        let mut entries = Vec::with_capacity(total);
        let mut payload = Vec::new();
        for idx in 0..total {
            let k2 = k2s_cycle[idx % k2s_cycle.len()];
            let rel_off = payload.len() as u64;
            let dims = [(n_embd, n_ff), (n_embd, n_ff), (n_ff, n_embd)];
            for &(rk, rn) in &dims {
                let rec_len = exl3_record_bytes(rk, rn, k2).unwrap();
                let start = payload.len();
                payload.resize(start + rec_len, 0x3C);
                payload[start..start + 4].copy_from_slice(&EXL3_RECORD_MAGIC);
                payload[start + 4..start + 6].copy_from_slice(&k2.to_le_bytes());
                payload[start + 6..start + 8]
                    .copy_from_slice(&(EXL3_CODEBOOK_MUL1 as u16).to_le_bytes());
                payload[start + 8..start + 12].copy_from_slice(&(rk as u32).to_le_bytes());
                payload[start + 12..start + 16].copy_from_slice(&(rn as u32).to_le_bytes());
            }
            let bytes = (payload.len() as u64 - rel_off) as u32;
            entries.push(DSparkExl3Entry {
                rel_off,
                bytes,
                k2_gate: k2,
                k2_up: k2,
                k2_down: k2,
                flags: 0,
                reserved: 0,
            });
        }

        let data_bytes = payload.len() as u64;
        let total_len = (data_off + data_bytes) as usize;
        let mut buf = vec![0u8; total_len];
        buf[0..8].copy_from_slice(&DSPARK_EXL3_MAGIC);
        buf[8..12].copy_from_slice(&DSPARK_EXL3_VERSION.to_le_bytes());
        buf[12..16].copy_from_slice(&(n_blocks as u32).to_le_bytes());
        buf[16..20].copy_from_slice(&(n_experts as u32).to_le_bytes());
        buf[20..24].copy_from_slice(&(n_embd as u32).to_le_bytes());
        buf[24..28].copy_from_slice(&(n_ff as u32).to_le_bytes());
        buf[28..32].copy_from_slice(&7.0f32.to_le_bytes());
        buf[32..40].copy_from_slice(&gate_w_off.to_le_bytes());
        buf[40..48].copy_from_slice(&gate_b_off.to_le_bytes());
        buf[48..56].copy_from_slice(&table_off.to_le_bytes());
        buf[56..64].copy_from_slice(&data_off.to_le_bytes());
        buf[64..72].copy_from_slice(&data_bytes.to_le_bytes());

        for i in 0..(total * n_embd) {
            let off = gate_w_off as usize + i * 2;
            buf[off..off + 2].copy_from_slice(&0x3c00u16.to_le_bytes());
        }
        for i in 0..total {
            let off = gate_b_off as usize + i * 4;
            buf[off..off + 4].copy_from_slice(&((i as f32) * 0.125).to_le_bytes());
        }
        for (i, ent) in entries.iter().enumerate() {
            let off = table_off as usize + i * DSPARK_EXL3_ENTRY_BYTES;
            buf[off..off + 8].copy_from_slice(&ent.rel_off.to_le_bytes());
            buf[off + 8..off + 12].copy_from_slice(&ent.bytes.to_le_bytes());
            buf[off + 12..off + 14].copy_from_slice(&ent.k2_gate.to_le_bytes());
            buf[off + 14..off + 16].copy_from_slice(&ent.k2_up.to_le_bytes());
            buf[off + 16..off + 18].copy_from_slice(&ent.k2_down.to_le_bytes());
            buf[off + 18..off + 20].copy_from_slice(&ent.flags.to_le_bytes());
            buf[off + 20..off + 24].copy_from_slice(&ent.reserved.to_le_bytes());
        }
        buf[data_off as usize..data_off as usize + payload.len()].copy_from_slice(&payload);
        buf
    }

    #[test]
    fn exl3_expert_layout_matches_xolotl_exact_byte_sizes() {
        let el_3bpw = exl3_expert_layout(6, 6, 6, 5120, 2304).unwrap();
        assert_eq!(el_3bpw.bytes, 13_315_584);
        assert_eq!(el_3bpw.k_bits, [3, 3, 3]);
        assert_eq!(el_3bpw.k2, [6, 6, 6]);
        for i in 0..3 {
            assert_eq!(el_3bpw.trellis[i] % 256, 0);
            assert_eq!(el_3bpw.suh[i] % 256, 0);
            assert_eq!(el_3bpw.svh[i] % 256, 0);
        }

        let el_25bpw = exl3_expert_layout(5, 5, 5, 5120, 2304).unwrap();
        assert_eq!(el_25bpw.bytes, 11_103_744);
        assert_eq!(el_25bpw.k_bits, [0, 0, 0]);
        assert_eq!(el_25bpw.k2, [5, 5, 5]);

        for k2 in [2u16, 4, 5, 6, 8, 10, 12, 14, 16] {
            let t = exl3_type_for_k2(k2).unwrap();
            assert_eq!(exl3_k2_from_type(t), Some(k2));
            let el = exl3_expert_layout(k2, k2, k2, 256, 128).unwrap();
            assert_eq!(el.bytes % 256, 0);
        }
        for bad_k2 in [0u16, 1, 3, 7, 9, 11, 13, 15, 17] {
            assert!(!is_valid_exl3_mul1_k2(bad_k2));
            assert!(exl3_expert_layout(bad_k2, bad_k2, bad_k2, 256, 128).is_err());
        }
    }

    #[test]
    fn exl3_pack_parses_half_bit_k2_and_groups_rate_buckets() {
        let raw = build_valid_exl3_pack(2, 4, 256, 128, |l, e| match (l + e) % 3 {
            0 => (6, 6),
            1 => (5, 5),
            _ => (6, 4),
        });
        let len = raw.len() as u64;
        let parsed = Exl3PackFile::read_from(&mut Cursor::new(&raw), len, None).unwrap();
        assert_eq!(parsed.header.n_layers, 2);
        assert_eq!(parsed.header.n_experts, 4);
        assert_eq!(parsed.rate_classes.len(), 3);
        assert_eq!(parsed.layout_table.num_layers(), 2);
        assert_eq!(parsed.layout_table.num_experts(0), 4);

        let b0 = parsed.rate_buckets(0);
        assert_eq!(b0.len(), 3);
        assert_eq!(b0[0].expert_ids, vec![0, 3]);
        assert_eq!(b0[1].expert_ids, vec![1]);
        assert_eq!(b0[2].expert_ids, vec![2]);

        let e01 = parsed.expert_entry(0, 1).unwrap();
        assert!(e01.is_half_bit_k2());
        assert_eq!(e01.resolved_k2().unwrap(), [5, 5, 5]);
        let l01 = parsed.expert_layout(0, 1).unwrap();
        assert_eq!(l01.k2, [5, 5, 5]);
    }

    #[test]
    fn dspark_exl3_parses_gates_entries_and_record_headers() {
        let raw = build_valid_dspark_exl3(3, 4, 256, 128);
        let path = std::env::temp_dir().join(format!(
            "caldera_dspark_exl3_test_{}.exl3",
            std::process::id()
        ));
        fs::write(&path, &raw).unwrap();
        let dspark = DSparkExl3File::open(&path).unwrap();
        assert_eq!(dspark.header.n_blocks, 3);
        assert_eq!(dspark.header.n_experts, 4);
        assert_eq!(dspark.entries.len(), 12);
        assert_eq!(dspark.gate_weight_f16(2).unwrap().len(), 4 * 256);
        assert_eq!(dspark.gate_bias_f32(1).unwrap().len(), 4);
        assert_eq!(dspark.entry_record_headers(0, 2).unwrap()[0].k2, 5);
        let (layout, aligned) = dspark.read_entry_aligned_blob(0, 2).unwrap();
        let _ = fs::remove_file(&path);
        assert_eq!(layout.k2, [5, 5, 5]);
        assert_eq!(aligned.len(), layout.bytes);
        assert_eq!(aligned[layout.suh[0]], 0x3C);
        assert_eq!(aligned[layout.trellis[2]], 0x3C);
    }

    #[test]
    fn expert_rank_bin_roundtrip_and_bounds_checks() {
        let mut raw = Vec::new();
        for (l, e) in [(26i32, 116i32), (0, 383), (39, 0)] {
            raw.extend_from_slice(&l.to_le_bytes());
            raw.extend_from_slice(&e.to_le_bytes());
        }
        let path =
            std::env::temp_dir().join(format!("caldera_rank_test_{}.bin", std::process::id()));
        fs::write(&path, &raw).unwrap();
        let pairs = read_expert_rank_bin_checked(&path, Some(40), Some(384)).unwrap();
        let _ = fs::remove_file(&path);
        assert_eq!(pairs, vec![(26, 116), (0, 383), (39, 0)]);

        assert!(parse_expert_rank_bytes(&[], None, None).is_err());
        assert!(parse_expert_rank_bytes(&raw[..7], None, None).is_err());
        assert!(parse_expert_rank_bytes(&raw, Some(26), Some(384)).is_err());
        assert!(parse_expert_rank_bytes(&raw, Some(40), Some(383)).is_err());

        let mut neg = raw.clone();
        neg[0..4].copy_from_slice(&(-1i32).to_le_bytes());
        assert!(parse_expert_rank_bytes(&neg, None, None).is_err());
    }

    #[test]
    fn malformed_input_fuzz_rejects_corrupted_exl3_dspark_and_rank() {
        let base_pack = build_valid_exl3_pack(2, 2, 128, 128, |_, _| (4, 4));
        for trunc in [0usize, 7, 79, 80, 4096, base_pack.len() - 1] {
            assert!(
                Exl3PackFile::read_from(&mut Cursor::new(&base_pack[..trunc]), trunc as u64, None)
                    .is_err(),
                "expected truncated XOL3EXP1 len={trunc} to fail"
            );
        }

        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_u64 = || -> u64 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };

        let critical_pack_offsets = [
            0usize, 8, 12, 16, 24, 32, 40, 48, 59, 64, 72, 4096, 4104, 4108, 4109, 4110, 4111,
        ];
        for &off in &critical_pack_offsets {
            let mut mutated = base_pack.clone();
            mutated[off] ^= 0xFF;
            assert!(
                Exl3PackFile::read_from(&mut Cursor::new(&mutated), mutated.len() as u64, None)
                    .is_err(),
                "expected XOL3EXP1 mutation at byte {off} to fail"
            );
        }

        for _ in 0..64 {
            let mut garbage = vec![0u8; 256];
            for chunk in garbage.as_chunks_mut::<8>().0 {
                chunk.copy_from_slice(&next_u64().to_le_bytes());
            }
            assert!(Exl3PackFile::read_from(&mut Cursor::new(&garbage), 256, None).is_err());
            assert!(DSparkExl3File::read_from(&mut Cursor::new(&garbage), 256, None).is_err());
        }

        let base_dsp = build_valid_dspark_exl3(3, 2, 128, 128);
        for trunc in [0usize, 12, 71, 72, 512, base_dsp.len() - 1] {
            assert!(
                DSparkExl3File::read_from(&mut Cursor::new(&base_dsp[..trunc]), trunc as u64, None)
                    .is_err(),
                "expected truncated XOL3DSP1 len={trunc} to fail"
            );
        }

        let mut bad_rec_dsp = base_dsp.clone();
        let data_off = u64::from_le_bytes(base_dsp[56..64].try_into().unwrap()) as usize;
        bad_rec_dsp[data_off] ^= 0x55;
        assert!(
            DSparkExl3File::read_from(
                &mut Cursor::new(&bad_rec_dsp),
                bad_rec_dsp.len() as u64,
                None
            )
            .is_err()
        );

        let mut ovf_pack = base_pack.clone();
        ovf_pack[16..24].copy_from_slice(&i64::MAX.to_le_bytes());
        assert!(
            Exl3PackFile::read_from(&mut Cursor::new(&ovf_pack), ovf_pack.len() as u64, None)
                .is_err()
        );

        let mut nan_pack = base_pack.clone();
        nan_pack[56..60].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(
            Exl3PackFile::read_from(&mut Cursor::new(&nan_pack), nan_pack.len() as u64, None)
                .is_err()
        );

        let mut nan_dsp = base_dsp.clone();
        nan_dsp[28..32].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(
            DSparkExl3File::read_from(&mut Cursor::new(&nan_dsp), nan_dsp.len() as u64, None)
                .is_err()
        );
    }

    #[test]
    fn exl3_mirror_supports_full_pack_and_sparse_s41mirr1() {
        let mut primary_raw = build_valid_exl3_pack(2, 3, 128, 128, |l, e| {
            if (l + e) % 2 == 0 { (6, 6) } else { (5, 5) }
        });
        let primary_len = primary_raw.len() as u64;
        let primary_parsed =
            Exl3PackFile::read_from(&mut Cursor::new(&primary_raw), primary_len, None).unwrap();
        for (idx, ent) in primary_parsed.entries.iter().enumerate() {
            let start = ent.off as usize;
            let len = ent.bytes as usize;
            primary_raw[start..start + len].fill((idx as u8).wrapping_add(17));
        }

        let dir = std::env::temp_dir().join(format!("caldera_exl3_mirror_{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let primary_path = dir.join("primary.exl3e");
        let full_mirror_path = dir.join("full_mirror.exl3e");
        let sparse_mirror_path = dir.join("sparse.mirror");
        fs::write(&primary_path, &primary_raw).unwrap();
        fs::write(&full_mirror_path, &primary_raw).unwrap();

        let primary = Exl3PackFile::open(&primary_path).unwrap();
        let full_mirror =
            Exl3ExpertMirrorFile::open_with_verify(&full_mirror_path, &primary, 6).unwrap();
        assert_eq!(full_mirror.format(), Exl3MirrorFormat::FullPack);
        assert_eq!(full_mirror.mirrored_count(), 6);
        assert!(full_mirror.contains(1, 2));
        assert_eq!(
            full_mirror.read_expert_blob(1, 2).unwrap(),
            primary.read_expert_blob(1, 2).unwrap()
        );

        let subset = [(0usize, 1usize), (1usize, 0usize), (1usize, 2usize)];
        let data_off = 4096u64;
        let mut cur_off = data_off;
        let mut sparse_entries = Vec::new();
        for &(l, e) in &subset {
            let ent = primary.expert_entry(l, e).unwrap();
            sparse_entries.push((l as i32, e as i32, cur_off, ent.bytes));
            cur_off += ((ent.bytes as u64) + 4095) & !4095;
        }
        let mut sparse_raw = vec![0u8; cur_off as usize];
        sparse_raw[0..8].copy_from_slice(&EXL3_MIRROR_MAGIC);
        sparse_raw[8..16].copy_from_slice(&primary.file_len.to_le_bytes());
        sparse_raw[16..24].copy_from_slice(&(subset.len() as u64).to_le_bytes());
        sparse_raw[24..32].copy_from_slice(&data_off.to_le_bytes());
        for (i, &(l, e, off, bytes)) in sparse_entries.iter().enumerate() {
            let base = EXL3_MIRROR_HEADER_BYTES + i * EXL3_MIRROR_ENTRY_BYTES;
            sparse_raw[base..base + 4].copy_from_slice(&l.to_le_bytes());
            sparse_raw[base + 4..base + 8].copy_from_slice(&e.to_le_bytes());
            sparse_raw[base + 8..base + 16].copy_from_slice(&off.to_le_bytes());
            let blob = primary.read_expert_blob(l as usize, e as usize).unwrap();
            sparse_raw[off as usize..off as usize + bytes as usize].copy_from_slice(&blob);
        }
        fs::write(&sparse_mirror_path, &sparse_raw).unwrap();

        let sparse_mirror =
            Exl3ExpertMirrorFile::open_with_verify(&sparse_mirror_path, &primary, 3).unwrap();
        assert_eq!(sparse_mirror.format(), Exl3MirrorFormat::SparseMirror);
        assert_eq!(sparse_mirror.mirrored_count(), 3);
        assert!(sparse_mirror.contains(0, 1));
        assert!(!sparse_mirror.contains(0, 0));
        assert_eq!(
            sparse_mirror.read_expert_blob(1, 0).unwrap(),
            primary.read_expert_blob(1, 0).unwrap()
        );

        let mut corrupted = sparse_raw.clone();
        corrupted[data_off as usize] ^= 0xFF;
        let bad_path = dir.join("bad.mirror");
        fs::write(&bad_path, &corrupted).unwrap();
        assert!(Exl3ExpertMirrorFile::open_with_verify(&bad_path, &primary, 3).is_err());

        let mismatch_primary_raw = build_valid_exl3_pack(2, 3, 128, 128, |_, _| (4, 4));
        let mismatch_primary = Exl3PackFile::read_from(
            &mut Cursor::new(&mismatch_primary_raw),
            mismatch_primary_raw.len() as u64,
            None,
        )
        .unwrap();
        assert!(Exl3ExpertMirrorFile::open(&full_mirror_path, &mismatch_primary).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn sidecar_config_validates_geometry_rank_dspark_and_lora() {
        let pack_raw = build_valid_exl3_pack(2, 4, 128, 128, |_, _| (6, 6));
        let pack =
            Exl3PackFile::read_from(&mut Cursor::new(&pack_raw), pack_raw.len() as u64, None)
                .unwrap();
        let dspark_raw = build_valid_dspark_exl3(3, 4, 128, 128);
        let dspark =
            DSparkExl3File::read_from(&mut Cursor::new(&dspark_raw), dspark_raw.len() as u64, None)
                .unwrap();
        let meta = DeepSeek41GgufMeta {
            architecture: "deepseek41".into(),
            hidden_size: 128,
            num_layers: 2,
            num_nextn_predict_layers: 3,
            num_attention_heads: 4,
            num_kv_heads: 1,
            head_dim: 64,
            rope_dim: 64,
            q_lora_rank: 64,
            o_lora_rank: 32,
            o_groups: 2,
            sliding_window: 128,
            num_experts: 4,
            num_experts_per_tok: 4,
            moe_intermediate_size: 128,
            num_shared_experts: 1,
            weights_scale: 1.5,
            norm_topk_prob: true,
            scoring_func: "sqrtsoftplus".into(),
            swiglu_limit: 10.0,
            hc_count: 4,
            hc_iters: 20,
            hc_eps: 1e-6,
            rms_norm_eps: 1e-6,
            attn_o_fp8: true,
            indexer_heads: 4,
            indexer_head_dim: 32,
            indexer_topk: 64,
            candidate_source_layer: None,
            candidate_topk_blocks: 0,
            candidate_block_size: 0,
            yarn: crate::DeepSeek41YarnParams {
                rope_theta: 10000.0,
                compress_rope_theta: 160000.0,
                factor: 16.0,
                beta_fast: 32.0,
                beta_slow: 1.0,
                original_max_position_embeddings: 65536,
            },
            vocab_size: 256,
            max_position_embeddings: 4096,
            compress_ratios: vec![0, 0],
            kv_sources: Vec::new(),
            index_sources: Vec::new(),
            engram_layers: Vec::new(),
            engram_rows: Vec::new(),
            engram_heads: 4,
            engram_head_dim: 32,
            engram_max_ngram_size: 3,
            engram_pad_id: 0,
            engram_compressed_vocab_size: 32,
            engram_encoding: String::new(),
            engram_token_map: Vec::new(),
            engram_primes: Vec::new(),
            engram_multipliers: Vec::new(),
            dspark_target_layers: vec![0, 1],
            bos_token_id: Some(0),
            eos_token_id: Some(1),
            image_token_id: None,
        };
        let ranks = [(0usize, 0usize), (1, 3)];
        let good_lora = DenseLoraFile {
            path: None,
            rank: 2,
            alpha: 2.0,
            layers: vec![crate::DenseLoraLayer {
                layer_index: 1,
                target: DenseLoraTarget::AttnOutB,
                in_features: 64,
                out_features: 128,
                rank: 2,
                alpha: 2.0,
                scale: 1.0,
                lora_a: vec![0.0; 2 * 64],
                lora_b: vec![0.0; 128 * 2],
            }],
        };
        let cfg = Exl3SidecarConfig {
            meta: &meta,
            exl3_pack: &pack,
            exl3_mirror: None,
            dspark_gguf: None,
            dspark_exl3: Some(&dspark),
            rank_pairs: Some(&ranks),
            dense_lora: Some(&good_lora),
            mmproj_gguf: None,
        };
        cfg.validate().unwrap();

        let dup_ranks = [(0usize, 0usize), (0, 0)];
        let bad_rank_cfg = Exl3SidecarConfig {
            rank_pairs: Some(&dup_ranks),
            ..cfg
        };
        assert!(bad_rank_cfg.validate().is_err());

        let bad_lora = DenseLoraFile {
            path: None,
            rank: 2,
            alpha: 2.0,
            layers: vec![crate::DenseLoraLayer {
                layer_index: 0,
                target: DenseLoraTarget::AttnOutB,
                in_features: 32,
                out_features: 128,
                rank: 2,
                alpha: 2.0,
                scale: 1.0,
                lora_a: vec![0.0; 2 * 32],
                lora_b: vec![0.0; 128 * 2],
            }],
        };
        let bad_lora_cfg = Exl3SidecarConfig {
            dense_lora: Some(&bad_lora),
            ..cfg
        };
        assert!(bad_lora_cfg.validate().is_err());
    }
}
