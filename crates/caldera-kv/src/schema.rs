use crate::{BlockHash, KvError};
use caldera_hal::DType;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KvSlotKind {
    SeparateKv {
        k_dtype: DType,
        v_dtype: DType,
        kv_heads: usize,
        head_dim: usize,
        k_bits: u8,
        v_bits: u8,
    },
    SharedKv {
        kv_dtype: DType,
        kv_heads: usize,
        head_dim: usize,
    },
    MlaLatent {
        c_kv_dim: usize,
        k_pe_dim: usize,
        dtype: DType,
    },
    CompressedLatent {
        latent_dim: usize,
        row_stride_tokens: usize,
        dtype: DType,
    },
    SparseIndexer {
        index_dim: usize,
        heads: usize,
        dtype: DType,
    },
    DrafterKv {
        depth: usize,
        kv_heads: usize,
        head_dim: usize,
        dtype: DType,
    },
}

fn dtype_tag(dtype: DType) -> u8 {
    match dtype {
        DType::F32 => 1,
        DType::F16 => 2,
        DType::Bf16 => 3,
        DType::Fp8E4m3 => 4,
        DType::MxFp8 => 5,
        DType::MxFp4 => 6,
        DType::NvFp4 => 7,
        DType::Q8_0 => 8,
    }
}

fn dtype_nominal_bits(dtype: DType) -> Option<u8> {
    match dtype {
        DType::F32 => Some(32),
        DType::F16 | DType::Bf16 => Some(16),
        DType::Fp8E4m3 => Some(8),
        DType::MxFp8 | DType::MxFp4 | DType::NvFp4 | DType::Q8_0 => None,
    }
}

fn checked_dtype_bytes(dtype: DType, elements: usize) -> Result<usize, KvError> {
    let bytes = match dtype {
        DType::F32 => elements.checked_mul(4),
        DType::F16 | DType::Bf16 => elements.checked_mul(2),
        DType::Fp8E4m3 => Some(elements),
        DType::MxFp8 => elements.div_ceil(128).checked_mul(132),
        DType::MxFp4 => elements.div_ceil(32).checked_mul(17),
        DType::NvFp4 => elements.div_ceil(16).checked_mul(9),
        DType::Q8_0 => elements.div_ceil(32).checked_mul(34),
    };
    bytes.ok_or_else(|| KvError::InvalidSchema(format!("byte size overflow for {dtype:?}")))
}

fn checked_tensor_bits_or_dtype(dtype: DType, elements: usize, bits: u8) -> Result<usize, KvError> {
    if bits == 0 || dtype_nominal_bits(dtype).is_none() || dtype_nominal_bits(dtype) == Some(bits) {
        return checked_dtype_bytes(dtype, elements);
    }
    let total_bits = (elements as u128)
        .checked_mul(bits as u128)
        .ok_or_else(|| KvError::InvalidSchema("bit size overflow".into()))?;
    let total_bytes = total_bits.div_ceil(8);
    usize::try_from(total_bytes)
        .map_err(|_| KvError::InvalidSchema("packed byte size overflow".into()))
}

impl KvSlotKind {
    pub fn page_bytes(&self, page_tokens: usize) -> Result<usize, KvError> {
        if page_tokens == 0 {
            return Err(KvError::InvalidSchema("page_tokens must be > 0".into()));
        }
        match *self {
            Self::SeparateKv {
                k_dtype,
                v_dtype,
                kv_heads,
                head_dim,
                k_bits,
                v_bits,
            } => {
                if kv_heads == 0 || head_dim == 0 {
                    return Err(KvError::InvalidSchema(
                        "SeparateKv kv_heads and head_dim must be > 0".into(),
                    ));
                }
                let elems = kv_heads
                    .checked_mul(head_dim)
                    .ok_or_else(|| KvError::InvalidSchema("SeparateKv element overflow".into()))?;
                let k_row = checked_tensor_bits_or_dtype(k_dtype, elems, k_bits)?;
                let v_row = checked_tensor_bits_or_dtype(v_dtype, elems, v_bits)?;
                let per_tok = k_row
                    .checked_add(v_row)
                    .ok_or_else(|| KvError::InvalidSchema("SeparateKv row overflow".into()))?;
                per_tok
                    .checked_mul(page_tokens)
                    .ok_or_else(|| KvError::InvalidSchema("SeparateKv page_bytes overflow".into()))
            }
            Self::SharedKv {
                kv_dtype,
                kv_heads,
                head_dim,
            } => {
                if kv_heads == 0 || head_dim == 0 {
                    return Err(KvError::InvalidSchema(
                        "SharedKv kv_heads and head_dim must be > 0".into(),
                    ));
                }
                let elems = kv_heads
                    .checked_mul(head_dim)
                    .ok_or_else(|| KvError::InvalidSchema("SharedKv element overflow".into()))?;
                let row = checked_dtype_bytes(kv_dtype, elems)?;
                row.checked_mul(page_tokens)
                    .ok_or_else(|| KvError::InvalidSchema("SharedKv page_bytes overflow".into()))
            }
            Self::MlaLatent {
                c_kv_dim,
                k_pe_dim,
                dtype,
            } => {
                if c_kv_dim == 0 {
                    return Err(KvError::InvalidSchema(
                        "MlaLatent c_kv_dim must be > 0".into(),
                    ));
                }
                let c_bytes = checked_dtype_bytes(dtype, c_kv_dim)?;
                let pe_bytes = if k_pe_dim == 0 {
                    0
                } else {
                    checked_dtype_bytes(dtype, k_pe_dim)?
                };
                let per_tok = c_bytes
                    .checked_add(pe_bytes)
                    .ok_or_else(|| KvError::InvalidSchema("MlaLatent row overflow".into()))?;
                per_tok
                    .checked_mul(page_tokens)
                    .ok_or_else(|| KvError::InvalidSchema("MlaLatent page_bytes overflow".into()))
            }
            Self::CompressedLatent {
                latent_dim,
                row_stride_tokens,
                dtype,
            } => {
                if latent_dim == 0 || row_stride_tokens == 0 {
                    return Err(KvError::InvalidSchema(
                        "CompressedLatent latent_dim and row_stride_tokens must be > 0".into(),
                    ));
                }
                let rows = page_tokens.div_ceil(row_stride_tokens);
                let row_bytes = checked_dtype_bytes(dtype, latent_dim)?;
                rows.checked_mul(row_bytes).ok_or_else(|| {
                    KvError::InvalidSchema("CompressedLatent page_bytes overflow".into())
                })
            }
            Self::SparseIndexer {
                index_dim,
                heads,
                dtype,
            } => {
                if index_dim == 0 || heads == 0 {
                    return Err(KvError::InvalidSchema(
                        "SparseIndexer index_dim and heads must be > 0".into(),
                    ));
                }
                let elems = heads.checked_mul(index_dim).ok_or_else(|| {
                    KvError::InvalidSchema("SparseIndexer element overflow".into())
                })?;
                let row_bytes = checked_dtype_bytes(dtype, elems)?;
                row_bytes.checked_mul(page_tokens).ok_or_else(|| {
                    KvError::InvalidSchema("SparseIndexer page_bytes overflow".into())
                })
            }
            Self::DrafterKv {
                depth,
                kv_heads,
                head_dim,
                dtype,
            } => {
                if depth == 0 || kv_heads == 0 || head_dim == 0 {
                    return Err(KvError::InvalidSchema(
                        "DrafterKv depth, kv_heads, and head_dim must be > 0".into(),
                    ));
                }
                let elems = kv_heads
                    .checked_mul(head_dim)
                    .ok_or_else(|| KvError::InvalidSchema("DrafterKv element overflow".into()))?;
                let single = checked_dtype_bytes(dtype, elems)?;
                single
                    .checked_mul(2)
                    .and_then(|kv| kv.checked_mul(depth))
                    .and_then(|tok| tok.checked_mul(page_tokens))
                    .ok_or_else(|| KvError::InvalidSchema("DrafterKv page_bytes overflow".into()))
            }
        }
    }

    fn hash_into(&self, hasher: &mut blake3::Hasher) {
        match *self {
            Self::SeparateKv {
                k_dtype,
                v_dtype,
                kv_heads,
                head_dim,
                k_bits,
                v_bits,
            } => {
                hasher.update(&[1u8, dtype_tag(k_dtype), dtype_tag(v_dtype), k_bits, v_bits]);
                hasher.update(&(kv_heads as u64).to_le_bytes());
                hasher.update(&(head_dim as u64).to_le_bytes());
            }
            Self::SharedKv {
                kv_dtype,
                kv_heads,
                head_dim,
            } => {
                hasher.update(&[2u8, dtype_tag(kv_dtype)]);
                hasher.update(&(kv_heads as u64).to_le_bytes());
                hasher.update(&(head_dim as u64).to_le_bytes());
            }
            Self::MlaLatent {
                c_kv_dim,
                k_pe_dim,
                dtype,
            } => {
                hasher.update(&[3u8, dtype_tag(dtype)]);
                hasher.update(&(c_kv_dim as u64).to_le_bytes());
                hasher.update(&(k_pe_dim as u64).to_le_bytes());
            }
            Self::CompressedLatent {
                latent_dim,
                row_stride_tokens,
                dtype,
            } => {
                hasher.update(&[4u8, dtype_tag(dtype)]);
                hasher.update(&(latent_dim as u64).to_le_bytes());
                hasher.update(&(row_stride_tokens as u64).to_le_bytes());
            }
            Self::SparseIndexer {
                index_dim,
                heads,
                dtype,
            } => {
                hasher.update(&[5u8, dtype_tag(dtype)]);
                hasher.update(&(index_dim as u64).to_le_bytes());
                hasher.update(&(heads as u64).to_le_bytes());
            }
            Self::DrafterKv {
                depth,
                kv_heads,
                head_dim,
                dtype,
            } => {
                hasher.update(&[6u8, dtype_tag(dtype)]);
                hasher.update(&(depth as u64).to_le_bytes());
                hasher.update(&(kv_heads as u64).to_le_bytes());
                hasher.update(&(head_dim as u64).to_le_bytes());
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct KvSlotSchema {
    pub name: String,
    pub layer_indices: Vec<usize>,
    pub kind: KvSlotKind,
    pub page_tokens: usize,
    pub sliding_window: Option<usize>,
}

impl KvSlotSchema {
    pub fn page_bytes(&self) -> Result<usize, KvError> {
        self.kind.page_bytes(self.page_tokens)
    }

    pub fn total_layers_page_bytes(&self) -> Result<usize, KvError> {
        let single = self.page_bytes()?;
        single.checked_mul(self.layer_indices.len()).ok_or_else(|| {
            KvError::InvalidSchema("KvSlotSchema total_layers_page_bytes overflow".into())
        })
    }

    pub fn schema_hash(&self) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"CALDERA_KV_SLOT_SCHEMA_V3");
        hasher.update(&(self.name.len() as u64).to_le_bytes());
        hasher.update(self.name.as_bytes());
        hasher.update(&(self.layer_indices.len() as u64).to_le_bytes());
        for &layer in &self.layer_indices {
            hasher.update(&(layer as u64).to_le_bytes());
        }
        self.kind.hash_into(&mut hasher);
        hasher.update(&(self.page_tokens as u64).to_le_bytes());
        match self.sliding_window {
            Some(sw) => {
                hasher.update(&[1u8]);
                hasher.update(&(sw as u64).to_le_bytes());
            }
            None => {
                hasher.update(&[0u8]);
            }
        }
        *hasher.finalize().as_bytes()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RunningStateRegion {
    pub name: String,
    pub byte_len: usize,
    pub align: usize,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RunningStateSchema {
    pub regions: Vec<RunningStateRegion>,
}

fn align_up_checked(offset: usize, align: usize) -> Result<usize, KvError> {
    if align == 0 || !align.is_power_of_two() {
        return Err(KvError::InvalidSchema(format!(
            "running state alignment {align} must be a power of two"
        )));
    }
    let mask = align - 1;
    offset
        .checked_add(mask)
        .map(|v| v & !mask)
        .ok_or_else(|| KvError::InvalidSchema("running state offset overflow".into()))
}

impl RunningStateSchema {
    pub fn validate(&self) -> Result<(), KvError> {
        let mut seen = HashSet::with_capacity(self.regions.len());
        let mut cursor = 0usize;
        let mut max_align = 1usize;
        for reg in &self.regions {
            if reg.name.is_empty() {
                return Err(KvError::InvalidSchema(
                    "running state region name must not be empty".into(),
                ));
            }
            if !seen.insert(reg.name.as_str()) {
                return Err(KvError::InvalidSchema(format!(
                    "duplicate running state region '{}'",
                    reg.name
                )));
            }
            cursor = align_up_checked(cursor, reg.align)?;
            cursor = cursor.checked_add(reg.byte_len).ok_or_else(|| {
                KvError::InvalidSchema(format!(
                    "running state region '{}' byte_len overflow",
                    reg.name
                ))
            })?;
            max_align = max_align.max(reg.align);
        }
        let _ = align_up_checked(cursor, max_align)?;
        Ok(())
    }

    pub fn total_bytes(&self) -> Result<usize, KvError> {
        self.validate()?;
        let mut cursor = 0usize;
        let mut max_align = 1usize;
        for reg in &self.regions {
            cursor = align_up_checked(cursor, reg.align)?;
            cursor = cursor.checked_add(reg.byte_len).ok_or_else(|| {
                KvError::InvalidSchema("running state total_bytes overflow".into())
            })?;
            max_align = max_align.max(reg.align);
        }
        if self.regions.is_empty() {
            return Ok(0);
        }
        align_up_checked(cursor, max_align)
    }

    pub fn region_offset(&self, name: &str) -> Option<usize> {
        let mut cursor = 0usize;
        for reg in &self.regions {
            cursor = align_up_checked(cursor, reg.align).ok()?;
            if reg.name == name {
                return Some(cursor);
            }
            cursor = cursor.checked_add(reg.byte_len)?;
        }
        None
    }

    pub fn region(&self, name: &str) -> Option<&RunningStateRegion> {
        self.regions.iter().find(|r| r.name == name)
    }

    pub fn schema_hash(&self) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"CALDERA_RUNNING_STATE_SCHEMA_V3");
        hasher.update(&(self.regions.len() as u64).to_le_bytes());
        for reg in &self.regions {
            hasher.update(&(reg.name.len() as u64).to_le_bytes());
            hasher.update(reg.name.as_bytes());
            hasher.update(&(reg.byte_len as u64).to_le_bytes());
            hasher.update(&(reg.align as u64).to_le_bytes());
        }
        *hasher.finalize().as_bytes()
    }
}

pub fn combined_v3_schema_hash(
    kv_slots: &[KvSlotSchema],
    running_state: &RunningStateSchema,
    model_id: &str,
) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"CALDERA_DISK_STORE_V3");
    hasher.update(&(model_id.len() as u64).to_le_bytes());
    hasher.update(model_id.as_bytes());
    hasher.update(&(kv_slots.len() as u64).to_le_bytes());
    for slot in kv_slots {
        hasher.update(&slot.schema_hash());
    }
    hasher.update(&running_state.schema_hash());
    *hasher.finalize().as_bytes()
}

pub fn schema_hex8(hash: &[u8; 32]) -> String {
    format!(
        "{:02x}{:02x}{:02x}{:02x}",
        hash[0], hash[1], hash[2], hash[3]
    )
}

fn block_hash_hex(hash: &BlockHash) -> String {
    let mut out = String::with_capacity(64);
    for b in hash.0 {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

pub fn v3_page_rel_path(schema_hash: &[u8; 32], page_hash: &BlockHash) -> String {
    format!(
        "v3/pages/{}/{}.kvp",
        schema_hex8(schema_hash),
        block_hash_hex(page_hash)
    )
}

pub fn v3_ckpt_rel_path(schema_hash: &[u8; 32], tip_hash: &BlockHash) -> String {
    format!(
        "v3/ckpts/{}/{}.ckpt",
        schema_hex8(schema_hash),
        block_hash_hex(tip_hash)
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn all_six_kv_slot_kinds_compute_exact_page_bytes() {
        let separate = KvSlotSchema {
            name: "gqa".into(),
            layer_indices: vec![0, 1, 2, 3],
            kind: KvSlotKind::SeparateKv {
                k_dtype: DType::Bf16,
                v_dtype: DType::Bf16,
                kv_heads: 8,
                head_dim: 128,
                k_bits: 16,
                v_bits: 16,
            },
            page_tokens: 64,
            sliding_window: None,
        };
        assert_eq!(separate.page_bytes().unwrap(), 64 * 2 * 8 * 128 * 2);
        assert_eq!(
            separate.total_layers_page_bytes().unwrap(),
            4 * 64 * 2 * 8 * 128 * 2
        );

        let separate_nvfp4 = KvSlotSchema {
            name: "gqa_nvfp4".into(),
            layer_indices: vec![0],
            kind: KvSlotKind::SeparateKv {
                k_dtype: DType::NvFp4,
                v_dtype: DType::NvFp4,
                kv_heads: 8,
                head_dim: 128,
                k_bits: 4,
                v_bits: 4,
            },
            page_tokens: 64,
            sliding_window: None,
        };
        assert_eq!(separate_nvfp4.page_bytes().unwrap(), 64 * 2 * 64 * 9);

        let gemma4 = KvSlotSchema {
            name: "gemma4_shared".into(),
            layer_indices: (0..30).collect(),
            kind: KvSlotKind::SharedKv {
                kv_dtype: DType::Bf16,
                kv_heads: 8,
                head_dim: 256,
            },
            page_tokens: 64,
            sliding_window: Some(1024),
        };
        assert_eq!(gemma4.page_bytes().unwrap(), 64 * 8 * 256 * 2);

        let deepseek_mla = KvSlotSchema {
            name: "deepseek_mla".into(),
            layer_indices: (0..61).collect(),
            kind: KvSlotKind::MlaLatent {
                c_kv_dim: 512,
                k_pe_dim: 64,
                dtype: DType::Bf16,
            },
            page_tokens: 64,
            sliding_window: None,
        };
        assert_eq!(deepseek_mla.page_bytes().unwrap(), 64 * (512 + 64) * 2);

        let qwen4_qsa = KvSlotSchema {
            name: "qwen4_qsa".into(),
            layer_indices: vec![3, 7, 11, 15],
            kind: KvSlotKind::CompressedLatent {
                latent_dim: 256,
                row_stride_tokens: 4,
                dtype: DType::Fp8E4m3,
            },
            page_tokens: 64,
            sliding_window: None,
        };
        assert_eq!(qwen4_qsa.page_bytes().unwrap(), 16 * 256);

        let mistral_idx = KvSlotSchema {
            name: "mistral5_idx".into(),
            layer_indices: vec![3, 7, 11, 15, 19, 23, 27, 31],
            kind: KvSlotKind::SparseIndexer {
                index_dim: 128,
                heads: 1,
                dtype: DType::MxFp8,
            },
            page_tokens: 384,
            sliding_window: None,
        };
        assert_eq!(mistral_idx.page_bytes().unwrap(), 384 * 132);

        let drafter = KvSlotSchema {
            name: "dflash_kv".into(),
            layer_indices: vec![0, 1, 2, 3, 4],
            kind: KvSlotKind::DrafterKv {
                depth: 5,
                kv_heads: 2,
                head_dim: 128,
                dtype: DType::Bf16,
            },
            page_tokens: 64,
            sliding_window: Some(2048),
        };
        assert_eq!(drafter.page_bytes().unwrap(), 64 * 5 * 2 * 2 * 128 * 2);
    }

    #[test]
    fn running_state_schema_alignment_offsets_and_validation() {
        let schema = RunningStateSchema {
            regions: vec![
                RunningStateRegion {
                    name: "gdp_s".into(),
                    byte_len: 100,
                    align: 64,
                },
                RunningStateRegion {
                    name: "gdn_conv".into(),
                    byte_len: 300,
                    align: 256,
                },
                RunningStateRegion {
                    name: "swa_ring".into(),
                    byte_len: 128,
                    align: 64,
                },
                RunningStateRegion {
                    name: "hca_comp".into(),
                    byte_len: 512,
                    align: 128,
                },
                RunningStateRegion {
                    name: "kda_s".into(),
                    byte_len: 64,
                    align: 64,
                },
                RunningStateRegion {
                    name: "ipool_tail".into(),
                    byte_len: 16,
                    align: 16,
                },
                RunningStateRegion {
                    name: "inkling_conv4".into(),
                    byte_len: 256,
                    align: 128,
                },
                RunningStateRegion {
                    name: "dspark".into(),
                    byte_len: 32,
                    align: 32,
                },
            ],
        };
        assert_eq!(schema.region_offset("gdp_s"), Some(0));
        assert_eq!(schema.region_offset("gdn_conv"), Some(256));
        assert_eq!(schema.region_offset("swa_ring"), Some(576));
        assert_eq!(schema.region_offset("hca_comp"), Some(768));
        assert_eq!(schema.region_offset("kda_s"), Some(1280));
        assert_eq!(schema.region_offset("ipool_tail"), Some(1344));
        assert_eq!(schema.region_offset("inkling_conv4"), Some(1408));
        assert_eq!(schema.region_offset("dspark"), Some(1664));
        assert_eq!(schema.region_offset("nonexistent"), None);
        assert_eq!(schema.total_bytes().unwrap(), 1792);

        let dup = RunningStateSchema {
            regions: vec![
                RunningStateRegion {
                    name: "dup".into(),
                    byte_len: 8,
                    align: 8,
                },
                RunningStateRegion {
                    name: "dup".into(),
                    byte_len: 8,
                    align: 8,
                },
            ],
        };
        assert!(dup.validate().is_err());

        let bad_align = RunningStateSchema {
            regions: vec![RunningStateRegion {
                name: "bad".into(),
                byte_len: 8,
                align: 12,
            }],
        };
        assert!(bad_align.total_bytes().is_err());
    }

    #[test]
    fn v3_schema_hash_stability_and_paths() {
        let slot = KvSlotSchema {
            name: "mla".into(),
            layer_indices: vec![0, 1],
            kind: KvSlotKind::MlaLatent {
                c_kv_dim: 512,
                k_pe_dim: 64,
                dtype: DType::Bf16,
            },
            page_tokens: 64,
            sliding_window: None,
        };
        let rs = RunningStateSchema {
            regions: vec![RunningStateRegion {
                name: "gdp_s".into(),
                byte_len: 1024,
                align: 256,
            }],
        };
        let h1 = combined_v3_schema_hash(std::slice::from_ref(&slot), &rs, "deepseek-v4");
        let h2 = combined_v3_schema_hash(std::slice::from_ref(&slot), &rs, "deepseek-v4");
        assert_eq!(h1, h2);
        let h_other_model =
            combined_v3_schema_hash(std::slice::from_ref(&slot), &rs, "deepseek-v3");
        assert_ne!(h1, h_other_model);

        let mut slot2 = slot.clone();
        slot2.sliding_window = Some(4096);
        let h_sw = combined_v3_schema_hash(&[slot2], &rs, "deepseek-v4");
        assert_ne!(h1, h_sw);

        let hex8 = schema_hex8(&h1);
        assert_eq!(hex8.len(), 8);
        assert!(hex8.chars().all(|c| c.is_ascii_hexdigit()));
        let page_path = v3_page_rel_path(&h1, &BlockHash([0xab; 32]));
        assert!(page_path.starts_with(&format!("v3/pages/{hex8}/")));
        assert!(page_path.ends_with(".kvp"));
        let ckpt_path = v3_ckpt_rel_path(&h1, &BlockHash([0xcd; 32]));
        assert!(ckpt_path.starts_with(&format!("v3/ckpts/{hex8}/")));
        assert!(ckpt_path.ends_with(".ckpt"));
    }

    proptest! {
        #[test]
        fn prop_schema_hash_deterministic_and_sensitive_to_dims(
            c_kv in 1usize..4096,
            k_pe in 0usize..256,
            page_tokens in 1usize..512,
        ) {
            let s1 = KvSlotSchema {
                name: "mla".into(),
                layer_indices: vec![0, 1, 2],
                kind: KvSlotKind::MlaLatent { c_kv_dim: c_kv, k_pe_dim: k_pe, dtype: DType::Bf16 },
                page_tokens,
                sliding_window: None,
            };
            let s2 = KvSlotSchema {
                name: "mla".into(),
                layer_indices: vec![0, 1, 2],
                kind: KvSlotKind::MlaLatent { c_kv_dim: c_kv + 1, k_pe_dim: k_pe, dtype: DType::Bf16 },
                page_tokens,
                sliding_window: None,
            };
            prop_assert_eq!(s1.schema_hash(), s1.schema_hash());
            prop_assert_ne!(s1.schema_hash(), s2.schema_hash());
            prop_assert!(s1.page_bytes().unwrap() > 0);
        }

        #[test]
        fn prop_running_state_offsets_are_aligned_and_disjoint(
            lens in proptest::collection::vec((1usize..4096, 0u32..9), 1..12)
        ) {
            let regions: Vec<RunningStateRegion> = lens
                .iter()
                .enumerate()
                .map(|(i, &(len, pow))| RunningStateRegion {
                    name: format!("r{i}"),
                    byte_len: len,
                    align: 1usize << pow,
                })
                .collect();
            let schema = RunningStateSchema { regions };
            let total = schema.total_bytes().unwrap();
            let mut prev_end = 0usize;
            for reg in &schema.regions {
                let off = schema.region_offset(&reg.name).unwrap();
                prop_assert_eq!(off % reg.align, 0);
                prop_assert!(off >= prev_end);
                prev_end = off + reg.byte_len;
            }
            prop_assert!(total >= prev_end);
        }
    }
}
