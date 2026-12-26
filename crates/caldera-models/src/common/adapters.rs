use crate::ModelError;
use crate::common::{TENSOR_ALIGN, align_up};
use caldera_cuda::{
    Abl4VramHeader, CuDevicePtr, CudaRuntime, CudaRuntimeRef, GpuBuffer, LoraSlotDesc,
};
use caldera_formats::{
    ABL4_MAX_LAYERS, ABL4_MAX_RANK, Abl4File, Abl4Header, Abl4Layer, DenseLoraFile,
    DenseLoraTarget, SafetensorsModel,
};
use caldera_hal::DType;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;
use std::sync::Arc;

pub const ABL4_SLOT_BYTES: usize = 2 << 20;
pub const LORA_TARGET_SLOTS_PER_LAYER: usize = 23;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AblAdapterFormat {
    Abl2,
    Abl3,
    Abl4,
    SafetensorsBlock,
    SafetensorsWriter,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LoadedAblAdapter {
    pub format: AblAdapterFormat,
    pub abl4: Abl4File,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct AdapterIdentityHash(pub [u8; 32]);

impl AdapterIdentityHash {
    pub fn to_hex(&self) -> String {
        let mut s = String::with_capacity(64);
        for b in self.0 {
            s.push_str(&format!("{b:02x}"));
        }
        s
    }
}

pub fn compute_abl4_identity_hash(abl4: Option<&Abl4File>, abl4_scale: f32) -> AdapterIdentityHash {
    let mut h = blake3::Hasher::new();
    h.update(b"caldera.adapter.abl4.v1");
    if let Some(a) = abl4 {
        h.update(&[1u8]);
        h.update(&(a.header.hidden_size as u64).to_le_bytes());
        h.update(&(a.header.num_layers as u64).to_le_bytes());
        h.update(&(a.header.max_rank as u64).to_le_bytes());
        h.update(&abl4_scale.to_bits().to_le_bytes());
        for layer in &a.layers {
            h.update(&(layer.layer_index as u32).to_le_bytes());
            h.update(&(layer.rank as u32).to_le_bytes());
            for &v in &layer.attn_matrix {
                h.update(&v.to_bits().to_le_bytes());
            }
            for &v in &layer.mlp_matrix {
                h.update(&v.to_bits().to_le_bytes());
            }
            for &v in &layer.basis {
                h.update(&v.to_bits().to_le_bytes());
            }
        }
    } else {
        h.update(&[0u8]);
    }
    AdapterIdentityHash(*h.finalize().as_bytes())
}

pub fn compute_lora_identity_hash(
    lora: Option<&DenseLoraFile>,
    lora_scale: f32,
) -> AdapterIdentityHash {
    let mut h = blake3::Hasher::new();
    h.update(b"caldera.adapter.lora.v1");
    if let Some(lf) = lora {
        h.update(&[1u8]);
        h.update(&lora_scale.to_bits().to_le_bytes());
        h.update(&(lf.layers.len() as u64).to_le_bytes());
        for layer in &lf.layers {
            h.update(&(layer.layer_index as u32).to_le_bytes());
            h.update(&(lora_target_slot_offset(layer.target) as u32).to_le_bytes());
            h.update(&(layer.in_features as u32).to_le_bytes());
            h.update(&(layer.out_features as u32).to_le_bytes());
            h.update(&(layer.rank as u32).to_le_bytes());
            h.update(&layer.scale.to_bits().to_le_bytes());
            for &v in &layer.lora_a {
                h.update(&v.to_bits().to_le_bytes());
            }
            for &v in &layer.lora_b {
                h.update(&v.to_bits().to_le_bytes());
            }
        }
    } else {
        h.update(&[0u8]);
    }
    AdapterIdentityHash(*h.finalize().as_bytes())
}

pub fn combine_adapter_identity_hashes(
    abl4_hash: AdapterIdentityHash,
    lora_hash: AdapterIdentityHash,
) -> AdapterIdentityHash {
    let mut h = blake3::Hasher::new();
    h.update(b"caldera.adapter.combined.v1");
    h.update(&abl4_hash.0);
    h.update(&lora_hash.0);
    AdapterIdentityHash(*h.finalize().as_bytes())
}

pub fn compute_adapter_identity_hash(
    abl4: Option<&Abl4File>,
    abl4_scale: f32,
    lora: Option<&DenseLoraFile>,
    lora_scale: f32,
) -> AdapterIdentityHash {
    combine_adapter_identity_hashes(
        compute_abl4_identity_hash(abl4, abl4_scale),
        compute_lora_identity_hash(lora, lora_scale),
    )
}

pub fn lora_target_slot_offset(target: DenseLoraTarget) -> usize {
    match target {
        DenseLoraTarget::AttnQkv => 0,
        DenseLoraTarget::AttnQ => 1,
        DenseLoraTarget::AttnK => 2,
        DenseLoraTarget::AttnV => 3,
        DenseLoraTarget::AttnOut => 4,
        DenseLoraTarget::IdxQ => 5,
        DenseLoraTarget::IdxKw => 6,
        DenseLoraTarget::GdpIn => 7,
        DenseLoraTarget::GdpAb => 8,
        DenseLoraTarget::GdpOut => 9,
        DenseLoraTarget::ShexpUp => 10,
        DenseLoraTarget::ShexpDown => 11,
        DenseLoraTarget::FfnGate => 12,
        DenseLoraTarget::FfnUp => 13,
        DenseLoraTarget::FfnDown => 14,
        DenseLoraTarget::MoeLatDown => 15,
        DenseLoraTarget::MoeLatUp => 16,
        DenseLoraTarget::MtpEhProj => 17,
        DenseLoraTarget::AttnQA => 18,
        DenseLoraTarget::AttnQB => 19,
        DenseLoraTarget::AttnKv => 20,
        DenseLoraTarget::AttnOutB => 21,
        DenseLoraTarget::ShexpGate => 22,
    }
}

pub fn lora_target_name(target: DenseLoraTarget) -> &'static str {
    match target {
        DenseLoraTarget::AttnQkv => "attn_qkv",
        DenseLoraTarget::AttnQ => "attn_q",
        DenseLoraTarget::AttnK => "attn_k",
        DenseLoraTarget::AttnV => "attn_v",
        DenseLoraTarget::AttnOut => "attn_out",
        DenseLoraTarget::IdxQ => "idx_q",
        DenseLoraTarget::IdxKw => "idx_kw",
        DenseLoraTarget::GdpIn => "gdp_in",
        DenseLoraTarget::GdpAb => "gdp_ab",
        DenseLoraTarget::GdpOut => "gdp_out",
        DenseLoraTarget::ShexpUp => "shexp_up",
        DenseLoraTarget::ShexpDown => "shexp_down",
        DenseLoraTarget::FfnGate => "ffn_gate",
        DenseLoraTarget::FfnUp => "ffn_up",
        DenseLoraTarget::FfnDown => "ffn_down",
        DenseLoraTarget::MoeLatDown => "moe_lat_down",
        DenseLoraTarget::MoeLatUp => "moe_lat_up",
        DenseLoraTarget::MtpEhProj => "mtp_eh_proj",
        DenseLoraTarget::AttnQA => "attn_q_a",
        DenseLoraTarget::AttnQB => "attn_q_b",
        DenseLoraTarget::AttnKv => "attn_kv",
        DenseLoraTarget::AttnOutB => "attn_out_b",
        DenseLoraTarget::ShexpGate => "shexp_gate",
    }
}

pub fn lora_slot_index(
    block_count: usize,
    layer_index: usize,
    target: DenseLoraTarget,
) -> Option<u32> {
    if target == DenseLoraTarget::MtpEhProj {
        Some((block_count * LORA_TARGET_SLOTS_PER_LAYER) as u32)
    } else if layer_index < block_count {
        Some((layer_index * LORA_TARGET_SLOTS_PER_LAYER + lora_target_slot_offset(target)) as u32)
    } else {
        None
    }
}

pub fn required_abl4_vram_bytes(abl: &Abl4File) -> usize {
    let h = abl.header.hidden_size;
    let kmax = abl.header.max_rank;
    let nl = abl.header.num_layers;
    let layer_stride = 4 + (2 * kmax * kmax + h * kmax) * 4;
    16 + nl * layer_stride
}

fn encode_abl4_vram_header(hdr: Abl4VramHeader) -> [u8; 16] {
    let mut out = [0u8; 16];
    out[0..4].copy_from_slice(&hdr.hidden_size.to_le_bytes());
    out[4..8].copy_from_slice(&hdr.num_layers.to_le_bytes());
    out[8..12].copy_from_slice(&hdr.max_rank.to_le_bytes());
    out[12..16].copy_from_slice(&hdr.scale.to_le_bytes());
    out
}

fn serialize_abl4_vram_payload(abl: &Abl4File, scale: f32) -> Vec<u8> {
    let h = abl.header.hidden_size;
    let kmax = abl.header.max_rank;
    let nl = abl.header.num_layers;
    let layer_stride = 4 + (2 * kmax * kmax + h * kmax) * 4;
    let total = 16 + nl * layer_stride;
    let mut buf = vec![0u8; total];
    let hdr_bytes = encode_abl4_vram_header(Abl4VramHeader {
        hidden_size: h as u32,
        num_layers: nl as u32,
        max_rank: kmax as u32,
        scale,
    });
    buf[0..16].copy_from_slice(&hdr_bytes);
    for (idx, layer) in abl.layers.iter().enumerate() {
        let base = 16 + idx * layer_stride;
        buf[base..base + 4].copy_from_slice(&(layer.rank as u32).to_le_bytes());
        let mut off = base + 4;
        for &v in &layer.attn_matrix {
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
            off += 4;
        }
        for &v in &layer.mlp_matrix {
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
            off += 4;
        }
        for &v in &layer.basis {
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
            off += 4;
        }
    }
    buf
}

fn read_u32_le<R: Read>(r: &mut R) -> Result<u32, ModelError> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_f32_le<R: Read>(r: &mut R) -> Result<f32, ModelError> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    let v = f32::from_le_bytes(b);
    if !v.is_finite() {
        return Err(ModelError::InvalidConfig(
            "non-finite float in abliteration adapter".into(),
        ));
    }
    Ok(v)
}

fn read_f32_vec<R: Read>(r: &mut R, count: usize) -> Result<Vec<f32>, ModelError> {
    let byte_len = count
        .checked_mul(4)
        .ok_or_else(|| ModelError::InvalidConfig("abliteration buffer size overflow".into()))?;
    let mut raw = vec![0u8; byte_len];
    r.read_exact(&mut raw)?;
    let mut out = Vec::with_capacity(count);
    for &c in raw.as_chunks::<4>().0 {
        let v = f32::from_le_bytes(c);
        if !v.is_finite() {
            return Err(ModelError::InvalidConfig(
                "non-finite float in abliteration adapter".into(),
            ));
        }
        out.push(v);
    }
    Ok(out)
}

fn read_abl2_or_abl3<R: Read>(
    r: &mut R,
    is_v3: bool,
    path: &Path,
) -> Result<LoadedAblAdapter, ModelError> {
    let hidden_size = read_u32_le(r)? as usize;
    let num_layers = read_u32_le(r)? as usize;
    let max_rank = read_u32_le(r)? as usize;
    if hidden_size == 0
        || num_layers == 0
        || num_layers > ABL4_MAX_LAYERS
        || max_rank == 0
        || max_rank > ABL4_MAX_RANK
    {
        return Err(ModelError::InvalidConfig(format!(
            "invalid ABL2/ABL3 header: hidden_size={hidden_size} num_layers={num_layers} max_rank={max_rank}"
        )));
    }
    let mat_elems = max_rank * max_rank;
    let basis_elems = hidden_size * max_rank;
    let mut layers = Vec::with_capacity(num_layers);
    for layer_index in 0..num_layers {
        let rank = read_u32_le(r)? as usize;
        if rank > max_rank {
            return Err(ModelError::InvalidConfig(format!(
                "ABL2/ABL3 layer {layer_index} rank {rank} > max_rank {max_rank}"
            )));
        }
        let s_attn = read_f32_le(r)?;
        let s_mlp = if is_v3 { read_f32_le(r)? } else { s_attn };
        let basis = read_f32_vec(r, basis_elems)?;
        let mut attn_matrix = vec![0.0f32; mat_elems];
        let mut mlp_matrix = vec![0.0f32; mat_elems];
        for j in 0..rank {
            attn_matrix[j * max_rank + j] = s_attn;
            mlp_matrix[j * max_rank + j] = s_mlp;
        }
        layers.push(Abl4Layer {
            layer_index,
            rank,
            hidden_size,
            max_rank,
            attn_matrix,
            mlp_matrix,
            basis,
        });
    }
    Ok(LoadedAblAdapter {
        format: if is_v3 {
            AblAdapterFormat::Abl3
        } else {
            AblAdapterFormat::Abl2
        },
        abl4: Abl4File {
            path: Some(path.to_path_buf()),
            header: Abl4Header {
                hidden_size,
                num_layers,
                max_rank,
            },
            layers,
        },
    })
}

fn decode_st_f32(raw: &[u8], dtype: DType) -> Result<Vec<f32>, ModelError> {
    match dtype {
        DType::F32 => {
            if !raw.len().is_multiple_of(4) {
                return Err(ModelError::ShapeMismatch("misaligned F32 tensor".into()));
            }
            let mut out = Vec::with_capacity(raw.len() / 4);
            for &c in raw.as_chunks::<4>().0 {
                let v = f32::from_le_bytes(c);
                if !v.is_finite() {
                    return Err(ModelError::InvalidConfig(
                        "non-finite float in abliteration safetensors".into(),
                    ));
                }
                out.push(v);
            }
            Ok(out)
        }
        DType::Bf16 => {
            if !raw.len().is_multiple_of(2) {
                return Err(ModelError::ShapeMismatch("misaligned BF16 tensor".into()));
            }
            let mut out = Vec::with_capacity(raw.len() / 2);
            for &c in raw.as_chunks::<2>().0 {
                let v = caldera_cpu::bf16_to_f32(u16::from_le_bytes(c));
                if !v.is_finite() {
                    return Err(ModelError::InvalidConfig(
                        "non-finite bf16 in abliteration safetensors".into(),
                    ));
                }
                out.push(v);
            }
            Ok(out)
        }
        other => Err(ModelError::InvalidConfig(format!(
            "unsupported abliteration safetensors dtype {other:?}"
        ))),
    }
}

fn parse_b_block_key(key: &str) -> Option<usize> {
    let rest = key.strip_prefix("B.")?;
    if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let idx = rest.parse::<usize>().ok()?;
    (idx < ABL4_MAX_LAYERS).then_some(idx)
}

fn parse_v_writer_key(key: &str) -> Option<(usize, usize)> {
    let rest = key.strip_prefix("V.layers.")?;
    let (layer_str, site) = if let Some(s) = rest.strip_suffix(".attn.V") {
        (s, 0usize)
    } else {
        let s = rest.strip_suffix(".mlp.V")?;
        (s, 1usize)
    };
    if layer_str.is_empty() || !layer_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let idx = layer_str.parse::<usize>().ok()?;
    (idx < ABL4_MAX_LAYERS).then_some((idx, site))
}

fn load_abliteration_safetensors(
    path: &Path,
    expected_hidden_size: Option<usize>,
) -> Result<LoadedAblAdapter, ModelError> {
    let st = SafetensorsModel::open(path)?;
    let mut b_keys: Vec<(usize, String)> = Vec::new();
    let mut v_keys: Vec<(usize, usize, String)> = Vec::new();
    for name in st.tensor_names() {
        if let Some(blk) = parse_b_block_key(name) {
            b_keys.push((blk, name.to_string()));
        } else if let Some((layer, site)) = parse_v_writer_key(name) {
            v_keys.push((layer, site, name.to_string()));
        }
    }

    if !b_keys.is_empty() {
        b_keys.sort_by_key(|(b, _)| *b);
        let mut hidden_size = expected_hidden_size.unwrap_or(0);
        let mut max_layer = 0usize;
        let mut max_rank = 0usize;
        let mut parsed: Vec<(usize, usize, Vec<f32>, Vec<f32>)> = Vec::with_capacity(b_keys.len());
        for (blk, key) in &b_keys {
            let entry = st
                .get(key)
                .ok_or_else(|| ModelError::MissingTensor(key.clone()))?;
            let (e, kl) = match entry.desc.shape.as_slice() {
                [e, k] => (*e, *k),
                [e] => (*e, 1),
                other => {
                    return Err(ModelError::ShapeMismatch(format!(
                        "{key} unexpected shape {other:?}"
                    )));
                }
            };
            if hidden_size == 0 {
                hidden_size = e;
            } else if e != hidden_size {
                return Err(ModelError::ShapeMismatch(format!(
                    "{key} hidden_size {e} != {hidden_size}"
                )));
            }
            if kl == 0 || kl > ABL4_MAX_RANK {
                return Err(ModelError::InvalidConfig(format!(
                    "{key} rank {kl} out of bounds"
                )));
            }
            let b_vals = decode_st_f32(&st.read_tensor_bytes(key)?, entry.desc.dtype)?;
            let skey = format!("s.{blk}");
            let mut scales = vec![1.0f32; kl];
            if let Some(se) = st.get(&skey) {
                let sv = decode_st_f32(&st.read_tensor_bytes(&skey)?, se.desc.dtype)?;
                if sv.len() == 1 {
                    scales.fill(sv[0]);
                } else if sv.len() == kl {
                    scales.copy_from_slice(&sv);
                } else {
                    return Err(ModelError::ShapeMismatch(format!(
                        "{skey} len {} != 1 or {kl}",
                        sv.len()
                    )));
                }
            }
            max_layer = max_layer.max(*blk);
            max_rank = max_rank.max(kl);
            parsed.push((*blk, kl, b_vals, scales));
        }
        let num_layers = max_layer + 1;
        let mut layers: Vec<Abl4Layer> = (0..num_layers)
            .map(|layer_index| Abl4Layer {
                layer_index,
                rank: 0,
                hidden_size,
                max_rank,
                attn_matrix: vec![0.0f32; max_rank * max_rank],
                mlp_matrix: vec![0.0f32; max_rank * max_rank],
                basis: vec![0.0f32; hidden_size * max_rank],
            })
            .collect();
        for (blk, kl, b_vals, scales) in parsed {
            let l = &mut layers[blk];
            l.rank = kl;
            for (j, &s_val) in scales.iter().enumerate().take(kl) {
                l.attn_matrix[j * max_rank + j] = s_val;
                l.mlp_matrix[j * max_rank + j] = s_val;
            }
            for i in 0..hidden_size {
                for j in 0..kl {
                    l.basis[i * max_rank + j] = b_vals[i * kl + j];
                }
            }
        }
        return Ok(LoadedAblAdapter {
            format: AblAdapterFormat::SafetensorsBlock,
            abl4: Abl4File {
                path: Some(path.to_path_buf()),
                header: Abl4Header {
                    hidden_size,
                    num_layers,
                    max_rank,
                },
                layers,
            },
        });
    }

    if !v_keys.is_empty() {
        v_keys.sort_by_key(|(l, s, _)| (*l, *s));
        let mut hidden_size = expected_hidden_size.unwrap_or(0);
        let mut max_layer = 0usize;
        type WriterSlot = (usize, Vec<f32>, f32);
        let mut per_layer: std::collections::BTreeMap<usize, [Option<WriterSlot>; 2]> =
            std::collections::BTreeMap::new();
        for (layer, site, key) in &v_keys {
            let entry = st
                .get(key)
                .ok_or_else(|| ModelError::MissingTensor(key.clone()))?;
            let (e, kl) = match entry.desc.shape.as_slice() {
                [e, k] => (*e, *k),
                [e] => (*e, 1),
                other => {
                    return Err(ModelError::ShapeMismatch(format!(
                        "{key} unexpected shape {other:?}"
                    )));
                }
            };
            if hidden_size == 0 {
                hidden_size = e;
            } else if e != hidden_size {
                return Err(ModelError::ShapeMismatch(format!(
                    "{key} hidden_size {e} != {hidden_size}"
                )));
            }
            let v_vals = decode_st_f32(&st.read_tensor_bytes(key)?, entry.desc.dtype)?;
            let skey = format!("{}s", &key[..key.len() - 1]);
            let sl = if let Some(se) = st.get(&skey) {
                let sv = decode_st_f32(&st.read_tensor_bytes(&skey)?, se.desc.dtype)?;
                if sv.len() != 1 {
                    return Err(ModelError::ShapeMismatch(format!(
                        "{skey} expected scalar, got {}",
                        sv.len()
                    )));
                }
                sv[0]
            } else {
                1.0
            };
            max_layer = max_layer.max(*layer);
            per_layer.entry(*layer).or_insert([None, None])[*site] = Some((kl, v_vals, sl));
        }
        let mut max_rank = 0usize;
        for slots in per_layer.values() {
            let ra = slots[0].as_ref().map(|x| x.0).unwrap_or(0);
            let rm = slots[1].as_ref().map(|x| x.0).unwrap_or(0);
            max_rank = max_rank.max(ra + rm);
        }
        if max_rank == 0 || max_rank > ABL4_MAX_RANK {
            return Err(ModelError::InvalidConfig(format!(
                "writer safetensors combined rank {max_rank} exceeds {ABL4_MAX_RANK}"
            )));
        }
        let num_layers = max_layer + 1;
        let mut layers: Vec<Abl4Layer> = (0..num_layers)
            .map(|layer_index| Abl4Layer {
                layer_index,
                rank: 0,
                hidden_size,
                max_rank,
                attn_matrix: vec![0.0f32; max_rank * max_rank],
                mlp_matrix: vec![0.0f32; max_rank * max_rank],
                basis: vec![0.0f32; hidden_size * max_rank],
            })
            .collect();
        for (layer_idx, slots) in per_layer {
            let l = &mut layers[layer_idx];
            let mut col_off = 0usize;
            if let Some((ra, ref va, sa)) = slots[0] {
                for j in 0..ra {
                    l.attn_matrix[(col_off + j) * max_rank + (col_off + j)] = sa;
                }
                for i in 0..hidden_size {
                    for j in 0..ra {
                        l.basis[i * max_rank + col_off + j] = va[i * ra + j];
                    }
                }
                col_off += ra;
            }
            if let Some((rm, ref vm, sm)) = slots[1] {
                for j in 0..rm {
                    l.mlp_matrix[(col_off + j) * max_rank + (col_off + j)] = sm;
                }
                for i in 0..hidden_size {
                    for j in 0..rm {
                        l.basis[i * max_rank + col_off + j] = vm[i * rm + j];
                    }
                }
                col_off += rm;
            }
            l.rank = col_off;
        }
        return Ok(LoadedAblAdapter {
            format: AblAdapterFormat::SafetensorsWriter,
            abl4: Abl4File {
                path: Some(path.to_path_buf()),
                header: Abl4Header {
                    hidden_size,
                    num_layers,
                    max_rank,
                },
                layers,
            },
        });
    }

    Err(ModelError::InvalidConfig(format!(
        "{} contains no B.<block> or V.layers.<L>.<attn|mlp>.V tensors",
        path.display()
    )))
}

pub fn load_abliteration_adapter(
    path: impl AsRef<Path>,
    expected_hidden_size: Option<usize>,
) -> Result<LoadedAblAdapter, ModelError> {
    let path = path.as_ref();
    let f = File::open(path)?;
    let mut r = BufReader::new(f);
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    let loaded = match &magic {
        b"ABL4" => LoadedAblAdapter {
            format: AblAdapterFormat::Abl4,
            abl4: Abl4File::open(path)?,
        },
        b"ABL2" => read_abl2_or_abl3(&mut r, false, path)?,
        b"ABL3" => read_abl2_or_abl3(&mut r, true, path)?,
        _ => load_abliteration_safetensors(path, expected_hidden_size)?,
    };
    if let Some(exp_h) = expected_hidden_size
        && loaded.abl4.header.hidden_size != exp_h
    {
        return Err(ModelError::ShapeMismatch(format!(
            "abliteration adapter hidden_size {} != expected {exp_h}",
            loaded.abl4.header.hidden_size
        )));
    }
    Ok(loaded)
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AdapterKey {
    pub layer_index: usize,
    pub site: String,
}

impl AdapterKey {
    pub fn new(layer_index: usize, site: impl Into<String>) -> Self {
        Self {
            layer_index,
            site: site.into(),
        }
    }

    pub fn global(site: impl Into<String>) -> Self {
        Self {
            layer_index: usize::MAX,
            site: site.into(),
        }
    }

    pub fn from_dense_lora(layer_index: usize, target: DenseLoraTarget) -> Self {
        if target == DenseLoraTarget::MtpEhProj {
            Self::global(lora_target_name(target))
        } else {
            Self::new(layer_index, lora_target_name(target))
        }
    }
}

pub struct AdapterSlot {
    pub slot_id: u32,
    pub weights_buf: GpuBuffer,
    pub desc: LoraSlotDesc,
}

pub struct AdapterSlotMap {
    rt: Arc<CudaRuntime>,
    slots: HashMap<AdapterKey, AdapterSlot>,
    ordered_keys: Vec<AdapterKey>,
    descs_buf: GpuBuffer,
    abl4_buf: GpuBuffer,
    abl4_active: bool,
    lora_active: bool,
    abl4_hash: AdapterIdentityHash,
    lora_hash: AdapterIdentityHash,
    identity_hash: AdapterIdentityHash,
}

impl AdapterSlotMap {
    pub fn new(rt: impl CudaRuntimeRef) -> Self {
        let rt = rt.into_runtime_arc();
        let abl4_hash = compute_abl4_identity_hash(None, 0.0);
        let lora_hash = compute_lora_identity_hash(None, 0.0);
        Self {
            descs_buf: GpuBuffer::empty(&rt),
            abl4_buf: GpuBuffer::empty(&rt),
            rt,
            slots: HashMap::new(),
            ordered_keys: Vec::new(),
            abl4_active: false,
            lora_active: false,
            abl4_hash,
            lora_hash,
            identity_hash: combine_adapter_identity_hashes(abl4_hash, lora_hash),
        }
    }

    pub fn runtime(&self) -> &Arc<CudaRuntime> {
        &self.rt
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    pub fn slot(&self, key: &AdapterKey) -> Option<&AdapterSlot> {
        self.slots.get(key)
    }

    pub fn slot_id(&self, key: &AdapterKey) -> Option<u32> {
        self.slots.get(key).map(|s| s.slot_id)
    }

    pub fn descs_dev_ptr(&self) -> CuDevicePtr {
        self.descs_buf.dev_ptr()
    }

    pub fn desc_count(&self) -> usize {
        self.ordered_keys.len()
    }

    pub fn abl4_dev_ptr(&self) -> CuDevicePtr {
        self.abl4_buf.dev_ptr()
    }

    pub fn abl4_bytes(&self) -> usize {
        self.abl4_buf.len()
    }

    pub fn abl4_active(&self) -> bool {
        self.abl4_active
    }

    pub fn lora_active(&self) -> bool {
        self.lora_active
    }

    pub fn identity_hash(&self) -> AdapterIdentityHash {
        self.identity_hash
    }

    pub fn register_slot(
        &mut self,
        key: AdapterKey,
        initial_weight_bytes: usize,
    ) -> Result<u32, ModelError> {
        if let Some(existing) = self.slots.get(&key) {
            return Ok(existing.slot_id);
        }
        let slot_id = u32::try_from(self.ordered_keys.len())
            .map_err(|_| ModelError::InvalidConfig("AdapterSlotMap slot_id overflow".into()))?;
        let weights_buf = if initial_weight_bytes > 0 {
            GpuBuffer::alloc(&self.rt, initial_weight_bytes)?
        } else {
            GpuBuffer::empty(&self.rt)
        };
        self.ordered_keys.push(key.clone());
        self.slots.insert(
            key,
            AdapterSlot {
                slot_id,
                weights_buf,
                desc: LoraSlotDesc::default(),
            },
        );
        self.sync_descs()?;
        Ok(slot_id)
    }

    fn sync_descs(&mut self) -> Result<(), ModelError> {
        let count = self.ordered_keys.len();
        if count == 0 {
            return Ok(());
        }
        let needed_bytes = count * std::mem::size_of::<LoraSlotDesc>();
        if self.descs_buf.len() < needed_bytes {
            self.descs_buf = GpuBuffer::alloc(&self.rt, needed_bytes.next_power_of_two())?;
        }
        let mut descs = Vec::with_capacity(count);
        let mut any_active = false;
        for key in &self.ordered_keys {
            let slot = self.slots.get(key).expect("ordered_keys invariant");
            if slot.desc.rank > 0 && slot.desc.a_ptr != 0 && slot.desc.b_ptr != 0 {
                any_active = true;
            }
            descs.push(slot.desc);
        }
        self.descs_buf
            .copy_from_slice_async(0, &descs, self.rt.compute_stream)?;
        self.lora_active = any_active;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upload_lora_slot(
        &mut self,
        key: AdapterKey,
        in_features: usize,
        out_features: usize,
        rank: usize,
        scale: f32,
        lora_a: &[f32],
        lora_b: &[f32],
    ) -> Result<u32, ModelError> {
        if lora_a.len() != rank * in_features || lora_b.len() != out_features * rank {
            return Err(ModelError::ShapeMismatch(format!(
                "LoRA slot {:?} shape mismatch: a={} (expected {}), b={} (expected {})",
                key,
                lora_a.len(),
                rank * in_features,
                lora_b.len(),
                out_features * rank
            )));
        }
        let slot_id = self.register_slot(key.clone(), 0)?;
        let a_bytes = lora_a.len() * 4;
        let b_off = align_up(a_bytes, TENSOR_ALIGN);
        let total_bytes = align_up(b_off + lora_b.len() * 4, TENSOR_ALIGN);
        {
            let slot = self.slots.get_mut(&key).expect("registered above");
            if total_bytes == 0 || rank == 0 {
                slot.desc = LoraSlotDesc::default();
            } else {
                if slot.weights_buf.len() < total_bytes {
                    slot.weights_buf = GpuBuffer::alloc(&self.rt, total_bytes)?;
                }
                slot.weights_buf
                    .copy_from_slice_async(0, lora_a, self.rt.compute_stream)?;
                slot.weights_buf
                    .copy_from_slice_async(b_off, lora_b, self.rt.compute_stream)?;
                slot.desc = LoraSlotDesc {
                    a_ptr: slot.weights_buf.dev_ptr(),
                    b_ptr: slot.weights_buf.ptr_at(b_off)?,
                    in_features: in_features as u32,
                    out_features: out_features as u32,
                    rank: rank as u32,
                    scale,
                };
            }
        }
        self.sync_descs()?;
        Ok(slot_id)
    }

    pub fn upload_dense_lora(
        &mut self,
        lora: Option<&DenseLoraFile>,
        scale: f32,
    ) -> Result<(), ModelError> {
        for slot in self.slots.values_mut() {
            slot.desc = LoraSlotDesc::default();
        }
        if let Some(lf) = lora {
            for layer in &lf.layers {
                let key = AdapterKey::from_dense_lora(layer.layer_index, layer.target);
                self.upload_lora_slot(
                    key,
                    layer.in_features,
                    layer.out_features,
                    layer.rank,
                    layer.scale * scale,
                    &layer.lora_a,
                    &layer.lora_b,
                )?;
            }
        }
        self.sync_descs()?;
        self.lora_hash = compute_lora_identity_hash(lora, scale);
        self.identity_hash = combine_adapter_identity_hashes(self.abl4_hash, self.lora_hash);
        Ok(())
    }

    pub fn clear_lora(&mut self) -> Result<(), ModelError> {
        self.upload_dense_lora(None, 0.0)
    }

    pub fn upload_abl4(
        &mut self,
        hidden_size: usize,
        abl: Option<&Abl4File>,
        scale: f32,
    ) -> Result<CuDevicePtr, ModelError> {
        self.rt.bind_current_thread()?;
        let Some(abl) = abl else {
            self.abl4_active = false;
            let hdr_bytes = encode_abl4_vram_header(Abl4VramHeader {
                hidden_size: hidden_size as u32,
                num_layers: 0,
                max_rank: 0,
                scale: 0.0,
            });
            if self.abl4_buf.len() < hdr_bytes.len() {
                self.abl4_buf = GpuBuffer::alloc(&self.rt, hdr_bytes.len())?;
            }
            self.abl4_buf
                .copy_from_slice_async(0, &hdr_bytes, self.rt.compute_stream)?;
            self.abl4_hash = compute_abl4_identity_hash(None, 0.0);
            self.identity_hash = combine_adapter_identity_hashes(self.abl4_hash, self.lora_hash);
            return Ok(self.abl4_buf.dev_ptr());
        };
        if abl.header.hidden_size != hidden_size {
            return Err(ModelError::ShapeMismatch(format!(
                "abl4 hidden_size {} != {hidden_size}",
                abl.header.hidden_size
            )));
        }
        let payload = serialize_abl4_vram_payload(abl, scale);
        if self.abl4_buf.len() < payload.len() {
            self.abl4_buf = GpuBuffer::alloc(&self.rt, align_up(payload.len(), TENSOR_ALIGN))?;
        }
        self.abl4_buf
            .copy_from_slice_async(0, &payload, self.rt.compute_stream)?;
        self.abl4_active = true;
        self.abl4_hash = compute_abl4_identity_hash(Some(abl), scale);
        self.identity_hash = combine_adapter_identity_hashes(self.abl4_hash, self.lora_hash);
        Ok(self.abl4_buf.dev_ptr())
    }

    pub fn clear_abl4(&mut self, hidden_size: usize) -> Result<(), ModelError> {
        let _ = self.upload_abl4(hidden_size, None, 0.0)?;
        Ok(())
    }
}

pub struct RuntimeAdapterSlots {
    rt: Arc<CudaRuntime>,
    abl4_buf: GpuBuffer,
    lora_weights_buf: GpuBuffer,
    lora_descs_buf: GpuBuffer,
    pub abl4_slot: CuDevicePtr,
    pub abl4_slot_bytes: usize,
    pub abl4_active: bool,
    pub lora_weights_slot: CuDevicePtr,
    pub lora_weights_bytes: usize,
    pub lora_descs_slot: CuDevicePtr,
    pub lora_desc_count: usize,
    pub lora_active: bool,
    pub force_adapter_nodes: bool,
    pub abl4_hash: AdapterIdentityHash,
    pub lora_hash: AdapterIdentityHash,
    pub identity_hash: AdapterIdentityHash,
}

impl RuntimeAdapterSlots {
    pub fn alloc(
        rt: impl CudaRuntimeRef,
        block_count: usize,
        hidden_size: usize,
    ) -> Result<Self, ModelError> {
        Self::alloc_with_abl4_bytes(rt, block_count, hidden_size, ABL4_SLOT_BYTES)
    }

    pub fn alloc_with_abl4_bytes(
        rt: impl CudaRuntimeRef,
        block_count: usize,
        hidden_size: usize,
        abl4_slot_bytes: usize,
    ) -> Result<Self, ModelError> {
        let rt = rt.into_runtime_arc();
        let abl4_bytes = abl4_slot_bytes.max(std::mem::size_of::<Abl4VramHeader>());
        let abl4_buf = GpuBuffer::alloc(&rt, abl4_bytes)?;
        let lora_weights_bytes = if hidden_size >= 2048 {
            32 << 20
        } else {
            2 << 20
        };
        let lora_weights_buf = GpuBuffer::alloc(&rt, lora_weights_bytes)?;
        let lora_desc_count = block_count * LORA_TARGET_SLOTS_PER_LAYER + 1;
        let lora_descs_buf =
            GpuBuffer::alloc(&rt, lora_desc_count * std::mem::size_of::<LoraSlotDesc>())?;
        let abl4_hash = compute_abl4_identity_hash(None, 0.0);
        let lora_hash = compute_lora_identity_hash(None, 0.0);
        let abl4_slot = abl4_buf.dev_ptr();
        let lora_weights_slot = lora_weights_buf.dev_ptr();
        let lora_descs_slot = lora_descs_buf.dev_ptr();
        Ok(Self {
            rt,
            abl4_buf,
            lora_weights_buf,
            lora_descs_buf,
            abl4_slot,
            abl4_slot_bytes: abl4_bytes,
            abl4_active: false,
            lora_weights_slot,
            lora_weights_bytes,
            lora_descs_slot,
            lora_desc_count,
            lora_active: false,
            force_adapter_nodes: false,
            abl4_hash,
            lora_hash,
            identity_hash: combine_adapter_identity_hashes(abl4_hash, lora_hash),
        })
    }

    pub fn alloc_abl4_only(
        rt: impl CudaRuntimeRef,
        abl4_slot_bytes: usize,
    ) -> Result<Self, ModelError> {
        let rt = rt.into_runtime_arc();
        let abl4_bytes = abl4_slot_bytes.max(std::mem::size_of::<Abl4VramHeader>());
        let abl4_buf = GpuBuffer::alloc(&rt, abl4_bytes)?;
        let abl4_slot = abl4_buf.dev_ptr();
        let abl4_hash = compute_abl4_identity_hash(None, 0.0);
        let lora_hash = compute_lora_identity_hash(None, 0.0);
        Ok(Self {
            lora_weights_buf: GpuBuffer::empty(&rt),
            lora_descs_buf: GpuBuffer::empty(&rt),
            rt,
            abl4_buf,
            abl4_slot,
            abl4_slot_bytes: abl4_bytes,
            abl4_active: false,
            lora_weights_slot: 0,
            lora_weights_bytes: 0,
            lora_descs_slot: 0,
            lora_desc_count: 0,
            lora_active: false,
            force_adapter_nodes: false,
            abl4_hash,
            lora_hash,
            identity_hash: combine_adapter_identity_hashes(abl4_hash, lora_hash),
        })
    }

    pub fn runtime(&self) -> &Arc<CudaRuntime> {
        &self.rt
    }

    pub fn set_abl4_identity(&mut self, abl: Option<&Abl4File>, scale: f32) {
        self.abl4_hash = compute_abl4_identity_hash(abl, scale);
        self.identity_hash = combine_adapter_identity_hashes(self.abl4_hash, self.lora_hash);
    }

    pub fn set_lora_identity(&mut self, lora: Option<&DenseLoraFile>, scale: f32) {
        self.lora_hash = compute_lora_identity_hash(lora, scale);
        self.identity_hash = combine_adapter_identity_hashes(self.abl4_hash, self.lora_hash);
    }

    pub fn update_abl4(
        &mut self,
        hidden_size: usize,
        abl: Option<&Abl4File>,
        scale: f32,
    ) -> Result<(), ModelError> {
        let rt = Arc::clone(&self.rt);
        self.swap_abl4(&rt, hidden_size, abl, scale)
    }

    pub fn swap_abl4(
        &mut self,
        rt: &CudaRuntime,
        hidden_size: usize,
        abl: Option<&Abl4File>,
        scale: f32,
    ) -> Result<(), ModelError> {
        rt.bind_current_thread()?;
        if self.abl4_slot == 0 {
            return Err(ModelError::InvalidConfig(
                "abl4 slot not allocated".to_string(),
            ));
        }
        let Some(abl) = abl else {
            self.abl4_active = false;
            let hdr_bytes = encode_abl4_vram_header(Abl4VramHeader {
                hidden_size: hidden_size as u32,
                num_layers: 0,
                max_rank: 0,
                scale: 0.0,
            });
            rt.copy_htod_slice_async(self.abl4_slot, &hdr_bytes, rt.compute_stream)?;
            self.set_abl4_identity(None, 0.0);
            return Ok(());
        };
        if abl.header.hidden_size != hidden_size {
            return Err(ModelError::ShapeMismatch(format!(
                "abl4 hidden_size {} != {hidden_size}",
                abl.header.hidden_size
            )));
        }
        let buf = serialize_abl4_vram_payload(abl, scale);
        if buf.len() > self.abl4_slot_bytes {
            if self.force_adapter_nodes {
                return Err(ModelError::InvalidConfig(format!(
                    "abl4 payload {} exceeds graph-pinned slot capacity {}",
                    buf.len(),
                    self.abl4_slot_bytes
                )));
            }
            let grown = align_up(buf.len(), TENSOR_ALIGN);
            self.abl4_buf = GpuBuffer::alloc(&self.rt, grown)?;
            self.abl4_slot = self.abl4_buf.dev_ptr();
            self.abl4_slot_bytes = grown;
        }
        rt.copy_htod_slice_async(self.abl4_slot, &buf, rt.compute_stream)?;
        self.abl4_active = true;
        self.set_abl4_identity(Some(abl), scale);
        Ok(())
    }

    pub fn update_lora(
        &mut self,
        block_count: usize,
        lora: Option<&DenseLoraFile>,
        scale: f32,
    ) -> Result<(), ModelError> {
        let rt = Arc::clone(&self.rt);
        self.swap_lora(&rt, block_count, lora, scale)
    }

    pub fn swap_lora(
        &mut self,
        rt: &CudaRuntime,
        block_count: usize,
        lora: Option<&DenseLoraFile>,
        scale: f32,
    ) -> Result<(), ModelError> {
        rt.bind_current_thread()?;
        if self.lora_descs_slot == 0 || self.lora_desc_count == 0 {
            if lora.is_none() {
                self.lora_active = false;
                self.set_lora_identity(None, 0.0);
                return Ok(());
            }
            return Err(ModelError::InvalidConfig(
                "LoRA slots not allocated".to_string(),
            ));
        }
        let mut descs = vec![LoraSlotDesc::default(); self.lora_desc_count];
        if let Some(lf) = lora {
            let mut weight_buf: Vec<u8> = Vec::new();
            for layer in &lf.layers {
                let Some(slot_idx) = lora_slot_index(block_count, layer.layer_index, layer.target)
                else {
                    continue;
                };
                let a_off = align_up(weight_buf.len(), TENSOR_ALIGN);
                weight_buf.resize(a_off, 0);
                for &v in &layer.lora_a {
                    weight_buf.extend_from_slice(&v.to_le_bytes());
                }
                let b_off = align_up(weight_buf.len(), TENSOR_ALIGN);
                weight_buf.resize(b_off, 0);
                for &v in &layer.lora_b {
                    weight_buf.extend_from_slice(&v.to_le_bytes());
                }
                if weight_buf.len() > self.lora_weights_bytes {
                    if self.force_adapter_nodes {
                        return Err(ModelError::InvalidConfig(format!(
                            "dense LoRA weights {} exceed fixed slot {}",
                            weight_buf.len(),
                            self.lora_weights_bytes
                        )));
                    }
                    let grown = weight_buf.len().next_power_of_two().max(TENSOR_ALIGN);
                    self.lora_weights_buf = GpuBuffer::alloc(&self.rt, grown)?;
                    self.lora_weights_slot = self.lora_weights_buf.dev_ptr();
                    self.lora_weights_bytes = grown;
                    for prev in &mut descs {
                        if prev.rank > 0 {
                            prev.a_ptr = 0;
                            prev.b_ptr = 0;
                        }
                    }
                }
                descs[slot_idx as usize] = LoraSlotDesc {
                    a_ptr: self.lora_weights_slot + a_off as u64,
                    b_ptr: self.lora_weights_slot + b_off as u64,
                    in_features: layer.in_features as u32,
                    out_features: layer.out_features as u32,
                    rank: layer.rank as u32,
                    scale: layer.scale * scale,
                };
            }
            if descs.iter().any(|d| d.rank > 0 && d.a_ptr == 0) {
                weight_buf.clear();
                for layer in &lf.layers {
                    let Some(slot_idx) =
                        lora_slot_index(block_count, layer.layer_index, layer.target)
                    else {
                        continue;
                    };
                    let a_off = align_up(weight_buf.len(), TENSOR_ALIGN);
                    weight_buf.resize(a_off, 0);
                    for &v in &layer.lora_a {
                        weight_buf.extend_from_slice(&v.to_le_bytes());
                    }
                    let b_off = align_up(weight_buf.len(), TENSOR_ALIGN);
                    weight_buf.resize(b_off, 0);
                    for &v in &layer.lora_b {
                        weight_buf.extend_from_slice(&v.to_le_bytes());
                    }
                    descs[slot_idx as usize] = LoraSlotDesc {
                        a_ptr: self.lora_weights_slot + a_off as u64,
                        b_ptr: self.lora_weights_slot + b_off as u64,
                        in_features: layer.in_features as u32,
                        out_features: layer.out_features as u32,
                        rank: layer.rank as u32,
                        scale: layer.scale * scale,
                    };
                }
            }
            if !weight_buf.is_empty() {
                rt.copy_htod_slice_async(self.lora_weights_slot, &weight_buf, rt.compute_stream)?;
            }
        }
        rt.copy_htod_slice_async(self.lora_descs_slot, &descs, rt.compute_stream)?;
        self.lora_active = lora.is_some_and(|lf| !lf.layers.is_empty());
        self.set_lora_identity(lora, scale);
        Ok(())
    }

    pub fn release(&mut self) {
        self.lora_descs_buf = GpuBuffer::empty(&self.rt);
        self.lora_weights_buf = GpuBuffer::empty(&self.rt);
        self.abl4_buf = GpuBuffer::empty(&self.rt);
        self.lora_descs_slot = 0;
        self.lora_weights_slot = 0;
        self.abl4_slot = 0;
        self.lora_active = false;
        self.abl4_active = false;
    }

    pub fn free(&mut self, _rt: &CudaRuntime) {
        self.release();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use caldera_formats::Abl4Site;
    use std::fs;
    use std::io::Cursor;

    #[test]
    fn abl2_and_abl3_convert_to_exact_abl4_projection() {
        let mut abl2_raw = Vec::new();
        abl2_raw.extend_from_slice(&4u32.to_le_bytes());
        abl2_raw.extend_from_slice(&1u32.to_le_bytes());
        abl2_raw.extend_from_slice(&2u32.to_le_bytes());
        abl2_raw.extend_from_slice(&2u32.to_le_bytes());
        abl2_raw.extend_from_slice(&0.5f32.to_le_bytes());
        let basis = [1.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
        for v in basis {
            abl2_raw.extend_from_slice(&v.to_le_bytes());
        }
        let loaded2 =
            read_abl2_or_abl3(&mut Cursor::new(&abl2_raw), false, Path::new("t.abl2")).unwrap();
        assert_eq!(loaded2.format, AblAdapterFormat::Abl2);
        let mut row = [2.0f32, 4.0, 6.0, 8.0];
        loaded2
            .abl4
            .apply_block_inplace(0, Abl4Site::Attn, &mut row, 1.0)
            .unwrap();
        assert!((row[0] - 1.0).abs() < 1e-6);
        assert!((row[1] - 2.0).abs() < 1e-6);
        assert!((row[2] - 6.0).abs() < 1e-6);

        let mut abl3_raw = Vec::new();
        abl3_raw.extend_from_slice(&4u32.to_le_bytes());
        abl3_raw.extend_from_slice(&1u32.to_le_bytes());
        abl3_raw.extend_from_slice(&2u32.to_le_bytes());
        abl3_raw.extend_from_slice(&1u32.to_le_bytes());
        abl3_raw.extend_from_slice(&0.25f32.to_le_bytes());
        abl3_raw.extend_from_slice(&0.75f32.to_le_bytes());
        for v in basis {
            abl3_raw.extend_from_slice(&v.to_le_bytes());
        }
        let loaded3 =
            read_abl2_or_abl3(&mut Cursor::new(&abl3_raw), true, Path::new("t.abl3")).unwrap();
        assert_eq!(loaded3.format, AblAdapterFormat::Abl3);
        let mut row_a = [4.0f32, 4.0, 0.0, 0.0];
        let mut row_m = [4.0f32, 4.0, 0.0, 0.0];
        loaded3
            .abl4
            .apply_block_inplace(0, Abl4Site::Attn, &mut row_a, 1.0)
            .unwrap();
        loaded3
            .abl4
            .apply_block_inplace(0, Abl4Site::Mlp, &mut row_m, 1.0)
            .unwrap();
        assert!((row_a[0] - 3.0).abs() < 1e-6);
        assert!((row_m[0] - 1.0).abs() < 1e-6);
        assert!((row_a[1] - 4.0).abs() < 1e-6);

        let h1 = compute_adapter_identity_hash(Some(&loaded2.abl4), 1.0, None, 0.0);
        let h2 = compute_adapter_identity_hash(Some(&loaded2.abl4), 1.0, None, 0.0);
        let h3 = compute_adapter_identity_hash(Some(&loaded2.abl4), 0.5, None, 0.0);
        assert_eq!(h1, h2);
        assert_ne!(h1, h3);
    }

    #[test]
    fn loads_abliteration_edit_safetensors_when_present() {
        let Some(raw) = std::env::var_os("CALDERA_TEST_MISTRAL5_ABL_ST") else {
            return;
        };
        let p = Path::new(&raw);
        if !p.is_file() {
            return;
        }
        let loaded = load_abliteration_adapter(p, Some(3072)).unwrap();
        assert_eq!(loaded.format, AblAdapterFormat::SafetensorsBlock);
        assert_eq!(loaded.abl4.header.hidden_size, 3072);
        assert!(loaded.abl4.active_layers().contains(&10));
        let h = compute_adapter_identity_hash(Some(&loaded.abl4), 1.0, None, 0.0);
        assert_eq!(h.to_hex().len(), 64);
    }

    #[test]
    fn separate_abl4_and_lora_hashes_never_clobber_each_other() {
        use caldera_formats::{DenseLoraLayer, DenseLoraTarget};
        let abl = Abl4File {
            path: None,
            header: Abl4Header {
                hidden_size: 4,
                num_layers: 1,
                max_rank: 1,
            },
            layers: vec![Abl4Layer {
                layer_index: 0,
                rank: 1,
                hidden_size: 4,
                max_rank: 1,
                attn_matrix: vec![1.0],
                mlp_matrix: vec![0.5],
                basis: vec![1.0, 0.0, 0.0, 0.0],
            }],
        };
        let lora = DenseLoraFile {
            path: None,
            rank: 1,
            alpha: 1.0,
            layers: vec![DenseLoraLayer {
                layer_index: 0,
                target: DenseLoraTarget::FfnGate,
                in_features: 4,
                out_features: 4,
                rank: 1,
                alpha: 1.0,
                scale: 1.0,
                lora_a: vec![0.25; 4],
                lora_b: vec![0.5; 4],
            }],
        };
        let both = compute_adapter_identity_hash(Some(&abl), 0.75, Some(&lora), 1.25);
        let abl_only = compute_adapter_identity_hash(Some(&abl), 0.75, None, 0.0);
        let lora_only = compute_adapter_identity_hash(None, 0.0, Some(&lora), 1.25);
        let none_both = compute_adapter_identity_hash(None, 0.0, None, 0.0);
        let mut a_h = compute_abl4_identity_hash(None, 0.0);
        let mut l_h = compute_lora_identity_hash(None, 0.0);
        assert_eq!(combine_adapter_identity_hashes(a_h, l_h), none_both);
        a_h = compute_abl4_identity_hash(Some(&abl), 0.75);
        assert_eq!(combine_adapter_identity_hashes(a_h, l_h), abl_only);
        l_h = compute_lora_identity_hash(Some(&lora), 1.25);
        assert_eq!(combine_adapter_identity_hashes(a_h, l_h), both);
        a_h = compute_abl4_identity_hash(None, 0.0);
        assert_eq!(combine_adapter_identity_hashes(a_h, l_h), lora_only);
    }

    #[test]
    fn loads_synthetic_abl2_file_from_disk() {
        let dir = std::env::temp_dir().join(format!("caldera_abl2_test_{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let path = dir.join("test.abl2");
        let mut raw = Vec::new();
        raw.extend_from_slice(b"ABL2");
        raw.extend_from_slice(&2u32.to_le_bytes());
        raw.extend_from_slice(&1u32.to_le_bytes());
        raw.extend_from_slice(&1u32.to_le_bytes());
        raw.extend_from_slice(&1u32.to_le_bytes());
        raw.extend_from_slice(&1.0f32.to_le_bytes());
        raw.extend_from_slice(&1.0f32.to_le_bytes());
        raw.extend_from_slice(&0.0f32.to_le_bytes());
        fs::write(&path, &raw).unwrap();
        let loaded = load_abliteration_adapter(&path, Some(2)).unwrap();
        assert_eq!(loaded.format, AblAdapterFormat::Abl2);
        let _ = fs::remove_dir_all(&dir);
    }
}
