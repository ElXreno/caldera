use crate::ModelError;
use crate::common::{TENSOR_ALIGN, align_up};
use caldera_cuda::{Abl4VramHeader, CuDevicePtr, CudaRuntime, LoraSlotDesc};
use caldera_formats::{
    ABL4_MAX_LAYERS, ABL4_MAX_RANK, Abl4File, Abl4Header, Abl4Layer, DenseLoraFile,
    DenseLoraTarget, SafetensorsModel,
};
use caldera_hal::DType;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

pub const ABL4_SLOT_BYTES: usize = 2 << 20;
pub const LORA_TARGET_SLOTS_PER_LAYER: usize = 18;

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

pub struct RuntimeAdapterSlots {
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
        rt: &CudaRuntime,
        block_count: usize,
        hidden_size: usize,
    ) -> Result<Self, ModelError> {
        Self::alloc_with_abl4_bytes(rt, block_count, hidden_size, ABL4_SLOT_BYTES)
    }

    pub fn alloc_with_abl4_bytes(
        rt: &CudaRuntime,
        block_count: usize,
        hidden_size: usize,
        abl4_slot_bytes: usize,
    ) -> Result<Self, ModelError> {
        let abl4_bytes = abl4_slot_bytes.max(std::mem::size_of::<Abl4VramHeader>());
        let abl4_slot = rt.alloc_bytes(abl4_bytes)?;
        let lora_weights_bytes = if hidden_size >= 2048 {
            32 << 20
        } else {
            2 << 20
        };
        let lora_weights_slot = match rt.alloc_bytes(lora_weights_bytes) {
            Ok(p) => p,
            Err(e) => {
                let _ = rt.free_bytes(abl4_slot);
                return Err(ModelError::Cuda(e));
            }
        };
        let lora_desc_count = block_count * LORA_TARGET_SLOTS_PER_LAYER + 1;
        let lora_descs_slot =
            match rt.alloc_bytes(lora_desc_count * std::mem::size_of::<LoraSlotDesc>()) {
                Ok(p) => p,
                Err(e) => {
                    let _ = rt.free_bytes(lora_weights_slot);
                    let _ = rt.free_bytes(abl4_slot);
                    return Err(ModelError::Cuda(e));
                }
            };
        let abl4_hash = compute_abl4_identity_hash(None, 0.0);
        let lora_hash = compute_lora_identity_hash(None, 0.0);
        Ok(Self {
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

    pub fn alloc_abl4_only(rt: &CudaRuntime, abl4_slot_bytes: usize) -> Result<Self, ModelError> {
        let abl4_bytes = abl4_slot_bytes.max(std::mem::size_of::<Abl4VramHeader>());
        let abl4_slot = rt.alloc_bytes(abl4_bytes)?;
        let abl4_hash = compute_abl4_identity_hash(None, 0.0);
        let lora_hash = compute_lora_identity_hash(None, 0.0);
        Ok(Self {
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

    pub fn set_abl4_identity(&mut self, abl: Option<&Abl4File>, scale: f32) {
        self.abl4_hash = compute_abl4_identity_hash(abl, scale);
        self.identity_hash = combine_adapter_identity_hashes(self.abl4_hash, self.lora_hash);
    }

    pub fn set_lora_identity(&mut self, lora: Option<&DenseLoraFile>, scale: f32) {
        self.lora_hash = compute_lora_identity_hash(lora, scale);
        self.identity_hash = combine_adapter_identity_hashes(self.abl4_hash, self.lora_hash);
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
            let hdr = Abl4VramHeader {
                hidden_size: hidden_size as u32,
                num_layers: 0,
                max_rank: 0,
                scale: 0.0,
            };
            let bytes = unsafe {
                std::slice::from_raw_parts(
                    &hdr as *const Abl4VramHeader as *const u8,
                    std::mem::size_of::<Abl4VramHeader>(),
                )
            };
            rt.copy_htod_async(self.abl4_slot, bytes, rt.compute_stream)?;
            self.set_abl4_identity(None, 0.0);
            return Ok(());
        };
        if abl.header.hidden_size != hidden_size {
            return Err(ModelError::ShapeMismatch(format!(
                "abl4 hidden_size {} != {hidden_size}",
                abl.header.hidden_size
            )));
        }
        let h = abl.header.hidden_size;
        let kmax = abl.header.max_rank;
        let nl = abl.header.num_layers;
        let layer_stride = 4 + (2 * kmax * kmax + h * kmax) * 4;
        let total = 16 + nl * layer_stride;
        if total > self.abl4_slot_bytes {
            return Err(ModelError::InvalidConfig(format!(
                "abl4 payload {total} exceeds slot capacity {}",
                self.abl4_slot_bytes
            )));
        }
        let mut buf = vec![0u8; total];
        let hdr = Abl4VramHeader {
            hidden_size: h as u32,
            num_layers: nl as u32,
            max_rank: kmax as u32,
            scale,
        };
        unsafe {
            std::ptr::copy_nonoverlapping(
                &hdr as *const Abl4VramHeader as *const u8,
                buf.as_mut_ptr(),
                16,
            );
        }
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
        rt.copy_htod_async(self.abl4_slot, &buf, rt.compute_stream)?;
        self.abl4_active = true;
        self.set_abl4_identity(Some(abl), scale);
        Ok(())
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
                    return Err(ModelError::InvalidConfig(format!(
                        "dense LoRA weights {} exceed fixed slot {}",
                        weight_buf.len(),
                        self.lora_weights_bytes
                    )));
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
            if !weight_buf.is_empty() {
                rt.copy_htod_async(self.lora_weights_slot, &weight_buf, rt.compute_stream)?;
            }
        }
        let desc_bytes = unsafe {
            std::slice::from_raw_parts(
                descs.as_ptr() as *const u8,
                descs.len() * std::mem::size_of::<LoraSlotDesc>(),
            )
        };
        rt.copy_htod_async(self.lora_descs_slot, desc_bytes, rt.compute_stream)?;
        self.lora_active = lora.is_some_and(|lf| !lf.layers.is_empty());
        self.set_lora_identity(lora, scale);
        Ok(())
    }

    pub fn free(&self, rt: &CudaRuntime) {
        if self.lora_descs_slot != 0 {
            let _ = rt.free_bytes(self.lora_descs_slot);
        }
        if self.lora_weights_slot != 0 {
            let _ = rt.free_bytes(self.lora_weights_slot);
        }
        if self.abl4_slot != 0 {
            let _ = rt.free_bytes(self.abl4_slot);
        }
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
