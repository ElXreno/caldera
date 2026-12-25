use crate::{FormatError, SafetensorsFile};
use caldera_hal::DType;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum DenseLoraTarget {
    AttnQkv,
    AttnQ,
    AttnK,
    AttnV,
    AttnOut,
    IdxQ,
    IdxKw,
    GdpIn,
    GdpAb,
    GdpOut,
    ShexpUp,
    ShexpDown,
    FfnGate,
    FfnUp,
    FfnDown,
    MoeLatDown,
    MoeLatUp,
    MtpEhProj,
}

impl DenseLoraTarget {
    pub fn from_projection_str(s: &str) -> Option<Self> {
        match s {
            "attn_qkv" => Some(Self::AttnQkv),
            "q_proj" | "attn_q" => Some(Self::AttnQ),
            "k_proj" | "attn_k" => Some(Self::AttnK),
            "v_proj" | "attn_v" => Some(Self::AttnV),
            "o_proj" | "attn_out" | "attn_output" => Some(Self::AttnOut),
            "idx_q" => Some(Self::IdxQ),
            "idx_kw" => Some(Self::IdxKw),
            "gdp_in" | "in_proj" | "in_proj_qkvz" => Some(Self::GdpIn),
            "gdp_ab" | "in_proj_ba" => Some(Self::GdpAb),
            "gdp_out" | "out_proj" => Some(Self::GdpOut),
            "shexp_up" => Some(Self::ShexpUp),
            "shexp_down" => Some(Self::ShexpDown),
            "ffn_gate" | "gate_proj" | "w1" => Some(Self::FfnGate),
            "ffn_up" | "up_proj" | "w3" => Some(Self::FfnUp),
            "ffn_down" | "down_proj" | "w2" => Some(Self::FfnDown),
            "moe_lat_down" => Some(Self::MoeLatDown),
            "moe_lat_up" => Some(Self::MoeLatUp),
            "eh_proj" => Some(Self::MtpEhProj),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct DenseLoraLayer {
    pub layer_index: usize,
    pub target: DenseLoraTarget,
    pub in_features: usize,
    pub out_features: usize,
    pub rank: usize,
    pub alpha: f32,
    pub scale: f32,
    pub lora_a: Vec<f32>,
    pub lora_b: Vec<f32>,
}

impl DenseLoraLayer {
    pub fn byte_len_f32(&self) -> usize {
        (self.lora_a.len() + self.lora_b.len()) * 4
    }

    pub fn apply_row(
        &self,
        input: &[f32],
        output: &mut [f32],
        extra_scale: f32,
    ) -> Result<(), FormatError> {
        if input.len() != self.in_features {
            return Err(FormatError::Invalid(format!(
                "LoRA input len {} != in_features {}",
                input.len(),
                self.in_features
            )));
        }
        if output.len() != self.out_features {
            return Err(FormatError::Invalid(format!(
                "LoRA output len {} != out_features {}",
                output.len(),
                self.out_features
            )));
        }
        if self.rank == 0 || self.scale == 0.0 || extra_scale == 0.0 {
            return Ok(());
        }
        let s = self.scale * extra_scale;
        let mut hidden = vec![0.0f32; self.rank];
        for (r, h) in hidden.iter_mut().enumerate() {
            let row = &self.lora_a[r * self.in_features..(r + 1) * self.in_features];
            let mut acc = 0.0f64;
            for (&a, &x) in row.iter().zip(input.iter()) {
                acc += (a as f64) * (x as f64);
            }
            *h = acc as f32;
        }
        for (n, out) in output.iter_mut().enumerate() {
            let row = &self.lora_b[n * self.rank..(n + 1) * self.rank];
            let mut acc = 0.0f64;
            for (&b, &h) in row.iter().zip(hidden.iter()) {
                acc += (b as f64) * (h as f64);
            }
            *out += (acc as f32) * s;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct DenseLoraFile {
    pub path: Option<PathBuf>,
    pub rank: usize,
    pub alpha: f32,
    pub layers: Vec<DenseLoraLayer>,
}

enum LoraTensorRole {
    A,
    B,
    Alpha,
}

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x03ff) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = 127i32 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        return f32::from_bits(sign | ((e as u32) << 23) | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7f80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

fn decode_f32_tensor(
    st: &SafetensorsFile,
    name: &str,
    dtype: DType,
) -> Result<Vec<f32>, FormatError> {
    let raw = st.read_tensor_bytes(name)?;
    let vals: Vec<f32> = match dtype {
        DType::F32 => raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect(),
        DType::Bf16 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| bf16_to_f32(u16::from_le_bytes(c)))
            .collect(),
        DType::F16 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f16_to_f32(u16::from_le_bytes(c)))
            .collect(),
        other => {
            return Err(FormatError::UnsupportedDType(format!(
                "dense LoRA tensor {name} has unsupported dtype {other:?}"
            )));
        }
    };
    if vals.iter().any(|v| !v.is_finite()) {
        return Err(FormatError::Invalid(format!(
            "non-finite weight in dense LoRA tensor {name}"
        )));
    }
    Ok(vals)
}

fn is_routed_expert_segment(seg: &str) -> bool {
    if seg == "shared_expert" || seg == "shared_experts" {
        return false;
    }
    matches!(
        seg,
        "experts"
            | "expert"
            | "block_sparse_moe"
            | "moe_experts"
            | "routed_experts"
            | "routed_expert"
    ) || seg.starts_with("experts_")
        || seg.starts_with("expert_")
}

fn parse_lora_key(
    name: &str,
) -> Result<(usize, DenseLoraTarget, LoraTensorRole, String), FormatError> {
    if name.contains("block_sparse_moe")
        || name.contains("moe_experts")
        || name.contains("routed_experts")
        || name.contains(".experts.")
        || name.contains(".expert.")
        || name.contains("experts_")
        || name.contains("expert_")
    {
        return Err(FormatError::Invalid(format!(
            "dense LoRA only; routed expert LoRA is unsupported ({name})"
        )));
    }
    let parts: Vec<&str> = name.split('.').collect();
    let role_pos = parts
        .iter()
        .position(|&p| p == "lora_A" || p == "lora_B" || p == "alpha")
        .ok_or_else(|| FormatError::Invalid(format!("unrecognized LoRA tensor key: {name}")))?;
    if parts[..role_pos]
        .iter()
        .any(|&p| is_routed_expert_segment(p))
    {
        return Err(FormatError::Invalid(format!(
            "dense LoRA only; routed expert LoRA is unsupported ({name})"
        )));
    }
    let role = match parts[role_pos] {
        "lora_A" => LoraTensorRole::A,
        "lora_B" => LoraTensorRole::B,
        "alpha" => LoraTensorRole::Alpha,
        _ => unreachable!(),
    };
    if role_pos == 0 {
        return Err(FormatError::Invalid(format!(
            "missing projection in LoRA key: {name}"
        )));
    }
    let prefix = parts[..role_pos].join(".");
    let proj_raw = parts[role_pos - 1];
    let parent_raw = if role_pos >= 2 {
        parts[role_pos - 2]
    } else {
        ""
    };
    if parent_raw.parse::<usize>().is_ok()
        && (role_pos < 3 || !matches!(parts[role_pos - 3], "layers" | "blk" | "h"))
    {
        return Err(FormatError::Invalid(format!(
            "dense LoRA only; indexed expert LoRA is unsupported ({name})"
        )));
    }

    let target = if parent_raw == "shared_expert" || parent_raw == "shared_experts" {
        match proj_raw {
            "up_proj" => Some(DenseLoraTarget::ShexpUp),
            "down_proj" => Some(DenseLoraTarget::ShexpDown),
            _ => None,
        }
    } else if parent_raw == "mtp" && proj_raw == "eh_proj" {
        Some(DenseLoraTarget::MtpEhProj)
    } else {
        DenseLoraTarget::from_projection_str(proj_raw)
    }
    .ok_or_else(|| FormatError::Invalid(format!("unsupported dense LoRA target in {name}")))?;

    let mut layer_index = None;
    for w in parts[..role_pos].windows(2) {
        if (w[0] == "layers" || w[0] == "blk" || w[0] == "h")
            && let Ok(idx) = w[1].parse::<usize>()
        {
            layer_index = Some(idx);
            break;
        }
    }
    let layer_index = match layer_index {
        Some(idx) => idx,
        None if target == DenseLoraTarget::MtpEhProj => 0,
        None => {
            return Err(FormatError::Invalid(format!(
                "missing layer index in LoRA key: {name}"
            )));
        }
    };

    Ok((layer_index, target, role, prefix))
}

fn read_adapter_config_alpha_rank(dir: &Path) -> Result<(Option<f32>, Option<usize>), FormatError> {
    let cfg_path = dir.join("adapter_config.json");
    if !cfg_path.is_file() {
        return Ok((None, None));
    }
    let raw = fs::read_to_string(&cfg_path)?;
    let val: Value = serde_json::from_str(&raw)?;
    let alpha = val
        .get("lora_alpha")
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite())
        .map(|v| v as f32);
    let rank = val
        .get("r")
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok());
    Ok((alpha, rank))
}

impl DenseLoraFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, FormatError> {
        let p = path.as_ref();
        let meta = fs::metadata(p)?;
        let (st_path, cfg_dir) = if meta.is_dir() {
            let candidate = p.join("adapter_model.safetensors");
            if candidate.is_file() {
                (candidate, p.to_path_buf())
            } else {
                let mut found = None;
                for entry in fs::read_dir(p)? {
                    let ep = entry?.path();
                    if ep.is_file()
                        && ep.extension().and_then(|e| e.to_str()) == Some("safetensors")
                    {
                        found = Some(ep);
                        break;
                    }
                }
                let stp = found.ok_or_else(|| {
                    FormatError::Invalid(format!("no safetensors LoRA found in {}", p.display()))
                })?;
                (stp, p.to_path_buf())
            }
        } else {
            let dir = p
                .parent()
                .map(Path::to_path_buf)
                .unwrap_or_else(|| PathBuf::from("."));
            (p.to_path_buf(), dir)
        };

        let (cfg_alpha, cfg_rank) = read_adapter_config_alpha_rank(&cfg_dir)?;
        let st = SafetensorsFile::open(&st_path)?;
        let mut lora = Self::from_safetensors(&st, cfg_alpha)?;
        lora.path = Some(st_path);
        if let Some(expected_r) = cfg_rank
            && lora.rank > expected_r
        {
            return Err(FormatError::Invalid(format!(
                "LoRA tensor rank {} exceeds adapter_config r={expected_r}",
                lora.rank
            )));
        }
        Ok(lora)
    }

    pub fn from_safetensors(
        st: &SafetensorsFile,
        default_alpha: Option<f32>,
    ) -> Result<Self, FormatError> {
        let meta_alpha = default_alpha.or_else(|| {
            st.metadata
                .get("lora_alpha")
                .or_else(|| st.metadata.get("alpha"))
                .and_then(|s| s.parse::<f32>().ok())
                .filter(|v| v.is_finite())
        });

        struct PairSlot {
            layer_index: usize,
            target: DenseLoraTarget,
            a_name: Option<String>,
            b_name: Option<String>,
            alpha: Option<f32>,
        }

        let mut slots: BTreeMap<String, PairSlot> = BTreeMap::new();
        for (name, desc) in &st.tensors {
            let (layer_index, target, role, prefix) = parse_lora_key(name)?;
            let slot = slots.entry(prefix).or_insert_with(|| PairSlot {
                layer_index,
                target,
                a_name: None,
                b_name: None,
                alpha: None,
            });
            match role {
                LoraTensorRole::A => {
                    if slot.a_name.is_some() {
                        return Err(FormatError::Invalid(format!("duplicate lora_A for {name}")));
                    }
                    slot.a_name = Some(name.clone());
                }
                LoraTensorRole::B => {
                    if slot.b_name.is_some() {
                        return Err(FormatError::Invalid(format!("duplicate lora_B for {name}")));
                    }
                    slot.b_name = Some(name.clone());
                }
                LoraTensorRole::Alpha => {
                    if !desc.shape.is_empty() && desc.shape != [1] {
                        return Err(FormatError::Invalid(format!(
                            "LoRA alpha tensor {name} must be scalar"
                        )));
                    }
                    let vals = decode_f32_tensor(st, name, desc.dtype)?;
                    slot.alpha = vals.first().copied();
                }
            }
        }

        if slots.is_empty() {
            return Err(FormatError::Invalid(
                "no dense LoRA tensors found in safetensors".into(),
            ));
        }

        let mut layers = Vec::with_capacity(slots.len());
        let mut seen_targets: BTreeSet<(usize, DenseLoraTarget)> = BTreeSet::new();
        let mut max_rank = 0usize;
        let mut first_alpha: Option<f32> = meta_alpha;

        for (prefix, slot) in slots {
            if !seen_targets.insert((slot.layer_index, slot.target)) {
                return Err(FormatError::Invalid(format!(
                    "duplicate dense LoRA target {:?} at layer {} ({prefix})",
                    slot.target, slot.layer_index
                )));
            }
            let a_name = slot.a_name.ok_or_else(|| {
                FormatError::Invalid(format!("missing lora_A for LoRA prefix {prefix}"))
            })?;
            let b_name = slot.b_name.ok_or_else(|| {
                FormatError::Invalid(format!("missing lora_B for LoRA prefix {prefix}"))
            })?;
            let a_desc = &st.tensors[&a_name];
            let b_desc = &st.tensors[&b_name];
            if a_desc.shape.len() != 2 || b_desc.shape.len() != 2 {
                return Err(FormatError::Invalid(format!(
                    "LoRA tensors for {prefix} must be 2D"
                )));
            }
            let rank_a = a_desc.shape[0];
            let in_features = a_desc.shape[1];
            let out_features = b_desc.shape[0];
            let rank_b = b_desc.shape[1];
            if rank_a == 0 || rank_a != rank_b || in_features == 0 || out_features == 0 {
                return Err(FormatError::Invalid(format!(
                    "LoRA shape mismatch for {prefix}: A={:?}, B={:?}",
                    a_desc.shape, b_desc.shape
                )));
            }

            let lora_a = decode_f32_tensor(st, &a_name, a_desc.dtype)?;
            let lora_b = decode_f32_tensor(st, &b_name, b_desc.dtype)?;
            let alpha = slot.alpha.or(meta_alpha).unwrap_or(rank_a as f32);
            let scale = alpha / (rank_a as f32);
            if first_alpha.is_none() {
                first_alpha = Some(alpha);
            }
            max_rank = max_rank.max(rank_a);
            layers.push(DenseLoraLayer {
                layer_index: slot.layer_index,
                target: slot.target,
                in_features,
                out_features,
                rank: rank_a,
                alpha,
                scale,
                lora_a,
                lora_b,
            });
        }

        layers.sort_by_key(|l| (l.layer_index, l.target));
        Ok(Self {
            path: Some(st.path.clone()),
            rank: max_rank,
            alpha: first_alpha.unwrap_or(max_rank as f32),
            layers,
        })
    }

    pub fn layer(&self, layer_index: usize, target: DenseLoraTarget) -> Option<&DenseLoraLayer> {
        self.layers
            .iter()
            .find(|l| l.layer_index == layer_index && l.target == target)
    }

    pub fn layers_for_block(&self, layer_index: usize) -> impl Iterator<Item = &DenseLoraLayer> {
        self.layers
            .iter()
            .filter(move |l| l.layer_index == layer_index)
    }

    pub fn total_f32_bytes(&self) -> usize {
        self.layers.iter().map(DenseLoraLayer::byte_len_f32).sum()
    }

    pub fn fits_vram_slot(&self, slot_bytes: usize, max_rank: usize) -> bool {
        self.rank <= max_rank && self.total_f32_bytes() <= slot_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_st_bytes(
        metadata: BTreeMap<String, String>,
        entries: &[(&str, &str, &[usize], &[u8])],
    ) -> Vec<u8> {
        let mut header_obj = serde_json::Map::new();
        if !metadata.is_empty() {
            let mut m = serde_json::Map::new();
            for (k, v) in metadata {
                m.insert(k, Value::String(v));
            }
            header_obj.insert("__metadata__".into(), Value::Object(m));
        }
        let mut payload = Vec::new();
        for &(name, dtype, shape, data) in entries {
            let start = payload.len() as u64;
            payload.extend_from_slice(data);
            let end = payload.len() as u64;
            header_obj.insert(
                name.into(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let hdr = serde_json::to_vec(&Value::Object(header_obj)).unwrap();
        let mut out = Vec::with_capacity(8 + hdr.len() + payload.len());
        out.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        out.extend_from_slice(&hdr);
        out.extend_from_slice(&payload);
        out
    }

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            let b = (v.to_bits() >> 16) as u16;
            out.extend_from_slice(&b.to_le_bytes());
        }
        out
    }

    #[test]
    fn parses_dense_lora_targets_and_math() {
        let dir = std::env::temp_dir().join("caldera_dense_lora_test");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let cfg = serde_json::json!({
            "r": 2,
            "lora_alpha": 4.0,
            "target_modules": ["gdp_in", "attn_qkv", "shexp_up"]
        });
        fs::write(
            dir.join("adapter_config.json"),
            serde_json::to_vec(&cfg).unwrap(),
        )
        .unwrap();

        let a_gdp = f32_bytes(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
        let b_gdp = f32_bytes(&[2.0, 0.0, 0.0, 3.0]);
        let a_sh = bf16_bytes(&[0.5, 1.5, -1.0, 2.0]);
        let b_sh = bf16_bytes(&[1.0, 2.0, 3.0, 4.0]);
        let a_attn = f32_bytes(&[1.0, 2.0, 3.0]);
        let b_attn = f32_bytes(&[0.5, 1.5]);

        let st_bytes = build_st_bytes(
            BTreeMap::new(),
            &[
                ("blk.0.gdp_in.lora_A.weight", "F32", &[2, 3], &a_gdp),
                ("blk.0.gdp_in.lora_B.weight", "F32", &[2, 2], &b_gdp),
                (
                    "base_model.model.layers.5.shared_expert.up_proj.lora_A.default.weight",
                    "BF16",
                    &[2, 2],
                    &a_sh,
                ),
                (
                    "base_model.model.layers.5.shared_expert.up_proj.lora_B.default.weight",
                    "BF16",
                    &[2, 2],
                    &b_sh,
                ),
                (
                    "model.layers.12.self_attn.q_proj.lora_A.weight",
                    "F32",
                    &[1, 3],
                    &a_attn,
                ),
                (
                    "model.layers.12.self_attn.q_proj.lora_B.weight",
                    "F32",
                    &[2, 1],
                    &b_attn,
                ),
            ],
        );
        fs::write(dir.join("adapter_model.safetensors"), &st_bytes).unwrap();

        let lora = DenseLoraFile::open(&dir).unwrap();
        assert_eq!(lora.rank, 2);
        assert_eq!(lora.alpha, 4.0);
        assert_eq!(lora.layers.len(), 3);
        assert!(lora.fits_vram_slot(25 << 20, 32));
        assert!(!lora.fits_vram_slot(25 << 20, 1));

        let gdp = lora.layer(0, DenseLoraTarget::GdpIn).unwrap();
        assert_eq!(gdp.scale, 2.0);
        let mut out = vec![1.0f32, -1.0];
        gdp.apply_row(&[3.0, 5.0, 7.0], &mut out, 0.5).unwrap();
        assert!((out[0] - 7.0).abs() < 1e-6);
        assert!((out[1] - 14.0).abs() < 1e-6);

        let sh = lora.layer(5, DenseLoraTarget::ShexpUp).unwrap();
        assert_eq!(sh.rank, 2);
        assert_eq!(lora.layer(12, DenseLoraTarget::AttnQ).unwrap().scale, 4.0);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_routed_expert_lora_and_rank_mismatch() {
        let dir = std::env::temp_dir().join("caldera_dense_lora_err_test");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let bad_expert = build_st_bytes(
            BTreeMap::new(),
            &[
                (
                    "blk.5.experts.0.up.lora_A.weight",
                    "F32",
                    &[2, 4],
                    &f32_bytes(&[0.0; 8]),
                ),
                (
                    "blk.5.experts.0.up.lora_B.weight",
                    "F32",
                    &[4, 2],
                    &f32_bytes(&[0.0; 8]),
                ),
            ],
        );
        let p1 = dir.join("expert.safetensors");
        fs::write(&p1, &bad_expert).unwrap();
        assert!(DenseLoraFile::open(&p1).is_err());

        let bad_rank = build_st_bytes(
            BTreeMap::new(),
            &[
                (
                    "blk.0.gdp_out.lora_A.weight",
                    "F32",
                    &[2, 4],
                    &f32_bytes(&[0.0; 8]),
                ),
                (
                    "blk.0.gdp_out.lora_B.weight",
                    "F32",
                    &[4, 3],
                    &f32_bytes(&[0.0; 12]),
                ),
            ],
        );
        let p2 = dir.join("mismatch.safetensors");
        fs::write(&p2, &bad_rank).unwrap();
        assert!(DenseLoraFile::open(&p2).is_err());

        for bad_prefix in [
            "model.layers.5.block_sparse_moe.0.w1",
            "model.layers.5.mlp.experts_0.up_proj",
            "blk.5.expert.0.w1",
            "model.layers.5.mlp.0.w1",
            "model.layers.5.moe_experts.up_proj",
            "model.layers.5.routed_experts.down_proj",
        ] {
            let st = build_st_bytes(
                BTreeMap::new(),
                &[
                    (
                        &format!("{bad_prefix}.lora_A.weight"),
                        "F32",
                        &[2, 4],
                        &f32_bytes(&[0.0; 8]),
                    ),
                    (
                        &format!("{bad_prefix}.lora_B.weight"),
                        "F32",
                        &[4, 2],
                        &f32_bytes(&[0.0; 8]),
                    ),
                ],
            );
            let p = dir.join("routed_variant.safetensors");
            fs::write(&p, &st).unwrap();
            assert!(
                DenseLoraFile::open(&p).is_err(),
                "expected routed-expert LoRA key {bad_prefix} to be rejected"
            );
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn splits_ffn_gate_from_ffn_up_and_rejects_duplicate_layer_target() {
        let dir = std::env::temp_dir().join(format!(
            "caldera_dense_lora_gate_dup_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let swiglu = build_st_bytes(
            BTreeMap::new(),
            &[
                (
                    "model.layers.3.mlp.gate_proj.lora_A.weight",
                    "F32",
                    &[2, 4],
                    &f32_bytes(&[1.0; 8]),
                ),
                (
                    "model.layers.3.mlp.gate_proj.lora_B.weight",
                    "F32",
                    &[4, 2],
                    &f32_bytes(&[0.5; 8]),
                ),
                (
                    "model.layers.3.mlp.up_proj.lora_A.weight",
                    "F32",
                    &[2, 4],
                    &f32_bytes(&[2.0; 8]),
                ),
                (
                    "model.layers.3.mlp.up_proj.lora_B.weight",
                    "F32",
                    &[4, 2],
                    &f32_bytes(&[0.25; 8]),
                ),
            ],
        );
        let p_ok = dir.join("swiglu.safetensors");
        fs::write(&p_ok, &swiglu).unwrap();
        let parsed = DenseLoraFile::open(&p_ok).unwrap();
        assert!(parsed.layer(3, DenseLoraTarget::FfnGate).is_some());
        assert!(parsed.layer(3, DenseLoraTarget::FfnUp).is_some());

        let dup = build_st_bytes(
            BTreeMap::new(),
            &[
                (
                    "blk.3.ffn_up.lora_A.weight",
                    "F32",
                    &[2, 4],
                    &f32_bytes(&[1.0; 8]),
                ),
                (
                    "blk.3.ffn_up.lora_B.weight",
                    "F32",
                    &[4, 2],
                    &f32_bytes(&[1.0; 8]),
                ),
                (
                    "model.layers.3.mlp.up_proj.lora_A.weight",
                    "F32",
                    &[2, 4],
                    &f32_bytes(&[1.0; 8]),
                ),
                (
                    "model.layers.3.mlp.up_proj.lora_B.weight",
                    "F32",
                    &[4, 2],
                    &f32_bytes(&[1.0; 8]),
                ),
            ],
        );
        let p_dup = dir.join("dup.safetensors");
        fs::write(&p_dup, &dup).unwrap();
        assert!(DenseLoraFile::open(&p_dup).is_err());

        let _ = fs::remove_dir_all(&dir);
    }
}
