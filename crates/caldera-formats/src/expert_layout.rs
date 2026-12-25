use crate::{FormatError, WeightFormat};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerExpertLayout {
    pub layer: usize,
    pub num_experts: usize,
    pub format: WeightFormat,
    pub up_format: WeightFormat,
    pub down_format: WeightFormat,
    pub expert_bytes: usize,
    pub layer_offset: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertSlotSpec {
    pub layer: usize,
    pub expert_id: usize,
    pub format: WeightFormat,
    pub up_format: WeightFormat,
    pub down_format: WeightFormat,
    pub expert_bytes: usize,
    pub offset: u64,
    pub rate_bucket: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RateBucket {
    pub rate_bucket: u32,
    pub format: WeightFormat,
    pub up_format: WeightFormat,
    pub down_format: WeightFormat,
    pub expert_bytes: usize,
    pub expert_ids: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExpertLayoutTable {
    Uniform {
        num_layers: usize,
        num_experts: usize,
        format: WeightFormat,
        expert_bytes: usize,
    },
    PerLayer {
        layers: Vec<LayerExpertLayout>,
    },
    PerExpert {
        layers: Vec<Vec<ExpertSlotSpec>>,
    },
}

impl ExpertLayoutTable {
    pub fn num_layers(&self) -> usize {
        match self {
            Self::Uniform { num_layers, .. } => *num_layers,
            Self::PerLayer { layers } => layers.len(),
            Self::PerExpert { layers } => layers.len(),
        }
    }

    pub fn num_experts(&self, layer: usize) -> usize {
        match self {
            Self::Uniform {
                num_layers,
                num_experts,
                ..
            } => {
                if layer < *num_layers {
                    *num_experts
                } else {
                    0
                }
            }
            Self::PerLayer { layers } => layers.get(layer).map_or(0, |l| l.num_experts),
            Self::PerExpert { layers } => layers.get(layer).map_or(0, Vec::len),
        }
    }

    pub fn expert_spec(&self, layer: usize, expert: usize) -> Option<ExpertSlotSpec> {
        match self {
            Self::Uniform {
                num_layers,
                num_experts,
                format,
                expert_bytes,
            } => {
                if layer >= *num_layers || expert >= *num_experts {
                    return None;
                }
                let linear = (layer as u64)
                    .checked_mul(*num_experts as u64)?
                    .checked_add(expert as u64)?;
                let offset = linear.checked_mul(*expert_bytes as u64)?;
                Some(ExpertSlotSpec {
                    layer,
                    expert_id: expert,
                    format: *format,
                    up_format: *format,
                    down_format: *format,
                    expert_bytes: *expert_bytes,
                    offset,
                    rate_bucket: 0,
                })
            }
            Self::PerLayer { layers } => {
                let entry = layers.get(layer)?;
                if expert >= entry.num_experts {
                    return None;
                }
                let rel = (expert as u64).checked_mul(entry.expert_bytes as u64)?;
                let offset = entry.layer_offset.checked_add(rel)?;
                Some(ExpertSlotSpec {
                    layer: entry.layer,
                    expert_id: expert,
                    format: entry.format,
                    up_format: entry.up_format,
                    down_format: entry.down_format,
                    expert_bytes: entry.expert_bytes,
                    offset,
                    rate_bucket: 0,
                })
            }
            Self::PerExpert { layers } => layers.get(layer)?.get(expert).cloned(),
        }
    }

    pub fn total_bytes(&self) -> Result<u64, FormatError> {
        match self {
            Self::Uniform {
                num_layers,
                num_experts,
                expert_bytes,
                ..
            } => (*num_layers as u64)
                .checked_mul(*num_experts as u64)
                .and_then(|n| n.checked_mul(*expert_bytes as u64))
                .ok_or_else(|| FormatError::Invalid("expert layout total_bytes overflow".into())),
            Self::PerLayer { layers } => layers.iter().try_fold(0u64, |acc, l| {
                (l.num_experts as u64)
                    .checked_mul(l.expert_bytes as u64)
                    .and_then(|b| acc.checked_add(b))
                    .ok_or_else(|| {
                        FormatError::Invalid("per-layer expert layout total_bytes overflow".into())
                    })
            }),
            Self::PerExpert { layers } => layers.iter().try_fold(0u64, |acc, layer| {
                layer.iter().try_fold(acc, |inner, spec| {
                    inner.checked_add(spec.expert_bytes as u64).ok_or_else(|| {
                        FormatError::Invalid("per-expert layout total_bytes overflow".into())
                    })
                })
            }),
        }
    }

    pub fn max_expert_bytes(&self) -> usize {
        match self {
            Self::Uniform {
                num_layers,
                num_experts,
                expert_bytes,
                ..
            } => {
                if *num_layers == 0 || *num_experts == 0 {
                    0
                } else {
                    *expert_bytes
                }
            }
            Self::PerLayer { layers } => layers
                .iter()
                .filter(|l| l.num_experts > 0)
                .map(|l| l.expert_bytes)
                .max()
                .unwrap_or(0),
            Self::PerExpert { layers } => layers
                .iter()
                .flat_map(|layer| layer.iter())
                .map(|e| e.expert_bytes)
                .max()
                .unwrap_or(0),
        }
    }

    pub fn rate_buckets(&self, layer: usize) -> Vec<RateBucket> {
        match self {
            Self::Uniform {
                num_layers,
                num_experts,
                format,
                expert_bytes,
            } => {
                if layer >= *num_layers || *num_experts == 0 {
                    return Vec::new();
                }
                vec![RateBucket {
                    rate_bucket: 0,
                    format: *format,
                    up_format: *format,
                    down_format: *format,
                    expert_bytes: *expert_bytes,
                    expert_ids: (0..*num_experts).collect(),
                }]
            }
            Self::PerLayer { layers } => {
                let Some(entry) = layers.get(layer) else {
                    return Vec::new();
                };
                if entry.num_experts == 0 {
                    return Vec::new();
                }
                vec![RateBucket {
                    rate_bucket: 0,
                    format: entry.format,
                    up_format: entry.up_format,
                    down_format: entry.down_format,
                    expert_bytes: entry.expert_bytes,
                    expert_ids: (0..entry.num_experts).collect(),
                }]
            }
            Self::PerExpert { layers } => {
                let Some(specs) = layers.get(layer) else {
                    return Vec::new();
                };
                let mut grouped: BTreeMap<
                    (u32, &'static str, &'static str, &'static str, usize),
                    RateBucket,
                > = BTreeMap::new();
                for spec in specs {
                    let key = (
                        spec.rate_bucket,
                        spec.format.as_str(),
                        spec.up_format.as_str(),
                        spec.down_format.as_str(),
                        spec.expert_bytes,
                    );
                    grouped
                        .entry(key)
                        .or_insert_with(|| RateBucket {
                            rate_bucket: spec.rate_bucket,
                            format: spec.format,
                            up_format: spec.up_format,
                            down_format: spec.down_format,
                            expert_bytes: spec.expert_bytes,
                            expert_ids: Vec::new(),
                        })
                        .expert_ids
                        .push(spec.expert_id);
                }
                grouped.into_values().collect()
            }
        }
    }

    pub fn from_basalt_experts_layout_text(text: &str) -> Result<Self, FormatError> {
        let mut version: Option<u32> = None;
        let mut n_expert: Option<usize> = None;
        let mut layer_entries: Vec<LayerExpertLayout> = Vec::new();
        type V8ExpertRow = (usize, u32, u32, u32, usize);
        let mut per_expert_rows: BTreeMap<usize, Vec<V8ExpertRow>> = BTreeMap::new();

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
                    if let Some(pos) = rest.find("n_expert ") {
                        let digits: String = rest[pos + "n_expert ".len()..]
                            .chars()
                            .take_while(|c| c.is_ascii_digit())
                            .collect();
                        if !digits.is_empty() {
                            n_expert = digits.parse::<usize>().ok();
                        }
                    }
                }
                continue;
            }

            let fields: Vec<&str> = trimmed.split_whitespace().collect();
            if version == Some(8) && fields.first().copied() == Some("e") {
                if fields.len() != 7 {
                    return Err(FormatError::Invalid(format!(
                        "expected 7 fields in experts v8 expert line, got {}",
                        fields.len()
                    )));
                }
                let layer = fields[1]
                    .parse::<usize>()
                    .map_err(|e| FormatError::Invalid(format!("invalid v8 layer: {e}")))?;
                let expert_id = fields[2]
                    .parse::<usize>()
                    .map_err(|e| FormatError::Invalid(format!("invalid v8 expert_id: {e}")))?;
                let gu_type = fields[3]
                    .parse::<u32>()
                    .map_err(|e| FormatError::Invalid(format!("invalid v8 gu_type: {e}")))?;
                let up_type = fields[4]
                    .parse::<u32>()
                    .map_err(|e| FormatError::Invalid(format!("invalid v8 up_type: {e}")))?;
                let d_type = fields[5]
                    .parse::<u32>()
                    .map_err(|e| FormatError::Invalid(format!("invalid v8 d_type: {e}")))?;
                let blob_bytes = fields[6]
                    .parse::<usize>()
                    .map_err(|e| FormatError::Invalid(format!("invalid v8 blob_bytes: {e}")))?;
                if blob_bytes == 0 {
                    return Err(FormatError::Invalid(
                        "experts v8 expert entry has zero blob_bytes".into(),
                    ));
                }
                per_expert_rows
                    .entry(layer)
                    .or_default()
                    .push((expert_id, gu_type, up_type, d_type, blob_bytes));
                continue;
            }

            let expected = if version == Some(8) { 6 } else { 5 };
            if fields.len() != expected {
                return Err(FormatError::Invalid(format!(
                    "expected {expected} fields in experts layout line, got {}",
                    fields.len()
                )));
            }
            let layer = fields[0]
                .parse::<usize>()
                .map_err(|e| FormatError::Invalid(format!("invalid layer: {e}")))?;
            let gu_type = fields[1]
                .parse::<u32>()
                .map_err(|e| FormatError::Invalid(format!("invalid gu_type: {e}")))?;
            let d_type = fields[2]
                .parse::<u32>()
                .map_err(|e| FormatError::Invalid(format!("invalid d_type: {e}")))?;
            let layer_offset = fields[3]
                .parse::<u64>()
                .map_err(|e| FormatError::Invalid(format!("invalid layer_offset: {e}")))?;
            let expert_bytes = fields[4]
                .parse::<usize>()
                .map_err(|e| FormatError::Invalid(format!("invalid expert_bytes: {e}")))?;
            let up_type = if version == Some(8) {
                fields[5]
                    .parse::<u32>()
                    .map_err(|e| FormatError::Invalid(format!("invalid up_type: {e}")))?
            } else {
                gu_type
            };
            if expert_bytes == 0 {
                return Err(FormatError::Invalid(
                    "experts layout entry has zero expert_bytes".into(),
                ));
            }
            let format = WeightFormat::from_basalt_type_id(gu_type)?;
            let up_format = WeightFormat::from_basalt_type_id(up_type)?;
            let down_format = WeightFormat::from_basalt_type_id(d_type)?;
            layer_entries.push(LayerExpertLayout {
                layer,
                num_experts: 0,
                format,
                up_format,
                down_format,
                expert_bytes,
                layer_offset,
            });
        }

        let _ver = version.ok_or_else(|| {
            FormatError::Invalid("missing experts v6 or v8 header in layout".into())
        })?;
        let ne = n_expert
            .ok_or_else(|| FormatError::Invalid("missing n_expert in experts layout".into()))?;
        if ne == 0 || layer_entries.is_empty() {
            return Err(FormatError::Invalid(
                "experts layout has zero layers or zero experts".into(),
            ));
        }
        layer_entries.sort_by_key(|l| l.layer);
        for (idx, entry) in layer_entries.iter_mut().enumerate() {
            if entry.layer != idx {
                return Err(FormatError::Invalid(format!(
                    "non-contiguous layer {} at index {idx}",
                    entry.layer
                )));
            }
            entry.num_experts = ne;
        }

        if per_expert_rows.is_empty() {
            return Ok(Self::PerLayer {
                layers: layer_entries,
            });
        }

        let mut bucket_ids: BTreeMap<(u32, u32, u32, usize), u32> = BTreeMap::new();
        let mut layers_out = Vec::with_capacity(layer_entries.len());
        for entry in &layer_entries {
            let mut rows = per_expert_rows.remove(&entry.layer).ok_or_else(|| {
                FormatError::Invalid(format!(
                    "missing per-expert v8 rows for layer {}",
                    entry.layer
                ))
            })?;
            rows.sort_by_key(|r| r.0);
            if rows.len() != ne {
                return Err(FormatError::Invalid(format!(
                    "layer {} has {} per-expert rows, expected {ne}",
                    entry.layer,
                    rows.len()
                )));
            }
            let mut specs = Vec::with_capacity(ne);
            for (expected_id, (expert_id, gu_t, up_t, d_t, blob_bytes)) in
                rows.into_iter().enumerate()
            {
                if expert_id != expected_id {
                    return Err(FormatError::Invalid(format!(
                        "layer {} non-contiguous expert_id {expert_id} at {expected_id}",
                        entry.layer
                    )));
                }
                let format = WeightFormat::from_basalt_type_id(gu_t)?;
                let up_format = WeightFormat::from_basalt_type_id(up_t)?;
                let down_format = WeightFormat::from_basalt_type_id(d_t)?;
                let next_bucket = bucket_ids.len() as u32;
                let rate_bucket = *bucket_ids
                    .entry((gu_t, up_t, d_t, blob_bytes))
                    .or_insert(next_bucket);
                let rel = (expert_id as u64)
                    .checked_mul(entry.expert_bytes as u64)
                    .ok_or_else(|| FormatError::Invalid("v8 expert offset overflow".into()))?;
                let offset = entry
                    .layer_offset
                    .checked_add(rel)
                    .ok_or_else(|| FormatError::Invalid("v8 layer offset overflow".into()))?;
                specs.push(ExpertSlotSpec {
                    layer: entry.layer,
                    expert_id,
                    format,
                    up_format,
                    down_format,
                    expert_bytes: blob_bytes,
                    offset,
                    rate_bucket,
                });
            }
            layers_out.push(specs);
        }

        Ok(Self::PerExpert { layers: layers_out })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_layout_specs_totals_and_rate_buckets() {
        let tbl = ExpertLayoutTable::Uniform {
            num_layers: 4,
            num_experts: 8,
            format: WeightFormat::MxFp4,
            expert_bytes: 1_048_576,
        };
        assert_eq!(tbl.num_layers(), 4);
        assert_eq!(tbl.num_experts(0), 8);
        assert_eq!(tbl.num_experts(4), 0);
        assert_eq!(tbl.total_bytes().unwrap(), 32 * 1_048_576);
        assert_eq!(tbl.max_expert_bytes(), 1_048_576);

        let s = tbl.expert_spec(2, 5).unwrap();
        assert_eq!(s.offset, (2 * 8 + 5) * 1_048_576);
        assert_eq!(s.format, WeightFormat::MxFp4);
        assert_eq!(s.rate_bucket, 0);
        assert!(tbl.expert_spec(4, 0).is_none());
        assert!(tbl.expert_spec(0, 8).is_none());

        let buckets = tbl.rate_buckets(1);
        assert_eq!(buckets.len(), 1);
        assert_eq!(buckets[0].expert_ids, vec![0, 1, 2, 3, 4, 5, 6, 7]);
    }

    #[test]
    fn per_layer_layout_specs_and_totals() {
        let tbl = ExpertLayoutTable::PerLayer {
            layers: vec![
                LayerExpertLayout {
                    layer: 0,
                    num_experts: 4,
                    format: WeightFormat::MxFp8,
                    up_format: WeightFormat::MxFp8,
                    down_format: WeightFormat::MxFp4,
                    expert_bytes: 2048,
                    layer_offset: 0,
                },
                LayerExpertLayout {
                    layer: 1,
                    num_experts: 4,
                    format: WeightFormat::MxFp4,
                    up_format: WeightFormat::MxFp4,
                    down_format: WeightFormat::MxFp4,
                    expert_bytes: 1024,
                    layer_offset: 8192,
                },
            ],
        };
        assert_eq!(tbl.total_bytes().unwrap(), 8192 + 4096);
        assert_eq!(tbl.max_expert_bytes(), 2048);
        let s0 = tbl.expert_spec(0, 3).unwrap();
        assert_eq!(s0.offset, 6144);
        assert_eq!(s0.down_format, WeightFormat::MxFp4);
        let s1 = tbl.expert_spec(1, 2).unwrap();
        assert_eq!(s1.offset, 8192 + 2048);
        assert_eq!(tbl.rate_buckets(0).len(), 1);
        assert!(tbl.rate_buckets(9).is_empty());
    }

    #[test]
    fn per_expert_heterogeneous_rate_buckets_and_v8_parser() {
        let text = "\
# experts v8: layer gu_type d_type offset max_blob_bytes up_type (n_expert 4, total 16384)
0 212 212 0 4096 212
e 0 0 212 212 212 4096
e 0 1 200 200 200 3072
e 0 2 212 212 212 4096
e 0 3 39 39 39 2048
";
        let tbl = ExpertLayoutTable::from_basalt_experts_layout_text(text).unwrap();
        assert!(matches!(tbl, ExpertLayoutTable::PerExpert { .. }));
        assert_eq!(tbl.num_layers(), 1);
        assert_eq!(tbl.num_experts(0), 4);
        assert_eq!(tbl.max_expert_bytes(), 4096);
        assert_eq!(tbl.total_bytes().unwrap(), 4096 + 3072 + 4096 + 2048);

        let e0 = tbl.expert_spec(0, 0).unwrap();
        let e1 = tbl.expert_spec(0, 1).unwrap();
        let e2 = tbl.expert_spec(0, 2).unwrap();
        let e3 = tbl.expert_spec(0, 3).unwrap();
        assert_eq!(e0.format, WeightFormat::StqPair1);
        assert_eq!(e1.format, WeightFormat::StqPair1);
        assert_eq!(e3.format, WeightFormat::MxFp4);
        assert_eq!(e0.rate_bucket, e2.rate_bucket);
        assert_ne!(e0.rate_bucket, e1.rate_bucket);
        assert_ne!(e0.rate_bucket, e3.rate_bucket);

        let buckets = tbl.rate_buckets(0);
        assert_eq!(buckets.len(), 3);
        let ids_by_size: Vec<(usize, Vec<usize>)> = buckets
            .iter()
            .map(|b| (b.expert_bytes, b.expert_ids.clone()))
            .collect();
        assert!(ids_by_size.contains(&(4096, vec![0, 2])));
        assert!(ids_by_size.contains(&(3072, vec![1])));
        assert!(ids_by_size.contains(&(2048, vec![3])));
    }

    #[test]
    fn overflow_in_uniform_layout_is_caught() {
        let tbl = ExpertLayoutTable::Uniform {
            num_layers: usize::MAX,
            num_experts: 4,
            format: WeightFormat::Bf16,
            expert_bytes: 1024,
        };
        assert!(tbl.total_bytes().is_err());
    }
}
