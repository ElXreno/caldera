use crate::{FormatError, TensorDesc};
use serde::{Deserialize, Serialize};

pub const HOST_VMM_CHUNK_BYTES: u64 = 128 << 20;
pub const HOST_REGISTER_CHUNK_BYTES: u64 = 1 << 30;
pub const DEFAULT_TENSOR_ALIGN_BYTES: u64 = 256;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackItem {
    pub name: String,
    pub byte_len: u64,
    pub alignment: u64,
}

impl PackItem {
    pub fn new(name: impl Into<String>, byte_len: u64, alignment: u64) -> Self {
        Self {
            name: name.into(),
            byte_len,
            alignment,
        }
    }

    pub fn from_tensor(desc: &TensorDesc, alignment: u64) -> Self {
        Self {
            name: desc.name.clone(),
            byte_len: desc.byte_len,
            alignment,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackGroup {
    pub name: String,
    pub items: Vec<PackItem>,
    pub group_alignment: u64,
}

impl PackGroup {
    pub fn new(name: impl Into<String>, items: Vec<PackItem>, group_alignment: u64) -> Self {
        Self {
            name: name.into(),
            items,
            group_alignment,
        }
    }

    pub fn total_aligned_bytes(&self) -> Result<u64, FormatError> {
        let mut cur = 0u64;
        for item in &self.items {
            validate_alignment(item.alignment)?;
            cur = align_up(cur, item.alignment)?;
            cur = cur
                .checked_add(item.byte_len)
                .ok_or_else(|| FormatError::Invalid("pack group byte size overflow".into()))?;
        }
        Ok(cur)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackedPlacement {
    pub name: String,
    pub chunk_index: usize,
    pub offset_in_chunk: u64,
    pub global_offset: u64,
    pub byte_len: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackedGroupPlacement {
    pub name: String,
    pub chunk_index: usize,
    pub offset_in_chunk: u64,
    pub global_offset: u64,
    pub total_bytes: u64,
    pub members: Vec<PackedPlacement>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkSummary {
    pub chunk_index: usize,
    pub used_bytes: u64,
    pub waste_bytes: u64,
    pub item_count: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ChunkPackStrategy {
    Sequential,
    FirstFitDecreasing,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkPackPlan {
    pub chunk_bytes: u64,
    pub placements: Vec<PackedPlacement>,
    pub chunks: Vec<ChunkSummary>,
    pub total_payload_bytes: u64,
    pub total_allocated_bytes: u64,
}

impl ChunkPackPlan {
    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    pub fn placement_for(&self, name: &str) -> Option<&PackedPlacement> {
        self.placements.iter().find(|p| p.name == name)
    }

    pub fn utilization(&self) -> f64 {
        if self.total_allocated_bytes == 0 {
            return 1.0;
        }
        self.total_payload_bytes as f64 / self.total_allocated_bytes as f64
    }

    pub fn verify(&self) -> Result<(), FormatError> {
        if self.chunk_bytes == 0 {
            return Err(FormatError::Invalid("chunk_bytes must be > 0".into()));
        }
        let mut by_chunk: Vec<Vec<(u64, u64, &str)>> = vec![Vec::new(); self.chunks.len()];
        for p in &self.placements {
            if p.chunk_index >= self.chunks.len() {
                return Err(FormatError::Invalid(format!(
                    "placement {} references missing chunk {}",
                    p.name, p.chunk_index
                )));
            }
            let end_in_chunk = p
                .offset_in_chunk
                .checked_add(p.byte_len)
                .ok_or_else(|| FormatError::Invalid(format!("offset overflow for {}", p.name)))?;
            if end_in_chunk > self.chunk_bytes {
                return Err(FormatError::Invalid(format!(
                    "item {} straddles chunk {} boundary: [{}..{}] > {}",
                    p.name, p.chunk_index, p.offset_in_chunk, end_in_chunk, self.chunk_bytes
                )));
            }
            let expected_global = (p.chunk_index as u64)
                .checked_mul(self.chunk_bytes)
                .and_then(|b| b.checked_add(p.offset_in_chunk))
                .ok_or_else(|| FormatError::Invalid("global_offset overflow".into()))?;
            if p.global_offset != expected_global {
                return Err(FormatError::Invalid(format!(
                    "global_offset mismatch for {}: {} != {}",
                    p.name, p.global_offset, expected_global
                )));
            }
            if p.byte_len > 0 {
                let start_chunk = p.global_offset / self.chunk_bytes;
                let end_chunk = (p.global_offset + p.byte_len - 1) / self.chunk_bytes;
                if start_chunk != end_chunk {
                    return Err(FormatError::Invalid(format!(
                        "item {} crosses host VMM chunk boundary ({} -> {})",
                        p.name, start_chunk, end_chunk
                    )));
                }
            }
            by_chunk[p.chunk_index].push((p.offset_in_chunk, end_in_chunk, p.name.as_str()));
        }
        let mut total_items_reported = 0usize;
        for (cidx, (summary, intervals)) in self.chunks.iter().zip(by_chunk.iter_mut()).enumerate()
        {
            if summary.chunk_index != cidx {
                return Err(FormatError::Invalid(format!(
                    "chunk summary index mismatch: {} != {cidx}",
                    summary.chunk_index
                )));
            }
            if summary.used_bytes > self.chunk_bytes
                || summary.used_bytes + summary.waste_bytes != self.chunk_bytes
            {
                return Err(FormatError::Invalid(format!(
                    "invalid chunk {cidx} accounting: used={} waste={} chunk_bytes={}",
                    summary.used_bytes, summary.waste_bytes, self.chunk_bytes
                )));
            }
            if summary.item_count != intervals.len() {
                return Err(FormatError::Invalid(format!(
                    "chunk {cidx} item_count {} != actual {}",
                    summary.item_count,
                    intervals.len()
                )));
            }
            total_items_reported += summary.item_count;
            intervals.sort_by_key(|&(s, e, _)| (s, e));
            for pair in intervals.windows(2) {
                let (s0, e0, n0) = pair[0];
                let (s1, _e1, n1) = pair[1];
                if s1 < e0 {
                    return Err(FormatError::Invalid(format!(
                        "overlap in chunk {cidx} between {n0} [{s0}..{e0}) and {n1} starting at {s1}"
                    )));
                }
            }
        }
        if total_items_reported != self.placements.len() {
            return Err(FormatError::Invalid(format!(
                "total chunk item_count {total_items_reported} != placements {}",
                self.placements.len()
            )));
        }
        Ok(())
    }
}

fn validate_alignment(alignment: u64) -> Result<(), FormatError> {
    if alignment == 0 || !alignment.is_power_of_two() {
        return Err(FormatError::Invalid(format!(
            "alignment must be a power of two, got {alignment}"
        )));
    }
    Ok(())
}

fn align_up(offset: u64, alignment: u64) -> Result<u64, FormatError> {
    let mask = alignment - 1;
    offset
        .checked_add(mask)
        .map(|v| v & !mask)
        .ok_or_else(|| FormatError::Invalid("alignment overflow".into()))
}

#[derive(Debug, Clone, Copy)]
pub struct ChunkPackPlanner {
    chunk_bytes: u64,
}

impl ChunkPackPlanner {
    pub fn new(chunk_bytes: u64) -> Result<Self, FormatError> {
        if chunk_bytes == 0 || !chunk_bytes.is_multiple_of(4096) {
            return Err(FormatError::Invalid(format!(
                "chunk_bytes must be a non-zero multiple of 4096, got {chunk_bytes}"
            )));
        }
        Ok(Self { chunk_bytes })
    }

    pub fn host_vmm_128m() -> Self {
        Self {
            chunk_bytes: HOST_VMM_CHUNK_BYTES,
        }
    }

    pub fn host_register_1g() -> Self {
        Self {
            chunk_bytes: HOST_REGISTER_CHUNK_BYTES,
        }
    }

    pub fn chunk_bytes(&self) -> u64 {
        self.chunk_bytes
    }

    pub fn plan_tensors(
        &self,
        tensors: &[TensorDesc],
        alignment: u64,
        strategy: ChunkPackStrategy,
    ) -> Result<ChunkPackPlan, FormatError> {
        let items: Vec<PackItem> = tensors
            .iter()
            .map(|t| PackItem::from_tensor(t, alignment))
            .collect();
        self.plan(&items, strategy)
    }

    pub fn plan(
        &self,
        items: &[PackItem],
        strategy: ChunkPackStrategy,
    ) -> Result<ChunkPackPlan, FormatError> {
        for item in items {
            validate_alignment(item.alignment)?;
            if item.alignment > self.chunk_bytes {
                return Err(FormatError::Invalid(format!(
                    "item {} alignment {} exceeds chunk_bytes {}",
                    item.name, item.alignment, self.chunk_bytes
                )));
            }
            if item.byte_len > self.chunk_bytes {
                return Err(FormatError::Invalid(format!(
                    "item {} size {} exceeds single host VMM chunk {} and cannot be packed without straddling",
                    item.name, item.byte_len, self.chunk_bytes
                )));
            }
        }

        let mut order: Vec<usize> = (0..items.len()).collect();
        if strategy == ChunkPackStrategy::FirstFitDecreasing {
            order.sort_by(|&a, &b| {
                items[b]
                    .byte_len
                    .cmp(&items[a].byte_len)
                    .then_with(|| a.cmp(&b))
            });
        }

        let mut chunk_cursors: Vec<u64> = Vec::new();
        let mut chunk_counts: Vec<usize> = Vec::new();
        let mut placed: Vec<Option<PackedPlacement>> = vec![None; items.len()];

        for idx in order {
            let item = &items[idx];
            let chosen = match strategy {
                ChunkPackStrategy::Sequential => {
                    if let Some(&cur) = chunk_cursors.last() {
                        let aligned = align_up(cur, item.alignment)?;
                        if aligned
                            .checked_add(item.byte_len)
                            .is_some_and(|end| end <= self.chunk_bytes)
                        {
                            Some((chunk_cursors.len() - 1, aligned))
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                }
                ChunkPackStrategy::FirstFitDecreasing => {
                    let mut found = None;
                    for (cidx, &cur) in chunk_cursors.iter().enumerate() {
                        let aligned = align_up(cur, item.alignment)?;
                        if aligned
                            .checked_add(item.byte_len)
                            .is_some_and(|end| end <= self.chunk_bytes)
                        {
                            found = Some((cidx, aligned));
                            break;
                        }
                    }
                    found
                }
            };

            let (chunk_index, offset_in_chunk) = match chosen {
                Some(c) => c,
                None => {
                    let cidx = chunk_cursors.len();
                    chunk_cursors.push(0);
                    chunk_counts.push(0);
                    (cidx, 0)
                }
            };

            chunk_cursors[chunk_index] = offset_in_chunk + item.byte_len;
            chunk_counts[chunk_index] += 1;
            let global_offset = (chunk_index as u64)
                .checked_mul(self.chunk_bytes)
                .and_then(|b| b.checked_add(offset_in_chunk))
                .ok_or_else(|| FormatError::Invalid("global offset overflow".into()))?;
            placed[idx] = Some(PackedPlacement {
                name: item.name.clone(),
                chunk_index,
                offset_in_chunk,
                global_offset,
                byte_len: item.byte_len,
            });
        }

        let placements: Vec<PackedPlacement> = placed.into_iter().map(Option::unwrap).collect();
        let chunks: Vec<ChunkSummary> = chunk_cursors
            .into_iter()
            .zip(chunk_counts)
            .enumerate()
            .map(|(chunk_index, (used_bytes, item_count))| ChunkSummary {
                chunk_index,
                used_bytes,
                waste_bytes: self.chunk_bytes - used_bytes,
                item_count,
            })
            .collect();
        let total_payload_bytes = placements.iter().map(|p| p.byte_len).sum();
        let total_allocated_bytes = (chunks.len() as u64)
            .checked_mul(self.chunk_bytes)
            .ok_or_else(|| FormatError::Invalid("total allocated bytes overflow".into()))?;

        let plan = ChunkPackPlan {
            chunk_bytes: self.chunk_bytes,
            placements,
            chunks,
            total_payload_bytes,
            total_allocated_bytes,
        };
        plan.verify()?;
        Ok(plan)
    }

    pub fn plan_groups(
        &self,
        groups: &[PackGroup],
        strategy: ChunkPackStrategy,
    ) -> Result<(ChunkPackPlan, Vec<PackedGroupPlacement>), FormatError> {
        let mut group_items = Vec::with_capacity(groups.len());
        for g in groups {
            validate_alignment(g.group_alignment)?;
            let mut max_align = g.group_alignment;
            for item in &g.items {
                validate_alignment(item.alignment)?;
                max_align = max_align.max(item.alignment);
            }
            let total_bytes = g.total_aligned_bytes()?;
            group_items.push(PackItem::new(g.name.clone(), total_bytes, max_align));
        }

        let base_plan = self.plan(&group_items, strategy)?;
        let mut group_placements = Vec::with_capacity(groups.len());
        let mut flat_placements = Vec::new();

        for (g, gp) in groups.iter().zip(base_plan.placements.iter()) {
            let mut rel = 0u64;
            let mut members = Vec::with_capacity(g.items.len());
            for item in &g.items {
                rel = align_up(rel, item.alignment)?;
                let offset_in_chunk = gp.offset_in_chunk + rel;
                let global_offset = gp.global_offset + rel;
                let mp = PackedPlacement {
                    name: item.name.clone(),
                    chunk_index: gp.chunk_index,
                    offset_in_chunk,
                    global_offset,
                    byte_len: item.byte_len,
                };
                flat_placements.push(mp.clone());
                members.push(mp);
                rel += item.byte_len;
            }
            group_placements.push(PackedGroupPlacement {
                name: g.name.clone(),
                chunk_index: gp.chunk_index,
                offset_in_chunk: gp.offset_in_chunk,
                global_offset: gp.global_offset,
                total_bytes: gp.byte_len,
                members,
            });
        }

        let mut chunks = base_plan.chunks;
        for c in &mut chunks {
            c.item_count = 0;
        }
        for p in &flat_placements {
            chunks[p.chunk_index].item_count += 1;
        }
        let total_payload_bytes = flat_placements.iter().map(|p| p.byte_len).sum();
        let detailed_plan = ChunkPackPlan {
            chunk_bytes: base_plan.chunk_bytes,
            placements: flat_placements,
            chunks,
            total_payload_bytes,
            total_allocated_bytes: base_plan.total_allocated_bytes,
        };
        detailed_plan.verify()?;
        Ok((detailed_plan, group_placements))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_expert_straddles_128m_chunk_boundary() {
        let planner = ChunkPackPlanner::host_vmm_128m();
        let expert_bytes = 3_407_872u64;
        let items: Vec<PackItem> = (0..512)
            .map(|e| PackItem::new(format!("expert.{e}"), expert_bytes, 4096))
            .collect();

        let seq = planner.plan(&items, ChunkPackStrategy::Sequential).unwrap();
        seq.verify().unwrap();
        assert_eq!(seq.placements.len(), 512);
        let per_chunk = HOST_VMM_CHUNK_BYTES / expert_bytes;
        assert_eq!(per_chunk, 39);
        assert_eq!(seq.chunk_count(), 512usize.div_ceil(per_chunk as usize));
        for p in &seq.placements {
            assert_eq!(p.offset_in_chunk % 4096, 0);
            assert!(p.offset_in_chunk + p.byte_len <= HOST_VMM_CHUNK_BYTES);
            let s_chunk = p.global_offset / HOST_VMM_CHUNK_BYTES;
            let e_chunk = (p.global_offset + p.byte_len - 1) / HOST_VMM_CHUNK_BYTES;
            assert_eq!(s_chunk, e_chunk);
        }
    }

    #[test]
    fn ffd_packs_tighter_than_sequential_and_rejects_oversized() {
        let planner = ChunkPackPlanner::host_vmm_128m();
        let items = vec![
            PackItem::new("a", 80 << 20, 256),
            PackItem::new("b", 80 << 20, 256),
            PackItem::new("c", 40 << 20, 256),
            PackItem::new("d", 40 << 20, 256),
        ];
        let seq = planner.plan(&items, ChunkPackStrategy::Sequential).unwrap();
        let ffd = planner
            .plan(&items, ChunkPackStrategy::FirstFitDecreasing)
            .unwrap();
        assert_eq!(seq.chunk_count(), 3);
        assert_eq!(ffd.chunk_count(), 2);
        ffd.verify().unwrap();

        let oversized = vec![PackItem::new("huge", HOST_VMM_CHUNK_BYTES + 4096, 4096)];
        assert!(
            planner
                .plan(&oversized, ChunkPackStrategy::Sequential)
                .is_err()
        );
    }

    #[test]
    fn contiguous_expert_groups_stay_inside_single_chunk() {
        let planner = ChunkPackPlanner::host_vmm_128m();
        let groups: Vec<PackGroup> = (0..60)
            .map(|e| {
                PackGroup::new(
                    format!("layer0.expert.{e}"),
                    vec![
                        PackItem::new(format!("e{e}.gate"), 1_200_000, 256),
                        PackItem::new(format!("e{e}.up"), 1_200_000, 256),
                        PackItem::new(format!("e{e}.down"), 1_200_000, 256),
                    ],
                    4096,
                )
            })
            .collect();
        let (plan, gplacements) = planner
            .plan_groups(&groups, ChunkPackStrategy::Sequential)
            .unwrap();
        plan.verify().unwrap();
        assert_eq!(gplacements.len(), 60);
        for gp in &gplacements {
            assert_eq!(gp.offset_in_chunk % 4096, 0);
            assert!(gp.offset_in_chunk + gp.total_bytes <= HOST_VMM_CHUNK_BYTES);
            for m in &gp.members {
                assert_eq!(m.chunk_index, gp.chunk_index);
                assert_eq!(m.offset_in_chunk % 256, 0);
            }
        }
    }

    #[test]
    fn verify_rejects_straddling_and_overlapping_plans() {
        let straddle = ChunkPackPlan {
            chunk_bytes: HOST_VMM_CHUNK_BYTES,
            placements: vec![PackedPlacement {
                name: "bad".into(),
                chunk_index: 0,
                offset_in_chunk: HOST_VMM_CHUNK_BYTES - 4096,
                global_offset: HOST_VMM_CHUNK_BYTES - 4096,
                byte_len: 8192,
            }],
            chunks: vec![ChunkSummary {
                chunk_index: 0,
                used_bytes: HOST_VMM_CHUNK_BYTES,
                waste_bytes: 0,
                item_count: 1,
            }],
            total_payload_bytes: 8192,
            total_allocated_bytes: HOST_VMM_CHUNK_BYTES,
        };
        assert!(straddle.verify().is_err());

        let overlap = ChunkPackPlan {
            chunk_bytes: HOST_VMM_CHUNK_BYTES,
            placements: vec![
                PackedPlacement {
                    name: "a".into(),
                    chunk_index: 0,
                    offset_in_chunk: 0,
                    global_offset: 0,
                    byte_len: 8192,
                },
                PackedPlacement {
                    name: "b".into(),
                    chunk_index: 0,
                    offset_in_chunk: 4096,
                    global_offset: 4096,
                    byte_len: 8192,
                },
            ],
            chunks: vec![ChunkSummary {
                chunk_index: 0,
                used_bytes: 12288,
                waste_bytes: HOST_VMM_CHUNK_BYTES - 12288,
                item_count: 2,
            }],
            total_payload_bytes: 16384,
            total_allocated_bytes: HOST_VMM_CHUNK_BYTES,
        };
        assert!(overlap.verify().is_err());
    }
}
