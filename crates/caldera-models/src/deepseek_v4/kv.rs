use crate::ModelError;
use crate::backend::{ModelTopology, ParkedRunningStateBlob};
use crate::common::arena_host::{
    KvSlabMapOutcome, ensure_two_sided_kv_sbs_mapped, reclaim_expert_sbs,
};
use crate::common::prefix_park::{
    PagedKvLayerSpan, decode_parked_running_state, encode_parked_running_state,
    export_paged_kv_pages_staged, import_paged_kv_pages_staged, validate_restore_page_counts,
};
use crate::common::{TENSOR_ALIGN, align_up};
use crate::deepseek_v4::loader::write_f32_le;
use caldera_cuda::{
    BrokeredVmmArena, CuDevicePtr, CuStream, CudaRuntime, DS41_MXFP4_BLOCK_BYTES,
    DS41_NVFP4_BLOCK_BYTES, GpuBuffer, PinnedHostMmap, TwoSidedSuperblockArena,
};
use caldera_formats::{DeepSeek41EngramHistoryEntry, DeepSeek41EngramReader, DeepSeek41GgufMeta};
use caldera_hal::DType;
use caldera_kv::{
    ExpertCacheBank, KvSlotKind, KvSlotSchema, RunningStateRegion, RunningStateSchema,
};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_DS41_BT_GEN: AtomicU64 = AtomicU64::new(1);

pub const DS41_PARK_PAGE_TOKENS: usize = 256;
pub const DS41_SWA_SLACK: usize = 16;
pub const DS41_RUNNING_STATE_MAGIC: [u8; 4] = *b"DS4R";
pub const DS41_DSPARK_STAGES: usize = 3;
pub const DS41_DSPARK_SWA_WIN: usize = 128;

pub fn build_ds41_kv_slots(meta: &DeepSeek41GgufMeta) -> Vec<KvSlotSchema> {
    let mut slots = Vec::with_capacity(meta.kv_sources.len() * 2);
    for &layer in &meta.kv_sources {
        let ratio = meta.compress_ratios.get(layer).copied().unwrap_or(1).max(1);
        slots.push(KvSlotSchema {
            name: format!("ds41_comp_l{layer}"),
            layer_indices: vec![layer],
            kind: KvSlotKind::CompressedLatent {
                latent_dim: meta.head_dim,
                row_stride_tokens: ratio,
                dtype: DType::NvFp4,
            },
            page_tokens: DS41_PARK_PAGE_TOKENS,
            sliding_window: None,
        });
        slots.push(KvSlotSchema {
            name: format!("ds41_idxk_l{layer}"),
            layer_indices: vec![layer],
            kind: KvSlotKind::SparseIndexer {
                index_dim: meta.indexer_head_dim,
                heads: 1,
                dtype: DType::MxFp4,
            },
            page_tokens: (DS41_PARK_PAGE_TOKENS / ratio).max(1),
            sliding_window: None,
        });
    }
    slots
}

pub fn build_ds41_running_state_schema(meta: &DeepSeek41GgufMeta) -> RunningStateSchema {
    let raw_cap = meta.sliding_window + DS41_SWA_SLACK;
    let swa_bytes = meta.num_layers * raw_cap * (meta.head_dim * 2 + 4);
    let n_r2 = meta
        .kv_sources
        .iter()
        .filter(|&&l| meta.compress_ratios.get(l).copied().unwrap_or(0) == 2)
        .count();
    let r2_bytes = n_r2 * 2 * meta.head_dim * 4 * 2;
    let eng_tail_entries = meta.engram_max_ngram_size.saturating_sub(1);
    let eng_bytes = eng_tail_entries * 8;
    let dspark_raw_cap = DS41_DSPARK_SWA_WIN + DS41_SWA_SLACK;
    let dspark_bytes =
        DS41_DSPARK_STAGES * dspark_raw_cap * (meta.head_dim * 2 + 4) + 3 * meta.hidden_size * 4;
    RunningStateSchema {
        regions: vec![
            RunningStateRegion {
                name: "swa_rings".to_string(),
                byte_len: swa_bytes,
                align: 16,
            },
            RunningStateRegion {
                name: "ratio2_compressor".to_string(),
                byte_len: r2_bytes,
                align: 16,
            },
            RunningStateRegion {
                name: "engram_history_tail".to_string(),
                byte_len: eng_bytes,
                align: 8,
            },
            RunningStateRegion {
                name: "dspark_swa_rings".to_string(),
                byte_len: dspark_bytes,
                align: 16,
            },
        ],
    }
}

#[derive(Debug, Clone, Copy)]
pub struct KvSourceSpec {
    pub layer: usize,
    pub ratio: usize,
    pub rows_per_page: usize,
    pub comp_row_bytes: usize,
    pub comp_page_bytes: usize,
    pub idxk_row_bytes: usize,
    pub idxk_page_bytes: usize,
    pub is_ratio2: bool,
    pub ratio2_idx: Option<usize>,
}

#[derive(Debug, Clone)]
struct PhysicalKvPage {
    comp_page_ids: Vec<u32>,
    idxk_page_ids: Vec<u32>,
    comp_ptrs: Vec<CuDevicePtr>,
    idxk_ptrs: Vec<CuDevicePtr>,
    refcount: u32,
}

#[derive(Debug, Clone)]
pub struct Ds41RunningCheckpoint {
    pub token_count: usize,
    pub swa_bytes: Vec<u8>,
    pub r2_bytes: Vec<u8>,
    pub eng_tail: Vec<DeepSeek41EngramHistoryEntry>,
    pub dspark_bytes: Vec<u8>,
}

pub type Ds41DSparkRewindFn<'a> =
    dyn FnMut(&CudaRuntime, usize, usize, Option<&[u8]>) -> Result<(), ModelError> + 'a;
pub type Ds41DSparkCloneFn<'a> =
    dyn FnMut(&CudaRuntime, usize, usize, usize, Option<&[u8]>) -> Result<(), ModelError> + 'a;
pub type Ds41DSparkExportFn<'a> = dyn Fn(&CudaRuntime, usize) -> Result<Vec<u8>, ModelError> + 'a;
pub type Ds41DSparkRestoreFn<'a> =
    dyn FnMut(&CudaRuntime, usize, usize, &[u8]) -> Result<(), ModelError> + 'a;

pub struct Ds41SlotRunningGpu {
    pub seq_len: usize,
    pub page_handles: Vec<usize>,
    pub swa_buf: GpuBuffer,
    pub swa_layer_ring_offs: Vec<usize>,
    pub swa_layer_pos_offs: Vec<usize>,
    pub swa_pos_shadow: Vec<Vec<i32>>,
    pub r2_buf: GpuBuffer,
    pub r2_st_kv_offs: Vec<usize>,
    pub r2_st_sc_offs: Vec<usize>,
    pub r2_hist_kv_offs: Vec<usize>,
    pub r2_hist_sc_offs: Vec<usize>,
    pub r2_hist_pos: Vec<[i32; DS41_SWA_SLACK]>,
    pub comp_bt_gpu: Vec<GpuBuffer>,
    pub idxk_bt_gpu: Vec<GpuBuffer>,
    pub bt_alloc_gen: u64,
    pub bt_dirty: bool,
    pub checkpoints: BTreeMap<usize, Arc<Ds41RunningCheckpoint>>,
    pub pinned_ckpt_pos: Option<usize>,
}

pub struct Ds41WarmSlotSnapshot {
    pub seq_len: usize,
    pub pages: Vec<Vec<u8>>,
    pub running: ParkedRunningStateBlob,
}

pub struct Ds41PagedKvManager {
    pub num_layers: usize,
    pub head_dim: usize,
    pub indexer_dim: usize,
    pub sliding_window: usize,
    pub raw_cap: usize,
    pub max_slots: usize,
    pub max_context_len: usize,
    pub arena_base_ptr: CuDevicePtr,
    pub sources: Vec<KvSourceSpec>,
    pub layer_to_source_idx: Vec<Option<usize>>,
    pub pages_per_superblock: usize,
    pages: Vec<PhysicalKvPage>,
    free_pages: Vec<usize>,
    pub slots: Vec<Ds41SlotRunningGpu>,
    park_staging: Option<PinnedHostMmap>,
}

impl Ds41PagedKvManager {
    pub fn new(
        rt: &Arc<CudaRuntime>,
        meta: &DeepSeek41GgufMeta,
        max_slots: usize,
        max_context_len: usize,
        arena_base_ptr: CuDevicePtr,
        arena_superblock_bytes: usize,
    ) -> Result<Self, ModelError> {
        let comp_row_bytes = (meta.head_dim / 16) * DS41_NVFP4_BLOCK_BYTES;
        let idxk_row_bytes = (meta.indexer_head_dim / 32) * DS41_MXFP4_BLOCK_BYTES;
        let mut sources = Vec::with_capacity(meta.kv_sources.len());
        let mut r2_count = 0usize;
        for &layer in &meta.kv_sources {
            let ratio = meta.compress_ratios.get(layer).copied().unwrap_or(1).max(1);
            let rows_per_page = (DS41_PARK_PAGE_TOKENS / ratio).max(1);
            let is_r2 = ratio == 2;
            let ratio2_idx = if is_r2 {
                let idx = r2_count;
                r2_count += 1;
                Some(idx)
            } else {
                None
            };
            sources.push(KvSourceSpec {
                layer,
                ratio,
                rows_per_page,
                comp_row_bytes,
                comp_page_bytes: rows_per_page * comp_row_bytes,
                idxk_row_bytes,
                idxk_page_bytes: rows_per_page * idxk_row_bytes,
                is_ratio2: is_r2,
                ratio2_idx,
            });
        }

        let mut layer_to_source_idx = vec![None; meta.num_layers];
        for (l, slot) in layer_to_source_idx.iter_mut().enumerate() {
            if let Some(src_l) = meta.kv_source_for_layer(l) {
                *slot = sources.iter().position(|s| s.layer == src_l);
            }
        }

        let pages_per_superblock = if sources.is_empty() {
            1024
        } else {
            let per_page_sum: usize = sources
                .iter()
                .map(|s| s.comp_page_bytes + s.idxk_page_bytes)
                .sum();
            let align_slack: usize = sources
                .iter()
                .map(|s| s.comp_page_bytes + s.idxk_page_bytes)
                .sum();
            if arena_superblock_bytes <= align_slack + per_page_sum {
                return Err(ModelError::InvalidConfig(format!(
                    "arena_superblock_bytes {arena_superblock_bytes} too small for one KV page ({per_page_sum} B)"
                )));
            }
            ((arena_superblock_bytes - align_slack) / per_page_sum).max(1)
        };

        let raw_cap = meta.sliding_window + DS41_SWA_SLACK;
        let mut slots = Vec::with_capacity(max_slots.max(1));
        for _ in 0..max_slots.max(1) {
            slots.push(Self::alloc_slot_gpu(
                rt,
                meta.num_layers,
                meta.head_dim,
                raw_cap,
                r2_count,
                sources.len(),
            )?);
        }

        Ok(Self {
            num_layers: meta.num_layers,
            head_dim: meta.head_dim,
            indexer_dim: meta.indexer_head_dim,
            sliding_window: meta.sliding_window,
            raw_cap,
            max_slots: max_slots.max(1),
            max_context_len,
            arena_base_ptr,
            sources,
            layer_to_source_idx,
            pages_per_superblock,
            pages: Vec::new(),
            free_pages: Vec::new(),
            slots,
            park_staging: None,
        })
    }

    fn alloc_slot_gpu(
        rt: &Arc<CudaRuntime>,
        num_layers: usize,
        head_dim: usize,
        raw_cap: usize,
        r2_count: usize,
        num_sources: usize,
    ) -> Result<Ds41SlotRunningGpu, ModelError> {
        let mut swa_off = 0usize;
        let mut swa_layer_ring_offs = Vec::with_capacity(num_layers);
        let mut swa_layer_pos_offs = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            let r_off = align_up(swa_off, TENSOR_ALIGN);
            let p_off = align_up(r_off + raw_cap * head_dim * 2, TENSOR_ALIGN);
            swa_off = align_up(p_off + raw_cap * 4, TENSOR_ALIGN);
            swa_layer_ring_offs.push(r_off);
            swa_layer_pos_offs.push(p_off);
        }
        let swa_total = swa_off.max(TENSOR_ALIGN);
        let swa_buf = GpuBuffer::alloc(rt, swa_total)?;
        let mut init_swa = vec![0u8; swa_total];
        for &p_off in &swa_layer_pos_offs {
            for i in 0..raw_cap {
                init_swa[p_off + i * 4..p_off + (i + 1) * 4]
                    .copy_from_slice(&(-1i32).to_le_bytes());
            }
        }
        swa_buf.copy_from_slice_sync(0, &init_swa)?;

        let mut r2_off = 0usize;
        let mut r2_st_kv_offs = Vec::with_capacity(r2_count);
        let mut r2_st_sc_offs = Vec::with_capacity(r2_count);
        let mut r2_hist_kv_offs = Vec::with_capacity(r2_count);
        let mut r2_hist_sc_offs = Vec::with_capacity(r2_count);
        for _ in 0..r2_count {
            let kv_o = align_up(r2_off, TENSOR_ALIGN);
            let sc_o = align_up(kv_o + 2 * head_dim * 4, TENSOR_ALIGN);
            let hkv_o = align_up(sc_o + 2 * head_dim * 4, TENSOR_ALIGN);
            let hsc_o = align_up(hkv_o + DS41_SWA_SLACK * head_dim * 4, TENSOR_ALIGN);
            r2_off = align_up(hsc_o + DS41_SWA_SLACK * head_dim * 4, TENSOR_ALIGN);
            r2_st_kv_offs.push(kv_o);
            r2_st_sc_offs.push(sc_o);
            r2_hist_kv_offs.push(hkv_o);
            r2_hist_sc_offs.push(hsc_o);
        }
        let r2_buf = if r2_off > 0 {
            let buf = GpuBuffer::alloc(rt, r2_off)?;
            let mut init_r2 = vec![0u8; r2_off];
            let neg_sc = vec![-1.0e30f32; 2 * head_dim];
            let neg_hsc = vec![-1.0e30f32; DS41_SWA_SLACK * head_dim];
            for idx in 0..r2_count {
                let sc_o = r2_st_sc_offs[idx];
                let hsc_o = r2_hist_sc_offs[idx];
                write_f32_le(&neg_sc, &mut init_r2[sc_o..sc_o + 2 * head_dim * 4]);
                write_f32_le(
                    &neg_hsc,
                    &mut init_r2[hsc_o..hsc_o + DS41_SWA_SLACK * head_dim * 4],
                );
            }
            buf.copy_from_slice_sync(0, &init_r2)?;
            buf
        } else {
            GpuBuffer::empty(rt)
        };

        let mut comp_bt_gpu = Vec::with_capacity(num_sources);
        let mut idxk_bt_gpu = Vec::with_capacity(num_sources);
        for _ in 0..num_sources {
            comp_bt_gpu.push(GpuBuffer::empty(rt));
            idxk_bt_gpu.push(GpuBuffer::empty(rt));
        }

        Ok(Ds41SlotRunningGpu {
            seq_len: 0,
            page_handles: Vec::new(),
            swa_buf,
            swa_layer_ring_offs,
            swa_layer_pos_offs,
            swa_pos_shadow: vec![vec![-1i32; raw_cap]; num_layers],
            r2_buf,
            r2_st_kv_offs,
            r2_st_sc_offs,
            r2_hist_kv_offs,
            r2_hist_sc_offs,
            r2_hist_pos: vec![[-1; DS41_SWA_SLACK]; r2_count],
            comp_bt_gpu,
            idxk_bt_gpu,
            bt_alloc_gen: NEXT_DS41_BT_GEN.fetch_add(1, Ordering::Relaxed),
            bt_dirty: true,
            checkpoints: BTreeMap::new(),
            pinned_ckpt_pos: None,
        })
    }

    pub fn running_gpu_bytes(&self) -> usize {
        self.slots
            .iter()
            .map(|s| {
                s.swa_buf.len()
                    + s.r2_buf.len()
                    + s.comp_bt_gpu.iter().map(GpuBuffer::len).sum::<usize>()
                    + s.idxk_bt_gpu.iter().map(GpuBuffer::len).sum::<usize>()
            })
            .sum()
    }

    pub fn validate_slot(&self, seq_slot: usize) -> Result<(), ModelError> {
        if seq_slot >= self.slots.len() {
            return Err(ModelError::InvalidConfig(format!(
                "seq_slot {seq_slot} >= max_slots {}",
                self.slots.len()
            )));
        }
        Ok(())
    }

    pub fn layer_swa_ptrs(&self, seq_slot: usize, layer: usize) -> (CuDevicePtr, CuDevicePtr) {
        let s = &self.slots[seq_slot];
        let base = s.swa_buf.dev_ptr();
        (
            base + s.swa_layer_ring_offs[layer] as u64,
            base + s.swa_layer_pos_offs[layer] as u64,
        )
    }

    pub fn ratio2_state_ptrs(&self, seq_slot: usize, r2_idx: usize) -> (CuDevicePtr, CuDevicePtr) {
        let s = &self.slots[seq_slot];
        let base = s.r2_buf.dev_ptr();
        (
            base + s.r2_st_kv_offs[r2_idx] as u64,
            base + s.r2_st_sc_offs[r2_idx] as u64,
        )
    }

    pub fn ratio2_hist_ptrs(&self, seq_slot: usize, r2_idx: usize) -> (CuDevicePtr, CuDevicePtr) {
        let s = &self.slots[seq_slot];
        let base = s.r2_buf.dev_ptr();
        (
            base + s.r2_hist_kv_offs[r2_idx] as u64,
            base + s.r2_hist_sc_offs[r2_idx] as u64,
        )
    }

    pub fn record_ratio2_history_positions(
        &mut self,
        seq_slot: usize,
        r2_idx: usize,
        pos0: usize,
        count: usize,
    ) {
        let keep = count.min(DS41_SWA_SLACK);
        if keep == 0 {
            return;
        }
        let first_p = pos0 + (count - keep);
        let pos_ring = &mut self.slots[seq_slot].r2_hist_pos[r2_idx];
        for j in 0..keep {
            let p = first_p + j;
            pos_ring[p % DS41_SWA_SLACK] = p as i32;
        }
    }

    pub fn record_swa_positions(
        &mut self,
        seq_slot: usize,
        layer: usize,
        pos0: usize,
        count: usize,
    ) {
        let s = &mut self.slots[seq_slot];
        let rp = &mut s.swa_pos_shadow[layer];
        for t in 0..count {
            let p = (pos0 + t) as i32;
            let rslot = p.rem_euclid(self.raw_cap as i32) as usize;
            rp[rslot] = p;
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_ratio2_history_gpu_async(
        &mut self,
        rt: &CudaRuntime,
        stream: CuStream,
        seq_slot: usize,
        r2_idx: usize,
        pos0: usize,
        count: usize,
        cur_kv_ptr: CuDevicePtr,
        cur_sc_ptr: CuDevicePtr,
    ) -> Result<(), ModelError> {
        let keep = count.min(DS41_SWA_SLACK);
        if keep == 0 {
            return Ok(());
        }
        let skip = count - keep;
        let row_bytes = self.head_dim * 4;
        let s = &mut self.slots[seq_slot];
        let base = s.r2_buf.dev_ptr();
        let hist_kv_base = base + s.r2_hist_kv_offs[r2_idx] as u64;
        let hist_sc_base = base + s.r2_hist_sc_offs[r2_idx] as u64;
        let first_p = pos0 + skip;
        let first_hslot = first_p % DS41_SWA_SLACK;
        let first_run = keep.min(DS41_SWA_SLACK - first_hslot);
        let second_run = keep - first_run;

        rt.copy_dtod_async(
            hist_kv_base + (first_hslot * row_bytes) as u64,
            cur_kv_ptr + (skip * row_bytes) as u64,
            first_run * row_bytes,
            stream,
        )?;
        rt.copy_dtod_async(
            hist_sc_base + (first_hslot * row_bytes) as u64,
            cur_sc_ptr + (skip * row_bytes) as u64,
            first_run * row_bytes,
            stream,
        )?;
        if second_run > 0 {
            let second_src_row = skip + first_run;
            rt.copy_dtod_async(
                hist_kv_base,
                cur_kv_ptr + (second_src_row * row_bytes) as u64,
                second_run * row_bytes,
                stream,
            )?;
            rt.copy_dtod_async(
                hist_sc_base,
                cur_sc_ptr + (second_src_row * row_bytes) as u64,
                second_run * row_bytes,
                stream,
            )?;
        }

        let pos_ring = &mut s.r2_hist_pos[r2_idx];
        for j in 0..keep {
            let p = first_p + j;
            pos_ring[p % DS41_SWA_SLACK] = p as i32;
        }
        Ok(())
    }

    fn release_page_handle(&mut self, handle: usize) {
        let page = &mut self.pages[handle];
        if page.refcount > 1 {
            page.refcount -= 1;
        } else {
            page.refcount = 0;
            self.free_pages.push(handle);
        }
    }

    fn carve_new_kv_superblock(
        &mut self,
        rt: &Arc<CudaRuntime>,
        vram_vmm: &mut BrokeredVmmArena,
        arena: &mut TwoSidedSuperblockArena,
        expert_cache: &mut ExpertCacheBank,
        expert_cache_reclaimed: &mut bool,
    ) -> Result<(), ModelError> {
        if arena.free_blocks() == 0 {
            let freed = reclaim_expert_sbs(arena, expert_cache, 1);
            if freed > 0 {
                *expert_cache_reclaimed = true;
            }
        }
        let mut outcome = KvSlabMapOutcome::default();
        ensure_two_sided_kv_sbs_mapped(rt, vram_vmm, arena, expert_cache, 1, &mut outcome)?;
        if outcome.reclaimed_experts {
            *expert_cache_reclaimed = true;
        }
        let (sb_idx, sb_ptr) = arena.alloc_kv_block()?;
        rt.memset_async(sb_ptr, 0, arena.superblock_bytes, rt.compute_stream)?;
        rt.blocking_sync_compute()?;

        let sb_byte_off = sb_idx * arena.superblock_bytes;
        let sb_byte_end = sb_byte_off + arena.superblock_bytes;
        let p_cnt = self.pages_per_superblock;

        let mut cur = sb_byte_off;
        let mut base_comp_ids = Vec::with_capacity(self.sources.len());
        let mut base_idxk_ids = Vec::with_capacity(self.sources.len());
        let mut base_comp_ptrs = Vec::with_capacity(self.sources.len());
        let mut base_idxk_ptrs = Vec::with_capacity(self.sources.len());

        for src in &self.sources {
            let comp_off = cur.next_multiple_of(src.comp_page_bytes);
            cur = comp_off + p_cnt * src.comp_page_bytes;
            let idxk_off = cur.next_multiple_of(src.idxk_page_bytes);
            cur = idxk_off + p_cnt * src.idxk_page_bytes;
            if cur > sb_byte_end {
                return Err(ModelError::InvalidConfig(
                    "KV superblock page carving exceeded superblock boundary".into(),
                ));
            }
            base_comp_ids.push(
                u32::try_from(comp_off / src.comp_page_bytes)
                    .map_err(|_| ModelError::InvalidConfig("comp_page_id u32 overflow".into()))?,
            );
            base_idxk_ids.push(
                u32::try_from(idxk_off / src.idxk_page_bytes)
                    .map_err(|_| ModelError::InvalidConfig("idxk_page_id u32 overflow".into()))?,
            );
            base_comp_ptrs.push(self.arena_base_ptr + comp_off as u64);
            base_idxk_ptrs.push(self.arena_base_ptr + idxk_off as u64);
        }

        let first_handle = self.pages.len();
        for k in 0..p_cnt {
            let mut comp_page_ids = Vec::with_capacity(self.sources.len());
            let mut idxk_page_ids = Vec::with_capacity(self.sources.len());
            let mut comp_ptrs = Vec::with_capacity(self.sources.len());
            let mut idxk_ptrs = Vec::with_capacity(self.sources.len());
            for (si, src) in self.sources.iter().enumerate() {
                comp_page_ids.push(base_comp_ids[si] + k as u32);
                idxk_page_ids.push(base_idxk_ids[si] + k as u32);
                comp_ptrs.push(base_comp_ptrs[si] + (k * src.comp_page_bytes) as u64);
                idxk_ptrs.push(base_idxk_ptrs[si] + (k * src.idxk_page_bytes) as u64);
            }
            self.pages.push(PhysicalKvPage {
                comp_page_ids,
                idxk_page_ids,
                comp_ptrs,
                idxk_ptrs,
                refcount: 0,
            });
        }
        for k in (0..p_cnt).rev() {
            self.free_pages.push(first_handle + k);
        }
        Ok(())
    }

    fn alloc_fresh_page(
        &mut self,
        rt: &Arc<CudaRuntime>,
        vram_vmm: &mut BrokeredVmmArena,
        arena: &mut TwoSidedSuperblockArena,
        expert_cache: &mut ExpertCacheBank,
        expert_cache_reclaimed: &mut bool,
    ) -> Result<usize, ModelError> {
        if self.free_pages.is_empty() {
            self.carve_new_kv_superblock(
                rt,
                vram_vmm,
                arena,
                expert_cache,
                expert_cache_reclaimed,
            )?;
        }
        let h = self
            .free_pages
            .pop()
            .ok_or(ModelError::Cuda(caldera_cuda::CudaError::OutOfArena))?;
        self.pages[h].refcount = 1;
        for (si, src) in self.sources.iter().enumerate() {
            let cp = self.pages[h].comp_ptrs[si];
            let ip = self.pages[h].idxk_ptrs[si];
            rt.memset_async(cp, 0, src.comp_page_bytes, rt.compute_stream)?;
            rt.memset_async(ip, 0, src.idxk_page_bytes, rt.compute_stream)?;
        }
        Ok(h)
    }

    fn copy_page_d2d(
        &self,
        rt: &CudaRuntime,
        src_h: usize,
        dst_h: usize,
    ) -> Result<(), ModelError> {
        let src_p = &self.pages[src_h];
        let dst_p = &self.pages[dst_h];
        for (si, spec) in self.sources.iter().enumerate() {
            rt.copy_dtod_async(
                dst_p.comp_ptrs[si],
                src_p.comp_ptrs[si],
                spec.comp_page_bytes,
                rt.compute_stream,
            )?;
            rt.copy_dtod_async(
                dst_p.idxk_ptrs[si],
                src_p.idxk_ptrs[si],
                spec.idxk_page_bytes,
                rt.compute_stream,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ensure_pages_for_range(
        &mut self,
        rt: &Arc<CudaRuntime>,
        vram_vmm: &mut BrokeredVmmArena,
        arena: &mut TwoSidedSuperblockArena,
        expert_cache: &mut ExpertCacheBank,
        seq_slot: usize,
        pos0: usize,
        count: usize,
    ) -> Result<bool, ModelError> {
        self.validate_slot(seq_slot)?;
        let new_len = pos0 + count;
        if new_len > self.max_context_len {
            return Err(ModelError::InvalidConfig(format!(
                "sequence length {new_len} exceeds max_context_len {}",
                self.max_context_len
            )));
        }
        if self.sources.is_empty() || new_len == 0 {
            return Ok(false);
        }
        let needed_pages = new_len.div_ceil(DS41_PARK_PAGE_TOKENS);
        let first_write_page = pos0 / DS41_PARK_PAGE_TOKENS;
        let mut reclaimed = false;

        let cur_pages = self.slots[seq_slot].page_handles.len();
        for p_idx in first_write_page..cur_pages.min(needed_pages) {
            let h = self.slots[seq_slot].page_handles[p_idx];
            if self.pages[h].refcount > 1 {
                let fresh =
                    self.alloc_fresh_page(rt, vram_vmm, arena, expert_cache, &mut reclaimed)?;
                self.copy_page_d2d(rt, h, fresh)?;
                self.pages[h].refcount -= 1;
                self.slots[seq_slot].page_handles[p_idx] = fresh;
                self.slots[seq_slot].bt_dirty = true;
            }
        }
        while self.slots[seq_slot].page_handles.len() < needed_pages {
            let fresh = self.alloc_fresh_page(rt, vram_vmm, arena, expert_cache, &mut reclaimed)?;
            self.slots[seq_slot].page_handles.push(fresh);
            self.slots[seq_slot].bt_dirty = true;
        }

        if self.slots[seq_slot].bt_dirty {
            self.sync_slot_block_tables(rt, seq_slot)?;
        }
        Ok(reclaimed)
    }

    pub fn sync_slot_block_tables(
        &mut self,
        rt: &Arc<CudaRuntime>,
        seq_slot: usize,
    ) -> Result<(), ModelError> {
        let n_pages = self.slots[seq_slot].page_handles.len();
        if n_pages == 0 || self.sources.is_empty() {
            self.slots[seq_slot].bt_dirty = false;
            return Ok(());
        }
        let need_bytes = (n_pages * 4).next_power_of_two().max(1024);
        let mut reallocated = false;
        for si in 0..self.sources.len() {
            let mut comp_raw = vec![0u8; n_pages * 4];
            let mut idxk_raw = vec![0u8; n_pages * 4];
            for (pi, &h) in self.slots[seq_slot].page_handles.iter().enumerate() {
                comp_raw[pi * 4..(pi + 1) * 4]
                    .copy_from_slice(&self.pages[h].comp_page_ids[si].to_le_bytes());
                idxk_raw[pi * 4..(pi + 1) * 4]
                    .copy_from_slice(&self.pages[h].idxk_page_ids[si].to_le_bytes());
            }
            if self.slots[seq_slot].comp_bt_gpu[si].len() < need_bytes {
                self.slots[seq_slot].comp_bt_gpu[si] = GpuBuffer::alloc(rt, need_bytes)?;
                reallocated = true;
            }
            if self.slots[seq_slot].idxk_bt_gpu[si].len() < need_bytes {
                self.slots[seq_slot].idxk_bt_gpu[si] = GpuBuffer::alloc(rt, need_bytes)?;
                reallocated = true;
            }
            self.slots[seq_slot].comp_bt_gpu[si].copy_from_slice_sync(0, &comp_raw)?;
            self.slots[seq_slot].idxk_bt_gpu[si].copy_from_slice_sync(0, &idxk_raw)?;
        }
        if reallocated {
            self.slots[seq_slot].bt_alloc_gen = NEXT_DS41_BT_GEN.fetch_add(1, Ordering::Relaxed);
        }
        self.slots[seq_slot].bt_dirty = false;
        Ok(())
    }

    pub fn source_block_tables(
        &self,
        seq_slot: usize,
        source_idx: usize,
    ) -> (CuDevicePtr, CuDevicePtr) {
        let s = &self.slots[seq_slot];
        (
            s.comp_bt_gpu[source_idx].dev_ptr(),
            s.idxk_bt_gpu[source_idx].dev_ptr(),
        )
    }

    pub fn reset_slot(&mut self, rt: &CudaRuntime, seq_slot: usize) -> Result<(), ModelError> {
        self.validate_slot(seq_slot)?;
        let handles: Vec<usize> = std::mem::take(&mut self.slots[seq_slot].page_handles);
        for h in handles {
            self.release_page_handle(h);
        }
        let s = &mut self.slots[seq_slot];
        s.seq_len = 0;
        s.bt_dirty = true;
        s.checkpoints.clear();
        s.pinned_ckpt_pos = None;
        let mut init_swa = vec![0u8; s.swa_buf.len()];
        for &p_off in &s.swa_layer_pos_offs {
            for i in 0..self.raw_cap {
                init_swa[p_off + i * 4..p_off + (i + 1) * 4]
                    .copy_from_slice(&(-1i32).to_le_bytes());
            }
        }
        s.swa_buf.copy_from_slice_sync(0, &init_swa)?;
        for rp in &mut s.swa_pos_shadow {
            rp.fill(-1);
        }
        if !s.r2_buf.is_empty() {
            let mut init_r2 = vec![0u8; s.r2_buf.len()];
            let neg_sc = vec![-1.0e30f32; 2 * self.head_dim];
            let neg_hsc = vec![-1.0e30f32; DS41_SWA_SLACK * self.head_dim];
            for idx in 0..s.r2_st_sc_offs.len() {
                let sc_o = s.r2_st_sc_offs[idx];
                let hsc_o = s.r2_hist_sc_offs[idx];
                write_f32_le(&neg_sc, &mut init_r2[sc_o..sc_o + 2 * self.head_dim * 4]);
                write_f32_le(
                    &neg_hsc,
                    &mut init_r2[hsc_o..hsc_o + DS41_SWA_SLACK * self.head_dim * 4],
                );
            }
            s.r2_buf.copy_from_slice_sync(0, &init_r2)?;
        }
        s.r2_hist_pos.fill([-1; DS41_SWA_SLACK]);
        let _ = rt;
        Ok(())
    }

    pub fn rewind_slot(
        &mut self,
        rt: &Arc<CudaRuntime>,
        seq_slot: usize,
        target_len: usize,
        engram: Option<&mut DeepSeek41EngramReader>,
        dspark_rewind: &mut Ds41DSparkRewindFn<'_>,
    ) -> Result<bool, ModelError> {
        self.validate_slot(seq_slot)?;
        let cur_len = self.slots[seq_slot].seq_len;
        if target_len > cur_len {
            return Ok(false);
        }
        if target_len == cur_len {
            return Ok(true);
        }
        if target_len == 0 {
            self.reset_slot(rt, seq_slot)?;
            if let Some(eng) = engram {
                eng.reset_history(seq_slot);
            }
            dspark_rewind(rt, seq_slot, 0, None)?;
            return Ok(true);
        }

        if let Some(ckpt) = self.slots[seq_slot].checkpoints.get(&target_len).cloned() {
            self.truncate_slot_pages(rt, seq_slot, target_len)?;
            self.restore_checkpoint_to_slot(rt, seq_slot, &ckpt, engram, dspark_rewind)?;
            self.slots[seq_slot]
                .checkpoints
                .retain(|&pos, _| pos <= target_len);
            return Ok(true);
        }

        if cur_len - target_len > DS41_SWA_SLACK {
            return Ok(false);
        }

        let r2_count = self.slots[seq_slot].r2_hist_pos.len();
        if r2_count > 0 {
            let p_start = target_len.saturating_sub(2);
            for hist_pos in self.slots[seq_slot].r2_hist_pos.iter().take(r2_count) {
                for p in p_start..target_len {
                    let hslot = p % DS41_SWA_SLACK;
                    if hist_pos[hslot] != p as i32 {
                        return Ok(false);
                    }
                }
            }
        }

        rt.blocking_sync_compute()?;
        self.truncate_slot_pages(rt, seq_slot, target_len)?;

        for l in 0..self.num_layers {
            for p in target_len..cur_len {
                let rslot = (p as i32).rem_euclid(self.raw_cap as i32) as usize;
                let restored = if p >= self.raw_cap {
                    (p - self.raw_cap) as i32
                } else {
                    -1
                };
                self.slots[seq_slot].swa_pos_shadow[l][rslot] = restored;
            }
            let p_off = self.slots[seq_slot].swa_layer_pos_offs[l];
            let mut raw = vec![0u8; self.raw_cap * 4];
            for (i, &pv) in self.slots[seq_slot].swa_pos_shadow[l].iter().enumerate() {
                raw[i * 4..(i + 1) * 4].copy_from_slice(&pv.to_le_bytes());
            }
            self.slots[seq_slot]
                .swa_buf
                .copy_from_slice_sync(p_off, &raw)?;
        }

        if r2_count > 0 {
            let d = self.head_dim;
            let row_bytes = d * 4;
            let p_start = target_len.saturating_sub(2);
            if target_len < 2 {
                let zero_kv = vec![0u8; 2 * row_bytes];
                let neg_sc = vec![-1.0e30f32; 2 * d];
                let mut neg_sc_raw = vec![0u8; 2 * row_bytes];
                write_f32_le(&neg_sc, &mut neg_sc_raw);
                for r2_idx in 0..r2_count {
                    let kv_off = self.slots[seq_slot].r2_st_kv_offs[r2_idx];
                    let sc_off = self.slots[seq_slot].r2_st_sc_offs[r2_idx];
                    self.slots[seq_slot]
                        .r2_buf
                        .copy_from_slice_sync(kv_off, &zero_kv)?;
                    self.slots[seq_slot]
                        .r2_buf
                        .copy_from_slice_sync(sc_off, &neg_sc_raw)?;
                }
            }
            let base = self.slots[seq_slot].r2_buf.dev_ptr();
            for r2_idx in 0..r2_count {
                let st_kv_base = base + self.slots[seq_slot].r2_st_kv_offs[r2_idx] as u64;
                let st_sc_base = base + self.slots[seq_slot].r2_st_sc_offs[r2_idx] as u64;
                let h_kv_base = base + self.slots[seq_slot].r2_hist_kv_offs[r2_idx] as u64;
                let h_sc_base = base + self.slots[seq_slot].r2_hist_sc_offs[r2_idx] as u64;
                for p in p_start..target_len {
                    let hslot = p % DS41_SWA_SLACK;
                    let parity = p & 1;
                    rt.copy_dtod_async(
                        st_kv_base + (parity * row_bytes) as u64,
                        h_kv_base + (hslot * row_bytes) as u64,
                        row_bytes,
                        rt.compute_stream,
                    )?;
                    rt.copy_dtod_async(
                        st_sc_base + (parity * row_bytes) as u64,
                        h_sc_base + (hslot * row_bytes) as u64,
                        row_bytes,
                        rt.compute_stream,
                    )?;
                }
                for p in target_len..cur_len {
                    self.slots[seq_slot].r2_hist_pos[r2_idx][p % DS41_SWA_SLACK] = -1;
                }
            }
        }

        if let Some(eng) = engram {
            eng.clone_history_prefix(seq_slot, seq_slot, target_len);
        }
        dspark_rewind(rt, seq_slot, target_len, None)?;

        self.slots[seq_slot].seq_len = target_len;
        self.slots[seq_slot]
            .checkpoints
            .retain(|&pos, _| pos <= target_len);
        Ok(true)
    }

    fn truncate_slot_pages(
        &mut self,
        rt: &Arc<CudaRuntime>,
        seq_slot: usize,
        target_len: usize,
    ) -> Result<(), ModelError> {
        let keep_pages = target_len.div_ceil(DS41_PARK_PAGE_TOKENS);
        let mut changed = false;
        while self.slots[seq_slot].page_handles.len() > keep_pages {
            if let Some(h) = self.slots[seq_slot].page_handles.pop() {
                self.release_page_handle(h);
                changed = true;
            }
        }
        if changed {
            self.slots[seq_slot].bt_dirty = true;
            self.sync_slot_block_tables(rt, seq_slot)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn clone_prefix(
        &mut self,
        rt: &Arc<CudaRuntime>,
        vram_vmm: &mut BrokeredVmmArena,
        arena: &mut TwoSidedSuperblockArena,
        expert_cache: &mut ExpertCacheBank,
        src_slot: usize,
        dst_slot: usize,
        prefix_len: usize,
        engram: Option<&mut DeepSeek41EngramReader>,
        dspark_clone: &mut Ds41DSparkCloneFn<'_>,
        dspark_export: &Ds41DSparkExportFn<'_>,
    ) -> Result<(bool, bool), ModelError> {
        self.validate_slot(src_slot)?;
        self.validate_slot(dst_slot)?;
        if src_slot == dst_slot {
            let mut dspark_rw = |rt_c: &CudaRuntime, sl: usize, tl: usize, blob: Option<&[u8]>| {
                if let Some(b) = blob {
                    dspark_clone(rt_c, sl, sl, tl, Some(b))
                } else {
                    dspark_clone(rt_c, sl, sl, tl, None)
                }
            };
            let ok = self.rewind_slot(rt, src_slot, prefix_len, engram, &mut dspark_rw)?;
            return Ok((ok, false));
        }

        let src_len = self.slots[src_slot].seq_len;
        if prefix_len > src_len {
            return Ok((false, false));
        }
        if prefix_len == 0 {
            self.reset_slot(rt, dst_slot)?;
            if let Some(eng) = engram {
                eng.reset_history(dst_slot);
            }
            dspark_clone(rt, src_slot, dst_slot, 0, None)?;
            return Ok((true, false));
        }

        let exact_ckpt = if prefix_len < src_len {
            let ckpt = self.slots[src_slot].checkpoints.get(&prefix_len).cloned();
            if ckpt.is_none() && src_len - prefix_len > DS41_SWA_SLACK {
                return Ok((false, false));
            }
            ckpt
        } else {
            None
        };

        rt.blocking_sync_compute()?;
        self.reset_slot(rt, dst_slot)?;

        let full_pages = prefix_len / DS41_PARK_PAGE_TOKENS;
        let total_pages = prefix_len.div_ceil(DS41_PARK_PAGE_TOKENS);
        let mut reclaimed = false;

        for p_idx in 0..full_pages {
            let h = self.slots[src_slot].page_handles[p_idx];
            self.pages[h].refcount += 1;
            self.slots[dst_slot].page_handles.push(h);
        }
        if total_pages > full_pages {
            let src_h = self.slots[src_slot].page_handles[full_pages];
            let fresh = self.alloc_fresh_page(rt, vram_vmm, arena, expert_cache, &mut reclaimed)?;
            self.copy_page_d2d(rt, src_h, fresh)?;
            self.slots[dst_slot].page_handles.push(fresh);
        }
        self.slots[dst_slot].bt_dirty = true;
        self.sync_slot_block_tables(rt, dst_slot)?;

        if let Some(ckpt) = exact_ckpt {
            let mut dspark_rw = |rt_c: &CudaRuntime, sl: usize, tl: usize, blob: Option<&[u8]>| {
                dspark_clone(rt_c, src_slot, sl, tl, blob)
            };
            self.restore_checkpoint_to_slot(rt, dst_slot, &ckpt, engram, &mut dspark_rw)?;
            if prefix_len > 0 && prefix_len.is_multiple_of(DS41_PARK_PAGE_TOKENS) {
                self.slots[dst_slot].checkpoints.insert(prefix_len, ckpt);
            }
        } else {
            let swa_len = self.slots[src_slot].swa_buf.len();
            rt.copy_dtod_async(
                self.slots[dst_slot].swa_buf.dev_ptr(),
                self.slots[src_slot].swa_buf.dev_ptr(),
                swa_len,
                rt.compute_stream,
            )?;
            let r2_len = self.slots[src_slot].r2_buf.len();
            if r2_len > 0 {
                rt.copy_dtod_async(
                    self.slots[dst_slot].r2_buf.dev_ptr(),
                    self.slots[src_slot].r2_buf.dev_ptr(),
                    r2_len,
                    rt.compute_stream,
                )?;
            }
            rt.blocking_sync_compute()?;
            self.slots[dst_slot].swa_pos_shadow = self.slots[src_slot].swa_pos_shadow.clone();
            self.slots[dst_slot].r2_hist_pos = self.slots[src_slot].r2_hist_pos.clone();
            self.slots[dst_slot].seq_len = src_len;
            let copied_ckpts: BTreeMap<usize, Arc<Ds41RunningCheckpoint>> = self.slots[src_slot]
                .checkpoints
                .iter()
                .filter(|&(&pos, _)| pos <= prefix_len)
                .map(|(&pos, ck)| (pos, Arc::clone(ck)))
                .collect();
            self.slots[dst_slot].checkpoints = copied_ckpts;
            if let Some(eng) = engram {
                eng.clone_history_prefix(src_slot, dst_slot, prefix_len);
                let _ = dspark_export;
            }
            dspark_clone(rt, src_slot, dst_slot, src_len, None)?;
            if prefix_len < src_len {
                let mut dspark_rw =
                    |rt_c: &CudaRuntime, sl: usize, tl: usize, blob: Option<&[u8]>| {
                        dspark_clone(rt_c, sl, sl, tl, blob)
                    };
                let ok = self.rewind_slot(rt, dst_slot, prefix_len, None, &mut dspark_rw)?;
                if !ok {
                    return Ok((false, reclaimed));
                }
            }
        }

        Ok((true, reclaimed))
    }

    pub fn save_page_boundary_checkpoint(
        &mut self,
        rt: &CudaRuntime,
        seq_slot: usize,
        engram: Option<&DeepSeek41EngramReader>,
        dspark_bytes: Vec<u8>,
    ) -> Result<(), ModelError> {
        let pos = self.slots[seq_slot].seq_len;
        if pos == 0 || !pos.is_multiple_of(DS41_PARK_PAGE_TOKENS) {
            return Ok(());
        }
        let ckpt = self.capture_checkpoint(rt, seq_slot, engram, dspark_bytes)?;
        self.slots[seq_slot].checkpoints.insert(pos, Arc::new(ckpt));
        while self.slots[seq_slot].checkpoints.len() > 8 {
            let pinned = self.slots[seq_slot].pinned_ckpt_pos;
            let drop_key = self.slots[seq_slot]
                .checkpoints
                .keys()
                .copied()
                .find(|&k| Some(k) != pinned);
            if let Some(k) = drop_key {
                self.slots[seq_slot].checkpoints.remove(&k);
            } else {
                break;
            }
        }
        Ok(())
    }

    pub fn capture_checkpoint(
        &self,
        rt: &CudaRuntime,
        seq_slot: usize,
        engram: Option<&DeepSeek41EngramReader>,
        dspark_bytes: Vec<u8>,
    ) -> Result<Ds41RunningCheckpoint, ModelError> {
        rt.blocking_sync_compute()?;
        let s = &self.slots[seq_slot];
        let swa_bytes = self.export_slot_swa_bytes(s)?;
        let r2_bytes = self.export_slot_r2_bytes(s)?;
        let eng_tail = engram
            .map(|e| e.export_history_tail(seq_slot))
            .unwrap_or_default();
        Ok(Ds41RunningCheckpoint {
            token_count: s.seq_len,
            swa_bytes,
            r2_bytes,
            eng_tail,
            dspark_bytes,
        })
    }

    fn export_slot_swa_bytes(&self, s: &Ds41SlotRunningGpu) -> Result<Vec<u8>, ModelError> {
        let mut raw_gpu = vec![0u8; s.swa_buf.len()];
        s.swa_buf.copy_to_slice_sync(0, &mut raw_gpu)?;
        let ring_bytes = self.raw_cap * self.head_dim * 2;
        let pos_bytes = self.raw_cap * 4;
        let mut out = Vec::with_capacity(self.num_layers * (ring_bytes + pos_bytes));
        for l in 0..self.num_layers {
            let r_off = s.swa_layer_ring_offs[l];
            let p_off = s.swa_layer_pos_offs[l];
            out.extend_from_slice(&raw_gpu[r_off..r_off + ring_bytes]);
            out.extend_from_slice(&raw_gpu[p_off..p_off + pos_bytes]);
        }
        Ok(out)
    }

    fn import_slot_swa_bytes(&mut self, seq_slot: usize, blob: &[u8]) -> Result<(), ModelError> {
        let ring_bytes = self.raw_cap * self.head_dim * 2;
        let pos_bytes = self.raw_cap * 4;
        let expected = self.num_layers * (ring_bytes + pos_bytes);
        if blob.len() != expected {
            return Err(ModelError::ShapeMismatch(format!(
                "SWA running state len {} != expected {expected}",
                blob.len()
            )));
        }
        let s = &mut self.slots[seq_slot];
        let mut raw_gpu = vec![0u8; s.swa_buf.len()];
        let mut cur = 0usize;
        for l in 0..self.num_layers {
            let r_off = s.swa_layer_ring_offs[l];
            let p_off = s.swa_layer_pos_offs[l];
            raw_gpu[r_off..r_off + ring_bytes].copy_from_slice(&blob[cur..cur + ring_bytes]);
            cur += ring_bytes;
            let p_slice = &blob[cur..cur + pos_bytes];
            raw_gpu[p_off..p_off + pos_bytes].copy_from_slice(p_slice);
            for (i, &c) in p_slice.as_chunks::<4>().0.iter().enumerate() {
                s.swa_pos_shadow[l][i] = i32::from_le_bytes(c);
            }
            cur += pos_bytes;
        }
        s.swa_buf.copy_from_slice_sync(0, &raw_gpu)?;
        Ok(())
    }

    fn export_slot_r2_bytes(&self, s: &Ds41SlotRunningGpu) -> Result<Vec<u8>, ModelError> {
        let r2_count = s.r2_st_kv_offs.len();
        if r2_count == 0 {
            return Ok(Vec::new());
        }
        let mut raw_gpu = vec![0u8; s.r2_buf.len()];
        s.r2_buf.copy_to_slice_sync(0, &mut raw_gpu)?;
        let vec_bytes = 2 * self.head_dim * 4;
        let mut out = Vec::with_capacity(r2_count * vec_bytes * 2);
        for idx in 0..r2_count {
            let kv_o = s.r2_st_kv_offs[idx];
            let sc_o = s.r2_st_sc_offs[idx];
            out.extend_from_slice(&raw_gpu[kv_o..kv_o + vec_bytes]);
            out.extend_from_slice(&raw_gpu[sc_o..sc_o + vec_bytes]);
        }
        Ok(out)
    }

    fn import_slot_r2_bytes(
        &mut self,
        seq_slot: usize,
        token_count: usize,
        blob: &[u8],
    ) -> Result<(), ModelError> {
        let r2_count = self.slots[seq_slot].r2_st_kv_offs.len();
        let vec_bytes = 2 * self.head_dim * 4;
        let expected = r2_count * vec_bytes * 2;
        if blob.len() != expected {
            return Err(ModelError::ShapeMismatch(format!(
                "ratio2 running state len {} != expected {expected}",
                blob.len()
            )));
        }
        if r2_count == 0 {
            return Ok(());
        }
        let s = &mut self.slots[seq_slot];
        let mut raw_gpu = vec![0u8; s.r2_buf.len()];
        let neg_hsc = vec![-1.0e30f32; DS41_SWA_SLACK * self.head_dim];
        let mut cur = 0usize;
        let row_bytes = self.head_dim * 4;
        for idx in 0..r2_count {
            let kv_o = s.r2_st_kv_offs[idx];
            let sc_o = s.r2_st_sc_offs[idx];
            let hkv_o = s.r2_hist_kv_offs[idx];
            let hsc_o = s.r2_hist_sc_offs[idx];
            let kv_slice = &blob[cur..cur + vec_bytes];
            cur += vec_bytes;
            let sc_slice = &blob[cur..cur + vec_bytes];
            cur += vec_bytes;
            raw_gpu[kv_o..kv_o + vec_bytes].copy_from_slice(kv_slice);
            raw_gpu[sc_o..sc_o + vec_bytes].copy_from_slice(sc_slice);
            write_f32_le(
                &neg_hsc,
                &mut raw_gpu[hsc_o..hsc_o + DS41_SWA_SLACK * row_bytes],
            );

            s.r2_hist_pos[idx] = [-1; DS41_SWA_SLACK];
            if token_count > 0 {
                let p_start = token_count.saturating_sub(2);
                for p in p_start..token_count {
                    let parity = p & 1;
                    let hslot = p % DS41_SWA_SLACK;
                    raw_gpu[hkv_o + hslot * row_bytes..hkv_o + (hslot + 1) * row_bytes]
                        .copy_from_slice(&kv_slice[parity * row_bytes..(parity + 1) * row_bytes]);
                    raw_gpu[hsc_o + hslot * row_bytes..hsc_o + (hslot + 1) * row_bytes]
                        .copy_from_slice(&sc_slice[parity * row_bytes..(parity + 1) * row_bytes]);
                    s.r2_hist_pos[idx][hslot] = p as i32;
                }
            }
        }
        s.r2_buf.copy_from_slice_sync(0, &raw_gpu)?;
        Ok(())
    }

    fn restore_checkpoint_to_slot(
        &mut self,
        rt: &CudaRuntime,
        seq_slot: usize,
        ckpt: &Ds41RunningCheckpoint,
        engram: Option<&mut DeepSeek41EngramReader>,
        dspark_rewind: &mut Ds41DSparkRewindFn<'_>,
    ) -> Result<(), ModelError> {
        self.import_slot_swa_bytes(seq_slot, &ckpt.swa_bytes)?;
        self.import_slot_r2_bytes(seq_slot, ckpt.token_count, &ckpt.r2_bytes)?;
        if let Some(eng) = engram {
            eng.restore_history_tail_at(seq_slot, ckpt.token_count, &ckpt.eng_tail);
        }
        dspark_rewind(rt, seq_slot, ckpt.token_count, Some(&ckpt.dspark_bytes))?;
        self.slots[seq_slot].seq_len = ckpt.token_count;
        Ok(())
    }

    pub fn export_kv_page(
        &mut self,
        rt: &Arc<CudaRuntime>,
        seq_slot: usize,
        page_idx: usize,
    ) -> Result<Vec<u8>, ModelError> {
        self.validate_slot(seq_slot)?;
        let handle = *self.slots[seq_slot]
            .page_handles
            .get(page_idx)
            .ok_or_else(|| {
                ModelError::InvalidConfig(format!(
                    "export_kv_page page_idx {page_idx} out of bounds {}",
                    self.slots[seq_slot].page_handles.len()
                ))
            })?;
        if self.sources.is_empty() {
            return Ok(Vec::new());
        }
        let spans = self.page_spans_for_handle(handle);
        let mut pages =
            export_paged_kv_pages_staged(rt, &mut self.park_staging, &[spans.as_slice()])?;
        Ok(pages.pop().unwrap_or_default())
    }

    fn page_spans_for_handle(&self, handle: usize) -> Vec<PagedKvLayerSpan> {
        let p = &self.pages[handle];
        let mut spans = Vec::with_capacity(self.sources.len() * 2);
        for (si, spec) in self.sources.iter().enumerate() {
            debug_assert!(spec.comp_page_bytes.is_multiple_of(2));
            debug_assert!(spec.idxk_page_bytes.is_multiple_of(2));
            let comp_half = spec.comp_page_bytes / 2;
            let idxk_half = spec.idxk_page_bytes / 2;
            spans.push(PagedKvLayerSpan::new(
                p.comp_ptrs[si],
                p.comp_ptrs[si] + comp_half as u64,
                comp_half,
            ));
            spans.push(PagedKvLayerSpan::new(
                p.idxk_ptrs[si],
                p.idxk_ptrs[si] + idxk_half as u64,
                idxk_half,
            ));
        }
        spans
    }

    pub fn export_parked_running_state(
        &self,
        rt: &CudaRuntime,
        topology: &ModelTopology,
        seq_slot: usize,
        engram: Option<&DeepSeek41EngramReader>,
        dspark_bytes: Vec<u8>,
    ) -> Result<ParkedRunningStateBlob, ModelError> {
        self.validate_slot(seq_slot)?;
        let ckpt = self.capture_checkpoint(rt, seq_slot, engram, dspark_bytes)?;
        let eng_raw = serialize_engram_tail(&ckpt.eng_tail);
        Ok(encode_parked_running_state(
            DS41_RUNNING_STATE_MAGIC,
            topology,
            ckpt.token_count,
            &[
                &ckpt.swa_bytes,
                &ckpt.r2_bytes,
                &eng_raw,
                &ckpt.dspark_bytes,
            ],
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn restore_parked_pages_and_state(
        &mut self,
        rt: &Arc<CudaRuntime>,
        vram_vmm: &mut BrokeredVmmArena,
        arena: &mut TwoSidedSuperblockArena,
        expert_cache: &mut ExpertCacheBank,
        topology: &ModelTopology,
        seq_slot: usize,
        keep_pages: usize,
        pages: &[&[u8]],
        state: &ParkedRunningStateBlob,
        engram: Option<&mut DeepSeek41EngramReader>,
        dspark_restore: &mut Ds41DSparkRestoreFn<'_>,
    ) -> Result<(usize, bool), ModelError> {
        self.validate_slot(seq_slot)?;
        let live_len = self.slots[seq_slot].seq_len;
        if self.sources.is_empty() {
            if state.token_count > topology.max_context_len {
                return Err(ModelError::InvalidConfig(format!(
                    "restore token_count {} exceeds max_context_len {}",
                    state.token_count, topology.max_context_len
                )));
            }
        } else {
            validate_restore_page_counts(
                topology,
                keep_pages,
                pages.len(),
                state.token_count,
                live_len,
                DS41_PARK_PAGE_TOKENS,
            )?;
        }
        let sections = decode_parked_running_state(state, DS41_RUNNING_STATE_MAGIC, topology)?;
        if sections.len() != 4 {
            return Err(ModelError::InvalidConfig(format!(
                "DeepSeek-V4 running state expected 4 sections, got {}",
                sections.len()
            )));
        }
        let eng_tail = deserialize_engram_tail(sections[2])?;

        while self.slots[seq_slot].page_handles.len() > keep_pages {
            if let Some(h) = self.slots[seq_slot].page_handles.pop() {
                self.release_page_handle(h);
            }
        }
        let mut reclaimed = false;
        if !self.sources.is_empty() {
            let mut import_spans: Vec<Vec<PagedKvLayerSpan>> = Vec::with_capacity(pages.len());
            for _ in 0..pages.len() {
                let h = self.alloc_fresh_page(rt, vram_vmm, arena, expert_cache, &mut reclaimed)?;
                self.slots[seq_slot].page_handles.push(h);
                import_spans.push(self.page_spans_for_handle(h));
            }
            let pairs: Vec<(&[u8], &[PagedKvLayerSpan])> = pages
                .iter()
                .zip(import_spans.iter())
                .map(|(&blob, sp)| (blob, sp.as_slice()))
                .collect();
            import_paged_kv_pages_staged(rt, &mut self.park_staging, &pairs)?;
        }
        self.slots[seq_slot].bt_dirty = true;
        self.sync_slot_block_tables(rt, seq_slot)?;

        self.import_slot_swa_bytes(seq_slot, sections[0])?;
        self.import_slot_r2_bytes(seq_slot, state.token_count, sections[1])?;
        if let Some(eng) = engram {
            eng.restore_history_tail_at(seq_slot, state.token_count, &eng_tail);
        }
        dspark_restore(rt, seq_slot, state.token_count, sections[3])?;
        self.slots[seq_slot].seq_len = state.token_count;
        self.slots[seq_slot].checkpoints.clear();
        if state.token_count > 0 && state.token_count.is_multiple_of(DS41_PARK_PAGE_TOKENS) {
            self.slots[seq_slot].checkpoints.insert(
                state.token_count,
                Arc::new(Ds41RunningCheckpoint {
                    token_count: state.token_count,
                    swa_bytes: sections[0].to_vec(),
                    r2_bytes: sections[1].to_vec(),
                    eng_tail,
                    dspark_bytes: sections[3].to_vec(),
                }),
            );
        }
        self.slots[seq_slot].pinned_ckpt_pos = None;
        Ok((state.token_count, reclaimed))
    }

    pub fn export_all_slot_snapshots(
        &mut self,
        rt: &Arc<CudaRuntime>,
        topology: &ModelTopology,
        engram: Option<&DeepSeek41EngramReader>,
        dspark_export: &Ds41DSparkExportFn<'_>,
    ) -> Result<Vec<Ds41WarmSlotSnapshot>, ModelError> {
        let mut snaps = Vec::with_capacity(self.slots.len());
        for slot in 0..self.slots.len() {
            let seq_len = self.slots[slot].seq_len;
            let n_pages = self.slots[slot].page_handles.len();
            let mut pages = Vec::with_capacity(n_pages);
            for p_idx in 0..n_pages {
                pages.push(self.export_kv_page(rt, slot, p_idx)?);
            }
            let dspark_bytes = dspark_export(rt, slot)?;
            let running =
                self.export_parked_running_state(rt, topology, slot, engram, dspark_bytes)?;
            snaps.push(Ds41WarmSlotSnapshot {
                seq_len,
                pages,
                running,
            });
        }
        Ok(snaps)
    }

    pub fn clear_gpu_buffers(&mut self, rt: &Arc<CudaRuntime>) {
        self.pages.clear();
        self.free_pages.clear();
        self.park_staging = None;
        for s in &mut self.slots {
            s.page_handles.clear();
            s.swa_buf = GpuBuffer::empty(rt);
            s.r2_buf = GpuBuffer::empty(rt);
            for b in &mut s.comp_bt_gpu {
                *b = GpuBuffer::empty(rt);
            }
            for b in &mut s.idxk_bt_gpu {
                *b = GpuBuffer::empty(rt);
            }
            s.bt_alloc_gen = NEXT_DS41_BT_GEN.fetch_add(1, Ordering::Relaxed);
            s.checkpoints.clear();
        }
    }

    pub fn demote_all_slots(
        &mut self,
        rt: &Arc<CudaRuntime>,
        topology: &ModelTopology,
        engram: Option<&DeepSeek41EngramReader>,
        dspark_export: &Ds41DSparkExportFn<'_>,
    ) -> Result<Vec<Ds41WarmSlotSnapshot>, ModelError> {
        let snaps = self.export_all_slot_snapshots(rt, topology, engram, dspark_export)?;
        self.clear_gpu_buffers(rt);
        Ok(snaps)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn promote_all_slots(
        &mut self,
        rt: &Arc<CudaRuntime>,
        vram_vmm: &mut BrokeredVmmArena,
        arena: &mut TwoSidedSuperblockArena,
        expert_cache: &mut ExpertCacheBank,
        topology: &ModelTopology,
        arena_base_ptr: CuDevicePtr,
        snaps: &[Ds41WarmSlotSnapshot],
        mut engram: Option<&mut DeepSeek41EngramReader>,
        dspark_restore: &mut Ds41DSparkRestoreFn<'_>,
    ) -> Result<bool, ModelError> {
        self.arena_base_ptr = arena_base_ptr;
        self.pages.clear();
        self.free_pages.clear();
        let r2_count = self.sources.iter().filter(|s| s.is_ratio2).count();
        self.slots.clear();
        for _ in 0..self.max_slots {
            self.slots.push(Self::alloc_slot_gpu(
                rt,
                self.num_layers,
                self.head_dim,
                self.raw_cap,
                r2_count,
                self.sources.len(),
            )?);
        }
        let mut reclaimed = false;
        for (slot, snap) in snaps.iter().enumerate() {
            if snap.seq_len == 0 && snap.pages.is_empty() {
                continue;
            }
            let page_refs: Vec<&[u8]> = snap.pages.iter().map(Vec::as_slice).collect();
            let (_, rec) = self.restore_parked_pages_and_state(
                rt,
                vram_vmm,
                arena,
                expert_cache,
                topology,
                slot,
                0,
                &page_refs,
                &snap.running,
                engram.as_deref_mut(),
                dspark_restore,
            )?;
            if rec {
                reclaimed = true;
            }
        }
        Ok(reclaimed)
    }
}

fn serialize_engram_tail(tail: &[DeepSeek41EngramHistoryEntry]) -> Vec<u8> {
    let mut out = Vec::with_capacity(tail.len() * 8);
    for entry in tail {
        match *entry {
            DeepSeek41EngramHistoryEntry::Token(tid) => {
                out.extend_from_slice(&1u32.to_le_bytes());
                out.extend_from_slice(&tid.to_le_bytes());
            }
            DeepSeek41EngramHistoryEntry::Dead => {
                out.extend_from_slice(&2u32.to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
            }
        }
    }
    out
}

fn deserialize_engram_tail(raw: &[u8]) -> Result<Vec<DeepSeek41EngramHistoryEntry>, ModelError> {
    if !raw.len().is_multiple_of(8) {
        return Err(ModelError::InvalidConfig(format!(
            "invalid engram tail byte len {}",
            raw.len()
        )));
    }
    let mut out = Vec::with_capacity(raw.len() / 8);
    for &c in raw.as_chunks::<8>().0 {
        let tag = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        let val = u32::from_le_bytes([c[4], c[5], c[6], c[7]]);
        match tag {
            1 => out.push(DeepSeek41EngramHistoryEntry::Token(val)),
            2 => out.push(DeepSeek41EngramHistoryEntry::Dead),
            other => {
                return Err(ModelError::InvalidConfig(format!(
                    "unknown engram history tag {other}"
                )));
            }
        }
    }
    Ok(out)
}
