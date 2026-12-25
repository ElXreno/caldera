use crate::ModelError;
use crate::common::adapters::{RuntimeAdapterSlots, compute_adapter_identity_hash};
use crate::common::{TENSOR_ALIGN, align_up};
use crate::qwen4::cpu_ref::Qwen4Config;
use caldera_cuda::{
    CuDevicePtr, CuEvent, CudaRuntime, HYBRID_ATTN_PASS_SINGLE, HostMmapBuffer, HybridKvFormat,
    PinnedHostMmap, hybrid_decode_attn_scratch_bytes, hybrid_kv_cell_bytes, hybrid_swa_ring_cells,
    qwen4_hc_read_scratch_bytes, qwen4_i8_quant_scratch_bytes, qwen4_stq_moe_decode_scratch_bytes,
    qwen4_stq_moe_prefill_scratch_bytes,
};
use caldera_formats::{
    Abl4File, BasaltFile, Qwen4DFlash2Tensor, Qwen4DenseI8Tensor, Qwen4DenseIndexEntry,
    Qwen4HcFp8Tensor, parse_qwen4_dense_index,
};
use caldera_hal::DType;
use caldera_io::{DIRECT_IO_ALIGN, DirectFile, DirectUringReader};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::time::Instant;

pub const QWEN4_MAX_SLOTS: usize = 2;
pub const QWEN4_PREFILL_CHUNK: usize = 2048;
pub const QWEN4_MAX_DECODE_TOKENS: usize = 16;
pub const QWEN4_INITIAL_KV_CAP: usize = 32_768;
pub const QWEN4_MAX_VRAM_KV_CAP: usize = 262_144;
pub const QWEN4_MAX_ELASTIC_KV_CAP: usize = 524_288;

#[derive(Debug, Clone)]
pub struct Qwen4LoadOptions {
    pub max_ram_bytes: Option<u64>,
    pub nvrtc_cache_dir: Option<PathBuf>,
    pub verify_section_checksums: bool,
    pub abl4: Option<(Abl4File, f32)>,
    pub kv_dtype: DType,
    pub max_context_len: usize,
}

impl Default for Qwen4LoadOptions {
    fn default() -> Self {
        Self {
            max_ram_bytes: None,
            nvrtc_cache_dir: None,
            verify_section_checksums: false,
            abl4: None,
            kv_dtype: DType::Q8_0,
            max_context_len: QWEN4_MAX_VRAM_KV_CAP,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Qwen4PhaseProfile {
    pub load_ms: f64,
    pub load_bytes: u64,
    pub load_gb_s: f64,
    pub dense_bytes: usize,
    pub experts_bytes: usize,
    pub host_pinned_bytes: usize,
    pub seq_states_bytes: usize,
    pub scratch_bytes: usize,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Qwen4I8MatPtr {
    pub codes: CuDevicePtr,
    pub scales: CuDevicePtr,
    pub out_dim: u32,
    pub in_dim: u32,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Qwen4HcPtr {
    pub w_norm: CuDevicePtr,
    pub down_codes: CuDevicePtr,
    pub down_scales: CuDevicePtr,
    pub up_codes: CuDevicePtr,
    pub up_scales: CuDevicePtr,
    pub inject_bf16: CuDevicePtr,
}

#[derive(Debug, Clone, Copy)]
pub struct Qwen4PleWeights {
    pub key_bf16: CuDevicePtr,
    pub key_i8: Option<Qwen4I8MatPtr>,
    pub val_bf16: CuDevicePtr,
    pub val_i8: Option<Qwen4I8MatPtr>,
    pub norm_key: CuDevicePtr,
    pub norm_query: CuDevicePtr,
    pub norm_conv: CuDevicePtr,
    pub conv1d_f16: CuDevicePtr,
    pub multipliers_dev: CuDevicePtr,
    pub head_vocab_dev: CuDevicePtr,
    pub head_offsets_dev: CuDevicePtr,
    pub table_dev_ptr: CuDevicePtr,
}

#[derive(Debug, Clone, Copy)]
pub struct Qwen4GdnWeights {
    pub in_stack: Qwen4I8MatPtr,
    pub ssm_out: Qwen4I8MatPtr,
    pub conv_w: CuDevicePtr,
    pub dt_bias: CuDevicePtr,
    pub ssm_a: CuDevicePtr,
    pub ssm_norm: CuDevicePtr,
    pub w_alpha: CuDevicePtr,
    pub w_beta: CuDevicePtr,
}

#[derive(Debug, Clone, Copy)]
pub struct Qwen4QsaWeights {
    pub in_stack: Qwen4I8MatPtr,
    pub attn_out: Qwen4I8MatPtr,
    pub q_norm: CuDevicePtr,
    pub k_norm: CuDevicePtr,
    pub idx_q_norm: CuDevicePtr,
    pub idx_k_norm: CuDevicePtr,
}

#[derive(Debug, Clone, Copy)]
pub struct Qwen4LayerWeights {
    pub hc_attn: Qwen4HcPtr,
    pub hc_ffn: Qwen4HcPtr,
    pub ple: Option<Qwen4PleWeights>,
    pub gdn: Option<Qwen4GdnWeights>,
    pub qsa: Option<Qwen4QsaWeights>,
    pub router_w: CuDevicePtr,
    pub shexp_gate_w: CuDevicePtr,
    pub shexp_gu: Qwen4I8MatPtr,
    pub shexp_down: Qwen4I8MatPtr,
    pub experts_base: CuDevicePtr,
}

#[derive(Debug, Clone, Copy)]
pub struct Qwen4DFlash2LayerWeights {
    pub attn_norm_bf16: CuDevicePtr,
    pub attn_conv_base_bf16: CuDevicePtr,
    pub attn_conv_proj_bf16: CuDevicePtr,
    pub q_proj_q8: CuDevicePtr,
    pub k_proj_q8: CuDevicePtr,
    pub v_proj_q8: CuDevicePtr,
    pub o_proj_q8: CuDevicePtr,
    pub q_norm_bf16: CuDevicePtr,
    pub k_norm_bf16: CuDevicePtr,
    pub post_norm_bf16: CuDevicePtr,
    pub mlp_conv_base_bf16: CuDevicePtr,
    pub mlp_conv_proj_bf16: CuDevicePtr,
    pub gate_proj_q8: CuDevicePtr,
    pub up_proj_q8: CuDevicePtr,
    pub down_proj_q8: CuDevicePtr,
}

#[derive(Debug, Clone)]
pub struct Qwen4DFlash2Weights {
    pub fc_q8: CuDevicePtr,
    pub hidden_norm_bf16: CuDevicePtr,
    pub final_norm_bf16: CuDevicePtr,
    pub sel_proj_bf16: CuDevicePtr,
    pub pred_codebook_dev: CuDevicePtr,
    pub succ_codebook_dev: CuDevicePtr,
    pub layers: Vec<Qwen4DFlash2LayerWeights>,
}

pub struct Qwen4QsaSlotKv<'a> {
    pub k_vram: CuDevicePtr,
    pub v_vram: CuDevicePtr,
    pub idx_pooled_vram: CuDevicePtr,
    pub idx_pooled_bytes: usize,
    pub vram_cap_cells: usize,
    pub host_k: Option<PinnedHostMmap<'a>>,
    pub host_v: Option<PinnedHostMmap<'a>>,
    pub host_cap_cells: usize,
    pub kv_cell_bytes: usize,
}

pub struct Qwen4SeqSlot<'a> {
    pub seq_len: usize,
    pub rope_delta: i32,
    pub mrope_pos3_dev: CuDevicePtr,
    pub mrope_cap_cells: usize,
    pub mrope_filled_cells: usize,
    pub host_prev_tokens: [i32; 2],
    pub r_streams: CuDevicePtr,
    pub recurrent_blob: CuDevicePtr,
    pub recurrent_snap_blob: CuDevicePtr,
    pub recurrent_bytes: usize,
    pub ple_prev: CuDevicePtr,
    pub ple_hist: Vec<CuDevicePtr>,
    pub gdn_conv_hist: Vec<CuDevicePtr>,
    pub gdn_s_state: Vec<CuDevicePtr>,
    pub qsa_idx_tail: Vec<CuDevicePtr>,
    pub qsa_kv: Vec<Qwen4QsaSlotKv<'a>>,
    pub dflash2_ring_blob: CuDevicePtr,
    pub dflash2_ring_cap: u32,
    pub dflash2_k_rings: Vec<CuDevicePtr>,
    pub dflash2_v_rings: Vec<CuDevicePtr>,
    pub dflash2_min_pos: usize,
    pub qsa_graph_cap_cells: usize,
    pub graph_generation: u64,
}

impl Qwen4SeqSlot<'_> {
    fn free_vram(&mut self, rt: &CudaRuntime) {
        for qkv in &mut self.qsa_kv {
            if qkv.k_vram != 0 {
                let _ = rt.free_bytes(qkv.k_vram);
                qkv.k_vram = 0;
            }
            if qkv.v_vram != 0 {
                let _ = rt.free_bytes(qkv.v_vram);
                qkv.v_vram = 0;
            }
            if qkv.idx_pooled_vram != 0 {
                let _ = rt.free_bytes(qkv.idx_pooled_vram);
                qkv.idx_pooled_vram = 0;
            }
        }
        if self.dflash2_ring_blob != 0 {
            let _ = rt.free_bytes(self.dflash2_ring_blob);
            self.dflash2_ring_blob = 0;
        }
        if self.mrope_pos3_dev != 0 {
            let _ = rt.free_bytes(self.mrope_pos3_dev);
            self.mrope_pos3_dev = 0;
        }
        if self.recurrent_blob != 0 {
            let _ = rt.free_bytes(self.recurrent_blob);
            self.recurrent_blob = 0;
        }
        if self.recurrent_snap_blob != 0 {
            let _ = rt.free_bytes(self.recurrent_snap_blob);
            self.recurrent_snap_blob = 0;
        }
        if self.r_streams != 0 {
            let _ = rt.free_bytes(self.r_streams);
            self.r_streams = 0;
        }
    }
}

pub struct Qwen4Scratch<'a> {
    pub base: CuDevicePtr,
    pub total_bytes: usize,
    pub r_streams_chunk: CuDevicePtr,
    pub r_streams_b2: CuDevicePtr,
    pub token_ids_dev: CuDevicePtr,
    pub positions_dev: CuDevicePtr,
    pub pos_meta_dev: CuDevicePtr,
    pub mrope_pos3_dev: CuDevicePtr,
    pub out_token_ids_dev: CuDevicePtr,
    pub out_token_vals_dev: CuDevicePtr,
    pub lp_greedy_dev: CuDevicePtr,
    pub logits_dev: CuDevicePtr,
    pub dflash2_taps_dev: CuDevicePtr,
    pub dflash2_draft_ids_dev: CuDevicePtr,
    pub dflash2_draft_conf_dev: CuDevicePtr,
    pub mixed_f32: CuDevicePtr,
    pub block_out_f32: CuDevicePtr,
    pub inject_scale_f32: CuDevicePtr,
    pub ple_emb_f32: CuDevicePtr,
    pub ple_emb_bf16: CuDevicePtr,
    pub ple_key_f32: CuDevicePtr,
    pub ple_val_f32: CuDevicePtr,
    pub ple_norm_seq_f32: CuDevicePtr,
    pub router_ids_u32: CuDevicePtr,
    pub router_weights_f32: CuDevicePtr,
    pub shexp_scale_f32: CuDevicePtr,
    pub shexp_gu_f32: CuDevicePtr,
    pub shexp_act_f32: CuDevicePtr,
    pub shexp_out_f32: CuDevicePtr,
    pub hc_scratch: CuDevicePtr,
    pub hc_scratch_bytes: usize,
    pub i8_scratch: CuDevicePtr,
    pub i8_scratch_bytes: usize,
    pub attn_work: CuDevicePtr,
    pub attn_work_bytes: usize,
    pub moe_decode_parts: CuDevicePtr,
    pub moe_decode_scratch: CuDevicePtr,
    pub moe_decode_scratch_bytes: usize,
    pub moe_prefill_parts: CuDevicePtr,
    pub moe_prefill_scratch: CuDevicePtr,
    pub moe_prefill_scratch_bytes: usize,
    pub dflash2_work: CuDevicePtr,
    pub dflash2_work_bytes: usize,
    pub ple_stash_r: Vec<CuDevicePtr>,
    pub ple_stash_key: Vec<CuDevicePtr>,
    pub ple_stash_val: Vec<CuDevicePtr>,
    pub gdn_stash_in: Vec<CuDevicePtr>,
    pub gdn_stash_gate: Vec<CuDevicePtr>,
    pub gdn_stash_beta: Vec<CuDevicePtr>,
    pub qsa_stash_in: Vec<CuDevicePtr>,
    pub pinned_host_buf: PinnedHostMmap<'a>,
    pub pinned_host_io: CuDevicePtr,
    pub pinned_host_ptr: *mut u8,
    pub pinned_host_bytes: usize,
    pub pinned_logits_buf: PinnedHostMmap<'a>,
}

unsafe impl Send for Qwen4Scratch<'_> {}
unsafe impl Sync for Qwen4Scratch<'_> {}

pub struct Qwen4LoadedStorage<'a> {
    pub rt: &'a CudaRuntime,
    pub weights_vram: CuDevicePtr,
    pub weights_vram_bytes: usize,
    pub experts_vram: CuDevicePtr,
    pub experts_vram_bytes: usize,
    pub token_embd_host: PinnedHostMmap<'a>,
    pub ple_table_host: Option<PinnedHostMmap<'a>>,
    pub dflash2_codebooks_host: Option<PinnedHostMmap<'a>>,
    pub adapters: RuntimeAdapterSlots,
    pub adapter_hash: [u8; 32],
    pub token_embd_dev: CuDevicePtr,
    pub output_hc: Qwen4HcPtr,
    pub head_i8: Qwen4I8MatPtr,
    pub layers: Vec<Qwen4LayerWeights>,
    pub dflash2: Option<Qwen4DFlash2Weights>,
    pub slots: [Qwen4SeqSlot<'a>; QWEN4_MAX_SLOTS],
    pub scratch: Qwen4Scratch<'a>,
    pub profile: Qwen4PhaseProfile,
}

fn stream_file_span_to_host_mmap(
    ring: &mut DirectUringReader,
    file: &DirectFile,
    file_offset: u64,
    byte_len: usize,
    remaining_needed: usize,
) -> Result<HostMmapBuffer, ModelError> {
    let lead = (file_offset as usize) & (DIRECT_IO_ALIGN - 1);
    let aligned_off = file_offset - (lead as u64);
    let read_total = align_up(lead + byte_len, DIRECT_IO_ALIGN);
    let file_len = file
        .file_len()
        .map_err(|e| ModelError::InvalidConfig(e.to_string()))? as usize;
    let max_avail = file_len.saturating_sub(aligned_off as usize);
    let actual_total = read_total.min(max_avail);

    if lead == 0 {
        let mut buf = HostMmapBuffer::alloc(read_total.max(DIRECT_IO_ALIGN), remaining_needed)?;
        let chunk_step = 64 << 20;
        let mut done = 0usize;
        while done < actual_total {
            let take = (actual_total - done).min(chunk_step);
            let got = unsafe {
                ring.read_fd_direct_into_raw(
                    file,
                    aligned_off + done as u64,
                    buf.as_mut_ptr().add(done),
                    buf.len() - done,
                    take,
                )
            }
            .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
            if got != take {
                return Err(ModelError::InvalidConfig(format!(
                    "short direct read into host mmap: got {got} expected {take}"
                )));
            }
            done += take;
        }
        return Ok(buf);
    }

    let mut dst = HostMmapBuffer::alloc(byte_len.max(DIRECT_IO_ALIGN), remaining_needed)?;
    let stage_cap = (32 << 20).max(DIRECT_IO_ALIGN * 2);
    let mut stage = HostMmapBuffer::alloc(stage_cap, stage_cap)?;
    let mut copied = 0usize;
    let mut cur_file = file_offset;
    while copied < byte_len {
        let cur_lead = (cur_file as usize) & (DIRECT_IO_ALIGN - 1);
        let win_off = cur_file - (cur_lead as u64);
        let max_payload = stage_cap - cur_lead;
        let take_payload = (byte_len - copied).min(max_payload);
        let win_len = align_up(cur_lead + take_payload, DIRECT_IO_ALIGN)
            .min(file_len.saturating_sub(win_off as usize));
        let got = unsafe {
            ring.read_fd_direct_into_raw(file, win_off, stage.as_mut_ptr(), stage.len(), win_len)
        }
        .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
        if got < cur_lead + take_payload {
            return Err(ModelError::InvalidConfig(
                "short direct window read into host mmap".into(),
            ));
        }
        unsafe {
            std::ptr::copy_nonoverlapping(
                stage.as_ptr().add(cur_lead),
                dst.as_mut_ptr().add(copied),
                take_payload,
            );
        }
        copied += take_payload;
        cur_file += take_payload as u64;
    }
    Ok(dst)
}

struct VramCopySpan {
    part: u8,
    file_offset: u64,
    dst_ptr: CuDevicePtr,
    len: usize,
}

fn stream_spans_to_vram(
    rt: &CudaRuntime,
    ring: &mut DirectUringReader,
    part_files: &HashMap<u8, DirectFile>,
    mut spans: Vec<VramCopySpan>,
) -> Result<u64, ModelError> {
    if spans.is_empty() {
        return Ok(0);
    }
    spans.sort_by_key(|s| (s.part, s.file_offset));
    let total_bytes: usize = spans.iter().map(|s| s.len).sum();
    let stage_bytes = if total_bytes >= (128 << 20) {
        64 << 20
    } else {
        align_up(total_bytes.clamp(64 << 10, 8 << 20), DIRECT_IO_ALIGN)
    };

    struct SubSlice {
        part: u8,
        file_offset: u64,
        dst_ptr: CuDevicePtr,
        len: usize,
    }
    let mut subs = Vec::with_capacity(spans.len() + 64);
    for sp in spans {
        let mut off = 0usize;
        while off < sp.len {
            let cur_f = sp.file_offset + off as u64;
            let lead = (cur_f as usize) & (DIRECT_IO_ALIGN - 1);
            let take = (sp.len - off).min(stage_bytes - lead);
            subs.push(SubSlice {
                part: sp.part,
                file_offset: cur_f,
                dst_ptr: sp.dst_ptr + off as u64,
                len: take,
            });
            off += take;
        }
    }

    struct Win {
        part: u8,
        win_off: u64,
        raw_end: u64,
        subs: Vec<SubSlice>,
    }
    let mut wins: Vec<Win> = Vec::new();
    for s in subs {
        let s_end = s.file_offset + s.len as u64;
        let merge = if let Some(w) = wins.last() {
            if w.part == s.part && s.file_offset >= w.win_off {
                let gap = s.file_offset.saturating_sub(w.raw_end);
                let new_end = w.raw_end.max(s_end);
                let need = align_up((new_end - w.win_off) as usize, DIRECT_IO_ALIGN);
                gap <= (256 << 10) && need <= stage_bytes
            } else {
                false
            }
        } else {
            false
        };
        if merge {
            let w = wins.last_mut().unwrap();
            w.raw_end = w.raw_end.max(s_end);
            w.subs.push(s);
        } else {
            let win_off = s.file_offset & !((DIRECT_IO_ALIGN as u64) - 1);
            wins.push(Win {
                part: s.part,
                win_off,
                raw_end: s_end,
                subs: vec![s],
            });
        }
    }

    let mut stage_bufs = [
        PinnedHostMmap::alloc_and_register(rt, stage_bytes, 2 * stage_bytes)?,
        PinnedHostMmap::alloc_and_register(rt, stage_bytes, stage_bytes)?,
    ];
    struct CopyEventGuard<'a> {
        rt: &'a CudaRuntime,
        evs: [Option<CuEvent>; 2],
    }
    impl Drop for CopyEventGuard<'_> {
        fn drop(&mut self) {
            for ev in self.evs.iter_mut() {
                if let Some(e) = ev.take() {
                    let _ = self.rt.destroy_event(e);
                }
            }
        }
    }
    let mut ev_guard = CopyEventGuard {
        rt,
        evs: [None, None],
    };
    ev_guard.evs[0] = Some(rt.create_blocking_event()?);
    ev_guard.evs[1] = Some(rt.create_blocking_event()?);
    let evs = [ev_guard.evs[0].unwrap(), ev_guard.evs[1].unwrap()];
    let mut busy = [false, false];

    let res = (|| -> Result<(), ModelError> {
        let mut slot = 0usize;
        for w in &wins {
            if busy[slot] {
                rt.synchronize_event(evs[slot])?;
                busy[slot] = false;
            }
            let df = &part_files[&w.part];
            let file_len = df
                .file_len()
                .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
            let read_len = align_up((w.raw_end - w.win_off) as usize, DIRECT_IO_ALIGN)
                .min((file_len - w.win_off) as usize);
            let got = unsafe {
                ring.read_fd_direct_into_raw(
                    df,
                    w.win_off,
                    stage_bufs[slot].as_mut_ptr(),
                    stage_bufs[slot].len(),
                    read_len,
                )
            }
            .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
            if got < (w.raw_end - w.win_off) as usize {
                return Err(ModelError::InvalidConfig(
                    "short direct read streaming weights to VRAM".into(),
                ));
            }
            let host_base = stage_bufs[slot].as_ptr();
            for s in &w.subs {
                let rel = (s.file_offset - w.win_off) as usize;
                unsafe {
                    rt.copy_htod_raw_async(s.dst_ptr, host_base.add(rel), s.len, rt.copy_stream)?;
                }
            }
            rt.record_event(evs[slot], rt.copy_stream)?;
            busy[slot] = true;
            slot ^= 1;
        }
        for i in 0..2 {
            if busy[i] {
                rt.synchronize_event(evs[i])?;
            }
        }
        Ok(())
    })();

    if res.is_err() {
        let _ = rt.blocking_sync_copy();
    }
    drop(ev_guard);
    res?;
    Ok(total_bytes as u64)
}

pub(crate) fn validate_qwen4_abl4(
    cfg: &Qwen4Config,
    abl4: Option<&Abl4File>,
) -> Result<(), ModelError> {
    if let Some(abl) = abl4 {
        if abl.header.max_rank > 64 {
            return Err(ModelError::InvalidConfig(format!(
                "Qwen4 ABL4 max_rank={} exceeds kernel limit 64",
                abl.header.max_rank
            )));
        }
        if abl.header.hidden_size != cfg.hidden_size {
            return Err(ModelError::InvalidConfig(format!(
                "Qwen4 ABL4 hidden_size={} does not match model hidden_size={}",
                abl.header.hidden_size, cfg.hidden_size
            )));
        }
        if abl.header.num_layers != cfg.num_layers {
            return Err(ModelError::InvalidConfig(format!(
                "Qwen4 ABL4 num_layers={} does not match model num_layers={}",
                abl.header.num_layers, cfg.num_layers
            )));
        }
    }
    Ok(())
}

struct VramPtrVecGuard<'a> {
    rt: &'a CudaRuntime,
    ptrs: Vec<CuDevicePtr>,
    armed: bool,
}

impl<'a> VramPtrVecGuard<'a> {
    fn new(rt: &'a CudaRuntime) -> Self {
        Self {
            rt,
            ptrs: Vec::new(),
            armed: true,
        }
    }

    fn push(&mut self, ptr: CuDevicePtr) {
        if ptr != 0 {
            self.ptrs.push(ptr);
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for VramPtrVecGuard<'_> {
    fn drop(&mut self) {
        if self.armed && !self.ptrs.is_empty() {
            let _ = self.rt.blocking_sync_compute();
            let _ = self.rt.blocking_sync_copy();
            for &ptr in self.ptrs.iter().rev() {
                if ptr != 0 {
                    let _ = self.rt.free_bytes(ptr);
                }
            }
        }
    }
}

#[allow(clippy::type_complexity)]
pub fn load_qwen4_storage<'a>(
    rt: &'a CudaRuntime,
    basalt: &BasaltFile,
    cfg: &Qwen4Config,
    opts: &Qwen4LoadOptions,
) -> Result<Qwen4LoadedStorage<'a>, ModelError> {
    rt.bind_current_thread()?;
    let t0 = Instant::now();

    if opts.verify_section_checksums {
        for sec in ["meta", "dense.index", "experts.layout"] {
            if basalt.section(sec).is_some() && !basalt.verify_section_sha256(sec)? {
                return Err(ModelError::InvalidConfig(format!(
                    "sha256 mismatch on section {sec}"
                )));
            }
        }
    }

    let meta = basalt
        .meta
        .as_ref()
        .ok_or_else(|| ModelError::InvalidConfig("missing basalt meta".into()))?;
    let pm = meta.qwen4_config()?;
    let didx_raw = basalt.read_section_bytes("dense.index")?;
    let didx_str = std::str::from_utf8(&didx_raw)
        .map_err(|e| ModelError::InvalidConfig(format!("dense.index utf8: {e}")))?;
    let dense_index: BTreeMap<String, Qwen4DenseIndexEntry> = parse_qwen4_dense_index(didx_str)?;

    let mut part_files: HashMap<u8, DirectFile> = HashMap::new();
    for (p_idx, pp) in basalt.part_paths.iter().enumerate() {
        let df =
            DirectFile::open_readonly(pp).map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
        part_files.insert(p_idx as u8, df);
    }
    let mut ring = DirectUringReader::new(32, 64 << 10)
        .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;

    let mut total_disk_bytes = 0u64;

    let emb_loc = basalt.tensor_disk_location("token_embd.weight")?;
    let emb_len = emb_loc.byte_len as usize;
    let emb_host_buf = stream_file_span_to_host_mmap(
        &mut ring,
        &part_files[&emb_loc.part],
        emb_loc.file_offset,
        emb_len,
        emb_len,
    )?;
    total_disk_bytes += emb_len as u64;
    let token_embd_host = PinnedHostMmap::register_existing_mapped(rt, emb_host_buf)?;
    let token_embd_dev = token_embd_host
        .dev_ptr()
        .ok_or_else(|| ModelError::InvalidConfig("token_embd device map failed".into()))?;

    let ple_table_host =
        if !cfg.ple_layers.is_empty() && basalt.tensor("per_layer_token_embd.weight").is_some() {
            let ple_loc = basalt.tensor_disk_location("per_layer_token_embd.weight")?;
            let ple_len = ple_loc.byte_len as usize;
            let ple_buf = stream_file_span_to_host_mmap(
                &mut ring,
                &part_files[&ple_loc.part],
                ple_loc.file_offset,
                ple_len,
                0,
            )?;
            total_disk_bytes += ple_len as u64;
            Some(PinnedHostMmap::register_existing_mapped(rt, ple_buf)?)
        } else {
            None
        };

    let (dflash2_codebooks_host, df_pred_dev, df_succ_dev) = if let Some(ref df_meta) = pm.dflash2 {
        let df_sec = basalt
            .section("dflash2")
            .ok_or_else(|| ModelError::MissingTensor("section dflash2".into()))?;
        let pred_t = df_meta
            .tensors
            .get("candidate_selector.predecessor_codebook")
            .ok_or_else(|| {
                ModelError::MissingTensor("candidate_selector.predecessor_codebook".into())
            })?;
        let succ_t = df_meta
            .tensors
            .get("candidate_selector.successor_codebook")
            .ok_or_else(|| {
                ModelError::MissingTensor("candidate_selector.successor_codebook".into())
            })?;
        let pred_len = pred_t.bytes as usize;
        let succ_len = succ_t.bytes as usize;
        let pred_off_aligned = align_up(pred_len, TENSOR_ALIGN);
        let cb_total = pred_off_aligned + succ_len;
        let mut cb_buf = HostMmapBuffer::alloc(cb_total.max(DIRECT_IO_ALIGN), 0)?;
        let p_tmp = stream_file_span_to_host_mmap(
            &mut ring,
            &part_files[&df_sec.part],
            df_sec.offset + pred_t.offset,
            pred_len,
            0,
        )?;
        let s_tmp = stream_file_span_to_host_mmap(
            &mut ring,
            &part_files[&df_sec.part],
            df_sec.offset + succ_t.offset,
            succ_len,
            0,
        )?;
        unsafe {
            std::ptr::copy_nonoverlapping(p_tmp.as_ptr(), cb_buf.as_mut_ptr(), pred_len);
            std::ptr::copy_nonoverlapping(
                s_tmp.as_ptr(),
                cb_buf.as_mut_ptr().add(pred_off_aligned),
                succ_len,
            );
        }
        total_disk_bytes += (pred_len + succ_len) as u64;
        let pinned = PinnedHostMmap::register_existing_mapped(rt, cb_buf)?;
        let base_dev = pinned
            .dev_ptr()
            .ok_or_else(|| ModelError::InvalidConfig("dflash2 codebook dev map failed".into()))?;
        (Some(pinned), base_dev, base_dev + pred_off_aligned as u64)
    } else {
        (None, 0, 0)
    };

    let mut host_pinned_bytes = token_embd_host.len();
    if let Some(ref p) = ple_table_host {
        host_pinned_bytes += p.len();
    }
    if let Some(ref c) = dflash2_codebooks_host {
        host_pinned_bytes += c.len();
    }

    let dense_sec = basalt
        .section("dense")
        .ok_or_else(|| ModelError::MissingTensor("section dense".into()))?;
    let dense_i8_sec = basalt
        .section("dense_i8")
        .ok_or_else(|| ModelError::MissingTensor("section dense_i8".into()))?;
    let hc_fp8_sec = basalt
        .section("hc_fp8")
        .ok_or_else(|| ModelError::MissingTensor("section hc_fp8".into()))?;
    let head_i8_sec = basalt
        .section("head_i8")
        .ok_or_else(|| ModelError::MissingTensor("section head_i8".into()))?;
    let exp_sec = basalt
        .section("experts")
        .ok_or_else(|| ModelError::MissingTensor("section experts".into()))?;

    struct PendingSpan {
        part: u8,
        file_offset: u64,
        vram_rel_offset: usize,
        len: usize,
    }
    let mut w_cursor = 0usize;
    let mut w_spans: Vec<PendingSpan> = Vec::new();

    let mut alloc_w = |len: usize| -> usize {
        let off = align_up(w_cursor, TENSOR_ALIGN);
        w_cursor = off + len.max(16);
        off
    };

    let plan_dense = |name: &str,
                      w_cursor: &mut usize,
                      spans: &mut Vec<PendingSpan>|
     -> Result<usize, ModelError> {
        let e = dense_index
            .get(name)
            .ok_or_else(|| ModelError::MissingTensor(name.to_string()))?;
        let len = e.src_bytes as usize;
        let off = align_up(*w_cursor, TENSOR_ALIGN);
        *w_cursor = off + len.max(16);
        spans.push(PendingSpan {
            part: dense_sec.part,
            file_offset: dense_sec.offset + e.src_off,
            vram_rel_offset: off,
            len,
        });
        Ok(off)
    };

    let plan_hc = |norm_name: &str,
                   down_name: &str,
                   up_name: &str,
                   inj_name: Option<&str>,
                   w_cursor: &mut usize,
                   spans: &mut Vec<PendingSpan>,
                   hc_map: &BTreeMap<String, Qwen4HcFp8Tensor>|
     -> Result<(usize, usize, usize, usize, usize, Option<usize>), ModelError> {
        let wn = plan_dense(norm_name, w_cursor, spans)?;
        let dn = hc_map
            .get(down_name)
            .ok_or_else(|| ModelError::MissingTensor(down_name.to_string()))?;
        let up = hc_map
            .get(up_name)
            .ok_or_else(|| ModelError::MissingTensor(up_name.to_string()))?;
        let dn_codes_len = dn.rows * dn.cols;
        let dn_sc_len = dn.rows * 2;
        let up_codes_len = up.rows * up.cols;
        let up_sc_len = up.rows * 2;

        let dc_off = align_up(*w_cursor, TENSOR_ALIGN);
        *w_cursor = dc_off + dn_codes_len;
        spans.push(PendingSpan {
            part: hc_fp8_sec.part,
            file_offset: hc_fp8_sec.offset + dn.codes_offset,
            vram_rel_offset: dc_off,
            len: dn_codes_len,
        });
        let ds_off = align_up(*w_cursor, TENSOR_ALIGN);
        *w_cursor = ds_off + dn_sc_len;
        spans.push(PendingSpan {
            part: hc_fp8_sec.part,
            file_offset: hc_fp8_sec.offset + dn.scales_offset,
            vram_rel_offset: ds_off,
            len: dn_sc_len,
        });
        let uc_off = align_up(*w_cursor, TENSOR_ALIGN);
        *w_cursor = uc_off + up_codes_len;
        spans.push(PendingSpan {
            part: hc_fp8_sec.part,
            file_offset: hc_fp8_sec.offset + up.codes_offset,
            vram_rel_offset: uc_off,
            len: up_codes_len,
        });
        let us_off = align_up(*w_cursor, TENSOR_ALIGN);
        *w_cursor = us_off + up_sc_len;
        spans.push(PendingSpan {
            part: hc_fp8_sec.part,
            file_offset: hc_fp8_sec.offset + up.scales_offset,
            vram_rel_offset: us_off,
            len: up_sc_len,
        });
        let inj_off = match inj_name {
            Some(inm) => Some(plan_dense(inm, w_cursor, spans)?),
            None => None,
        };
        Ok((wn, dc_off, ds_off, uc_off, us_off, inj_off))
    };

    let plan_stacked_i8 = |names: &[&str],
                           w_cursor: &mut usize,
                           spans: &mut Vec<PendingSpan>,
                           i8_map: &BTreeMap<String, Qwen4DenseI8Tensor>|
     -> Result<(usize, usize, u32, u32), ModelError> {
        let mut total_out = 0usize;
        let mut in_dim = 0usize;
        let mut entries = Vec::with_capacity(names.len());
        for &nm in names {
            let t = i8_map
                .get(nm)
                .ok_or_else(|| ModelError::MissingTensor(nm.to_string()))?;
            if in_dim == 0 {
                in_dim = t.in_dim;
            } else if t.in_dim != in_dim {
                return Err(ModelError::ShapeMismatch(format!(
                    "stacked dense_i8 in_dim mismatch on {nm}: {} != {in_dim}",
                    t.in_dim
                )));
            }
            total_out += t.out_dim;
            entries.push(t);
        }
        let codes_base = align_up(*w_cursor, TENSOR_ALIGN);
        let mut c_cur = codes_base;
        for t in &entries {
            let len = t.out_dim * t.in_dim;
            spans.push(PendingSpan {
                part: dense_i8_sec.part,
                file_offset: dense_i8_sec.offset + t.offset,
                vram_rel_offset: c_cur,
                len,
            });
            c_cur += len;
        }
        *w_cursor = c_cur;
        let scales_base = align_up(*w_cursor, TENSOR_ALIGN);
        let mut s_cur = scales_base;
        for t in &entries {
            let len = t.out_dim * 4;
            spans.push(PendingSpan {
                part: dense_i8_sec.part,
                file_offset: dense_i8_sec.offset + t.scales_offset,
                vram_rel_offset: s_cur,
                len,
            });
            s_cur += len;
        }
        *w_cursor = s_cur;
        Ok((codes_base, scales_base, total_out as u32, in_dim as u32))
    };

    let ple_consts_offs = if !cfg.ple_layers.is_empty() {
        let m_off = alloc_w(3 * 8);
        let hv_off = alloc_w(cfg.ple_head_vocab_sizes.len() * 8);
        let ho_off = alloc_w(cfg.ple_head_offsets.len() * 8);
        Some((m_off, hv_off, ho_off))
    } else {
        None
    };

    struct LayerPlan {
        hc_attn: (usize, usize, usize, usize, usize, Option<usize>),
        hc_ffn: (usize, usize, usize, usize, usize, Option<usize>),
        ple: Option<(
            Option<usize>,
            Option<(usize, usize, u32, u32)>,
            Option<usize>,
            Option<(usize, usize, u32, u32)>,
            usize,
            usize,
            usize,
            usize,
        )>,
        gdn: Option<(
            (usize, usize, u32, u32),
            (usize, usize, u32, u32),
            usize,
            usize,
            usize,
            usize,
            usize,
            usize,
        )>,
        qsa: Option<(
            (usize, usize, u32, u32),
            (usize, usize, u32, u32),
            usize,
            usize,
            usize,
            usize,
        )>,
        router_w: usize,
        shexp_gate_w: usize,
        shexp_gu: (usize, usize, u32, u32),
        shexp_down: (usize, usize, u32, u32),
    }

    let mut layer_plans = Vec::with_capacity(cfg.num_layers);
    for l in 0..cfg.num_layers {
        let pfx = format!("blk.{l}.");
        let hc_attn = plan_hc(
            &format!("{pfx}hc_attn_norm.weight"),
            &format!("{pfx}hc_attn_down.weight"),
            &format!("{pfx}hc_attn_up.weight"),
            Some(&format!("{pfx}hc_attn_inject.weight")),
            &mut w_cursor,
            &mut w_spans,
            &pm.hc_fp8,
        )?;
        let hc_ffn = plan_hc(
            &format!("{pfx}hc_ffn_norm.weight"),
            &format!("{pfx}hc_ffn_down.weight"),
            &format!("{pfx}hc_ffn_up.weight"),
            Some(&format!("{pfx}hc_ffn_inject.weight")),
            &mut w_cursor,
            &mut w_spans,
            &pm.hc_fp8,
        )?;

        let ple = if cfg.ple_layers.contains(&l) {
            let knm = format!("{pfx}ple_key.weight");
            let vnm = format!("{pfx}ple_value.weight");
            let (kb, ki) = if pm.dense_i8.contains_key(&knm) {
                (
                    None,
                    Some(plan_stacked_i8(
                        &[knm.as_str()],
                        &mut w_cursor,
                        &mut w_spans,
                        &pm.dense_i8,
                    )?),
                )
            } else {
                (Some(plan_dense(&knm, &mut w_cursor, &mut w_spans)?), None)
            };
            let (vb, vi) = if pm.dense_i8.contains_key(&vnm) {
                (
                    None,
                    Some(plan_stacked_i8(
                        &[vnm.as_str()],
                        &mut w_cursor,
                        &mut w_spans,
                        &pm.dense_i8,
                    )?),
                )
            } else {
                (Some(plan_dense(&vnm, &mut w_cursor, &mut w_spans)?), None)
            };
            let nk = plan_dense(
                &format!("{pfx}ple_norm_key.weight"),
                &mut w_cursor,
                &mut w_spans,
            )?;
            let nq = plan_dense(
                &format!("{pfx}ple_norm_query.weight"),
                &mut w_cursor,
                &mut w_spans,
            )?;
            let nc = plan_dense(
                &format!("{pfx}ple_norm_conv.weight"),
                &mut w_cursor,
                &mut w_spans,
            )?;
            let cv = plan_dense(
                &format!("{pfx}ple_conv1d.weight"),
                &mut w_cursor,
                &mut w_spans,
            )?;
            Some((kb, ki, vb, vi, nk, nq, nc, cv))
        } else {
            None
        };

        let (gdn, qsa) = if !cfg.is_qsa_layer(l) {
            let qkv_nm = format!("{pfx}attn_qkv.weight");
            let gt_nm = format!("{pfx}attn_gate.weight");
            let out_nm = format!("{pfx}ssm_out.weight");
            let in_st = plan_stacked_i8(
                &[qkv_nm.as_str(), gt_nm.as_str()],
                &mut w_cursor,
                &mut w_spans,
                &pm.dense_i8,
            )?;
            let out_m = plan_stacked_i8(
                &[out_nm.as_str()],
                &mut w_cursor,
                &mut w_spans,
                &pm.dense_i8,
            )?;
            let cw = plan_dense(
                &format!("{pfx}ssm_conv1d.weight"),
                &mut w_cursor,
                &mut w_spans,
            )?;
            let dt = plan_dense(&format!("{pfx}ssm_dt.bias"), &mut w_cursor, &mut w_spans)?;
            let sa = plan_dense(&format!("{pfx}ssm_a"), &mut w_cursor, &mut w_spans)?;
            let sn = plan_dense(
                &format!("{pfx}ssm_norm.weight"),
                &mut w_cursor,
                &mut w_spans,
            )?;
            let wa = plan_dense(
                &format!("{pfx}ssm_alpha.weight"),
                &mut w_cursor,
                &mut w_spans,
            )?;
            let wb = plan_dense(
                &format!("{pfx}ssm_beta.weight"),
                &mut w_cursor,
                &mut w_spans,
            )?;
            (Some((in_st, out_m, cw, dt, sa, sn, wa, wb)), None)
        } else {
            let q_nm = format!("{pfx}attn_q.weight");
            let k_nm = format!("{pfx}attn_k.weight");
            let v_nm = format!("{pfx}attn_v.weight");
            let iq_nm = format!("{pfx}indexer.q_proj.weight");
            let ik_nm = format!("{pfx}indexer.k_proj.weight");
            let o_nm = format!("{pfx}attn_output.weight");
            let in_st = plan_stacked_i8(
                &[
                    q_nm.as_str(),
                    k_nm.as_str(),
                    v_nm.as_str(),
                    iq_nm.as_str(),
                    ik_nm.as_str(),
                ],
                &mut w_cursor,
                &mut w_spans,
                &pm.dense_i8,
            )?;
            let out_m =
                plan_stacked_i8(&[o_nm.as_str()], &mut w_cursor, &mut w_spans, &pm.dense_i8)?;
            let qn = plan_dense(
                &format!("{pfx}attn_q_norm.weight"),
                &mut w_cursor,
                &mut w_spans,
            )?;
            let kn = plan_dense(
                &format!("{pfx}attn_k_norm.weight"),
                &mut w_cursor,
                &mut w_spans,
            )?;
            let iqn = plan_dense(
                &format!("{pfx}indexer.q_norm.weight"),
                &mut w_cursor,
                &mut w_spans,
            )?;
            let ikn = plan_dense(
                &format!("{pfx}indexer.k_norm.weight"),
                &mut w_cursor,
                &mut w_spans,
            )?;
            (None, Some((in_st, out_m, qn, kn, iqn, ikn)))
        };

        let router_w = plan_dense(
            &format!("{pfx}ffn_gate_inp.weight"),
            &mut w_cursor,
            &mut w_spans,
        )?;
        let shexp_gate_w = plan_dense(
            &format!("{pfx}ffn_gate_inp_shexp.weight"),
            &mut w_cursor,
            &mut w_spans,
        )?;
        let sh_g_nm = format!("{pfx}ffn_gate_shexp.weight");
        let sh_u_nm = format!("{pfx}ffn_up_shexp.weight");
        let sh_d_nm = format!("{pfx}ffn_down_shexp.weight");
        let shexp_gu = plan_stacked_i8(
            &[sh_g_nm.as_str(), sh_u_nm.as_str()],
            &mut w_cursor,
            &mut w_spans,
            &pm.dense_i8,
        )?;
        let shexp_down = plan_stacked_i8(
            &[sh_d_nm.as_str()],
            &mut w_cursor,
            &mut w_spans,
            &pm.dense_i8,
        )?;

        layer_plans.push(LayerPlan {
            hc_attn,
            hc_ffn,
            ple,
            gdn,
            qsa,
            router_w,
            shexp_gate_w,
            shexp_gu,
            shexp_down,
        });
    }

    let out_hc_plan = plan_hc(
        "output_hc_norm.weight",
        "output_hc_down.weight",
        "output_hc_up.weight",
        None,
        &mut w_cursor,
        &mut w_spans,
        &pm.hc_fp8,
    )?;

    let head_meta = pm
        .head_i8
        .as_ref()
        .ok_or_else(|| ModelError::MissingTensor("head_i8".into()))?;
    let head_codes_len = head_meta.out_dim * head_meta.in_dim;
    let head_scales_len = head_meta.out_dim * 4;
    let head_codes_off = align_up(w_cursor, TENSOR_ALIGN);
    w_cursor = head_codes_off + head_codes_len;
    w_spans.push(PendingSpan {
        part: head_i8_sec.part,
        file_offset: head_i8_sec.offset,
        vram_rel_offset: head_codes_off,
        len: head_codes_len,
    });
    let head_scales_off = align_up(w_cursor, TENSOR_ALIGN);
    w_cursor = head_scales_off + head_scales_len;
    w_spans.push(PendingSpan {
        part: head_i8_sec.part,
        file_offset: head_i8_sec.offset + head_meta.scales_offset,
        vram_rel_offset: head_scales_off,
        len: head_scales_len,
    });

    struct DfLayerPlan {
        attn_norm: usize,
        attn_conv_base: usize,
        attn_conv_proj: usize,
        q_proj: usize,
        k_proj: usize,
        v_proj: usize,
        o_proj: usize,
        q_norm: usize,
        k_norm: usize,
        post_norm: usize,
        mlp_conv_base: usize,
        mlp_conv_proj: usize,
        gate_proj: usize,
        up_proj: usize,
        down_proj: usize,
    }
    struct DfPlan {
        fc: usize,
        hidden_norm: usize,
        final_norm: usize,
        sel_proj: usize,
        layers: Vec<DfLayerPlan>,
    }

    let df_plan = if let Some(ref df_meta) = pm.dflash2 {
        let df_sec = basalt
            .section("dflash2")
            .ok_or_else(|| ModelError::MissingTensor("section dflash2".into()))?;
        let plan_df = |name: &str,
                       widen_bf16_to_f32: bool,
                       w_cursor: &mut usize,
                       spans: &mut Vec<PendingSpan>,
                       widen_jobs: &mut Vec<(u64, usize, usize)>,
                       tmap: &BTreeMap<String, Qwen4DFlash2Tensor>|
         -> Result<usize, ModelError> {
            let t = tmap
                .get(name)
                .ok_or_else(|| ModelError::MissingTensor(format!("dflash2:{name}")))?;
            let src_len = t.bytes as usize;
            let dst_len = if widen_bf16_to_f32 {
                src_len * 2
            } else {
                src_len
            };
            let off = align_up(*w_cursor, TENSOR_ALIGN);
            *w_cursor = off + dst_len.max(16);
            if widen_bf16_to_f32 {
                widen_jobs.push((df_sec.offset + t.offset, src_len, off));
            } else {
                spans.push(PendingSpan {
                    part: df_sec.part,
                    file_offset: df_sec.offset + t.offset,
                    vram_rel_offset: off,
                    len: src_len,
                });
            }
            Ok(off)
        };
        let mut df_widen_jobs: Vec<(u64, usize, usize)> = Vec::new();
        let fc = plan_df(
            "fc.weight",
            false,
            &mut w_cursor,
            &mut w_spans,
            &mut df_widen_jobs,
            &df_meta.tensors,
        )?;
        let hidden_norm = plan_df(
            "hidden_norm.weight",
            true,
            &mut w_cursor,
            &mut w_spans,
            &mut df_widen_jobs,
            &df_meta.tensors,
        )?;
        let final_norm = plan_df(
            "norm.weight",
            true,
            &mut w_cursor,
            &mut w_spans,
            &mut df_widen_jobs,
            &df_meta.tensors,
        )?;
        let sel_proj = plan_df(
            "candidate_selector.hidden_projection.weight",
            false,
            &mut w_cursor,
            &mut w_spans,
            &mut df_widen_jobs,
            &df_meta.tensors,
        )?;
        let mut lplans = Vec::with_capacity(df_meta.layers);
        for dl in 0..df_meta.layers {
            let lp = format!("layers.{dl}.");
            lplans.push(DfLayerPlan {
                attn_norm: plan_df(
                    &format!("{lp}input_layernorm.weight"),
                    true,
                    &mut w_cursor,
                    &mut w_spans,
                    &mut df_widen_jobs,
                    &df_meta.tensors,
                )?,
                attn_conv_base: plan_df(
                    &format!("{lp}attention_conv.base_kernel"),
                    true,
                    &mut w_cursor,
                    &mut w_spans,
                    &mut df_widen_jobs,
                    &df_meta.tensors,
                )?,
                attn_conv_proj: plan_df(
                    &format!("{lp}attention_conv.kernel_projection.weight"),
                    false,
                    &mut w_cursor,
                    &mut w_spans,
                    &mut df_widen_jobs,
                    &df_meta.tensors,
                )?,
                q_proj: plan_df(
                    &format!("{lp}self_attn.q_proj.weight"),
                    false,
                    &mut w_cursor,
                    &mut w_spans,
                    &mut df_widen_jobs,
                    &df_meta.tensors,
                )?,
                k_proj: plan_df(
                    &format!("{lp}self_attn.k_proj.weight"),
                    false,
                    &mut w_cursor,
                    &mut w_spans,
                    &mut df_widen_jobs,
                    &df_meta.tensors,
                )?,
                v_proj: plan_df(
                    &format!("{lp}self_attn.v_proj.weight"),
                    false,
                    &mut w_cursor,
                    &mut w_spans,
                    &mut df_widen_jobs,
                    &df_meta.tensors,
                )?,
                o_proj: plan_df(
                    &format!("{lp}self_attn.o_proj.weight"),
                    false,
                    &mut w_cursor,
                    &mut w_spans,
                    &mut df_widen_jobs,
                    &df_meta.tensors,
                )?,
                q_norm: plan_df(
                    &format!("{lp}self_attn.q_norm.weight"),
                    true,
                    &mut w_cursor,
                    &mut w_spans,
                    &mut df_widen_jobs,
                    &df_meta.tensors,
                )?,
                k_norm: plan_df(
                    &format!("{lp}self_attn.k_norm.weight"),
                    true,
                    &mut w_cursor,
                    &mut w_spans,
                    &mut df_widen_jobs,
                    &df_meta.tensors,
                )?,
                post_norm: plan_df(
                    &format!("{lp}post_attention_layernorm.weight"),
                    true,
                    &mut w_cursor,
                    &mut w_spans,
                    &mut df_widen_jobs,
                    &df_meta.tensors,
                )?,
                mlp_conv_base: plan_df(
                    &format!("{lp}mlp_conv.base_kernel"),
                    true,
                    &mut w_cursor,
                    &mut w_spans,
                    &mut df_widen_jobs,
                    &df_meta.tensors,
                )?,
                mlp_conv_proj: plan_df(
                    &format!("{lp}mlp_conv.kernel_projection.weight"),
                    false,
                    &mut w_cursor,
                    &mut w_spans,
                    &mut df_widen_jobs,
                    &df_meta.tensors,
                )?,
                gate_proj: plan_df(
                    &format!("{lp}mlp.gate_proj.weight"),
                    false,
                    &mut w_cursor,
                    &mut w_spans,
                    &mut df_widen_jobs,
                    &df_meta.tensors,
                )?,
                up_proj: plan_df(
                    &format!("{lp}mlp.up_proj.weight"),
                    false,
                    &mut w_cursor,
                    &mut w_spans,
                    &mut df_widen_jobs,
                    &df_meta.tensors,
                )?,
                down_proj: plan_df(
                    &format!("{lp}mlp.down_proj.weight"),
                    false,
                    &mut w_cursor,
                    &mut w_spans,
                    &mut df_widen_jobs,
                    &df_meta.tensors,
                )?,
            });
        }
        Some((
            DfPlan {
                fc,
                hidden_norm,
                final_norm,
                sel_proj,
                layers: lplans,
            },
            df_sec.part,
            df_widen_jobs,
        ))
    } else {
        None
    };

    if let Some((ref abl, _)) = opts.abl4 {
        validate_qwen4_abl4(cfg, Some(abl))?;
    }

    let mut vram_guard = VramPtrVecGuard::new(rt);
    let weights_vram_bytes = align_up(w_cursor, 4096);
    let weights_vram = rt.alloc_bytes(weights_vram_bytes)?;
    vram_guard.push(weights_vram);

    let experts_vram_bytes = usize::try_from(exp_sec.bytes)
        .map_err(|_| ModelError::InvalidConfig("experts section overflow".into()))?;
    let experts_vram = rt.alloc_bytes(experts_vram_bytes)?;
    vram_guard.push(experts_vram);

    let mut all_vram_spans: Vec<VramCopySpan> = w_spans
        .into_iter()
        .map(|s| VramCopySpan {
            part: s.part,
            file_offset: s.file_offset,
            dst_ptr: weights_vram + s.vram_rel_offset as u64,
            len: s.len,
        })
        .collect();
    all_vram_spans.push(VramCopySpan {
        part: exp_sec.part,
        file_offset: exp_sec.offset,
        dst_ptr: experts_vram,
        len: experts_vram_bytes,
    });

    total_disk_bytes += stream_spans_to_vram(rt, &mut ring, &part_files, all_vram_spans)?;
    if let Some((m_off, hv_off, ho_off)) = ple_consts_offs {
        let mut mb = Vec::with_capacity(24);
        for &m in &cfg.ple_multipliers {
            mb.extend_from_slice(&m.to_le_bytes());
        }
        let mut hvb = Vec::with_capacity(cfg.ple_head_vocab_sizes.len() * 8);
        for &v in &cfg.ple_head_vocab_sizes {
            hvb.extend_from_slice(&v.to_le_bytes());
        }
        let mut hob = Vec::with_capacity(cfg.ple_head_offsets.len() * 8);
        for &o in &cfg.ple_head_offsets {
            hob.extend_from_slice(&o.to_le_bytes());
        }
        rt.copy_htod_async(weights_vram + m_off as u64, &mb, rt.compute_stream)?;
        rt.copy_htod_async(weights_vram + hv_off as u64, &hvb, rt.compute_stream)?;
        rt.copy_htod_async(weights_vram + ho_off as u64, &hob, rt.compute_stream)?;
    }
    if let Some((_, df_part, ref widen_jobs)) = df_plan {
        let df_file = &part_files[&df_part];
        for &(f_off, src_len, dst_rel) in widen_jobs {
            let raw_buf = stream_file_span_to_host_mmap(&mut ring, df_file, f_off, src_len, 0)?;
            let raw = unsafe { std::slice::from_raw_parts(raw_buf.as_ptr(), src_len) };
            let mut f32_bytes = Vec::with_capacity(src_len * 2);
            for c in raw.as_chunks::<2>().0 {
                let v = caldera_cpu::bf16_to_f32(u16::from_le_bytes(*c));
                f32_bytes.extend_from_slice(&v.to_le_bytes());
            }
            rt.copy_htod_async(weights_vram + dst_rel as u64, &f32_bytes, rt.compute_stream)?;
            total_disk_bytes += src_len as u64;
        }
    }
    rt.blocking_sync_compute()?;

    let resolve_hc = |t: (usize, usize, usize, usize, usize, Option<usize>)| -> Qwen4HcPtr {
        Qwen4HcPtr {
            w_norm: weights_vram + t.0 as u64,
            down_codes: weights_vram + t.1 as u64,
            down_scales: weights_vram + t.2 as u64,
            up_codes: weights_vram + t.3 as u64,
            up_scales: weights_vram + t.4 as u64,
            inject_bf16: t.5.map(|o| weights_vram + o as u64).unwrap_or(0),
        }
    };
    let resolve_i8 = |t: (usize, usize, u32, u32)| -> Qwen4I8MatPtr {
        Qwen4I8MatPtr {
            codes: weights_vram + t.0 as u64,
            scales: weights_vram + t.1 as u64,
            out_dim: t.2,
            in_dim: t.3,
        }
    };

    let layout = basalt
        .experts_layout
        .as_ref()
        .ok_or_else(|| ModelError::MissingTensor("experts.layout".into()))?;
    let ple_table_dev = ple_table_host
        .as_ref()
        .and_then(|p| p.dev_ptr())
        .unwrap_or(0);

    let mut layers = Vec::with_capacity(cfg.num_layers);
    for (l, lp) in layer_plans.into_iter().enumerate() {
        let exp_entry = layout
            .entry(l)
            .ok_or_else(|| ModelError::MissingTensor(format!("experts.layout layer {l}")))?;
        let ple = lp.ple.map(|p| {
            let (m_off, hv_off, ho_off) = ple_consts_offs.unwrap();
            Qwen4PleWeights {
                key_bf16: p.0.map(|o| weights_vram + o as u64).unwrap_or(0),
                key_i8: p.1.map(resolve_i8),
                val_bf16: p.2.map(|o| weights_vram + o as u64).unwrap_or(0),
                val_i8: p.3.map(resolve_i8),
                norm_key: weights_vram + p.4 as u64,
                norm_query: weights_vram + p.5 as u64,
                norm_conv: weights_vram + p.6 as u64,
                conv1d_f16: weights_vram + p.7 as u64,
                multipliers_dev: weights_vram + m_off as u64,
                head_vocab_dev: weights_vram + hv_off as u64,
                head_offsets_dev: weights_vram + ho_off as u64,
                table_dev_ptr: ple_table_dev,
            }
        });
        let gdn = lp.gdn.map(|g| Qwen4GdnWeights {
            in_stack: resolve_i8(g.0),
            ssm_out: resolve_i8(g.1),
            conv_w: weights_vram + g.2 as u64,
            dt_bias: weights_vram + g.3 as u64,
            ssm_a: weights_vram + g.4 as u64,
            ssm_norm: weights_vram + g.5 as u64,
            w_alpha: weights_vram + g.6 as u64,
            w_beta: weights_vram + g.7 as u64,
        });
        let qsa = lp.qsa.map(|q| Qwen4QsaWeights {
            in_stack: resolve_i8(q.0),
            attn_out: resolve_i8(q.1),
            q_norm: weights_vram + q.2 as u64,
            k_norm: weights_vram + q.3 as u64,
            idx_q_norm: weights_vram + q.4 as u64,
            idx_k_norm: weights_vram + q.5 as u64,
        });
        layers.push(Qwen4LayerWeights {
            hc_attn: resolve_hc(lp.hc_attn),
            hc_ffn: resolve_hc(lp.hc_ffn),
            ple,
            gdn,
            qsa,
            router_w: weights_vram + lp.router_w as u64,
            shexp_gate_w: weights_vram + lp.shexp_gate_w as u64,
            shexp_gu: resolve_i8(lp.shexp_gu),
            shexp_down: resolve_i8(lp.shexp_down),
            experts_base: experts_vram + exp_entry.offset,
        });
    }

    let output_hc = resolve_hc(out_hc_plan);
    let head_i8 = Qwen4I8MatPtr {
        codes: weights_vram + head_codes_off as u64,
        scales: weights_vram + head_scales_off as u64,
        out_dim: head_meta.out_dim as u32,
        in_dim: head_meta.in_dim as u32,
    };

    let dflash2 = df_plan.map(|(dp, _, _)| Qwen4DFlash2Weights {
        fc_q8: weights_vram + dp.fc as u64,
        hidden_norm_bf16: weights_vram + dp.hidden_norm as u64,
        final_norm_bf16: weights_vram + dp.final_norm as u64,
        sel_proj_bf16: weights_vram + dp.sel_proj as u64,
        pred_codebook_dev: df_pred_dev,
        succ_codebook_dev: df_succ_dev,
        layers: dp
            .layers
            .into_iter()
            .map(|dl| Qwen4DFlash2LayerWeights {
                attn_norm_bf16: weights_vram + dl.attn_norm as u64,
                attn_conv_base_bf16: weights_vram + dl.attn_conv_base as u64,
                attn_conv_proj_bf16: weights_vram + dl.attn_conv_proj as u64,
                q_proj_q8: weights_vram + dl.q_proj as u64,
                k_proj_q8: weights_vram + dl.k_proj as u64,
                v_proj_q8: weights_vram + dl.v_proj as u64,
                o_proj_q8: weights_vram + dl.o_proj as u64,
                q_norm_bf16: weights_vram + dl.q_norm as u64,
                k_norm_bf16: weights_vram + dl.k_norm as u64,
                post_norm_bf16: weights_vram + dl.post_norm as u64,
                mlp_conv_base_bf16: weights_vram + dl.mlp_conv_base as u64,
                mlp_conv_proj_bf16: weights_vram + dl.mlp_conv_proj as u64,
                gate_proj_q8: weights_vram + dl.gate_proj as u64,
                up_proj_q8: weights_vram + dl.up_proj as u64,
                down_proj_q8: weights_vram + dl.down_proj as u64,
            })
            .collect(),
    });

    let mut adapters = RuntimeAdapterSlots::alloc_abl4_only(rt, 1 << 20)?;
    let tail_res = (|| -> Result<([u8; 32], [Qwen4SeqSlot<'a>; QWEN4_MAX_SLOTS], Qwen4Scratch<'a>, usize), ModelError> {
        let adapter_hash = if let Some((ref abl, sc)) = opts.abl4 {
            adapters.swap_abl4(rt, cfg.hidden_size, Some(abl), sc)?;
            compute_adapter_identity_hash(Some(abl), sc, None, 1.0).0
        } else {
            adapters.swap_abl4(rt, cfg.hidden_size, None, 1.0)?;
            compute_adapter_identity_hash(None, 1.0, None, 1.0).0
        };

        let mut seq_states_bytes = 0usize;
        let init_kv_cap = cfg
            .context_length
            .min(opts.max_context_len)
            .clamp(256, QWEN4_INITIAL_KV_CAP);
        let mut slot0 = alloc_seq_slot(rt, cfg, init_kv_cap, &mut seq_states_bytes)?;
        let mut slot1 = match alloc_seq_slot(rt, cfg, init_kv_cap, &mut seq_states_bytes) {
            Ok(s) => s,
            Err(e) => {
                let _ = rt.blocking_sync_compute();
                slot0.free_vram(rt);
                return Err(e);
            }
        };
        let scratch = match alloc_qwen4_scratch(rt, cfg) {
            Ok(sc) => sc,
            Err(e) => {
                let _ = rt.blocking_sync_compute();
                slot1.free_vram(rt);
                slot0.free_vram(rt);
                return Err(e);
            }
        };
        if let Err(e) = rt.blocking_sync_compute() {
            let _ = rt.free_bytes(scratch.base);
            slot1.free_vram(rt);
            slot0.free_vram(rt);
            return Err(ModelError::Cuda(e));
        }
        Ok((adapter_hash, [slot0, slot1], scratch, seq_states_bytes))
    })();
    let (adapter_hash, slots, scratch, seq_states_bytes) = match tail_res {
        Ok(t) => t,
        Err(e) => {
            let _ = rt.blocking_sync_compute();
            adapters.free(rt);
            return Err(e);
        }
    };
    host_pinned_bytes += scratch.pinned_host_bytes + scratch.pinned_logits_buf.len();
    vram_guard.disarm();

    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let load_gb_s = if load_ms > 0.0 {
        (total_disk_bytes as f64) / (load_ms * 1e6)
    } else {
        0.0
    };
    let profile = Qwen4PhaseProfile {
        load_ms,
        load_bytes: total_disk_bytes,
        load_gb_s,
        dense_bytes: weights_vram_bytes,
        experts_bytes: experts_vram_bytes,
        host_pinned_bytes,
        seq_states_bytes,
        scratch_bytes: scratch.total_bytes,
    };

    Ok(Qwen4LoadedStorage {
        rt,
        weights_vram,
        weights_vram_bytes,
        experts_vram,
        experts_vram_bytes,
        token_embd_host,
        ple_table_host,
        dflash2_codebooks_host,
        adapters,
        adapter_hash,
        token_embd_dev,
        output_hc,
        head_i8,
        layers,
        dflash2,
        slots,
        scratch,
        profile,
    })
}

fn alloc_seq_slot<'a>(
    rt: &'a CudaRuntime,
    cfg: &Qwen4Config,
    init_kv_cap: usize,
    total_bytes_acc: &mut usize,
) -> Result<Qwen4SeqSlot<'a>, ModelError> {
    let mut guard = VramPtrVecGuard::new(rt);
    let hc_dim = cfg.hc_dim();
    let r_bytes = align_up(QWEN4_MAX_DECODE_TOKENS * hc_dim * 4, TENSOR_ALIGN);
    let r_streams = rt.alloc_bytes(r_bytes)?;
    guard.push(r_streams);
    rt.memset_async(r_streams, 0, r_bytes, rt.compute_stream)?;

    let mrope_cap_cells = init_kv_cap.clamp(256, 4096);
    let mrope_bytes = align_up(16 + mrope_cap_cells * 3 * 4, TENSOR_ALIGN);
    let mrope_pos3_dev = rt.alloc_bytes(mrope_bytes)?;
    guard.push(mrope_pos3_dev);
    rt.memset_async(mrope_pos3_dev, 0, mrope_bytes, rt.compute_stream)?;

    let mut rec_cur = 0usize;
    let ple_prev_off = rec_cur;
    rec_cur = align_up(rec_cur + 8, TENSOR_ALIGN);

    let conv_ch = cfg.gdn_conv_channels();
    let gdn_s_elems = cfg.gdn_v_heads * cfg.gdn_head_dim * cfg.gdn_head_dim;
    let mut ple_hist_offs = Vec::with_capacity(cfg.num_layers);
    let mut gdn_conv_offs = Vec::with_capacity(cfg.num_layers);
    let mut gdn_s_offs = Vec::with_capacity(cfg.num_layers);
    let mut qsa_tail_offs = Vec::with_capacity(cfg.num_layers);

    for l in 0..cfg.num_layers {
        if cfg.ple_layers.contains(&l) {
            ple_hist_offs.push(Some(rec_cur));
            rec_cur = align_up(rec_cur + hc_dim * 9 * 4, TENSOR_ALIGN);
        } else {
            ple_hist_offs.push(None);
        }
        if !cfg.is_qsa_layer(l) {
            gdn_conv_offs.push(rec_cur);
            rec_cur = align_up(rec_cur + conv_ch * 3 * 4, TENSOR_ALIGN);
            gdn_s_offs.push(rec_cur);
            rec_cur = align_up(rec_cur + gdn_s_elems * 4, TENSOR_ALIGN);
            qsa_tail_offs.push(0);
        } else {
            gdn_conv_offs.push(0);
            gdn_s_offs.push(0);
            qsa_tail_offs.push(rec_cur);
            rec_cur = align_up(rec_cur + 3 * cfg.qsa_idx_dim * 4, TENSOR_ALIGN);
        }
    }
    let recurrent_bytes = align_up(rec_cur, 4096);
    let recurrent_blob = rt.alloc_bytes(recurrent_bytes)?;
    guard.push(recurrent_blob);
    let recurrent_snap_blob = rt.alloc_bytes(recurrent_bytes)?;
    guard.push(recurrent_snap_blob);
    rt.memset_async(recurrent_blob, 0, recurrent_bytes, rt.compute_stream)?;
    rt.memset_async(recurrent_snap_blob, 0, recurrent_bytes, rt.compute_stream)?;
    let neg1 = [-1i32, -1i32];
    let neg1_bytes = [
        neg1[0].to_le_bytes()[0],
        neg1[0].to_le_bytes()[1],
        neg1[0].to_le_bytes()[2],
        neg1[0].to_le_bytes()[3],
        neg1[1].to_le_bytes()[0],
        neg1[1].to_le_bytes()[1],
        neg1[1].to_le_bytes()[2],
        neg1[1].to_le_bytes()[3],
    ];
    rt.copy_htod_async(
        recurrent_blob + ple_prev_off as u64,
        &neg1_bytes,
        rt.compute_stream,
    )?;
    let mut slot_bytes = r_bytes + mrope_bytes + 2 * recurrent_bytes;

    let kv_cell_bytes = hybrid_kv_cell_bytes(
        HybridKvFormat::Int8,
        cfg.qsa_kv_heads as u32,
        cfg.qsa_head_dim as u32,
    );
    let mut qsa_kv = Vec::with_capacity(cfg.num_qsa_layers());
    for _ in 0..cfg.num_qsa_layers() {
        let kv_b = align_up(init_kv_cap * kv_cell_bytes, 4096);
        let pooled_b = align_up((init_kv_cap.div_ceil(4) + 2) * cfg.qsa_idx_dim * 4, 4096);
        let k_vram = rt.alloc_bytes(kv_b)?;
        guard.push(k_vram);
        let v_vram = rt.alloc_bytes(kv_b)?;
        guard.push(v_vram);
        let idx_pooled_vram = rt.alloc_bytes(pooled_b)?;
        guard.push(idx_pooled_vram);
        rt.memset_async(idx_pooled_vram, 0, pooled_b, rt.compute_stream)?;
        slot_bytes += 2 * kv_b + pooled_b;
        qsa_kv.push(Qwen4QsaSlotKv {
            k_vram,
            v_vram,
            idx_pooled_vram,
            idx_pooled_bytes: pooled_b,
            vram_cap_cells: init_kv_cap,
            host_k: None,
            host_v: None,
            host_cap_cells: 0,
            kv_cell_bytes,
        });
    }

    let (dflash2_ring_blob, dflash2_ring_cap, dflash2_k_rings, dflash2_v_rings) =
        if let Some(ref df) = cfg.dflash2 {
            let ring_cap = hybrid_swa_ring_cells(df.window as u32, 32);
            let one_ring = align_up(
                (ring_cap as usize) * df.kv_heads * df.head_dim * 2,
                TENSOR_ALIGN,
            );
            let tot = df.layers * 2 * one_ring;
            let blob = rt.alloc_bytes(tot)?;
            guard.push(blob);
            rt.memset_async(blob, 0, tot, rt.compute_stream)?;
            slot_bytes += tot;
            let mut ks = Vec::with_capacity(df.layers);
            let mut vs = Vec::with_capacity(df.layers);
            for dl in 0..df.layers {
                ks.push(blob + ((2 * dl) * one_ring) as u64);
                vs.push(blob + ((2 * dl + 1) * one_ring) as u64);
            }
            (blob, ring_cap, ks, vs)
        } else {
            (0, 0, Vec::new(), Vec::new())
        };

    guard.disarm();
    *total_bytes_acc += slot_bytes;
    Ok(Qwen4SeqSlot {
        seq_len: 0,
        rope_delta: 0,
        mrope_pos3_dev,
        mrope_cap_cells,
        mrope_filled_cells: 0,
        host_prev_tokens: [-1, -1],
        r_streams,
        recurrent_blob,
        recurrent_snap_blob,
        recurrent_bytes,
        ple_prev: recurrent_blob + ple_prev_off as u64,
        ple_hist: ple_hist_offs
            .into_iter()
            .map(|o| o.map_or(0, |off| recurrent_blob + off as u64))
            .collect(),
        gdn_conv_hist: gdn_conv_offs
            .into_iter()
            .map(|o| if o == 0 { 0 } else { recurrent_blob + o as u64 })
            .collect(),
        gdn_s_state: gdn_s_offs
            .into_iter()
            .map(|o| if o == 0 { 0 } else { recurrent_blob + o as u64 })
            .collect(),
        qsa_idx_tail: qsa_tail_offs
            .into_iter()
            .map(|o| if o == 0 { 0 } else { recurrent_blob + o as u64 })
            .collect(),
        qsa_kv,
        dflash2_ring_blob,
        dflash2_ring_cap,
        dflash2_k_rings,
        dflash2_v_rings,
        dflash2_min_pos: 0,
        qsa_graph_cap_cells: 0,
        graph_generation: 1,
    })
}

fn alloc_qwen4_scratch<'a>(
    rt: &'a CudaRuntime,
    cfg: &Qwen4Config,
) -> Result<Qwen4Scratch<'a>, ModelError> {
    let chunk = QWEN4_PREFILL_CHUNK;
    let max_dec = QWEN4_MAX_DECODE_TOKENS;
    let h = cfg.hidden_size;
    let hc = cfg.hc_count;
    let hc_dim = cfg.hc_dim();
    let v = cfg.vocab_size;

    let mut cur = 0usize;
    let mut take = |bytes: usize| -> usize {
        let off = align_up(cur, TENSOR_ALIGN);
        cur = off + bytes.max(TENSOR_ALIGN);
        off
    };

    let r_streams_chunk_off = take(chunk * hc_dim * 4);
    let r_streams_b2_off = take(max_dec * hc_dim * 4);
    let token_ids_off = take(chunk * 4);
    let positions_off = take(max_dec * 4);
    let pos_meta_off = take(64 * 4);
    let mrope_pos3_off = take(TENSOR_ALIGN);
    let out_tok_ids_off = take(max_dec * 4);
    let out_tok_vals_off = take(max_dec * 4);
    let lp_greedy_off = take(max_dec * 4 * 4);
    let logits_off = take(max_dec * v * 4);

    let df_tap_cols = cfg
        .dflash2
        .as_ref()
        .map(|d| d.target_layers.len() * h)
        .unwrap_or(h);
    let dflash2_taps_off = take(chunk * df_tap_cols * 4);
    let dflash2_ids_off = take(32 * 4);
    let dflash2_conf_off = take(32 * 4);

    let mixed_off = take(chunk * h * 4);
    let block_out_off = take(chunk * h * 4);
    let inject_sc_off = take(chunk * hc * 4);

    let ple_d = cfg.ple_total_dim().max(h);
    let ple_emb_off = take(chunk * ple_d * 4);
    let ple_emb_bf16_off = take(chunk * ple_d * 2);
    let ple_key_off = take(chunk * hc_dim * 4);
    let ple_val_off = take(chunk * h * 4);
    let ple_norm_seq_off = take(chunk * hc_dim * 4);

    let router_ids_off = take(chunk * cfg.top_k * 4);
    let router_w_off = take(chunk * cfg.top_k * 4);
    let shexp_sc_off = take(chunk * 4);
    let shexp_gu_off = take(chunk * 2 * cfg.shared_ff_size * 4);
    let shexp_act_off = take(chunk * cfg.shared_ff_size * 4);
    let shexp_out_off = take(chunk * h * 4);

    let hc_scratch_bytes =
        qwen4_hc_read_scratch_bytes(chunk as u32, h as u32, cfg.hc_lr as u32, hc as u32);
    let hc_scr_off = take(hc_scratch_bytes);

    let max_i8_k = h
        .max(cfg.gdn_inner_size())
        .max(cfg.qsa_q_heads * cfg.qsa_head_dim);
    let i8_scratch_bytes =
        qwen4_i8_quant_scratch_bytes(chunk as u32, max_i8_k as u32).max(max_dec * 64 * 34 * 4);
    let i8_scr_off = take(i8_scratch_bytes);

    let gdn_in_rows = cfg.gdn_conv_channels() + cfg.gdn_inner_size();
    let qsa_in_rows = cfg.qsa_q_heads * 2 * cfg.qsa_head_dim
        + 2 * cfg.qsa_kv_heads * cfg.qsa_head_dim
        + cfg.qsa_idx_heads * cfg.qsa_idx_dim
        + cfg.qsa_idx_dim;
    let max_blocks_stride = QWEN4_MAX_ELASTIC_KV_CAP / 4 + 4;
    let qsa_sel_stride = cfg.qsa_idx_top_k + 8;
    let gdn_work_need = align_up(chunk * gdn_in_rows * 4, TENSOR_ALIGN)
        + align_up(chunk * cfg.gdn_conv_channels() * 4, TENSOR_ALIGN)
        + align_up(chunk * cfg.gdn_v_heads * 4, TENSOR_ALIGN) * 2
        + align_up(chunk * cfg.gdn_inner_size() * 4, TENSOR_ALIGN);
    let qsa_work_need = align_up(chunk * qsa_in_rows * 4, TENSOR_ALIGN)
        + align_up(chunk * cfg.qsa_q_heads * cfg.qsa_head_dim * 2, TENSOR_ALIGN) * 2
        + align_up(
            chunk * cfg.qsa_idx_heads * cfg.qsa_idx_dim * 4,
            TENSOR_ALIGN,
        )
        + align_up(64 * max_blocks_stride * 4, TENSOR_ALIGN)
        + align_up(chunk * qsa_sel_stride * 4, TENSOR_ALIGN)
        + align_up(chunk * 4, TENSOR_ALIGN)
        + align_up(chunk * cfg.qsa_q_heads * cfg.qsa_head_dim * 4, TENSOR_ALIGN)
        + hybrid_decode_attn_scratch_bytes(
            max_dec as u32,
            cfg.qsa_q_heads as u32,
            cfg.qsa_head_dim as u32,
            32,
        );
    let moe_decode_parts_bytes = align_up(max_dec * cfg.top_k * h * 4, TENSOR_ALIGN);
    let moe_decode_scratch_bytes = qwen4_stq_moe_decode_scratch_bytes(
        max_dec as u32,
        cfg.top_k as u32,
        h as u32,
        cfg.expert_ff_size as u32,
    );
    let moe_prefill_parts_bytes = align_up(chunk * cfg.top_k * h * 4, TENSOR_ALIGN);
    let moe_prefill_scratch_bytes = qwen4_stq_moe_prefill_scratch_bytes(
        chunk as u32,
        cfg.top_k as u32,
        cfg.num_experts as u32,
        h as u32,
        cfg.expert_ff_size as u32,
    );

    let shared_union_bytes = gdn_work_need
        .max(qsa_work_need)
        .max(moe_decode_parts_bytes + moe_decode_scratch_bytes)
        .max(moe_prefill_parts_bytes + moe_prefill_scratch_bytes);
    let union_off = take(shared_union_bytes);

    let dflash2_work_bytes = if let Some(ref df) = cfg.dflash2 {
        let b = df.block * 2;
        align_up(chunk * h * 4, TENSOR_ALIGN)
            + align_up(chunk * h * 2, TENSOR_ALIGN)
            + align_up(
                df.layers * chunk * df.kv_heads * df.head_dim * 4,
                TENSOR_ALIGN,
            ) * 2
            + align_up(b * h * 4, TENSOR_ALIGN) * 4
            + align_up(b * df.heads * df.head_dim * 4, TENSOR_ALIGN) * 2
            + align_up(b * df.ff_size * 4, TENSOR_ALIGN) * 3
            + align_up(b * v * 4, TENSOR_ALIGN)
            + align_up(b * 64 * 4, TENSOR_ALIGN)
            + align_up(b * df.rank * 4, TENSOR_ALIGN)
    } else {
        4096
    };
    let dflash2_work_off = take(dflash2_work_bytes);

    let mut ple_stash_r_offs = Vec::with_capacity(cfg.num_layers);
    let mut ple_stash_key_offs = Vec::with_capacity(cfg.num_layers);
    let mut ple_stash_val_offs = Vec::with_capacity(cfg.num_layers);
    let mut gdn_stash_in_offs = Vec::with_capacity(cfg.num_layers);
    let mut gdn_stash_gate_offs = Vec::with_capacity(cfg.num_layers);
    let mut gdn_stash_beta_offs = Vec::with_capacity(cfg.num_layers);
    let mut qsa_stash_in_offs = Vec::with_capacity(cfg.num_layers);
    for l in 0..cfg.num_layers {
        if cfg.ple_layers.contains(&l) {
            ple_stash_r_offs.push(Some(take(max_dec * hc_dim * 4)));
            ple_stash_key_offs.push(Some(take(max_dec * hc_dim * 4)));
            ple_stash_val_offs.push(Some(take(max_dec * h * 4)));
        } else {
            ple_stash_r_offs.push(None);
            ple_stash_key_offs.push(None);
            ple_stash_val_offs.push(None);
        }
        if !cfg.is_qsa_layer(l) {
            gdn_stash_in_offs.push(Some(take(max_dec * gdn_in_rows * 4)));
            gdn_stash_gate_offs.push(Some(take(max_dec * cfg.gdn_v_heads * 4)));
            gdn_stash_beta_offs.push(Some(take(max_dec * cfg.gdn_v_heads * 4)));
            qsa_stash_in_offs.push(None);
        } else {
            gdn_stash_in_offs.push(None);
            gdn_stash_gate_offs.push(None);
            gdn_stash_beta_offs.push(None);
            qsa_stash_in_offs.push(Some(take(max_dec * qsa_in_rows * 4)));
        }
    }

    let total_bytes = align_up(cur, 4096);
    let mut base_guard = VramPtrVecGuard::new(rt);
    let base = rt.alloc_bytes(total_bytes)?;
    base_guard.push(base);
    rt.memset_async(base, 0, total_bytes, rt.compute_stream)?;

    let pinned_host_bytes = 64 * 1024;
    let mut pinned_host_buf = PinnedHostMmap::alloc_and_register(rt, pinned_host_bytes, 0)?;
    let pinned_host_ptr = pinned_host_buf.as_mut_ptr();
    unsafe {
        std::ptr::write_bytes(pinned_host_ptr, 0, pinned_host_bytes);
    }
    let pinned_host_io = pinned_host_buf.dev_ptr().unwrap_or(0);
    let pinned_logits_bytes = align_up((max_dec * v * 4).max(DIRECT_IO_ALIGN), DIRECT_IO_ALIGN);
    let pinned_logits_buf = PinnedHostMmap::alloc_and_register(rt, pinned_logits_bytes, 0)?;
    base_guard.disarm();

    let _ = HYBRID_ATTN_PASS_SINGLE;
    Ok(Qwen4Scratch {
        base,
        total_bytes,
        r_streams_chunk: base + r_streams_chunk_off as u64,
        r_streams_b2: base + r_streams_b2_off as u64,
        token_ids_dev: base + token_ids_off as u64,
        positions_dev: base + positions_off as u64,
        pos_meta_dev: base + pos_meta_off as u64,
        mrope_pos3_dev: base + mrope_pos3_off as u64,
        out_token_ids_dev: base + out_tok_ids_off as u64,
        out_token_vals_dev: base + out_tok_vals_off as u64,
        lp_greedy_dev: base + lp_greedy_off as u64,
        logits_dev: base + logits_off as u64,
        dflash2_taps_dev: base + dflash2_taps_off as u64,
        dflash2_draft_ids_dev: base + dflash2_ids_off as u64,
        dflash2_draft_conf_dev: base + dflash2_conf_off as u64,
        mixed_f32: base + mixed_off as u64,
        block_out_f32: base + block_out_off as u64,
        inject_scale_f32: base + inject_sc_off as u64,
        ple_emb_f32: base + ple_emb_off as u64,
        ple_emb_bf16: base + ple_emb_bf16_off as u64,
        ple_key_f32: base + ple_key_off as u64,
        ple_val_f32: base + ple_val_off as u64,
        ple_norm_seq_f32: base + ple_norm_seq_off as u64,
        router_ids_u32: base + router_ids_off as u64,
        router_weights_f32: base + router_w_off as u64,
        shexp_scale_f32: base + shexp_sc_off as u64,
        shexp_gu_f32: base + shexp_gu_off as u64,
        shexp_act_f32: base + shexp_act_off as u64,
        shexp_out_f32: base + shexp_out_off as u64,
        hc_scratch: base + hc_scr_off as u64,
        hc_scratch_bytes,
        i8_scratch: base + i8_scr_off as u64,
        i8_scratch_bytes,
        attn_work: base + union_off as u64,
        attn_work_bytes: shared_union_bytes,
        moe_decode_parts: base + union_off as u64,
        moe_decode_scratch: base + (union_off + moe_decode_parts_bytes) as u64,
        moe_decode_scratch_bytes,
        moe_prefill_parts: base + union_off as u64,
        moe_prefill_scratch: base + (union_off + moe_prefill_parts_bytes) as u64,
        moe_prefill_scratch_bytes,
        dflash2_work: base + dflash2_work_off as u64,
        dflash2_work_bytes,
        ple_stash_r: ple_stash_r_offs
            .into_iter()
            .map(|o| o.map(|x| base + x as u64).unwrap_or(0))
            .collect(),
        ple_stash_key: ple_stash_key_offs
            .into_iter()
            .map(|o| o.map(|x| base + x as u64).unwrap_or(0))
            .collect(),
        ple_stash_val: ple_stash_val_offs
            .into_iter()
            .map(|o| o.map(|x| base + x as u64).unwrap_or(0))
            .collect(),
        gdn_stash_in: gdn_stash_in_offs
            .into_iter()
            .map(|o| o.map(|x| base + x as u64).unwrap_or(0))
            .collect(),
        gdn_stash_gate: gdn_stash_gate_offs
            .into_iter()
            .map(|o| o.map(|x| base + x as u64).unwrap_or(0))
            .collect(),
        gdn_stash_beta: gdn_stash_beta_offs
            .into_iter()
            .map(|o| o.map(|x| base + x as u64).unwrap_or(0))
            .collect(),
        qsa_stash_in: qsa_stash_in_offs
            .into_iter()
            .map(|o| o.map(|x| base + x as u64).unwrap_or(0))
            .collect(),
        pinned_host_buf,
        pinned_host_io,
        pinned_host_ptr,
        pinned_host_bytes,
        pinned_logits_buf,
    })
}

impl<'a> Qwen4LoadedStorage<'a> {
    pub fn reset_slot(&mut self, slot_idx: usize) -> Result<(), ModelError> {
        let s = &mut self.slots[slot_idx];
        s.seq_len = 0;
        s.rope_delta = 0;
        s.mrope_filled_cells = 0;
        s.host_prev_tokens = [-1, -1];
        s.dflash2_min_pos = 0;
        if s.qsa_graph_cap_cells > 4096 {
            s.qsa_graph_cap_cells = 0;
            s.graph_generation += 1;
        }
        if s.mrope_pos3_dev != 0 {
            self.rt
                .memset_async(s.mrope_pos3_dev, 0, 16, self.rt.compute_stream)?;
        }
        self.rt.memset_async(
            s.recurrent_blob,
            0,
            s.recurrent_bytes,
            self.rt.compute_stream,
        )?;
        let neg1_bytes = [0xffu8; 8];
        self.rt
            .copy_htod_async(s.ple_prev, &neg1_bytes, self.rt.compute_stream)?;
        for qkv in &s.qsa_kv {
            self.rt.memset_async(
                qkv.idx_pooled_vram,
                0,
                qkv.idx_pooled_bytes,
                self.rt.compute_stream,
            )?;
        }
        Ok(())
    }

    pub fn ensure_slot_mrope_capacity(
        &mut self,
        slot_idx: usize,
        needed_cells: usize,
    ) -> Result<(), ModelError> {
        let cur_cap = self.slots[slot_idx].mrope_cap_cells;
        if needed_cells <= cur_cap {
            return Ok(());
        }
        let target_cap = needed_cells
            .next_power_of_two()
            .clamp(4096, QWEN4_MAX_ELASTIC_KV_CAP);
        let new_bytes = align_up(16 + target_cap * 3 * 4, TENSOR_ALIGN);
        let old_bytes = align_up(16 + cur_cap * 3 * 4, TENSOR_ALIGN);
        let new_ptr = self.rt.alloc_bytes(new_bytes)?;
        let filled = self.slots[slot_idx].mrope_filled_cells.min(cur_cap);
        let copy_bytes = 16 + filled * 3 * 4;
        let old_ptr = self.slots[slot_idx].mrope_pos3_dev;
        let res = (|| -> Result<(), ModelError> {
            self.rt
                .memset_async(new_ptr, 0, new_bytes, self.rt.compute_stream)?;
            if old_ptr != 0 && copy_bytes > 0 {
                self.rt
                    .copy_dtod_async(new_ptr, old_ptr, copy_bytes, self.rt.compute_stream)?;
            }
            self.rt.blocking_sync_compute()?;
            Ok(())
        })();
        if let Err(e) = res {
            let _ = self.rt.blocking_sync_compute();
            let _ = self.rt.free_bytes(new_ptr);
            return Err(e);
        }
        if old_ptr != 0 {
            let _ = self.rt.free_bytes(old_ptr);
        }
        self.slots[slot_idx].mrope_pos3_dev = new_ptr;
        self.slots[slot_idx].mrope_cap_cells = target_cap;
        self.slots[slot_idx].graph_generation += 1;
        self.profile.seq_states_bytes =
            self.profile.seq_states_bytes.saturating_sub(old_bytes) + new_bytes;
        Ok(())
    }

    pub fn advance_slot_prev_tokens(&mut self, slot_idx: usize, tokens: &[u32]) {
        if tokens.is_empty() {
            return;
        }
        let prev = &mut self.slots[slot_idx].host_prev_tokens;
        if tokens.len() >= 2 {
            prev[0] = tokens[tokens.len() - 2] as i32;
            prev[1] = tokens[tokens.len() - 1] as i32;
        } else {
            prev[0] = prev[1];
            prev[1] = tokens[0] as i32;
        }
    }

    pub fn ensure_slot_qsa_graph_cap(&mut self, slot_idx: usize, needed_cells: usize) {
        let active_cap = self.slots[slot_idx]
            .qsa_kv
            .first()
            .map(|q| q.host_cap_cells.max(q.vram_cap_cells))
            .unwrap_or(256);
        let cur = self.slots[slot_idx].qsa_graph_cap_cells;
        if needed_cells > cur {
            let step = if active_cap <= 1024 { 1024 } else { 4096 };
            let next = ((needed_cells / step) + 1)
                .saturating_mul(step)
                .min(active_cap)
                .max(256);
            if next != cur {
                self.slots[slot_idx].qsa_graph_cap_cells = next;
                self.slots[slot_idx].graph_generation += 1;
            }
        }
    }

    pub fn ensure_slot_kv_capacity(
        &mut self,
        slot_idx: usize,
        cfg: &Qwen4Config,
        needed_cells: usize,
    ) -> Result<(), ModelError> {
        if needed_cells > QWEN4_MAX_ELASTIC_KV_CAP {
            return Err(ModelError::InvalidConfig(format!(
                "requested context {needed_cells} exceeds elastic ceiling {QWEN4_MAX_ELASTIC_KV_CAP}"
            )));
        }
        let n_qsa = cfg.num_qsa_layers();
        if n_qsa == 0 || self.slots[slot_idx].qsa_kv.is_empty() {
            return Ok(());
        }
        let cur_host_cap = self.slots[slot_idx].qsa_kv[0].host_cap_cells;
        let cur_vram_cap = self.slots[slot_idx].qsa_kv[0].vram_cap_cells;
        let cur_active_cap = cur_host_cap.max(cur_vram_cap);
        if needed_cells <= cur_active_cap {
            return Ok(());
        }

        if cur_host_cap == 0 && needed_cells <= QWEN4_MAX_VRAM_KV_CAP {
            let target_vram = needed_cells
                .next_power_of_two()
                .clamp(QWEN4_INITIAL_KV_CAP, QWEN4_MAX_VRAM_KV_CAP);
            if target_vram > cur_vram_cap {
                let (free_vram, _) = self.rt.free_vram()?;
                let kv_cell_bytes = self.slots[slot_idx].qsa_kv[0].kv_cell_bytes;
                let old_kv_b = align_up(cur_vram_cap * kv_cell_bytes, 4096);
                let new_kv_b = align_up(target_vram * kv_cell_bytes, 4096);
                let old_pool_b = self.slots[slot_idx].qsa_kv[0].idx_pooled_bytes;
                let new_pool_b =
                    align_up((target_vram.div_ceil(4) + 2) * cfg.qsa_idx_dim * 4, 4096);
                let alloc_total = (2 * new_kv_b + new_pool_b) * n_qsa;
                if free_vram > alloc_total + (1536 << 20) {
                    let seq_len = self.slots[slot_idx].seq_len;
                    let mut staged: Vec<(CuDevicePtr, CuDevicePtr, CuDevicePtr)> =
                        Vec::with_capacity(n_qsa);
                    let res = (|| -> Result<(), ModelError> {
                        for qkv in &self.slots[slot_idx].qsa_kv {
                            let nk = self.rt.alloc_bytes(new_kv_b)?;
                            let nv = match self.rt.alloc_bytes(new_kv_b) {
                                Ok(p) => p,
                                Err(e) => {
                                    let _ = self.rt.free_bytes(nk);
                                    return Err(ModelError::Cuda(e));
                                }
                            };
                            let np = match self.rt.alloc_bytes(new_pool_b) {
                                Ok(p) => p,
                                Err(e) => {
                                    let _ = self.rt.free_bytes(nv);
                                    let _ = self.rt.free_bytes(nk);
                                    return Err(ModelError::Cuda(e));
                                }
                            };
                            staged.push((nk, nv, np));
                            self.rt
                                .memset_async(np, 0, new_pool_b, self.rt.compute_stream)?;
                            if seq_len > 0 {
                                let copy_kv = seq_len.min(qkv.vram_cap_cells) * qkv.kv_cell_bytes;
                                let copy_p = ((seq_len.div_ceil(4) + 1) * cfg.qsa_idx_dim * 4)
                                    .min(qkv.idx_pooled_bytes);
                                self.rt.copy_dtod_async(
                                    nk,
                                    qkv.k_vram,
                                    copy_kv,
                                    self.rt.compute_stream,
                                )?;
                                self.rt.copy_dtod_async(
                                    nv,
                                    qkv.v_vram,
                                    copy_kv,
                                    self.rt.compute_stream,
                                )?;
                                self.rt.copy_dtod_async(
                                    np,
                                    qkv.idx_pooled_vram,
                                    copy_p,
                                    self.rt.compute_stream,
                                )?;
                            }
                        }
                        self.rt.blocking_sync_compute()?;
                        Ok(())
                    })();
                    if let Err(e) = res {
                        let _ = self.rt.blocking_sync_compute();
                        for (nk, nv, np) in staged {
                            let _ = self.rt.free_bytes(np);
                            let _ = self.rt.free_bytes(nv);
                            let _ = self.rt.free_bytes(nk);
                        }
                        return Err(e);
                    }
                    for (qkv, (nk, nv, np)) in self.slots[slot_idx].qsa_kv.iter_mut().zip(staged) {
                        if qkv.k_vram != 0 {
                            let _ = self.rt.free_bytes(qkv.k_vram);
                        }
                        if qkv.v_vram != 0 {
                            let _ = self.rt.free_bytes(qkv.v_vram);
                        }
                        let _ = self.rt.free_bytes(qkv.idx_pooled_vram);
                        qkv.k_vram = nk;
                        qkv.v_vram = nv;
                        qkv.idx_pooled_vram = np;
                        qkv.idx_pooled_bytes = new_pool_b;
                        qkv.vram_cap_cells = target_vram;
                        self.profile.seq_states_bytes = self
                            .profile
                            .seq_states_bytes
                            .saturating_sub(2 * old_kv_b + old_pool_b)
                            + 2 * new_kv_b
                            + new_pool_b;
                    }
                    self.slots[slot_idx].graph_generation += 1;
                    return Ok(());
                }
            }
        }

        let target_host = needed_cells.next_power_of_two().clamp(
            (cur_active_cap * 2).max(QWEN4_INITIAL_KV_CAP),
            QWEN4_MAX_ELASTIC_KV_CAP,
        );
        let seq_len = self.slots[slot_idx].seq_len;
        let new_pool_b = align_up((target_host.div_ceil(4) + 2) * cfg.qsa_idx_dim * 4, 4096);
        let mut staged_host: Vec<(PinnedHostMmap<'a>, PinnedHostMmap<'a>, CuDevicePtr)> =
            Vec::with_capacity(n_qsa);
        let res = (|| -> Result<(), ModelError> {
            for qkv in &self.slots[slot_idx].qsa_kv {
                let hb = align_up(target_host * qkv.kv_cell_bytes, 4096);
                let hk_buf = HostMmapBuffer::alloc(hb, hb)?;
                let hv_buf = HostMmapBuffer::alloc(hb, 0)?;
                let hk = PinnedHostMmap::register_existing_mapped(self.rt, hk_buf)?;
                let hv = PinnedHostMmap::register_existing_mapped(self.rt, hv_buf)?;
                let hk_dev = hk
                    .dev_ptr()
                    .ok_or_else(|| ModelError::InvalidConfig("host_k device map failed".into()))?;
                let hv_dev = hv
                    .dev_ptr()
                    .ok_or_else(|| ModelError::InvalidConfig("host_v device map failed".into()))?;
                let np = self.rt.alloc_bytes(new_pool_b)?;
                staged_host.push((hk, hv, np));
                self.rt
                    .memset_async(np, 0, new_pool_b, self.rt.compute_stream)?;
                if seq_len > 0 {
                    let copy_p =
                        ((seq_len.div_ceil(4) + 1) * cfg.qsa_idx_dim * 4).min(qkv.idx_pooled_bytes);
                    self.rt.copy_dtod_async(
                        np,
                        qkv.idx_pooled_vram,
                        copy_p,
                        self.rt.compute_stream,
                    )?;
                    if let (Some(old_hk), Some(old_hv)) = (&qkv.host_k, &qkv.host_v) {
                        let cb = seq_len.min(qkv.host_cap_cells) * qkv.kv_cell_bytes;
                        let old_hk_dev = old_hk.dev_ptr().ok_or_else(|| {
                            ModelError::InvalidConfig("old host_k device map missing".into())
                        })?;
                        let old_hv_dev = old_hv.dev_ptr().ok_or_else(|| {
                            ModelError::InvalidConfig("old host_v device map missing".into())
                        })?;
                        self.rt
                            .copy_dtod_async(hk_dev, old_hk_dev, cb, self.rt.compute_stream)?;
                        self.rt
                            .copy_dtod_async(hv_dev, old_hv_dev, cb, self.rt.compute_stream)?;
                    } else if qkv.k_vram != 0 && qkv.v_vram != 0 {
                        let cb = seq_len.min(qkv.vram_cap_cells) * qkv.kv_cell_bytes;
                        self.rt
                            .copy_dtod_async(hk_dev, qkv.k_vram, cb, self.rt.compute_stream)?;
                        self.rt
                            .copy_dtod_async(hv_dev, qkv.v_vram, cb, self.rt.compute_stream)?;
                    }
                }
            }
            self.rt.blocking_sync_compute()?;
            Ok(())
        })();
        if let Err(e) = res {
            let _ = self.rt.blocking_sync_compute();
            for (_, _, np) in &staged_host {
                let _ = self.rt.free_bytes(*np);
            }
            drop(staged_host);
            return Err(e);
        }
        for (qkv, (hk, hv, np)) in self.slots[slot_idx].qsa_kv.iter_mut().zip(staged_host) {
            if qkv.k_vram != 0 {
                let old_kv_b = align_up(qkv.vram_cap_cells * qkv.kv_cell_bytes, 4096);
                let _ = self.rt.free_bytes(qkv.k_vram);
                qkv.k_vram = 0;
                self.profile.seq_states_bytes =
                    self.profile.seq_states_bytes.saturating_sub(old_kv_b);
            }
            if qkv.v_vram != 0 {
                let old_kv_b = align_up(qkv.vram_cap_cells * qkv.kv_cell_bytes, 4096);
                let _ = self.rt.free_bytes(qkv.v_vram);
                qkv.v_vram = 0;
                self.profile.seq_states_bytes =
                    self.profile.seq_states_bytes.saturating_sub(old_kv_b);
            }
            qkv.vram_cap_cells = 0;
            if let (Some(old_hk), Some(old_hv)) = (&qkv.host_k, &qkv.host_v) {
                self.profile.host_pinned_bytes = self
                    .profile
                    .host_pinned_bytes
                    .saturating_sub(old_hk.len() + old_hv.len());
            }
            self.profile.host_pinned_bytes += hk.len() + hv.len();
            let _ = self.rt.free_bytes(qkv.idx_pooled_vram);
            self.profile.seq_states_bytes = self
                .profile
                .seq_states_bytes
                .saturating_sub(qkv.idx_pooled_bytes)
                + new_pool_b;
            qkv.idx_pooled_vram = np;
            qkv.idx_pooled_bytes = new_pool_b;
            qkv.host_k = Some(hk);
            qkv.host_v = Some(hv);
            qkv.host_cap_cells = target_host;
        }
        self.slots[slot_idx].graph_generation += 1;
        Ok(())
    }

    pub fn active_qsa_kv_ptrs(
        &self,
        slot_idx: usize,
        qsa_idx: usize,
    ) -> (CuDevicePtr, CuDevicePtr) {
        let qkv = &self.slots[slot_idx].qsa_kv[qsa_idx];
        if let (Some(hk), Some(hv)) = (&qkv.host_k, &qkv.host_v) {
            (hk.dev_ptr().unwrap(), hv.dev_ptr().unwrap())
        } else {
            (qkv.k_vram, qkv.v_vram)
        }
    }
}

impl Drop for Qwen4LoadedStorage<'_> {
    fn drop(&mut self) {
        let _ = self.rt.bind_current_thread();
        let _ = self.rt.blocking_sync_compute();
        let _ = self.rt.blocking_sync_copy();
        for s in &mut self.slots {
            s.free_vram(self.rt);
        }
        self.scratch.pinned_host_ptr = std::ptr::null_mut();
        if self.scratch.base != 0 {
            let _ = self.rt.free_bytes(self.scratch.base);
        }
        self.adapters.free(self.rt);
        if self.experts_vram != 0 {
            let _ = self.rt.free_bytes(self.experts_vram);
        }
        if self.weights_vram != 0 {
            let _ = self.rt.free_bytes(self.weights_vram);
        }
    }
}
